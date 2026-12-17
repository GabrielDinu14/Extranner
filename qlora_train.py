
import argparse
import json
import math
import os
import random
import time

import cv2

import evaluate as ev
import transformer_ocr

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC = os.path.join(HERE, "dataset", "synthetic")
REAL_PAGES = os.path.join(HERE, "dataset", "real_pages")
LOG = os.path.join(HERE, "results", "qlora_train_log.jsonl")
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def synthetic_examples(folder, split):
    manifest = os.path.join(folder, "manifest.jsonl")
    if not os.path.isfile(manifest):
        return []
    with open(manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"image": os.path.join(folder, r["image"]), "text": read(os.path.join(folder, r["text"])),
             "source": "synthetic"} for r in rows if r["split"] == split]


def real_page_path(name, photo):
    path = os.path.join(REAL_PAGES, name + ".jpg")
    if not os.path.isfile(path):
        import page_detection
        image = cv2.imread(photo)
        page = page_detection.process_image(image)["page"]
        os.makedirs(REAL_PAGES, exist_ok=True)
        cv2.imwrite(path, page if page is not None else image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def real_examples(part):
    import real_labels
    labelled = real_labels.labelled_photos()
    train, test = real_labels.real_split(list(labelled))
    names = train if part == "train" else test
    return [{"image": real_page_path(n, labelled[n][0]), "text": labelled[n][1].strip(), "source": "real",
             "name": n} for n in names]

def load_for_training(rank, dropout):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA needs an NVIDIA GPU (CUDA). torch.cuda.is_available() is False.")
    processor = AutoProcessor.from_pretrained(transformer_ocr.MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        transformer_ocr.MODEL_ID, quantization_config=transformer_ocr.four_bit_config(),
        dtype=transformer_ocr.compute_dtype(), device_map="cuda", use_kernels=False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=dropout, bias="none",
                        task_type="CAUSAL_LM", target_modules=TARGETS)
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return processor, model


def subsequence(ids, pattern, start=0):
    n = len(pattern)
    for i in range(len(ids) - n, start - 1, -1):
        if ids[i:i + n] == pattern:
            return i
    return -1


def encode(processor, example, max_side, device):
    image = transformer_ocr.to_pil(cv2.imread(example["image"]), max_side)
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": transformer_ocr.PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": example["text"]}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt")
    ids = inputs["input_ids"][0].tolist()
    tokenizer = processor.tokenizer
    start = subsequence(ids, tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    if start < 0:
        raise RuntimeError("Could not find the assistant turn in the chat template.")
    start += len(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    think_end = subsequence(ids[:start + 12], tokenizer.encode("</think>\n\n", add_special_tokens=False), start)
    if think_end >= 0:
        start = think_end + len(tokenizer.encode("</think>\n\n", add_special_tokens=False))
    inputs = inputs.to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(transformer_ocr.compute_dtype())
    return inputs, start


def answer_loss(model, inputs, start, chunk=256):
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    ids = inputs["input_ids"][0]
    keep = ids.shape[0] - start + 1
    try:
        logits = model(**inputs, logits_to_keep=keep).logits[0, :-1]
    except TypeError:
        logits = model(**inputs).logits[0, start - 1:-1]
    targets = ids[start:]

    def piece(x, y):
        return F.cross_entropy(x.float(), y, reduction="sum")

    total = sum(checkpoint(piece, logits[i:i + chunk], targets[i:i + chunk], use_reentrant=False)
                for i in range(0, targets.shape[0], chunk))
    return total / targets.shape[0]


def read_page(processor, model, path, max_side, max_new_tokens=1024):
    import torch
    image = transformer_ocr.to_pil(cv2.imread(path), max_side)
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": transformer_ocr.PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(transformer_ocr.compute_dtype())
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    text = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return transformer_ocr.ocr.fix_romanian_diacritics(transformer_ocr.strip_markdown(text))


def validate(processor, model, examples, max_side):
    model.eval()
    model.config.use_cache = True
    scores = [ev.cer(e["text"], read_page(processor, model, e["image"], max_side)) for e in examples]
    model.config.use_cache = False
    model.train()
    return sum(scores) / len(scores) if scores else float("nan")


def log(row):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning of Qwen3-VL-2B for Romanian OCR.")
    parser.add_argument("--data", default=SYNTHETIC, help="folder made by synthetic_data.py")
    parser.add_argument("--no-real", action="store_true", help="do not use the labelled real photos")
    parser.add_argument("--real-repeat", type=int, default=3, help="real photos are few: show each N times per epoch")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--accum", type=int, default=8, help="gradient accumulation (effective batch size)")
    parser.add_argument("--max-side", type=int, default=0,
                        help=f"image size (0 = auto: {transformer_ocr.MAX_SIDE}, or 1024 on GPUs under 6 GB)")
    parser.add_argument("--low-memory", action="store_true",
                        help="for 4 GB GPUs (automatic under 6 GB): 1024 px images, 8-bit paged optimizer")
    parser.add_argument("--max-train", type=int, default=0, help="use at most N synthetic training pages (0 = all)")
    parser.add_argument("--val-pages", type=int, default=20, help="pages read at each validation")
    parser.add_argument("--evals-per-epoch", type=int, default=1)
    parser.add_argument("--out", default=transformer_ocr.ADAPTER_DIR)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from transformers import get_cosine_schedule_with_warmup

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    memory = transformer_ocr.gpu_memory_gb()
    if 0 < memory < transformer_ocr.SMALL_GPU_GB:
        args.low_memory = True
    if not args.max_side:
        args.max_side = 1024 if args.low_memory else transformer_ocr.MAX_SIDE
    if memory:
        print(f"GPU: {torch.cuda.get_device_name(0)}, {memory:.1f} GB"
              + (" -> low-memory mode" if args.low_memory else "") + f"; images: {args.max_side} px; "
              f"{'bf16' if transformer_ocr.compute_dtype() == torch.bfloat16 else 'fp16'}")
    train = synthetic_examples(args.data, "train")
    if args.max_train:
        train = rng.sample(train, min(args.max_train, len(train)))
    val = synthetic_examples(args.data, "val")
    real = [] if args.no_real else real_examples("train")
    train += real * args.real_repeat
    if not train:
        raise SystemExit(f"No training data: run  python synthetic_data.py  first (expected {args.data}).")
    val = rng.sample(val, min(args.val_pages, len(val)))
    print(f"Training pages: {len(train) - len(real) * args.real_repeat} synthetic + {len(real)} real "
          f"(x{args.real_repeat}); validation: {len(val)} synthetic pages")

    processor, model = load_for_training(args.rank, args.dropout)
    device = model.device
    params = [p for p in model.parameters() if p.requires_grad]
    if args.low_memory:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = max(1, math.ceil(len(train) * args.epochs / args.accum))
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.05 * total_steps)), total_steps)
    eval_every = max(1, total_steps // max(1, round(args.epochs * args.evals_per_epoch)))

    best = float("inf")
    step, seen, running, failures, started = 0, 0, 0.0, 0, time.time()
    order = []
    model.train()
    optimizer.zero_grad()
    while step < total_steps:
        if not order:
            order = train[:]
            rng.shuffle(order)
        example = order.pop()
        try:
            inputs, start = encode(processor, example, args.max_side, device)
            loss = answer_loss(model, inputs, start) / args.accum
            loss.backward()
            del inputs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            failures += 1
            print(f"  out of GPU memory on {os.path.basename(example['image'])}: skipped "
                  f"(if this happens often, use a smaller --max-side, e.g. {args.max_side - 128})")
            if failures >= 10:
                raise SystemExit(f"10 pages in a row did not fit in GPU memory: run again with "
                                 f"--max-side {args.max_side - 128}")
            continue
        failures = 0
        running += loss.item()
        seen += 1
        if seen % args.accum:
            continue

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        elapsed = time.time() - started
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"step {step}/{total_steps}  loss {running:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  "
              f"VRAM peak {peak:.1f} GB  {elapsed / 60:.1f} min (left ~{elapsed / step * (total_steps - step) / 60:.0f} min)")
        log({"step": step, "loss": running, "lr": scheduler.get_last_lr()[0], "minutes": elapsed / 60,
             "vram_peak_gb": peak})
        if args.low_memory:
            torch.cuda.empty_cache()
        running = 0.0

        if step % eval_every == 0 or step == total_steps:
            val_cer = validate(processor, model, val, args.max_side)
            print(f"  validation CER on {len(val)} synthetic pages: {100 * val_cer:.2f}%")
            log({"step": step, "val_cer": val_cer})
            if not val or val_cer <= best:
                best = val_cer if val else best
                model.save_pretrained(args.out)
                with open(os.path.join(args.out, "training_info.json"), "w", encoding="utf-8") as f:
                    json.dump({**vars(args), "step": step, "val_cer": val_cer,
                               "synthetic_pages": len(train) - len(real) * args.real_repeat,
                               "real_photos": [e["name"] for e in real], "base_model": transformer_ocr.MODEL_ID},
                              f, indent=1, ensure_ascii=False)
                print(f"  saved (best so far) -> {args.out}")

    print(f"Done in {(time.time() - started) / 60:.0f} min. Best validation CER: {100 * best:.2f}%")
    print("The application uses the adapter automatically (switch 'Romanian LoRA' in the Transformer options).")
    print("Compare with the base model:  python experiment_qlora.py")


if __name__ == "__main__":
    main()
