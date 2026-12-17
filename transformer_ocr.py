import gc
import os

import cv2
from PIL import Image

import ocr

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
PRECISIONS = ("4-bit", "8-bit", "bf16")
SMALL_GPU_GB = 6
DEFAULT_PRECISION = None
MAX_SIDE = 1280
PROMPT = ("Transcribe all the text in this image exactly as it is written, keeping the original "
          "language, diacritics, capitalization and line breaks. Output only the plain text, "
          "without any comments or Markdown formatting.")


ADAPTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "qwen3vl_ro_lora")
use_adapter = True

_loaded = {}


def gpu_memory_gb():
    import torch
    return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if torch.cuda.is_available() else 0.0


def recommended_precision():
    memory = gpu_memory_gb()
    return "4-bit" if 0 < memory < SMALL_GPU_GB else "bf16"


def compute_dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def four_bit_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=compute_dtype(), llm_int8_skip_modules=["visual", "lm_head"])


def adapter_available(path=ADAPTER_DIR):
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def resolve_adapter(adapter=None):
    if adapter is None:
        adapter = use_adapter
    if adapter is True:
        adapter = ADAPTER_DIR
    return adapter if adapter and adapter_available(adapter) else None


def load_model(precision=DEFAULT_PRECISION, adapter=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging

    if not torch.cuda.is_available():
        precision = "fp32"  # CPU: one option only
    elif precision is None:
        precision = recommended_precision()
    adapter = resolve_adapter(adapter)
    if _loaded.get("key") == (precision, adapter):
        return _loaded["processor"], _loaded["model"]

    _loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    torch.set_grad_enabled(False)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if torch.cuda.is_available():
        options = {"dtype": compute_dtype()}
        if precision == "4-bit":
            options["quantization_config"] = four_bit_config()
        elif precision == "8-bit":
            from transformers import BitsAndBytesConfig
            options = {"dtype": torch.float16,
                       "quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, device_map="cuda", **options,
                                                            use_kernels=False).eval()  # hub kernels need Triton (not on Windows)
    else:
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float32).eval()

    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
        if precision in ("bf16", "fp32"):
            model = model.merge_and_unload().eval()

    _loaded.update(key=(precision, adapter), processor=processor, model=model)
    return processor, model


def to_pil(image, max_side=MAX_SIDE):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    pil = Image.fromarray(image)
    scale = max_side / max(pil.size)
    if scale < 1:
        pil = pil.resize((round(pil.width * scale), round(pil.height * scale)), Image.LANCZOS)

    return pil


def strip_markdown(text):
    lines = text.strip().strip("`").splitlines()
    if lines and lines[0].strip().lower() in ("text", "plaintext", "markdown"):
        lines = lines[1:]
    return "\n".join(line.lstrip("#").strip().replace("**", "") if line.lstrip().startswith("#") or "**" in line
                     else line for line in lines).strip()


LINE_PROMPT = "Transcribe this text exactly, with diacritics. Output only the text."
LINE_HEIGHT = 64


def line_to_pil(image):
    pil = to_pil(image, max_side=10_000)
    if pil.height < LINE_HEIGHT:
        scale = min(LINE_HEIGHT / pil.height, 3.0)
        pil = pil.resize((round(pil.width * scale), round(pil.height * scale)), Image.LANCZOS)
    return pil


def read_lines(images, batch_size=4, max_new_tokens=96, precision=DEFAULT_PRECISION, hints=None, adapter=None):
    processor, model = load_model(precision, adapter)
    prompt = LINE_PROMPT
    if hints:
        prompt += " Words that may appear (only if you see them): " + ", ".join(hints) + "."
    processor.tokenizer.padding_side = "left"
    texts = []

    for start in range(0, len(images), batch_size):
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": line_to_pil(image)},
            {"type": "text", "text": prompt},
        ]}] for image in images[start:start + batch_size]]
        inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt", padding=True).to(model.device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        decoded = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        texts += [ocr.fix_romanian_diacritics(strip_markdown(text)).replace("\n", " ") for text in decoded]

    return texts


def extract_text(image, max_side=MAX_SIDE, max_new_tokens=1024, precision=DEFAULT_PRECISION, adapter=None):
    processor, model = load_model(precision, adapter)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": to_pil(image, max_side)},
        {"type": "text", "text": PROMPT},
    ]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    return ocr.fix_romanian_diacritics(strip_markdown(text))
