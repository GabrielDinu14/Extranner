import argparse
import json
import os
import time
from collections import defaultdict

import cv2

import evaluate as ev
import ocr
import transformer_ocr

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(ev.RESULTS, "qlora.json")
MD_PATH = os.path.join(ev.RESULTS, "qlora.md")
TESSERACT, BASE, LORA = "Tesseract + Auto", "Qwen3-VL-2B", "Qwen3-VL-2B + LoRA RO"


def synthetic_set(limit):
    import qlora_train
    folder = qlora_train.SYNTHETIC
    kinds = {}
    manifest = os.path.join(folder, "manifest.jsonl")
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as f:
            kinds = {os.path.join(folder, r["image"]): r["kind"] for r in map(json.loads, f) if r.get("kind")}
    examples = qlora_train.synthetic_examples(folder, "test")[:limit or None]
    return [{"name": os.path.basename(e["image"]), "kind": kinds.get(e["image"], "synthetic"),
             "image": cv2.imread(e["image"]), "text": e["text"]} for e in examples]


def project_set():
    import experiment_transformer as et
    return [{"name": name, "kind": kind, "image": et.load_input(name, is_photo), "text": ev.read_gt(name)}
            for name, (kind, is_photo) in et.IMAGES.items()]


def real_set(adapter):
    """Every labelled real photo the adapter was NOT trained on. If it was trained only on synthetic pages
    (qlora_train.py --no-real), all labelled photos are test photos; otherwise the fixed test split."""
    import qlora_train
    import real_labels
    used = set(training_info(adapter).get("real_photos", []))
    labelled = real_labels.labelled_photos()
    names = [n for n in labelled if n not in used] if not used else \
        [n for n in real_labels.real_split(list(labelled))[1] if n not in used]
    return [{"name": n, "kind": "real photo", "image": cv2.imread(qlora_train.real_page_path(n, labelled[n][0])),
             "text": labelled[n][1].strip()} for n in sorted(names)]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["synthetic", "project", "real"],
                        choices=["synthetic", "project", "real"])
    parser.add_argument("--synthetic-pages", type=int, default=60, help="0 = the whole synthetic test split")
    parser.add_argument("--precision", default="auto", choices=("auto",) + transformer_ocr.PRECISIONS,
                        help="auto: 4-bit on GPUs under 6 GB, else bf16")
    parser.add_argument("--lang", default="ron+eng", help="Tesseract languages")
    parser.add_argument("--adapter", default=transformer_ocr.ADAPTER_DIR, help="folder of the LoRA adapter")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if args.report_only:
        with open(JSON_PATH, encoding="utf-8") as f:
            write_report(json.load(f))
        return
    if args.precision == "auto":
        args.precision = transformer_ocr.recommended_precision()
        print(f"Transformer precision: {args.precision}")
    if not transformer_ocr.adapter_available(args.adapter):
        raise SystemExit(f"No adapter in {args.adapter}: train it first with  python qlora_train.py")
    ocr.check_language(args.lang)

    loaders = {"synthetic": lambda: synthetic_set(args.synthetic_pages), "project": project_set,
               "real": lambda: real_set(args.adapter)}
    sets = {}
    for name in args.sets:
        sets[name] = loaders[name]()
        print(f"{name}: {len(sets[name])} page(s)")
    sets = {k: v for k, v in sets.items() if v}
    if not sets:
        raise SystemExit("No test pages (synthetic: run synthetic_data.py; real: label photos with real_labels.py).")

    systems = {
        TESSERACT: (lambda img: ocr.extract_text_auto(img, args.lang)[0], None),
        BASE: (lambda img: transformer_ocr.extract_text(img, precision=args.precision, adapter=False), False),
        LORA: (lambda img: transformer_ocr.extract_text(img, precision=args.precision, adapter=args.adapter),
               args.adapter),
    }
    rows = []
    for system, (run, adapter) in systems.items():  # one system at a time: each model is loaded only once
        if adapter is not None:
            transformer_ocr.load_model(args.precision, adapter)  # loading time is not counted
        for set_name, examples in sets.items():
            for e in examples:
                started = time.perf_counter()
                hyp = run(e["image"])
                elapsed = time.perf_counter() - started
                rows.append({"set": set_name, "page": e["name"], "kind": e["kind"], "system": system,
                             "cer": ev.cer(e["text"], hyp), "wer": ev.wer(e["text"], hyp),
                             "cer_no_diacritics": ev.cer(ev.strip_diacritics(e["text"]), ev.strip_diacritics(hyp)),
                             "time_s": elapsed, "text": hyp, "reference": e["text"]})
                print(f"[{system}] {set_name}/{e['name']}: CER {100 * rows[-1]['cer']:.1f}%")

    data = {"precision": args.precision, "lang": args.lang, "adapter": os.path.relpath(args.adapter, HERE),
            "training": training_info(args.adapter), "rows": rows}
    os.makedirs(ev.RESULTS, exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    write_report(data)


def training_info(adapter):
    path = os.path.join(adapter, "training_info.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def write_report(data):
    rows = data["rows"]
    systems = list(dict.fromkeys(r["system"] for r in rows))
    pct = lambda v: "–" if v != v else f"{100 * v:.1f}%"
    out = ["# QLoRA experiment: Tesseract vs Qwen3-VL-2B vs Qwen3-VL-2B + Romanian LoRA", ""]
    info = data.get("training") or {}
    if info:
        out += [f"Adapter: rank {info.get('rank')}, {info.get('epochs')} epoch(s), lr {info.get('lr')}, "
                f"{info.get('synthetic_pages')} synthetic pages + {len(info.get('real_photos', []))} real photos; "
                f"validation CER {pct(info.get('val_cer', float('nan')))}. Transformer precision: {data['precision']}.", ""]

    for set_name in dict.fromkeys(r["set"] for r in rows):
        part = [r for r in rows if r["set"] == set_name]
        pages = len({r["page"] for r in part})
        out += [f"## {set_name} ({pages} pages)", "", "| | " + " | ".join(systems) + " |",
                "|---|" + "---|" * len(systems)]
        for key, title in (("cer", "CER"), ("wer", "WER"), ("cer_no_diacritics", "CER without diacritics")):
            out.append(f"| {title} | " + " | ".join(pct(mean(r[key] for r in part if r["system"] == s))
                                                   for s in systems) + " |")
        out.append("| Time / page | " + " | ".join(f"{mean(r['time_s'] for r in part if r['system'] == s):.1f} s"
                                                 for s in systems) + " |")
        kinds = list(dict.fromkeys(r["kind"] for r in part))
        if len(kinds) > 1:
            out += ["", "CER per page kind:", "", "| Kind | " + " | ".join(systems) + " |",
                    "|---|" + "---|" * len(systems)]
            for kind in kinds:
                out.append(f"| {kind} | " + " | ".join(
                    pct(mean(r["cer"] for r in part if r["system"] == s and r["kind"] == kind)) for s in systems) + " |")
        out.append("")

    wins = defaultdict(int)
    for (set_name, page), group in _group(rows).items():
        if BASE in group and LORA in group:
            wins["better" if group[LORA] < group[BASE] - 1e-9 else "worse" if group[LORA] > group[BASE] + 1e-9 else "same"] += 1
    if wins:
        out += [f"LoRA vs base, page by page: better on {wins['better']}, worse on {wins['worse']}, "
                f"same on {wins['same']}.", ""]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print(f"Saved: {JSON_PATH} and {MD_PATH}")


def _group(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["set"], r["page"])][r["system"]] = r["cer"]
    return groups


if __name__ == "__main__":
    main()