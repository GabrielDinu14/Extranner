import argparse
import json
import os
import time

import evaluate as ev
import hybrid_ocr
import ocr
import transformer_ocr
from experiment_transformer import IMAGES, load_input, mean, pct

TESSERACT = "Tesseract + Auto"
ALEXNET = "AlexNet"
TRANSFORMER = "Transformer (full page)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ron+eng", help="Tesseract language")
    parser.add_argument("--images", nargs="+", default=list(IMAGES))
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved JSON")
    args = parser.parse_args()

    path = os.path.join(ev.RESULTS, "alexnet.json")
    if args.report_only:
        with open(path, encoding="utf-8") as f:
            write_report(json.load(f))
        return

    transformer_ocr.use_adapter = False  # this experiment measures the base model (LoRA: experiment_qlora.py)
    precision = hybrid_ocr.PRECISION or transformer_ocr.recommended_precision()
    transformer_ocr.load_model(precision)  # load once, so loading time is not counted

    rows = []
    for name in args.images:
        image = load_input(name, IMAGES[name][1])
        ref = ev.read_gt(name)

        start = time.perf_counter()
        tess = ocr.extract_text_auto(image, args.lang)[0]
        tess_time = time.perf_counter() - start

        start = time.perf_counter()
        text, _, _, words, pieces = hybrid_ocr.extract_text(image, args.lang)
        alex_time = time.perf_counter() - start

        changes = [{"from": w["tesseract_text"], "to": w["text"]} for w in words if w["status"] == "corrected"]
        for system, hyp, elapsed in [(TESSERACT, tess, tess_time), (ALEXNET, text, alex_time)]:
            row = {"image": name, "system": system, "cer": ev.cer(ref, hyp), "wer": ev.wer(ref, hyp),
                   "time_s": elapsed, "text": hyp}
            if system == ALEXNET:
                row.update(pieces=pieces, corrections=changes,
                           verified=sum(w["status"] == "verified" for w in words),
                           still_uncertain=sum(w["uncertain"] for w in words))
            rows.append(row)
        print(f"{name:27s} Tesseract CER={rows[-2]['cer']:.3f}  AlexNet CER={rows[-1]['cer']:.3f} "
              f"({pieces} pieces, {len(changes)} corrected, {alex_time:.1f}s)", flush=True)
        for change in changes:
            print(f"    {change['from']!r} -> {change['to']!r}")

    os.makedirs(ev.RESULTS, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    write_report(rows)


def write_report(rows):
    transformer = {}
    old = os.path.join(ev.RESULTS, "transformer_vs_tesseract.json")
    if os.path.exists(old):
        with open(old, encoding="utf-8") as f:
            transformer = {r["image"]: r for r in json.load(f) if r["system"].startswith("Transformer")}

    images = list(dict.fromkeys(r["image"] for r in rows))
    get = {(r["image"], r["system"]): r for r in rows}
    alex = [get[(n, ALEXNET)] for n in images]

    def avg(system, key):
        return mean(get[(n, system)][key] for n in images)

    out = ["# AlexNet vs Tesseract vs Transformer", "",
           "AlexNet = Tesseract + Auto for the whole page; the transformer (Qwen3-VL-2B, "
           f"{hybrid_ocr.PRECISION or transformer_ocr.recommended_precision()}, GPU) re-reads only small pieces around the words Tesseract may have wrong: "
           f"below {hybrid_ocr.explain.UNCERTAIN_CONF}% confidence it may correct them freely, "
           f"at {hybrid_ocr.explain.UNCERTAIN_CONF}-{hybrid_ocr.BORDERLINE_CONF}% only capitalization "
           "and added diacritics.", "",
           "CER = percentage of characters read wrong (lower is better).", "",
           f"| | {TESSERACT} | {ALEXNET} | {TRANSFORMER} |", "|---|---|---|---|",
           f"| Average CER | {pct(avg(TESSERACT, 'cer'))} | {pct(avg(ALEXNET, 'cer'))} | "
           f"{pct(mean(transformer[n]['cer'] for n in images if n in transformer))} |",
           f"| Average WER | {pct(avg(TESSERACT, 'wer'))} | {pct(avg(ALEXNET, 'wer'))} | "
           f"{pct(mean(transformer[n]['wer'] for n in images if n in transformer))} |",
           f"| Time per page | {avg(TESSERACT, 'time_s'):.1f} s | {avg(ALEXNET, 'time_s'):.1f} s (GPU) | "
           f"{mean(transformer[n]['time_s'] for n in images if n in transformer):.0f} s |",
           "", f"Pieces re-read: {sum(r['pieces'] for r in alex)}, words corrected: "
           f"{sum(len(r['corrections']) for r in alex)}, verified: {sum(r['verified'] for r in alex)}.",
           "", "## Per image", "", f"| Image | {TESSERACT} | {ALEXNET} | {TRANSFORMER} | Corrections |",
           "|---|---|---|---|---|"]
    for name in images:
        r = get[(name, ALEXNET)]
        full = pct(transformer[name]["cer"]) if name in transformer else "–"
        fixes = ", ".join(f'{c["from"]} → {c["to"]}' for c in r["corrections"][:6]) or "–"
        if len(r["corrections"]) > 6:
            fixes += f" (+{len(r['corrections']) - 6})"
        out.append(f"| {name} | {pct(get[(name, TESSERACT)]['cer'])} | {pct(r['cer'])} | {full} | {fixes} |")

    path = os.path.join(ev.RESULTS, "alexnet.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("Saved:", path)


if __name__ == "__main__":
    main()
