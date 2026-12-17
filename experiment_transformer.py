import argparse
import json
import os
import time

import cv2

import evaluate as ev
import ocr
import page_detection
import transformer_ocr

IMAGES = {
    "scanned_page": ("clean", False),
    "ocr2_english_invoice": ("clean", False),
    "ocr1_romanian_diacritics": ("romanian", False),
    "ocr3_small_text": ("small text", False),
    "ocr4_uneven_lighting": ("uneven light", False),
    "ocr5_noise": ("noise", False),
    "document_photo": ("photo", True),
    "ocr6_unprocessed_photo": ("photo", True),
    "det1_clear": ("photo", True),
    "det2_tilted": ("photo", True),
    "det3_light_background": ("photo", True),
    "det4_cluttered_background": ("photo", True),
    "det5_shadow": ("photo", True),
    "det6_cut_corner": ("photo", True),
}


def load_input(name, is_photo):
    image = cv2.imread(ev.find(name))
    if is_photo:
        page = page_detection.process_image(image)["page"]  # only the main page, straightened
        if page is not None:
            return page
    return image


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ron+eng", help="Tesseract language")
    parser.add_argument("--images", nargs="+", default=list(IMAGES))
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved JSON")
    args = parser.parse_args()

    if args.report_only:
        with open(os.path.join(ev.RESULTS, "transformer_vs_tesseract.json"), encoding="utf-8") as f:
            write_report(json.load(f))
        return

    systems = {
        "Tesseract + Auto": lambda img: ocr.extract_text_auto(img, args.lang)[0],
        "Transformer (Qwen3-VL-2B)": transformer_ocr.extract_text,
    }
    transformer_ocr.use_adapter = False
    transformer_ocr.load_model()

    rows = []
    for name in args.images:
        group, is_photo = IMAGES[name]
        image = load_input(name, is_photo)
        ref = ev.read_gt(name)
        for system, run in systems.items():
            start = time.perf_counter()
            hyp = run(image)
            elapsed = time.perf_counter() - start
            row = {"image": name, "type": group, "system": system,
                   "cer": ev.cer(ref, hyp), "wer": ev.wer(ref, hyp),
                   "cer_no_diacritics": ev.cer(ev.strip_diacritics(ref), ev.strip_diacritics(hyp)),
                   "time_s": elapsed, "text": hyp}
            rows.append(row)
            print(f"{name:27s} {system:26s} CER={row['cer']:.3f} WER={row['wer']:.3f} "
                  f"CER(no diacr.)={row['cer_no_diacritics']:.3f} {elapsed:.1f}s", flush=True)

    os.makedirs(ev.RESULTS, exist_ok=True)
    with open(os.path.join(ev.RESULTS, "transformer_vs_tesseract.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)

    write_report(rows)


def pct(value):
    return f"{100 * value:.1f}%"


def write_report(rows):
    systems = list(dict.fromkeys(r["system"] for r in rows))
    images = list(dict.fromkeys(r["image"] for r in rows))
    a, b = systems
    get = {(r["image"], r["system"]): r for r in rows}

    out = ["# Tesseract vs Transformer", "",
           "CER = percentage of characters read wrong (lower is better).", "",
           f"| | {a} | {b} |", "|---|---|---|"]
    for label, key, fmt in [("Average CER", "cer", pct),
                            ("Average CER without diacritics", "cer_no_diacritics", pct),
                            ("Time per page", "time_s", lambda v: f"{v:.1f} s")]:
        out.append(f"| {label} | " + " | ".join(
            fmt(mean(r[key] for r in rows if r["system"] == s)) for s in systems) + " |")

    wins = {s: 0 for s in systems}
    table = []
    for name in images:
        ca, cb = get[(name, a)]["cer"], get[(name, b)]["cer"]
        winner = "tie" if abs(ca - cb) < 0.001 else (a if ca < cb else b)
        if winner in wins:
            wins[winner] += 1
        table.append(f"| {name} | {pct(ca)} | {pct(cb)} | {winner} |")

    out += ["", "## Per image", "", f"| Image | {a} | {b} | Better |", "|---|---|---|---|"] + table
    out += ["", f"Wins: {a} {wins[a]}, {b} {wins[b]}, ties {len(images) - sum(wins.values())}."]

    path = os.path.join(ev.RESULTS, "transformer_vs_tesseract.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("Saved:", path)


if __name__ == "__main__":
    main()
