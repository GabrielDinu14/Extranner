import argparse
import glob
import json
import os
import time

import cv2

import evaluate as ev
import ocr
import page_detection

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(HERE, "test_data", "RealPhotos")
LABELS = os.path.join(HERE, "ground_truth", "real")
RESULTS = os.path.join(HERE, "results")
ENGINES = ("tesseract", "transformer", "alexnet")


def photos(folder):
    return sorted(f for ext in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(folder, f"*.{ext}")))


def labelled_photos(folder=PHOTOS):
    files = {os.path.splitext(os.path.basename(p))[0]: p for p in photos(folder)}
    result = {}
    for label in sorted(glob.glob(os.path.join(LABELS, "*.txt"))):
        name = os.path.splitext(os.path.basename(label))[0]
        if not label.endswith(".draft.txt") and name in files:
            with open(label, encoding="utf-8") as f:
                result[name] = (files[name], f.read())
    return result


def real_split(names, test_every=3):
    everything = [os.path.splitext(os.path.basename(p))[0] for p in photos(PHOTOS)] or sorted(names)
    position = {name: i for i, name in enumerate(everything)}
    test = {n for n in names if position.get(n, 0) % test_every == test_every - 1}
    return sorted(set(names) - test), sorted(test)


def read_text(image, engine, lang):
    if engine == "transformer":
        import transformer_ocr
        return transformer_ocr.extract_text(image)
    if engine == "alexnet":
        import feedback
        import hybrid_ocr
        return hybrid_ocr.extract_text(image, lang, "Auto", hints=feedback.vocabulary())[0]
    return ocr.extract_text_auto(image, lang)[0]


def detected_page(image):
    page = page_detection.process_image(image)["page"]
    return page if page is not None else image


def make_drafts(args):
    os.makedirs(LABELS, exist_ok=True)
    files = photos(args.folder)
    made = skipped = 0
    for i, path in enumerate(files, start=1):
        name = os.path.splitext(os.path.basename(path))[0]
        draft = os.path.join(LABELS, name + ".draft.txt")
        label = os.path.join(LABELS, name + ".txt")
        if os.path.exists(label) or (os.path.exists(draft) and not args.force):
            skipped += 1
            print(f"[{i}/{len(files)}] {name}: already has a {'label' if os.path.exists(label) else 'draft'}, skipped")
            continue

        started = time.perf_counter()
        page = detected_page(cv2.imread(path))
        text = read_text(page, args.engine, args.lang)
        with open(draft, "w", encoding="utf-8") as f:
            f.write(ocr.fix_romanian_diacritics(text).strip() + "\n")
        small, _ = page_detection.shrink(page, 2000)
        cv2.imwrite(os.path.join(LABELS, name + "_page.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        made += 1
        print(f"[{i}/{len(files)}] {name}: draft saved ({len(text.split())} words, "
              f"{time.perf_counter() - started:.1f} s)")

    print(f"\n{made} draft(s) written, {skipped} skipped, in {LABELS}")
    print("Next: correct each <photo>.draft.txt by hand (see RULES.md) and save it as <photo>.txt")


def evaluate_labels(args):
    files = {os.path.splitext(os.path.basename(p))[0]: p for p in photos(args.folder)}
    labels = sorted(f for f in glob.glob(os.path.join(LABELS, "*.txt")) if not f.endswith(".draft.txt"))
    if not labels:
        print(f"No labels yet: correct the drafts in {LABELS} and save them as <photo>.txt")
        return

    rows = []
    for label in labels:
        name = os.path.splitext(os.path.basename(label))[0]
        if name not in files:
            print(f"{name}: no photo with this name in {args.folder}, skipped")
            continue
        with open(label, encoding="utf-8") as f:
            ref = f.read()
        image = cv2.imread(files[name])
        row = {"photo": name, "ref_chars": len(ev.normalize(ref)), "reference": ref}
        for variant, picture in (("whole_photo", lambda: image), ("detected_page", lambda: detected_page(image))):
            started = time.perf_counter()
            hyp = read_text(picture(), args.engine, args.lang)
            row[variant] = {"cer": ev.cer(ref, hyp), "wer": ev.wer(ref, hyp),
                            "cer_no_diacritics": ev.cer(ev.strip_diacritics(ref), ev.strip_diacritics(hyp)),
                            "time_s": time.perf_counter() - started, "text": hyp}
        rows.append(row)
        print(f"{name}: whole photo CER={row['whole_photo']['cer']:.3f}  "
              f"detected page CER={row['detected_page']['cer']:.3f}")

    os.makedirs(RESULTS, exist_ok=True)
    stem = os.path.join(RESULTS, f"real_photos_{args.engine}_{args.lang.replace('+', '_')}")
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump({"engine": args.engine, "lang": args.lang, "photos": rows}, f, indent=1)
    write_report(rows, args, stem + ".md")
    print(f"Saved: {stem}.json and .md")


def write_report(rows, args, path):
    def mean(variant, key):
        return sum(r[variant][key] for r in rows) / len(rows)

    lines = [f"# Real photos: OCR error ({args.engine}, {args.lang}, {len(rows)} labelled photos)", "",
             "| | Whole photo | Detected page |", "|---|---|---|"]
    for key, title in (("cer", "CER"), ("wer", "WER"), ("cer_no_diacritics", "CER without diacritics")):
        lines.append(f"| {title} (mean) | {100 * mean('whole_photo', key):.1f}% | "
                     f"{100 * mean('detected_page', key):.1f}% |")
    lines.append(f"| Time / photo | {mean('whole_photo', 'time_s'):.1f} s | {mean('detected_page', 'time_s'):.1f} s |")
    lines += ["", "| Photo | CER whole photo | CER detected page |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['photo']} | {100 * r['whole_photo']['cer']:.1f}% | {100 * r['detected_page']['cer']:.1f}% |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Labels (reference texts) for the real photos.")
    parser.add_argument("mode", choices=("drafts", "evaluate"))
    parser.add_argument("--engine", choices=ENGINES, default="tesseract")
    parser.add_argument("--lang", default="ron+eng", help="Tesseract languages (also used by alexnet)")
    parser.add_argument("--folder", default=PHOTOS, help="folder with the photos")
    parser.add_argument("--force", action="store_true", help="redo existing drafts (labels are never touched)")
    args = parser.parse_args()
    if args.engine != "transformer":
        try:
            ocr.check_language(args.lang)
        except RuntimeError as error:
            raise SystemExit(str(error))

    make_drafts(args) if args.mode == "drafts" else evaluate_labels(args)


if __name__ == "__main__":
    main()
