import argparse
import json
import os
import time

import cv2
import numpy as np

import evaluate as ev
import ocr
import page_detection as pd
import real_labels

JSON_PATH = os.path.join(ev.RESULTS, "detection_compare.json")
MD_PATH = os.path.join(ev.RESULTS, "detection_compare.md")
FIGURES = os.path.join(ev.RESULTS, "figures")
VARIANTS = ("whole photo", "classic (Canny + contour)", "text layout (current)")


def classic(image):
    small, ratio = pd.resize(image)
    edges = pd.detect_edges(pd.apply_gaussian_blur(pd.to_grayscale(small)))
    candidates = pd.find_candidate_contours(edges)
    if not candidates:
        return None, None
    corners = pd.find_page_corners(candidates[0]) / ratio
    return pd.warp_page(image, corners), corners


def thumb(image, height=360):
    image = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = height / image.shape[0]
    return cv2.resize(image, (max(1, int(image.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)


def example_sheet(examples, path):
    rows = []
    for photo, corners, classic_page, layout_page in examples:
        shown = photo.copy()
        if corners is not None:
            cv2.polylines(shown, [np.int32(corners)], True, (0, 0, 255), max(3, photo.shape[1] // 300))
        cells = [thumb(shown), thumb(classic_page if classic_page is not None else np.full((360, 270, 3), 235, np.uint8)),
                 thumb(layout_page)]
        row = np.full((380, sum(c.shape[1] for c in cells) + 40, 3), 255, np.uint8)
        x = 10
        for c in cells:
            row[10:10 + c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1] + 10
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    header = np.full((40, width, 3), 255, np.uint8)
    for i, text in enumerate(("photo (red: classic contour)", "classic detection", "text layout (current)")):
        cv2.putText(header, text, (10 + i * width // 3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack([header] + rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ron+eng")
    parser.add_argument("--folder", default=real_labels.PHOTOS)
    parser.add_argument("--examples", type=int, default=6, help="photos in the example sheet")
    args = parser.parse_args()
    ocr.check_language(args.lang)

    photos = real_labels.photos(args.folder)
    labelled = real_labels.labelled_photos(args.folder)
    stats, rows, examples = [], [], []
    pick = set(np.linspace(0, len(photos) - 1, min(args.examples, len(photos))).round().astype(int)) if photos else set()
    for i, path in enumerate(photos):
        name = os.path.splitext(os.path.basename(path))[0]
        photo = cv2.imread(path)
        started = time.perf_counter()
        classic_page, corners = classic(photo)
        t_classic = time.perf_counter() - started
        started = time.perf_counter()
        result = pd.process_image(photo)
        t_layout = time.perf_counter() - started
        layout_page = result["page"] if result["page"] is not None else photo
        stats.append({"photo": name, "classic_found": classic_page is not None,
                      "classic_good_quad": bool(corners is not None and pd.is_good_quad(corners, photo.shape)),
                      "layout_found": result["page"] is not None, "pages_kept": result["pages"],
                      "pieces_dropped": result["pieces"], "rotation": result["rotation"],
                      "straightened": bool(result["straightened"]), "time_classic_s": t_classic,
                      "time_layout_s": t_layout})
        if i in pick:
            examples.append((photo, corners, classic_page, layout_page))

        if name in labelled:
            ref = labelled[name][1]
            inputs = {VARIANTS[0]: photo, VARIANTS[1]: classic_page if classic_page is not None else photo,
                      VARIANTS[2]: layout_page}
            for variant, image in inputs.items():
                hyp = ocr.extract_text_auto(image, args.lang)[0]
                rows.append({"photo": name, "variant": variant, "cer": ev.cer(ref, hyp), "wer": ev.wer(ref, hyp),
                             "cer_no_diacritics": ev.cer(ev.strip_diacritics(ref), ev.strip_diacritics(hyp))})
        print(f"[{i + 1}/{len(photos)}] {name}: classic {'found' if classic_page is not None else '-'}, "
              f"layout {result['pages']} page(s), {result['pieces']} piece(s) dropped"
              + ("  + OCR" if name in labelled else ""))

    os.makedirs(ev.RESULTS, exist_ok=True)
    data = {"lang": args.lang, "photos": stats, "ocr": rows}
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    if examples:
        example_sheet(examples, os.path.join(FIGURES, "detection_examples.jpg"))
    write_report(data)


def write_report(data):
    stats, rows = data["photos"], data["ocr"]
    n = len(stats)
    share = lambda key: f"{sum(s[key] for s in stats)}/{n} ({100 * sum(s[key] for s in stats) / max(n, 1):.0f}%)"
    mean = lambda values: sum(values) / len(values) if values else float("nan")
    out = ["# Page detection on the real photos: classic vs text layout", "",
           f"{n} photos. Classic = grayscale, blur, Canny, largest 4-corner contour (Milestone 1). "
           "Text layout = current pipeline.", "",
           "| | Classic | Text layout |", "|---|---|---|",
           f"| Page found | {share('classic_found')} | {share('layout_found')} |",
           f"| Contour is a plausible whole sheet | {share('classic_good_quad')} | – |",
           f"| Photos with pieces of other pages dropped | – | "
           f"{sum(s['pieces_dropped'] > 0 for s in stats)}/{n} |",
           f"| Two-page spreads kept whole | – | {sum(s['pages_kept'] == 2 for s in stats)} |",
           f"| Upside-down / sideways pages turned | – | {sum(s['rotation'] != 0 for s in stats)} |",
           f"| Time / photo | {mean([s['time_classic_s'] for s in stats]):.2f} s | "
           f"{mean([s['time_layout_s'] for s in stats]):.2f} s |", ""]
    if rows:
        photos = len({r["photo"] for r in rows})
        out += [f"## OCR (Tesseract, {data['lang']}) on {photos} labelled photo(s)", "",
                "| | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for key, title in (("cer", "CER"), ("wer", "WER"), ("cer_no_diacritics", "CER without diacritics")):
            out.append(f"| {title} | " + " | ".join(
                f"{100 * mean([r[key] for r in rows if r['variant'] == v]):.1f}%" for v in VARIANTS) + " |")
        out.append("")
    else:
        out += ["OCR part: no labelled photos yet (ground_truth/real/<photo>.txt).", ""]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print(f"Saved: {JSON_PATH}, {MD_PATH}")


if __name__ == "__main__":
    main()
