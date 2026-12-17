import argparse
import difflib
import glob
import json
import os

import cv2
import numpy as np

import evaluate as ev

FIGURES = os.path.join(ev.RESULTS, "figures")

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def system_color(name):
    n = name.lower()
    if "lora" in n:
        return AQUA
    if "alexnet" in n:
        return YELLOW
    if "qwen" in n or "transformer" in n:
        return ORANGE
    if "classic" in n:
        return ORANGE
    if "layout" in n or "detected" in n:
        return AQUA
    return BLUE


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 13})
    return plt


def save(fig, name, made):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path, facecolor="white")
    made.append(path)
    import matplotlib.pyplot as plt
    plt.close(fig)


def load(name):
    path = os.path.join(ev.RESULTS, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def grouped_bars(ax, groups, series, values, percent=True, horizontal=False, label_values=True):
    n = len(series)
    width = 0.8 / n
    positions = np.arange(len(groups))
    for i, s in enumerate(series):
        offsets = positions - 0.4 + width * (i + 0.5)
        vals = [100 * v if percent else v for v in values[s]]
        bars = (ax.barh(offsets, vals, height=width * 0.9, color=system_color(s), label=s) if horizontal
                else ax.bar(offsets, vals, width=width * 0.9, color=system_color(s), label=s))
        if label_values:
            for bar, v in zip(bars, vals):
                if v != v:
                    continue
                text = f"{v:.1f}%" if percent else f"{v:.2f}"
                if horizontal:
                    ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, " " + text, va="center",
                            fontsize=8, color=TEXT)
                else:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text, ha="center",
                            va="bottom", fontsize=8, color=TEXT)
    if horizontal:
        ax.set_yticks(positions, groups)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(positions, groups)
        ax.grid(axis="x", visible=False)
    if n > 1:
        ax.legend(loc="best", fontsize=9)

def ocr_engines(plt, made):
    tvt, alex = load("transformer_vs_tesseract.json"), load("alexnet.json")
    rows = (tvt or []) + [r for r in (alex or []) if r["system"] != "Tesseract + Auto" or not tvt]
    if not rows:
        return print("skip OCR engines: no transformer_vs_tesseract.json / alexnet.json")
    systems = list(dict.fromkeys(r["system"] for r in rows))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    metrics = ["CER", "WER"]
    values = {s: [mean(r["cer"] for r in rows if r["system"] == s), mean(r["wer"] for r in rows if r["system"] == s)]
              for s in systems}
    grouped_bars(ax, metrics, systems, values)
    ax.set_ylabel("error (%)")
    ax.set_title(f"OCR engines on the {len({r['image'] for r in rows})} test images (lower is better)")
    save(fig, "ocr_engines.png", made)

    images = list(dict.fromkeys(r["image"] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(images) * len(systems) / 2 + 1.5))
    values = {s: [next((r["cer"] for r in rows if r["system"] == s and r["image"] == i), float("nan"))
                  for i in images] for s in systems}
    grouped_bars(ax, images, systems, values, horizontal=True)
    ax.set_xlabel("CER (%)")
    ax.set_title("CER per test image")
    save(fig, "ocr_per_image.png", made)


def detection_effect(plt, made):
    data = load("results_ron_eng.json") or load("results_eng.json")
    if not data:
        return print("skip detection effect: run evaluate.py")
    photos = data.get("photos") or []
    if photos:
        names = [p["image"] for p in photos]
        variants = {"whole photo": "cer_raw", "detected + straightened page": "cer_warp", "page + Auto preprocessing": "cer_auto"}
        values = {v: [p.get(k, float("nan")) for p in photos] for v, k in variants.items()}
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) * 1.5 + 1.5))
        grouped_bars(ax, names, list(variants), values, horizontal=True)
        for patch, v in zip(ax.patches, sum(([v] * len(names) for v in variants), [])):
            patch.set_color({"whole photo": BLUE, "detected + straightened page": ORANGE,
                             "page + Auto preprocessing": AQUA}[v])
        ax.legend(fontsize=9)
        ax.set_xlabel("CER (%)")
        ax.set_title("Effect of page detection on OCR (photos, Tesseract)")
        save(fig, "detection_effect.png", made)
    det = data.get("detection") or []
    if det:
        names = [d["image"] for d in det]
        fig, ax = plt.subplots(figsize=(8, 4))
        values = {"detected page": [d["iou"] for d in det], "whole frame (baseline)": [d["iou_full_frame"] for d in det]}
        grouped_bars(ax, names, list(values), values, percent=False)
        for patch, v in zip(ax.patches, sum(([v] * len(names) for v in values), [])):
            patch.set_color(AQUA if v == "detected page" else BLUE)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("IoU with the true page")
        ax.tick_params(axis="x", rotation=30)
        ax.set_title("Page detection accuracy (IoU, higher is better)")
        save(fig, "detection_iou.png", made)


def detection_compare(plt, made):
    data = load("detection_compare.json")
    if not data:
        return print("skip classic vs layout: run experiment_detection.py")
    stats = data["photos"]
    n = len(stats)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = ["page found", "plausible whole sheet", "other pages' pieces removed"]
    values = {"classic (Canny + contour)": [mean(s["classic_found"] for s in stats),
                                            mean(s["classic_good_quad"] for s in stats), 0.0],
              "text layout (current)": [mean(s["layout_found"] for s in stats), mean(s["layout_found"] for s in stats),
                                        mean(s["pieces_dropped"] > 0 for s in stats)]}
    grouped_bars(ax, labels, list(values), values)
    ax.set_ylim(0, 115)
    ax.set_ylabel(f"% of the {n} real photos")
    ax.set_title("Page detection on real photos: classic vs text layout")
    save(fig, "detection_classic_vs_layout.png", made)
    rows = data.get("ocr") or []
    if rows:
        variants = list(dict.fromkeys(r["variant"] for r in rows))
        fig, ax = plt.subplots(figsize=(7.5, 4))
        values = {v: [mean(r[k] for r in rows if r["variant"] == v) for k in ("cer", "wer")] for v in variants}
        grouped_bars(ax, ["CER", "WER"], variants, values)
        ax.set_ylabel("error (%)")
        ax.set_title(f"Tesseract on {len({r['photo'] for r in rows})} labelled real photos, by detection method")
        save(fig, "detection_ocr_real.png", made)


def real_photos(plt, made):
    for path in sorted(glob.glob(os.path.join(ev.RESULTS, "real_photos_*.json"))):
        data = load(os.path.basename(path))
        rows = data["photos"]
        if not rows:
            continue
        names = [r["photo"][-6:] for r in rows]
        values = {"whole photo": [r["whole_photo"]["cer"] for r in rows],
                  "detected page": [r["detected_page"]["cer"] for r in rows]}
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(rows) * 1.2 + 1.5))
        grouped_bars(ax, names, list(values), values, horizontal=True)
        ax.set_xlabel("CER (%)")
        ax.set_title(f"Real photos ({data['engine']}): whole photo vs detected page")
        save(fig, os.path.basename(path).replace(".json", ".png"), made)


def qlora(plt, made):
    data = load("qlora.json")
    if not data:
        return print("skip QLoRA: run experiment_qlora.py")
    rows = data["rows"]
    systems = list(dict.fromkeys(r["system"] for r in rows))
    for set_name in dict.fromkeys(r["set"] for r in rows):
        part = [r for r in rows if r["set"] == set_name]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        keys = [("cer", "CER"), ("wer", "WER"), ("cer_no_diacritics", "CER w/o diacritics")]
        values = {s: [mean(r[k] for r in part if r["system"] == s) for k, _ in keys] for s in systems}
        grouped_bars(ax, [t for _, t in keys], systems, values)
        ax.set_ylabel("error (%)")
        ax.set_title(f"QLoRA: {set_name} test set ({len({r['page'] for r in part})} pages)")
        save(fig, f"qlora_{set_name}.png", made)
        kinds = list(dict.fromkeys(r["kind"] for r in part))
        if len(kinds) > 1:
            fig, ax = plt.subplots(figsize=(7.5, 4))
            values = {s: [mean(r["cer"] for r in part if r["system"] == s and r["kind"] == k) for k in kinds]
                      for s in systems}
            grouped_bars(ax, kinds, systems, values)
            ax.set_ylabel("CER (%)")
            ax.set_title(f"QLoRA: CER per page kind ({set_name})")
            save(fig, f"qlora_{set_name}_kinds.png", made)


def training(plt, made):
    path = os.path.join(ev.RESULTS, "qlora_train_log.jsonl")
    if not os.path.isfile(path):
        return print("skip training curves: no results/qlora_train_log.jsonl")
    with open(path, encoding="utf-8") as f:
        log = [json.loads(line) for line in f if line.strip()]
    # keep only the last run (the step counter restarts at 1)
    starts = [i for i, r in enumerate(log) if r.get("step") == 1 and "loss" in r]
    log = log[starts[-1]:] if starts else log
    losses = [(r["step"], r["loss"]) for r in log if "loss" in r]
    vals = [(r["step"], r["val_cer"]) for r in log if "val_cer" in r]
    fig, axes = plt.subplots(1, 2 if vals else 1, figsize=(10 if vals else 6, 3.6))
    axes = np.atleast_1d(axes)
    axes[0].plot(*zip(*losses), color=BLUE, linewidth=2)
    axes[0].set_xlabel("optimizer step")
    axes[0].set_ylabel("loss (answer tokens)")
    axes[0].set_title("QLoRA training loss")
    if vals:
        axes[1].plot(*zip(*vals), color=AQUA, linewidth=2, marker="o", markersize=8)
        axes[1].set_xlabel("optimizer step")
        axes[1].set_ylabel("CER (%)")
        axes[1].yaxis.set_major_formatter(lambda v, _: f"{100 * v:.1f}")
        axes[1].set_title("Validation CER (synthetic pages)")
    save(fig, "qlora_training.png", made)

def find_font(size):
    from PIL import ImageFont
    try:
        import synthetic_data
        fonts = synthetic_data.find_fonts()
        sans = [f for f in fonts if not f["serif"]] or fonts
        return ImageFont.truetype(sans[0]["regular"], size)
    except (SystemExit, Exception):
        return ImageFont.load_default()


def diff_marks(ref, hyp):
    wrong = [True] * len(hyp)
    deleted = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                wrong[j] = False
        elif tag == "delete":
            deleted.add(j1)
    return wrong, deleted


def error_example(title, ref, columns, path, max_lines=22, width=560):
    from PIL import Image, ImageDraw
    font, bold = find_font(18), find_font(20)
    line_h = 26
    lines = lambda text: [l for l in text.strip().splitlines() if l.strip()][:max_lines]
    panels = [("Reference (correct text)", ref, None)] + [(name, hyp, ref) for name, hyp in columns]
    height = 90 + line_h * 2 * max(len(lines(t)) for _, t, _ in panels) + 40  # room for wrapped lines
    image = Image.new("RGB", (width * len(panels) + 20, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 8), title, font=bold, fill=TEXT)
    bottom = 0
    for p, (name, text, reference) in enumerate(panels):
        x0 = 10 + p * width
        cer = f"  (CER {100 * ev.cer(reference, text):.1f}%)" if reference is not None else ""
        draw.text((x0, 44), name + cer, font=bold, fill=system_color(name) if reference is not None else TEXT)
        shown = "\n".join(lines(text))
        wrong, deleted = diff_marks(" ".join(lines(reference)) if reference else shown,
                                    shown.replace("\n", " ")) if reference is not None else ([False] * len(shown), set())
        x, y, k = x0, 80, 0
        for ch in shown:
            if ch == "\n":
                x, y = x0, y + line_h
                k += 1
                continue
            w = draw.textlength(ch, font=font)
            if x + w > x0 + width - 20:  # wrap long lines
                x, y = x0 + 20, y + line_h
            if k in deleted:
                draw.line((x - 1, y + 2, x - 1, y + 22), fill="#ec4647", width=3)
            if wrong[k]:
                draw.rectangle((x, y + 1, x + max(w, 6), y + 23), fill="#fde2e2")
                draw.text((x, y), ch, font=font, fill="#c0292a")
            else:
                draw.text((x, y), ch, font=font, fill=TEXT)
            x += w
            k += 1
        bottom = max(bottom, y)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image.crop((0, 0, image.width, min(image.height, bottom + 36))).save(path, quality=90)
    return path


def error_examples(made):
    tvt = load("transformer_vs_tesseract.json")
    if tvt:
        by_image = {}
        for r in tvt:
            by_image.setdefault(r["image"], {})[r["system"]] = r

        gaps = sorted(by_image, key=lambda i: -abs(np.subtract(*[r["cer"] for r in by_image[i].values()][:2]))
                      if len(by_image[i]) > 1 else 0)
        for image in gaps[:2]:
            try:
                ref = ev.read_gt(image)
            except Exception:
                continue
            made.append(error_example(f"{image}: where the OCR engines make mistakes", ref,
                                      [(s, r["text"]) for s, r in by_image[image].items()],
                                      os.path.join(FIGURES, f"errors_{image}.jpg")))
    data = load("qlora.json")
    if data and data["rows"] and "text" in data["rows"][0]:
        groups = {}
        for r in data["rows"]:
            groups.setdefault((r["set"], r["page"]), {})[r["system"]] = r
        for set_name in dict.fromkeys(r["set"] for r in data["rows"]):
            pages = [(k, g) for k, g in groups.items() if k[0] == set_name and len(g) > 1]
            if not pages:
                continue

            key, group = max(pages, key=lambda kg: abs(np.ptp([r["cer"] for r in kg[1].values()])))
            ref = next(iter(group.values()))["reference"]
            made.append(error_example(f"{set_name} / {key[1]}: Tesseract vs Qwen vs Qwen + LoRA", ref,
                                      [(s, r["text"]) for s, r in group.items()],
                                      os.path.join(FIGURES, f"errors_qlora_{set_name}.jpg")))


def pipeline_example(name, made):
    import page_detection as pd
    import real_labels
    files = {os.path.splitext(os.path.basename(p))[0]: p for p in real_labels.photos(real_labels.PHOTOS)}
    if name not in files:
        return print(f"skip pipeline: no photo {name} in {real_labels.PHOTOS}")
    photo = cv2.imread(files[name])
    result = pd.process_image(photo)
    steps = [("1. photo", photo), ("2. edges (Canny)", cv2.cvtColor(result["edges"], cv2.COLOR_GRAY2BGR)),
             ("3. text layout", result["layout"] if result["layout"] is not None else photo),
             ("4. page for OCR", result["page"] if result["page"] is not None else photo)]
    height = 520
    tiles = []
    for title, image in steps:
        scale = height / image.shape[0]
        tile = cv2.resize(image, (int(image.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(tile, 50, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, title, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
        tiles.append(tile)
    path = os.path.join(FIGURES, f"pipeline_{name}.jpg")
    os.makedirs(FIGURES, exist_ok=True)
    cv2.imwrite(path, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    made.append(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", nargs="*", default=["20261215_213604"],
                        help="real photo name(s) for the pipeline example")
    args = parser.parse_args()
    plt = plt_setup()
    made = []
    for chart in (ocr_engines, detection_effect, detection_compare, real_photos, qlora, training):
        chart(plt, made)
    error_examples(made)
    for name in args.pipeline:
        pipeline_example(name, made)
    print(f"\n{len(made)} figure(s) in {FIGURES}:")
    for path in made:
        print("  " + os.path.basename(path))


if __name__ == "__main__":
    main()
