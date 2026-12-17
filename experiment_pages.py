import glob
import os
import sys
import time

import cv2
import numpy as np

import page_detection

HERE = os.path.dirname(os.path.abspath(__file__))
TILE_W, TILE_H, COLUMNS, ROWS = 300, 400, 6, 3


def tile(image, label):
    if image is None:
        image = np.full((TILE_H, TILE_W, 3), 230, np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
    small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE_H, TILE_W, 3), 255, np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small
    cv2.putText(canvas, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return canvas


def save_sheets(tiles, prefix, out_dir):
    per_sheet = COLUMNS * ROWS
    for n in range(0, len(tiles), per_sheet):
        chunk = tiles[n:n + per_sheet]
        chunk += [np.full_like(chunk[0], 255)] * (-len(chunk) % COLUMNS)
        rows = [np.hstack(chunk[i:i + COLUMNS]) for i in range(0, len(chunk), COLUMNS)]
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_{n // per_sheet + 1}.jpg"), np.vstack(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "test_data", "RealPhotos")
    files = sorted(f for ext in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(folder, f"*.{ext}")))
    out_dir = os.path.join(HERE, "results", "pages")
    os.makedirs(out_dir, exist_ok=True)

    layouts, pages = [], []
    print(f"{'#':>3} {'photo':28s} {'pages':>5} {'dropped':>7} {'warp':>5} {'turned':>6} {'time':>6}")
    for i, path in enumerate(files):
        image = cv2.imread(path)
        if image is None:
            continue
        started = time.perf_counter()
        r = page_detection.process_image(image)
        seconds = time.perf_counter() - started
        print(f"{i:>3} {os.path.basename(path):28s} {r['pages']:>5} {r['pieces']:>7} "
              f"{'yes' if r['straightened'] else 'no':>5} {r['rotation']:>5}° {seconds:>5.1f}s")
        layouts.append(tile(r["layout"], f"{i}: {r['pages']} page(s), {r['pieces']} dropped"))
        pages.append(tile(r["page"], f"{i}" + (f" (turned {r['rotation']})" if r["rotation"] else "")))

    save_sheets(layouts, "layout", out_dir)
    save_sheets(pages, "pages", out_dir)
    print(f"Contact sheets saved in {out_dir}")


if __name__ == "__main__":
    main()
