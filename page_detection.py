import cv2
import numpy as np

A4_WIDTH, A4_HEIGHT = 1240, 1754


def load_image(path):
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Cannot open image: {path}")

    return image


def resize(image, target_height=800):
    h, w = image.shape[:2]

    if h <= target_height:
        return image, 1.0

    ratio = target_height / h
    resized = cv2.resize(image, (int(w * ratio), target_height), interpolation=cv2.INTER_AREA)

    return resized, ratio


def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(gray_image, kernel_size=5):
    return cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), 0)


def detect_edges(blurred_image, low_threshold=75, high_threshold=200):
    return cv2.Canny(blurred_image, low_threshold, high_threshold)


def find_candidate_contours(edges, max_count=5, min_area_percent=10):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = edges.shape[0] * edges.shape[1]
    min_area = image_area * min_area_percent / 100

    candidates = [c for c in contours if cv2.contourArea(cv2.convexHull(c)) >= min_area]
    candidates.sort(key=lambda c: cv2.contourArea(cv2.convexHull(c)), reverse=True)

    return candidates[:max_count]


def order_corners(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = points.sum(axis=1)
    d = np.diff(points, axis=1).ravel()  # y - x

    return np.float32([points[np.argmin(s)], points[np.argmin(d)],
                       points[np.argmax(s)], points[np.argmax(d)]])


def find_page_corners(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)

    for epsilon in (0.02, 0.03, 0.04, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4:
            return order_corners(approx)

    return order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))


def warp_page(image, corners, width=A4_WIDTH, height=A4_HEIGHT):
    corners = order_corners(corners)

    top = np.linalg.norm(corners[1] - corners[0])
    left = np.linalg.norm(corners[3] - corners[0])
    if top > left:
        width, height = height, width

    sides = [np.linalg.norm(corners[(i + 1) % 4] - corners[i]) for i in range(4)]
    scale = max(1.0, max(sides) / max(width, height))
    width, height = int(width * scale), int(height * scale)

    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, dst)

    return cv2.warpPerspective(image, matrix, (width, height))


def draw_contours(image, contours):
    result = image.copy()

    for i, contour in enumerate(contours):
        color = (0, 255, 0) if i == 0 else (0, 0, 255)
        cv2.drawContours(result, [contour], -1, color, 3)

    return result


def process(image_path):
    return process_image(load_image(image_path))


def quad_fit(contour):
    hull_area = cv2.contourArea(cv2.convexHull(contour))

    return cv2.contourArea(find_page_corners(contour)) / hull_area if hull_area else 0.0


def color_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    _, bright = cv2.threshold(apply_gaussian_blur(hsv[..., 2]), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.bitwise_and(bright, np.uint8(hsv[..., 1] < 60) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


MIN_QUAD_FIT = 0.9


def is_good_quad(corners, shape):
    h, w = shape[:2]
    corners = order_corners(corners)
    margin = 0.005 * max(h, w)
    if (corners[:, 0].min() < margin or corners[:, 1].min() < margin
            or corners[:, 0].max() > w - margin or corners[:, 1].max() > h - margin):
        return False
    if cv2.contourArea(corners) < 0.15 * h * w:
        return False
    for i in range(4):
        a, b, c = corners[i - 1], corners[i], corners[(i + 1) % 4]
        u, v = a - b, c - b
        angle = np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))
        if not 65 <= angle <= 115:
            return False
    return True


MAX_TEXT_ON_OUTLINE = 0.005


def text_on_outline(image, corners):
    mask = text_mask(image)
    total = np.count_nonzero(mask)
    if total == 0:
        return 0.0
    band = np.zeros_like(mask)
    inside = np.zeros_like(mask)
    outline = [np.int32(order_corners(corners))]
    cv2.polylines(band, outline, True, 255, max(3, int(2 * EDGE * letter_height(mask))))
    cv2.fillPoly(inside, outline, 255)

    return np.count_nonzero(mask & band & inside) / total

LAYOUT_SIDE = 1000
GUTTER_GAP = 5.0
CUT_GAP = 0.3
CURVED_GAP = 1.0
ANGLE_JUMP = 3.0
NARROW = 0.6
KEEP_WIDTH = 0.6
KEEP_MASS = 0.4
ROW_GAP = 6.0
EDGE = 1.5


def shrink(image, side=LAYOUT_SIDE):
    h, w = image.shape[:2]
    scale = min(1.0, side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image, scale


def text_mask(image):
    gray = to_grayscale(image)
    long_side = max(gray.shape)
    k = max(9, long_side // 60) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    contrast = np.uint8(np.clip(blackhat.astype(np.float32) * 255 / np.maximum(background, 1), 0, 255))
    threshold, _ = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strokes = np.uint8(contrast > max(threshold, 40)) * 255

    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    background_s = cv2.blur(cv2.morphologyEx(saturation, cv2.MORPH_OPEN, kernel), (k, k))
    strokes[~((background > 0.45 * np.percentile(background, 95)) & (background_s < 70))] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    size = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (size < long_side / 15) & (stats[:, cv2.CC_STAT_AREA] >= 3)
    keep[0] = False

    return np.uint8(keep[labels]) * 255


def rotate_bound(image, angle, border=0):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos + 0.5), int(h * cos + w * sin + 0.5)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    flags = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_LINEAR
    value = border if image.ndim == 2 else (border, border, border)

    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=flags, borderValue=value), matrix


def line_score(mask, angle):
    rotated, _ = rotate_bound(mask, angle)
    profile = rotated.sum(axis=1, dtype=np.float64)

    return float(np.sum(np.diff(profile) ** 2))


def text_angle(mask):
    small, _ = shrink(mask, 700)
    small = np.uint8(small > 0)
    coarse = max(range(-90, 90), key=lambda a: line_score(small, a))
    fine = max(np.arange(coarse - 1, coarse + 1.01, 0.2), key=lambda a: line_score(small, a))

    return float((fine + 90) % 180 - 90)


def local_angle(mask, span=8, step=0.25):
    piece = np.uint8(mask > 0)
    if piece.sum() < 50:
        return 0.0
    return float(max(np.arange(-span, span + 1e-6, step), key=lambda a: line_score(piece, a)))


def letter_height(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[heights >= 3]

    return float(np.median(heights)) if len(heights) else 10.0


def runs(profile, threshold):
    above = np.r_[False, profile > threshold, False]
    edges = np.flatnonzero(np.diff(above.astype(np.int8)))

    return list(zip(edges[::2], edges[1::2]))


def is_cut(mask, near_edge, x0, x1, y0=0, y1=None):
    region = mask[y0:y1, x0:x1] > 0
    touching = np.count_nonzero(region & near_edge[y0:y1, x0:x1])

    return touching >= max(15, 0.01 * np.count_nonzero(region))


def split_cut_piece(mask, profile, near_edge, x0, x1, lh):
    if not is_cut(mask, near_edge, x0, x1):
        return [(x0, x1)]
    margin = int(3 * lh)
    inner = profile[x0 + margin:x1 - margin]
    if len(inner) < 3:
        return [(x0, x1)]
    level = np.median(profile[x0:x1])
    for m in np.argsort(inner):
        if inner[m] > 0.3 * level:
            break
        m = int(m) + x0 + margin
        left_cut, right_cut = is_cut(mask, near_edge, x0, m), is_cut(mask, near_edge, m, x1)
        if left_cut != right_cut:
            if left_cut:
                return split_cut_piece(mask, profile, near_edge, x0, m, lh) + [(m, x1)]
            return [(x0, m)] + split_cut_piece(mask, profile, near_edge, m, x1, lh)

    return [(x0, x1)]


def column_segments(mask, lh, near_edge):
    k = max(3, int(lh))
    profile = np.convolve((mask > 0).sum(0).astype(float), np.ones(k) / k, "same")
    pieces = [r for r in runs(profile, 0.05 * profile.max()) if r[1] - r[0] >= 3 * lh]
    if not pieces:
        return []
    pieces = [p for piece in pieces for p in split_cut_piece(mask, profile, near_edge, *piece, lh)]

    def describe(x0, x1):
        sub = mask[:, x0:x1]
        ys = np.flatnonzero(sub.any(1))
        sub = sub[ys.min():ys.max() + 1] if len(ys) else sub
        return {"x0": int(x0), "x1": int(x1), "mass": int((sub > 0).sum()), "angle": local_angle(sub),
                "cut": is_cut(mask, near_edge, x0, x1)}

    segments = [describe(*pieces[0])]
    for x0, x1 in pieces[1:]:
        left, right = segments[-1], describe(x0, x1)
        gap = (right["x0"] - left["x1"]) / lh
        wl, wr = left["x1"] - left["x0"], right["x1"] - right["x0"]
        narrow = min(wl, wr) < NARROW * max(wl, wr)
        turned = abs(left["angle"] - right["angle"]) >= ANGLE_JUMP
        if (gap >= GUTTER_GAP
                or ((gap >= CUT_GAP or gap == 0) and left["cut"] != right["cut"])
                or (gap >= CURVED_GAP and turned and narrow)
                or (gap >= GUTTER_GAP / 2 and turned)):
            segments.append(right)
        else:
            segments[-1] = describe(left["x0"], right["x1"])

    return segments


def choose_pages(segments):
    whole = [s for s in segments if not s["cut"]] or segments
    widest = max(s["x1"] - s["x0"] for s in whole)
    most = max(s["mass"] for s in whole)
    for s in segments:
        s["keep"] = s in whole and s["x1"] - s["x0"] >= KEEP_WIDTH * widest and s["mass"] >= KEEP_MASS * most
    kept = [s for s in segments if s["keep"]]
    if len(kept) > 2:
        best = max(range(len(kept) - 1), key=lambda i: kept[i]["mass"] + kept[i + 1]["mass"])
        for s in kept:
            s["keep"] = s is kept[best] or s is kept[best + 1]

    return [s for s in segments if s["keep"]]


def row_range(mask, x0, x1, lh, near_edge):
    k = max(3, int(lh))
    profile = np.convolve((mask[:, x0:x1] > 0).sum(1).astype(float), np.ones(k) / k, "same")
    pieces = runs(profile, 0.02 * profile.max())
    if not pieces:
        return 0, mask.shape[0]
    groups = [list(pieces[0])]
    for y0, y1 in pieces[1:]:
        if (y0 - groups[-1][1]) / lh < ROW_GAP:
            groups[-1][1] = y1
        else:
            groups.append([y0, y1])
    mass = [profile[a:b].sum() for a, b in groups]
    main = int(np.argmax(mass))
    kept = [g for i, g in enumerate(groups)
            if i == main or (mass[i] >= 0.02 * sum(mass) and not is_cut(mask, near_edge, x0, x1, g[0], g[1]))]

    return int(min(g[0] for g in kept)), int(max(g[1] for g in kept))


def find_page_text(image, photo_borders=True):
    small, scale = shrink(image)
    mask = text_mask(small)
    if (mask > 0).sum() < 0.002 * mask.size:
        return None
    angle = text_angle(mask)
    rotated, matrix = rotate_bound(mask, angle)
    lh = letter_height(rotated)

    inside, _ = rotate_bound(np.full(mask.shape, 255, np.uint8), angle)
    inside = cv2.copyMakeBorder(inside[1:-1, 1:-1], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    near_edge = cv2.distanceTransform(inside, cv2.DIST_L2, 3) < EDGE * lh
    if not photo_borders:
        near_edge[:] = False

    segments = column_segments(rotated, lh, near_edge)
    if not segments:
        return None
    pages = choose_pages(segments)
    x0, x1 = min(p["x0"] for p in pages), max(p["x1"] for p in pages)
    y0, y1 = row_range(rotated, x0, x1, lh, near_edge)
    pad = int(4 * lh)
    h, w = rotated.shape
    box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))

    return {"angle": angle, "matrix": matrix, "scale": scale, "box": box, "segments": segments,
            "pages": len(pages), "pieces": len(segments) - len(pages), "small": small}


def crop_page(image, found):
    matrix = found["matrix"].copy()
    x0, y0, x1, y1 = found["box"]
    matrix[:, 2] = (matrix[:, 2] - [x0, y0]) / found["scale"]
    size = (int((x1 - x0) / found["scale"]), int((y1 - y0) / found["scale"]))

    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def draw_layout(found):
    picture, _ = rotate_bound(found["small"], found["angle"], 255)
    h = picture.shape[0]
    for s in found["segments"]:
        color = (0, 170, 0) if s["keep"] else (0, 0, 255)
        overlay = picture.copy()
        cv2.rectangle(overlay, (s["x0"], 0), (s["x1"], h), color, -1)
        picture = cv2.addWeighted(overlay, 0.15, picture, 0.85, 0)
        cv2.rectangle(picture, (s["x0"], h - 14), (s["x1"], h - 2), color, -1)
    x0, y0, x1, y1 = found["box"]
    cv2.rectangle(picture, (x0, y0), (x1, y1), (255, 0, 0), 3)

    return picture


def fix_orientation(page):
    import re

    import pytesseract

    try:
        small, _ = shrink(page, 1600)
        osd = pytesseract.image_to_osd(small, config="--psm 0")
        rotate = int(re.search(r"Rotate: (\d+)", osd).group(1))
        confidence = float(re.search(r"Orientation confidence: ([\d.]+)", osd).group(1))
    except Exception:
        return page, 0
    if confidence < 2 or rotate not in (90, 180, 270):
        return page, 0
    turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate]

    return cv2.rotate(page, turn), rotate


def process_image(original, orientation=True):
    small, ratio = resize(original)
    gray = to_grayscale(small)
    blurred = apply_gaussian_blur(gray)
    edges = detect_edges(blurred)
    candidates = find_candidate_contours(edges)
    method = "edges"

    if not candidates:
        edges = detect_edges(blurred, 20, 60)
        candidates = find_candidate_contours(edges)
        method = "edges (low threshold)"

    if not candidates or quad_fit(candidates[0]) < MIN_QUAD_FIT:
        color_candidates = find_candidate_contours(color_mask(small))
        if color_candidates and (not candidates or quad_fit(color_candidates[0]) > quad_fit(candidates[0])):
            candidates = color_candidates
            method = "color"

    corners = None
    warped = None
    drawn = draw_contours(small, candidates)

    if candidates:
        small_corners = find_page_corners(candidates[0])
        corners = small_corners / ratio
        warped = warp_page(original, corners)
        cv2.polylines(drawn, [np.int32(small_corners)], True, (255, 0, 0), 2)
        for x, y in small_corners:
            cv2.circle(drawn, (int(x), int(y)), 8, (255, 0, 0), -1)

    straightened = (corners is not None and is_good_quad(corners, original.shape)
                    and text_on_outline(small, corners * ratio) < MAX_TEXT_ON_OUTLINE)
    base = warped if straightened else original
    found = find_page_text(base, photo_borders=not straightened)
    page, layout, rotation = None, None, 0
    if found is not None:
        page = crop_page(base, found)
        layout = draw_layout(found)
        if orientation:
            page, rotation = fix_orientation(page)
    elif straightened:
        page = warped

    return {
        "image": small,
        "ratio": ratio,
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "candidates": candidates,
        "method": method,
        "drawn_contours": drawn,
        "corners": corners,
        "warped": warped,
        "straightened": straightened,
        "layout": layout,
        "pages": found["pages"] if found else 0,
        "pieces": found["pieces"] if found else 0,
        "rotation": rotation,
        "page": page,
    }
