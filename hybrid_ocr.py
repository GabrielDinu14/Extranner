import difflib
import re
import unicodedata

import explain
import ocr

CONTEXT = 1
BORDERLINE_CONF = 95
PRECISION = None
DOT_LEADERS = re.compile(r"^[.…]{2,}|[.…]{2,}$")


def crop_words(image, words):
    x0 = min(w["box"][0] for w in words)
    y0 = min(w["box"][1] for w in words)
    x1 = max(w["box"][0] + w["box"][2] for w in words)
    y1 = max(w["box"][1] + w["box"][3] for w in words)
    pad = max(4, (y1 - y0) // 4)
    h, w = image.shape[:2]
    return image[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]


def needs_check(word):
    return word["conf"] < BORDERLINE_CONF


def segments_to_check(words):
    lines = {}
    for word in words:
        lines.setdefault(word["line"], []).append(word)

    segments = []
    for line in lines.values():
        current = None
        for i, word in enumerate(line):
            if not needs_check(word):
                continue
            start, end = max(0, i - CONTEXT), min(len(line), i + CONTEXT + 1)
            if current and start <= current[1]:
                current[1] = end  # overlaps the previous piece: merge
            else:
                current = [start, end]
                segments.append((line, current))
    return [line[start:end] for line, (start, end) in segments]


def match_words(old_words, new_words):
    a = [explain.normalize(w) for w in old_words]
    b = [explain.normalize(w) for w in new_words]
    mapping = {}
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and a1 - a0 == b1 - b0):
            mapping.update(zip(range(a0, a1), range(b0, b1)))
    return mapping


def count_diacritics(word):
    return sum(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", word))


def removes_diacritics(old, new):
    same_letters = explain.normalize(old) == explain.normalize(new)
    return same_letters and count_diacritics(new) < count_diacritics(old)


def same_letters(old, new):
    strip = lambda w: "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")
    return strip(old) == strip(new)


def apply_reading(segment, reading):
    new_words = [DOT_LEADERS.sub("", w) or w for w in reading.split()]
    mapping = match_words([w["text"] for w in segment], new_words)

    for i, word in enumerate(segment):
        if not needs_check(word):
            continue
        borderline = not word["uncertain"]
        if i not in mapping:
            if not borderline:
                word["note"] += " AlexNet could not match this word in the re-read text."
            continue
        old, new = word["text"], new_words[mapping[i]]
        word["transformer_text"] = new
        if new == old:
            if not borderline:
                explain.set_status(word, "verified", f'The transformer re-read it and agrees: "{new}".',
                                   word["conf"], word["box"])
        elif not explain.normalize(new) and not explain.normalize(old):
            continue
        elif removes_diacritics(old, new):
            if not borderline:
                word["note"] = (f'The transformer read "{new}" (without diacritics). Kept Tesseract\'s "{old}": '
                                "OCR engines often miss diacritics but rarely invent them.")
        elif borderline and not same_letters(old, new):
            continue
        else:
            word["text"] = new
            explain.set_status(word, "corrected", f'Tesseract read "{old}" ({word["conf"]:.0f}%), '
                                                  f'the transformer re-read it as "{new}".', word["conf"], word["box"])


def extract_text(image, lang="eng", method="Auto", hints=None):
    if method == "Auto":
        _, used, processed, words = ocr.extract_text_auto(image, lang)
    else:
        processed = ocr.PREPROCESSING[method](image)
        _, _, words = ocr.extract_text_with_score(processed, lang)
        used = method
    explain.tesseract_references(words)

    segments = segments_to_check(words)
    if segments:
        import transformer_ocr
        readings = transformer_ocr.read_lines([crop_words(image, segment) for segment in segments],
                                              precision=PRECISION, hints=hints)
        for segment, reading in zip(segments, readings):
            apply_reading(segment, reading)

    text = ocr.layout_words(words)
    return text, used, processed, words, len(segments)
