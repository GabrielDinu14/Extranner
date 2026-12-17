import json
import os
import re
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "feedback")
LOG = os.path.join(FOLDER, "corrections.jsonl")
MIN_ALT_CONF = 15

_cache = {"mtime": None, "records": []}


def load():
    if not os.path.exists(LOG):
        return []
    mtime = os.path.getmtime(LOG)
    if _cache["mtime"] != mtime:
        with open(LOG, encoding="utf-8") as f:
            _cache["records"] = [json.loads(line) for line in f if line.strip()]
        _cache["mtime"] = mtime
    return _cache["records"]


def record(word, user_text, kind, engine, lang, image_path=None, crop=None):
    os.makedirs(os.path.join(FOLDER, "crops"), exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{len(load()):05d}"
    crop_path = None
    if crop is not None:
        crop_path = os.path.join("crops", stamp + ".png")
        crop.save(os.path.join(FOLDER, crop_path))

    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "user_text": user_text,
             "shown_text": word["text"], "status_before": word["status"],
             "tesseract_text": word.get("tesseract_text"), "tesseract_conf": word.get("conf"),
             "transformer_text": word.get("transformer_text"), "engine": engine, "lang": lang,
             "image": os.path.basename(image_path) if image_path else None,
             "box": list(word["box"]) if word.get("box") else None, "crop": crop_path}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def memory():
    learned = {}
    for entry in load():
        if entry["kind"] != "corrected":
            continue
        for seen in {entry["shown_text"], entry["tesseract_text"]} - {None, entry["user_text"]}:
            learned.setdefault(seen, Counter())[entry["user_text"]] += 1
    return learned


def vocabulary(limit=30):
    counts = Counter(w for entry in load() if entry["kind"] == "corrected"
                     for w in entry["user_text"].split() if re.search(r"[^\W\d_]{3,}", w))
    return [w for w, _ in counts.most_common(limit)]


def tesseract_variants(word):
    choices = word.get("choices") or []
    best = [options[0][0] for options in choices if options]
    if len(best) != len(choices) or "".join(best) != word.get("tesseract_text"):
        return []
    variants = []
    for i, options in enumerate(choices):
        for char, conf in options[1:]:
            if conf >= MIN_ALT_CONF and char.strip() and char != best[i]:
                variants.append((conf, "".join(best[:i] + [char] + best[i + 1:]), best[i], char))
    return [(text, f'Tesseract\'s 2nd choice: "{new}" instead of "{old}" ({conf:.0f}%)')
            for conf, text, old, new in sorted(variants, reverse=True)]


def suggestions(word, limit=6):
    found = []
    learned = memory()
    for seen in (word["text"], word.get("tesseract_text")):
        for text, n in learned.get(seen, Counter()).most_common(2):
            found.append((text, f"your earlier correction ({n}x)"))
    if word.get("transformer_text"):
        found.append((word["transformer_text"], "the transformer read this"))
    if word.get("tesseract_text"):
        conf = f" ({word['conf']:.0f}%)" if word.get("conf") is not None else ""
        found.append((word["tesseract_text"], f"Tesseract read this{conf}"))
    found += tesseract_variants(word)

    unique, seen_texts = [], {word["text"]}
    for text, why in found:
        if text and text not in seen_texts:
            seen_texts.add(text)
            unique.append((text, why))
    return unique[:limit]
