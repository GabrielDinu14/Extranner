import difflib
import re
import unicodedata

UNCERTAIN_CONF = 90

STATUS = {
    "sure": ("Sure", False),
    "uncertain": ("Uncertain", True),
    "confirmed": ("Confirmed by Tesseract", False),
    "disagree": ("Engines disagree", True),
    "no reference": ("No reference in image", True),
    "corrected": ("Corrected by AlexNet", False),
    "verified": ("Verified by AlexNet", False),
    "user": ("Corrected by you", False),
    "user confirmed": ("Confirmed by you", False),
}


def set_status(word, status, note, conf=None, box=None):
    word.update(status=status, uncertain=STATUS[status][1], note=note, conf=conf, box=box)


def normalize(word):
    word = unicodedata.normalize("NFD", word.lower())
    word = "".join(c for c in word if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w]", "", word)


def tesseract_references(words):
    for word in words:
        word.setdefault("tesseract_text", word["text"])
        if word["conf"] >= UNCERTAIN_CONF:
            set_status(word, "sure", "Tesseract is confident about this word.", word["conf"], word["box"])
        else:
            set_status(word, "uncertain", f"Tesseract confidence is below {UNCERTAIN_CONF}%: check this word.",
                       word["conf"], word["box"])
    return words


def align_to_reference(text, reference_words):
    words = [{"text": m.group(), "start": m.start(), "end": m.end()} for m in re.finditer(r"\S+", text)]
    a = [normalize(w["text"]) for w in words]
    b = [normalize(w["text"]) for w in reference_words]

    for word in words:
        set_status(word, "no reference", "Tesseract found nothing similar here: the model may have invented it.")
        word["transformer_text"] = word["text"]

    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            for i, j in zip(range(a0, a1), range(b0, b1)):
                ref = reference_words[j]
                set_status(words[i], "confirmed", "Tesseract read the same word at this place.", ref["conf"], ref["box"])
                words[i].update(tesseract_text=ref["text"], choices=ref.get("choices", []))
        elif op == "replace" and a1 - a0 == b1 - b0:
            for i, j in zip(range(a0, a1), range(b0, b1)):
                ref = reference_words[j]
                set_status(words[i], "disagree", f'Tesseract read "{ref["text"]}" here.', ref["conf"], ref["box"])
                words[i].update(tesseract_text=ref["text"], choices=ref.get("choices", []))

    return words
