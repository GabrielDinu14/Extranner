import functools
import os
import shutil
import sys
from html.parser import HTMLParser

import cv2
import pytesseract


def find_tesseract():
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        os.path.join(sys.prefix, "Library", "bin", "tesseract.exe"),  # conda-forge on Windows
        os.path.join(sys.prefix, "bin", "tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]

    for path in candidates:
        if path and os.path.isfile(path):
            return path

    return "tesseract"


pytesseract.pytesseract.tesseract_cmd = find_tesseract()

if "TESSDATA_PREFIX" not in os.environ:
    for folder in (os.path.join(sys.prefix, "share", "tessdata"), os.path.join(sys.prefix, "Library", "share", "tessdata")):
        if os.path.isdir(folder):
            os.environ["TESSDATA_PREFIX"] = folder
            break


@functools.lru_cache(maxsize=1)
def available_languages():
    try:
        return pytesseract.get_languages(config="")
    except Exception:
        return []


def check_tesseract():
    try:
        version = pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        raise SystemExit("Tesseract was not found. Install it and/or set the TESSERACT_CMD environment variable.")

    languages = available_languages()
    print(f"Tesseract {version} ({pytesseract.pytesseract.tesseract_cmd}), languages: {', '.join(languages)}")

    return languages


def to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def binarize_otsu(image):
    _, binary = cv2.threshold(to_gray(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def binarize_adaptive(image):
    return cv2.adaptiveThreshold(to_gray(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


PREPROCESSING = {"None": lambda img: img, "Otsu": binarize_otsu, "Adaptive": binarize_adaptive}
CONFIDENT = 80


def check_language(lang):
    languages = available_languages()
    missing = [code for code in lang.split("+") if code not in languages]
    if languages and missing:
        raise RuntimeError(f"Tesseract language data missing: {', '.join(missing)} "
                           f"(add {missing[0]}.traineddata to the tessdata folder)")


def to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image


def extract_text(image, lang="eng"):
    check_language(lang)

    return fix_romanian_diacritics(pytesseract.image_to_string(to_rgb(image), lang=lang, config="--psm 3"))


def extract_words(image, lang="eng"):
    check_language(lang)
    data = pytesseract.image_to_data(to_rgb(image), lang=lang, config="--psm 3", output_type=pytesseract.Output.DICT)
    words = []

    for i, text in enumerate(data["text"]):
        if not text.strip():
            continue
        words.append({"text": fix_romanian_diacritics(text.strip()),
                      "conf": float(data["conf"][i]),
                      "box": (data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
                      "line": (data["block_num"][i], data["par_num"][i], data["line_num"][i])})

    return words


class _ChoicesParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.words = {}
        self.stack, self.word, self.choice = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag != "span":
            return
        attrs = dict(attrs)
        self.stack.append(attrs.get("id", ""))
        title = attrs.get("title", "")
        if attrs.get("class") == "ocrx_word":
            x0, y0, x1, y1 = map(int, title.split(";")[0].split()[1:5])
            self.word = self.words.setdefault((x0, y0, x1 - x0, y1 - y0), [])
        elif attrs.get("id", "").startswith("lstm_choices") and self.word is not None:
            self.word.append([])
        elif attrs.get("id", "").startswith("choice_") and self.word:
            self.choice = [float(title.split()[-1]), ""]

    def handle_data(self, data):
        if self.choice is not None:
            self.choice[1] += data

    def handle_endtag(self, tag):
        if tag != "span" or not self.stack:
            return
        if self.stack.pop().startswith("choice_") and self.choice is not None:
            self.word[-1].append((fix_romanian_diacritics(self.choice[1]), self.choice[0]))
            self.choice = None


def attach_choices(image, lang, words):
    try:
        hocr = pytesseract.image_to_pdf_or_hocr(to_rgb(image), lang=lang, extension="hocr",
                                                config="--psm 3 -c lstm_choice_mode=2").decode("utf-8")
    except Exception:
        return words
    parser = _ChoicesParser()
    parser.feed(hocr)
    for word in words:
        word["choices"] = parser.words.get(tuple(word["box"]), [])
    return words


def layout_words(words):
    text, previous = "", None

    for word in words:
        if previous is not None:
            if word["line"][:2] != previous[:2]:
                text += "\n\n"
            elif word["line"] != previous:
                text += "\n"
            else:
                text += " "
        word["start"] = len(text)
        text += word["text"]
        word["end"] = len(text)
        previous = word["line"]

    return text


def extract_text_with_score(image, lang="eng"):
    words = extract_words(image, lang)
    score = sum(word["conf"] >= CONFIDENT for word in words)

    return layout_words(words), score, words


def extract_text_auto(image, lang="eng"):
    best = None
    for name, preprocess in PREPROCESSING.items():
        processed = preprocess(image)
        text, score, words = extract_text_with_score(processed, lang)
        if best is None or score > best[0]:
            best = (score, text, name, processed, words)

    return best[1:]

CEDILLA_TO_COMMA = str.maketrans("şŞţŢ", "șȘțȚ")


def fix_romanian_diacritics(text):
    return text.translate(CEDILLA_TO_COMMA)


def save_text(text, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
