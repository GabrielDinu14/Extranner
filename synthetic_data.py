import argparse
import glob
import json
import math
import os
import random
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = os.path.join(HERE, "data", "texts")
OUT = os.path.join(HERE, "dataset", "synthetic")
SPLITS = (("train", 0.8), ("val", 0.1), ("test", 0.1))
ROMANIAN = "ăâîșțĂÂÎȘȚ„”—"

FONT_TABLE = [
    ("Times New Roman", True, ["times.ttf", "Times New Roman.ttf"], ["timesi.ttf", "Times New Roman Italic.ttf"],
     ["timesbd.ttf", "Times New Roman Bold.ttf"]),
    ("Georgia", True, ["georgia.ttf", "Georgia.ttf"], ["georgiai.ttf", "Georgia Italic.ttf"], ["georgiab.ttf", "Georgia Bold.ttf"]),
    ("Palatino", True, ["pala.ttf"], ["palai.ttf"], ["palab.ttf"]),
    ("Book Antiqua", True, ["BKANT.TTF"], ["ANTQUAI.TTF"], ["ANTQUAB.TTF"]),
    ("Garamond", True, ["GARA.TTF"], ["GARAIT.TTF"], ["GARABD.TTF"]),
    ("Cambria", True, ["cambria.ttc"], ["cambriai.ttf"], ["cambriab.ttf"]),
    ("Constantia", True, ["constan.ttf"], ["constani.ttf"], ["constanb.ttf"]),
    ("Bookman", True, ["BOOKOS.TTF"], ["BOOKOSI.TTF"], ["BOOKOSB.TTF"]),
    ("Century Schoolbook", True, ["SCHLBK.TTF"], ["SCHLBKI.TTF"], ["SCHLBKB.TTF"]),
    ("Arial", False, ["arial.ttf", "Arial.ttf"], ["ariali.ttf", "Arial Italic.ttf"], ["arialbd.ttf", "Arial Bold.ttf"]),
    ("Calibri", False, ["calibri.ttf"], ["calibrii.ttf"], ["calibrib.ttf"]),
    ("Verdana", False, ["verdana.ttf", "Verdana.ttf"], ["verdanai.ttf"], ["verdanab.ttf"]),
    ("Tahoma", False, ["tahoma.ttf"], ["tahoma.ttf"], ["tahomabd.ttf"]),
    ("Segoe UI", False, ["segoeui.ttf"], ["segoeuii.ttf"], ["segoeuib.ttf"]),
    ("Liberation Serif", True, ["LiberationSerif-Regular.ttf"], ["LiberationSerif-Italic.ttf"], ["LiberationSerif-Bold.ttf"]),
    ("DejaVu Serif", True, ["DejaVuSerif.ttf"], ["DejaVuSerif-Italic.ttf"], ["DejaVuSerif-Bold.ttf"]),
    ("Free Serif", True, ["FreeSerif.ttf"], ["FreeSerifItalic.ttf"], ["FreeSerifBold.ttf"]),
    ("Caladea", True, ["Caladea-Regular.ttf"], ["Caladea-Italic.ttf"], ["Caladea-Bold.ttf"]),
    ("Liberation Sans", False, ["LiberationSans-Regular.ttf"], ["LiberationSans-Italic.ttf"], ["LiberationSans-Bold.ttf"]),
    ("DejaVu Sans", False, ["DejaVuSans.ttf"], ["DejaVuSans-Oblique.ttf"], ["DejaVuSans-Bold.ttf"]),
    ("Carlito", False, ["Carlito-Regular.ttf"], ["Carlito-Italic.ttf"], ["Carlito-Bold.ttf"]),
]

def font_dirs():
    dirs = [os.path.join(HERE, "data", "fonts"), r"C:\Windows\Fonts",
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts"),
            "/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
            "/Library/Fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
    return [d for d in dirs if os.path.isdir(d)]


def index_font_files():
    files = {}
    for folder in font_dirs():
        for root, _, names in os.walk(folder):
            for name in names:
                if name.lower().endswith((".ttf", ".otf", ".ttc")):
                    files.setdefault(name.lower(), os.path.join(root, name))
    return files


def has_romanian(path):
    try:
        from fontTools.ttLib import TTCollection, TTFont
        font = TTCollection(path).fonts[0] if path.lower().endswith(".ttc") else TTFont(path, lazy=True)
        cmap = font.getBestCmap() or {}
        return all(ord(c) in cmap for c in ROMANIAN)
    except ImportError:
        font = ImageFont.truetype(path, 40)
        missing = font.getmask("\uFFFF").getbbox()
        return all(font.getmask(c).getbbox() != missing for c in ROMANIAN)
    except Exception:
        return False


def find_fonts():
    files = index_font_files()
    fonts, seen = [], set()

    def pick(names):
        for name in names:
            if name.lower() in files:
                return files[name.lower()]
        return None

    for family, serif, regular, italic, bold in FONT_TABLE:
        path = pick(regular)
        if path and path not in seen and has_romanian(path):
            seen.add(path)
            fonts.append({"family": family, "serif": serif, "regular": path,
                          "italic": pick(italic) or path, "bold": pick(bold) or path})
    for path in glob.glob(os.path.join(HERE, "data", "fonts", "*.[to]t[fc]")):  # extra fonts of the user
        if path not in seen and has_romanian(path):
            fonts.append({"family": os.path.basename(path), "serif": True, "regular": path, "italic": path, "bold": path})
    if not fonts:
        raise SystemExit("No font with Romanian letters (ș ț ă â î) was found. Put a .ttf in data/fonts/.")
    return fonts

def load_paragraphs():
    paragraphs = []
    for path in sorted(glob.glob(os.path.join(TEXTS, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            text = f.read().replace("\u015f", "ș").replace("\u0163", "ț").replace("\u015e", "Ș").replace("\u0162", "Ț")
        paragraphs += [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        raise SystemExit(f"No text in {TEXTS}: add some UTF-8 .txt files.")
    return paragraphs


FIRST_NAMES = ["Andrei", "Maria", "Ioana", "Mihai", "Elena", "Radu", "Ana", "Ștefan", "Cristina", "Bogdan",
               "Alexandra", "Vlad", "Irina", "Tudor", "Raluca", "Cătălin", "Oana", "Dragoș", "Simona", "Ionuț"]
LAST_NAMES = ["Popescu", "Ionescu", "Constantinescu", "Dumitrescu", "Stoica", "Marinescu", "Țurcanu",
              "Munteanu", "Lungu", "Gheorghiu", "Rădulescu", "Șerban", "Florea", "Nistor", "Dobre"]
CITIES = ["București", "Cluj-Napoca", "Iași", "Timișoara", "Constanța", "Brașov", "Craiova", "Galați",
          "Ploiești", "Oradea", "Sibiu", "Suceava", "Bacău", "Pitești", "Târgu Mureș", "Baia Mare"]
PRODUCTS = ["Mere ionatan", "Pâine albă feliată", "Lapte 3,5% grăsime", "Brânză de vaci", "Ouă mărimea M",
            "Cafea măcinată", "Ulei de floarea-soarelui", "Făină albă", "Hârtie A4", "Pix albastru",
            "Detergent lichid", "Șervețele umede", "Cablu USB-C", "Baterii AA", "Ciocolată neagră",
            "Ceai de mentă", "Zahăr tos", "Orez bob lung", "Roșii cherry", "Ardei gras", "Caiet dictando",
            "Plic C5", "Bec LED 9W", "Prelungitor 3 prize", "Apă minerală", "Suc de portocale"]
TITLES = ["Amintiri din satul de sub munte", "Drumul spre casă", "Ceasornicarul", "Ultima vară",
          "Povești de pe valea Mureșului", "Casa cu bufnițe", "Trenul de noapte", "Scrisori către bunica",
          "Orașul de sub ceață", "Grădina de iarnă", "Cartea întâmplărilor mărunte"]


def all_sentences(paragraphs):
    sentences = []
    for p in paragraphs:
        sentences += [s for s in re.split(r"(?<=[.!?…])\s+(?=[A-ZĂÂÎȘȚ„—])", p) if len(s.split()) >= 3]
    return sentences


def vary(text, rng):
    text = re.sub(r"\d+", lambda m: str(rng.randint(10 ** (len(m.group()) - 1) if len(m.group()) > 1 else 0,
                                                     10 ** len(m.group()) - 1)), text)
    for names in (FIRST_NAMES, LAST_NAMES, CITIES):
        for name in names:
            if name in text and rng.random() < 0.7:
                text = text.replace(name, rng.choice(names))
    return text


class TextSource:
    def __init__(self, paragraphs, rng):
        self.paragraphs, self.rng = paragraphs, rng
        self.sentences = all_sentences(paragraphs)
        self.words = sorted({w for p in paragraphs for w in p.split()})

    def paragraph(self, mode):
        rng = self.rng
        if mode == "corpus":
            text = rng.choice(self.paragraphs)
        elif mode == "mixed":
            text = " ".join(rng.choice(self.sentences) for _ in range(rng.randint(2, 5)))
        else:
            words = [rng.choice(self.words) for _ in range(rng.randint(25, 70))]
            text = " ".join(words).replace("„", "").replace("”", "")
            text = text[0].upper() + text[1:].rstrip(".,;:!?") + "."
        return vary(text, rng)

    def stream(self):
        mode = self.rng.choices(["corpus", "mixed", "words"], [0.45, 0.4, 0.15])[0]
        while True:
            yield self.paragraph(mode)

VOWELS = set("aăâeiîouAĂÂEIÎOU")


def hyphen_points(word):
    core = word.rstrip(".,;:!?”»)")
    return [i for i in range(3, len(core) - 2)
            if core[i - 1] in VOWELS and core[i] not in VOWELS and core[i].isalpha() and core[i + 1] in VOWELS]


def break_lines(words, font, width, indent, rng, hyphenate):
    space = font.getlength(" ")
    lines, current, used = [], [], indent
    queue = list(words)
    while queue:
        word = queue.pop(0)
        w = font.getlength(word)
        if not current or used + space + w <= width:
            used += (space if current else 0) + w
            current.append(word)
            continue
        if hyphenate and len(word) >= 7:
            room = width - used - space
            for i in reversed(hyphen_points(word)):
                head = word[:i] + "-"
                if font.getlength(head) <= room:
                    current.append(head)
                    queue.insert(0, word[i:])
                    break
            else:
                queue.insert(0, word)
        else:
            queue.insert(0, word)
        lines.append((current, False))
        current, used = [], 0
    if current:
        lines.append((current, True))
    return lines


def draw_line(draw, x, y, words, font, width, justify, fill=0):
    if justify and len(words) > 1:
        gap = (width - sum(font.getlength(w) for w in words)) / (len(words) - 1)
        if gap < font.getlength(" ") * 3:
            for word in words:
                draw.text((x, y), word, font=font, fill=fill)
                x += font.getlength(word) + gap
            return
    draw.text((x, y), " ".join(words), font=font, fill=fill)


def book_page(rng, source, fonts):
    family = rng.choice([f for f in fonts if f["serif"]] or fonts)
    size = rng.randint(24, 38)
    font = ImageFont.truetype(family["regular"], size)
    head_font = ImageFont.truetype(rng.choice([family["italic"], family["regular"]]), int(size * 0.8))
    width = int(size * rng.uniform(26, 36))
    leading = int(size * rng.uniform(1.18, 1.45))
    rows = rng.randint(22, 38) if rng.random() < 0.85 else rng.randint(8, 21)
    margin = int(size * rng.uniform(1.5, 4))
    justify, hyphenate = rng.random() < 0.85, rng.random() < 0.7

    lines = []
    head = None
    if rng.random() < 0.7:
        head = rng.choice(TITLES + [f"{rng.choice(FIRST_NAMES).upper()} {rng.choice(LAST_NAMES).upper()}"])
    stream = source.stream()
    while len(lines) < rows:
        paragraph = next(stream)
        if rng.random() < 0.25 and not paragraph.startswith("—"):
            paragraph = "— " + paragraph
        indent = int(size * rng.uniform(1, 2)) if rng.random() < 0.85 else 0
        for i, (words, last) in enumerate(break_lines(paragraph.split(), font, width, indent, rng, hyphenate)):
            lines.append((words, font, indent if i == 0 else 0, justify and not last))
            if len(lines) == rows:
                break

    page_number = str(rng.randint(5, 480))
    height = margin * 2 + leading * (rows + (2 if head else 0) + 2)
    canvas = Image.new("L", (width + 2 * margin, height), 255)
    draw = ImageDraw.Draw(canvas)
    y, text_lines = margin, []
    if head:
        draw.text(((canvas.width - head_font.getlength(head)) / 2, y), head, font=head_font, fill=0)
        text_lines.append(head)
        y += leading * 2
    for words, f, x, just in lines:
        draw_line(draw, margin + x, y, words, f, width - x, just)
        text_lines.append(" ".join(words))
        y += leading
    y += leading
    draw.text(((canvas.width - font.getlength(page_number)) / 2, y), page_number, font=font, fill=0)
    text_lines.append(page_number)
    return canvas, text_lines, family["family"]


def two_column_page(rng, source, fonts):
    family = rng.choice(fonts)
    size = rng.randint(20, 30)
    font = ImageFont.truetype(family["regular"], size)
    title_font = ImageFont.truetype(family["bold"], int(size * 1.5))
    col = int(size * rng.uniform(16, 22))
    gutter = int(size * rng.uniform(1.5, 3))
    leading = int(size * rng.uniform(1.15, 1.35))
    rows = rng.randint(18, 34)
    margin = int(size * 2.5)
    stream = source.stream()
    title = " ".join(next(stream).split()[:rng.randint(2, 5)]).rstrip(".,;:").upper()

    columns = []
    for _ in range(2):
        lines = []
        while len(lines) < rows:
            for words, last in break_lines(next(stream).split(), font, col, 0, rng, True):
                lines.append((words, not last))
                if len(lines) == rows:
                    break
        columns.append(lines)

    width = margin * 2 + col * 2 + gutter
    canvas = Image.new("L", (width, margin * 2 + leading * (rows + 2)), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin), title, font=title_font, fill=0)
    text_lines = [title]
    for c, lines in enumerate(columns):
        x = margin + c * (col + gutter)
        for r, (words, just) in enumerate(lines):
            draw_line(draw, x, margin + leading * (r + 2), words, font, col, just)
            text_lines.append(" ".join(words))
    return canvas, text_lines, family["family"]


def document_page(rng, source, fonts):
    family = rng.choice(fonts)
    size = rng.randint(22, 34)
    font = ImageFont.truetype(family["regular"], size)
    bold = ImageFont.truetype(family["bold"], int(size * rng.uniform(1.1, 1.5)))
    width = int(size * rng.uniform(28, 40))
    leading = int(size * rng.uniform(1.25, 1.6))
    margin = int(size * 3)
    city = rng.choice(CITIES)
    date = f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2015, 2026)}"
    title = rng.choice(["CERERE", "ADEVERINȚĂ", "ANUNȚ", "PROCES-VERBAL", "NOTIFICARE", "CONTRACT",
                        "DECLARAȚIE", "REFERAT"])

    items = [(f"Nr. {rng.randint(10, 9999)} / {date}", font, "left"), ("", font, "left"),
             (title, bold, "center"), ("", font, "left")]
    stream = source.stream()
    for _ in range(rng.randint(2, 4)):
        indent = int(size * 1.5) if rng.random() < 0.6 else 0
        for i, (words, last) in enumerate(break_lines(next(stream).split(), font, width, indent, rng, False)):
            items.append((" ".join(words), font, ("indent" if i == 0 and indent else "left")))
        items.append(("", font, "left"))
    items += [(f"{city}, {date}", font, "left"),
              (f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}", font, "right")]

    canvas = Image.new("L", (width + 2 * margin, margin * 2 + leading * len(items)), 255)
    draw = ImageDraw.Draw(canvas)
    text_lines = []
    for i, (text, f, align) in enumerate(items):
        y = margin + i * leading
        if align == "center":
            x = (canvas.width - f.getlength(text)) / 2
        elif align == "right":
            x = canvas.width - margin - f.getlength(text)
        else:
            x = margin + (int(size * 1.5) if align == "indent" else 0)
        draw.text((x, y), text, font=f, fill=0)
        if text:
            text_lines.append(text)
    return canvas, text_lines, family["family"]


def money(value):
    whole, cents = f"{value:.2f}".split(".")
    whole = f"{int(whole):,}".replace(",", ".")
    return f"{whole},{cents}"


def invoice_page(rng, source, fonts):
    family = rng.choice(fonts)
    size = rng.randint(20, 30)
    font = ImageFont.truetype(family["regular"], size)
    bold = ImageFont.truetype(family["bold"], int(size * 1.4))
    leading = int(size * 1.45)
    margin = int(size * 2.5)
    seller = f"SC {rng.choice(['Livada', 'Atlas', 'Carpați', 'Delta', 'Nova', 'Orizont'])} " \
             f"{rng.choice(['Verde', 'Impex', 'Trading', 'Grup', 'Market'])} SRL"
    date = f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2018, 2026)}"
    header = [("FACTURĂ" if rng.random() < 0.6 else "BON FISCAL", bold),
              (f"Seria {''.join(rng.choice('ABCDEFGHJKLMNPRSTUVXZ') for _ in range(3))} nr. {rng.randint(1, 99999):05d} din {date}", font),
              (f"Furnizor: {seller}, {rng.choice(CITIES)}", font),
              (f"CUI: RO{rng.randint(1000000, 49999999)}", font),
              (f"Cumpărător: {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}", font)]
    columns = ["Nr.", "Denumire produs", "Cant.", "Preț unitar", "Valoare"]
    widths = [size * 3, size * 16, size * 4, size * 7, size * 7]
    rows, total = [], 0.0
    for n in range(1, rng.randint(3, 12)):
        qty = rng.randint(1, 12)
        price = rng.randint(50, 40000) / 100
        total += qty * price
        rows.append([f"{n}.", rng.choice(PRODUCTS), str(qty), money(price), money(qty * price)])
    footer = [f"Total de plată: {money(total)} lei", f"din care TVA (19%): {money(total * 19 / 119)} lei"]

    width = sum(widths) + 2 * margin
    lines_count = len(header) + 2 + len(rows) + 1 + len(footer)
    canvas = Image.new("L", (width, margin * 2 + leading * (lines_count + 1)), 255)
    draw = ImageDraw.Draw(canvas)
    y, text_lines = margin, []
    for text, f in header:
        draw.text((margin, y), text, font=f, fill=0)
        text_lines.append(text)
        y += leading
    y += leading // 2
    for row in [columns] + rows:
        x = margin
        for cell, w in zip(row, widths):
            draw.text((x, y), cell, font=font, fill=0)
            x += w
        text_lines.append(" ".join(row))
        y += leading
    draw.line((margin, y, width - margin, y), fill=0, width=max(1, size // 12))
    y += leading // 2
    for text in footer:
        draw.text((margin, y), text, font=font, fill=0)
        text_lines.append(text)
        y += leading
    return canvas, text_lines, family["family"]


KINDS = {"book": (book_page, 0.55), "two_columns": (two_column_page, 0.15),
         "document": (document_page, 0.15), "invoice": (invoice_page, 0.15)}

def smooth_noise(rng, shape, cells, strength):
    small = rng.standard_normal((cells, cells)).astype(np.float32)
    return 1 + strength * cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def photograph(page, rng, nrng):
    ink = (255 - np.asarray(page, dtype=np.uint8)).astype(np.float32) / 255
    h, w = ink.shape

    ink *= rng.uniform(0.75, 1.0)
    base = rng.uniform(205, 252)
    paper = np.array([base - rng.uniform(0, 28), base - rng.uniform(0, 12), base], np.float32)
    ink_color = np.array([rng.uniform(10, 60)] * 3, np.float32) + nrng.uniform(-8, 8, 3).astype(np.float32)
    texture = smooth_noise(nrng, (h, w), 24, 0.025)[..., None]
    image = (paper * texture) * (1 - ink[..., None]) + ink_color * ink[..., None]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * math.pi)
    ramp = (xx / w * math.cos(angle) + yy / h * math.sin(angle))
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    light = 1 - rng.uniform(0, 0.35) * ramp
    if rng.random() < 0.4:
        mask = np.zeros((h, w), np.float32)
        center = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        axes = (int(rng.uniform(0.2, 0.6) * w), int(rng.uniform(0.2, 0.6) * h))
        cv2.ellipse(mask, center, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        k = int(max(h, w) * 0.15) | 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        light *= 1 - rng.uniform(0.2, 0.45) * mask
    image = np.clip(image * light[..., None], 0, 255).astype(np.uint8)

    pad = int(max(h, w) * rng.uniform(0.0, 0.05))
    if pad:
        color = [int(c) for c in rng.choice([(40, 60, 90), (30, 30, 30), (120, 120, 120), (200, 210, 215)])]
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=color)
        h, w = image.shape[:2]

    if rng.random() < 0.6:
        spine_left = rng.random() < 0.5
        bend = rng.uniform(0.005, 0.03) * h
        xs = np.arange(w, dtype=np.float32) / w
        dist = (1 - xs) if spine_left else xs
        curve = bend * np.clip(dist - 0.7, 0, None) ** 2 / 0.09
        map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
        map_y = (np.arange(h, dtype=np.float32)[:, None] + curve[None, :] * (np.arange(h)[:, None] / h - 0.5) * 2)
        image = cv2.remap(image, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    jitter = 0.03
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h] for _ in range(4)])
    matrix = cv2.getPerspectiveTransform(src, dst)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2.5, 2.5), 1.0)
    matrix = np.vstack([rot, [0, 0, 1]]) @ matrix
    image = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    side = rng.randint(1200, 1800)
    scale = side / max(h, w)
    image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    sigma = rng.uniform(0, 1.3)
    if sigma > 0.3:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    if rng.random() < 0.1:
        k = rng.randint(3, 6)
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1 / k
        image = cv2.filter2D(image, -1, cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1), (k, k)))
    noise = rng.uniform(0, 7)
    if noise > 1:
        image = np.clip(image.astype(np.int16) + nrng.normal(0, noise, image.shape).astype(np.int16), 0, 255).astype(np.uint8)
    quality = rng.randint(45, 95)
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def make_example(index, seed, source_paragraphs, fonts):
    rng = random.Random(seed * 1_000_003 + index)
    nrng = np.random.default_rng(seed * 1_000_003 + index)
    source = TextSource(source_paragraphs, rng)
    kind = rng.choices(list(KINDS), [p for _, p in KINDS.values()])[0]
    page, lines, family = KINDS[kind][0](rng, source, fonts)
    return photograph(page, rng, nrng), "\n".join(lines) + "\n", kind, family


def split_of(i, count):
    edge = 0
    for name, share in SPLITS:
        edge += share * count
        if i < round(edge):
            return name
    return SPLITS[-1][0]


def contact_sheet(images, path, columns=4, cell=420):
    tiles = []
    for image in images:
        scale = cell / max(image.shape[:2])
        tile = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        canvas = np.full((cell, cell, 3), 255, np.uint8)
        canvas[:tile.shape[0], :tile.shape[1]] = tile
        tiles.append(canvas)
    while len(tiles) % columns:
        tiles.append(np.full((cell, cell, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    parser = argparse.ArgumentParser(description="Synthetic Romanian page photos with exact text.")
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--preview", action="store_true", help="only write results/synthetic_samples.jpg (12 pages)")
    args = parser.parse_args()

    fonts = find_fonts()
    paragraphs = load_paragraphs()
    print(f"{len(fonts)} fonts with Romanian letters: {', '.join(f['family'] for f in fonts)}")
    print(f"{len(paragraphs)} paragraphs, {sum(len(p.split()) for p in paragraphs)} words of text in {TEXTS}")

    if args.preview:
        images = [make_example(i, args.seed, paragraphs, fonts)[0] for i in range(12)]
        path = os.path.join(HERE, "results", "synthetic_samples.jpg")
        contact_sheet(images, path)
        print(f"Preview: {path}")
        return

    manifest = []
    for i in range(args.count):
        split = split_of(i, args.count)
        folder = os.path.join(args.out, split)
        os.makedirs(folder, exist_ok=True)
        image, text, kind, family = make_example(i, args.seed, paragraphs, fonts)
        name = f"{i:05d}"
        cv2.imwrite(os.path.join(folder, name + ".jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(folder, name + ".txt"), "w", encoding="utf-8") as f:
            f.write(text)
        manifest.append({"image": f"{split}/{name}.jpg", "text": f"{split}/{name}.txt", "split": split,
                         "kind": kind, "font": family})
        if (i + 1) % 100 == 0 or i + 1 == args.count:
            print(f"{i + 1}/{args.count}")
    with open(os.path.join(args.out, "manifest.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest)
    counts = ", ".join(f"{s}: {sum(r['split'] == s for r in manifest)}" for s, _ in SPLITS)
    print(f"Done: {args.out} ({counts})")


if __name__ == "__main__":
    main()
