import glob
import os
import unicodedata

import evaluate as ev
import real_labels

CEDILLA = {"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"}
ALLOWED_EXTRA = set("ăâîșțĂÂÎȘȚ„”“«»—–…’‘°§©€£%&@#*+=<>/\\|_~^`'\"-–·•½¼¾²³×÷€")


def odd_characters(text):
    odd = set()
    for ch in text:
        if ch.isascii() or ch in ALLOWED_EXTRA or ch in CEDILLA or ch.isspace():
            continue
        name = unicodedata.name(ch, "?")
        if "LATIN" in name and ("ACUTE" in name or "GRAVE" in name or "DIAERESIS" in name or "CIRCUMFLEX" in name):
            continue  # é, ö, ê ... appear in names and foreign words
        odd.add(f"{ch} ({name.title()})")
    return sorted(odd)


def check(label):
    with open(label, encoding="utf-8") as f:
        text = f.read()
    problems = []
    cedillas = sum(text.count(c) for c in CEDILLA)
    if cedillas:
        problems.append(f"{cedillas} letter(s) with cedilla (ş ţ) -> use ș ț (comma below)")
    if '"' in text:
        problems.append(f'{text.count(chr(34))} straight quote(s) " -> Romanian books use „ ”')
    if "```" in text or "**" in text or text.lstrip().startswith("#"):
        problems.append("markdown left over from the OCR (``` ** #)")
    odd = odd_characters(text)
    if odd:
        problems.append("unusual characters: " + ", ".join(odd[:6]))
    if "?" in text.replace("? ", "").replace("?\n", ""):
        problems.append("'?' inside words: unreadable letters (fine if intended)")

    draft = label.replace(".txt", ".draft.txt")
    changed = None
    if os.path.isfile(draft):
        with open(draft, encoding="utf-8") as f:
            changed = ev.cer(f.read(), text)
        if changed == 0:
            problems.append("identical to the draft: not corrected yet?")
        elif changed > 0.3:
            problems.append(f"differs from the draft by {100 * changed:.0f}%: check that nothing is missing")
    return len(text.split()), changed, problems


def main():
    labels = sorted(f for f in glob.glob(os.path.join(real_labels.LABELS, "*.txt")) if not f.endswith(".draft.txt"))
    names = [os.path.splitext(os.path.basename(p))[0] for p in real_labels.photos(real_labels.PHOTOS)]
    _, test = real_labels.real_split(names)
    print(f"{len(labels)} label(s) in {real_labels.LABELS}\n")
    total = 0
    for label in labels:
        name = os.path.splitext(os.path.basename(label))[0]
        words, changed, problems = check(label)
        total += len(problems)
        tag = " [test]" if name in test else ""
        change = "no draft" if changed is None else f"{100 * changed:.1f}% changed vs draft"
        print(f"{'OK ' if not problems else '!! '} {name}{tag}: {words} words, {change}")
        for p in problems:
            print(f"      - {p}")
    done = {os.path.splitext(os.path.basename(l))[0] for l in labels}
    missing = [n for n in test if n not in done]
    print(f"\nTest photos labelled: {len(test) - len(missing)}/{len(test)}")
    if missing:
        print("Still to do (test): " + ", ".join(missing))
    print("\nNo problems found." if total == 0 else f"\n{total} thing(s) to look at.")


if __name__ == "__main__":
    main()
