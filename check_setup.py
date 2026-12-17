import importlib
import sys

OK, NO, OPT = "[ OK ]", "[LIPSĂ]", "[opț. ]"
problems = 0

def report(status, text):
    global problems
    problems += status == NO
    print(f"{status} {text}")


print(f"Python {sys.version.split()[0]}  ({sys.executable})")
if ".venv" not in sys.executable:
    print("        atenție: nu rulează din .venv - alege interpretorul .venv în VS Code (Ctrl+Shift+P > Python: Select Interpreter)")

for module, package in [("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "pillow"),
                        ("pytesseract", "pytesseract"), ("docx", "python-docx"),
                        ("customtkinter", "customtkinter"), ("pypdfium2", "pypdfium2"),
                        ("matplotlib", "matplotlib")]:
    try:
        importlib.import_module(module)
        report(OK, package)
    except ImportError:
        report(NO, f"{package}  ->  pip install -r requirements-base.txt")

try:
    import ocr
    import pytesseract
    version = pytesseract.get_tesseract_version()
    report(OK, f"Tesseract {version}  ({ocr.pytesseract.pytesseract.tesseract_cmd})")
    languages = ocr.available_languages()
    for code, why in [("ron", "text în română"), ("eng", "text în engleză"), ("osd", "întoarcerea paginilor cu susul în jos")]:
        report(OK if code in languages else NO, f"limba Tesseract '{code}' ({why})"
               + ("" if code in languages else f"  ->  pune {code}.traineddata în folderul tessdata"))
except Exception as error:
    report(NO, f"Tesseract nu a fost găsit ({error.__class__.__name__}). Instalează-l (UB Mannheim) "
               "sau setează variabila TESSERACT_CMD cu calea spre tesseract.exe")

try:
    import torch
    if torch.cuda.is_available():
        memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        report(OK, f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}, {memory:.1f} GB")
        if memory < 6:
            print("        placă mică: în aplicație alege precizia 4-bit; qlora_train.py trece singur în modul low-memory")
    else:
        report(OPT, f"torch {torch.__version__}, fără GPU: motorul Transformer merge, dar încet (CPU)")
    for package in ("transformers", "accelerate", "bitsandbytes", "peft"):
        try:
            importlib.import_module(package)
            report(OK, package)
        except ImportError:
            report(OPT, f"{package} lipsește: necesar pentru Transformer / QLoRA  ->  pip install -r requirements.txt")
except ImportError:
    report(OPT, "torch nu e instalat: merg doar Tesseract (fără Transformer și AlexNet). Vezi task-ul 3 din VS Code.")

try:
    import transformer_ocr
    if transformer_ocr.adapter_available():
        report(OK, f"adaptor LoRA românesc antrenat: {transformer_ocr.ADAPTER_DIR}")
    else:
        report(OPT, "adaptorul LoRA nu e antrenat încă (synthetic_data.py, apoi qlora_train.py)")
except Exception:
    pass

print("\nTotul e în regulă pentru interfață." if problems == 0 else f"\n{problems} problemă(e) de rezolvat.")
