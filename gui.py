import bisect
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

import explain
import feedback
import ocr
import page_detection
import pdf_input
import word_export

TESSERACT = "Tesseract"
TRANSFORMER = "Transformer"
ALEXNET = "AlexNet"
ENGINE_HINTS = {TESSERACT: "Fast (~1 s per page)",
                TRANSFORMER: "Qwen3-VL · best for Romanian · GPU: seconds per page, CPU: ~2-3 min",
                ALEXNET: "Hybrid · Tesseract reads the page, the transformer re-reads only the words "
                         "Tesseract may have wrong · most accurate (~5 s per page on GPU)"}
PRECISION_HINTS = {"4-bit": "Weights in 4 bits (NF4): least video memory (~2.2 GB), for 4 GB cards "
                            "(e.g. RTX 3050 Ti); same format as the LoRA training",
                   "8-bit": "Weights stored in 8 bits: ~3 GB video memory, slower than bf16",
                   "bf16": "Weights in 16 bits: ~4.6 GB video memory, the fastest, same text"}
LANGUAGES = {"English": "eng", "Ro + En": "ron+eng", "Romanian": "ron"}

CARD = ("gray97", "gray16")
SIDEBAR = ("gray92", "gray12")
MUTED = ("gray40", "gray65")
HOVER_RGB = (0, 120, 255)
UNCERTAIN_RGB = (255, 150, 0)
CORRECTED_RGB = (140, 80, 220)
USER_RGB = (0, 150, 136)
STATUS_COLORS = {"sure": "#2e9e5b", "confirmed": "#2e9e5b", "verified": "#2e9e5b", "uncertain": "#e08a00",
                 "disagree": "#e08a00", "no reference": "#d64545",
                 "corrected": "#8c50dc", "user": "#009688", "user confirmed": "#009688"}
MARK_RGB = {"corrected": CORRECTED_RGB, "user": USER_RGB}


def cv_to_pil(image):
    if image.ndim == 2:
        return Image.fromarray(image).convert("RGB")
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def pil_to_cv(image):
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def hex_color(rgb):
    return "#%02x%02x%02x" % rgb


def font(size=13, weight="normal"):
    return ctk.CTkFont(family="Segoe UI", size=size, weight=weight)


def detection_views(result):
    views = {"Grayscale": cv_to_pil(result["gray"]), "Gaussian Blur": cv_to_pil(result["blurred"]),
             "Canny edges": cv_to_pil(result["edges"]), "Contours": cv_to_pil(result["drawn_contours"])}
    if result["layout"] is not None:
        views["Text layout"] = cv_to_pil(result["layout"])
    if result["page"] is not None:
        views["Scanned page"] = cv_to_pil(result["page"])
    return views


def detection_message(result):
    if result["page"] is None:
        return "No page or text found (try a darker background or more contrast). OCR will use the whole photo."
    how = "outline of the sheet + text layout" if result["straightened"] else "text layout"
    found = "2 pages (open book)" if result["pages"] == 2 else "1 page"
    details = []
    if result["pieces"]:
        details.append(f"{result['pieces']} piece(s) of other pages left out (red in 'Text layout')")
    if result["rotation"]:
        details.append(f"turned {result['rotation']}° to be upright")
    return f"Found {found} using the {how}" + (": " + ", ".join(details) if details else "") + "."


def run_ocr(image, engine, method, lang, precision):
    if engine == ALEXNET:
        import hybrid_ocr
        text, used, processed, words, pieces = hybrid_ocr.extract_text(image, lang, method,
                                                                       hints=feedback.vocabulary())
        ocr.attach_choices(processed, lang, words)
        corrected = sum(w["status"] == "corrected" for w in words)
        return (text, used, processed, words,
                f"{pieces} piece(s) re-read by the transformer, {corrected} word(s) corrected (purple). ")

    if method == "Auto":
        text, used, processed, words = ocr.extract_text_auto(image, lang)
    else:
        processed = ocr.PREPROCESSING[method](image)
        text, _, words = ocr.extract_text_with_score(processed, lang)
        used = method
    ocr.attach_choices(processed, lang, words)

    if engine == TRANSFORMER:
        import transformer_ocr
        text = transformer_ocr.extract_text(image, precision=precision)
        return text, "None (transformer)", processed, explain.align_to_reference(text, words), ""

    return text, used, processed, explain.tesseract_references(words), ""


def new_page(image=None, pdf_index=None):
    return {"pil_image": image, "pdf_index": pdf_index, "page_image": None, "detected": False,
            "views": {"Original": image} if image is not None else {}, "current_view": "Original",
            "text": "", "ocr_text": "", "ocr_words": [], "ocr_view": None, "ocr_run": None}


class ScannerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Extranner · Smart OCR Scanner")
        self.geometry("1500x900")
        self.minsize(1150, 700)

        self.image_path = None
        self.pil_image = None
        self.page_image = None
        self.detected = False
        self.views = {}
        self.doc = []
        self.page_index = 0
        self.current_view = None
        self.busy = False
        self.resize_job = None

        self.ocr_text = ""
        self.ocr_words = []
        self.ocr_view = None
        self.word_starts = []
        self.line_starts = []
        self.hovered = None
        self.preview = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.build_sidebar()
        self.build_content()
        self.build_status_bar()
        self.update_buttons()

    def section(self, parent, title):
        ctk.CTkLabel(parent, text=title.upper(), font=font(11, "bold"), text_color=MUTED,
                     anchor="w").pack(fill="x", padx=16, pady=(18, 6))

    def build_sidebar(self):
        side = ctk.CTkFrame(self, width=290, corner_radius=0, fg_color=SIDEBAR)
        side.grid(row=0, column=0, rowspan=2, sticky="nsew")
        side.pack_propagate(False)

        ctk.CTkLabel(side, text="Extranner", font=font(24, "bold"), anchor="w").pack(fill="x", padx=16, pady=(16, 0))
        ctk.CTkLabel(side, text="Smart OCR document scanner", font=font(12), text_color=MUTED,
                     anchor="w").pack(fill="x", padx=16)

        self.section(side, "Steps")
        self.load_button = self.step_button(side, "1   Load photo", self.load_photo, primary=False)
        self.detect_button = self.step_button(side, "2   Detect page", self.detect_page, primary=False)
        self.extract_button = self.step_button(side, "3   Extract text", self.extract_text, primary=True)
        # shown only for PDFs with several pages
        self.extract_all_button = self.step_button(side, "3+  Extract all pages", self.extract_all_pages,
                                                   primary=False)
        self.extract_all_button.pack_forget()
        self.export_button = self.step_button(side, "4   Export to Word", self.export_word, primary=False)

        self.section(side, "OCR engine")
        self.engine_menu = ctk.CTkSegmentedButton(side, values=[TESSERACT, TRANSFORMER, ALEXNET],
                                                  command=self.on_engine_change)
        self.engine_menu.set(TESSERACT)
        self.engine_menu.pack(fill="x", padx=16)
        self.engine_hint = ctk.CTkLabel(side, text=ENGINE_HINTS[TESSERACT], font=font(11), text_color=MUTED,
                                        anchor="w", wraplength=250, justify="left")
        self.engine_hint.pack(fill="x", padx=16, pady=(4, 0))

        self.precision_frame = ctk.CTkFrame(side, fg_color="transparent")
        ctk.CTkLabel(self.precision_frame, text="GPU precision", font=font(12), anchor="w").pack(fill="x", pady=(8, 2))
        self.precision_menu = ctk.CTkSegmentedButton(self.precision_frame, values=list(PRECISION_HINTS),
                                                     command=self.on_precision_change)
        self.precision_menu.set("8-bit")
        self.precision_menu.pack(fill="x")
        self.precision_hint = ctk.CTkLabel(self.precision_frame, text=PRECISION_HINTS["8-bit"], font=font(11),
                                           text_color=MUTED, anchor="w", wraplength=250, justify="left")
        self.precision_hint.pack(fill="x", pady=(4, 0))
        self.lora_switch = ctk.CTkSwitch(self.precision_frame, text="Romanian LoRA adapter", font=font(12),
                                         command=self.on_lora_change)
        self.lora_switch.pack(fill="x", pady=(8, 0))
        self.lora_hint = ctk.CTkLabel(self.precision_frame, text="", font=font(11), text_color=MUTED,
                                      anchor="w", wraplength=250, justify="left")
        self.lora_hint.pack(fill="x", pady=(2, 0))

        self.section(side, "Language")
        self.language_menu = ctk.CTkSegmentedButton(side, values=list(LANGUAGES))
        self.language_menu.set("Ro + En")
        self.language_menu.pack(fill="x", padx=16)

        self.section(side, "Preprocessing")
        self.preprocess_menu = ctk.CTkSegmentedButton(side, values=["Auto"] + list(ocr.PREPROCESSING))
        self.preprocess_menu.set("Auto")
        self.preprocess_menu.pack(fill="x", padx=16)

        self.section(side, "Explainability")
        self.uncertain_checkbox = ctk.CTkSwitch(side, text="Mark uncertain words", command=self.refresh_marks,
                                                font=font(13))
        self.uncertain_checkbox.select()
        self.uncertain_checkbox.pack(fill="x", padx=16)
        legend = ctk.CTkFrame(side, fg_color="transparent")
        legend.pack(fill="x", padx=16, pady=(8, 0))
        for color, text in [(hex_color(HOVER_RGB), "Word under the mouse"),
                            (hex_color(UNCERTAIN_RGB), "Uncertain / engines disagree"),
                            (hex_color(CORRECTED_RGB), "Corrected by AlexNet"),
                            (hex_color(USER_RGB), "Corrected by you (right-click)"),
                            (STATUS_COLORS["no reference"], "No reference in image")]:
            row = ctk.CTkFrame(legend, fg_color="transparent")
            row.pack(fill="x", pady=1)
            ctk.CTkFrame(row, width=14, height=14, corner_radius=3, fg_color=color).pack(side="left")
            ctk.CTkLabel(row, text=text, font=font(12), anchor="w").pack(side="left", padx=8)

    def step_button(self, parent, text, command, primary):
        style = {} if primary else {"fg_color": ("gray84", "gray25"), "hover_color": ("gray76", "gray31"),
                                    "text_color": ("gray10", "gray92"), "text_color_disabled": ("gray60", "gray45")}
        button = ctk.CTkButton(parent, text=text, command=command, height=38, anchor="w",
                               font=font(14, "bold" if primary else "normal"), **style)
        button.pack(fill="x", padx=16, pady=4)
        return button

    def build_word_card(self, parent):
        card = ctk.CTkFrame(parent, fg_color=("gray91", "gray20"), corner_radius=10)
        card.pack(side="bottom", fill="x", padx=12, pady=(0, 12))
        ctk.CTkLabel(card, text="WORD INSPECTOR", font=font(11, "bold"), text_color=MUTED,
                     anchor="w").pack(fill="x", padx=14, pady=(10, 0))

        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=14, pady=(4, 12))
        body.grid_columnconfigure(1, weight=1)

        self.blank_image = ctk.CTkImage(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), size=(1, 1))
        self.card_crop = ctk.CTkLabel(body, text="", image=self.blank_image, width=170, height=70, corner_radius=6,
                                      fg_color=("white", "gray14"))
        self.card_crop.grid(row=0, column=0, rowspan=4, sticky="nw", padx=(0, 14))

        title = ctk.CTkFrame(body, fg_color="transparent")
        title.grid(row=0, column=1, sticky="ew")
        self.card_word = ctk.CTkLabel(title, text="No text yet", font=font(18, "bold"), anchor="w")
        self.card_word.pack(side="left")
        self.card_status = ctk.CTkLabel(title, text="", font=font(11, "bold"), corner_radius=6, text_color="white",
                                        fg_color="transparent", height=22)
        self.card_status.pack(side="left", padx=10)

        conf_row = ctk.CTkFrame(body, fg_color="transparent")
        conf_row.grid(row=1, column=1, sticky="ew", pady=(4, 0))
        ctk.CTkLabel(conf_row, text="Confidence", font=font(12), text_color=MUTED).pack(side="left")
        self.card_conf_value = ctk.CTkLabel(conf_row, text="–", font=font(12, "bold"), width=40, anchor="e")
        self.card_conf_value.pack(side="right")
        self.card_conf = ctk.CTkProgressBar(conf_row, height=8, width=60)
        self.card_conf.set(0)
        self.card_conf.pack(side="left", fill="x", expand=True, padx=10)

        self.card_note = ctk.CTkLabel(body, text="", font=font(12), text_color=MUTED, anchor="w",
                                      wraplength=230, justify="left")
        self.card_note.grid(row=2, column=1, sticky="ew")
        self.card_place = ctk.CTkLabel(body, text="", font=font(11), text_color=MUTED, anchor="w")
        self.card_place.grid(row=3, column=1, sticky="ew")

    def card(self, parent, title):
        frame = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=12)
        header = ctk.CTkFrame(frame, fg_color="transparent")
        header.pack(fill="x", padx=16, pady=(12, 6))
        ctk.CTkLabel(header, text=title, font=font(16, "bold")).pack(side="left")
        return frame, header

    def build_content(self):
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=1, sticky="nsew", padx=14, pady=(14, 6))
        content.grid_columnconfigure(0, weight=3, uniform="cols")
        content.grid_columnconfigure(1, weight=2, uniform="cols")
        content.grid_rowconfigure(0, weight=1)

        doc, header = self.card(content, "Document")
        doc.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        self.view_menu = ctk.CTkOptionMenu(header, values=["-"], command=self.change_view, width=170)
        self.view_menu.pack(side="right")
        ctk.CTkLabel(header, text="View", font=font(12), text_color=MUTED).pack(side="right", padx=8)
        self.page_nav = ctk.CTkFrame(header, fg_color="transparent")
        self.prev_button = ctk.CTkButton(self.page_nav, text="◀", width=32, command=lambda: self.go_page(-1))
        self.page_label = ctk.CTkLabel(self.page_nav, text="", font=font(13))
        self.next_button = ctk.CTkButton(self.page_nav, text="▶", width=32, command=lambda: self.go_page(1))
        for widget in (self.prev_button, self.page_label, self.next_button):
            widget.pack(side="left", padx=3)

        self.preview_area = ctk.CTkFrame(doc, fg_color="transparent")
        self.preview_area.pack(expand=True, fill="both", padx=12, pady=(0, 12))
        self.image_label = ctk.CTkLabel(self.preview_area, text="Load a photo to start  (step 1)",
                                        font=font(14), text_color=MUTED)
        self.image_label.pack(expand=True, fill="both")
        self.preview_area.bind("<Configure>", self.on_preview_resize)

        text_card, header = self.card(content, "Recognized text")
        text_card.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        self.stats_label = ctk.CTkLabel(header, text="", font=font(12), text_color=MUTED)
        self.stats_label.pack(side="right")

        self.build_word_card(text_card)
        self.text_box = ctk.CTkTextbox(text_card, font=font(15), wrap="word", corner_radius=8, border_spacing=10)
        self.text_box.pack(expand=True, fill="both", padx=12, pady=(0, 12))
        self.text_box.tag_config("uncertain", background="#ffe0b2", foreground="black")
        self.text_box.tag_config("noref", background="#ffcdd2", foreground="black")
        self.text_box.tag_config("corrected", background="#e1d4f7", foreground="black")
        self.text_box.tag_config("user", background="#b2dfdb", foreground="black")
        self.text_box.tag_config("hover", background=hex_color(HOVER_RGB), foreground="white")

        self.text_box.bind("<Motion>", self.on_text_hover)
        self.text_box.bind("<Leave>", lambda event: self.set_hovered(None))
        self.image_label.bind("<Motion>", self.on_image_hover)
        self.image_label.bind("<Leave>", lambda event: self.set_hovered(None))
        # Right-click a word (in the text or on the image) to correct it
        self.text_box.bind("<Button-3>", lambda event: self.open_correction_menu(self.text_word_index(event), event))
        self.image_label.bind("<Button-3>", lambda event: self.open_correction_menu(self.image_word_index(event), event))

    def build_status_bar(self):
        bar = ctk.CTkFrame(self, fg_color="transparent", height=32)
        bar.grid(row=1, column=1, sticky="ew", padx=14, pady=(0, 10))
        self.progress = ctk.CTkProgressBar(bar, mode="indeterminate", width=140, height=8)
        self.info_label = ctk.CTkLabel(bar, text="Ready. Load a photo to start.", font=font(12), anchor="w")
        self.info_label.pack(side="left", fill="x", expand=True)

    def update_buttons(self):
        loaded = self.pil_image is not None
        idle = "normal" if loaded and not self.busy else "disabled"
        self.extract_all_button.configure(state=idle)
        self.prev_button.configure(state="normal" if self.page_index > 0 and not self.busy else "disabled")
        self.next_button.configure(state="normal" if self.page_index < len(self.doc) - 1 and not self.busy
                                   else "disabled")
        self.detect_button.configure(state="normal" if loaded and not self.busy else "disabled")
        self.extract_button.configure(state="normal" if loaded and not self.busy else "disabled",
                                      text="3   Extracting..." if self.busy else "3   Extract text")
        has_text = self.ocr_text or self.text_box.get("1.0", "end-1c").strip() or \
            any(page["text"].strip() for page in self.doc)
        self.export_button.configure(state="normal" if has_text else "disabled")

    def on_engine_change(self, engine):
        self.engine_hint.configure(text=ENGINE_HINTS[engine])
        if engine == TRANSFORMER:
            self.precision_frame.pack(fill="x", padx=16, after=self.engine_hint)
            self.refresh_lora_switch()
        else:
            self.precision_frame.pack_forget()

    def refresh_lora_switch(self):
        import transformer_ocr
        if transformer_ocr.adapter_available():
            self.lora_switch.configure(state="normal")
            self.lora_switch.select() if transformer_ocr.use_adapter else self.lora_switch.deselect()
            self.lora_hint.configure(text="Fine-tuned on Romanian pages (QLoRA). Off = the original model.")
        else:
            self.lora_switch.deselect()
            self.lora_switch.configure(state="disabled")
            self.lora_hint.configure(text="Not trained yet: run synthetic_data.py, then qlora_train.py.")

    def on_lora_change(self):
        import transformer_ocr
        transformer_ocr.use_adapter = bool(self.lora_switch.get())
        state = "on" if transformer_ocr.use_adapter else "off"
        self.set_info(f"Romanian LoRA adapter {state}. The model is reloaded at the next Extract.")

    def engine_label(self, engine, precision):
        if engine != TRANSFORMER:
            return engine
        import transformer_ocr
        lora = " + LoRA" if transformer_ocr.resolve_adapter() else ""
        return f"{engine} ({precision}{lora})"

    def on_precision_change(self, precision):
        self.precision_hint.configure(text=PRECISION_HINTS[precision])
        self.set_info(f"Precision set to {precision}. The model is reloaded in this precision at the next Extract.")

    def load_photo(self):
        path = filedialog.askopenfilename(
            title="Choose a document photo or a PDF",
            filetypes=[("Photos and PDFs", "*.jpg *.jpeg *.png *.pdf"), ("Images", "*.jpg *.jpeg *.png"),
                       ("PDF", "*.pdf"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            if pdf_input.is_pdf(path):
                count = pdf_input.page_count(path)
                if count == 0:
                    raise ValueError("the PDF has no pages")
                doc = [new_page(pdf_index=i) for i in range(count)]
            else:
                doc = [new_page(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))]
        except Exception as error:
            self.set_info(f"Error opening file: {error}")
            return

        self.image_path = path
        self.doc = doc
        self.restore_page(0)
        self.show_page_controls()
        name = os.path.basename(path)
        if len(doc) > 1:
            note = ""
            if pdf_input.has_text_layer(path):
                note = " (it also contains real text; OCR reads the page images anyway)"
            self.set_info(f"Loaded {name}: PDF with {len(doc)} pages{note}. "
                          "Use ◀ ▶ to change the page, or 'Extract all pages' to read them all.")
        else:
            width, height = self.pil_image.size
            kind = "PDF, 1 page" if pdf_input.is_pdf(path) else f"{width} × {height} px"
            self.set_info(f"Loaded {name} ({kind}). "
                          "Next: Detect page (or Extract text, which detects the page first).")

    def page_image_of(self, page):
        if page["pil_image"] is None:
            page["pil_image"] = pdf_input.load_page(self.image_path, page["pdf_index"])
            page["views"] = {"Original": page["pil_image"], **page["views"]}
        return page["pil_image"]

    def save_page(self):
        if not self.doc:
            return
        self.doc[self.page_index].update(
            pil_image=self.pil_image, page_image=self.page_image, detected=self.detected, views=self.views,
            current_view=self.current_view, text=self.text_box.get("1.0", "end-1c"), ocr_text=self.ocr_text,
            ocr_words=self.ocr_words, ocr_view=self.ocr_view, ocr_run=getattr(self, "ocr_run", None))

    def restore_page(self, index):
        self.page_index = index
        page = self.doc[index]
        self.pil_image = self.page_image_of(page)
        self.page_image = page["page_image"]
        self.detected = page["detected"]
        self.views = page["views"]
        self.current_view = page["current_view"] if page["current_view"] in self.views else "Original"
        self.ocr_run = page["ocr_run"]
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", page["text"])
        self.set_explanations(page["ocr_text"], page["ocr_words"], page["ocr_view"])
        self.update_view_menu(self.current_view)
        self.page_label.configure(text=f"Page {index + 1} / {len(self.doc)}")
        self.update_buttons()

    def go_page(self, step):
        new_index = self.page_index + step
        if self.busy or not 0 <= new_index < len(self.doc):
            return
        self.save_page()
        self.restore_page(new_index)
        page = self.doc[new_index]
        state = "text extracted" if page["text"].strip() else "no text yet"
        self.set_info(f"Page {new_index + 1} of {len(self.doc)} ({state}).")

    def show_page_controls(self):
        if len(self.doc) > 1:
            self.page_nav.pack(side="left", padx=12)
            self.extract_all_button.pack(fill="x", padx=16, pady=4, after=self.extract_button)
        else:
            self.page_nav.pack_forget()
            self.extract_all_button.pack_forget()
        self.update_buttons()

    def page_source_name(self):
        if self.image_path and len(self.doc) > 1:
            return f"{self.image_path}#page{self.page_index + 1}"
        return self.image_path

    def detect_page(self):
        if self.pil_image is None:
            return

        self.set_info("Detecting the page...")
        self.update()
        result = page_detection.process_image(pil_to_cv(self.pil_image))
        self.detected = True
        self.page_image = result["page"]
        self.views = {"Original": self.pil_image, **detection_views(result)}
        self.clear_explanations()

        self.update_view_menu("Contours" if self.page_image is None else "Scanned page")
        self.set_info(detection_message(result) + ("" if self.page_image is None else " Next: Extract text."))

    def extract_text(self):
        if self.pil_image is None or self.busy:
            return
        if not self.detected:
            self.detect_page()

        image = self.page_image if self.page_image is not None else pil_to_cv(self.pil_image)
        source_view = "Scanned page" if self.page_image is not None else "Original"
        engine = self.engine_menu.get()
        method = self.preprocess_menu.get()
        lang = LANGUAGES.get(self.language_menu.get(), self.language_menu.get())
        precision = self.precision_menu.get()

        if engine == TRANSFORMER:
            self.set_info(f"Running the transformer ({precision} on GPU, or CPU if none)... "
                          "loading the model adds a few seconds the first time.")
        elif engine == ALEXNET:
            self.set_info(f"Running AlexNet: Tesseract ({lang}) reads the page, then the transformer "
                          "re-reads the doubtful words... loading the model adds a few seconds the first time.")
        else:
            self.set_info(f"Running Tesseract ({lang}, preprocessing: {method})...")

        def work():
            return run_ocr(image, engine, method, lang, precision)

        label = self.engine_label(engine, precision)
        self.run_in_background(work, self.show_ocr_result, label, source_view, lang)

    def extract_all_pages(self):
        if not self.doc or self.busy:
            return
        self.save_page()
        engine = self.engine_menu.get()
        method = self.preprocess_menu.get()
        lang = LANGUAGES.get(self.language_menu.get(), self.language_menu.get())
        precision = self.precision_menu.get()
        label = self.engine_label(engine, precision)
        total = len(self.doc)

        def work():
            words = 0
            for number, page in enumerate(self.doc, start=1):
                self.after(0, self.set_info, f"Page {number} / {total}: finding the page and reading it "
                                             f"with {label}...")
                original = self.page_image_of(page)
                if not page["detected"]:
                    result = page_detection.process_image(pil_to_cv(original))
                    page["views"] = {"Original": original, **detection_views(result)}
                    page["page_image"], page["detected"] = result["page"], True
                image = page["page_image"] if page["page_image"] is not None else pil_to_cv(original)
                source_view = "Scanned page" if page["page_image"] is not None else "Original"

                text, used, processed, page_words, _ = run_ocr(image, engine, method, lang, precision)
                if used in ocr.PREPROCESSING and used != "None":
                    page["views"][f"Binarized ({used})"] = cv_to_pil(processed)
                page.update(text=text, ocr_text=text, ocr_words=page_words, ocr_view=source_view,
                            current_view=source_view, ocr_run=(label, lang))
                words += len(page_words)
            return total, words

        self.run_in_background(work, self.show_all_pages_result, label)

    def show_all_pages_result(self, result, seconds, label):
        total, words = result
        self.restore_page(self.page_index)
        self.set_info(f"{label} read all {total} pages in {seconds:.1f} s ({words} words). "
                      "Use ◀ ▶ to check each page; 'Export to Word' saves all pages, one per Word page.")

    def run_in_background(self, work, on_done, *extra):
        self.busy = True
        self.update_buttons()
        self.progress.pack(side="right", padx=(10, 0))
        self.progress.start()
        started = time.perf_counter()

        def target():
            try:
                result, error = work(), None
            except Exception as exc:
                result, error = None, exc
            self.after(0, finish, result, error)

        def finish(result, error):
            self.busy = False
            self.progress.stop()
            self.progress.pack_forget()
            if error is not None:
                self.set_info(f"OCR error: {error}")
            else:
                on_done(result, time.perf_counter() - started, *extra)
            self.update_buttons()

        threading.Thread(target=target, daemon=True).start()

    def show_ocr_result(self, result, seconds, engine, source_view, lang):
        text, method, image, words, details = result
        self.ocr_run = (engine, lang)

        if method in ocr.PREPROCESSING and method != "None":
            self.views[f"Binarized ({method})"] = cv_to_pil(image)

        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", text)
        self.set_explanations(text, words, source_view)
        self.update_view_menu(source_view)

        uncertain = sum(w["uncertain"] for w in words)
        self.set_info(f"{engine} finished in {seconds:.1f} s (preprocessing: {method}). {details}"
                      f"{uncertain} word(s) worth checking are marked. Hover a word to see its source, "
                      "right-click it to correct it.")

    def clear_explanations(self):
        self.set_explanations("", [], None)

    def set_explanations(self, text, words, source_view):
        self.ocr_text = text
        self.ocr_words = sorted(words, key=lambda word: word["start"])
        self.ocr_view = source_view
        self.word_starts = [word["start"] for word in self.ocr_words]
        self.line_starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
        self.hovered = None
        self.update_stats()
        self.show_word_card(None)
        self.refresh_marks()

    def update_stats(self):
        if not self.ocr_words:
            self.stats_label.configure(text="")
            return
        counts = {}
        for word in self.ocr_words:
            counts[word["status"]] = counts.get(word["status"], 0) + 1
        sure = sum(counts.get(s, 0) for s in ("sure", "confirmed", "verified", "user confirmed"))
        unsure = counts.get("uncertain", 0) + counts.get("disagree", 0)
        parts = [f"{len(self.ocr_words)} words", f"{sure} sure", f"{unsure} uncertain"]
        if counts.get("corrected"):
            parts.append(f"{counts['corrected']} corrected")
        if counts.get("user"):
            parts.append(f"{counts['user']} by you")
        if counts.get("no reference"):
            parts.append(f"{counts['no reference']} no reference")
        self.stats_label.configure(text="  ·  ".join(parts))

    def text_index(self, offset):
        return f"1.0 + {offset} chars"

    def explanations_valid(self):
        return bool(self.ocr_words) and self.text_box.get("1.0", "end-1c") == self.ocr_text

    def refresh_marks(self):
        for tag in ("uncertain", "noref", "corrected", "user"):
            self.text_box.tag_remove(tag, "1.0", "end")
        if self.uncertain_checkbox.get() and self.explanations_valid():
            for word in self.ocr_words:
                if word["uncertain"] or word["status"] in MARK_RGB:
                    tag = {"no reference": "noref", "corrected": "corrected", "user": "user"}.get(word["status"],
                                                                                                  "uncertain")
                    self.text_box.tag_add(tag, self.text_index(word["start"]), self.text_index(word["end"]))
        if self.current_view:
            self.change_view(self.current_view)

    def word_at_offset(self, offset):
        i = bisect.bisect_right(self.word_starts, offset) - 1
        if i >= 0 and offset < self.ocr_words[i]["end"]:
            return i
        return None

    def text_word_index(self, event):
        if not self.explanations_valid():
            return None
        line, column = map(int, self.text_box.index(f"@{event.x},{event.y}").split("."))
        if line > len(self.line_starts):
            return None
        return self.word_at_offset(self.line_starts[line - 1] + column)

    def image_word_index(self, event):
        if not self.explanations_valid() or self.preview is None or not self.shows_ocr_pixels():
            return None

        image, (display_w, display_h) = self.preview
        scaling = self.image_label._get_widget_scaling()
        display_w, display_h = display_w * scaling, display_h * scaling
        offset_x = (event.widget.winfo_width() - display_w) / 2
        offset_y = (event.widget.winfo_height() - display_h) / 2
        x = (event.x - offset_x) * image.width / display_w
        y = (event.y - offset_y) * image.height / display_h

        for i, word in enumerate(self.ocr_words):
            if word["box"] is not None:
                bx, by, bw, bh = word["box"]
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    return i
        return None

    def on_text_hover(self, event):
        if not self.explanations_valid():
            if self.ocr_words:
                self.set_info("The text was edited by hand, so the links to the image are switched off. "
                              "Tip: right-click a word to correct it without losing them. "
                              "Run 'Extract text' again to restore them.")
            return
        self.set_hovered(self.text_word_index(event))

    def on_image_hover(self, event):
        if not self.explanations_valid() or self.preview is None or not self.shows_ocr_pixels():
            return
        self.set_hovered(self.image_word_index(event), scroll=True)

    def open_correction_menu(self, index, event):
        if index is None:
            return "break"
        word = self.ocr_words[index]
        self.set_hovered(index)

        menu = tk.Menu(self, tearoff=0, font=("Segoe UI", 11))
        menu.add_command(label=f'"{word["text"]}"  —  replace with:', state="disabled")
        options = feedback.suggestions(word)
        for text, why in options:
            menu.add_command(label=f"   {text}      ·  {why}", command=lambda t=text: self.correct_word(index, t))
        if not options:
            menu.add_command(label="   (no suggestions)", state="disabled")
        menu.add_separator()
        menu.add_command(label="Type the correct text...", command=lambda: self.type_correction(index))
        menu.add_command(label=f'"{word["text"]}" is correct', command=lambda: self.correct_word(index, word["text"]))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def type_correction(self, index):
        word = self.ocr_words[index]
        dialog = ctk.CTkInputDialog(title="Correct word", text=f'Correct text for "{word["text"]}":')
        new_text = dialog.get_input()
        if new_text and new_text.strip():
            self.correct_word(index, " ".join(new_text.split()))

    def correct_word(self, index, new_text):
        word = self.ocr_words[index]
        old_text = word["text"]
        kind = "confirmed" if new_text == old_text else "corrected"
        engine, lang = getattr(self, "ocr_run", ("?", "?"))
        try:
            feedback.record(word, new_text, kind, engine, lang, self.page_source_name(), self.word_crop(word))
        except OSError as error:
            self.set_info(f"Could not save the correction to the feedback memory: {error}")

        start, end = self.text_index(word["start"]), self.text_index(word["end"])
        self.text_box.delete(start, end)
        self.text_box.insert(start, new_text)
        shift = len(new_text) - len(old_text)
        word["text"], word["end"] = new_text, word["end"] + shift
        for other in self.ocr_words[index + 1:]:
            other["start"] += shift
            other["end"] += shift
        if kind == "corrected":
            explain.set_status(word, "user", f'You corrected "{old_text}" to "{new_text}". '
                                             "Saved: it will be suggested again and taught to AlexNet.",
                               word["conf"], word["box"])
        else:
            explain.set_status(word, "user confirmed", "You confirmed this word is right. Saved to the feedback "
                                                       "memory.", word["conf"], word["box"])

        self.ocr_text = self.text_box.get("1.0", "end-1c")
        self.word_starts = [w["start"] for w in self.ocr_words]
        self.line_starts = [0] + [i + 1 for i, c in enumerate(self.ocr_text) if c == "\n"]
        self.hovered = None
        self.update_stats()
        self.refresh_marks()
        self.set_hovered(index)
        saved = sum(entry["kind"] == "corrected" for entry in feedback.load())
        self.set_info(f'{"Corrected" if kind == "corrected" else "Confirmed"} "{new_text}". '
                      f"Feedback memory: {saved} correction(s) saved in feedback/ "
                      "(suggested again next time and given to AlexNet as vocabulary).")

    def shows_ocr_pixels(self):
        current = self.views.get(self.current_view)
        source = self.views.get(self.ocr_view)
        return current is not None and source is not None and current.size == source.size

    def set_hovered(self, index, scroll=False):
        if index == self.hovered:
            return
        self.hovered = index

        self.text_box.tag_remove("hover", "1.0", "end")
        word = self.ocr_words[index] if index is not None else None
        if word is not None:
            start, end = self.text_index(word["start"]), self.text_index(word["end"])
            self.text_box.tag_add("hover", start, end)
            if scroll:
                self.text_box.see(start)
        self.show_word_card(word)

        if word is not None and word["box"] is not None and not self.shows_ocr_pixels():
            self.update_view_menu(self.ocr_view)
        elif self.current_view:
            self.change_view(self.current_view)

    def show_word_card(self, word):
        if word is None:
            self.card_word.configure(text="Hover a word" if self.ocr_words else "No text yet")
            self.card_status.configure(text="", fg_color="transparent")
            self.card_crop.configure(image=self.blank_image, text="")
            self.card_conf.set(0)
            self.card_conf_value.configure(text="–")
            self.card_note.configure(text="Move the mouse over the text or over the document to see "
                                          "where each word comes from." if self.ocr_words else
                                     "Run 'Extract text' to see where every word comes from.")
            self.card_place.configure(text="")
            return

        color = STATUS_COLORS[word["status"]]
        self.card_word.configure(text=word["text"])
        self.card_status.configure(text=f"  {explain.STATUS[word['status']][0]}  ", fg_color=color)
        hint = "  Right-click to correct it." if word["uncertain"] or word["status"] == "corrected" else ""
        self.card_note.configure(text=word["note"] + hint)

        if word["conf"] is None:
            self.card_conf.set(0)
            self.card_conf_value.configure(text="–")
        else:
            self.card_conf.set(max(word["conf"], 0) / 100)
            self.card_conf.configure(progress_color=color)
            self.card_conf_value.configure(text=f"{word['conf']:.0f}%")

        crop = self.word_crop(word)
        if crop is None:
            self.card_crop.configure(image=self.blank_image, text="no place\nin the image")
            self.card_place.configure(text="")
        else:
            scale = min(166 / crop.width, 66 / crop.height, 3.0)
            ctk_crop = ctk.CTkImage(light_image=crop, dark_image=crop,
                                    size=(max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
            self.card_crop.configure(image=ctk_crop, text="")
            self.card_crop.image = ctk_crop
            self.card_place.configure(text="x={}, y={}  ·  {}×{} px".format(*word["box"]))

    def word_crop(self, word):
        source = self.views.get(self.ocr_view)
        if word["box"] is None or source is None:
            return None
        x, y, w, h = word["box"]
        pad = max(4, h // 3)
        return source.crop((max(0, x - pad), max(0, y - pad),
                            min(source.width, x + w + pad), min(source.height, y + h + pad)))

    def draw_explanations(self, image):
        words = self.ocr_words if self.explanations_valid() else []
        marked = [w for w in words if (w["uncertain"] or w["status"] in MARK_RGB) and w["box"] is not None] \
            if self.uncertain_checkbox.get() else []
        hovered = self.ocr_words[self.hovered] if self.hovered is not None and words else None
        if not marked and (hovered is None or hovered["box"] is None):
            return image

        image = image.convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        width = max(2, image.width // 400)

        for word in marked:
            x, y, w, h = word["box"]
            rgb = MARK_RGB.get(word["status"], UNCERTAIN_RGB)
            draw.rectangle([x, y, x + w, y + h], fill=rgb + (40,), outline=rgb + (255,), width=width)
        if hovered is not None and hovered["box"] is not None:
            x, y, w, h = hovered["box"]
            pad = width * 2
            draw.rectangle([x - pad, y - pad, x + w + pad, y + h + pad],
                           fill=HOVER_RGB + (70,), outline=HOVER_RGB + (255,), width=width + 1)

        return Image.alpha_composite(image, overlay).convert("RGB")

    def export_word(self):
        self.save_page()
        texts = [page["text"] for page in self.doc] or [self.text_box.get("1.0", "end-1c")]
        if not any(text.strip() for text in texts):
            self.set_info("There is no text to export. Run 'Extract text' first.")
            return

        name = os.path.splitext(os.path.basename(self.image_path))[0] if self.image_path else "text"
        path = filedialog.asksaveasfilename(
            title="Save as Word document",
            defaultextension=".docx",
            initialfile=f"{name}.docx",
            filetypes=[("Word document", "*.docx")],
        )
        if not path:
            return

        try:
            if len(texts) > 1:
                word_export.save_pages_to_word(texts, path)
            else:
                word_export.save_to_word(texts[0], path)
        except PermissionError:
            self.set_info("Cannot save: the file is open in another program (close it in Word and try again).")
            return
        except Exception as error:
            self.set_info(f"Export error: {error}")
            return

        missing = sum(not text.strip() for text in texts)
        note = f" {missing} page(s) had no text yet (run 'Extract all pages')." if missing and len(texts) > 1 else ""
        self.set_info(f"Text saved to: {path}.{note}")

    def update_view_menu(self, selected):
        self.view_menu.configure(values=list(self.views))
        self.view_menu.set(selected)
        self.change_view(selected)

    def change_view(self, name):
        if name in self.views:
            self.current_view = name
            image = self.views[name]
            if self.shows_ocr_pixels():
                image = self.draw_explanations(image)
            self.show_preview(image)

    def on_preview_resize(self, event):
        if self.resize_job:
            self.after_cancel(self.resize_job)
        self.resize_job = self.after(80, lambda: self.current_view and self.change_view(self.current_view))

    def show_preview(self, image):
        scaling = self.image_label._get_widget_scaling()
        max_w = max(200, self.preview_area.winfo_width() / scaling - 4)
        max_h = max(200, self.preview_area.winfo_height() / scaling - 4)
        factor = min(max_w / image.width, max_h / image.height, 1.0)
        size = (max(1, int(image.width * factor)), max(1, int(image.height * factor)))

        ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=size)
        self.image_label.configure(image=ctk_image, text="")
        self.image_label.image = ctk_image
        self.preview = (image, size)

    def set_info(self, text):
        self.info_label.configure(text=text)
