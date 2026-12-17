import numpy as np

RENDER_DPI = 300
MAX_SIDE = 4000


def is_pdf(path):
    return path.lower().endswith(".pdf")


def page_count(path):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def render_page(page, dpi=RENDER_DPI, max_side=MAX_SIDE):
    width, height = page.get_size()  # in points
    scale = min(dpi / 72, max_side / max(width, height))
    return page.render(scale=scale).to_pil().convert("RGB")


def load_pages(path, dpi=RENDER_DPI, max_side=MAX_SIDE):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return [render_page(pdf[i], dpi, max_side) for i in range(len(pdf))]
    finally:
        pdf.close()


def has_text_layer(path, min_chars=20):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        chars = 0
        for i in range(len(pdf)):
            text_page = pdf[i].get_textpage()
            chars += len(text_page.get_text_range().strip())
            text_page.close()
            if chars >= min_chars:
                return True
        return False
    finally:
        pdf.close()


def to_bgr(image):
    return np.ascontiguousarray(np.array(image)[:, :, ::-1])


def images_to_pdf(images, path, dpi=200):
    first, rest = images[0], images[1:]
    first.save(path, "PDF", resolution=dpi, save_all=True, append_images=rest)


def load_page(path, index, dpi=RENDER_DPI, max_side=MAX_SIDE):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return render_page(pdf[index], dpi, max_side)
    finally:
        pdf.close()
