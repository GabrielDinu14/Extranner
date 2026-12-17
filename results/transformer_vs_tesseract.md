# Tesseract vs Transformer

CER = percentage of characters read wrong (lower is better).

| | Tesseract + Auto | Transformer (Qwen3-VL-2B) |
|---|---|---|
| Average CER | 1.0% | 1.5% |
| Average CER without diacritics | 0.9% | 1.4% |
| Time per page | 1.4 s | 12.1 s |

## Per image

| Image | Tesseract + Auto | Transformer (Qwen3-VL-2B) | Better |
|---|---|---|---|
| scanned_page | 0.0% | 0.0% | tie |
| ocr2_english_invoice | 0.0% | 2.0% | Tesseract + Auto |
| ocr1_romanian_diacritics | 0.4% | 0.2% | Transformer (Qwen3-VL-2B) |
| ocr3_small_text | 0.7% | 0.3% | Transformer (Qwen3-VL-2B) |
| ocr4_uneven_lighting | 0.0% | 2.0% | Tesseract + Auto |
| ocr5_noise | 0.4% | 0.2% | Transformer (Qwen3-VL-2B) |
| document_photo | 0.0% | 0.0% | tie |
| ocr6_unprocessed_photo | 0.0% | 1.2% | Tesseract + Auto |
| det1_clear | 0.0% | 0.2% | Tesseract + Auto |
| det2_tilted | 0.0% | 1.2% | Tesseract + Auto |
| det3_light_background | 0.4% | 1.5% | Tesseract + Auto |
| det4_cluttered_background | 0.0% | 1.2% | Tesseract + Auto |
| det5_shadow | 0.4% | 0.2% | Transformer (Qwen3-VL-2B) |
| det6_cut_corner | 12.0% | 10.8% | Transformer (Qwen3-VL-2B) |

Wins: Tesseract + Auto 7, Transformer (Qwen3-VL-2B) 5, ties 2.
