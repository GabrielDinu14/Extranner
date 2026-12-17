# AlexNet vs Tesseract vs Transformer

AlexNet = Tesseract + Auto for the whole page; the transformer (Qwen3-VL-2B, 4-bit, GPU) re-reads only small pieces around the words Tesseract may have wrong: below 90% confidence it may correct them freely, at 90-95% only capitalization and added diacritics.

CER = percentage of characters read wrong (lower is better).

| | Tesseract + Auto | AlexNet | Transformer (full page) |
|---|---|---|---|
| Average CER | 1.0% | 1.0% | 1.5% |
| Average WER | 1.5% | 1.6% | 4.9% |
| Time per page | 1.3 s | 4.8 s (GPU) | 12 s |

Pieces re-read: 104, words corrected: 11, verified: 52.

## Per image

| Image | Tesseract + Auto | AlexNet | Transformer (full page) | Corrections |
|---|---|---|---|---|
| scanned_page | 0.0% | 0.0% | 0.0% | – |
| ocr2_english_invoice | 0.0% | 0.0% | 2.0% | – |
| ocr1_romanian_diacritics | 0.4% | 0.2% | 0.2% | Sedinta → Ședința, administrație → administrăție |
| ocr3_small_text | 0.7% | 0.7% | 0.3% | Sedinta → Ședința, administrație → administrăție, membrii → membri |
| ocr4_uneven_lighting | 0.0% | 0.0% | 2.0% | – |
| ocr5_noise | 0.4% | 0.2% | 0.2% | Sedinta → Ședinta |
| document_photo | 0.0% | 0.0% | 0.0% | – |
| ocr6_unprocessed_photo | 0.0% | 0.0% | 1.2% | – |
| det1_clear | 0.0% | 0.0% | 0.2% | – |
| det2_tilted | 0.0% | 0.0% | 1.2% | – |
| det3_light_background | 0.4% | 0.7% | 1.5% | Sedinta → Ședintă, administrație → administrăție |
| det4_cluttered_background | 0.0% | 0.0% | 1.2% | – |
| det5_shadow | 0.4% | 0.2% | 0.2% | administratie → administrăție, Toti → Toți |
| det6_cut_corner | 12.0% | 12.0% | 10.8% | Ga → …… |
