# Page detection on the real photos: classic vs text layout

37 photos. Classic = grayscale, blur, Canny, largest 4-corner contour (Milestone 1). Text layout = current pipeline.

| | Classic | Text layout |
|---|---|---|
| Page found | 36/37 (97%) | 37/37 (100%) |
| Contour is a plausible whole sheet | 9/37 (24%) | – |
| Photos with pieces of other pages dropped | – | 31/37 |
| Two-page spreads kept whole | – | 4 |
| Upside-down / sideways pages turned | – | 3 |
| Time / photo | 0.02 s | 1.07 s |

## OCR (Tesseract, ron+eng) on 16 labelled photo(s)

| | whole photo | classic (Canny + contour) | text layout (current) |
|---|---|---|---|
| CER | 73.3% | 58.6% | 22.1% |
| WER | 98.0% | 74.1% | 36.9% |
| CER without diacritics | 71.8% | 57.4% | 20.6% |
