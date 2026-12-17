# QLoRA experiment: Tesseract vs Qwen3-VL-2B vs Qwen3-VL-2B + Romanian LoRA

Adapter: rank 16, 1.0 epoch(s), lr 0.0002, 400 synthetic pages + 0 real photos; validation CER 1.5%. Transformer precision: 4-bit.

## synthetic (20 pages)

| | Tesseract + Auto | Qwen3-VL-2B | Qwen3-VL-2B + LoRA RO |
|---|---|---|---|
| CER | 16.4% | 1.0% | 0.0% |
| WER | 23.0% | 4.0% | 0.1% |
| CER without diacritics | 15.8% | 0.8% | 0.0% |
| Time / page | 2.7 s | 39.9 s | 76.0 s |

CER per page kind:

| Kind | Tesseract + Auto | Qwen3-VL-2B | Qwen3-VL-2B + LoRA RO |
|---|---|---|---|
| book | 17.5% | 1.4% | 0.0% |
| two_columns | 0.7% | 1.3% | 0.0% |
| invoice | 38.2% | 0.1% | 0.0% |
| document | 0.7% | 0.2% | 0.0% |

## project (14 pages)

| | Tesseract + Auto | Qwen3-VL-2B | Qwen3-VL-2B + LoRA RO |
|---|---|---|---|
| CER | 1.0% | 1.5% | 1.9% |
| WER | 1.5% | 4.9% | 4.6% |
| CER without diacritics | 0.9% | 1.4% | 1.9% |
| Time / page | 1.2 s | 10.6 s | 19.9 s |

CER per page kind:

| Kind | Tesseract + Auto | Qwen3-VL-2B | Qwen3-VL-2B + LoRA RO |
|---|---|---|---|
| clean | 0.0% | 1.0% | 0.6% |
| romanian | 0.4% | 0.2% | 0.0% |
| small text | 0.7% | 0.3% | 1.4% |
| uneven light | 0.0% | 2.0% | 1.2% |
| noise | 0.4% | 0.2% | 0.2% |
| photo | 1.6% | 2.0% | 2.9% |

## real (16 pages)

| | Tesseract + Auto | Qwen3-VL-2B | Qwen3-VL-2B + LoRA RO |
|---|---|---|---|
| CER | 20.9% | 10.6% | 1.8% |
| WER | 35.9% | 19.4% | 6.5% |
| CER without diacritics | 19.5% | 10.2% | 1.5% |
| Time / page | 5.0 s | 47.0 s | 85.2 s |

LoRA vs base, page by page: better on 32, worse on 9, same on 9.
