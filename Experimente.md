# Extranner – metodologia experimentală și rezultate preliminare (Milestone 3)

Toate cifrele de mai jos vin din fișierele din `results/` și pot fi refăcute cu comenzile din secțiunea 5.
Graficele și exemplele vizuale se generează cu `python make_figures.py` în `results/figures/`.
Rezultatele sunt preliminare (seturi mici, o singură antrenare scurtă); vezi limitările din secțiunea 8.

## 1. Întrebările experimentale

|    | Întrebare | Experiment |
|----|---|---|
| Q1 | Cât de bine găsește aplicația pagina în poză? Ajută detecția după aranjarea textului față de detecția clasică (Canny + contur)? | `evaluate.py`, `experiment_detection.py` |
| Q2 | Cât ajută detecția paginii și preprocesarea la OCR? | `evaluate.py`, `real_labels.py evaluate` |
| Q3 | Cum se compară motoarele OCR: Tesseract (baseline), Qwen3-VL-2B (model vizual-lingvistic de ultimă generație) și AlexNet (hibridul nostru)? | `experiment_transformer.py`, `experiment_alexnet.py` |
| Q4 | Îmbunătățește fine-tuning-ul QLoRA pe pagini românești citirea textului? | `qlora_train.py`, `experiment_qlora.py` |

## 2. Seturi de date

| Set | Conținut                                                                                                                                                                                                                                           | Text de referință | Folosit pentru        |
|---|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---|-----------------------|
| **Imagini de test** (`test_data/`) | 14 imagini făcute de echipă: 7 pentru detecție (înclinată, umbră, fundal deschis/aglomerat, colț tăiat, poză de document), 6 pentru OCR (diacritice, factură în engleză, text mic, lumină neuniformă, zgomot, poză neprelucrată), 1 pagină scanată | `ground_truth/*.txt` + colțurile paginii în `ground_truth/corners.json` | Q1, Q2, Q3, Q4        |
| **Poze reale** (`test_data/RealPhotos/`) | 37 de poze de telefon (3000×4000) cu cărți deschise: roman, carte de povești ilustrată, enciclopedie cu imagini și casete; lumină de cameră, umbre, pagini curbate, bucăți din paginile vecine, câteva cu susul în jos, 4 cu două pagini întregi   | `ground_truth/real/<poză>.txt`: ciornă OCR corectată manual după `ground_truth/real/RULES.md` | Q1, Q2, Q4            |
| **Pagini sintetice** (`dataset/synthetic/`, generate cu `synthetic_data.py`) | 1500 de pagini în română (1200 antrenare / 150 validare / 150 test): carte (55%), enciclopedie pe 2 coloane, document oficial, factură (câte 15%); 10 fonturi; „fotografiate”: hârtie, curbură, perspectivă, umbre, blur, zgomot, JPEG             | exact (textul e cules de program) | Q4 (antrenare + test) |
| PDF scanat (`test_data/pdf/`) | 3 pdf-uri cu mai multe imagini                                                                                                                                                                                                                     | – | demonstrație          |

**Împărțirea pozelor reale:** fiecare a treia poză (după nume) e păstrată **doar pentru test** (`real_labels.real_split`),
restul pot fi folosite la antrenare. Paginile sintetice de test nu sunt văzute la antrenare. Imaginile de test ale
proiectului nu sunt folosite deloc la antrenare.

**Textul paginilor sintetice** (`data/texts/`) e scris original pentru proiect (~3600 de cuvinte: proză, știri,
enciclopedie, documente administrative); la generare se schimbă nume și numere, se amestecă propoziții și se
adaugă pagini cu cuvinte aleatoare, ca modelul să citească literele în loc să ghicească din context.

## 3. Metrici

| Metrică | Definiție |
|---|---|
| **CER** | distanța Levenshtein pe caractere / numărul de caractere ale referinței, după comprimarea spațiilor (`evaluate.normalize`); 0% = perfect |
| **WER** | la fel, pe cuvinte |
| **CER fără diacritice** | CER după eliminarea diacriticelor din ambele texte: separă greșelile de diacritice de restul |
| **IoU** | intersecția / reuniunea dintre conturul paginii găsite și conturul adevărat (`corners.json`) |
| Detecție pe poze reale (fără etichete) | pagină găsită, contur plauzibil de foaie întreagă, poze din care s-au eliminat bucăți din alte pagini, pagini întoarse |
| Timp | secunde pe pagină (fără încărcarea modelului) |

## 4. Condiții de evaluare

- **Software:** Python 3.11 / 3.14; Tesseract 5.5 (UB Mannheim) cu `ron+eng` și `osd`; Qwen3-VL-2B-Instruct
  (Hugging Face, Apache-2.0) cu `transformers`, `bitsandbytes`, `peft`.
- **Citirea cu Qwen:** decodare greedy, maximum 1024 de tokeni noi, imaginea micșorată la latura maximă de 1280 px,
  același prompt pentru toate imaginile (`transformer_ocr.PROMPT`).
- **Hardware:** toate măsurătorile cu Qwen (Transformer, AlexNet, QLoRA) au fost făcute pe un **RTX 3050 Ti Laptop
  (4 GB)**, cu modelul în 4-bit (NF4), deci toate cifrele vin de pe aceeași mașină; Tesseract și detecția
  rulează pe procesor.
- **QLoRA:** model de bază în 4-bit (NF4, dublă cuantizare), codorul vizual înghețat în bf16; LoRA r = 16, α = 32,
  dropout 0,05 pe `q,k,v,o,gate,up,down` din decodorul de text (17,4 M parametri antrenabili, 0,81%);
  AdamW (8-bit paged pe 4 GB), lr 2·10⁻⁴, cosinus cu 5% warm-up, batch efectiv 8, imagini de 1024 px pe 4 GB;
  pierderea doar pe tokenii textului; se păstrează adaptorul cu cel mai mic CER de validare.

## 5. Cum se reproduce

| Comandă | Ce măsoară | Rezultat |
|---|---|---|
| `python evaluate.py --lang ron+eng` | detecție (IoU), OCR pe variante de preprocesare, efectul detecției | `results/results_ron_eng.json` |
| `python experiment_detection.py` | detecție clasică vs după aranjarea textului pe cele 37 de poze (+ OCR pe pozele etichetate) | `results/detection_compare.md`, `results/figures/detection_examples.jpg` |
| `python experiment_transformer.py` | Tesseract vs Qwen3-VL-2B | `results/transformer_vs_tesseract.md` |
| `python experiment_alexnet.py` | Tesseract vs AlexNet vs Qwen | `results/alexnet.md` |
| `python real_labels.py drafts` / `evaluate` | ciorne pentru etichete; CER pe poza întreagă vs pagina detectată | `results/real_photos_*.md` |
| `python synthetic_data.py` | generează paginile sintetice | `dataset/synthetic/` |
| `python qlora_train.py` | antrenează adaptorul LoRA | `models/qwen3vl_ro_lora/`, `results/qlora_train_log.jsonl` |
| `python experiment_qlora.py` | Tesseract vs Qwen vs Qwen + LoRA pe 3 seturi de test | `results/qlora.md` |
| `python make_figures.py` | toate graficele și exemplele vizuale | `results/figures/` |

## 6. Baseline și comparații

| Componentă | Baseline                                                                                                                | Metoda noastră / SOTA |
|---|-------------------------------------------------------------------------------------------------------------------------|---|
| Detecția paginii | toată poza (fără detecție); detecția clasică din Milestone 2 (grayscale, blur, Canny, cel mai mare contur cu 4 colțuri) | detecție după aranjarea textului (păstrează doar pagina principală, îndreaptă, întoarce) |
| OCR | Tesseract 5 (LSTM) cu preprocesare automată                                                                             | Qwen3-VL-2B (model vizual-lingvistic open-source recent); AlexNet = Tesseract + recitirea cu Qwen a cuvintelor nesigure |
| OCR pentru română | Qwen3-VL-2B fără fine-tuning                                                                                            | Qwen3-VL-2B + adaptor QLoRA antrenat pe pagini românești |

## 7. Rezultate preliminare

Toate măsurătorile cu Qwen: RTX 3050 Ti Laptop (4 GB), 4-bit. Tesseract 5.5, `ron+eng`.

**Detecția paginii (Q1).** Pe cele 7 imagini de detecție, IoU = 0,99 pe toate, față de 0,32–0,42 dacă s-ar lua
toată imaginea (`results/figures/detection_iou.png`). Pe cele **37 de poze reale** (`results/detection_compare.md`):

| | Clasic (Canny + contur) | După aranjarea textului |
|---|---|---|
| Pagină găsită | 36/37 | 37/37 |
| Contur plauzibil de foaie întreagă | 9/37 (24%) | – |
| Poze din care s-au eliminat bucăți din alte pagini | – | 31/37 |
| Cărți deschise cu 2 pagini păstrate întregi | – | 4 |
| Pagini întoarse (susul în jos / pe lateral) | – | 3 |
| Timp / poză | 0,02 s | 1,07 s |

**Efectul detecției asupra OCR (Q2)** – Tesseract pe cele **16 poze reale etichetate**:

| | Poza întreagă | Detecție clasică | Detecție după text |
|---|---|---|---|
| CER | 73,3% | 58,6% | **22,1%** |
| WER | 98,0% | 74,1% | **36,9%** |

Detecția după aranjarea textului reduce greșelile de ~3,3 ori față de poza întreagă și de ~2,7 ori față de
detecția clasică din Milestone 1. Pe imaginile de test: poza de document 87,8% → 0% CER, poza înclinată 100% → 0,4%,
poza cu umbră 64,8% → 0,4% (`results/figures/detection_effect.png`).

**Motoarele OCR (Q3)**, pe cele 14 imagini de test (`results/transformer_vs_tesseract.md`, `results/alexnet.md`):

| | Tesseract + Auto | AlexNet (hibrid) | Qwen3-VL-2B |
|---|---|---|---|
| CER mediu | 1,0% | 1,0% | 1,5% |
| WER mediu | 1,5% | – | 4,9% |
| Timp / imagine | 1,4 s | 4,8 s | 12 s |

Pe imagini curate, Tesseract e la fel de bun ca Qwen și de ~9 ori mai rapid. AlexNet repară diacritice
(„Sedinta” → „Ședința”, „Toti” → „Toți”), dar în 4-bit Qwen introduce și diacritice greșite („administrație” →
„administrăție”), deci câștigul net e zero.

**QLoRA (Q4)** (`results/qlora.md`). Adaptor: r = 16, 400 de pagini sintetice, o epocă, fără poze reale
(toate cele 16 poze etichetate rămân pentru test); 50 de pași, ~42 min pe RTX 3050 Ti (vârf VRAM 2,9 GB),
CER de validare 1,53%.

| Set de test | Tesseract | Qwen3-VL-2B | Qwen3-VL-2B + LoRA |
|---|---|---|---|
| **Poze reale** (16) – CER mediu | 20,9% | 10,6% | **1,8%** |
| Poze reale – CER median | – | 1,7% | **1,25%** |
| Poze reale – CER mediu fără `213936` | – | 2,8% | **1,7%** |
| Poze reale – WER | 35,9% | 19,4% | **6,5%** |
| Imagini de test ale proiectului (14) – CER | **1,0%** | 1,5% | 1,9% |
| Pagini sintetice (20) – CER | 16,4% | 1,0% | 0,0%* |
| Timp / pagină reală | 5 s | 47 s | 85 s |

Pe pozele reale, LoRA e mai bun ca modelul de bază pe 10 din 16 pagini, egal pe 2 și ușor mai slab pe 4
(diferențe sub 1 punct procentual, toate pe paginile de roman, unde și modelul de bază greșește puțin). Media modelului de bază e trasă în sus
de `213936`, o pagină de cuprins cu notițe de mână, unde Qwen de bază generează mult text în plus față de pagina tipărită (128,5% CER; cu LoRA: 3,4%); fără ea, câștigul e de la 2,8% la
1,7% (~40% mai puține greșeli). Etichetele au pornit de la ciornele lui Qwen de bază, ceea ce l-ar avantaja pe
acesta – LoRA iese totuși mai bun. 
Paginile sintetice de test au alte imagini, dar text din același corpus ca la antrenare: 0,0% arată că modelul
s-a adaptat la acest tip de pagini, **nu** e o dovadă de generalizare.

## 8. Analiza erorilor și limitări (preliminar)

- **Paginile vecine** sunt cea mai mare sursă de erori pe poze reale (CER 73% pe poza întreagă); detecția după
  aranjarea textului le elimină în 31 din 37 de poze.
- **Pagini ilustrate** (cartea de povești): Tesseract scoate „litere” din ilustrații și umbre (CER 35–80%);
  Qwen le ignoră (1–9%).
- **Text în plus:** pe pagina de cuprins cu notițe de mână (`213936`), Qwen de bază generează mult text care nu e
  tipărit pe pagină (CER 128,5%); cu adaptorul LoRA nu – un singur exemplu, deci de confirmat
  (`results/figures/errors_qlora_real.jpg`).
- **Diacriticele:** la Tesseract, principala sursă de greșeli pe textul curat; în 4-bit, Qwen adaugă uneori
  diacritice greșite (AlexNet: „administrăție”).
- **Text lipsă din imagine:** la `det6_cut_corner` colțul paginii lipsește din poză, deci niciun motor nu poate
  citi textul (~11–12% la toate) – `results/figures/errors_det6_cut_corner.jpg`.
- **Detecția după aranjarea textului:** un titlu de capitol izolat deasupra textului poate rămâne în afara paginii
  (`results/figures/pipeline_20261215_213604.jpg`); ~1 s/poză, de ~50 de ori mai lent decât metoda clasică.
- **Viteza Qwen pe 4 GB:** 10–50 s/pagină în 4-bit (o pagină de carte ~50 s); în 8-bit 220–320 s/pagină (memoria nu
  ajunge și Windows mută date în RAM). Cu LoRA, ~2× mai lent, pentru că în 4-bit adaptorul nu se poate contopi cu modelul.
- **Imaginile curate ale proiectului:** LoRA e ușor mai slab ca modelul de bază (1,9% față de 1,5%), din cauza
  câtorva rânduri pe 3 imagini – adaptorul a fost antrenat doar pe pagini de carte/documente fotografiate.
- **Seturi mici:** 14 imagini de test, 16 poze reale etichetate (din 2 cărți), 20 de pagini sintetice de test;
  rezultatele sunt orientative. Etichetele reale au pornit de la ciornele lui Qwen (posibile greșeli rămase
  neobservate) și au fost făcute de trei persoane, după reguli comune (`ground_truth/real/RULES.md`).
- **Nu am comparat** cu servicii OCR comerciale sau cu modele vizuale mai mari (limitare de hardware: 4 GB VRAM).

**Îmbunătățiri posibile:** mai mult text românesc variat în `data/texts/`, ca testul
sintetic să nu împartă textul cu antrenarea; etichetarea tuturor celor 37 de poze și antrenare și pe poze reale;
mai multe epoci / pagini; AlexNet să nu mai modifice cuvintele care au deja diacritice corecte; detecția titlurilor
izolate; contopirea adaptorului într-un model bf16 pentru viteză pe GPU-uri mai mari.
