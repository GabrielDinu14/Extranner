# Rules for the reference texts (labels) of the real photos

The goal: for every photo, the exact text that a perfect OCR would return for the page(s) we want to read.
Correct against the **original photo**, not against the draft or the `_page.jpg` (both may have missed lines).

1. **Which text:** the whole main page. If the photo shows two complete pages (open book), the left page
   first, then the right one. **Leave out** the pieces of other pages that are only partly visible.
2. **Everything printed on the page counts:** running title at the top, chapter titles, picture captions,
   text boxes, page number. Handwritten notes are left out.
3. **Exactly as printed:** keep the line breaks of the page (one printed line = one line in the file),
   the hyphens at the end of a line ("ispra-" / "vă"), the punctuation, the quotes („ ”) and the dashes (—).
4. **Romanian letters:** ă â î ș ț with a comma below (ș ț), not with a cedilla (ş ţ). Capitals too: Ș Ț.
5. **Several columns** (encyclopedias): one column after the other, top to bottom, left to right;
   a text box or caption after the column it sits next to.
6. **Unreadable word:** write what you can read, and put `?` for each letter you cannot read.
7. Save as UTF-8, with the name `<photo>.txt` (the same name as the photo, without `.draft`).

Spaces and empty lines do not matter (the evaluation compresses them), but letters, punctuation and
diacritics do.

Tip: split the 37 photos between the three of you, then each one checks a few files of another person.
