# Paper — LaTeX source

`bojador.tex` (generated from `bojador.md` via pandoc) + figures `f1/f2/f3.png`.
Self-contained: this folder is the arXiv upload.

## Compile (no local LaTeX needed)
- **Overleaf** (recommended): New Project → Upload Project → zip this folder →
  set compiler to **XeLaTeX** (Menu → Compiler) → Recompile → download PDF.
  (pdfLaTeX also works; the math-unicode was sanitized.)
- **arXiv**: upload `bojador.tex` + the three `.png` together; arXiv compiles.

## Before submitting
- [ ] Fill the author name (placeholder in the title block).
- [ ] arXiv: needs cs.LG endorsement (cold-ask after the public launch — the
      repo + reproducible results make a far stronger ask).
- [ ] The compiled PDF also serves as the citable artifact in the repo for day 0
      (independent of arXiv).

Source of truth for numbers: `../docs/PAPER_DRAFT.md` (frozen claims table).
