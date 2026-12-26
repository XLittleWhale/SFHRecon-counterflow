# Helium-II counterflow manuscripts

This repository contains the LaTeX sources, bibliography and publication figures for the full manuscript and the companion paper on particle slip and preferential sampling. The documents compile independently of the simulation workspace.

| Document | Review copy | Clean copy |
| --- | --- | --- |
| Full manuscript | [main.tex](main.tex) | [main_clean.tex](main_clean.tex) |
| Companion paper | [note.tex](note.tex) | [note_clean.tex](note_clean.tex) |

The full manuscript has a separate [supplementary document](supplementary.tex) shared by the review and clean copies. It builds independently and uses the title and authors of the main article.

## Build

Use a recent TeX Live distribution with XeLaTeX, BibTeX and latexmk. Run the following commands from the repository root, choosing the documents you need.

```sh
latexmk -xelatex main.tex
latexmk -xelatex supplementary.tex
latexmk -xelatex note.tex
latexmk -xelatex main_clean.tex
latexmk -xelatex note_clean.tex
```

Alternatively, run `tectonic main.tex` or pass any other entry point to Tectonic. In Overleaf, set the main document to the desired entry point and select XeLaTeX.

## Editing

- Edit the full paper in [sections](sections/) and [appendices](appendices/). Edit the companion paper in [note.tex](note.tex).
- Edit sections S1–S5 in [supplement](supplement/). The article cites those sections by name or number. Keep these pointers in sync when reordering the supplement.
- Both versions use [frontmatter](frontmatter/) for author information and declarations, [references.bib](references.bib) and [jfm.bst](jfm.bst) for citations, and [figures](figures/) and [result_figures](result_figures/) for figures and tables.
- [config/evidence.tex](config/evidence.tex) defines the review annotations. Blue marks conditional interpretations, red marks gaps in the evidence, and orange marks pending calculations. The clean entry points suppress review colours and internal reminders while retaining scientific qualifications.
- Keep the PDF figures under version control. Compiled documents and temporary build files are ignored.

Simulation software, experimental data, trained models and analysis scripts are maintained separately from this writing project.
