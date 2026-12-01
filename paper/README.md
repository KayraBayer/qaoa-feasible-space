# Paper Build Notes

Main LaTeX source:

```bash
paper/main.tex
```

Bibliography:

```bash
Embedded directly in paper/main.tex with thebibliography.
```

All generated dataset figures are copied into the local paper folder with
dataset prefixes:

```bash
paper/figures/small_*.png
paper/figures/medium_*.png
paper/figures/hard_*.png
```

There are 15 PNG files in total: five for each dataset family
(`customers_and_facilities`, `clustered_customers`, `ml_topk_connections`,
`nearest_topk_connections`, and `facility_loads_comparison`).

To compile on a machine with LaTeX installed:

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

This environment did not expose `pdflatex` or `latexmk`, so only source-level
generation and path checks were performed here.
