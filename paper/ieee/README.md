# IEEE-format paper

`paper.html` is the paper in IEEE conference layout (two columns, Times 10 pt, US Letter). All numbers come from
`results/`. The earlier single-column draft (`paper/draft.md`, with a "Use of AI tools" section) was removed on
2026-11-20 and is in git history (commit eeb831b).

Build the PDF (Windows PowerShell, repo root; uses Microsoft Edge, nothing to install):

```powershell
$src = "$PWD\paper\ieee\paper.html"; $url = "file:///" + ($src -replace '\\','/' -replace ' ','%20')
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless --disable-gpu --no-pdf-header-footer `
    --print-to-pdf="$PWD\paper\ieee\paper.pdf" $url
```

## LaTeX (IEEEtran) version

`paper.tex` is the same paper as a LaTeX source using the official `IEEEtran` conference class. To compile on
Overleaf: New Project → Upload Project → upload `paper.tex` and the five figure PDFs in this folder
(`fig_perclass_heatmap.pdf`, `fig_training_curves.pdf`, `fig_half_width_bars.pdf`, `fig_teacher_reliability.pdf`,
`fig_size_vs_debris.pdf`; copies of the files in `results/`, made by `scripts/make_paper_figures.py`,
`scripts/summarise_sweep.py` and `scripts/summarise_headline.py`), then compile with pdfLaTeX. No other files are needed (references are inline in
`thebibliography`). LaTeX is not installed on the laptop, so the file was checked structurally (braces, environments,
citations, references, table columns) but not compiled here.
