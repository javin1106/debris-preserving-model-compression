"""Build paper/draft.html from paper/draft.md (then print it to PDF with a browser).

Usage (repo root, env-orig / any Python with the ``markdown`` package):
    python paper/build_pdf.py
then, on Windows (PowerShell):
    & "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" --headless --disable-gpu `
        --no-pdf-header-footer --print-to-pdf="paper\\draft.pdf" "file:///<repo>/paper/draft.html"

The Markdown is written for reading on GitHub; two small fixes make Python-Markdown render it the same way:
a blank line is inserted before a list that directly follows a paragraph, and 2-space nested list items are
indented to 4 spaces. The title block (everything above the first ``---``) is laid out by hand.
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s")

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
        @bottom-center { content: counter(page); font: 9pt 'Times New Roman', serif; color: #555; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Times New Roman', Times, serif; font-size: 11pt; line-height: 1.38; color: #111;
       background: #fff; text-align: justify; hyphens: auto; }
h1.title { font-size: 17pt; line-height: 1.25; text-align: center; margin: 0 0 10pt; }
.authors { text-align: center; font-size: 11pt; margin: 0; }
.affil { text-align: center; font-size: 10pt; margin: 2pt 0; }
.note { text-align: center; font-size: 9pt; font-style: italic; color: #444; margin: 8pt 0 14pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11.5pt; margin: 11pt 0 4pt; break-after: avoid; }
h2#abstract { text-align: center; border: none; font-size: 11.5pt; margin-bottom: 2pt; }
.abstract { margin: 0 8mm; font-size: 10pt; }
p { margin: 0 0 6pt; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; }
li { margin: 1pt 0; }
li > p { margin: 0; }
table { border-collapse: collapse; margin: 6pt auto 10pt; font-size: 8.6pt; line-height: 1.25;
        text-align: left; break-inside: avoid; }
th, td { border-top: 0.5pt solid #bbb; border-bottom: 0.5pt solid #bbb; padding: 2.5pt 4.5pt; vertical-align: top; }
th { background: #eef1f5; border-top: 1pt solid #333; border-bottom: 1pt solid #333; font-weight: bold; }
tr:last-child td { border-bottom: 1pt solid #333; }
img { display: block; max-width: 82%; margin: 6pt auto 2pt; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2pt; }
hr { display: none; }
p:has(> strong:first-child) + table { margin-top: 2pt; }
.refs p { font-size: 9.5pt; text-align: left; padding-left: 24pt; text-indent: -24pt; margin-bottom: 3pt; }
a { color: #1a4d8f; text-decoration: none; }
"""


def fix_lists(md: str) -> str:
    """Blank line before a list that follows a paragraph; 2-space nested items → 4 spaces."""
    out, in_list = [], False
    for line in md.splitlines():
        if re.match(r"^ {2}(?:[-*]|\d+\.)\s", line):
            line = "  " + line
        is_item = bool(LIST_ITEM.match(line))
        if is_item and not in_list and out and out[-1].strip():
            out.append("")
        if is_item:
            in_list = True
        elif not line.strip() or not line.startswith(" "):
            in_list = False
        out.append(line)
    return "\n".join(out)


def main() -> None:
    src = (HERE / "draft.md").read_text(encoding="utf-8")
    head, body = src.split("\n---\n", 1)
    lines = [l for l in head.splitlines() if l.strip()]
    title = lines[0].lstrip("# ").strip()
    authors = lines[1].strip("* ")
    k = next(i for i, l in enumerate(lines) if i > 1 and l.startswith("*") and not l.startswith("**"))
    affil = lines[2:k]
    note = " ".join(lines[k:]).strip("*")

    body = fix_lists(body)
    abstract, rest = body.split("\n---\n", 1)
    rest, refs = rest.split("## References", 1)
    md = lambda s: markdown.markdown(s, extensions=["tables", "attr_list"])  # noqa: E731
    abstract_html = md(abstract).replace("<h2>Abstract</h2>", "")
    rest_html = md(rest)
    refs_html = md("## References" + refs)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head>
<body>
<h1 class="title">{title}</h1>
<p class="authors">{authors}</p>
{''.join(f'<p class="affil">{a}</p>' for a in affil)}
<p class="note">{note}</p>
<h2 id="abstract">Abstract</h2>
<div class="abstract">{abstract_html}</div>
{rest_html}
<div class="refs">{refs_html}</div>
</body></html>
"""
    (HERE / "draft.html").write_text(html, encoding="utf-8")
    print("wrote", HERE / "draft.html")


if __name__ == "__main__":
    main()
