"""Minimal Markdown -> .docx for the manuscript (headings, paragraphs, bullets, numbered lists, tables, **bold**, *italic*).
Usage: python scripts/md_to_docx.py in.md out.docx   (needs python-docx)
"""
import re
import sys

from docx import Document
from docx.shared import Pt


def add_runs(par, text):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        else:
            par.add_run(tok)


def main(src, dst):
    lines = open(src, encoding="utf-8").read().splitlines()
    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(11)
    i, para = 0, []

    def flush():
        if para:
            add_runs(doc.add_paragraph(), " ".join(x.strip() for x in para))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    cell = t.cell(r, c)
                    cell.text = ""
                    add_runs(cell.paragraphs[0], val)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(9)
                        if r == 0:
                            run.bold = True
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            flush()
            doc.add_heading(m.group(2), level=min(len(m.group(1)), 3) if len(m.group(1)) > 1 else 0)
        elif re.match(r"^\s*[-*]\s+", ln) or re.match(r"^\s*\d+\.\s+", ln):
            flush()
            numbered = bool(re.match(r"^\s*\d+\.\s+", ln))
            indent = len(ln) - len(ln.lstrip())
            text = re.sub(r"^\s*([-*]|\d+\.)\s+", "", ln)
            while i + 1 < len(lines) and lines[i + 1].startswith(" " * (indent + 2)) and \
                    not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i + 1]):
                i += 1
                text += " " + lines[i].strip()
            style = "List Number" if numbered else ("List Bullet 2" if indent >= 2 else "List Bullet")
            add_runs(doc.add_paragraph(style=style), text)
        elif ln.strip() in ("", "---"):
            flush()
        else:
            para.append(ln)
        i += 1
    flush()
    doc.save(dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
