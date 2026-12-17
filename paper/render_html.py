"""Render paper/draft_paper_ai.md to paper/draft_paper_ai.html (standard library only).

Handles the small Markdown subset used in the draft: headings, paragraphs, '> ' notice block,
'- ' and '1. ' lists, pipe tables, images, **bold**, *italic*, `code`. Style follows the sister
repo's draft_paper_ai.html. Run:  python3 paper/render_html.py
"""
import html
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "draft_paper_ai.md")
OUT = os.path.join(HERE, "draft_paper_ai.html")

CSS = """
  @page { size: A4; margin: 20mm 18mm 20mm 18mm; }
  body { font-family: "Times New Roman", Times, serif; font-size: 11pt; line-height: 1.42; color: #111; max-width: 175mm; margin: 0 auto; }
  h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 6pt; }
  h2 { font-size: 12.5pt; margin: 16pt 0 4pt; }
  h3 { font-size: 11pt; margin: 10pt 0 2pt; font-style: italic; }
  p { margin: 0 0 6pt; text-align: justify; }
  ul, ol { margin: 0 0 6pt; }
  .notice { border: 1.5px solid #b45309; background: #fff7ed; padding: 7pt 9pt; margin: 8pt 0 12pt; font-size: 9.5pt; }
  .notice p { margin: 0 0 3pt; }
  .abstract { background: #f5f5f5; padding: 8pt 10pt; margin-bottom: 10pt; }
  table { border-collapse: collapse; margin: 6pt auto 8pt; font-size: 9.2pt; }
  th, td { border-bottom: 1px solid #bbb; padding: 2.5pt 6pt; text-align: center; }
  th { border-bottom: 1.5px solid #333; }
  td:first-child, th:first-child { text-align: left; }
  figure { margin: 8pt 0; page-break-inside: avoid; }
  figure img { width: 100%; }
  .placeholder { border: 1px dashed #999; padding: 18pt; text-align: center; color: #666; font-size: 9.5pt; }
  .refs p { font-size: 9.5pt; padding-left: 14pt; text-indent: -14pt; text-align: left; }
"""


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s


def render(md):
    lines = md.split("\n")
    out, i, in_refs = [], 0, False
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
            i += 1
        elif ln.startswith("## "):
            if in_refs:
                out.append("</div>")
                in_refs = False
            out.append(f"<h2>{inline(ln[3:])}</h2>")
            if ln[3:].strip() == "References":
                out.append('<div class="refs">')
                in_refs = True
            i += 1
        elif ln.startswith("### "):
            out.append(f"<h3>{inline(ln[4:])}</h3>")
            i += 1
        elif ln.startswith(">"):
            block = []
            while i < len(lines) and lines[i].startswith(">"):
                block.append(lines[i][1:].strip())
                i += 1
            out.append('<div class="notice">' + "".join(f"<p>{inline(b)}</p>" for b in block if b) + "</div>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            t = ["<table>", "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"]
            t += ["<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body]
            out.append("\n".join(t) + "</table>")
        elif ln.startswith("![") and "](" in ln:
            alt, src = re.match(r"!\[(.*)\]\((.*)\)", ln).groups()
            path = os.path.normpath(os.path.join(HERE, src))
            if os.path.exists(path):
                out.append(f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}"></figure>')
            else:
                out.append(f'<figure><div class="placeholder">{html.escape(alt)}<br><code>{html.escape(src)}</code>'
                           f"<br>(file not yet in this branch)</div></figure>")
            i += 1
        elif re.match(r"^(- |\d+\. )", ln):
            ordered = bool(re.match(r"^\d+\. ", ln))
            items = []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i]))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|>|\||!\[|- |\d+\. )", lines[i]):
                para.append(lines[i].strip())
                i += 1
            text = " ".join(para)
            cls = ' class="abstract"' if text.startswith("**Abstract.**") else ""
            if cls:
                out.append(f"<div{cls}>{inline(text)}</div>")
            else:
                out.append(f"<p>{inline(text)}</p>")
    if in_refs:
        out.append("</div>")
    return out


def main():
    md = open(SRC, encoding="utf-8").read()
    title = re.search(r"^# (.+)$", md, re.M).group(1)
    body = "\n".join(render(md))
    doc = (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
           f"<title>{html.escape(title)} (AI-drafted)</title>\n<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n")
    open(OUT, "w", encoding="utf-8").write(doc)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
