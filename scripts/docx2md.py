"""Minimal docx -> Markdown for the proposal: headings (styles 1/2), bullets (a4 / numPr), tables, images."""
import zipfile, re, sys, os, html

src, out_md, fig_dir = sys.argv[1], sys.argv[2], sys.argv[3]
z = zipfile.ZipFile(src)
doc = z.read("word/document.xml").decode()
rels = z.read("word/_rels/document.xml.rels").decode()
rmap = {}
for m in re.finditer(r"<Relationship ([^>]*)/>", rels):
    a = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    rmap[a["Id"]] = a["Target"]
os.makedirs(fig_dir, exist_ok=True)
fig_rel = os.path.relpath(fig_dir, os.path.dirname(out_md)).replace("\\", "/")
saved = {}


def save_img(rid):
    t = rmap[rid]
    name = os.path.basename(t)
    if name not in saved:
        open(os.path.join(fig_dir, name), "wb").write(z.read("word/" + t))
        saved[name] = 1
    return f"{fig_rel}/{name}"


def runs_text(x):
    parts = []
    for r in re.findall(r"<w:r[ >].*?</w:r>", x, re.S):
        t = "".join(html.unescape(s) for s in re.findall(r"<w:t[^>]*>([^<]*)</w:t>", r))
        t += "\n" * len(re.findall(r"<w:br/>", r))
        if not t:
            continue
        bold = re.search(r"<w:b/>|<w:b w:val=\"(1|true)\"/>", r) is not None
        parts.append((t, bold))
    out = ""
    for t, b in parts:
        out += f"**{t}**" if b and t.strip() else t
    return out.replace("****", "")


def para(p):
    imgs = [save_img(r) for r in re.findall(r'r:embed="([^"]+)"', p)]
    sty = re.search(r'<w:pStyle w:val="([^"]+)"', p)
    sty = sty.group(1) if sty else ""
    txt = runs_text(p).strip()
    lines = [f"![]({i})" for i in imgs]
    if not txt:
        return "\n\n".join(lines)
    plain = re.sub(r"\*\*", "", txt)
    if sty == "1":
        lines.append("## " + plain)
    elif sty == "2":
        lines.append("### " + plain)
    elif sty == "a4" or "<w:numPr>" in p:
        lines.append("- " + txt)
    elif plain.startswith(("Figure ", "Table ")):
        lines.append("*" + plain + "*")
    else:
        lines.append(txt)
    return "\n\n".join(lines)


def table(t):
    rows = []
    for tr in re.findall(r"<w:tr[ >].*?</w:tr>", t, re.S):
        cells = []
        for tc in re.findall(r"<w:tc>.*?</w:tc>", tr, re.S):
            ps = [re.sub(r"\*\*", "", runs_text(p)).strip() for p in re.findall(r"<w:p[ >].*?</w:p>", tc, re.S)]
            cells.append("<br>".join(x for x in ps if x).replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * n]
    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(md)


body = re.search(r"<w:body>(.*)</w:body>", doc, re.S).group(1)
blocks = re.findall(r"<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>|<w:p/>", body, re.S)
out = []
for b in blocks:
    s = table(b) if b.startswith("<w:tbl>") else para(b)
    if s:
        out.append(s)
title_note = ("> 本檔由 `ABCD_Comparison_Proposal.docx` 自動轉換，供 Claude 與組員閱讀。"
              "**以 docx 為正式版本**；修改 docx 後請重新轉換（見 CLAUDE.md）。\n")
open(out_md, "w", encoding="utf8").write(title_note + "\n" + "\n\n".join(out) + "\n")
print("blocks", len(blocks), "images", len(saved))
