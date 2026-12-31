"""The chain v4 report as two PDFs (2026-10-18): <report>_researcher.pdf and <report>_plain.pdf, built from the same rows and pictures as the
HTML page (report_v4.glance_rows, physics_rows, the gauge and sky PNGs), so the formats cannot disagree. Unicode text in DejaVu Sans (shipped
with matplotlib). Research use only; not a diagnostic test."""
import os, html, re
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
_FD = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for nm, f in (("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"), ("DVI", "DejaVuSans-Oblique.ttf")):
    if nm not in pdfmetrics.getRegisteredFontNames(): pdfmetrics.registerFont(TTFont(nm, os.path.join(_FD, f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
INK = colors.HexColor("#1d2330"); SUB = colors.HexColor("#556070")
S = {k: ParagraphStyle(k, fontName="DV", **v) for k, v in dict(
    h1=dict(fontSize=18, leading=22, textColor=INK, spaceAfter=2), sub=dict(fontSize=10.5, leading=14, textColor=colors.HexColor("#3a5a9b")),
    meta=dict(fontSize=8.5, leading=11, textColor=SUB), h2=dict(fontSize=12.5, leading=16, textColor=INK, spaceBefore=12, spaceAfter=5),
    body=dict(fontSize=9, leading=12.2, textColor=INK), small=dict(fontSize=7.8, leading=10.2, textColor=SUB),
    flag=dict(fontSize=9, leading=12, textColor=colors.HexColor("#8a1f1f"), backColor=colors.HexColor("#fdf0f0"), borderPadding=5, leftIndent=4, rightIndent=4),
    note=dict(fontSize=8.5, leading=11.5, textColor=INK, backColor=colors.HexColor("#f4f6fa"), borderPadding=5, leftIndent=4, rightIndent=4)).items()}

def P(t, st="body"):
    t = html.unescape(str(t)).replace("<sup>", "<super>").replace("</sup>", "</super>")
    t = re.sub(r"<(?!/?(b|i|sub|super|br/?)\b)[^>]+>", "", t)   # only the tags reportlab understands
    return Paragraph(__import__('public_wording').scrub(t), S[st])   # PUBLIC-WORDING (2026-12-31)

def _img(path, w=7.0):
    if not path or not os.path.exists(path): return None
    from PIL import Image as PI
    W, H = PI.open(path).size; h = w * inch * H / W; hmax = 8.6 * inch   # a figure never taller than the page frame (a tall figure is scaled down whole)
    if h > hmax: w = w * hmax / h; h = hmax
    return Image(path, width=w * inch, height=h)

def _head(o, sid, when, view):
    return [P(f"IAM chain v4 · run {o.get('run_id')} · {when} · {view} view", "meta"), P(f"Sample report: {sid}", "h1"),
            P("The information physics of methylation, read on one sample", "sub"),
            P(f"Specimen {o.get('specimen', '')} · platform {o.get('platform') or o.get('array_type') or 'sequencing'}", "meta"), Spacer(1, 6),
            *([P(f"<b>{o['banner']}</b>", "flag"), Spacer(1, 4)] if o.get("banner") else []),
            P("<b>Research use only. Not a diagnostic test.</b> Each reading is printed with its commissioning status: <i>commissioned</i> means it "
              "passed a test sealed before its data was seen; a reading outside what an instrument was tested on is still shown, and says so. The full technical record (intake, calibration, tare, noise gate, safeguards, integrity, and how to run it yourself) "
              "is in the HTML report.", "note"), Spacer(1, 4)]

def _cap(x, n=8):
    """2026-11-12: a list reading longer than a page (Met-A, each cell, every atlas cell type) shows its first n entries in the PDF and
    points to the HTML report, which keeps the whole list (release check V5, V6, V8: LayoutError, one row 1,604 points tall)."""
    x = str(x); parts = x.split(", ")
    return x if len(x) <= 400 or len(parts) <= n else ", ".join(parts[:n]) + f", and {len(parts) - n} more (all in the HTML report)"

def _tbl(rows, widths, head=True):
    t = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1 if head else 0, splitInRow=1)   # 2026-11-12: a row taller than a page splits
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dde2ea")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f4f6fa") if head else colors.white),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)])); return t

def _explain(R, sec):
    """The section's explanation, from the same generated source as the HTML report (report_v4.explain)."""
    e = R.explain(sec)
    return [Spacer(1, 3)] + [P(f"<b>{html.escape(l)}.</b> {html.escape(x)}", "small") for l, x in e] + [Spacer(1, 6)] if e else []

def build_pdfs(o, F, out, sid, when):
    import report_v4 as R
    base = os.path.splitext(os.path.abspath(out))[0]; res = {}
    def doc(path, story):
        SimpleDocTemplate(path, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch,
                          title=f"IAM sample report {sid}", author="IAM chain v4").build(story); return path
    # researcher
    st = _head(o, sid, when, "Researcher") + [P("At a glance", "h2")]
    st.append(_tbl([[P("<b>Instrument</b>"), P("<b>Question it answers</b>"), P("<b>Reading</b>"), P("<b>State</b>"), P("<b>Status</b>")]]
                   + [[P(f"<b>{a}</b>"), P(b), P(f"<b>{_cap(v)}</b>"), P(s_, "small"), P(x, "small")] for a, b, v, s_, x in R.glance_rows(o)], [1.35, 1.45, 1.25, 1.55, 1.7]))
    _ri = R.report_text()["intro"]; st += [P(html.escape(_ri["title"]), "h2")] + [y for x in _ri["paragraphs"] for y in (P(html.escape(x), "small"), Spacer(1, 5))]
    ph = R.physics_rows(o)
    if ph:
        st += [P("The physics behind each reading", "h2"), P(R.PHYS_INTRO), Spacer(1, 4),
               _tbl([[P("<b>Instrument</b>"), P("<b>What was measured</b>"), P("<b>The physics</b>")]] + [[P(f"<b>{a}</b>"), P(b), P(c)] for a, b, c in ph], [0.8, 3.1, 3.4])]
    sh = o.get("cell_shares") or {}
    if sh.get("cells"):
        st += [P("Cell shares: IAM-Deconvolver against IAM-Atlas v2.1", "h2"),
               _tbl([[P("<b>Cell</b>"), P("<b>Share</b>"), P("<b>Range (information)</b>"), P("<b>Status</b>")]]
                    + [[P(R.cellname(r["cell"])), P(f"<b>{100 * r['share']:.1f} %</b>"), P(f"{100 * r['interval_95'][0]:.1f} to {100 * r['interval_95'][1]:.1f} %"),
                        P(r["status"] if r["status"] != "development" else R.untested(r["cell"], "the IAM-Deconvolver", noun="shares"), "small")]
                       for r in sorted(sh["cells"], key=lambda r: -r["share"])], [1.9, 1.0, 1.7, 2.7])] + _explain(R, "v4-shares")
    for _i, _t, _in, _hd, _rw, _nt in R.detail_tables(o):   # 2026-10-23: every instrument, from the same source as the HTML report
        blk = [P(html.escape(_t), "h2"), P(html.escape(_in), "small")]
        if _rw:
            n = len(_hd); wd = [7.2 / n] * n
            blk.append(_tbl([[P(f"<b>{html.escape(str(x))}</b>") for x in _hd]] + [[P(html.escape(str(x)), "small") for x in r] for r in _rw], wd))
        if _nt: blk.append(P(html.escape(_nt), "small"))
        blk += _explain(R, _i)
        st += [KeepTogether(blk)] if len(_rw) < 12 else blk
    for k, t_ in (("met_a", "Met-A on its gauge"), ("iam_a", "Maintenance error rate on its gauge"), ("cscore", "C-Score on its bar")):
        i = _img(F.get(k))
        if i: st += [KeepTogether([P(t_, "h2"), i])]
    c = o.get("changes_sky") or {}
    if c.get("drawn") and c.get("png") and os.path.exists(c["png"]):
        import report_v4 as R4
        st += [KeepTogether([P("What changed: the sample laid over its reference", "h2"), _img(c["png"], 6.4), P(R4.SKY_CAP, "small")])]
    if R._SEQ[0]:   # edit 235: every sequencing instrument, explained, with its physics and credits
        st += [P("How each instrument works (sequencing)", "h2"), P("Every instrument the chain ran on this sample, in the field's terms, with the step of IAM's Law it rests on and the credit for every method it borrows.", "small")]
        for _t, _e in R.instruments_seq(): st += [KeepTogether([P("<b>" + html.escape(_t) + "</b>")] + [P("<b>" + html.escape(l) + ".</b> " + html.escape(x), "small") for l, x in _e if x])]
    res["researcher"] = doc(base + "_researcher.pdf", st)
    # plain
    st = _head(o, sid, when, "Plain") + [P("The readings, in plain words", "h2"),
          P("Each gauge runs from 0, the floor (the least error one ATP can buy; no reading falls below it), through 1, the reference point, "
            "to saturation, the most the scale can register. A cell working as its reference sits in the green band around 1. Moving right means the marks are being lost.")]
    if sh.get("cells"):
        top = sorted(sh["cells"], key=lambda r: -r["share"])[:4]
        st += [P("Which cells are in the sample", "h2"), P(", ".join(f"{R.cellname(r['cell'])} {100 * r['share']:.0f} %" for r in top) + ", read against the 79-cell IAM-Atlas v2.1.")]
    for key, name, say in (("met_a", "Met-A", "How far the neutrophils' tagging level sits from its reference."),
                           ("iam_a", "Maintenance error rate", "Whether each methylated CpG is still held, read against IAM's Law at this sample's own layout: no control samples are needed."),
                           ("cscore", "C-Score", "Whether the changes are scattered, as in reference cells, or clustered along the genome.")):
        i = _img(F.get(key))
        if i: st += [KeepTogether([P(name, "h2"), i, P(say)])]
        elif key == "met_a" and str((o.get("met_a") or {}).get("state", "")).startswith("withheld"):
            st += [P("Met-A", "h2"), P("No reading on this sample: the array's own noise check could not confirm it was clean enough to read, so Met-A held back rather than guess.")]
    c = o.get("changes_sky") or {}
    if c.get("drawn") and c.get("png") and os.path.exists(c["png"]):
        st += [KeepTogether([P("The sample on the sphere", "h2"), _img(c["png"], 5.6),
                             P("Each point is one place in the genome. Gray means the same as the reference cell. Color means different: a few scattered "
                               "colored points are ordinary; colored patches mean the changes are bunched together along the genome.")])]
    res["plain"] = doc(base + "_plain.pdf", st)
    return res


# ===== IAMCell report PDFs (2026-12-11): researcher and plain, from report_v4's blocks =====
S.update({k: ParagraphStyle(k, **{"fontName": "DV", **v}) for k, v in dict(
    cell=dict(fontSize=7.2, leading=9.0, textColor=INK), cellh=dict(fontSize=7.2, leading=9.0, textColor=INK, fontName="DVB"),
    key=dict(fontSize=6.4, leading=8.0, textColor=SUB)).items()})
def _cellp(x, st="cell"):
    t = html.escape(str(x)).replace("\n", "<br/>")
    return Paragraph(__import__('public_wording').scrub(t), S[st])   # PUBLIC-WORDING (2026-12-31)
def blocks_to_flowables(K, width_in=7.3):
    """report_v4 blocks -> reportlab flowables (one renderer for the one-button report and the researcher report)."""
    out = []
    for b in K:
        if b[0] == "h2": out.append(P(html.escape(b[1]), "h2"))
        elif b[0] == "p": out.append(P(b[1], "body")); out.append(Spacer(1, 3))
        elif b[0] == "note": out.append(P(html.escape(b[1]) if "<" not in b[1] else b[1], "small")); out.append(Spacer(1, 3))
        elif b[0] == "flag": out.append(P(html.escape(b[1]), "flag")); out.append(Spacer(1, 4))
        elif b[0] == "table":
            ws = list(b[3]); sc = width_in / sum(ws); ws = [w * sc for w in ws]
            rows = [[_cellp(x, "cellh") for x in b[1]]] + [[_cellp(c) for c in r] for r in b[2]]
            if len(rows) > 1 or b[1]: out.append(_tbl(rows, ws)); out.append(Spacer(1, 4))
        elif b[0] == "img":
            i = _img(b[1], min(b[2], width_in))
            if i: out.append(i); out.append(Spacer(1, 3))
    return out

def build_law_pdfs(K, KP, out, sid, head):
    base = os.path.splitext(os.path.abspath(out))[0]; res = {}
    def foot(c, d):
        c.saveState(); c.setFont("DV", 7); c.setFillColor(SUB)
        c.drawString(0.6 * inch, 0.35 * inch, f"IAMCell sample report \u00b7 {sid} \u00b7 research use only, not a diagnostic test"); c.drawRightString(letter[0] - 0.6 * inch, 0.35 * inch, f"page {d.page}"); c.restoreState()
    def doc(path, story):
        SimpleDocTemplate(path, pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.55 * inch, bottomMargin=0.6 * inch,
                          title=f"IAMCell sample report {sid}", author="IAMCell").build(story, onFirstPage=foot, onLaterPages=foot); return path
    top = [P(html.escape(head), "meta"), P(f"IAMCell sample report: {html.escape(str(sid))}", "h1"),
           P("The cell's writing on IAM's Law, read on one sample", "sub"), Spacer(1, 4),
           P("<b>Research use only. Not a diagnostic test.</b> Every reading is placed on IAM's Law: the floor (the least writing a cell can run on) at the left, "
             "1 (the law's reference point) in the middle, the ceiling (every identity site at a coin flip) at the right. Each number carries the bundle key it was read from.", "note"), Spacer(1, 6)]
    res["researcher"] = doc(base + "_researcher.pdf", top + blocks_to_flowables(K))
    res["plain"] = doc(base + "_plain.pdf", [P(html.escape(head), "meta"), P(f"Sample summary: {html.escape(str(sid))}", "h1"), Spacer(1, 4)] + blocks_to_flowables(KP)
                       + [Spacer(1, 6), P("<b>Research use only. Not a diagnostic test.</b> A reading outside its operating range is an exceedance to monitor and re-check; it is not a medical finding. "
                                          "The full readings, with their uncertainties and the bundle keys, are in the researcher report.", "note")])
    return res