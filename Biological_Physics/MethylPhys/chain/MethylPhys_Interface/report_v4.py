#!/usr/bin/env python3
"""Report for chain v4 (2026-10-17; two views 2026-10-18). One self-contained HTML page per sample, and the same report as two PDFs.

Two views of the same readings (author 2026-10-16/18: researchers get the table, everyone else the gauge): the RESEARCHER view opens first
(results table; the physics behind each reading; the sample's sky beside its cell's healthy sky from IAM-Atlas v2.1; one section
per instrument), and the PLAIN view (the floor-to-ceiling gauges, one sentence each, and the sky). The technical record follows both.

Front: the reading at a glance (every commissioned instrument, its reading, its state and its commissioning status), then one section per
instrument: the cell shares (IAM-Deconvolver against IAM-Atlas v2.1), Met-A on its gauge, the C-Score with its departures drawn on the
HEALPix sphere, and IAM-A against the sample's own reference on its gauge. Back: the technical record, the complete chain v3 report
(intake, calibration, tare, noise gate, red flags, safeguards, integrity, inventory, run it yourself), every section id unchanged so the
release check reads it as before. Research use; not a diagnostic test."""
import html, os, re, datetime, json, math, base64
import report_v3 as R3
import sys as _sys; _sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import stage_law_constants as LC   # IAM's Law from M (CHAINAUDIT 2026-12-06)
import report_figs_v4 as RF
HERE = os.path.dirname(os.path.abspath(__file__)); CH = os.path.join(HERE, "..")
from report_v3 import CLAIM_SCAN, REPORT_SECTIONS   # noqa: F401  (the same prose rule and section ids)
E = html.escape
CSS = """<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:960px;margin:24px auto;color:#1d2330;line-height:1.45;padding:0 16px}
h1{font-size:26px;margin:4px 0}h2{font-size:19px;border-bottom:2px solid #1d2330;padding-bottom:4px;margin-top:34px}
.meta{color:#556;font-size:13px}.note{background:#f4f6fa;border-left:4px solid #3a5a9b;padding:8px 12px;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 9px;border-bottom:1px solid #dde2ea;text-align:left;vertical-align:top}
th{background:#f4f6fa;font-weight:600}.chip{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600}
.com{background:#dff3e4;color:#17602b}.dev{background:#fff1d6;color:#7a5200}.ref{background:#fde2e2;color:#8a1f1f}.na{background:#eceff3;color:#556}
.bar{background:#3a5a9b;height:12px;border-radius:2px}.bt{background:#eceff3;width:240px;border-radius:2px}.big{font-size:22px;font-weight:700}
.tech{margin-top:46px;border-top:3px double #1d2330;padding-top:8px}.tech h2{font-size:16px}img{max-width:100%}
.sub2{font-size:15px;color:#3a5a9b;margin:2px 0 10px;font-weight:600;letter-spacing:.2px}
.views{margin:18px 0 6px}.views input{display:none}.views label{display:inline-block;padding:6px 16px;border:1px solid #9aa3b2;cursor:pointer;font-size:14px;margin-right:-1px}
.views label:first-of-type{border-radius:6px 0 0 6px}.views label:last-of-type{border-radius:0 6px 6px 0}
#vr:checked~.vbar label[for=vr],#vp:checked~.vbar label[for=vp]{background:#1d2330;color:#fff}
#vr:checked~.plain{display:none}#vp:checked~.research{display:none}
.phys td:first-child{white-space:nowrap;font-weight:600}.phys .eq{font-family:Georgia,serif}
.pair{display:flex;gap:10px;flex-wrap:wrap}.pair figure{flex:1 1 440px;margin:0}.pair figcaption{font-size:12.5px;color:#556;margin-top:2px}
.plain p.say{font-size:15.5px;margin:4px 0 18px}
@media print{.vbar{display:none}.plain,.research{display:block!important}.plain{page-break-before:always}}
.explain{background:#f5f7fa;border-left:3px solid #8a96a8;padding:6px 12px;margin:10px 0 18px}.explain p{margin:5px 0;font-size:14px}</style>"""
def _uri(path): return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode() if path and os.path.exists(path) else None
def _H(p): return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
def _sci(v):
    m_, e_ = f"{v:.1e}".split("e"); return f"{m_}&times;10<sup>{int(e_)}</sup>"
def _marks(): return json.load(open(os.path.join(CH, "Runtime Matrices", "Gauge", "cell_gauge_marks_v1.json"), encoding="utf-8"))

_NAMES = {"cd4 t cells": "CD4 T cells", "cd8 t cells": "CD8 T cells", "b cells": "B cells", "nk cells": "NK cells", "neutrophils": "Neutrophils", "monocytes": "Monocytes"}
def _href():   # Met-A's healthy reference in bits per site, read from its frozen file (key 'floor'; it is the middle mark), never typed
    import json as _j; return float(_j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Runtime Matrices", "Met_A_Floors", "metA_floors_v1_3.json")))["platforms"]["EPIC"]["neutrophils"]["floor"])
def cellname(c):   # 2026-10-18: cell types printed as a reader writes them (the data keeps the atlas's own names)
    c = str(c); return _NAMES.get(c.lower(), c[:1].upper() + c[1:])
def untested(what, inst, shown=True, noun="score"):   # author 2026-10-18: one plain sentence for a reading outside the commissioned scope
    w = cellname(what) if what.lower() in _NAMES else what   # (the run record keeps status "development"; checks and scoring unchanged)
    if not shown: return f"{inst} is not yet officially commissioned on {w}."
    lead = "This share is" if noun == "shares" else "This score is"
    return f"{lead} preliminary until {inst} is officially commissioned on {w}."
def chip(status):
    s = str(status or "").lower()
    k = "com" if s.startswith("commissioned") else "ref" if s.startswith(("refused", "withheld", "not read")) else "na" if s.startswith("not run") else "dev"
    return f"<span class='chip {k}'>{E(str(status))}</span>"

def _glance(o):
    return "<table><tr><th>Instrument</th><th>Question it answers</th><th>Reading</th><th>State</th><th>Status</th></tr>" + "".join(
        f"<tr><td><b>{E(a)}</b></td><td>{E(b)}</td><td class='big'>{E(v)}</td><td>{E(s)}</td><td>{chip(st)}</td></tr>" for a, b, v, s, st in glance_rows(o)) + "</table>"

def glance_rows(o):
    sh, m, c, t, q = o.get("cell_shares") or {}, o.get("met_a") or {}, o.get("met_a_cscore") or {}, o.get("tare") or {}, o.get("iam_a") or {}
    rows = []
    cfr = (o.get("cells_found") or {}).get("cells") or []   # 2026-11-07 (author): the result is each cell found, first
    if cfr: rows.append(("Each cell found", "Each cell the IAM-Deconvolver found, read against its own healthy profile in the atlas (Met-A; the table 'Each cell found')",
                         ", ".join(f"{cellname(x['cell'])} {x['met_a']:.3f}" for x in cfr if x.get("met_a") is not None)[:300] or "no cell readable at its identity sites",
                         "; ".join(f"{cellname(x['cell'])}: {x['met_a_state']}" for x in cfr if x.get("met_a_state"))[:300],
                         ("commissioned for " + cellname(cfr[0]["cell"]) + " (sorted sample, this platform); every other row development") if str(cfr[0].get("met_a_status", "")).startswith("commissioned") else "development, not commissioned"))
    if sh.get("cells"):
        top = sorted(sh["cells"], key=lambda r: -r["share"])[:3]
        rows.append(("IAM-Deconvolver", "Which cells, in what shares", ", ".join(f"{cellname(r['cell'])} {100*r['share']:.1f} %" for r in top), "",
                     "commissioned (neutrophils, monocytes, CD4 T, CD8 T)" if any(x.get("status") == "commissioned" for x in sh["cells"])
                     else untested(f"a panel of {len(sh['cells'])} cell types", "the IAM-Deconvolver", noun="shares")))
    elif sh: rows.append(("IAM-Deconvolver", "Which cells, in what shares", "", "", "withheld: " + str(sh.get("withheld", ""))))
    else: rows.append(("IAM-Deconvolver", "Which cells, in what shares", "", "", "not run (no array input)"))
    if m.get("A") is not None:
        wh = str(m.get("state", "")).startswith("withheld")
        val = "no reading" if wh else (f"A_rel {t['A_rel']}" if t.get("A_rel") is not None else f"A {m['A']} ({_tl(o)})")
        st = "commissioned" if m.get("commissioning") else untested(m.get("specimen") or "whole blood", "Met-A", shown=not str(m.get("state", "")).startswith("withheld"))
        rows.append(("Met-A", "How far the neutrophil's tagging level has moved", val,
                     "withheld by the array's noise check" if wh else str(t.get("state") or m.get("state", "")).split(". ")[0][:140], st))
    elif o.get("met_a") is not None or o.get("refusal"):
        rows.append(("Met-A", "How far the neutrophil's tagging level has moved", "", "", "refused: " + str(o.get("refusal") or m.get("reason", ""))))
    else: rows.append(("Met-A", "How far the neutrophil's tagging level has moved", "", "", "not run (no array input)"))
    ec = o.get("met_a_each_cell") or {}
    if ec.get("cells"):   # 2026-10-22: Met-A for each cell of a whole blood, against IAM-Atlas v2.1 in the person's own shares (development, flagged)
        rd = [x for x in ec["cells"] if x.get("A") is not None]
        rows.append(("Met-A, each cell", "How far each blood cell's tagging level has moved (against IAM-Atlas v2.1 in this person's own cell mix)",
                     ", ".join(f"{cellname(x['cell'])} {x['A']:.3f}" for x in rd) + (f" ({_tl(o)})" if rd else ""), "",
                     untested("each blood cell in whole blood", "Met-A")))
    mw = o.get("met_a_whole") or {}
    if mw.get("A") is not None:   # 2026-10-23: Met-A for the whole sample over every atlas site (development, flagged)
        bp = mw.get("by_place") or {}
        rows.append(("Met-A, whole sample", "Has the sample as a whole departed from its own expected healthy self, over every atlas site",
                     f"A {mw['A']} ({mw['sites']:,} sites; " + "; ".join(f"{k} {v['A']}" for k, v in bp.items() if v) + ")", "",
                     "development, not commissioned; " + str(mw.get("state") or _tl(o))))
    elif mw.get("reason"): rows.append(("Met-A, whole sample", "Has the sample as a whole departed", "", "", "not read: " + str(mw.get("reason"))[:120]))
    te = (o.get("territories") or {}).get("sets") or {}
    if any(v.get("A") is not None for v in te.values()):   # 2026-10-23: cancer's own territories (development, flagged)
        rows.append(("Territories", "Gains at islands every healthy cell keeps unmarked; losses in loosely held domains",
                     "; ".join(f"{k} A {v.get('A')}, level change {v.get('level_change'):+}" for k, v in te.items() if v.get("A") is not None), "",
                     "development, not commissioned; " + _tl(o)))
    sp = o.get("info_sphere") or {}
    if sp.get("territories_read"):   # 2026-10-23: the information sphere, on by default (development, flagged)
        rows.append(("Information sphere", "Which cell programs moved, and how far the sample sits from its own expected healthy self",
                     f"{sp.get('territories_changed')} of {sp.get('territories_read')} territories changed; distance {sp.get('fisher_rao_rms_rad')} rad", "",
                     "development, not commissioned (page " + str(sp.get("html") or "") + ")"))
    elif sp.get("reason"): rows.append(("Information sphere", "Which cell programs moved", "", "", "not drawn: " + str(sp.get("reason"))[:120]))
    if c.get("C") is not None:
        val = f"C_rel {c['C_rel']}" if c.get("C_rel") is not None else f"C {c['C']} ({_tl(o)})"
        st = ("commissioned" if c.get("commissioning") else "not tared: needs 3 same-run healthy references" if c.get("C_rel") is None and o.get("specimen") == "whole blood"
              else untested(o.get("specimen") or "this specimen", "the C-Score"))
        rows.append(("C-Score, commissioned", "Are the neutrophil's departures clustered or scattered", val, str(c.get("C_call") or ""), st))
    else: rows.append(("C-Score, commissioned", "Are the neutrophil's departures clustered or scattered", "", "", "not run" if not o.get("met_a") else "not read: " + str(c.get("reason", ""))))
    ce = o.get("cscore_each_cell") or {}; wg = ce.get("whole_genome") or {}   # 2026-10-23: the other three C-Scores, Group-A and the globe, always listed
    rows.append(("C-Score, whole genome", "Are the departures clustered, over every atlas site", f"C {wg['C']}" if wg.get("C") is not None else "", "", "development, not commissioned" if wg.get("C") is not None else "not read: " + str(ce.get("reason") or "no cell shares")))
    each = [x for x in ce.get("cells", []) if x.get("C") is not None]
    rows.append(("C-Score, each cell", "Are each cell's departures clustered", ", ".join(f"{cellname(x['cell'])} {x['C']:.3f}" for x in sorted(each, key=lambda x: -(x.get("share") or 0))[:6]), "", "development, not commissioned" if each else "not read"))
    qc = (q or {}).get("cscore") or {}
    rows.append(("C-Score, held errors", "Are the held-error departures clustered, region by region", f"C {qc['C']}" if qc.get("C") is not None else "", "", "development" if qc.get("C") is not None else "not run (needs sequencing input)"))
    g = o.get("globe") or {}
    rows.append(("Globe", "Where on the genome the sample changed", f"{g.get('blocks_changed')} of {g.get('blocks'):,} blocks changed" if g.get("drawn") else "", "", "development, not commissioned" if g.get("drawn") else "not drawn: " + str(g.get("reason") or "")[:120]))
    ga = o.get("group_a") or {}
    rows.append(("Group-A", "Does this person's group differ from its healthy group", str(ga.get("reading") or ""), "", str(ga.get("status") or "a group reading: shown in the series summary when this sample is read as one member of a series")))
    _mq = "Is each methylated CpG still held, against IAM's Law at the sample's own layout"   # wiring 2026-12-09 (### WIRE-MAINT): one maintenance reading
    if q.get("maintenance_error_rate") is not None:
        rows.append(("Maintenance error rate", _mq, f"{q['maintenance_error_rate']:.4f} ± {q['maintenance_error_rate_se']:.4f}", str(q.get("state") or ""), "development: read on IAM's Law, no control samples"))
    elif q: rows.append(("Maintenance error rate", _mq, "", "", "not read: " + str(q.get("refusal", ""))))
    else: rows.append(("Maintenance error rate", _mq, "", "", "not run (no sequencing input)"))
    return rows

def _shares(o):
    sh = o.get("cell_shares")
    if not sh: return ""
    h = "<h2 id='v4-shares'>Cell shares: IAM-Deconvolver against IAM-Atlas v2.1</h2>"
    if not sh.get("cells"): return h + f"<p>{chip('withheld')} {E(str(sh.get('withheld')))}</p>"
    rows = "".join(f"<tr><td>{E(cellname(r['cell']))}</td><td><div class='bt'><div class='bar' style='width:{max(1, int(240*r['share']))}px'></div></div></td>"
                   f"<td><b>{100*r['share']:.1f} %</b></td><td>{100*r['interval_95'][0]:.1f} to {100*r['interval_95'][1]:.1f} %</td><td>{chip(r['status'] if r['status'] != 'development' else untested(r['cell'] if 'cell' in r else 'this cell type', 'the IAM-Deconvolver', noun='shares'))}</td></tr>"
                   for r in sorted(sh["cells"], key=lambda r: -r["share"]))
    return (h + f"<table><tr><th>Cell</th><th></th><th>Share</th><th>Range (information)</th><th>Status</th></tr>{rows}</table>"
            f"<p class='note'>Read on {sh.get('sites_used')} of {sh.get('markers')} marker sites. Each cell's healthy profile, with its uncertainty and the spread "
            "between people, comes from the 79-cell atlas fitted as one model across 21 public sources. Commissioned on mixtures from a laboratory the "
            "atlas never saw: median share error 0.016. The ranges are printed as information; they are not calibrated.</p>")

def _meta(o):
    m, t = o.get("met_a") or {}, o.get("tare") or {}
    if m.get("A") is None: return ""
    gA = t.get("A_rel") if t.get("A_rel") is not None else (m["A"] if m.get("specimen") not in ("whole blood", "buffy coat") else None)
    if str(m.get("state", "")).startswith("withheld"): gA = None   # the noise gate withholds the state: no gauge is drawn (as the v3 record)
    _f = (o.get("_figs") or {}).get("met_a")
    return ("<h2 id='v4-met-a'>Met-A: the neutrophil's tagging level on the gauge</h2>" + (f"<img alt='Met-A gauge' src='{_uri(_f)}'>" if _f else "")
            + f"<p>State: <b>{'withheld by the array&#39;s noise check' if str(m.get('state', '')).startswith('withheld') else E(str(t.get('state') or m.get('state', '')))}</b></p>"
            + f"<p>{chip('commissioned' if m.get('commissioning') else untested(m.get('specimen') or 'whole blood', 'Met-A', shown=not str(m.get('state', '')).startswith('withheld')))}</p>")

def _cscore(o):
    c, k = o.get("met_a_cscore") or {}, o.get("cscore_sky") or {}
    if c.get("C") is None: return ""
    _f = (o.get("_figs") or {}).get("cscore")
    img = (f"<img alt='C-Score bar' src='{_uri(_f)}'>" if _f else "") + _skypair(o)
    val = c.get("C_rel") if c.get("C_rel") is not None else c.get("C")
    return (f"<h2 id='v4-cscore'>C-Score: clustered or scattered</h2><p class='big'>{'C_rel' if c.get('C_rel') is not None else 'C'} {E(str(val))}</p>"
            f"<p>{chip('commissioned' if c.get('commissioning') else ('not tared: needs 3 same-run healthy references (whole blood is its commissioned scope)' if o.get('specimen') == 'whole blood' and c.get('C_rel') is None else untested(o.get('specimen') or 'this specimen', 'the C-Score')))} {E(str(c.get('C_call', c.get('C_rel_reason', ''))))}. "
            "Healthy reads near 1; above 1.152 is a clustered departure.</p>" + img)

def _iama(o):
    """The maintenance error rate (wiring 2026-12-09, ### WIRE-MAINT): the sample's held error at its firm methylated CpGs over IAM's Law's held error
    at the sample's own domain looseness and loose share (control-free; only the laboratory's calibration term is measured), with its counting
    standard error and the operating range (counting plus the person-to-person width, k = 2)."""
    q = o.get("iam_a") or {}
    if not q or q.get("stage") not in ("Q2", "Q"): return ""
    h = "<h2 id='v4-iam-a'>Maintenance error rate: methylated CpGs against IAM's Law</h2>"
    if q.get("maintenance_error_rate") is None: return h + f"<p>{chip('not read')} {E(str(q.get('refusal', '')))}</p>"
    _f = (o.get("_figs") or {}).get("iam_a"); lo, hi = q["operating_range"]
    return (h + (f"<img alt='maintenance error rate gauge' src='{_uri(_f)}'>" if _f else "")
            + f"<p>{chip('development')} <b>{q['maintenance_error_rate']:.4f} &plusmn; {q['maintenance_error_rate_se']:.4f}</b>, {E(str(q.get('state')))} "
            f"(operating range {lo:.3f} to {hi:.3f} around the reference point 1). Held error {q.get('measured_held_error')} at the firm methylated CpGs against "
            f"{q.get('law_expected_held_error')} from IAM's Law at this sample's own domain looseness and loose share ({q.get('loose_share')}), on the laboratory's "
            f"calibration term {q.get('laboratory_term')}; {q.get('held_errors_counted')} held errors counted. {E(str(q.get('scope') or ''))}. No control samples are used.</p>")


def _iama_derived(q):
    """Retired (wiring 2026-12-09, ### WIRE-MAINT): the derived-line reading is no longer carried in the block; kept as a name for older callers."""
    return ""


def _layout(o):
    """How the losses are laid out along the molecules (overhaul E2a): values the count already makes, shown for information; no judgment uses them."""
    q = o.get("iam_a") or {}; c = q.get("count") or {}; st = q.get("sites") or {}
    if not c or q.get("stage") != "Q2": return ""
    R = []
    if c.get("loss_run_ratio") is not None:
        lr = c.get("loss_runs") or {}; ob, ex = lr.get("obs") or {}, lr.get("exp") or {}
        R.append(("Run lengths", f"{c['loss_run_ratio']:.3f}", "lost marks in runs, against runs of independent losses (1: independent)"
                  + (f"; runs of two {ob.get('2', 0):,} seen, {ex.get('2', 0):,.0f} expected" if ob else "")))
        for _k, _lab in (("loss_run_excess_2", "two or more"), ("loss_run_excess_3", "three or more")):   # edit 230
            if c.get(_k) is not None: R.append((f"Runs of {_lab}", f"{c[_k]:.2f}", f"lost marks in runs of {_lab}, seen over expected for independent losses (1: independent)"))
    if c.get("held_err_firm_tiles") is not None and c.get("held_err_loose_tiles") is not None:
        tn = c.get("tile_line_n") or {}
        R.append(("The line, tile by tile", f"{c['held_err_firm_tiles']:.4f} / {c['held_err_loose_tiles']:.4f}",
                  f"held error in firm and in loose tiles ({tn.get('firm', 0):,} and {tn.get('loose', 0):,} tiles)"))
    if c.get("loss_dispersion") is not None:
        R.append(("Spread over molecules", f"{c['loss_dispersion']:.3f}", f"variance of losses per molecule over the counting variance ({c.get('loss_dispersion_molecules') or 0:,} molecules; 1: losses spread evenly)"))
    for k, lab in (("islands", "Islands meter"), ("epitoc2", "Clock sites")):
        x = st.get(k) or {}
        if x.get("gain_err") is not None:
            R.append((lab, f"{x['gain_err']:.4f}", f"stray marks at sites kept unmarked ({x.get('gain_opp', 0):,} chances); held error {x.get('held_err') if x.get('held_err') is not None else '-'} ({x.get('held_opp', 0):,} chances)"))
    if not R: return ""
    h = "<h2 id='v4-layout'>How the losses are laid out along the molecules</h2>"
    return (h + f"<p>{chip('in development')} Shown for information; no state above uses them.</p><table><tr><th>Reading</th><th>Value</th><th>What it is</th></tr>"
            + "".join(f"<tr><td>{E(a)}</td><td>{E(b)}</td><td>{E(d)}</td></tr>" for a, b, d in R) + "</table>")


def _coupling(o):
    k = o.get("coupling_a") or {}
    if not k: return ""
    h = "<h2 id='v4-coupling'>Nearest-neighbor coupling: do errors cluster along a molecule?</h2>"
    if k.get("A") is None:
        return h + f"<p>{chip('in development')} Coupling {k.get('coupling')} (1 when errors fall independently). {E(str(k.get('reason', '')))}</p>"
    _f = (o.get("_figs") or {}).get("coupling")
    return (h + (f"<img alt='coupling gauge' src='{_uri(_f)}'>" if _f else "")
            + f"<p>{chip('in development')} <b>{E(str(k.get('state')))}</b> (Normal {k['band']['lo']:.3f} to {k['band']['hi']:.3f}). Coupling {k['coupling']:.3f} "
              f"against {k['healthy']:.3f} for healthy {E(cellname(str(k.get('cell'))))}; 1 on this gauge is the healthy cell, above it errors cluster more, "
              f"below it they fall more independently.</p>")

def _figs(o, base):
    """The gauge pictures for this sample (PNG beside the report); a withheld or unread instrument gets none."""
    F, G = {}, _marks(); m, t, c, q = o.get("met_a") or {}, o.get("tare") or {}, o.get("met_a_cscore") or {}, o.get("iam_a") or {}
    gA = t.get("A_rel") if t.get("A_rel") is not None else (m.get("A") if m.get("specimen") not in ("whole blood", "buffy coat") else None)
    if m.get("A") is not None and gA is not None and not str(m.get("state", "")).startswith("withheld"):
        st = str(t.get("state") or m.get("state", "")).split(":")[0].split("(")[0].strip()[:40]
        F["met_a"] = RF.gauge_png(base + "_gauge_met_a.png", "Met-A", float(gA), float(G["floor"]["A"]), float(G["full_surface"]["Met-A"]), (0.95, 1.05),
                                  f"neutrophils, {o.get('specimen', '')}", st)
    if c.get("C") is not None:
        cv = c.get("C_rel") if c.get("C_rel") is not None else None
        F["cscore"] = RF.cscore_png(base + "_gauge_cscore.png", cv, 1.152, 0.877, f"{o.get('specimen', '')}",
                                    str(c.get("C_call") or ("not tared: no reading on the band" if cv is None else "")))
    if q.get("maintenance_error_rate") is not None and q.get("operating_range") and q.get("floor") is not None:   # wiring 2026-12-09 (### WIRE-MAINT): the one maintenance reading, from its block
        F["iam_a"] = RF.gauge_png(base + "_gauge_maintenance.png", "maintenance error rate", float(q["maintenance_error_rate"]), float(q["floor"]), float(q["ceiling"]),
                                  (float(q["operating_range"][0]), float(q["operating_range"][1])), "the sample against IAM's Law at its own layout", str(q.get("state") or ""),
                                  ends=("0  lower fixed point\nbelow it a cell can no longer hold its identity", "{ceiling:.2f}  upper fixed point\nevery identity site at a coin flip"),
                                  ref_text="1  reference point (IAM's Law)", band_text="operating range around 1, the reference point from IAM's Law", needle_ha="auto")
    k = o.get("coupling_a") or {}
    if k.get("A") is not None and k.get("ceiling") and (k.get("band") or {}).get("lo") is not None:
        F["coupling"] = RF.gauge_png(base + "_gauge_coupling.png", "coupling-A", float(k["A"]), 0.0, float(k["ceiling"]), (k["band"]["lo"], k["band"]["hi"]),
                                     f"{cellname(k.get('cell', ''))}, against healthy coupling", str(k.get("state", "")),
                                     ends=("0  floor\nno two errors are ever neighbors", "{ceiling:.2f}  every molecule's errors in one run\nthis sample's most clustered arrangement"))
    return F

PHYS_INTRO = ("One law runs under every reading here: a mark held against thermal noise costs energy, and the loss of that hold shows as entropy, "
              "in bits. Each reading is a ratio to its healthy reference, so healthy reads 1. Its gauge runs from 0, the floor (below it a cell can no "
              "longer hold its identity), to saturation, the most the scale can register (every identity site fully scrambled). Both ends are derived "
              "from physics, not fitted to data.")
def _physics(o):
    rows = physics_rows(o)
    if not rows: return ""
    return ("<h2 id='v4-physics'>The physics behind each reading</h2><p>" + PHYS_INTRO + "</p>"
            "<table class='phys'><tr><th>Instrument</th><th>What was measured</th><th>The physics</th></tr>"
            + "".join(f"<tr><td>{E(a)}</td><td>{b}</td><td>{c_}</td></tr>" for a, b, c_ in rows) + "</table>")

def physics_rows(o):
    """Each reading in the physics it rests on. Every number from this run's record or a committed reference file."""
    G = _marks(); M = LC.M; rows = []; m, t, c, q = o.get("met_a") or {}, o.get("tare") or {}, o.get("met_a_cscore") or {}, o.get("iam_a") or {}
    if q.get("maintenance_error_rate") is not None and q.get("measured_held_error") and q.get("law_expected_held_error"):   # wiring 2026-12-09 (### WIRE-MAINT): one maintenance reading on IAM's Law
        e, ep, L = float(q["measured_held_error"]), float(q["law_expected_held_error"]), float(q.get("loose_share") or 0)
        rows.append(("Maintenance error rate", f"Held error &epsilon; = {e:.4f} at the firm methylated CpGs (isolated losses on held molecules). "
                     f"IAM's Law at this sample's own domain looseness and loose share L = {L:.3f} gives &epsilon;<sub>law</sub> = {ep:.4f}; on the laboratory's term T = {q.get('laboratory_term')}, "
                     f"<b>maintenance error rate = &epsilon;/(T &epsilon;<sub>law</sub>) = {float(q['maintenance_error_rate']):.3f} &plusmn; {float(q['maintenance_error_rate_se']):.3f}</b>, {E(str(q.get('state')))}.",
                     f"In bits: H(&epsilon;) = {_H(e):.3f} bits per site. Holding energy E/kT = ln((1&minus;&epsilon;)/&epsilon;) = {float(LC.E_OF_EPS(e)):.2f}. "
                     f"<b>Gauge: lower fixed point {_sci(float(q['floor']))} &middot; reference point 1 &middot; upper fixed point {float(q['ceiling']):.2f}.</b> The reference point is IAM's Law from M = {M:.2f}, never control samples; "
                     f"the operating range {q['operating_range'][0]:.3f} to {q['operating_range'][1]:.3f} is the sample's own counting plus the person-to-person width (k = 2). "
                     "The upper fixed point: every identity site at a coin flip (the full surface)."))
    if m.get("A") is not None and str(m.get("state", "")).startswith("withheld"):
        rows.append(("Met-A", "No reading: the noise gate withheld the state on this array (" + E(str(m["state"]).split(":", 1)[-1].split("(")[0].strip()) + ").",
                     "A reading is given only when enough of the array's noise sites are measured to show the array is clean enough to read."))
    elif m.get("A") is not None:
        a = t.get("A_rel") if t.get("A_rel") is not None else m["A"]
        ref_txt = (f"Healthy 1 is the median of this run's {t.get('n_refs')} healthy references (their own Met-A {float(t['reference_median']):.3f}). "
                   if t.get("A_rel") is not None and t.get("reference_median") is not None else "Healthy 1 is the committed healthy reference of the cell type. ")
        bits = (f"On isolated neutrophils the healthy reference is {_href():.3f} bits per site, so this reading is {float(a) * _href():.3f} bits per site. "
                if m.get("specimen") not in ("whole blood", "buffy coat") else "In whole blood the expectation is the healthy profile of each cell type, weighted by this sample's cell shares. ")
        rows.append(("Met-A", f"&lang;H(&beta;)&rang; over {m.get('n_sites', '')} identity sites of the neutrophil, divided by its healthy expectation; "
                     f"<b>{'A_rel' if t.get('A_rel') is not None else 'A'} = {float(a):.3f}</b>.",
                     f"<b>Gauge: 0 &middot; healthy 1 &middot; saturation {float(G['full_surface']['Met-A']):.2f}.</b> " + ref_txt + bits
                     + "The floor (0 on the gauge) is the least entropy a cell can carry and still hold its identity; saturation is every identity site fully scrambled."))
    if c.get("C") is not None:
        rows.append(("C-Score", f"How the departures of Met-A's identity sites cluster along the genome: the variance of the means of blocks of "
                     f"{c.get('block_sites', 10)} neighboring sites over the variance of single sites, divided by the healthy median; "
                     f"<b>{'C_rel' if c.get('C_rel') is not None else 'C'} = {float(c.get('C_rel') if c.get('C_rel') is not None else c['C']):.3f}</b>.",
                     "A ratio of clustering, so it has no derived floor or ceiling. Healthy reads near 1; the Normal band 0.877 to 1.152 was set on "
                     "617 healthy arrays from 19 studies and held in two laboratories that had no part in setting it. The sky below shows the same departures."))
    return rows

SKY_CAP = ("Gray is where this sample matches healthy neutrophils from IAM-Atlas v2.1 (the shade is the healthy cell's own tagging). Color marks only "
           "blocks of 10 neighboring identity sites, in genome order, whose mean departure is beyond the line pure chance crosses less than once in 20 "
           "samples (5 % family-wise over all blocks): red where the pattern is more disordered than healthy (marks lost), blue where it is more ordered. "
           "This is the globe's own change rule, so the flat picture and the globe count the same blocks. A picture of the reading; nothing is scored from it.")
def _skypair(o):   # the overlay replaces the side-by-side pair (author 2026-10-18: "quieten the matches and showcase the changes")
    c, a = o.get("changes_sky") or {}, o.get("atlas_sky") or {}
    if not c.get("drawn"): return ""
    hw = a.get("range_halfwidth") or {}
    sure = (f" How sure the healthy reference is at these sites: its 95 % range is half {hw['median']:.3f} wide at the median site (0 would be exact; "
            f"nine sites in ten within {hw['p90']:.3f})." if hw else "")
    return (f"<h3 id='v4-skypair'>What changed: the sample laid over its healthy reference</h3><figure><img alt='This sample laid over healthy neutrophils' "
            f"src='{_uri(c['png'])}'><figcaption>{SKY_CAP}{sure}</figcaption></figure>")

def _plain(o, F):
    sh, m, t, c, q = o.get("cell_shares") or {}, o.get("met_a") or {}, o.get("tare") or {}, o.get("met_a_cscore") or {}, o.get("iam_a") or {}
    P = ["<h2 id='v4-plain'>The readings, in plain words</h2><p>Each gauge runs from 0, the floor (below it a cell can no longer hold its identity), "
         "through 1, healthy, to saturation, the most the scale can register. Healthy cells sit in the green band around 1. Moving right means the marks are being lost.</p>"]
    if sh.get("cells"):
        top = sorted(sh["cells"], key=lambda r: -r["share"])[:4]
        P.append("<h3>Which cells are in the sample</h3><p class='say'>" + E(", ".join(f"{cellname(r['cell'])} {100 * r['share']:.0f} %" for r in top))
                 + ", read against the 79-cell IAM-Atlas v2.1.</p>")
    for key, name, say in (("met_a", "Met-A", "How far the neutrophils' tagging level sits from healthy."),
                           ("iam_a", "Maintenance error rate", "Whether each methylated CpG is still held, read against IAM's Law at this sample's own layout: no control samples are needed."),
                           ("cscore", "C-Score", "Whether the changes are scattered, as in healthy cells, or clustered along the genome.")):
        if key in F: P.append(f"<h3>{name}</h3><img alt='{name} gauge' src='{_uri(F[key])}'><p class='say'>{E(say)}</p>")
        elif key == "met_a" and str(m.get("state", "")).startswith("withheld"):
            P.append("<h3>Met-A</h3><p class='say'>No reading on this sample: the array's own noise check could not confirm it was clean enough to read, so Met-A held back rather than guess.</p>")
        elif key == "iam_a" and q: P.append(f"<h3>Maintenance error rate</h3><p class='say'>Not read: {E(str(q.get('refusal', '')).split('.')[0])}.</p>")
    k = o.get("cscore_sky") or {}
    if k.get("drawn"): P.append(f"<h3>The sample on the sphere</h3><img alt='sky' src='{_uri(k['png'])}'><p class='say'>Each dot of color is one place in the genome. "
                                "Speckle is what healthy looks like; patches mean the changes are bunched together.</p>")
    return "".join(P)


# ---- 2026-10-23 (author: "That report needs updating with ALL those tests"; "both Met-A, all 4 C-Scores, Territory Score, Group-A, IAM-A,
# Globe and Information Sphere all correctly represented"): ONE source, detail_tables(o), drawn by the HTML report AND both PDFs. Every
# instrument always has its table: a reading, or the reason it did not fire.
BLOOD_FAMILIES = ("T cells", "B and NK cells", "Myeloid cells")
def _fam_of():
    try:
        import stage_info_sphere as _IS
        return {c: n for n, _, cs in _IS.FAMILIES for c in cs}
    except Exception: return {}
def _tl(o):   # 2026-11-20 (edit 224): what an atlas-referenced reading is referenced to; sequencing has no same-run tare
    return "atlas ruler; laboratory part from this sample's own reads" if (o or {}).get("reference_rule") else "untared"
def _f(v, d=4): return "" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))
DEV = "development, not commissioned"

def detail_tables(o):
    """[(id, title, intro, header, rows, note)] - plain text cells; one per instrument, in the order the chain reads them."""
    T = []; sp_ = str(o.get("specimen") or "").lower(); F = _fam_of()
    sh = (o.get("cell_shares") or {}).get("cells") or []
    ru = o.get("atlas_ruler") or {}; mp = ru.get("maps") or {}
    cf = o.get("cells_found") or {}; cfr = cf.get("cells") or []   # 2026-11-07 (author): the result is each cell found, first
    T.append(("v4-cells-found", "Each cell found, read against its own healthy profile in the atlas",
              "The IAM-Deconvolver says which cells are in this sample; each one found is read by every instrument that can read it, against that cell's own healthy profile in the atlas, in this sample's own cell mix. This is the result. The whole-sample reading further down is a side line.",
              ["Cell", "Share", "Met-A", "Met-A state (Normal from the atlas's donors)", "Met-A status", "C-Score (limit)", "C-Score status", "Maintenance error rate", "Note"],
              [[cellname(x["cell"]), f"{100*(x.get('share') or 0):.1f} %", _f(x.get("met_a")) or "-",
                ((str(x.get("met_a_state")) + (f" ({_f((x.get('met_a_gauge') or {}).get('normal', [None, None])[0], 3)} to {_f((x.get('met_a_gauge') or {}).get('normal', [None, None])[1], 3)}; {(x.get('met_a_gauge') or {}).get('donors')} donors)" if (x.get('met_a_gauge') or {}).get('normal') else "")
                  + (" " + (x.get("met_a_gauge") or {}).get("middle_note", "") if (x.get("met_a_gauge") or {}).get("middle_note") else "")) if x.get("met_a_state") else "-"), ("commissioned" if str(x.get("met_a_status", "")).startswith("commissioned") else "development"), (f"{_f(x.get('c_score'), 3)} ({_f(x.get('c_limit'), 3)})" if x.get("c_score") is not None else "-"), ("commissioned" if str(x.get("c_status", "")).startswith("commissioned") else "development"),
                _f(x.get("maintenance_error_rate")) or "-", str(x.get("met_a_note") or x.get("reads") or "")[:110]] for x in cfr],
              (DEV + ". Measured: a cell's reading inside a mixed sample moves with a change in that cell and a change in the cells around it in proportion to the DNA each holds at its sites; each row says how much of a change would be the cell's own.") if cfr else "Not assembled: " + str(cf.get("reason") or "no cells found") + "."))
    T.append(("v4-atlas", "IAM-Atlas v2.1 and the ruler",
              "Every atlas reading compares this sample with IAM-Atlas v2.1: 79 healthy cell types, 813,951 sites, built once from healthy donors. The ruler puts the array on the atlas's scale first, one straight line per probe design through sites every healthy cell type holds unmarked and marked (islands and their shores are never anchors). The shift is shown, never hidden.",
              ["Probe design", "Array low anchor", "Atlas low", "Array high anchor", "Atlas high", "Slope"],
              [[d, _f(m.get("L")), _f(m.get("L_ref")), _f(m.get("U")), _f(m.get("U_ref")), _f(m.get("slope"))] for d, m in mp.items() if m],
              (DEV + "." if mp else "Not applied: " + str(ru.get("reason") or "no ruler record") + ".")))
    odd = [r for r in sh if (r.get("share") or 0) >= 0.02 and F.get(r["cell"]) and F.get(r["cell"]) not in BLOOD_FAMILIES] if sp_ in ("whole blood", "buffy coat", "pbmc") else []
    if odd:
        T.append(("v4-odd", "Cells not usually found in circulating blood",
                  "The IAM-Deconvolver reports what fits. A share like this can be the platform's own difference from the atlas, or a change the healthy atlas has no name for. It is shown, not hidden, and read with care.",
                  ["Cell", "Share", "Family"], [[cellname(r["cell"]), f"{100*r['share']:.1f} %", F.get(r["cell"])] for r in odd], ""))
    w = o.get("met_a_whole") or {}
    T.append(("v4-whole", "Met-A, whole sample: every atlas site",
              "Disorder at every atlas site against the atlas mixed in this sample's own cell shares, each site counted by how firmly a healthy sample of this mix holds it. The sensitive reading: it moves when anything in the sample departs. Healthy reads 1.",
              ["Sites", "Met-A", "Standard error", "Sites read"],
              ([["whole sample", _f(w.get("A")), _f(w.get("se_over_sites"), 5), f"{w.get('sites', 0):,}"]] + [[k, _f(v["A"]), _f(v.get("se_over_sites"), 5), f"{v.get('sites', 0):,}"] for k, v in (w.get("by_place") or {}).items() if v]) if w.get("A") is not None else [],
              (f"A 1 % loss of the held pattern moves this reading by about {_f(w.get('shift_per_1pct_loss'))}. State: {w.get('state', _tl(o))}. {DEV}." if w.get("A") is not None else "Not read: " + str(w.get("reason") or "no cell shares") + ".")))
    ec = o.get("met_a_each_cell") or {}; cells = sorted(ec.get("cells", []), key=lambda x: -(x.get("share") or 0))
    T.append(("v4-each", "Met-A for each cell: which cell moved",
              "Each cell found, read at its own identity sites against its healthy profile in the atlas, in this sample's mix. When the whole-sample reading moves, these say which cell.",
              ["Cell", "Share", "Met-A", "Note"],
              [[cellname(x["cell"]), f"{100*(x.get('share') or 0):.1f} %", _f(x.get("A")) or "-", x.get("not_found_flag") or x.get("coverage_flag") or x.get("reason") or ""] for x in cells],   # 2026-10-24: a cell not found says so first
              DEV + ". Untared." if cells else "Not read: " + str(ec.get("reason") or "no cell shares") + "."))
    m = o.get("met_a") or {}; t = o.get("tare") or {}
    T.append(("v4-meta-c", "Met-A, commissioned: the neutrophil on its gauge",
              "The commissioned reading: the neutrophil's disorder at its 6,000 identity sites, against its frozen healthy reference, tared against same-run healthy arrays. Commissioned on isolated neutrophils, EPIC v1.",
              ["Reading", "Value", "State"],
              [["A_rel" if t.get("A_rel") is not None else f"A ({_tl(o)})", _f(t.get("A_rel") if t.get("A_rel") is not None else m.get("A")), str(t.get("state") or m.get("state") or "")[:160]]] if m.get("A") is not None else [],
              ("" if m.get("A") is not None else "Not read: " + str(m.get("reason") or (o.get("refusal") or "")) [:200] + ".")))
    te = (o.get("territories") or {}).get("sets") or {}
    T.append(("v4-territories", "Territories: islands and loosely held domains",
              "Islands: sites every healthy cell type keeps unmarked, where a mark gained is a departure no healthy cell makes. Domains: marked sites some healthy cell types hold loosely, where a held mark is most easily lost. Each read against the atlas in this sample's mix; healthy reads 1.",
              ["Territory", "Disorder (A)", "Level change", "Standard error", "Sites measured"],
              [[k, _f(v.get("A")), (f"{v.get('level_change'):+.4f}" if v.get("level_change") is not None else ""), _f(v.get("se_over_sites"), 5), f"{v.get('measured', 0):,} of {v.get('set_size', 0):,}"] for k, v in te.items()],
              (DEV + ". State: " + str((o.get("territories") or {}).get("state") or _tl(o)) + ".") if te else "Not read."))
    cl = []   # 2026-10-23: distance to the entropy ceiling (CAN-005), for every atlas reading that carries it
    def _cl(name, A, c):
        if c and c.get("A_sat"): cl.append([name, _f(A), _f(c.get("A_sat"), 3), _f(c.get("distance_to_ceiling"), 4), _f(c.get("turnover_share"), 4), "yes" if c.get("past_entropy_ceiling") else "no"])
    _cl("Met-A, whole sample", w.get("A"), w.get("ceiling"))
    for k, v in (w.get("by_place") or {}).items():
        if v: _cl("  " + k, v.get("A"), v.get("ceiling"))
    for x in cells:
        if x.get("A") is not None: _cl("Met-A, " + cellname(x["cell"]), x.get("A"), x.get("ceiling"))
    for k, v in te.items():
        if v.get("A") is not None: _cl("Territory, " + k, v.get("A"), v.get("ceiling"))
    T.append(("v4-ceiling", "Distance to the ceiling",
              "How close each reading sits to the ceiling the physics sets for it: 1 is the healthy expectation, 0 the ceiling.",
              ["Reading", "Value", "Saturation", "Distance to the ceiling", "Turnover share", "Methylated sites past 0.5"], cl,
              (DEV + ".") if cl else "Not read: no atlas reading carries it on this sample."))
    c = o.get("met_a_cscore") or {}; ce = o.get("cscore_each_cell") or {}; wg = ce.get("whole_genome") or {}; q = o.get("iam_a") or {}
    cr = [["1. C-Score, commissioned (neutrophil identity sites)", _f(c.get("C_rel") if c.get("C_rel") is not None else c.get("C")), str(c.get("C_call") or c.get("reason") or ("not read" if c.get("C") is None else ""))[:120], "commissioned" if c.get("commissioning") else ("commissioned on whole blood; untared here (needs 3 same-run healthy references for the band)" if c.get("C") is not None and sp_ == "whole blood" else ("outside what it was commissioned on" if c.get("C") is not None else ""))],
          ["2. C-Score, whole genome (every atlas site)", _f(wg.get("C")), "" if wg.get("C") is not None else str(ce.get("reason") or "not read"), DEV]]
    each = [x for x in ce.get("cells", []) if x.get("C") is not None]
    cr.append(["3. C-Score, each cell", ("; ".join(f"{cellname(x['cell'])} {x['C']:.3f}" for x in sorted(each, key=lambda x: -(x.get("share") or 0))[:8])) or "-", f"{len(each)} cells read" if each else "not read", DEV])
    qc = q.get("cscore") or {}
    cr.append(["4. C-Score of the held errors, region by region (sequencing)", _f(qc.get("C")), "" if qc.get("C") is not None else ("needs single molecules: sequencing input" if not q else "not built yet"), DEV])
    T.append(("v4-cscores", "The four C-Scores: are the departures clustered along the genome?",
              "Each asks the same question of a different map: scattered departures read near 1; departures that run along the genome read higher.", ["C-Score", "Value", "Note", "Status"], cr, ""))
    T.append(("v4-iama", "Maintenance error rate: is each methylated CpG still held, against IAM's Law",   # wiring 2026-12-09 (### WIRE-MAINT)
              "Single molecules only: the held error at the firm methylated CpGs over IAM's Law's held error at this sample's own domain looseness and loose share, on the laboratory's calibration term. No control samples are used.",
              ["Reading", "Value", "Standard error", "Operating range", "State"],
              ([["maintenance error rate", _f(q.get("maintenance_error_rate")), _f(q.get("maintenance_error_rate_se")), "{:.3f} to {:.3f}".format(*q["operating_range"]), str(q.get("state") or "")]]
               if q.get("maintenance_error_rate") is not None else []),
              (DEV + ".") if q.get("maintenance_error_rate") is not None else ("Not read: " + str(q.get("refusal")) + "." if q else "Not run: this sample has no sequencing input (arrays carry no single molecules).")))
    ga = o.get("group_a") or {}
    T.append(("v4-groupa", "Group-A: this person's group against its healthy group",
              "Group-A reads a group, not one person: it compares a group's readings with a healthy group's, window by window, after every member is read by this same command. Commissioned on EPIC v1 whole blood.",
              ["Group", "Reading", "Status"], [[str(ga.get("group")), str(ga.get("reading")), str(ga.get("status") or "")]] if ga.get("reading") is not None else [],
              "" if ga.get("reading") is not None else "Not part of a single-sample report: when this sample is read as one member of a series (run_series.py), Group-A's result is in that series' summary."))
    g = o.get("globe") or {}
    T.append(("v4-globe-sum", "The globe: where on the genome it changed",
              "Every site keeps one place on the sphere, set by its position in the genome; the sample is laid over its healthy reference and only changed blocks of 10 neighboring sites light up.",
              ["Layer", "Changed blocks", "Blocks read"],
              [["whole genome", f"{g.get('blocks_changed', 0):,}", f"{g.get('blocks', 0):,}"]] + ([["Met-A's identity sites", f"{g.get('metaa_blocks_changed')}", f"{g.get('metaa_blocks')}"]] if g.get("metaa_blocks") else []) if g.get("drawn") else [],
              ("Reference: " + str(g.get("reference") or "") + ". " + DEV + ". The turning globe: " + os.path.basename(str(g.get("html") or "the globe page beside this report")) + ".") if g.get("drawn") else "Not drawn: " + str(g.get("reason") or "") + "."))
    sp = o.get("info_sphere") or {}
    T.append(("v4-sphere", "The information sphere: which cell programs moved",
              "Every site placed by how it behaves across the atlas's 79 cell types, so sites that work together sit together. The sample is read territory by territory against its own expected healthy self, with its distance from that self in the sphere's own measure (the Fisher-Rao angle).",
              ["Territories read", "Territories changed", "Distance (rad)"],
              [[str(sp.get("territories_read")), str(sp.get("territories_changed")), _f(sp.get("fisher_rao_rms_rad"))]] if sp.get("territories_read") else [],
              (DEV + ". Page: " + os.path.basename(str(sp.get("html") or "")) + ".") if sp.get("territories_read") else "Not drawn: " + str(sp.get("reason") or "") + "."))
    return T

REPORT_TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Runtime Matrices", "Report", "report_text.json")
EXPLAIN_LABELS = (("measures", "What it measures"), ("source", "Where it comes from"), ("compares", "What it is compared to"),
                  ("physics", "The physics"), ("significance", "Why it matters"), ("sky", "From the sky"), ("status", "Status"))
_RT = []
def report_text():
    """The report's explanations, generated from CANON/catalogue.json by CANON/report_text.py (one source; never written in this file)."""
    if not _RT: _RT.append(json.load(open(REPORT_TEXT, encoding="utf-8")))
    return _RT[0]
_SEQ = [False]   # set by build(): True for a sequencing sample (single molecules)
def _is_seq(o):
    """True when the sample was read from sequenced molecules (IAM-A counted reads, or the array type names sequencing values)."""
    return bool(((o.get("iam_a") or {}).get("count") or {}).get("mol_n")) or "sequencing" in str(o.get("array_type") or "").lower()
SEQ_LABELS = (("field_term", "In the field's terms"), ("field_how", "How it is measured"), ("law", "IAM's Law"), ("cosmo_tool", "Where the method comes from"))
def _ikey(k):
    m = re.match(r"seq\.(\d+)([a-z]?)", k); return (int(m.group(1)), m.group(2)) if m else (999, k)
def _seq_block(ins):
    e = [(lab, ins[k]) for k, lab in SEQ_LABELS if ins.get(k)]
    t = [x["tool"] + ": " + x["credit"] for x in ins.get("tools") or [] if x.get("credit")]
    if t: e.append(("Methods used and their credit", "; ".join(t) + "."))
    return e
def explain_seq(sec):
    """The sequencing instruments printed under one report section, from report_text.json's sequencing part (generated from the instruments database)."""
    I = (report_text().get("sequencing") or {}).get("instruments") or {}
    return [I[k] for k in sorted(I, key=_ikey) if I[k].get("report_section") == sec]
def explain(sec):
    """[(label, text)] for one report section. A sequencing sample (build() sets _SEQ) gets each of the section's sequencing instruments: the field's
    terms, how it is measured, IAM's Law, the method's origin and its credits, then the section's status; an array sample keeps EXPLAIN_LABELS."""
    x = report_text()["sections"].get(sec) or {}
    if _SEQ[0]:
        S = explain_seq(sec)
        if S:
            e = []
            for ins in S: e += [((ins["link"].split(". ", 1)[-1] + ": " + lab) if len(S) > 1 else lab, t) for lab, t in _seq_block(ins)]
            return e + ([("Status", x["status"])] if x.get("status") else [])
    return [(lab, x[k]) for k, lab in EXPLAIN_LABELS if x.get(k)]
def instruments_seq():
    """[(title, [(label, text)])] for every sequencing instrument, in chain order: the report's appendix 'How each instrument works'."""
    I = (report_text().get("sequencing") or {}).get("instruments") or {}
    return [(I[k]["link"], [("What it does", I[k].get("job") or "")] + _seq_block(I[k])) for k in sorted(I, key=_ikey)]
def _instruments_seq_html():
    if not _SEQ[0]: return ""
    h = ["<h2 id='v4-how'>How each instrument works (sequencing)</h2><p>Every instrument the chain ran on this sample, in the field's terms, with the "
         "step of IAM's Law it rests on and the credit for every method it borrows. Generated from the cell instruments database.</p>"]
    for t, e in instruments_seq(): h.append("<h3>" + E(t) + "</h3><div class='explain'>" + "".join("<p><b>" + E(l) + ".</b> " + E(x) + "</p>" for l, x in e if x) + "</div>")
    return "".join(h)
def _explain_html(sec):
    e = explain(sec)
    return ("<div class='explain'>" + "".join(f"<p><b>{E(l)}.</b> {E(t)}</p>" for l, t in e) + "</div>") if e else ""
def _intro_html():
    i = report_text()["intro"]
    return f"<h2 id='v4-intro'>{E(i['title'])}</h2>" + "".join(f"<p>{E(t)}</p>" for t in i["paragraphs"])

def _sections_v5(o):
    h = []
    for i, title, intro, head, rows, note in detail_tables(o):
        h.append(f"<h2 id='{i}'>{E(title)}</h2><p>{E(intro)}</p>")
        if rows: h.append("<table><tr>" + "".join(f"<th>{E(x)}</th>" for x in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(str(x))}</td>" for x in r) + "</tr>" for r in rows) + "</table>")
        if note: h.append(f"<p class='note'>{E(note)}</p>")
        h.append(_explain_html(i))
    return "".join(h)

LS_BASIS = {"angle_law": ("about the floor", "calculated: measured state against the derived law"), "alarm_law": ("1", "calculated (counting floor, edit 198)"),
            "fidelity_law": ("cos^2 of the floor", "calculated"), "power_factor": ("cos of the floor", "calculated; an analogy to the grid's power factor"),
            "angle_law_atlas": ("small", "derived law against the measured atlas (no sample)"), "angle_atlas": ("about the floor", "measured against the measured atlas"),
            "hold_vs_self": ("1", "IAM-A's own line (calibrated)"), "hold_vs_law": ("1", "derived: the held-error counter's exact expectation under the law on the sample's own molecules (F702), on the laboratory's term"),
            "kicks_held": (f"{LC.E_HOLD:.3f}", f"derived: ln({LC.G_OVER_F:.2f})"), "phi": (f"{LC.PHI:.4f}", f"derived: E_hold/M (compact form ln M/M = {LC.PHI_COMPACT:.4f})"), "coins_per_restore": ("2", "derived: two coins per restore (A2), by the slow-write identity"),
            "koide_q": (f"{LC.Q_CELL:.4f}", LC.TAGS["Q_CELL"].lower() + " (Koide's balance)"), "write_vs_law": ("1", "law: the writer's 1/(1 + D) less the eraser, plus the meter"),
            "loose_share": ("", "measured"), "halves": ("1", "instrument check (calculated)"), "depth": ("", "measured")}
def _law_sphere_sec(o):
    """Edit 206: IAM's Law Sphere in the report: every output, whole and per job, beside its healthy (law) value and its basis."""
    ls = (o.get("development") or {}).get("law_sphere") or {}; gg = (o.get("development") or {}).get("genome_globe") or {}
    h = "<h2 id='v4-law-sphere'>IAM's Law Sphere: the sample against the law</h2>"
    if ls.get("status") != "OK":
        return h + f"<p>{chip('not run')} {E(str(ls.get('reason') or 'not run on this sample (it needs a sequencing molecule file)'))}</p>"
    W = ls.get("whole") or {}; L = ls.get("layers") or []
    if ls.get("html"): h += f"<p><a href='{E(ls['html'])}'>Open IAM's Law Sphere</a>: every output below as a layer on the sphere, each unit coloured by how far it departs from its healthy value.</p>"   # edit 208 law_sphere_page
    h += ("<p>" + chip("development") + " Each unit of the sequencing sphere (a CpG island, or 50 CpGs outside islands; "
          f"{E(str(ls.get('units_in_reference')))} units) is read from this sample's own molecules and set against the state IAM's Law predicts for the "
          f"sample's own cells (held error predicted for this sample {E(str(ls.get('predicted_held_err')))}; the law's {E(str(ls.get('law_held_err')))}). "
          "Each angle is judged against its counting floor: a healthy sample read this deeply sits near 1 on the floor ratio.</p>")
    rows = "".join(f"<tr><td>{E(x['name'])}</td><td><b>{E(_f(W.get(x['key'] + ('_rms' if x['key'].startswith('angle') and x['key'] + '_rms' in W else ''))))}</b></td>"
                   f"<td>{E(LS_BASIS.get(x['key'], ('', ''))[0])}</td><td>{E(x['unit'])}</td><td>{E(LS_BASIS.get(x['key'], ('', ''))[1])}</td><td>{E(x['about'])}</td></tr>" for x in L)
    h += "<table><tr><th>output</th><th>this sample</th><th>healthy (law)</th><th>unit</th><th>basis</th><th>what it is</th></tr>" + rows + "</table>"
    J = ls.get("jobs") or {}; K = ["units", "alarm_law", "fidelity_law", "power_factor", "hold_vs_law", "coins_per_restore", "write_vs_law", "loose_share"]
    if J:
        h += ("<h3>By job (territory)</h3><table><tr><th>job</th>" + "".join(f"<th>{E(k)}</th>" for k in K) + "</tr>"
              + "".join("<tr><td>" + E(j) + "</td>" + "".join(f"<td>{E(_f(v.get(k)))}</td>" for k in K) + "</tr>" for j, v in sorted(J.items())) + "</table>")
    if gg.get("status") == "OK":
        sf = gg.get("self") or {}
        h += ("<h3>The sequencing globe: where</h3><p>" + chip("development") + f" Regions of {E(str(gg.get('region_cpgs')))} CpGs over the whole genome, each region's held "
              f"error against this sample's own predicted {E(_f(sf.get('predicted')))} (measured {E(_f(sf.get('measured')))}). "
              "Unlike an 850k array, it reads every CpG the file covers, islands outside the array's probes included.</p>")
    return h

def _deconv_tools_sec(o):
    """The Deconvolver's development tools on Atlas_IAMCell_v3 (identification family wiring 2026-12-10): every cell's share with its block-jackknife
    error, the small-share interval, the matched filter, the stacked signal and look-elsewhere q; lineages; the platform calibration line; the
    goodness of fit; the unknown cell; the law channel; read-level origin."""
    d = (o.get("development") or {}).get("deconv_tools") or {}
    h = "<h2 id='v4-deconv-tools'>The Deconvolver's tools: which cells, how sure</h2>"
    if d.get("status") != "OK": return h + f"<p>{chip('not run')} {E(str(d.get('reason') or 'not run on this sample (it needs a sequencing molecule file)'))}</p>"
    I = d.get("instrument") or {}; g = d.get("goodness_of_fit") or {}
    h += ("<p>" + chip("development") + f" {E(str(d.get('reference')))}: read on {E(str(d.get('markers_read')))} of {E(str(d.get('markers')))} marker CpGs, route: {E(str(d.get('route')))}. "
          f"Platform calibration line: level read = {E(_f(I.get('a')))} ± {E(_f(I.get('a_se')))} + ({E(_f(I.get('b')))} ± {E(_f(I.get('b_se')))}) x reference level. "
          f"Goodness of fit: reduced chi-square {E(_f(g.get('chi2_red')))} (part no atlas cell explains: {E(_f(g.get('chi2_orthogonal')))} of {E(str(g.get('dof')))} degrees of freedom), "
          f"share of markers beyond 4 sd {E(_f(g.get('out4_share')))}.</p>")
    rows = [r for r in d.get("cells") or [] if r.get("share", 0) > 0 or r.get("present")]
    head = ["cell", "share", "error (k = 1)", "5-95 % interval", "matched filter", "stacked signal z", "q (all cells searched)", "lineage share"]
    body = ""
    for r in rows:
        x = [cellname(r["cell"]), f"{100*r['share']:.2f} %", f"{100*r['se']:.2f} %", f"{100*r['interval_05']:.2f} to {100*r['interval_95']:.2f} %", f"{100*r['filter_share']:.2f} ± {100*r['filter_se']:.2f} %",
             _f(r.get("stack_z"), 2), _f(r.get("q"), 3), f"{100*r['lineage_share']:.2f} % ({len(r['lineage'])} cells)" if len(r["lineage"]) > 1 else ""]
        body += "<tr>" + "".join(f"<td>{'<b>' if r.get('present') and r.get('called_after_look_elsewhere') else ''}{E(str(v))}</td>" for v in x) + "</tr>"
    h += "<table><tr>" + "".join(f"<th>{E(c)}</th>" for c in head) + "</tr>" + body + "</table>"
    u = d.get("unknown_cell") or {}; lc = d.get("law_channel") or {}; ro = d.get("read_origin") or {}
    if u.get("share") is not None:
        h += (f"<p>Unknown cell type (a column whose level at each marker is one of IAM's Law's three states, its layout solved in this sample): share "
              f"{E(_f(u.get('share')))}, interval {E(str(u.get('interval')))}; " + ("detected" if u.get("detected") else "not detected") + ".</p>")
    if lc.get("status") == "OK":
        h += (f"<p>Law channel (each cell's held and bare levels from IAM's Law at its own looseness and loose share): reduced chi-square {E(_f(lc.get('chi2_red_law')))} "
              f"against {E(_f(lc.get('chi2_red_measured')))} on the measured levels; {E(str(lc.get('cells_on_the_law')))} cells on the law.</p>")
    if ro.get("status") == "OK":
        ua = ro.get("unlike_any_atlas_cell") or {}
        h += (f"<p>Read-level origin: {E(str(ro.get('molecules_at_markers')))} molecules at marker CpGs; molecules unlike every atlas cell (closer to the full surface, at least three marker CpGs): "
              f"{E(str(ua.get('molecules')))} ({E(_f(ua.get('per_million_3plus')))} per million).</p>")
    h += ("<p class='note'>Bold: present (share minus twice its error above zero, and kept after searching every cell at a 5 % false-discovery rate). Cells the reference cannot "
          "tell apart at this sample's counts are also given as a lineage with their summed share. Development: these tools are not commissioned and run beside the "
          "commissioned Deconvolver above; the cells present here are " + E(", ".join(cellname(c) for c in d.get("present") or []) or "none above their errors") + ".</p>")
    return h

def build(o, out, sid):
    _SEQ[0] = _is_seq(o)   # edit 235: sequencing explanations
    G, GP = o.pop("_globe_html", "") or "", o.pop("_globe_prose", "") or ""   # taken out first: the technical record must not print the globe's data
    tech = os.path.splitext(out)[0] + "_v3record.tmp.html"
    r = R3.build(o, tech, sid); t = open(tech, encoding="utf-8").read(); os.remove(tech)
    body = re.search(r"<body[^>]*>(.*)</body>", t, re.S).group(1)
    when = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    o["_figs"] = F = _figs(o, os.path.splitext(os.path.abspath(out))[0])
    front = [f"<p class='meta'>IAM chain v4 · run {E(str(o.get('run_id')))} · {when}</p>", f"<h1>Sample report: {E(sid)}</h1>",
             "<p class='sub2'>The information physics of methylation, read on one sample</p>",
             f"<p class='meta'>Specimen {E(str(o.get('specimen', '')))} · platform {E(str(o.get('platform') or o.get('array_type') or 'sequencing'))}</p>",
             (f"<p class='note' style='border-left-color:#b33;background:#fdf0f0'><b>{E(o['banner'])}</b></p>" if o.get("banner") else ""),
             "<p class='note'><b>Research use only. Not a diagnostic test.</b> Each reading is printed with its commissioning status: "
             "<i>commissioned</i> means it passed a test sealed before its data was seen; a reading outside what an instrument was tested on is still shown, and says so.</p>",
             "<div class='views'><input type='radio' name='v' id='vr' checked><input type='radio' name='v' id='vp'>"
             "<div class='vbar'><label for='vr'>Researcher</label><label for='vp'>Plain</label></div>",
             "<div class='research'>", "<h2 id='v4-glance'>At a glance</h2>", _glance(o), _intro_html(), _physics(o), _shares(o), _explain_html("v4-shares"), _deconv_tools_sec(o), _sections_v5(o), _meta(o), _cscore(o), _iama(o), _layout(o), _coupling(o), _instruments_seq_html(), "</div>",
             "<div class='plain'>", _plain(o, F), "</div></div>"]
    prose = re.sub(r"<[^>]+>", " ", re.sub(r"src='data:[^']+'", "", re.sub(r"<!--GAUGE-->.*?<!--/GAUGE-->", " ", "\n".join(front), flags=re.S)))   # as report_v3: the gauge's fixed legend is a scale, not prose
    if re.search(CLAIM_SCAN, prose, re.I): raise ValueError("report_v4: front prose carries a word the report may not print: " + re.search(CLAIM_SCAN, prose, re.I).group(0))
    # the turning globe, inside the researcher view; its own prose (outside and inside its script's data) is scanned
    gp = re.sub(r"<[^>]+>", " ", re.sub(r"<script>.*?</script>", " ", G, flags=re.S)) + " " + GP
    if re.search(CLAIM_SCAN, gp, re.I): raise ValueError("report_v4: the globe's prose carries a word the report may not print: " + re.search(CLAIM_SCAN, gp, re.I).group(0))
    if G: front.insert(front.index("</div>"), G)
    H = (f"<html><head><meta charset='utf-8'><title>IAM chain v4 - {E(sid)}</title>{CSS}</head><body>" + "\n".join(front)
         + "<div class='tech'><h2 id='v4-technical'>Technical record</h2>" + body + "</div></body></html>")
    open(out, "w", encoding="utf-8").write(H); o.pop("_figs", None)
    pdfs = {}
    try:
        import report_pdf_v4 as RP
        pdfs = RP.build_pdfs(o, F, out, sid, when)
    except Exception as e: pdfs = {"error": f"{type(e).__name__}: {e}"[:200]}
    return {**r, "out": out, "bytes": len(H), "pdfs": pdfs}
