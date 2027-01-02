#!/usr/bin/env python3
"""Report for chain v4 (two views). One self-contained HTML page per sample, and the same report as two PDFs.

Two views of the same readings (everyone else the gauge): the RESEARCHER view opens first
(results table; the physics behind each reading; the sample's sky beside its cell's reference sky from IAM-Atlas v2.1; one section
per instrument), and the PLAIN view (the floor-to-ceiling gauges, one sentence each, and the sky). The technical record follows both.

Front: the reading at a glance (every commissioned instrument, its reading, its state and its commissioning status), then one section per
instrument: the cell shares (IAM-Deconvolver against IAM-Atlas v2.1), Met-A on its gauge, the C-Score with its departures drawn on the
HEALPix sphere, and IAM-A against the sample's own reference on its gauge. Back: the technical record, the complete chain v3 report
(intake, calibration, tare, noise gate, red flags, safeguards, integrity, inventory, run it yourself), every section id unchanged so the
release check reads it as before. Research use; not a diagnostic test."""
import html, os, re, datetime, json, math, base64
import report_v3 as R3
import sys as _sys; _sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import stage_law_constants as LC   # IAM's Law from M (CHAINAUDIT)
import report_figs_v4 as RF
HERE = os.path.dirname(os.path.abspath(__file__)); CH = os.path.join(HERE, "..")
from report_v3 import CLAIM_SCAN, REPORT_SECTIONS   # noqa: F401 (the same prose rule and section ids)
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
def cellname(c):   # cell types printed as a reader writes them (the data keeps the atlas's own names)
    c = str(c); return _NAMES.get(c.lower(), c[:1].upper() + c[1:])
def untested(what, inst, shown=True, noun="score"):   # the project one plain sentence for a reading outside the commissioned scope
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
    cfr = (o.get("cells_found") or {}).get("cells") or []   # the result is each cell found, first
    if cfr: rows.append(("Each cell found", "Each cell the IAM-Deconvolver found, read against its own reference profile in the atlas (Met-A; the table 'Each cell found')",
                         ", ".join(f"{cellname(x['cell'])} {x['met_a']:.3f}" + (" (not distinguished from absent)" if x.get("distinguished_from_zero") is False else "") for x in cfr if x.get("met_a") is not None)[:600] or "no cell readable at its identity sites",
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
    if ec.get("cells"):   # Met-A for each cell of a whole blood, against IAM-Atlas v2.1 in the person's own shares (development, flagged)
        rd = [x for x in ec["cells"] if x.get("A") is not None]
        rows.append(("Met-A, each cell", "How far each blood cell's tagging level has moved (against IAM-Atlas v2.1 in this person's own cell mix)",
                     ", ".join(f"{cellname(x['cell'])} {x['A']:.3f}" for x in rd) + (f" ({_tl(o)})" if rd else ""), "",
                     untested("each blood cell in whole blood", "Met-A")))
    mw = o.get("met_a_whole") or {}
    if mw.get("A") is not None:   # Met-A for the whole sample over every atlas site (development, flagged)
        bp = mw.get("by_place") or {}
        rows.append(("Met-A, whole sample", "Has the sample as a whole departed from its own expected reference state, over every atlas site",
                     f"A {mw['A']} ({mw['sites']:,} sites; " + "; ".join(f"{k} {v['A']}" for k, v in bp.items() if v) + ")", "",
                     "development, not commissioned; " + str(mw.get("state") or _tl(o))))
    elif mw.get("reason"): rows.append(("Met-A, whole sample", "Has the sample as a whole departed", "", "", "not read: " + str(mw.get("reason"))[:120]))
    te = (o.get("territories") or {}).get("sets") or {}
    if any(v.get("A") is not None for v in te.values()):   # cancer's own territories (development, flagged)
        rows.append(("Territories", "Gains at islands every cell type keeps unmarked; losses in loosely held domains",
                     "; ".join(f"{k} A {v.get('A')}, level change {v.get('level_change'):+}" for k, v in te.items() if v.get("A") is not None), "",
                     "development, not commissioned; " + _tl(o)))
    sp = o.get("info_sphere") or {}
    if sp.get("territories_read"):   # the information sphere, on by default (development, flagged)
        rows.append(("Information sphere", "Which cell programs moved, and how far the sample sits from its own expected reference state",
                     f"{sp.get('territories_changed')} of {sp.get('territories_read')} territories changed; distance {sp.get('fisher_rao_rms_rad')} rad", "",
                     "development, not commissioned (page " + str(sp.get("html") or "") + ")"))
    elif sp.get("reason"): rows.append(("Information sphere", "Which cell programs moved", "", "", "not drawn: " + str(sp.get("reason"))[:120]))
    if c.get("C") is not None:
        val = f"C_rel {c['C_rel']}" if c.get("C_rel") is not None else f"C {c['C']} ({_tl(o)})"
        st = ("commissioned" if c.get("commissioning") else "not tared: needs 3 same-run reference samples" if c.get("C_rel") is None and o.get("specimen") == "whole blood"
              else untested(o.get("specimen") or "this specimen", "the C-Score"))
        rows.append(("C-Score, commissioned", "Are the neutrophil's departures clustered or scattered", val, str(c.get("C_call") or ""), st))
    else: rows.append(("C-Score, commissioned", "Are the neutrophil's departures clustered or scattered", "", "", "not run" if not o.get("met_a") else "not read: " + str(c.get("reason", ""))))
    ce = o.get("cscore_each_cell") or {}; wg = ce.get("whole_genome") or {}   # the other three C-Scores, Group-A and the globe, always listed
    rows.append(("C-Score, whole genome", "Are the departures clustered, over every atlas site", f"C {wg['C']}" if wg.get("C") is not None else "", "", "development, not commissioned" if wg.get("C") is not None else "not read: " + str(ce.get("reason") or "no cell shares")))
    each = [x for x in ce.get("cells", []) if x.get("C") is not None]
    rows.append(("C-Score, each cell", "Are each cell's departures clustered", ", ".join(f"{cellname(x['cell'])} {x['C']:.3f}" for x in sorted(each, key=lambda x: -(x.get("share") or 0))[:6]), "", "development, not commissioned" if each else "not read"))
    qc = (q or {}).get("cscore") or {}
    rows.append(("C-Score, held errors", "Are the held-error departures clustered, region by region", f"C {qc['C']}" if qc.get("C") is not None else "", "", "development" if qc.get("C") is not None else "not run (needs sequencing input)"))
    g = o.get("globe") or {}
    rows.append(("Globe", "Where on the genome the sample changed", f"{g.get('blocks_changed')} of {g.get('blocks'):,} blocks changed" if g.get("drawn") else "", "", "development, not commissioned" if g.get("drawn") else "not drawn: " + str(g.get("reason") or "")[:120]))
    ga = o.get("group_a") or {}
    rows.append(("Group-A", "Does this person's group differ from its reference group", str(ga.get("reading") or ""), "", str(ga.get("status") or "a group reading: shown in the series summary when this sample is read as one member of a series")))
    _mq = "Is each methylated CpG still held, against IAM's Law at the sample's own layout"   # wiring (### WIRE-MAINT): one maintenance reading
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
            f"<p class='note'>Read on {sh.get('sites_used')} of {sh.get('markers')} marker sites. Each cell's reference profile, with its uncertainty and the spread "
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
            f"<p>{chip('commissioned' if c.get('commissioning') else ('not tared: needs 3 same-run reference samples (whole blood is its commissioned scope)' if o.get('specimen') == 'whole blood' and c.get('C_rel') is None else untested(o.get('specimen') or 'this specimen', 'the C-Score')))} {E(str(c.get('C_call', c.get('C_rel_reason', ''))))}. "
            "The reference reads near 1; above 1.152 is a clustered departure.</p>" + img)

def _iama(o):
    """The maintenance error rate (wiring, ### WIRE-MAINT): the sample's held error at its firm methylated CpGs over IAM's Law's held error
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
    """Retired (wiring, ### WIRE-MAINT): the derived-line reading is no longer carried in the block; kept as a name for older callers."""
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
              f"against {k['healthy']:.3f} for the reference {E(cellname(str(k.get('cell'))))}; 1 on this gauge is the reference cell, above it errors cluster more, "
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
    if q.get("maintenance_error_rate") is not None and q.get("operating_range") and q.get("floor") is not None:   # wiring (### WIRE-MAINT): the one maintenance reading, from its block
        F["iam_a"] = RF.gauge_png(base + "_gauge_maintenance.png", "maintenance error rate", float(q["maintenance_error_rate"]), float(q["floor"]), float(q["ceiling"]),
                                  (float(q["operating_range"][0]), float(q["operating_range"][1])), "the sample against IAM's Law at its own layout", str(q.get("state") or ""),
                                  ends=("0  lower fixed point\nthe least error one ATP can buy; no reading falls below it", "{ceiling:.2f}  upper fixed point\nevery identity site at equal odds"),
                                  ref_text="1  reference point (IAM's Law)", band_text="operating range around 1, the reference point from IAM's Law", needle_ha="auto")
    k = o.get("coupling_a") or {}
    if k.get("A") is not None and k.get("ceiling") and (k.get("band") or {}).get("lo") is not None:
        F["coupling"] = RF.gauge_png(base + "_gauge_coupling.png", "coupling-A", float(k["A"]), 0.0, float(k["ceiling"]), (k["band"]["lo"], k["band"]["hi"]),
                                     f"{cellname(k.get('cell', ''))}, against its reference coupling", str(k.get("state", "")),
                                     ends=("0  floor\nno two errors are ever neighbors", "{ceiling:.2f}  every molecule's errors in one run\nthis sample's most clustered arrangement"))
    return F

PHYS_INTRO = ("One law runs under every reading here: a mark held against thermal noise costs energy, and the loss of that hold shows as entropy, "
              "in bits. Each reading is a ratio to its reference point, so the reference point reads 1. Its gauge runs from 0, the floor (the least error one "
              "ATP can buy, the most faithful record; no reading falls below it), to saturation, the most the scale can register (every identity site fully scrambled). Both ends are derived "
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
    if q.get("maintenance_error_rate") is not None and q.get("measured_held_error") and q.get("law_expected_held_error"):   # wiring (### WIRE-MAINT): one maintenance reading on IAM's Law
        e, ep, L = float(q["measured_held_error"]), float(q["law_expected_held_error"]), float(q.get("loose_share") or 0)
        rows.append(("Maintenance error rate", f"Held error &epsilon; = {e:.4f} at the firm methylated CpGs (isolated losses on held molecules). "
                     f"IAM's Law at this sample's own domain looseness and loose share L = {L:.3f} gives &epsilon;<sub>law</sub> = {ep:.4f}; on the laboratory's term T = {q.get('laboratory_term')}, "
                     f"<b>maintenance error rate = &epsilon;/(T &epsilon;<sub>law</sub>) = {float(q['maintenance_error_rate']):.3f} &plusmn; {float(q['maintenance_error_rate_se']):.3f}</b>, {E(str(q.get('state')))}.",
                     f"In bits: H(&epsilon;) = {_H(e):.3f} bits per site. Holding energy E/kT = ln((1&minus;&epsilon;)/&epsilon;) = {float(LC.E_OF_EPS(e)):.2f}. "
                     f"<b>Gauge: lower fixed point {_sci(float(q['floor']))} &middot; reference point 1 &middot; upper fixed point {float(q['ceiling']):.2f}.</b> The reference point is IAM's Law from M = {M:.2f}, never control samples; "
                     f"the operating range {q['operating_range'][0]:.3f} to {q['operating_range'][1]:.3f} is the sample's own counting plus the person-to-person width (k = 2). "
                     "The upper fixed point: every identity site at equal odds (the full surface)."))
    if m.get("A") is not None and str(m.get("state", "")).startswith("withheld"):
        rows.append(("Met-A", "No reading: the noise gate withheld the state on this array (" + E(str(m["state"]).split(":", 1)[-1].split("(")[0].strip()) + ").",
                     "A reading is given only when enough of the array's noise sites are measured to show the array is clean enough to read."))
    elif m.get("A") is not None:
        a = t.get("A_rel") if t.get("A_rel") is not None else m["A"]
        ref_txt = (f"The reference point 1 is the median of this run's {t.get('n_refs')} reference samples (their own Met-A {float(t['reference_median']):.3f}). "
                   if t.get("A_rel") is not None and t.get("reference_median") is not None else "The reference point 1 is the committed reference of the cell type. ")
        bits = (f"On isolated neutrophils the reference is {_href():.3f} bits per site, so this reading is {float(a) * _href():.3f} bits per site. "
                if m.get("specimen") not in ("whole blood", "buffy coat") else "In whole blood the expectation is the reference profile of each cell type, weighted by this sample's cell shares. ")
        rows.append(("Met-A", f"&lang;H(&beta;)&rang; over {m.get('n_sites', '')} identity sites of the neutrophil, divided by its reference expectation; "
                     f"<b>{'A_rel' if t.get('A_rel') is not None else 'A'} = {float(a):.3f}</b>.",
                     f"<b>Gauge: 0 &middot; reference point 1 &middot; saturation {float(G['full_surface']['Met-A']):.2f}.</b> " + ref_txt + bits
                     + "The floor (0 on the gauge) is the least error one ATP can buy, the most faithful record; no reading falls below it. Saturation is every identity site fully scrambled."))
    if c.get("C") is not None:
        rows.append(("C-Score", f"How the departures of Met-A's identity sites cluster along the genome: the variance of the means of blocks of "
                     f"{c.get('block_sites', 10)} neighboring sites over the variance of single sites, divided by the reference median; "
                     f"<b>{'C_rel' if c.get('C_rel') is not None else 'C'} = {float(c.get('C_rel') if c.get('C_rel') is not None else c['C']):.3f}</b>.",
                     "A ratio of clustering, so it has no derived floor or ceiling. The reference reads near 1; the operating range 0.877 to 1.152 was set on "
                     "617 reference arrays from 19 studies and held in two laboratories that had no part in setting it. The sky below shows the same departures."))
    return rows

SKY_CAP = ("Gray is where this sample matches the reference neutrophils from IAM-Atlas v2.1 (the shade is the reference cell's own tagging). Color marks only "
           "blocks of 10 neighboring identity sites, in genome order, whose mean departure is beyond the line pure chance crosses less than once in 20 "
           "samples (5 % family-wise over all blocks): red where the pattern is more disordered than the reference (marks lost), blue where it is more ordered. "
           "This is the globe's own change rule, so the flat picture and the globe count the same blocks. A picture of the reading; nothing is scored from it.")
def _skypair(o):   # the overlay replaces the side-by-side pair 
    c, a = o.get("changes_sky") or {}, o.get("atlas_sky") or {}
    if not c.get("drawn"): return ""
    hw = a.get("range_halfwidth") or {}
    sure = (f" How sure the reference is at these sites: its 95 % range is half {hw['median']:.3f} wide at the median site (0 would be exact; "
            f"nine sites in ten within {hw['p90']:.3f})." if hw else "")
    return (f"<h3 id='v4-skypair'>What changed: the sample laid over its reference</h3><figure><img alt='This sample laid over the reference neutrophils' "
            f"src='{_uri(c['png'])}'><figcaption>{SKY_CAP}{sure}</figcaption></figure>")

def _plain(o, F):
    sh, m, t, c, q = o.get("cell_shares") or {}, o.get("met_a") or {}, o.get("tare") or {}, o.get("met_a_cscore") or {}, o.get("iam_a") or {}
    P = ["<h2 id='v4-plain'>The readings, in plain words</h2><p>Each gauge runs from 0, the floor (below it a cell can no longer hold its identity), "
         "through 1, the reference point, to saturation, the most the scale can register. A cell working as its reference sits in the green band around 1. Moving right means the marks are being lost.</p>"]
    if sh.get("cells"):
        top = sorted(sh["cells"], key=lambda r: -r["share"])[:4]
        P.append("<h3>Which cells are in the sample</h3><p class='say'>" + E(", ".join(f"{cellname(r['cell'])} {100 * r['share']:.0f} %" for r in top))
                 + ", read against the 79-cell IAM-Atlas v2.1.</p>")
    for key, name, say in (("met_a", "Met-A", "How far the neutrophils' tagging level sits from its reference."),
                           ("iam_a", "Maintenance error rate", "Whether each methylated CpG is still held, read against IAM's Law at this sample's own layout: no control samples are needed."),
                           ("cscore", "C-Score", "Whether the changes are scattered, as in reference cells, or clustered along the genome.")):
        if key in F: P.append(f"<h3>{name}</h3><img alt='{name} gauge' src='{_uri(F[key])}'><p class='say'>{E(say)}</p>")
        elif key == "met_a" and str(m.get("state", "")).startswith("withheld"):
            P.append("<h3>Met-A</h3><p class='say'>No reading on this sample: the array's own noise check could not confirm it was clean enough to read, so Met-A held back rather than guess.</p>")
        elif key == "iam_a" and q: P.append(f"<h3>Maintenance error rate</h3><p class='say'>Not read: {E(str(q.get('refusal', '')).split('.')[0])}.</p>")
    k = o.get("cscore_sky") or {}
    if k.get("drawn"): P.append(f"<h3>The sample on the sphere</h3><img alt='sky' src='{_uri(k['png'])}'><p class='say'>Each dot of color is one place in the genome. "
                                "Speckle is what the reference looks like; patches mean the changes are bunched together.</p>")
    return "".join(P)


# ---- (; "both Met-A, all 4 C-Scores, Territory Score, Group-A, IAM-A,
# Globe and Information Sphere all correctly represented"): ONE source, detail_tables(o), drawn by the HTML report AND both PDFs. Every
# instrument always has its table: a reading, or the reason it did not fire.
BLOOD_FAMILIES = ("T cells", "B and NK cells", "Myeloid cells")
def _fam_of():
    try:
        import stage_info_sphere as _IS
        return {c: n for n, _, cs in _IS.FAMILIES for c in cs}
    except Exception: return {}
def _tl(o):   # (edit 224): what an atlas-referenced reading is referenced to; sequencing has no same-run tare
    return "atlas ruler; laboratory part from this sample's own reads" if (o or {}).get("reference_rule") else "untared"
def _f(v, d=4): return "" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))
DEV = "development, not commissioned"

def detail_tables(o):
    """[(id, title, intro, header, rows, note)] - plain text cells; one per instrument, in the order the chain reads them."""
    T = []; sp_ = str(o.get("specimen") or "").lower(); F = _fam_of()
    sh = (o.get("cell_shares") or {}).get("cells") or []
    ru = o.get("atlas_ruler") or {}; mp = ru.get("maps") or {}
    cf = o.get("cells_found") or {}; cfr = cf.get("cells") or []   # the result is each cell found, first
    T.append(("v4-cells-found", "Each cell found, read against its own reference profile in the atlas",
              "The IAM-Deconvolver says which cells are in this sample; each one found is read by every instrument that can read it, against that cell's own reference profile in the atlas, in this sample's own cell mix. This is the result. The whole-sample reading further down is a side line.",
              ["Cell", "Share", "Met-A", "Met-A state (Normal from the atlas's donors)", "Met-A status", "C-Score (limit)", "C-Score status", "Maintenance error rate", "Note"],
              [[cellname(x["cell"]), f"{100*(x.get('share') or 0):.1f} %", _f(x.get("met_a")) or "-",
                ((str(x.get("met_a_state")) + (f" ({_f((x.get('met_a_gauge') or {}).get('normal', [None, None])[0], 3)} to {_f((x.get('met_a_gauge') or {}).get('normal', [None, None])[1], 3)}; {(x.get('met_a_gauge') or {}).get('donors')} donors)" if (x.get('met_a_gauge') or {}).get('normal') else "")
                  + (" " + (x.get("met_a_gauge") or {}).get("middle_note", "") if (x.get("met_a_gauge") or {}).get("middle_note") else "")) if x.get("met_a_state") else "-"), ("commissioned" if str(x.get("met_a_status", "")).startswith("commissioned") else "development"), (f"{_f(x.get('c_score'), 3)} ({_f(x.get('c_limit'), 3)})" if x.get("c_score") is not None else "-"), ("commissioned" if str(x.get("c_status", "")).startswith("commissioned") else "development"),
                _f(x.get("maintenance_error_rate")) or "-", (("Not distinguished from absent (share interval reaches 0). " if x.get("distinguished_from_zero") is False else "") + ("Not resolved from its close relatives (share outside its own 95 % range). " if {r.get("cell"): r.get("resolved") is False for r in sh if isinstance(r, dict)}.get(x.get("cell")) else "") + str(x.get("met_a_note") or x.get("reads") or ""))[:200]] for x in cfr],
              (DEV + ". Measured: a cell's reading inside a mixed sample moves with a change in that cell and a change in the cells around it in proportion to the DNA each holds at its sites; each row says how much of a change would be the cell's own.") if cfr else "Not assembled: " + str(cf.get("reason") or "no cells found") + "."))
    T.append(("v4-atlas", "IAM-Atlas v2.1 and the ruler",
              "Every atlas reading compares this sample with IAM-Atlas v2.1: 79 cell types, 813,951 sites, built once from reference donors. The ruler puts the array on the atlas's scale first, one straight line per probe design through sites every cell type holds unmarked and marked (islands and their shores are never anchors). The shift is shown, never hidden.",
              ["Probe design", "Array low anchor", "Atlas low", "Array high anchor", "Atlas high", "Slope"],
              [[d, _f(m.get("L")), _f(m.get("L_ref")), _f(m.get("U")), _f(m.get("U_ref")), _f(m.get("slope"))] for d, m in mp.items() if m],
              (DEV + "." if mp else "Not applied: " + str(ru.get("reason") or "no ruler record") + ".")))
    odd = [r for r in sh if (r.get("share") or 0) >= 0.02 and F.get(r["cell"]) and F.get(r["cell"]) not in BLOOD_FAMILIES] if sp_ in ("whole blood", "buffy coat", "pbmc") else []
    if odd:
        T.append(("v4-odd", "Cells not usually found in circulating blood",
                  "The IAM-Deconvolver reports what fits. A share like this can be the platform's own difference from the atlas, or a change the atlas has no name for. It is shown, not hidden, and read with care.",
                  ["Cell", "Share", "Family"], [[cellname(r["cell"]), f"{100*r['share']:.1f} %", F.get(r["cell"])] for r in odd], ""))
    w = o.get("met_a_whole") or {}
    T.append(("v4-whole", "Met-A, whole sample: every atlas site",
              "Disorder at every atlas site against the atlas mixed in this sample's own cell shares, each site counted by how firmly a reference sample of this mix holds it. The sensitive reading: it moves when anything in the sample departs. The reference reads 1.",
              ["Sites", "Met-A", "Standard error", "Sites read"],
              ([["whole sample", _f(w.get("A")), _f(w.get("se_over_sites"), 5), f"{w.get('sites', 0):,}"]] + [[k, _f(v["A"]), _f(v.get("se_over_sites"), 5), f"{v.get('sites', 0):,}"] for k, v in (w.get("by_place") or {}).items() if v]) if w.get("A") is not None else [],
              (f"A 1 % loss of the held pattern moves this reading by about {_f(w.get('shift_per_1pct_loss'))}. State: {w.get('state', _tl(o))}. {DEV}." if w.get("A") is not None else "Not read: " + str(w.get("reason") or "no cell shares") + ".")))
    ec = o.get("met_a_each_cell") or {}; cells = sorted(ec.get("cells", []), key=lambda x: -(x.get("share") or 0))
    T.append(("v4-each", "Met-A for each cell: which cell moved",
              "Each cell found, read at its own identity sites against its reference profile in the atlas, in this sample's mix. When the whole-sample reading moves, these say which cell.",
              ["Cell", "Share", "Met-A", "Note"],
              [[cellname(x["cell"]), f"{100*(x.get('share') or 0):.1f} %", _f(x.get("A")) or "-", x.get("not_found_flag") or x.get("coverage_flag") or x.get("reason") or ""] for x in cells],   # a cell not found says so first
              DEV + ". Untared." if cells else "Not read: " + str(ec.get("reason") or "no cell shares") + "."))
    m = o.get("met_a") or {}; t = o.get("tare") or {}
    T.append(("v4-meta-c", "Met-A, commissioned: the neutrophil on its gauge",
              "The commissioned reading: the neutrophil's disorder at its 6,000 identity sites, against its frozen reference, tared against same-run reference arrays. Commissioned on isolated neutrophils, EPIC v1.",
              ["Reading", "Value", "State"],
              [["A_rel" if t.get("A_rel") is not None else f"A ({_tl(o)})", _f(t.get("A_rel") if t.get("A_rel") is not None else m.get("A")), str(t.get("state") or m.get("state") or "")[:160]]] if m.get("A") is not None else [],
              ("" if m.get("A") is not None else "Not read: " + str(m.get("reason") or (o.get("refusal") or "")) [:200] + ".")))
    te = (o.get("territories") or {}).get("sets") or {}
    T.append(("v4-territories", "Territories: islands and loosely held domains",
              "Islands: sites every cell type keeps unmarked, where a mark gained is a departure no reference cell makes. Domains: marked sites some cell types hold loosely, where a held mark is most easily lost. Each read against the atlas in this sample's mix; the reference reads 1.",
              ["Territory", "Disorder (A)", "Level change", "Standard error", "Sites measured"],
              [[k, _f(v.get("A")), (f"{v.get('level_change'):+.4f}" if v.get("level_change") is not None else ""), _f(v.get("se_over_sites"), 5), f"{v.get('measured', 0):,} of {v.get('set_size', 0):,}"] for k, v in te.items()],
              (DEV + ". State: " + str((o.get("territories") or {}).get("state") or _tl(o)) + ".") if te else "Not read."))
    cl = []   # distance to the entropy ceiling (CAN-005), for every atlas reading that carries it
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
              "How close each reading sits to the ceiling the physics sets for it: 1 is the reference expectation, 0 the ceiling.",
              ["Reading", "Value", "Saturation", "Distance to the ceiling", "Turnover share", "Methylated sites past 0.5"], cl,
              (DEV + ".") if cl else "Not read: no atlas reading carries it on this sample."))
    c = o.get("met_a_cscore") or {}; ce = o.get("cscore_each_cell") or {}; wg = ce.get("whole_genome") or {}; q = o.get("iam_a") or {}
    cr = [["1. C-Score, commissioned (neutrophil identity sites)", _f(c.get("C_rel") if c.get("C_rel") is not None else c.get("C")), str(c.get("C_call") or c.get("reason") or ("not read" if c.get("C") is None else ""))[:120], "commissioned" if c.get("commissioning") else ("commissioned on whole blood; untared here (needs 3 same-run reference samples for the band)" if c.get("C") is not None and sp_ == "whole blood" else ("outside what it was commissioned on" if c.get("C") is not None else ""))],
          ["2. C-Score, whole genome (every atlas site)", _f(wg.get("C")), "" if wg.get("C") is not None else str(ce.get("reason") or "not read"), DEV]]
    each = [x for x in ce.get("cells", []) if x.get("C") is not None]
    cr.append(["3. C-Score, each cell", ("; ".join(f"{cellname(x['cell'])} {x['C']:.3f}" for x in sorted(each, key=lambda x: -(x.get("share") or 0))[:8])) or "-", f"{len(each)} cells read" if each else "not read", DEV])
    qc = q.get("cscore") or {}
    cr.append(["4. C-Score of the held errors, region by region (sequencing)", _f(qc.get("C")), "" if qc.get("C") is not None else ("needs single molecules: sequencing input" if not q else "not built yet"), DEV])
    T.append(("v4-cscores", "The four C-Scores: are the departures clustered along the genome?",
              "Each asks the same question of a different map: scattered departures read near 1; departures that run along the genome read higher.", ["C-Score", "Value", "Note", "Status"], cr, ""))
    T.append(("v4-iama", "Maintenance error rate: is each methylated CpG still held, against IAM's Law",   # wiring (### WIRE-MAINT)
              "Single molecules only: the held error at the firm methylated CpGs over IAM's Law's held error at this sample's own domain looseness and loose share, on the laboratory's calibration term. No control samples are used.",
              ["Reading", "Value", "Standard error", "Operating range", "State"],
              ([["maintenance error rate", _f(q.get("maintenance_error_rate")), _f(q.get("maintenance_error_rate_se")), "{:.3f} to {:.3f}".format(*q["operating_range"]), str(q.get("state") or "")]]
               if q.get("maintenance_error_rate") is not None else []),
              (DEV + ".") if q.get("maintenance_error_rate") is not None else ("Not read: " + str(q.get("refusal")) + "." if q else "Not run: this sample has no sequencing input (arrays carry no single molecules).")))
    ga = o.get("group_a") or {}
    T.append(("v4-groupa", "Group-A: this person's group against its reference group",
              "Group-A reads a group, not one person: it compares a group's readings with a reference group's, window by window, after every member is read by this same command. Commissioned on EPIC v1 whole blood.",
              ["Group", "Reading", "Status"], [[str(ga.get("group")), str(ga.get("reading")), str(ga.get("status") or "")]] if ga.get("reading") is not None else [],
              "" if ga.get("reading") is not None else "Not part of a single-sample report: when this sample is read as one member of a series (run_series.py), Group-A's result is in that series' summary."))
    g = o.get("globe") or {}
    T.append(("v4-globe-sum", "The globe: where on the genome it changed",
              "Every site keeps one place on the sphere, set by its position in the genome; the sample is laid over its reference and only changed blocks of 10 neighboring sites light up.",
              ["Layer", "Changed blocks", "Blocks read"],
              [["whole genome", f"{g.get('blocks_changed', 0):,}", f"{g.get('blocks', 0):,}"]] + ([["Met-A's identity sites", f"{g.get('metaa_blocks_changed')}", f"{g.get('metaa_blocks')}"]] if g.get("metaa_blocks") else []) if g.get("drawn") else [],
              ("Reference: " + str(g.get("reference") or "") + ". " + DEV + ". The turning globe: " + os.path.basename(str(g.get("html") or "the globe page beside this report")) + ".") if g.get("drawn") else "Not drawn: " + str(g.get("reason") or "") + "."))
    sp = o.get("info_sphere") or {}
    T.append(("v4-sphere", "The information sphere: which cell programs moved",
              "Every site placed by how it behaves across the atlas's 79 cell types, so sites that work together sit together. The sample is read territory by territory against its own expected reference state, with its distance from that self in the sphere's own measure (the Fisher-Rao angle).",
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
_SEQ = [False]   # set by build: True for a sequencing sample (single molecules)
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
    """[(label, text)] for one report section. A sequencing sample (build sets _SEQ) gets each of the section's sequencing instruments: the field's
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
            "hold_vs_law": ("1", "derived: the held-error counter's exact expectation under the law on the sample's own molecules (F702), on the laboratory's term"),
            "kicks_held": (f"{LC.E_HOLD:.3f}", f"derived: ln({LC.G_OVER_F:.2f})"), "phi": (f"{LC.PHI:.4f}", f"derived: E_hold/M"), "coins_per_restore": ("2", "derived: two ATP equivalents per restore (A2), by the slow-write identity"),
            "koide_q": (f"{LC.Q_CELL:.4f}", LC.TAGS["Q_CELL"].lower() + " (the restore balance)"), "halves": ("1", "instrument check (calculated)"), "depth": ("", "measured")}
def _law_sphere_sec(o):
    """Edit 206: IAM's Law Sphere in the report: every output, whole and per job, beside its reference (law) value and its basis."""
    ls = o.get("law_sphere") or {}; gg = o.get("genome_globe") or {}
    h = "<h2 id='v4-law-sphere'>IAM's Law Sphere: the sample against the law</h2>"
    if ls.get("status") != "OK":
        return h + f"<p>{chip('not run')} {E(str(ls.get('reason') or 'not run on this sample (it needs a sequencing molecule file)'))}</p>"
    W = ls.get("whole") or {}; L = ls.get("layers") or []
    if ls.get("html"): h += f"<p><a href='{E(ls['html'])}'>Open IAM's Law Sphere</a>: every output below as a layer on the sphere, each pixel coloured by how far it departs from its reference value.</p>"   # edit 208 law_sphere_page
    h += ("<p>" + chip("development") + " Each pixel of the sphere (a CpG island, or 50 CpGs outside islands, on Atlas_IAMCell v3) is read from "
          "this sample's own molecules and set against the state IAM's Law predicts for the sample's own cells (the law's held error per site "
          f"{E(str((ls.get('law') or {}).get('eps_law')))} before the laboratory's term). "
          "Each angle is judged against its counting floor: a sample on the law read this deeply sits near 1 on the floor ratio.</p>")
    rows = "".join(f"<tr><td>{E(x['name'])}</td><td><b>{E(_f(W.get(x['key'] + ('_rms' if x['key'].startswith('angle') and x['key'] + '_rms' in W else ''))))}</b></td>"
                   f"<td>{E(LS_BASIS.get(x['key'], ('', ''))[0])}</td><td>{E(x['unit'])}</td><td>{E(LS_BASIS.get(x['key'], ('', ''))[1])}</td><td>{E(x['about'])}</td></tr>" for x in L)
    h += "<table><tr><th>output</th><th>this sample</th><th>reference (law)</th><th>unit</th><th>basis</th><th>what it is</th></tr>" + rows + "</table>"
    J = ls.get("jobs") or {}; K = ["units", "alarm_law", "fidelity_law", "power_factor", "hold_vs_law", "coins_per_restore", "kicks_held", "phi"]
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
    """The Deconvolver's development tools on Atlas_IAMCell_v3 (identification family wiring): every cell's share with its block-jackknife
    error, the small-share interval, the matched filter, the stacked signal and look-elsewhere q; lineages; the platform calibration line; the
    goodness of fit; the unknown cell; the law channel; read-level origin."""
    d = o.get("deconv_tools") or {}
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

def build_v4_retired(o, out, sid):   # the retired v4 report: off the button since build below is the IAMCell report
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


# ===== IAMCell one-button report : the cell's writing on IAM's Law =====
# The report reads WRITING on the cell's surface. Left end the floor 1/(1 + e^M), the lowest error a held mark can have; 1, the law's reference
# point, in the middle; right of 1 less fidelity toward the full surface; right end the ceiling, every identity site at equal odds. Every
# fixed point comes from stage_law_constants (LC); every printed number is read from the bundle (its key is printed beside it) or computed
# from a bundle value by a named law-module function. A reading the bundle lacks is printed as 'not in this bundle', never dropped.

def _sex_rule_words(r, words, json):
    """The sex rule in words: male and female bands on the chrX and chrY ratios, and what they were measured on."""
    m, f = r.get("male") or {}, r.get("female") or {}
    if all(k in m for k in ("y_min", "x_max")) and all(k in f for k in ("y_max", "x_min")):
        t = (f"male: chrY ratio at least {m['y_min']:g} and chrX ratio at most {m['x_max']:g}; female: chrY ratio at most {f['y_max']:g} and chrX ratio at least {f['x_min']:g}; otherwise unclear"
             + (f". Bands measured on {r['measured_on']}" if r.get("measured_on") else ""))
        return words(t)
    return words(json.dumps(m)) + " male; " + words(json.dumps(f)) + " female; " + words(r.get("measured_on"))

NIB = "not in this bundle"
RETIRED = re.compile(r"(?i)\b(IAM-A|Met-A|C-?Scores?|Group-A|IAM chain v4|chain v4|healthy|needlets?|Koide)\b")
_SWAP = ((r"\b([Ff])allopien\b", r"\1allopian"), (r"(?i)needlet internal linear combination \(NILC\)", "constrained internal linear combination in site space (ILC)"),
         (r"(?i)needlet internal linear combination", "constrained internal linear combination in site space"), (r"(?i)needlet[- ]style", "constrained ILC"),
         (r"(?i)\bneedlets?\b", "constrained ILC"), (r"\bNILC\b", "constrained ILC"),(r"\bMet-A[ -]C-?[Ss]core", "clustering of departures"), (r"\bIAM-A C-?[Ss]core", "clustering of maintenance departures"),
         (r"\bC-?[Ss]cores?\b", "clustering of departures"), (r"\bMet-A\b", "methylation entropy"), (r"\bIAM-A\b", "maintenance error rate"),
         (r"\bGroup-A\b", "group shift"), (r",?\s*\b(?:finding |register )?F\d{3,4}\b", ""), (r",?\s*--dev-[\w-]+", ""), (r"\(\s*\)", ""), (r"IAM chain v4", "the chain"), (r"chain v4", "the chain"), (r"\bhealthy\b", "reference"), (r"\bHealthy\b", "Reference"),
         (r"\bHEALTHY\b", "REFERENCE"), (r"\bpercentile\b", "quantile"),
         (r"(?i)\ba c[o]in[- ]flip\b", "equal odds"), (r"(?i)\bc[o]in[- ]flip\b", "equal odds"), (r"\bmore writing\b", "less fidelity"), (r"\bless writing\b", "more fidelity"),
         (r"(?i)\bKoide's (?:number|balance|relation|Q)\b", "the restore balance"), (r"(?i)\bKoide (?:balance|number|Q)\b", "restore balance"), (r"\bKoide\b", "restore balance"))
def words(t):
    """Bundle text printed in the report, in the instrument database's names (retired names and 'healthy' replaced)."""
    t = "" if t is None else str(t)
    for a, b in _SWAP: t = re.sub(a, b, t)
    return t
def bget(o, path):
    """A dotted bundle key, or None."""
    x = o
    for p in path.split("."):
        if isinstance(x, dict) and p in x: x = x[p]
        else: return None
    return x
def _n(v, d=4):
    if v is None: return NIB
    if isinstance(v, bool): return "yes" if v else "no"
    if isinstance(v, (int,)) and not isinstance(v, bool): return f"{v:,}"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5): return f"{v:.3e}"
        return f"{v:.{d}g}" if abs(v) >= 1 else f"{v:.{d}f}".rstrip("0").rstrip(".") if v != 0 else "0"
    return words(v)
def _u(u): return "0" if u == 0 else (f"{u:.2g}" if 1e-3 <= abs(u) < 1e4 else f"{u:.1e}")
def _pm(v, u, d=4): return NIB if v is None else (_n(v, d) + (f" \u00b1 {_u(u)}" if u is not None else ""))
def _sci_t(v): return NIB if v is None else (f"{v:.3e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4g}")
CELLNAME = {"cd4 t cells": "CD4 T cells", "cd8 t cells": "CD8 T cells", "nk cells": "NK cells", "b cells": "B cells", "memory b cells": "memory B cells", "naive cd8 t cells": "naive CD8 T cells", "t central memory cd4": "central memory CD4 T cells"}
def cname(c): return CELLNAME.get(str(c), str(c))

# --- the gauge's ends, each from the reading's own formula evaluated at the law's floor and at equal odds (LC.FLOOR, LC.CEILING_EPS) ---
_TLAB = [None]
def lab_term(o):
    """The laboratory term the bundle's readings were made with (iam_a.laboratory_term, else the Law Sphere's lab_term); the law module's when the bundle has none."""
    for k in ("iam_a.laboratory_term", "maintenance_in_mixture.laboratory_term", "law_sphere.whole.lab_term"):
        v = bget(o, k)
        if isinstance(v, (int, float)): return float(v), k
    return float(LC.ATLAS_TERM_LAW), "law module ATLAS_TERM_LAW"
def ends_held(eps):      # A = rate / (laboratory term x law's held error), as A_CONTROL_FREE, with the term the reading itself used
    t = _TLAB[0] or LC.ATLAS_TERM_LAW
    return LC.GAUGE_LOW_HELD(t, eps), LC.GAUGE_HIGH_HELD(t, eps)
def ends_rate(q_law):    # reading = rate / the law's rate (stray level or held error as read)
    return LC.GAUGE_LOW_RATE(q_law), LC.GAUGE_HIGH_RATE(q_law)
def ends_odds(d_law):    # reading = D_law / D, D = (1 - q)/q
    return LC.GAUGE_LOW_ODDS(d_law), LC.GAUGE_HIGH_ODDS(d_law)
def band_of(v, u, width):   # the normal operating range around 1: LC.OPERATING_HALFWIDTH (k = 2) on the reading's ln uncertainty and the person width
    if v is None or u is None or v <= 0: return None, None
    h = LC.OPERATING_HALFWIDTH(u / v, width); return (math.exp(-h), math.exp(h)), h
def _rng(band):
    if not band: return NIB
    f = lambda x: f"{x:.3f}" if 1e-3 <= x < 1e3 else f"{x:.2e}"
    return f"{f(band[0])} to {f(band[1])}"
def state_of(v, band):
    if v is None: return NIB
    if band is None: return "no operating range in this bundle"
    if v > band[1]: return "exceedance right of 1 (less fidelity)"
    if v < band[0]: return "exceedance left of 1 (more fidelity)"
    return "inside the operating range"
def position(v, fl, cl):
    """How far along its half of the gauge the reading sits (log scale): + toward the ceiling, - toward the floor."""
    if v is None or v <= 0: return NIB
    if v > cl: return f"beyond the ceiling ({v / cl:.2f} x the ceiling): the rate is past equal odds; check the cell's identity at these runs"
    if v < fl: return "below the floor"
    return f"{100 * math.log(v) / math.log(cl):+.1f} % of the way to the ceiling" if v >= 1 else f"{100 * math.log(v) / math.log(fl):.1f} % of the way to the floor"

def _gitrev():
    try:
        import subprocess
        return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or "not recorded"
    except Exception: return "not recorded"

def _is_array(o):
    """An array sample: its platform is an array (the intake names it), whatever the specimen says."""
    return bool(o.get("array_type") or bget(o, "intake.array_type")) and not bget(o, "sequencing_values.source")

def _array_cell_rows(o):
    """Each called cell on an array: methylation entropy at its identity sites (met_a_each_cell; band 0.95 to 1.05) and the clustering of its departures
    (cscore_each_cell, against its derived limit), both against IAM-Atlas v2.1 in the sample's own shares."""
    me = {c["cell"]: c for c in (bget(o, "met_a_each_cell.cells") or []) if isinstance(c, dict)}
    cs = {c["cell"]: c for c in (bget(o, "cscore_each_cell.cells") or []) if isinstance(c, dict)}
    rows = []
    for c in sorted(set(me) | set(cs), key=lambda c: -((me.get(c) or cs.get(c) or {}).get("share") or 0)):
        m, s = me.get(c) or {}, cs.get(c) or {}
        mv = (f"{_pm(m['A'], m.get('se_over_sites'))}: " + ("inside 0.95 to 1.05" if 0.95 <= m["A"] <= 1.05 else ("right of 1.05" if m["A"] > 1.05 else "left of 0.95"))) if m.get("A") is not None else NIB
        sv = (f"{_n(s['C'], 4)}: " + ("within its limit " if s.get("within") else "beyond its limit ") + _n(s.get("limit"), 4)) if s.get("C") is not None else NIB
        rows.append([cname(c), f"{100 * ((m or s).get('share') or 0):.1f} %", mv, sv, _n(m.get("n_sites")), _n(s.get("n_sites"))])
    return rows

def _array_cells(o, add):
    rows = _array_cell_rows(o)
    if not rows: return
    add(("p", "<b>On an array</b> each called cell is read against IAM-Atlas v2.1 (measured on purified cells; the reference by role on arrays) mixed in this sample's own cell shares: "
              "methylation entropy at the cell's identity sites (1 = the atlas's order; operating band 0.95 to 1.05) and the clustering of its departures along the genome "
              "(against the cell's derived limit). The maintenance and de novo scores need molecules and are read on sequencing."))
    add(("table", ["Cell", "Share", "Methylation entropy at identity sites ± u", "Clustering of departures (limit)", "Identity sites read", "Sites clustered"], rows, [1.5, 0.6, 1.6, 1.6, 0.8, 0.8]))
    add(("note", "Keys: met_a_each_cell.cells[].A, .se_over_sites, .n_sites; cscore_each_cell.cells[].C, .limit, .within, .n_sites."))
    _ni = (o.get("cell_shares") or {}).get("not_identifiable_on_arrays") or {}
    if _ni.get("cells"): add(("p", "<b>Known limit.</b> " + _ni.get("reason", "") + " (" + ", ".join(_ni["cells"]) + "; key cell_shares.not_identifiable_on_arrays)."))

def _array_whole(o, add):
    rows = []
    for nm_, key, f_ in (("Methylation entropy, whole array (sample over expected)", "array_entropy", lambda x: (x.get("ratio"), x.get("ratio_se"), "1")),
                         ("Fisher-Rao angle from the expected state (rms over reference rms)", "array_distance", lambda x: ((x.get("whole") or {}).get("ratio"), (x.get("whole") or {}).get("ratio_se"), "1")),
                         ("Clustering of departures along the genome", "array_clustering", lambda x: (x.get("C"), None, f"limit {_n(x.get('limit'), 4)}"))):
        x = o.get(key) or {}
        if x.get("status") == "OK":
            v, u, ref = f_(x); rows.append([nm_, _pm(v, u), ref, key])
    if rows:
        ex = bget(o, "array_entropy.expected_state.what") or "IAM-Atlas v2.1 mixed in the sample's own cell shares"
        add(("p", f"<b>Whole-array readings</b> against the array's expected state: {words(ex)}."))
        add(("table", ["Reading", "Value ± u", "Reference", "Bundle key"], rows, [2.6, 1.0, 1.1, 1.4]))
    else: add(("p", f"Whole-sample readings: {NIB}."))

def _array_where(o, add, base):
    wc = o.get("where_compare") or {}; pl = wc.get("places") or []
    if pl:
        rows = [[f"{p.get('chr')}:{_n(p.get('start') or p.get('pos'))}", words(p.get("kind") or p.get("side") or ""), words(p.get("nearest_gene_refseq") or p.get("gene") or NIB),
                 words(p.get("cpg_context") or ""), words(p.get("source") or "")] for p in pl[:12]]
        add(("p", f"<b>Locator places on this array</b> (where_compare): {len(pl)} places named; the twelve first are shown."))
        add(("table", ["Place (hg19)", "Side", "Nearest gene", "CpG context", "Read by"], rows, [1.5, 0.7, 1.6, 1.0, 1.4]))
    else:
        un = len(wc.get("unplaced") or [])
        add(("p", "Locator places on this array: none named" + (f" ({un} flagged CpGs could not be placed)" if un else "") + "."))
    mf = base + "_array_globe.npz"
    if os.path.exists(mf):
        try:
            import report_globes as RG
            fp = base + "_array_globe.png"
            RG.globe_png(mf, fp, layer="sky_nested", title="The array's Globe: where along the genome the array departs from its expected state",
                         label="departure from the array's expected state (IAM-Atlas v2.1 in the sample's shares), in standard errors (red: more writing; blue: less)", note="Each pixel is a block of array sites in the atlas's genome order. Gray: genome the array does not measure (array-blind) or sites set aside (chrX, chrY, chrM).")
            add(("img", fp, 6.8))
            add(("note", "Map: array_globe (the array address map, IAM-Atlas v2.1 sites on the HEALPix sky), drawn from the run's own map file; red: departure toward more writing, blue: toward less."))
        except Exception as e: add(("note", f"the array's Globe was not drawn: {type(e).__name__}: {e}"[:200]))

def law_rows(o, sid=None):
    """Section 1-7 blocks of the report. Each block: ('h2', text) ('p', text) ('note', text) ('flag', text) ('table', header, rows, widths) ('img', path, width_in)."""
    K = []; add = K.append; SC = []   # SC: every score on the gauge, kept for the researcher report's first page (o["_law_scores"])
    _TLAB[0], tkey = lab_term(o)
    base = o.get("_fig_base") or "report"
    _arr = _is_array(o)
    # ---- 1. sample and sex ----
    v = o.get("versions") or {}
    add(("h2", "1. The sample and its sex"))
    add(("table", ["", "Value", "Bundle key"], [
        ["Sample", words(sid if sid is not None else o.get("sample_id")), "sample_id (as typed by the operator)"], ["Run", words(o.get("run_id")), "run_id"],
        ["Chain that read it", f"commit {v.get('chain_commit') or NIB}" + (" (uncommitted changes)" if v.get("chain_dirty") else ""), "versions.chain_commit"],
        ["Read at", words(v.get("run_timestamp_utc") or NIB), "versions.run_timestamp_utc"],
        ["Specimen", words(o.get("specimen") or NIB), "specimen"],
        ["Platform", words(bget(o, "iamrcell.platform") or o.get("array_type") or NIB), "iamrcell.platform"],
        *([] if _arr else [["Molecule file", words(bget(o, "sequencing_values.source") or NIB), "sequencing_values.source"],
                           ["Molecule lines counted", _n(bget(o, "sequencing_values.lines_counted")), "sequencing_values.lines_counted"]]),
        ["Cell shares read on", words(str(bget(o, "cell_shares.reference") or NIB).replace("Atlas_IAMCell_v3", "Atlas_IAMCell v3")), "cell_shares.reference"],
        ["Report module", f"commit {_gitrev()}", "(the report's own repository state)"],
        ["Laboratory term the readings used", f"{_TLAB[0]:g}", tkey], ["Laboratory term in the law module now", f"{LC.ATLAS_TERM_LAW:g}", "stage_law_constants.ATLAS_TERM_LAW"]], [1.6, 3.4, 2.1]))
    t_module = float(LC.ATLAS_TERM_LAW)
    if abs(_TLAB[0] - t_module) > 1e-9:
        add(("flag", f"The readings in this bundle were made with laboratory term {_TLAB[0]:g} ({tkey}); the law module now carries {LC.ATLAS_TERM_LAW:g}. Every maintenance reading is printed as the bundle has it; re-run the sample to read it on the current term."))
    sx = o.get("sex_reading")
    if isinstance(sx, dict) and sx.get("read_sex"):
        dec = sx.get("declared_sex"); rs = {"M": "male", "F": "female"}.get(sx["read_sex"], sx["read_sex"])
        add(("table", ["Sex", "Value", "Bundle key"], [
            ["Read from the molecules", rs, "sex_reading.read_sex"], ["chrX reads ratio", _n(sx.get("x_ratio")), "sex_reading.x_ratio"],
            ["chrY reads ratio", _n(sx.get("y_ratio")), "sex_reading.y_ratio"], ["Declared in the record", words(dec) if dec else "not declared", "sex_reading.declared_sex"],
            ["Check", words(sx.get("check")), "sex_reading.check"],
            ["Rule", _sex_rule_words(sx.get("rule") or {}, words, json), "sex_reading.rule"]], [1.6, 3.4, 2.1]))
        if dec and str(dec)[:1].upper() != str(sx["read_sex"])[:1].upper():
            add(("flag", f"FLAG: the sex read from the molecules ({rs}) disagrees with the record ({words(dec)})."))
    elif (o.get("sample_sex") or {}).get("read"):
        ss = o["sample_sex"]; rs = {"M": "male", "F": "female"}.get(ss["read"], ss["read"]); fr = ss.get("read_from") or {}
        add(("p", f"<b>Sex:</b> {rs}, read from {words(fr.get('array_probes') or 'the sample') if isinstance(fr, dict) else words(fr)} (sample_sex.read); declared in the record: "
                  f"{words(ss.get('given_in_record')) if ss.get('given_in_record') else 'not declared'}; {words(ss.get('agreement') or '').lower()}."))
        if ss.get("agreement") == "DISAGREES": add(("flag", f"FLAG: the sex read from the sample ({rs}) disagrees with the record ({words(ss.get('given_in_record'))})."))
    else: add(("p", "<b>Sex:</b> not read (no sex reading in this bundle)."))
    lc = o.get("label_check") or {}
    add(("p", f"<b>Label check</b> (label_check): specimen '{words(lc.get('specimen') or NIB)}'; cell named by the record: {words(lc.get('claimed_cell') or 'none')}; "
              f"the chain's main cell: {cname(lc.get('chain_cell') or NIB)}; agrees: {_n(lc.get('agrees')) if lc.get('agrees') is not None else 'not applicable'}. {words(lc.get('note') or '')}"))
    if o.get("banner"): add(("flag", words(o["banner"])))
    # ---- 2. cell composition ----
    cs = o.get("cell_shares") or {}
    add(("h2", "2. Cell composition (the Deconvolver)"))
    cells = cs.get("cells") or []
    if not cells: add(("p", f"Cell shares: {NIB}."))
    else:
        _cm = cs.get("commissioning") or {}
        _iv = (f" Interval: {words(cs.get('interval'))}" + (f"; coverage factor k = {_n(cs.get('coverage_factor'))}" if cs.get("coverage_factor") is not None else "") + ".") if cs.get("interval") else ""
        add(("p", f"Tool: {words(cs.get('tool'))}. Read on {words(str(cs.get('reference')).replace('Atlas_IAMCell_v3', 'Atlas_IAMCell v3'))} "
                  f"({_n(cs.get('markers_measured'))} of {_n(cs.get('markers'))} markers read; cell_shares.markers_measured).{_iv}"
                  + (f" Status: {words(_cm.get('status')).lower()}" + (f"; {words(_cm.get('note'))}" if _cm.get("note") else "") + "." if _cm.get("status") else "")))
        # the headline shares are the Deconvolver's own record: main's weighted non-negative fit, the cells called present (cell_shares.cells_called),
        # the called cells refitted, intervals from bootstrapping the whole procedure. No share is negative by construction.
        called = set(cs.get("cells_called") or [])
        def bnd(c):
            lo, hi = c.get("interval_95") or (c["share"], c["share"])
            return dict(cell=c["cell"], share=max(c["share"], 0.0), lo=max(lo, 0.0), hi=max(hi, 0.0), u=c.get("standard_uncertainty"),
                        basis="the called cells refitted; whole-procedure bootstrap 95 % (cell_shares.cells)")
        BC = [bnd(c) for c in cells]
        det = [c for c in BC if c["cell"] in called] if called else [c for c in BC if c["lo"] > 0]; rest = [c for c in BC if c not in det]
        det.sort(key=lambda c: -c["share"]); rest.sort(key=lambda c: -c["share"])
        stk = bget(o, "atlas_layers.identifier_stack.cells") or {}
        fp = base + "_shares.png"
        try: RF.shares_png(fp, [dict(cell=cname(c["cell"]), share=c["share"], lo=c["lo"], hi=c["hi"]) for c in det], title="Detected cells: share and its bounded interval"); add(("img", fp, 6.6))
        except Exception as e: add(("note", f"shares figure not drawn: {type(e).__name__}"))
        rows = []
        for c in det:
            s_ = stk.get(c["cell"]) or {}
            rows.append([cname(c["cell"]), f"{100 * c['share']:.2f} %", f"{100 * c['u']:.2f} %" if c.get("u") is not None else NIB, f"{100 * c['lo']:.2f} to {100 * c['hi']:.2f} %", c["basis"],
                         (f"{100 * s_['stacked_share']:.2f} \u00b1 {100 * s_['stacked_share_se']:.2f} % ({_n(s_.get('identifiers_covered'))} identifiers)" if s_.get("stacked_share") is not None else NIB)])
        add(("table", ["Detected cell", "Share", "u", "Interval (bounded)", "Basis", "Brilliance-weighted stacked signal (a test statistic, not a share)"], rows, [1.6, 0.65, 0.55, 1.2, 1.25, 1.85]))
        add(("note", "Keys: cell_shares.cells[].share, .standard_uncertainty, .interval_95; cell_shares.cells_called; "
                     "atlas_layers.identifier_stack.cells[].stacked_share and .stacked_share_se. A cell is detected when the Deconvolver calls it present (cell_shares.cells_called: Benjamini-Hochberg 5 % and a share of at least 2 standard errors)."))
        pos = [c for c in rest if c["share"] > 0]; zer = [c for c in rest if c["share"] <= 0]
        add(("p", "<b>Cells not detected</b> (not called present): " + "; ".join(f"{cname(c['cell'])} {100 * c['share']:.2f} % (0 to {100 * c['hi']:.2f} %)" for c in pos)
                  + (f". Printed as 0 % (bounded at zero; the fit gave a share below 0): " + ", ".join(cname(c["cell"]) for c in zer) if zer else "") + "."))
        tdet = sum(c["share"] for c in det)
        add(("p", f"<b>Sums.</b> The detected cells' shares sum to {100 * tdet:.2f} % (the called cells are refitted alone)."))
        su = bget(o, "law_sphere.shares_used") or bget(o, "methylation_entropy.shares_used") or {}
        if su:
            byc = {c["cell"]: c["share"] for c in cells}; dif = sorted(((abs(su.get(c, 0) - byc.get(c, 0)), c) for c in set(su) | set(byc)), reverse=True)
            src = words(bget(o, "law_sphere.shares_source") or NIB)
            add(("p", f"<b>Shares the law-referenced stages used</b> (law_sphere.shares_used, from {src}; the same shares in methylation_entropy, globe and where): "
                      + "; ".join(f"{cname(c)} {100 * su[c]:.1f} %" for c in sorted(su, key=lambda c: -su[c])[:6]) + f"; {len(su)} cells, sum {100 * sum(su.values()):.2f} %."))
            if dif and dif[0][0] > 0.02:
                add(("flag", f"The law's expected point in sections 4 and 5 was set with shares that differ from the composition above by up to {100 * dif[0][0]:.1f} points "
                             f"({cname(dif[0][1])}: {100 * su.get(dif[0][1], 0):.1f} % against {100 * byc.get(dif[0][1], 0):.1f} %). Both are printed as the bundle has them."))
        mx = o.get("mixture_check") or {}
        if mx.get("groups"):
            add(("p", f"<b>Mixture check</b> (mixture_check): {words(mx.get('rule'))} Groups: " + "; ".join(f"{words(g['group'])} {100 * g['share']:.1f} %" for g in mx["groups"])
                      + f" (sum {100 * sum(g['share'] for g in mx['groups']):.1f} %: each group adds its cells' shares, so the groups need not sum to 100 %). Mixed: {_n(mx.get('mixed'))}."))
    add(("p", f"<b>Birth marks covered:</b> {NIB}."))
    for k in ("cell_shares_v21", "megakaryocyte_stand_in"):
        x = o.get(k)
        if isinstance(x, dict) and x.get("status"): add(("note", f"{k}: {words(x.get('status')).lower()}: {words(x.get('reason'))}"))
    if isinstance(o.get("cell_shares_provisional"), dict): add(("note", "cell_shares_provisional: " + words(o["cell_shares_provisional"].get("flag")) + " (not printed as shares)."))
    # ---- 3. each cell on the law ----
    ec = o.get("each_cell") or {}
    add(("h2", "3. Each cell on IAM's Law"))
    ce = ec.get("cells") or {}
    if not ce and not _arr: add(("p", f"Per-cell maintenance and de novo scores: {NIB}" + (f" ({words(ec.get('reason'))})" if ec.get("reason") else "") + "."))
    else:
        add(("p", f"{words(ec.get('label'))[:1].upper()}{words(ec.get('label'))[1:]}. Scored: {words(ec.get('scored_only'))}. Maintenance (held side): the cell's maintenance error rate at methylated CpGs over the law's at the cell's own layout, "
                  f"on the laboratory term (LC.A_CONTROL_FREE). De novo (bare side): the cell's stray-writing rate at unmethylated CpGs over the law's stray level; the bundle's value is (q_cell - meter)/q_law, the islands meter taken off first. "
                  f"1 = the law's reference point. Operating range: LC.OPERATING_HALFWIDTH (k = 2) on the cell's own uncertainty and the person-to-person width "
                  f"({LC.SD_PERSON_LN_HELD} held, {LC.SD_PERSON_LND_BARE} unmethylated; law module). Floor and ceiling: the reading's formula at the law's floor {LC.FLOOR:.3e} and at equal odds {LC.CEILING_EPS}."))
        order = sorted(ce, key=lambda c: -(ce[c].get("share") or 0)); gh, gb, rows, rows2 = [], [], [], []
        for c in order:
            x = ce[c]; h = x.get("held") or {}; b = x.get("bare") or {}
            A, Au = h.get("A_cell"), h.get("A_se"); Bv, Bu = b.get("B_cell"), b.get("B_se")
            if A is not None and h.get("eps_law"):
                fl, cl = ends_held(h["eps_law"]); band, hw = band_of(A, Au, LC.SD_PERSON_LN_HELD)
                gh.append(dict(name=f"{cname(c)} ({100 * x.get('share', 0):.1f} %)", value=A, u=Au, band=band, floor=fl, ceiling=cl))
                rows.append([cname(c), "maintenance", _pm(A, Au), _rng(band), state_of(A, band), _sci_t(fl), _sci_t(cl), position(A, fl, cl)])
                SC.append(dict(where=cname(c), reading="Maintenance error rate on the law", key=f"each_cell.cells.{c}.held.A_cell", value=A, u=Au, band=band, state=state_of(A, band), floor=fl, ceiling=cl))
            else: rows.append([cname(c), "maintenance", (f"not assessable: {words(h.get('reason') or h.get('status'))}" if h.get("status") else NIB), "", "", "", "", ""])
            if Bv is not None and b.get("q_law"):
                fl, cl = ends_rate(b["q_law"]); band, hw = band_of(Bv, Bu, LC.SD_PERSON_LND_BARE)
                gb.append(dict(name=f"{cname(c)} ({100 * x.get('share', 0):.1f} %)", value=Bv, u=Bu, band=band, floor=fl, ceiling=cl))
                rows.append([cname(c), "de novo", _pm(Bv, Bu), _rng(band), state_of(Bv, band), _sci_t(fl), _sci_t(cl), position(Bv, fl, cl)])
                SC.append(dict(where=cname(c), reading="De novo methylation rate on the law", key=f"each_cell.cells.{c}.bare.B_cell", value=Bv, u=Bu, band=band, state=state_of(Bv, band), floor=fl, ceiling=cl))
            else: rows.append([cname(c), "de novo", (f"not assessable: {words(b.get('reason') or b.get('status'))}" if b.get("status") else NIB), "", "", "", "", ""])
            lf = x.get("law_fingerprint") or {}
            nm = ((lf.get("named_by_law") or {}).get("nearest") or [{}])[0]
            rows2.append([cname(c), _n(h.get("molecules")), _n(b.get("molecules")), words((lf.get("held") or {}).get("state", NIB)), words((lf.get("bare") or {}).get("state", NIB)),
                          _n(lf.get("consistent_with_type")) if lf.get("consistent_with_type") is not None else NIB,
                          (f"{cname(nm.get('cell'))} (distance {_n(nm.get('joint_distance'))})" if nm.get("cell") else NIB)])
        for nm_, g in (("maintenance", gh), ("denovo", gb)):
            if g:
                fp = base + f"_cells_{nm_}.png"
                try: RF.law_gauge_png(fp, g, title=("Maintenance error rate on the law, each detected cell" if nm_ == "maintenance" else "De novo methylation rate on the law, each detected cell")); add(("img", fp, 7.0))
                except Exception as e: add(("note", f"gauge not drawn: {type(e).__name__}: {e}"[:160]))
        add(("note", "The gauges show the cells with a reading; a cell with too few molecules at its unique runs is listed in the table as not assessable."))
        add(("table", ["Cell", "Reading", "Value \u00b1 u", "Operating range", "State", "Floor", "Ceiling", "Gauge position"], rows, [1.15, 0.75, 0.85, 0.85, 1.25, 0.65, 0.55, 0.95]))
        add(("note", "Keys: each_cell.cells[cell].held.A_cell, .A_se, .eps_law (maintenance); each_cell.cells[cell].bare.B_cell, .B_se, .q_law (de novo). Operating range, floor, ceiling and position are computed from those keys by the law module (LC.OPERATING_HALFWIDTH, LC.A_CONTROL_FREE, LC.FLOOR, LC.CEILING_EPS)."))
        add(("table", ["Cell", "Molecules (held)", "Molecules (de novo)", "Held side vs its atlas type", "Unmethylated side vs its atlas type", "Consistent with type", "Nearest type by the law"], rows2, [1.1, 0.65, 0.7, 1.35, 1.35, 0.7, 1.15]))
        add(("note", "Keys: each_cell.cells[cell].held.molecules, .bare.molecules, .law_fingerprint.held.state, .law_fingerprint.bare.state, .law_fingerprint.consistent_with_type, .law_fingerprint.named_by_law.nearest[0]."))
        me = bget(o, "methylation_entropy.each_cell") or {}
        r3 = [[cname(c), f"{100 * (x.get('share') or 0):.2f} %", _pm(x.get("ratio"), x.get("ratio_se")), _sci_t(x.get("ratio_at_floor")), _sci_t(x.get("ratio_at_full_surface")), _n(x.get("cpgs"))]
              for c, x in sorted(me.items(), key=lambda kv: -(kv[1].get("share") or 0)) if isinstance(x, dict) and x.get("ratio") is not None]
        if r3:
            add(("p", "<b>Methylation entropy at each cell's own identity CpGs</b> (normalized methylation entropy over the law's, at the sample's depth; methylation_entropy.each_cell). Operating range: " + NIB + "."))
            add(("table", ["Cell", "Share used by this stage", "Entropy over the law's \u00b1 u", "Floor", "Ceiling (full surface)", "CpGs"], r3, [1.6, 0.7, 1.4, 1.0, 1.3, 0.9]))
        if ec.get("not_detected"): add(("p", "<b>Not scored</b> (each_cell.not_detected): " + ", ".join(cname(c) for c in ec["not_detected"]) + "."))
    if not _arr: add(("p", f"<b>Within-person readings</b> (each cell against the same person's other cells): {NIB}. <b>Shared offset</b> (the cells moving together): {NIB}."))
    if _arr and not ce: _array_cells(o, add)
    # ---- 4. whole-sample readings ----
    add(("h2", "4. Whole-sample readings on the gauge"))
    add(("p", "A whole-sample score is a summary line; each cell's own reading (section 3) is the answer."))
    W_ = []
    ia = o.get("iam_a") or {}
    if ia.get("maintenance_error_rate") is not None and ia.get("law_expected_held_error"):
        fl, cl = ends_held(ia["law_expected_held_error"]); W_.append(("Maintenance error rate on the law", "iam_a.maintenance_error_rate", ia["maintenance_error_rate"], ia.get("maintenance_error_rate_se"), ia.get("operating_range"), fl, cl, ia.get("state"), (ia.get("floor"), ia.get("ceiling"))))
    mm = o.get("maintenance_in_mixture") or {}
    if mm.get("maintenance_error_rate") is not None and mm.get("law_held_error"):
        fl, cl = ends_held(mm["law_held_error"]); W_.append(("Maintenance error rate in the mixture", "maintenance_in_mixture.maintenance_error_rate", mm["maintenance_error_rate"], mm.get("maintenance_error_rate_se"), mm.get("operating_range"), fl, cl, mm.get("state"), (mm.get("floor"), mm.get("ceiling"))))
    bs = bget(o, "bare_side.score") or {}
    if bs.get("bare_score") is not None and bs.get("D_law"):
        fl, cl = ends_odds(bs["D_law"]); W_.append(("De novo methylation rate on the law", "bare_side.score.bare_score", bs["bare_score"], bs.get("bare_score_se"), bs.get("operating_range"), fl, cl, bs.get("state"), (None, None)))
    mi = bget(o, "methylation_entropy.identity") or {}
    if mi.get("ratio") is not None: W_.append(("Methylation entropy at identity CpGs", "methylation_entropy.identity.ratio", mi["ratio"], mi.get("ratio_se"), None, mi.get("ratio_at_floor"), mi.get("ratio_at_full_surface"), None, (None, None)))
    for comp, x in (bget(o, "methylation_entropy.by_compartment") or {}).items():
        if isinstance(x, dict) and x.get("ratio") is not None and x.get("ratio_at_floor"):
            W_.append((f"Methylation entropy, {words(comp)}", f"methylation_entropy.by_compartment.{comp}.ratio", x["ratio"], x.get("ratio_se"), None, x["ratio_at_floor"], x.get("ratio_at_full_surface"), None, (None, None)))
    nmi = o.get("never_marked_islands") or {}
    for part, nm_ in (("all", "Stray methylation at never-marked CpG islands"), ("off_array", "Stray methylation at never-marked islands no array probe reads")):
        x = nmi.get(part) or {}
        if x.get("ratio") is not None and x.get("level_law"):
            fl, cl = ends_rate(x["level_law"]); W_.append((nm_, f"never_marked_islands.{part}.ratio", x["ratio"], x.get("ratio_se"), None, fl, cl, None, (None, None)))
    cb = bget(o, "atlas_layers.constitutive_background") or {}
    if cb.get("reading") is not None and cb.get("law_held_error_as_read"):
        fl, cl = ends_rate(cb["law_held_error_as_read"]); W_.append(("Maintenance error at the constitutive background", "atlas_layers.constitutive_background.reading", cb["reading"], cb.get("reading_se"), cb.get("operating_range"), fl, cl, cb.get("exceedance"), (None, None)))
    if W_:
        gr, rows = [], []
        for nm_, key, val, u, rng, fl, cl, st, given in W_:
            band = tuple(rng) if rng else None
            gr.append(dict(name=nm_.strip(), value=val, u=u, band=band, floor=fl, ceiling=cl))
            chk = ""
            if given[0] is not None and given[1] is not None:
                ok = abs(given[0] / fl - 1) < 1e-3 and abs(given[1] / cl - 1) < 1e-3; chk = " (= bundle)" if ok else f" (bundle: {_sci_t(given[0])} / {_sci_t(given[1])})"
            SC.append(dict(where="whole sample", reading=nm_.strip(), key=key, value=val, u=u, band=band, state=words(st) if st else state_of(val, band), floor=fl, ceiling=cl))
            rows.append([nm_.strip() + f"\n{key}", _pm(val, u), f"{band[0]:.4f} to {band[1]:.4f}" if band else NIB, words(st) if st else state_of(val, band), _sci_t(fl), _sci_t(cl) + chk, position(val, fl, cl)])
        fp = base + "_whole.png"
        try: RF.law_gauge_png(fp, gr, title="Whole-sample readings on the law's gauge"); add(("img", fp, 7.0))
        except Exception as e: add(("note", f"gauge not drawn: {type(e).__name__}: {e}"[:160]))
        add(("table", ["Reading (bundle key)", "Value \u00b1 u", "Operating range", "State", "Floor", "Ceiling", "Gauge position"], rows, [1.9, 0.85, 0.95, 1.2, 0.65, 0.75, 0.95]))
        add(("note", "Floor and ceiling are each reading's formula evaluated at the law's floor (LC.FLOOR) and at equal odds (LC.CEILING_EPS): maintenance readings with LC.A_CONTROL_FREE on the "
                     "law's held error at the sample's layout (iam_a.law_expected_held_error, maintenance_in_mixture.law_held_error); the de novo reading D_law/D with bare_side.score.D_law; island and "
                     "background readings over their law level (never_marked_islands.*.level_law, atlas_layers.constitutive_background.law_held_error_as_read); entropy ends as the bundle gives them "
                     "(methylation_entropy.*.ratio_at_floor, .ratio_at_full_surface). '(= bundle)': the bundle's own floor and ceiling agree with the law module's."))
    elif _arr: _array_whole(o, add)
    else: add(("p", f"Whole-sample readings: {NIB}."))
    ws = bget(o, "where_shape.whole") or {}
    if ws:
        add(("p", "<b>Co-methylation and loss runs</b> (where_shape.whole; observed over the law's independence; fixed ends are not defined for these counts):"))
        add(("table", ["Reading", "Observed", "Expected", "Observed / expected", "Operating half-width (ln)", "Exceedance"],
             [[words(k).replace("_", " "), _n(x.get("observed")), _n(x.get("expected")), _pm(x.get("reading"), x.get("reading_se_at_law")), _n(x.get("operating_halfwidth_ln")), _n(x.get("exceedance"))]
              for k, x in ws.items() if isinstance(x, dict)], [1.5, 0.9, 0.9, 1.3, 1.3, 0.9]))
    lw = bget(o, "law_sphere.whole") or {}; rb = bs.get("restore_balance") or {}
    lr = [["Retention energy per methylated CpG (kT)", _n(lw.get("kicks_held")), f"{LC.E_HOLD:.4f} (LC.E_HOLD)", "law_sphere.whole.kicks_held"],
          ["Share of each ATP kept as hold", _n(lw.get("phi")), f"{LC.PHI:.4f} (LC.PHI)", "law_sphere.whole.phi"],
          ["ATP per restore", _n(lw.get("coins_per_restore")), f"{float(LC.COINS_OF_PUSH(LC.W)):.4g} (the law: COINS_OF_PUSH at the paid hold W)", "law_sphere.whole.coins_per_restore"],
          ["State fidelity to the law (cos\u00b2)", _n(lw.get("fidelity_law")), "1", "law_sphere.whole.fidelity_law"],
          ["Bhattacharyya coefficient (power factor)", _n(lw.get("power_factor")), "1", "law_sphere.whole.power_factor"],
          ["Angle to the law (rms, rad)", _n(lw.get("angle_law_rms")), f"counting floor {_n(lw.get('floor_rms'))}", "law_sphere.whole.angle_law_rms"],
          ["Restore balance of the unmethylated record, (1 + 1/D)/3 at l* = 1/e", _n(rb.get("restore_balance")), f"{_n(rb.get('restore_balance_law'))} (bundle's law value); pump ceiling {LC.PUMP_CEILING:.4f}", "bare_side.score.restore_balance"]]
    if not _arr: add(("p", "<b>The law's fixed marks beside this sample</b>:")); add(("table", ["Reading", "This sample", "The law", "Bundle key"], lr, [2.4, 0.9, 1.9, 1.9]))
    # ---- 5. where ----
    add(("h2", "5. Where: Locator places and the Globe"))
    wh = o.get("where") or {}
    if wh:
        rows = []
        for side in ("loss", "gain"):
            x = wh.get(side) or {}; dl = x.get("detection_limit") or {}
            rows.append([side, _n(x.get("tested")), _n(x.get("called")), _n(x.get("called_beyond_operating_limit")), _n(x.get("observed_over_expected")),
                         f"{_n(dl.get('count_needed'))} calls ({_n(dl.get('times_expected'))} x expected)", _n(x.get("array_blind_called")), _n(x.get("places_in_bundle") or len(x.get("places") or []))])
        add(("p", f"Places tested against the law's expected point in the sample's own shares, false discovery rate {_n(wh.get('fdr'))} (where.fdr). Loss: {words((wh.get('loss') or {}).get('meaning'))}. Gain: {words((wh.get('gain') or {}).get('meaning'))}."))
        add(("table", ["Side", "Tested", "Called", "Beyond operating limit", "Observed / expected", "Detection limit", "Array-blind called", "Places in bundle"], rows, [0.5, 0.75, 0.6, 0.85, 0.8, 1.45, 0.8, 0.75]))
        add(("note", "Keys: where.loss.* and where.gain.* (tested, called, called_beyond_operating_limit, observed_over_expected, detection_limit, array_blind_called, places_in_bundle)."))
        fp = base + "_places.png"
        try: RF.places_png(fp, {s: (wh.get(s) or {}).get("places") or [] for s in ("loss", "gain")}, title="Locator places by chromosome (the places carried in the bundle)"); add(("img", fp, 6.8))
        except Exception as e: add(("note", f"places figure not drawn: {type(e).__name__}"))
        top = []
        for side in ("loss", "gain"):
            for p in sorted((wh.get(side) or {}).get("places") or [], key=lambda p: p.get("q", 1))[:8]:
                top.append([side, f"{p.get('chr')}:{_n(p.get('start'))}-{_n(p.get('end'))}", f"{words(p.get('kind'))}, {_n(p.get('cpgs'))} CpGs", f"{words(p.get('nearest_gene_refseq'))} ({words(p.get('relation_refseq'))})",
                            words(p.get("cpg_context")), "no" if p.get("array_visible") is False else "yes", _n(p.get("times_expected")), f"{p.get('q', float('nan')):.1e}"])
        add(("table", ["Side", "Place (hg19)", "Unit", "Nearest gene", "CpG context", "Array sees it", "x expected", "q"], top, [0.45, 1.6, 0.95, 1.4, 0.7, 0.55, 0.6, 0.6]))
        add(("note", "Keys: where.loss.places[] and where.gain.places[] (chr, start, end, kind, cpgs, nearest_gene_refseq, relation_refseq, cpg_context, array_visible, times_expected, q); the eight lowest q per side. The full list is the bundle's places file (where.places_file)."))
    elif _arr: _array_where(o, add, base)
    else: add(("p", f"Locator places: {NIB}."))
    wj = o.get("where_judged") or {}
    if wj.get("readers"):
        def _rd(s):
            a = str(s).split("|"); return words(" ".join(x.replace("_", " ") for x in a if x not in ("default",)))
        add(("p", f"<b>Calls judged</b> (where_judged): {words(wj.get('rule'))}; main cell {cname(wj.get('cell'))}."))
        add(("table", ["Reader", "Called", "Beyond operating limit", "False places expected at most", "Label"],
             [[_rd(r.get("reader")), _n(r.get("called")), _n(r.get("beyond_operating_limit")), _n(r.get("false_places_expected_at_most")), words(r.get("label"))] for r in wj["readers"]], [2.4, 0.7, 1.0, 1.3, 1.6]))
    g = o.get("globe") or {}
    if g.get("status") == "OK":
        bc = g.get("blocks_changed_by") or {}; el = g.get("epimutation_load") or {}; tl = g.get("tilt") or {}
        add(("p", f"<b>The Globe</b> on {words(g.get('atlas'))} (globe.atlas): {words(g.get('reference'))}; {words(g.get('orientation'))}. Blocks read {_n(g.get('blocks'))}; changed {_n(g.get('blocks_changed'))} "
                  f"(right {_n((bc.get('right') or {}).get('called'))}, left {_n((bc.get('left') or {}).get('called'))}; on X and Y {_n(g.get('blocks_changed_on_XY'))}). Epimutation load (share of pixels beyond the three-sigma tail): "
                  f"right {_n(el.get('right'))}, left {_n(el.get('left'))}, against the law's null of at most {_n(el.get('law_null_each_direction_at_most'))} each way. Large-scale tilt: monopole {_n(tl.get('monopole'))} "
                  f"(null sd {_n(tl.get('monopole_null_sd'))}), dipole {_n(tl.get('dipole_amplitude'))} (null max {_n(tl.get('dipole_null_max'))}). Overdispersion {_n((g.get('overdispersion') or {}).get('phi'))} (globe.overdispersion.phi)."))
        add(("p", f"<b>Globe picture:</b> {NIB} (the block map is the separate file {words(g.get('map_file'))})."))
    elif not _arr: add(("p", f"The Globe: {NIB}" + (f" ({words(g.get('reason'))})" if g.get("reason") else "") + "."))
    # ---- 6. quality and uncertainty ----
    add(("h2", "6. Quality and uncertainty"))
    if _arr:
        s1 = dict((o.get("stage1") or {}).get("detection") or {}, **{k_: v_ for k_, v_ in (o.get("stage1") or {}).items() if not isinstance(v_, dict)}); ix = o.get("intake") or {}; av = o.get("array_visibility") or {}
        q_ = [["Platform and slide position", f"{words(ix.get('array_type') or o.get('array_type'))}; {words(ix.get('sentrix_id') or NIB)}", "intake.array_type, .sentrix_id"],
              ["Intake verdict", words(ix.get("status") or NIB), "intake.status"],
              ["Probes detected (detection p at most 0.01)", f"{_n(s1.get('n_detected'))} of {_n(s1.get('n_probes'))} ({_n(s1.get('pct_detected'))})", "stage1.detection.n_detected, .n_probes, .pct_detected"],
              ["Probes masked after intake", _n(s1.get("n_masked")), "stage1.detection.n_masked"],
              ["CpGs this array reads (keyed to the CpG numbering)", f"{_n(av.get('n_cpgs'))} of {_n(av.get('probes_with_value'))} probes with a value", "array_visibility.n_cpgs, .probes_with_value"],
              ["Reference files checked", f"{_n(bget(o, 'reference.files_checked'))}; refused {len(bget(o, 'reference.refused') or []) if isinstance(bget(o, 'reference.refused'), list) else _n(bget(o, 'reference.refused'))}", "reference.files_checked, .refused"]]
        add(("table", ["Quantity", "This sample", "Bundle key"], q_, [2.4, 2.2, 2.1]))
    if not _arr:
        sv = o.get("sequencing_values") or {}; lc2 = o.get("lab_correction") or {}; cnt = bget(o, "iam_a.count") or {}
        ab = bget(o, "iamrcell.gauge.atp_band") or {}; abv = ab.get("values") or {}; ra = bget(o, "reference.atlas_v3") or {}
        q = [["Sites read / atlas sites", f"{_n(sv.get('sites_with_value'))} / {_n(sv.get('atlas_sites'))}", "sequencing_values.sites_with_value, .atlas_sites"],
             ["Calls per site (median; p10)", f"{_n(sv.get('calls_per_site_median'))}; {_n(sv.get('calls_per_site_p10'))}", "sequencing_values.calls_per_site_median, _p10"],
             ["Genome coverage (median chromosome share)", _n((sv.get("genome_coverage") or {}).get("median_share")), "sequencing_values.genome_coverage.median_share"],
             ["Laboratory correction (non-conversion)", (f"applied: sample {_n(lc2.get('q_sample'))} \u00b1 {_n(lc2.get('q_sample_se'), 2)}, atlas {_n(lc2.get('q_atlas'))} ({_n(lc2.get('q_atlas_libraries'))} libraries), shift {_n(lc2.get('shift'))}" if lc2.get("applied") else NIB), "lab_correction.*"],
             ["Laboratory term (calibration to the law)", f"{_n(ia.get('laboratory_term'))} (law module {LC.ATLAS_TERM_LAW}, measured by role)", "iam_a.laboratory_term"],
             ["Islands meter (false calls at never-marked islands)", _n(nmi.get("meter_beside")), "never_marked_islands.meter_beside"],
             ["Read-end damage", _n(cnt.get("end_damage")), "iam_a.count.end_damage"],
             ["Copies (mean; false-call rate)", f"{_n(bget(o, 'copies.mean_copies'))}; {_n(bget(o, 'copies.false_call_rate'))}", "copies"],
             ["Split-half reproducibility", _n(lw.get("halves")), "law_sphere.whole.halves"],
             ["Overdispersion between read halves", _n((g.get("overdispersion") or {}).get("phi")), "globe.overdispersion.phi"],
             ["ATP band: M", f"{_n((abv.get('M') or [None, None])[0])} to {_n((abv.get('M') or [None, None])[1])} (law module M = {LC.M:.4f})", "iamrcell.gauge.atp_band.values.M"],
             ["ATP band: floor", f"{_sci_t((abv.get('FLOOR') or [None, None])[0])} to {_sci_t((abv.get('FLOOR') or [None, None])[1])} (law module {LC.FLOOR:.3e})", "iamrcell.gauge.atp_band.values.FLOOR"],
             ["Reference files checked", f"{_n(bget(o, 'reference.files_checked'))}; refused {len(bget(o, 'reference.refused') or [])}", "reference.files_checked, .refused"],
             ["Atlas copy at read time", f"{words(ra.get('state') or NIB)}: {_n(ra.get('files'))} files, {_n(ra.get('missing'))} missing", "reference.atlas_v3"]]
        add(("table", ["Quantity", "This sample", "Bundle key"], q, [2.3, 2.9, 1.9]))
        if ra.get("missing"): add(("flag", f"The atlas copy the chain read was a {words(ra.get('state'))} ({_n(ra.get('missing'))} files missing; reference.atlas_v3): readings that need a missing file did not run (see section 7)."))
        add(("p", "<b>Uncertainty (GUM).</b> Each reading's standard uncertainty u is its counting uncertainty from the sample's own calls, as the bundle gives it. The normal operating range "
                  f"around 1 combines u (as ln) with the person-to-person width measured once (held side {LC.SD_PERSON_LN_HELD}, unmethylated side {LC.SD_PERSON_LND_BARE}; law module) at coverage "
                  "factor k = 2 (LC.OPERATING_HALFWIDTH). The gauge's ends carry the ATP band above (the measured in-cell range of the free energy of ATP). A reading beyond an operating limit is an "
                  "exceedance to monitor and re-check, not a medical finding."))
        fr = o.get("fragment_channel") or {}
        if fr: add(("note", f"Fragment channel: {words(fr.get('status')).lower()}: {words(fr.get('reason'))}"))
        for f in o.get("red_flags") or []: add(("note", f"{words(f.get('level'))} {words(f.get('code'))}: {words(f.get('text'))}"))
        for s in o.get("safeguards") or []:
            d = words(s.get("detail")); d = "" if re.search(CLAIM_SCAN, d, re.I) else f" ({d})"   # the claim scan's own detail names the words it scans for
            add(("note", f"Safeguard, {words(s.get('check'))}: {words(s.get('result'))}{d}"))
    # ---- 7. what was not assessed ----
    add(("h2", "7. What was not assessed, and the standing of each reading"))
    fam = bget(o, "iamrcell.families") or {}
    na = [[words(f), words(r.get("reading")), words(r.get("status"))] for f, lst in fam.items() for r in lst if r.get("status")]
    if na: add(("p", "Each reading of the instrument with its standing (commissioned, development, or study level and still to build), from the readings index; a reading printed above was read on this sample whatever its standing.")); add(("table", ["Family", "Reading", "Standing"], na, [1.8, 3.9, 1.4])); add(("note", f"From iamrcell.families (readings {words(bget(o, 'iamrcell.readings_version'))}): every reading with a status; {_n(bget(o, 'iamrcell.not_gathered'))} not gathered for this sample."))
    else: add(("p", f"The readings index (iamrcell): {NIB}."))
    st = []
    for k, x in o.items():
        if isinstance(x, dict) and str(x.get("status", "")).upper() in ("NOT_RUN", "NOT_READ", "ERROR", "REFUSED", "SKIPPED"):
            st.append([k, words(x.get("status")).lower(), words(x.get("reason") or x.get("refusal") or "")[:400]])
    if st: add(("table", ["Stage (bundle key)", "Status", "Reason"], st, [1.8, 0.8, 4.5]))
    add(("p", f"Printed above as '{NIB}': birth marks covered, within-person readings, shared offset, the bounded posterior interval of the shares" + ("" if _arr else ", the Globe picture") + ("" if (ce or _arr) else ", per-cell scores") + "."))
    add(("note", "Research use only; not a diagnostic test. The operating range is an observation from limited reference data, like a laboratory's reference interval."))
    o["_law_scores"] = SC
    return K

def law_text(K):
    """All printed words of the blocks (for the word scans)."""
    out = []
    for b in K:
        if b[0] in ("h2", "p", "note", "flag"): out.append(b[1])
        elif b[0] == "table": out += [str(x) for x in b[1]] + [str(c) for r in b[2] for c in r]
    return re.sub(r"<[^>]+>", " ", "\n".join(out))

GAUGE_WORDS = None
def word_scan(text):
    """Refuse retired names, 'healthy', the claim words (report_v3.CLAIM_SCAN) and the gauge misreadings (cell_gauge_marks_v1.json 'forbidden')."""
    hits = [m.group(0) for m in RETIRED.finditer(text)] + [m.group(0) for m in re.finditer(CLAIM_SCAN, text, re.I)]
    for nm, rule in (_marks().get("forbidden") or {}).items():
        if nm.startswith("_"): continue
        for m in re.finditer(rule["pattern"], text):
            ctx = text[max(0, m.start() - rule["window"]): m.end() + rule["window"]]
            if re.search(rule["near"], ctx) and not re.search(r"(?i)\b(not|never|no longer|retired|wrong)\s+\S*\s*$", text[max(0, m.start() - 40): m.start()]):
                if not (rule.get("unless_before") and re.search(rule["unless_before"], text[max(0, m.start() - rule["window"]): m.start()])): hits.append(f"{nm}: {m.group(0)}")
    return hits

def _html_blocks(K):
    h = []
    for b in K:
        if b[0] == "h2": h.append(f"<h2>{E(b[1])}</h2>")
        elif b[0] in ("p", "note", "flag"):
            t = b[1] if re.fullmatch(r"(?s)(?:[^<]|<(?:/?b|/?i|br/?)>)*", b[1]) else E(b[1])
            h.append(f"<p class='{'note' if b[0] == 'note' else 'flag' if b[0] == 'flag' else 'p'}'>{t}</p>")
        elif b[0] == "table":
            h.append("<table><tr>" + "".join(f"<th>{E(str(x))}</th>" for x in b[1]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(str(c)).replace(chr(10), '<br>')}</td>" for c in r) + "</tr>" for r in b[2]) + "</table>")
        elif b[0] == "img":
            u = _uri(b[1]); h.append(f"<img src='{u}' style='max-width:100%'>" if u else "")
    return "\n".join(h)

def plain_rows(o, sid=None):
    """The one-page plain summary: the sample, its sex, the detected cells and where each sits on the law's gauge."""
    K = []; ce = bget(o, "each_cell.cells") or {}; sx = o.get("sex_reading") or {}
    if not sx.get("read_sex") and (o.get("sample_sex") or {}).get("read"): sx = dict(read_sex=o["sample_sex"]["read"], declared_sex=o["sample_sex"].get("given_in_record"))
    K.append(("p", f"Sample {words(sid if sid is not None else o.get('sample_id'))}, {words(o.get('specimen') or '')}; read by chain commit {words(bget(o, 'versions.chain_commit') or NIB)}. Sex read from the DNA: "
                   f"{ {'M': 'male', 'F': 'female'}.get(sx.get('read_sex'), 'not read') }" + (f" (record: {words(sx.get('declared_sex'))})" if sx.get("declared_sex") else " (not declared in the record)") + "."))
    K.append(("p", "Each reading is placed on IAM's Law: 1 is the law's reference point; to the left is more fidelity, toward the floor (the lowest error a held mark can have); "
                   "to the right is less fidelity, toward the ceiling (every identity site at equal odds). The green band is the normal operating range."))
    rows = []
    for c in sorted(ce, key=lambda c: -(ce[c].get("share") or 0)):
        x = ce[c]; h = x.get("held") or {}; b = x.get("bare") or {}
        bh, _ = band_of(h.get("A_cell"), h.get("A_se"), LC.SD_PERSON_LN_HELD); bb, _ = band_of(b.get("B_cell"), b.get("B_se"), LC.SD_PERSON_LND_BARE)
        def one(v, band, side):
            if v is None: return "not assessable (too few molecules)" if side.get("status") else NIB
            return f"{_n(v, 3)}: {state_of(v, band)}"
        rows.append([cname(c), f"{100 * (x.get('share') or 0):.1f} %", one(h.get("A_cell"), bh, h), one(b.get("B_cell"), bb, b)])
    if rows: K.append(("table", ["Cell found", "Share", "Maintenance (keeping marks)", "De novo (new marks)"], rows, [1.7, 0.7, 2.35, 2.35]))
    elif _is_array(o) and _array_cell_rows(o):
        K.append(("p", "On an array each cell is read against IAM-Atlas v2.1 (measured on purified cells) in this sample's own cell shares: the order of its marks at its identity sites, "
                       "and whether its changes cluster along the genome."))
        K.append(("table", ["Cell found", "Share", "Methylation entropy at identity sites", "Clustering of departures"], [r[:4] for r in _array_cell_rows(o)], [1.7, 0.7, 2.35, 2.35]))
    else: K.append(("p", f"Per-cell readings: {NIB}."))
    return K

def build(o, out, sid):
    """The one-button report: <out> (HTML) and <out>_researcher.pdf, <out>_plain.pdf, from the same blocks. Refuses retired words."""
    o.pop("_globe_html", None); o.pop("_globe_prose", None)
    o["_fig_base"] = os.path.splitext(os.path.abspath(out))[0]
    when = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    K = law_rows(o, sid); KP = plain_rows(o, sid); o.pop("_fig_base", None); o.pop("_law_scores", None)
    head = (f"IAMCell sample report \u00b7 sample {words(sid)} \u00b7 run {words(o.get('run_id'))} \u00b7 chain commit {words(bget(o, 'versions.chain_commit') or NIB)} \u00b7 built {when}")
    text = head + "\n" + law_text(K) + "\n" + law_text(KP)
    hits = word_scan(text)
    if hits: raise ValueError("report_v4: the report would print words it may not print: " + "; ".join(sorted(set(hits)))[:400])
    H = (f"<html><head><meta charset='utf-8'><title>IAMCell sample report - {E(words(sid))}</title>{CSS}</head><body>"
         f"<p class='meta'>{E(head)}</p><h1>IAMCell sample report: {E(words(sid))}</h1>"
         "<p class='note'><b>Research use only. Not a diagnostic test.</b> Every reading is placed on IAM's Law: the floor at the left, 1 (the law's reference point) in the middle, "
         "the ceiling (every identity site at equal odds) at the right.</p>" + _html_blocks(K) + "<h2>Plain summary</h2>" + _html_blocks(KP) + "</body></html>")
    hh = re.sub(r"<[^>]+>", " ", re.sub(r"src='data:[^']+'", "", H)); hits = word_scan(hh)
    if hits: raise ValueError("report_v4: the HTML would print words it may not print: " + "; ".join(sorted(set(hits)))[:400])
    open(out, "w", encoding="utf-8").write(H)
    try:
        import report_pdf_v4 as RP
        pdfs = RP.build_law_pdfs(K, KP, out, sid, head)
    except Exception as e: pdfs = {"error": f"{type(e).__name__}: {e}"[:300]}
    try:   # the printed PDFs are scanned too (their fixed text is written by report_pdf_v4)
        import pypdfium2 as _pdm
        for k_, p_ in pdfs.items():
            if k_ in ("researcher", "plain"):
                d_ = _pdm.PdfDocument(p_); h_ = word_scan(" ".join(d_[i].get_textpage().get_text_range() for i in range(len(d_))))
                if h_: raise ValueError(f"report_v4: the {k_} PDF prints words it may not print: " + "; ".join(sorted(set(h_)))[:300])
    except ImportError: pass
    return {"out": out, "bytes": len(H), "pdfs": pdfs, "blocks": len(K)}
