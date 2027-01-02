"""report_hb.py: the per-sample report, the Instrument Handbook's results in sample mode (REPORT-SAMPLE-MODE).

One entry for every result in report_catalog.json (the same list as the Handbook's 'Everything IAMCell reports'; the file ships with the chain):
its name, what it is, the instruments that compute it with their equations, and a 'This sample' block read from the run's bundle: the
value with its uncertainty, the operating range, and for readings on IAM's Law the gauge (the lower fixed point, the reference point 1 with its
operating range, the upper fixed point). Composition is drawn as bars with 95 % intervals; places as tables named with their genes. A result
that the sample's route does not produce, or that this run could not read, is listed with its reason. Nothing is computed here: every number
is the chain's own, read from the bundle.

    render(bundle, out_html, catalog=None, handbook_url=HANDBOOK_URL) -> dict(entries, shown, not_assessed, other_route)
"""
import os, json, math, html, re

HERE = os.path.dirname(os.path.abspath(__file__))
HANDBOOK_URL = "https://github.com/hmahaffeyges/IAMCell/blob/main/5_Explanatory_Supplement/"   # the folder; each link names the part file that holds its anchor
HB_FRONT = "IAMCell_Instrument_Handbook.md"
DECODER_FRONT = "IAMCell_Chain_Decoder.md"


def _hbref(base, part, anchor, front=HB_FRONT):
    """A link into the public Handbook (or Decoder): the part file that holds the anchor, from the catalog; the front file otherwise."""
    base = base if base.endswith("/") else base.rsplit("/", 1)[0] + "/"
    return f"{base}{part or front}#{anchor}"


def _limits_html(r, base):
    out = []
    for lm in r.get("limits") or []:
        rid = (lm.get("row") or "").lower()
        out.append(f"<p class='limit' style='border-left:3px solid #b58900;padding-left:6px'><b>Known limit.</b> {E(lm['text'])} "
                   f"<a href='{_hbref(base, lm.get('hb'), 'row-' + rid)}'>Handbook row</a> · "
                   f"<a href='{_hbref(base, lm.get('dc'), 'walk-' + rid, DECODER_FRONT)}'>how the check enforces it</a></p>")
    return "".join(out)
KIND_TITLE = {"identification": "Identification: which cells are present", "reading on IAM's Law": "Readings on IAM's Law",
              "location": "Location: where on the genome", "fragments": "Fragments",
              "the run's own meters and calibration": "The run's own meters, intake and calibration", "run record": "The run record"}
PAIRS = [("A_cell", "A_se"), ("B_cell", "B_se"), ("hold_vs_law", "hold_vs_law_se"), ("maintenance_error_rate", "maintenance_error_rate_se"),
         ("ratio", "ratio_se"), ("reading", "se"), ("value", "se"), ("A", "A_se"), ("A_rel", "A_rel_se"), ("share", "share_se"), ("z", None)]
E = html.escape


def _gauge_words(t):
    """The public gauge words on everything the report prints, bundle text included: left of 1 more fidelity, right of 1 less fidelity, the ceiling equal odds."""
    import re as _re
    for a, b in ((r"(?i)\ba c[o]in[- ]flip\b", "equal odds"), (r"(?i)\bc[o]in[- ]flip\b", "equal odds"), (r"\bmore writing\b", "less fidelity"), (r"\bless writing\b", "more fidelity"), (r"\bfallopien\b", "fallopian"), (r"\bFallopien\b", "Fallopian")): t = _re.sub(a, b, t)   # the atlas spells one cell type "fallopien"; pages print the English spelling
    return t
def _anch(u): return "res-" + u.lower().replace(".", "-").replace("_", "-")


def _merge(B):
    B = dict(B); d = B.pop("development", None)
    if isinstance(d, dict):
        for k, v in d.items(): B.setdefault(k, v)
    return B


_ALIAS = (("cell_shares.", "cell_shares_v3."), ("intake", "sequencing_intake"))   # E1: the identification tools sit under the v3 call; a sequencing run's intake under sequencing_intake


def resolve(B, unit):
    """A catalog unit's node, or None; a unit absent under its own name is read under its alias (_ALIAS) when the bundle carries that."""
    x = _resolve(B, unit)
    if x is not None: return x
    for a, b in _ALIAS:
        if unit == a.rstrip(".") or unit.startswith(a if a.endswith(".") else a + "."):
            y = _resolve(B, b + unit[len(a):] if a.endswith(".") else b + unit[len(a):])
            if y is not None: return y
    return None


def _resolve(B, unit):
    """The bundle's node for a catalog unit (a.b.c), or None. Under a per-cell table (each_cell.cells.<cell>.held) the unit names the field
    without the cell: the result is then {cell: value} over every cell. law_sphere.layers.<layer> is read from the run's layers file
    (B['_layers'], loaded beside the bundle): a per-unit map, summarized by its units read, median and 5-95 % range."""
    if unit.startswith("law_sphere.layers."):
        L = B.get("_layers")
        k = unit.split(".")[-1]
        if L is None or k not in L: return None
        import numpy as _n
        v = _n.asarray(L[k], float); f = v[_n.isfinite(v)]
        if not f.size: return dict(status="NOT_ASSESSABLE", reason="no unit of the layers file carries this layer on this run")
        return dict(units_read=int(f.size), units=int(v.size), median=float(_n.median(f)), p05=float(_n.percentile(f, 5)), p95=float(_n.percentile(f, 95)),
                    note="a per-unit map: drawn on the Information Sphere above, and summarized here")
    x = B; parts = unit.split(".")
    for i, p in enumerate(parts):
        if isinstance(x, dict) and p in x: x = x[p]; continue
        if isinstance(x, dict) and x and all(isinstance(v, dict) for v in x.values()) and any(p in v for v in x.values()):
            rest = ".".join(parts[i:])
            out = {c: _resolve(v, rest) for c, v in x.items()}
            out = {c: v for c, v in out.items() if v is not None}
            return out or None
        return None
    return x


def route_of(B):
    """sequencing when the run read molecules (the Law Sphere, each cell on the law, the maintenance counter); otherwise an array."""
    if any(isinstance(B.get(k), dict) and B[k] for k in ("law_sphere", "each_cell", "maintenance", "iam_a")): return "sequencing"
    return "array"


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError): return None


def _lab(k):
    """A bundle key as a heading: underscores read as spaces."""
    return E(str(k).replace("_", " "))


def _fmt(v):
    if v is None: return "not recorded"
    if isinstance(v, float) and not math.isfinite(v): return "not measured"
    if isinstance(v, str) and v.strip().lower() in ("nan", "none", "null", ""): return "not measured" if v.strip().lower() == "nan" else "not recorded"
    f = _num(v)
    if f is None: return E(str(v))[:160]
    if f == 0: return "0"
    a = abs(f)
    return f"{f:.3e}" if a < 1e-3 or a >= 1e6 else (f"{f:,.0f}" if a >= 1000 and f == int(f) else f"{f:.4g}")


def headline(x):
    """(value, se, interval) when the node carries one reading."""
    if not isinstance(x, dict): return (_num(x), None, None) if _num(x) is not None else (None, None, None)
    for k, s in PAIRS:
        if k in x and _num(x[k]) is not None:
            se = _num(x.get(s)) if s else None
            iv = x.get("interval_95") if isinstance(x.get("interval_95"), (list, tuple)) else None
            return _num(x[k]), se, iv
    return None, None, None


def _law():
    try:
        import stage_law_constants as L; return L
    except Exception: return None


def gauge_svg(v, se, x):
    """The gauge for a reading on IAM's Law: a full-range strip (log scale, lower fixed point to upper fixed point) and a zoom around the
    reference point 1 with the operating range (k = 2: the sample's own metering error with the person-to-person width)."""
    L = _law()
    if v is None or v <= 0 or L is None: return ""
    eps = _num((x or {}).get("eps_law")) or _num((x or {}).get("loss_law")) or _num((x or {}).get("q_law"))
    lo = float(L.GAUGE_LOW_HELD(1.0, eps)) if eps else None; hi = float(L.GAUGE_HIGH_HELD(1.0, eps)) if eps else None   # the law module's own marks
    hw = float(L.OPERATING_HALFWIDTH((se / v) if se else 0.0, L.SD_PERSON_LN_HELD))
    band = (math.exp(-hw), math.exp(hw))
    W, H = 560, 86
    a0 = math.log10(min(x_ for x_ in (lo, v / 3, 0.1) if x_)); a1 = math.log10(max(x_ for x_ in (hi, v * 3, 10) if x_))
    X = lambda t: 20 + (math.log10(max(t, 1e-30)) - a0) / (a1 - a0) * (W - 40)
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="gauge"><rect x="20" y="18" width="{W - 40}" height="14" fill="#eef1f5"/>']
    s.append(f'<rect x="{X(band[0]):.1f}" y="18" width="{max(1, X(band[1]) - X(band[0])):.1f}" height="14" fill="#9fd3a8"/>')
    for t, lab in ((lo, "lower fixed point"), (1.0, "1"), (hi, "upper fixed point")):
        if t: s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="12" y2="38" stroke="#333"/><text x="{X(t):.1f}" y="52" font-size="10" text-anchor="middle">{lab} {_fmt(t) if lab != "1" else ""}</text>')
    s.append(f'<circle cx="{X(v):.1f}" cy="25" r="5" fill="#c0392b"/>')
    if se: s.append(f'<line x1="{X(max(v - 2 * se, 1e-30)):.1f}" x2="{X(v + 2 * se):.1f}" y1="25" y2="25" stroke="#c0392b" stroke-width="2"/>')
    s.append(f'<text x="20" y="72" font-size="11">left: more fidelity, toward the lower fixed point · right: less fidelity, toward the full surface · green: operating range (k = 2)</text></svg>')
    z0, z1 = min(band[0], v - 2 * (se or 0), 0.5) * 0.95, max(band[1], v + 2 * (se or 0), 1.5) * 1.05
    Z = lambda t: 20 + (t - z0) / (z1 - z0) * (W - 40)
    z = [f'<svg width="{W}" height="44" viewBox="0 0 {W} 44" role="img" aria-label="zoom"><line x1="20" x2="{W - 20}" y1="18" y2="18" stroke="#999"/>',
         f'<rect x="{Z(band[0]):.1f}" y="11" width="{Z(band[1]) - Z(band[0]):.1f}" height="14" fill="#9fd3a8"/>',
         f'<line x1="{Z(1):.1f}" x2="{Z(1):.1f}" y1="6" y2="30" stroke="#333"/><text x="{Z(1):.1f}" y="40" font-size="10" text-anchor="middle">1</text>']
    if se: z.append(f'<line x1="{Z(v - 2 * se):.1f}" x2="{Z(v + 2 * se):.1f}" y1="18" y2="18" stroke="#c0392b" stroke-width="3"/>')
    z.append(f'<circle cx="{Z(v):.1f}" cy="18" r="5" fill="#c0392b"/><text x="{Z(v):.1f}" y="40" font-size="10" text-anchor="middle">{_fmt(v)}</text></svg>')
    flag = "inside the operating range" if band[0] <= v <= band[1] else ("outside the operating range, right of 1 (less fidelity)" if v > band[1] else "outside the operating range, left of 1 (more fidelity)")
    return "".join(s) + "".join(z) + f'<p class="flag">Operating range {band[0]:.3f} to {band[1]:.3f}; this reading is {flag}. An exceedance is re-checked and monitored, never a diagnosis.</p>'


def shares_svg(rows):
    """Bars with 95 % intervals for a list of {cell, share, interval_95}."""
    rows = [dict(r, interval_95=(r.get("interval_95") if isinstance(r.get("interval_95"), (list, tuple)) and len(r.get("interval_95")) == 2 else [r.get("share"), r.get("share")]))
            for r in rows if isinstance(r, dict) and _num(r.get("share")) is not None]
    rows = sorted(rows, key=lambda r: -float(r["share"]))[:30]
    if not rows: return ""
    W, h = 560, 18; H = h * len(rows) + 24; mx = max(max(float(r["share"]), float((r.get("interval_95") or [0, 0])[1] or 0)) for r in rows) or 1
    X = lambda t: 200 + t / mx * (W - 260)   # room right of the longest bar or line for its value label
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="shares">']
    for i, r in enumerate(rows):
        y = 10 + i * h; sh = float(r["share"]); iv = r.get("interval_95") or [sh, sh]
        col = "#2e86c1" if r.get("confirmed", True) is not False else "#bbbbbb"
        s.append(f'<text x="195" y="{y + 12}" font-size="11" text-anchor="end">{E(str(r.get("cell"))[:30])}</text><rect x="200" y="{y + 2}" width="{max(1, X(sh) - 200):.1f}" height="{h - 6}" fill="{col}"/>')
        s.append(f'<line x1="{X(float(iv[0] or 0)):.1f}" x2="{X(float(iv[1] or 0)):.1f}" y1="{y + 9}" y2="{y + 9}" stroke="#111"/><text x="{X(max(sh, float(iv[1] or 0))) + 4:.1f}" y="{y + 12}" font-size="10">{sh:.3f}</text>')
    return "".join(s) + "</svg><p class='flag'>Grey: called but not confirmed (its score is withheld). Bars: share; lines: 95 % interval.</p>"


_SHARE_KEYS = ("share", "share_all", "resampled_median", "deconvolver", "called")
def _zero_cell(v):
    """OW-REPORT-ZEROS: a cell with nothing read: every share-like number 0 (or absent) and no 95 % interval above 0."""
    if not isinstance(v, dict): return False
    s = [v.get(k) for k in _SHARE_KEYS if k in v]
    iv = v.get("interval_95") or []
    iv = iv if isinstance(iv, (list, tuple)) else [iv]
    return bool(s) and all(q in (0, None) for q in s) and not any(isinstance(q, (int, float)) and q for q in iv)
def _zero_line(names):
    return f"<p class='flag'>{len(names)} cells read 0 (share and interval): {E(', '.join(str(n) for n in names))}.</p>"


def table(x, maxrows=40):
    """A compact table for a node: list of dicts, dict of dicts, or flat dict."""
    if isinstance(x, (dict, list)) and not x: return "<p>not printed: nothing of this kind was recorded for this sample (an empty result).</p>"
    if isinstance(x, list) and x and all(isinstance(r, dict) for r in x[:5]):
        cols = [k for k in x[0].keys() if not isinstance(x[0][k], (dict, list))][:9]
        zeros = ""
        if "cell" in cols:   # OW-REPORT-ZEROS
            z = [r for r in x if _zero_cell(r)]
            if z and len(z) < len(x): x = [r for r in x if not _zero_cell(r)]; zeros = _zero_line([r.get("cell") for r in z])
        body = "".join("<tr>" + "".join(f"<td>{_fmt(r.get(k))}</td>" for k in cols) + "</tr>" for r in x[:maxrows])
        more = f"<p class='flag'>{len(x) - maxrows} more rows in the bundle.</p>" if len(x) > maxrows else ""
        return f"<table><tr>{''.join(f'<th>{_lab(k)}</th>' for k in cols)}</tr>{body}</table>{more}{zeros}"
    if isinstance(x, dict) and len(x) > 10 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x.values()):   # cell -> share
        z = [k for k, v in x.items() if v == 0]
        if z and len(z) < len(x): return table({k: v for k, v in x.items() if v != 0}, maxrows) + _zero_line(z)
    zeros = ""
    if isinstance(x, dict) and len(x) > 10 and all(isinstance(v, dict) for v in x.values()):   # cell -> its record
        z = [k for k, v in x.items() if _zero_cell(v)]
        if z and len(z) < len(x): x = {k: v for k, v in x.items() if not _zero_cell(v)}; zeros = _zero_line(z)
    if isinstance(x, dict) and x and all(isinstance(v, dict) for v in list(x.values())[:5]):   # one entry too (a single called cell gets its row)
        keys = list(x.keys())[:maxrows]; cols = []
        for k in keys:
            for c, v in x[k].items():
                if not isinstance(v, (dict, list)) and c not in cols: cols.append(c)
        cols = cols[:9]
        body = "".join(f"<tr><td>{E(str(k))}</td>" + "".join(f"<td>{_fmt(x[k].get(c)) if c in x[k] else ''}</td>" for c in cols) + "</tr>" for k in keys)
        return f"<table><tr><th></th>{''.join(f'<th>{_lab(c)}</th>' for c in cols)}</tr>{body}</table>{zeros}"
    if isinstance(x, dict):
        items = [(k, v) for k, v in x.items() if not isinstance(v, (dict, list))][:24]
        subs = [k for k, v in x.items() if isinstance(v, (dict, list))]
        t = "<table>" + "".join(f"<tr><th>{_lab(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in items) + "</table>" if items else ""
        return t + (f"<p class='flag'>Also in the bundle: {E(', '.join(subs[:12]))}.</p>" if subs else "")
    if isinstance(x, list): return f"<p>{E(', '.join(_fmt(v) for v in x[:40]))}</p>"
    return f"<p><b>{_fmt(x)}</b></p>"


# ---- readings on the law's scale (1 = the law's point): value, its SE, the person width, and the gauge marks, all from the law module ----
import re as _re
HELD_PAT = _re.compile(r"(hold_vs_law|maintenance_error_rate|A_cell|A_rel|\.A$|held\.A)")
BARE_PAT = _re.compile(r"(B_cell|bare_side\.score|denovo|\.B$|bare\.B)")
ONE_PAT = _re.compile(r"(hold_vs_law$|hold_vs_law_raw$|hold_vs_law_all_molecules$|maintenance_error_rate$|A_cell$|B_cell$|\.A$|\.B$|A_rel$|score$|\bratio$)")   # anchored, so an uncertainty (hold_vs_law_se) is never drawn on the gauge


def law_scale(unit, parent):
    """(side, W) for a reading whose reference point is 1, else None. side 'held' or 'bare' sets the person-to-person width and the gauge
    marks; other ratios on the law (entropy) carry only their counting uncertainty."""
    L = _law()
    if L is None or not ONE_PAT.search(unit): return None
    if BARE_PAT.search(unit): return "bare", float(L.SD_PERSON_LND_BARE)
    if HELD_PAT.search(unit): return "held", float(L.SD_PERSON_LN_HELD)
    return "ratio", 0.0


def bands(v, se, W):
    """The two GUM bands (k = 2), as (low, high) on the reading's own scale around 1:
    against the law, 2 sqrt(u^2 + W^2); against the same person's earlier sample (K = 1), the person's sixth cancels:
    2 sqrt(u^2 + (5/6) W^2 (1 + 1/K)). u = SE / value (relative, so the band is read in ln around 1)."""
    L = _law(); u = (se / v) if (se and v) else 0.0
    h1 = float(L.OPERATING_HALFWIDTH(u, W)); h2 = float(L.WITHIN_PERSON_HALFWIDTH(u, W, 1))
    return (math.exp(-h1), math.exp(h1)), (math.exp(-h2), math.exp(h2)), u


def marks(side):
    L = _law()
    if side == "held": return float(L.GAUGE_LOW_HELD(L.ATLAS_TERM_LAW, L.EPS_LAW)), float(L.GAUGE_HIGH_HELD(L.ATLAS_TERM_LAW, L.EPS_LAW))
    return None, None


def gauge_block(v, se, unit):
    sc = law_scale(unit, None)
    if sc is None or v is None or v <= 0: return ""
    side, W = sc; (a1, b1), (a2, b2), u = bands(v, se, W); lo, hi = marks(side)
    W_, H = 620, 96
    a0 = math.log10(lo) if lo else math.log10(min(0.2, v / 2)); a1x = math.log10(hi) if hi else math.log10(max(5.0, v * 2))
    X = lambda t: 20 + (math.log10(max(t, 1e-30)) - a0) / (a1x - a0) * (W_ - 40)
    g = [f'<svg width="{W_}" height="{H}" viewBox="0 0 {W_} {H}" role="img" aria-label="gauge">',
         f'<defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#2c6fbb"/><stop offset="0.5" stop-color="#f5f1e6"/><stop offset="1" stop-color="#c0392b"/></linearGradient></defs>',
         f'<rect x="20" y="20" width="{W_ - 40}" height="12" fill="url(#gg)" opacity="0.55"/>',
         f'<rect x="{X(a1):.1f}" y="16" width="{max(2, X(b1) - X(a1)):.1f}" height="20" fill="#2e8b57" opacity="0.55"/>']
    for t, lab in ((lo, "floor"), (1.0, "1"), (hi, "full surface")):
        if t: g.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="10" y2="42" stroke="#222"/><text x="{X(t):.1f}" y="56" font-size="10" text-anchor="middle">{lab}{(" " + _fmt(t)) if lab != "1" else ""}</text>')
    if se: g.append(f'<line x1="{X(max(v - 2 * se, 1e-30)):.1f}" x2="{X(v + 2 * se):.1f}" y1="26" y2="26" stroke="#111" stroke-width="2"/>')
    g.append(f'<circle cx="{X(v):.1f}" cy="26" r="6" fill="#c0392b" stroke="#fff"/>')
    g.append('<text x="20" y="80" font-size="11">left: more fidelity (toward the floor) · right: less fidelity (toward the full surface) · green: operating range against the law (k = 2)</text></svg>')
    z0, z1 = min(a1, a2, v - 2 * (se or 0)) * 0.97, max(b1, b2, v + 2 * (se or 0)) * 1.03
    Z = lambda t: 20 + (t - z0) / (z1 - z0) * (W_ - 40)
    zz = [f'<svg width="{W_}" height="52" viewBox="0 0 {W_} 52" role="img" aria-label="zoom"><line x1="20" x2="{W_ - 20}" y1="20" y2="20" stroke="#999"/>',
          f'<rect x="{Z(a2):.1f}" y="15" width="{Z(b2) - Z(a2):.1f}" height="10" fill="none" stroke="#8e44ad" stroke-dasharray="3,2"/>',
          f'<rect x="{Z(a1):.1f}" y="12" width="{Z(b1) - Z(a1):.1f}" height="16" fill="#2e8b57" opacity="0.45"/>',
          f'<line x1="{Z(1):.1f}" x2="{Z(1):.1f}" y1="6" y2="34" stroke="#222"/><text x="{Z(1):.1f}" y="46" font-size="10" text-anchor="middle">1</text>']
    if se: zz.append(f'<line x1="{Z(v - 2 * se):.1f}" x2="{Z(v + 2 * se):.1f}" y1="20" y2="20" stroke="#111" stroke-width="3"/>')
    zz.append(f'<circle cx="{Z(v):.1f}" cy="20" r="6" fill="#c0392b" stroke="#fff"/><text x="{Z(v):.1f}" y="46" font-size="10" text-anchor="middle">{_fmt(v)}</text></svg>')
    inside = a1 <= v <= b1
    where = "inside the operating range" if inside else ("an exceedance, right of 1 (less fidelity)" if v > b1 else "an exceedance, left of 1 (more fidelity)")
    wtxt = (f"person-to-person width W = {W:.3f} in ln ({side} side)" if W else "counting uncertainty only (no person width is set for this reading)")
    txt = (f"<p class='flag'><b>Operating range against the law (GUM, k = 2):</b> {a1:.3f} to {b1:.3f} = 1 × exp(± 2 √(u² + W²)), u = {u:.4f} (this sample's own relative SE), {wtxt}. "
           f"This reading, {_fmt(v)}, is <b>{where}</b>; an exceedance is re-checked and monitored, never a diagnosis.<br>"
           f"<b>Against the same person's earlier sample</b> (dashed): {a2:.3f} to {b2:.3f} = 1 × exp(± 2 √(u² + (5/6) W² (1 + 1/K))), K = 1: the person's own sixth of the "
           f"person-to-person variance (1/6, derived from the dyad's three states) is shared by both samples and cancels.</p>")
    return "".join(g) + "".join(zz) + txt


def sibling_se(B, unit):
    """The SE stored beside a bare value: <key>_se, or the parent's se / *_se."""
    parts = unit.split("."); par = resolve(B, ".".join(parts[:-1])) if len(parts) > 1 else None
    if isinstance(par, dict):
        k = parts[-1]
        for c in [k + "_se"] + ([k.replace("_cell", "_se")] if "_cell" in k else []) + (["se"] if k in ("reading", "value", "share", "A", "B") else []):
            if c != k and _num(par.get(c)) is not None: return _num(par[c])   # never the value itself; a parent's 'se' only for its main value
    return None


def _empty_reason(B, unit):
    """Why a result has no value on this run : absent from the record, or written without a value; the nearest enclosing section's
    status and reason are given when it carries them."""
    x = B; parts = unit.split("."); par = None
    for p in parts:
        if isinstance(x, dict) and p in x: par, x = x, x[p]
        else: return "not written by this run"
    why = ""
    if isinstance(par, dict):
        st, rs = str(par.get("status") or ""), str(par.get("reason") or par.get("note") or par.get("corrected") or "")
        if st and st.upper() not in ("OK", "DONE", "PASS") or rs: why = f": {st}{' ' if st and rs else ''}{rs}"[:200]
    return "written without a value on this run" + why


def _headline_is(B, u, p):
    """True when the result u prints the depth-limited reading p as its own headline value (a parent result is withheld for a too-shallow
    part of it only when that part is the value the parent prints; its other parts stay readable)."""
    try:
        x = resolve(B, u); y = resolve(B, p)
        if x is None or y is None or isinstance(y, (dict, list)): return False
        v = headline(x)[0]
        return v is not None and float(v) == float(y)
    except Exception:
        return False


def _withheld(B, r, u):
    """Why a result is not printed on this sample, or None (freeze plan E1 and D5). Decided by the sample's own evidence, never its label:
    a mixture is what the mixture check calls one (a second lineage group above its floor); on a mixture a pooled reading is not printed
    (only each found cell's own scores), and a per-cell score on the law inside a mixture is an open problem; a reading whose measured depth
    floor lies above this sample's own depth is not readable at this depth."""
    mc = B.get("mixture_check") if isinstance(B.get("mixture_check"), dict) else {}
    mixed = bool(mc.get("mixed"))
    m = r.get("mixture") or ""
    if mixed and m == "single-cell only":
        return "not printed: this sample is a mixture of cell types, so a reading that pools every cell's molecules is not printed; each found cell's own scores are"
    if mixed and m == "open problem in mixtures":
        return "not printed: scoring each cell on the law inside a mixture is an open problem, outside the frozen chain"
    dr = B.get("depth_readability") if isinstance(B.get("depth_readability"), dict) else {}
    for q in dr.get("readings") or []:
        p = str(q.get("path") or "").replace("/", ".")
        if q.get("readable") is False and p and (u == p or u.startswith(p + ".") or (p.startswith(u + ".") and _headline_is(B, u, p))):
            return f"not readable at this depth (floor {q.get('floor')} calls per CpG; this sample {dr.get('depth')})"
    return None


_CAT = None
def withheld_unit(B, u):
    """_withheld for a bundle key alone: the catalog result that is the key or its nearest enclosing result decides (the front pages)."""
    global _CAT
    if _CAT is None:
        _CAT = {r["unit"]: r for r in json.load(open(os.path.join(HERE, "report_catalog.json")))["results"]}
    parts = str(u).split(".")
    for n in range(len(parts), 0, -1):
        r = _CAT.get(".".join(parts[:n]))
        if r: return _withheld(B, r, u)
    return _withheld(B, {}, u)


def other_route(B, units):
    """OW-REPORT-GLANCE: True when every catalog result among these units belongs to the other route (an array reading on a sequencing run)."""
    withheld_unit(B, "")   # loads the catalog
    rt = route_of(B); rs = [_CAT[u].get("routes") or "" for u in units if u in _CAT]
    return bool(rs) and all(rt not in r for r in rs)


def _status(x):
    if isinstance(x, dict):
        st = str(x.get("status") or "")
        if st and st.upper() not in ("OK", "DONE", "PASS", "MANIFEST_COMPLETE", "MET", "CONSISTENT"): return st, str(x.get("reason") or x.get("refusal") or "")   # intake's success word
    return None, None


_CODE = re.compile(r"\s*\((?:F\d{3,4}(?:[,;]\s*|\s+and\s+)?)+\)|,\s*F\d{3,4}\b|\bF\d{3,4}\b[,;]?\s?")
def _no_codes(page):
    """Finding codes are private record numbers: stripped from every visible text run of the page (tags and styles untouched)."""
    return re.sub(r">([^<]+)<", lambda m: ">" + _CODE.sub("", m.group(1)).replace(" )", ")") + "<", page)


_PLACES = {}
def _write_places(B, out_html):
    """Every place the Locator named (where_compare.places), as a table file beside the report: position, kind, nearest genes and the readings
    that flagged it. The report prints the first rows; the file holds them all."""
    pl = ((B.get("where_compare") or {}).get("places")) if isinstance(B.get("where_compare"), dict) else None
    if not isinstance(pl, list) or not pl: return {}
    import csv
    fn = os.path.splitext(os.path.basename(out_html))[0] + "_places.csv"
    cols = ["chr", "start", "end", "kind", "nearest_gene_refseq", "relation_refseq", "nearest_gene_known", "cpg_context", "readings"]
    with open(os.path.join(os.path.dirname(os.path.abspath(out_html)), fn), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow([c.replace("_", " ") for c in cols] + ["flagged by"])
        for p in pl:
            if not isinstance(p, dict): continue
            fb = p.get("flagged_by") or {}
            w.writerow([p.get(c, "") for c in cols] + ["; ".join(f"{k} (z {v.get('z')})" if isinstance(v, dict) and v.get("z") is not None else str(k) for k, v in fb.items())])
    return {"n": len(pl), "file": fn}


def render(bundle, out_html, catalog=None, handbook_url=HANDBOOK_URL):
    B = _merge(json.load(open(bundle)) if isinstance(bundle, str) else bundle)
    if isinstance(bundle, str):
        _lf = os.path.splitext(bundle)[0].replace("_bundle", "") + ".sphere.npz"
        if os.path.exists(_lf):
            import numpy as _n; _z = _n.load(_lf, allow_pickle=True); B["_layers"] = {k: _z[k] for k in _z.files if k != "unit"}
    C = json.load(open(catalog or os.path.join(HERE, "report_catalog.json")))
    route = route_of(B); sid = str(B.get("sample_id") or B.get("run_id") or "sample")
    _PLACES.clear(); _PLACES.update(_write_places(B, out_html))
    secs = {k: [] for k in C["kinds"]}; other = {k: [] for k in C["kinds"]}; shown = notas = 0; GL = []
    for r in C["results"]:
        u = r["unit"]; k = r["kind"] if r["kind"] in secs else C["kinds"][-1]
        if route not in (r.get("routes") or ""):
            other[k].append(r); continue
        x = resolve(B, u)
        rows = "".join(f"<li><a href='{_hbref(handbook_url, rw.get('hb'), 'row-' + rw['id'].lower())}'>{E(rw['name'])}</a>" + (f": <code>{E(rw['equation'])}</code>" if rw.get("equation") else "") + "</li>" for rw in r.get("rows") or [])
        head = (f"<div class='entry' id='{_anch(u)}'><h4>{E(r['name'] or u)} <span class='key'>{E(u)}</span></h4><p>{E(r['description'])}</p>"
                + (f"<ul class='rows'>{rows}</ul>" if rows else "") + _limits_html(r, handbook_url) + f"<p class='hb'><a href='{_hbref(handbook_url, r.get('hb'), _anch(u))}'>Handbook entry</a></p>")
        _wh = _withheld(B, r, u)
        if _wh:
            notas += 1; body = f"<div class='this na'><b>This sample:</b> {E(_wh)}.</div>"
            GL.append((k, r.get("family") or "", u, r["name"] or u, "", "", "", _wh))
        elif x is None:
            _why = _empty_reason(B, u)
            notas += 1; body = f"<div class='this na'><b>This sample:</b> not assessed ({'an option of the extras runner, not run' if 'option' in (r.get('mode') or '') else E(_why)}).</div>"
            GL.append((k, r.get("family") or "", u, r["name"] or u, "", "", "", "not assessed: " + ("an option, not run" if "option" in (r.get("mode") or "") else _why)))
        else:
            st, why = _status(x)
            if st:
                notas += 1; body = f"<div class='this na'><b>This sample:</b> {E(st)}{': ' + E(why) if why else ''}</div>"
                GL.append((k, r.get("family") or "", u, r["name"] or u, "", "", "", f"{st}" + (f": {why}" if why else "")))
            else:
                shown += 1; v, se, iv = headline(x); parts = []
                if v is not None and se is None and not isinstance(x, dict): se = sibling_se(B, u)
                if v is not None:
                    _uk = r.get("uncertainty") or "measured"
                    _ut = ("" if (se or iv) else (" (derived from physics: exact, no measurement uncertainty)" if _uk == "derived" else " (a count)" if _uk == "count"
                           else (f" (the uncertainty of <a href='#{_anch(_uk.split(':', 1)[1])}'>{E(_uk.split(':', 1)[1])}</a>, shown beside it)" if _uk.startswith("uncertainty of:")
                           else " (no uncertainty is computed for this reading)")))
                    parts.append(f"<p class='val'>{_fmt(v)}" + (f" ± {_fmt(se)} (SE)" if se else "") + (f"; 95 % interval {_fmt(iv[0])} to {_fmt(iv[1])}" if iv else "") + _ut + "</p>")
                    gb = gauge_block(v, se, u) if r["kind"] in ("reading on IAM's Law", "identification") else ""
                    if gb: parts.append(gb)
                if isinstance(x, dict) and isinstance(x.get("cells"), list) and x["cells"] and isinstance(x["cells"][0], dict) and "share" in x["cells"][0]:
                    parts.append(shares_svg(x["cells"]))
                rng, verdict = "", ""
                if v is not None:
                    sc = law_scale(u, None)
                    if sc and v > 0:
                        (lo_, hi_), _b2, _u = bands(v, se, sc[1]); rng = f"{lo_:.3f} to {hi_:.3f}"
                        verdict = "inside the operating range" if lo_ <= v <= hi_ else ("exceedance, right of 1" if v > hi_ else "exceedance, left of 1")
                elif isinstance(x, dict) and x and all(isinstance(q, dict) for q in x.values()): verdict = f"per cell or per part: {len(x)} entries"
                elif isinstance(x, dict): verdict = ", ".join(f"{kk} {_fmt(vv)}" for kk, vv in list(x.items())[:3] if not isinstance(vv, (dict, list)))[:90]
                elif isinstance(x, list): verdict = f"{len(x)} rows"
                elif isinstance(x, (str, bool)): verdict = str(x)[:90]
                GL.append((k, r.get("family") or "", u, r["name"] or u, _fmt(v) if v is not None else "", _fmt(se) if se else "", rng, verdict))
                if isinstance(x, (dict, list)): parts.append(table(x))
                if u in ("where_compare", "where_compare.places") and _PLACES.get("n"):   # every named place, not only the rows shown
                    parts.append(f"<p class='flag'>All {_PLACES['n']:,} places the Locator named, each with its nearest gene, are in <a href='{E(_PLACES['file'])}'>{E(_PLACES['file'])}</a> beside this report (most readings agreeing first).</p>")
                if isinstance(x, dict) and isinstance(x.get("cells"), dict) and any(isinstance(cv, dict) and ("held" in cv or "bare" in cv) for cv in x["cells"].values()):
                    parts.append(percell_gauges(x["cells"]))
                body = "<div class='this'><b>This sample:</b>" + "".join(parts) + "</div>"
        secs[k].append((r.get("family") or "", head.replace("</h4>", (f"<br><span class='key'>earlier name: {E(r['earlier_name'])}</span>" if r.get("earlier_name") else "") + "</h4>", 1) + body + "</div>"))
    css = ("body{font-family:Helvetica,Arial,sans-serif;max-width:980px;margin:24px auto;color:#222}h2{border-bottom:2px solid #2e86c1;padding-bottom:4px}"
           ".entry{border-top:1px solid #ddd;padding:8px 0}.key{font:11px monospace;color:#777}.this{background:#f7f9fb;padding:6px 10px;border-left:3px solid #2e86c1}"
           ".na{border-left-color:#bbb;color:#666}.val{font-size:15px;font-weight:bold}.flag{font-size:11px;color:#555}table{border-collapse:collapse;font-size:11px;margin:4px 0}"
           "td,th{border:1px solid #ddd;padding:2px 5px;text-align:left}ul.rows{font-size:12px;margin:2px 0}.hb{font-size:11px}code{font-size:11px}")
    views = ""
    try:   # the webpage's viewers, from the run's own map and layers files beside the bundle (the Globe and the Sphere are not changed)
        import numpy as _np, report_globes as _RG
        stem = os.path.splitext(bundle)[0].replace("_bundle", "") if isinstance(bundle, str) else ""
        bl, sp = stem + ".blocks.npz", stem + ".sphere.npz"
        def _png(fn, *args):
            import base64 as _b64, tempfile as _tf
            t = _tf.NamedTemporaryFile(suffix=".png", delete=False).name; fn(*args, t); d = _b64.b64encode(open(t, "rb").read()).decode(); os.remove(t)
            return f"<img alt='' style='width:100%;max-width:980px' src='data:image/png;base64,{d}'>"
        if os.path.exists(bl): views += "<h3>The Globe</h3>" + _png(lambda b_, o_: _RG.globe_png(b_, o_), bl)
        elif os.path.exists(stem + "_array_globe.npz"):   # an array: its own address map against IAM-Atlas v2.1 in the sample's shares (bundle key array_globe)
            views += ("<h3>The array's Globe</h3><p class='flag'>Each pixel is a block of array sites in the atlas's genome order, against the array's expected state "
                      "(IAM-Atlas v2.1 in this sample's cell shares). Gray: genome the array does not measure (array-blind) or sites set aside.</p>"
                      + _png(lambda b_, o_: _RG.globe_png(b_, o_, layer="sky_nested", title="The array's Globe: where along the genome the array departs from its expected state",
                                                          label="departure from the array's expected state (IAM-Atlas v2.1 in the sample's shares), in standard errors (red: more writing; blue: less)", note="Gray: genome the array does not measure (array-blind), or chrX, chrY and chrM set aside."), stem + "_array_globe.npz"))
        if os.path.exists(sp): views += "<h3>The Information Sphere</h3>" + _png(lambda s_, o_: _RG.sphere_png(s_, o_, "angle_law"), sp)
        if views: views += "<h3>Turn them yourself</h3>"
        if os.path.exists(bl) and "chrom" in _np.load(bl, allow_pickle=True).files:
            zb = _np.load(bl, allow_pickle=True); chs = sorted({str(x) for x, v in zip(zb["chrom"], zb["z"]) if _np.isfinite(v)}, key=lambda c: (len(c), c))
            views += "<h4>The Globe</h4>" + _RG.viewer_frame(_RG.globe_spec(bl, sid, chs if len(chs) < 22 else None), "The Globe: " + sid)
        if os.path.exists(sp): views += "<h4>The Information Sphere</h4>" + _RG.viewer_frame(_RG.sphere_spec(B, sp, sid), "The Information Sphere: " + sid)
    except Exception as _e: views = f"<p class='flag'>The viewers could not be drawn: {E(type(_e).__name__)}: {E(str(_e))[:200]}</p>"
    def _glance():
        out = ["<h2 id='glance'>Every result at a glance</h2><p class='flag'>Each row links to its entry. Readings on IAM's Law carry their operating range "
               "against the law (GUM, k = 2: the sample's own uncertainty with the person-to-person width).</p>"]
        for i, k in enumerate(C["kinds"]):
            rows = [g for g in GL if g[0] == k]
            if not rows: continue
            out.append(f"<h3 id='glance-k{i}'>{E(KIND_TITLE.get(k, k))} ({len(rows)})</h3>")
            for f in [f for f in (C.get("families") or []) if any(g[1] == f for g in rows)] + [""]:
                part = [g for g in rows if g[1] == f]
                if not part: continue
                if f: out.append(f"<h4>{E(f)}</h4>")
                out.append("<table><tr><th>Result</th><th>Value</th><th>± SE</th><th>Operating range</th><th>This sample</th></tr>" + "".join(
                    f"<tr><td><a href='#{_anch(g[2])}'>{E(g[3])}</a></td><td>{g[4]}</td><td>{g[5]}</td><td>{g[6]}</td><td>{E(g[7])}</td></tr>" for g in part) + "</table>")
        return "".join(out)
    def _toc():
        out = ["<h2 id='contents'>Contents</h2><ul><li><a href='#glance'>Every result at a glance</a></li><li><a href='#views'>The sample on the Globe and the Information Sphere</a></li>"]
        for i, k in enumerate(C["kinds"]):
            rows = [g for g in GL if g[0] == k]
            if not rows: continue
            out.append(f"<li><a href='#k{i}'><b>{E(KIND_TITLE.get(k, k))}</b></a> ({len(rows)})<ul>")
            for f in [f for f in (C.get("families") or []) if any(g[1] == f for g in rows)] + [""]:
                part = [g for g in rows if g[1] == f]
                if not part: continue
                items = "".join(f"<li><a href='#{_anch(g[2])}'>{E(g[3])}</a></li>" for g in part)
                out.append((f"<li><i>{E(f)}</i><ul>{items}</ul></li>") if f else items)
            out.append("</ul></li>")
        out.append("<li><a href='#other'>Results of the other route</a></li></ul>")
        return "".join(out)
    toc = "".join(f"<li><a href='#k{i}'>{E(KIND_TITLE.get(k, k))}</a> ({len(secs[k])})</li>" for i, k in enumerate(C["kinds"]) if secs[k])
    H = [f"<!doctype html><html><head><meta charset='utf-8'><title>IAMCell report: {E(sid)}</title><style>{css}</style></head><body>",
         f"<h1>IAMCell report: {E(sid)}</h1><p>Route: {route}. Every value below is the chain's own, read from this run's record; each entry links to its "
         f"Instrument Handbook entry. Readings on IAM's Law are drawn on the gauge: 1 is the reference point derived from M; the operating range around "
         f"it is the sample's own metering error with the person-to-person width (k = 2); a reading outside it is an exceedance, re-checked and monitored, never a diagnosis.</p>",
         f"<p><b>{shown}</b> results read on this sample; <b>{notas}</b> not assessed on this run (each with its reason); "
         f"<b>{sum(len(v) for v in other.values())}</b> belong to the other route.</p>"]
    try:   # the main pages in the reviewer's layout (report_front, from report_layout.json); everything below them is the appendix
        import report_front as _RF
        _stem = os.path.splitext(bundle)[0].replace("_bundle", "") if isinstance(bundle, str) else ""
        _fh, _ftoc = _RF.front(B, _stem + ".blocks.npz" if _stem else None)
        H[0] = H[0].replace("</style>", _RF.CSS + "</style>")
        H.append("<h2>Contents</h2><ul>" + "".join(("<li>" if lv == 1 else "<li style='margin-left:18px'>") + f"<a href='#{i_}'>{E(t_)}</a></li>" for lv, i_, t_ in _ftoc)
                 + "<li><a href='#appendix'>Appendix: every result, in full</a></li></ul>")
        H.append(_fh)
    except Exception as _e_f: H.append(f"<p class='flag'>The main pages could not be drawn: {E(type(_e_f).__name__)}: {E(str(_e_f))[:300]}</p>")
    H.append("<h2 id='appendix'>Appendix: every result, in full</h2>")
    H.append(_toc()); H.append(_glance())
    for i, k in enumerate(C["kinds"]):
        if secs[k]:
            H.append(f"<h2 id='k{i}'>{E(KIND_TITLE.get(k, k))}</h2>")
            fams = [f for f in (C.get("families") or []) if any(x[0] == f for x in secs[k])] + [""]
            for f in fams:
                part = [x[1] for x in secs[k] if x[0] == f]
                if part: H.append((f"<h3>{E(f)}</h3>" if f else "") + "".join(part))
    if views: H.append("<h2 id='views'>Appendix: the sample on the Globe and the Information Sphere</h2><p>Drag to turn; choose a layer; the slider hides small departures. "
                       "The same viewers as the IAM webpage, filled from this run's own files.</p>" + views)
    _oth = "".join(f"<h4>{E(k[:1].upper() + k[1:])}</h4><ul style='columns:2;font-size:12px'>" + "".join(f"<li>{E(r['name'] or r['unit'])}</li>" for r in other[k]) + "</ul>"
                   for k in C["kinds"] if other[k])
    H.append("<h2 id='other'>Results of the other route</h2><p class='flag'>Read on the other route (sequencing for an array, arrays for a sequencing sample); listed so the reader knows they exist.</p>" + _oth + "</body></html>")
    open(out_html, "w", encoding="utf-8").write(_no_codes(_gauge_words("\n".join(H))))
    n = sum(len(v) for v in secs.values()) + sum(len(v) for v in other.values())
    assert n == len(C["results"]), f"report: {len(C['results']) - n} catalog results have no place"
    return dict(entries=n, shown=shown, not_assessed=notas, other_route=sum(len(v) for v in other.values()), route=route)


if __name__ == "__main__":
    import sys
    print(render(sys.argv[1], sys.argv[2]))


def percell_gauges(cells):
    """Each called cell on the law: its methylated-side and unmethylated-side readings, each with its own gauge and both bands."""
    out = ["<h5>Each cell on IAM's Law</h5>"]
    for cn, cv in cells.items():
        if not isinstance(cv, dict): continue
        for side, vk, sk in (("held", "A_cell", "A_se"), ("bare", "B_cell", "B_se")):
            d = cv.get(side) or {}; v = _num(d.get(vk)); se = _num(d.get(sk))
            lab = f"{E(str(cn))}, {'methylated side (maintenance)' if side == 'held' else 'unmethylated side (de novo writing)'}"
            if v is None: out.append(f"<p class='flag'>{lab}: not assessed ({E(str(d.get('reason') or d.get('status') or 'no reading'))[:160]})</p>"); continue
            if cv.get("confirmed") is False: out.append(f"<p class='flag'>{lab}: withheld, the cell is not confirmed</p>"); continue
            out.append(f"<p><b>{lab}:</b> {_fmt(v)} ± {_fmt(se)}</p>" + gauge_block(v, se, f"each_cell.{side}.{vk}"))
    return "".join(out)
