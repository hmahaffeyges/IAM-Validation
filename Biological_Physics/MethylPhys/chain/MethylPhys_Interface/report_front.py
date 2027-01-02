"""report_front.py: the main pages of the sample's results report, in the order a reviewer reads a methylation report.

The layout is report_layout.json, a plain file shipped with the chain beside this module: a summary page; composition with 95 % intervals; the evidence for each
called cell side by side, grouped as Planck grouped agreement (the same markers with a different method; different CpGs; different physics),
then reliability and the model's checks; the scores, each cell type first, then the whole sample by enzyme and process; where along the genome,
genome-wide structure before the regions-and-genes table; the Information Sphere as a table; quality and calibration with every quantity
measured more than once side by side; fragments. Nothing is computed here: every number is the chain's own, read from the bundle. Readings
not on the main pages, and every result in full, follow in report_hb's appendix."""
import json, os, math, html
import numpy as np
import report_hb as RH

E = lambda s: html.escape(str(s))
HERE = os.path.dirname(os.path.abspath(__file__))
P_ = "Primary (main report)"


def layout():
    return json.load(open(os.path.join(HERE, "report_layout.json")))


def _f(v, nd=4):
    if v is None: return "–"
    if isinstance(v, bool): return "yes" if v else "no"
    if isinstance(v, (int, np.integer)): return f"{int(v):,}"
    try: v = float(v)
    except Exception: return E(v)
    if not math.isfinite(v): return "–"
    a = abs(v)
    return f"{v:.2e}" if (a and (a < 1e-3 or a >= 1e5)) else f"{v:.{nd}g}"


ABSENT = {   # what an absent reading means, by plan id or key
 "hard_failures": "none",
 "A05": "not measurable on this input: a .pat file carries CpG calls only; non-conversion needs non-CpG cytosines (a BAM) or a lambda spike-in",
 "A06": "not measurable on this input: the T>C miscall rate needs the reads' A/T bases (a BAM)",
 "D08": "not written by this run (it follows from D once the unmethylated-side balance is wired)"}


def reading(B, units):
    """The first reading among a plan row's results: dict(v, se, ci, unit, status, reason)."""
    last = None
    for u in units:
        _wh = RH.withheld_unit(B, u)   # E1, D5: a pooled reading on a mixture, an open problem, or a reading below its depth floor
        if _wh: last = dict(v=None, se=None, ci=None, unit=u, status="NOT PRINTED", reason=_wh); continue
        x = RH.resolve(B, u)
        if x is None: continue
        st, why = RH._status(x)
        if st: last = dict(v=None, se=None, ci=None, unit=u, status=st, reason=why); continue
        if isinstance(x, (int, float)) and not isinstance(x, bool): return dict(v=float(x), se=RH.sibling_se(B, u), ci=None, unit=u, status="", reason="")
        if isinstance(x, dict):
            h = RH.headline(x)
            if h and h[0] is not None: return dict(v=h[0], se=h[1], ci=h[2], unit=u, status="", reason="")
            kids = []   # a reading stored as a table of parts (early / mid / late; compartments; territories): one figure per part
            for k, v in list(x.items())[:12]:
                if isinstance(v, dict):
                    hh = RH.headline(v); num = hh[0] if hh and hh[0] is not None else next((v[q] for q in ("ratio", "reading", "value", "held_err", "share", "rate", "A", "B", "z") if isinstance(v.get(q), (int, float)) and not isinstance(v.get(q), bool)), None)
                    if num is not None: kids.append((k, num))
            if len(kids) >= 2 and last is None: last = dict(v=None, se=None, ci=None, unit=u, status="RECORD", reason="", record=kids[:8])
            sc = [(k, v) for k, v in x.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool) and k not in ("status", "reason", "what", "name", "rule", "sites", "basis", "source", "stage")
                  and (not isinstance(v, str) or len(v) < 30)][:4]
            if sc and last is None: last = dict(v=None, se=None, ci=None, unit=u, status="RECORD", reason="", record=sc)
    return last or dict(v=None, se=None, ci=None, unit=None, status="NOT_WRITTEN", reason="not written by this run")


def units_of(row):
    """A plan row's results, then its bundle keys (the register's current keys, ';'-separated)."""
    ks = [k.strip().strip("`").replace(".*", "") for k in (row.get("key") or "").replace(",", ";").split(";")]
    return list(row.get("results") or []) + [k for k in ks if k and " " not in k and k not in (row.get("results") or [])]


def range_of(B, r):
    """(text, verdict) for a reading on the law's scale: its operating range against the law (k = 2) and where the reading sits."""
    if r["v"] is None or not r["unit"]: return "", ""
    if r["v"] <= 0 or (r["se"] or 0) >= r["v"]: return "not resolved (its SE is as large as the reading)", ""
    parent = RH.resolve(B, r["unit"].rsplit(".", 1)[0]) if "." in r["unit"] else None
    ls = RH.law_scale(r["unit"], parent if isinstance(parent, dict) else None)
    if not ls: return "", ""
    (lo, hi), _, _ = RH.bands(r["v"], r["se"] or 0.0, ls[1])
    v = r["v"]
    vd = "inside" if lo <= v <= hi else ("right of 1: more writing" if v > hi else "left of 1: less writing")
    return f"{lo:.3f} to {hi:.3f}", vd


def _tbl(head, rows, cls="t"):
    return (f"<table class='{cls}'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def _link(row):
    u = (row.get("results") or [row.get("key")])[0] if (row.get("results") or row.get("key")) else None
    return f"<a href='#{RH._anch(u)}'>{E(row['name'])}</a>" if u else E(row["name"])


def _lawval():
    import stage_law_constants as L
    g = lambda n: getattr(L, n, None)
    return {k: (f"{float(v):.4g}" if v is not None else None) for k, v in dict(C04=g("E_HOLD"), C05=g("PHI"), C02=g("EPS_LAW"), F07=g("Q_CELL"), D08=g("Q_BARE"), H01=g("M"), H04=g("EPS_LAW"), H05=g("E_HOLD"), H06=g("G_OVER_F"), H07=g("Q_CELL"), H08=g("L_STAR")).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}   # constants only; the law's functions (of the sample's own L or eps) are not printed here


LAWVAL = _lawval()


def _pair_line(B, row):
    """RS81 (SIGNOFF-RESTORE): a signed-off reading and its law-derived version on one line, with whether they agree at k = 2.
    The plan row's key reads PAIR:<signed value>~<its SE>|<law value>~<its SE> (an SE path may be empty)."""
    import math as _m
    def one(spec):
        vk, _, sk = spec.partition("~"); v = RH.resolve(B, vk); se = RH.resolve(B, sk) if sk else None
        v = v if isinstance(v, (int, float)) and not isinstance(v, bool) else None; se = se if isinstance(se, (int, float)) and not isinstance(se, bool) else None
        return v, se
    a, b = row["key"][5:].split("|", 1); (va, sa), (vb, sb) = one(a), one(b)
    def lim(spec):   # a reading judged by its own limit (C-Score): the sibling keys limit and within beside the value
        vk = spec.partition("~")[0]; par = vk.rpartition(".")[0]
        l, w = (RH.resolve(B, par + ".limit"), RH.resolve(B, par + ".within")) if par else (None, None)
        return (l if isinstance(l, (int, float)) and not isinstance(l, bool) else None), (w if isinstance(w, bool) else None)
    (la, wa), (lb, wb) = lim(a), lim(b)
    def txt(v, s, l, w):
        if v is None: return "not read in this run"
        t = _f(v) + (f" &plusmn; {_f(s)}" if s is not None else "")
        return t + (f" (limit {_f(l)}, {'within' if w else 'beyond'})" if l is not None and w is not None else "")
    if va is None or vb is None: verdict = "one of the pair was not read"
    elif sa is not None and sb is not None and (sa or sb):
        z = abs(va - vb) / _m.sqrt(sa * sa + sb * sb); verdict = "agree (k = 2)" if z <= 2 else f"DIFFER: {z:.1f} combined SE apart"
    elif wa is not None and wb is not None:   # each read against its own limit (the two are on different scales, so their values are not differenced)
        verdict = ("agree: both within their limits" if wa and wb else "agree: both beyond their limits" if not (wa or wb)
                   else f"DIFFER: signed off {'within' if wa else 'beyond'} its limit, law-derived {'within' if wb else 'beyond'} its limit")
    else: verdict = f"difference {_f(va - vb)} (no SE to judge it)"
    return [_link(row), E(row.get("iam_name") or ""), "signed off: " + txt(va, sa, la, wa), "", "law-derived: " + txt(vb, sb, lb, wb), "", f"<b class='{'in' if verdict.startswith('agree') else 'out'}'>{E(verdict)}</b>", E(row.get("field_term") or "")]


def law_table(B, rows):
    """One row per reading: the field's name, IAM's name, value, SE, the operating range against the law, where it sits, the field's term."""
    out = []
    for row in rows:
        if RH.other_route(B, units_of(row)): continue   # OW-REPORT-GLANCE: the other route's readings are listed at the end of the appendix, not here
        if str(row.get("key") or "").startswith("PAIR:"):   # RS81: a signed-off reading beside its law-derived version
            _whp = next((w for w in (RH.withheld_unit(B, s_.partition("~")[0]) for s_ in row["key"][5:].split("|", 1)) if w), None)   # E1, D5
            out.append([_link(row), E(row.get("iam_name") or ""), f"<span class='na'>{E(_whp)}</span>", "", "", "", "", E(row.get("field_term") or "")] if _whp else _pair_line(B, row)); continue
        r = reading(B, units_of(row))
        lawv = LAWVAL.get(row.get("id"))
        if r["v"] is None and r.get("record"):
            out.append([_link(row), E(row.get("iam_name") or ""), "<small>" + "; ".join(f"{RH._lab(k)} {_f(v) if not isinstance(v, str) else E(v)}" for k, v in r["record"]) + "</small>", "", lawv or "", "", "", E(row.get("field_term") or "")]); continue
        if r["v"] is None and r["status"] == "NOT_WRITTEN" and (ABSENT.get(row.get("id")) or ABSENT.get(row.get("key"))):
            out.append([_link(row), E(row.get("iam_name") or ""), E(ABSENT.get(row.get("id")) or ABSENT.get(row.get("key"))), "", lawv or "", "", "", E(row.get("field_term") or "")]); continue
        if r["v"] is None:
            out.append([_link(row), E(row.get("iam_name") or ""), f"<span class='na'>{E(r['reason']) if r['status'] == 'NOT PRINTED' else 'not assessed: ' + E(r['reason'] or r['status'])}</span>", "", lawv or "", "", "", E(row.get("field_term") or "")]); continue
        rng, vd = range_of(B, r)
        val = _f(r["v"]) + (f" <small>(95 % {_f(r['ci'][0])} to {_f(r['ci'][1])})</small>" if r.get("ci") else "")
        out.append([_link(row), E(row.get("iam_name") or ""), val, _f(r["se"]), lawv or ("1" if rng else ""), rng, f"<b class='{'out' if vd and vd != 'inside' else 'in'}'>{E(vd)}</b>" if vd else "",
                    E(row.get("field_term") or "")])
    if not out: return "<p class='na'>No reading of this group is made on this route; the group's readings are listed under 'Results of the other route' at the end.</p>"
    return _tbl(["Reading", "IAM name", "Value", "SE", "The law's value", "Operating range (k = 2)", "Where it sits", "Field's term"], out)


def _cells(B):
    cs = B.get("cell_shares") or {}
    sh = {x["cell"]: x for x in (cs.get("cells") or []) if isinstance(x, dict) and x.get("cell")}
    called = cs.get("cells_called") or []
    if called and isinstance(called[0], dict): called = [x.get("cell") for x in called]
    W = (B.get("candidate_witnesses") or {}).get("cells") or {}
    return sh, [c for c in called if c in sh] or sorted(sh, key=lambda c: -(sh[c].get("share") or 0))[:8], W


SEX_ONLY = {"fallopien tubes epithelium": "F", "fallopian tubes epithelium": "F", "endometrium epithelium": "F", "prostate epithelium": "M"}   # cell types only one sex carries


def _sex_rule(B):
    """{cell: sex read} for cell types the sample's own DNA rules out (its sex read from chrX and chrY); nothing when the read is unclear."""
    rd = (B.get("sample_sex") or {}).get("read")
    if rd not in ("M", "F"): return {}
    return {c: rd for c, need in SEX_ONLY.items() if need != rd}


def _pair_note(sh, cells, short=False):
    """A share outside its own 95 % range: the close relatives it trades with (the other cells of 0.5 % or more whose shares fall outside
    their own ranges) and their summed share; a single such cell is described without a sum."""
    unres = [c for c, x in sh.items() if x.get("resolved") is False and float(x.get("share") or 0) >= 0.005]
    others = [c for c in unres if c not in cells]; tot = sum(float(sh[c].get("share") or 0) for c in unres)
    if short:
        return (f"it trades its share with {', '.join(others)}; together they hold {tot:.4f} of the sample" if others
                else "the best fit and the resampled fits divide the share differently among its close relatives; the resampled median is the steadier value")
    if len(unres) > 1: return f"Not resolved from its close relatives in the atlas ({', '.join(unres)}): the best fit falls outside each one's own 95 % range; together they hold {tot:.4f} of the sample."
    return "The best fit falls outside this cell's own 95 % range: the best fit and the resampled fits divide the share differently among its close relatives; the resampled median (under Composition) is the steadier value."


def _found(B, sh, called, W):
    """The headline's cells: resolved from zero (95 % interval above 0), confirmed, or trading a firm share with a relative; not ruled out by the sample's sex."""
    sx = _sex_rule(B); found, below, ruled = [], [], []
    for c in called:
        if c in sx: ruled.append((c, sx[c])); continue
        lo = (sh[c].get("interval_95") or [0, 0])[0]
        if (W.get(c) or {}).get("confirmed") or (lo is not None and float(lo) > 0) or sh[c].get("resolved") is False: found.append(c)
        else: below.append(c)
    return found, below, ruled


def composition(B):
    sh, called, W = _cells(B)
    rows = []
    sx = _sex_rule(B)
    for c in called:
        x = sh[c]; ci = x.get("interval_95") or [None, None]; w = W.get(c) or {}
        conf = w.get("confirmed"); note = []
        if x.get("resolved") is False: note.append("the share lies outside this range: not resolved from its close relatives in the atlas; " + _pair_note(sh, [c], short=True))
        if c in sx: note.append(f"ruled out by the sex read from the sample's own DNA ({'male' if sx[c] == 'M' else 'female'}): the share is a close relative's")
        rows.append([E(c), _f(x.get("share")), f"{_f(ci[0])} to {_f(ci[1])}" + "".join(f" <small>({E(n)})</small>" for n in note), _f(x.get("resampled_median")),
                     "<b class='in'>confirmed</b>" if conf else (f"<b class='out'>not confirmed</b> <small>{E(w.get('reason') or '')}</small>" if conf is False else "–")])
    cs = B.get("cell_shares") or {}; u = (cs.get("unknown_cell") or {}); bg = cs.get("background")
    ln = ((B.get("identification_prep") or {}).get("line") or {}); fb = ((B.get("fragment_channel") or {}).get("background") or {})
    def _pos(v, se):
        try: return float(v) > 0 and float(v) > 2 * float(se or 0)
        except Exception: return False
    shown = (isinstance(bg, dict) and _pos(bg.get("share"), bg.get("se"))) or (isinstance(bg, (int, float)) and not isinstance(bg, bool) and bg > 0) \
        or _pos(ln.get("unmethylated_admixture_or_gain"), ln.get("unmethylated_admixture_or_gain_se")) or (isinstance(fb, dict) and _pos(fb.get("excess_per_million"), fb.get("excess_se_per_million")))
    extra = "<p>Plasma background: none found (no background column in the call, and the calibration line and the fragment channel read zero or below at k = 2).</p>" if not shown else _tbl(["Plasma background, three ways", "Share", "SE"], [
        ["the call's background column", _f((bg or {}).get("share") if isinstance(bg, dict) else bg), _f((bg or {}).get("se") if isinstance(bg, dict) else None)],
        ["the calibration line's unmethylated admixture (1 − b)", _f(ln.get("unmethylated_admixture_or_gain")), _f(ln.get("unmethylated_admixture_or_gain_se"))],
        ["the fragment channel: written calls above the law's stray level at CpGs every cell keeps unmethylated (per million calls)", _f(fb.get("excess_per_million")) if isinstance(fb, dict) else "–", _f(fb.get("excess_se_per_million")) if isinstance(fb, dict) else "–"]])
    if shown: extra += "<p class='flag'>A value below zero means none: the measured level sits below the law's level by that amount.</p>"
    return (_tbl(["Cell", "Share", "95 % interval", "Resampled median", "Confirmed across the evidence families"], rows)
            + f"<p>Unknown cell (a column built from the law's states for a tissue the atlas does not hold): {_f(u.get('share'))}"
            + (f", 95 % {_f((u.get('interval_95') or [None, None])[0])} to {_f((u.get('interval_95') or [None, None])[1])}" if u.get("interval_95") else "") + ".</p>"
            + RH.shares_svg([dict(cell=c, share=sh[c].get("share"), interval_95=sh[c].get("interval_95"), confirmed=(W.get(c) or {}).get("confirmed", True)) for c in called]) + extra)


EVID = [  # (family, column, getter on the comparison row, witness name)
 ("Same markers, a different method", "Deconvolver on the law's levels", "law_channel", None),
 ("Same markers, a different method", "Second method (inverse-variance)", "second_method", "second_method_gls"),
 ("Same markers, a different method", "Matched filter", "matched_filter", "ilc_matched_filter"),
 ("Same markers, a different method", "Tools' fit", "tools_fit", "tools_stack"),
 ("Different CpGs", "Marker half A", "marker_half_a", "marker_halves"),
 ("Different CpGs", "Marker half B", "marker_half_b", "marker_halves"),
 ("Different CpGs", "Birthmark stack", "birthmarks", "birthmarks_stacked"),
 ("Different CpGs", "Own unmethylated runs", None, "own_unique_runs_bare"),
 ("Different CpGs", "Own held runs", None, "own_unique_runs_held"),
 ("Different CpGs", "Needed (own runs)", None, "needed"),
 ("Different physics", "Molecules by origin", "by_origin", "molecules_read_by_origin"),
 ("Different physics", "Restore balance", None, "restore_balance"),
 ("Different physics", "Sphere with and without", "sphere_with_without", "sphere_with_without"),
 ("Different physics", "Law fingerprint", None, "law_fingerprint"),
 ("Different physics", "Nucleosome footprint", None, "nucleosome_footprint"),
]


def evidence(B):
    ic = (B.get("identification_compare") or {}).get("cells")
    rows = list(ic.values()) if isinstance(ic, dict) else (ic or [])
    if not rows: return "<p class='na'>The comparison table was not written by this run.</p>"
    fams = []
    for f, *_ in EVID:
        if f not in fams: fams.append(f)
    h1 = "<tr><th rowspan='2'>Cell</th><th rowspan='2'>Deconvolver share</th>" + "".join(f"<th colspan='{sum(1 for e in EVID if e[0] == f)}'>{E(f)}</th>" for f in fams) + "<th rowspan='2'>Injected and recovered</th><th rowspan='2'>Verdict</th></tr>"
    h2 = "<tr>" + "".join(f"<th>{E(e[1])}</th>" for e in EVID) + "</tr>"
    body = []
    for r in rows:
        if not r.get("called"): continue
        each = ((r.get("witnesses") or {}).get("each") or {})
        tds = [f"<td><b>{E(r.get('cell'))}</b></td>", f"<td>{_f(r.get('deconvolver'))}<br><small>{_f((r.get('deconvolver_interval_95') or [None, None])[0])} to {_f((r.get('deconvolver_interval_95') or [None, None])[1])}</small></td>"]
        for f, col, key, wit in EVID:
            x = r.get(key) if key else None; w = each.get(wit) if wit else None
            txt = (_f(x.get("share")) + (f" ± {_f(x.get('se'), 2)}" if x.get("se") is not None and abs(x.get("se") or 0) < 1 else "")) if isinstance(x, dict) and x.get("share") is not None else ("for" if w is True else ("against" if w is False else "–"))
            cls = "for" if w is True else ("against" if w is False else "na")
            tds.append(f"<td class='{cls}'>{txt}</td>")
        wv = r.get("witnesses") or {}
        tds.append(f"<td>{_f(r.get('reliability_by_injection'))}</td>")
        tds.append(f"<td>{'<b class=in>confirmed</b>' if wv.get('confirmed') else '<b class=out>not confirmed</b>'}<br><small>{E((wv.get('reason') or '')[:140])}</small></td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return ("<table class='t ev'>" + h1 + h2 + "".join(body) + "</table><p class='note'>Green: this evidence supports the cell; red: it speaks against; gray: "
            "not assessable on this input. A cell is confirmed when the call holds (family 1) and at least one independent witness (family 2 or 3) backs it "
            "with no more against than for. Agreement within family 1 shows the answer does not hinge on one method; it is not new evidence.</p>")


def per_cell(B):
    ec = (B.get("each_cell") or {}).get("cells") or {}
    sh, called, W = _cells(B)
    rows = []
    MA = {r.get("cell"): r for r in ((B.get("met_a_each_cell") or {}).get("cells") or []) if isinstance(r, dict)}   # RS81: the signed-off Met-A of each cell
    CS = {r.get("cell"): r for r in ((B.get("cscore_each_cell") or {}).get("cells") or []) if isinstance(r, dict)}   # RS81: the signed-off C-Score of each cell
    def signed(c):
        m, k = MA.get(c) or {}, CS.get(c) or {}
        mt = (f"{_f(m['A'])} ± {_f(m.get('se_over_sites'), 2)}" if isinstance(m.get("A"), (int, float)) else "–")
        ct = (f"{_f(k['C'])} <small>(limit {_f(k.get('limit'), 3)}{'' if k.get('within', True) else ', OUTSIDE'})</small>" if isinstance(k.get("C"), (int, float)) else "–")
        return mt, ct
    for c in [x for x in called if x in ec] + [x for x in ec if x not in called] + [x for x in called if x not in ec and x in MA]:
        v = ec.get(c) or {}; h = v.get("held") or {}; b = v.get("bare") or {}
        def cell_reading(x, key, sek, W_):
            if x.get("status") != "OK" or x.get(key) is None: return f"<span class='na'>{E((x.get('reason') or x.get('status') or 'not read')[:90])}</span>", ""
            val, se = float(x[key]), float(x.get(sek) or 0)
            if val <= 0 or se >= val: return f"{_f(val)} ± {_f(se, 2)} <small>(not resolved: the SE is as large as the reading)</small>", ""
            (lo, hi), _, _ = RH.bands(val, se, W_); vd = "inside" if lo <= val <= hi else ("right of 1" if val > hi else "left of 1")
            return f"{_f(val)} ± {_f(se, 2)} <small>({lo:.3f} to {hi:.3f})</small>", vd
        import stage_law_constants as L
        hv, hvd = cell_reading(h, "A_cell", "A_se", L.SD_PERSON_LN_HELD); bv, bvd = cell_reading(b, "B_cell", "B_se", L.SD_PERSON_LND_BARE)
        sp = (((B.get("each_cell") or {}).get("separated") or {}).get("cells") or {}).get(c) or {}
        sv, svd = cell_reading(sp, "A_sep", "A_se", L.SD_PERSON_LN_HELD)   # the same cell's maintenance by component separation (every CpG all called cells hold)
        if (B.get("mixture_check") or {}).get("mixed"):   # E1: each cell's score on the law inside a mixture is an open problem; its signed-off readings stay
            hv = sv = bv = "<span class='na'>open problem (not in the frozen chain)</span>"; hvd = bvd = svd = ""
        out = [x for x in (hvd, bvd, svd) if x and x != "inside"]
        _mt, _ct = signed(c)
        rows.append([E(c), _f((sh.get(c) or {}).get("share") or v.get("share")), hv, sv, _mt, bv, _ct, _f((v.get("entropy") or {}).get("reading") if isinstance(v.get("entropy"), dict) else v.get("entropy")),
                     ("<b class='out'>" + E(", ".join(sorted(set(out)))) + "</b>") if out else ("<b class='in'>inside</b>" if (hvd or bvd or svd) else "–")])
    return (_tbl(["Cell", "Share", "Maintenance at its own held runs (A) ± SE (range)", "Maintenance by separation (A) ± SE (range)", "Met-A, signed off ± SE", "De novo writing (unmethylated side, B) ± SE (range)", "C-Score, signed off (limit)", "Entropy", "Where it sits"], rows)
            + "<p class='note'>Beside the law readings, each cell carries its signed-off readings: Met-A (the cell's methylation entropy against the atlas in the sample's own shares; band 0.95 to 1.05) and C-Score (clustering of its departures; its derived limit). Until the law readings meet the signed-off known answers, both are shown and compared.</p><p class='note'>Maintenance is read two ways, side by side: at the cell's own held runs (molecules only it keeps marked; few for blood cells, whose identity sits on the unmethylated side), and by separating the whole sample's losses at every CpG all called cells hold into each cell's part (every cell, the shares' errors carried). Where both read, they should agree.</p>"
            + "<p class='note'>Each cell's readings on the law's scale: 1 is the law's point for that cell type; the range is its operating range against the law (k = 2), "
              "the cell's own counting error with the person-to-person width. Right of 1 is more writing (toward the full surface), left is less (toward the floor). "
              "An exceedance is re-checked and monitored, never a diagnosis.</p>")


def scale():
    import stage_law_constants as L
    return (f"<div class='scale'><b>The scale.</b> Every reading on IAM's Law is read against the law's own point for this sample: 1. Floor 1/(1 + e<sup>M</sup>) "
            f"(M = {L.M:.2f}); held error at the law's point ε = {L.EPS_LAW:.5f}; the full surface (every identity CpG at a coin flip) is the ceiling. "
            f"The person-to-person width W = {L.SD_PERSON_LN_HELD:.3f} (held side) and {L.SD_PERSON_LND_BARE:.3f} (unmethylated side), measured once by role. "
            f"Operating range against the law: 1 × exp(±2√(u² + W²)); against the same person's earlier sample the person's sixth cancels: 1 × exp(±2√(u² + (5/6)W²(1 + 1/K))). "
            f"How the 1 is set: the Handbook's reference-point section.</div>")


AUTOSOMES = [f"chr{i}" for i in range(1, 23)]


def regions(B, blocks_npz=None, top=40):
    W_ = B.get("where") or {}
    comp = {(p.get("chr"), p.get("start")): p for p in ((B.get("where_compare") or {}).get("places") or [])}
    P = []
    for side, cls in (("gain", "unmethylated sites gaining marks"), ("loss", "held sites losing marks")):
        for p in ((W_.get(side) or {}).get("places") or []):
            cp = comp.get((p.get("chr"), p.get("start"))) or {}
            P.append(dict(p, site_class=cls if p.get("kind") == "island" or side == "loss" else ("unmethylated sites gaining marks" if side == "gain" else cls),
                          direction="more writing" if side == "gain" else "less writing", tools=sorted((cp.get("flagged_by") or {}).keys())))
    if not P: return "<p class='na'>No regions table on this run (the Locator was not run, or nothing was flagged).</p>", ""
    P.sort(key=lambda p: -abs(p.get("z") or 0))   # ranked by z: q saturates near the floating-point floor at this depth
    rows = []
    for p in P[:top]:
        g = p.get("nearest_gene_refseq") or ""; rel = p.get("relation_refseq") or ""; td = p.get("tss_distance_refseq")
        rows.append([f"{E(p.get('chr'))}:{int(p.get('start') or 0):,}-{int(p.get('end') or 0):,}", f"<i>{E(g)}</i>", E(rel) + (f" <small>({int(td):,} bp)</small>" if td is not None and rel != "promoter" else ""),
                     E("CpG island" if p.get("kind") == "island" else "domain block"), E(p["site_class"]), E(p["direction"]), _f(p.get("cpgs")),
                     _f(p.get("array_probes")) + (" <small>(array-blind)</small>" if p.get("array_probes") == 0 else ""), _f(p.get("times_expected"), 3), _f(p.get("z"), 3), _f(p.get("q"), 2),
                     "yes" if p.get("exceedance") else "no", E(", ".join(t.replace("region family: ", "") for t in p["tools"])[:160])])
    n_g = (W_.get("gain") or {}).get("called"); n_l = (W_.get("loss") or {}).get("called")
    head = (f"<p>{_f(n_g)} places gain marks and {_f(n_l)} lose them beyond chance (false-discovery control). The {min(top, len(P))} strongest are listed; "
            f"all {len(P)} in the bundle are in the appendix. Coordinates hg19.</p>")
    return head + track(P, blocks_npz) + _tbl(["Locus", "Nearest gene", "Relation", "Feature", "Site class", "Direction", "CpGs", "Array probes", "Observed / expected", "z", "q",
                                               "Beyond its operating limit", "Also flagged by"], rows), P


def track(P, blocks_npz):
    """A chromosome track: every flagged place at its genome position (units of the run's own map, in genome order), z up for gains, down for losses."""
    if not blocks_npz or not os.path.exists(blocks_npz): return ""
    z = np.load(blocks_npz, allow_pickle=True); ch = np.asarray(z["chrom"]).astype(str); n = len(ch)
    keep = np.isin(ch, AUTOSOMES); idx = np.flatnonzero(keep); pos = np.full(n, -1); pos[idx] = np.arange(len(idx)); N = max(len(idx), 1)
    Wd, Hd, m = 980, 220, 30
    X = lambda i: m + (Wd - 2 * m) * i / N
    zmax = max([abs(p.get("z") or 0) for p in P] + [1]); Y = lambda v: Hd / 2 - (Hd / 2 - 14) * max(-1, min(1, v / zmax))
    s = [f"<svg viewBox='0 0 {Wd} {Hd + 18}' width='100%' style='max-width:{Wd}px'><rect x='0' y='0' width='{Wd}' height='{Hd}' fill='#fbfbfd'/>"]
    starts = [int(np.flatnonzero(ch[idx] == c)[0]) for c in AUTOSOMES if (ch[idx] == c).any()]
    for k, (c, st) in enumerate(zip([c for c in AUTOSOMES if (ch[idx] == c).any()], starts)):
        en = starts[k + 1] if k + 1 < len(starts) else N
        if k % 2 == 0: s.append(f"<rect x='{X(st):.1f}' y='0' width='{X(en) - X(st):.1f}' height='{Hd}' fill='#eef1f6'/>")
        s.append(f"<text x='{(X(st) + X(en)) / 2:.1f}' y='{Hd + 13}' font-size='9' text-anchor='middle' fill='#445'>{c[3:]}</text>")
    s.append(f"<line x1='{m}' x2='{Wd - m}' y1='{Hd / 2}' y2='{Hd / 2}' stroke='#99a' stroke-width='0.6'/>")
    for p in P:
        u = p.get("unit")
        if u is None or u >= n or pos[u] < 0: continue
        v = abs(p.get("z") or 0) * (1 if p["direction"] == "more writing" else -1)
        s.append(f"<circle cx='{X(pos[u]):.1f}' cy='{Y(v):.1f}' r='2.2' fill='{'#c8401c' if v > 0 else '#1f5fbf'}' fill-opacity='0.75'/>")
    s.append(f"<text x='{m}' y='11' font-size='9' fill='#c8401c'>gains (more writing), z up to {zmax:.0f}</text><text x='{m}' y='{Hd - 4}' font-size='9' fill='#1f5fbf'>losses (less writing)</text></svg>")
    return "".join(s)


def calibration(B):
    ln = ((B.get("identification_prep") or {}).get("line") or {}); pm = ((B.get("deconv_tools") or {}).get("instrument") or {})
    import stage_law_constants as L
    rows = [["False marks a", _f(ln.get("a")) + f" ± {_f(ln.get('se_a'), 2)}", _f(pm.get("a")) + (f" ± {_f(pm.get('se_a'), 2)}" if pm.get("se_a") is not None else ""), "0 on the atlas's scale"],
            ["Gain b (or 1 − unmethylated admixture)", _f(ln.get("b")) + f" ± {_f(ln.get('se_b'), 2)}", _f(pm.get("b")) + (f" ± {_f(pm.get('se_b'), 2)}" if pm.get("se_b") is not None else ""), "1 on the atlas's scale"],
            ["Held-axis loss ratio (the laboratory's term read in this sample)", _f(ln.get("held_axis_loss_ratio")), "–", f"laboratory term {_f(getattr(L, 'ATLAS_TERM_LAW', None))}"],
            ["Applied", "yes, before the call" if ln.get("applied") else "no", "never (a meter)", ""]]
    return _tbl(["", "Calibration line, before the call", "Platform meter, after the call", "Expected"], rows) + \
        "<p class='note'>The same line read twice: before the call on CpGs every cell holds alike or keeps unmethylated alike (applied), and after the call against the fitted mixture (a meter, never applied). They should agree; a difference is itself a finding.</p>"


def noise(B):
    nz = ((B.get("identification_prep") or {}).get("noise") or {}); hv = ((B.get("law_sphere") or {}).get("whole") or {}).get("halves")
    hv = hv if isinstance(hv, dict) else {}; dt = (B.get("deconv_tools") or {}).get("overdispersion")
    dt = dt if isinstance(dt, dict) else {"phi": dt}
    nt = nz.get("null_test") or {}
    if not hv and isinstance(((B.get("law_sphere") or {}).get("whole") or {}).get("halves"), (int, float)): hv = dict(phi=((B.get("law_sphere") or {}).get("whole") or {}).get("halves"))
    rows = [["At the call's markers (read halves)", _f(nz.get("phi")), _f(nz.get("units")), _f(nt.get("limit")), "passed" if nt.get("passed") else ("failed" if nt else "–")],
            ["On all the sample's units (the Sphere's read halves)", _f(hv.get("phi") or hv.get("phi_halves")), _f(hv.get("units")), _f(hv.get("limit")), "–"],
            ["The call's residual dispersion", _f(dt.get("phi")), "–", "–", "–"]]
    return _tbl(["Copy overdispersion φ", "φ", "Units", "Counting limit 1 + 2√(2/units)", "Null test"], rows)


def group_rows(lay, g, tier=P_):
    return [r for r in lay["rows"] if r["group"] == g and r["tier"] == tier and r["kind"] != "view"]


def front(B, blocks_npz=None):
    """The summary page and the main report, as HTML, with its own contents entries."""
    lay = layout(); T = {g["group"]: g["title"] for s in lay["sections"] for g in s["groups"]}; S = {s["section"]: s["title"] for s in lay["sections"]}
    H, toc = [], []
    def sec(sid, title): toc.append((1, sid, title)); H.append(f"<h2 id='{sid}'>{E(title)}</h2>")
    def sub(sid, title): toc.append((2, sid, title)); H.append(f"<h3 id='{sid}'>{E(title)}</h3>")
    reg_html, places = regions(B, blocks_npz)
    sh, called, W = _cells(B)
    # 0 summary
    sec("s0", S["0"]); sub("g0-1", T["0.1"])
    ix = B.get("intake") or {}; sx = B.get("sample_sex") or {}; hf = B.get("hard_failures")
    H.append(_tbl(["Sample", "Specimen", "Route", "Sex read from the DNA", "Chain commit"], [[E(B.get("sample_id") or B.get("run_id") or ""), E(B.get("specimen") or ix.get("specimen") or ""),
              E(RH.route_of(B)), E({"M": "male", "F": "female"}.get(sx.get("read"), sx.get("read") or "unclear") + ((f" (chrX/autosomes {sx['read_from'].get('chrX_over_autosomes')}, chrY/autosomes {sx['read_from'].get('chrY_over_autosomes')})" if sx['read_from'].get('chrX_over_autosomes') is not None else (" (read from the array's X- and Y-chromosome probes)" if sx['read_from'].get('array_probes') else "")) if isinstance(sx.get("read_from"), dict) else "")), E(((B.get("versions") or {}).get("chain_commit") if isinstance(B.get("versions"), dict) else "") or "–")]]))
    if hf: H.append(f"<p class='out'>Hard stops: {E(json.dumps(hf)[:300])}</p>")
    sub("g0-2", T["0.2"])
    found, below, ruled = _found(B, sh, called, W)
    H.append("<p><b>The cells found</b></p>" + (_tbl(["Cell", "Share", "95 % interval", "Confirmed"], [[E(c), _f(sh[c].get("share")) + ("*" if sh[c].get("resolved") is False else ""), f"{_f((sh[c].get('interval_95') or [None, None])[0])} to {_f((sh[c].get('interval_95') or [None, None])[1])}",
             "yes" if (W.get(c) or {}).get("confirmed") else ("no" if (W.get(c) or {}).get("confirmed") is False else "–")] for c in found]) if found else "<p>None resolved from zero.</p>")
             + (f"<p class='flag'>* {E(_pair_note(sh, found))}</p>" if any(sh[c].get("resolved") is False for c in found) else "")
             + (f"<p class='flag'>Also called, with a 95 % interval that reaches zero (not resolved from absence): {len(below)} cell{'s' if len(below) != 1 else ''}, listed under Composition.</p>" if below else "")
             + (f"<p class='flag'>Called but ruled out by the sex read from the sample's own DNA ({E({'M': 'male', 'F': 'female'}[ruled[0][1]])}): {E(', '.join(c for c, _ in ruled))}. Their share is a close relative's, listed under Composition.</p>" if ruled else ""))
    outs = []
    for g in ("2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "4.1"):
        for row in group_rows(lay, g):
            r = reading(B, units_of(row)); rng, vd = range_of(B, r)
            if vd and vd != "inside": outs.append([_link(row), _f(r["v"]), rng, f"<b class='out'>{E(vd)}</b>"])
    H.append("<p><b>Whole-sample readings outside their operating range</b></p>" + (_tbl(["Reading", "Value", "Operating range", "Where it sits"], outs) if outs else "<p>None.</p>"))
    if places:
        H.append("<p><b>The strongest regions</b></p>" + _tbl(["Locus", "Gene", "Relation", "Site class", "Observed / expected", "z"], [[f"{E(p.get('chr'))}:{int(p.get('start') or 0):,}", f"<i>{E(p.get('nearest_gene_refseq') or '')}</i>", E(p.get('relation_refseq') or ''), E(p['site_class']), _f(p.get('times_expected'), 3), _f(p.get('z'), 3)] for p in places[:10]]))
    # 1 identification
    sec("s1", S["1"]); sub("g1-1", T["1.1"]); H.append(composition(B))
    sub("g1-2", T["1.2"]); H.append(evidence(B))
    sub("g1-7", T["1.7"]); H.append(law_table(B, group_rows(lay, "1.7")))
    # 2 scores
    sec("s2", S["2"]); H.append(scale())
    sub("g2-1", T["2.1"]); H.append(per_cell(B))
    for g in ("2.2", "2.3", "2.4", "2.5", "2.6"):
        sub("g" + g.replace(".", "-"), T[g]); H.append(law_table(B, group_rows(lay, g)))
    # 3 where
    sec("s3", S["3"]); sub("g3-1", T["3.1"]); H.append(law_table(B, group_rows(lay, "3.1")))
    sub("g3-2", T["3.2"]); H.append(reg_html)
    sub("g3-3", T["3.3"]); H.append(law_table(B, group_rows(lay, "3.3")) + "<p class='note'>The mitotic clock (the 163 epiTOC2 CpGs, Teschendorff 2020) is a set of promoter CpGs every cell keeps unmethylated; each stem-cell division leaves strays there that are never removed, so the gain at these sites records the tissue's cumulative divisions (it rises with age and is raised in cancer and precancerous tissue). Copy timing compares DNA copied late in each division with DNA copied early; dividing cells lose more marks in late-copied DNA.</p>")
    # 4 sphere
    sec("s4", S["4"]); H.append(law_table(B, group_rows(lay, "4.1")))
    # 5 quality and calibration
    sec("s5", S["5"])
    for g in ("5.1", "5.2"): sub("g" + g.replace(".", "-"), T[g]); H.append(law_table(B, group_rows(lay, g)))
    sub("g5-3", T["5.3"]); H.append(calibration(B)); sub("g5-4", T["5.4"]); H.append(noise(B))
    # 6 fragments
    sec("s6", S["6"]); fc = B.get("fragment_channel") or {}
    H.append(law_table(B, [r for r in lay["rows"] if r["group"] == "6.1" and r["kind"] == "reading"]) if fc and RH._status(fc)[0] is None else
             f"<p class='na'>Not assessed on this input: {E((fc.get('reason') if isinstance(fc, dict) else '') or 'the fragment readings need aligned reads with fragment ends (a BAM)')}</p>")
    return "".join(H), toc


CSS = """.t{border-collapse:collapse;margin:6px 0 14px;font-size:12.5px}.t th,.t td{border:1px solid #d5d9e2;padding:3px 6px;vertical-align:top;text-align:left}
.t th{background:#eef1f6}.ev td.for{background:#e4f4e6}.ev td.against{background:#fbe3df}.ev td.na{color:#889}.in{color:#1d7a35}.out{color:#b3261e}
.na{color:#778}.note{font-size:12px;color:#445}.scale{background:#f6f7fb;border-left:4px solid #1f3a5f;padding:8px 10px;margin:8px 0;font-size:12.5px}"""
