"""Stage: THE LAW FINGERPRINT OF EACH FOUND CELL (IAMCell readings: law fingerprint per library, and the cell-type consistency check;
wiring 2026-12-10, family Fingerprints; evidence F683). Identify by the address, score by the performance: the Deconvolver names each
cell; stage_percell_law scores it on IAM's Law at its unique runs; this stage asks whether the cell's own law numbers sit where its
atlas cell type's law numbers sit.

THE TYPE'S POINT (measured by role: identity). Every atlas v3 library was read on the law by the chain's own stage functions
(tier0/lawprint_libraries.csv: per library the held reading on the law, ln D read through l* = 1/e, n_h, n_b, kappa, L). A type's
point is the median over its libraries that the atlas uses (use = 1 in tier0/libraries.csv) at purity >= 0.85 (rule K18, F663; libraries
below it, or without a purity, are left out and named; wiring 2026-12-11). Both files are read through the atlas
manifest (stage_iamcell_atlas.tier0); nothing is read from an older table.

THE CELL'S FOUR LAW NUMBERS, from its scores at its unique runs (every piece from the law module, stage_law_constants):
  held error at l*      eps* = A x EPS_DOMAIN(L_STAR, L)      (the cell's held score carried to l* = 1/e, laboratory term removed)
  E_hold read (kT)      E_OF_EPS(eps*)                        (the reference point reads E_HOLD)
  phi read              PHI_OF_ODDS((1 - eps*)/eps*)          (the reference point reads PHI)
  l* read               LSTAR_OF_E0(E_hold read - N_HELD(L), L) (the reference point reads L_STAR)
  ln D read at l*       LND_DOMAIN(L_STAR, L, kappa) + [E_OF_EPS(q - meter) - E_OF_EPS(q_law)]  (two-state odds of the stray level)
  The library side uses the same functions on its own A_control_free and its own ln D (already read through l*). E_hold, phi and l*
  are one held number shown three ways; the check uses two independent axes, ln A (held) and ln D (bare).
THE CHECK (per axis, positive = right of the type's point = more writing):
  held  h = ln A_cell - ln A_type;   bare  b = lnD_type - lnD_cell
  half-width = OPERATING_HALFWIDTH(se, W) (k = 2), se = the cell's metering error combined with the type point's counting error,
  W = the law module's person-to-person width (SD_PERSON_LN_HELD, SD_PERSON_LND_BARE; measured by role, one number for every type).
  distance = departure / half-width; inside the type's operating range when |distance| <= 1; beyond it, an exceedance (re-check, never a
  diagnosis). No control-sample mean, no per-type spread from a cohort, no fitted line.
NAMED BY THE LAW (the second naming channel): every atlas type's point at the same two axes; the types whose points hold the cell
inside the range on both axes, and the nearest types by the joint distance. A list, never a call: F683 names the exact type 46 %
of the time from eight readings; a cell in a mixture carries two.
"""
import os, csv, json, hashlib, numpy as np
import stage_law_constants as LC
import stage_iamcell_atlas as V3

LABEL = "law fingerprint of each found cell (cell-type consistency check)"
COSMOLOGY = ("beside it in cosmology: the spectral consistency check of a separated component (Planck Collaboration 2016, A&A 594, A10); "
             "naming by the law's numbers as template matching of a source's colours (Bolzonella, Miralles and Pello 2000, A&A 363, 476)")
NEAREST = 5   # how many nearest types are listed (a display length, not physics)


def _f(v):
    try:
        v = float(v); return v if np.isfinite(v) else None
    except (TypeError, ValueError): return None


def _held_numbers(A, L):
    """E_hold read, phi read and l* read from a held score A (reading / the law) at loose share L; every piece a law-module function."""
    if A is None or A <= 0 or L is None or not (0 <= L < 1): return None
    e_star = float(LC.EPS_DOMAIN(LC.L_STAR, L))          # the law's held error at l* (IAM-Web eq:EPS_DOMAIN)
    eps = A * e_star
    if not (0 < eps < 1): return None
    E = float(LC.E_OF_EPS(eps))                          # IAM-Web eq:E_OF_EPS
    phi = float(LC.PHI_OF_ODDS((1 - eps) / eps))         # IAM-Web eq:PHI_OF_ODDS
    lstar = float(LC.LSTAR_OF_E0(E - float(LC.N_HELD(L)), L))   # IAM-Web eq:LSTAR_OF_E0, eq:N_HELD
    return dict(eps_at_lstar=eps, E_hold_read_kT=E, phi_read=phi, l_star_read=lstar)


TABLE = "lawprint_libraries.csv"   # the published atlas v3 table: each library read over its whole layout


def type_points(r=None, table=TABLE):
    """Each atlas type's law fingerprint point from tier0/<table> (default lawprint_libraries.csv), libraries with use = 1 in
    tier0/libraries.csv (both through the atlas v3 manifest). A table with the same columns (gsm, cell, A_control_free, lnD,
    lnD_counting_se, L, kappa) read at another site set can be named instead. Returns {status, types: {cell: point}, source}."""
    if V3.root(r) is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    p_lp = V3.tier0(table, r=r); p_lb = V3.tier0("libraries.csv", r=r)
    import pandas as pd, stage_atlas_layers as AL   # rule K18 (F663; wiring 2026-12-11): a type's point is a coefficient read across its libraries
    kept, purity = AL.purity_rule(r, table=pd.read_csv(p_lb, dtype={"gsm": str}))
    use = {str(g): True for g in kept["gsm"]}
    by = {}; dropped = []
    with open(p_lp, newline="") as f:
        for row in csv.DictReader(f):
            g = row["gsm"]
            if not use.get(g, False): dropped.append(g); continue
            A, lnD = _f(row.get("A_control_free")), _f(row.get("lnD"))
            if A is None or A <= 0 or lnD is None: dropped.append(g); continue
            by.setdefault(row["cell"], []).append(dict(gsm=g, lnA=float(np.log(A)), lnD=lnD, se_lnD=_f(row.get("lnD_counting_se")) or 0.0,
                                                       L=_f(row.get("L")), kappa=_f(row.get("kappa"))))
    T = {}
    for c, rows in by.items():
        n = len(rows); lnA = float(np.median([x["lnA"] for x in rows])); lnD = float(np.median([x["lnD"] for x in rows]))
        Ls = [x["L"] for x in rows if x["L"] is not None]; L = float(np.median(Ls)) if Ls else None
        se_lnD = float(np.median([x["se_lnD"] for x in rows]) / np.sqrt(n))
        pt = dict(libraries=n, gsm=[x["gsm"] for x in rows], lnA=lnA, A=float(np.exp(lnA)), lnD_at_lstar=lnD, se_lnD=se_lnD, se_lnA=0.0, L=L,
                  kappa=(float(np.median([x["kappa"] for x in rows if x["kappa"] is not None])) if any(x["kappa"] is not None for x in rows) else None))
        hn = _held_numbers(pt["A"], L)
        if hn: pt.update({k: v for k, v in hn.items() if k != "eps_at_lstar"})
        T[c] = pt
    sha = hashlib.sha256(open(p_lp, "rb").read()).hexdigest()[:16]
    site_set = ("each library over its whole layout; the found cell is read at its unique runs" if table == TABLE else "as named by the table " + table)
    return dict(status="OK", types=T, source=dict(file="tier0/" + table + " (atlas v3, manifest-checked)", sha256_16=sha, site_set=site_set,
                libraries_used=int(sum(len(v) for v in by.values())), libraries_not_used=len(dropped), types=len(T),
                rule=f"libraries with use = 1 in tier0/libraries.csv at purity >= {AL.PURITY_MIN} where the table lists purity (rule K18); a type's point is the median of its libraries", purity_rule=purity,
                basis="measured by role (identity: each type's atlas libraries read on the law by the chain's own stage functions)"))


def cell_numbers(row):
    """The found cell's law numbers from its stage_percell_law row (held and bare at its unique runs)."""
    P = row.get("params") or {}; L, k = _f(P.get("L")), _f(P.get("kappa")); out = dict(L=L, kappa=k, kappa_source=P.get("source"))
    h = row.get("held") or {}; b = row.get("bare") or {}
    if h.get("status") == "OK" and _f(h.get("A_cell")) and h["A_cell"] > 0:
        A = float(h["A_cell"]); out.update(A=A, lnA=float(np.log(A)), se_lnA=(float(h["A_se"]) / A if _f(h.get("A_se")) is not None else None))
        hn = _held_numbers(A, L)
        if hn: out.update({k_: v for k_, v in hn.items() if k_ != "eps_at_lstar"})
    if b.get("status") == "OK" and L is not None and k is not None:
        q = _f(b.get("q_cell")); m = _f(b.get("meter")) or 0.0; ql = _f(b.get("q_law")); se = _f(b.get("se"))
        if q is not None and ql is not None and 0 < q - m < 1 and 0 < ql < 1:
            qq = q - m
            base = float(LC.LND_DOMAIN(LC.L_STAR, L, k))                     # the law's ln D at l* for this layout (IAM-Web eq:LND_DOMAIN)
            shift = float(LC.E_OF_EPS(qq)) - float(LC.E_OF_EPS(ql))           # two-state odds of the read stray level against the law's
            out.update(lnD_at_lstar=base + shift, lnD_law_at_lstar=base, se_lnD=(se / (qq * (1 - qq)) if se is not None else None))
    return out


def _axis(dep, se_cell, se_type, width):
    if dep is None or se_cell is None: return None
    se = float(np.sqrt(se_cell ** 2 + (se_type or 0.0) ** 2)); hw = float(LC.OPERATING_HALFWIDTH(se, width))   # IAM-Web eq:OPERATING_HALFWIDTH
    d = dep / hw
    return dict(departure_ln=round(dep, 5), halfwidth_ln=round(hw, 5), distance=round(d, 4), se_ln=round(se, 5),
                state="inside the type's operating range" if abs(d) <= 1 else ("exceedance right of the type's point (more writing)" if d > 0 else "exceedance left of the type's point (less writing)"))


def compare(cn, tp):
    """The cell's numbers against one type point: per axis departure, half-width and distance (None where the axis is not read)."""
    held = _axis((cn["lnA"] - tp["lnA"]) if cn.get("lnA") is not None else None, cn.get("se_lnA"), tp.get("se_lnA"), LC.SD_PERSON_LN_HELD)
    bare = _axis((tp["lnD_at_lstar"] - cn["lnD_at_lstar"]) if cn.get("lnD_at_lstar") is not None else None, cn.get("se_lnD"), tp.get("se_lnD"), LC.SD_PERSON_LND_BARE)
    return held, bare


def _r(v, n=5): return None if v is None else round(float(v), n)


def attach(each_cell, r=None, points=None):
    """Adds 'law_fingerprint' to every scored cell of a stage_percell_law result and 'law_fingerprint_reference' to the result.
    Returns the result (changed in place)."""
    if not isinstance(each_cell, dict) or each_cell.get("status") != "OK": return each_cell
    TP = points or type_points(r)
    ref = dict(status=TP.get("status"), label=LABEL, cosmology=COSMOLOGY, reason=TP.get("reason"), source=TP.get("source"),
               widths=dict(held_ln=float(LC.SD_PERSON_LN_HELD), bare_lnD=float(LC.SD_PERSON_LND_BARE),
                           basis="the law module's person-to-person widths (measured by role, one number for every type); k = 2"),
               law_point=dict(E_hold_kT=float(LC.E_HOLD), phi=float(LC.PHI), l_star=float(LC.L_STAR), lnD_level=float(LC.LND_LEVEL)))
    each_cell["law_fingerprint_reference"] = ref
    if TP.get("status") != "OK": return each_cell
    T = TP["types"]; low = {c.strip().lower(): c for c in T}
    for c, row in (each_cell.get("cells") or {}).items():
        cn = cell_numbers(row)
        rec = dict(cell_reading={k: _r(v) if isinstance(v, (int, float)) else v for k, v in cn.items()})
        if cn.get("lnA") is None and cn.get("lnD_at_lstar") is None:
            rec.update(status="NOT_ASSESSABLE", reason="neither the held nor the bare score was read at the cell's unique runs"); row["law_fingerprint"] = rec; continue
        tc = low.get(str(c).strip().lower())
        if tc is not None:
            tp = T[tc]; held, bare = compare(cn, tp)
            rec["type_point"] = {k: (_r(v) if isinstance(v, float) else v) for k, v in tp.items()}
            rec["held"], rec["bare"] = held, bare
            axes = [a for a in (held, bare) if a is not None]
            rec["consistent_with_type"] = all(abs(a["distance"]) <= 1 for a in axes)
            rec["axes_read"] = [n for n, a in (("held", held), ("bare", bare)) if a is not None]
            rec["status"] = "OK" if len(axes) == 2 else "PARTIAL"
        else:
            rec.update(status="NOT_AVAILABLE", reason="no atlas library of this type was read on the law (tier0/lawprint_libraries.csv)")
        rank = []
        for t, tp in T.items():
            h, b = compare(cn, tp); ax = [a for a in (h, b) if a is not None]
            rank.append((float(np.sqrt(sum(a["distance"] ** 2 for a in ax))), t, all(abs(a["distance"]) <= 1 for a in ax)))
        rank.sort()
        rec["named_by_law"] = dict(nearest=[dict(cell=t, joint_distance=round(d, 4), inside=ins) for d, t, ins in rank[:NEAREST]],
                                   types_inside=[t for d, t, ins in rank if ins],
                                   assigned_rank=(1 + [t for _, t, _ in rank].index(tc)) if tc is not None else None, types_compared=len(rank))
        row["law_fingerprint"] = rec
    return each_cell
