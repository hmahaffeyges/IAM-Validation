#!/usr/bin/env python3
"""THE LAW SPHERE'S INPUT LAYERS (build 2026-12-11, information-sphere branch). Instrument database rows V01, V02, V04, V05 (V03, the
copy-timing lag layer, is NOT built: its lag is an assumed simulator value, neither derived nor measured; see the results note).

V01  dyad_triple       U, H, M per CpG pair from double-stranded (hairpin-linked) reads at held CpGs: shares with counting errors; beside them
                       (a) the independence expectation from the sample's own strand level, H_ind = 2 p (1 - p) (strands restored independently,
                       long form 1e.17), and (b) the law's expectation at the law's per-call loss q, q(1 - q)^2 = T eps(x, L) (EPS_DOMAIN,
                       EPS_LAB): M = (1 - q)^2, H = 2 q (1 - q), U = q^2. The long form's 2 eps (1 - eps) at the per-site eps is printed
                       beside it (the two differ by the per-call relation; flagged for the author). Needs hairpin data: ordinary paired-end
                       bisulfite reads carry ONE strand of a molecule, so the reading is NOT_AVAILABLE on them.
V02  restore_balance   by region: the restore balance Q = (1 + lost/held)/3 read from the region's held losses (per-call loss q_obs at held
                       CpGs; site error eps = q(1 - q)^2 / T, the laboratory term divided out), against the law's Q at the region's own
                       looseness and loose share (EPS_DOMAIN), and the sudden point KOIDE_SUDDEN = 2/3 (one restore per loss, the coin flip).
                       Also the effective push: the X with ODDS_OF_PUSH(X) = the region's held-to-lost odds, in coins (COINS_OF_PUSH); the law
                       pays 2M at the reference point. Q above the law's is MORE writing toward the full surface, never 'lost fidelity'.
V04  coin_by_type      M = DG_ATP(type)/(N_A k_B T) and every law value at that coin, from the law module's law(DG_ATP=...), for a cell type
                       with a MEASURED in-cell ATP free energy; every other type takes the law's M, flagged. No table is carried: measured
                       values enter through IAM-Web as law-module inputs (attribute DG_ATP_BY_TYPE when present). An input layer, printed
                       beside the readings; no score is moved by it (as a source of each type's own level it was not met alone).
V05  donor_pressure    the methyl donor's own ratio SAM/SAH as a free energy, ln(SAM/SAH) kT, in coins (/M) and as a share of the work per
                       restore W = 2M. MEASURED by role (an input, not derived); no table is carried (DONOR_RATIO_BY_TISSUE when present).
"""
import math
import numpy as np

K_COVER = 2


def _r(v, n=6):
    return None if v is None else round(float(v), n)


# ---------------------------------------------------------------- V01
def dyad_triple(nM, nH, nU, x=None, L=None, eps_law=None):
    """nM, nH, nU: pairs with both strands marked, one, none, at held CpGs (arrays per site or totals). x: looseness per site (or one value)
    and L the sample's loose share for the law's expectation; eps_law overrides with a given per-site held error (tests)."""
    import stage_law_constants as LC, stage_law_sphere as LS
    nM, nH, nU = (np.asarray(v, float) for v in (nM, nH, nU)); tot = float(nM.sum() + nH.sum() + nU.sum())
    if tot == 0: return dict(status="NOT_AVAILABLE", reason="no double-stranded pairs at held CpGs (needs hairpin-linked reads)")
    sh = dict(M=float(nM.sum()) / tot, H=float(nH.sum()) / tot, U=float(nU.sum()) / tot); se = {k: math.sqrt(v * (1 - v) / tot) for k, v in sh.items()}
    p = (2 * nU.sum() + nH.sum()) / (2 * tot)                                      # the sample's own strand loss share
    H_ind = 2 * p * (1 - p); r_ind = sh["H"] / H_ind if H_ind > 0 else None
    r_se = se["H"] / H_ind if H_ind > 0 else None
    out = dict(name="dyad triple at held CpGs: none, half, both strands marked", status="OK", pairs=int(tot), shares={k: _r(v) for k, v in sh.items()},
               shares_se={k: _r(v) for k, v in se.items()}, strand_loss=_r(p), H_independent=_r(H_ind), H_over_independent=_r(r_ind), H_over_independent_se=_r(r_se),
               coupling_state=("within counting (k = 2)" if abs(r_ind - 1) <= K_COVER * r_se else ("coupled (fewer half pairs)" if r_ind < 1 else "anticoupled (more half pairs)")) if r_ind else None)
    if eps_law is None and x is not None and L is not None:
        eps_law = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(np.asarray(x, float), L)), float)
    if eps_law is not None:
        e = np.atleast_1d(np.asarray(eps_law, float)); q = np.asarray(LS.loss_of_eps(e), float)
        wts = (nM + nH + nU) if np.ndim(nM) and len(np.atleast_1d(nM)) == len(q) else np.ones(len(q))
        law = dict(M=float(np.average((1 - q) ** 2, weights=wts)), H=float(np.average(2 * q * (1 - q), weights=wts)), U=float(np.average(q * q, weights=wts)))
        out["law"] = dict(shares={k: _r(v) for k, v in law.items()}, H_long_form_per_site=_r(float(np.average(2 * e * (1 - e), weights=wts))),
                          z={k: _r((sh[k] - law[k]) / max(se[k], 1e-12), 3) for k in law},
                          rule="per-call loss q with q(1 - q)^2 = T eps(x, L), strands independent; the long form's 2 eps (1 - eps) at the per-site eps printed beside")
        f = np.array([law["U"], law["H"], law["M"]]); fo = np.array([sh["U"], sh["H"], sh["M"]])
        out["three_state_measure"] = dict(observed=_r(1 / np.sqrt(fo).sum() ** 2), law=_r(1 / np.sqrt(f).sum() ** 2), rule="1/(sum sqrt f)^2 over (U, H, M)")
    return out


# ---------------------------------------------------------------- V02
def push_of_odds(odds, lo=1e-9, hi=None):
    """The push X (kicks) whose slow-write odds ODDS_OF_PUSH(X) equal `odds` (monotone; None below 1, the coin flip)."""
    import stage_law_constants as LC
    if odds is None or not np.isfinite(odds) or odds <= 1.0: return None
    w_law = float(LC.W)   # search bracket only (no physics)
    hi = hi or 4 * w_law + 4 * odds
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if LC.ODDS_OF_PUSH(mid) < odds: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def restore_balance(regions, L, term=None):
    """regions: {name: dict(losses, calls, x)} at held CpGs (x the region's mean domain looseness); L the sample's loose share. term: the
    laboratory term (default the law module's ATLAS_TERM_LAW). Returns each region's restore balance against the law's and the sudden point."""
    import stage_law_constants as LC
    T = float(LC.ATLAS_TERM_LAW if term is None else term); out = {}
    for name, g in regions.items():
        k, n, x = float(g["losses"]), float(g["calls"]), float(g["x"])
        if n <= 0 or k <= 0: out[name] = dict(status="NOT_ASSESSABLE", reason="no held losses counted"); continue
        q = k / n; eps = float(LC.PER_CALL_LOSS(q)) / T; Q = (1 + eps / (1 - eps)) / 3
        dQ = (1 / (3 * (1 - eps) ** 2)) * ((1 - q) * (1 - 3 * q) / T) * math.sqrt(q * (1 - q) / n)
        el = float(LC.EPS_DOMAIN(x, L)); Ql = (1 + el / (1 - el)) / 3; z = (Q - Ql) / dQ
        X = push_of_odds((1 - eps) / eps); Xl = push_of_odds((1 - el) / el)
        out[name] = dict(status="OK", calls=int(n), per_call_loss=_r(q), eps=_r(eps), Q=_r(Q), Q_se=_r(dQ), Q_law=_r(Ql), Q_sudden=_r(LC.KOIDE_SUDDEN), z=_r(z, 3),
                         state="within counting (k = 2)" if abs(z) <= K_COVER else ("exceedance above (toward the sudden point)" if z > 0 else "exceedance below"),
                         push_coins=_r(LC.COINS_OF_PUSH(X)) if X else None, push_coins_law=_r(LC.COINS_OF_PUSH(Xl)) if Xl else None)
    return dict(name="restore balance by region (suddenness): Q = (1 + lost/held)/3 against the law's at the region's looseness and the sudden point 2/3",
                status="OK", loose_share=_r(L, 5), laboratory_term=T, regions=out)


# ---------------------------------------------------------------- V04
def coin_by_type(cells, table=None):
    """table {cell: dict(dg=J/mol, lo=, hi=, source=)} of MEASURED in-cell ATP free energies; default the law module's DG_ATP_BY_TYPE when
    IAM-Web carries it, else none. Every law value at each type's own coin from the law module's law()."""
    import stage_law_constants as LC
    table = table if table is not None else (getattr(LC, "DG_ATP_BY_TYPE", None) or {}); out = {}
    for c in cells:
        t = table.get(c)
        if t is None:
            out[c] = dict(M=_r(LC.M, 6), E_HOLD=_r(LC.E_HOLD, 6), EPS_LAW=_r(LC.EPS_LAW, 6), flagged="no measured coin for this cell type: the law's M"); continue
        L = LC.law(DG_ATP=float(t["dg"])); band = [LC.law(DG_ATP=float(t[k]))["M"] for k in ("lo", "hi") if t.get(k) is not None]
        out[c] = dict(M=_r(L["M"], 6), M_band=[_r(v, 4) for v in band] or None, E_HOLD=_r(L["E_HOLD"], 6), EPS_LAW=_r(L["EPS_LAW"], 6), dg=float(t["dg"]), source=t.get("source"), flagged=None)
    return dict(name="coin size by cell type (in-cell ATP free energy per type; input layer, not applied to any score)", status="OK", cells=out,
                measured_types=sum(v["flagged"] is None for v in out.values()))


# ---------------------------------------------------------------- V05
def donor_pressure(ratio, ratio_se=None):
    """The methyl donor's ratio SAM/SAH as a free energy beside the two coins per restore. MEASURED (by role): an input, not derived."""
    import stage_law_constants as LC
    if ratio is None or ratio <= 0: return dict(status="NOT_AVAILABLE", reason="no measured SAM/SAH ratio for this tissue")
    e = math.log(ratio); se = (ratio_se / ratio) if ratio_se else None
    w_restore = float(LC.W)   # the paid hold of one restore (two coins), from the law module
    return dict(name="methyl-donor pressure ln(SAM/SAH) beside the work per restore", status="OK", basis="MEASURED (input)", ratio=float(ratio),
                kT=_r(e), kT_se=_r(se), coins=_r(LC.COINS_OF_PUSH(e)), share_of_work_per_restore=_r(e / w_restore),
                rule="ln(SAM/SAH) kT is the donor ratio's own free-energy term; W = 2M kicks per restore (one SAM, two ATP coins); printed beside, not applied")
