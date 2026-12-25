#!/usr/bin/env python3
"""THE LAW SPHERE'S INPUT LAYERS (build 2026-12-11, information-sphere branch). Instrument database rows V01-V05 (V03, the
copy-timing lag layer, built 2026-12-12: its restore time is read from the sample's own nascent-strand time course, none is assumed).

V01  dyad_triple       U, H, M per CpG pair from double-stranded (hairpin-linked) reads at held CpGs: shares with counting errors; beside them
                       (a) the independence expectation from the sample's own strand level, H_ind = 2 p (1 - p) (strands restored independently,
                       long form 1e.17), and (b) the law's expectation at the law's per-call loss q, q = T eps(x, L) (EPS_DOMAIN,
                       EPS_LAB): M = (1 - q)^2, H = 2 q (1 - q), U = q^2. The long form's 2 eps (1 - eps) at the per-site eps is printed
                       beside it (the two differ by the per-call relation; flagged for the author). Needs hairpin data: ordinary paired-end
                       bisulfite reads carry ONE strand of a molecule, so the reading is NOT_AVAILABLE on them.
V02  restore_balance   by region: the restore balance Q = (1 + lost/held)/3 read from the region's held losses (per-call loss q_obs at held
                       CpGs; site error eps = q / T, the per-site held error with the laboratory term divided out), against the law's Q at the region's own
                       looseness and loose share (EPS_DOMAIN), and the sudden point BALANCE_AT_COIN_FLIP = 2/3 (one restore per loss, the coin flip).
                       Also the effective push: the X with ODDS_OF_PUSH(X) = the region's held-to-lost odds, in ATP equivalents (COINS_OF_PUSH); the law
                       pays 2M at the reference point. Q above the law's is MORE writing toward the full surface, never 'lost fidelity'.
V04  coin_by_type      M = DG_ATP(type)/(N_A k_B T) and every law value at that ATP free energy, from the law module's law(DG_ATP=...), for a cell type
                       with a MEASURED in-cell ATP free energy; every other type takes the law's M, flagged. No table is carried: measured
                       values enter through IAM-Web as law-module inputs (attribute DG_ATP_BY_TYPE when present). An input layer, printed
                       beside the readings; no score is moved by it (as a source of each type's own level it was not met alone).
V03  copy_lag          the restore time tau of the nascent strand at held CpGs from a pulse-labelled time course (Repli-BS-like counts at
                       known hours after the copy), by maximum likelihood with the mature level fixed on the law (1 - q per CpG, q the law's
                       per-site loss loss_of_eps(EPS_LAB(EPS_DOMAIN(x, L)))); the late plateau against the law's; with a MEASURED cell-cycle
                       time, the lag's share of held loss in a dividing population (lag_loss). An input layer: no score is moved by it.
V05  donor_pressure    the methyl donor's own ratio SAM/SAH as a free energy, ln(SAM/SAH) kT, in ATP equivalents (/M) and as a share of the work per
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
                          rule="per-call loss q = T eps (the per-site held error)(x, L), strands independent; the long form's 2 eps (1 - eps) at the per-site eps printed beside")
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
        out[name] = dict(status="OK", calls=int(n), per_call_loss=_r(q), eps=_r(eps), Q=_r(Q), Q_se=_r(dQ), Q_law=_r(Ql), Q_sudden=_r(LC.BALANCE_AT_COIN_FLIP), z=_r(z, 3),
                         state="within counting (k = 2)" if abs(z) <= K_COVER else ("exceedance above (toward the sudden point)" if z > 0 else "exceedance below"),
                         push_coins=_r(LC.COINS_OF_PUSH(X)) if X else None, push_coins_law=_r(LC.COINS_OF_PUSH(Xl)) if Xl else None)
    return dict(name="restore balance by region (suddenness): Q = (1 + lost/held)/3 against the law's at the region's looseness and the sudden point 2/3",
                status="OK", loose_share=_r(L, 5), laboratory_term=T, regions=out)


# ---------------------------------------------------------------- V04
def coin_by_type(cells, table=None):
    """table {cell: dict(dg=J/mol, lo=, hi=, source=)} of MEASURED in-cell ATP free energies; default the law module's DG_ATP_BY_TYPE when
    IAM-Web carries it, else none. Every law value at each type's own ATP free energy from the law module's law()."""
    import stage_law_constants as LC
    table = table if table is not None else (getattr(LC, "DG_ATP_BY_TYPE", None) or {}); out = {}
    for c in cells:
        t = table.get(c)
        if t is None:
            out[c] = dict(M=_r(LC.M, 6), E_HOLD=_r(LC.E_HOLD, 6), EPS_LAW=_r(LC.EPS_LAW, 6), flagged="no measured ATP for this cell type: the law's M"); continue
        L = LC.law(DG_ATP=float(t["dg"])); band = [LC.law(DG_ATP=float(t[k]))["M"] for k in ("lo", "hi") if t.get(k) is not None]
        out[c] = dict(M=_r(L["M"], 6), M_band=[_r(v, 4) for v in band] or None, E_HOLD=_r(L["E_HOLD"], 6), EPS_LAW=_r(L["EPS_LAW"], 6), dg=float(t["dg"]), source=t.get("source"), flagged=None)
    return dict(name="ATP free energy by cell type (in-cell ATP free energy per type; input layer, not applied to any score)", status="OK", cells=out,
                measured_types=sum(v["flagged"] is None for v in out.values()))


# ---------------------------------------------------------------- V05
def donor_pressure(ratio, ratio_se=None):
    """The methyl donor's ratio SAM/SAH as a free energy beside the two ATP equivalents per restore. MEASURED (by role): an input, not derived."""
    import stage_law_constants as LC
    if ratio is None or ratio <= 0: return dict(status="NOT_AVAILABLE", reason="no measured SAM/SAH ratio for this tissue")
    e = math.log(ratio); se = (ratio_se / ratio) if ratio_se else None
    w_restore = float(LC.W)   # the paid hold of one restore (two ATP equivalents), from the law module
    return dict(name="methyl-donor pressure ln(SAM/SAH) beside the work per restore", status="OK", basis="MEASURED (input)", ratio=float(ratio),
                kT=_r(e), kT_se=_r(se), coins=_r(LC.COINS_OF_PUSH(e)), share_of_work_per_restore=_r(e / w_restore),
                rule="ln(SAM/SAH) kT is the donor ratio's own free-energy term; W = 2M kicks per restore (one SAM, two ATP equivalents); printed beside, not applied")


# ---------------------------------------------------------------- V03 (build 2026-12-12, tag WIRE_ROWS)
def _lag_curve(t, P, tau):
    """The nascent strand's marked share t hours after its copy: P (1 - exp(-t / tau)), P the law's mature per-call level."""
    return P * (1.0 - np.exp(-np.asarray(t, float) / tau))


def _lag_fit(t, m, n, P):
    """Maximum-likelihood restore time tau (hours) of binomial counts m of n at times t under the curve with the plateau P fixed; its standard
    error from the expected information. Returns (tau, se) or (None, None) when the counts do not bound it."""
    from scipy.optimize import minimize_scalar
    t, m, n = (np.asarray(v, float) for v in (t, m, n)); pos = t[t > 0]
    if len(pos) < 2 or n.sum() <= 0: return None, None
    def nll(lt):
        p = np.clip(_lag_curve(t, P, math.exp(lt)), 1e-12, 1 - 1e-12); return -float(np.sum(m * np.log(p) + (n - m) * np.log1p(-p)))
    lo, hi = math.log(pos.min() / 100.0), math.log(pos.max() * 100.0)
    r = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    tau = math.exp(r.x)
    if r.x - lo < 1e-6 or hi - r.x < 1e-6: return None, None   # at the search edge: the time points do not bound the restore time
    p = np.clip(_lag_curve(t, P, tau), 1e-12, 1 - 1e-12); dp = -P * np.exp(-t / tau) * t / tau ** 2
    info = float(np.sum(n * dp ** 2 / (p * (1 - p))))
    return tau, (1.0 / math.sqrt(info) if info > 0 else None)


def lag_loss(P, tau, cycle_hours):
    """The time-averaged unrestored share of all strands in a dividing population: half the strands are new after each copy (semi-conservative
    copying) and each new strand is restored along the measured curve; cells sit uniformly in time since their last copy over one cycle:
        u = (1/2) (1/T_c) integral_0^T_c P exp(-t / tau) dt = (1/2) P (tau / T_c) (1 - exp(-T_c / tau)).
    No division (cycle_hours None or not positive): u = 0."""
    if cycle_hours is None or not np.isfinite(cycle_hours) or cycle_hours <= 0: return 0.0
    return 0.5 * P * (tau / cycle_hours) * (1.0 - math.exp(-cycle_hours / tau))


def copy_lag(times, meth, calls, x=None, L=None, eps_law=None, weights=None, cycle_hours=None, cycle_hours_se=None):
    """V03, the copy-timing lag layer. Nascent-strand counts at held CpGs at times after the copy (hours; a pulse-labelled time course such as
    Repli-BS): `meth` marked calls of `calls` per time point, pooled over the held CpGs read. The mature level is the LAW'S: the per-call level
    1 - q at each CpG, q = T eps(x, L) (EPS_DOMAIN, EPS_LAB; stage_law_sphere.loss_of_eps), averaged over the CpGs (weights). Only the
    restore time tau is read from the counts (maximum likelihood, plateau fixed on the law). No lag value is assumed and none is typed.
    Beside it: (a) the late plateau (time points at or beyond 5 tau) against the law's, as the losses' ratio (1 = the law; right of 1 = more
    loss than the law's mature level); (b) with a MEASURED cell-cycle time (an input, by role), the lag's share of held loss in a dividing
    population (lag_loss); without one, the share is not read (a cell that does not divide carries no lag loss).
    An input layer: printed beside the readings, it moves no score."""
    import stage_law_constants as LC, stage_law_sphere as LS
    t = np.asarray(times if times is not None else [], float); m = np.asarray(meth if meth is not None else [], float); n = np.asarray(calls if calls is not None else [], float)
    if len(t) == 0 or n.sum() <= 0:
        return dict(status="NOT_AVAILABLE", reason="no nascent-strand time course given (pulse-labelled reads at held CpGs at known times after the copy)")
    if not (len(t) == len(m) == len(n)): return dict(status="NOT_RUN", reason="times, marked calls and calls differ in length")
    if eps_law is None and x is not None and L is not None:
        eps_law = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(np.asarray(x, float), L)), float)
    if eps_law is None: return dict(status="NOT_RUN", reason="the law's mature level needs each held CpG's looseness x and the loose share L")
    e = np.atleast_1d(np.asarray(eps_law, float)); q = np.asarray(LS.loss_of_eps(e), float)
    w = np.ones(len(q)) if weights is None else np.asarray(weights, float)
    P = float(np.average(1.0 - q, weights=w)); q_law = 1.0 - P
    tau, se = _lag_fit(t, m, n, P)
    if tau is None: return dict(status="NOT_ASSESSABLE", reason="the time points do not bound the restore time (it lies outside 1/100 of the first to 100 x the last)",
                                mature_level_law=_r(P))
    out = dict(name="copy-timing lag: restore time of the nascent strand at held CpGs, on the law's mature level", status="OK", basis="MEASURED (the sample's own time course)",
               time_points=int(len(t)), calls=int(n.sum()), restore_time_hours=_r(tau), restore_time_hours_se=_r(se), mature_level_law=_r(P), mature_loss_law=_r(q_law),
               rule="marked share P (1 - exp(-t / tau)), P the law's per-call level at each CpG's looseness (EPS_DOMAIN, EPS_LAB, per-call relation); tau by maximum likelihood")
    late = t >= 5 * tau
    if late.any():
        p_l = _lag_curve(t[late], P, tau); exp_l = float(np.sum(n[late] * (1 - p_l))); obs_l = float(np.sum(n[late] - m[late]))
        sd_l = math.sqrt(float(np.sum(n[late] * p_l * (1 - p_l))))
        if exp_l > 0:
            r = obs_l / exp_l; rse = sd_l / exp_l
            out["late_plateau"] = dict(loss_ratio=_r(r), loss_ratio_se=_r(rse), time_points=int(late.sum()),
                                       state=("within counting (k = 2)" if abs(r - 1) <= K_COVER * rse else ("exceedance above (more loss than the law's mature level)" if r > 1 else "exceedance below")),
                                       rule="losses at time points t >= 5 tau over the law's expected losses on the read curve")
    else: out["late_plateau"] = dict(status="NOT_ASSESSABLE", reason="no time point at or beyond 5 restore times")
    if cycle_hours is None:
        out["lag_share"] = dict(status="NOT_READ", reason="no measured cell-cycle time (a cell that does not divide carries no lag loss)")
    else:
        u = lag_loss(P, tau, float(cycle_hours)); h = 1e-6 * tau
        du = (lag_loss(P, tau + h, float(cycle_hours)) - lag_loss(P, tau - h, float(cycle_hours))) / (2 * h)
        u_se = abs(du) * se if se else None
        if cycle_hours_se:
            hc = 1e-6 * float(cycle_hours); dc = (lag_loss(P, tau, float(cycle_hours) + hc) - lag_loss(P, tau, float(cycle_hours) - hc)) / (2 * hc)
            u_se = math.sqrt((u_se or 0.0) ** 2 + (dc * float(cycle_hours_se)) ** 2)
        share = u / (u + q_law) if (u + q_law) > 0 else None
        out["lag_share"] = dict(status="OK", cycle_hours=float(cycle_hours), cycle_hours_basis="MEASURED (input)", unrestored_share=_r(u), unrestored_share_se=_r(u_se),
                                share_of_held_loss=_r(share), rule="(1/2) P (tau / T_c) (1 - exp(-T_c / tau)) against the law's mature loss 1 - P")
    return out
