"""Maintenance error rate on IAM's Law (control-free): a sample's firm sites' held error against IAM's Law, derived from M, at the sample's own map of loosely held territory.
Nothing fitted to biology. Each firm unit's expected held error is eps_law(x) = 1 / (1 + exp(E_law - Q_cell (1 - L) ln(x / l*))): E_law (the healthy
hold, the slow-write rule at x = 2M), Q_cell (the cell's Koide number) and l* = 1/e from M (law module); x the unit's counted domain looseness
(Law Sphere units within 60 on either side, the unit left out), L the sample's loose share from IAM-A's count. A_control_free = measured / expected,
read against its laboratory's term (the atlas laboratory's on this reading: ATLAS_TERM_LAW, measured by role, F653). Edit 370 (2026-12-08).
Input: the Law Sphere's per-unit counts, its reference units, the sample's loose share. Firm units: reference units with level >= 0.85 at
>= MIN_CALLS calls, pile-ups out.
"""
import numpy as np
import stage_law_sphere as LS

REACH = 60                                                  # Law Sphere units on either side
BINS = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001)
FIRM_LEVEL = 0.85
LABEL = "Maintenance error rate at methylated CpGs on IAM's Law, derived from M (control-free)"


def read(C, ref, loose_share):
    """A_control_free = the firm units' held error over the law's expectation from the sample's own loose territory."""
    if loose_share is None or not (0 < float(loose_share) < 1):
        return dict(status="NOT_RUN", label=LABEL, reason="needs the sample's PMD fraction from the molecule count")
    L = float(loose_share)
    held, unm, loose = (np.asarray(C[k], float) for k in ("held", "unm", "loose"))
    err, opp = np.asarray(C["err"], float), np.asarray(C["opp"], float)
    calls = np.asarray(C["calls_a"], float) + np.asarray(C["calls_b"], float); meth = np.asarray(C["meth_a"], float) + np.asarray(C["meth_b"], float)
    n = len(err); nm = held + unm + loose
    cl = np.concatenate([[0], np.cumsum(loose)]); cn = np.concatenate([[0], np.cumsum(nm)])
    lev = np.where(calls > 0, meth / np.maximum(calls, 1), np.nan); pile = LS.pileup_mask(calls)
    uT = ref["table"]["unit"].to_numpy(); u = uT[uT < n]
    fm = (calls[u] >= LS.MIN_CALLS) & (lev[u] >= FIRM_LEVEL) & ~pile[u] & (opp[u] > 0); u = u[fm]
    lo = np.maximum(u - REACH, 0); hi = np.minimum(u + REACH + 1, n)
    Ls = cl[hi] - cl[lo] - loose[u]; Ns = cn[hi] - cn[lo] - nm[u]; ok = Ns > 0
    u, x = u[ok], Ls[ok] / Ns[ok]; o, e = opp[u], err[u]
    x_counted = x; x, lam = LS.dilution_calibrate(x, Ns[ok])   # K14 (edit 379): depth dilution removed from the counted looseness
    if o.sum() <= 0: return dict(status="NOT_RUN", label=LABEL, reason="no firm units with held-error chances")
    bins, w_, pred_ = [], 0.0, 0.0
    for b0, b1 in zip(BINS[:-1], BINS[1:]):
        m = (x >= b0) & (x < b1); ob = float(o[m].sum())
        if ob <= 0: continue
        xm = float((o[m] * x[m]).sum() / ob); pb = float(eps_law(xm, L))
        bins.append(dict(bin=f"{b0}-{min(b1, 1)}", units=int(m.sum()), x_mean=round(xm, 6), held_err=float(e[m].sum() / ob), expected=round(float(pb), 6), opp=ob))
        w_ += ob; pred_ += ob * pb
    der = derived_level(bins, L)
    law = law_read(u, x, o, e, L)
    if law.get("status") != "OK" or not law.get("A_law"): return dict(status="NOT_RUN", label=LABEL, reason="no firm units in the derivation's looseness range")
    A = LC.A_CONTROL_FREE(law["A_law"], 1.0)   # the law module's function (IAM-Web eq:A_CONTROL_FREE); A_law already divides by the law's held error
    return dict(status="OK", label=LABEL, A_control_free=round(A, 4), A_raw=law["A_law"], atlas_term_law=LC.ATLAS_TERM_LAW, law=law, derived_level=der,
                loose_share=L, reach=REACH, firm_units=int(len(u)), bins=bins, dilution=dict(reliability_lambda=round(lam, 4), x_counted_mean=round(float(np.mean(x_counted)), 6), note="K14: counted looseness regression-calibrated for depth (Part M)"),
                note="read against the atlas laboratory's term; a sample from another laboratory carries its own term")


# derived_level: the sample's own intercept read through the derived form E_hold = E_law - Q_cell (1 - L) ln(l_dom / l*), every term from M
# (l* = 1/e DERIVED 2026-12-07, F532, F593); reported with its distance from 1/e. Reach 60 units, x 0.05-0.30 as in the derivation.
import stage_law_constants as LC   # IAM's Law from M (generated from IAM's derivation record; CHAINAUDIT 2026-12-06)
E_LAW = LC.E_HOLD; Q_CELL = LC.Q_CELL   # from the law module (IAM-Web eq:E_HOLD, eq:Q_CELL)
L_STAR = LC.L_STAR   # edit 364: l* = 1/e DERIVED (author 2026-12-07), from the law module (IAM-Web eq:L_STAR)
def derived_level(bins, L):
    """The sample's own intercept on the derived healthy-level law, and its residual from the derived l* = 1/e (each sample's own intercept reported beside it)."""
    n = float(LC.N_HELD(float(L)))   # the law module's function (IAM-Web eq:N_HELD)
    use = [b for b in bins if 0.05 <= b["x_mean"] <= 0.30 and 0 < b["held_err"] < 1]
    if n <= 0.02 or not use: return dict(status="NOT_RUN", reason="too loose a cell (n = Q_cell (1 - L) near 0) or no neighbourhood bins in 0.05-0.30")
    w = np.array([b["opp"] for b in use]); E0s = np.array([LC.E_OF_EPS(b["held_err"]) + n * np.log(b["x_mean"]) for b in use])
    E0 = float((w * E0s).sum() / w.sum()); l_star = float(LC.LSTAR_OF_E0(E0, float(L)))   # IAM-Web eq:LSTAR_OF_E0
    return dict(status="OK", label="each cell type's reference level from IAM's Law (the held energy and the Koide number from M, the fall with the held share); the intercept read from this sample, not imposed",
                E_law=round(E_LAW, 4), Q_cell=round(Q_CELL, 5), n=round(n, 5), E0=round(E0, 4), l_star=round(l_star, 4),
                residual_from_l_star_kT=round(E0 - float(LC.E_DOMAIN(1.0, float(L))), 4), l_star_basis="l* = 1/e, the looseness term's stationary point (derived 2026-12-07)",
                bins_used=len(use), note="on the sample's raw scale; a laboratory's term (its law reading) moves l*: the atlas laboratory reads ~1/4 raw")


# ---- edit 370 (2026-12-08; register ### ALAW plan): the control-free reading on the DERIVED law (the only reading). Each firm unit's expected held error from IAM's Law alone:
#   eps_law(x) = 1 / (1 + exp(E_law - Q_cell (1 - L) ln(x / l*))),
# E_law, Q_cell and l* = 1/e from M (law module), x the unit's counted domain looseness (reach 60), L the sample's loose share. Nothing fitted.
# Primary: firm units with x in the derivation's tested range 0.05-0.30; all firm units reported beside it. Read on the laboratory's raw scale:
# a laboratory's term (its law reading) is reported, not divided out.
X_RANGE = (0.05, 0.30)
def eps_law(x, L):
    """The law's held error at domain looseness x in a cell of loose share L: IAM-Web eq:EPS_DOMAIN through the law module (nothing typed here)."""
    return LC.EPS_DOMAIN(np.clip(np.asarray(x, float), 1e-4, 1.0), float(L))

def law_read(u, x, o, e, L):
    """A_law = measured held error / IAM's Law's expected held error, opportunity-weighted, at the sample's own domain looseness and loose share."""
    if len(u) == 0 or o.sum() <= 0: return dict(status="NOT_RUN", reason="no firm units")
    pe = eps_law(x, L); out = dict(status="OK", label="raw laboratory scale",
                                    n=round(LC.N_HELD(float(L)), 5), l_star=round(float(L_STAR), 5), x_range=list(X_RANGE))
    for nm, m in (("A_law", (x >= X_RANGE[0]) & (x <= X_RANGE[1])), ("A_law_all_units", np.ones(len(x), bool))):
        ob = float(o[m].sum())
        if ob <= 0: out[nm] = None; continue
        meas = float(e[m].sum() / ob); exp_ = float((o[m] * pe[m]).sum() / ob)
        out[nm] = round(meas / exp_, 4); out[nm + "_measured"] = round(meas, 6); out[nm + "_expected"] = round(exp_, 6); out[nm + "_units"] = int(m.sum())
    return out
