"""IAM's Law with the measured neighborhood law: the expected held error of a sample's firm sites from its own map of loosely held territory,
with no per-type healthy value (development; edit 347; the A8 integration program's shared stage).

The healthy hold is derived from M (the slow-write rule at x = 2M). Each cell type's own healthy level then follows from the cell's own map of
loosely held territory through two measured terms: a firm site's held error rises with the looseness of its neighborhood (here the molecules
within 60 Law Sphere units on either side, the unit itself left out), and the whole cell's loose share L shifts the curve. With the form
eps = e0 + b x^p, x the neighborhood's loose share of molecules, e0 and b each linear in ln L, the constants below were MEASURED ONCE on the
156 healthy libraries of the IAM Sequencing Atlas and fixed before any never-used library was read. On 30 never-used libraries of 17 types
the reading A_control_free = measured / expected collapsed the types (spread 0.62 of the single line's), sat at a median of 0.985, and one
band 0.87-1.12 held 22 of 24 (cortical neurons apart: their 5hmC reads as a mark); a second laboratory's cord-blood donors fell inside with
one laboratory term. The value is read against the atlas laboratory's term (1 by construction); a sample from another laboratory carries
that laboratory's own term. It is printed beside A and A_derived, never instead of them, until its chain tests pass and the author has seen them.

Input: the per-unit counts the Law Sphere already makes (stage_law_sphere.count_pat_units), the Law Sphere reference units, and the
sample's loose share from IAM-A's count. Firm units: Law Sphere reference units with level >= 0.85 at >= MIN_CALLS calls, pile-ups out.
"""
import numpy as np
import stage_law_sphere as LS

P = 0.8                                                     # the neighborhood law's power at domain scale (measured)
REACH = 60                                                  # Law Sphere units on either side
E0_A, E0_B = 0.03513191108765974, 0.005295430003102863      # e0 = E0_A + E0_B ln L (measured, 156 atlas libraries)
B_A, B_B = 0.027077341776375826, -0.017812407204185247      # b  = B_A + B_B ln L (measured, 156 atlas libraries)
BINS = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001)
FIRM_LEVEL = 0.85
BAND = (0.87, 1.12)                                         # the one healthy band of the never-used test (development)
LABEL = "development: IAM's Law with the measured neighborhood law, no per-type healthy value (atlas laboratory's term)"


def read(C, ref, loose_share):
    """A_control_free = the firm units' held error over the law's expectation from the sample's own loose territory."""
    if loose_share is None or not (0 < float(loose_share) < 1):
        return dict(status="NOT_RUN", label=LABEL, reason="needs the sample's loose share from IAM-A's count")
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
    if o.sum() <= 0: return dict(status="NOT_RUN", label=LABEL, reason="no firm units with held-error chances")
    e0 = E0_A + E0_B * np.log(L); b = B_A + B_B * np.log(L)
    bins, w_, pred_ = [], 0.0, 0.0
    for b0, b1 in zip(BINS[:-1], BINS[1:]):
        m = (x >= b0) & (x < b1); ob = float(o[m].sum())
        if ob <= 0: continue
        xm = float((o[m] * x[m]).sum() / ob); pb = e0 + b * xm ** P
        bins.append(dict(bin=f"{b0}-{min(b1, 1)}", units=int(m.sum()), x_mean=round(xm, 6), held_err=float(e[m].sum() / ob), expected=round(float(pb), 6), opp=ob))
        w_ += ob; pred_ += ob * pb
    expected = pred_ / w_; measured = float(e.sum() / o.sum()); A = measured / expected
    der = derived_level(bins, L)
    return dict(status="OK", label=LABEL, A_control_free=round(A, 4), measured_held_err=round(measured, 6), expected_held_err=round(expected, 6), derived_level=der,
                loose_share=L, e0=round(float(e0), 6), b=round(float(b), 6), p=P, reach=REACH, firm_units=int(len(u)), bins=bins,
                band=list(BAND), inside_band=bool(BAND[0] <= A <= BAND[1]),
                note="beside A and A_derived, never instead of them; read against the atlas laboratory's term; another laboratory carries its own term")


# ---- 2026-12-06 (author: 'confirm that the new derived A8 is added to ALL the instruments it needs to be'): A8 AS DERIVED, beside the measured-constant
# form above. A firm site's held energy E = ln((1 - eps)/eps) answers its domain's looseness l in one term, E = E_law - n ln(l / l*), with
#   E_law = ln((1 - eps_law)/eps_law), eps_law = 0.04454: the law's held error from M (the slow-write rule at x = 2M; DERIVED);
#   n = Q_cell (1 - L): Q_cell = (1 + lost/held)/3 = 0.34887 at held/lost = 21.45 (the cell's Koide number, DERIVED from M, met blind on 31 unread
#       libraries), falling with the cell's held share (1 - L) (DERIVED form, met blind);
#   l*: the domain looseness at which a firm site holds exactly E_law: MEASURED here, per sample, and reported; it is not imposed. Its level carries
#       a laboratory component (the atlas laboratory reads ~1/4 raw, ~0.37 on the law's scale); 1/e is a lead (post hoc), judged blind on a seventh
#       laboratory. The reading uses the neighbourhood bins above (reach 60 units), x between 0.05 and 0.30 as in the derivation's tests.
import stage_law_constants as LC   # IAM's Law from M (generated from IAM's derivation record; CHAINAUDIT 2026-12-06)
EPS_LAW_A8 = LC.EPS_LAW; HELD_OVER_LOST = LC.G_OVER_F
E_LAW = float(np.log((1 - EPS_LAW_A8) / EPS_LAW_A8)); Q_CELL = (1 + 1 / HELD_OVER_LOST) / 3
L_STAR_LEAD = LC.L_STAR   # edit 364: l* = 1/e DERIVED (author 2026-12-07), from the law module (IAM-Web eq:L_STAR)
def derived_level(bins, L):
    """The sample's own intercept on the derived healthy-level law, and its residual from the derived l* = 1/e (each sample's own intercept reported beside it)."""
    n = Q_CELL * (1 - float(L))
    use = [b for b in bins if 0.05 <= b["x_mean"] <= 0.30 and 0 < b["held_err"] < 1]
    if n <= 0.02 or not use: return dict(status="NOT_RUN", reason="too loose a cell (n = Q_cell (1 - L) near 0) or no neighbourhood bins in 0.05-0.30")
    w = np.array([b["opp"] for b in use]); E0s = np.array([np.log((1 - b["held_err"]) / b["held_err"]) + n * np.log(b["x_mean"]) for b in use])
    E0 = float((w * E0s).sum() / w.sum()); l_star = float(np.exp((E0 - E_LAW) / n))
    return dict(status="OK", label="development: each cell type's healthy level derived from IAM's Law (the held energy and the Koide number from M, the fall with the held share); the intercept read from this sample, not imposed",
                E_law=round(E_LAW, 4), Q_cell=round(Q_CELL, 5), n=round(n, 5), E0=round(E0, 4), l_star=round(l_star, 4),
                residual_from_lead_kT=round(E0 - (E_LAW + n * np.log(L_STAR_LEAD)), 4), lead="l* = 1/e (derived 2026-12-07: the looseness term's stationary point)",
                bins_used=len(use), note="on the sample's raw scale; a laboratory's term (its law reading) moves l*: the atlas laboratory reads ~1/4 raw")
