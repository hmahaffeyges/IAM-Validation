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
    return dict(status="OK", label=LABEL, A_control_free=round(A, 4), measured_held_err=round(measured, 6), expected_held_err=round(expected, 6),
                loose_share=L, e0=round(float(e0), 6), b=round(float(b), 6), p=P, reach=REACH, firm_units=int(len(u)), bins=bins,
                band=list(BAND), inside_band=bool(BAND[0] <= A <= BAND[1]),
                note="beside A and A_derived, never instead of them; read against the atlas laboratory's term; another laboratory carries its own term")
