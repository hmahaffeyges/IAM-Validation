#!/usr/bin/env python3
"""wire_checks_lawref.py - the planted check that decides which reference the main Deconvolver identifies with (decision D2, 2026-12-10).
D2: the law-level reference (held and unmethylated levels from IAM's Law at each cell's own looseness and loose share; loose and unclassed
levels measured, as layout) becomes THE identification reference of the main Deconvolver only if, on the same planted mixtures, it identifies
at least as well as the measured-level reference: the planted shares inside their 95 % intervals at the same rate or better,
and the zero shares not detected beyond the detection rule's own rate. Both readings are reported.

THE PLANT (written before the result was read)
  reference    the chain's v3 Deconvolver reference (Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet: 74 cell types, 6,646 marker
               CpGs, person spread S per marker); when it is absent, a synthetic 12-cell reference of the same form.
  layout       a synthetic atlas layout at the markers (class from the reference level: held >= 0.8, unmethylated <= 0.2, else loose; domain
               looseness x uniform 0.05-1; each cell's loose share L uniform 0.05-0.4 and kappa 0.7-0.95, five cells without kappa: pooled).
  truth        each cell's level is IAM's Law's level where it is classed held or unmethylated (stage_deconv_tools.law_reference, the same
               function the law channel uses), its reference level where loose (STOP 1: the reference is derived; controls show the spread).
  measured     the measured-level reference is what an atlas reads of that truth: the pooled level of LIBS libraries, each a person drawn
               around the truth with the person spread S, counted at REF_CALLS calls per library (Poisson); its spread is the reference's S.
  law          the law-level reference: law_reference(measured levels, layout): the law's level at held and unmethylated classes, the
               measured level where loose (layout, by role).
  samples      N_MIX mixtures of 2-6 present cells (shares >= 0.03), every other cell exactly 0; each present cell a person drawn around the
               truth with spread S; DEPTH calls per marker in two read halves (Poisson, binomial).
  reading      the main Deconvolver's own estimator (stage_seq_atlas.deconvolve_v3: the signed-off weighted non-negative least squares,
               shares normalised to 1, each share's 95 % interval from the resampled refits; restored 2026-12-11) on each reference,
               the same samples, the same calls. Inside = the planted share lies in its 95 % interval; detected = the interval starts above 0.
THE BAR (k = 2, the agreed bar; D2's own words: 'at least as well as the measured-mu reference')
  coverage     law coverage of the planted shares >= measured coverage - 2 se (se of the difference of two rates on the same planted cells)
  zero shares  law detections of zero shares <= measured detections of zero shares + 2 se (the same zero shares, paired)
  Reported beside the bar, not part of it: each reference's zero-share detection rate against the detection rule's own one-sided rate
  at k = 2, P(z > 2); a rate above it says the intervals do not yet carry the reference's own estimation noise.
Runs in seconds; memory well under 1 GB.
"""
import os, sys, math, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
K_COVER = 2
P_ONE = 0.5 * math.erfc(K_COVER / math.sqrt(2.0))   # P(z > 2): the detection rule's own false rate on a zero share


def _reference(rng):
    import stage_deconv_tools as DT
    R = DT.load_v3()
    if R is not None: return R, "the chain's v3 Deconvolver reference"
    K, N = 12, 1500; A = np.where(rng.random((N, K)) < 0.45, rng.uniform(0.82, 0.97, (N, K)), rng.uniform(0.02, 0.15, (N, K)))
    for g in range(K): A[g * (N // K):(g + 1) * (N // K), g] = 1 - A[g * (N // K):(g + 1) * (N // K), g]
    return dict(cells=[f"cell {g}" for g in range(K)], cpg=np.arange(1, N + 1) * 997, A=A.clip(0, 1), S=rng.uniform(0.02, 0.06, (N, K))), "a synthetic 12-cell reference"


def _layout(A, rng):
    N, K = A.shape; cls = np.where(A >= 0.8, 1, np.where(A <= 0.2, 2, 3)).astype(float)
    kap = rng.uniform(0.7, 0.95, K); kap[rng.choice(K, min(5, K // 2), replace=False)] = np.nan
    return dict(cls=cls, x=rng.uniform(0.05, 1.0, (N, K)), brill=None, L=rng.uniform(0.05, 0.4, K), kappa=kap, source="synthetic (planted check)")


def _person(T, S, rng):
    """One person's cells around the levels T with spread S (beta draws, the spread kept inside each level's own range)."""
    t = np.clip(T, 1e-4, 1 - 1e-4); v = np.minimum(S ** 2, 0.9 * t * (1 - t)); k = t * (1 - t) / np.maximum(v, 1e-12) - 1
    return rng.beta(t * k, (1 - t) * k)


def W_LAWREF(seed=303, n_mix=40, depth=15, libs=3, ref_calls=10):
    import pandas as pd, stage_deconv_tools as DT, stage_seq_atlas as SQ
    rng = np.random.default_rng(seed); R, src = _reference(rng); A0, S = R["A"], R["S"]; N, K = A0.shape
    lay = _layout(A0, rng); T, used, _ = DT.law_reference(A0, lay)   # the truth: the law's level at held and unmethylated, the reference level where loose
    m = np.zeros((N, K)); n = np.zeros((N, K))
    for _ in range(libs):   # the measured reference: LIBS libraries of people around the truth, counted
        c = rng.poisson(ref_calls, (N, K)); m += rng.binomial(c, _person(T, S, rng)); n += c
    Am = np.where(n > 0, m / np.maximum(n, 1), T)
    Al, _, _ = DT.law_reference(Am, lay)
    ids = [str(int(x)) for x in R["cpg"]]; cells = list(R["cells"])
    refs = {"measured": dict(mu=pd.DataFrame(Am, index=ids, columns=cells), sd=pd.DataFrame(S, index=ids, columns=cells), cells=cells),
            "law": dict(mu=pd.DataFrame(Al, index=ids, columns=cells), sd=pd.DataFrame(S, index=ids, columns=cells), cells=cells)}
    res = {k: dict(inside=0, planted=0, zero_detected=0, zeros=0) for k in refs}; pair = []; zpair = []
    for _ in range(n_mix):
        k = int(rng.integers(2, 7)); pick = rng.choice(K, k, replace=False); w = np.clip(rng.dirichlet(np.ones(k)), 0.03, 0.7); w /= w.sum()
        f = np.zeros(K); f[pick] = w; lvl = np.zeros(N)
        for j in pick: lvl += f[j] * _person(T[:, j], S[:, j], rng)
        ca = rng.poisson(depth / 2, N); cb = rng.poisson(depth / 2, N); calls = ca + cb; meth = rng.binomial(ca, lvl) + rng.binomial(cb, lvl)
        ok = calls > 0; y = pd.Series(np.where(ok, meth / np.maximum(calls, 1), np.nan), index=ids); cn = pd.Series(calls.astype(float), index=ids)
        got = {}
        for name, Rf in refs.items():
            d = SQ.deconvolve_v3(y, Rf, ids, counts=cn); iv = np.array([d["interval_95"][c] for c in cells])   # 2026-12-11: the restored solver's own 95 % interval
            ins = (iv[:, 0] - 1e-9 <= f) & (f <= iv[:, 1] + 1e-9); det = iv[:, 0] > 0; got[name] = ins[pick]; got[name + "_zero"] = det[f == 0]
            res[name]["inside"] += int(ins[pick].sum()); res[name]["planted"] += len(pick)
            z = f == 0; res[name]["zero_detected"] += int((det & z).sum()); res[name]["zeros"] += int(z.sum())
        pair += list(zip(got["law"], got["measured"])); zpair += list(zip(got["law_zero"], got["measured_zero"]))
    cov = {k: v["inside"] / v["planted"] for k, v in res.items()}; zr = {k: v["zero_detected"] / v["zeros"] for k, v in res.items()}
    pa = np.array(pair, float); dlt = pa[:, 0] - pa[:, 1]; se_d = float(dlt.std(ddof=1) / math.sqrt(len(dlt))) if len(dlt) > 1 else 0.0
    zp = np.array(zpair, float); dz = zp[:, 0] - zp[:, 1]; se_z = float(dz.std(ddof=1) / math.sqrt(len(dz))) if len(dz) > 1 else 0.0
    Z = res["law"]["zeros"]; zlim = P_ONE + K_COVER * math.sqrt(P_ONE * (1 - P_ONE) / Z)
    checks = dict(coverage_at_least_measured=bool(cov["law"] >= cov["measured"] - K_COVER * se_d),
                  zero_shares_at_most_measured=bool(zr["law"] <= zr["measured"] + K_COVER * se_z))
    info = dict(checks=checks, reference=src, cells=K, markers=N, mixtures=n_mix, depth=depth, reference_libraries=libs, reference_calls_per_library=ref_calls,
                law_levels_used=int(used.sum()), coverage=dict(law=round(cov["law"], 4), measured=round(cov["measured"], 4), difference_se=round(se_d, 4)),
                zero_share_detection_rate=dict(law=round(zr["law"], 4), measured=round(zr["measured"], 4), difference_se=round(se_z, 4)),
                beside_the_bar=dict(rule_rate_one_sided_k2=round(P_ONE, 4), rule_rate_upper_k2=round(zlim, 4),
                                    law_within_rule_rate=bool(zr["law"] <= zlim), measured_within_rule_rate=bool(zr["measured"] <= zlim)),
                counts=res, decides="stage_deconv_tools.LAW_REFERENCE_MAIN")
    return all(checks.values()), info


if __name__ == "__main__":
    ok, info = W_LAWREF(); print(("PASS " if ok else "FAIL ") + "W_LAWREF", json.dumps(info, default=str)); sys.exit(0 if ok else 1)
