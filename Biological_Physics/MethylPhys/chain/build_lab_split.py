#!/usr/bin/env python3
"""Builder: THE LABORATORY-SPLIT MAP (build 2026-12-11, information-sphere branch). Instrument database row AT20; its reader is
stage_atlas_layers.lab_split (atlas tier0/labsplit/labsplit_summary.json and labsplit_<cell>.npz with key 'z').

The same cell type counted by the chain's own counter in two laboratories (the atlas laboratory and a second one), per Law Sphere unit and side
(held units: per-call losses at held CpGs; bare units: written calls at unmethylated CpGs). At each unit
    d = ln r_B - ln r_A,  r = events / calls pooled over the laboratory's libraries of that cell type,
    z = (d - d_side) / sqrt(counting variance + person variance),
where d_side is the laboratory's uniform term on that side (the inverse-variance mean of d over the units within 2 of it, iterated from the
median, so a regional block does not pull it; its standard error by bootstrap over units), the counting variance of ln r is (1 - r)/(n r) for each laboratory at the unit's rate pooled over both laboratories, and the person variance is
the laboratory's own between-library variance of ln r beyond counting (mean over units, divided by the number of libraries; measured by role). With one library
in a laboratory the person variance falls back to the law module's measured-by-role widths (SD_PERSON_LN_HELD held, SD_PERSON_LND_BARE bare),
flagged. A single laboratory term suffices when mean z^2 is 1 within its counting (2 sqrt(2/n)); large z gathered in particular units calls for
a per-region calibration there. The map is a calibration of the laboratory term (measured by role), not a property of the cell.
"""
import os, json, math, hashlib
import numpy as np

BOOT = 200; TRIM = 2.0; K_COVER = 2; Z_BIG = 3.0; MIN_EVENTS = 1


def _pool(k, n):
    """k, n: libraries x units. Pooled ln rate per unit, and the person variance per library: from the MEAN over units of the between-library
    variance of each library's rate relative to the unit's pooled rate, less its binomial counting (an exact moment identity on the rate scale,
    free of the log's small-count bend), carried to ln r as ln(1 + CV^2) and divided by the number of libraries; with its source.""" 
    k = np.atleast_2d(np.asarray(k, float)); n = np.atleast_2d(np.asarray(n, float)); K, N = k.sum(0), n.sum(0)
    ok = (K >= MIN_EVENTS) & (N > K); lr = np.where(ok, np.log(np.maximum(K, 1e-12) / np.maximum(N, 1e-12)), np.nan)
    if k.shape[0] >= 2:
        r = np.where(ok, K / np.maximum(N, 1e-12), np.nan); okl = (k >= 1) & (n > k); full = okl.all(0) & ok
        rel = (k / np.maximum(n, 1)) / r[None, :]; vci = (1 - r[None, :]) / (np.maximum(n, 1) * r[None, :])   # each library's rate over the unit's pooled rate
        between = np.var(rel[:, full], axis=0, ddof=1) - np.mean(vci[:, full], axis=0)                # binomial with a person factor: Var(rel) = CV^2 + (1 - r)/(n r), exactly
        vp = math.log1p(max(float(np.mean(between)), 0.0)) if full.any() else 0.0                      # the person spread of ln r: ln(1 + CV^2)
        return K, N, lr, vp / k.shape[0], f"between-library variance beyond counting, mean over {int(full.sum())} units, {k.shape[0]} libraries", ok
    return K, N, lr, None, "one library: law module width (flagged)", ok


def _wmedian(d, w):
    o = np.argsort(d); c = np.cumsum(w[o]); return float(d[o][np.searchsorted(c, 0.5 * c[-1])])


def side_map(kA, nA, kB, nB, side):
    """One side of one cell type. kA, nA, kB, nB: libraries x units (events and calls) in laboratories A (atlas) and B. side 'held' or 'bare'.
    The counting variance of each unit comes from the unit's rate pooled over both laboratories (B's divided by the uniform term), so a unit's
    own count never sets its own weight (an observed-count weight would pull the term toward units read high by chance)."""
    import stage_law_constants as LC
    KA, NA, lA, pA, sA, okA = _pool(kA, nA); KB, NB, lB, pB, sB, okB = _pool(kB, nB)
    law_w = (LC.SD_PERSON_LN_HELD if side == "held" else LC.SD_PERSON_LND_BARE) ** 2
    nlibA, nlibB = np.atleast_2d(kA).shape[0], np.atleast_2d(kB).shape[0]
    pA = law_w / nlibA if pA is None else pA; pB = law_w / nlibB if pB is None else pB
    ok = okA & okB; d = lB - lA; z = np.full(len(d), np.nan)
    if ok.sum() < 2: return dict(units_ok=int(ok.sum())), z, None
    idx = np.nonzero(ok)[0]

    def var_at(d0):
        r = (KA[idx] + KB[idx]) / (NA[idx] + NB[idx] * math.exp(d0)); rb = np.minimum(r * math.exp(d0), 0.999)
        return (1 - r) / (NA[idx] * r) + (1 - rb) / (NB[idx] * rb) + pA + pB

    def term(dd, ii):
        """The uniform term: the weighted mean over units within TRIM of it (iterated from the median). A plain median is pulled by a regional
        block (W_LABSPLIT_BUILD first run: +0.017 from 7.5 % of units planted x1.6); a symmetric trim is not, and keeps the mean's efficiency."""
        t = float(np.median(dd))
        for _ in range(6):
            v = var_at(t)[ii]; zz = (dd - t) / np.sqrt(v); m = np.abs(zz) <= TRIM
            t = float(np.sum(dd[m] / v[m]) / np.sum(1 / v[m])) if m.any() else t
        return t, float(np.mean(m))

    rng = np.random.default_rng(0); dd = d[idx]; all_i = np.arange(len(idx)); d0, kept = term(dd, all_i)
    bs = []
    for _ in range(BOOT):
        ii = rng.integers(0, len(idx), len(idx)); bs.append(term(dd[ii], ii)[0])
    se = float(np.std(bs, ddof=1)); var = var_at(d0)
    z[idx] = (d[idx] - d0) / np.sqrt(var)
    rec = dict(units_ok=int(ok.sum()), ln_ratio=round(d0, 6), ln_ratio_se=round(se, 6), units_in_term=round(kept, 4), median_d=round(float(np.median(d[idx])), 6),
               mean_z2=round(float(np.mean(z[idx] ** 2)), 5), mean_z2_limit=round(1 + K_COVER * math.sqrt(2.0 / len(idx)), 5),
               share_abs_z_gt3=round(float(np.mean(np.abs(z[idx]) > Z_BIG)), 6), person_variance_A=pA, person_variance_B=pB, person_source_A=sA, person_source_B=sB)
    return rec, z, d0


def build(cells, held, bare, out_dir, lab_b="second laboratory"):
    """cells: names; held / bare: {cell: (kA, nA, kB, nB)} each libraries x units on the SAME unit list (the Law Sphere units; a unit not on
    that side carries 0 calls). Writes out_dir/tier0/labsplit/labsplit_summary.json and labsplit_<cell>.npz (z per unit: the held z where
    the unit is a held unit, else the bare z), and returns the summary. The atlas manifest must be regenerated after (release step)."""
    d = os.path.join(out_dir, "tier0", "labsplit"); os.makedirs(d, exist_ok=True); S = {}
    for c in cells:
        rh, zh, _ = side_map(*held[c], "held"); rb, zb, _ = side_map(*bare[c], "bare"); z = np.where(np.isfinite(zh), zh, zb)
        zz = z[np.isfinite(z)]
        S[c] = dict(units_ok=int(np.isfinite(z).sum()), mean_z2=round(float(np.mean(zz ** 2)), 5) if len(zz) else None,
                    mean_z2_held=rh.get("mean_z2"), mean_z2_bare=rb.get("mean_z2"), share_abs_z_gt3=round(float(np.mean(np.abs(zz) > Z_BIG)), 6) if len(zz) else None,
                    median_d_held=rh.get("median_d"), median_d_bare=rb.get("median_d"), KA5_held_ln_ratio=rh.get("ln_ratio"), KA5_held_ln_ratio_se=rh.get("ln_ratio_se"),
                    bare_ln_ratio=rb.get("ln_ratio"), bare_ln_ratio_se=rb.get("ln_ratio_se"), held=rh, bare=rb, second_laboratory=lab_b,
                    rule="z = (d - the side's uniform term) / sqrt(counting + person); one laboratory term suffices when mean z^2 is 1 within 2 sqrt(2/n)")
        np.savez(os.path.join(d, "labsplit_" + c.replace(" ", "_") + ".npz"), z=z.astype(np.float32))
    json.dump(S, open(os.path.join(d, "labsplit_summary.json"), "w"), indent=1, default=float)
    return S
