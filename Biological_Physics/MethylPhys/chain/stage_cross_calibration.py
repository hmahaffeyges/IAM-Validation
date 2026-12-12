#!/usr/bin/env python3
"""CROSS-CALIBRATION OF TWO METHODS (instrument database row T10; build 2026-12-12, tag WIRE_ROWS): Bland-Altman agreement of two routes to
the same reading, for example the whole-sample and sorted-cell routes of the maintenance error rate on sorted libraries.

Both routes read the same libraries on IAM's Law (each reading is observed over the law's expected value at its own places, 1 on the law), so
the comparison is on the ln scale: per library the difference ln(b) - ln(a) and the mean ln(ab)/2. Returned: the bias (mean difference) with
its standard uncertainty by bootstrap over whole groups (cell types; libraries of one type move together), scaled by
sqrt(G/(G - 1)) for G groups, the standard deviation of the
differences and the 95 % limits of agreement bias +/- 1.96 sd with their own bootstrap uncertainties, the slope of the difference on the mean
(a proportional bias), and the verdict: the bias compared with 0 at the GUM coverage factor (Student t at G - 1 degrees of freedom; 2 for many groups).

Options (bars written before any run, wire_checks_rows.W_T10): O1 as on main, not wired (main has no such record); O2 a commissioning
record (bias and limits, never a reading of a sample). The record is a series tool: it reads many libraries, so the one button (one sample)
never calls it; its command line reads a table of paired readings:
    python3 stage_cross_calibration.py PAIRS.csv --a COLUMN --b COLUMN [--group COLUMN] [--out RECORD.json]
"""
import json, math, sys
import numpy as np

K_COVER = 2
Z95 = 1.959963984540054      # the two-sided 95 % normal quantile, for limits of agreement (statistics, not physics)


def _stats(dl, ml):
    bias = float(np.mean(dl)); sd = float(np.std(dl, ddof=1)) if len(dl) > 1 else float("nan")
    slope = float(np.polyfit(ml, dl, 1)[0]) if len(dl) > 2 and np.var(ml) > 0 else float("nan")
    return bias, sd, slope


def bland_altman(a, b, groups=None, boot=2000, seed=20261212, log=True):
    """a, b: the two routes' readings of the same libraries (positive, on the law's scale); groups: the resampling unit of each library
    (cell type), default each library its own group. Returns the agreement record."""
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b) & ((a > 0) & (b > 0) if log else True)
    a, b = a[ok], b[ok]; g = np.arange(len(a)) if groups is None else np.asarray(groups)[ok]
    if len(a) < 3: return dict(status="NOT_ASSESSABLE", reason="fewer than 3 paired libraries")
    dl = (np.log(b) - np.log(a)) if log else (b - a); ml = (0.5 * (np.log(a) + np.log(b))) if log else (0.5 * (a + b))
    bias, sd, slope = _stats(dl, ml)
    ug = np.unique(g); idx = [np.where(g == x)[0] for x in ug]; rng = np.random.default_rng(seed); B = []
    for _ in range(boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))]); B.append(_stats(dl[pick], ml[pick]))
    # the bootstrap over G whole groups gives a variance (G - 1)/G of the groups' own sampling variance; scaled back (the cluster form)
    B = np.asarray(B, float); cf = math.sqrt(len(idx) / (len(idx) - 1)) if len(idx) > 1 else float("nan")
    u_bias, u_sd = cf * float(np.nanstd(B[:, 0], ddof=1)), cf * float(np.nanstd(B[:, 1], ddof=1))
    lo, hi = bias - Z95 * sd, bias + Z95 * sd; u_lim = cf * float(np.nanstd(B[:, 0] - Z95 * B[:, 1], ddof=1))
    # GUM (JCGM 100, Annex G): with an uncertainty estimated from G groups, the coverage factor for about 95 % is Student's t at G - 1 degrees
    # of freedom, which reaches k = 2 only for many groups (t = 2.20 at 11, 2.00 at 72). Never below K_COVER.
    from scipy.stats import t as _t
    k_eff = max(K_COVER, float(_t.ppf(0.97725, len(idx) - 1))) if len(idx) > 1 else float("nan")
    agree = abs(bias) <= k_eff * u_bias
    r6 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 6)
    return dict(name="cross-calibration of two routes (Bland-Altman on the ln scale)", status="OK", label="commissioning record (not a reading of a sample)",
                libraries=int(len(a)), groups=int(len(ug)), scale=("ln" if log else "linear"), bias=r6(bias), bias_se=r6(u_bias), coverage_factor=r6(k_eff), dof=int(len(ug) - 1), bias_ratio=r6(math.exp(bias)) if log else None,
                sd_difference=r6(sd), sd_difference_se=r6(u_sd), limits_95=[r6(lo), r6(hi)], limits_se=r6(u_lim), proportional_slope=r6(slope),
                verdict=(f"the routes agree: bias consistent with 0 (k = {k_eff:.2f}, {len(ug) - 1} degrees of freedom)" if agree else f"bias stated: the routes differ (k = {k_eff:.2f}, {len(ug) - 1} degrees of freedom)"), agree=bool(agree),
                rule="d = ln b - ln a per library; bias = mean d with u by bootstrap over whole groups; limits bias +/- 1.96 sd; bias against 0 at the GUM coverage factor: Student t at G - 1 degrees of freedom, 2 for many groups")


def main(argv=None):
    import argparse, pandas as pd
    ap = argparse.ArgumentParser(description="Bland-Altman agreement of two routes to the same reading (commissioning record)")
    ap.add_argument("pairs"); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--group", default=None)
    ap.add_argument("--linear", action="store_true", help="compare on the linear scale (default ln)"); ap.add_argument("--out", default=None)
    x = ap.parse_args(argv); T = pd.read_csv(x.pairs)
    rec = bland_altman(T[x.a].to_numpy(float), T[x.b].to_numpy(float), T[x.group].to_numpy() if x.group else None, log=not x.linear)
    rec["routes"] = dict(a=x.a, b=x.b, group=x.group, table=x.pairs)
    if x.out: json.dump(rec, open(x.out, "w"), indent=1)
    print(json.dumps(rec, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
