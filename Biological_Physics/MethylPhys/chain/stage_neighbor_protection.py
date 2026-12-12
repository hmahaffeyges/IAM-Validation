#!/usr/bin/env python3
"""PROTECTION OF UNMETHYLATED CpGs BY THEIR NEIGHBORS (instrument database row D09; build 2026-12-12, tag WIRE_ROWS).

Question: do stray marks at unmethylated CpGs fall off with distance from held territory, and is that fall-off already the law's domain term?
The law gives every unmethylated CpG its reference stray level from its own domain looseness x (STRAY_DOMAIN(x, L, kappa), the writer's
one-step selection 1/(1 + D) with ln D = LND_DOMAIN). A distance curve is therefore not a new piece of physics unless the strays depart from
the law's own curve at the same CpGs. This module reads both curves the same way, like for like:

  falloff       the research reading: stray rate s(d) at unmethylated units d units from the nearest held unit, fitted as
                s(d) = s_inf (1 + b exp(-d / lambda)) (weighted least squares on the counts, lambda profiled on a grid);
  law_expected  the law's expected strays at the SAME units: opportunities x (STRAY_DOMAIN(x_u, L, kappa) + meter), x_u the unit's counted
                looseness (the bare side's reach-60 window), the meter the sample's own non-conversion background;
  read          both curves, fitted the same way, and their difference (b and ln lambda) with uncertainties by bootstrap over blocks of units.

Options (bars written before any run, wire_checks_rows.W_D09 and the row's job): O1 as on main, a research reading outside the chain;
O2 no separate reading: the fall-off is the law's domain term (decided only on atlas libraries: the law's curve reproduces the measured
b and lambda at k = 2); O3 a reading of its own. This module is the machinery of the test; it is not called by the one button.
Every law value comes from stage_law_constants."""
import math
import numpy as np

DMAX = 30                      # distances read, in units (the curve beyond is its own plateau s_inf)
LAM_GRID = np.exp(np.linspace(math.log(0.5), math.log(30.0), 121))
K_COVER = 2


def unit_classes(held, unm, loose):
    """Per unit: 'held' when held CpGs are the majority of its classified CpGs, 'unm' when unmethylated CpGs are, else 'loose' (or none)."""
    held, unm, loose = (np.asarray(v, float) for v in (held, unm, loose)); tot = held + unm + loose
    c = np.full(len(held), "", dtype=object)
    c[(tot > 0) & (held * 2 > tot)] = "held"; c[(tot > 0) & (unm * 2 > tot)] = "unm"; c[(tot > 0) & (c == "")] = "loose"
    return c


def distance_to_held(cls):
    """Units from each unit to the nearest held unit (either side, in unit order); a held unit is 0; none in reach: a large number."""
    n = len(cls); is_h = np.asarray(cls == "held"); big = 10 ** 9
    left = np.full(n, big, np.int64); right = np.full(n, big, np.int64); last = -big
    for i in range(n):
        if is_h[i]: last = i
        left[i] = i - last if last > -big else big
    last = big
    for i in range(n - 1, -1, -1):
        if is_h[i]: last = i
        right[i] = last - i if last < big else big
    return np.minimum(left, right)


def window_looseness(held, unm, loose, reach=60):
    """The bare side's counted domain looseness per unit: loose CpGs over classified CpGs within +/- reach units, the unit itself left out
    (stage_bare_side.read, xwin)."""
    held, unm, loose = (np.asarray(v, float) for v in (held, unm, loose)); n = len(held); nm = held + unm + loose
    cl = np.concatenate([[0], np.cumsum(loose)]); cn = np.concatenate([[0], np.cumsum(nm)]); u = np.arange(n)
    lo = np.clip(u - reach, 0, n); hi = np.clip(u + reach + 1, 0, n); N_ = cn[hi] - cn[lo] - nm
    return np.where(N_ > 0, (cl[hi] - cl[lo] - loose) / np.maximum(N_, 1), np.nan)


def _fit(S, O):
    """s(d) = a + c exp(-d / lam) on per-distance sums S (strays) and O (opportunities), d = 1..DMAX; weights O / s (counting); lam profiled.
    Returns dict(s_inf=a, b=c/a, lam=lam) or None."""
    d = np.arange(1, len(S) + 1, dtype=float); k = O > 0
    if k.sum() < 4: return None
    r = np.where(k, S / np.maximum(O, 1), 0.0); sbar = max(float(S[k].sum() / O[k].sum()), 1e-12); w = np.where(k, O / sbar, 0.0)
    best = None
    for lam in LAM_GRID:
        X = np.stack([np.ones_like(d), np.exp(-d / lam)], 1)[k]; W = w[k]
        A = X.T @ (X * W[:, None]); y = X.T @ (W * r[k])
        try: a, c = np.linalg.solve(A, y)
        except np.linalg.LinAlgError: continue
        chi = float(np.sum(W * (r[k] - X @ np.array([a, c])) ** 2))
        if best is None or chi < best[0]: best = (chi, a, c, lam)
    if best is None or best[1] <= 0: return None
    return dict(s_inf=float(best[1]), b=float(best[2] / best[1]), lam=float(best[3]), chi2=best[0])


def _sums(d, strays, opp, units, dmax=DMAX):
    """Per-distance sums over the given units (d = 1..dmax)."""
    d = np.asarray(d)[units]; m = (d >= 1) & (d <= dmax); dd = d[m] - 1
    return np.bincount(dd, np.asarray(strays, float)[units][m], dmax), np.bincount(dd, np.asarray(opp, float)[units][m], dmax)


def law_expected(x, opp, L, kappa, meter=0.0):
    """The law's expected strays per unit: opportunities x (STRAY_DOMAIN(x, L, kappa) + meter)."""
    import stage_law_constants as LC
    xx = np.clip(np.asarray(x, float), 1e-6, 1.0)
    return np.asarray(opp, float) * (np.asarray(LC.STRAY_DOMAIN(xx, L, kappa), float) + float(meter))


def falloff(d, strays, opp, units):
    """The research reading: the fitted fall-off of the stray rate with distance from held territory."""
    S, O = _sums(d, strays, opp, units); return _fit(S, O)


def read(held, unm, loose, strays, opp, L, kappa, meter=0.0, blocks=200, boot=500, seed=20261212, reach=60):
    """Both curves on one sample, fitted the same way, and their difference with its uncertainty (bootstrap over blocks of units).
    held, unm, loose: classified CpGs per unit; strays, opp: marked calls and calls at unmethylated CpGs per unit; L the sample's loose share;
    kappa the cell's bare-side response; meter the sample's non-conversion background (per call)."""
    cls = unit_classes(held, unm, loose); d = distance_to_held(cls); x = window_looseness(held, unm, loose, reach)
    ub = np.where((cls == "unm") & np.isfinite(x) & (np.asarray(opp, float) > 0) & (d >= 1) & (d <= DMAX))[0]
    if len(ub) < 50: return dict(status="NOT_ASSESSABLE", reason="fewer than 50 unmethylated units within reach of held territory")
    ex = law_expected(x, opp, L, kappa, meter)
    G = np.array_split(ub, blocks); So = np.zeros((len(G), DMAX)); Oo = np.zeros((len(G), DMAX)); Se = np.zeros((len(G), DMAX))
    for i, g in enumerate(G):
        So[i], Oo[i] = _sums(d, strays, opp, g); Se[i], _ = _sums(d, ex, opp, g)
    fo, fl = _fit(So.sum(0), Oo.sum(0)), _fit(Se.sum(0), Oo.sum(0))
    if fo is None or fl is None: return dict(status="NOT_ASSESSABLE", reason="the fall-off curve could not be fitted")
    rng = np.random.default_rng(seed); db, dl = [], []
    for _ in range(boot):
        ix = rng.integers(0, len(G), len(G)); a, b = _fit(So[ix].sum(0), Oo[ix].sum(0)), _fit(Se[ix].sum(0), Oo[ix].sum(0))
        if a and b: db.append(a["b"] - b["b"]); dl.append(math.log(a["lam"]) - math.log(b["lam"]))
    ub_, ul_ = float(np.std(db, ddof=1)), float(np.std(dl, ddof=1))
    diff_b = fo["b"] - fl["b"]; diff_l = math.log(fo["lam"]) - math.log(fl["lam"])
    same = abs(diff_b) <= K_COVER * ub_ and abs(diff_l) <= K_COVER * ul_
    r6 = lambda v: round(float(v), 6)
    return dict(name="protection of unmethylated CpGs by neighbors: stray fall-off with distance from held territory, against the law's curve at the same CpGs",
                status="OK", label="research (not on the one button)", units=int(len(ub)), loose_share=L, kappa=kappa, meter=meter,
                observed=dict(b=r6(fo["b"]), lam_units=r6(fo["lam"]), s_inf=r6(fo["s_inf"])), law=dict(b=r6(fl["b"]), lam_units=r6(fl["lam"]), s_inf=r6(fl["s_inf"])),
                difference=dict(b=r6(diff_b), b_se=r6(ub_), ln_lam=r6(diff_l), ln_lam_se=r6(ul_)),
                state=("the fall-off is the law's domain term (within k = 2)" if same else "the fall-off departs from the law's domain term (k = 2)"),
                rule="s(d) = s_inf (1 + b exp(-d / lambda)) fitted to the observed strays and to the law's expected strays STRAY_DOMAIN(x, L, kappa) + meter at the same units; bootstrap over unit blocks")
