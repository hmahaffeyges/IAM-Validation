"""IAM's Law on the cell's bare side, read on every sample (edit 364). Inputs: the sample's per-unit counts from the Law Sphere's counter
(C: err, opp, gerr, gopp, meth_a/b, calls_a/b, held, unm, loose by unit), the Law Sphere reference, the unused-island units, the sample's loose
share L. Every law value comes from stage_law_constants (computed from M; IAM-Web formulas). Nothing here is typed physics.

THE CHAIN OF THE BARE SIDE (derived; findings F576, F587-F590, F593; author agreed 2026-12-07):
  link 1  domain law (held side): E_hold(l) = E_law - n_h ln(e l / ...), n_h = Q_CELL (1 - L); intercept l* = L_STAR = 1/e
  link 2  drive per restore: d(coins per restore)/d ln l = -DRIVE_COEF (1 - L)            [DRIVE_COEF = Q_CELL / (M dE/dx at x = 2M)]
  link 3  bare response: kappa = n_b / n_h = (1 - e) + t                                  [e eraser share of bare removal, t traffic power]
  level   the writer's selection step read through l*: ln D = a_b - n_b ln(L_STAR)        [bare line E_b(l) = a_b - n_b ln l]
Readings (each with what it is):
  n_h, n_b, kappa          measured on this sample, interpreted by the derived link 3
  t                        traffic power: bare strays against nearby held losses at fixed looseness (F578's judge, exact)
  eraser_share             e = 1 + t - kappa (link 3 read backwards: the eraser's share of this sample's bare clean-up)
  D                        the writer's selection step read through l* = 1/e (F593); central healthy value D0 ~ 77.5, types differ (F594, F596)
  drive_slope / drive_law  within-sample coins per restore on ln l, beside link 2's derived -DRIVE_COEF (1 - L)
Recipes are the desk-verified ones (jobs/s1l_reach.py reach 60; jobs/bare_meter.py; jobs/traffic_read.py + traffic_judge.py)."""
import numpy as np
import stage_law_sphere as LS
import stage_law_constants as LC

import json, os
BX = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001)
REACH = 60
REF_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Bare_Side", "healthy_bare_side_v1.json")

def load_ref(path=REF_FILE):
    """The healthy bare-side reference: per cell type, measured on the IAM Sequencing Atlas's purified healthy libraries (the gauge's 1)."""
    return json.load(open(path, encoding="utf-8"))

def score(rec, cell, ref=None):
    """The bare-side score: this sample's writer's selection step D against its own cell type's healthy D AT THE SAMPLE'S OWN LOOSE SHARE, as a
    distance in ln D and in units of the healthy library-to-library spread. Lower D = more stray writing at the cell's bare sites (right of healthy
    on the gauge: more writing). D rises with the sample's own loose share by IAM's Law: ln D moves by LND_SHIFT(L, L_ref) = ln((1 - L_ref)/(1 - L)),
    one coin budget over the held share with coefficient 1 (edit 373; F664, author agreed 2026-12-08; law module function from IAM-Web eq:LND_SHIFT),
    so the healthy expectation is moved to the sample's L before comparing; the score without that move is printed beside it.
    Without a named type in the reference, against the atlas's central D0 with the between-type spread (stated)."""
    ref = ref or load_ref(); lnD = rec.get("lnD")
    if lnD is None or not np.isfinite(lnD): return dict(status="NOT_RUN", reason="no bare line (fewer than 3 usable bins)")
    t = (ref["types"] or {}).get(cell or ""); L = rec.get("L")
    if t: base, sd, against, Lref = t["lnD"], ref["within_type_sd_lnD"], f"{cell} (healthy, {t['libraries']} libraries)", t.get("L")
    else: base, sd, against, Lref = float(np.log(ref["central_D0"])), ref["between_type_sd_lnD"], "atlas central D0 (no named cell type in the reference)", None
    shift = float(LC.LND_SHIFT(float(L), float(Lref))) if (L is not None and Lref is not None and np.isfinite(L)) else 0.0
    exp_ = base + shift; d = exp_ - float(lnD); d0 = base - float(lnD)
    return dict(status="OK", against=against, healthy_D=round(float(np.exp(base)), 3), healthy_D_at_sample_L=round(float(np.exp(exp_)), 3), D=round(float(np.exp(lnD)), 3),
                L_sample=(round(float(L), 4) if L is not None else None), L_healthy=Lref, L_shift_law="ln((1 - L_healthy)/(1 - L_sample)), coefficient 1 (derived)", L_correction_lnD=round(shift, 4),
                more_writing_lnD=round(d, 4), more_writing_in_healthy_sd=round(d / sd, 3), healthy_sd_lnD=sd, ratio_to_healthy_strays=round(float(np.exp(d)), 4),
                more_writing_lnD_without_L=round(d0, 4), counting_se_lnD=(round(float(rec['lnD_counting_se']), 4) if rec.get('lnD_counting_se') is not None else None),
                counting_se_in_healthy_sd=(round(float(rec['lnD_counting_se']) / sd, 3) if rec.get('lnD_counting_se') is not None else None),
                band_95_lnD=((round(d - 2 * float(rec['lnD_counting_se']), 4), round(d + 2 * float(rec['lnD_counting_se']), 4)) if rec.get('lnD_counting_se') is not None else None), what="positive = more stray writing at bare sites than this cell's healthy reference at the sample's own loose share")

def _E(e):
    return np.log((1 - e) / e)

def _counting_se_lnD(x, w):
    """Edit 367 (F620: the counting band is derived for every sample from its own counts): the counting standard error of ln D = a_b - n_b ln(L_STAR)
    from the bare line's own fit. Each bin's log-odds carries counting variance about 1/strays (Poisson, the stray count w), so the fit's covariance is
    (X^T W X)^-1 with W = strays, and var(ln D) = var(a) + ln(L_STAR)^2 var(b) + 2 ln(L_STAR) cov(a, b) for ln D = a + b ln(L_STAR) (b = -n_b)."""
    X = np.vstack([np.ones_like(x), np.log(x)]).T; C = np.linalg.inv(X.T @ (X * np.asarray(w, float)[:, None])); g = np.array([1.0, np.log(LC.L_STAR)])
    return float(np.sqrt(max(g @ C @ g, 0.0)))

def _wfit(x, y, w):
    """Weighted line y = a + b ln x; returns (a, b)."""
    X = np.vstack([np.ones_like(x), np.log(x)]).T; W = w / w.sum()
    A = X.T @ (X * W[:, None]); a, b = np.linalg.solve(A, X.T @ (y * W)); return float(a), float(b)

def _coins(e):
    """Coins per restore that the slow-write rule needs for held error e: x with ln(g/f)(x) = ln((1-e)/e), divided by M."""
    target = _E(e); lo, hi = 1e-3, 500.0
    f = lambda w: np.log((w / 2) / (1 - (1 - np.exp(-w)) / w)) - target
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi) / LC.M

def read(C, ref, loose_share, uu_units, pileup_mask, min_calls=20):
    A = lambda k: np.asarray(C[k], float)
    held, unm, loose, err, opp, gerr, gopp = A("held"), A("unm"), A("loose"), A("err"), A("opp"), A("gerr"), A("gopp")
    calls = A("calls_a") + A("calls_b"); meth = A("meth_a") + A("meth_b"); n = len(held)
    lev = np.where(calls > 0, meth / np.maximum(calls, 1), np.nan); nm = held + unm + loose
    cl = np.concatenate([[0], np.cumsum(loose)]); cn = np.concatenate([[0], np.cumsum(nm)])
    def xwin(u, r):
        lo = np.clip(u - r, 0, n); hi = np.clip(u + r + 1, 0, n); N_ = cn[hi] - cn[lo] - nm[u]
        return np.where(N_ > 0, (cl[hi] - cl[lo] - loose[u]) / np.maximum(N_, 1), np.nan)
    out = dict(what="IAM's Law on the bare side (links 2-3, the writer's selection step through l* = 1/e)", L=loose_share,
               law=dict(L_STAR=LC.L_STAR, DRIVE_COEF=LC.DRIVE_COEF, Q_CELL=LC.Q_CELL, G_OVER_F=LC.G_OVER_F))
    # held side: firm reference units, reach-60 bins (s1l recipe)
    uT = ref["table"]["unit"].to_numpy(); u = uT[uT < n]; pile = pileup_mask(calls)
    u = u[(calls[u] >= min_calls) & (lev[u] >= 0.85) & ~pile[u] & (opp[u] > 0)]
    def nwin(u, r):
        lo = np.clip(u - r, 0, n); hi = np.clip(u + r + 1, 0, n); return cn[hi] - cn[lo] - nm[u]
    x = xwin(u, REACH); ok = np.isfinite(x); u, x = u[ok], x[ok]
    x, lam_h = LS.dilution_calibrate(x, nwin(u, REACH))   # K14 (edit 379): depth dilution, held side
    hb = []
    for b0, b1 in zip(BX[:-1], BX[1:]):
        m = (x >= b0) & (x < b1); o = opp[u[m]].sum(); e = err[u[m]].sum()
        if o > 0 and e > 0: hb.append((float((opp[u[m]] * x[m]).sum() / o), e / o, e))
    out["held_bins"] = [dict(x=a, err_rate=b, errors=c) for a, b, c in hb]
    # bare side: the meter (islands bare in every type) and the cell's own bare units (bare_meter recipe)
    uu = np.asarray([v for v in uu_units if v < n], int); meter = gerr[uu].sum() / max(gopp[uu].sum(), 1)
    ub = np.where((calls >= 20) & (lev <= 0.15) & (gopp >= 1))[0]; xb = xwin(ub, REACH); uus = set(uu.tolist())
    own = np.array([i not in uus for i in ub]) & np.isfinite(xb)
    _xb, lam_b = LS.dilution_calibrate(xb[own], nwin(ub[own], REACH)); xb = xb.copy(); xb[own] = _xb   # K14 (edit 379): bare side
    bb = []
    for b0, b1 in zip(BX[:-1], BX[1:]):
        m = own & (xb >= b0) & (xb < b1); s = ub[m]
        if len(s):
            ge, go = gerr[s].sum(), gopp[s].sum(); r = (ge - meter * go) / go
            if r > 0 and ge >= 20: bb.append((float(np.mean(xb[m])), r, ge))
    out["bare_bins"] = [dict(x=a, stray_rate_meter_removed=b, strays=c) for a, b, c in bb]; out["meter"] = float(meter)
    out["dilution"] = dict(lambda_held=round(lam_h, 4), lambda_bare=round(lam_b, 4), note="K14: counted looseness regression-calibrated for depth on each side (Part M)")
    if len(hb) >= 3 and len(bb) >= 3:
        hx, hr, hw = map(np.array, zip(*hb)); bx, br, bw = map(np.array, zip(*bb))
        _, sh = _wfit(hx, _E(hr), hw); n_h = -sh
        lo, hi = hx.min(), hx.max(); k = (bx >= lo) & (bx <= hi)
        n_b_k = -_wfit(bx[k], _E(br[k]), bw[k])[1] if k.sum() >= 3 else float("nan")
        a_b, sb = _wfit(bx, _E(br), bw); n_b = -sb
        out.update(n_h=n_h, n_b=n_b_k, kappa=(n_b_k / n_h if n_h > 0 else float("nan")),
                   bare_line=dict(a=a_b, n_b=n_b), lnD=a_b - n_b * np.log(LC.L_STAR), D=float(np.exp(a_b - n_b * np.log(LC.L_STAR))), lnD_counting_se=_counting_se_lnD(bx, bw),
                   lnD_less_nb=a_b - n_b * np.log(LC.L_STAR) - n_b, lnD_less_nb_law=LC.LND_LEVEL)   # edit 367: the level against the derived ln(g/f) + 1 (F601, F616)
        c = np.array([_coins(e) for e in hr]); out["drive_slope"] = _wfit(hx, c, hw)[1]
        out["drive_law"] = -LC.DRIVE_COEF * (1 - loose_share) if loose_share is not None else None
    # traffic power t (traffic_read + traffic_judge recipes, exact)
    fe = np.where((calls >= 20) & (lev >= 0.85) & (opp > 0), err, 0.0); fo = np.where((calls >= 20) & (lev >= 0.85) & (opp > 0), opp, 0.0)
    ce = np.concatenate([[0], np.cumsum(fe)]); co = np.concatenate([[0], np.cumsum(fo)])
    ub2 = ub[np.isfinite(xb)]; x60 = xwin(ub2, 60); x10 = xwin(ub2, 10)
    lo_ = np.clip(ub2 - 60, 0, n); hi_ = np.clip(ub2 + 61, 0, n); O_ = co[hi_] - co[lo_]; h = np.where(O_ > 0, (ce[hi_] - ce[lo_]) / np.maximum(O_, 1), np.nan)
    good = np.isfinite(x60) & np.isfinite(x10) & np.isfinite(h) & (h > 0); rows = []
    for b in range(len(BX) - 1):
        for b10 in range(len(BX) - 1):
            m = good & (x60 >= BX[b]) & (x60 < BX[b + 1]) & (x10 >= BX[b10]) & (x10 < BX[b10 + 1])
            if m.sum() < 30: continue
            q = np.quantile(h[m], [1 / 3, 2 / 3])
            for a0, a1 in ((-np.inf, q[0]), (q[0], q[1]), (q[1], np.inf)):
                mm = m & (h > a0) & (h <= a1); s = ub2[mm]
                if len(s): rows.append((b * 100 + b10, gerr[s].sum(), gopp[s].sum(), float(np.mean(h[mm]))))
    t = float("nan")
    if rows:
        key, ge, go, hm = map(np.array, zip(*rows)); cor = ge - meter * go; k = (cor > 0) & (hm > 0) & (ge >= 20)
        if k.sum() > len(set(key[k])) + 1:
            keys = sorted(set(key[k])); X = np.column_stack([(key[k] == kk).astype(float) for kk in keys] + [np.log(hm[k])]); w = np.sqrt(cor[k])
            t = float(np.linalg.lstsq(X * w[:, None], np.log(cor[k] / go[k]) * w, rcond=None)[0][-1])
    out["t"] = t
    if "kappa" in out and np.isfinite(t): out["eraser_share"] = 1 + t - out["kappa"]
    return out
