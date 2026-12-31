"""IAM's Law on the cell's bare side, read on every sample (edit 364). Inputs: the sample's per-unit counts from the Law Sphere's counter
(C: err, opp, gerr, gopp, meth_a/b, calls_a/b, held, unm, loose by unit), the Law Sphere reference, the unused-island units, the sample's loose
share L. Every law value comes from stage_law_constants (computed from M; IAM-Web formulas). Nothing here is typed physics.

THE CHAIN OF THE BARE SIDE (derived; findings F576, F587-F590, F593; author agreed 2026-12-07):
  link 1  domain law (held side): E_hold(l) = E_law - n_h ln(e l / ...), n_h = Q_CELL (1 - L); intercept l* = L_STAR = 1/e
  link 2  drive per restore: d(ATP equivalents per restore)/d ln l = -DRIVE_COEF (1 - L)            [DRIVE_COEF = Q_CELL / (M dE/dx at x = 2M)]
  link 3  bare response: kappa = n_b / n_h = (1 - e) + t                                  [e eraser share of bare removal, t traffic power]
  level   the writer's selection step read through l*: ln D = a_b - n_b ln(L_STAR)        [bare line E_b(l) = a_b - n_b ln l]
Readings (each with what it is):
  n_h, n_b, kappa          measured on this sample, interpreted by the derived link 3
  t                        traffic power: bare strays against nearby held losses at fixed looseness (F578's judge, exact)
  eraser_share             e = 1 + t - kappa (link 3 read backwards: the eraser's share of this sample's bare clean-up)
  D                        the writer's selection step read through l* = 1/e (F593); central healthy value D0 ~ 77.5, types differ (F594, F596)
  drive_slope / drive_law  within-sample ATP equivalents per restore on ln l, beside link 2's derived -DRIVE_COEF (1 - L)
Recipes are the desk-verified ones (jobs/s1l_reach.py reach 60; jobs/bare_meter.py; jobs/traffic_read.py + traffic_judge.py)."""
import numpy as np
import stage_law_sphere as LS
import stage_law_constants as LC

import json, os
BX = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001)
REACH = 60
def layout(cell, r=None):
    """The named cell's layout from the atlas v3 dictionary (tier0/dictionary.json, opened through stage_iamcell_atlas with its manifest check;
    measured by role): its layout loose share L_ref and its own bare-side response kappa (wiring 2026-12-09, ### WIRE-MAINT). A cell the dictionary
    gives no kappa takes the law module's KAPPA_POOLED and is flagged (kappa_pooled True); no cell named, a cell not in the dictionary, or no
    atlas v3: no L_ref (no shift, stated) and KAPPA_POOLED, flagged. Nothing is fitted here."""
    out = dict(L=None, kappa=float(LC.KAPPA_POOLED), cell=None, kappa_pooled=True,
               kappa_source="the law module's KAPPA_POOLED (no kappa of this cell's own in the atlas v3 dictionary)", L_source="none")
    try:
        import stage_iamcell_atlas as V3
        rr = V3.root(r)
        if rr is None: out["L_source"] = "atlas v3 not available (IAMCELL_ATLAS not set)"; return out
        if not cell: out["L_source"] = "no cell named"; return out
        D = json.load(open(V3.checked(rr, "tier0/dictionary.json")))["cells"]; by = {LS._norm(c): c for c in D}
        c = by.get(LS._norm(cell))
        if c is None: out["L_source"] = f"{cell} is not in the atlas v3 dictionary"; return out
        d = D[c] or {}; out["cell"] = c
        if d.get("L") is not None: out.update(L=float(d["L"]), L_source="atlas v3 dictionary")
        else: out["L_source"] = "the atlas v3 dictionary gives this cell no L"
        if d.get("kappa") is not None: out.update(kappa=float(d["kappa"]), kappa_pooled=False, kappa_source="atlas v3 dictionary (the cell's own)")
    except Exception as e:
        out["L_source"] = f"atlas v3 dictionary not read: {type(e).__name__}: {e}"[:200]
    return out

def layout_L(cell, r=None):
    """The named cell's layout loose share L_ref and its dictionary name, (None, None) when absent (kept for older callers; see layout())."""
    y = layout(cell, r)
    return (y["L"], y["cell"]) if y["L"] is not None else (None, None)

def score(rec, cell, ref=None, r=None):
    """The bare-side score on IAM's Law (wiring edit 2026-12-09, ### WIRE-BARE; ### WIRE-MAINT: the cell's own kappa). The sample's writer's selection
    step D (its own bare line read through l* = 1/e) against the LAW'S D at this sample:
        ln D_law = LND_LAW(NB_BARE(kappa, L), L, L_ref)   (LND_LEVEL = E_law + 1 from M, plus the law's bare amount, plus the layout shift),
    with kappa the named cell's OWN response from the atlas v3 dictionary (KAPPA_POOLED only where the cell has none, flagged), L the sample's
    loose share, L_ref the cell's layout loose share (no shift when the cell has no layout, stated). The score is D_law / D: the sample's stray
    writing at unmethylated CpGs over the law's (1 = the law; right of 1 = more writing). Its standard error is the counting error of the
    sample's own bare line; the operating half-width is OPERATING_HALFWIDTH(counting se, SD_PERSON_LND_BARE) (k = 2). Beside it, each bare bin
    against LND_DOMAIN at its own looseness (plus the same layout shift). The sample's own measured n_b and kappa are reported beside the law's,
    never used as the law. No control samples and no measured per-type D enter.
    ref: optional layout override, a dict shaped as layout()'s, or a tuple (L_ref, name) / (L_ref, kappa, name); r: the atlas folder (else IAMCELL_ATLAS)."""
    lnD = rec.get("lnD")
    if lnD is None or not np.isfinite(lnD): return dict(status="NOT_RUN", reason="no bare line (fewer than 3 usable bins)")
    L = rec.get("L")
    if L is None or not np.isfinite(L) or not (0 < float(L) < 1): return dict(status="NOT_RUN", reason="the law's D needs the sample's loose share L (PMD fraction)")
    if isinstance(ref, dict): lay = ref
    elif isinstance(ref, tuple):
        lay = dict(L=ref[0], kappa=(float(ref[1]) if len(ref) > 2 else float(LC.KAPPA_POOLED)), cell=ref[-1], kappa_pooled=len(ref) <= 2,
                   kappa_source=("given" if len(ref) > 2 else "the law module's KAPPA_POOLED"), L_source="given")
    else: lay = layout(cell, r)
    Lx = float(L); Lr = float(lay["L"]) if lay.get("L") is not None else Lx; k = float(lay["kappa"])
    nb_law = float(LC.NB_BARE(k, Lx)); law = float(LC.LND_LAW(nb_law, Lx, Lr)); shift = float(LC.LND_SHIFT(Lx, Lr))   # the law module's functions (IAM-Web eq:NB_BARE, eq:LND_LAW, eq:LND_SHIFT)
    d = law - float(lnD); sd = float(LC.SD_PERSON_LND_BARE)
    se = rec.get("lnD_counting_se"); se = float(se) if se is not None and np.isfinite(se) else None
    hw = float(LC.OPERATING_HALFWIDTH(se or 0.0, sd)); sc = float(np.exp(d))   # IAM-Web eq:OPERATING_HALFWIDTH
    state = "inside the operating range" if abs(d) <= hw else ("exceedance above" if d > 0 else "exceedance below")
    bins = []
    for b in rec.get("bare_bins") or []:
        rr_ = b.get("stray_rate_meter_removed")
        if rr_ is not None and 0 < rr_ < 1:
            lm = float(_E(rr_)); ll = float(LC.LND_DOMAIN(float(b["x"]), Lx, k)) + shift   # IAM-Web eq:LND_DOMAIN at the bin's own looseness
            bins.append(dict(x=round(float(b["x"]), 5), lnD_measured=round(lm, 4), lnD_law=round(ll, 4), ratio_to_law_strays=round(float(np.exp(ll - lm)), 4), strays=b.get("strays")))
    flags = (["kappa pooled: this cell has no kappa of its own in the atlas v3 dictionary"] if lay.get("kappa_pooled") else []) + \
            ([] if lay.get("L") is not None else ["no layout shift: " + str(lay.get("L_source"))])
    return dict(status="OK", against="IAM's Law at this sample (no control samples)", reading="de novo methylation rate at unmethylated CpGs on IAM's Law (D_law / D)",
                bare_score=round(sc, 4), bare_score_se=(round(sc * se, 4) if se is not None else None), state=state,
                operating_halfwidth_lnD=round(hw, 4), operating_range=[round(float(np.exp(-hw)), 4), round(float(np.exp(hw)), 4)],
                D=round(float(np.exp(lnD)), 3), D_law=round(float(np.exp(law)), 3), lnD=round(float(lnD), 4), lnD_law=round(law, 4),
                lnD_law_terms=dict(LND_LEVEL=round(float(LC.LND_LEVEL), 4), n_b_law=round(nb_law, 4), L_shift=round(shift, 4)),
                kappa=round(k, 4), kappa_pooled=bool(lay.get("kappa_pooled")), kappa_source=lay.get("kappa_source"),
                n_b_sample=(rec.get("bare_line") or {}).get("n_b"), kappa_sample=rec.get("kappa"),
                L_sample=round(Lx, 4), L_layout=lay.get("L"), L_source=lay.get("L_source"), layout_cell=lay.get("cell"),
                L_shift_law="ln((1 - L_layout)/(1 - L_sample)), coefficient 1 (derived)" if lay.get("L") is not None else "not applied: no layout for this cell in the atlas v3",
                more_writing_lnD=round(d, 4), ratio_to_law_strays=round(sc, 4), counting_se_lnD=(round(se, 4) if se is not None else None),
                person_width_lnD=sd, exceedance=bool(abs(d) > hw), bins_vs_law=bins, flags=flags,
                what="the sample's stray writing at unmethylated CpGs over IAM's Law's at this sample (1 = the law); right of 1 = more writing; beyond the operating range = an exceedance to monitor and re-check")


def _E(e):
    return LC.E_OF_EPS(e)   # the law module's function (IAM-Web eq:E_OF_EPS)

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
    """ATP equivalents per restore that the slow-write rule needs for held error e: x with ln(g/f)(x) = ln((1-e)/e), divided by M."""
    target = _E(e); lo, hi = 1e-3, 500.0
    f = lambda w: np.log(LC.ODDS_OF_PUSH(w)) - target   # the law module's slow-write rule (IAM-Web eq:ODDS_OF_PUSH)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return float(LC.COINS_OF_PUSH(0.5 * (lo + hi)))

def held_line_forward(x, opp, err, eps_law_unit):
    """K13 / K14 (decision 2026-12-11; bars written before the run): the held line's amount read like for like. The chain's bins (BX) and its
    weighted line on E_OF_EPS are fitted twice, at the same units binned by the same counted looseness x: once on the observed losses, once on
    the law's expected losses, opportunities x EPS_LAB(the law's held error at the unit) (the law pushed through the same counter and bins, the
    F702 principle applied to the slope). The ratio is the held amount on the law's scale, 1 on the law; the counter's bend and the depth
    dilution of x enter both fits alike. Returns dict(n_h_observed, n_h_law_through_counter, ratio)."""
    x = np.asarray(x, float); o = np.asarray(opp, float); e = np.asarray(err, float)
    ee = o * np.asarray(LC.EPS_LAB(np.asarray(eps_law_unit, float)), float); ok = np.isfinite(x) & np.isfinite(ee) & (o > 0)
    def fit(ev):
        hb = []
        for b0, b1 in zip(BX[:-1], BX[1:]):
            m = ok & (x >= b0) & (x < b1); oo = o[m].sum(); s = ev[m].sum()
            if oo > 0 and s > 0: hb.append(((o[m] * x[m]).sum() / oo, s / oo, s))
        if len(hb) < 3: return float("nan")
        hx, hr, hw = map(np.array, zip(*hb)); return -_wfit(hx, _E(hr), hw)[1]
    no, ne = fit(e), fit(ee)
    return dict(n_h_observed=float(no), n_h_law_through_counter=float(ne), ratio=float(no / ne) if np.isfinite(ne) and ne > 0 else float("nan"))

def read(C, ref, loose_share, uu_units, pileup_mask, min_calls=20, eps_unit=None):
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
    x = xwin(u, REACH); ok = np.isfinite(x); u, x = u[ok], x[ok]; x_raw = x.copy()
    x, lam_h = LS.dilution_calibrate(x, nwin(u, REACH))   # K14 (edit 379): depth dilution, held side
    hb = []
    for b0, b1 in zip(BX[:-1], BX[1:]):
        m = (x >= b0) & (x < b1); o = opp[u[m]].sum(); e = err[u[m]].sum()
        if o > 0 and e > 0: hb.append((float((opp[u[m]] * x[m]).sum() / o), e / o, e))
    out["held_bins"] = [dict(x=a, err_rate=b, errors=c) for a, b, c in hb]
    if eps_unit is not None:   # K13 / K14 (decision 2026-12-11): the held amount like for like, the law pushed through the same counter and bins
        ev = np.asarray(eps_unit, float); kk = u < len(ev)
        fw = held_line_forward(x_raw[kk], opp[u[kk]], err[u[kk]], ev[u[kk]])
        out["held_amount_on_law"] = dict(fw, what="held-line amount, observed over the law's expected losses through the same counter and bins (1 on the law)",
                                         law_level="the law's held error at each pixel from the atlas v3 layout in the sample's shares (expect_v3), times the laboratory term")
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
                   bare_line=dict(a=a_b, n_b=n_b), lnD=LC.LND_AT_LSTAR(a_b, n_b), D=float(np.exp(LC.LND_AT_LSTAR(a_b, n_b))), lnD_counting_se=_counting_se_lnD(bx, bw),
                   lnD_less_nb=LC.LND_AT_LSTAR(a_b, n_b) - n_b, lnD_less_nb_law=LC.LND_LEVEL)   # edit 367: the level against the derived ln(g/f) + 1 (F601, F616)
        c = np.array([_coins(e) for e in hr]); out["drive_slope"] = _wfit(hx, c, hw)[1]
        out["drive_law"] = LC.DRIVE_SLOPE(loose_share) if loose_share is not None else None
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
            try: out["t_se"] = float(np.sqrt(np.linalg.inv((X * (w * w)[:, None]).T @ X)[-1, -1]))   # SE-FOR-ALL: counting variance 1/count per row (stage_se_fill widens it)
            except Exception: pass
    out["t"] = t
    if "kappa" in out and np.isfinite(t): out["eraser_share"] = 1 + t - out["kappa"]
    return out
