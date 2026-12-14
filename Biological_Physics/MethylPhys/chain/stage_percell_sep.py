"""Each cell on IAM's Law by component separation (PERCELL-VISIBILITY, 2026-12-13).

The unique-runs reading (stage_percell_law) scores each cell only where no other called cell holds the CpG, so on cell-free DNA few molecules count.
Here every CpG that all called cells hold is used. At such a CpG the sample's expected unmethylated fraction is a linear mix of the cells' held
errors on the law:

    y_i = b + sum_c g_c eps_c,i ,   g_c = T f_c a_c

eps_c,i the law's held error of cell c at CpG i (the atlas v3 law_level layer holds 1 - eps at held CpGs), f_c the Deconvolver's share, T the
atlas laboratory's term on held calls (ATLAS_TERM_LAW), a_c the cell's maintenance reading on the law (1 = on the law; right of 1 more loss),
and b the loss no called cell explains (an unnamed cell's writing, conversion). The cells' eps patterns differ across CpGs because each cell has
its own domain looseness, so a weighted least-squares fit of y on the eps patterns and a constant separates the cells (the constrained linear
combination of component separation, with known mixing). a_c = g_c / (T f_c).

Weights: each site's counting variance q(1 - q)/n plus the person term sum_c f_c^2 sigma2_c,i from noise map 1 (the atlas's donor halves less
their counting part, tier1 sigma2). With both, the Pearson dispersion should read near 1; it is reported as the check that the noise maps do their job.
Uncertainty: counting, from the fit's covariance scaled by the Pearson dispersion when it exceeds 1; shares, from each share's standard
error carried through a_c = g_c / (T f_c) (the shares' covariance enters only through f_c; the fit itself does not depend on the shares).
A cell is reported NOT ASSESSABLE when its eps pattern is not separable from the others' (its own variance inflation above VIF_MAX).
"""
import numpy as np
import stage_law_constants as LC

MIN_SITES = 1000          # all-held CpGs with calls
VIF_MAX = 50.0            # a cell whose eps pattern is this collinear with the others' is not separable
MIN_CALLS = 1


INFL = None   # set by read: 1 + (covariance factor - 1) x the person term's share of the site variance


def fit(E, n, u, f, T, sd_f=None, S2=None, off=None, phi_ref=None):
    """Core. E: sites x K law held errors of the K called cells (all held at every site); n: calls per site; u: unmethylated calls per site;
    f: the K shares; T: the laboratory's term; sd_f: the shares' standard errors (or None). Returns a_c with counting and share errors."""
    E = np.asarray(E, float); n = np.asarray(n, float); u = np.asarray(u, float); f = np.asarray(f, float); K = E.shape[1]
    ok = (n >= MIN_CALLS) & np.all(np.isfinite(E), 1)
    E, n, u = E[ok], n[ok], u[ok]
    off = np.zeros(len(n)) if off is None else np.asarray(off, float)[ok]   # UNKNOWN-CELL: the unknown cell's expected loss, a known part on the law
    S2 = None if S2 is None else np.clip(np.nan_to_num(np.asarray(S2, float)[ok], nan=0.0), 0.0, None)   # noise map 1's person variance per site and cell (floored at 0 per site)
    if len(n) < MIN_SITES: return dict(status="NOT_ASSESSABLE", reason=f"{len(n)} all-held CpGs with calls; at least {MIN_SITES} needed", sites=int(len(n)))
    y = u / n - off
    q0 = np.clip(T * E @ f + off, 1e-5, 0.5)                       # the law's expected loss at each site (a = 1, b = 0): the weights' variance
    vp = (S2 ** 1 @ (f ** 2)) if S2 is not None else 0.0          # the person term: sum_c f_c^2 sigma2_c,i (noise map 1)
    w = 1.0 / (q0 * (1 - q0) / n + vp)
    X = np.column_stack([E, np.ones(len(y))])                 # K cells and the unexplained loss b
    XtW = X.T * w; A = XtW @ X; bvec = XtW @ y
    try: Ai = np.linalg.inv(A)
    except np.linalg.LinAlgError: return dict(status="NOT_ASSESSABLE", reason="the cells' held-error patterns are not separable (singular)", sites=int(len(n)))
    beta = Ai @ bvec; r = y - X @ beta
    dof = max(len(y) - K - 1, 1); phi_raw = float((w * r * r).sum() / dof); phi = max(1.0, phi_raw)    # Pearson dispersion, never below binomial
    _pr = float(phi_ref) if phi_ref else 1.0   # 2026-12-14: the sample's own copy overdispersion, from its read halves at these same CpGs
    phi_hi = _pr * (1 + 2 * np.sqrt(2.0 / dof))   # UNKNOWN-CELL: beyond the sample's own measured noise at k = 2, the fit is missing a component
    cov = phi * Ai * (INFL if INFL is not None else 1.0)   # the covariance along the genome (AT08) widens the person part
    # separability: each cell's variance inflation from the weighted, centred design
    Xc = E - np.average(E, axis=0, weights=w); C = (Xc.T * w) @ Xc; d = np.sqrt(np.diag(C))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = C / np.outer(d, d); vif = np.diag(np.linalg.pinv(R)) if K > 1 else np.ones(1)
    out = {}
    for c in range(K):
        g, sg = beta[c], float(np.sqrt(cov[c, c]))
        if f[c] <= 0: out[c] = dict(status="NOT_ASSESSABLE", reason="share 0"); continue
        a = g / (T * f[c]); se_count = sg / (T * f[c])
        se_share = abs(a) * (float(sd_f[c]) / f[c]) if sd_f is not None and sd_f[c] is not None else None
        se = float(np.sqrt(se_count ** 2 + (se_share or 0.0) ** 2))
        st = "OK" if vif[c] <= VIF_MAX else "NOT_ASSESSABLE"
        if st == "OK" and phi_raw > phi_hi: st = "MODEL_INCOMPLETE"
        out[c] = dict(status=st, A_sep=round(float(a), 4), A_se=round(se, 4), se_counting=round(float(se_count), 4),
                      se_share=None if se_share is None else round(float(se_share), 4), vif=round(float(vif[c]), 2),
                      **({} if st == "OK" else dict(reason=(f"the fit's dispersion {phi_raw:.2f} exceeds the sample's own measured noise {phi_hi:.3f} (read halves at these CpGs, k = 2): a writer the shares do not name is present; the value is kept, not reported as the cell's score"
                                                            if st == "MODEL_INCOMPLETE" else f"held-error pattern collinear with the other cells' (variance inflation {vif[c]:.0f} > {VIF_MAX:.0f})"))))
    return dict(status="OK", cells=out, unexplained_loss=round(float(beta[K]), 6), unexplained_loss_se=round(float(np.sqrt(cov[K, K])), 6),
                dispersion=round(phi, 3), dispersion_raw=round(phi_raw, 3), dispersion_counting_limit=round(float(phi_hi), 4), dispersion_read_halves=round(_pr, 4), person_term=S2 is not None, sites=int(len(y)), calls=float(n.sum()))


def _infl(idx, E, n, S2, f, T, cols, r):
    """1 + (F - 1) x p: F the share-weighted covariance factor (stage_atlas_layers.sum_factor) at the mean run of consecutive CpG indices used,
    p the person term's mean share of each site's variance. None when no cell has a measured correlation by lag."""
    try:
        import stage_atlas_layers as AL, stage_iamcell_atlas as V3
        D = AL._dictionary(V3.root(r))["cells"]; idx = np.sort(idx); br = np.nonzero(np.diff(idx) != 1)[0]; runs = np.diff(np.r_[-1, br, len(idx) - 1])
        L = max(1, int(round(float((runs * runs).sum() / runs.sum()))))
        Fs = [(fc, AL.sum_factor(D[c]["person_covariance_by_lag"], L)) for c, fc in zip(cols, f) if (D.get(c) or {}).get("person_covariance_by_lag")]
        if not Fs: return None
        F = sum(a * b for a, b in Fs) / sum(a for a, _ in Fs)
        q0 = np.clip(T * E @ f, 1e-5, 0.5); vp = np.clip(np.nan_to_num(S2, nan=0.0), 0, None) @ (f ** 2); p = float(np.mean(vp / (vp + q0 * (1 - q0) / n)))
        return round(float(max(1.0, 1 + (F - 1) * p)), 4)
    except Exception: return None


def read(Ccpg, shares, share_sd=None, r=None, min_share=0.0, unknown_share=None, background_share=None, background_level=None):
    """Ccpg: the sample's per-CpG counts (stage_law_sphere.count_pat_cpg: meth_a, calls_a, meth_b, calls_b); shares: {cell: share} from Stage D21
    (called cells); share_sd: {cell: standard error} (from the Deconvolver's bootstrap intervals); r: the atlas v3 folder."""
    import stage_iamcell_atlas as V3, stage_law_sphere as LS
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS)")
    if Ccpg is None: return dict(status="NOT_RUN", reason="needs the sample's per-CpG counts (a sequencing molecule file)")
    s, miss = LS.match_cells(shares, V3.cells(r))
    cols = [c for c, v in s.items() if v > min_share]
    if not cols: return dict(status="NOT_RUN", reason="no called cell matches an atlas v3 cell")
    T = float(LC.ATLAS_TERM_LAW); f = np.array([s[c] for c in cols]); tot = f.sum()
    fu = float(unknown_share) if unknown_share is not None and 0 < float(unknown_share) < 1 else 0.0   # UNKNOWN-CELL: the Deconvolver's unknown share
    fb = float(background_share) if background_share is not None and 0 < float(background_share) < 1 else 0.0   # AT17: the Deconvolver's background share
    f = f / tot * max(1 - fu - fb, 1e-6) if tot > 0 else f
    sdl = {str(k).strip().lower(): v for k, v in (share_sd or {}).items()}
    sd_f = np.array([sdl.get(c.strip().lower()) if sdl.get(c.strip().lower()) is not None else np.nan for c in cols], float)
    sd_f = None if not np.isfinite(sd_f).any() else np.where(np.isfinite(sd_f), sd_f, 0.0)
    calls = Ccpg["calls_a"] + Ccpg["calls_b"]; meth = Ccpg["meth_a"] + Ccpg["meth_b"]
    Es, ns, us, Ss, Is = [], [], [], [], []
    chroms = sorted({p.split("/")[-1][len("law_level_"):-len(".parquet")] for p in V3.manifest(r) if p.startswith("tier1/law_level/")})
    for ch in chroms:
        L = V3.layer("law_level", ch, cols, r=r); K = V3.layer("cls", ch, cols, r=r); SG = V3.layer("sigma2", ch, cols, r=r)   # noise map 1's person variance
        i = L["cpg"].to_numpy(np.int64); ok = (i >= 1) & (i < len(calls))
        lv = L[cols].to_numpy(float); cl = K[cols].to_numpy(np.int64)
        held = np.all(cl == 1, 1) & np.all(np.isfinite(lv), 1) & ok
        if not held.any(): continue
        ii = i[held]; nn = calls[ii]; keep = nn > 0
        Es.append(1 - lv[held][keep]); ns.append(nn[keep]); us.append((calls[ii] - meth[ii])[keep]); Ss.append(SG[cols].to_numpy(float)[held][keep]); Is.append(ii[keep])
    if not Es: return dict(status="NOT_ASSESSABLE", reason="no CpG held by every called cell carries calls")
    global INFL
    INFL = _infl(np.concatenate(Is) if Is else None, np.vstack(Es), np.concatenate(ns), np.vstack(Ss), f, T, cols, r)
    E_ = np.vstack(Es); off = (fu * T * E_.mean(1) if fu > 0 else 0.0) + fb * (1 - (float(background_level) if background_level is not None else 0.0))   # unknown on the law; background at the Deconvolver's own level
    off = None if np.isscalar(off) and off == 0 else np.broadcast_to(np.asarray(off, float), (E_.shape[0],)).copy()
    try:   # 2026-12-14: the copy overdispersion measured on the same CpGs (the sample's two read halves), the noise the fit's scatter is judged against
        import stage_deconv_tools as _DT; _mp = _DT.measure_phi(Ccpg, units=np.concatenate(Is)); phi_ref = _mp.get("phi") if _mp.get("measured") else None
    except Exception: _mp, phi_ref = dict(measured=False), None
    res = fit(E_, np.concatenate(ns), np.concatenate(us), f, T, sd_f, S2=np.vstack(Ss), off=off, phi_ref=phi_ref); res["covariance_inflation"] = INFL; INFL = None
    res["read_halves"] = {k: v for k, v in _mp.items() if k != "note"}
    res["unknown_share_used"] = round(fu, 5); res["background_share_used"] = round(fb, 5)
    if res.get("status") == "OK":
        res["cells"] = {cols[k]: dict(share=round(float(f[k]), 4), **v) for k, v in res["cells"].items()}
    res.update(label="each cell on IAM's Law by component separation (every CpG all called cells hold; atlas v3)", laboratory_term=T,
               unmatched_cells=miss, rule="y = b + sum_c T f_c a_c eps_c at all-held CpGs, weighted least squares; a_c = g_c / (T f_c); "
               "counting error scaled by the Pearson dispersion; the share's standard error carried through f_c")
    return res
