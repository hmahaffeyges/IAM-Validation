"""Stage: EACH CELL IN A MIXTURE, SCORED ON IAM'S LAW (IAMCell readings B16 held, B17 bare, B18 score first; register ### PERCELL-LAW plan;
long form 1d.A5; framework section 15). Identify first, then score: the Deconvolver says which cells are present and their shares; this stage
scores each present cell on the law at its own UNIQUE RUNS from the new atlas (runs where only that cell is bare, or only that cell holds),
so its score does not come out of unmixing (F656) and every molecule is weighed CpG by CpG (F662).

THE MODEL, per present cell X, over the molecules that overlap X's unique runs (calls y at CpGs i of the run):
  P(y) = pi_X prod_i Bern(y_i; p_X) + (1 - pi_X) sum_o w_o prod_i Bern(y_i; p_o,i)
  p_X: held run, 1 - eps_X (X's own held error, fitted); bare run, q_X (X's own stray rate, fitted).
  p_o,i: every OTHER present cell's level at CpG i FROM THE LAW where its class is held (1 - q, q = T eps(x_o,i, L_o)) or bare (1/(1 + D_o,i)),
         its measured atlas level where loose or unclassed (layout, measured by role); w_o its Deconvolver share among the others.
  EM for (pi_X, eps_X or q_X); the standard error of the rate from the observed information.
THE SCORES (1 = the law's reference point; right of 1 = more writing):
  held  A_X = theta_X / (T mean_i q(x_X,i, L_X)): theta_X the fitted per-CALL loss, q the law's per-call loss, q = eps(x, L) = EPS_DOMAIN
        (stage_law_sphere.loss_of_eps; F702: like with like), T = ATLAS_TERM_LAW (laboratory, by role) applied through A_CONTROL_FREE
  bare  B_X = (q_X - meter) / mean_i 1/(1 + D_X,i),  ln D_X,i = LND_LEVEL + n_b - n_b ln(x_X,i / l*),  n_b = kappa_X Q_CELL (1 - L_X)
        meter = the sample's mark rate at the all-bare CpGs in EXCESS of the law's own strays there (meter_excess, F702), floored at 0
  L_X, kappa_X: the cell's own from the atlas v3 dictionary (measured by role); a cell without kappa takes the law module's KAPPA_POOLED, flagged;
  a cell without L is NOT ASSESSABLE (A9, 2026-12-11: no typed L) and enters others' mixtures at its measured atlas level.
SCORE FIRST (B18): at CpGs every classed cell keeps bare, the sample's written calls and fully written molecules per million, read before
any cell is identified (the plasma zero, F536).
Development reading on the information-sphere branch; no sample is read with it before the known-answer pass and the author's sign-off."""
import os, json, numpy as np
import stage_law_constants as LC
import stage_iamcell_atlas as V3   # wiring edit 2026-12-09: the reference is the atlas v3's tier0/percell_ref_v3.npz
import stage_law_sphere as LS   # F702: the law's per-call loss (loss_of_eps), the chain's one conversion

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA_POOLED = LC.KAPPA_POOLED   # wiring edit 2026-12-09: from the law module (a measured input there), no longer typed here
MIN_MOLECULES = 30            # molecules at a cell's runs below which its score is NOT ASSESSABLE (counting, not physics)
EM_ITER, EM_TOL = 300, 1e-9
NULL_CELLS = 24              # uncalled cells read for the in-sample stand-in null (2026-12-15)

def load_ref(path=None):
    """The per-cell reference: the given path, else the atlas v3's tier0/percell_ref_v3.npz (checked against its manifest); None when neither exists."""
    if path is None:
        if V3.root() is None: return None
        path = V3.tier0("percell_ref_v3.npz")
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}

def cell_params(cells, classed_L=None, r=None):
    """Each cell's layout loose share L and kappa from the atlas v3 dictionary (tier0/dictionary.json, measured by role; wiring edit 2026-12-09).
    A cell the dictionary gives no kappa takes the law module's KAPPA_POOLED, flagged. A cell the dictionary gives no L is NOT ASSESSABLE on
    the law (A9, 2026-12-11): L None, assessable False, the reason stated; no L is typed or borrowed (classed_L is no longer read)."""
    D = {}
    if V3.root(r) is not None: D = json.load(open(V3.tier0("dictionary.json", r=r)))["cells"]
    out = {}
    for c in cells:
        d = D.get(str(c)) or {}; L = d.get("L"); k = d.get("kappa")
        if L is None:
            out[str(c)] = dict(L=None, kappa=float(k) if k is not None else KAPPA_POOLED, assessable=False,
                               source="NOT ASSESSABLE: the atlas v3 dictionary gives no loose share L for this cell, so its law levels cannot be formed (no L is typed)")
            continue
        out[str(c)] = dict(L=float(L), kappa=float(k) if k is not None else KAPPA_POOLED, assessable=True,
                           source="atlas v3 dictionary" if k is not None else "atlas v3 dictionary with kappa pooled (law module)")
    return out

def law_levels(ref, params):
    """per cell per reference CpG: the level the law (or the layout) gives; and the held error / stray level for the cell itself."""
    cells = [str(c) for c in ref["cells"]]; cls = ref["cls"]; x = np.clip(ref["x250"].astype(np.float64) / 250.0, 1e-3, 1.0)
    lvl = np.where(ref["lvl"] == 65535, np.nan, ref["lvl"].astype(np.float64) / 65534.0)
    P = np.empty(cls.shape); EPS = np.empty(cls.shape); STR = np.empty(cls.shape)
    for j, c in enumerate(cells):
        L, k = params[c]["L"], params[c]["kappa"]
        if L is None:   # A9 (2026-12-11): no L in the dictionary, no law level; the cell enters others' mixtures at its measured atlas level (0.5 where none)
            EPS[j] = np.nan; STR[j] = np.nan; P[j] = np.where(np.isfinite(lvl[j]), lvl[j], 0.5); continue
        eps = np.asarray(LC.EPS_DOMAIN(x[j], L), dtype=np.float64); stray = np.asarray(LC.STRAY_DOMAIN(x[j], L, k), dtype=np.float64)   # law-module functions (IAM-Web eq:EPS_DOMAIN, eq:STRAY_DOMAIN)
        EPS[j] = eps; STR[j] = stray
        P[j] = np.where(cls[j] == 1, 1 - LS.loss_of_eps(LC.EPS_LAB(eps)), np.where(cls[j] == 2, stray, np.where(np.isfinite(lvl[j]), lvl[j], 0.5)))
    return np.clip(P, 1e-6, 1 - 1e-6), EPS, STR

def gather(lines, ref, aside=None):
    """molecules overlapping each unique run: per run, a list of (reference column indices, calls 1 = methylated, weight)."""
    lo, hi, cpg = ref["run_lo"], ref["run_hi"], ref["cpg"]; order = np.argsort(lo); los = lo[order]; his_max = np.maximum.accumulate(hi[order])
    out = {}; allbare = ref["allbare"]; ab = dict(calls=0, meth=0, mols=0, full=0, site_calls=np.zeros(len(allbare)), site_meth=np.zeros(len(allbare)))
    import bisect; _lo = los.tolist(); _hm = his_max.tolist(); _ab = np.asarray(allbare).tolist()
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        _i0 = int(p[1]); _e = _i0 + len(p[2]) - 1; _s = bisect.bisect_right(_lo, _e); _a = bisect.bisect_left(_ab, _i0)
        if not ((_s > 0 and _hm[_s - 1] >= _i0) or (_a < len(_ab) and _ab[_a] <= _e)): continue   # touches no unique run and no all-bare site
        i0, pat, w = int(p[1]), p[2], int(p[3]); pos = np.array([i0 + q for q, ch in enumerate(pat) if ch != "."], np.int64)
        if not len(pos): continue
        y = np.array([1 if ch == "C" else 0 for ch in pat if ch != "."], np.int8)
        if aside is not None:   # the masks (AT16, 2026-12-13): set-aside CpGs (sex chromosomes, chrM, allelic candidates) leave the per-cell reading
            keep = ~aside[np.clip(pos, 0, len(aside) - 1)]
            if not keep.all(): pos, y = pos[keep], y[keep]
            if not len(pos): continue
        if len(allbare): a = np.searchsorted(allbare, pos); inb = (a < len(allbare)) & (allbare[np.minimum(a, len(allbare) - 1)] == pos)
        else: inb = np.zeros(len(pos), bool)   # wiring check W2 (2026-12-09): a reference with no all-bare sites no longer fails
        if inb.any():
            ab["calls"] += int(inb.sum()) * w; ab["meth"] += int(y[inb].sum()) * w
            np.add.at(ab["site_calls"], a[inb], w); np.add.at(ab["site_meth"], a[inb], w * y[inb])   # F702: per all-bare CpG, for the meter's law level
            if inb.sum() >= 3: ab["mols"] += w; ab["full"] += w * int(y[inb].all())
        s = np.searchsorted(los, pos[-1], "right")
        k = s - 1
        while k >= 0 and his_max[k] >= pos[0]:
            r = order[k]
            if hi[r] >= pos[0] and lo[r] <= pos[-1]:
                m = (pos >= lo[r]) & (pos <= hi[r])
                col = np.searchsorted(cpg, pos[m]); out.setdefault(int(r), []).append((col, y[m], w))
            k -= 1
    return out, ab

RATE_FLOOR_FIT = 1e-5   # the EM's rate stops at 1e-6; a fitted rate at or below this sits at the bound (no event on the cell's calls)


def at_bound(fit, ref_rate, held=True):
    """A fit at its lower bound is not a reading (2026-12-15, F714): with no loss (held) or stray mark (bare) on the cell's effective calls the
    fitted rate stops at the EM's bound and its counting uncertainty has no meaning. Returns None when the rate is a reading; otherwise the
    NOT_ASSESSABLE row with the one-sided 95 % upper limit a zero count allows (3 events over the effective calls), on the same scale as the score."""
    if fit is None or fit.get("rate") is None or fit["rate"] > RATE_FLOOR_FIT: return None
    eff = float(fit.get("effective_calls") or 0.0); up = (3.0 / eff) if eff > 0 else None
    lim = (LC.A_CONTROL_FREE(up, ref_rate) if held else up / ref_rate) if (up is not None and ref_rate) else None
    return dict(status="NOT_ASSESSABLE", reason=f"no {'loss' if held else 'stray mark'} on the cell's {eff:.1f} effective calls (the law expects {eff * ref_rate:.2f}); "
                "the fit sits at its bound, so only an upper limit is read", upper_limit_95=None if lim is None else round(float(lim), 4),
                effective_calls=round(eff, 2), molecules=fit.get("molecules"), pi=fit.get("pi"))


def em_cell(mols, pX_of, Pothers, w_o, held, surface=True):
    """EM over one cell's molecules, each read by origin (decision 2026-12-12): mols list of (cols, y, w); Pothers[o, col]. Three components:
      X        the cell, every call at its own fitted rate (held: loss rate; bare: mark rate);
      others   the other called cells at their law levels, in their Deconvolver shares;
      surface  writing no called cell gives: every call at a coin flip, the law's full surface (the gauge's right end). A molecule from a cell the
               atlas does not name (a tumor's, in a loose stretch) is read here, kept and counted, never taken as the cell's losses.
    Returns pi (the cell's share of the molecules), pi_surface, rate, se. surface=False gives the two-component fit."""
    if not mols: return None
    lB = []; K = []; N = []; W = []
    KA, NA, L0 = [], [], []   # all calls (for the full surface) and the fixed part of the cell's own likelihood (2026-12-14, origin-tagged molecules)
    for m in mols:
        cols, y, w = m[0], m[1], m[2]; f = m[3] if len(m) > 3 else None
        po = Pothers[:, cols]; lb = (y * np.log(po) + (1 - y) * np.log(1 - po)).sum(1)
        mx = lb.max(); lB.append(mx + np.log((w_o * np.exp(lb - mx)).sum())); W.append(w); KA.append(int(y.sum())); NA.append(len(y))
        if f is None: K.append(int(y.sum())); N.append(len(y)); L0.append(0.0)
        else:   # the calls that tag the origin (the cell's own unmethylated CpGs) are read at the cell's law level; only the calls it holds are fitted
            px = np.clip(pX_of[cols[~f]], 1e-6, 1 - 1e-6); yy = y[~f]; L0.append(float((yy * np.log(px) + (1 - yy) * np.log(1 - px)).sum()))
            K.append(int(y[f].sum())); N.append(int(f.sum()))
    lB, K, N, W, KA, NA, L0 = map(np.array, (lB, K, N, W, KA, NA, L0)); U = N - K; lev_c = LC.CEILING_EPS   # the full surface's level per call
    lC = KA * np.log(lev_c) + (NA - KA) * np.log(1 - lev_c)
    pi, pc, th = 0.5, (0.02 if surface else 0.0), (0.05 if held else 0.02)
    for _ in range(EM_ITER):
        p = (1 - th) if held else th
        lX = K * np.log(max(p, 1e-9)) + U * np.log(max(1 - p, 1e-9)) + L0
        a = np.log(max(pi, 1e-12)) + lX; b = np.log(max(1 - pi - pc, 1e-12)) + lB; c = (np.log(max(pc, 1e-12)) + lC) if surface else np.full(len(lX), -np.inf)
        m = np.maximum(np.maximum(a, b), c); ea, eb, ec = np.exp(a - m), np.exp(b - m), np.exp(c - m); z = ea + eb + ec
        r, rc = ea / z, ec / z
        pi_n = float((W * r).sum() / W.sum()); pc_n = float((W * rc).sum() / W.sum()) if surface else 0.0
        num = (W * r * (U if held else K)).sum(); den = (W * r * N).sum()
        th_n = float(np.clip(num / den, 1e-6, 1 - 1e-6)) if den > 0 else th
        if abs(pi_n - pi) < EM_TOL and abs(th_n - th) < EM_TOL and abs(pc_n - pc) < EM_TOL: pi, pc, th = pi_n, pc_n, th_n; break
        pi, pc, th = pi_n, pc_n, th_n
    eff = (W * r * N).sum(); se_count = float(np.sqrt(th * (1 - th) / eff)) if eff > 0 else None
    # the unnamed-cell term: an unnamed cell that writes where this cell alone writes, at a similar level, cannot be told from it molecule by molecule;
    # its share there is taken as the share the full surface finds, relative to the cell's, and the rate's uncertainty carries it (in quadrature)
    se_unnamed = float(th * pc / max(pi, 1e-9)) if surface else 0.0
    se = float(np.sqrt(se_count ** 2 + se_unnamed ** 2)) if se_count is not None else None
    return dict(pi=pi, pi_surface=pc, rate=th, se=se, se_counting=se_count, se_unnamed=se_unnamed, molecules=int(W.sum()), calls=int((W * N).sum()), calls_tagging=int((W * (NA - N)).sum()), effective_calls=float(eff),
                surface_molecules=float((W * rc).sum()))


def meter_excess(ab, ref, shares, params, r=None):
    """The meter the de novo score removes (F702): the sample's mark rate at the all-bare CpGs (every classed cell keeps them bare) in EXCESS of
    the law's own strays there, floored at 0:
        meter = max(0, sum_i m_i / sum_i n_i - sum_i n_i sum_c s_c STRAY_DOMAIN(x_c,i, L_c, kappa_c) / sum_i n_i),
    n_i, m_i the sample's calls and marks at all-bare CpG i (gather), s_c the present cells' shares (renormalised), x_c,i from the atlas v3 x250
    layer at those CpGs, L_c and kappa_c each cell's own (cell_params). On a sample drawn on the law (no conversion failure) it is 0 up to
    counting; what it removes is the laboratory's false marks (conversion failure), never the law's own strays."""
    ab_ = np.asarray(ref.get("allbare", []), np.int64); n_i = np.asarray(ab.get("site_calls", []), float); m_i = np.asarray(ab.get("site_meth", []), float)
    if not len(ab_) or not len(n_i) or n_i.sum() <= 0: return dict(meter=0.0, status="NOT_MEASURED", reason="no calls at all-bare CpGs: nothing removed")
    rr = V3.root(r)
    if rr is None: return dict(meter=0.0, status="NOT_MEASURED", reason="atlas v3 not available for the all-bare CpGs' domain looseness: nothing removed")
    noL = sorted(c for c, v in shares.items() if v > 0 and (params.get(c) or {}).get("L") is None)   # A9: cells without L leave the meter's law strays
    cells = sorted(c for c, v in shares.items() if v > 0 and c not in noL)
    if not cells: return dict(meter=0.0, status="NOT_MEASURED", reason="no present cell has its own loose share L: nothing removed", cells_without_L=noL)
    w = np.array([shares[c] for c in cells], float); w = w / w.sum()
    X = np.full((len(ab_), len(cells)), np.nan)
    for f in sorted(V3.manifest(rr)):
        if not f.startswith("tier1/x250/"): continue
        t = V3.layer("x250", f.split("/")[-1][len("x250_"):-len(".parquet")], cells, r=rr, cpg_range=(int(ab_.min()), int(ab_.max())))
        i = t["cpg"].to_numpy(np.int64); k = np.minimum(np.searchsorted(ab_, i), len(ab_) - 1); hit = ab_[k] == i
        if hit.any(): X[k[hit]] = t[cells].to_numpy(np.float64)[hit]
    lawv = np.zeros(len(ab_))
    for j, c in enumerate(cells): lawv += w[j] * np.asarray(LC.STRAY_DOMAIN(np.clip(X[:, j] / 250.0, 1e-3, 1.0), params[c]["L"], params[c]["kappa"]), float)
    ok = np.isfinite(lawv) & (n_i > 0)
    if not ok.any(): return dict(meter=0.0, status="NOT_MEASURED", reason="no all-bare CpG carries a domain looseness in the atlas v3: nothing removed")
    obs = float(m_i[ok].sum() / n_i[ok].sum()); law = float((n_i[ok] * lawv[ok]).sum() / n_i[ok].sum())
    return dict(meter=max(0.0, obs - law), status="OK", mark_rate=round(obs, 7), law_stray=round(law, 7), excess=round(obs - law, 7), sites=int(ok.sum()), calls=float(n_i[ok].sum()),
                cells=cells, cells_without_L=noL, what="the sample's mark rate at the all-bare CpGs less the law's own strays there (floored at 0): the laboratory's false marks")

def meter_conversion(conv=None):
    """The laboratory's false-mark rate removed from the de novo scores (decision 2026-12-12, read by origin): the bisulfite non-conversion rate
    measured where no cell writes, at non-CpG cytosines or on an unmethylated spike-in (conv_fail, conv_fail_lambda). Marks at CpG islands are
    never subtracted: they may be an unnamed cell's writing (a tumor's), which the chain must keep. A .pat file carries no non-CpG calls, so on it
    nothing is removed and the reason is stated."""
    if conv is None or not (conv == conv) or conv < 0:
        return dict(meter=0.0, status="NOT_MEASURED", reason="no non-CpG or spike-in calls in this input (a .pat file carries none): nothing removed; "
                    "marks at islands are never subtracted (they may be an unnamed cell's writing)")
    return dict(meter=float(conv), status="OK", source="non-CpG or spike-in non-conversion (conv_fail)", what="the laboratory's false marks: conversion failure where no cell writes")


def shares_in(shares, c):
    return float({str(k).strip().lower(): v for k, v in shares.items()}.get(str(c).strip().lower(), 0.0))


def person_terms(ref, cells, r=None):
    """Per present cell: noise map 1's person variance (tier1 sigma2, floored at 0) at each reference CpG, and the cell's person correlation by
    lag along the genome (the dictionary's person_covariance_by_lag, from noise map 1). Missing layer or cell: None (the counting error alone)."""
    S2, RHO = {}, {}
    try:
        import stage_atlas_layers as AL; D = AL._dictionary(V3.root(r))["cells"]
        cp = np.asarray(ref["cpg"], np.int64); chroms = sorted({f.split("/")[-1][len("sigma2_"):-len(".parquet")] for f in V3.manifest(V3.root(r)) if f.startswith("tier1/sigma2/")})
        for c in cells:
            v = np.full(len(cp), np.nan)
            for ch in chroms:
                L = V3.layer("sigma2", ch, [c], r=r); i = L["cpg"].to_numpy(np.int64); k = np.searchsorted(i, cp); ok = (k < len(i)) & (i[np.minimum(k, len(i) - 1)] == cp)
                v[ok] = L[c].to_numpy(float)[k[ok]]
            S2[c] = np.clip(np.nan_to_num(v, nan=0.0), 0.0, None); RHO[c] = (D.get(c) or {}).get("person_covariance_by_lag") or None
    except Exception: pass
    return S2, RHO


def person_se(cols, wts, s2, rho):
    """The person term's standard error of a cell's rate over the reference columns used: sqrt(sum_k c_k^2 sigma2_k) / sum_k c_k, c_k the calls at
    column k, times the covariance factor (stage_atlas_layers.sum_factor at the mean run of consecutive columns). None without the map."""
    if s2 is None or not len(cols): return None, None
    ck = np.bincount(cols, weights=wts, minlength=len(s2)); used = np.nonzero(ck)[0]
    var = float((ck[used] ** 2 * s2[used]).sum()) / float(ck[used].sum()) ** 2
    fac = 1.0
    if rho:
        import stage_atlas_layers as AL
        br = np.nonzero(np.diff(used) != 1)[0]; runs = np.diff(np.r_[-1, br, len(used) - 1]); L = int(round(float((runs * runs).sum() / runs.sum()))) if len(runs) else 1
        fac = max(1.0, AL.sum_factor(rho, max(L, 1)))
    return float(np.sqrt(var * fac)), round(fac, 3)



# ===== THE CELLS PRESENT AND ORIGIN-TAGGED MOLECULES (2026-12-14, PERCELL-ROUTES; F712) =====
# The unique runs above are runs no other atlas type holds. Blood cells are held wherever almost every tissue is held, so they have none
# (F706). IAM's Law gives every cell's level at every CpG, so two more routes read a cell's own maintenance, each molecule by its origin:
#   role 1  a CpG the cell holds while EVERY OTHER CELL PRESENT in the sample is unmethylated (runs of at least RUN_MIN, unclassed bridged);
#   role 3  a CpG on the cell's own unmethylated run (unique among the atlas types, or unmethylated in the cell while every other present
#           cell holds it): these calls TAG the molecule's origin and are read at the cell's law level, never fitted;
#   role 2  a CpG the cell holds within FLANK CpGs of a tagging CpG: fitted, on molecules that also carry a tagging call.
FLANK = 20      # CpG indices each side of a tagging CpG searched for CpGs the cell holds (beyond any cfDNA or short-read molecule)
RUN_MIN = 3     # code CpGs in a present-relative run (as the atlas's own runs, jobs/atlas_domains.py)
CHROMS = [f"chr{i}" for i in range(1, 23)]


def _runs(mask, bridge, run_min=RUN_MIN):
    """mask CpGs in runs holding at least run_min of them, bridged across `bridge` CpGs (unclassed)."""
    ok = mask | bridge; e = np.r_[False, ok, False]; st = np.flatnonzero(~e[:-1] & e[1:]); en = np.flatnonzero(e[:-1] & ~e[1:])
    out = np.zeros(len(mask), bool)
    if not len(st): return out
    cs = np.r_[0, np.cumsum(mask)]
    for a, b in zip(st, en):
        if cs[b] - cs[a] >= run_min: out[a:b] = mask[a:b]
    return out


def present_roles(CL, uniq_bare=None, flank=FLANK):
    """CL [C, n] int8, the class (0 unclassed, 1 held, 2 bare, 3 loose) of the C cells present at n consecutive CpGs; uniq_bare [C, n] bool,
    each cell's unique unmethylated runs (or None). Returns role [C, n] int8 (0 unused; 1, 2, 3 as above)."""
    C, n = CL.shape; role = np.zeros((C, n), np.int8)
    for j in range(C):
        oth = [o for o in range(C) if o != j]
        held, bare, unc = CL[j] == 1, CL[j] == 2, CL[j] == 0
        allb = np.logical_and.reduce([CL[o] == 2 for o in oth]) if oth else np.zeros(n, bool)
        allh = np.logical_and.reduce([CL[o] == 1 for o in oth]) if oth else np.zeros(n, bool)
        r1 = _runs(held & allb, unc)
        tag = _runs(bare & allh, unc) | ((uniq_bare[j] & bare) if uniq_bare is not None else False)
        if tag.any():
            near = np.convolve(tag.astype(np.int32), np.ones(2 * flank + 1, np.int32), "same") > 0
            role[j][held & near & ~r1] = 2
        role[j][tag] = 3; role[j][r1] = 1
    return role


def _at_cpgs(D, cols, cpgs, dtype):
    """A tier-1 layer's values (D: cpg and the cell columns) at the CpG indices asked for, cells x CpGs; 0 where the layer has no row."""
    out = np.zeros((len(cols), len(cpgs)), dtype); ci = D["cpg"].to_numpy(np.int64); k = np.searchsorted(ci, cpgs)
    ok = k < len(ci); ok[ok] = ci[k[ok]] == cpgs[ok]
    for j, c in enumerate(cols): out[j, ok] = D[c].to_numpy()[k[ok]]
    return out


def present_ref(present, ref=None, r=None, chroms=CHROMS):
    """The sample's own reference for the cells present (the Deconvolver's called cells): per cell, the CpGs of roles 1-3 with each present
    cell's class, level (m / n) and domain looseness (x250) there, and each cell's intervals covering its own role CpGs (run_cell, run_lo, run_hi,
    1-based CpG index as the .pat). Built from the atlas v3 tier-1 layers cls, m, n, x250 (each file checked against the manifest)."""
    names = list(V3.cells(r)); col = {c: next((k for k in names if k.strip().lower() == c.strip().lower()), None) for c in present}
    cells = [c for c in present if col[c] is not None]
    if len(cells) < 2: return None
    rc = [str(k).strip().lower() for k in (ref["cells"] if ref is not None else [])]
    keep_cpg, keep = [], {k: [] for k in ("cls", "lvl", "x250", "role")}; runs = []
    for ch in chroms:
        try: L = V3.layer("cls", ch, cols=[col[c] for c in cells], r=r)
        except Exception: continue
        idx = L["cpg"].to_numpy(np.int64); i0 = int(idx.min()); n = int(idx.max()) - i0 + 1
        CL = np.zeros((len(cells), n), np.int8)
        for j, c in enumerate(cells): CL[j, idx - i0] = L[col[c]].to_numpy(np.int8)
        del L
        UB = np.zeros((len(cells), n), bool)
        if ref is not None:
            for j, c in enumerate(cells):
                if c.strip().lower() not in rc: continue
                s_ = (ref["run_cell"] == rc.index(c.strip().lower())) & (ref["run_kind"] == 2)
                lo, hi = ref["run_lo"][s_] - i0, ref["run_hi"][s_] - i0
                for a_, b_ in zip(lo[(lo >= 0) & (hi < n)], hi[(lo >= 0) & (hi < n)]): UB[j, a_:b_ + 1] = True
        role = present_roles(CL, UB)
        use = np.flatnonzero((role > 0).any(0))
        if not len(use): continue
        M = V3.layer("m", ch, cols=[col[c] for c in cells], r=r); Nn = V3.layer("n", ch, cols=[col[c] for c in cells], r=r); X = V3.layer("x250", ch, cols=[col[c] for c in cells], r=r)
        m_, n_, x_ = (_at_cpgs(D, [col[c] for c in cells], use + i0, dt) for D, dt in ((M, np.float64), (Nn, np.float64), (X, np.uint8))); del M, Nn, X
        lvl = np.where(n_ > 0, np.round(65534 * m_ / np.maximum(n_, 1)), 65535).astype(np.uint16)
        keep_cpg.append(use + i0); keep["cls"].append(CL[:, use]); keep["lvl"].append(lvl); keep["x250"].append(x_); keep["role"].append(role[:, use])
        for j in range(len(cells)):   # each cell's intervals over its own role CpGs (gaps up to 2 FLANK + 1 joined, so a tag and its flank sit in one)
            u = np.flatnonzero(role[j] > 0)
            if not len(u): continue
            cut = np.flatnonzero(np.diff(u) > 2 * FLANK + 1)
            for a_, b_ in zip(np.r_[0, cut + 1], np.r_[cut, len(u) - 1]): runs.append((j, int(u[a_] + i0), int(u[b_] + i0)))
    if not keep_cpg: return None
    R = np.array(runs, np.int64).reshape(-1, 3)
    return dict(cells=np.array(cells), cpg=np.concatenate(keep_cpg), cls=np.concatenate(keep["cls"], 1), lvl=np.concatenate(keep["lvl"], 1),
                x250=np.concatenate(keep["x250"], 1), role=np.concatenate(keep["role"], 1), run_cell=R[:, 0].astype(np.int16), run_kind=np.full(len(R), 4, np.int8),
                run_lo=R[:, 1], run_hi=R[:, 2], allbare=np.zeros(0, np.int64))


def gather_exact(lines, xref, aside=None):
    """Molecules overlapping each interval of xref: per interval, (columns, calls, weight) at the CpGs xref lists (other CpGs dropped)."""
    import bisect
    lo, hi, cpg = xref["run_lo"], xref["run_hi"], xref["cpg"]; order = np.argsort(lo); los = lo[order]; hm = np.maximum.accumulate(hi[order])
    _lo = los.tolist(); _hm = hm.tolist(); out = {}
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i0 = int(p[1]); e = i0 + len(p[2]) - 1; s_ = bisect.bisect_right(_lo, e)
        if not (s_ > 0 and _hm[s_ - 1] >= i0): continue
        pat, w = p[2], int(p[3]); pos = np.array([i0 + q for q, ch in enumerate(pat) if ch != "."], np.int64)
        if not len(pos): continue
        y = np.array([1 if ch == "C" else 0 for ch in pat if ch != "."], np.int8)
        if aside is not None:
            k_ = ~aside[np.clip(pos, 0, len(aside) - 1)]; pos, y = pos[k_], y[k_]
            if not len(pos): continue
        cix = np.searchsorted(cpg, pos); ok = (cix < len(cpg)) & (cpg[np.minimum(cix, len(cpg) - 1)] == pos)
        if not ok.any(): continue
        pos, y, cix = pos[ok], y[ok], cix[ok]; k = s_ - 1
        while k >= 0 and _hm[k] >= pos[0]:
            r_ = order[k]
            if hi[r_] >= pos[0] and lo[r_] <= pos[-1]:
                m = (pos >= lo[r_]) & (pos <= hi[r_])
                if m.any(): out.setdefault(int(r_), []).append((cix[m], y[m], w))
            k -= 1
    return out


def read_present(lines, xref, shares, params, score_cells, aside=None, r=None, conv_kc=1.0):
    """Each scored cell's held score on the present route: roles 1 and 2 fitted, role 3 tagging the origin at the cell's law level; a molecule
    with role-2 calls enters only with a tagging call. The same three-part fit as the unique runs (em_cell), against the law's per-call loss
    over the fitted CpGs, through A_CONTROL_FREE; the person term over the same CpGs."""
    cells = [str(c) for c in xref["cells"]]; P, EPS, STR = law_levels(xref, {c: params[c] for c in cells})
    runs = gather_exact(lines, xref, aside=aside); S2, RHO = person_terms(xref, cells, r=r); out = {}
    for c in score_cells:
        if c not in cells: out[c] = dict(status="NOT_ASSESSABLE", reason="the cell has no class layer in the atlas"); continue
        j = cells.index(c); others = [k for k in range(len(cells)) if k != j]
        w_o = np.array([shares.get(cells[o], 0.0) for o in others], np.float64)
        if not len(others) or w_o.sum() <= 0: out[c] = dict(status="NOT_ASSESSABLE", reason="no other present cell"); continue
        w_o = w_o / w_o.sum(); role = xref["role"][j]; mols = []; n1 = n2 = 0
        for r_ in np.flatnonzero(xref["run_cell"] == j):
            for cols, y, w in runs.get(int(r_), []):
                ro = role[cols]; fit = (ro == 1) | (ro == 2); tag = ro == 3
                if not fit.any(): continue
                if (ro == 2).any() and not tag.any(): fit = ro == 1   # flank calls need a tagging call on the same molecule
                if not fit.any(): continue
                k_ = fit | tag; mols.append((cols[k_], y[k_], w, fit[k_])); n1 += int((ro[k_] == 1).any()); n2 += int(tag[k_].any())
        if len(mols) < MIN_MOLECULES:
            out[c] = dict(status="NOT_ASSESSABLE", molecules=len(mols), reason=f"fewer than {MIN_MOLECULES} molecules on the present route"); continue
        fit = em_cell(mols, P[j], P[others], w_o, True)
        if fit is not None and conv_kc != 1.0 and fit.get("rate") is not None: fit = dict(fit, rate=fit["rate"] * conv_kc, se=fit["se"] * conv_kc)   # 2026-12-25: measured non-conversion hides (1 - c) of the losses
        fc = np.concatenate([m[0][m[3]] for m in mols]); fw = np.concatenate([np.full(int(m[3].sum()), m[2]) for m in mols])
        ref_loss = float(np.average(LS.loss_of_eps(EPS[j, fc]), weights=fw)); score = LC.A_CONTROL_FREE(fit["rate"], ref_loss)
        _b = at_bound(fit, ref_loss, True)
        if _b: out[c] = dict(_b, route="present", molecules_present_runs=n1, molecules_tagged=n2); continue
        sp, sfac = person_se(fc, fw, S2.get(c), RHO.get(c)); se_tot = float(np.sqrt(fit["se"] ** 2 + sp ** 2)) if sp is not None else fit["se"]
        out[c] = dict(status="OK", route="present", A_cell=round(score, 4), A_se=round(LC.A_CONTROL_FREE(se_tot, ref_loss), 4), loss_cell=fit["rate"], loss_law=ref_loss,
                      molecules_present_runs=n1, molecules_tagged=n2, **{k: v for k, v in fit.items() if k != "rate"})
    return out
# ===== end THE CELLS PRESENT AND ORIGIN-TAGGED MOLECULES =====

def read(lines, shares, ref=None, classed_L=None, detected=None, r=None, conv=None, aside=None):
    """lines: the sample's molecule lines; shares: {cell: share} from the Deconvolver (called cells); r: the atlas v3 folder (default IAMCELL_ATLAS);
    the meter is formed here (meter_excess: the all-bare CpGs' mark rate in excess of the law's strays);
    detected: the cells the Deconvolver detects (interval excludes 0); only these are scored, the others stay in the background (None = all)."""
    ref = ref or load_ref()
    if ref is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    cells = [str(c) for c in ref["cells"]]; params = cell_params(cells, classed_L, r=r)
    P, EPS, STR = law_levels(ref, params); runs, ab = gather(lines, ref, aside=aside)
    S2, RHO = person_terms(ref, [c for c in cells if shares_in(shares, c) > 0], r=r)   # noise map 1 (AT05) and its covariance by lag (AT08)
    _low = {str(k).strip().lower(): float(v) for k, v in shares.items()}; shares = {c: _low.get(c.strip().lower(), 0.0) for c in cells}
    unmatched = sorted(k for k, v in _low.items() if v > 0 and k not in {c.strip().lower() for c in cells})
    present = [c for c in cells if shares.get(c, 0) > 0]; res = {}
    _det = None if detected is None else {str(x).strip().lower() for x in detected}
    mt = meter_conversion(conv); meter = mt["meter"]   # 2026-12-12: the conversion check only
    _kc = (1.0 / (1.0 - meter) if mt.get("status") == "OK" and 0.0 <= meter < 0.5 else 1.0)   # 2026-12-25: held losses divided by (1 - c) when c is measured; nothing changes without it
    try: isl = meter_excess(ab, ref, {c: shares[c] for c in present}, params, r=r)   # the islands' excess over the law: a reading, never subtracted
    except Exception as e: isl = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    isl = {("island_excess" if k == "meter" else k): v for k, v in isl.items() if k not in ("what",)}; isl["what"] = ("the sample's mark rate at the CpGs every called cell keeps bare, less the law's strays there: "
                                                                                                "writing no called cell gives (an unnamed cell, or conversion failure); kept, never subtracted")
    not_detected = sorted(c for c in present if _det is not None and c.strip().lower() not in _det)
    for c in present:
        if c in not_detected: continue
        if params[c]["L"] is None:   # A9 (2026-12-11): not assessable on the law without the cell's own loose share
            res[c] = dict(share=float(shares[c]), params=params[c], status="NOT_ASSESSABLE", reason=params[c]["source"]); continue
        j = cells.index(c); others = [cells.index(o) for o in present if o != c]
        w_o = np.array([shares[cells[o]] for o in others], np.float64)
        if not len(others): others = [j]; w_o = np.array([1.0])
        w_o = w_o / w_o.sum(); row = dict(share=float(shares[c]), params=params[c])
        for kind, held in ((1, True), (2, False)):
            rr = [r for r in np.nonzero((ref["run_cell"] == j) & (ref["run_kind"] == kind))[0] if int(r) in runs]
            mols = [m for r in rr for m in runs[int(r)]]
            tag = "held" if held else "bare"
            if len(mols) < MIN_MOLECULES:
                row[tag] = dict(status="NOT_ASSESSABLE", molecules=len(mols), reason=f"fewer than {MIN_MOLECULES} molecules at the cell's unique {tag} runs"); continue
            fit = em_cell(mols, None, P[others], w_o, held)
            if held and fit is not None and _kc != 1.0 and fit.get("rate") is not None: fit = dict(fit, rate=fit["rate"] * _kc, se=fit["se"] * _kc)   # 2026-12-25: measured non-conversion hides (1 - c) of the losses
            cols = np.concatenate([m[0] for m in mols]); wts = np.concatenate([np.full(len(m[0]), m[2]) for m in mols])
            if held:
                ref_eps = float(np.average(EPS[j, cols], weights=wts)); ref_loss = float(np.average(LS.loss_of_eps(EPS[j, cols]), weights=wts))   # F702: the law's per-CALL loss, like the fit's
                score = LC.A_CONTROL_FREE(fit["rate"], ref_loss)
                _b = at_bound(fit, ref_loss, True)
                if _b: row[tag] = _b; continue
                sp, sfac = person_se(cols, wts, S2.get(c), RHO.get(c))   # the person term over the sites used, widened by the covariance along the genome
                se_tot = float(np.sqrt(fit["se"] ** 2 + sp ** 2)) if sp is not None else fit["se"]
                row[tag] = dict(status="OK", A_cell=round(score, 4), A_se=round(LC.A_CONTROL_FREE(se_tot, ref_loss), 4), se_person=None if sp is None else round(float(sp), 6), covariance_factor=sfac, loss_cell=fit["rate"], loss_law=ref_loss, eps_law=ref_eps, **{k: v for k, v in fit.items() if k != "rate"})
            else:
                ref_q = float(np.average(STR[j, cols], weights=wts)); score = (fit["rate"] - meter) / ref_q
                _b = at_bound(fit, ref_q, False)
                if _b: row[tag] = _b; continue
                row[tag] = dict(status="OK", B_cell=round(score, 4), B_se=round(fit["se"] / ref_q, 4), q_cell=fit["rate"], q_law=ref_q, meter=meter, **{k: v for k, v in fit.items() if k != "rate"})
        res[c] = row
    present_route = dict(status="NOT_RUN")
    try:   # 2026-12-14 (PERCELL-ROUTES, F712): the present route for every scored cell; it becomes the held score where the unique runs give none
        _sc = [c for c in res if params.get(c, {}).get("assessable")]
        _rew = (lines.seek(0) or True) if hasattr(lines, "seek") else isinstance(lines, (list, tuple))
        if not _rew: present_route = dict(status="NOT_RUN", reason="the molecule lines cannot be read a second time")
        elif _sc:
            xref = present_ref(present, ref=ref, r=r)
            if xref is None: present_route = dict(status="NOT_ASSESSABLE", reason="fewer than two present cells with a class layer")
            else:
                _hp = read_present(lines, xref, {c: shares[c] for c in present}, params, _sc, aside=aside, r=r, conv_kc=_kc)
                for c, v in _hp.items():
                    res[c]["held_present"] = v; res[c]["held"]["route"] = "unique runs"
                    if res[c]["held"].get("status") != "OK" and v.get("status") == "OK":
                        res[c]["held_unique_runs"] = res[c]["held"]; res[c]["held"] = v
                present_route = dict(status="OK", cells=len(_hp), cpgs=int(len(xref["cpg"])), intervals=int(len(xref["run_lo"])), flank=FLANK, run_min=RUN_MIN,
                                     rule="the held score reads the cell's unique runs when they give one; otherwise the present route (role 1: held in the cell, unmethylated in every other present cell; roles 2 and 3: the cell's held CpGs on molecules tagged by its own unmethylated run)")
    except Exception as _e_p: present_route = dict(status="ERROR", reason=f"{type(_e_p).__name__}: {_e_p}"[:200])
    null = dict(status="NOT_RUN")
    try:   # 2026-12-15: the stand-in residue measured in this sample (Planck's null from the data, not assumed zero): the same molecule-share fit
        # at the unmethylated runs of uncalled cells, the called cells as the alternative; a called cell must read clearly above this to be needed
        _pres = [cells.index(o) for o in present]; _wp = np.array([shares[cells[o]] for o in _pres], np.float64)
        if len(_pres) and _wp.sum() > 0:
            _wp = _wp / _wp.sum(); _unc = [c for c in cells if c not in present]
            _pick = [_unc[int(k)] for k in np.unique(np.linspace(0, len(_unc) - 1, min(NULL_CELLS, len(_unc))).round().astype(int))] if _unc else []
            _pi = {}
            for c in _pick:
                j = cells.index(c); rr = [r for r in np.nonzero((ref["run_cell"] == j) & (ref["run_kind"] == 2))[0] if int(r) in runs]
                mols = [m for r in rr for m in runs[int(r)]]
                if len(mols) < MIN_MOLECULES: continue
                f_ = em_cell(mols, None, P[_pres], _wp, False)
                if f_ and f_.get("pi") is not None: _pi[c] = round(float(f_["pi"]), 6)
            if len(_pi) >= 5:
                v = np.array(list(_pi.values())); med = float(np.median(v)); mad = float(1.4826 * np.median(np.abs(v - med)))
                null = dict(status="OK", cells=len(_pi), pi_median=round(med, 6), pi_spread=round(max(mad, 1e-6), 6), pi_q95=round(float(np.percentile(v, 95)), 6), per_cell=_pi,
                            what="each uncalled cell's molecule share at its own unmethylated runs, read by the same fit as a called cell's: what a cell that is not there reads in this sample")
            else: null = dict(status="NOT_ASSESSABLE", cells=len(_pi), reason="fewer than 5 uncalled cells with enough molecules at their own runs")
    except Exception as _e_n: null = dict(status="ERROR", reason=f"{type(_e_n).__name__}: {_e_n}"[:200])
    sf = dict(written_calls_per_million=round(1e6 * ab["meth"] / ab["calls"], 2) if ab["calls"] else None, calls=ab["calls"],
              fully_written_molecules_per_million=round(1e6 * ab["full"] / ab["mols"], 2) if ab["mols"] else None, molecules=ab["mols"])
    return dict(status="OK", label="each cell on IAM's Law at its unique runs and on the cells present (atlas v3)", score_first=sf, cells=res, present_route=present_route, standin_null=null, meter=mt, island_excess=isl, unmatched_cells=unmatched, not_detected=not_detected, scored_only="cells the Deconvolver detects (share interval excludes 0)",
                reference=dict(unique_runs=int(len(ref["run_lo"])), cpgs=int(len(ref["cpg"])), all_bare=int(len(ref["allbare"]))))


COMPSEP_SHARE_DRAWS = 64   # share draws carried through each cell's score (PERCELL-VISIBILITY part b)


def _calls_per_cpg(lines, chunk=2_000_000, n0=28_300_000):
    """The sample's methylated and total calls at each CpG index (1-based, as the .pat), vectorized over chunks of lines into dense arrays."""
    tot = np.zeros(n0 + 2); met = np.zeros(n0 + 2)
    def flush(I0, P, W):
        nonlocal tot, met
        if not P: return
        L = np.fromiter((len(x) for x in P), np.int64, len(P)); b = np.frombuffer("".join(P).encode(), np.uint8)
        pos = np.repeat(np.asarray(I0, np.int64), L) + (np.arange(len(b)) - np.repeat(np.cumsum(L) - L, L)); ww = np.repeat(np.asarray(W, np.float64), L)
        call = (b == 67) | (b == 84); pc, wc, cc = pos[call], ww[call], (b[call] == 67)
        if len(pc) and pc.max() >= len(tot): tot = np.pad(tot, (0, int(pc.max()) + 2 - len(tot))); met = np.pad(met, (0, len(tot) - len(met)))
        tot += np.bincount(pc, wc, minlength=len(tot)); met += np.bincount(pc, wc * cc, minlength=len(tot))
    I0, P, W = [], [], []
    for line in lines:
        q = line.rstrip("\n").split("\t")
        if len(q) < 4: continue
        I0.append(int(q[1])); P.append(q[2]); W.append(int(q[3]))
        if len(P) >= chunk: flush(I0, P, W); I0, P, W = [], [], []
    flush(I0, P, W)
    ci = np.flatnonzero(tot > 0)
    return ci.astype(np.int64), met[ci], tot[ci]


def compsep_stats(lines, present, r=None, chroms=CHROMS[:22]):
    """PERCELL-VISIBILITY part c (2026-12-15): the sufficient statistics of the component-separation estimator of every present cell's
    held score A and unmethylated-side score B, from ALL CpGs where a present cell holds or keeps the site bare (shared as well as unique).
    At CpG i the sample's methylated share is the share-weighted sum of the present cells' law levels L (atlas v3 law_level, cls):
    held  1 - A_c (1 - L),  bare  B_c L,  loose or unclassed  L (0.5 where the law gives none). So y_i - h_i.f = g_i.[f A, f B] with
    g_i = (-(1 - L) at held, L at bare) and h_i = (1 at held, L at loose) per cell; weights n_i / p_i (1 - p_i) at the law's prediction
    (A = B = 1). The statistics are kept per cell, so any shares can be solved afterwards without reading the sample again."""
    names = list(V3.cells(r)); col = {c: next((k for k in names if k.strip().lower() == c.strip().lower()), None) for c in present}
    cells = [c for c in present if col[c] is not None]; K = len(cells)
    if K < 1: return None
    ci, mm, nn = _calls_per_cpg(lines)
    if not len(ci): return None
    S = dict(gg=np.zeros((2 * K, 2 * K)), gh=np.zeros((2 * K, K)), gy=np.zeros(2 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=cells)
    return S, (ci, mm, nn), col


def _align(D, c, idx):
    """A layer's column c at the CpG indices idx (NaN where the layer has no row)."""
    ci = D["cpg"].to_numpy(np.int64); k = np.searchsorted(ci, idx); out = np.full(len(idx), np.nan)
    ok = k < len(ci); ok[ok] = ci[k[ok]] == idx[ok]; out[ok] = D[c].to_numpy(np.float64)[k[ok]]; return out



def compsep_accumulate(S, data, col, f0, r=None, chroms=CHROMS[:22], aside=None, line=None, phi=1.0, noise_maps=True, acc=None):
    """Fills S chromosome by chromosome at the nominal shares f0 (fixing the weights); see compsep_stats."""
    ci, mm, nn = data; cells = S["cells"]; K = len(cells); f0 = np.asarray(f0, float)
    for ch in chroms:
        try: C = V3.layer("cls", ch, cols=[col[c] for c in cells], r=r); Lv = V3.layer("law_level", ch, cols=[col[c] for c in cells], r=r)
        except Exception: continue
        idx = C["cpg"].to_numpy(np.int64); k = np.searchsorted(ci, idx); ok = k < len(ci); ok[ok] = ci[k[ok]] == idx[ok]
        if aside is not None: ok &= ~aside[np.clip(idx, 0, len(aside) - 1)]
        if not ok.any(): continue
        kk = k[ok]; nsite = nn[kk]; y = mm[kk] / nsite
        cl = np.stack([C[col[c]].to_numpy(np.int8)[ok] for c in cells], 1); L = np.stack([Lv[col[c]].to_numpy(np.float64)[ok] for c in cells], 1)
        tv = None
        L = np.where(cl == 1, 1 - LC.EPS_LAB(1 - L), L)   # held sites at the law's level as the laboratory reads it (EPS_LAB, the term on held calls), as B16 reads them
        if noise_maps:   # the atlas's person-to-person variance (AT05 sigma2: donor halves less the read-half counting noise) in the noise model; the template stays the law's level (long form 1e.19)
            try:
                cs = [col[c] for c in cells]; Sg = V3.layer("sigma2", ch, cols=cs, r=r)
                sg = np.stack([_align(Sg, c, idx) for c in cs], 1)[ok]
                med = np.nanmedian(np.where(np.isfinite(sg), sg, np.nan), 0); sg = np.where(np.isfinite(sg), sg, med[None, :])
                tv = np.nan_to_num(sg, nan=0.0)
            except Exception as e: S.setdefault("noise_map_errors", []).append(f"{ch}: {type(e).__name__}: {e}"[:120])
        (acc or _acc_arrays)(S, cl, L, y, nsite, f0, line=line, phi=phi, tvar=tv)
    return S


def _acc_arrays(S, cl, L, y, nsite, f0, line=None, phi=1.0, tvar=None):
    """Adds one block of CpGs (rows) x present cells (columns) to the estimator's statistics: classes cl (1 held, 2 bare, 3 loose), the law's
    levels L, the sample's methylated share y and calls nsite, weights at the nominal shares f0. Planck's stage 8: the cell is scored through the
    same calibration and noise objects as the call: the instrument line (level_read = a + b level_law, read on the sample's own axis CpGs) maps
    the reading back onto the law's scale, y' = (y - a) / b, and the weights carry b^2 / phi (phi the sample's noise from its read halves).
    tvar (rows x cells, 2026-12-15, F722): each cell's person-to-person variance at each site from the atlas's two noise maps (sigma2: donor
    halves less the read-half counting noise); with measured templates (compsep_accumulate) the template's own level is the healthy atlas level;
    it enters the noise model as sum_c f_c^2 tvar_c beside counting, as Planck carries foreground-template uncertainty in its noise model."""
    Lf = np.where(np.isfinite(L), L, 0.5)
    held, bare = cl == 1, cl == 2; use = (held | bare).any(1)
    if not use.any(): return S
    held, bare, Lf, y, nsite = held[use], bare[use], Lf[use], y[use], nsite[use]
    tv = None if tvar is None else np.nan_to_num(np.asarray(tvar, float)[use], nan=0.0)
    g = np.concatenate([np.where(held, -(1 - Lf), 0.0), np.where(bare, Lf, 0.0)], 1)
    h = np.where(held, 1.0, np.where(bare, 0.0, Lf))
    a_, b_ = (0.0, 1.0) if line is None else (float(line[0]), float(line[1]))
    mu = h @ f0 + g @ np.concatenate([f0, f0]); p = np.clip(a_ + b_ * mu, 1e-4, 1 - 1e-4); w = nsite * b_ ** 2 / (p * (1 - p) * max(float(phi), 1e-9))
    if tv is not None: w = 1.0 / (1.0 / w + tv @ (f0 ** 2))   # counting plus the found cells' template variance
    y = (y - a_) / b_
    gw = g * w[:, None]; hw = h * w[:, None]
    S["gg"] += gw.T @ g; S["gh"] += gw.T @ h; S["gy"] += gw.T @ y; S["hh"] += hw.T @ h; S["hy"] += hw.T @ y; S["yy"] += float((w * y * y).sum())
    S["sites"] += int(use.sum()); S["calls"] += float(nsite.sum())
    return S


COMPSEP_SE_MAX = 0.5   # 2026-12-25 (F733): 2 SE >= 1 on the law's scale; such a score cannot tell the law from no error or from twice the law


def compsep_solve(S, f, share_se=None, draws=COMPSEP_SHARE_DRAWS, seed=0, share_draws=None):
    """Each present cell's A (held) and B (unmethylated side) with their SE: the generalized least-squares (minimum-variance, unit-response)
    solution at shares f, its covariance scaled by the data's reduced chi-square when above 1 (the molecules' coherence, F715, and any misfit
    of the law's levels enter here, measured on the sample), and the shares' own uncertainty carried through by redrawing the shares: from the call's banana draws when given, else a normal spread clipped at 0."""
    K = len(S["cells"]); f = np.asarray(f, float)
    def one(fv):
        F = np.concatenate([fv, fv]); M = S["gg"] * np.outer(F, F); b = F * (S["gy"] - S["gh"] @ fv)
        Mi = np.linalg.pinv(M); th = Mi @ b; rr = S["yy"] - 2 * fv @ S["hy"] + fv @ S["hh"] @ fv
        return th, Mi, max(rr - th @ b, 0.0), M
    th, Mi, chi2, M = one(f); dof = max(S["sites"] - 2 * K, 1); scale = max(1.0, chi2 / dof)
    cov = Mi * scale; info = np.diag(M)
    sh_sd = np.zeros(2 * K)
    if share_draws is not None and len(share_draws) > 3:   # the banana: the call's own posterior draws of the shares, the zero wall kept
        T = []
        for fv in np.asarray(share_draws, float):
            fv = np.clip(fv, 0, None)
            if fv.sum() > 0: T.append(one(fv / fv.sum() * f.sum())[0])
        if len(T) > 3: sh_sd = np.std(np.array(T), 0)
    elif share_se is not None and draws:
        rng = np.random.default_rng(seed); T = []
        se = np.asarray(share_se, float)
        for _ in range(draws):
            fv = np.clip(f + rng.normal(0, 1, K) * se, 0, None)
            if fv.sum() <= 0: continue
            T.append(one(fv * f.sum() / fv.sum())[0])
        if len(T) > 3: sh_sd = np.std(np.array(T), 0)
    se_c = np.sqrt(np.clip(np.diag(cov), 0, None)); se_t = np.sqrt(se_c ** 2 + sh_sd ** 2)
    out = {}
    for j, c in enumerate(S["cells"]):
        rec = {}
        for tag, q in (("A", j), ("B", K + j)):
            ok = info[q] > 0 and np.isfinite(th[q]) and se_t[q] > 0
            wide = ok and se_t[q] >= COMPSEP_SE_MAX   # 2026-12-25 (F733): a score whose 95 % interval is wider than the law's whole distance to no error is not a reading
            rec[tag] = round(float(th[q]), 5) if ok and not wide else None
            rec[tag + "_se"] = round(float(se_t[q]), 5) if ok else None
            rec[tag + "_se_counting"] = round(float(np.sqrt(Mi[q, q])), 5) if ok else None
            rec[tag + "_se_shares"] = round(float(sh_sd[q]), 5)
            rec[tag + "_status"] = "OK" if ok and not wide else "NOT_ASSESSABLE"
            if wide:
                rec[tag + "_unresolved"] = round(float(th[q]), 5)
                rec[tag + "_reason"] = (f"uncertainty {float(se_t[q]):.3g} on the law's scale (1 = the law): the 95 % interval is wider than the distance "
                                        "from the law to no error, so the shares and the molecules leave this cell's score undetermined")
        out[c] = rec
    return dict(cells=out, sites=S["sites"], calls=S["calls"], chi2_per_dof=round(chi2 / dof, 4), scale=round(scale, 4),
                rule="component separation over every CpG a present cell holds or keeps bare: each cell's held score A and unmethylated-side score B "
                     "by generalized least squares against the law's levels at the shares; SE = counting x sqrt(reduced chi-square, when above 1), "
                     "with the shares' uncertainty carried through")


def compsep(lines, shares, share_se=None, r=None, aside=None, line=None, phi=1.0, share_samples=None):
    """One call: the statistics from the sample's molecules, then the scores at the given shares (normalized to sum 1 over the present cells)."""
    present = [c for c, v in shares.items() if v and v > 0]
    st = compsep_stats(lines, present, r=r)
    if st is None: return dict(status="NOT_RUN", reason="no present cell in the atlas, or no calls")
    S, data, col = st; tot = sum(shares[c] for c in S["cells"]); f0 = np.array([shares[c] / tot for c in S["cells"]])
    S = compsep_accumulate(S, data, col, f0, r=r, aside=aside, line=line, phi=phi)
    se = None if share_se is None else np.array([float(share_se.get(c, 0.0)) / tot for c in S["cells"]])
    D = None
    if share_samples and all(c in share_samples for c in S["cells"]):
        D = np.array([share_samples[c] for c in S["cells"]], float).T
    o = compsep_solve(S, f0, se, share_draws=D)
    if D is not None:   # the banana is available: fit shares and scores jointly (Commander), the fixed-share solve kept beside it
        try: o = dict(compsep_joint(S, D), fixed_shares=o)
        except Exception as e: o["joint"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:160])
    if S.get("noise_map_errors"): o["noise_map_errors"] = S["noise_map_errors"][:5]
    o["status"] = "OK"; o["share_uncertainty"] = "the banana (the call's posterior draws)" if D is not None else ("normal spread clipped at 0" if se is not None else "not carried"); o["shares_used"] = {c: round(float(v), 5) for c, v in zip(S["cells"], f0)}
    o["through"] = dict(line=None if line is None else [round(float(line[0]), 6), round(float(line[1]), 6)], phi=round(float(phi), 4), masks=aside is not None)
    return o


def compsep_joint(S, prior_draws, n_mc=4000, seed=0):
    """Commander's way (2026-12-15): the shares and the scores fitted JOINTLY. The model is linear in each cell's share f, v = f A and w = f B:
    y_i = h_i.f + g_i.[v, w] (held: f - v (1 - L); bare: w L; loose: f L). The call's banana enters as a Gaussian prior on f (its draws' mean and
    covariance), so every held and bare CpG refines the shares, not only the markers. The joint posterior (f, v, w) is Gaussian; each cell's
    A = v / f and B = w / f are read by drawing from it: the median, the 68 % interval, and SE = half that interval's width. The covariance is
    scaled by the reduced chi-square when above 1, as compsep_solve."""
    K = len(S["cells"]); D = np.asarray(prior_draws, float); D = D / D.sum(1, keepdims=True)
    m = D.mean(0); C = np.cov(D.T) + np.eye(K) * 1e-10; P = np.linalg.pinv(C)
    N = np.zeros((3 * K, 3 * K)); N[:K, :K] = S["hh"]; N[:K, K:] = S["gh"].T; N[K:, :K] = S["gh"]; N[K:, K:] = S["gg"]
    rhs = np.concatenate([S["hy"], S["gy"]])
    Np = N.copy(); Np[:K, :K] += P; rp = rhs.copy(); rp[:K] += P @ m
    Ci = np.linalg.pinv(Np); th = Ci @ rp
    chi2 = max(S["yy"] - 2 * th @ rhs + th @ N @ th, 0.0); dof = max(S["sites"] - 3 * K, 1); scale = max(1.0, chi2 / dof)
    rng = np.random.default_rng(seed); X = rng.multivariate_normal(th, Ci * scale, size=n_mc, method="eigh")
    f, v, w = X[:, :K], X[:, K:2 * K], X[:, 2 * K:]
    out = {}
    for j, c in enumerate(S["cells"]):
        good = f[:, j] > 1e-6; rec = dict(share=round(float(th[j]), 5), share_se=round(float(np.sqrt(Ci[j, j] * scale)), 5), share_prior=round(float(m[j]), 5))
        for tag, num in (("A", v[:, j]), ("B", w[:, j])):
            if good.mean() < 0.9: rec.update({tag: None, tag + "_se": None, tag + "_status": "NOT_ASSESSABLE", tag + "_why": "the share is not held above zero in the joint fit"}); continue
            r = num[good] / f[good, j]; q16, q50, q84 = np.percentile(r, [16, 50, 84])
            rec.update({tag: round(float(q50), 5), tag + "_se": round(float((q84 - q16) / 2), 5), tag + "_interval_68": [round(float(q16), 5), round(float(q84), 5)], tag + "_status": "OK"})
        out[c] = rec
    return dict(cells=out, sites=S["sites"], chi2_per_dof=round(chi2 / dof, 4), scale=round(scale, 4),
                rule="shares and scores fitted jointly (Commander): the model is linear in f, fA and fB; the call's banana is the prior on the shares; "
                     "each cell's held and unmethylated-side scores are ratios read from the joint posterior (median, half the 68 % width)")


# ===== PC01 (PERCELL-LOOSE, development; printed nowhere until its real-data stage passes): each found cell's loose-side score C =====
def _acc_arrays3(S, cl, L, y, nsite, f0, line=None, phi=1.0, tvar=None):
    """The three-side statistics: as _acc_arrays, with the cell's loose CpGs (class 3) entering as C_c x level (a third column per cell) instead
    of at the layout's level. y_i = h_i.f + g_i.[f A, f B, f C]; g = (-(1 - L) at held, L at bare, L at loose), h = (1 at held, 0 elsewhere).
    Weights at the nominal shares and A = B = C = 1, as the two-side solve. S carries gg (3K x 3K), gh (3K x K), gy (3K)."""
    Lf = np.where(np.isfinite(L), L, 0.5)
    held, bare, loose = cl == 1, cl == 2, cl == 3; use = (held | bare | loose).any(1)
    if not use.any(): return S
    held, bare, loose, Lf, y, nsite = held[use], bare[use], loose[use], Lf[use], y[use], nsite[use]
    tv = None if tvar is None else np.clip(np.nan_to_num(np.asarray(tvar, float)[use], nan=0.0), 0.0, None)   # a variance is never below 0 (the noise map's donor-half less counting estimate can be)
    g = np.concatenate([np.where(held, -(1 - Lf), 0.0), np.where(bare, Lf, 0.0), np.where(loose, Lf, 0.0)], 1)
    h = np.where(held, 1.0, 0.0)
    a_, b_ = (0.0, 1.0) if line is None else (float(line[0]), float(line[1]))
    mu = h @ f0 + g @ np.concatenate([f0, f0, f0]); p = np.clip(a_ + b_ * mu, 1e-4, 1 - 1e-4); w = nsite * b_ ** 2 / (p * (1 - p) * max(float(phi), 1e-9))
    if tv is not None: w = 1.0 / (1.0 / w + tv @ (f0 ** 2))
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)   # a site with no usable weight adds nothing
    y = (y - a_) / b_
    gw = g * w[:, None]; hw = h * w[:, None]
    S["gg"] += gw.T @ g; S["gh"] += gw.T @ h; S["gy"] += gw.T @ y; S["hh"] += hw.T @ h; S["hy"] += hw.T @ y; S["yy"] += float((w * y * y).sum())
    S["sites"] += int((w > 0).sum()); S["calls"] += float(nsite.sum())
    return S


def stats3(cells):
    K = len(cells)
    return dict(gg=np.zeros((3 * K, 3 * K)), gh=np.zeros((3 * K, K)), gy=np.zeros(3 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=list(cells))


def compsep3_solve(S, f):
    """Each present cell's loose-side score C (with the three-side A and B beside it as a check, not printed) by generalized least squares at
    shares f; covariance scaled by the reduced chi-square when above 1; the not-assessable guard COMPSEP_SE_MAX applies to C."""
    K = len(S["cells"]); f = np.asarray(f, float); F = np.concatenate([f, f, f])
    M = S["gg"] * np.outer(F, F); b = F * (S["gy"] - S["gh"] @ f); Mi = np.linalg.pinv(M); th = Mi @ b
    rr = S["yy"] - 2 * f @ S["hy"] + f @ S["hh"] @ f; chi2 = max(rr - th @ b, 0.0); dof = max(S["sites"] - 3 * K, 1); scale = max(1.0, chi2 / dof)
    se = np.sqrt(np.clip(np.diag(Mi * scale), 0, None)); info = np.diag(M); out = {}
    for j, c in enumerate(S["cells"]):
        rec = {}
        for tag, q in (("A3", j), ("B3", K + j), ("C", 2 * K + j)):
            ok = info[q] > 0 and np.isfinite(th[q]) and se[q] > 0; wide = ok and se[q] >= COMPSEP_SE_MAX
            rec[tag] = round(float(th[q]), 5) if ok and not wide else None; rec[tag + "_se"] = round(float(se[q]), 5) if ok else None
            rec[tag + "_status"] = "OK" if ok and not wide else "NOT_ASSESSABLE"
        out[c] = rec
    return dict(cells=out, sites=S["sites"], chi2_per_dof=round(chi2 / dof, 4), scale=round(scale, 4),
                rule="the loose side read as a third side: each found cell's level at the CpGs its layout keeps loosely held enters as C x the layout's level "
                     "(measured by role); C = 1 the cell's loose regions as its layout holds them; generalized least squares beside the two-side A and B")


def compsep_loose(lines, shares, r=None, aside=None, line=None, phi=1.0):
    """PC01, one call (development): the three-side statistics from the sample's molecules and each found cell's C at the given shares. The
    two-side reading (compsep) is not touched."""
    present = [c for c, v in shares.items() if v and v > 0]
    st = compsep_stats(lines, present, r=r)
    if st is None: return dict(status="NOT_RUN", reason="no present cell in the atlas, or no calls")
    S2, data, col = st; S = stats3(S2["cells"]); tot = sum(shares[c] for c in S["cells"]); f0 = np.array([shares[c] / tot for c in S["cells"]])
    S = compsep_accumulate(S, data, col, f0, r=r, aside=aside, line=line, phi=phi, acc=_acc_arrays3)
    o = compsep3_solve(S, f0); o["status"] = "OK"; o["role"] = "development: PC01, printed nowhere until its real-data stage passes"; return o


# ===== PC02 step 1 (PERCELL-COPY, development; printed nowhere): each molecule's posterior weight on each found cell =====
def attribute_posterior(Y, Lv, f0, iters=200, tol=1e-9, min_cpgs=3):
    """Posterior attribution of whole molecules to the found cells (PERCELL-COPY amendment 1: posterior weights, never hard assignment).
    Y: molecules x CpGs calls (1 methylated, 0 not, NaN no call); Lv: molecules x CpGs x cells, each cell's level at that CpG (the law's level
    where its class is held or bare, its measured layout level where loose); f0: starting shares. Molecules with fewer than min_cpgs calls are
    not used. The shares are iterated (EM on the molecule likelihoods) from f0; returns the posterior weights W (molecules x cells), the shares
    and, for each cell, the share of its weight carried by molecules whose likeliest source is another cell (printed beside any reading)."""
    Y = np.asarray(Y, float); Lv = np.clip(np.asarray(Lv, float), 1e-6, 1 - 1e-6); f = np.clip(np.asarray(f0, float), 1e-9, None); f = f / f.sum()
    has = np.isfinite(Y); use = has.sum(1) >= min_cpgs; Y, Lv, has = Y[use], Lv[use], has[use]
    y = np.where(has, Y, 0.0)[:, :, None]; m = has[:, :, None]
    ll = (m * (y * np.log(Lv) + (1 - y) * np.log(1 - Lv))).sum(1)   # molecules x cells
    for _ in range(iters):
        a = ll + np.log(f)[None, :]; a -= a.max(1, keepdims=True); W = np.exp(a); W /= W.sum(1, keepdims=True)
        fn = W.mean(0)
        if np.abs(fn - f).max() < tol: f = fn; break
        f = np.clip(fn, 1e-12, None)
    a = ll + np.log(f)[None, :]; a -= a.max(1, keepdims=True); W = np.exp(a); W /= W.sum(1, keepdims=True)
    best = W.argmax(1); other = np.array([float(W[best != j, j].sum() / max(W[:, j].sum(), 1e-12)) for j in range(W.shape[1])])
    return dict(W=W, shares=f, used=int(use.sum()), weight_from_other_cells=other)
