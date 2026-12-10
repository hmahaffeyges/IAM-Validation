"""Stage: EACH CELL IN A MIXTURE, SCORED ON IAM'S LAW (IAMCell readings B16 held, B17 bare, B18 score first; register ### PERCELL-LAW plan;
long form 1d.A5; framework section 15). Identify first, then score: the Deconvolver says which cells are present and their shares; this stage
scores each present cell on the law at its own UNIQUE RUNS from the new atlas (runs where only that cell is bare, or only that cell holds),
so its score does not come out of unmixing (F656) and every molecule is weighed CpG by CpG (F662).

THE MODEL, per present cell X, over the molecules that overlap X's unique runs (calls y at CpGs i of the run):
  P(y) = pi_X prod_i Bern(y_i; p_X) + (1 - pi_X) sum_o w_o prod_i Bern(y_i; p_o,i)
  p_X: held run, 1 - eps_X (X's own held error, fitted); bare run, q_X (X's own stray rate, fitted).
  p_o,i: every OTHER present cell's level at CpG i FROM THE LAW where its class is held (1 - T eps(x_o,i, L_o)) or bare (1/(1 + D_o,i)),
         its measured atlas level where loose or unclassed (layout, measured by role); w_o its Deconvolver share among the others.
  EM for (pi_X, eps_X or q_X); the standard error of the rate from the observed information.
THE SCORES (1 = the law's reference point; right of 1 = more writing):
  held  A_X = eps_X / (T mean_i eps(x_X,i, L_X)),  eps(x, L) = EPS_DOMAIN (derived from M), T = ATLAS_TERM_LAW (laboratory, by role)
  bare  B_X = (q_X - meter) / mean_i 1/(1 + D_X,i),  ln D_X,i = LND_LEVEL + n_b - n_b ln(x_X,i / l*),  n_b = kappa_X Q_CELL (1 - L_X)
  L_X, kappa_X: the cell's own from the atlas v3 dictionary (measured by role); cells without them: L from the classed share, kappa the law module's KAPPA_POOLED, flagged.
SCORE FIRST (B18): at CpGs every classed cell keeps bare, the sample's written calls and fully written molecules per million, read before
any cell is identified (the plasma zero, F536).
Development reading on the information-sphere branch; no sample is read with it before the known-answer pass and the author's sign-off."""
import os, json, numpy as np
import stage_law_constants as LC
import stage_iamcell_atlas as V3   # wiring edit 2026-12-09: the reference is the atlas v3's tier0/percell_ref_v3.npz

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA_POOLED = LC.KAPPA_POOLED   # wiring edit 2026-12-09: from the law module (a measured input there), no longer typed here
MIN_MOLECULES = 30            # molecules at a cell's runs below which its score is NOT ASSESSABLE (counting, not physics)
EM_ITER, EM_TOL = 300, 1e-9

def load_ref(path=None):
    """The per-cell reference: the given path, else the atlas v3's tier0/percell_ref_v3.npz (checked against its manifest); None when neither exists."""
    if path is None:
        if V3.root() is None: return None
        path = V3.tier0("percell_ref_v3.npz")
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}

def cell_params(cells, classed_L=None, r=None):
    """Each cell's layout loose share L and kappa from the atlas v3 dictionary (tier0/dictionary.json, measured by role; wiring edit 2026-12-09).
    A cell the dictionary gives no kappa takes the law module's KAPPA_POOLED; one with no L takes its classed share; both flagged."""
    D = {}
    if V3.root(r) is not None: D = json.load(open(V3.tier0("dictionary.json", r=r)))["cells"]
    out = {}
    for c in cells:
        d = D.get(str(c)) or {}; L = d.get("L"); k = d.get("kappa")
        out[str(c)] = dict(L=float(L) if L is not None else float((classed_L or {}).get(str(c), 0.16)), kappa=float(k) if k is not None else KAPPA_POOLED,
                           source="atlas v3 dictionary" if (L is not None and k is not None) else "atlas v3 dictionary with "
                           + ", ".join(x for x, v in (("L from the classed share", L), ("kappa pooled (law module)", k)) if v is None))
    return out

def law_levels(ref, params):
    """per cell per reference CpG: the level the law (or the layout) gives; and the held error / stray level for the cell itself."""
    cells = [str(c) for c in ref["cells"]]; cls = ref["cls"]; x = np.clip(ref["x250"].astype(np.float64) / 250.0, 1e-3, 1.0)
    lvl = np.where(ref["lvl"] == 65535, np.nan, ref["lvl"].astype(np.float64) / 65534.0)
    T = LC.ATLAS_TERM_LAW; P = np.empty(cls.shape); EPS = np.empty(cls.shape); STR = np.empty(cls.shape)
    for j, c in enumerate(cells):
        L, k = params[c]["L"], params[c]["kappa"]
        eps = np.asarray(LC.EPS_DOMAIN(x[j], L), dtype=np.float64); stray = np.asarray(LC.STRAY_DOMAIN(x[j], L, k), dtype=np.float64)   # law-module functions (IAM-Web eq:EPS_DOMAIN, eq:STRAY_DOMAIN)
        EPS[j] = eps; STR[j] = stray
        P[j] = np.where(cls[j] == 1, 1 - T * eps, np.where(cls[j] == 2, stray, np.where(np.isfinite(lvl[j]), lvl[j], 0.5)))
    return np.clip(P, 1e-6, 1 - 1e-6), EPS, STR

def gather(lines, ref):
    """molecules overlapping each unique run: per run, a list of (reference column indices, calls 1 = methylated, weight)."""
    lo, hi, cpg = ref["run_lo"], ref["run_hi"], ref["cpg"]; order = np.argsort(lo); los = lo[order]; his_max = np.maximum.accumulate(hi[order])
    out = {}; allbare = ref["allbare"]; ab = dict(calls=0, meth=0, mols=0, full=0)
    import bisect; _lo = los.tolist(); _hm = his_max.tolist(); _ab = np.asarray(allbare).tolist()
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        _i0 = int(p[1]); _e = _i0 + len(p[2]) - 1; _s = bisect.bisect_right(_lo, _e); _a = bisect.bisect_left(_ab, _i0)
        if not ((_s > 0 and _hm[_s - 1] >= _i0) or (_a < len(_ab) and _ab[_a] <= _e)): continue   # touches no unique run and no all-bare site
        i0, pat, w = int(p[1]), p[2], int(p[3]); pos = np.array([i0 + q for q, ch in enumerate(pat) if ch != "."], np.int64)
        if not len(pos): continue
        y = np.array([1 if ch == "C" else 0 for ch in pat if ch != "."], np.int8)
        if len(allbare): a = np.searchsorted(allbare, pos); inb = (a < len(allbare)) & (allbare[np.minimum(a, len(allbare) - 1)] == pos)
        else: inb = np.zeros(len(pos), bool)   # wiring check W2 (2026-12-09): a reference with no all-bare sites no longer fails
        if inb.any():
            ab["calls"] += int(inb.sum()) * w; ab["meth"] += int(y[inb].sum()) * w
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

def em_cell(mols, pX_of, Pothers, w_o, held):
    """EM over one cell's molecules: mols list of (cols, y, w); Pothers[o, col]; returns pi, rate, se."""
    n = sum(len(c) * w for c, _, w in mols)
    if not mols: return None
    lB = []; K = []; N = []; W = []
    for cols, y, w in mols:
        po = Pothers[:, cols]; lb = (y * np.log(po) + (1 - y) * np.log(1 - po)).sum(1)
        mx = lb.max(); lB.append(mx + np.log((w_o * np.exp(lb - mx)).sum())); K.append(int(y.sum())); N.append(len(y)); W.append(w)
    lB, K, N, W = map(np.array, (lB, K, N, W)); U = N - K
    pi, th = 0.5, (0.05 if held else 0.02)
    for _ in range(EM_ITER):
        p = (1 - th) if held else th
        lX = K * np.log(max(p, 1e-9)) + U * np.log(max(1 - p, 1e-9))
        a = np.log(max(pi, 1e-12)) + lX; b = np.log(max(1 - pi, 1e-12)) + lB; m = np.maximum(a, b); r = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m))
        pi_n = float((W * r).sum() / W.sum()); num = (W * r * (U if held else K)).sum(); den = (W * r * N).sum()
        th_n = float(np.clip(num / den, 1e-6, 1 - 1e-6)) if den > 0 else th
        if abs(pi_n - pi) < EM_TOL and abs(th_n - th) < EM_TOL: pi, th = pi_n, th_n; break
        pi, th = pi_n, th_n
    eff = (W * r * N).sum(); se = float(np.sqrt(th * (1 - th) / eff)) if eff > 0 else None
    return dict(pi=pi, rate=th, se=se, molecules=int(W.sum()), calls=int((W * N).sum()), effective_calls=float(eff))

def read(lines, shares, ref=None, meter=0.0, classed_L=None, detected=None):
    """lines: the sample's molecule lines; shares: {cell: share} from the Deconvolver (called cells); meter: the sample's own false-mark rate;
    detected: the cells the Deconvolver detects (interval excludes 0); only these are scored, the others stay in the background (None = all)."""
    ref = ref or load_ref()
    if ref is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    cells = [str(c) for c in ref["cells"]]; params = cell_params(cells, classed_L)
    P, EPS, STR = law_levels(ref, params); runs, ab = gather(lines, ref)
    _low = {str(k).strip().lower(): float(v) for k, v in shares.items()}; shares = {c: _low.get(c.strip().lower(), 0.0) for c in cells}
    unmatched = sorted(k for k, v in _low.items() if v > 0 and k not in {c.strip().lower() for c in cells})
    present = [c for c in cells if shares.get(c, 0) > 0]; res = {}
    _det = None if detected is None else {str(x).strip().lower() for x in detected}
    not_detected = sorted(c for c in present if _det is not None and c.strip().lower() not in _det)
    for c in present:
        if c in not_detected: continue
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
            cols = np.concatenate([m[0] for m in mols]); wts = np.concatenate([np.full(len(m[0]), m[2]) for m in mols])
            if held:
                ref_eps = float(np.average(EPS[j, cols], weights=wts)); score = LC.A_CONTROL_FREE(fit["rate"], ref_eps)
                row[tag] = dict(status="OK", A_cell=round(score, 4), A_se=round(LC.A_CONTROL_FREE(fit["se"], ref_eps), 4), eps_cell=fit["rate"], eps_law=ref_eps, **{k: v for k, v in fit.items() if k != "rate"})
            else:
                ref_q = float(np.average(STR[j, cols], weights=wts)); score = (fit["rate"] - meter) / ref_q
                row[tag] = dict(status="OK", B_cell=round(score, 4), B_se=round(fit["se"] / ref_q, 4), q_cell=fit["rate"], q_law=ref_q, meter=meter, **{k: v for k, v in fit.items() if k != "rate"})
        res[c] = row
    sf = dict(written_calls_per_million=round(1e6 * ab["meth"] / ab["calls"], 2) if ab["calls"] else None, calls=ab["calls"],
              fully_written_molecules_per_million=round(1e6 * ab["full"] / ab["mols"], 2) if ab["mols"] else None, molecules=ab["mols"])
    return dict(status="OK", label="each cell on IAM's Law at its unique runs (atlas v3)", score_first=sf, cells=res, unmatched_cells=unmatched, not_detected=not_detected, scored_only="cells the Deconvolver detects (share interval excludes 0)",
                reference=dict(unique_runs=int(len(ref["run_lo"])), cpgs=int(len(ref["cpg"])), all_bare=int(len(ref["allbare"]))))
