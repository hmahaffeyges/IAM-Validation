"""IAM-Deconvolver, development tools on Atlas_IAMCell_v3 (identification family wiring 2026-12-10; first written as edit 358, author
2026-12-06: 'get them wired in so we can let them work and learn via EVERY dataset that runs through the chain'). Runs on every sequenced
sample after the chain has counted it per CpG (tissue, whole blood, sorted cells, plasma and other cell-free DNA): which cells are present
and how sure, from the sample's own counts at the Deconvolver's v3 marker CpGs (Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet,
74 cell types including the megakaryocyte column; the same reference Stage D21 reads). Identify by the address; the cells found are then
scored on IAM's Law by the Law Sphere and each-cell stages. Tools (each documented in the Decoder):
  fit_v3          shares (fixed weights, unbiased, sum f = 1) together with the platform calibration line (a + b x level)
  jackknife_v3    block jackknife over contiguous marker blocks: share errors carrying person mismatch and genomic correlation
  lineages_v3     cells the reference cannot separate at this sample's counts (weak Fisher directions), with summed share and error
  sample_simplex  the posterior near the zero boundary (the banana): median and 5-95 % interval of a small share
  ilc_v3          matched filter per cell (constrained ILC; Remazeilles et al. 2011): unit response to one cell, zero to its siblings and
                  the offset, weighted by the cell's brilliance (atlas brill10)
  stack_z         stacked per-cell signal over every marker, brilliance-weighted
  look_elsewhere  false-discovery control (Benjamini-Hochberg) over every cell searched
  gof_v3          goodness of fit, split into what the atlas cells could explain and what none explains
  catch_all       the unknown cell: one more column, its level at each marker IAM's Law's level of the majority state, in the sample's
                  own loose share
  law_reference   physics-based reference channels: held and bare levels from IAM's Law at each cell's own looseness and loose share
  read_origin     read-level cell of origin, and molecules unlike any atlas cell (closer to the full surface)
  read            all of the above for one sample
Development, not commissioned: every reading is labelled development in the bundle and the report."""
import os, json, time, numpy as np
from scipy.optimize import nnls
from scipy.stats import norm
from scipy.special import ndtr, ndtri
HERE = os.path.dirname(os.path.abspath(__file__)); REF_DIR = os.path.join(HERE, "Runtime Matrices", "IAMCell_v3"); VERSION = "deconv_reference_v3"
PHI = 1.0     # edit 380a: the counting floor (binomial, exact). Used ONLY when the sample's own phi cannot be measured (measure_phi), and then flagged
PHI_B = PHI   # the same, in the zero-boundary sampler
NB = 50; STATUS_LABEL = "development (the Deconvolver's tools on Atlas_IAMCell_v3; not commissioned)"


# ===== IDENT-V3 (identification family wiring, 2026-12-10): the Deconvolver's development tools on Atlas_IAMCell_v3 =====
# The reference is the Deconvolver's v3 reference (Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet: 74 cell types, 6,646 marker
# CpGs, each cell's level mu and person spread sd per marker), the same one Stage D21 reads. The sample enters as the chain's own per-CpG
# counts (stage_law_sphere.count_pat_cpg), indexed at the marker CpGs only. Memory: every array is markers x cells (6,646 x 74, about 4 MB);
# the whole-genome counter is never copied (fancy indexing at the markers first, the cast after), and no cells x cells x markers array is
# ever formed (the per-cell filter and the stack loop over cells on markers x (lineage + 2) matrices).
import bisect, resource, sys
import stage_law_constants as LC
K_COVER = 2          # GUM coverage factor of every interval and detection call (the agreed bar, k = 2)
BH_Q = 0.05          # look-elsewhere: false-discovery rate over every cell searched (the chain's Locator uses the same rate)
LINEAGE_RHO = -0.5   # reporting convention: two cells share a lineage when the reference makes their share errors correlate at or below this
READ_MIN_CPG = 3     # a molecule judged against the full surface (coin flip) needs at least this many marker CpGs
READ_GUARD = 1e-4    # numerical guard only: a molecule's likelihood under a cell is never exactly 0
NB_V3 = 50           # contiguous blocks of marker CpGs (genomic order) in the block jackknife
LINE_APPLIED = False   # decision D3 (2026-12-10): ONE correction on the levels, the chain's laboratory correction (stage_conv_corr), made before
                       # the fit; the platform line (a + b x level) is a meter printed beside it (platform_meter), never applied a second time
LAW_REFERENCE_MAIN = True   # decision D2 (2026-12-10): the law-level reference is the main Deconvolver's identification reference (law_reference_v3),
                            # set by the planted check W_LAWREF (wire_checks_lawref.py), met against the measured-level reference
_LAYOUT = {}         # the atlas layout at the marker CpGs (cls, x, brilliance), read once per process


def load_v3(path=None):
    """The Deconvolver's v3 reference in genomic order: cells, marker CpG numbers (1-based, the counter's index), levels A and person spread S
    (markers x cells). None when the reference file is absent."""
    import stage_seq_atlas as SQ
    ref = SQ.deconv_reference_v3() if path is None else SQ.deconv_reference_of(path)
    if ref is None: return None
    R, M = ref; idx = np.array([int(k) for k in M], np.int64); o = np.argsort(idx, kind="stable")
    return dict(cells=[str(c) for c in R["cells"]], cpg=idx[o], A=R["mu"].to_numpy(np.float64)[o].clip(0.0, 1.0),
                S=R["sd"].to_numpy(np.float64)[o], version="deconv_reference_v3")


def counts_at(Ccpg, cpg):
    """The sample's two read halves at the marker CpGs only (index first, cast after: the genome-wide arrays are never copied)."""
    out = {}
    for k in ("meth_a", "calls_a", "meth_b", "calls_b"):
        v = np.asarray(Ccpg[k]); ok = cpg < len(v)
        x = np.zeros(len(cpg)); x[ok] = v[cpg[ok]].astype(np.float64); out[k] = x
    return out


def _var(p, n, f, S, phi):
    """Each marker's variance at mixture level p: counting with the sample's own overdispersion, plus the person's own cells (sum f^2 S^2).
    The level in the counting term is kept half a call from 0 and 1 (n calls cannot place a level closer), so an unconstrained fit that
    lands just outside [0, 1] never gives a marker an infinite weight."""
    h = 0.5 / (np.maximum(n, 1.0) + 1.0); p = np.clip(p, h, 1.0 - h)
    return phi * p * (1.0 - p) / np.maximum(n, 1.0) + (S ** 2) @ (f ** 2) + 1e-12


def _gls_op(A, w):
    """The fixed-weight least-squares operator with the one linear condition sum f = 1: f = Lz + c (unconstrained in sign)."""
    G = A.T @ (A * w[:, None]); C = np.linalg.pinv(G); Hm = C @ (A.T * w[None, :]); c1 = C.sum(1); s1 = c1.sum()
    P = np.eye(len(c1)) - np.outer(c1, np.ones(len(c1))) / s1
    return P @ Hm, c1 / s1, Hm


def fit_v3(y, n, A, S, phi, w=None, iters=15, cov=True, line=None):
    """Shares by the signed-off fit on main (stage_deconv_tools.fit_all, level rows; restored 2026-12-11 by the audit against main): weighted
    NON-NEGATIVE least squares with the sum-to-one row (weight 300), the shares normalised to sum 1, each marker's weight 1 / sqrt(V) refined
    from the current shares on every pass, V = phi p(1 - p)/n + b^2 sum_k f_k^2 S_k^2 + 1e-6 with p = a + b (A f) kept inside 0.005-0.995;
    up to `iters` passes (main: 15) until no share moves by 1e-6. Share covariance: main's Fisher information on the simplex,
    J (J^T H J)^-1 J^T with H = (b A)^T diag(1/V) (b A). The platform line a + b x level is fitted with the shares only when it is applied
    (LINE_APPLIED or line=True; b kept at or above 0.2, as main); otherwise a = 0, b = 1. No share is below 0; the shares sum to 1.
    w: the fixed weights the other tools use (the model at equal shares when not given); L, c0: the fixed-weight operator, kept for the
    matched filter only."""
    K = A.shape[1]
    if w is None: f0 = np.full(K, 1.0 / K); w = 1.0 / _var(A @ f0, n, f0, S, phi)
    L, c0, Hm = _gls_op(A, w); apply = LINE_APPLIED if line is None else line
    f = np.full(K, 1.0 / K); a, b = 0.0, 1.0; raw = 1.0; nn_ = np.maximum(n, 1.0)
    def _V(f, a, b):
        pm = np.clip(a + b * (A @ f), 0.005, 0.995); return phi * pm * (1 - pm) / nn_ + b * b * ((S ** 2) @ (f ** 2)) + 1e-6
    for _ in range(iters):
        V = _V(f, a, b); wl = 1.0 / np.sqrt(V)
        Aw = np.vstack([(b * A) * wl[:, None], 300 * np.ones((1, K))]); rhs = np.concatenate([(y - a) * wl, [300.0]])
        fn, _r = nnls(Aw, rhs); raw = float(fn.sum()); fn = fn / max(raw, 1e-12)
        if apply:
            x = A @ fn; ww = 1.0 / V
            if np.ptp(x) > 0.2:
                Xa = np.column_stack([np.ones_like(x), x]); Wd = Xa * ww[:, None]; ab = np.linalg.lstsq(Wd.T @ Xa, Wd.T @ y, rcond=None)[0]
                a, b = float(ab[0]), float(max(ab[1], 0.2))
        if np.abs(fn - f).max() < 1e-6: f = fn; break
        f = fn
    V = _V(f, a, b); z = (y - a) / b; p = a + b * (A @ f)
    if not cov: return dict(f=f, a=a, b=b, w=w, v=V, L=L, c0=c0, z=z, p=p, raw_sum=raw, line_applied=bool(apply))
    H = (b * A / V[:, None]).T @ (b * A); J = np.vstack([np.eye(K - 1), -np.ones((1, K - 1))]); Hr = J.T @ H @ J
    try: Vf = J @ np.linalg.inv(Hr) @ J.T
    except np.linalg.LinAlgError: Vf = J @ np.linalg.pinv(Hr) @ J.T
    return dict(f=f, a=a, b=b, w=w, v=V, L=L, c0=c0, cov=Vf, cov_ab=np.zeros((2, 2)), z=z, p=p, raw_sum=raw, line_applied=bool(apply))


def platform_meter(y, n, A, S, phi, fit, nb=NB_V3):
    """Decision D3 (2026-12-10): the platform calibration line read as a METER beside the laboratory correction, never applied. With the shares
    fixed at the fit (made on the laboratory-corrected levels), the levels are regressed on the mixture's reference level, level = a + b x (A f),
    with the fit's own fixed weights. Its uncertainty is the larger of the joint model (sandwich at the fitted point) and the block jackknife
    over contiguous marker blocks (GUM: the larger of Type A and Type B when they measure the same thing, as decision D4). On the atlas's
    scale the line reads a = 0 and b = 1 within k = 2; a departure says the laboratory correction left a residual line, recorded, never
    removed a second time."""
    x = A @ fit["f"]; w = fit["w"]; X = np.column_stack([np.ones_like(x), x]); G = X.T @ (X * w[:, None])
    ab = np.linalg.solve(G, X.T @ (w * y)); Gi = np.linalg.inv(G); p = X @ ab; v = _var(p, n, fit["f"], S, phi)
    cov = Gi @ ((X * (w * w * v)[:, None]).T @ X) @ Gi; se_m = np.sqrt(np.clip(np.diag(cov), 0, None))
    N = len(y); e = np.linspace(0, N, nb + 1).astype(int); J = []
    for k in range(nb):
        keep = np.ones(N, bool); keep[e[k]:e[k + 1]] = False; Xk = X[keep]; wk = w[keep]
        J.append(np.linalg.solve(Xk.T @ (Xk * wk[:, None]), Xk.T @ (wk * y[keep])))
    J = np.array(J); se_j = np.sqrt((nb - 1) / nb * ((J - J.mean(0)) ** 2).sum(0)); se = np.maximum(se_m, se_j)
    a, b = float(ab[0]), float(ab[1])
    return dict(a=round(a, 6), b=round(b, 6), a_se=round(float(se[0]), 6), b_se=round(float(se[1]), 6),
                on_the_atlas_scale=bool(abs(a) <= K_COVER * se[0] and abs(b - 1.0) <= K_COVER * se[1]), applied=False,
                name="platform calibration line (offset and gain), a meter beside the laboratory correction",
                note=("level = a + b x the mixture's reference level, read with the shares fixed; ONE correction acts on the levels (the laboratory "
                      "correction, before the fit); this line is printed beside it and never applied (decision D3)"),
                uncertainty="the larger of the joint model and the block jackknife (k = 2 for on_the_atlas_scale)")


def jackknife_v3(y, n, A, S, phi, w, nb=NB_V3):
    """Block jackknife over contiguous blocks of marker CpGs (genomic order): share covariance and the platform line's errors, carrying the
    person-to-person mismatch and its correlation along the genome."""
    N = len(y); e = np.linspace(0, N, nb + 1).astype(int); F, AB = [], []
    for k in range(nb):
        keep = np.ones(N, bool); keep[e[k]:e[k + 1]] = False
        r = fit_v3(y[keep], n[keep], A[keep], S[keep], phi, w=w[keep], cov=False); F.append(r["f"]); AB.append((r["a"], r["b"]))
    F, AB = np.array(F), np.array(AB); c = (nb - 1) / nb; d = F - F.mean(0)
    return c * d.T @ d, np.sqrt(c * ((AB - AB.mean(0)) ** 2).sum(0))


def share_u(fit, Cj, ab_jk):
    """Each share's standard uncertainty: the larger of its two evaluations of the same component, the block jackknife (Type A: carries the
    person mismatch and genomic correlation) and the joint model (Type B: counting, person spread and the platform line's own error)."""
    sj = np.sqrt(np.clip(np.diag(Cj), 0, None)); sm = np.sqrt(np.clip(np.diag(fit["cov"]), 0, None)); smab = np.sqrt(np.clip(np.diag(fit["cov_ab"]), 0, None))
    return np.maximum(sj, sm), sj, sm, np.maximum(ab_jk, smab)


def lineages_v3(cov, cells):
    """Cells the reference cannot separate at this sample's own counts: linked when their share errors correlate at or below LINEAGE_RHO
    (the reference's weak Fisher directions); the connected groups are the lineages."""
    sd = np.sqrt(np.clip(np.diag(cov), 1e-30, None)); R = cov / np.outer(sd, sd); K = len(cells); par = list(range(K))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(R <= LINEAGE_RHO, 1))): par[find(i)] = find(j)
    grp = [find(i) for i in range(K)]; return grp, R


def look_elsewhere(f, se, q=BH_Q):
    """Benjamini-Hochberg over every cell searched: z = share / se (one-sided), q-values; called = q-value <= q."""
    z = np.where(se > 0, f / np.maximum(se, 1e-12), 0.0); p = norm.sf(z); n = len(p); o = np.argsort(p)
    qv = np.empty(n); prev = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * n / (r + 1)); qv[i] = prev
    return qv, qv <= q


def _trunc_normal(mu, sd, lo, hi, rng):
    if hi - lo < 1e-15: return lo
    a, z = ndtr((lo - mu) / sd), ndtr((hi - mu) / sd)
    if z - a < 1e-12: return lo if abs(lo - mu) < abs(hi - mu) else hi
    u = rng.uniform(a, z); return float(np.clip(mu + sd * ndtri(u), lo, hi))


def sample_simplex(Hf, bf, f0, n_sweeps=400, burn=100, thin=3, seed=0):
    """The posterior of the shares on the simplex (flat prior, the zero boundary kept): pairwise moves that keep sum f = 1, each an exact draw
    from the Gaussian likelihood (precision Hf, linear term bf) truncated to the simplex. Returns the kept draws (the banana near zero)."""
    rng = np.random.default_rng(seed); C = len(f0); f = np.clip(np.asarray(f0, float), 0, None); f = f / f.sum(); g = bf - Hf @ f; out = []
    dH = np.diag(Hf).copy()
    for sw in range(n_sweeps):
        I = rng.integers(0, C, 4 * C); J = (I + rng.integers(1, C, 4 * C)) % C
        for i, j in zip(I, J):
            a = dH[i] + dH[j] - 2 * Hf[i, j]
            if a <= 1e-12: continue
            t = _trunc_normal((g[i] - g[j]) / a, 1 / np.sqrt(a), -f[i], f[j], rng)
            if t == 0: continue
            f[i] += t; f[j] -= t; g -= t * (Hf[:, i] - Hf[:, j])
        if sw >= burn and (sw - burn) % thin == 0: out.append(f.copy())
    return np.array(out)


def ilc_v3(k, sib, z, A, f, v, b, wk, L):
    """Matched filter for cell k (constrained ILC; Remazeilles et al. 2011): unit response to k, zero response to its lineage siblings and to the
    platform offset; every other cell is taken out at its fitted share. Weights = inverse variance x the cell's brilliance at each marker. The
    filter is linear in the levels (the other cells' shares are, through L), so its error is propagated exactly: g = h - (h A_rest) L_rest,
    var = sum g^2 v / b^2 (any fixed weights keep it unbiased). Returns (share, se)."""
    keep = [k] + [j for j in sib if j != k]; m = np.ones(A.shape[1], bool); m[keep] = False
    r = z - A[:, m] @ f[m]; X = np.column_stack([A[:, keep], np.ones(len(z))]); vz = v / b ** 2; Om = wk / vz
    Ci = np.linalg.pinv(X.T @ (X * Om[:, None])); h = Om * (X @ Ci[:, 0]); est = float(h @ r)
    g = h - (h @ A[:, m]) @ L[m]
    return est, float(np.sqrt(max((g ** 2 * vz).sum(), 0.0)))


def stack_z(k, y, n, A, S, phi, w, v, wk=None):
    """Stacked signal of cell k over every marker CpG (stacking, as in stacked cosmological maps): z = sum c (y - p_others) / sqrt(sum c^2 var).
    p_others = the sample refitted WITHOUT k (shares and platform line), so the others take whatever they can of k's signal and what is left is
    k's alone. The stacking weights never depend on the sample's levels (a data-dependent weight correlates with the residual it multiplies):
    d = k's reference level minus the mean of the other cells' reference levels; c = k's brilliance signed by d, or d x the fixed weight
    when no brilliance is given."""
    o = np.ones(A.shape[1], bool); o[k] = False; r = fit_v3(y, n, A[:, o], S[:, o], phi, w=w, cov=False)
    po = r["p"]; d = A[:, k] - A[:, o].mean(1)
    c = (np.sign(d) * wk) if wk is not None else d * w
    den = float(np.sqrt((c ** 2 * v).sum())); return float((c * (y - po)).sum() / den) if den > 0 else None


def gof_v3(y, p, v, A, fit, S=None, cpg=None, rho=None):
    """Goodness of fit: chi-square of the standardized residual per degree of freedom, split into the part some re-weighting of the atlas cells
    could explain (its projection on the cells' span and the offset) and the part no atlas cell explains (orthogonal: a cell missing from the
    atlas, or the person's own departure). Its null width (k = 2) carries the genome covariance of person differences (decision D9, AT08):
    markers closer than the largest measured lag share person variance, sum_g f_g^2 S_ig S_jg rho_g(lag) (stage_atlas_layers.
    correlated_chi2_var), so var(chi2) = 2 sum_ij R_ij^2; without the atlas layout's correlation by lag the markers are taken as independent
    (var(chi2) = 2 N) and the record says so."""
    r = (y - p) / np.sqrt(v); N, K = A.shape; X = np.column_stack([A * fit["b"], np.ones(N)]) / np.sqrt(v)[:, None]
    beta = np.linalg.lstsq(X, r, rcond=None)[0]; rs = X @ beta; chi = float((r ** 2).sum()); cs = float((rs ** 2).sum()); dof = max(N - K - 1, 1)
    s2, pairs, basis = float(N), 0, "markers taken as independent (no correlation by lag in the atlas layout)"
    if S is not None and cpg is not None and rho is not None and any(rho):
        import stage_atlas_layers as AL
        s2, pairs = AL.correlated_chi2_var(cpg, S, fit["f"], v, rho); basis = "genome covariance of person differences (atlas v3 correlation by lag, AT08)"
    hw = K_COVER * float(np.sqrt(2.0 * s2)) / dof; red = chi / dof
    return dict(chi2_red=round(red, 4), chi2_span=round(cs, 3), chi2_orthogonal=round(chi - cs, 3), dof=int(dof),
                out4_share=round(float((np.abs(r) > 4).mean()), 6), name="goodness of fit (reduced chi-square, residual null test)",
                null_halfwidth_k2=round(hw, 4), null_state=("within the null (k = 2)" if abs(red - 1.0) <= hw else ("above the null" if red > 1.0 else "below the null")),
                correlated_pairs=int(pairs), null_basis=basis)


def unknown_states(x, L, kappa):
    """The catch-all cell's three law states at each marker (IAM's Law, nothing fitted): held, 1 - q with q = T eps(x, L) (the
    laboratory's term on held molecules); bare, the stray level 1/(1 + D(x, L, kappa)); loose, the coin flip (the full surface)."""
    import stage_law_sphere as LS
    held = 1.0 - LS.loss_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(x, L))); bare = np.asarray(LC.STRAY_DOMAIN(x, L, kappa), float)
    return np.column_stack([held, bare, np.full(len(x), LC.CEILING_EPS)])


def unknown_column(A, U, cls=None):
    """The unknown cell's level at each marker: the law's level of the state most atlas cells are in there (the class most cells carry in the
    atlas layout; without the layout, held where most cells' levels lie above the coin flip and bare where most lie below). The markers are
    the 74 cells' identity marks, so a cell the atlas lacks carries none of them: at every marker it sits in the majority state, at the level
    IAM's Law gives that state at the marker's looseness in the sample's own loose share. Returns the column and the state counts."""
    if cls is not None and np.isfinite(cls).any():
        c = np.nan_to_num(cls, nan=0).astype(int); cnt = np.stack([(c == 1).sum(1), (c == 2).sum(1), (c == 3).sum(1)], 1); st = cnt.argmax(1)
        st = np.where(cnt.max(1) > 0, st, np.where(np.median(A, 1) > U[:, 2], 0, 1))
    else: st = np.where((A > U[:, [2]]).sum(1) * 2 > A.shape[1], 0, 1)
    col = U[np.arange(len(st)), st]
    return col, dict(held=int((st == 0).sum()), bare=int((st == 1).sum()), loose=int((st == 2).sum()))


def catch_all(y, n, A, S, phi, ucol, w0=None, keep=None):
    """The unknown cell (reference-free catch-all column): one more column beside the 74, its level from IAM's Law (unknown_column), solved with
    the shares and the platform line in the same unbiased fixed-weight fit (sum of all shares 1). Its person spread is taken as the atlas cells'
    median at each marker. Interval share +/- k u from the joint model; detected when the interval excludes 0."""
    if keep is not None and len(keep) >= 2: A = A[:, keep]; S = S[:, keep]   # the unknown fitted with the called cells alone (option E, as the headline shares)
    Au = np.column_stack([A, ucol]); Su = np.column_stack([S, np.median(S, 1)]); r = fit_v3(y, n, Au, Su, phi, w=w0)
    K = A.shape[1]; fu = float(r["f"][K]); u = float(np.sqrt(max(r["cov"][K, K], 0.0)))
    return dict(share=round(fu, 5), u=round(u, 5), interval=[round(fu - K_COVER * u, 5), round(fu + K_COVER * u, 5)], detected=bool(fu - K_COVER * u > 0),
                cells_shares_with_unknown={"sum_of_atlas_shares": round(float(r["f"][:K].sum()), 5)},
                interval_rule=f"share +/- {K_COVER} u, u from the joint model of shares and platform line (fixed weights, unbiased)")


def _norm_name(c):
    import re; return re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip()


def marker_layout(R, r=None):
    """The atlas v3 layout at the marker CpGs, read from IAMCELL_ATLAS (every file checked against its manifest): each cell's class (cls: 0
    unclassed, 1 held, 2 bare, 3 loose), domain looseness x (x250 / 250) and brilliance at 10 calls (brill10), plus each cell's L and kappa from
    tier0/dictionary.json (measured by role). Only the row groups that hold a marker are read, one layer and one chromosome at a time, and only
    the marker rows are kept. None when the atlas is absent."""
    import stage_iamcell_atlas as V3, pyarrow as pa, pyarrow.parquet as pq
    root = V3.root(r)
    if root is None: return None
    key = (root, int(len(R["cpg"])), int(R["cpg"][-1]))
    if key in _LAYOUT: return _LAYOUT[key]
    acells = V3.cells(root); by = {_norm_name(c): c for c in acells}; cols = [by.get(_norm_name(c)) for c in R["cells"]]
    mk = R["cpg"]; mkl = mk.tolist(); N, K = len(mk), len(cols); out = {}
    for name in ("cls", "x250", "brill10"):
        X = np.full((N, K), np.nan)
        for rel in sorted(f for f in V3.manifest(root) if f.startswith(f"tier1/{name}/")):
            pf = pq.ParquetFile(V3.checked(root, rel)); ci = pf.schema_arrow.get_field_index("cpg"); have = [c for c in cols if c and c in pf.schema_arrow.names]
            for g in range(pf.num_row_groups):
                st = pf.metadata.row_group(g).column(ci).statistics
                if st is not None and st.has_min_max:
                    a0, b0 = bisect.bisect_left(mkl, int(st.min)), bisect.bisect_right(mkl, int(st.max))
                    if a0 >= b0: continue
                T = pf.read_row_group(g, columns=["cpg"] + have); cp = T.column("cpg").to_numpy().astype(np.int64)
                j = np.searchsorted(mk, cp); j = np.clip(j, 0, N - 1); hit = mk[j] == cp
                if not hit.any(): del T; continue
                rows = np.nonzero(hit)[0]; S = T.take(pa.array(rows)); tgt = j[rows]
                for kk, c in enumerate(cols):
                    if c in have: X[tgt, kk] = S.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
                del T, S
        out[name] = X
    D = json.load(open(V3.tier0("dictionary.json", r=root)))["cells"]
    Lg = np.array([float((D.get(c) or {}).get("L")) if (c and (D.get(c) or {}).get("L") is not None) else np.nan for c in cols])
    kg = np.array([float((D.get(c) or {}).get("kappa")) if (c and (D.get(c) or {}).get("kappa") is not None) else np.nan for c in cols])
    rho = [((D.get(c) or {}).get("person_covariance_by_lag") or {}) if c else {} for c in cols]   # decision D9: each cell's correlation by lag (AT08)
    lay = dict(cls=out["cls"], x=np.clip(out["x250"] / 250.0, 1e-3, 1.0), brill=out["brill10"], L=Lg, kappa=kg, rho=rho,
               source="Atlas_IAMCell_v3 tier1 cls, x250, brill10 at the marker CpGs; tier0/dictionary.json", unmatched=[c for c, a in zip(R["cells"], cols) if a is None])
    _LAYOUT[key] = lay; return lay


def law_reference(A, lay):
    """Physics-based reference channels: each cell's level at a marker from IAM's Law where its class is held (1 - q, q = T eps(x, L))
    or bare (1/(1 + D(x, L, kappa))); its measured atlas level where loose or unclassed (layout, measured by role). A cell without its own L
    keeps its measured levels; one without its own kappa takes KAPPA_POOLED (law module) on the bare side, flagged."""
    import stage_law_sphere as LS
    AL = A.copy(); used = np.zeros(A.shape, bool); pooled = []
    for g in range(A.shape[1]):
        L = lay["L"][g]
        if not np.isfinite(L): continue
        kap = lay["kappa"][g]
        if not np.isfinite(kap): kap = LC.KAPPA_POOLED; pooled.append(g)
        x = np.nan_to_num(lay["x"][:, g], nan=1.0); c = lay["cls"][:, g]
        h = c == 1; br = c == 2
        if h.any(): AL[h, g] = 1.0 - LS.loss_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(x[h], L)))
        if br.any(): AL[br, g] = np.asarray(LC.STRAY_DOMAIN(x[br], L, kap), float)
        used[:, g] = h | br
    return AL, used, pooled


def law_reference_v3(dsr, layout=None):
    """Decision D2 (W_LAWREF met, 2026-12-10): the main Deconvolver's identification reference on IAM's Law. dsr: the v3 reference as Stage D21
    reads it (stage_seq_atlas.deconv_reference_v3: R with the mu and sd tables, and the marker ids). Each cell's level at a marker becomes the
    law's level where the atlas layout classes it held or unmethylated (law_reference: the held level of EPS_DOMAIN at the marker's looseness
    and the cell's loose share, the stray level STRAY_DOMAIN), its measured level where loose or unclassed (layout, measured by role); the
    person spread sd is unchanged. Returns ((R_law, markers), record); (dsr, record with the reason) when the atlas layout is not available."""
    import pandas as pd
    R0, M = dsr; Rv = load_v3()
    lay = layout if layout is not None else (marker_layout(Rv) if Rv is not None else None)
    if Rv is None or lay is None or not np.isfinite(np.asarray(lay["L"], float)).any():
        return dsr, dict(reference="measured levels", reason="the atlas v3 layout at the markers is not available (IAMCELL_ATLAS): the measured-level reference is read, labelled")
    AL, used, pooled = law_reference(Rv["A"], lay)
    T = pd.DataFrame(AL, index=[int(c) for c in Rv["cpg"]], columns=list(Rv["cells"]))
    mu = R0["mu"].copy(); vals = T.reindex([int(float(k)) for k in mu.index])[list(mu.columns)].to_numpy()
    mu.loc[:, :] = np.where(np.isfinite(vals), vals, mu.to_numpy())
    noL = [c for c, L in zip(Rv["cells"], np.asarray(lay["L"], float)) if not np.isfinite(L)]
    rec = dict(reference="IAM's Law (held and unmethylated levels from M and each cell's layout; loose and unclassed levels measured, as layout)",
               law_levels_used=int(used.sum()), cells_on_the_law=int(used.any(0).sum()), kappa_pooled_cells=[Rv["cells"][g] for g in pooled],
               cells_without_their_own_L=noL, decided_by="W_LAWREF (wire_checks_lawref.py), decision D2")
    return (dict(R0, mu=mu, reference="law"), M), rec


def _brill_weights(lay, k, N):
    """Cell k's brilliance at each marker as a weight (mean 1 over markers with a value; 0 where the atlas gives none). None without the layout."""
    if lay is None or lay.get("brill") is None: return None
    w = np.nan_to_num(lay["brill"][:, k], nan=0.0); w = np.where(w > 0, w, 0.0); m = w[w > 0].mean() if (w > 0).any() else 0.0
    return w / m if m > 0 else None


def read_origin(lines, R, fit, max_iter=200):
    """Read-level cell of origin (fragment-level deconvolution; credit: the read-level methods of the field). Every molecule that covers marker
    CpGs is scored under each cell's level read at its reference level (the laboratory correction is already on the sample's levels; the platform line is a meter, never applied: D3); identical molecules are pooled. The
    molecules' shares by EM (the cells' shares as the starting point); each molecule's posterior gives the cell it most likely came from and
    the split between lineage siblings on one fragment. Molecules with at least READ_MIN_CPG marker CpGs that every atlas cell explains worse
    than the full surface (every CpG a coin flip) are counted as unlike any atlas cell."""
    mk = R["cpg"]; mkl = mk.tolist(); N, K = R["A"].shape; lo = max(fit["a"], READ_GUARD)
    P = np.clip(fit["a"] + fit["b"] * R["A"], lo, 1 - lo); lP, l1P = np.log(P), np.log(1 - P)
    agg = {}; nlines = 0
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        nlines += 1; i0 = int(p[1]); pat = p[2]; j = bisect.bisect_left(mkl, i0)
        if j >= N or mkl[j] > i0 + len(pat) - 1: continue
        cols, ys = [], []
        while j < N and mkl[j] <= i0 + len(pat) - 1:
            ch = pat[mkl[j] - i0]
            if ch in "CT": cols.append(j); ys.append(ch == "C")
            j += 1
        if cols: kk = (tuple(cols), tuple(ys)); agg[kk] = agg.get(kk, 0) + int(p[3])
    if not agg: return dict(status="NOT_RUN", reason="no molecule covers a marker CpG", lines=nlines)
    keys = list(agg); w = np.array([agg[k] for k in keys], float); LL = np.empty((len(keys), K)); ncpg = np.empty(len(keys), int)
    for u, (cols, ys) in enumerate(keys):
        c = np.array(cols); yy = np.array(ys, bool); LL[u] = lP[c[yy]].sum(0) + l1P[c[~yy]].sum(0); ncpg[u] = len(c)
    pi = np.clip(fit["f"], 0, None) + 1.0 / (K * max(w.sum(), 1.0)); pi = pi / pi.sum(); mx = LL.max(1, keepdims=True); E = np.exp(LL - mx)
    for _ in range(max_iter):
        post = E * pi; post /= post.sum(1, keepdims=True); pin = (w[:, None] * post).sum(0) / w.sum()
        if np.abs(pin - pi).max() < 1e-9: pi = pin; break
        pi = pin
    post = E * pi; post /= post.sum(1, keepdims=True)
    Sc = E / (E @ pi)[:, None]; I = (Sc * w[:, None]).T @ Sc; Jm = np.vstack([np.eye(K - 1), -np.ones((1, K - 1))])   # observed information of the shares
    cov = Jm @ np.linalg.pinv(Jm.T @ I @ Jm) @ Jm.T; rse = np.sqrt(np.clip(np.diag(cov), 0, None))
    conf = (post.max(1) >= 0.95) & (ncpg >= READ_MIN_CPG); best = post.argmax(1)
    half = np.full(len(keys), LC.CEILING_EPS)   # the full surface: every CpG a coin flip
    coin = ncpg * np.log(half)                   # a molecule's log-likelihood there
    odd = (ncpg >= READ_MIN_CPG) & (LL.max(1) < coin); nm = float(w.sum()); n3 = float(w[ncpg >= READ_MIN_CPG].sum())
    cells = {R["cells"][g]: dict(read_share=round(float(pi[g]), 5), read_share_se=round(float(rse[g]), 5), molecules=round(float((w * post[:, g]).sum()), 1),
                                 confident_molecules=int(w[conf & (best == g)].sum())) for g in range(K)}
    return dict(status="OK", lines=nlines, molecules_at_markers=int(nm), molecules_3plus=int(n3), cells=cells,
                unlike_any_atlas_cell=dict(molecules=int(w[odd].sum()), per_million_3plus=round(1e6 * float(w[odd].sum()) / n3, 1) if n3 > 0 else None,
                                           nearest_cell=({R["cells"][g]: int(w[odd & (LL.argmax(1) == g)].sum()) for g in range(K) if (odd & (LL.argmax(1) == g)).any()})),
                rule=f"confident: posterior >= 0.95 with at least {READ_MIN_CPG} marker CpGs; unlike any atlas cell: every cell's likelihood below the coin flip's")


def _peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)


def measure_phi(C, units=None, min_calls=10):
    """P6 (NOISEKIT, 2026-12-08): the sample's own overdispersion from its two read halves, replacing the fixed PHI. Per unit with >= min_calls
    calls in each half: (p_a - p_b)^2 against its binomial expectation p(1-p)(1/n_a + 1/n_b) at the pooled level; phi = their summed ratio.
    It is the same unit-level overdispersion the share fit's variance needs (copies, within-unit heterogeneity, the meter's extra noise).
    The split is the counter's own random halves, so the person and the cell mix cancel (CMB half-mission noise map). Never below 1."""
    g = lambda k: np.asarray(C[k], np.float64) if units is None else np.asarray(C[k], np.float64)[units]
    ma, ca, mb, cb = g("meth_a"), g("calls_a"), g("meth_b"), g("calls_b")
    for mc in sorted({min_calls, 5, 3, 2}, reverse=True):   # edit 380a: thin samples are measured at fewer calls per half before giving up
        if mc > min_calls: continue
        ok = (ca >= mc) & (cb >= mc)
        if ok.sum() >= 200: break
    if ok.sum() < 200: return dict(phi=None, measured=False, units=int(ok.sum()), min_calls=2,
                                   note=f"not measurable: fewer than 200 units with 2 calls in each read half; the counting floor {PHI} used, so share intervals carry no copy noise")
    min_calls = mc
    pa, pb = ma[ok] / ca[ok], mb[ok] / cb[ok]; p = (ma[ok] + mb[ok]) / (ca[ok] + cb[ok]); ev = p * (1 - p) * (1 / ca[ok] + 1 / cb[ok])
    keep = ev > 0; d2 = float(((pa - pb) ** 2)[keep].sum()); Nt = (ca[ok] + cb[ok])[keep]; ratio = d2 / ev[keep].sum()
    for _ in range(20):   # the pooled level comes from the same calls: E[p(1-p) read] = p(1-p) (1 - phi/N), exact counting statistics, solved for phi
        new = d2 / float((ev[keep] / np.clip(1 - ratio / Nt, 0.05, None)).sum())
        if abs(new - ratio) < 1e-7: ratio = new; break
        ratio = new
    return dict(phi=max(ratio, 1.0), phi_raw=round(ratio, 4), measured=True, units=int(keep.sum()), min_calls=int(min_calls), note="measured from the sample's two read halves")

def read(Ccpg, route="cellular mixture", C_units=None, loose_share=None, lines=None, ref=None, layout=None, sweeps=400, seed=0, site_counts=None, lab_ref=None):
    """Every Deconvolver tool on one sequenced sample, on Atlas_IAMCell_v3. Ccpg: the chain's per-CpG counts (stage_law_sphere.count_pat_cpg:
    meth/calls in two read halves); route: the intake's route (recorded); C_units: the sample's pixel counts, used only to measure its copy
    overdispersion when the marker CpGs alone are too thin; loose_share: the sample's own loose share (the unknown cell's layout); lines: the
    sample's molecule lines (read-level origin; None skips it); ref / layout: a reference and atlas layout given directly (planted checks);
    by default the chain's v3 reference and the atlas at IAMCELL_ATLAS. site_counts / lab_ref (decision D3): the islands meter's counts and the
    laboratory correction's reference; when given, the sample's levels are put on the atlas's scale by the chain's ONE laboratory correction
    (stage_conv_corr.apply_levels, unclipped) before the fit, and the platform line is metered beside it, never applied."""
    t0 = time.time(); R = ref or load_v3()
    if R is None: return dict(status="NOT_AVAILABLE", label=STATUS_LABEL, reason="Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet missing")
    if Ccpg is None: return dict(status="NOT_RUN", label=STATUS_LABEL, reason="needs the sample's per-CpG counts (a sequencing molecule file)")
    T = R["cells"]; nC = len(T); c = counts_at(Ccpg, R["cpg"]); m = c["meth_a"] + c["meth_b"]; n = c["calls_a"] + c["calls_b"]; ok = n > 0
    if ok.sum() < nC + 3: return dict(status="NOT_RUN", label=STATUS_LABEL, reason=f"{int(ok.sum())} marker CpGs with calls; the fit needs more than the {nC} cells and the platform line's two numbers")
    PH = measure_phi(c); basis = "the marker CpGs' two read halves"
    if PH["phi"] is None and C_units is not None: PH = measure_phi(C_units); basis = "the sample's pixels' two read halves (the marker CpGs alone too thin)"
    PH["basis"] = basis if PH["phi"] is not None else "not measured: the counting floor used"; ph = PH["phi"] if PH["phi"] is not None else PHI
    A, S = R["A"][ok], R["S"][ok]; y = m[ok] / n[ok]; nn = n[ok]; cpg = R["cpg"][ok]
    labrec = dict(applied=False, reason="no islands-meter counts given: the levels are read as counted")
    if site_counts is not None:   # decision D3: ONE correction on the levels, the chain's laboratory correction, before the fit
        import stage_conv_corr as CC
        y, labrec = CC.apply_levels(y, site_counts, lab_ref if lab_ref is not None else CC.load_ref(), clip=False); y = np.asarray(y, float)
    lay = layout if layout is not None else marker_layout(R)
    layk = None if lay is None else {k: (v[ok] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in lay.items()}
    A_meas = A; ref_levels = "measured levels (the atlas v3 layout is not available: no law-level reference)"
    if LAW_REFERENCE_MAIN and layk is not None and np.isfinite(np.asarray(layk["L"], float)).any():   # decision D2: identify on the law-level reference
        A = law_reference(A_meas, layk)[0]; ref_levels = "IAM's Law (held and unmethylated levels from M and each cell's layout; loose and unclassed measured, as layout)"
    fit = fit_v3(y, nn, A, S, ph); f, a, b, v = fit["f"], fit["a"], fit["b"], fit["v"]
    Cj, ab_jk = jackknife_v3(y, nn, A, S, ph, fit["w"]); se, se_j, se_m, ab_se = share_u(fit, Cj, ab_jk)
    qv, called = look_elsewhere(f, se); grp, _ = lineages_v3(fit["cov"], T)
    Wv = 1.0 / v; Hf = b * b * (A.T @ (A * Wv[:, None])); bf = b * (A.T @ (Wv * (y - a)))
    Sm = sample_simplex(Hf, bf, np.clip(f, 1e-6, None), n_sweeps=sweeps, burn=sweeps // 4, thin=3, seed=seed)
    # the simplex puts noise mass on every absent cell and takes it from the present ones, so a CALLED cell's interval comes from the sampler
    # on the called cells alone (presence stays decided on the all-cell fit); a cell not called keeps the all-cell interval near zero
    sup = [k for k in range(nC) if called[k] and f[k] - K_COVER * se[k] > 0]; Son = None
    if len(sup) >= 2:
        fo = fit_v3(y, nn, A[:, sup], S[:, sup], ph); vo = 1.0 / fo["v"]; As = A[:, sup]
        Son = sample_simplex(fo["b"] ** 2 * (As.T @ (As * vo[:, None])), fo["b"] * (As.T @ (vo * (y - fo["a"]))), np.clip(fo["f"], 1e-6, None),
                             n_sweeps=sweeps, burn=sweeps // 4, thin=3, seed=seed)
    fm = fit   # the platform meter reads the line against the mixture level the headline shares give: the refit on the called cells when it exists
    if Son is not None: _ff = np.zeros(nC); _ff[sup] = fo["f"]; fm = dict(fit, f=_ff, w=fo["w"])
    gof = gof_v3(y, fit["p"], v, A, fit, S=S, cpg=cpg, rho=(layk or {}).get("rho"))   # decision D9: the null width with the genome covariance
    cells = []
    for k, t in enumerate(T):
        sib = [j for j in range(nC) if grp[j] == grp[k]]; wk = _brill_weights(layk, k, len(y))
        e_f, s_f = ilc_v3(k, sib, fit["z"], A, fm["f"], v, b, wk if wk is not None else np.ones(len(y)), fit["L"])
        lsh = float(f[sib].sum()); lse = float(np.sqrt(max(Cj[np.ix_(sib, sib)].sum(), 0.0)))
        sz = stack_z(k, y, nn, A, S, ph, fit["w"], v, wk); Sk = Son[:, sup.index(k)] if (Son is not None and k in sup) else Sm[:, k]
        _rf = Son is not None and k in sup   # restored 2026-12-11 (main, EDIT358 safeguard): a CALLED cell's headline share from the refit on the called cells only;
        # the non-negative all-cell fit puts noise mass on absent cells and the sum-to-one scaling shaves it off the real ones; the all-cell share is kept as share_all
        cells.append(dict(cell=t, share=round(float(fo["f"][sup.index(k)] if _rf else f[k]), 5), share_all=round(float(f[k]), 5),
                          share_basis=("refit on called cells" if _rf else "all-cell fit"), se=round(float(se[k]), 5), se_jackknife=round(float(se_j[k]), 5), se_model=round(float(se_m[k]), 5),
                          interval_k2=[round(float(f[k] - K_COVER * se[k]), 5), round(float(f[k] + K_COVER * se[k]), 5)],
                          present=bool(f[k] - K_COVER * se[k] > 0), q=round(float(qv[k]), 5), called_after_look_elsewhere=bool(called[k]),
                          interval_05=round(float(np.quantile(Sk, 0.05)), 5), interval_med=round(float(np.median(Sk)), 5),
                          interval_95=round(float(np.quantile(Sk, 0.95)), 5), interval_basis="sampler on the called cells" if Son is not None and k in sup else "sampler on all cells",
                          filter_share=round(e_f, 5), filter_se=round(s_f, 5), filter_weight="inverse variance x brilliance" if wk is not None else "inverse variance (no brilliance: atlas layout not available)",
                          stack_z=None if sz is None else round(sz, 3), stack_weight="brilliance, signed against the other cells' mean level" if wk is not None else "reference contrast x fixed weight (no brilliance)",
                          lineage=[T[j] for j in sib], lineage_share=round(lsh, 5), lineage_se=round(lse, 5)))
    cells.sort(key=lambda r: -r["share"]); lin = {}
    for k in range(nC):
        g = grp[k]
        if g not in lin:
            sib = [j for j in range(nC) if grp[j] == g]
            lin[g] = dict(members=[T[j] for j in sib], share=round(float(f[sib].sum()), 5), se=round(float(np.sqrt(max(Cj[np.ix_(sib, sib)].sum(), 0.0))), 5))
    out = dict(status="OK", label=STATUS_LABEL, reference=f"Atlas_IAMCell_v3 ({R['version']}, {nC} cell types, {len(R['cpg'])} marker CpGs)", route=route,
               markers_read=int(ok.sum()), markers=int(len(R["cpg"])), overdispersion=PH,
               instrument=platform_meter(y, nn, A, S, ph, fm), laboratory_correction=labrec,   # decision D3: the line metered, never applied
               raw_sum=round(fit["raw_sum"], 5), reference_levels=ref_levels, goodness_of_fit=gof, cells=cells, lineages=sorted(lin.values(), key=lambda r: -r["share"]),
               lineage_rule=f"cells whose share errors correlate at or below {LINEAGE_RHO} on this sample's counts (the reference's weak directions)",
               present=[r["cell"] for r in cells if r["present"] and r["called_after_look_elsewhere"]],
               detection_rule=f"present: share - {K_COVER} u > 0 (u the larger of the block jackknife and the joint model) and kept by Benjamini-Hochberg at q <= {BH_Q} over all {nC} cells",
               layout=("Atlas_IAMCell_v3 at IAMCELL_ATLAS" if layout is None else "given") if lay is not None else "NOT AVAILABLE (IAMCELL_ATLAS not set): no brilliance weights, no law channel")
    if loose_share is not None or (lay is not None and np.isfinite(lay["L"]).any()):
        Lu = float(loose_share) if loose_share is not None else float(np.nanmedian(lay["L"]))
        xu = np.nanmedian(layk["x"], axis=1) if layk is not None else np.full(len(y), LC.L_STAR)
        xu = np.where(np.isfinite(xu), xu, LC.L_STAR)
        try:
            ucol, states = unknown_column(A, unknown_states(xu, Lu, LC.KAPPA_POOLED), None if layk is None else layk["cls"])
            out["unknown_cell"] = dict(catch_all(y, nn, A, S, ph, ucol, keep=sup), majority_states=states, loose_share_used=round(Lu, 4),
                loose_share_source="the sample's own" if loose_share is not None else "median of the atlas cells' L (the sample's own not given)",
                looseness=("median over the atlas cells at each marker" if layk is not None else "l* = 1/e at every marker (atlas layout not available)"),
                state_source=("the atlas layout's majority class" if layk is not None else "the reference levels against the coin flip (atlas layout not available)"),
                kappa="KAPPA_POOLED (law module; the unknown cell has no dictionary value)", name="unknown cell type (reference-free catch-all column)")
        except Exception as e: out["unknown_cell"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    else: out["unknown_cell"] = dict(status="NOT_RUN", reason="needs the sample's loose share or the atlas dictionary's L")
    if layk is not None and np.isfinite(layk["L"]).any():
        try:
            AL, used, pooled = law_reference(A_meas, layk); fl = fit_v3(y, nn, AL, S, ph)
            fm = fl if A is A_meas else fit_v3(y, nn, A_meas, S, ph)   # decision D2: the measured levels read beside, labelled
            out["law_channel"] = dict(status="OK", name="methylation-level deconvolution with physics-based reference channels",
                                      shares={T[g]: round(float(fl["f"][g]), 5) for g in np.argsort(-fl["f"])[:12]},
                                      share_se_model={T[g]: round(float(np.sqrt(max(fl["cov"][g, g], 0))), 5) for g in np.argsort(-fl["f"])[:12]},
                                      chi2_red_law=gof_v3(y, fl["p"], fl["v"], AL, fl)["chi2_red"], chi2_red_measured=gof_v3(y, fm["p"], fm["v"], A_meas, fm)["chi2_red"],
                                      shares_measured_reference={T[g]: round(float(fm["f"][g]), 5) for g in np.argsort(-fm["f"])[:12]},
                                      law_levels_used=int(used.sum()), role=("the main Deconvolver's identification reference (W_LAWREF met; decision D2)" if LAW_REFERENCE_MAIN else "beside the measured-level reference, labelled (W_LAWREF not met)"),
                                      cells_on_the_law=int((used.any(0)).sum()), kappa_pooled_cells=[T[g] for g in pooled],
                                      rule="held: 1 - q with q = T eps(x, L); bare: 1/(1 + D(x, L, kappa)); loose or unclassed: the measured atlas level (layout, by role)")
        except Exception as e: out["law_channel"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    else: out["law_channel"] = dict(status="NOT_AVAILABLE", reason="needs the atlas v3 layout at the markers (cls, x250) and the dictionary's L (IAMCELL_ATLAS)")
    if lines is not None:
        try: out["read_origin"] = read_origin(lines, (dict(R, A=law_reference(R["A"], lay)[0]) if A is not A_meas else R), fit)   # decision D2: the same reference
        except Exception as e: out["read_origin"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    else: out["read_origin"] = dict(status="NOT_RUN", reason="no molecule lines given")
    out.update(peak_memory_mb=_peak_rss_mb(), secs=round(time.time() - t0, 1)); return out
