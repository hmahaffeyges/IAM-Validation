"""The Globe on Atlas_IAMCell_v3 (wiring edit 2026-12-10, the Sphere-Globe family). Identify by the address, score by the performance.

Places: the pixels of IAM's Law Sphere (each UCSC hg19 CpG island one pixel; outside islands, each block of 50 consecutive CpGs one pixel), the
sample's per-CpG counts summed into pixels (stage_law_sphere.to_units), read against the law's expected point per pixel in the sample's own cell
shares (stage_law_sphere.expect_v3). No control samples enter; nothing is fitted to a cohort.

Layout (address only): every pixel keeps one place on the Globe, set by its first CpG's index along the genome (genome order), painted on an
equal-area HEALPix map in NESTED order (Gorski et al. 2005): the pixel of rank k sits at sky pixel k x Npix / pixels. The address is the same for
every sample. Places are named from the Locator's gene library (stage_where), the layout reference whose unit ids are the pixel ids.

The departure at each pixel, oriented as the gauge reads it (stage_where.pixel_sides decides the side from the law's expected point):
  held pixels (expected point above the coin flip): x = unmethylated calls, expected share s = 1 - e;
  unmethylated pixels (expected point below the coin flip): x = methylated calls, expected share s = e.
  z = (x - n s) / sqrt(phi n s (1 - s)): positive = more writing than the law's point (right of the reference point, toward the full surface),
  negative = less writing (left, toward the lower fixed point); in counting standard errors with the sample's own copy overdispersion phi
  (stage_deconv_tools.measure_phi). The combined reading adds the law module's person-to-person width through OPERATING_HALFWIDTH (k = 2).
To first order z is also the entropy-side departure: a pixel's binary entropy rises with its departing share on both sides of the coin flip.

Readings (each against the law's own expectation, with its null):
  blocks_changed   pixels called by Benjamini-Hochberg at 5 % in each direction and on each side (right: stage_where.null_p, the Locator's null; left: its lower
                   tail), with those beyond the operating limit; on the autosomes, chrX and chrY separately
  epimutation_load share of pixels whose exact tail probability under the law's null is beyond the three-sigma tail, each direction, beside
                   the share the law's null allows
  clustering       var(sqrt(L) x mean z over runs of L consecutive pixels) / var(z), over its random-arrangement value from shuffles (L = 10),
                   and over its block-shuffle value (L = 100, runs of 10 kept); neighbor correlations at lags 1-9; on each pixel's z with the
                   map's measured monopole and dipole removed
  overdispersion   held errors per pixel against the law's held error at that pixel (EPS_LAB of the expected held error): index of dispersion
                   and the between-pixel squared coefficient of variation (Williams 1982), beside the sample's own copy overdispersion
  spectrum         pseudo angular power spectrum of the Globe map (sky_statistics), band powers over the law's white level, a shuffled and a
                   block-shuffled null; read on the map with its measured monopole and dipole removed (remove_tilt), as CMB practice removes them
  tilt             monopole and dipole of the Globe map (projection on the l = 0, 1 harmonics over the measured sky), sign-flip and shuffled nulls;
                   the measured values stay in the output, and the fitted monopole and dipole are removed from the map (and from each pixel's z)
                   before the clustering, the spectrum and the morphology read it
  morphology       Minkowski functionals V0, V1, V2 at thresholds -2..2 on the law's scale (0 = the law's point), V0 beside its Gaussian value,
                   V1 and V2 beside shuffles; on the map with its measured monopole and dipole removed
  entropy          the pixels' binary entropy (bits) beside the law's expected plug-in entropy at each pixel's calls
  territories      each territory (job) of the atlas v3 read on the Law Sphere: its maintenance error rate beyond its operating limit
  pair             two samples of one person (--prior-pat): pixel by pixel difference in departing share, Benjamini-Hochberg 5 %
"""
import os as _os, tempfile as _tf
for _k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "ASTROPY_CONFIG_DIR", "ASTROPY_CACHE_DIR"):   # 2026-12-10: the sky-map library's settings go to a temporary folder,
    _os.environ.setdefault(_k, _os.path.join(_tf.gettempdir(), "iamcell_" + _k.lower()))   # never the user's home (refused on locked-down machines)
    _os.makedirs(_os.environ[_k], exist_ok=True)
import os, numpy as np
import stage_law_constants as LC   # IAM's Law: every law number and law function by name

NSIDE = 128                 # HEALPix resolution of the Globe map (196,608 equal-area sky pixels): layout
RUN = 10                    # pixels per run: the clustering block and the block-shuffle run
RUN_WIDE = 100              # the wide clustering block, read against the block-shuffle null (runs of RUN kept)
LAGS = 9                    # neighbor-correlation lags
N_NULL = 20                 # shuffles per null
N_FLIP = 50                 # sign flips for the tilt null
MINK_NU = (-2.0, -1.0, 0.0, 1.0, 2.0)   # thresholds in combined standard units from the law's point
N_NULL_MINK = 20            # shuffles for the morphology null
SEM_K = 3.0                 # the field's three-sigma rule for an epimutation, here against the law's point
FDR = 0.05
K_COVER = 2                 # coverage factor (the k inside the law module's OPERATING_HALFWIDTH)
SEED = 20261210
STAGE = "The Globe on Atlas_IAMCell v3 (pixels by genome address; readings against IAM's Law)"
OLD_KEYS = ("_globe_html", "_globe_prose")   # SIGNOFF-RESTORE (2026-12-26, F746): the signed-off C-Score (each cell, sky) and the information sphere stay beside this Globe   # replaced on sequencing samples by this Globe
OLD_DEV_KEYS = ("genome_globe", "sky")


GLOBE_PLACES = 300   # called pixels carried in the bundle per direction (2026-12-14)

def genome_rank(umap, nU):
    """Each pixel's rank in genome order (by its first CpG index; pixels with no CpG go last). Address only."""
    u = np.asarray(umap[1:len(umap) - 1], np.int64); n = len(u)
    st = np.r_[0, np.flatnonzero(np.diff(u) != 0) + 1]; first = np.full(nU, n + 1, np.int64)
    np.minimum.at(first, u[st], st); o = np.argsort(first, kind="mergesort"); r = np.empty(nU, np.int64); r[o] = np.arange(nU)
    return r


def _bb_cdf(x, n, s, phi):
    """P(X <= x), X beta-binomial on n calls at share s with variance phi x n s (1 - s) (binomial where phi <= 1 or n < 2)."""
    from scipy.stats import betabinom, binom
    x, n, s = (np.asarray(v, float) for v in (x, n, s)); s = np.clip(s, 1e-12, 1 - 1e-12); out = binom.cdf(x, n, s)
    if phi <= 1.0: return out
    bb = n >= 2
    if bb.any():
        rho = np.clip((phi - 1.0) / (n[bb] - 1.0), 1e-12, 1 - 1e-9); c = 1.0 / rho - 1.0
        out[bb] = betabinom.cdf(x[bb], n[bb], s[bb] * c, (1 - s[bb]) * c)
    return out


def null_p_left(x, n, s, phi, width, side):
    """Lower-tail p of x departing calls out of n at expected share s (fewer than the law's point expects): the Locator's null (counting with
    the sample's phi, mixed over the person-to-person width) on its lower tail; exact where the normal screen gives z <= -SCREEN_Z."""
    import stage_where as LW
    from numpy.polynomial.hermite_e import hermegauss
    from scipy.stats import norm
    x, n, s = (np.asarray(v, float) for v in (x, n, s)); t, wt = hermegauss(LW.GH_NODES); wt = wt / wt.sum()
    ds = s * width if side == "loss" else s * (1 - s) * width
    z = (x - n * s) / np.sqrt(np.maximum(phi * n * s * (1 - s) + (n * ds) ** 2, 1e-12)); p = norm.cdf(z); ex = z <= -LW.SCREEN_Z
    if ex.any():
        pe = np.zeros(int(ex.sum()))
        for tj, wj in zip(t, wt): pe += wj * _bb_cdf(x[ex], n[ex], LW._shift(s[ex], width, tj, side), phi)
        p[ex] = pe
    return np.clip(p, 1e-300, 1)


def departures(C, X, phi=1.0):
    """Per pixel: tested mask, side (1 held, 2 unmethylated), z (counting), the ln reading, its operating half-width, the combined z, and the
    right / left p-values. Uses the Locator's own sides, null and ln reading (stage_where)."""
    import stage_where as LW
    P = LW.pixel_sides(C, X); nU = len(P["e"])
    D = dict(tested=np.zeros(nU, bool), side=np.zeros(nU, np.int8), z=np.full(nU, np.nan), rd=np.full(nU, np.nan), hw=np.full(nU, np.nan),
             zcomb=np.full(nU, np.nan), p_right=np.full(nU, np.nan), p_left=np.full(nU, np.nan), n=P["n"], x=np.full(nU, np.nan), s=np.full(nU, np.nan))
    for code, nm in ((1, "loss"), (2, "gain")):
        S = P[nm]; idx = np.flatnonzero(S["mask"])
        if not len(idx): continue
        x, n, s = S["x"][idx], P["n"][idx], S["s"][idx]
        rd, se = LW.reading_ln(x, n, s, phi, nm); hw = LC.OPERATING_HALFWIDTH(se, S["width"])
        D["tested"][idx] = True; D["side"][idx] = code; D["x"][idx] = x; D["s"][idx] = s
        D["z"][idx] = (x - n * s) / np.sqrt(np.maximum(phi * n * s * (1 - s), 1e-12)); D["rd"][idx] = rd; D["hw"][idx] = hw; D["zcomb"][idx] = K_COVER * rd / hw
        D["p_right"][idx] = LW.null_p(x, n, s, phi, S["width"], nm); D["p_left"][idx] = null_p_left(x, n, s, phi, S["width"], nm)
    return D


def paint(z, rank, nside=NSIDE):
    """The Globe map: pixel values in genome order onto HEALPix NESTED (rank k -> k x Npix / pixels); each sky pixel carries sum z / sqrt(count),
    unit variance under the law when z is. Returns (map with NaN where nothing was read, counts)."""
    npix = 12 * nside * nside; nU = len(z); pix = (np.asarray(rank, np.int64) * npix) // max(nU, 1); ok = np.isfinite(z)
    s = np.bincount(pix[ok], z[ok], npix); k = np.bincount(pix[ok], minlength=npix)
    return np.where(k > 0, s / np.sqrt(np.maximum(k, 1)), np.nan), k


def _ring(m):
    import healpy as hp
    return hp.reorder(m, n2r=True)


def block_shuffle(order_chrom, run=RUN, rng=None):
    """A permutation of genome-ordered positions that moves whole runs of `run` consecutive positions within each chromosome."""
    rng = rng or np.random.default_rng(SEED); ch = np.asarray(order_chrom); out = np.arange(len(ch))
    for c in np.unique(ch):
        pos = np.flatnonzero(ch == c); runs = [pos[i:i + run] for i in range(0, len(pos), run)]
        if len(runs) > 1: out[pos] = np.concatenate([runs[j] for j in rng.permutation(len(runs))])
    return out


def _c_ratio(zs, L):
    nb = len(zs) // L
    if nb < 2: return np.nan
    v = float(np.var(zs)); bm = zs[:nb * L].reshape(nb, L).mean(1) * np.sqrt(L)
    return float(np.var(bm) / v) if v > 0 else np.nan


def clustering(zs, chrom, rng):
    """zs: the read pixels' z in genome order; chrom: their chromosomes. C over free shuffles (random arrangement), C_wide over block shuffles."""
    if len(zs) < 20 * RUN_WIDE: return dict(status="NOT_RUN", reason=f"fewer than {20 * RUN_WIDE} pixels read")
    c10 = _c_ratio(zs, RUN); c100 = _c_ratio(zs, RUN_WIDE)
    n10 = np.array([_c_ratio(rng.permutation(zs), RUN) for _ in range(N_NULL)])
    nb = np.array([_c_ratio(zs[block_shuffle(chrom, RUN, rng)], RUN_WIDE) for _ in range(N_NULL)])
    lag = []; ch = np.asarray(chrom)
    for L in range(1, LAGS + 1):
        a, b = zs[:-L], zs[L:]; same = ch[:-L] == ch[L:]
        lag.append(round(float(np.corrcoef(a[same], b[same])[0, 1]), 4) if same.sum() > 10 else None)
    C10 = c10 / n10.mean(); C100 = c100 / nb.mean()
    lim10 = 1 + K_COVER * n10.std(ddof=1) / n10.mean(); lim100 = 1 + K_COVER * nb.std(ddof=1) / nb.mean()
    return dict(status="OK", pixels=int(len(zs)), C=round(float(C10), 4), limit=round(float(lim10), 4), within=bool(C10 <= lim10), run=RUN,
                C_wide=round(float(C100), 4), limit_wide=round(float(lim100), 4), within_wide=bool(C100 <= lim100), run_wide=RUN_WIDE,
                C_se=round(float(C10 * n10.std(ddof=1) / n10.mean()), 4), C_wide_se=round(float(C100 * nb.std(ddof=1) / nb.mean()), 4),   # SE-FOR-ALL: the statistic's spread over the shuffles at this pixel count
                neighbor_corr=lag, law_value=1.0, null=f"C: {N_NULL} free shuffles (random arrangement); C_wide: {N_NULL} within-chromosome shuffles of runs of {RUN} pixels")


def overdispersion(C, X, phi=1.0):
    """Held errors per pixel against the law's held error there (EPS_LAB(eps): the laboratory's term enters on held molecules). Index of
    dispersion against the law's point and around the sample's own level, and the between-pixel squared coefficient of variation rho."""
    import stage_law_sphere as LS
    nU = len(X["e"]); err, opp = (np.asarray(C[k], float)[:nU] for k in ("err", "opp")); ex = np.asarray(X["eps"], float)
    calls = np.asarray(C["calls_a"], float)[:nU] + np.asarray(C["calls_b"], float)[:nU]
    ok = (opp >= LS.MIN_OPP) & np.isfinite(ex) & (ex > 0) & ~LS.pileup_mask(calls)
    if ok.sum() < 20: return dict(status="NOT_RUN", reason="fewer than 20 held pixels with enough opportunities")
    e = err[ok]; o = opp[ok]; pl = np.asarray(LC.EPS_LAB(ex[ok]), float); E = o * pl; k = int(ok.sum())
    ID_law = float(np.sum((e - E) ** 2 / (E * (1 - pl))) / k)
    se_id = float(np.sqrt(np.sum(2 + 1 / (E * (1 - pl)) - 6 / o)) / k)   # binomial fourth moment: Var[(x - np)^2 / npq] = 2 + 1/(npq) - 6/n
    A = float(e.sum() / E.sum()); v = A * E * np.clip(1 - A * pl, 1e-9, 1); X2 = float(np.sum((e - A * E) ** 2 / v))
    rho = (X2 - (k - 1)) / max(A * E.sum(), 1e-12); rho_c = (X2 - phi * (k - 1)) / max(A * E.sum(), 1e-12)
    return dict(status="OK", pixels=k, index_of_dispersion_law=round(ID_law, 4), index_of_dispersion_own=round(X2 / (k - 1), 4),
                index_of_dispersion_se=round(se_id, 4), rho=round(float(rho), 6), rho_beyond_copies=round(float(rho_c), 6),
                copy_overdispersion=round(float(phi), 4), level_vs_law=round(A, 4), law_value=dict(index_of_dispersion=1.0, rho=0.0),
                meaning="above 1 (index) or 0 (rho): held errors vary between pixels more than counting at the law's point allows")


def spectrum(sky_nest, rank, chrom_sorted, zsrc, nside, rng):
    """Pseudo-C_l band powers of the Globe map over the law's white level (unit variance per sky pixel: 4 pi / Npix x f_sky), and over its
    shuffled and block-shuffled nulls."""
    import sky_statistics as SS
    ring = _ring(sky_nest); lmax = min(SS.LMAX, 3 * nside - 1); bands = [(a, b) for a, b in SS.BANDS if b <= lmax]
    cl, f_sky, good = SS.masked_spectrum(ring, lmax=lmax); bp = SS.bandpowers(cl, bands)
    white = 4 * np.pi / len(ring) * f_sky
    sh = SS.shuffled_null(ring, n_perm=N_NULL, lmax=lmax, rng=rng, bands=bands)
    okz = np.isfinite(zsrc); rk = rank[okz]; o_ = np.argsort(rk, kind="mergesort"); zt, rk = zsrc[okz][o_], rk[o_]
    blk = []
    for _ in range(N_NULL):
        zz = np.full(len(zsrc), np.nan); zz[rk] = zt[block_shuffle(chrom_sorted, RUN, rng)]
        m, _k = paint(zz, np.arange(len(zsrc)), nside); blk.append(SS.bandpowers(SS.masked_spectrum(_ring(m), lmax=lmax)[0], bands))
    blk = np.array(blk)
    return dict(status="OK", nside=nside, lmax=lmax, f_sky=round(f_sky, 4), bands=bands, bandpowers=[float(b) for b in bp],
                ratio_to_law_white=[round(float(b / white), 4) for b in bp], law_value=1.0,
                ratio_to_shuffled=[round(float(b / n), 4) for b, n in zip(bp, sh.mean(0))], ratio_to_block_shuffled=[round(float(b / n), 4) for b, n in zip(bp, blk.mean(0))],
                bands_above_block_null=[int(i) for i in np.flatnonzero(bp > blk.max(0))],
                note="pseudo-C_l of the cut sky (the MASTER coupling-matrix inversion is not applied; ratios to the nulls cancel the mask)")


def tilt_fit(sky_nest, nside):
    """The measured monopole and dipole of the Globe map: least-squares coefficients on 1, x, y, z over the measured sky pixels (the projection
    tilt() reports). None when fewer than 100 sky pixels were read."""
    import healpy as hp
    good = np.flatnonzero(np.isfinite(sky_nest))
    if len(good) < 100: return None
    xyz = np.array(hp.pix2vec(nside, good, nest=True)).T
    return np.linalg.lstsq(np.c_[np.ones(len(good)), xyz], sky_nest[good], rcond=None)[0]


def remove_tilt(z, rank, nside, coef):
    """Each pixel's z less its share of the fitted monopole and dipole: a sky pixel holding k read pixels carries sum z / sqrt(k) (paint), so
    each of its pixels gives up (c0 + c . n) / sqrt(k), n the sky pixel's direction; painting the result gives the map less the fit, exactly.
    As CMB practice removes the measured monopole and dipole before the spectrum and the morphology are read."""
    import healpy as hp
    z = np.asarray(z, float); npix = 12 * nside * nside; nU = len(z); pix = (np.asarray(rank, np.int64) * npix) // max(nU, 1); ok = np.isfinite(z)
    k = np.bincount(pix[ok], minlength=npix); n = np.array(hp.pix2vec(nside, np.arange(npix), nest=True)).T
    f = coef[0] + n @ np.asarray(coef[1:], float); out = z.copy(); out[ok] = z[ok] - f[pix[ok]] / np.sqrt(np.maximum(k[pix[ok]], 1))
    return out


def tilt(sky_nest, nside, rng):
    """Monopole and dipole of the Globe map: projection on 1, x, y, z over the measured sky pixels; sign-flip null (monopole) and shuffled null
    (dipole amplitude). The law's value is 0 for both. Read on the measured map; read() then removes the fit (remove_tilt) before the clustering,
    the spectrum and the morphology."""
    import healpy as hp
    good = np.flatnonzero(np.isfinite(sky_nest)); v = sky_nest[good]
    if len(v) < 100: return dict(status="NOT_RUN", reason="fewer than 100 sky pixels read")
    xyz = np.array(hp.pix2vec(nside, good, nest=True)).T; Am = np.c_[np.ones(len(v)), xyz]
    def proj(y): c = np.linalg.lstsq(Am, y, rcond=None)[0]; return c[0], c[1:]
    m0, d0 = proj(v); amp = float(np.linalg.norm(d0))
    fm = np.array([proj(v * rng.choice((-1.0, 1.0), len(v)))[0] for _ in range(N_FLIP)])
    fa = np.array([np.linalg.norm(proj(rng.permutation(v))[1]) for _ in range(N_NULL)])
    th, ph = hp.vec2ang(d0 / max(amp, 1e-12))
    return dict(status="OK", sky_pixels=int(len(v)), monopole=round(float(m0), 5), monopole_null_sd=round(float(fm.std(ddof=1)), 5),
                monopole_beyond_null=bool(abs(m0) > K_COVER * fm.std(ddof=1)), dipole_amplitude=round(amp, 5), dipole_null_mean=round(float(fa.mean()), 5),
                dipole_null_max=round(float(fa.max()), 5), dipole_beyond_null=bool(amp > fa.max()),
                dipole_direction_deg=dict(theta=round(float(np.degrees(th[0])), 2), phi=round(float(np.degrees(ph[0])), 2)), law_value=0.0,
                null=f"{N_FLIP} sign flips (monopole), {N_NULL} shuffles of the sky pixels (dipole)")


def minkowski(ring, nu=MINK_NU):
    """The three Minkowski functionals of a RING map at thresholds nu on the law's scale (no re-centering): V0 the share of pixels above, V1 the
    share of neighboring pixel pairs that cross, V2 patches above minus patches below (8-neighbor connectivity)."""
    import healpy as hp
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ring = np.asarray(ring, float); ns = hp.npix2nside(len(ring)); ok = np.isfinite(ring); pix = np.flatnonzero(ok); nb = hp.get_all_neighbours(ns, pix).T
    i = np.repeat(pix, 8); j = nb.reshape(-1); g = (j >= 0) & ok[np.clip(j, 0, None)] & (i < np.clip(j, 0, None)); i, j = i[g], j[g]
    def comps(sel):
        kk = sel[i] & sel[j]; A = coo_matrix((np.ones(int(kk.sum())), (i[kk], j[kk])), shape=(len(ring), len(ring)))
        _, lab = connected_components(A, directed=False); return len(np.unique(lab[np.flatnonzero(sel)]))
    out = []
    for t in nu:
        up = np.zeros(len(ring), bool); up[ok] = ring[ok] > t
        out.append(dict(nu=t, V0=float(up[ok].mean()), V1=float((up[i] != up[j]).mean()) if len(i) else np.nan, V2=int(comps(up & ok) - comps(~up & ok))))
    return out


def morphology(sky_nest, rng):
    from scipy.stats import norm
    ring = _ring(sky_nest); obs = minkowski(ring); okr = np.flatnonzero(np.isfinite(ring)); nulls = []
    for _ in range(N_NULL_MINK):
        r2 = ring.copy(); r2[okr] = rng.permutation(ring[okr]); nulls.append(minkowski(r2))
    rows = []
    for q, o in enumerate(obs):
        row = dict(nu=o["nu"], V0=round(o["V0"], 5), V0_law=round(float(norm.sf(o["nu"])), 5), V1=round(o["V1"], 5), V2=o["V2"])
        for f in ("V1", "V2"):
            nv = np.array([nl[q][f] for nl in nulls], float); mu, sd = float(nv.mean()), float(nv.std(ddof=1))
            row[f + "_null_mean"] = round(mu, 5); row[f + "_null_sd"] = round(sd, 5); row[f + "_outside_null"] = bool(abs(o[f] - mu) > K_COVER * sd)
        rows.append(row)
    return dict(status="OK", thresholds="combined standard units from the law's point (0 = the law's point)", rows=rows,
                null=f"{N_NULL_MINK} shuffles of the measured sky pixels (V1, V2: outside the null beyond k = 2 of its spread); V0 beside the Gaussian share above each threshold")


def _H(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def entropy(D, X, phi=1.0):
    """Pixel binary entropy (bits), call-weighted over the pixels read, beside the law's expected plug-in entropy H(e) - phi / (2 n ln 2)
    (second-order counting bias at the pixel's own calls). The full surface carries H at the upper fixed point."""
    t = D["tested"]
    if not t.any(): return dict(status="NOT_RUN", reason="no pixel read")
    n = D["n"][t]; e = np.asarray(X["e"], float)[t]; side = D["side"][t]
    f = np.where(side == 1, 1 - D["x"][t] / n, D["x"][t] / n)   # the observed methylated share
    Ho = float(np.sum(n * _H(f)) / n.sum()); Hl = float(np.sum(n * (_H(e) - phi / (2 * n * np.log(2)))) / n.sum())
    return dict(status="OK", pixels=int(t.sum()), entropy_bits=round(Ho, 5), law_expected_bits=round(Hl, 5), ratio_to_law=round(Ho / Hl, 4) if Hl > 0 else None,
                full_surface_bits=round(float(_H(LC.CEILING_EPS)), 5), law_value=1.0)


def _territory_names():
    try:
        import json, stage_iamcell_atlas as V3
        r = V3.root()
        if r is None: return {}
        d = json.load(open(V3.checked(r, "tier0/dictionary.json"), encoding="utf-8"))
        t = d.get("territories") or d.get("territory_names") or {}
        return {int(k): str(v) for k, v in (t.items() if isinstance(t, dict) else enumerate(t))}
    except Exception:
        return {}


def territories(rec, names=None):
    """Each territory (job) of the atlas v3 read on the Law Sphere: its maintenance error rate on the law's scale, in ln, beyond its operating
    limit (OPERATING_HALFWIDTH of its counting standard error and the person-to-person width) is a changed territory."""
    names = names if names is not None else _territory_names(); out = []
    for key, j in sorted(((rec or {}).get("jobs") or {}).items()):
        if not isinstance(j, dict) or j.get("hold_vs_law") is None or not j.get("hold_vs_law_se"): continue
        code = int(str(key).split("_")[-1]); h = float(j["hold_vs_law"]); rd = float(np.log(h)); se = float(j["hold_vs_law_se"]) / h
        hw = float(LC.OPERATING_HALFWIDTH(se, LC.SD_PERSON_LN_HELD))
        out.append(dict(territory=code, name=names.get(code, f"territory {code} of the atlas v3 sites layer"), pixels=j.get("units"),
                        maintenance_error_rate=h, reading_ln=round(rd, 4), operating_halfwidth_ln=round(hw, 4), changed=bool(abs(rd) > hw),
                        direction=("right: more writing" if rd > hw else "left: less writing" if rd < -hw else "within the operating range"),
                        angle_over_floor=j.get("alarm_law")))
    return dict(status="OK" if out else "NOT_RUN", territories_read=len(out), territories_changed=sum(t["changed"] for t in out), territories=out,
                rule="maintenance error rate per territory on IAM's Law; changed beyond the operating limit (k = 2, counting and person-to-person width)")


def pair(Ca, Cb, X, phi_a=1.0, phi_b=1.0):
    """Two samples of one person, pixel by pixel (difference imaging): the departing share of this sample against the earlier one on the same
    side of the law's expected point; two-sided counting test at the pooled share (no person width: one person), Benjamini-Hochberg 5 %."""
    import stage_where as LW
    from scipy.stats import norm
    Pa = LW.pixel_sides(Ca, X); Pb = LW.pixel_sides(Cb, X); ph = max(float(phi_a), float(phi_b), 1.0); rows = {}
    import stage_law_sphere as LS
    for nm in ("loss", "gain"):
        idx = np.flatnonzero(Pa[nm]["mask"] & (Pb["n"] >= LS.MIN_CALLS)); xa, na = Pa[nm]["x"][idx], Pa["n"][idx]
        xb = (Pb["n"] - Pb["k"])[idx] if nm == "loss" else Pb["k"][idx]; nb = Pb["n"][idx]
        p0 = (xa + xb) / (na + nb); se = np.sqrt(np.maximum(ph * p0 * (1 - p0) * (1 / na + 1 / nb), 1e-12)); d = xa / na - xb / nb; z = d / se
        p = np.clip(2 * norm.sf(np.abs(z)), 1e-300, 1); keep, qv, cut = LW.bh(p, FDR) if len(p) else (np.zeros(0, bool), np.zeros(0), 0.0)
        rows[nm] = dict(compared=int(len(idx)), called=int(keep.sum()), more_writing_in_this_sample=int((keep & (d > 0)).sum()),
                        less_writing_in_this_sample=int((keep & (d < 0)).sum()), p_cut=float(cut))
    return dict(status="OK", fdr=FDR, overdispersion_used=round(ph, 4), sides=rows,
                note="both samples on the same pixels and the same side of the law's expected point; depth and conversion differences between runs read as change")


def read(C, X, umap, rec=None, phi=None, prior=None, nside=NSIDE, seed=SEED, map_out=None, names=None):
    """C: the sample's pixel counts (stage_law_sphere.to_units); X: the law's expected point per pixel (expect_v3); umap: CpG -> pixel;
    rec: the Law Sphere record (territories); phi: measure_phi's record or a number; prior: (C, phi) of an earlier sample of the same person.
    Returns the Globe record (bundle key 'globe')."""
    if X is None: return dict(stage=STAGE, status="NOT_AVAILABLE", drawn=False, reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    if X.get("status") != "OK": return dict(stage=STAGE, status="NOT_RUN", drawn=False, reason=X.get("reason") or "the law's expected point was not built")
    import stage_where as LW
    from scipy.stats import norm
    ph, phrec = LW._phi_of(phi); rng = np.random.default_rng(seed); nU = len(X["e"])
    D = departures(C, X, ph); t = D["tested"]; rank = genome_rank(umap, nU)
    chroms = list(X.get("chromosomes") or []); cu = np.asarray(X["chrom"], np.int64) if "chrom" in X else np.full(nU, -1)
    cname = np.array(chroms + ["unknown"]); chrom_of = cname[np.where((cu >= 0) & (cu < len(chroms)), cu, len(chroms))]
    out = dict(stage=STAGE, status="OK", drawn=True,
               atlas="Atlas_IAMCell v3 (10.5281/zenodo.25001829)", shares_used=X.get("shares_used"), unmatched_cells=X.get("unmatched"),
               reference="IAM's Law expected point per pixel in the sample's own cell shares (no control samples)",
               layout=dict(pixels=int(nU), order="genome order of each pixel's first CpG", map="HEALPix NESTED", nside=nside, names="the Locator's gene library (stage_where)"),
               overdispersion=phrec, pixels_read=int(t.sum()), orientation="positive = more writing than the law's point (right of 1); negative = less writing (left)")
    if not t.any(): out.update(status="NOT_RUN", drawn=False, reason="no pixel read at the Law Sphere's minimum calls"); return out
    idx = np.flatnonzero(t); auto = ~np.isin(chrom_of, ("chrX", "chrY")); bc = {}
    grp = lambda m: dict(autosomes=int((m & auto).sum()), chrX=int((m & (chrom_of == "chrX")).sum()), chrY=int((m & (chrom_of == "chrY")).sum()))
    # SIGNOFF-RESTORE (GLOBE-BLOCK-RULE, LOCATION-FIX amendment 2): changed blocks are called by the signed-off rule, each pixel's score
    # against the sample's own spread (median and MAD of the read pixels' scores) with a normal family-wise line at 5 % over the pixels read.
    # The law's point stays the reference of every score; only the spread a pixel is judged against is the sample's own, as signed off (the
    # signed-off healthy false-call rate: median 97 of about 81,000 blocks). The law-null count (each pixel against counting and one shared person width) is kept
    # beside as development: it calls healthy samples changed everywhere at depth.
    zt = D["z"][idx]; med = float(np.median(zt)); mad = float(1.4826 * np.median(np.abs(zt - med))) or 1.0
    line = float(norm.isf(0.05 / (2 * max(len(idx), 1)))); zs = np.full(nU, np.nan); zs[idx] = (zt - med) / mad
    for dname, sgn in (("right", 1.0), ("left", -1.0)):
        call = np.zeros(nU, bool); call[idx] = sgn * zs[idx] > line
        bc[dname] = dict(called=int(call.sum()), beyond_operating_limit=int((call & (np.abs(D["rd"]) > D["hw"])).sum()), by_chromosome=grp(call), _call=call)
    out["block_rule"] = dict(rule="as signed off: each pixel's score standardized by the sample's own median and MAD, normal family-wise line at 5 % over the pixels read",
                             median=round(med, 4), mad=round(mad, 4), line=round(line, 3), reference_false_call_rate="median 97 of about 81,000 blocks (0.12 %), range 5 to 1,391, on 34 independent reference libraries")
    _dev = {}
    for dname, pk in (("right", "p_right"), ("left", "p_left")):   # development beside: Benjamini-Hochberg against the law's counting null
        n_ = 0
        for code in (1, 2):
            ix = np.flatnonzero(t & (D["side"] == code))
            if len(ix): keep, qv, cut = LW.bh(D[pk][ix], FDR); n_ += int(np.sum(keep))
        _dev[dname] = n_
    out["blocks_changed_law_null_development"] = dict(_dev, note="each pixel against counting and one shared person width; not a departure count")
    out["blocks"] = int(t.sum()); out["blocks_changed"] = int(bc["right"]["called"] + bc["left"]["called"])
    out["blocks_changed_on_XY"] = int(sum(bc[d]["by_chromosome"]["chrX"] + bc[d]["by_chromosome"]["chrY"] for d in bc))
    out["blocks_changed_by"] = {d: {k: v for k, v in bc[d].items() if not k.startswith("_")} for d in bc}
    out["blocks_changed_by"]["read_on_chromosome"] = grp(t)
    _pl = []   # 2026-12-14: the called pixels as places (unit ids = the gene library's), strongest first, for the where table
    for dname, sgn in (("right", 1.0), ("left", -1.0)):
        ix = np.flatnonzero(bc[dname]["_call"]); ix = ix[np.argsort(-sgn * D["z"][ix])][:GLOBE_PLACES]
        _pl += [dict(unit=int(u), direction=dname, side=("held" if D["side"][u] == 1 else "unmethylated"), z=round(float(D["z"][u]), 2), chrom=str(chrom_of[u])) for u in ix]
    out["places"] = _pl; out["places_rule"] = f"the {GLOBE_PLACES} strongest called pixels in each direction (all called pixels are in the map file)"
    out["cell_blocks_changed"] = dict(status="NOT_RUN", reason="each cell's own changed pixels are read by the per-cell stage (stage_percell_law), not by the Globe")
    tail = float(norm.sf(SEM_K)); pr, pl_ = D["p_right"][idx], D["p_left"][idx]
    out["epimutation_load"] = dict(threshold_sigma=SEM_K, tail_probability=round(tail, 6), right=round(float(np.mean(pr < tail)), 6), left=round(float(np.mean(pl_ < tail)), 6),
                                   total=round(float(np.mean((pr < tail) | (pl_ < tail))), 6), law_null_each_direction_at_most=round(tail, 6), pixels=int(len(idx)),
                                   rule="share of pixels whose exact tail probability under the law's null (counting with the sample's overdispersion, mixed over the person-to-person width) is beyond the three-sigma tail")
    o = idx[np.argsort(rank[idx], kind="mergesort")]
    zmap = np.where(t, D["z"], np.nan); sky, kk = paint(zmap, rank, nside)
    # the measured monopole and dipole are removed from the map (and from each pixel's z) before the clustering, the spectrum and the morphology
    # read it, as CMB practice does; the tilt reading itself is made on the measured map and keeps the measured values (2026-12-11)
    try: coef = tilt_fit(sky, nside)
    except Exception: coef = None
    zc = remove_tilt(zmap, rank, nside, coef) if coef is not None else zmap; sky_c = paint(zc, rank, nside)[0] if coef is not None else sky
    out["clustering"] = clustering(zc[o], chrom_of[o], rng)
    out["overdispersion_between_pixels"] = overdispersion(C, X, ph)
    out["entropy"] = entropy(D, X, ph)
    for key, fn in (("spectrum", lambda: spectrum(sky_c, rank, chrom_of[o], zc, nside, rng)), ("tilt", lambda: tilt(sky, nside, rng)), ("morphology", lambda: morphology(sky_c, rng))):
        try: out[key] = fn()
        except Exception as e: out[key] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    if isinstance(out.get("tilt"), dict):
        out["tilt"]["removed_before"] = (dict(readings=["clustering", "spectrum", "morphology"], monopole=round(float(coef[0]), 5), dipole=[round(float(c), 5) for c in coef[1:]],
                                              how="the fitted monopole and dipole of the measured map, each pixel's share (c0 + c . n)/sqrt(k) taken from its z")
                                         if coef is not None else dict(readings=[], reason="fewer than 100 sky pixels read: nothing removed"))
    out["territories"] = territories(rec, names)
    if prior is not None:
        try: Cb, phb = prior; out["pair"] = pair(C, Cb, X, ph, LW._phi_of(phb)[0])
        except Exception as e: out["pair"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    if map_out:
        np.savez_compressed(map_out, unit=np.arange(nU), rank=rank, z=zmap.astype("float32"), zcomb=D["zcomb"].astype("float32"), chrom=chrom_of.astype(str),
                            right_called=bc["right"]["_call"], left_called=bc["left"]["_call"], sky_nested=sky.astype("float32"), sky_nested_tilt_removed=sky_c.astype("float32"))
        out["map_file"] = os.path.basename(map_out)
    return out


def retire_old(o, globe):
    """Nothing old: on a sequencing sample where this Globe ran (whatever its status: a Globe that could not be read says why, it never falls
    back to an older atlas), the readings it replaces leave the output (git history keeps them): the information sphere on the old atlas, the
    departure sky, the clustering on the old atlas, the old Globe's page fragments, the whole-genome region globe and the residual sky. The old
    Globe record itself is replaced in place by the caller."""
    if not isinstance(globe, dict) or not str(globe.get("stage", "")).startswith(STAGE[:30]): return []
    gone = [k for k in OLD_KEYS if o.pop(k, None) is not None]
    gone += [k for k in OLD_DEV_KEYS if o.pop(k, None) is not None]
    return gone
