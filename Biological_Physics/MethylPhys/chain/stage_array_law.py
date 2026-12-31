"""Arrays on the address map and on the information sphere, and the law's levels carried onto the array scale (array wiring, 2026-12-11).

Three pieces, each against an expected state that is stated in the record; no control samples, no cut-offs on the beta scale, nothing fitted.

  array_globe(beta, shares)      the array address map (instrument database R09; long form 1f.160). Every IAM-Atlas v2.1 site the array reads
                                 is placed on the HEALPix sky by the atlas's frozen genome order (Runtime Matrices/Atlas_V21/sky_order_v21.npz:
                                 site of rank k at NESTED pixel k x Npix / sites, the atlas Globe's rule). At each site the departure from the
                                 expected state e (IAM-Atlas v2.1 mixed in the sample's own cell shares, stage_metaa_atlas's mixing rule and
                                 laboratory placement) in the reference width w (each cell's person-to-person spread and the atlas's own
                                 uncertainty, stage_metaa_atlas.width, mixed in the shares), oriented as the gauge reads it:
                                     held sites (e above the coin flip):        z = (e - beta) / w
                                     unmethylated sites (e below the coin flip): z = (beta - e) / w
                                 positive = more writing than the expected state (toward the full surface), negative = less writing.
                                 Blocks of ten neighbouring sites in genome order (z_block = sum z / sqrt 10) are called by Benjamini-Hochberg at
                                 5 % over both directions as ONE family (the union of the more- and less-writing tests; A1, 2026-12-11; stage_where.bh). The map's clustering, spectrum, tilt and morphology
                                 are read with the sequencing Globe's own functions (stage_globe_v3). An address display and a count of departing
                                 blocks, not a score.
  array_distance(beta, shares)   the Fisher-Rao angle from the expected state on arrays (R10; long form 1f.161): at each site
                                 theta = arccos(sqrt(beta e) + sqrt((1 - beta)(1 - e))) (stage_law_sphere's one angle), its root mean square over
                                 the sites read, over the angle the reference width alone gives (theta_w^2 = w^2 / (4 e (1 - e)), the Fisher
                                 metric of a Bernoulli level, to first order); for the held and the unmethylated sides; and site groups (the
                                 same blocks of ten): sum theta^2 / theta_w^2 against chi-square with ten degrees of freedom, Benjamini-Hochberg 5 %.
  law_to_array(levels)           the law's levels (sequencing scale) carried onto the array scale through the array transfer (R11/R12; long
                                 form 1f.162-1f.163): the measured linear term of the atlas build (Runtime Matrices/Atlas_V21/
                                 sequencing_term_v1.json, sequencing = a + b x array) inverted, and the adopted bounded transfer
                                 (doors/data/DEV_ATLAS_V21_01/transfer_bounded_v21.json, monotone piecewise linear, array -> sequencing) inverted on
                                 its rising part; a level beyond the curve's top or on its flat end is flagged as not resolvable on arrays.
                                 law_levels_on_array(x, L, kappa, held) builds the law's held level 1 - q (q = the atlas laboratory's
                                 held error EPS_LAB(EPS_DOMAIN(x, L)), stage_law_sphere.loss_of_eps) and the stray level STRAY_DOMAIN(x, L, kappa)
                                 and carries both. BUILT, NOT YET A READING: whether the array readings use these levels is decided by a test with
                                 its bars written first; nothing in the one button calls them.

The expected state of the first two pieces is the array atlas in the sample's shares (measured on purified cells, the reference by role on
arrays) until the law's levels on arrays are adopted; the record says so.

Round 3 (2026-12-11, the ARRAY-LAW test and its switch). The ARRAY-LAW test's machinery (deming, fit_transfer, to_array, to_sequencing,
law_level_sequencing, cell_statistics, pooled_statistics, assessable) is used by the test's job and by the planted checks; it computes no
verdict. array_law_switch reads the record the agreed bar wrote (doors/data/ARRAY_LAW_01/array_law_result_v1.json, or the folder named by
IAMCELL_ARRAY_LAW): each (platform, probe design, side) whose verdict is CONSISTENT and stamped reads the law's level on the array scale
(law_on_array: the cell's layout from Atlas_IAMCell_v3, the law module, the test's transfer); every other site keeps IAM-Atlas v2.1.
expected_state is the one place this is decided; array_globe (R09), array_distance (R10), array_law_projection (R11), array_derived (R12),
array_entropy (R06) and array_clustering (R07) all read it, and each record says which expected state it used and how many sites were on the law.
"""
import os, json
import numpy as np
import stage_law_constants as LC

HERE = os.path.dirname(os.path.abspath(__file__))
SKY_ORDER = os.path.join(HERE, "Runtime Matrices", "Atlas_V21", "sky_order_v21.npz")
TERM_FILE = os.path.join(HERE, "Runtime Matrices", "Atlas_V21", "sequencing_term_v1.json")
CURVE_FILE = os.path.join(HERE, "..", "doors", "data", "DEV_ATLAS_V21_01", "transfer_bounded_v21.json")
BLOCK = 10                  # sites per block: the atlas globe's block of ten neighbouring sites (layout)
FDR = 0.05                  # Benjamini-Hochberg false discovery rate, the Globe's
NOT_YET = "BUILT, NOT YET A READING (the law's levels on arrays wait for a test with its bars written first)"
EXPECTED_STATE = "IAM-Atlas v2.1 mixed in the sample's own cell shares (array atlas, measured on purified cells; reference by role on arrays)"
_cache = {}


# ------------------------------------------------------------------ the expected state on arrays
def array_expected(beta, shares):
    """Per array site: the sample's beta, the expected state e (IAM-Atlas v2.1 mixed in the shares, stage_metaa_atlas's rule: cells with an
    atlas value cover at least MIX_COVER of the sample, placed on the sample's laboratory by stage_metaa_atlas._lab) and the reference width w
    (each cell's stage_metaa_atlas.width mixed in the shares as independent spreads, sqrt(sum f^2 w^2) / sum f). Returns a DataFrame indexed by
    site id (only the sites the sample reads and the atlas covers) and the list of cells used."""
    import pandas as pd, stage_metaa_atlas as SA
    cells = [c for c, f in (shares or {}).items() if f]
    if not cells: return None, []
    x = pd.Series(beta, dtype="float64").dropna(); idx = x.index
    MU = pd.concat([SA._col("mu", c).reindex(idx).rename(c) for c in cells], axis=1)
    WD = pd.concat([SA.width(c).reindex(idx).rename(c) for c in cells], axis=1)
    F = pd.Series({c: float(shares[c]) for c in cells}); have = MU.notna() & WD.notna()
    cover = have.mul(F, axis=1).sum(1) / SA._cover_den(F); fs = have.mul(F, axis=1).sum(1)
    e = SA._lab(MU.where(have, 0.0).mul(F, axis=1).sum(1) / fs.where(cover > 0))
    w = np.sqrt((WD.where(have, 0.0) ** 2).mul(F ** 2, axis=1).sum(1)) / fs.where(cover > 0)
    ok = e.notna() & w.notna() & (w > 0) & (cover >= SA.MIX_COVER)
    return pd.DataFrame(dict(beta=x[ok], e=e[ok], w=w[ok])), cells


def sky_rank(ids, order=None, site_ids=None):
    """Each site's rank in the array atlas's frozen genome order (sky_order_v21.npz 'order': row numbers of IAM-Atlas v2.1 sites.parquet in
    genome order) and that file's HEALPix nside. ids: the site ids to place. order / site_ids may be given (planted checks)."""
    if order is None:
        Z = np.load(SKY_ORDER); order = np.asarray(Z["order"], np.int64); nside = int(Z["nside"])
    else: nside = None
    if site_ids is None:
        import pyarrow.parquet as pq, stage_metaa_atlas as SA
        if "ids" not in SA._cache: SA._cache["ids"] = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
        site_ids = SA._cache["ids"]
    rank_of_row = np.full(len(site_ids), -1, np.int64); rank_of_row[order] = np.arange(len(order))
    pos = {s: i for i, s in enumerate(site_ids)}
    return np.array([rank_of_row[pos[s]] if s in pos else -1 for s in ids], np.int64), len(order), nside


def readable_cpgs(beta, key=None):
    """AT14 (decision 2026-12-11): the CpG numbers this array sample can report, from its own probes that carry a value, keyed to the
    sequencing CpG numbers through the array atlas's sequencing key (atlas/v2.1/sites_sequencing_key.parquet: probe -> loyfer_cpg_index).
    Exact for any platform (HM450K, EPIC, EPIC v2 read on v1 names); the atlas v3 array-visible bit (mask 32) stays the atlas's summary of
    all platforms together and is not used to name what one sample sees. Returns dict(cpgs, n_cpgs, probes_with_value, probes_keyed, key)."""
    import pandas as pd
    if key is None: key = pd.read_parquet(os.path.join(HERE, "..", "atlas", "v2.1", "sites_sequencing_key.parquet"), columns=["probe", "loyfer_cpg_index"])
    b = pd.Series(beta, dtype="float64").dropna(); k = key.dropna(subset=["loyfer_cpg_index"]).drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"]
    hit = k.reindex(b.index).dropna().astype("int64")
    return dict(cpgs=sorted(set(hit.tolist())), n_cpgs=int(hit.nunique()), probes_with_value=int(len(b)), probes_keyed=int(len(hit)),
                key="atlas/v2.1/sites_sequencing_key.parquet (probe to CpG number)")


def site_chromosomes(ids):
    """Each array site's chromosome from the atlas's sequencing key (sites_sequencing_key.parquet: the site's CpG index in the hg19 numbering)
    and the hg19 CpG counts per chromosome (stage_q2_selfref.HG19_CPGS). Sites without a key read 'unplaced'."""
    import pyarrow.parquet as pq, pandas as pd, stage_metaa_atlas as SA, stage_q2_selfref as Q2
    if "chrom" not in _cache:
        K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"]
        edges = np.cumsum([n for _, n in Q2.HG19_CPGS]); names = np.array([c for c, _ in Q2.HG19_CPGS] + ["unplaced"])
        v = K.to_numpy(dtype="float64"); j = np.where(np.isfinite(v), np.searchsorted(edges, np.nan_to_num(v, nan=0.0), side="left"), len(edges))
        _cache["chrom"] = pd.Series(names[np.clip(j, 0, len(edges))], index=K.index)
    return _cache["chrom"].reindex(list(ids)).fillna("unplaced").to_numpy(str)


def oriented_z(beta, e, w):
    """The departure in reference widths, oriented as the gauge reads it: positive = more writing than the expected state."""
    beta, e, w = (np.asarray(v, float) for v in (beta, e, w))
    held = e > LC.CEILING_EPS
    return np.where(held, e - beta, beta - e) / w, held


def _blocks(v, rank, block=BLOCK):
    """Sites in genome order (by rank, finite values only) cut into blocks of `block`: (values per block as a 2-D array, site index per block)."""
    ok = np.flatnonzero(np.isfinite(v) & (rank >= 0)); o = ok[np.argsort(rank[ok], kind="mergesort")]; nb = len(o) // block
    ix = o[:nb * block].reshape(nb, block); return v[ix], ix


# ------------------------------------------------------------------ R09: the array address map
def globe_core(beta, e, w, rank, n_sky_sites, chrom=None, nside=None, stats=True, seed=None):
    """The array address map from per-site beta, expected state e and reference width w (aligned arrays), the sites' genome ranks and the
    number of ranked atlas sites. Blocks are called by ONE Benjamini-Hochberg family over both directions (A1). Returns the record (bundle key array_globe)."""
    import stage_globe_v3 as GL, stage_where as LW
    from scipy.stats import norm
    nside = nside or 256; rng = np.random.default_rng(GL.SEED if seed is None else seed)
    z, held = oriented_z(beta, e, w); rank = np.asarray(rank, np.int64); placed = np.isfinite(z) & (rank >= 0)
    out = dict(stage="array address map (IAM-Atlas v2.1 sites on the HEALPix sky)", status="OK", expected_state=EXPECTED_STATE,
               orientation="positive = more writing than the expected state (toward the full surface); negative = less writing",
               layout=dict(order="the array atlas's frozen genome order (sky_order_v21.npz)", map="HEALPix NESTED", nside=int(nside), sites_ranked=int(n_sky_sites)),
               sites_read=int(np.isfinite(z).sum()), sites_placed=int(placed.sum()), held_sites=int((held & placed).sum()), unmethylated_sites=int((~held & placed).sum()),
               what_it_is="an address display and a count of departing blocks, not a score")
    if placed.sum() < BLOCK: out.update(status="NOT_RUN", reason=f"fewer than {BLOCK} sites placed"); return out
    zr = np.where(placed, z, np.nan); zb, ix = _blocks(zr, rank); zb = zb.sum(1) / np.sqrt(BLOCK)
    nb = len(zb); keep, qv, cut = LW.bh(np.r_[norm.sf(zb), norm.cdf(zb)], FDR)   # A1 (2026-12-11): ONE family, the union of both directions' tests
    calls = dict(right=keep[:nb], left=keep[nb:])
    out["blocks_changed_by"] = {d: dict(called=int(v.sum())) for d, v in calls.items()}; out["p_cut"] = float(cut)
    out.update(blocks=int(len(zb)), block_sites=BLOCK, blocks_changed=int(calls["right"].sum() + calls["left"].sum()),
               site_z=dict(mean=round(float(np.nanmean(zr)), 5), sd=round(float(np.nanstd(zr)), 5), law_value_mean=0.0, reference_sd=1.0),
               rule=f"blocks of {BLOCK} neighbouring sites, z_block = sum z / sqrt({BLOCK}); Benjamini-Hochberg {FDR:.0%} over both directions as one family (the union of the more- and less-writing tests)")
    out["_call_right"], out["_call_left"], out["_block_sites"] = calls["right"], calls["left"], ix
    sky, k = _paint(z, rank, placed, n_sky_sites, nside)
    out["sky_pixels_read"] = int(np.isfinite(sky).sum()); out["_sky"] = sky; out["_counts"] = k
    if not stats: return out
    o = np.flatnonzero(placed); o = o[np.argsort(rank[o], kind="mergesort")]
    ch = np.asarray(chrom if chrom is not None else np.full(len(z), "genome"), str)
    out["clustering"] = GL.clustering(z[o], ch[o], rng)
    zsrc = np.full(int(n_sky_sites), np.nan); zsrc[rank[o]] = z[o]; full_rank = np.arange(int(n_sky_sites))
    chs = np.full(int(n_sky_sites), "genome", dtype=object); chs[rank[o]] = ch[o]
    for key, fn in (("spectrum", lambda: GL.spectrum(sky, full_rank, chs[np.isfinite(zsrc)], zsrc, nside, rng)), ("tilt", lambda: GL.tilt(sky, nside, rng)),
                    ("morphology", lambda: GL.morphology(sky, rng))):
        try: out[key] = fn()
        except Exception as ex: out[key] = dict(status="ERROR", reason=f"{type(ex).__name__}: {ex}"[:200])
    return out


def _paint(z, rank, placed, n_sky_sites, nside):
    """The atlas globe's placement: the site of rank k at NESTED pixel k x Npix / n_sky_sites; each sky pixel sum z / sqrt(count)."""
    npix = 12 * nside * nside; r = np.asarray(rank, np.int64)[placed]; pix = (r * npix) // max(int(n_sky_sites), 1)
    s = np.bincount(pix, np.asarray(z, float)[placed], npix); k = np.bincount(pix, minlength=npix)
    return np.where(k > 0, s / np.sqrt(np.maximum(k, 1)), np.nan), k


def array_globe(beta, shares, map_out=None, platform=None, layout=None, result_path=None):
    """R09 on an array sample: the expected state (expected_state: IAM-Atlas v2.1 in the shares, the law's levels where the ARRAY-LAW verdict
    is CONSISTENT), the sites ranked by the atlas's frozen order, chromosomes from the atlas's sequencing key; globe_core. Returns the record
    for bundle key array_globe."""
    D, cells, ref = expected_state(beta, shares, platform, layout, result_path)
    if D is None or not len(D): return dict(stage="array address map", status="NOT_RUN", reason="no cell shares, or no array site covered by the atlas in those shares")
    rank, nrank, nside = sky_rank(list(D.index))
    try: chrom = site_chromosomes(list(D.index))
    except Exception: chrom = None
    out = globe_core(D["beta"].to_numpy(), D["e"].to_numpy(), D["w"].to_numpy(), rank, nrank, chrom=chrom, nside=nside); out["expected_state"] = ref
    out["cells_used"] = cells; out["chromosomes"] = "atlas sequencing key" if chrom is not None else "not available: the clustering's block shuffle runs over the whole genome"
    if map_out and out.get("status") == "OK":
        np.savez_compressed(map_out, site=np.asarray(D.index, str), rank=rank, z=oriented_z(D["beta"], D["e"], D["w"])[0].astype("float32"), sky_nested=out["_sky"].astype("float32"))
        out["map_file"] = os.path.basename(map_out)
    return {k: v for k, v in out.items() if not k.startswith("_")}


# ------------------------------------------------------------------ R10: Fisher-Rao angle from the expected state on arrays
def exact_reference_angle2(e, w, k=64):
    """The reference angle squared at each site, EXACT: the mean of theta(beta, e)^2 over the reference spread of the level, beta ~ Beta with mean e
    and standard deviation w (64 quantile points). The first-order form w^2 / (4 e (1 - e)) holds only for small angles; near 0 and 1 it overstates the
    angle, so a sample on the law read below 1 (0.97 on the planted check). With the exact form a sample on the law reads 1."""
    import stage_law_sphere as LS
    from scipy.stats import beta as _B
    e = np.asarray(e, float); w = np.asarray(w, float); out = np.full(e.shape, np.nan); ok = np.isfinite(e) & np.isfinite(w) & (w > 0) & (e > 0) & (e < 1)
    m = e[ok]; v = np.minimum(w[ok] ** 2, 0.9 * m * (1 - m)); kk = m * (1 - m) / v - 1; u = (np.arange(k) + 0.5) / k
    Q = _B.ppf(u[:, None], (m * kk)[None, :], ((1 - m) * kk)[None, :])
    out[ok] = np.mean(np.asarray(LS._theta(Q, m[None, :]), float) ** 2, axis=0); return out

def distance_core(beta, e, w, rank=None):
    """The Fisher-Rao angle from the expected state at each site and its reference angle; whole, by side, and blocks of ten in genome order."""
    import stage_law_sphere as LS, stage_where as LW
    from scipy.stats import chi2
    beta, e, w = (np.asarray(v, float) for v in (beta, e, w)); ok = np.isfinite(beta) & np.isfinite(e) & np.isfinite(w) & (w > 0) & (e > 0) & (e < 1)
    th = np.asarray(LS._theta(beta, e), float); fl = exact_reference_angle2(e, w); held = e > LC.CEILING_EPS   # exact, not first order (fix 2026-12-11)
    out = dict(stage="Fisher-Rao angle from the expected state (arrays)", status="OK", expected_state=EXPECTED_STATE,
               angle="theta = arccos(sqrt(beta e) + sqrt((1 - beta)(1 - e))) (Bhattacharyya 1943; Rao 1945)",
               reference_angle="theta_w^2 = the mean of theta^2 over the reference spread (Beta with mean e, sd w; exact, 64 quantile points)",
               sites_read=int(ok.sum()))
    if ok.sum() < BLOCK: out.update(status="NOT_RUN", reason=f"fewer than {BLOCK} sites read"); return out
    def side(m):
        m = m & ok
        if m.sum() < 2: return dict(sites=int(m.sum()))
        r = th[m] ** 2 / fl[m]; R = float(np.sqrt(np.mean(th[m] ** 2) / np.mean(fl[m])))
        se = float(0.5 * R * np.std(th[m] ** 2, ddof=1) / np.sqrt(m.sum()) / np.mean(th[m] ** 2)) if np.mean(th[m] ** 2) > 0 else None
        return dict(sites=int(m.sum()), rms_angle_rad=round(float(np.sqrt(np.mean(th[m] ** 2))), 6), rms_reference_angle_rad=round(float(np.sqrt(np.mean(fl[m]))), 6),
                    ratio=round(R, 5), ratio_se=round(se, 5) if se is not None else None, mean_site_ratio=round(float(np.mean(r)), 5), law_value=1.0)
    out.update(whole=side(np.ones_like(ok)), held_side=side(held), unmethylated_side=side(~held))
    if rank is not None:
        rank = np.asarray(rank, np.int64); s = np.where(ok, th ** 2 / np.where(fl > 0, fl, np.nan), np.nan)
        sb, ix = _blocks(s, rank); S = sb.sum(1); p = chi2.sf(S, BLOCK); keep, qv, cut = LW.bh(p, FDR)
        out["site_groups"] = dict(blocks=int(len(S)), block_sites=BLOCK, called=int(keep.sum()), p_cut=float(cut),
                                  rule=f"sum over {BLOCK} neighbouring sites of theta^2 / theta_w^2 against chi-square({BLOCK}); Benjamini-Hochberg {FDR:.0%}")
        out["_call"], out["_block_sites"] = keep, ix
    return out


def array_distance(beta, shares, platform=None, layout=None, result_path=None):
    """R10 on an array sample (bundle key array_distance), against expected_state."""
    D, cells, ref = expected_state(beta, shares, platform, layout, result_path)
    if D is None or not len(D): return dict(stage="Fisher-Rao angle from the expected state (arrays)", status="NOT_RUN", reason="no cell shares, or no array site covered by the atlas in those shares")
    rank, _, _ = sky_rank(list(D.index))
    out = distance_core(D["beta"].to_numpy(), D["e"].to_numpy(), D["w"].to_numpy(), rank); out["cells_used"] = cells; out["expected_state"] = ref
    return {k: v for k, v in out.items() if not k.startswith("_")}


# ------------------------------------------------------------------ R11/R12: the law's levels on the array scale (built, not yet a reading)
def transfer_term(path=None):
    """The measured linear term of the atlas build: sequencing level = a + b x array level (sequencing_term_v1.json)."""
    T = json.load(open(path or TERM_FILE)); return float(T["a"]), float(T["b"]), T


def transfer_curve(path=None):
    """The adopted bounded transfer (array level -> sequencing level, monotone piecewise linear): its knots and record."""
    B = json.load(open(path or CURVE_FILE)); return np.asarray(B["knots_x"], float), np.asarray(B["knots_y"], float), B


def law_to_array(levels, term=None, curve=None):
    """The law's levels (sequencing scale, 0 to 1) on the array scale, both ways the atlas measured the transfer:
    linear:  array = (level - a) / b             (sequencing_term_v1)
    curve:   array = the bounded transfer inverted on its rising part; a level above the curve's top, below its bottom, or on a flat stretch is
             flagged (not resolvable on arrays) and set to the end of the range it falls on.
    term = (a, b) and curve = (knots_x, knots_y) may be given (planted checks). Returns dict(linear, curve, flags, status)."""
    v = np.atleast_1d(np.asarray(levels, float))
    a, b = term if term is not None else transfer_term()[:2]
    kx, ky = curve if curve is not None else transfer_curve()[:2]
    lin = (v - a) / b
    vc = np.clip(v, ky.min(), ky.max()); j = np.clip(np.searchsorted(ky, vc, side="right") - 1, 0, len(ky) - 2)
    dy = ky[j + 1] - ky[j]; rising = dy > 0                                  # the segment each level falls on, rising or flat
    cv = np.where(rising, kx[j] + (vc - ky[j]) * (kx[j + 1] - kx[j]) / np.where(rising, dy, 1.0), kx[j])
    cv = np.where(vc >= ky.max(), kx[np.flatnonzero(ky == ky.max())[0]], cv)  # the top: the first array level that reaches it
    flat_top = bool(np.any(np.diff(ky) <= 0))
    above, below = v > ky.max(), v < ky.min()
    on_flat = np.zeros(len(v), bool)
    for i in np.flatnonzero(np.diff(ky) <= 0): on_flat |= (v == ky[i])
    flags = np.where(above, "above the transfer's top (not resolvable on arrays)", np.where(below, "below the transfer's bottom (not resolvable on arrays)",
                     np.where(on_flat, "on the transfer's flat stretch (not resolvable on arrays)", "")))
    return dict(status=NOT_YET, linear=lin, curve=cv, flags=flags, curve_range=[float(ky.min()), float(ky.max())], flat_stretch=bool(flat_top),
                sources=dict(linear="Runtime Matrices/Atlas_V21/sequencing_term_v1.json (MEASURED, the atlas build)",
                             curve="doors/data/DEV_ATLAS_V21_01/transfer_bounded_v21.json (adopted, F108)"))


def law_levels_on_array(x, L, kappa, held, term=None, curve=None):
    """The law's level at each site from its domain looseness x, the cell's loose share L and response kappa: held sites 1 - q with
    q = EPS_LAB(EPS_DOMAIN(x, L)) (the atlas laboratory's held error, stage_law_sphere.loss_of_eps: the level the sequencing atlas
    reads), unmethylated sites STRAY_DOMAIN(x, L, kappa); then law_to_array. Returns dict(sequencing, linear, curve, flags, status)."""
    import stage_law_sphere as LS
    x = np.asarray(x, float); held = np.asarray(held, bool)
    eps = np.asarray(LC.EPS_LAB(np.asarray(LC.EPS_DOMAIN(x, L), float)), float)
    lv = np.where(held, 1 - np.asarray(LS.loss_of_eps(eps), float), np.asarray(LC.STRAY_DOMAIN(x, L, kappa), float))
    out = law_to_array(lv, term=term, curve=curve); out["sequencing"] = lv
    out["rule"] = "held: 1 - q, q = EPS_LAB(EPS_DOMAIN(x, L)); unmethylated: STRAY_DOMAIN(x, L, kappa); then the array transfer, both ways"
    return out


# ================================================================== ARRAY-LAW (array wiring round 3, 2026-12-11): the test, its switch, and the
# array readings that follow it. The test (register, ARRAY-LAW plan): carried through each platform's response (the array transfer, fitted on
# even chromosomes), do the law's levels match what IAM-Atlas v2.1 reads on purified cells at the sites each cell holds (class 1) and keeps
# unmethylated (class 2) in Atlas_IAMCell_v3, on odd chromosomes? Every law value comes from the law module; the cell's layout (x, L, kappa,
# class) from Atlas_IAMCell_v3; the transfer is the atlas build's own estimator (Deming, errors in both; refits over cells) and its adopted
# bounded curve (transfer_bounded_v21.build), refitted on even chromosomes only. No verdict is computed here: the statistics and their
# resampling draws go to the agreed bar (k = 2), and the switch reads only a verdict that carries the agreed bar's stamp.
LAW_DIR = os.environ.get("IAMCELL_ARRAY_LAW") or os.path.join(HERE, "..", "doors", "data", "ARRAY_LAW_01")
LAW_RESULT = os.path.join(LAW_DIR, "array_law_result_v1.json")     # the verdict step's record (agreed bar); absent = the test not yet read
ARRAY_LAYOUT = os.path.join(LAW_DIR, "array_layout_v3.parquet")    # per array site: each matched cell's x250 and class (Atlas_IAMCell_v3), probe design per platform
SEED = 20261211             # the fixed seed of every resampling in this block
N_BOOT = 2000               # resamples (the agreed bar's count)
MIN_CALLS = 10              # sequencing calls per site and cell for a transfer pair (the atlas build's depth rule, 12_source_terms.py)
GENOME_BLOCK_BP = 1_000_000 # the genome block resampled for one cell's statistic (neighbouring sites share their errors)
PLATFORMS = ("450K", "EPIC")
DESIGNS = ("I", "II")
SIDES = {1: "held", 2: "unmethylated"}
NOT_READ = ("the ARRAY-LAW test has not been read by the agreed bar; the array readings keep IAM-Atlas v2.1 (measured on purified cells, "
            "the reference by role on arrays) as their expected state")


def platform_of(array_type):
    """The array platform word from the intake's array type: '450K', 'EPIC' or None."""
    s = str(array_type or "").upper()
    return "450K" if "450" in s else ("EPIC" if ("EPIC" in s or "850" in s or "935" in s) else None)


def x_of(x250):
    """Domain looseness from the atlas v3 x250 layer, the chain's rule (decision D7): x250 / 250, a missing value read as 1, clipped to [1e-3, 1]."""
    return np.clip(np.nan_to_num(np.asarray(x250, float) / 250.0, nan=1.0), 1e-3, 1.0)


def deming(x, y):
    """The atlas build's transfer estimator (atlas/v2/scripts/12_source_terms.py): Deming regression, errors in both, variance ratio 1."""
    x, y = np.asarray(x, float), np.asarray(y, float); sx, sy = np.var(x), np.var(y); sxy = np.cov(x, y)[0, 1]
    b = (sy - sx + np.sqrt((sy - sx) ** 2 + 4 * sxy ** 2)) / (2 * sxy); return float(np.mean(y) - b * np.mean(x)), float(b)


def _bounded():
    """The adopted bounded transfer's builder (doors/data/DEV_ATLAS_V21_01/transfer_bounded_v21.py: L20 bins, knots, pool-adjacent-violators)."""
    if "tb" not in _cache:
        import importlib.util
        p = os.path.join(HERE, "..", "doors", "data", "DEV_ATLAS_V21_01", "transfer_bounded_v21.py")
        sp = importlib.util.spec_from_file_location("transfer_bounded_v21", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); _cache["tb"] = m
    return _cache["tb"]


def fit_transfer(pairs, boot=N_BOOT, seed=SEED, curve=True):
    """The array transfer (sequencing level y against array level x) from {unit: DataFrame(x, y)}: the line by Deming and the adopted bounded
    curve, each refitted `boot` times on units drawn with replacement (units = cells, the atlas build's rule).
    Returns dict(a, b, line_draws (boot x 2), kx, ky, curve_draws [(kx, ky)], units, pairs, rule)."""
    import pandas as pd
    units = sorted(pairs); X = pd.concat([pairs[u] for u in units]); a, b = deming(X.x.values, X.y.values)
    out = dict(a=a, b=b, units=units, pairs=int(len(X)), rule=f"sequencing = a + b x array (Deming, errors in both) and the bounded curve "
               f"(transfer_bounded_v21.build); {boot} refits on units drawn with replacement, seed {seed}")
    if curve: kx, ky = _bounded().build(X); out.update(kx=np.asarray(kx, float), ky=np.asarray(ky, float))
    rng = np.random.default_rng(seed); LD, CD = [], []
    for _ in range(boot):
        Z = pd.concat([pairs[u] for u in rng.choice(units, len(units), replace=True)]); LD.append(deming(Z.x.values, Z.y.values))
        if curve: CD.append(tuple(np.asarray(v, float) for v in _bounded().build(Z)))
    out["line_draws"] = np.asarray(LD, float); out["curve_draws"] = CD
    return out


def to_array(level, transfer, form):
    """A sequencing-scale level on the array scale: form 'line' ((level - a) / b) or 'curve' (the bounded curve inverted on its rising part,
    law_to_array's rule). transfer: dict with a, b or kx, ky."""
    if form == "line": return (np.asarray(level, float) - transfer["a"]) / transfer["b"]
    return law_to_array(np.asarray(level, float), term=(0.0, 1.0), curve=(np.asarray(transfer["kx"], float), np.asarray(transfer["ky"], float)))["curve"]


def form_of(transfer, want="curve"):
    """The transfer form a record can carry: the bounded curve when its knots are present, else the line."""
    k = (transfer or {}).get("kx"); return want if want == "line" or (k is not None and len(k) > 1) else "line"


def to_sequencing(beta, transfer, form):
    """An array level on the sequencing scale (the transfer forward)."""
    x = np.asarray(beta, float)
    return transfer["a"] + transfer["b"] * x if form == "line" else np.interp(x, np.asarray(transfer["kx"], float), np.asarray(transfer["ky"], float))


def law_level_sequencing(x, L, kappa, cls, route="built"):
    """The law's level per site on the sequencing scale (the atlas laboratory), from the law module and the cell's layout only.
    route 'built' (per site):  held 1 - q, q = EPS_LAB(EPS_DOMAIN(x, L)) (stage_law_sphere.loss_of_eps); unmethylated STRAY_DOMAIN(x, L, kappa).
    route 'record' (per cell): held 1 - EPS_LAB(EPS_LAW); unmethylated 1 / (1 + D), ln D = LND_LAW(NB_BARE(kappa, L), L, L_ref) at the cell's
                               own layout (L = L_ref, so LND_SHIFT = 0 for a purified cell).
    Sites of any other class read NaN."""
    import stage_law_sphere as LS
    x = np.asarray(x, float); cls = np.asarray(cls); held, bare = cls == 1, cls == 2
    if route == "built":
        h = 1 - np.asarray(LS.loss_of_eps(np.asarray(LC.EPS_LAB(np.asarray(LC.EPS_DOMAIN(x, L), float)), float)), float)
        u = np.asarray(LC.STRAY_DOMAIN(x, L, kappa), float)
    else:
        e_held = float(LC.EPS_LAB(LC.EPS_LAW))   # the law's held error as the atlas laboratory reads it
        h = np.full(len(x), 1 - e_held)
        u = np.full(len(x), 1 / (1 + np.exp(float(LC.LND_LAW(LC.NB_BARE(kappa, L), L, L)))))
    return np.where(held, h, np.where(bare, u, np.nan))


def _block_draws(v, blocks, stat, boot, rng):
    """`stat` over `boot` resamples of whole genome blocks (blocks: one label per value)."""
    lab, inv = np.unique(np.asarray(blocks), return_inverse=True); order = np.argsort(inv, kind="mergesort"); cnt = np.bincount(inv)
    start = np.r_[0, np.cumsum(cnt)[:-1]]; vs = np.asarray(v, float)[order]; out = np.empty(boot)
    for k in range(boot):
        pick = rng.integers(0, len(lab), len(lab)); out[k] = stat(vs[np.concatenate([np.arange(start[j], start[j] + cnt[j]) for j in pick])])
    return out


def cell_statistics(mu, post_sd, level_seq, cls, blocks, transfer, form, boot=N_BOOT, seed=SEED):
    """One cell type's ARRAY-LAW statistics on the compared sites: per side (held, unmethylated) the median of (array level - transferred law
    level), its resampling over genome blocks (the data) and over the transfer's refits (the transfer's stated uncertainty), and the share of
    sites within +/- 2 x the atlas's posterior spread of the transferred law level."""
    rng = np.random.default_rng(seed); out = {}
    mu, post_sd, level_seq, cls, blocks = (np.asarray(v) for v in (mu, post_sd, level_seq, cls, blocks)); mu, post_sd, level_seq = (v.astype(float) for v in (mu, post_sd, level_seq))
    lev = to_array(level_seq, transfer, form)
    flag = law_to_array(level_seq, term=(0.0, 1.0), curve=(np.asarray(transfer["kx"], float), np.asarray(transfer["ky"], float)))["flags"] != "" if form == "curve" \
        else np.zeros(len(lev), bool)                                   # law_to_array's rule: a level off the curve's rising part is not resolvable on arrays
    for code, side in SIDES.items():
        m0 = (cls == code) & np.isfinite(mu) & np.isfinite(lev); m = m0 & ~flag
        if m.sum() < 2: out[side] = dict(sites=int(m.sum()), not_resolvable=int((m0 & flag).sum()), status="NOT_RUN", reason="fewer than 2 compared sites"); continue
        d = mu[m] - lev[m]; est = float(np.median(d)); dd = _block_draws(d, blocks[m], np.median, boot, rng)
        if form == "line": td = np.array([np.median(mu[m] - (level_seq[m] - a) / b) for a, b in transfer["line_draws"]])
        else: td = np.array([np.median(mu[m] - to_array(level_seq[m], dict(kx=kx, ky=ky), "curve")) for kx, ky in transfer["curve_draws"]])
        within = np.abs(d) <= 2 * post_sd[m]
        out[side] = dict(status="OK", sites=int(m.sum()), not_resolvable=int((m0 & flag).sum()), median_diff=round(est, 6), data_ci95=[round(float(q), 6) for q in np.percentile(dd, [2.5, 97.5])],
                         transfer_u95=round(float(np.percentile(np.abs(td - est), 95)), 6), law_level_array_median=round(float(np.median(lev[m])), 6),
                         array_median=round(float(np.median(mu[m])), 6), share_within_2_posterior_sd=round(float(within.mean()), 4),
                         _data_draws=dd, _transfer_draws=td)
    return out


def pooled_statistics(per_cell, side, boot=N_BOOT, seed=SEED):
    """The platform's pooled reading for one side: the median over cell types of each cell's median, resampled BY CELL TYPE (the agreed bar's
    unit), and its transfer uncertainty (the same median over cells at each transfer refit)."""
    cells = [c for c, r in per_cell.items() if (r.get(side) or {}).get("median_diff") is not None]
    if len(cells) < 2: return dict(cells=len(cells), status="NOT_RUN", reason="fewer than 2 cell types read")
    v = np.array([per_cell[c][side]["median_diff"] for c in cells]); rng = np.random.default_rng(seed); est = float(np.median(v))
    draws = np.array([np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(boot)])
    td = np.median(np.vstack([per_cell[c][side]["_transfer_draws"] for c in cells]), axis=0)
    return dict(status="OK", cells=len(cells), median_of_cell_medians=round(est, 6), by_cell_type_ci95=[round(float(q), 6) for q in np.percentile(draws, [2.5, 97.5])],
                transfer_u95=round(float(np.percentile(np.abs(td - est), 95)), 6), _cell_draws=draws, _transfer_draws=td)


# ------------------------------------------------------------------ the switch: which expected state each array reading uses
def array_law_switch(platform, path=None):
    """The ARRAY-LAW verdicts this platform carries, as {(design, side): dict(on, verdict, stamp)}, from the record the agreed bar wrote.
    A (design, side) reads the law only when its verdict is CONSISTENT and carries the agreed bar's stamp (AB-...); otherwise IAM-Atlas v2.1."""
    p = path or LAW_RESULT; plat = platform if platform in PLATFORMS else platform_of(platform)
    cells = {(d, s): dict(on=False, verdict=None, stamp=None) for d in DESIGNS for s in SIDES.values()}
    if not os.path.exists(p): return dict(platform=plat, read=False, why=NOT_READ, cells=cells, record=None)
    R = json.load(open(p)); V = (R.get("verdicts") or {}).get(plat) or {}
    for d in DESIGNS:
        for s in SIDES.values():
            v = (V.get(d) or {}).get(s) or {}; ok = v.get("verdict") == "CONSISTENT" and str(v.get("stamp") or "").startswith("AB-")
            cells[(d, s)] = dict(on=bool(ok), verdict=v.get("verdict"), stamp=v.get("stamp"))
    on = [f"{d} {s}" for (d, s), v in cells.items() if v["on"]]
    why = (f"the law's levels are read at {', '.join(on)} sites on {plat} (ARRAY-LAW verdict CONSISTENT); IAM-Atlas v2.1 elsewhere" if on else
           f"no ARRAY-LAW verdict on {plat} is CONSISTENT; the array readings keep IAM-Atlas v2.1 (measured on purified cells) as their expected state")
    return dict(platform=plat, read=True, why=why, cells=cells, record=R)


def _layout(path=None):
    import pandas as pd
    p = path or ARRAY_LAYOUT
    if p not in _cache: _cache[p] = pd.read_parquet(p) if os.path.exists(p) else None
    return _cache[p]


def law_on_array(idx, cell, platform, layout, record, form="curve"):
    """One cell's law level at the given array sites: (level on the array scale, level on the sequencing scale, class, design), from the cell's
    layout (x250, class: Atlas_IAMCell_v3; L, kappa: its dictionary, copied in the record) through the ARRAY-LAW transfer of each probe design."""
    import pandas as pd
    lay = record["layout"][cell]; x = x_of(layout[f"x250::{cell}"].reindex(idx).to_numpy(float)); cl = layout[f"cls::{cell}"].reindex(idx).fillna(0).to_numpy(np.int64)
    seq = law_level_sequencing(x, float(lay["L"]), float(lay["kappa"]), cl, "built")
    des = layout[f"design::{platform}"].reindex(idx).astype(object).to_numpy(); arr = np.full(len(idx), np.nan)
    for d in DESIGNS:
        T = ((record.get("transfer") or {}).get(platform) or {}).get(d); m = (des == d) & np.isfinite(seq)
        if T and m.any(): arr[m] = to_array(seq[m], T, form_of(T, form))
    return arr, seq, cl, des


def expected_state(beta, shares, platform=None, layout=None, result_path=None):
    """The expected state of every array reading (R06, R07, R09, R10, R11, R12): IAM-Atlas v2.1 in the sample's cell shares (array_expected),
    each cell's value replaced by the law's level on the array scale wherever the ARRAY-LAW verdict for the site's probe design and that cell's
    class there is CONSISTENT and stamped (array_law_switch). Returns (DataFrame(beta, e, w, on_law), cells, record)."""
    import pandas as pd, stage_metaa_atlas as SA
    D, cells = array_expected(beta, shares)
    sw = array_law_switch(platform, path=result_path); rec = dict(platform=sw["platform"], law_read=sw["read"], why=sw["why"])
    if D is None or not len(D): return D, cells, dict(rec, what=EXPECTED_STATE, sites_on_law=0)
    L = _layout() if layout is None else layout; R = sw.get("record") or {}
    if L is None or not any(v["on"] for v in sw["cells"].values()) or sw["platform"] is None:
        D = D.assign(on_law=0.0); return D, cells, dict(rec, what=EXPECTED_STATE, sites_on_law=0)
    idx = D.index; F = pd.Series({c: float(shares[c]) for c in cells})
    MU = pd.concat([SA._col("mu", c).reindex(idx).rename(c) for c in cells], axis=1); have = MU.notna(); VAL = MU.copy(); ON = pd.DataFrame(False, index=idx, columns=cells)
    for c in cells:
        if c not in (R.get("layout") or {}) or f"x250::{c}" not in L: continue
        arr, _, cl, des = law_on_array(idx, c, sw["platform"], L, R)
        on = np.zeros(len(idx), bool)
        for (d, s), v in sw["cells"].items():
            if v["on"]: on |= (des == d) & (cl == {"held": 1, "unmethylated": 2}[s])
        on &= np.isfinite(arr) & have[c].to_numpy(); VAL.loc[on, c] = arr[on]; ON[c] = on
    fs = have.mul(F, axis=1).sum(1)
    D = D.assign(e=SA._lab(VAL.where(have, 0.0).mul(F, axis=1).sum(1) / fs).reindex(idx), on_law=(ON.mul(F, axis=1).sum(1) / fs).reindex(idx))
    D = D[D.e.notna()]
    return D, cells, dict(rec, what="the law's levels on the array scale where the ARRAY-LAW verdict is CONSISTENT, IAM-Atlas v2.1 elsewhere, mixed in the sample's cell shares",
                          sites_on_law=int((D.on_law > 0).sum()), sites_wholly_on_law=int((D.on_law >= 1).sum()), mean_share_on_law=round(float(D.on_law.mean()), 4))


# ------------------------------------------------------------------ R11: the angle to the law on arrays (a reading only where the law is switched on)
def array_law_projection(beta, shares, platform=None, layout=None, result_path=None):
    """R11: the Fisher-Rao angle to the law's predicted state on arrays (distance_core), at the sites whose expected state is wholly the law's."""
    D, cells, rec = expected_state(beta, shares, platform, layout, result_path)
    head = dict(stage="angle to the law's predicted state (arrays)", expected_state=rec)
    if D is None or not len(D) or not rec.get("sites_wholly_on_law"):
        return dict(head, status="NOT_RUN", reason=rec.get("why") or "no site wholly on the law")
    D = D[D.on_law >= 1.0]; rank, _, _ = sky_rank(list(D.index))
    out = distance_core(D["beta"].to_numpy(), D["e"].to_numpy(), D["w"].to_numpy(), rank); out.update(head); out["cells_used"] = cells
    return {k: v for k, v in out.items() if not k.startswith("_")}


# ------------------------------------------------------------------ R12: derived physics in the array readings (pooled sites, on the law)
def derived_core(beta, level_seq, cls, transfer, form="curve"):
    """R12 from aligned arrays in genome order: the sample's array levels carried to the sequencing scale (to_sequencing) at held (class 1) and
    unmethylated (class 2) sites, pooled; the held error read against the law's (ratio; the held energy E_OF_EPS of each), the stray level
    against the law's (ratio; ln D read as ln((1 - s)/s)). Uncertainty over blocks of ten sites (linearised ratio of means)."""
    y = to_sequencing(beta, transfer, form); lv = np.asarray(level_seq, float); cls = np.asarray(cls); out = {}
    def ratio(num, den):
        n = len(num) // BLOCK; a, b = num[:n * BLOCK].reshape(n, BLOCK).mean(1), den[:n * BLOCK].reshape(n, BLOCK).mean(1); R = a.mean() / b.mean()
        return float(R), float(np.sqrt(np.var(a - R * b, ddof=1) / n) / b.mean())
    m = (cls == 1) & np.isfinite(y) & np.isfinite(lv)
    if m.sum() >= 2 * BLOCK:
        eo, el = np.clip(1 - y[m], 1e-12, 1), 1 - lv[m]; R, se = ratio(eo, el)
        out["held"] = dict(sites=int(m.sum()), held_error_read=round(float(eo.mean()), 6), held_error_law=round(float(el.mean()), 6), ratio=round(R, 5), ratio_se=round(se, 5),
                           held_energy_read_kT=round(float(LC.E_OF_EPS(float(eo.mean()))), 4), held_energy_law_kT=round(float(LC.E_OF_EPS(float(el.mean()))), 4), law_value=1.0)
    m = (cls == 2) & np.isfinite(y) & np.isfinite(lv)
    if m.sum() >= 2 * BLOCK:
        so, sl = np.clip(y[m], 1e-12, 1), lv[m]; R, se = ratio(so, sl); s_, l_ = float(so.mean()), float(sl.mean())
        out["unmethylated"] = dict(sites=int(m.sum()), stray_read=round(s_, 6), stray_law=round(l_, 6), ratio=round(R, 5), ratio_se=round(se, 5),
                                   lnD_read=round(float(np.log((1 - s_) / s_)), 4), lnD_law=round(float(np.log((1 - l_) / l_)), 4), law_value=1.0)
    return out


def array_derived(beta, shares, platform=None, layout=None, result_path=None):
    """R12 on an array sample: derived_core at the sites wholly on the law where every present cell has one class (a summary line for a
    mixture; per cell for a purified sample), through the ARRAY-LAW transfer of each probe design."""
    import pandas as pd
    D, cells, rec = expected_state(beta, shares, platform, layout, result_path)
    head = dict(stage="derived physics in the array readings (law levels through the array transfer, pooled sites)", expected_state=rec)
    if D is None or not len(D) or not rec.get("sites_wholly_on_law"): return dict(head, status="NOT_RUN", reason=rec.get("why") or "no site wholly on the law")
    sw = array_law_switch(platform, path=result_path); R = sw["record"]; L = _layout() if layout is None else layout; plat = sw["platform"]
    D = D[D.on_law >= 1.0]; idx = D.index; F = pd.Series({c: float(shares[c]) for c in cells}); SEQ, CL, DES = {}, {}, None
    for c in cells:
        if c in (R.get("layout") or {}) and f"x250::{c}" in L: _, SEQ[c], CL[c], DES = law_on_array(idx, c, plat, L, R)
    if not SEQ: return dict(head, status="NOT_RUN", reason="no present cell has a layout on arrays")
    S = pd.DataFrame(SEQ, index=idx); C = pd.DataFrame(CL, index=idx); one = C.nunique(axis=1) == 1
    lv = (S.mul(F[S.columns], axis=1).sum(1) / F[S.columns].sum()); rank, _, _ = sky_rank(list(idx)); out = dict(head, status="OK", by_design={})
    for d in DESIGNS:
        T = ((R.get("transfer") or {}).get(plat) or {}).get(d); m = one.to_numpy() & (DES == d) & (rank >= 0)
        if not T or m.sum() < 2 * BLOCK: continue
        o = np.flatnonzero(m); o = o[np.argsort(rank[o], kind="mergesort")]
        out["by_design"][d] = derived_core(D["beta"].to_numpy()[o], lv.to_numpy()[o], C.iloc[:, 0].to_numpy()[o], T, form_of(T))
    out["rule"] = "sites where every present cell has one class; array levels to the sequencing scale through the ARRAY-LAW transfer of each probe design"
    out["cells_used"] = cells; return out


# ------------------------------------------------------------------ R06 and R07 on arrays, against the expected state the switch names
def _H(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def entropy_core(beta, e, rank):
    """R06 (as E01): the entropy ratio mean H(beta) / mean H(e) over the sites read, in genome order; its uncertainty over blocks of ten sites
    (linearised ratio of means). Law value 1 at the expected state; right of 1 = more writing (toward the full surface, every site a coin flip)."""
    beta, e, rank = np.asarray(beta, float), np.asarray(e, float), np.asarray(rank, np.int64); ok = np.isfinite(beta) & np.isfinite(e) & (rank >= 0)
    o = np.flatnonzero(ok); o = o[np.argsort(rank[o], kind="mergesort")]; n = len(o) // BLOCK
    if n < 2: return dict(status="NOT_RUN", reason=f"fewer than {2 * BLOCK} sites read")
    hb, he = _H(beta[o][:n * BLOCK]).reshape(n, BLOCK).mean(1), _H(e[o][:n * BLOCK]).reshape(n, BLOCK).mean(1); R = hb.mean() / he.mean()
    return dict(status="OK", sites=int(n * BLOCK), ratio=round(float(R), 5), ratio_se=round(float(np.sqrt(np.var(hb - R * he, ddof=1) / n) / he.mean()), 5),
                mean_H_sample_bits=round(float(hb.mean()), 5), mean_H_sample_bits_se=round(float(hb.std(ddof=1) / np.sqrt(max(len(hb), 2))), 6), mean_H_expected_bits=round(float(he.mean()), 5), law_value=1.0,
                rule=f"mean H(beta) / mean H(e), H in bits; uncertainty over blocks of {BLOCK} sites in genome order")


def entropy_z(beta, e, w):
    """Per-site entropy departure in its own width: z = (H(beta) - H(e)) / s, s^2 = H'(e)^2 w^2 + H''(e)^2 w^4 / 2 (the reference width carried
    through H to second order; H' = log2((1 - e)/e), H'' = -1 / (ln 2 e (1 - e)))."""
    e = np.clip(np.asarray(e, float), 1e-12, 1 - 1e-12); w = np.asarray(w, float)
    h1 = np.log2((1 - e) / e); h2 = -1 / (np.log(2) * e * (1 - e)); return (_H(beta) - _H(e)) / np.sqrt(h1 ** 2 * w ** 2 + 0.5 * h2 ** 2 * w ** 4)


def _identity(D, rec):
    """The sites R06 and R07 read: wholly on the law when the law is switched on; otherwise every site the expected state covers."""
    return D[D.on_law >= 1.0] if rec.get("sites_wholly_on_law") else D


def array_entropy(beta, shares, platform=None, layout=None, result_path=None):
    """R06 on an array sample: entropy_core against expected_state."""
    D, cells, rec = expected_state(beta, shares, platform, layout, result_path)
    head = dict(stage="normalized methylation entropy (arrays)", expected_state=rec)
    if D is None or not len(D): return dict(head, status="NOT_RUN", reason="no cell shares, or no array site covered by the expected state")
    D = _identity(D, rec); rank, _, _ = sky_rank(list(D.index))
    out = entropy_core(D["beta"].to_numpy(), D["e"].to_numpy(), rank); out.update(head); out["cells_used"] = cells; return out


def array_clustering(beta, shares, platform=None, layout=None, result_path=None, seed=None):
    """R07 on an array sample (as G01): the clustering of the per-site entropy departures entropy_z in genome order (stage_globe_v3.clustering)."""
    import stage_globe_v3 as GL
    D, cells, rec = expected_state(beta, shares, platform, layout, result_path)
    head = dict(stage="spatial clustering of departures (arrays)", expected_state=rec)
    if D is None or not len(D): return dict(head, status="NOT_RUN", reason="no cell shares, or no array site covered by the expected state")
    D = _identity(D, rec); rank, _, _ = sky_rank(list(D.index)); z = entropy_z(D["beta"].to_numpy(), D["e"].to_numpy(), D["w"].to_numpy())
    try: ch = site_chromosomes(list(D.index))
    except Exception: ch = np.full(len(D), "genome")
    return dict(clustering_core(z, rank, ch, seed), **head, cells_used=cells)


def clustering_core(z, rank, chrom, seed=None):
    """stage_globe_v3.clustering on finite z placed in genome order."""
    import stage_globe_v3 as GL
    z, rank = np.asarray(z, float), np.asarray(rank, np.int64); ok = np.flatnonzero(np.isfinite(z) & (rank >= 0)); o = ok[np.argsort(rank[ok], kind="mergesort")]
    return GL.clustering(z[o], np.asarray(chrom)[o], np.random.default_rng(GL.SEED if seed is None else seed))


# ------------------------------------------------------------------ the array rows' bundle keys on every sample (WIRE_ARRAY_ATLAS, 2026-12-12)
ROW_KEYS = (("array_globe", "array address map"),
            ("array_distance", "Fisher-Rao angle from the expected state (arrays)"),
            ("array_law_projection", "angle to the law's predicted state (arrays)"))


def ensure_keys(o, why):
    """The array address map, the Fisher-Rao angle from the expected state and the angle to the law's predicted state write their bundle keys
    (ROW_KEYS) on every sample. A key the array route wrote is kept exactly as written; a key absent from the bundle (a sequenced sample, or
    an array the chain refused before its cell shares) is written status NOT_RUN with the reason `why`, so no reading is left out silently.
    The angle to the law's predicted state stays NOT_RUN on arrays until the ARRAY-LAW test's record exists (array_law_projection).
    Returns {key: reason} for the keys written here."""
    done = {}
    for key, name in ROW_KEYS:
        if key not in o:
            o[key] = dict(stage=name, status="NOT_RUN", reason=str(why)); done[key] = str(why)
    return done


def assessable(v21_cells, v3_cells):
    """The ARRAY-LAW cell list: IAM-Atlas v2.1 cell types with a same-named Atlas_IAMCell_v3 type (assessed), and the rest, each reported
    NOT ASSESSABLE (no v3 counterpart; no near-name is substituted)."""
    v3 = set(v3_cells)
    return [c for c in v21_cells if c in v3], {c: "NOT ASSESSABLE: no Atlas_IAMCell_v3 counterpart" for c in v21_cells if c not in v3}


# ================================================================== ARR-FORWARD (2026-12-14): the platform response fitted forward, the way a
# cosmologist models an instrument: the array level predicted FROM the law's level (the derived ruler, no noise on that side), with the array's
# noise on the measured side where a least-squares fit is unbiased (no regression dilution). Two forms: 'logit' (logit(array) = a + b logit(law),
# two numbers per probe design) and 'iso' (a monotone curve, isotonic regression in 0.02 bins of the law's level, joined linearly).
def _logit(v): v = np.clip(np.asarray(v, float), 1e-4, 1 - 1e-4); return np.log(v / (1 - v))


def _pava(y, w):
    """Weighted isotonic (non-decreasing) fit by pool-adjacent-violators (Ayer et al. 1955), on values already in order of x."""
    v, ww, c = [], [], []
    for yi, wi in zip(np.asarray(y, float), np.asarray(w, float)):
        v.append(yi); ww.append(wi); c.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            t = ww[-2] + ww[-1]; v[-2] = (v[-2] * ww[-2] + v[-1] * ww[-1]) / t; ww[-2] = t; c[-2] += c[-1]; v.pop(); ww.pop(); c.pop()
    return np.repeat(v, c)


def fit_forward(law, arr, form="logit", w=None):
    """The platform's response g: array level = g(the law's level), fitted on (law, array) pairs. Returns a callable and its parameters."""
    law = np.asarray(law, float); arr = np.asarray(arr, float); ok = np.isfinite(law) & np.isfinite(arr); law, arr = law[ok], arr[ok]
    w = np.ones(len(law)) if w is None else np.asarray(w, float)[ok]
    if form == "logit":
        X = np.c_[np.ones(len(law)), _logit(law)]
        a, b = np.linalg.lstsq(X * np.sqrt(w)[:, None], _logit(arr) * np.sqrt(w), rcond=None)[0]
        g = lambda v: 1 / (1 + np.exp(-(a + b * _logit(v)))); return g, dict(form="logit", a=float(a), b=float(b))
    o = np.argsort(law, kind="stable"); lx = law[o]; ux, inv = np.unique(lx, return_inverse=True)   # every distinct law level, no bins
    n = np.bincount(inv, w[o]); m = np.bincount(inv, (w * arr)[o]) / np.maximum(n, 1e-300)
    y = _pava(m, n); x = ux; keep = np.ones(len(x), bool)
    xs = x[keep]; g = lambda v: np.interp(np.asarray(v, float), xs, y); return g, dict(form="iso", knots=len(xs))
