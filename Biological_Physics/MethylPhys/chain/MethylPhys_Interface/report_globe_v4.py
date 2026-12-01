"""The report's turning globe (2026-10-21, to-do step 13d; author: "remove all but the differences and see the 3D version of the
differences from the healthy cell map, manipulated by the reviewer").

A picture, not a reading: nothing here is scored, and no instrument reads from it. Met-A and the C-Score keep their commissioned reference
(the purified-array reference); this globe shows the sample against IAM-Atlas v2.1, named on the page.

Three layers on one globe, every atlas site on the same pixel as the atlas's cell pages and the public globe (the frozen genome-order layout,
Runtime Matrices/Atlas_V21/sky_order_v21.npz, built by atlas/tools/sky_order_v21.py; site i of n at NESTED pixel floor(i * NPIX / n),
NSIDE 256; a pixel holding two sites shows their mean):
  sample      the sample's methylation at each atlas site;
  reference   the healthy reference the sample is compared with, chosen by specimen:
                an isolated cell type -> that cell in the atlas;
                whole blood or buffy coat -> the atlas's healthy blood for this person's own mix: each of the six panel cells weighted by its
                share from Stage D21 (the IAM-Deconvolver), the shares scaled to sum to 1. Comparing blood with one cell would light up every
                site where blood differs from that cell;
  difference  sample minus reference, per pixel. The reader sets a size below which differences fade into the background, so only the
              larger ones stay lit. The page prints the share of measured pixels above the chosen size, from the pixel values themselves.
  departures  only Met-A's 6,000 neutrophil identity sites: the C-Score's departure map (conductor_v3, unchanged), centered and scaled by the
              sample's own median and spread at those sites, exactly as the report's overlay (changes_sky_png); the reader sets the size. A small loss
              spread over many sites is not visible on the whole-genome layer; this layer shows the instrument's own view of it.
  purified    Met-A's own reference (2026-10-21, author: "the purified cell reference globe ... the appropriate one for the appropriate test"):
              at Met-A's 6,000 identity sites only, the purified-array group profiles (Runtime Matrices/Met_A_Floors/blood_composition_EPIC_v1.json)
              weighted by this blood's Stage A fractions (conductor_v3.stage_a_composition), or the neutrophil profile for isolated neutrophils;
              with the sample's difference from it. Dots, as the departures layer.
  cells       each Stage D21 cell as its own layer, named with this sample's share: the cell's healthy map in IAM-Atlas v2.1.
Sex: in women one X chromosome is held methylated, so a woman's X differs from a reference that pools both sexes (seen on the first real
blood, 2026-10-21: the last 2 % of the genome order, where X sits, differs 7 to 11 times as often as the rest). The page names it.
Known offset (DEV-REFERENCES-01, ATL-070): the atlas blends 21 sources and sits about 0.006 closer to 0.5 than a single array at most sites,
so a healthy array shows a faint even difference everywhere; that is the reference's make, not biology.
build(beta, specimen, shares, out_html) -> record; the page fragment is written to out_html and also returned in the record."""
import os, io, json, base64, numpy as np, pandas as pd
from globe_viewer import dedupe, fragment, page, write_files, VIEWER_JS   # the one viewer

HERE = os.path.dirname(os.path.abspath(__file__)); CH = os.path.join(HERE, "..")
ATLAS = os.path.join(CH, "..", "atlas", "v2.1")
ATLAS_NAME = "IAM-Atlas v2.1"
def use_atlas(path, name):
    """2026-11-01 (plan 35.30): read the healthy reference from another atlas in v2.1's layout (the same sites.parquet; mu, mu_lo, mu_hi,
    donor_sd in three parts), e.g. the IAM Sequencing Atlas's sphere columns for a sequenced sample. The frozen layout's site check still applies."""
    global ATLAS, ATLAS_NAME
    ATLAS, ATLAS_NAME = path, name
ORDER = os.path.join(CH, "Runtime Matrices", "Atlas_V21", "sky_order_v21.npz")
W, HT = 1024, 512; NA = 65535; R_DOT = 3; BLOCK = 10   # the C-Score's block (neutrophil_reference_v1_2.json clustering_block)
SEX_SITES = os.path.join(CH, "Runtime Matrices", "Atlas_V21", "sex_chromosome_sites_v21.json")   # atlas/tools/sex_sites_v21.py, from Stage 1's pinned manifests
_XY = []
def sex_sites():
    """The atlas sites on the X and Y chromosomes (frozen list). Every change count on the globe is also given for these sites alone, so a reader
    sees how much of a change sits where women and men differ by nature (one X held methylated in women; the Y only in men)."""
    if not _XY:
        J = json.load(open(SEX_SITES)); _XY.append(set(J["X"]) | set(J["Y"]))
    return _XY[0]

def _xy_index():
    """The X and Y site names as a pandas Index, built once (hashed lookups)."""
    if len(_XY) < 2: sex_sites(); _XY.append(pd.Index(sorted(_XY[0])))
    return _XY[1]

def _xy_blocks(ids_in_order, mi, nb, changed):
    """How many changed blocks hold at least one X or Y site."""
    if nb == 0: return 0
    flat = ids_in_order[mi[:nb * BLOCK]]   # 2026-10-23 (DEV-SPEED-01): a hashed lookup; np.isin on site names took about 10 s per call
    b = pd.Index(flat).isin(_xy_index()).reshape(nb, BLOCK).any(1)
    return int((b & changed).sum())

def key_css():
    """The parchment scale of every methylation map as a CSS gradient, for the color key under an image layer."""
    c = np.loadtxt(os.path.join(HERE, "Planck_Parchment_RGB.txt")); ix = np.linspace(0, len(c) - 1, 11).astype(int)
    return "linear-gradient(to right, " + ", ".join(f"rgb({int(c[i][0])},{int(c[i][1])},{int(c[i][2])}) {k * 10}%" for k, i in enumerate(ix)) + ")"

SEXWORD = {"F": "female", "M": "male"}
SEXNOTE = ("The atlas's healthy reference pools women and men. A woman holds one X methylated, so her X can differ from it by nature; the "
           "count on the X and Y is shown so a reader can see how much of the change sits there.")

def FW_LINE(n):
    """The fixed line for n blocks: the size pure chance (a normal block) crosses less than once in 20 genomes, two-sided, 5 % family-wise."""
    from scipy.stats import norm
    return float(norm.isf(0.05 / max(n, 1) / 2))
PANEL = {"neutrophils": "neutrophils", "monocytes": "monocytes", "b cells": "b cells", "cd4 t cells": "cd4 t cells", "cd8 t cells": "cd8 t cells", "nk cells": "nk cells"}
BLOOD = ("whole blood", "buffy coat", "peripheral blood")

def _to_sky(v, npix):
    """One value per site, in genome order -> NESTED map, mean per pixel, NaN where no site was measured (sky_maps_v21.to_sky, the same rule)."""
    n = len(v); pix = (np.arange(n) * npix // n).astype(np.int64); ok = np.isfinite(v)
    s = np.bincount(pix[ok], v[ok], npix); k = np.bincount(pix[ok], minlength=npix)
    return np.where(k > 0, s / np.maximum(k, 1), np.nan)

def _borrow_sd(sd_, cells, mu_fn):
    """A cell whose donor_sd is missing at every site (a type the atlas holds from one library) borrows the median donor_sd of its lineage
    siblings at each site (stage_0_intake.LINEAGE). Returns (sd_, borrowed): borrowed maps each such cell to the siblings used."""
    import stage_0_intake as _S0
    borrowed = {}
    for c in cells:
        v = sd_.get(c)
        if v is not None and np.isfinite(v).any(): continue
        g = _S0.LINEAGE_OF.get(c)
        if not g: continue
        sib = [x for x in _S0.LINEAGE[g] if x != c]; S = mu_fn(sib, "donor_sd"); S = {k: u for k, u in S.items() if np.isfinite(u).any()}
        if not S: continue
        with np.errstate(all="ignore"): sd_[c] = np.nanmedian(np.vstack(list(S.values())), axis=0)
        borrowed[c] = sorted(S)
    return sd_, borrowed

def _mu(cells, stem="mu"):
    """Atlas values for `cells` at every atlas site (atlas row order); NaN where the atlas has none. stem: mu (best value), mu_lo / mu_hi
    (the 95 % range from the fit)."""
    import pyarrow.parquet as pq
    out = {}
    for k in (1, 2, 3):
        p = os.path.join(ATLAS, f"{stem}_part{k}.parquet"); have = [c for c in cells if c in pq.read_schema(p).names]
        if not have: continue
        t = pq.read_table(p, columns=have)
        for c in have:
            u = t.column(c).to_numpy(); v = u.astype(np.float32) / 1e4; v[u == NA] = np.nan; out[c] = v
    return out

def _to_sky_extreme(v, npix):
    """One value per site -> NESTED map, per pixel the value of largest size (sign kept): a changed site is never averaged away by an
    unchanged neighbor in the same pixel. 0 where every site of the pixel is unchanged; NaN where none was measured."""
    n = len(v); pix = (np.arange(n) * npix // n).astype(np.int64); ok = np.isfinite(v)
    hi = np.full(npix, -np.inf); lo = np.full(npix, np.inf); np.maximum.at(hi, pix[ok], v[ok]); np.minimum.at(lo, pix[ok], v[ok])
    out = np.where(np.isfinite(hi), np.where(hi >= -lo, hi, lo), np.nan); return out

def _lookup(nside):
    """For every texture pixel (equirectangular W x HT), the NESTED sky pixel it shows (nearest pixel center)."""
    from scipy.spatial import cKDTree
    import sys; sys.path.insert(0, CH); from stage_v4 import nest_pix2ang
    th, ph = nest_pix2ang(nside, np.arange(12 * nside * nside)); xyz = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    tt = np.pi * (np.arange(HT) + 0.5) / HT; pp = 2 * np.pi * (np.arange(W) + 0.5) / W; T, P = np.meshgrid(tt, pp, indexing="ij")
    return cKDTree(xyz).query(np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()])[1]

def _png_b64(arr, mode):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(arr, mode).save(b, "PNG", optimize=True); return base64.b64encode(b.getvalue()).decode()

def _vmask(v):
    """A map's values (texture-shaped, 0 to 1) as a half-size 8-bit PNG data URL: 0 no site, 1 to 255 the value. The page keeps only the sites
    above a chosen value with it (2026-10-21). A browser that color-manages the image may shift a code by a step or two: about 1 % of the
    scale at the slider's line, a viewing tool, never a reading."""
    c = np.where(np.isfinite(v), 1 + np.round(np.clip(v, 0, 1) * 254), 0).astype(np.uint8)[::2, ::2]
    return "data:image/png;base64," + _png_b64(c, "L")
MV = dict(vscale=[0, 1], vword="at least this methylated:", hint="Slide right to keep only the sites at least this methylated; the rest go dark. Slide back to see every site.")

def _jpg_b64(rgb):
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "JPEG", quality=84, optimize=True); return base64.b64encode(b.getvalue()).decode()

def reference(specimen, shares):
    """(name, {atlas cell: weight}) of the healthy reference for this specimen, or (None, reason)."""
    s = str(specimen or "").strip().lower()
    _mixed = s in BLOOD or any(k in s for k in ("tissue", "tumor", "biopsy", "plasma", "cfdna", "cell-free", "unknown", "not stated", "cell line", "cultured", "culture", "marrow"))   # 2026-10-25: cell lines and marrow, read on the full-atlas route   # 2026-10-23: every mixed specimen
    if _mixed:   # the person's own mix as the IAM-Deconvolver found it, every cell (2026-10-23: the 79-cell panel's names are atlas names already)
        w = {PANEL.get(c, c): float(v) for c, v in (shares or {}).items() if v is not None and np.isfinite(v) and v > 0}
        if not w: return None, "no cell shares from Stage D21, so the healthy reference for this person's mix cannot be drawn"
        t = sum(w.values()); return ("healthy blood" if s in BLOOD else "healthy " + s) + " for this person's own cell mix (" + ATLAS_NAME + ", Stage D21 shares)", {c: v / t for c, v in w.items()}
    _generic = {"sorted", "purified", "isolated", "facs", "cells", "cell", "sorted-cells", "sample"}   # 2026-11-19 (edit 175): a label that names no cell
    if s and all(x in _generic for x in s.replace(",", " ").split()):
        w = {PANEL.get(c, c): float(v) for c, v in (shares or {}).items() if v is not None and np.isfinite(v) and v > 0}
        if not w: return None, f"the specimen '{specimen}' names no cell and Stage D21 gave no cell shares, so no healthy reference can be drawn"
        t = sum(w.values()); return ("healthy reference for this sample's own cells as the IAM-Deconvolver found them (" + ATLAS_NAME + ", Stage D21 shares; the specimen names no cell)", {c: v / t for c, v in w.items()})
    c = s[9:] if s.startswith("isolated ") else s
    import stage_0_intake as _S0   # 2026-10-25: "sorted b cells", "purified monocytes" and the like name the atlas cell intake already maps them to
    c = _S0.atlas_cell_of(specimen) or c
    c = {"neutrophil": "neutrophils", "cd8": "cd8 t cells", "cd8 t cell": "cd8 t cells", "cd4 t cell": "cd4 t cells", "monocyte": "monocytes", "b cell": "b cells", "nk cell": "nk cells"}.get(c, c)
    return (f"healthy {c} ({ATLAS_NAME})", {c: 1.0}) if c else (None, "no specimen given")

def _dots(v):
    """A sparse texture (most pixels NaN) drawn as dots: every pixel within R_DOT of a site takes that site's value (nearest site)."""
    from scipy import ndimage
    miss = ~np.isfinite(v)
    if miss.all(): return v
    d, (i, j) = ndimage.distance_transform_edt(miss, return_indices=True)
    return np.where(d <= R_DOT, v[i, j], np.nan)

def purified(fractions, specimen):
    """Met-A's own reference at its 6,000 sites: Series by site, or None. Blood: the Stage A fractions times the purified group profiles."""
    B = json.load(open(os.path.join(CH, "Runtime Matrices", "Met_A_Floors", "blood_composition_EPIC_v1.json")))
    S = B["neutrophil_sites"]; P = {g: np.asarray(v, float) for g, v in B["profiles_at_neutrophil_sites"].items()}
    if str(specimen or "").strip().lower() in BLOOD:
        f = {g: float(x) for g, x in (fractions or {}).items() if g in P and x is not None}
        if not f or sum(f.values()) <= 0: return None
        t = sum(f.values()); return pd.Series(sum(P[g] * (x / t) for g, x in f.items()), index=S)
    return pd.Series(P["NEU"], index=S) if "neutrophil" in str(specimen).lower() else None

def _paint_blocks(sky, vals, posidx, npix, n):
    """DRAWING ONLY (2026-10-23; author: "Those patches are exactly what should be seen, not the tiny specs"): a changed block is painted over the
    stretch of the genome it covers, from its first site to its last, at their places on the genome-order sky (site k sits at pixel k x npix / n).
    A block of 10 neighboring Met-A or identity sites spans a median of about 0.15 % of the sphere, so a changed block shows as a patch where it
    sits on the genome, not as 10 dots far apart. Which blocks changed, and the counts, are untouched. posidx: (blocks, 10) positions in the
    sky order; vals: each block's value, 0 when unchanged."""
    out = sky.copy(); ch = np.nonzero(vals)[0]
    posidx = np.asarray(posidx, dtype="float64")   # a site without a place on the sky is NaN; the block spans its placed sites
    for b in ch:
        q = posidx[b][np.isfinite(posidx[b])]
        if not len(q): continue
        lo, hi = int(q.min()) * npix // n, int(q.max()) * npix // n
        seg = out[lo:hi + 1]; keep = np.isfinite(seg) & (np.abs(seg) >= abs(vals[b])); seg[~keep] = vals[b]
    return out

def _patch(v):
    """DRAWING ONLY (2026-10-23): a changed pixel of the whole-genome change map is drawn as a patch of radius R_DOT texture pixels (the dots'
    size), the larger change winning where two meet; a block of 10 neighboring sites covers only a few texture pixels and would show as a speck.
    Unchanged and unmeasured pixels are left as they are; which blocks changed, and the counts, are untouched."""
    from scipy import ndimage
    fp = np.hypot(*np.mgrid[-R_DOT:R_DOT + 1, -R_DOT:R_DOT + 1]) <= R_DOT; ch = np.isfinite(v) & (v != 0)
    P = ndimage.maximum_filter(np.where(ch & (v > 0), v, 0.0), footprint=fp, mode="wrap"); N = ndimage.maximum_filter(np.where(ch & (v < 0), -v, 0.0), footprint=fp, mode="wrap")
    big = np.where(P >= N, P, -N); return np.where(big != 0, big, v)

def _cell_change(d, ids_ordered, npix, look):
    """One cell's change layer (development, 2026-10-22): the departure d (stage_metaa_atlas.departure_in_mix) at the cell's identity sites, in
    the sample's own spread there, read in blocks of 10 of those sites in genome order (the same rule as the Met-A layer); a block changed beyond
    the 5 % family-wise line lights its sites, drawn as dots. Returns (code image, changed blocks, blocks) or None."""
    from scipy import ndimage
    d = pd.Series(d, dtype="float64").dropna()
    if len(d) < 10 * BLOCK: return None
    med = float(d.median()); mad = float((d - med).abs().median()) * 1.4826 or float(d.std()) or 1.0; z = (d - med) / mad
    pos = pd.Series(np.arange(len(ids_ordered)), index=ids_ordered); zo = z[z.index.isin(pos.index)]; zo = zo.iloc[np.argsort(pos.reindex(zo.index).to_numpy())]
    nb = len(zo) // BLOCK; bz = zo.to_numpy()[:nb * BLOCK].reshape(nb, BLOCK).mean(1) * np.sqrt(BLOCK); line = FW_LINE(nb)
    lit = pd.Series(np.r_[np.repeat(np.where(np.abs(bz) > line, bz, 0.0), BLOCK), np.zeros(len(zo) - nb * BLOCK)], index=zo.index)
    _pi = pos.reindex(zo.index[:nb * BLOCK]).to_numpy().reshape(nb, BLOCK)
    zv = _paint_blocks(_to_sky(lit.reindex(ids_ordered).to_numpy(), npix), np.where(np.abs(bz) > line, bz, 0.0), _pi, npix, len(ids_ordered))[look].reshape(HT, W)
    fp = np.hypot(*np.mgrid[-R_DOT:R_DOT + 1, -R_DOT:R_DOT + 1]) <= R_DOT
    P = ndimage.maximum_filter(np.where(zv > 0, zv, -np.inf), footprint=fp, mode="wrap"); N = ndimage.maximum_filter(np.where(zv < 0, -zv, -np.inf), footprint=fp, mode="wrap")
    has = ndimage.maximum_filter(np.isfinite(zv).astype(np.uint8), footprint=fp, mode="wrap") > 0
    zv = np.where(has, np.where(P >= N, np.maximum(P, 0), -N), np.nan); zv[has & ~np.isfinite(zv)] = 0.0
    a = np.clip(np.abs(zv) / 10, 0, 1); c = np.where(np.isfinite(zv), np.where(zv != 0, 128 + np.sign(zv) * np.round(48 + 79 * a), 128), 0)
    return np.repeat(np.clip(c, 0, 255).astype(np.uint8)[..., None], 3, -1), int((np.abs(bz) > line).sum()), int(nb)

def _drop_id_only(w, have):
    """Edit 293 (F328): leave identification-only cells (stage_metaa_atlas.ID_ONLY, e.g. megakaryocytes: no healthy levels) without a column
    in the atlas levels out of the healthy mix and renormalize the rest, as the Law Sphere and the Locator do. Returns (weights, dropped, share)."""
    import sys; sys.path.insert(0, CH); import stage_metaa_atlas as _SAg
    drop = [c for c in w if c in _SAg.ID_ONLY and c not in have]
    if not drop: return w, [], 0.0
    lost = sum(w[c] for c in drop) / max(sum(w.values()), 1e-12); keep = {c: v for c, v in w.items() if c not in drop}; t = sum(keep.values())
    return ({c: v / t for c, v in keep.items()} if t > 0 else keep), drop, lost


def build(beta, specimen, shares, out_html=None, z=None, fractions=None, sex=None, cell_departures=None, counts=None):
    import pyarrow.parquet as pq
    from matplotlib.colors import ListedColormap
    if not os.path.exists(ORDER): return {"drawn": False, "reason": f"the frozen layout {os.path.relpath(ORDER, CH)} is missing"}
    name, w = reference(specimen, shares)
    if name is None: return {"drawn": False, "reason": w}
    Z = np.load(ORDER); order = Z["order"]; nside = int(Z["nside"]); npix = 12 * nside * nside
    ids = np.array(pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist(), dtype=object)
    import hashlib
    if hashlib.sha256(open(os.path.join(ATLAS, "sites.parquet"), "rb").read()).hexdigest() != str(Z["sites_sha256"]):
        return {"drawn": False, "reason": "the atlas site list differs from the one the frozen layout was built on"}
    mu = _mu(list(w)); missing = [c for c in w if c not in mu]
    if missing:   # edit 293 (F328): identification-only cells leave the healthy mix, the rest renormalized
        w, _dropped, _dl = _drop_id_only(w, mu)
        if _dropped: name = f"{name}; identification-only, left out of the healthy mix: {', '.join(_dropped)} ({_dl:.4f} of the shares)"; missing = [c for c in w if c not in mu]
    if missing and str(name).startswith("healthy reference for this sample's own cells"):   # 2026-11-19 (edit 183): read_in_mix's coverage rule
        _lost = sum(w[c] for c in missing) / max(sum(w.values()), 1e-12)
        if _lost <= 0.01:
            w = {c: v for c, v in w.items() if c not in missing}; _t2 = sum(w.values()); w = {c: v / _t2 for c, v in w.items()}
            name = f"{name}; left out, not in the atlas: {', '.join(missing)} ({_lost:.4f} of the shares, within the 1 % coverage rule)"; missing = []
    if missing: return {"drawn": False, "reason": f"cell(s) not in {ATLAS_NAME}: {', '.join(missing)}"}
    _num = sum(w[c] * np.nan_to_num(mu[c]) for c in w); _den = sum(w[c] * np.isfinite(mu[c]) for c in w)   # 2026-10-23: mixed over the cells with a value
    ref = np.where(_den >= 0.99 * sum(w.values()), _num / np.maximum(_den, 1e-12), np.nan)   # kept at >= 99 % of the shares, read_in_mix's rule (MIX_COVER)
    smp = pd.Series(beta, dtype="float64").reindex(ids).to_numpy()
    ref_s, smp_s = _to_sky(ref[order], npix), _to_sky(smp[order], npix)
    both = np.isfinite(ref[order]) & np.isfinite(smp[order]); d = np.where(both, smp[order] - ref[order], np.nan); dif_s = _to_sky(d, npix)
    # 2026-10-21 (author: "slide out anything but the change and the change has a fixed ... number"): the change is fixed by the measurement,
    # never by the reader. Each site's difference is divided by that site's healthy width in the atlas (the healthy person-to-person spread,
    # donor_sd, and the atlas's own uncertainty, half the 95 % range over 1.96; blood: weighted by the person's shares), then centered and scaled
    # by the sample's own median and spread (MAD x 1.4826), which cancels the atlas-to-array offset and the array's own noise level. A site has
    # CHANGED beyond 3: the C-Score's rule, on the whole genome. (Tried first and dropped the same day: "outside the atlas's 95 % range" flagged
    # 84 % of a healthy blood, because that range is how sure the atlas is of the healthy average, not how much a healthy person varies; with
    # the person-to-person spread added, still 18.5 % beyond 2 widths, because an array's own noise is not in the atlas.)
    lo_, hi_, sd_ = _mu(list(w), "mu_lo"), _mu(list(w), "mu_hi"), _mu(list(w), "donor_sd")
    sd_, _borrowed = _borrow_sd(sd_, list(w), _mu)   # one-library types borrow their lineage siblings' spread (edit 197)
    _ok = {c: np.isfinite(hi_[c]) & np.isfinite(lo_[c]) & np.isfinite(sd_[c]) for c in w}; _wd = sum(w[c] * _ok[c] for c in w)   # 2026-10-23: over the cells with values
    un = sum(w[c] * np.nan_to_num((hi_[c] - lo_[c]) / 3.92) for c in w) / np.maximum(_wd, 1e-12)
    width = np.where(_wd >= 0.99 * sum(w.values()), np.sqrt(sum(w[c] * np.nan_to_num(sd_[c]) ** 2 for c in w) / np.maximum(_wd, 1e-12) + un ** 2), np.nan)[order]
    _floor = None   # edit 198 (SP1): each site's expected healthy angle, when the sample's own counts are known
    if counts is not None:   # 2026-11-01 (plan 35.30): a sequenced sample's own counting at each site, at its expected level (half a read added each side, as the atlas's range)
        _n = pd.Series(counts, dtype="float64"); _n.index = _n.index.astype(str); _n = _n.reindex(ids).to_numpy()[order]; _e = ref[order]
        _ej = (_e * _n + 0.5) / (_n + 1); width = np.sqrt(width ** 2 + np.where(_n > 0, _ej * (1 - _ej) / np.maximum(_n, 1), np.nan))
        _se = _mu(list(w), "mu_se"); _W = sum(w.values()) or 1.0   # edit 198: the reference's own standard error in the sample's shares
        _se2 = (sum((w[c] / _W) ** 2 * np.nan_to_num(_se[c]) ** 2 for c in w if c in _se) if _se else np.zeros(len(ref)))
        _se2 = np.asarray(_se2, float)[order] if np.ndim(_se2) else np.zeros(len(_n)); _ec = np.clip(_e, 0.005, 0.995)
        import stage_info_sphere as _ISf; _floor = np.where(_n > 0, _ISf.counting_floor(np.nan_to_num(_n), _e) + _se2 / (4.0 * _ec * (1 - _ec)), np.nan)
    x = np.where(both & np.isfinite(width) & (width > 0), d / np.where(width > 0, width, np.nan), np.nan); xv = x[np.isfinite(x)]
    med = float(np.median(xv)); mad = float(np.median(np.abs(xv - med))) * 1.4826 or 1.0; zg = (x - med) / mad
    # Blocks, not single sites (2026-10-21, author: "no way the entire globe is lit up"): one site beyond 3 lit 2.1 % of a healthy blood's
    # sites across the whole globe. The change is read in blocks of 10 neighboring measured sites in genome order (the C-Score's block), each
    # block's mean in the sample's own block spread (neighboring CpGs move together, so a healthy block's spread is about twice that of
    # independent sites); a block has changed beyond the line pure chance crosses less than once in 20 genomes (5 % family-wise over all blocks,
    # FW_LINE). Healthy blood: 45 of 77,355 blocks; 200 planted runs of 30 sites: 229 of their 756 blocks found.
    mi = np.where(np.isfinite(zg))[0]; nb = len(mi) // BLOCK; bm_ = zg[mi[:nb * BLOCK]].reshape(nb, BLOCK).mean(1)
    c_ = float(np.median(bm_)); s_ = float(np.median(np.abs(bm_ - c_))) * 1.4826 or 1.0; bz = (bm_ - c_) / s_; line = FW_LINE(nb)
    ex = np.where(np.isfinite(zg), 0.0, np.nan); ex[mi[:nb * BLOCK]] = np.repeat(np.where(np.abs(bz) > line, bz, 0.0), BLOCK)
    n_changed = int((np.abs(bz) > line).sum()); n_ranged = int(nb); ex_s = _to_sky_extreme(ex, npix)
    _nfb = (len(zg) + BLOCK - 1) // BLOCK; _fb = np.arange(len(zg)) // BLOCK; _okz = np.isfinite(zg)   # edit 310: fixed blocks of the frozen layout
    _fn = np.bincount(_fb[_okz], minlength=_nfb); _fs = np.bincount(_fb[_okz], np.asarray(zg)[_okz], minlength=_nfb)
    _blocks_fixed = dict(block=BLOCK, n_measured=_fn.astype(np.int16), mean_z=np.where(_fn > 0, _fs / np.maximum(_fn, 1), np.nan).astype(np.float32),
                         first_site=np.array([str(x) for x in ids[order][::BLOCK]], dtype=object))
    n_xy = _xy_blocks(ids[order], mi, nb, np.abs(bz) > line)
    look = _lookup(nside)
    cm = ListedColormap(np.loadtxt(os.path.join(HERE, "Planck_Parchment_RGB.txt")) / 255.0)
    def rgb(m):
        v = m[look].reshape(HT, W); x = (cm(np.clip(np.nan_to_num(v, nan=0), 0, 1))[..., :3] * 255).astype(np.uint8); x[~np.isfinite(v)] = (42, 45, 51); return x
    dv = _patch(ex_s[look].reshape(HT, W))   # the change code: 0 no site, 128 unchanged, 128 +/- 127 x size/0.5 changed (at least one step from 128)
    def _code(v, full):
        # 2026-10-21: a browser may color-manage an image and shift its values by a few steps (seen in Safari: every "unchanged" 128 drawn as a
        # faint change), so the code keeps wide gaps: 0 no site; 128 unchanged; a change 128 +/- (48 + 79 x size/full), never within 48 of 128.
        # The page reads below 24 as no site, within 24 of 128 as unchanged.
        a = np.clip(np.abs(v) / full, 0, 1); c = np.where(np.isfinite(v), np.where(v != 0, 128 + np.sign(v) * np.round(48 + 79 * a), 128), 0)
        c = np.clip(c, 0, 255).astype(np.uint8); return np.repeat(c[..., None], 3, -1)   # stored as RGB, read the same way by every browser
    code = _code(dv, 10)
    zcode, zabove = None, None
    if z is not None and len(z):
        z = pd.Series(z, dtype="float64"); med = float(z.median()); mad = float((z - med).abs().median()) * 1.4826 or float(z.std()) or 1.0
        z = (z - med) / mad   # in the sample's own spread at these sites, exactly as the report's overlay (report_figs_v4.changes_sky_png)
        # 2026-10-21 (author: "shouldn't they still be in clumps ... if they are truly other than aging"): the change at Met-A's sites is read as
        # the C-Score reads it, in blocks of 10 neighboring measured sites in genome order (neutrophil_reference_v1_2.json clustering_block):
        # a block has changed when its mean departure, in standard errors (mean x sqrt(10)), is beyond 3, and every site of a changed block is
        # lit with the block's value. Scattered wear seldom moves a whole block; a clustered loss does (healthy blood GSM7508429: 0 of 597
        # blocks beyond the 5 % family-wise line; the planted clustered loss: 44). A single site is not judged alone: a small loss spread along a run never passes 3 at one site.
        _R = json.load(open(os.path.join(CH, "Runtime Matrices", "Met_A_Floors", "neutrophil_reference_v1_2.json"))); _k = int(_R["clustering_block"])
        _zo = z.reindex(_R["sites_ordered"]).dropna(); _nb = len(_zo) // _k
        _bz = _zo.to_numpy()[:_nb * _k].reshape(_nb, _k).mean(1) * np.sqrt(_k); _ml = FW_LINE(_nb); _lit = np.repeat(np.where(np.abs(_bz) > _ml, _bz, 0.0), _k)
        z = pd.Series(np.r_[_lit, np.zeros(len(_zo) - _nb * _k)], index=_zo.index); blocks = (int((np.abs(_bz) > _ml).sum()), int(_nb))
        zz = z.reindex(ids[order]).to_numpy(); zs = _to_sky(zz, npix)
        _pos = pd.Series(np.arange(len(order)), index=ids[order]); _pz = _pos.reindex(_zo.index[:_nb * _k]).to_numpy()
        zs = _paint_blocks(zs, np.where(np.abs(_bz) > _ml, _bz, 0.0), _pz.reshape(_nb, _k), npix, len(order))   # each changed block over its stretch
        zv = zs[look].reshape(HT, W)
        # 6,000 sites hold about one texture pixel each, too small to see: each is drawn as a dot of radius R_DOT pixels at its own place, the
        # larger departure winning where two dots meet, so a run of neighboring departing sites shows as a patch. Positions are unchanged.
        from scipy import ndimage
        fp = np.hypot(*np.mgrid[-R_DOT:R_DOT + 1, -R_DOT:R_DOT + 1]) <= R_DOT
        pos = ndimage.maximum_filter(np.where(zv > 0, zv, -np.inf), footprint=fp, mode="wrap")
        neg = ndimage.maximum_filter(np.where(zv < 0, -zv, -np.inf), footprint=fp, mode="wrap")
        has = ndimage.maximum_filter(np.isfinite(zv).astype(np.uint8), footprint=fp, mode="wrap") > 0
        zv = np.where(has, np.where(pos >= neg, np.maximum(pos, 0), -neg), np.nan); zv[has & ~np.isfinite(zv)] = 0.0
        zcode = _code(np.where(np.isfinite(zv) & (np.abs(zv) > 3), zv, np.where(np.isfinite(zv), 0.0, np.nan)), 10)   # changed: beyond 3 spreads, the C-Score's fixed rule
        zabove = blocks   # (changed blocks, blocks)
    pcode = prgb = pabove = None; pe = purified(fractions, specimen)
    if pe is not None:
        pv = pe.reindex(ids[order]).to_numpy(); sv = pd.Series(beta, dtype="float64").reindex(ids[order]).to_numpy()
        ps = _to_sky(pv, npix); pdif = _to_sky(np.where(np.isfinite(pv) & np.isfinite(sv), sv - pv, np.nan), npix)
        pt = _dots(ps[look].reshape(HT, W)); prgb = (cm(np.clip(np.nan_to_num(pt, nan=0), 0, 1))[..., :3] * 255).astype(np.uint8); prgb[~np.isfinite(pt)] = (42, 45, 51)
        pcode = True
    cellmaps = []
    for c, wt in sorted((shares or {}).items(), key=lambda x: -(x[1] or 0)):
        if c in PANEL and wt is not None:
            mc = _mu([PANEL[c]])[PANEL[c]]; ms = _to_sky(mc[order], npix); cellmaps.append(dict(name=f"{c}: {100 * wt:.0f} % of this sample", t=_jpg_b64(rgb(ms)), m=_vmask(ms[look].reshape(HT, W))))
    m = np.abs(dif_s[np.isfinite(dif_s)]); steps = np.round(np.arange(0, 0.51, 0.01), 2)
    above = [round(float((m > t).mean()), 4) if len(m) else None for t in steps]   # share of measured sky pixels above each size (equal-area)
    rec = {"drawn": True, "reference": name, "weights": {c: round(v, 4) for c, v in w.items()}, "sites_compared": int(both.sum()),
           "pixels_compared": int(len(m)), "median_abs_difference": round(float(np.median(m)), 4) if len(m) else None,
           "share_above": {"0.05": above[5], "0.10": above[10], "0.20": above[20], "0.30": above[30]},
           "change_rule": f"blocks of 10 neighboring sites, each site's difference in its healthy width in {ATLAS_NAME}, the block mean in the sample's own block spread, beyond the 5 % family-wise line", "sites_changed": n_changed, "sites_with_range": n_ranged, "width_borrowed": _borrowed,
           "layout": "IAM-Atlas v2.1 genome-order sky, NSIDE 256 NESTED (sky_order_v21.npz)", "scored": False}
    J = lambda b: "data:image/jpeg;base64," + b; P_ = lambda b: "data:image/png;base64," + b
    R_ = J(_jpg_b64(rgb(ref_s)))
    L = [dict(name="the change from the healthy reference", kind="change", src=P_(_png_b64(code, "RGB")), base=R_, full=10,
              hint="Slide right to quiet the healthy background: its colors drain to gray, then to dark, until only the change is left lit. Slide left to bring the full map back.",
              fixed=f"Changed: {n_changed:,} of {n_ranged:,} blocks of 10 neighboring sites, {n_xy:,} of them on the X and Y chromosomes. This count is fixed; the slider never changes it."
                    + (f" Sex from Stage 0: {SEXWORD.get(str(sex).upper()[:1], str(sex))}. {SEXNOTE}" if sex else f" Sex not read by Stage 0. {SEXNOTE}"),
              note=(f"Against {name}. Each site's difference is measured in that site's healthy width (how much healthy people vary there, and how "
                    "sure the atlas is), in this sample's own spread, and read in blocks of 10 neighboring sites, as the C-Score reads them. A block "
                    "has changed beyond the line pure chance crosses less than once in 20 genomes. Ordinary wear is scattered and seldom moves a whole "
                    "block, so a healthy sample stays nearly dark; a change that runs along the genome lights up in clumps. Red: more methylation "
                    "than healthy; blue: less.")),
         dict(name="the sample", kind="image", src=J(_jpg_b64(rgb(smp_s))), mask=_vmask(smp_s[look].reshape(HT, W)), **MV, note="The sample's methylation at every atlas site, 0 to 1."),
         dict(name="the healthy reference", kind="image", src=R_, mask=_vmask(ref_s[look].reshape(HT, W)), **MV, note=f"{name}, 0 to 1.")]
    if zcode is not None:
        L.append(dict(name="the change at Met-A's 6,000 sites (against its purified reference)", kind="change", src=P_(_png_b64(zcode, "RGB")), full=10,
                      hint="Slide right to quiet the healthy map behind the change: its colors drain to gray, then to dark, until only the changed blocks are left lit. Slide left to bring the full map back.",
                      fixed=f"Changed: {zabove[0]:,} of {zabove[1]:,} blocks of 10 neighboring sites. This count is fixed; the slider never changes it.",
                      note=("The C-Score's departure map against Met-A's commissioned purified-array reference, read as the C-Score reads it: in blocks "
                            "of 10 neighboring sites along the genome, a block changed beyond the line pure chance crosses less than once in 20 genomes. "
                            "Ordinary wear is scattered and seldom moves a whole block; a loss that runs along the genome does, so it shows as clumps. "
                            "Each changed block is drawn over the stretch of genome its 10 sites cover, so a patch shows where the change sits on the "
                            "genome; where those sites lie far apart, the patch is large though only 10 measured sites stand behind it.")))
    if pcode is not None:
        Pr = J(_jpg_b64(prgb))
        for x in L:   # 2026-10-23 (author: the 6,000-site layers looked gray beside the atlas globe): the Met-A layer is drawn on the full healthy map
            if "Met-A" in x["name"] and x["kind"] == "change": x["base"] = R_
        L += [dict(name="Met-A's purified-array reference", kind="image", src=Pr, mask=_vmask(pt), **MV, note="Met-A's own healthy reference at its 6,000 sites, weighted by this blood's Stage A fractions; the change against it is the layer above.")]
    groups = [dict(name="this sample against its references", layers=L)]
    if cellmaps: groups.append(dict(name="the cells the IAM-Deconvolver read", layers=[dict(name="healthy " + c["name"], kind="image", src=J(c["t"]), mask=c["m"], **MV,
                                     note="This cell's healthy map in IAM-Atlas v2.1; the share is the IAM-Deconvolver's reading of this sample.") for c in cellmaps]))
    if cell_departures:   # 2026-10-22: a change layer for each cell the IAM-Deconvolver read (development, flagged)
        CL, CR = [], {}
        cmaps = _mu([PANEL.get(c, c) for c in cell_departures])   # 2026-10-23: each cell's change drawn on that cell's own full healthy map in IAM-Atlas v2.1
        for c, dd in cell_departures.items():
            r = _cell_change(dd, ids[order], npix, look)
            if r is None: continue
            cm_ = cmaps.get(PANEL.get(c, c)); cbase = J(_jpg_b64(rgb(_to_sky(cm_[order], npix)))) if cm_ is not None else R_
            CR[c] = {"changed": r[1], "blocks": r[2]}
            CL.append(dict(name=f"{c}: the change at its identity sites (development)", kind="change", src=P_(_png_b64(r[0], "RGB")), base=cbase, full=10, id="cell-" + c.replace(" ", "-"),
                           ref_word="this sample's own mix of healthy cells",
                           key_up="Red: more disorder (entropy) here than this sample's own mix of healthy cells holds: this cell's pattern is being lost",
                           key_down="Blue: less disorder than the healthy mix (rare)",
                           hint="Slide right to quiet the healthy map behind the change: its colors drain to gray, then to dark, until only the changed blocks are left lit. Slide left to bring the full map back.",
                           fixed=f"Changed: {r[1]:,} of {r[2]:,} blocks of 10 of this cell's identity sites. This count is fixed; the slider never changes it. "
                                 "DEVELOPMENT: not commissioned by our own standards.",
                           note=("Met-A's departure for this cell: at the cell's identity sites, the sample's disorder against the disorder of IAM-Atlas v2.1 "
                                 "mixed in this sample's own cell shares, in the sample's own spread there, read in blocks of 10 neighboring sites; a block "
                                 "changed beyond the line pure chance crosses less than once in 20 genomes. A loss of one cell's pattern is diluted by its "
                                 "share of the sample, so a small cell needs a larger loss to show.")))
        if CL: groups.append(dict(name="each cell's change (development)", layers=CL)); rec["cell_blocks_changed"] = CR
    rec["layers"] = [x["name"] for g in groups for x in g["layers"]]
    rec["_blocks_fixed"] = _blocks_fixed   # edit 310: popped by run_sample.py (--globe-blocks-out), never in the bundle
    rec["blocks_changed"] = n_changed; rec["blocks"] = n_ranged; rec["blocks_changed_on_XY"] = n_xy; rec["sex"] = sex
    if zabove: rec["metaa_blocks_changed"] = {"rule": "blocks of 10 neighboring sites, mean departure in standard errors beyond the 5 % family-wise line (the C-Score's blocks)", "changed": zabove[0], "blocks": zabove[1]}
    # every layer: an id a link can open (?layer=), the color key's words, and the whole-genome layer pointing at the Met-A layer
    kc = key_css()
    for g in groups:
        for x in g["layers"]:
            if x["kind"] == "image": x["key_css"] = kc
            elif "Met-A" in x["name"]:
                # 2026-10-21 (author: the layer "starts with red and gray only"): this layer is the C-Score's departure map, in entropy (disorder),
                # not methylation: losing the held pattern raises the disorder at a site whether it started methylated or not, so a loss is red
                # at both kinds of site. Its key says so.
                x["id"] = "metaa"; x["ref_word"] = "Met-A's purified-array reference"
                x["key_up"] = "Red: more disorder (entropy) here than Met-A's purified-array reference: the held pattern is being lost, whether the sites started methylated or unmethylated"
                x["key_down"] = "Blue: less disorder than the reference: the pattern held more tightly than healthy (rare)"
            elif x["kind"] == "change": x["id"] = "genome"; x["ref_word"] = "the healthy reference"
    if zabove:
        for g in groups:
            for x in g["layers"]:
                if x.get("id") == "genome": x["fixed"] += (f" At Met-A's 6,000 neutrophil sites alone: {zabove[0]:,} of {zabove[1]:,} blocks changed. A loss "
                                                          "of the neutrophils' pattern sits there, too few sites to show on the whole genome: choose the layer "
                                                          "\"the change at Met-A's 6,000 sites\" to see it.")
    spec = dedupe(dict(id="sample", name="This sample", about=ABOUT.replace("__REF__", name).replace("__N__", f"{rec['sites_compared']:,}"), groups=groups))
    rec["fragment"] = fragment([spec])
    if out_html: open(out_html, "w", encoding="utf-8").write(page([spec], "The sample on the globe")); rec["html"] = os.path.abspath(out_html)
    rec["prose"] = " ".join([spec["about"]] + [g["name"] for g in groups] + [x.get(k, "") for g in groups for x in g["layers"] for k in ("name", "note", "share_text")])
    rec["spec"] = spec
    rec["_sites_floor"] = _floor   # edit 198: popped by run_sample.py with _sites
    rec["_sites"] = (ids[order], zg, smp[order], ref[order])   # 2026-10-23: the change the globe read, site by site, for the information sphere (popped by run_sample.py)
    return rec

ABOUT = ("Every site of IAM-Atlas v2.1 has one fixed place on this globe, the same as on the atlas's cell pages. Drag to turn it. The healthy "
         "reference is <b>__REF__</b>, compared at __N__ sites. The change is fixed by the measurement, never by the reader: each site's difference "
         "is measured in that site's healthy width and the sample's own spread, and read in blocks of 10 neighboring sites, as the C-Score reads "
         "them; a block has changed beyond the line pure chance crosses less than once in 20 genomes. Ordinary wear is scattered and seldom moves a "
         "whole block, so a healthy sample stays nearly dark; a change that runs along the genome lights up in clumps. The slider only quiets the "
         "background. A picture: nothing is scored from it; Met-A and the C-Score read against their own commissioned reference, which is also a "
         "layer. In a woman one X chromosome is held methylated, so her X can differ from a reference that pools both sexes.")

PAIR_ABOUT = ("<b>DEVELOPMENT: one person's two samples, not commissioned by our standards.</b> Every site of IAM-Atlas v2.1 has one fixed place on "
              "this globe. The sample is compared with the same person's own __REF__, at __N__ sites both arrays measured: self-reference, no "
              "other person enters. The change is fixed by the measurement: each site's difference in the pair's own spread, read in blocks of "
              "10 neighboring sites, a block changed beyond the line pure chance crosses less than once in 20 genomes. A change that runs along "
              "the genome lights up in clumps; scattered differences stay dark. The slider only quiets the background. A picture: nothing is "
              "scored from it.")

def build_pair(beta, ref_beta, ref_name, out_html=None, title="This sample against the same person's own other sample", drop=None):
    """DEVELOPMENT (2026-10-21, author: test the globe on the breast and colon tissue results): one person's sample (a tumor) against the same
    person's own other sample (its adjacent normal), on the atlas's layout, by the globe's block rule without the atlas: each site's
    difference, centered and scaled by the pair's own spread (MAD x 1.4826), blocks of BLOCK neighboring measured sites, the block mean in its
    own block spread, changed beyond FW_LINE. Layers: the change (slider quiets the reference sample's map), the sample, the reference.
    drop: CpG ids left out before anything is computed (e.g. the X and Y, so a difference of sex is not counted as a change).
    The record also gives the share of the globe's measured pixels the change lights, and the changed blocks above and below the reference."""
    import pyarrow.parquet as pq
    ids = np.array(pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist(), dtype=object)
    Z = np.load(ORDER); order = Z["order"]; nside = int(Z["nside"]); npix = 12 * nside * nside; look = _lookup(nside)
    smp = pd.Series(beta, dtype="float64").reindex(ids).to_numpy(); ref = pd.Series(ref_beta, dtype="float64").reindex(ids).to_numpy()
    if drop is not None:
        dm = pd.Index(ids).isin(pd.Index(list(drop))); smp[dm] = np.nan; ref[dm] = np.nan
    d = (smp - ref)[order]; ok = np.isfinite(d); v = d[ok]; med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 or 1.0
    zg = np.where(ok, (d - med) / mad, np.nan); mi = np.where(ok)[0]; nb = len(mi) // BLOCK
    bm_ = zg[mi[:nb * BLOCK]].reshape(nb, BLOCK).mean(1); c_ = float(np.median(bm_)); s_ = float(np.median(np.abs(bm_ - c_))) * 1.4826 or 1.0
    bz = (bm_ - c_) / s_; line = FW_LINE(nb); ex = np.where(ok, 0.0, np.nan); ex[mi[:nb * BLOCK]] = np.repeat(np.where(np.abs(bz) > line, bz, 0.0), BLOCK)
    dv = _patch(_to_sky_extreme(ex, npix)[look].reshape(HT, W))
    a = np.clip(np.abs(dv) / 10, 0, 1); c = np.where(np.isfinite(dv), np.where(dv != 0, 128 + np.sign(dv) * np.round(48 + 79 * a), 128), 0)
    code = np.repeat(np.clip(c, 0, 255).astype(np.uint8)[..., None], 3, -1)
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(np.loadtxt(os.path.join(HERE, "Planck_Parchment_RGB.txt")) / 255.0)
    def rgb(m):
        x = (cm(np.clip(np.nan_to_num(m, nan=0), 0, 1))[..., :3] * 255).astype(np.uint8); x[~np.isfinite(m)] = (42, 45, 51); return x
    sm = _to_sky(smp[order], npix)[look].reshape(HT, W); rm = _to_sky(ref[order], npix)[look].reshape(HT, W)
    J = lambda b: "data:image/jpeg;base64," + b; R_ = J(_jpg_b64(rgb(rm))); n_ch = int((np.abs(bz) > line).sum())
    L = [dict(name="the change from the same person's own " + ref_name, kind="change", src="data:image/png;base64," + _png_b64(code, "RGB"), base=R_, full=10,
              hint="Slide right to quiet the reference sample's map: its colors drain to gray, then to dark, until only the change is left lit.",
              fixed=f"Changed: {n_ch:,} of {nb:,} blocks of 10 neighboring sites. This count is fixed; the slider never changes it.",  # X and Y count: in the record
              note="Red: more methylation than the same person's own " + ref_name + "; blue: less. Development: not commissioned by our standards."),
         dict(name="the sample", kind="image", src=J(_jpg_b64(rgb(sm))), mask=_vmask(sm), **MV, note="The sample's methylation at every atlas site its array measured, 0 to 1."),
         dict(name="the same person's own " + ref_name, kind="image", src=R_, mask=_vmask(rm), **MV, note="The reference sample's methylation, 0 to 1.")]
    for x in L:
        if x["kind"] == "image": x["key_css"] = key_css()
        else: x["id"] = "genome"; x["ref_word"] = "the same person's own " + ref_name
    spec = dedupe(dict(id="pair", name=title, about=PAIR_ABOUT.replace("__REF__", ref_name).replace("__N__", f"{int(ok.sum()):,}"),
                       groups=[dict(name="this person", layers=L)]))
    meas = np.isfinite(dv); lit = float((meas & (dv != 0)).sum() / max(1, meas.sum())); n_xy = _xy_blocks(ids[order], mi, nb, np.abs(bz) > line)
    rec = dict(drawn=True, mode="pair (development)", sites_compared=int(ok.sum()), blocks=int(nb), blocks_changed=n_ch, line=round(line, 3),
               blocks_up=int((bz > line).sum()), blocks_down=int((bz < -line).sum()), pixels_lit_share=round(lit, 5), blocks_changed_on_XY=n_xy,
               sites_dropped=int(dm.sum()) if 'dm' in dir() else int(pd.Index(ids).isin(pd.Index(list(drop))).sum()) if drop is not None else 0,
               change_rule="the pair's own difference, blocks of 10 neighboring sites, 5 % family-wise line", flag="development: not commissioned by our standards")
    if out_html: open(out_html, "w", encoding="utf-8").write(page([spec], title)); rec["html"] = os.path.abspath(out_html)
    rec["spec"] = spec; return rec

if __name__ == "__main__":
    # python3 report_globe_v4.py pair SAMPLE_BETAS REFERENCE_BETAS "reference name" OUT.html ["title"]   (betas: chain Stage 1, cpg_id,beta)
    import sys as _s
    if len(_s.argv) >= 6 and _s.argv[1] == "pair":
        rd = lambda f: (pd.read_parquet(f).iloc[:, 0] if f.endswith(".parquet") else pd.read_csv(f, index_col=0).iloc[:, 0])
        r = build_pair(rd(_s.argv[2]), rd(_s.argv[3]), _s.argv[4], _s.argv[5], *(_s.argv[6:7]))
        print(json.dumps({k: v for k, v in r.items() if k != "spec"}))
    else: print(__doc__)

