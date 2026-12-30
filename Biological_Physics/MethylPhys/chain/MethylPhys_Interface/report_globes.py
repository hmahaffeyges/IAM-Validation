"""report_globes.py: the Globe and the Information Sphere drawn as globes for the per-sample report (2026-12-14).

The chain works on the flat HEALPix arrays; the pictures show them the way the cosmic microwave background is shown to the public: a filled
orthographic view of the sphere, both hemispheres side by side, limb-darkened, on a dark ground. Nothing is computed here: every value is
the run's own (the Globe's map file <run>.blocks.npz, the Sphere's layers file <run>.sphere.npz) and every place is the chain's layout
(HEALPix NESTED, NSIDE from the map's length; the Sphere's positions file in Runtime Matrices/Seq_Atlas/law_sphere).
The picture averages the units onto fixed half-degree cells first, so its size does not grow with the number of units (28.2 million CpGs or
fewer); the Sphere and the Globe themselves are untouched.

    globe_png(blocks_npz, out_png, layer="sky_nested_tilt_removed")   departures from the law's point, in SE (right of 1 red, left blue)
    sphere_png(sphere_npz, out_png, layer="hold_vs_law")              a Sphere layer on its units (reading over the law, centered at 1)
"""
import os, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); CH = os.path.dirname(HERE)
SPHERE_POS = os.path.join(CH, "Runtime Matrices", "Seq_Atlas", "law_sphere", "positions.npz")
TYPE_POS = os.path.join(CH, "Runtime Matrices", "Seq_Atlas", "law_sphere", "type_positions_v1.json")
CMAP = LinearSegmentedColormap.from_list("planck", ["#0a26c8", "#1f6ff0", "#5fb4f5", "#c8e8f2", "#fff3d2", "#ffcf6e", "#ff8f2e", "#e5401c", "#9b1208"])   # the Planck maps' public scale
CMAP_ONE = LinearSegmentedColormap.from_list("planck_one", ["#0d1030", "#2a2f8a", "#5fb4f5", "#fff3d2", "#ffb347", "#e5401c", "#9b1208"])   # one-sided (0 = on the law)
BG = "#05070d"


def _xyz_nest(nside):
    import sys; sys.path.insert(0, CH)
    import stage_v4 as V4
    th, ph = V4.nest_pix2ang(nside, np.arange(12 * nside * nside))
    th, ph = np.asarray(th), np.asarray(ph)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)


def _rot(X, lon, lat):
    """Rotate so (lon, lat) faces the viewer (+x toward the viewer)."""
    a, b = math.radians(lon), math.radians(lat)
    Rz = np.array([[math.cos(-a), -math.sin(-a), 0], [math.sin(-a), math.cos(-a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return X @ Rz.T @ Ry.T


GRID_DEG = 0.5      # the picture's grid: half-degree cells (259,200), whatever the number of units behind it
IMG = 520           # image pixels across each hemisphere


def bin_to_grid(X, v, deg=GRID_DEG, chunk=2_000_000):
    """The picture only: each unit's value averaged into fixed latitude-longitude cells (chunked, so 28.2 million units need no more memory
    than one chunk). The Sphere and the Globe themselves are not changed. Returns (mean grid [nlat, nlon], count grid)."""
    nlat, nlon = int(180 / deg), int(360 / deg); S = np.zeros(nlat * nlon); N = np.zeros(nlat * nlon)
    for a in range(0, len(v), chunk):
        x = np.asarray(X[a:a + chunk], float); y = np.asarray(v[a:a + chunk], float); ok = np.isfinite(y)
        if not ok.any(): continue
        x, y = x[ok], y[ok]
        lat = np.degrees(np.arcsin(np.clip(x[:, 2], -1, 1))); lon = np.degrees(np.arctan2(x[:, 1], x[:, 0])) % 360
        k = np.clip(((lat + 90) / deg).astype(int), 0, nlat - 1) * nlon + np.clip((lon / deg).astype(int), 0, nlon - 1)
        S += np.bincount(k, y, nlat * nlon); N += np.bincount(k, None, nlat * nlon)
    with np.errstate(invalid="ignore", divide="ignore"): G = np.where(N > 0, S / np.maximum(N, 1), np.nan)
    return G.reshape(nlat, nlon), N.reshape(nlat, nlon)


def _view(lon0, lat0):
    a, b = math.radians(lon0), math.radians(lat0)
    Rz = np.array([[math.cos(-a), -math.sin(-a), 0], [math.sin(-a), math.cos(-a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return Rz.T @ Ry.T


def _disc(ax, F, norm, lon0, lat0, title, cmap=None):
    """A filled orthographic hemisphere: each image pixel takes the value of the nearest map pixel or unit (F: lookup from directions to
    values, NaN where nothing is near), as the CMB globes are drawn."""
    t = np.linspace(-1, 1, IMG); yy, zz = np.meshgrid(t, -t); r2 = yy ** 2 + zz ** 2; inside = r2 <= 1
    xx = np.sqrt(np.clip(1 - r2, 0, 1)); V = np.stack([xx, yy, zz], -1)[inside]
    val = F(V @ np.linalg.inv(_view(lon0, lat0)))
    img = np.zeros((IMG, IMG, 4)); rgba = np.zeros((len(val), 4)); ok = np.isfinite(val)
    rgba[ok] = (cmap or CMAP)(norm(val[ok])); rgba[~ok] = (0.16, 0.17, 0.21, 1.0)
    rgba[:, :3] *= (0.72 + 0.28 * xx[inside])[:, None]; img[inside] = rgba
    ax.imshow(img, extent=(-1, 1, -1, 1), interpolation="bilinear")
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="#3a4258", lw=0.8))
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, color="#d6dbe6", fontsize=10)


def _lookup(X, v, max_deg, k=1):
    """The value at each direction: the nearest point (k = 1), or the mean of the k nearest read points (the picture's smoothing only),
    within max_deg degrees (scipy's KD-tree on unit vectors)."""
    from scipy.spatial import cKDTree
    X = np.asarray(X, float); v = np.asarray(v, float); ok = np.isfinite(v) if k > 1 else np.ones(len(v), bool)
    T = cKDTree(X[ok]); vv = v[ok]; r = 2 * math.sin(math.radians(max_deg) / 2)
    def F(D):
        d, i = T.query(D, k=k, distance_upper_bound=r)
        if k == 1:
            out = np.full(len(D), np.nan); hit = np.isfinite(d); out[hit] = vv[i[hit]]; return out
        hit = np.isfinite(d); w = np.where(hit, 1.0, 0.0); val = np.where(hit, vv[np.minimum(i, len(vv) - 1)], 0.0)
        with np.errstate(invalid="ignore"): return np.where(w.sum(1) > 0, (val * w).sum(1) / w.sum(1), np.nan)
    return F


def _figure(F, norm, cbar_label, title, out_png, labels=None, cmap=None, note=""):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.3), facecolor=BG); fig.subplots_adjust(bottom=0.2, top=0.9)
    for ax, (lon, lat, t) in zip(axes, ((0, 20, "near side"), (180, -20, "far side"))):
        _disc(ax, F, norm, lon, lat, t, cmap)
        for (lab, p) in (labels or []):
            q = (np.asarray(p, float)[None, :] @ _view(lon, lat))[0]
            if q[0] > 0.25: ax.text(q[1], q[2], lab, color="white", fontsize=7, ha="center", va="center", bbox=dict(fc="#000000aa", ec="none", pad=1))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap or CMAP); cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=50)
    cb.set_label(cbar_label, color="#d6dbe6", fontsize=9); cb.ax.tick_params(colors="#d6dbe6", labelsize=8)
    fig.suptitle(title, color="white", fontsize=12)
    if note:
        import textwrap; fig.text(0.5, 0.012, "\n".join(textwrap.wrap(note, 150)), color="#9aa3b5", fontsize=8, ha="center", va="bottom")
    fig.savefig(out_png, dpi=110, facecolor=BG); plt.close(fig)
    return out_png


def globe_png(blocks_npz, out_png, layer="sky_nested_tilt_removed", title="The Globe: where along the genome the sample departs from the law's point", lim=3.0, note=None, label=None):
    z = np.load(blocks_npz, allow_pickle=True)
    m = np.asarray(z[layer if layer in z.files else "sky_nested"], float); nside = int(round(math.sqrt(len(m) / 12)))
    X = _xyz_nest(nside); pix_deg = math.degrees(math.sqrt(4 * math.pi / len(m)))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    note = note or "Gray: no reading. chrX, chrY, chrM and unplaced CpGs are set aside before every reading; elsewhere gray is genome without reads in this sample."
    return _figure(_lookup(X, m, 1.5 * pix_deg), norm, label or "departure from the law's expected point, in standard errors (red: more writing, right of 1; blue: less writing, left of 1)",
                   title + f" (HEALPix NSIDE {nside})", out_png, note=note)


def sphere_png(sphere_npz, out_png, layer="angle_law", title=None):
    import sys; sys.path.insert(0, CH)
    S = np.load(sphere_npz, allow_pickle=True); P = np.load(SPHERE_POS)
    val = dict(zip(np.asarray(S["unit"]).tolist(), np.asarray(S[layer], float).tolist()))
    X = np.asarray(P["X"], float); v = np.array([val.get(int(u), np.nan) for u in P["unit"]])
    try:
        import stage_law_sphere as LS; nm = {k: (n, un) for k, n, un, ab in LS.LAYERS}.get(layer, (layer, ""))
    except Exception: nm = (layer, "")
    fin = v[np.isfinite(v)]
    ratio = layer in ("hold_vs_law", "hold_vs_law_raw", "power_factor", "phi", "coins_per_restore", "held_lost_balance")
    if ratio:
        norm = TwoSlopeNorm(vcenter=1.0, vmin=0.5, vmax=1.5); cmap = CMAP; lab = f"{nm[0]} (1 = the law's point; red right of 1, blue left)"
    else:
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=0.0, vmax=float(np.nanpercentile(fin, 98)) if fin.size else 1.0); cmap = CMAP_ONE; lab = f"{nm[0]}" + (f" ({nm[1]})" if nm[1] else "") + "; 0 = on the law"
    labels = []
    try:
        T = json.load(open(TYPE_POS)); items = T.items() if isinstance(T, dict) else []
        for k, p in items:
            if isinstance(p, (list, tuple)) and len(p) == 3: labels.append((k, p))
            elif isinstance(p, dict) and isinstance(p.get("X"), list): labels.append((k, p["X"]))
    except Exception: pass
    note = f"{np.isfinite(v).sum():,} of {len(v):,} placed units read. The Sphere places the units whose behavior differs between cell types; units every cell type treats alike are on the Globe. Picture smoothed over the 12 nearest units; readings are per unit."
    return _figure(_lookup(X, v, 2.0, k=12), norm, lab, title or f"The Information Sphere: {nm[0]}", out_png, labels[:20], cmap, note)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "globe": print(globe_png(sys.argv[2], sys.argv[3]))
    else: print(sphere_png(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or [])))


def globe_spec(blocks_npz, sample="", chromosomes=None):
    """The Globe in the webpage's viewer (globe_viewer.py), from the run's own map file; nothing in the Globe is changed. Each layer is the
    viewer's fixed-size texture (stage_law_sphere.texture), so the picture never needs one point per CpG."""
    import io, base64, sys
    sys.path.insert(0, CH)
    from PIL import Image
    import stage_law_sphere as LS
    z = np.load(blocks_npz, allow_pickle=True); nside = int(round(math.sqrt(len(z["sky_nested"]) / 12)))
    import stage_v4 as V4
    th, ph = V4.nest_pix2ang(nside, np.arange(12 * nside * nside)); th, ph = np.asarray(th), np.asarray(ph)
    lat, lon = np.pi / 2 - th, ph
    X = np.stack([np.cos(lat) * np.cos(lon), np.sin(lat), np.cos(lat) * np.sin(lon)], 1)
    layers = []
    for key, name, about in (("sky_nested_tilt_removed", "Departure from the law's point (large-scale tilt removed)", "each pixel's departure in standard errors, right of 1 warm, left of 1 cool"),
                             ("sky_nested", "Departure from the law's point (as read)", "each pixel's departure in standard errors, before the tilt is removed")):
        if key not in z.files: continue
        T = LS.texture(X, np.asarray(z[key], float)); fin = np.abs(T[np.isfinite(T)])
        if not len(fin): continue
        sc = float(max(2 * np.quantile(fin, 0.95), 1e-6)); code = np.where(np.isfinite(T), np.clip(np.round(128 + 254 * T / sc), 1, 255), 0).astype(np.uint8)
        b = io.BytesIO(); Image.fromarray(code, "L").save(b, "PNG", optimize=True)
        layers.append(dict(kind="diff", name=name, src="data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), scale=round(sc, 6),
                           above=[round(float((fin > t * sc / 100).mean()), 4) for t in range(51)], start=0,
                           note=about + "; the slider hides departures smaller than the chosen size. Dark: genome this sample has no reads on.",
                           share_text="of the read genome departs by more than this"))
    cov = f" This sample has reads on {', '.join(chromosomes)}; the rest of the genome is dark." if chromosomes else ""
    return dict(id="globe", name=f"{sample}: the Globe".strip(": "), groups=[dict(name="Against the law", layers=layers)],
                about=("The Globe: every CpG of the genome in genome order on equal-area pixels (HEALPix, NSIDE " + str(nside) + "), each pixel's departure from "
                       "IAM's Law at the sample's own cell shares." + cov))


def viewer_frame(spec, title, height=760):
    """One viewer page (the webpage's viewer) inside the report, as a self-contained frame (the report stays one file that works offline)."""
    import sys, html as _h
    sys.path.insert(0, HERE); import globe_viewer as GV
    pg = GV.page([GV.dedupe(spec)], title, intro=f"<p>{_h.escape(spec.get('about', ''))}</p>", size=600)
    return f"<iframe title='{_h.escape(title)}' style='width:100%;height:{height}px;border:0;background:#0b0d12' srcdoc=\"{_h.escape(pg, quote=True)}\"></iframe>"


def sphere_spec(bundle, sphere_npz, sample=""):
    """The Law Sphere in the same viewer, from the run's layers file (the one button's own spec builder, stage_law_sphere.spec)."""
    import sys; sys.path.insert(0, CH)
    import stage_law_sphere as LS
    S = np.load(sphere_npz, allow_pickle=True); P = np.load(os.path.join(LS.REF_DIR, "positions.npz"))
    Lay = {k: np.asarray(S[k]) for k in S.files if k != "unit"}
    return LS.spec(dict(_units=np.asarray(S["unit"]).tolist()), Lay, {"unit": P["unit"], "X": P["X"]}, sample)
