#!/usr/bin/env python3
"""IAMCell's README banner, three skies left to right (author 2026-12-25): the measured microwave sky, a black hole, the genome on the sphere.

  python3 website/art/make_iamcell_banner.py        writes website/art/out/iamcell_banner.jpg (2400 x 600)

Left: the Planck 2018 (PR3) SMICA CMB temperature map, drawn as a globe (orthographic view) (website/art/data/planck_smica_pr3_nside256.npz, made by fetch_planck.py; credit ESA and the
Planck Collaboration, Planck 2018 results IV, A&A 641, A4, 2020), in galactic coordinates, in Planck's own colour table
(website/art/data/Planck_Parchment_RGB.txt), -300 to +300 microkelvin. Middle: the black hole of website/art/out/bh_banner.jpg (make_banners.py).
Right: the IAM Sequencing Atlas on the globe, all 28.2 M CpG positions on the sphere (website/art/out/explorer/seq_globe_still.jpg, the viewer's
still), cut to its disc. The two globes sit behind the black hole's edges; the black hole, enlarged, is in front between them. Art only: nothing is read or scored from it."""
import pathlib, numpy as np
from PIL import Image, ImageDraw, ImageFilter
H_ = pathlib.Path(__file__).resolve().parent; OUT = H_ / "out"; DATA = H_ / "data"
WB, HB = 2400, 600; BG = np.array([5, 7, 13.0])

def ang2pix_ring(ns, th, ph):
    """HEALPix ring-order pixel of colatitude th and longitude ph (Gorski et al. 2005), so no healpy is needed."""
    z = np.cos(th); za = np.abs(z); tt = np.mod(ph, 2 * np.pi) / (np.pi / 2); pix = np.zeros(z.shape, dtype=np.int64)
    eq = za <= 2 / 3
    t1 = ns * (0.5 + tt[eq]); t2 = ns * z[eq] * 0.75; jp = (t1 - t2).astype(np.int64); jm = (t1 + t2).astype(np.int64)
    ir = ns + 1 + jp - jm; ip = np.mod((jp + jm - ns + (1 - (ir & 1)) + 1) // 2, 4 * ns); pix[eq] = 2 * ns * (ns - 1) + (ir - 1) * 4 * ns + ip
    po = ~eq; tp = tt[po] - np.floor(tt[po]); tmp = ns * np.sqrt(3 * (1 - za[po]))
    jp = (tp * tmp).astype(np.int64); jm = ((1 - tp) * tmp).astype(np.int64); ir = jp + jm + 1; ip = np.mod((tt[po] * ir).astype(np.int64), 4 * ir)
    pix[po] = np.where(z[po] > 0, 2 * ir * (ir - 1) + ip, 12 * ns * ns - 2 * ir * (ir + 1) + ip); return pix

def cmb_mollweide(h=600, w=1200):
    d = np.load(DATA / "planck_smica_pr3_nside256.npz"); m = d["map"].astype(float); ns = int(d["nside"])
    cm = np.loadtxt(DATA / "Planck_Parchment_RGB.txt") / 255.0
    y, x = np.mgrid[0:h, 0:w]; X = (x + .5) / w * 4 - 2; Y = 1 - (y + .5) / h * 2; inside = X ** 2 / 4 + Y ** 2 <= 1
    t = np.arcsin(np.clip(Y, -1, 1)); lat = np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1)); lon = -np.pi * X / (2 * np.cos(t) + 1e-12)
    v = np.clip((m[ang2pix_ring(ns, (np.pi / 2 - lat)[inside], np.mod(lon[inside], 2 * np.pi))] + 300) / 600, 0, 1)
    img = np.tile(BG / 255, (h, w, 1)); img[inside] = cm[(v * (len(cm) - 1)).astype(int)]
    return Image.fromarray((img * 255).astype(np.uint8))

def globe_disc(size=540):
    a = np.asarray(Image.open(OUT / "explorer" / "seq_globe_still.jpg").convert("RGB"), float)
    corner = np.median(np.concatenate([a[:20, :20], a[:20, -20:], a[-20:, :20], a[-20:, -20:]]).reshape(-1, 3), axis=0)
    ys, xs = np.where(np.abs(a - corner).sum(2) > 60); cy, cx = ys.mean(), xs.mean(); r = 0.5 * max(np.ptp(ys), np.ptp(xs)) * 0.995
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]; alpha = np.clip((r - np.hypot(yy - cy, xx - cx)) / 1.5, 0, 1)
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    rgb = Image.fromarray(a.astype(np.uint8)).crop(box).resize((size, size), Image.LANCZOS)
    msk = Image.fromarray((alpha * 255).astype(np.uint8)).crop(box).resize((size, size), Image.LANCZOS)
    return rgb, msk

def bh_layer(size=560):
    """The black hole of make_banners.blackhole drawn on its own square, same formulas (shadow 0.32, photon ring 0.42 Doppler-brightened,
    thin disk, glow), with its own opacity: the shadow opaque black, the light by its brightness."""
    import matplotlib; matplotlib.use("Agg"); from matplotlib import cm as _cm
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]; r = np.hypot(x, y); phi = np.arctan2(y, x)
    ring = np.exp(-((r - 0.42) / 0.035) ** 2) * (1.0 + 0.85 * np.cos(phi - np.pi))
    disk = np.exp(-(y / 0.16) ** 2) * np.exp(-((np.abs(x) - 0.75) / 0.55) ** 2) * (1.0 + 0.6 * np.sign(-x))
    img = ring + 0.55 * disk + 0.35 * np.exp(-((r - 0.45) / 0.25) ** 2); img[r < 0.32] = 0
    edge = np.clip((0.98 - r) / 0.12, 0, 1); img = img * edge
    rgb = _cm.afmhot(np.clip(img, 0, 2.0) / 2.0)[..., :3]
    alpha = np.maximum(np.clip(img / 0.45, 0, 1), (r < 0.325).astype(float))
    return Image.fromarray((rgb * 255).astype(np.uint8)), Image.fromarray((alpha * 255).astype(np.uint8))

def zinc_spark_layer(size=500, seed=7):
    """An illustration of the zinc spark (drawn by code, not data): a human egg in a fluorescence colour scale, brighter at its rim, with
    the polar body at its edge and a speckled halo of released zinc around it, after Duncan et al. 2016, Sci Rep 6:24737, Fig. 1."""
    import matplotlib; matplotlib.use("Agg"); from matplotlib import cm as _cm
    rng = np.random.default_rng(seed); y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]; r = np.hypot(x, y); R = 0.52
    inner = np.clip(0.35 + 0.55 * (r / R) ** 3 + 0.10 * rng.normal(size=r.shape), 0, 1)
    pb = np.exp(-(((x - 0.40) ** 2 + (y - 0.30) ** 2) / 0.006))                                 # polar body on the rim
    val = np.where(r < R, inner, 0) ; val = np.maximum(val, np.where(r < R + 0.06, pb, 0))
    import colorsys
    hue = 0.47 + 0.40 * np.clip(val, 0, 1)                          # cyan-green inside, through blue, to magenta at the rim
    hsv = np.stack([np.where(pb > 0.5, 0.0, hue), np.full_like(hue, 0.85), 0.55 + 0.45 * np.clip(val, 0, 1)], -1)
    lut = matplotlib.colors.hsv_to_rgb(hsv) * (r < R + 0.02 * (pb > 0.3))[..., None]
    halo_p = np.clip(np.exp(-((r - R) / 0.20)) * (r >= R), 0, 1) * 0.75
    dots = (rng.random(r.shape) < halo_p) * rng.uniform(0.35, 1.0, r.shape)
    rim = np.exp(-((r - R) / 0.012) ** 2)
    halo_rgb = np.stack([0.85 * dots + 0.3 * rim, 0.85 * dots + 0.9 * rim, 0.15 * dots + 0.3 * rim], -1)
    rgb = np.clip(lut + halo_rgb * (r >= R - 0.01)[..., None], 0, 1)
    alpha = np.clip(np.maximum((r < R + 0.004).astype(float), np.maximum(dots, rim)), 0, 1) * np.clip((0.98 - r) / 0.1, 0, 1)
    return Image.fromarray((rgb * 255).astype(np.uint8)), Image.fromarray((alpha * 255).astype(np.uint8))

def cmb_globe(size=520, rot_lon=0.0, tilt=0.35):
    """The Planck sky on a globe (orthographic view, tilted), with the same soft limb shading as the atlas globe."""
    d = np.load(DATA / "planck_smica_pr3_nside256.npz"); m = d["map"].astype(float); ns = int(d["nside"])
    cm = np.loadtxt(DATA / "Planck_Parchment_RGB.txt") / 255.0
    y, x = np.mgrid[0:size, 0:size]; X = (x + .5) / size * 2 - 1; Y = 1 - (y + .5) / size * 2; rr = X ** 2 + Y ** 2; inside = rr <= 1
    Z = np.sqrt(np.clip(1 - rr, 0, 1))
    # view vector (X right, Y up, Z toward viewer) -> sky coordinates: tilt about the X axis, then turn in longitude
    ct, st = np.cos(tilt), np.sin(tilt); Yr = Y * ct - Z * st; Zr = Y * st + Z * ct
    lat = np.arcsin(np.clip(Yr, -1, 1)); lon = np.arctan2(X, Zr) + rot_lon
    v = np.clip((m[ang2pix_ring(ns, (np.pi / 2 - lat)[inside], np.mod(lon[inside], 2 * np.pi))] + 300) / 600, 0, 1)
    img = np.zeros((size, size, 3)); img[inside] = cm[(v * (len(cm) - 1)).astype(int)]
    shade = (0.55 + 0.45 * Z ** 0.6)[..., None]; img = img * shade
    alpha = np.clip((1 - np.sqrt(rr)) * size / 3.0, 0, 1)
    return Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)), Image.fromarray((alpha * 255).astype(np.uint8))

def title_layer(text="IAMCell", px=104):
    """The name, centred, in a light serif with a soft dark halo so it reads over the glow. Uses the first font found of a short list
    (Didot or Optima on macOS, then matplotlib's DejaVu Serif, which every build has)."""
    from PIL import ImageFont
    import matplotlib
    cands = ["/System/Library/Fonts/Supplemental/Didot.ttc", "/System/Library/Fonts/Optima.ttc",
             str(pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSerif.ttf")]
    font = next(ImageFont.truetype(p, px) for p in cands if pathlib.Path(p).exists())
    layer = Image.new("RGBA", (WB, HB), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    spaced = " ".join(text) if False else text
    bb = d.textbbox((0, 0), spaced, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]; x, y = WB // 2 - tw // 2 - bb[0], HB // 2 - th // 2 - bb[1]
    shadow = Image.new("RGBA", (WB, HB), (0, 0, 0, 0)); ImageDraw.Draw(shadow).text((x, y), spaced, font=font, fill=(0, 0, 0, 255))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    d.text((x, y), spaced, font=font, fill=(246, 232, 196, 255))
    return Image.alpha_composite(shadow, layer)

def main():
    """Left to right: the Planck sky, the black hole, the zinc spark of a fertilized egg, the genome; the name IAMCell between the two pairs.
    Each pair runs from the emptiest record to the fullest: the early universe and a black hole; a new cell's clean slate and its genome."""
    out = Image.new("RGB", (WB, HB), tuple(BG.astype(int))); size = 520; y0 = (HB - size) // 2
    for (img, msk), cx, glowcol in ((cmb_globe(size), 330, (70, 110, 160)), (globe_disc(size), 2070, (140, 50, 22))):
        x0 = cx - size // 2
        glow = Image.new("L", (WB, HB), 0); ImageDraw.Draw(glow).ellipse((x0 - 22, y0 - 22, x0 + size + 22, y0 + size + 22), fill=95)
        glow = glow.filter(ImageFilter.GaussianBlur(26)); out = Image.composite(Image.new("RGB", (WB, HB), glowcol), out, glow)
        out.paste(img, (x0, y0), msk)
    for (img, msk), cx in ((bh_layer(600), 800), (zinc_spark_layer(560), 1600)):
        s = img.size[0]; out.paste(img, (cx - s // 2, HB // 2 - s // 2), msk)
    out = Image.alpha_composite(out.convert("RGBA"), title_layer()).convert("RGB")                # the name between the two pairs
    out.save(OUT / "iamcell_banner.jpg", quality=86); print("wrote", OUT / "iamcell_banner.jpg")

if __name__ == "__main__":
    main()
