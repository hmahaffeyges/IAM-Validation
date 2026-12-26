#!/usr/bin/env python3
"""IAMCell's README banner, three skies left to right (author 2026-12-25): the measured microwave sky, a black hole, the genome on the sphere.

  python3 website/art/make_iamcell_banner.py        writes website/art/out/iamcell_banner.jpg (2400 x 600)

Left: the Planck 2018 (PR3) SMICA CMB temperature map (website/art/data/planck_smica_pr3_nside256.npz, made by fetch_planck.py; credit ESA and the
Planck Collaboration, Planck 2018 results IV, A&A 641, A4, 2020), in Mollweide, galactic coordinates, in Planck's own colour table
(website/art/data/Planck_Parchment_RGB.txt), -300 to +300 microkelvin. Middle: the black hole of website/art/out/bh_banner.jpg (make_banners.py).
Right: the IAM Sequencing Atlas on the globe, all 28.2 M CpG positions on the sphere (website/art/out/explorer/seq_globe_still.jpg, the viewer's
still), cut to its disc. The three are blended left to right. Art only: nothing is read or scored from it."""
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

def main():
    left = Image.new("RGB", (WB, HB), tuple(BG.astype(int))); left.paste(cmb_mollweide().resize((1100, 550), Image.LANCZOS), (100, 25))
    mid = Image.open(OUT / "bh_banner.jpg").convert("RGB").resize((WB, HB))
    right = Image.new("RGB", (WB, HB), tuple(BG.astype(int))); rgb, msk = globe_disc(); x0, y0 = WB - 160 - 540, 30
    glow = Image.new("L", (WB, HB), 0); ImageDraw.Draw(glow).ellipse((x0 - 25, y0 - 25, x0 + 565, y0 + 565), fill=80); glow = glow.filter(ImageFilter.GaussianBlur(30))
    right = Image.composite(Image.new("RGB", (WB, HB), (120, 40, 20)), right, glow); right.paste(rgb, (x0, y0), msk)
    xs = np.linspace(0, 1, WB); wts = [np.exp(-((xs - c) / 0.16) ** 2) for c in (0.2, 0.5, 0.8)]; tot = sum(wts)
    out = sum(np.asarray(im, float) * (wt / tot)[None, :, None] for im, wt in zip((left, mid, right), wts))
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(OUT / "iamcell_banner.jpg", quality=86); print("wrote", OUT / "iamcell_banner.jpg")

if __name__ == "__main__":
    main()
