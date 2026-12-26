"""Shared look for IAM's illustrations: dark field, neon glow, fonts, colors, and the law's numbers read from IAMCell's equations script."""
import sys, os, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
S = 2
CY, MG, GD, RD, WH, VI, GR, BL = (64, 224, 255), (255, 64, 200), (255, 200, 80), (255, 96, 64), (236, 240, 248), (170, 120, 255), (90, 220, 140), (110, 130, 255)
SOFT = (170, 190, 215, 255)
SER = ["Didot.ttc", "Times.ttc"]; SAN = ["Avenir Next.ttc", "Avenir.ttc", "HelveticaNeue.ttc"]
def law(R):
    sys.path.insert(0, os.path.join(R, "2_reference_scale")); import IAMCell_equations as E
    T = {k: v[0] for k, v in E.TELEMETRY.items()}; QE = 1.602176634e-19
    M = T["DG_ATP"] / (T["N_A"] * T["K_B"] * T["T_CELL"])
    def eps_of(Mx): w = 2 * Mx; o = (w / 2) / (1 - (1 - math.exp(-w)) / w); return 1 / (1 + o)
    return dict(T=T, M=M, eps=eps_of(M), eps_of=eps_of, V_SUP=T["DG_ATP"] / (T["N_A"] * QE), V_TH=T["K_B"] * T["T_CELL"] / QE,
                V_LO=T["DG_ATP_LO"] / (T["N_A"] * QE), V_HI=T["DG_ATP_HI"] / (T["N_A"] * QE))
def font(names, sz):
    for n in names:
        for p in (f"/System/Library/Fonts/{n}", f"/System/Library/Fonts/Supplemental/{n}", f"/Library/Fonts/{n}"):
            if os.path.exists(p):
                try: return ImageFont.truetype(p, int(sz * S))
                except Exception: pass
    return ImageFont.load_default()
class Canvas:
    def __init__(self, w, h, centers=((0.6, 0.42),), seed=7):
        self.w, self.h = w * S, h * S; yy, xx = np.mgrid[0:self.h, 0:self.w]; bg = np.zeros((self.h, self.w, 3), np.float32); e = 0
        for cx, cy in centers: e = e + np.exp(-((xx - cx * self.w) ** 2 + (yy - cy * self.h) ** 2) / (2 * (0.26 * self.w) ** 2))
        bg[..., 0] = 6 + 9 * e; bg[..., 1] = 8 + 15 * e; bg[..., 2] = 18 + 40 * e
        self.base = Image.fromarray(bg.clip(0, 255).astype(np.uint8)).convert("RGBA")
        self.glow = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0)); self.g = ImageDraw.Draw(self.glow)
        self.sharp = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.sharp); random.seed(seed)
        for _ in range(int(self.w * self.h / 12000)):
            x, y = random.randint(0, self.w), random.randint(0, self.h); r = random.choice([1, 1, 2]); c = random.choice([CY, BL, WH])
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=c + (random.randint(30, 120),))
    def line(self, pts, c, wd=5, glow=10): self.g.line(pts, fill=c + (255,), width=(wd + glow) * S); self.d.line(pts, fill=c + (255,), width=wd * S, joint="curve")
    def dot(self, x, y, r, c, fill=True):
        self.g.ellipse([x - r * 1.8, y - r * 1.8, x + r * 1.8, y + r * 1.8], fill=c + (255,))
        if fill: self.d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(min(255, v + 40) for v in c) + (255,), outline=WH + (255,), width=2 * S)
        else: self.d.ellipse([x - r, y - r, x + r, y + r], outline=c + (230,), width=3 * S)
    def sparks(self, x, y, n=6, L=40):
        for k in range(n):
            ang = random.uniform(0, 2 * math.pi); LL = random.uniform(L * .6, L) * S; zx, zy = x, y; pts = [(zx, zy)]
            for _ in range(4): zx += math.cos(ang) * LL / 4 + random.uniform(-5, 5) * S; zy += math.sin(ang) * LL / 4 + random.uniform(-5, 5) * S; pts.append((zx, zy))
            self.g.line(pts, fill=RD + (255,), width=6 * S); self.d.line(pts, fill=(255, 170, 120, 255), width=2 * S)
    def finish(self):
        g = self.glow.filter(ImageFilter.GaussianBlur(14 * S)); img = Image.alpha_composite(Image.alpha_composite(self.base, g), self.sharp)
        self.img = img; self.t = ImageDraw.Draw(img); return self.t
    def text2(self, x, y, a, b, c, anchor="la", s1=17, s2=14):
        self.t.text((x, y), a, font=font(SAN, s1), fill=c + (255,), anchor=anchor); self.t.text((x, y + (s1 + 7) * S), b, font=font(SAN, s2), fill=SOFT, anchor=anchor)
    def save(self, out): self.img.convert("RGB").resize((self.w // S, self.h // S), Image.LANCZOS).save(out)
def gauge(t, x0, x1, y, nominal=0.33, labels=True):
    t.line([(x0, y), (x1, y)], fill=(120, 140, 180, 255), width=3 * S); one = x0 + nominal * (x1 - x0); hw = 0.08 * (x1 - x0)
    t.rectangle([one - hw, y - 8 * S, one + hw, y + 8 * S], fill=(40, 140, 90, 200))
    for xs in (one - hw, one + hw): t.line([(xs, y - 18 * S), (xs, y + 18 * S)], fill=GR + (255,), width=3 * S)
    for xg, lab in ((x0, "floor"), (one, "1"), (x1, "ceiling")):
        t.line([(xg, y - 14 * S), (xg, y + 14 * S)], fill=WH + (255,), width=3 * S)
        if labels: t.text((xg, y - 28 * S), lab, font=font(SAN, 14), fill=WH + (255,), anchor="mm")
    return one


# ---- shared parts for the detailed edition (callouts, boxes, pills, the DNMT1 clamp, the battery, marks, helix) ----
def Zs(v): return v * S
def helix(C, x0, x1, yc, amp, turns, ph=0.0, rungs=36):
    P = lambda t, p: (x0 + (x1 - x0) * t, yc + amp * math.sin(2 * math.pi * turns * t + p + ph))
    C.line([P(i / 400, 0) for i in range(401)], CY, 5, 10); C.line([P(i / 400, math.pi) for i in range(401)], BL, 5, 10)
    ts = [k / rungs for k in range(1, rungs)]
    for t in ts: C.d.line([P(t, 0), P(t, math.pi)], fill=(150, 170, 230, 120), width=Zs(2))
    return P, ts
def mark(C, x, y, kind, r=None, up=True):
    r = r or Zs(10); d = C.d
    if kind == "held":
        sy = y - Zs(24) if up else y + Zs(24); d.line([(x, y), (x, sy)], fill=MG + (230,), width=Zs(3)); C.dot(x, sy, r, MG); return (x, sy)
    if kind == "bare": d.ellipse([x - r, y - r, x + r, y + r], outline=WH + (230,), width=Zs(3)); return (x, y)
    if kind == "loose": d.ellipse([x - r, y - r, x + r, y + r], outline=MG + (230,), width=Zs(3)); d.pieslice([x - r, y - r, x + r, y + r], 90, 270, fill=MG + (230,)); return (x, y)
    if kind == "lost": d.ellipse([x - r, y - r, x + r, y + r], outline=(200, 90, 140, 230), width=Zs(3)); C.sparks(x, y, 7, 44); return (x, y)
def clamp(C, cx, cy, rr=None, col=VI):
    rr = rr or Zs(80); C.g.arc([cx - rr, cy - rr, cx + rr, cy + rr], 215, 505, fill=col + (200,), width=Zs(44))
    C.d.arc([cx - rr, cy - rr, cx + rr, cy + rr], 215, 505, fill=(120, 80, 230, 235), width=Zs(22))
    for o, a in ((-11, 255), (11, 200)): C.d.arc([cx - rr - Zs(o), cy - rr - Zs(o), cx + rr + Zs(o), cy + rr + Zs(o)], 215, 505, fill=(210, 180, 255, a), width=Zs(2))
def battery(C, bx, by, w=150, h=70, col=GD):
    d = C.d; d.rounded_rectangle([bx, by, bx + Zs(w), by + Zs(h)], radius=Zs(10), outline=col + (255,), width=Zs(4)); d.rectangle([bx + Zs(w), by + Zs(h * .31), bx + Zs(w + 14), by + Zs(h * .69)], fill=col + (255,))
    n = 4; cw = (w - 24 - (n - 1) * 8) / n
    for k in range(n): d.rectangle([bx + Zs(12 + k * (cw + 8)), by + Zs(12), bx + Zs(12 + k * (cw + 8) + cw), by + Zs(h - 12)], fill=col + (200 - k * 25,))
    C.g.rounded_rectangle([bx, by, bx + Zs(w + 14), by + Zs(h)], radius=Zs(10), fill=col + (110,))
def F(n): return font(SAN, n)
def callout(t, px, py, bx, by, head, sub, col, w=280, h=64):
    ex = bx if bx > px else bx + Zs(w); t.line([(px, py), (ex, by + Zs(h / 2))], fill=col + (200,), width=Zs(2)); t.ellipse([px - Zs(5), py - Zs(5), px + Zs(5), py + Zs(5)], fill=col + (255,))
    t.rounded_rectangle([bx, by, bx + Zs(w), by + Zs(h)], radius=Zs(10), fill=(10, 14, 34, 228), outline=col + (230,), width=Zs(2))
    t.text((bx + Zs(14), by + Zs(10)), head, font=F(15), fill=col + (255,))
    for j, s in enumerate(sub if isinstance(sub, (list, tuple)) else [sub]): t.text((bx + Zs(14), by + Zs(34 + 18 * j)), s, font=F(12), fill=SOFT)
def box(t, x, y, w, h, title, col):
    t.rounded_rectangle([Zs(x), Zs(y), Zs(x + w), Zs(y + h)], radius=Zs(14), fill=(8, 12, 30, 210), outline=col + (200,), width=Zs(2)); t.text((Zs(x + 20), Zs(y + 16)), title, font=F(17), fill=col + (255,))
def pill(t, x, y, txt, col, w=150, h=36, fs=14):
    t.rounded_rectangle([Zs(x), Zs(y), Zs(x + w), Zs(y + h)], radius=Zs(h / 2), fill=col + (45,), outline=col + (255,), width=Zs(2)); t.text((Zs(x + w / 2), Zs(y + h / 2)), txt, font=F(fs), fill=WH + (255,), anchor="mm")
def arr(t, x0, y0, x1, y1, col, wd=3):
    t.line([(Zs(x0), Zs(y0)), (Zs(x1), Zs(y1))], fill=col + (230,), width=Zs(wd)); a = math.atan2(y1 - y0, x1 - x0)
    t.polygon([(Zs(x1), Zs(y1)), (Zs(x1 - 13 * math.cos(a - .4)), Zs(y1 - 13 * math.sin(a - .4))), (Zs(x1 - 13 * math.cos(a + .4)), Zs(y1 - 13 * math.sin(a + .4)))], fill=col + (230,))
def lines(t, x, y, rows, s1=15, s2=13, gap=46, col=WH):
    for a, b in rows: t.text((Zs(x), Zs(y)), a, font=F(s1), fill=col + (255,)); t.text((Zs(x), Zs(y + s1 + 6)), b, font=F(s2), fill=SOFT); y += gap
    return y
def title(t, W0, head, sub, y=52):
    t.text((Zs(W0 / 2), Zs(y)), head, font=font(SER, 60), fill=WH + (255,), anchor="mm"); t.text((Zs(W0 / 2), Zs(y + 58)), sub, font=F(19), fill=CY + (255,), anchor="mm")
def strip(t, W0, y, L, extra=()):
    M, eps = L["M"], L["eps"]; od = (1 - eps) / eps; Eh = math.log(od)
    items = [f"M = {M:.2f}", f"held error {100 * eps:.3f} %", f"odds {od:.2f} : 1", f"hold {Eh:.2f} kT = {Eh / math.log(2):.2f} bits"] + list(extra) + ["nothing fitted"]
    t.text((Zs(W0 / 2), Zs(y)), "     |     ".join(items), font=F(17), fill=CY + (255,), anchor="mm")
