#!/usr/bin/env python3
"""The panel 'A memory that runs on power': how IAM's Law reads the DNA, drawn in code. The law's numbers are read from IAMCell's
equations script (2_reference_scale/IAMCell_equations.py), never typed. Usage: make_iam_panel_record.py IAMCELL_CLONE OUT.png"""
import sys, math, random, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
R, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(R, "2_reference_scale")); import IAMCell_equations as E
T = {k: v[0] for k, v in E.TELEMETRY.items()}
M = T["DG_ATP"] / (T["N_A"] * T["K_B"] * T["T_CELL"]); w = 2 * M; o = (w / 2) / (1 - (1 - math.exp(-w)) / w); eps = 1 / (1 + o)
QE = 1.602176634e-19   # the elementary charge (SI defining constant)
V_SUP = T["DG_ATP"] / (T["N_A"] * QE); V_TH = T["K_B"] * T["T_CELL"] / QE   # ATP free energy per unit charge (dG/F); the thermal voltage kT/e
S = 2; Wd, Ht = 1600 * S, 1000 * S
def font(names, sz):
    for n in names:
        for p in (f"/System/Library/Fonts/{n}", f"/System/Library/Fonts/Supplemental/{n}", f"/Library/Fonts/{n}"):
            if os.path.exists(p):
                try: return ImageFont.truetype(p, int(sz * S))
                except Exception: pass
    return ImageFont.load_default()
SER = ["Didot.ttc", "Times.ttc"]; SAN = ["Avenir Next.ttc", "Avenir.ttc", "HelveticaNeue.ttc"]
CY, MG, GD, RD, WH, VI = (64, 224, 255), (255, 64, 200), (255, 200, 80), (255, 96, 64), (236, 240, 248), (170, 120, 255)
def ch3(d, x, y, sz, col):
    f = font(SAN, sz); fs = font(SAN, sz * 0.62); w1 = d.textlength("CH", font=f); w2 = d.textlength("3", font=fs); x0 = x - (w1 + w2) / 2
    d.text((x0, y), "CH", font=f, fill=col, anchor="lm"); d.text((x0 + w1, y + sz * 0.28 * S), "3", font=fs, fill=col, anchor="lm")
def arrow(d, x0, y, x1, col, w=2):
    d.line([(x0, y), (x1, y)], fill=col, width=w * S); s = 1 if x1 > x0 else -1; d.polygon([(x1, y), (x1 - s * 9 * S, y - 5 * S), (x1 - s * 9 * S, y + 5 * S)], fill=col)
yy, xx = np.mgrid[0:Ht, 0:Wd]; bg = np.zeros((Ht, Wd, 3), np.float32); e = np.exp(-((xx - 1150 * S) ** 2 + (yy - 400 * S) ** 2) / (2 * (430 * S) ** 2))
bg[..., 0] = 6 + 10 * e; bg[..., 1] = 8 + 16 * e; bg[..., 2] = 18 + 42 * e
base = Image.fromarray(bg.clip(0, 255).astype(np.uint8)).convert("RGBA")
glow = Image.new("RGBA", (Wd, Ht), (0, 0, 0, 0)); g = ImageDraw.Draw(glow); sharp = Image.new("RGBA", (Wd, Ht), (0, 0, 0, 0)); d = ImageDraw.Draw(sharp)
random.seed(7)
for _ in range(550):
    x, y = random.randint(0, Wd), random.randint(0, Ht); r = random.choice([1, 1, 2]) * S // 2 + 1; c = random.choice([CY, (120, 140, 255), WH]); d.ellipse([x - r, y - r, x + r, y + r], fill=c + (random.randint(40, 140),))
x0, x1, yc, A = 760 * S, 1500 * S, 410 * S, 118 * S; P = lambda t, ph: (x0 + (x1 - x0) * t, yc + A * math.sin(2 * math.pi * 2.6 * t + ph))
N = 400; sa = [P(i / N, 0) for i in range(N + 1)]; sb = [P(i / N, math.pi) for i in range(N + 1)]
for pts, c in ((sa, CY), (sb, (110, 130, 255))): g.line(pts, fill=c + (255,), width=16 * S); d.line(pts, fill=c + (255,), width=5 * S)
rungs = [k / 34 for k in range(1, 34)]; lost = {4, 10, 16, 26}; REP = 16
for i, t in enumerate(rungs):
    a, b = P(t, 0), P(t, math.pi); d.line([a, b], fill=(150, 170, 230, 150), width=2 * S)
    if i % 2: continue
    x, y = a; r = 11 * S
    if i in lost:
        d.ellipse([x - r, y - r, x + r, y + r], outline=(200, 90, 140, 220), width=3 * S)
        if i != REP:
            for k in range(6):
                ang = random.uniform(0, 2 * math.pi); L = random.uniform(28, 50) * S; zx, zy = x, y; pts = [(zx, zy)]
                for s in range(4): zx += math.cos(ang) * L / 4 + random.uniform(-6, 6) * S; zy += math.sin(ang) * L / 4 + random.uniform(-6, 6) * S; pts.append((zx, zy))
                g.line(pts, fill=RD + (255,), width=6 * S); d.line(pts, fill=(255, 170, 120, 255), width=2 * S)
            lx, ly = x + random.choice([-1, 1]) * 40 * S, y - 50 * S; g.ellipse([lx - 16 * S, ly - 16 * S, lx + 16 * S, ly + 16 * S], fill=MG + (140,)); d.ellipse([lx - 9 * S, ly - 9 * S, lx + 9 * S, ly + 9 * S], outline=(255, 120, 220, 180), width=2 * S)
    else:
        g.ellipse([x - r * 1.8, y - r * 1.8, x + r * 1.8, y + r * 1.8], fill=MG + (255,)); d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 120, 220, 255), outline=WH + (255,), width=2 * S)
rx, ry = P(rungs[REP], 0); ex, ey = rx + 150 * S, ry - 250 * S
for k in range(28):
    cx, cy = ex + random.gauss(0, 44 * S), ey + random.gauss(0, 30 * S); rr = random.uniform(16, 30) * S
    g.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(150, 80, 255, 200)); d.ellipse([cx - rr * .7, cy - rr * .7, cx + rr * .7, cy + rr * .7], fill=(120, 70, 230, 170), outline=(200, 160, 255, 200), width=S)
ax, ay = ex - 40 * S, ey + 55 * S
g.line([(ax, ay), (rx + 12 * S, ry - 18 * S)], fill=GD + (255,), width=14 * S); d.line([(ax, ay), (rx + 12 * S, ry - 18 * S)], fill=GD + (255,), width=4 * S)
d.polygon([(rx + 4 * S, ry - 8 * S), (rx + 28 * S, ry - 16 * S), (rx + 16 * S, ry - 34 * S)], fill=GD + (255,))
mx, my = (ax + rx) / 2 + 6 * S, (ay + ry) / 2 - 4 * S; r = 24 * S; g.ellipse([mx - r * 1.6, my - r * 1.6, mx + r * 1.6, my + r * 1.6], fill=MG + (255,)); d.ellipse([mx - r, my - r, mx + r, my + r], fill=(255, 90, 210, 255), outline=WH + (255,), width=2 * S); ch3(d, mx, my, 15, WH + (255,))
glow = glow.filter(ImageFilter.GaussianBlur(14 * S)); img = Image.alpha_composite(Image.alpha_composite(base, glow), sharp); d = ImageDraw.Draw(img)
lab, labb = font(SAN, 15), font(SAN, 17)
d.text((ex + 90 * S, ey - 40 * S), "REFRESH (DNMT1)", font=labb, fill=VI + (255,)); d.text((ex + 90 * S, ey - 16 * S), "rewrites each discharged bit", font=lab, fill=WH + (220,))
d.text((ex + 90 * S, ey + 22 * S), "one SAM per restore:", font=lab, fill=GD + (255,)); d.text((ex + 90 * S, ey + 44 * S), "2 ATP from the supply", font=lab, fill=GD + (255,))
d.text((760 * S, 580 * S), "THERMAL DISCHARGE", font=labb, fill=RD + (255,)); d.text((760 * S, 604 * S), f"kT noise at 310 K: {1000*V_TH:.1f} mV", font=lab, fill=WH + (220,))
d.text((1210 * S, 580 * S), "STORED BITS", font=labb, fill=(255, 120, 220, 255)); d.text((1210 * S, 604 * S), "5-methylcytosine at CpG", font=lab, fill=WH + (220,))
d.text((70 * S, 60 * S), "A MEMORY", font=font(SER, 62), fill=WH + (255,)); d.text((70 * S, 128 * S), "THAT RUNS", font=font(SER, 62), fill=WH + (255,)); d.text((70 * S, 196 * S), "ON POWER", font=font(SER, 62), fill=CY + (255,))
d.line([(70 * S, 278 * S), (640 * S, 278 * S)], fill=CY + (160,), width=2 * S); d.text((70 * S, 294 * S), "HOW IAM'S LAW READS THE DNA", font=font(SAN, 20), fill=CY + (255,))
lines = [("Like DRAM, the methylome is volatile memory.", "Each methylated CpG is a stored bit; heat discharges it, DNMT1 refreshes it."),
         (f"Supply voltage: {V_SUP:.3f} V per ATP.", "The free energy of ATP hydrolysis per unit charge, dG / F."),
         (f"Noise voltage: {1000 * V_TH:.1f} mV at 310 K.", "The thermal voltage kT / e that every stored bit must stand above."),
         (f"Supply over noise: M = {M:.2f}.", "This ratio alone sets the hold. Nothing is fitted to biological data."),
         ("The refresh rate sets the error rate.", f"At 2 ATP per restore the held error is {100 * eps:.3f} % per site: 1 on the gauge.")]
y = 338 * S; bt, bs = font(SAN, 19), font(SAN, 16); y_first = y
for a, b in lines:
    d.ellipse([74 * S, y + 4 * S, 90 * S, y + 20 * S], outline=CY + (255,), width=2 * S); d.ellipse([79 * S, y + 9 * S, 85 * S, y + 15 * S], fill=CY + (255,))
    d.text((106 * S, y), a, font=bt, fill=WH + (255,)); d.text((106 * S, y + 26 * S), b, font=bs, fill=(170, 190, 215, 255)); y += 64 * S
d.line([(82 * S, y_first + 20 * S), (82 * S, y - 52 * S)], fill=CY + (90,), width=S)
d.line([(70 * S, 668 * S), (1530 * S, 668 * S)], fill=CY + (60,), width=S)
gy = 740 * S; items = [("SUPPLY", f"{V_SUP:.3f} V per ATP", GD), ("LOAD", "the bits held", MG), ("NOISE", f"{1000 * V_TH:.1f} mV thermal", RD), ("REFRESH", "2 ATP per restore", VI), ("READ", "the gauge at 1", CY)]
for k, (a, b, c) in enumerate(items):
    cx = 170 * S + k * 315 * S; r = 28 * S
    d.ellipse([cx - r, gy - r, cx + r, gy + r], outline=c + (255,), width=3 * S); d.ellipse([cx - 8 * S, gy - 8 * S, cx + 8 * S, gy + 8 * S], fill=c + (255,))
    d.text((cx, gy + 46 * S), a, font=font(SAN, 17), fill=c + (255,), anchor="mm"); d.text((cx, gy + 70 * S), b, font=font(SAN, 14), fill=(170, 190, 215, 255), anchor="mm")
    if k < 4: d.ellipse([cx + 153 * S, gy - 4 * S, cx + 161 * S, gy + 4 * S], fill=CY + (200,))
y0 = 905 * S; gx0, gx1 = 220 * S, 1380 * S; d.line([(gx0, y0), (gx1, y0)], fill=(120, 140, 180, 255), width=3 * S)
one = gx0 + 0.33 * (gx1 - gx0); d.rectangle([one - 90 * S, y0 - 9 * S, one + 90 * S, y0 + 9 * S], fill=(40, 140, 90, 190))
for xg, t1 in ((gx0, "floor"), (one, "1"), (gx1, "ceiling: equal odds")):
    d.line([(xg, y0 - 16 * S), (xg, y0 + 16 * S)], fill=WH + (255,), width=3 * S); d.text((xg, y0 - 32 * S), t1, font=font(SAN, 16), fill=WH + (255,), anchor="mm")
d.text((one, y0 + 34 * S), "normal operating range", font=font(SAN, 13), fill=(120, 210, 150, 255), anchor="mm")
f14 = font(SAN, 14); tL, tR = "more fidelity", "less fidelity"
xL = one - 120 * S; d.text((xL, y0 + 34 * S), tL, font=f14, fill=CY + (255,), anchor="rm"); arrow(d, xL - d.textlength(tL, font=f14) - 8 * S, y0 + 34 * S, xL - d.textlength(tL, font=f14) - 44 * S, CY + (255,))
xR = one + 120 * S; d.text((xR, y0 + 34 * S), tR, font=f14, fill=RD + (255,), anchor="lm"); arrow(d, xR + d.textlength(tR, font=f14) + 8 * S, y0 + 34 * S, xR + d.textlength(tR, font=f14) + 44 * S, RD + (255,))
img.convert("RGB").resize((1600, 1000), Image.LANCZOS).save(OUT)
