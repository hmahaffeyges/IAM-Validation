#!/usr/bin/env python3
"""'One law, two circuits' (detailed edition): a powered memory cell beside the methylome, role by role. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_panel_twocircuits.py IAMCELL_CLONE OUT.png"""
import sys, math, random
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs

W0, H0 = 2200, 1360; C = Canvas(W0, H0, centers=((0.25, 0.32), (0.8, 0.32)), seed=4); d = C.d; random.seed(9)
# left: the powered memory cell
yt, yb = Z(250), Z(640); xl, xr = Z(120), Z(720)
C.line([(xl, yt), (Z(270), yt)], GD, 4, 8); C.line([(Z(390), yt), (xr, yt)], CY, 4, 8); C.line([(xl, yb), (xr, yb)], CY, 4, 8); C.line([(xl, yt), (xl, Z(400))], GD, 4, 8); C.line([(xl, Z(490)), (xl, yb)], CY, 4, 8)
for k, (w_, y_) in enumerate(((70, 410), (40, 432), (70, 454), (40, 476))): C.line([(xl - Z(w_ / 2), Z(y_)), (xl + Z(w_ / 2), Z(y_))], GD, 6 if k % 2 == 0 else 4, 8)
d.rounded_rectangle([Z(270), yt - Z(30), Z(390), yt + Z(30)], radius=Z(10), fill=(40, 26, 80, 255), outline=VI + (255,), width=Z(3)); C.g.rounded_rectangle([Z(270), yt - Z(30), Z(390), yt + Z(30)], radius=Z(10), fill=VI + (120,))
xc = Z(450); C.line([(xc, yt), (xc, Z(430))], MG, 4, 8); C.line([(xc, Z(470)), (xc, yb)], MG, 4, 8); C.line([(xc - Z(45), Z(430)), (xc + Z(45), Z(430))], MG, 6, 10); C.line([(xc - Z(45), Z(470)), (xc + Z(45), Z(470))], MG, 6, 10)
xs = Z(570); zz = [(xs, yt), (xs, Z(360))] + [(xs + (Z(22) if k % 2 else -Z(22)), Z(370 + 16 * k)) for k in range(9)] + [(xs, Z(520)), (xs, yb)]; C.line(zz, RD, 4, 8); C.sparks(xs + Z(10), Z(440), 6, 40)
xm = xr; C.line([(xm, yt), (xm, Z(400))], CY, 4, 8); C.line([(xm, Z(500)), (xm, yb)], CY, 4, 8); C.dot(xm, Z(450), Z(48), CY, fill=False)
# right: the methylome
P, ts = helix(C, Z(1480), Z(2140), Z(450), Z(110), 2.0)
kinds = {0: "held", 2: "held", 4: "lost", 6: "held", 8: "held", 10: "bare", 12: "held", 16: "held", 18: "held", 20: "loose", 22: "held", 24: "held", 28: "held", 30: "lost", 32: "held"}
spots = {i: mark(C, *P(ts[i], 0), k, up=math.cos(2 * math.pi * 2 * ts[i]) >= 0) for i, k in kinds.items()}
cx = P(ts[14], 0)[0]; clamp(C, cx, Z(450), Z(78)); C.dot(*P(ts[14], 0), Z(12), GD)
battery(C, Z(1500), Z(150)); C.line([(Z(1664), Z(185)), (cx, Z(185)), (cx, Z(450) - Z(98))], GD, 4, 8)
t = C.finish()
title(t, W0, "One Law, Two Circuits", "A charge held against leakage by a powered supply: a memory chip does it, the grid does it, and so does every cell.")
t.text((Z(420), Z(170)), "A POWERED MEMORY CELL", font=F(19), fill=WH + (255,), anchor="mm"); t.text((Z(1810), Z(170)), "THE METHYLOME", font=F(19), fill=WH + (255,), anchor="mm")
t.text((Z(330), yt), "REG", font=F(14), fill=WH + (255,), anchor="mm"); t.text((xm, Z(450)), "1.00", font=F(20), fill=WH + (255,), anchor="mm"); t.text((cx, Z(450)), "DNMT1", font=F(14), fill=WH + (255,), anchor="mm")
t.text((Z(1582), Z(250)), f"ATP  {VS:.3f} V", font=F(14), fill=GD + (255,), anchor="mm")
for x_, y_, a, b, c_ in ((90, 670, "SUPPLY", "the battery", GD), (230, 300, "REGULATOR", "tops the charge back up", VI), (400, 670, "STORED CHARGE", "the bit", MG), (540, 670, "LEAKAGE", "drains it, always", RD), (650, 520, "METER", "on schedule", CY)):
    t.text((Z(x_), Z(y_)), a, font=F(14), fill=c_ + (255,)); t.text((Z(x_), Z(y_ + 20)), b, font=F(12), fill=SOFT)
callout(t, *spots[2], Z(1480), Z(600), "STORED BIT", "a held methyl on a CpG", MG, w=220); callout(t, *spots[30], Z(1930), Z(600), "LEAKAGE", f"heat: kT / e = {1000 * VT:.1f} mV", RD, w=230)
# center: role by role
rows = [("battery", "ATP", f"{VS:.3f} V per molecule", GD), ("regulator", "DNMT1", "2 ATP per restore", VI), ("stored charge", "methyl mark", "one bit per CpG", MG), ("leakage", "heat", f"{1000 * VT:.1f} mV of noise", RD), ("meter", "IAM's gauge", "1 = on schedule", CY)]
t.text((Z(1100), Z(220)), "SAME ROLE, PART BY PART", font=F(16), fill=WH + (255,), anchor="mm")
for k, (a, b, c, col) in enumerate(rows):
    y = 260 + k * 82; pill(t, 820, y, a, col, w=180); arr(t, 1008, y + 18, 1186, y + 18, col); pill(t, 1192, y, b, col, w=180); t.text((Z(1097), Z(y + 46)), c, font=F(12), fill=SOFT, anchor="mm")
# bottom left: the operator's gauge
box(t, 60, 760, 1000, 446, "WHAT A GRID OPERATOR WOULD CHECK", GR)
gy = Z(900); one = gauge(t, Z(120), Z(1000), gy, nominal=0.33)
t.text((one, gy + Z(38)), "normal operating range", font=F(13), fill=GR + (255,), anchor="mm"); t.text((one - Z(150), gy - Z(32)), "SOL", font=F(12), fill=GR + (255,), anchor="mm"); t.text((one + Z(150), gy - Z(32)), "SOL", font=F(12), fill=GR + (255,), anchor="mm")
y = lines(t, 100, 970, [("Nominal: 1 on the gauge.", f"{100 * eps:.3f} % of held sites out of place, set by M = {M:.2f}."),
                        ("System operating limits: from the physics.", "Like a grid's, they come from what the hold can carry, not from health statistics."),
                        ("Ceiling: equal odds.", "No hold at all: the record is a coin's worth of nothing, a blackout of the code." .replace("a coin's worth of nothing, ", ""))], gap=62)
# bottom right: brownout curve, computed
box(t, 1100, 760, 1040, 446, "BROWNOUT: WHAT A SAGGING SUPPLY DOES", GD)
gx0, gx1, gy0, gy1 = 1180, 2080, 840, 1110; vs = [L["V_LO"] + (L["V_HI"] - L["V_LO"]) * i / 60 for i in range(61)]
Ms = [v / VT for v in vs]; es = [100 * L["eps_of"](m) for m in Ms]; e0, e1 = min(es), max(es); pad = (e1 - e0) * 0.15
X = lambda v: Z(gx0 + (gx1 - gx0) * (v - vs[0]) / (vs[-1] - vs[0])); Y = lambda e: Z(gy1 - (gy1 - gy0) * (e - (e0 - pad)) / (e1 - e0 + 2 * pad))
t.line([(Z(gx0), Z(gy1)), (Z(gx1), Z(gy1))], fill=(120, 140, 180, 255), width=Z(2)); t.line([(Z(gx0), Z(gy0)), (Z(gx0), Z(gy1))], fill=(120, 140, 180, 255), width=Z(2))
t.line([(X(v), Y(e)) for v, e in zip(vs, es)], fill=GD + (255,), width=Z(4)); t.ellipse([X(VS) - Z(9), Y(100 * eps) - Z(9), X(VS) + Z(9), Y(100 * eps) + Z(9)], fill=CY + (255,), outline=WH + (255,), width=Z(2))
t.text((X(VS) + Z(14), Y(100 * eps) - Z(16)), f"the cell: {VS:.3f} V, {100 * eps:.3f} %", font=F(13), fill=CY + (255,))
for v in (vs[0], VS, vs[-1]): t.text((X(v), Z(gy1 + 16)), f"{v:.3f} V", font=F(12), fill=SOFT, anchor="mt")
for e in (e0, e1): t.text((Z(gx0 - 8), Y(e)), f"{e:.2f} %", font=F(12), fill=SOFT, anchor="rm")
t.text((Z((gx0 + gx1) / 2), Z(gy1 + 44)), "supply per ATP, across the measured range of ATP's free energy in cells", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(gx0 + 10), Z(gy0 - 8)), "held error per site", font=F(13), fill=SOFT, anchor="lb")
t.text((Z(1600), Z(1182)), "Less supply, more errors: the same physics as voltage sag on a bus.", font=F(14), fill=WH + (255,), anchor="mm")
strip(t, W0, 1250, L); t.text((Z(W0 / 2), Z(1296)), "Same role on both sides: an analogy. The numbers on the right are the cell's own, computed from IAM's Law.", font=F(14), fill=SOFT, anchor="mm")
C.save(OUT)
