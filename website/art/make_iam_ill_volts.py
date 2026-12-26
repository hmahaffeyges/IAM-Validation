#!/usr/bin/env python3
"""'The cell's grid in volts' (detailed edition): a voltage ladder, the hold over the noise, and where each ATP goes. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_volts.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

W0, H0 = 2200, 1300; C = Canvas(W0, H0, centers=((0.3, 0.5), (0.75, 0.4))); d = C.d
lx, ly0, ly1 = 260, 1080, 230; V = lambda v: Z(ly0 - (ly0 - ly1) * v / 1.2)
C.line([(Z(lx), V(0)), (Z(lx), V(1.2))], CY, 4, 8)
for k in range(13): vv = k * 0.1; d.line([(Z(lx - 12), V(vv)), (Z(lx + 12), V(vv))], fill=(150, 170, 230, 200), width=Z(2))
lv = [(VT, "THERMAL NOISE", RD), (Eh * VT, "HOLD ON EACH MARK", VI), (VS, "ONE ATP", GD), (2 * VS, "ONE RESTORE (2 ATP)", MG)]
for v, nm, col in lv: C.line([(Z(lx), V(v)), (Z(lx + 120), V(v))], col, 4, 8); C.dot(Z(lx), V(v), Z(9), col)
battery(C, Z(lx + 140) - Z(0), V(VS) - Z(35), w=110, h=70); battery(C, Z(lx + 140), V(2 * VS) - Z(35), w=110, h=70, col=MG); battery(C, Z(lx + 270), V(2 * VS) - Z(35), w=110, h=70, col=MG)
# scope: the held mark riding above the noise
sx0, sx1, sy = 880, 2120, 520; sc = 2.2
d.rectangle([Z(sx0), Z(sy - 230), Z(sx1), Z(sy + 140)], outline=(80, 110, 160, 255), width=Z(2))
for k in range(1, 11): d.line([(Z(sx0 + k * 113), Z(sy - 230)), (Z(sx0 + k * 113), Z(sy + 140))], fill=(50, 70, 110, 120), width=Z(1))
ym = lambda mv: Z(sy + 100 - sc * mv)
d.rectangle([Z(sx0), ym(VT * 1000), Z(sx1), ym(-VT * 1000 * 0.4)], fill=(255, 96, 64, 40))
rnd = random.Random(3); pts = []; v = Eh * VT * 1000
for i in range(621): v += (Eh * VT * 1000 - v) * 0.15 + rnd.gauss(0, VT * 1000 * 0.35); pts.append((Z(sx0) + i * Z(2), ym(v)))
C.line(pts, CY, 2, 6); C.line([(Z(sx0), ym(Eh * VT * 1000)), (Z(sx1), ym(Eh * VT * 1000))], VI, 2, 4)
# donut: where each ATP goes
cx, cy, rr = Z(1680), Z(1010), Z(120); ph = Eh / M
d.pieslice([cx - rr, cy - rr, cx + rr, cy + rr], -90, -90 + 360 * ph, fill=VI + (255,)); d.pieslice([cx - rr, cy - rr, cx + rr, cy + rr], -90 + 360 * ph, 270, fill=GD + (200,)); d.ellipse([cx - Z(70), cy - Z(70), cx + Z(70), cy + Z(70)], fill=(8, 10, 24, 255))
C.g.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=GD + (60,))
t = C.finish()
title(t, W0, "The Cell's Grid in Volts", "Each energy divided by Faraday's constant: the same conversion a battery or a membrane uses.")
for k in range(13): t.text((Z(lx - 22), V(k * 0.1)), f"{k * 0.1:.1f} V", font=F(12), fill=SOFT, anchor="rm")
for v, nm, col in lv:
    xt = Z(lx + 150) if v < 0.3 else Z(lx + (400 if v > 1 else 270)); dy = Z(-18) if nm.startswith('HOLD') else (Z(30) if nm.startswith('THERMAL') else 0); t.text((xt, V(v) - Z(12) + dy), nm, font=F(16), fill=col + (255,), anchor="lm")
    t.text((xt, V(v) + Z(12) + dy), f"{1000 * v:.1f} mV" if v < 0.2 else f"{v:.3f} V", font=F(14), fill=WH + (255,), anchor="lm")
t.text((Z(lx + 195), V(VS)), "ATP", font=F(13), fill=WH + (255,), anchor="mm"); t.text((Z(lx + 195), V(2 * VS)), "ATP", font=F(13), fill=WH + (255,), anchor="mm"); t.text((Z(lx + 325), V(2 * VS)), "ATP", font=F(13), fill=WH + (255,), anchor="mm")
t.text((Z(sx0), Z(sy - 262)), "ON THE SCOPE: ONE HELD MARK (an analogy)", font=F(17), fill=CY + (255,))
t.text((Z(sx1 - 10), ym(Eh * VT * 1000) - Z(60)), f"hold level {1000 * Eh * VT:.1f} mV", font=F(13), fill=VI + (255,), anchor="rm"); t.text((Z(sx1 - 10), ym(VT * 1000) + Z(14)), f"noise band {1000 * VT:.1f} mV", font=F(13), fill=RD + (255,), anchor="rm")
t.text((Z(sx0), Z(sy + 160)), f"The mark sits {Eh:.2f} times the thermal voltage above the noise. Kicks jostle it; the refresh keeps it there.", font=F(13), fill=SOFT)
t.text((cx, cy - Z(10)), f"{100 * ph:.1f} %", font=F(26), fill=VI + (255,), anchor="mm"); t.text((cx, cy + Z(24)), "becomes hold", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(1850), Z(950)), "WHERE EACH ATP GOES", font=F(16), fill=GD + (255,)); t.text((Z(1850), Z(980)), f"{100 * ph:.1f} % ends up as hold on the mark;", font=F(14), fill=WH + (255,))
t.text((Z(1850), Z(1004)), "the rest pays the restore work.", font=F(14), fill=WH + (255,)); t.text((Z(1850), Z(1036)), "Measured in cells: 14.7 %.", font=F(14), fill=GR + (255,))
t.text((Z(880), Z(890)), "A millivolt grid, not hundreds of kilovolts, run on the same logic:", font=F(15), fill=WH + (255,)); t.text((Z(880), Z(916)), "continuous supply, losses restored as they happen, ratings and operating ranges.", font=F(14), fill=SOFT)
strip(t, W0, 1200, L); t.text((Z(W0 / 2), Z(1246)), "Volts here are energies per unit charge (dG / F, kT / e), the way electrochemistry states them.", font=F(14), fill=SOFT, anchor="mm")
C.save(OUT)
