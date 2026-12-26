#!/usr/bin/env python3
"""'The hardware test' (detailed edition): error per site against supply voltage, with the test conditions and result. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_hardwaretest.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

W0, H0 = 2200, 1300; C = Canvas(W0, H0, centers=((0.35, 0.45),)); d = C.d
gx0, gx1, gy0, gy1 = 150, 1380, 200, 1020; v0, v1 = 0.30, 0.70; e0, e1 = -12, 0
X = lambda v: Z(gx0 + (gx1 - gx0) * (v - v0) / (v1 - v0)); Y = lambda e: Z(gy1 - (gy1 - gy0) * (math.log10(e) - e0) / (e1 - e0))
d.rectangle([X(L["V_LO"]), Z(gy0), X(L["V_HI"]), Z(gy1)], fill=(40, 140, 90, 50))
for k in range(e0, e1 + 1, 2): d.line([(Z(gx0), Y(10 ** k)), (Z(gx1), Y(10 ** k))], fill=(60, 80, 130, 90), width=Z(1))
vs = [v0 + (v1 - v0) * i / 300 for i in range(301)]
C.line([(X(v), Y(1 / (1 + math.exp(v / VT)))) for v in vs], CY, 4, 8); C.line([(X(v), Y(L["eps_of"](v / VT))) for v in vs], MG, 4, 8)
C.line([(Z(gx0), Y(0.5)), (Z(gx1), Y(0.5))], RD, 3, 6); C.line([(X(VS), Z(gy0)), (X(VS), Z(gy1))], GD, 2, 4)
C.dot(X(VS), Y(eps), Z(11), MG); C.dot(X(VS), Y(1 / (1 + math.exp(M))), Z(10), CY)
t = C.finish()
title(t, W0, "The Hardware Test", f"Error rate against supply voltage, computed from IAM's Law at {T['T_CELL']:.0f} K. Noise is fixed by temperature. Nothing is fitted.")
t.line([(Z(gx0), Z(gy1)), (Z(gx1), Z(gy1))], fill=(140, 160, 200, 255), width=Z(2)); t.line([(Z(gx0), Z(gy0)), (Z(gx0), Z(gy1))], fill=(140, 160, 200, 255), width=Z(2))
for k in range(e0, e1 + 1, 2): t.text((Z(gx0 - 10), Y(10 ** k)), ("1" if k == 0 else f"1e{k}"), font=F(13), fill=SOFT, anchor="rm")
for v in (0.3, 0.4, 0.5, 0.6, 0.7): t.text((X(v), Z(gy1 + 14)), f"{v:.1f} V", font=F(13), fill=SOFT, anchor="mt")
t.text((Z((gx0 + gx1) / 2), Z(gy1 + 46)), "supply voltage: ATP free energy per unit charge, dG / F", font=F(15), fill=WH + (255,), anchor="mm"); t.text((Z(gx0), Z(gy0 - 14)), "error per site (log scale)", font=F(14), fill=WH + (255,), anchor="lb")
callout(t, X(VS), Y(eps), Z(400), Z(300), "OPERATING POINT", [f"{VS:.3f} V: held error {100 * eps:.3f} %", "1 on the gauge"], MG, w=270, h=82)
callout(t, X(VS), Y(1 / (1 + math.exp(M))), Z(820), Z(820), "THE FLOOR", [f"1 / (1 + e^M) = {1 / (1 + math.exp(M)):.1e}", "the least error one ATP allows"], CY, w=300, h=82)
callout(t, X(0.36), Y(0.5), Z(220), Z(560), "THE CEILING", ["equal odds, 0.5: no hold at all"], RD, w=280)
callout(t, X(L["V_HI"]) - Z(4), Z(gy0 + 60), Z(1050), Z(240), "MEASURED ATP IN CELLS", [f"{L['V_LO']:.3f} to {L['V_HI']:.3f} V: the test band"], GR, w=300)
box(t, 1460, 180, 680, 250, "TEST CONDITIONS", GD)
lines(t, 1484, 228, [(f"Temperature {T['T_CELL']:.0f} K", f"noise kT / e = {1000 * VT:.1f} mV"), (f"Supply {VS:.3f} V per ATP", "from the measured free energy of ATP"), ("Refresh: 2 ATP per restore", "one SAM per methyl put back")], gap=60)
box(t, 1460, 460, 680, 250, "RESULT", MG)
lines(t, 1484, 508, [(f"M = supply / noise = {M:.2f}", "the one number that sets everything"), (f"Held error {100 * eps:.3f} % per site", f"{od:.2f} restores kept for each one lost"), (f"Hold {Eh:.2f} kT = {1000 * Eh * VT:.1f} mV", "how deep each held mark sits above the noise")], gap=60)
box(t, 1460, 740, 680, 280, "HOW TO READ IT", CY)
lines(t, 1484, 788, [("Pink line: what the cell actually holds", "with its refresh, at each supply voltage"), ("Cyan line: the floor", "perfect use of one ATP; nothing can beat it"),
                     ("Red line: the ceiling", "where the record carries nothing"), ("Green band: where real cells run", "")], gap=56)
strip(t, W0, 1160, L); t.text((Z(W0 / 2), Z(1210)), "A chip's datasheet gives its bit error rate at a stated supply and temperature. IAM's Law gives the methylome's.", font=F(15), fill=SOFT, anchor="mm")
C.save(OUT)
