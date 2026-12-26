#!/usr/bin/env python3
"""'A controlled close' (detailed edition): the kept-to-lost function of a ramped RC charge, the same equation the law uses at x = 2M. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_controlledclose.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

W0, H0 = 2200, 1300; C = Canvas(W0, H0, centers=((0.25, 0.45), (0.7, 0.45))); d = C.d
odds = lambda x: (x / 2) / (1 - (1 - math.exp(-x)) / x)
def circuit(x0, y0, ramp, col):
    C.line([(Z(x0), Z(y0)), (Z(x0 + 380), Z(y0))], col, 3, 6); C.line([(Z(x0), Z(y0 + 200)), (Z(x0 + 380), Z(y0 + 200))], col, 3, 6)
    C.line([(Z(x0), Z(y0)), (Z(x0), Z(y0 + 70))], col, 3, 6); C.line([(Z(x0), Z(y0 + 130)), (Z(x0), Z(y0 + 200))], col, 3, 6)
    if ramp: C.d.ellipse([Z(x0 - 30), Z(y0 + 70), Z(x0 + 30), Z(y0 + 130)], fill=(10, 14, 30, 255), outline=GD + (255,), width=Z(3)); C.line([(Z(x0 - 18), Z(y0 + 116)), (Z(x0 + 18), Z(y0 + 84))], GD, 3, 4)
    else:
        for k, w_ in enumerate((60, 34, 60, 34)): C.line([(Z(x0) - Z(w_ / 2), Z(y0 + 76 + 14 * k)), (Z(x0) + Z(w_ / 2), Z(y0 + 76 + 14 * k))], GD, 4, 6)
    sx = x0 + 110; C.line([(Z(sx), Z(y0)), (Z(sx + 40), Z(y0 - 26))], WH, 3, 4)
    zz = [(Z(x0 + 200), Z(y0))] + [(Z(x0 + 214 + 12 * k), Z(y0 + (14 if k % 2 else -14))) for k in range(6)] + [(Z(x0 + 290), Z(y0))]; C.line(zz, RD, 3, 6)
    C.line([(Z(x0 + 380), Z(y0)), (Z(x0 + 380), Z(y0 + 86))], MG, 3, 6); C.line([(Z(x0 + 380), Z(y0 + 114)), (Z(x0 + 380), Z(y0 + 200))], MG, 3, 6)
    C.line([(Z(x0 + 340), Z(y0 + 86)), (Z(x0 + 420), Z(y0 + 86))], MG, 5, 8); C.line([(Z(x0 + 340), Z(y0 + 114)), (Z(x0 + 420), Z(y0 + 114))], MG, 5, 8)
    if not ramp: C.sparks(Z(x0 + 250), Z(y0), 9, 50)
circuit(130, 260, False, CY); circuit(130, 700, True, CY)
gx0, gx1, gy0, gy1 = 820, 2120, 220, 940; X = lambda x: Z(gx0 + (gx1 - gx0) * (math.log10(x) + 1) / 3); Y = lambda o: Z(gy1 - (gy1 - gy0) * math.log10(o) / math.log10(60))
for o in (1, 2, 5, 10, 20, 50): d.line([(Z(gx0), Y(o)), (Z(gx1), Y(o))], fill=(60, 80, 130, 90), width=Z(1))
xs = [10 ** (-1 + 3 * i / 400) for i in range(401)]; C.line([(X(x), Y(odds(x))) for x in xs], MG, 4, 10)
C.dot(X(0.1), Y(odds(0.1)), Z(10), RD); C.dot(X(2 * M), Y(odds(2 * M)), Z(12), GD)
t = C.finish()
title(t, W0, "A Controlled Close", "The same kept-to-lost function as charging a capacitor through a resistor: a sudden close burns half, a slow ramp keeps almost all.")
t.text((Z(130), Z(215)), "SUDDEN CLOSE", font=F(17), fill=RD + (255,)); t.text((Z(130), Z(490)), "switch straight onto the capacitor: half the energy burns in the resistor", font=F(13), fill=SOFT)
t.text((Z(130), Z(655)), "RAMPED CLOSE", font=F(17), fill=GR + (255,)); t.text((Z(130), Z(930)), "raise the supply slowly: almost nothing burns, almost all is kept", font=F(13), fill=SOFT)
for y0 in (260, 700): t.text((Z(345), Z(y0 - 26)), "R", font=F(14), fill=RD + (255,), anchor="mm"); t.text((Z(560), Z(y0 + 100)), "C", font=F(14), fill=MG + (255,), anchor="lm")
t.line([(Z(gx0), Z(gy1)), (Z(gx1), Z(gy1))], fill=(140, 160, 200, 255), width=Z(2)); t.line([(Z(gx0), Z(gy0)), (Z(gx0), Z(gy1))], fill=(140, 160, 200, 255), width=Z(2))
for o in (1, 2, 5, 10, 20, 50): t.text((Z(gx0 - 10), Y(o)), str(o), font=F(13), fill=SOFT, anchor="rm")
for x in (0.1, 1, 10, 100): t.text((X(x), Z(gy1 + 14)), str(x), font=F(13), fill=SOFT, anchor="mt")
t.text((Z((gx0 + gx1) / 2), Z(gy1 + 46)), "how slowly the close happens, x (ramp time over RC; for the cell, drive spread over the close, in kT)", font=F(14), fill=WH + (255,), anchor="mm")
t.text((Z(gx0), Z(gy0 - 14)), "kept per lost", font=F(14), fill=WH + (255,), anchor="lb")
callout(t, X(0.1), Y(odds(0.1)), Z(900), Z(780), "SUDDEN: KEEPS HALF", ["1 kept for 1 lost"], RD, w=250)
callout(t, X(2 * M), Y(odds(2 * M)), Z(1420), Z(280), f"THE CELL: x = 2M = {2 * M:.1f}", [f"{odds(2 * M):.2f} restores kept per loss", f"held error {100 / (1 + odds(2 * M)):.3f} % per site"], GD, w=320, h=82)
box(t, 820, 1030, 1300, 120, "SAME EQUATION, NOT AN ANALOGY", GD)
t.text((Z(844), Z(1078)), "kept / lost = (x / 2) / (1 - (1 - e^-x) / x).  For a capacitor it counts energy kept; for the cell it counts restores kept per loss.", font=F(14), fill=WH + (255,))
t.text((Z(844), Z(1104)), "Every grid operator knows why you ramp a large load on slowly. The cell does the same.", font=F(13), fill=SOFT)
strip(t, W0, 1210, L); C.save(OUT)
