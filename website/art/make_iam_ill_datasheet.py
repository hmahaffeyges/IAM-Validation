#!/usr/bin/env python3
"""'Datasheet: the human methylome' (detailed edition): the methylome as a memory chip, pin map and parameter table; each row says its basis. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_datasheet.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

import IAMCell_equations as E; LW = E.law()
N_CPG = 28217448                                  # hg19 CpG reference count (the atlas's CpG dictionary)
kT = T["K_B"] * T["T_CELL"]; H = lambda p: -p * math.log2(p) - (1 - p) * math.log2(1 - p); pos = 4 * N_CPG; floor = LW["FLOOR"]
rows = [("STORAGE", None, None, None, None), ("CpG sites per genome copy", "N", f"{N_CPG:,}", "sites", "counted (hg19)"),
        ("Bit positions per cell (2 strands, 2 copies)", "4N", f"{pos / 1e6:.1f} million  ({pos / 8 / 1e6:.1f} MB)", "bits", "counted"),
        ("POWER", None, None, None, None), ("Supply voltage, one ATP", "dG / F", f"{VS:.3f}", "V", "measured input"),
        (f"Thermal noise voltage at {T['T_CELL']:.0f} K", "kT / e", f"{1000 * VT:.1f}", "mV", "established"),
        ("Supply over noise", "M", f"{M:.2f}  ({M / math.log(2):.1f} bits' worth)", "", "derived"), ("Refresh cost per restore", "", "2 ATP (one SAM)", "", "derived"),
        ("Price of one bit (Landauer)", "kT ln 2", f"{kT * math.log(2):.2e}", "J", "established"), ("HOLD", None, None, None, None),
        ("Hold energy per held site", "E_hold", f"{LW['E_HOLD']:.2f} kT  ({LW['E_HOLD'] / math.log(2):.2f} bits)", "", "derived"),
        ("Bit error rate at nominal (1)", "eps", f"{100 * LW['EPS_LAW']:.3f} %", "per site", "derived"), ("Disorder at nominal", "H(eps)", f"{H(LW['EPS_LAW']):.3f}", "bits per site", "derived"),
        ("LIMITS", None, None, None, None), ("Floor: least error one ATP allows", "1/(1+e^M)", f"{floor:.1e}  ({H(floor):.1e} bits)", "per site", "derived"),
        ("Ceiling: equal odds", "", "0.5  (1 bit)", "per site", "derived"), ("Normal operating range", "", "around 1, set by the physics", "", "SOL at each edge")]
W0, H0 = 2300, 1300; C = Canvas(W0, H0, centers=((0.17, 0.45), (0.65, 0.5))); d = C.d
bx0, by0, bx1, by1 = Z(290), Z(330), Z(610), Z(1010)
C.g.rounded_rectangle([bx0, by0, bx1, by1], radius=Z(16), fill=CY + (70,)); d.rounded_rectangle([bx0, by0, bx1, by1], radius=Z(16), fill=(16, 20, 40, 255), outline=CY + (255,), width=Z(3))
d.pieslice([Z(420), by0 - Z(30), Z(480), by0 + Z(30)], 0, 180, fill=(6, 8, 18, 255)); d.arc([Z(420), by0 - Z(30), Z(480), by0 + Z(30)], 0, 180, fill=CY + (255,), width=Z(3))
pinsL = [("VDD", f"ATP supply, {VS:.3f} V", GD), ("TEMP", f"{T['T_CELL']:.0f} K, sets the noise", RD), ("CLK", "the cell cycle: copy and refresh", BL), ("DATA", "28.2 million CpGs", MG), ("GND", "the heat bath, kT", RD)]
pinsR = [("REFRESH", "DNMT1 + UHRF1", VI), ("WRITE", "DNMT3A / 3B", MG), ("ERASE", "TET1-3", CY), ("SUPPLY", "SAM, 2 ATP per restore", GD), ("STATUS", "the gauge: 1 = nominal", GR)]
PY = [400 + k * 130 for k in range(5)]
for k, y in enumerate(PY):
    for side, pins in ((-1, pinsL), (1, pinsR)):
        xa = bx0 if side < 0 else bx1; xb = xa + side * Z(60); col = pins[k][2]
        C.line([(xa, Z(y)), (xb, Z(y))], col, 6, 8); d.rectangle([min(xa, xb) + (Z(30) if side > 0 else 0), Z(y - 9), max(xa, xb) - (0 if side > 0 else Z(30)), Z(y + 9)], fill=(200, 210, 230, 255))
for i in range(6):
    for j in range(14): d.rectangle([Z(340 + 38 * i), Z(420 + 40 * j), Z(364 + 38 * i), Z(444 + 40 * j)], outline=(MG if (i * 7 + j * 3) % 11 else WH) + (180,), width=Z(2))
t = C.finish()
t.text((Z(W0 / 2), Z(56)), "Datasheet: The Human Methylome", font=font(SER, 60), fill=WH + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(114)), "Read as a memory chip: storage, power, hold and limits. Every value is computed from IAM's Law and the hg19 CpG count.", font=F(19), fill=CY + (255,), anchor="mm")
t.text((Z(450), Z(260)), "METHYLOME", font=F(22), fill=WH + (255,), anchor="mm"); t.text((Z(450), Z(290)), "volatile memory, human, 310 K", font=F(13), fill=SOFT, anchor="mm")
for k, y in enumerate(PY):
    a, b, c_ = pinsL[k]; t.text((bx0 - Z(70), Z(y - 10)), a, font=F(15), fill=c_ + (255,), anchor="rm"); t.text((bx0 - Z(70), Z(y + 12)), b, font=F(11), fill=SOFT, anchor="rm")
    a, b, c_ = pinsR[k]; t.text((bx1 + Z(70), Z(y - 10)), a, font=F(15), fill=c_ + (255,), anchor="lm"); t.text((bx1 + Z(70), Z(y + 12)), b, font=F(11), fill=SOFT, anchor="lm")
t.text((Z(450), Z(1070)), "PIN MAP (an analogy)", font=F(15), fill=CY + (255,), anchor="mm"); t.text((Z(450), Z(1094)), "what drives the memory, and what reads it", font=F(12), fill=SOFT, anchor="mm")
X = [Z(900), Z(1470), Z(1630), Z(2010), Z(2115)]; y = Z(240)
t.rounded_rectangle([Z(870), Z(180), Z(2260), Z(1130)], Z(16), outline=CY + (200,), width=Z(3), fill=(8, 14, 32, 230))
for x, h in zip(X, ("PARAMETER", "SYMBOL", "VALUE", "UNIT", "BASIS")): t.text((x, Z(200)), h, font=F(15), fill=CY + (255,))
t.line([(Z(880), Z(224)), (Z(2250), Z(224))], fill=CY + (160,), width=Z(2))
cols = {"STORAGE": MG, "POWER": GD, "HOLD": VI, "LIMITS": RD}
for r_ in rows:
    if r_[1] is None: y += Z(12); t.text((X[0], y), r_[0], font=F(17), fill=cols[r_[0]] + (255,)); y += Z(32); continue
    for x, v, f_, c in zip(X, r_, (16, 15, 16, 15, 14), (WH, SOFT[:3], WH, SOFT[:3], GR)): t.text((x, y), v, font=F(f_), fill=c + (255,))
    t.line([(X[0], y + Z(28)), (Z(2230), y + Z(28))], fill=(60, 80, 130, 120), width=S); y += Z(40)
t.text((Z(W0 / 2), Z(1200)), "Basis: counted from the genome; measured input (ATP in cells); established physical constants; derived from those by IAM's Law, nothing fitted.", font=F(15), fill=SOFT, anchor="mm")
strip(t, W0, 1250, L)
C.save(OUT)
