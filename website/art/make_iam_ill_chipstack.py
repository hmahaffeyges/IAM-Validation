#!/usr/bin/env python3
"""'A cell is a programmable chip' (detailed edition): genome, pattern, tags, hardware, and the law as the hardware test. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_chipstack.py IAMCELL_CLONE OUT.png"""
import sys, math, random
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs

W0, H0 = 2200, 1380; C = Canvas(W0, H0, centers=((0.32, 0.45),), seed=12); d = C.d; random.seed(2)
def slab(y, col, h=110, x0=140, x1=980, sk=90, th=14):
    top = [(Z(x0 + sk), Z(y)), (Z(x1 + sk), Z(y)), (Z(x1), Z(y + h)), (Z(x0), Z(y + h))]
    C.g.polygon(top, fill=col + (60,)); d.polygon(top, fill=(10, 14, 34, 235), outline=col + (255,), width=Z(3))
    d.polygon([(Z(x0), Z(y + h)), (Z(x1), Z(y + h)), (Z(x1), Z(y + h + th)), (Z(x0), Z(y + h + th))], fill=col + (150,)); d.polygon([(Z(x1), Z(y + h)), (Z(x1 + sk), Z(y)), (Z(x1 + sk), Z(y + th)), (Z(x1), Z(y + h + th))], fill=col + (110,))
    return lambda u, v: (Z(x0 + sk * (1 - v) + (x1 - x0) * u), Z(y + h * v))
ys = [170, 420, 670, 920]
L1 = slab(ys[0], CY); L2 = slab(ys[1], MG); L3 = slab(ys[2], GD); L4 = slab(ys[3], VI)
for y in ys[:-1]:
    for xx in (140, 1070): d.line([(Z(xx), Z(y + 124)), (Z(xx), Z(y + 250))], fill=(150, 170, 230, 70), width=Z(2))
seq = "ACGTCGGATCCGCGTTAGCGCAATCGATCG"
for r_ in range(4):
    for k in range(30):
        u, v = 0.04 + k * 0.031, 0.18 + r_ * 0.2; x, y = L1(u, v)
        if r_ == 1 and 6 <= k <= 13 or r_ == 2 and 18 <= k <= 26: d.rectangle([x - Z(9), y - Z(9), x + Z(9), y + Z(9)], fill=(30, 90, 110, 255))
for r_ in range(5):
    for k in range(44):
        u, v = 0.03 + k * 0.022, 0.14 + r_ * 0.18; x, y = L2(u, v); isl = 16 <= k <= 26
        if isl: d.ellipse([x - Z(4), y - Z(4), x + Z(4), y + Z(4)], outline=WH + (200,), width=Z(2))
        elif random.random() < 0.85: C.dot(x, y, Z(4), MG)
        else: d.ellipse([x - Z(4), y - Z(4), x + Z(4), y + Z(4)], outline=MG + (200,), width=Z(2))
x, y = L2(0.47, 0.9); x2, _ = L2(0.62, 0.9)
for k, kind in enumerate(("held", "bare", "loose")): mark(C, *L3(0.22 + 0.27 * k, 0.55), kind, r=Z(18), up=False) if kind != "held" else C.dot(*L3(0.22, 0.55), Z(18), MG)
pts = [L4(0.04 + 0.9 * i / 200, 0.5 + 0.25 * math.sin(i / 9)) for i in range(201)]; C.line(pts, CY, 2, 6)
for i in range(10, 200, 22): C.dot(*pts[i], Z(11), GD)
cx, cy = pts[121]; clamp(C, cx, cy, Z(34)); C.sparks(*pts[65], 5, 34)
t = C.finish()
title(t, W0, "A Cell Is a Programmable Chip", "Same silicon, different configuration, different machine. Same genome, different methylation pattern, different cell.")
for k, gene in enumerate(("gene A", "gene B")): x, y = L1(0.27 + 0.36 * k, 0.4 + 0.2 * k); t.text((x, y - Z(16)), gene, font=F(12), fill=CY + (255,), anchor="mm")
for r_ in range(4):
    for k in range(30): x, y = L1(0.04 + k * 0.031, 0.18 + r_ * 0.2); t.text((x, y), seq[(k + 7 * r_) % 30], font=F(11), fill=CY + (220,), anchor="mm")
x, y = L2(0.47, 1.0); t.text((x + Z(20), y - Z(4)), "CpG island: kept bare", font=F(12), fill=WH + (255,), anchor="mt")
for k, s_ in enumerate(("held", "bare", "loose")): x, y = L3(0.22 + 0.27 * k, 0.55); t.text((x + Z(30), y), s_, font=F(15), fill=WH + (255,), anchor="lm")
t.text((cx, cy), "D1", font=F(11), fill=WH + (255,), anchor="mm")
rows = [(CY, "THE GENOME", "the program library", "FLASH / ROM: every program the chip could run", "about 3.1 billion base pairs, copied whole at each division; the same in nearly every cell"),
        (MG, "THE METHYLATION PATTERN", "the configuration code", "BITSTREAM: which circuits this chip runs", "about 28 million CpGs, each on or off; islands at gene starts kept bare"),
        (GD, "EACH METHYL TAG", "one memory bit", "SRAM CELL: one stored state", "held (methylated), bare (unmethylated), or loose (in a partially methylated domain, PMD)"),
        (VI, "CHROMATIN AND ITS ENZYMES", "the hardware", "SILICON AND POWER: what holds the state", "nucleosomes, DNMT1 to refresh, DNMT3 to write, TET to erase, ATP to pay")]
for k, (col, h, a, chip_, cell) in enumerate(rows):
    y = ys[k] + 2; t.text((Z(1150), Z(y)), h, font=F(19), fill=col + (255,)); t.text((Z(1150), Z(y + 28)), a, font=F(15), fill=WH + (255,))
    t.text((Z(1150), Z(y + 58)), "chip:", font=F(13), fill=col + (255,)); t.text((Z(1200), Z(y + 58)), chip_, font=F(13), fill=SOFT)
    t.text((Z(1150), Z(y + 80)), "cell:", font=F(13), fill=col + (255,)); t.text((Z(1200), Z(y + 80)), cell, font=F(13), fill=SOFT)
box(t, 1140, 1070, 1000, 200, "IAM'S LAW: THE HARDWARE TEST", CY)
t.text((Z(1164), Z(1112)), f"Supply {VS:.3f} V per ATP over noise {1000 * VT:.1f} mV: M = {M:.2f}. The test result: {100 * eps:.3f} % held error per site.", font=F(14), fill=WH + (255,))
t.text((Z(1164), Z(1140)), "Tested: how faithfully the hardware holds its configuration, against physics.", font=F(13), fill=GR + (255,))
t.text((Z(1164), Z(1164)), "Not tested: what the program does. IAMCell reads fidelity, not which genes matter.", font=F(13), fill=RD + (255,))
one = gauge(t, Z(1200), Z(2080), Z(1236), nominal=0.33, labels=False)
for xx, s_ in ((Z(1200), "floor"), (one, "1"), (Z(2080), "ceiling")): t.text((xx, Z(1258)), s_, font=F(12), fill=SOFT, anchor="mt")
t.text((Z(560), Z(1140)), "Every layer below the genome is what IAMCell reads.", font=F(15), fill=WH + (255,), anchor="mm")
strip(t, W0, 1320, L, extra=("28.2 million CpGs",))
C.save(OUT)
