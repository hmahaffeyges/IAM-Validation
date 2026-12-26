#!/usr/bin/env python3
"""'One program, many machines' (detailed edition): one genome, many cell types, each by its own pattern, and the mixture in blood. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_samegenome.py IAMCELL_CLONE OUT.png"""
import sys, math, random
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs

W0, H0 = 2200, 1360; C = Canvas(W0, H0, centers=((0.5, 0.3),), seed=8); d = C.d; random.seed(4)
gx, gy = Z(1100), Z(250)
for k in range(5): d.ellipse([gx - Z(70 - 10 * k), gy - Z(70 - 10 * k), gx + Z(70 - 10 * k), gy + Z(70 - 10 * k)], outline=CY + (255 - 30 * k,), width=Z(3))
C.g.ellipse([gx - Z(80), gy - Z(80), gx + Z(80), gy + Z(80)], fill=CY + (90,)); C.dot(gx, gy, Z(12), CY)
cells = [("NEURON", VI), ("LIVER CELL", GD), ("MUSCLE", RD), ("T CELL", GR), ("NEUTROPHIL", MG), ("SKIN CELL", BL)]
XC = [200 + k * 360 for k in range(6)]; YC = 560; pats = []
for k, (nm, col) in enumerate(cells):
    x, y = Z(XC[k]), Z(YC); C.line([(gx, gy + Z(80)), (x, y - Z(90))], col, 2, 6)
    if nm == "NEURON":
        for a in range(7): an = a / 7 * 2 * math.pi; C.line([(x + Z(30) * math.cos(an), y + Z(30) * math.sin(an)), (x + Z(85) * math.cos(an + .2), y + Z(70) * math.sin(an + .2))], col, 3, 6)
    if nm == "MUSCLE": C.g.ellipse([x - Z(120), y - Z(36), x + Z(120), y + Z(36)], fill=col + (120,)); d.ellipse([x - Z(120), y - Z(36), x + Z(120), y + Z(36)], fill=(60, 20, 20, 230), outline=col + (255,), width=Z(3)); [d.line([(x + Z(j), y - Z(30)), (x + Z(j), y + Z(30))], fill=col + (120,), width=Z(2)) for j in range(-100, 101, 14)]
    elif nm == "LIVER CELL": hx = [(x + Z(70) * math.cos(a / 6 * 2 * math.pi), y + Z(70) * math.sin(a / 6 * 2 * math.pi)) for a in range(6)]; C.g.polygon(hx, fill=col + (110,)); d.polygon(hx, fill=(60, 45, 10, 230), outline=col + (255,))
    else:
        r = Z(52 if nm in ("T CELL",) else 64); C.g.ellipse([x - r, y - r, x + r, y + r], fill=col + (110,)); d.ellipse([x - r, y - r, x + r, y + r], fill=(20, 22, 50, 230), outline=col + (255,), width=Z(3))
    if nm == "NEUTROPHIL":
        for a in range(3): d.ellipse([x - Z(34) + a * Z(24), y - Z(18) + (a % 2) * Z(12), x - Z(10) + a * Z(24), y + Z(6) + (a % 2) * Z(12)], fill=col + (230,))
    elif nm != "MUSCLE": d.ellipse([x - Z(24), y - Z(24), x + Z(24), y + Z(24)], fill=col + (220,))
    rnd = random.Random(k * 7 + 3); p = [("held" if rnd.random() < .7 else ("bare" if rnd.random() < .6 else "loose")) for _ in range(12)]; pats.append(p)
    for j, kind in enumerate(p):
        px, py = x - Z(132) + j * Z(24), y + Z(140)
        if kind == "held": C.dot(px, py, Z(7), MG)
        else: mark(C, px, py, kind, r=Z(7))
# blood: fragments to the Deconvolver to shares
share = [0.04, 0.08, 0.03, 0.12, 0.6, 0.13]
for k, (nm, col) in enumerate(cells):
    for j in range(int(2 + 14 * share[k])):
        x, y = Z(160 + random.uniform(0, 760)), Z(960 + random.uniform(0, 210)); C.line([(x, y), (x + Z(46), y)], col, 4, 6)
C.line([(Z(950), Z(1065)), (Z(1080), Z(1065))], CY, 4, 8)
d.rounded_rectangle([Z(1090), Z(1000), Z(1360), Z(1130)], radius=Z(16), fill=(14, 20, 46, 255), outline=CY + (255,), width=Z(3)); C.g.rounded_rectangle([Z(1090), Z(1000), Z(1360), Z(1130)], radius=Z(16), fill=CY + (90,))
C.line([(Z(1370), Z(1065)), (Z(1460), Z(1065))], CY, 4, 8); x = Z(1470)
for k, (nm, col) in enumerate(cells): w_ = Z(640) * share[k]; d.rectangle([x, Z(1030), x + w_, Z(1100)], fill=col + (230,)); x += w_
t = C.finish()
title(t, W0, "One Program, Many Machines", "Every cell carries the same genome. The methylation pattern decides which machine it becomes, and IAMCell can tell them apart.")
t.text((gx, gy), "", font=F(12)); t.text((gx + Z(110), gy - Z(12)), "ONE GENOME", font=F(18), fill=CY + (255,), anchor="lm"); t.text((gx + Z(110), gy + Z(16)), "the same 3.1 billion base pairs in every cell", font=F(14), fill=SOFT, anchor="lm")
for k, (nm, col) in enumerate(cells): t.text((Z(XC[k]), Z(YC + 100)), nm, font=F(16), fill=col + (255,), anchor="mm")
t.text((Z(1100), Z(YC + 180)), "each cell type keeps its own pattern of held, bare and loose sites: its configuration", font=F(15), fill=WH + (255,), anchor="mm")
t.text((Z(1100), Z(YC + 206)), "like one FPGA loaded with six different bitstreams", font=F(13), fill=SOFT, anchor="mm")
t.rounded_rectangle([Z(60), Z(880), Z(2140), Z(1210)], radius=Z(14), outline=CY + (200,), width=Z(2)); t.text((Z(80), Z(896)), "IN THE BLOOD: A MIXTURE OF ALL OF THEM", font=F(17), fill=CY + (255,))
t.text((Z(540), Z(1190)), "cfDNA pieces from many cells, each still carrying its pattern", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(1225), Z(1050)), "THE", font=F(13), fill=CY + (255,), anchor="mm"); t.text((Z(1225), Z(1076)), "DECONVOLVER", font=F(16), fill=WH + (255,), anchor="mm")
t.text((Z(1790), Z(1012)), "which cells sent them, and how much", font=F(14), fill=WH + (255,), anchor="mm"); t.text((Z(1790), Z(1124)), "then the law reads how well each of those cells held its code", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(1790), Z(1160)), "shares drawn for illustration, not data", font=F(12), fill=SOFT, anchor="mm")
strip(t, W0, 1270, L, extra=("28.2 million CpGs",)); t.text((Z(W0 / 2), Z(1314)), "The patterns above are drawn to show the idea; real cell types differ at thousands of sites.", font=F(14), fill=SOFT, anchor="mm")
C.save(OUT)
