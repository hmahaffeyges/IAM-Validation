#!/usr/bin/env python3
"""'IAM's universe': a zoom from the cell to a single CpG, with what IAMCell reads at each scale. Law numbers from iam_neon.law().
Usage: make_iam_ill_universe.py IAMCELL_CLONE OUT.png"""
import sys, math, random
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
Z = lambda v: v * S; W0, H0 = 2400, 1460; C = Canvas(W0, H0, centers=((0.5, 0.36),), seed=21); g, d = C.g, C.d; random.seed(3)
RL, YC = 160, 470; XS = [215, 597, 979, 1361, 1743, 2125]
def ring(k, col): x = Z(XS[k]); C.line([(x + Z(RL) * math.cos(a / 90 * math.pi), Z(YC) + Z(RL) * math.sin(a / 90 * math.pi)) for a in range(181)], col, 3, 8)
def zoom(k, mx, my, mr):   # from a marker in lens k to lens k+1
    nx = Z(XS[k + 1]); d.ellipse([mx - mr, my - mr, mx + mr, my + mr], outline=WH + (220,), width=Z(2))
    for s in (-1, 1): d.line([(mx, my + s * mr), (nx - Z(RL) * 0.5, Z(YC) + s * Z(RL) * 0.86)], fill=(150, 200, 255, 70), width=Z(2))
cx = lambda k: Z(XS[k]); cy = Z(YC)
# 1 the cell: membrane, nucleus, mitochondria
x = cx(0); g.ellipse([x - Z(135), cy - Z(110), x + Z(135), cy + Z(110)], fill=CY + (40,)); d.ellipse([x - Z(135), cy - Z(110), x + Z(135), cy + Z(110)], outline=CY + (230,), width=Z(4))
nx_, ny_ = x - Z(20), cy; g.ellipse([nx_ - Z(55), ny_ - Z(55), nx_ + Z(55), ny_ + Z(55)], fill=VI + (120,)); d.ellipse([nx_ - Z(55), ny_ - Z(55), nx_ + Z(55), ny_ + Z(55)], fill=(60, 40, 120, 230), outline=VI + (255,), width=Z(3))
d.ellipse([nx_ - Z(14), ny_ - Z(18), nx_ + Z(10), ny_ + Z(4)], fill=(150, 110, 240, 255))
for mx, my, a in ((x + Z(75), cy - Z(55), 20), (x + Z(85), cy + Z(40), -30), (x - Z(85), cy + Z(68), 10), (x + Z(20), cy + Z(80), 0)):
    w_, h_ = Z(34), Z(14); pts = [(mx + w_ * math.cos(t / 20 * math.pi) * math.cos(math.radians(a)) - h_ * math.sin(t / 20 * math.pi) * math.sin(math.radians(a)), my + w_ * math.cos(t / 20 * math.pi) * math.sin(math.radians(a)) + h_ * math.sin(t / 20 * math.pi) * math.cos(math.radians(a))) for t in range(41)]
    g.polygon(pts, fill=GD + (150,)); d.polygon(pts, fill=(90, 65, 10, 255), outline=GD + (255,)); zz = [(mx + Z(-22 + 6 * j), my + Z(5 if j % 2 else -5)) for j in range(8)]; d.line(zz, fill=GD + (255,), width=Z(2))
ring(0, CY); zoom(0, nx_, ny_, Z(56))
# 2 nucleus with chromosomes
x = cx(1); g.ellipse([x - Z(140), cy - Z(140), x + Z(140), cy + Z(140)], fill=VI + (60,)); d.ellipse([x - Z(140), cy - Z(140), x + Z(140), cy + Z(140)], fill=(28, 20, 60, 220), outline=VI + (255,), width=Z(3))
cols = [MG, CY, GD, GR, BL, RD, VI]; pos = []
for k in range(23):
    while True:
        px, py = x + Z(random.uniform(-105, 105)), cy + Z(random.uniform(-105, 105))
        if (px - x) ** 2 + (py - cy) ** 2 < Z(108) ** 2 and all((px - a) ** 2 + (py - b) ** 2 > Z(34) ** 2 for a, b in pos): break
    pos.append((px, py)); c_ = cols[k % 7]; ln = Z(random.uniform(14, 24)); an = random.uniform(0, math.pi)
    for s in (-0.35, 0.35):
        dx, dy = ln * math.cos(an + s), ln * math.sin(an + s); g.line([(px - dx, py - dy), (px + dx, py + dy)], fill=c_ + (200,), width=Z(10)); d.line([(px - dx, py - dy), (px + dx, py + dy)], fill=c_ + (255,), width=Z(6))
ring(1, VI); zoom(1, *pos[3], Z(24))
# 3 chromatin: closed (packed beads) to open (spread beads)
x = cx(2); pts = []; beads = []
for i in range(200):
    t = i / 199; xx = x - Z(135) + Z(270) * t; amp = Z(55) * (1 - t) + Z(30) * t; fr = 9 - 5 * t; yy = cy + amp * math.sin(fr * 2 * math.pi * t); pts.append((xx, yy))
C.line(pts, CY, 2, 6)
for j in range(0, 200, 7 if True else 1):
    t = j / 199; step = int(7 + 14 * t)
for j in [int(199 * (u / 30) ** 1.6) for u in range(31)]:
    bx_, by_ = pts[j]; beads.append((bx_, by_)); C.dot(bx_, by_, Z(10), GD)
ring(2, GD); zoom(2, *beads[18], Z(16))
d.text((x - Z(110), cy + Z(110)), "closed", font=font(SAN, 12), fill=SOFT); d.text((x + Z(70), cy + Z(110)), "open", font=font(SAN, 12), fill=SOFT)
# 4 nucleosome: histone core with DNA wrapped, linker out
x = cx(3)
for k, c_ in enumerate(((120, 80, 230), (150, 100, 240), (120, 80, 230), (150, 100, 240))):
    yy = cy - Z(36) + k * Z(24); g.ellipse([x - Z(60), yy - Z(18), x + Z(60), yy + Z(18)], fill=VI + (90,)); d.ellipse([x - Z(60), yy - Z(18), x + Z(60), yy + Z(18)], fill=c_ + (255,), outline=(210, 180, 255, 255), width=Z(2))
wrap = [(x + Z(78) * math.cos(a), cy + Z(26) * math.sin(a) - Z(34) + Z(68) * (a / (2 * math.pi * 1.65))) for a in [i / 200 * 2 * math.pi * 1.65 for i in range(201)]]
C.line([(x - Z(140), cy - Z(60))] + wrap[:1], CY, 4, 8); C.line(wrap, CY, 4, 8); C.line([wrap[-1], (x + Z(140), cy + Z(70))], CY, 4, 8)
ring(3, BL); zoom(3, x + Z(115), cy + Z(58), Z(16))
# 5 the region map: open sea, shelf, shore, island, shore, shelf, open sea
x = cx(4); y0 = cy + Z(10); x_0, x_1 = x - Z(140), x + Z(140); C.line([(x_0, y0), (x_1, y0)], CY, 3, 6)
zones = [(-140, -95, 6, "held"), (-95, -62, 10, "held"), (-62, -30, 16, "loose"), (-30, 30, 30, "bare"), (30, 62, 16, "loose"), (62, 95, 10, "held"), (95, 140, 6, "held")]
for a, b, n, st in zones:
    for k in range(n):
        px = x + Z(a + (b - a) * (k + random.random() * 0.6) / n); c_ = MG if st == "held" else (WH if st == "bare" else MG)
        if st == "held": C.dot(px, y0 - Z(16), Z(4), MG); d.line([(px, y0), (px, y0 - Z(12))], fill=MG + (255,), width=Z(2))
        elif st == "bare": d.line([(px, y0 - Z(4)), (px, y0 - Z(22))], fill=WH + (220,), width=Z(2))
        else:
            if random.random() < 0.5: C.dot(px, y0 - Z(16), Z(4), MG); d.line([(px, y0), (px, y0 - Z(12))], fill=MG + (255,), width=Z(2))
            else: d.line([(px, y0 - Z(4)), (px, y0 - Z(22))], fill=WH + (200,), width=Z(2))
d.rounded_rectangle([x - Z(30), y0 - Z(34), x + Z(30), y0 + Z(6)], radius=Z(6), outline=GR + (255,), width=Z(2))
C.line([(x - Z(10), y0 + Z(26)), (x + Z(70), y0 + Z(26))], GR, 3, 6); d.polygon([(x + Z(70), y0 + Z(20)), (x + Z(82), y0 + Z(26)), (x + Z(70), y0 + Z(32))], fill=GR + (255,))
ring(4, GR); zoom(4, x + Z(-48), y0 - Z(14), Z(14))
# 6 one CpG, both strands
x = cx(5); a_, b_ = x - Z(70), x + Z(70); ya, yb = cy - Z(44), cy + Z(44)
C.line([(x - Z(140), ya), (x + Z(140), ya)], CY, 4, 8); C.line([(x - Z(140), yb), (x + Z(140), yb)], BL, 4, 8)
for xx in (a_, b_): d.line([(xx, ya), (xx, yb)], fill=(150, 170, 230, 200), width=Z(3))
for xx, top, bot in ((a_, "C", "G"), (b_, "G", "C")):
    for yy, ch in ((ya, top), (yb, bot)):
        d.ellipse([xx - Z(22), yy - Z(22), xx + Z(22), yy + Z(22)], fill=(14, 20, 46, 255), outline=WH + (255,), width=Z(3))
for xx, yy, s in ((a_, ya, -1), (b_, yb, 1)): d.line([(xx, yy + s * Z(22)), (xx, yy + s * Z(52))], fill=MG + (255,), width=Z(3)); C.dot(xx, yy + s * Z(66), Z(15), MG)
C.sparks(x + Z(10), cy + Z(8), 5, 34)
ring(5, MG)
t = C.finish(); f = lambda n: font(SAN, n)
for xx, top, bot in ((a_, "C", "G"), (b_, "G", "C")):
    for yy, ch in ((ya, top), (yb, bot)): t.text((xx, yy), ch, font=f(18), fill=WH + (255,), anchor="mm")
for xx, yy in ((a_, ya - Z(66)), (b_, yb + Z(66))): t.text((xx, yy), "CH3", font=f(10), fill=WH + (255,), anchor="mm")
t.text((x - Z(140), ya - Z(14)), "5'", font=f(12), fill=SOFT); t.text((x + Z(126), yb + Z(4)), "5'", font=f(12), fill=SOFT)
x = cx(4)
for lab, xx in (("sea", -118), ("shore", -46), ("ISLAND", 0), ("shore", 46), ("sea", 118)): t.text((x + Z(xx), y0 + Z(56 if lab != "ISLAND" else -50)), lab, font=f(12 if lab != "ISLAND" else 13), fill=(GR if lab == "ISLAND" else SOFT) + ((255,) if lab == "ISLAND" else ()), anchor="mm")
t.text((x + Z(30), y0 + Z(42)), "gene start", font=f(11), fill=GR + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(52)), "IAM's Universe", font=font(SER, 62), fill=WH + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(112)), "From the cell down to one CpG: everything IAM's Law reads, and what IAMCell measures at each scale", font=f(20), fill=CY + (255,), anchor="mm")
heads = [("THE CELL", CY, ["The power plant. Mitochondria make", f"ATP: the supply, {VS:.3f} V each."], "IAMCell reads: which cells (the Deconvolver)"),
         ("NUCLEUS & CHROMOSOMES", VI, ["The drive. 46 chromosomes, about", "3.1 billion base pairs in each set."], "IAMCell reads: the whole methylome"),
         ("CHROMATIN", GD, ["The hardware. Closed chromatin packs", "and hides; open chromatin is in use."], "IAMCell reads: blocks on the Globe"),
         ("NUCLEOSOME", BL, ["147 base pairs wrapped on 8 histones.", "Cut around it, DNA leaves in ~167 bp pieces."], "IAMCell reads: cfDNA fragments in blood"),
         ("ISLANDS, SHORES, SEA", GR, ["Islands at gene starts stay bare; the", "open sea stays held; shores sit between."], "IAMCell reads: the islands meter"),
         ("ONE CpG", MG, ["C then G, on both strands. One methyl", "per strand: the bit. Heat kicks it."], "IAMCell reads: held, bare or loose")]
for k, (h, c_, lines_, rd) in enumerate(heads):
    xx = Z(XS[k]); t.text((xx, Z(YC + 196)), h, font=f(17), fill=c_ + (255,), anchor="mm")
    for j, ln_ in enumerate(lines_): t.text((xx, Z(YC + 224 + 22 * j)), ln_, font=f(13), fill=SOFT, anchor="mm")
    t.rounded_rectangle([xx - Z(170), Z(YC + 276), xx + Z(170), Z(YC + 306)], radius=Z(15), outline=c_ + (180,), width=Z(2)); t.text((xx, Z(YC + 291)), rd, font=f(13), fill=WH + (255,), anchor="mm")
def box(x, y, w, h, title, col):
    t.rounded_rectangle([Z(x), Z(y), Z(x + w), Z(y + h)], radius=Z(14), fill=(8, 12, 30, 210), outline=col + (200,), width=Z(2)); t.text((Z(x + 20), Z(y + 16)), title, font=f(18), fill=col + (255,))
by0 = 830; box(60, by0, 900, 520, "THE CAST: WHO WRITES, KEEPS AND ERASES THE BITS", GD)
def pill(x, y, txt, col, w=150):
    t.rounded_rectangle([Z(x), Z(y), Z(x + w), Z(y + 36)], radius=Z(18), fill=col + (40,), outline=col + (255,), width=Z(2)); t.text((Z(x + w / 2), Z(y + 18)), txt, font=f(14), fill=WH + (255,), anchor="mm")
def arr(x0, y0, x1, y1, col):
    t.line([(Z(x0), Z(y0)), (Z(x1), Z(y1))], fill=col + (230,), width=Z(3)); a = math.atan2(y1 - y0, x1 - x0)
    t.polygon([(Z(x1), Z(y1)), (Z(x1 - 12 * math.cos(a - .4)), Z(y1 - 12 * math.sin(a - .4))), (Z(x1 - 12 * math.cos(a + .4)), Z(y1 - 12 * math.sin(a + .4)))], fill=col + (230,))
yy = by0 + 80; pill(90, yy, "mitochondria", GD); arr(240, yy + 18, 280, yy + 18, GD); pill(282, yy, "ATP", GD, 90); arr(372, yy + 18, 412, yy + 18, GD)
pill(414, yy, "MAT + methionine", GD, 190); arr(604, yy + 18, 644, yy + 18, GD); pill(646, yy, "SAM: methyl donor", GD, 200)
t.text((Z(90), Z(yy + 52)), f"The supply chain. IAM prices one restore at 2 ATP ({2 * VS:.2f} V).", font=f(13), fill=SOFT)
yy = by0 + 170; pill(90, yy, "DNMT1", VI, 120); t.text((Z(226), Z(yy + 8)), "the keeper: rides behind the copy fork with UHRF1 and puts the methyl back", font=f(14), fill=WH + (255,)); t.text((Z(226), Z(yy + 30)), "on the new strand wherever the old strand still has one. The refresh IAM's Law prices.", font=f(13), fill=SOFT)
yy = by0 + 250; pill(90, yy, "DNMT3A / 3B", MG, 120); t.text((Z(226), Z(yy + 8)), "the writers: put new methyls where none were, as cells take on their identity.", font=f(14), fill=WH + (255,)); t.text((Z(226), Z(yy + 30)), "They lay down the configuration; DNMT1 keeps it.", font=f(13), fill=SOFT)
yy = by0 + 330; pill(90, yy, "TET1-3", CY, 120); t.text((Z(226), Z(yy + 8)), "the erasers: oxidize 5mC to 5hmC, 5fC and 5caC; base repair then restores a bare C.", font=f(14), fill=WH + (255,)); t.text((Z(226), Z(yy + 30)), "Deliberate clearing, distinct from loss by heat.", font=f(13), fill=SOFT)
yy = by0 + 410; pill(90, yy, "the heat bath", RD, 120); t.text((Z(226), Z(yy + 8)), f"kT at {T['T_CELL']:.0f} K = {1000 * VT:.1f} mV of noise on every bit, all the time.", font=f(14), fill=WH + (255,)); t.text((Z(226), Z(yy + 30)), f"Supply over noise is M = {M:.2f}. That ratio alone sets how well the bits hold.", font=f(13), fill=SOFT)
box(990, by0, 680, 520, "THE THREE STATES IAM READS", MG)
st = [("HELD", MG, "methylated, and kept that way", "most of the open sea; the default of the genome"),
      ("BARE", WH, "unmethylated, and kept clear", "CpG islands at active gene starts"),
      ("LOOSE", MG, "not kept by the refresh: drifts", "partially methylated domains (PMDs), as the field calls them; they spread in tumors")]
for k, (h, c_, a, b) in enumerate(st):
    yy = Z(by0 + 80 + k * 118); xx = Z(1030); r = Z(22)
    if h == "HELD": t.ellipse([xx, yy, xx + 2 * r, yy + 2 * r], fill=c_ + (255,), outline=WH + (255,), width=Z(2))
    elif h == "BARE": t.ellipse([xx, yy, xx + 2 * r, yy + 2 * r], outline=c_ + (255,), width=Z(3))
    else: t.ellipse([xx, yy, xx + 2 * r, yy + 2 * r], outline=c_ + (255,), width=Z(3)); t.pieslice([xx, yy, xx + 2 * r, yy + 2 * r], 90, 270, fill=c_ + (255,))
    t.text((xx + Z(64), yy + Z(2)), h, font=f(18), fill=c_ + (255,)); t.text((xx + Z(150), yy + Z(4)), a, font=f(15), fill=WH + (255,)); t.text((xx + Z(64), yy + Z(30)), "where: " + b, font=f(13), fill=SOFT)
t.text((Z(1030), Z(by0 + 440)), f"The law sets how well a held mark holds: {100 * eps:.3f} % out of place, 1 on the gauge.", font=f(14), fill=WH + (255,))
t.text((Z(1030), Z(by0 + 466)), "The floor, the hold and the ceiling all come from M. Nothing is fitted.", font=f(13), fill=SOFT)
box(1700, by0, 640, 520, "AND IN THE BLOOD", CY)
for k in range(7):
    xx, yy = Z(1760 + (k % 4) * 140 + (60 if k >= 4 else 0)), Z(by0 + 100 + (k // 4) * 90); c_ = [CY, GD, MG, GR, VI, BL, RD][k]
    t.line([(xx, yy), (xx + Z(90), yy)], fill=c_ + (255,), width=Z(5))
    for j in range(5): t.ellipse([xx + Z(8 + 18 * j) - Z(3), yy - Z(9), xx + Z(8 + 18 * j) + Z(3), yy - Z(3)], fill=MG + (255,) if (j + k) % 3 else WH + (90,))
t.text((Z(1730), Z(by0 + 300)), "Dying cells shed DNA into the blood, cut", font=f(15), fill=WH + (255,)); t.text((Z(1730), Z(by0 + 324)), "around nucleosomes into short pieces.", font=f(15), fill=WH + (255,))
t.text((Z(1730), Z(by0 + 360)), "Each piece keeps its cell's methyl pattern.", font=f(14), fill=SOFT)
t.text((Z(1730), Z(by0 + 384)), "The Deconvolver reads which cells sent them;", font=f(14), fill=SOFT)
t.text((Z(1730), Z(by0 + 408)), "the law reads how well each cell held its code.", font=f(14), fill=SOFT)
t.text((Z(1730), Z(by0 + 452)), "cell-free DNA (cfDNA): IAMCell's first priority", font=f(14), fill=CY + (255,))
t.text((Z(W0 / 2), Z(1410)), f"28.2 million CpGs, one law: M = {M:.2f}, held error {100 * eps:.3f} %, measured against physics, not against controls.", font=f(16), fill=CY + (255,), anchor="mm")
C.save(OUT)
