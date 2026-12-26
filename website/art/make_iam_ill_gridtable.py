#!/usr/bin/env python3
"""'IAMCell in grid language' (detailed edition): each instrument with its grid term, a small glyph, and whether it is the same equation or an analogy. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_gridtable.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

W0, H0 = 2200, 1400; C = Canvas(W0, H0, centers=((0.5, 0.25),)); d = C.d
# a one-line diagram band
nodes = [(260, 260), (560, 220), (860, 290), (1160, 230), (1460, 280), (1760, 220), (1980, 270)]
for a, b in zip(nodes, nodes[1:]): C.line([(Z(a[0]), Z(a[1])), (Z(b[0]), Z(b[1]))], CY, 3, 6)
C.line([(Z(560), Z(220)), (Z(1160), Z(230))], BL, 2, 4)
for k, (x, y) in enumerate(nodes): d.rectangle([Z(x - 16), Z(y - 16), Z(x + 16), Z(y + 16)], fill=(14, 20, 46, 255), outline=(RD if k == 4 else GR) + (255,), width=Z(3)); C.g.rectangle([Z(x - 20), Z(y - 20), Z(x + 20), Z(y + 20)], fill=(RD if k == 4 else GR) + (120,))
rows = [("IAM's Law Sphere", "state estimator with bad-data detection", "analogy", CY), ("The Globe", "one-line diagram with alarms by substation", "analogy", BL),
        ("The Deconvolver", "system composition: which units are online", "analogy", GD), ("Maintenance error rate", "loss accounting against each bus's own expected losses", "analogy", RD),
        ("Islands meter", "meter calibration on a dead bus", "analogy", GR), ("Clock sites", "breaker operation counters", "analogy", VI),
        ("Alarm", "bad-data test: residual over metering noise", "analogy", RD), ("Power-factor reading", "cos of the angle between the sample's state and the law's", "analogy", GD),
        ("Fidelity", "power factor squared", "analogy", MG), ("Held error from M", "a controlled close: ramped RC charge", "same equation", GD),
        ("Normal operating range", "system operating limits set by the physics", "analogy", GR)]
y0 = 420; rh = 70
for k, (a, b, rel, col) in enumerate(rows):
    y = Z(y0 + k * rh + 30); x = Z(150); C.dot(x, y, Z(12), col)
t = C.finish()
title(t, W0, "IAMCell in Grid Language", "What each instrument does, said the way a power system operator would say it.")
t.text((Z(1460), Z(316)), "alarm", font=F(12), fill=RD + (255,), anchor="mt"); t.text((Z(W0 / 2), Z(352)), "The Globe reads the genome the way a one-line diagram reads the grid: every block a substation, alarms where the hold slips.", font=F(14), fill=SOFT, anchor="mm")
t.rounded_rectangle([Z(90), Z(y0 - 40), Z(2110), Z(y0 + len(rows) * rh + 30)], radius=Z(16), outline=CY + (200,), width=Z(3))
for x, h in ((200, "IN IAMCell".replace("IN IAMCell", "In IAMCell")), (780, "In grid language"), (1820, "Relation")): t.text((Z(x), Z(y0 - 20)), h, font=F(16), fill=CY + (255,))
for k, (a, b, rel, col) in enumerate(rows):
    y = Z(y0 + k * rh + 30); t.text((Z(200), y), a, font=F(18), fill=WH + (255,), anchor="lm"); t.text((Z(780), y), b, font=F(16), fill=SOFT, anchor="lm")
    c2 = GD if rel == "same equation" else GR; t.rounded_rectangle([Z(1800), y - Z(16), Z(1800) + Z(190), y + Z(16)], radius=Z(16), outline=c2 + (255,), width=Z(2), fill=(14, 22, 40, 255)); t.text((Z(1895), y), rel, font=F(14), fill=c2 + (255,), anchor="mm")
    if k < len(rows) - 1: t.line([(Z(120), y + Z(35)), (Z(2080), y + Z(35))], fill=(60, 80, 130, 120), width=S)
t.text((Z(W0 / 2), Z(1260)), "Same equation: the identical mathematics. Analogy: the same role, not the same equation.", font=F(16), fill=WH + (255,), anchor="mm")
strip(t, W0, 1320, L); C.save(OUT)
