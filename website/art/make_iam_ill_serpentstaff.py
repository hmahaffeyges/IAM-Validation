#!/usr/bin/env python3
"""'The twisting pair': Ningishzida's serpent staff (Gudea's vase, about 2100 BCE), Moses with the bronze serpent (engraving by J. Hall, 1793,
after Benjamin West) and the methylated DNA double helix. Law numbers from iam_neon.law(). Usage: make_iam_ill_serpentstaff.py IAMCELL_CLONE OUT.png"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); Z = Zs; HERE = os.path.dirname(os.path.abspath(__file__))
W0, H0 = 2400, 1360; C = Canvas(W0, H0, centers=((0.2, 0.5), (0.5, 0.5), (0.82, 0.5)), seed=19); d = C.d
cx, y0, y1, amp = Z(1990), Z(220), Z(1000), Z(110)
Pt = lambda t, ph: (cx + amp * math.sin(2 * math.pi * 3.0 * t + ph), y0 + (y1 - y0) * t)
C.line([Pt(i / 400, 0) for i in range(401)], CY, 5, 10); C.line([Pt(i / 400, math.pi) for i in range(401)], BL, 5, 10)
for k in range(1, 44):
    t = k / 44; a, b = Pt(t, 0), Pt(t, math.pi); d.line([a, b], fill=(150, 170, 230, 120), width=Z(2))
    if k % 3 == 0:
        s = 1 if math.cos(2 * math.pi * 3.0 * t) >= 0 else -1; d.line([a, (a[0] + s * Z(24), a[1])], fill=MG + (230,), width=Z(3)); C.dot(a[0] + s * Z(34), a[1], Z(9), MG)
qx, qy = Pt(22 / 44, 0); clamp(C, qx, qy, Z(54))
t = C.finish()
def panel(name, xc, h):
    im = Image.open(os.path.join(HERE, "photos", name)).convert("RGB"); hh = Z(h); ww = int(im.width * hh / im.height); im = im.resize((ww, hh), Image.LANCZOS)
    px, py = Z(xc) - ww // 2, Z(205); t.rounded_rectangle([px - Z(14), py - Z(14), px + ww + Z(14), py + hh + Z(14)], radius=Z(14), outline=GD + (230,), width=Z(3)); C.img.paste(im, (px, py))
panel("photo_gudea_ningishzida.jpg", 400, 810); panel("photo_moses_brazen_serpent.jpg", 1190, 810)
t.text((Z(W0 / 2), Z(62)), "The Twisting Pair", font=font(SER, 62), fill=WH + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(122)), "A coil around an upright, carried across four thousand years of human history. Now we can measure what it holds.", font=F(19), fill=CY + (255,), anchor="mm")
for xc, h, a, b, col in ((400, "MESOPOTAMIA, ABOUT 2100 BCE", "Ningishzida's staff: two serpents around a rod,", "on the libation vase of Gudea of Lagash", GD),
                         (1190, "THE EXODUS", "Moses and the bronze serpent raised on a pole", "(Numbers 21), engraving after Benjamin West", GD),
                         (1990, "TODAY", "the methylated double helix: two strands around an axis,", "each methyl mark a bit kept alive with ATP", MG)):
    t.text((Z(xc), Z(1070)), h, font=F(18), fill=col + (255,), anchor="mm"); t.text((Z(xc), Z(1100)), a, font=F(14), fill=SOFT, anchor="mm"); t.text((Z(xc), Z(1122)), b, font=F(14), fill=SOFT, anchor="mm")
t.text((qx + Z(150), qy), "DNMT1", font=F(12), fill=WH + (255,), anchor="lm")
t.text((Z(W0 / 2), Z(1196)), f"IAM's Law reads the helix on the right: M = {L['M']:.2f}, held error {100 * L['eps']:.3f} % per site, nothing fitted.", font=F(17), fill=CY + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(1250)), "Vase drawing: Ernest de Sarzec (1832-1901), public domain, via Wikimedia Commons. Moses: engraving by J. Hall, 1793, after B. West; Wellcome Collection, Public Domain Mark.", font=F(13), fill=SOFT, anchor="mm")
C.save(OUT)
