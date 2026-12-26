#!/usr/bin/env python3
"""'Regulation against disturbance' (detailed edition): two status boards, one regulated and one not, and the correction packet. Law numbers from iam_neon.law() (IAMCell's equations script), never typed. Usage: make_iam_ill_regulation.py IAMCELL_CLONE OUT.png"""
import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
od = (1 - eps) / eps; Eh = math.log(od); Z = Zs; random.seed(6)

W0, H0 = 2200, 1300; C = Canvas(W0, H0, centers=((0.3, 0.5), (0.75, 0.5))); d = C.d
def board(x0, y0, red, col):
    d.rounded_rectangle([Z(x0), Z(y0), Z(x0 + 860), Z(y0 + 560)], radius=Z(18), fill=(10, 14, 30, 255), outline=col + (255,), width=Z(3)); C.g.rounded_rectangle([Z(x0), Z(y0), Z(x0 + 860), Z(y0 + 560)], radius=Z(18), fill=col + (40,))
    for k in range(45):
        i, j = k % 9, k // 9; x, y = Z(x0 + 70 + i * 90), Z(y0 + 110 + j * 92); r = k in red
        c_ = RD if r else GR; C.g.ellipse([x - Z(26), y - Z(26), x + Z(26), y + Z(26)], fill=c_ + (150,)); d.ellipse([x - Z(22), y - Z(22), x + Z(22), y + Z(22)], fill=(20, 26, 40, 255), outline=c_ + (255,), width=Z(3))
        if r: d.line([(x - Z(10), y + Z(10)), (x + Z(10), y - Z(10))], fill=c_ + (255,), width=Z(4))
        else: d.line([(x - Z(10), y), (x + Z(10), y)], fill=c_ + (255,), width=Z(4))
        if random.random() < 0.18: C.sparks(x + Z(18), y - Z(18), 3, 22)
board(80, 200, {12, 31}, GR); rnd = random.Random(8); board(1260, 200, set(rnd.sample(range(45), 22)), RD)
battery(C, Z(820), Z(880)); C.line([(Z(984), Z(915)), (Z(1100), Z(915))], GD, 4, 8); clamp(C, Z(1170), Z(915), Z(50)); C.line([(Z(1230), Z(915)), (Z(1330), Z(915))], GR, 4, 8)
d.ellipse([Z(1330), Z(893), Z(1374), Z(937)], outline=GR + (255,), width=Z(3)); d.line([(Z(1342), Z(915)), (Z(1362), Z(915))], fill=GR + (255,), width=Z(4))
t = C.finish()
title(t, W0, "Regulation Against Disturbance", "Every methyl mark is a status point under constant thermal disturbance. Holding it on schedule has a minimum regulating cost.")
t.text((Z(110), Z(222)), "REGULATED: THE CELL'S SUPPLY HOLDS THE BOARD", font=F(17), fill=GR + (255,)); t.text((Z(1290), Z(222)), "NO REGULATION: EVERY POINT DRIFTS", font=F(17), fill=RD + (255,))
t.text((Z(510), Z(800)), f"2 of 45 out of position ({100 * 2 / 45:.1f} %); the law: {100 * eps:.3f} %", font=F(15), fill=WH + (255,), anchor="mm"); t.text((Z(510), Z(826)), f"in position {od:.2f} times for every slip", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(1690), Z(800)), "about half out of position: equal odds", font=F(15), fill=WH + (255,), anchor="mm"); t.text((Z(1690), Z(826)), "the state estimator learns nothing from any point", font=F(13), fill=SOFT, anchor="mm")
t.text((Z(900), Z(915)), "ATP", font=F(14), fill=GD + (255,), anchor="mm"); t.text((Z(1170), Z(915)), "DNMT1", font=F(11), fill=WH + (255,), anchor="mm"); t.text((Z(1400), Z(915)), "point reset", font=F(14), fill=GR + (255,), anchor="lm")
t.text((Z(1100), Z(985)), "THE CORRECTION PACKET", font=F(17), fill=GD + (255,), anchor="mm")
t.text((Z(1100), Z(1015)), f"One ATP is worth M = {M:.2f} disturbances. Two of them restore one mark.", font=F(14), fill=WH + (255,), anchor="mm")
t.text((Z(1100), Z(1041)), "That spend, at that rate, is what keeps the left board green.", font=F(13), fill=SOFT, anchor="mm")
strip(t, W0, 1180, L); t.text((Z(W0 / 2), Z(1226)), "Green: on schedule. Red: out of position. Sparks: thermal kicks, landing everywhere, all the time. Boards drawn to illustrate the odds.", font=F(14), fill=SOFT, anchor="mm")
C.save(OUT)
