#!/usr/bin/env python3
"""The panel 'A memory that runs on power' (detailed edition): how IAM's Law reads the DNA, drawn in code. Every number is read from
IAMCell's equations script through iam_neon.law(), never typed. Usage: make_iam_panel_memory.py IAMCELL_CLONE OUT.png"""
import sys, math, random
from iam_neon import *
R, OUT = sys.argv[1], sys.argv[2]; L = law(R); M, eps, VS, VT, T = L["M"], L["eps"], L["V_SUP"], L["V_TH"], L["T"]
odds = (1 - eps) / eps; Eh = math.log(odds); NCPG = next((v for k, v in T.items() if "CPG" in k.upper()), None)
Z = lambda v: v * S; W0, H0 = 2000, 1300
C = Canvas(W0, H0, centers=((0.66, 0.33), (0.2, 0.85)), seed=11); g, d = C.g, C.d
# ---- the helix ----
x0, x1, yc, AMP = Z(790), Z(1930), Z(440), Z(122); P = lambda t, ph: (x0 + (x1 - x0) * t, yc + AMP * math.sin(2 * math.pi * 2.4 * t + ph))
N = 500; C.line([P(i / N, 0) for i in range(N + 1)], CY, 5, 10); C.line([P(i / N, math.pi) for i in range(N + 1)], BL, 5, 10)
rungs = [k / 36 for k in range(1, 36)]
for t in rungs: d.line([P(t, 0), P(t, math.pi)], fill=(150, 170, 230, 120), width=Z(2))
state = {}; random.seed(5)
for i, t in enumerate(rungs):
    if i % 2: continue
    state[i] = "held"
for i in (6, 20): state[i] = "lost"
state[14] = "bare"; state[28] = "loose"; REP = 24; state[REP] = "refresh"
spots = {}
for i, s in state.items():
    x, y = P(rungs[i], 0); spots[i] = (x, y); r = Z(11)
    if s in ("held",):
        sx, sy = x, y - Z(24) if math.cos(2 * math.pi * 2.4 * rungs[i]) >= 0 else y + Z(24)
        d.line([(x, y), (sx, sy)], fill=MG + (230,), width=Z(3)); C.dot(sx, sy, Z(10), MG); spots[i] = (sx, sy)
    elif s == "lost":
        d.ellipse([x - r, y - r, x + r, y + r], outline=(200, 90, 140, 230), width=Z(3)); C.sparks(x, y, 7, 46)
        fx, fy = x + Z(46), y - Z(70); C.dot(fx, fy, Z(8), MG, fill=False); d.line([(x + Z(8), y - Z(10)), (fx - Z(6), fy + Z(8))], fill=(255, 120, 220, 120), width=Z(2))
    elif s == "bare": d.ellipse([x - r, y - r, x + r, y + r], outline=WH + (230,), width=Z(3))
    elif s == "loose":
        d.ellipse([x - r, y - r, x + r, y + r], outline=MG + (230,), width=Z(3)); d.pieslice([x - r, y - r, x + r, y + r], 90, 270, fill=MG + (230,))
# heat bath: rising wavy lines under the helix
for k in range(26):
    hx = Z(820) + k * Z(43) + Z(random.uniform(-8, 8)); pts = [(hx + Z(6) * math.sin(j / 3), Z(640) - j * Z(4)) for j in range(16)]
    g.line(pts, fill=RD + (90,), width=Z(5)); d.line(pts, fill=(255, 140, 110, 110), width=Z(2))
# ---- DNMT1 refresh head: a clamp around the duplex ----
cx, cy = P(rungs[REP], 0)[0], yc; rr = Z(82)
for wdt, al in ((Z(44), 200), ):
    g.arc([cx - rr, cy - rr, cx + rr, cy + rr], 215, 505, fill=VI + (al,), width=wdt)
d.arc([cx - rr, cy - rr, cx + rr, cy + rr], 215, 505, fill=(120, 80, 230, 235), width=Z(22))
d.arc([cx - rr - Z(11), cy - rr - Z(11), cx + rr + Z(11), cy + rr + Z(11)], 215, 505, fill=(210, 180, 255, 255), width=Z(2))
d.arc([cx - rr + Z(11), cy - rr + Z(11), cx + rr - Z(11), cy + rr - Z(11)], 215, 505, fill=(210, 180, 255, 200), width=Z(2))
tx, ty = P(rungs[REP], 0); C.dot(tx, ty - Z(18), Z(13), GD); d.line([(tx, ty), (tx, ty - Z(10))], fill=GD + (255,), width=Z(3))
# ---- the supply: an ATP battery feeding SAM packets to the clamp ----
bx, by = Z(820), Z(150); d.rounded_rectangle([bx, by, bx + Z(150), by + Z(70)], radius=Z(10), outline=GD + (255,), width=Z(4))
d.rectangle([bx + Z(150), by + Z(22), bx + Z(164), by + Z(48)], fill=GD + (255,))
for k in range(4): d.rectangle([bx + Z(12) + k * Z(34), by + Z(12), bx + Z(38) + k * Z(34), by + Z(58)], fill=GD + (200 - k * 25,))
g.rounded_rectangle([bx, by, bx + Z(164), by + Z(70)], radius=Z(10), fill=GD + (110,))
cable = [(bx + Z(164), by + Z(35)), (cx - Z(40), by + Z(35)), (cx - Z(40), by + Z(110)), (cx, cy - rr - Z(18))]
C.line(cable, GD, 4, 8); pk = [(bx + Z(260), by + Z(35)), (bx + Z(400), by + Z(35)), (cx - Z(40), by + Z(80))]
for px, py in pk: d.rounded_rectangle([px - Z(24), py - Z(13), px + Z(24), py + Z(13)], radius=Z(12), fill=(60, 45, 10, 255), outline=GD + (255,), width=Z(2))
t = C.finish(); f = lambda n: font(SAN, n)
for px, py in pk: t.text((px, py), "SAM", font=f(12), fill=GD + (255,), anchor="mm")
t.text((bx + Z(82), by + Z(92)), f"ATP SUPPLY  {VS:.3f} V", font=f(15), fill=GD + (255,), anchor="mm")
t.text((cx, cy), "DNMT1", font=f(14), fill=WH + (255,), anchor="mm")
# ---- callouts ----
def call(px, py, bx_, by_, head, sub, col, w=270):
    t.line([(px, py), (bx_ + (0 if bx_ > px else Z(w)), by_ + Z(22))], fill=col + (200,), width=Z(2)); t.ellipse([px - Z(5), py - Z(5), px + Z(5), py + Z(5)], fill=col + (255,))
    t.rounded_rectangle([bx_, by_, bx_ + Z(w), by_ + Z(64)], radius=Z(10), fill=(10, 14, 34, 225), outline=col + (230,), width=Z(2))
    t.text((bx_ + Z(14), by_ + Z(10)), head, font=f(15), fill=col + (255,)); t.text((bx_ + Z(14), by_ + Z(34)), sub, font=f(12), fill=SOFT)
hx, hy = spots[2]; call(hx, hy, Z(800), Z(250), "HELD MARK  (stored bit)", f"5mC on a CpG, {Eh:.2f} kT = {1000 * Eh * VT:.1f} mV deep", MG)
lx, ly = spots[6]; call(lx, ly + Z(8), Z(800), Z(560), "LOST MARK", "a thermal kick knocked the methyl off", RD)
call(cx + rr * .7, cy - rr * .7, Z(1560), Z(130), "REFRESH HEAD: DNMT1", "puts the methyl back; copies it at division", VI, w=330)
call(cx - Z(40), by + Z(70), Z(1240), Z(88), "POWER FEED", "one SAM per restore = 2 ATP = " + f"{2 * VS:.2f} V", GD, w=290)
bx2, by2 = spots[14]; call(bx2, by2, Z(1250), Z(600), "BARE SITE", "unmethylated by design: a 0 bit", WH)
ox, oy = spots[28]; call(ox, oy, Z(1600), Z(600), "LOOSE SITE (field: in a PMD)", "not kept by the refresh; it drifts", MG, w=300)
t.text((Z(1180), Z(705)), f"THE HEAT BATH: kT / e = {1000 * VT:.1f} mV at {T['T_CELL']:.0f} K, kicking every bit, all the time", font=f(14), fill=(255, 150, 120, 255), anchor="mm")
# ---- title and the reading ----
for k, (s_, c_) in enumerate((("A MEMORY", WH), ("THAT RUNS", WH), ("ON POWER", CY))): t.text((Z(70), Z(50) + k * Z(70)), s_, font=font(SER, 64), fill=c_ + (255,))
t.line([(Z(70), Z(270)), Z(700) and (Z(700), Z(270))], fill=CY + (160,), width=Z(2)); t.text((Z(70), Z(286)), "HOW IAM'S LAW READS THE DNA", font=f(20), fill=CY + (255,))
pts = [("1  Like DRAM, the methylome is volatile memory.", "Each methylated CpG is a stored bit. Heat discharges it; DNMT1 refreshes it."),
       (f"2  Supply voltage: {VS:.3f} V per ATP.", "The free energy of ATP hydrolysis per unit charge, dG / F."),
       (f"3  Noise voltage: {1000 * VT:.1f} mV at {T['T_CELL']:.0f} K.", "The thermal voltage kT / e that every stored bit stands above."),
       (f"4  Supply over noise: M = {M:.2f}.", "This one ratio sets the hold. Nothing is fitted to biological data."),
       ("5  The refresh sets the error rate.", f"At 2 ATP per restore, {100 * eps:.3f} % of sites sit out of place: 1 on the gauge.")]
y = Z(330)
for a, b in pts: t.text((Z(70), y), a, font=f(18), fill=WH + (255,)); t.text((Z(92), y + Z(25)), b, font=f(14), fill=SOFT); y += Z(62)
# ---- three detail boxes ----
def box(x, y, w, h, title, col):
    t.rounded_rectangle([Z(x), Z(y), Z(x + w), Z(y + h)], radius=Z(14), fill=(8, 12, 30, 200), outline=col + (200,), width=Z(2)); t.text((Z(x + 18), Z(y + 14)), title, font=f(16), fill=col + (255,))
bt = 770; box(60, bt, 600, 330, "KEPT VERSUS LOST, AT 1", GR)
n = round(odds)
for k in range(n + 1):
    xx, yy = Z(84 + (k % 11) * 50), Z(bt + 60 + (k // 11) * 58); c_ = RD if k == n else GR
    t.rounded_rectangle([xx, yy, xx + Z(38), yy + Z(42)], radius=Z(6), outline=c_ + (255,), width=Z(3)); t.line([(xx + Z(10), yy + Z(21)), (xx + Z(28), yy + Z(21))] if k < n else [(xx + Z(10), yy + Z(32)), (xx + Z(28), yy + Z(10))], fill=c_ + (255,), width=Z(3))
t.text((Z(84), Z(bt + 250)), f"{odds:.2f} marks held in place for every one out of place", font=f(16), fill=WH + (255,))
t.text((Z(84), Z(bt + 276)), f"held error {100 * eps:.3f} % per site; hold = ln of those odds = {Eh:.2f} kT", font=f(13), fill=SOFT)
t.text((Z(84), Z(bt + 298)), "the same odds a ramped capacitor charge gives at x = 2M", font=f(13), fill=SOFT)
box(700, bt, 600, 330, "THE POWER BUDGET, IN VOLTS", GD)
bars = [("thermal noise floor", VT, RD), ("hold on each mark", Eh * VT, VI), ("one ATP", VS, GD), ("one restore (2 ATP)", 2 * VS, MG)]; xb0, xb1 = 900, 1240
for k, (lab, v, c_) in enumerate(bars):
    yy = Z(bt + 70 + k * 58); t.text((Z(888), yy + Z(14)), lab, font=f(13), fill=c_ + (255,), anchor="rm")
    t.rounded_rectangle([Z(xb0), yy, Z(xb0) + max(Z(8), (Z(xb1) - Z(xb0)) * v / (2 * VS)), yy + Z(28)], radius=Z(5), fill=c_ + (230,))
    t.text((Z(xb0) + max(Z(8), (Z(xb1) - Z(xb0)) * v / (2 * VS)) + Z(8), yy + Z(14)), (f"{1000 * v:.1f} mV" if v < 0.2 else f"{v:.3f} V"), font=f(13), fill=WH + (255,), anchor="lm")
t.text((Z(724), Z(bt + 306)), f"{100 * Eh / M:.1f} % of each ATP ends up as hold; the rest pays the restore work", font=f(13), fill=SOFT)
box(1340, bt, 600, 330, "THE GAUGE", CY)
gy = Z(bt + 150); one = gauge(t, Z(1380), Z(1900), gy, nominal=0.33)
t.text((one, gy + Z(40)), "normal operating range", font=f(13), fill=GR + (255,), anchor="mm")
t.text((Z(1380), gy + Z(76)), "left of 1: more fidelity", font=f(13), fill=CY + (255,)); t.text((Z(1900), gy + Z(76)), "right of 1: less fidelity", font=f(13), fill=RD + (255,), anchor="ra")
t.text((Z(1362), Z(bt + 270)), "Green bars: system operating limits, set by the physics", font=f(13), fill=SOFT)
t.text((Z(1362), Z(bt + 292)), "of the hold, not by health. Ceiling: equal odds, no hold.", font=f(13), fill=SOFT)
# ---- the numbers strip ----
nums = [f"M = {M:.2f}", f"held error {100 * eps:.3f} %", f"odds {odds:.2f} : 1", f"hold {Eh:.2f} kT = {Eh / math.log(2):.2f} bits"] + ([f"{NCPG / 1e6:.1f} million CpGs"] if NCPG else []) + ["nothing fitted"]
t.text((Z(W0 / 2), Z(1150)), "     |     ".join(nums), font=f(17), fill=CY + (255,), anchor="mm")
t.text((Z(W0 / 2), Z(1190)), "DRAM keeps its bits by spending charge on refresh. A cell keeps its methylation by spending ATP on DNMT1. IAM's Law sets the price.", font=f(14), fill=SOFT, anchor="mm")
C.save(OUT)
