#!/usr/bin/env python3
"""Within-person readings on IAM's Law: the derived person share 1/6 put to work (work item P7, 2026-12-10).

WHAT THE 1/6 IS. The operating range around the reference point 1 has two parts: the sample's own metering error and the person-to-person
width W (measured once, by role: SD_PERSON_LN_HELD on the held side, SD_PERSON_LND_BARE on the unmethylated side). The law module's
PERSON_SHARE = 1/6 (derived: half a settled record times the pump's third, the dyad; F699) says that one sixth of W^2 is an offset the person
carries across ALL their cell types, and five sixths belong to each cell type and library on its own.

WHAT IT CHANGES, AND WHAT IT DOES NOT. A single reading against 1 keeps the full width (OPERATING_HALFWIDTH): across people the whole W applies.
No reading's distance from 1 moves. Where a person is compared with THEMSELF, their sixth appears on both sides and cancels:
  1. within one sample: each cell found in plasma against the person's OTHER cells (an organ against the person's own blood cells);
     half-width WITHIN_PERSON_HALFWIDTH(se, W, K) with K the number of other cells;
  2. between two samples of one person (a later draw against an earlier one): the same function with K = 1.
And the sixth gives a new check: if all of a sample's cells move together by more than the person's sixth allows
(SHARED_OFFSET_HALFWIDTH(se, W, K) around 1 for the mean of K cells), the cause is shared by the whole sample: the laboratory or handling,
or a whole-person state; it is not one organ.

WHY THIS WAY. Without the 1/6, a within-person comparison either used the full W twice (too wide: an organ's real departure could hide in
the person's own offset) or no person term at all (too narrow). Measured numbers: at a metering error of 0.011 the two-sample range narrows
by about 8 %; at 0.005 by about 9 %; at 0.040 by about 4 % (the person term matters most on deep samples).

Each cell's reading is its per-cell score from stage_percell_law (held: A_cell, the maintenance error rate against the law; unmethylated:
B_cell), read in ln. Plain combination of K independent cells by simple means; every half-width is k = 2 (GUM)."""
import math, json, sys
import stage_law_constants as LC

def _ln_reading(row, side):
    r = (row or {}).get(side) or {}
    if r.get("status") != "OK": return None
    v, se = (r.get("A_cell"), r.get("A_se")) if side == "held" else (r.get("B_cell"), r.get("B_se"))
    if v is None or se is None or not v or v <= 0: return None
    return math.log(v), float(se) / float(v)

def within_sample(each_cell):
    """each_cell: the per-cell record (bundle key each_cell, status OK). Returns, per side, each cell against the person's other cells and the
    shared-offset check."""
    if not isinstance(each_cell, dict) or each_cell.get("status") != "OK":
        return dict(status="NOT_RUN", reason="no per-cell scores in this sample")
    out = dict(status="OK", person_share=LC.PERSON_SHARE,
               rule="each cell against the mean of the person's other cells in this sample; the person's sixth cancels (WITHIN_PERSON_HALFWIDTH, k = 2)")
    for side, W in (("held", LC.SD_PERSON_LN_HELD), ("bare", LC.SD_PERSON_LND_BARE)):
        R = {c: _ln_reading(row, side) for c, row in (each_cell.get("cells") or {}).items()}
        R = {c: v for c, v in R.items() if v is not None}
        if len(R) < 2:
            out[side] = dict(status="NOT_ASSESSABLE", cells=len(R), reason="fewer than two cells with a score on this side: there is no 'own other cells' to compare with"); continue
        cells = {}
        for c, (x, se) in R.items():
            oth = [v for k, v in R.items() if k != c]; K = len(oth)
            m = sum(v[0] for v in oth) / K; se_m = math.sqrt(sum(v[1] ** 2 for v in oth)) / K
            d = x - m; hw = float(LC.WITHIN_PERSON_HALFWIDTH(math.hypot(se, se_m), W, K))
            hw_full = 2 * math.sqrt(se ** 2 + se_m ** 2 + W ** 2 * (1 + 1 / K))   # the same comparison without the 1/6 (the person's offset not cancelled)
            cells[c] = dict(ln_vs_own_cells=round(d, 4), half_width=round(hw, 4), half_width_without_person_share=round(hw_full, 4),
                            state=("departs above the person's own cells" if d > hw else "departs below the person's own cells" if d < -hw else "with the person's own cells"),
                            others=K)
        K = len(R); mean = sum(v[0] for v in R.values()) / K; se_mean = math.sqrt(sum(v[1] ** 2 for v in R.values())) / K
        hw0 = float(LC.SHARED_OFFSET_HALFWIDTH(se_mean, W, K))
        out[side] = dict(status="OK", width_used=W, cells=cells,
                         shared_offset=dict(ln_mean_of_cells=round(mean, 4), half_width=round(hw0, 4), cells=K,
                                            state=("shared offset beyond the person's sixth: the whole sample moved (laboratory, handling, or a whole-person state)"
                                                   if abs(mean) > hw0 else "within what the person's sixth allows")))
    return out

def change(earlier, later):
    """Two bundles of one person (earlier, later), each made by the one button. The whole-sample maintenance error rate (C01) and each cell's
    scores, later against earlier, half-width WITHIN_PERSON_HALFWIDTH(se, W, 1). Returns the within-person change record (I01)."""
    def whole(b):
        w = ((b.get("development") or {}).get("law_sphere") or {}).get("whole") or {}
        v, se = w.get("hold_vs_law"), w.get("hold_vs_law_se")
        return (math.log(v), se / v) if v and se and v > 0 else None
    out = dict(status="OK", person_share=LC.PERSON_SHARE, rule="later minus earlier in ln; the person's sixth cancels (WITHIN_PERSON_HALFWIDTH with K = 1, k = 2)")
    a, b = whole(earlier), whole(later)
    if a and b:
        d = b[0] - a[0]; hw = float(LC.WITHIN_PERSON_HALFWIDTH(math.hypot(a[1], b[1]), LC.SD_PERSON_LN_HELD, 1))
        out["maintenance"] = dict(ln_change=round(d, 4), half_width=round(hw, 4),
                                  state=("more writing than the earlier sample" if d > hw else "less writing than the earlier sample" if d < -hw else "unchanged within the person's range"))
    else: out["maintenance"] = dict(status="NOT_ASSESSABLE", reason="a whole-sample maintenance reading is missing in one of the two bundles")
    ce, cl = (earlier.get("each_cell") or {}).get("cells") or {}, (later.get("each_cell") or {}).get("cells") or {}
    per = {}
    for c in sorted(set(ce) & set(cl)):
        for side, W in (("held", LC.SD_PERSON_LN_HELD), ("bare", LC.SD_PERSON_LND_BARE)):
            x, y = _ln_reading(ce[c], side), _ln_reading(cl[c], side)
            if x and y:
                d = y[0] - x[0]; hw = float(LC.WITHIN_PERSON_HALFWIDTH(math.hypot(x[1], y[1]), W, 1))
                per.setdefault(c, {})[side] = dict(ln_change=round(d, 4), half_width=round(hw, 4),
                                                   state=("more writing" if d > hw else "less writing" if d < -hw else "unchanged within the person's range"))
    out["cells"] = per
    if not per and "status" in out["maintenance"]: out["status"] = "NOT_ASSESSABLE"
    return out

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("usage: stage_within_person.py EARLIER_bundle.json LATER_bundle.json")
    print(json.dumps(change(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))), indent=1))
