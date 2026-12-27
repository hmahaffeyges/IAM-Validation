"""DEPTH-HELD arm M: the held deficit read off the captured per-pixel maps (stage_law_sphere.exact_sums of the held-only weights).
Usage: mapM.py OUT.json LABEL=FILE.map.npz [LABEL=FILE.map.npz ...]   (labels like 10x_s1_A, 1x_s2_F)
Per run: (P) pooled ratio (obs/ch)/(eS/chS) on all pixels, as the chain; (C) the same on the pixels covered in every run given;
(G) a fixed-grid map reading: pixels merged into the same contiguous blocks for every run (BLOCK units each), each block's ratio
read where the block has at least MIN chances with an expectation in every run, blocks weighted equally; SE of C and G by bootstrap
over blocks (200 draws). Nothing is fitted; no run's own content decides which pixels count. Tested on synthetic maps (truth 1).
"""
import sys, json, numpy as np
BLOCK, MIN, BOOT = 2000, 200, 200
def load(f):
    z = np.load(f, allow_pickle=True); return {k: np.asarray(z[k], float) for k in ("obs", "ch", "chS", "eS") if k in z.files}
def ratio(S, m):
    ch, chS, eS = S["ch"][m].sum(), S["chS"][m].sum(), S["eS"][m].sum()
    return float((S["obs"][m].sum() / ch) / (eS / chS)) if ch > 0 and chS > 0 and eS > 0 else float("nan")
def blocks(S, nb):
    f = lambda v: np.add.reduceat(v, np.arange(0, len(v), BLOCK))[:nb]
    return {k: f(v) for k, v in S.items()}
def main(out, pairs):
    runs = {l: load(f) for l, f in (p.split("=", 1) for p in pairs)}
    n = min(len(S["obs"]) for S in runs.values())
    runs = {l: {k: v[:n] for k, v in S.items()} for l, S in runs.items()}
    common = np.logical_and.reduce([S["chS"] > 0 for S in runs.values()])
    nb = (n + BLOCK - 1) // BLOCK
    B = {l: blocks(S, nb) for l, S in runs.items()}
    okb = np.logical_and.reduce([b["chS"] >= MIN for b in B.values()])
    rng = np.random.default_rng(1); idx = np.flatnonzero(okb); draws = rng.integers(0, len(idx), (BOOT, len(idx))) if len(idx) else None
    res = {}
    for l, S in runs.items():
        b = B[l]; rb = (b["obs"] / np.maximum(b["ch"], 1e-12)) / (b["eS"] / np.maximum(b["chS"], 1e-12))
        g = float(np.nanmean(rb[okb])) if okb.any() else float("nan")
        g_se = float(np.nanstd([np.nanmean(rb[idx[d]]) for d in draws])) if draws is not None else float("nan")
        cb = blocks({k: np.where(common, v, 0.0) for k, v in S.items()}, nb)
        c = ratio(S, common)
        c_se = float(np.std([(cb["obs"][idx[d]].sum() / cb["ch"][idx[d]].sum()) / (cb["eS"][idx[d]].sum() / cb["chS"][idx[d]].sum()) for d in draws])) if draws is not None else float("nan")
        res[l] = dict(P_pooled=round(ratio(S, np.ones(n, bool)), 4), C_common=round(c, 4), C_se=round(c_se, 4), G_grid=round(g, 4), G_se=round(g_se, 4),
                      pixels_with_expectation=int((S["chS"] > 0).sum()), chances=round(float(S["chS"].sum())))
    res["_meta"] = dict(common_pixels=int(common.sum()), blocks_used=int(okb.sum()), block_units=BLOCK, min_chances=MIN)
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
