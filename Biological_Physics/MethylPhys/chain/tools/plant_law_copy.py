#!/usr/bin/env python3
"""plant_law_copy.py - the planted-copy generator (the forward model's molecule route): the sample's OWN molecules (same lines, first CpG,
call positions, copy counts), every call redrawn at the law's expected per-call level of the sample's own mixture. Written independently of the
chain: it reads the atlas v3 layers itself; the per-call loss at a held CpG is the law's held error per site, q = T eps (register PER-SITE
HELD ERROR; the chain's stage_law_sphere.loss_of_eps states the same through the law function PER_CALL_LOSS).
Each molecule first draws its cell of origin c from the run's shares (development.law_sphere.shares_used; cells with share >= 0.001, renormalised),
then every call on it is drawn at that cell's law level lev_c,i = 1 - q(T (1 - law_level)) where the cell holds the CpG (cls == 1), else
law_level: molecules are drawn whole, as in real data (drawing every call from the mixture's average scatters lone losses through held runs).
Where the drawn cell has no level, the mixture's level is used; CpGs with no expectation keep their observed call.
T is the laboratory term of the copy (1: a laboratory on the law; the atlas laboratory's term is the law module's ATLAS_TERM_LAW).
A planted copy read by the one button must read 1 on the maintenance error rate; it is the chain's end-to-end check on a real file's layout.
Usage: plant_law_copy.py ATLAS_DIR IN.pat.gz BUNDLE.json OUT.pat.gz T   (writes OUT.pat.gz and OUT.pat.gz.json, its record)"""
import sys, os, gzip, json, csv
import numpy as np, pyarrow.parquet as pq
A, IN, BU, OUT, T = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
B = json.load(open(BU)); LSr = (B.get("development") or {}).get("law_sphere") or {}
sh = LSr.get("shares_used") or {}
assert sh, "the run's Law Sphere record has no shares_used"
cols = sorted(c for c in sh if sh[c] >= 0.001); w = np.array([sh[c] for c in cols], float); w = w / w.sum()
def qbis(e):
    """the per-call loss at a held CpG: the law's held error per site, q = T eps, capped at the coin flip 1/2."""
    return np.clip(np.asarray(e, float), 0.0, 0.5)
M = {r["file"]: r for r in csv.DictReader(open(os.path.join(A, "manifest.csv")))}
chroms = sorted(k.split("/")[-1][len("law_level_"):-8] for k in M if k.startswith("tier1/law_level/"))
N = max(int(float(r["cpg_last"])) for k, r in M.items() if k.startswith("tier1/law_level/") and r.get("cpg_last"))
E = np.full(N + 2, np.nan, np.float32); LEV = np.full((N + 2, len(cols)), np.nan, np.float32)
for ch in chroms:
    L = pq.read_table(os.path.join(A, "tier1", "law_level", f"law_level_{ch}.parquet"), columns=["cpg"] + cols).to_pandas()
    K = pq.read_table(os.path.join(A, "tier1", "cls", f"cls_{ch}.parquet"), columns=["cpg"] + cols).to_pandas()
    i = L["cpg"].to_numpy(np.int64); lv = L[cols].to_numpy(float); cl = K[cols].to_numpy(np.int64)
    assert (K["cpg"].to_numpy(np.int64) == i).all()
    held = (cl == 1) & np.isfinite(lv); lev = lv.copy(); lev[held] = 1 - qbis(T * (1 - lv[held]))
    ok = np.isfinite(lev); ww = ok * w; tw = ww.sum(1)
    e = np.where(tw > 0, (np.nan_to_num(lev) * ww).sum(1) / np.where(tw > 0, tw, 1), np.nan)
    E[i] = e; LEV[i] = lev
rng = np.random.default_rng(11); nl = 0; nc = 0; kept = 0; _orig = rng.choice(len(cols), size=1 << 20, p=w); _oi = 0
with gzip.open(IN, "rt") as f, gzip.open(OUT, "wt") as g:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: g.write(line); continue
        s = int(p[1]); pat = list(p[2]); out = []; c = int(_orig[_oi]); _oi += 1
        if _oi == len(_orig): _orig = rng.choice(len(cols), size=1 << 20, p=w); _oi = 0
        for k, x in enumerate(pat):
            if x == ".": out.append(x); continue
            e = LEV[s + k, c] if s + k < len(E) else np.nan
            if not np.isfinite(e): e = E[s + k] if s + k < len(E) else np.nan
            if not np.isfinite(e): out.append(x); kept += 1; continue
            out.append("C" if rng.random() < e else "T"); nc += 1
        p[2] = "".join(out); g.write("\t".join(p) + "\n"); nl += 1
json.dump(dict(lines=nl, calls_redrawn=nc, calls_kept=kept, shares=sh, T=T, cpgs_with_expectation=int(np.isfinite(E).sum())), open(OUT + ".json", "w"), indent=1)
print("PLANTED", nl, "lines;", nc, "calls redrawn;", kept, "kept (no expectation)", flush=True)
