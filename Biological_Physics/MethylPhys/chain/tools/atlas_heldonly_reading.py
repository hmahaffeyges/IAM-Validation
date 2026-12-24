#!/usr/bin/env python3
"""One atlas library's maintenance reading on IAM's Law, the input of the atlas column calibration.
The library is read as its own cell type on Atlas_IAMCell v3 through the counter's exact expectation at the laboratory term 1, on held-only
molecules: molecules whose every call is at a CpG the cell holds (cls = 1), where the law applies site by site and nothing from the model of
unmethylated sites enters. reading = counted isolated losses / expected isolated losses (1 on the law).
Usage: atlas_heldonly_reading.py CHAIN_DIR GSM CELL PAT_GZ OUT.csv
Appends one row: gsm, cell, atlas column, status, ratio_all, reading, reading_se, counted, expected, molecules_all, molecules_held_only, seconds.
(ratio_all is the whole-sample hold reading as the chain reports it; the calibration uses reading.)"""
import sys, os, gzip, csv, time, math
import numpy as np
CH, G, CELL, PAT, OUT = sys.argv[1:6]; sys.path.insert(0, CH)
import stage_law_constants as LC, stage_law_sphere as LS, stage_iamcell_atlas as V
t0 = time.time(); LC.ATLAS_TERM_LAW = 1.0
cells = {c.lower(): c for c in V.cells()}; c = cells.get(CELL.lower()); w = csv.writer(open(OUT, "a", newline=""))
if c is None: w.writerow([G, CELL, "", "NO_CELL"] + [""] * 7 + [round(time.time() - t0)]); sys.exit(0)
ref = LS.load_ref(); umap = LS.unit_map(ref["isl_first"], ref["isl_last"], ref["block"], ref["n"])
op = lambda: gzip.open(PAT, "rt")
Cc = LS.count_pat_cpg(op(), ref["n"]); C = LS.to_units(Cc, umap); M = LS.held_molecules(op())
held = np.zeros(ref["n"] + 2, bool); r = V.root()
for ch in sorted({f.split("/")[-1][len("cls_"):-len(".parquet")] for f in V.manifest(r) if f.startswith("tier1/cls/")}):
    K = V.layer("cls", ch, [c], r=r); i = K["cpg"].to_numpy(np.int64); ok = (i >= 0) & (i < len(held)); held[i[ok]] = K[c].to_numpy()[ok] == 1
def ratio(m):
    X = LS.expect_v3(Cc, umap, {c: 1.0}, mols=m); rec, _ = LS.reading_v3(C, X); W = rec["whole"]
    return W.get("held_losses_counted"), W.get("held_losses_expected")
L = np.asarray(M["length"], np.int64); st = np.cumsum(L) - L; pos = np.asarray(M["pos"], np.int64)
allh = np.add.reduceat(held[np.clip(pos, 0, len(held) - 1)].astype(np.int64), st) == L
Mh = {k: (np.asarray(v)[allh] if len(np.asarray(v)) == len(L) else None) for k, v in M.items()}
callmask = np.repeat(allh, L)
for k, v in M.items():
    if Mh[k] is None: Mh[k] = np.asarray(v)[callmask]
na, ea = ratio(M); nh, eh = ratio(Mh)
ok = bool(na and ea and nh and eh)
row = [G, CELL, c, "OK" if ok else "NOT_READ", round(na / ea, 5) if ok else "", round(nh / eh, 5) if ok else "", round(math.sqrt(nh) / eh, 5) if ok else "",
       round(nh, 1) if nh else "", round(eh, 1) if eh else "", int(len(L)), int(allh.sum()), round(time.time() - t0)]
w.writerow(row); print(row, flush=True)
