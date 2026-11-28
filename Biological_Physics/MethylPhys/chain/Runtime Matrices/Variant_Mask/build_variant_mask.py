"""Common-variant CpG mask (the variant mask for IAM-A). From UCSC hg19 snp151Common (dbSNP 151, minor allele frequency at least 1 %, mapped once)
and wgbstools' hg19 CpG dictionary (CpG.bed.gz: chrom, 1-based position of the C, index): every CpG whose C (position P) or G (P + 1) is a common
single-base variant (class 'single', chromStart 0-based: P - 1 for the C, P for the G). Writes the mask (sorted CpG indices, which base, rs id) and
tests it on IAM-A's per-CpG held-error scans (iama_variant_scan.py): the share at well-covered CpGs (at least 10 chances) by band, with and without the mask.
Usage: snp_mask_build.py CpG.bed.gz snp151Common.txt.gz OUT_DIR [SCAN_cpg.npz ...]"""
import sys, os, gzip, json, numpy as np, pandas as pd
cpg_bed, snp, out = sys.argv[1:4]; scans = sys.argv[4:]; os.makedirs(out, exist_ok=True)
C = pd.read_csv(cpg_bed, sep="\t", header=None, names=["chrom", "pos", "idx"], dtype={"chrom": str, "pos": np.int64, "idx": np.int64}); assert len(C) == 28217448, len(C)
key = {}
for ch, g in C.groupby("chrom", sort=False): key[ch] = (g.pos.to_numpy(), g.idx.to_numpy())
parts = []; n_single = n_rows = 0
for S in pd.read_csv(snp, sep="\t", header=None, usecols=[1, 2, 4, 11], names=["chrom", "start", "rs", "cls"], dtype={"chrom": str, "start": np.int64, "rs": str, "cls": str}, chunksize=2_000_000, quoting=3):
    n_rows += len(S); S = S[(S.cls == "single") & S.chrom.isin(key)]; n_single += len(S)
    for ch, g in S.groupby("chrom", sort=False):
        P, I = key[ch]; s = g.start.to_numpy()
        for side, target in (("C", s + 1), ("G", s)):
            j = np.clip(np.searchsorted(P, target), 0, len(P) - 1); ok = P[j] == target
            if ok.any(): parts.append(pd.DataFrame(dict(cpg_index=I[j[ok]], base=side, rs=g.rs.to_numpy()[ok])))
M = pd.concat(parts).drop_duplicates(["cpg_index", "rs"]).sort_values("cpg_index")
idx = np.unique(M.cpg_index.to_numpy()).astype(np.int64)
np.savez_compressed(os.path.join(out, "snp_cpg_mask_v1.npz"), cpg_index=idx)
M.to_csv(os.path.join(out, "snp_cpg_mask_v1_rs.csv.gz"), index=False)
info = dict(source="UCSC hg19 snp151Common (dbSNP 151, MAF >= 1 %, mapped once)", rows=n_rows, single=n_single, cpgs_masked=int(len(idx)), share_of_cpgs=len(idx) / 28217448,
            at_C=int((M.base == "C").sum()), at_G=int((M.base == "G").sum()), tests=[])
mask = np.zeros(28217448 + 2, bool); mask[idx] = True
for sc in scans:
    Z = np.load(sc); e = Z["err"].astype(np.int64); o = Z["opp"].astype(np.int64); r = {}
    for nm, keep in (("all", np.ones(len(o), bool)), ("masked_out", mask[: len(o)]), ("kept", ~mask[: len(o)])):
        d = keep & (o >= 10); sh = e[d] / o[d]
        r[nm] = dict(cpgs_ge10=int(d.sum()), share_ge_0_95=int((sh >= 0.95).sum()), share_0_5_0_65=int(((sh >= 0.5) & (sh < 0.65)).sum()), share_0_35_0_5=int(((sh >= 0.35) & (sh < 0.5)).sum()),
                     held_error=float(e[keep].sum() / max(o[keep].sum(), 1)), errors=int(e[keep].sum()))
    r["held_error_change_from_mask"] = r["kept"]["held_error"] / r["all"]["held_error"] - 1
    r["peak100_removed_share"] = 1 - r["kept"]["share_ge_0_95"] / max(r["all"]["share_ge_0_95"], 1)
    r["bump50_removed_share"] = 1 - r["kept"]["share_0_5_0_65"] / max(r["all"]["share_0_5_0_65"], 1)
    r["tail_removed_share"] = 1 - r["kept"]["share_0_35_0_5"] / max(r["all"]["share_0_35_0_5"], 1)
    r["cpgs_ge10_removed_share"] = 1 - r["kept"]["cpgs_ge10"] / max(r["all"]["cpgs_ge10"], 1)
    info["tests"].append(dict(scan=os.path.basename(sc), **r)); print(json.dumps(info["tests"][-1]), flush=True)
json.dump(info, open(os.path.join(out, "snp_cpg_mask_v1.json"), "w"), indent=1); print(json.dumps({k: v for k, v in info.items() if k != "tests"}))
