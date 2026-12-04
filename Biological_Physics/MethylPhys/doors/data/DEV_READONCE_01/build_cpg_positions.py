"""The hg19 CpG dictionary as the chain numbers it (wgbstools init_genome hg19: every CG dinucleotide of UCSC hg19.fa, 1-based position of the C,
indexed 1..28,217,448 in the chromosome order of hg19_cpg_chrom_ranges.json), rebuilt from the public UCSC hg19.fa.gz and checked against the
chain's own count (stage_seq_atlas.HG19_CPGS) and every chromosome's first and last index. Written as one npz: chrom names, each chromosome's
first index, and pos (int32, position of CpG index i at pos[i-1]). Usage: build_cpg_positions.py hg19.fa.gz CHAIN OUT.npz"""
import sys, gzip, json, ast, os, numpy as np
FA, CH, OUT = sys.argv[1:4]
R = json.load(open(os.path.join(CH, "Runtime Matrices", "IAM_A_Positions", "hg19_cpg_chrom_ranges.json"))); rg = R["ranges"]; rg = ast.literal_eval(rg) if isinstance(rg, str) else rg
order = sorted(rg, key=lambda c: rg[c][0]); want = set(order); P = {}
def flush(name, seq):
    if name in want:
        s = "".join(seq).upper(); p = []; i = s.find("CG")
        while i >= 0: p.append(i + 1); i = s.find("CG", i + 1)
        P[name] = np.array(p, dtype=np.int32); print(name, len(p), flush=True)
name, seq = None, []
with gzip.open(FA, "rt") as f:
    for l in f:
        if l.startswith(">"):
            if name: flush(name, seq)
            name, seq = l[1:].split()[0], []
        elif name in want: seq.append(l.strip())
if name: flush(name, seq)
bad = []; idx = 1; first = []
for c in order:
    n = len(P.get(c, [])); lo, hi = rg[c]
    if lo != idx or hi != idx + n - 1: bad.append((c, [lo, hi], [idx, idx + n - 1]))
    first.append(idx); idx += n
tot = idx - 1; print("total", tot, "| mismatches", bad[:5], flush=True)
assert tot == 28217448 and not bad, "does not match the chain's numbering"
np.savez_compressed(OUT, chrom=np.array(order), first=np.array(first, dtype=np.int64), pos=np.concatenate([P[c] for c in order]))
print("written", OUT)
