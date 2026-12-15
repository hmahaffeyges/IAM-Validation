"""stage_seq_atlas.py - the IAM Sequencing Atlas, one block of the hg19 CpG numbering (DEVELOPMENT; plan 35.30; written 2026-10-29).

Separate from IAM-Atlas v2.1 (arrays), for sequenced samples only. Measured, not fitted: every value is counted from healthy donors' reads.
Input: each healthy donor's .beta file (wgbstools format: methylated and total reads, uint8, at every one of the 28,217,448 hg19 CpGs), read
only over the block, from a local folder or straight from GEO by byte range. Output: one parquet per block, one column per cell and quantity,
uint16 (level-type values x 10,000; 65535 = blank, where no donor of the cell has a read; nothing is filled).

Per cell, at every CpG of the block:
  donors     donors with at least one read (uint8 in a uint16 column)
  reads      all reads, summed over donors (capped at 65534)
  level      median of the donors' own levels (methylated / all, per donor)
  spread     standard deviation of the donors' levels (two or more donors)
  disorder   mean over donors of each donor's binary entropy at the site, in bits (each donor's measured disorder)
  meth       methylated reads, summed over donors (capped at 65534); with reads it gives the pooled level and its exact 95 % range from the
             counts alone (Jeffreys interval: beta quantiles of meth + 0.5 and reads - meth + 0.5; 2026-10-29: stored as the count, not the range)
  halfA, halfB   pooled level in each sealed donor half (IAM-Atlas v2.1 decision 17's split); halfA - halfB is noise map 1
  readA, readB   pooled level when every donor's reads are split in two at random (hypergeometric, seed stated); readA - readB is noise map 2,
                 defined even for a cell with one donor
"""
import os, io, numpy as np, pandas as pd
HG19_CPGS = 28217448; BLANK = 65535; SEED = 20261029
STATS = ("donors", "reads", "meth", "level", "spread", "disorder", "halfA", "halfB", "readA", "readB")

def read_block(src, start, end):
    """Methylated and total reads over CpGs [start, end) (0-based) of one .beta file: a local path, or an https URL read by byte range."""
    n = end - start
    if str(src).startswith("http"):
        import requests, time
        buf = bytearray(); STEP = 4_000_000   # 2026-10-31: in pieces of 4 million CpGs (8 MB), each retried, because GEO was dropping long transfers
        for s0 in range(start, end, STEP):
            s1 = min(end, s0 + STEP)
            for t in range(8):
                try:
                    r = requests.get(src, headers={"Range": f"bytes={2 * s0}-{2 * s1 - 1}"}, timeout=300)
                    if r.status_code == 206 and len(r.content) == 2 * (s1 - s0): buf += r.content; break
                except Exception: pass
                time.sleep(20 * (t + 1))
            else: raise IOError(f"{src}: byte range {2 * s0}-{2 * s1 - 1} not returned")
        a = np.frombuffer(bytes(buf), np.uint8)
    elif str(src).endswith(".lbeta"):   # 2026-10-29: uint16 counts (this stage's own converted files, no 255 cap), same layout
        if os.path.getsize(src) != 4 * HG19_CPGS: raise ValueError(f"{src}: not the hg19 numbering ({os.path.getsize(src) // 4:,} CpGs)")
        a = np.fromfile(src, np.uint16, count=2 * n, offset=4 * start)
    else:
        if os.path.getsize(src) != 2 * HG19_CPGS: raise ValueError(f"{src}: not the hg19 numbering ({os.path.getsize(src) // 2:,} CpGs)")
        a = np.fromfile(src, np.uint8, count=2 * n, offset=2 * start)
    a = a.reshape(n, 2); return a[:, 0].astype(np.int32), a[:, 1].astype(np.int32)

def hg19_dictionary(cpg_bed):
    """wgbstools' hg19 CpG dictionary (CpG.bed.gz from init_genome: chrom, 1-based position, index), as {chrom: (positions, indices)}."""
    D = pd.read_csv(cpg_bed, sep="\t", header=None, names=["chr", "pos", "idx"], dtype={"chr": str, "pos": np.int64, "idx": np.int64})
    if len(D) != HG19_CPGS: raise ValueError(f"{cpg_bed}: {len(D):,} CpGs, not {HG19_CPGS:,}")
    return {c: (g.pos.to_numpy(), g.idx.to_numpy()) for c, g in D.groupby("chr", sort=False)}

TABLE_FORMATS = ("cpg-table", "bismark-cov", "level-bedgraph")

def detect_table_format(src):
    """The format of a per-CpG file from its first data line (2026-12-12): six columns with a percent in the fourth = Bismark coverage; four
    columns whose fourth holds a decimal point, or whose third is the second plus 1 or 2 with a fourth of at most 100 = a bedGraph of levels;
    four whole-number columns with the third at most the fourth = a CpG table (chrom, position, methylated, all reads)."""
    import gzip as _g
    op = _g.open if str(src).endswith(".gz") else open
    with op(src, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith(("track", "browser", "#")): continue
            x = line.split()
            if len(x) >= 6: return "bismark-cov"
            if len(x) == 4:
                if "." in x[3]: return "level-bedgraph"
                a2, a3, a4 = int(x[1]), int(x[2]), float(x[3])
                if a3 - a2 in (1, 2) and a4 <= 100 and a3 > a4: return "level-bedgraph"
                return "cpg-table"
            break
    raise ValueError(f"{os.path.basename(str(src))}: not a recognized per-CpG format (Bismark coverage, CpG table or bedGraph); give --coverage-format")
LEVEL_N = 1000   # 2026-11-06 (DEV-ATLAS-V21-01, plan 60.24; stated): a published level track with no read counts (level-bedgraph) is written as LEVEL_N
                 # reads at every CpG it holds, so the comparison reads it as a deep sample whose own counting scatter is negligible; flagged

def table_to_lbeta(src, out, cpg_bed, fmt, genome):
    """2026-10-30 (the selection-free healthy test): one published per-CpG table written as .lbeta on the hg19 numbering. fmt 'cpg-table':
    chrom, 1-based position, methylated, all reads (one header line allowed); 'bismark-cov': chrom, 1-based start, end, percent, methylated,
    unmethylated. genome 'hg19' places positions directly (the C of a CpG or the G of the reverse strand, both strands added to one CpG);
    'hg38' moves them first (lift_to_hg19). Counts only."""
    import tempfile
    if fmt not in TABLE_FORMATS: raise ValueError(f"format {fmt}: one of {TABLE_FORMATS}")
    if fmt == "cpg-table":
        T = pd.read_csv(src, sep=r"\s+", header=None, comment=None, names=["chr", "pos", "m", "n"], dtype={"chr": str}, low_memory=False)
        T = T[pd.to_numeric(T.pos, errors="coerce").notna()].astype({"pos": np.int64, "m": np.int64, "n": np.int64})
    elif fmt == "level-bedgraph":   # 2026-11-06: chrom, 0-based start, end, level (0 to 1, or percent); no counts: LEVEL_N reads at each position
        T = pd.read_csv(src, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chr", "start", "end", "lv"], dtype=str, low_memory=False)   # track lines dropped below
        T = T[pd.to_numeric(T.start, errors="coerce").notna() & pd.to_numeric(T.lv, errors="coerce").notna()]
        lv = T.lv.astype(float).to_numpy(); lv = lv / 100.0 if np.nanmax(lv) > 1.0 else lv
        T = pd.DataFrame(dict(chr=T.chr.to_numpy(), pos=T.start.astype(np.int64).to_numpy() + 1, m=np.rint(np.clip(lv, 0, 1) * LEVEL_N).astype(np.int64), n=np.int64(LEVEL_N)))
    else:
        T = pd.read_csv(src, sep="\t", header=None, names=["chr", "pos", "end", "pct", "m", "u"], dtype={"chr": str}); T["n"] = T.m + T.u
    T["chr"] = np.where(T.chr.str.startswith("chr"), T.chr, "chr" + T.chr); T = T[T.n > 0]
    if genome == "hg38":
        f = tempfile.NamedTemporaryFile(suffix=".tsv", delete=False).name
        pd.DataFrame(dict(chr=T.chr, pos=T.pos - 1, m=T.m, n=T.n)).to_csv(f, sep="\t", header=False, index=False)
        try: return dict(lift_to_hg19([f], out, cpg_bed), fmt=fmt, genome=genome)
        finally: os.remove(f)
    D = hg19_dictionary(cpg_bed); a = np.zeros((HG19_CPGS, 2), np.int64); landed = 0
    for c, g in T.groupby("chr", sort=False):
        if c not in D: continue
        pos, ix = D[c]; pp = g.pos.to_numpy(np.int64); hit = np.full(len(pp), -1, np.int64)
        for cand in (pp, pp - 1):
            j = np.searchsorted(pos, cand); ok = (j < len(pos)) & (hit < 0); ok[ok] = pos[j[ok]] == cand[ok]; hit[ok] = ix[j[ok]]
        k = hit >= 0; landed += int(k.sum()); np.add.at(a[:, 0], hit[k] - 1, g.m.to_numpy()[k]); np.add.at(a[:, 1], hit[k] - 1, g.n.to_numpy()[k])   # the index is 1-based
    np.minimum(a, 65535).astype(np.uint16).tofile(out)
    return dict(fmt=fmt, genome=genome, positions=int(len(T)), landed_on_cpg=landed, cpgs_with_reads=int((a[:, 1] > 0).sum()), output=os.path.basename(out))

def lift_to_hg19(files, out, cpg_bed, chain="hg38"):
    """Per-CpG read tables on GRCh38 (tab-separated chrom, 0-based position, methylated reads, all reads; one file per cell, pooled here) moved to
    the hg19 CpG numbering and written as one .lbeta (uint16 methylated and all reads at every hg19 CpG). Positions are pooled on GRCh38 first,
    each distinct position is moved once (UCSC chain hg38ToHg19, pyliftover; a position that does not map, or maps to several places, is dropped),
    and a moved position lands on an hg19 CpG if it is the C of the CpG or the G of it (the reverse strand), so both strands add to one CpG.
    Returns a report: positions read, moved, landed on a CpG, CpGs with reads."""
    from pyliftover import LiftOver
    P = None
    for f in files:
        M = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chr", "pos", "m", "n"], dtype={"chr": str})
        M = M.groupby(["chr", "pos"], sort=False)[["m", "n"]].sum()
        P = M if P is None else P.add(M, fill_value=0)
    P = P.reset_index(); lo = LiftOver(chain, "hg19"); D = hg19_dictionary(cpg_bed); a = np.zeros((HG19_CPGS, 2), np.int64); moved = landed = 0
    for c38, g in P.groupby("chr", sort=False):   # one GRCh38 chromosome at a time, to keep memory small
        q = [lo.convert_coordinate(c38, int(x)) for x in g.pos.to_numpy()]
        ok = np.array([bool(x) and len(x) == 1 for x in q], bool); moved += int(ok.sum())   # 2026-10-30: a contig absent from the chain returns None
        if not ok.any(): continue
        c19 = np.array([x[0][0] for x, o in zip(q, ok) if o]); p19 = np.array([x[0][1] for x, o in zip(q, ok) if o], np.int64) + 1   # 1-based
        m, n = g.m.to_numpy()[ok].astype(np.int64), g.n.to_numpy()[ok].astype(np.int64)
        for c in np.unique(c19):
            if c not in D: continue
            pos, ix = D[c]; s_ = c19 == c; pp = p19[s_]; hit = np.full(len(pp), -1, np.int64)
            for cand in (pp, pp - 1):   # the C itself, or the G of a CpG whose C is one base before (reverse strand)
                k = np.minimum(np.searchsorted(pos, cand), len(pos) - 1); h = (pos[k] == cand) & (hit < 0); hit[h] = ix[k[h]]
            L = hit >= 0; landed += int(L.sum())
            np.add.at(a[:, 0], hit[L] - 1, m[s_][L]); np.add.at(a[:, 1], hit[L] - 1, n[s_][L])
    np.minimum(a, 65535).astype(np.uint16).tofile(out)
    return dict(files=len(files), positions=int(len(P)), moved=moved, landed=landed, cpgs_with_reads=int((a[:, 1] > 0).sum()),
                capped=int((a >= 65535).any(1).sum()), chain="UCSC hg38ToHg19 (pyliftover)", output=os.path.basename(out))

def _u16(x, scale=1e4):
    out = np.full(x.shape, BLANK, np.uint16); ok = np.isfinite(x); out[ok] = np.clip(np.round(x[ok] * scale), 0, BLANK - 1); return out

def _H(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.where((p <= 0) | (p >= 1), 0.0, h)

def build_block(samples, start, end, source):
    """samples: DataFrame with gsm, cell, half (A or B) and file (local path or URL). Returns (table, summary dict)."""
    rng = np.random.default_rng([SEED, start]); cols = {}; summ = dict(start=start, end=end, cells={}, capped_sites=0)
    for cell, g in samples.groupby("cell", sort=True):
        M, N = [], []
        for f in g.file: m, n = read_block(f, start, end); M.append(m); N.append(n)
        M, N = np.array(M), np.array(N); summ["capped_sites"] += int((N >= 255).sum())
        has = N > 0; nd = has.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"): lv = np.where(has, M / N, np.nan)
        allm, alln = M.sum(0), N.sum(0)
        level = np.nanmedian(np.where(has, lv, np.nan), axis=0) if len(g) > 1 else lv[0]
        spread = np.where(nd >= 2, np.nanstd(lv, axis=0, ddof=1) if len(g) > 1 else np.nan, np.nan)
        dis = np.where(nd > 0, np.nansum(np.where(has, _H(np.nan_to_num(lv)), 0), 0) / np.maximum(nd, 1), np.nan)
        hA = g.half.to_numpy() == "A"
        def pooled(sel):
            mm, nn = M[sel].sum(0), N[sel].sum(0)
            with np.errstate(divide="ignore", invalid="ignore"): return np.where(nn > 0, mm / nn, np.nan)
        n1 = N // 2; m1 = np.where(N > 0, rng.hypergeometric(np.maximum(M, 0), np.maximum(N - M, 0), np.minimum(n1, N)), 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rA = np.where(n1.sum(0) > 0, m1.sum(0) / n1.sum(0), np.nan); rB = np.where((N - n1).sum(0) > 0, (M - m1).sum(0) / (N - n1).sum(0), np.nan)
        blank = nd == 0
        vals = dict(level=level, spread=spread, disorder=dis, halfA=pooled(hA), halfB=pooled(~hA), readA=rA, readB=rB)
        for k, v in vals.items(): v = np.where(blank, np.nan, v); cols[f"{cell}|{k}"] = _u16(v)
        cols[f"{cell}|donors"] = np.where(blank, BLANK, nd).astype(np.uint16); cols[f"{cell}|reads"] = np.where(blank, BLANK, np.minimum(alln, BLANK - 1)).astype(np.uint16); cols[f"{cell}|meth"] = np.where(blank, BLANK, np.minimum(allm, BLANK - 1)).astype(np.uint16)
        summ["cells"][cell] = dict(donors=len(g), halfA=int(hA.sum()), halfB=int((~hA).sum()), sites_with_reads=int((~blank).sum()), median_reads=float(np.median(alln[~blank])) if (~blank).any() else 0)
    T = pd.DataFrame(cols); T.insert(0, "cpg", np.arange(start + 1, end + 1, dtype=np.int32))   # 1-based hg19 CpG index, as the .pat and .beta numbering
    return T, summ

METAA_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "metaa_seq_reference_v1.parquet")
METAA_COLS = ("donors", "reads", "meth", "level", "spread", "disorder", "halfA", "halfB", "readA", "readB")

DECONV_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "deconv_reference_v1.parquet")
DECONV_SD_FLOOR = 0.01   # operational: the least spread a cell's level is given, so a cell counted from one donor is not treated as exact

def domain_disorder():
    """2026-11-03 (development; plasma's domains): for every cell of the IAM Sequencing Atlas, at the domains (stage_metaa_atlas.territory_sets):
    the mean pooled level, the mean binary entropy of that level (the disorder a person at that level carries), and the mean donor spread,
    from the committed array-site columns. Returns one row per cell."""
    import pandas as pd, stage_metaa_atlas as SA
    keep = (SA.SEQ_ATLAS, SA.SEQ_LEVEL); SA.SEQ_ATLAS = ARRAY_COLS; SA.SEQ_LEVEL = "pooled"
    try:
        dom = pd.Index(SA.territory_sets()["domains"]); rows = []
        for c in sorted(pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doors", "data", "DEV_ATLAS_V21_01", "seq_atlas", "seq_atlas_inputs.csv")).cell.str.strip().unique()):
            mu = SA._col("mu", c).reindex(dom); sd = SA._col("donor_sd", c).reindex(dom)
            rows.append(dict(cell=c, sites=int(mu.notna().sum()), level=round(float(mu.mean()), 4), disorder=round(float(np.nanmean(np.asarray(SA._H(mu.dropna()), float))), 4), donor_sd=round(float(sd.mean()), 4)))
        return rows
    finally: SA.SEQ_ATLAS, SA.SEQ_LEVEL = keep

def merge_pieces(piece_dirs, out_dir):
    """2026-11-02 (the granulocyte column): the pieces of several folders joined block by block into one folder, so every builder that reads
    one piece file at a time (floor_sites, deconv_reference, array_columns, ...) sees every cell of the atlas in each file. Same-named pieces
    must hold the same CpG rows (checked); a cell present in two folders is refused. Folders whose pieces are named differently (the
    provisional megakaryocyte column) are not merged."""
    import glob, pyarrow.parquet as pq, pyarrow as pa
    os.makedirs(out_dir, exist_ok=True); first = sorted(glob.glob(os.path.join(piece_dirs[0], "piece_*.parquet"))); n = 0
    for f in first:
        nm = os.path.basename(f); T = pq.read_table(f); have = set(T.column_names)
        for d in piece_dirs[1:]:
            g = os.path.join(d, nm)
            if not os.path.exists(g): raise FileNotFoundError(f"{nm} missing in {d}")
            U = pq.read_table(g)
            if not np.array_equal(U.column("cpg").to_numpy(), T.column("cpg").to_numpy()): raise ValueError(f"{nm}: CpG rows differ in {d}")
            dup = (set(U.column_names) - {"cpg"}) & have
            if dup: raise ValueError(f"{nm}: {sorted(dup)[:3]} in two folders")
            for c in U.column_names:
                if c != "cpg": T = T.append_column(c, U.column(c))
            have |= set(U.column_names)
        pq.write_table(T, os.path.join(out_dir, nm), compression="zstd"); n += 1
    cells = sorted({c.rsplit("|", 1)[0] for c in have if c.endswith("|level")})
    return dict(pieces=n, cells=len(cells), cell_names=cells, folders=[os.path.basename(os.path.normpath(d)) for d in piece_dirs], output=os.path.basename(os.path.normpath(out_dir)))

def deconv_reference(piece_dirs, out, per_cell=None, with_mk=False):
    """2026-10-30 (author: everything broken for sequencing fixed first): the IAM-Deconvolver's reference for sequenced samples, from the IAM
    Sequencing Atlas. Each cell's counted level and donor spread at every array site the sequencing key holds (so a sequenced sample, read onto
    those sites by stage_seq_values, meets it site for site); marker sites chosen on the sequencing atlas itself by the Deconvolver's own rule
    (stage_deconv_v21.markers, its PER_CELL); only the marker rows stored. The provisional megakaryocyte column is left out (version 1)."""
    import glob, pyarrow.parquet as pq, pandas as pd, stage_metaa_atlas as SA, stage_deconv_v21 as D21
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").drop_duplicates("loyfer_cpg_index")
    P = pd.Series(K.probe.to_numpy(), index=K.loyfer_cpg_index.to_numpy(np.int64))
    F = sorted(f for d in piece_dirs for f in glob.glob(os.path.join(d, "piece_*.parquet")))
    # 2026-11-04 (DEV-ONE-DRAW-01, development, diagnosis only): with_mk keeps the provisional megakaryocyte column (donors 1 and 2 of the
    # single-cell series, spent; it failed Met-A's test on donor 3), to ask whether plasma DNA read as erythroid is megakaryocyte DNA
    cells = sorted({c.rsplit("|", 1)[0] for f in F for c in pq.read_schema(f).names if c.endswith("|level")} - (set() if with_mk else {"megakaryocytes"})); mu, sd = [], []
    for f in F:
        sch = pq.read_schema(f).names; here = [c for c in cells if f"{c}|level" in sch]
        if not here: continue
        T = pq.read_table(f, columns=["cpg"] + [f"{c}|{x}" for c in here for x in ("level", "spread")]).to_pandas(); T = T[T.cpg.isin(P.index)]
        if T.empty: continue
        idx = P.reindex(T.cpg.to_numpy()).to_numpy()
        for x, acc in (("level", mu), ("spread", sd)):
            X = T[[f"{c}|{x}" for c in here]].to_numpy(np.float32); X = np.where(X == BLANK, np.nan, X / 1e4)
            acc.append(pd.DataFrame(X, index=idx, columns=here))
    MU = pd.concat(mu).groupby(level=0).first().reindex(columns=cells); SD = pd.concat(sd).groupby(level=0).first().reindex(columns=cells)
    SD = np.sqrt(SD.fillna(0) ** 2 + DECONV_SD_FLOOR ** 2).where(MU.notna())
    R = dict(mu=MU, sd=SD, cells=cells); M = D21.markers(R, per_cell or D21.PER_CELL)
    T = pd.concat([MU.loc[M].add_suffix("|mu"), SD.loc[M].add_suffix("|sd")], axis=1); T.index.name = "probe"
    T.reset_index().to_parquet(out, index=False)
    return dict(cells=len(cells), sites_with_all_cells=int(MU.notna().all(1).sum()), markers=len(M), per_cell=per_cell or D21.PER_CELL,
                sd_floor=DECONV_SD_FLOOR, left_out=[] if with_mk else ["megakaryocytes (provisional, version 1)"], output=os.path.basename(out),
                flag="DEVELOPMENT, diagnosis only: holds the provisional megakaryocyte column" if with_mk else "")

ARRAY_COLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "array_sites")

ARRAY_FIELDS = (("level", "mu"), ("spread", "donor_sd"), ("meth", "meth"), ("reads", "reads"))
NOISE_FIELDS = (("halfA", "halfA"), ("halfB", "halfB"), ("readA", "readA"), ("readB", "readB"))   # 2026-11-01: the two noise splits (checklist D1, D2)

def array_columns(piece_dirs, outdir, fields=ARRAY_FIELDS):
    """2026-10-30 (author: Met-A and every instrument built on it working on sequencing, the IAM Sequencing Atlas as the ruler): each cell's
    counted level (mu, the median of the donors), donor spread (donor_sd) and pooled methylated and all reads (meth, reads) at every site of IAM-Atlas v2.1, in v2.1's own site order and layout (three parts per
    stem, uint16, levels x 10,000, 65535 blank), so stage_metaa_atlas._col serves a sequenced sample's in-mix readings (Met-A for each cell
    and the whole sample, the territories, the C-Score) from sequencing levels. The provisional megakaryocyte column is left out (version 1)."""
    import glob, pyarrow as pa, pyarrow.parquet as pq, pandas as pd, stage_metaa_atlas as SA
    ids = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"]
    cpg = pd.Series(ids).map(K).to_numpy(); have = ~pd.isna(cpg); row = pd.Series(np.flatnonzero(have), index=cpg[have].astype(np.int64))
    row = row[~row.index.duplicated()]   # one CpG may serve two probes: each probe gets it (filled below by position)
    pos = {}   # cpg -> every row it fills
    for i, c in zip(np.flatnonzero(have), cpg[have].astype(np.int64)): pos.setdefault(int(c), []).append(int(i))
    F = sorted(f for d in piece_dirs for f in glob.glob(os.path.join(d, "piece_*.parquet")))
    cells = sorted({c.rsplit("|", 1)[0] for f in F for c in pq.read_schema(f).names if c.endswith("|level")} - {"megakaryocytes"})
    ci = {c: j for j, c in enumerate(cells)}; ARR = {fd: np.full((len(ids), len(cells)), BLANK, np.uint16) for fd, _ in fields}   # 2026-11-01: any stored fields (default: level, spread, pooled counts)
    for f in F:
        sch = pq.read_schema(f).names; here = [c for c in cells if f"{c}|level" in sch]
        if not here: continue
        T = pq.read_table(f, columns=["cpg"] + [f"{c}|{x}" for c in here for x, _ in fields]).to_pandas(); T = T[T.cpg.isin(pos.keys())]
        if T.empty: continue
        rr = [r for c in T.cpg.to_numpy() for r in pos[int(c)]]; rep = [len(pos[int(c)]) for c in T.cpg.to_numpy()]
        for c in here:
            for fd, _ in fields: ARR[fd][rr, ci[c]] = np.repeat(T[f"{c}|{fd}"].to_numpy(np.uint16), rep)
    os.makedirs(outdir, exist_ok=True); thirds = np.array_split(np.arange(len(cells)), 3)
    for stem, A in ((st, ARR[fd]) for fd, st in fields):   # default: mu, donor_sd, and the pooled counts meth and reads (2026-10-31)
        for k, js in enumerate(thirds, 1):
            pq.write_table(pa.table({cells[j]: A[:, j] for j in js}), os.path.join(outdir, f"{stem}_part{k}.parquet"), compression="zstd")
    return dict(cells=len(cells), sites=len(ids), sites_with_a_cpg=int(have.sum()), sites_with_every_cell=int((ARR[fields[0][0]] != BLANK).all(1).sum()), stems=[st for _, st in fields],
                layout="IAM-Atlas v2.1's sites.parquet order; mu and donor_sd, three parts each", left_out=["megakaryocytes (provisional, version 1)"])

HELD_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "held_reference_v1.parquet")
HELD_MIN_OPP = 50   # operational: a tile is read where every cell given a share has at least this many held-error opportunities in the reference

def iama_in_mix(tiles, shares, half=None, ref=HELD_REF):
    """2026-10-30 (plan 35.30, development): IAM-A for a mixed sample (plasma, tissue, whole blood) against the IAM Sequencing Atlas's
    held-error reference. tiles: {(chrom, tile): [iso_A, opp_A, iso_B, opp_B]} from stage_q2_selfref.count_pat_tile_errors (both halves
    summed). In each tile the healthy expectation is the sample's own opportunities times its mix of the cells' healthy held-error rates
    (share x the cell's isolated errors over its opportunities in that tile); A = the sample's held errors over the expected, summed over
    the tiles read, so healthy reads 1. half 'A' or 'B': that sealed donor half of the reference only (for an atlas input of the other half).
    Nothing is fitted: the rates are counted, the shares are the Deconvolver's."""
    import pandas as pd
    sh = {c: float(f) for c, f in (shares or {}).items() if f and f > 0}; out = dict(stage="Q2-mix", reading="IAM-A in the sample's mix",
          reference="IAM Sequencing Atlas held-error reference (held_reference_v1)" + (f", donor half {half}" if half else ""), A=None,
          flag="not yet commissioned (plan 35.30)", rule=f"tiles where every cell with a share has at least {HELD_MIN_OPP} opportunities, holding at least 0.99 of the shares")
    if not sh: out["reason"] = "no cell shares"; return out
    if not os.path.exists(ref): out["reason"] = "the held-error reference is not in the chain"; return out
    H = pd.read_parquet(ref).set_index(["chrom", "tile"]); sfx = {"A": "_dA", "B": "_dB"}.get(str(half or "").upper(), "")
    have = [c for c in sh if f"{c}|iso{sfx}" in H.columns]; miss = [c for c in sh if c not in have]
    T = pd.DataFrame.from_dict({k: v for k, v in tiles.items()}, orient="index", columns=["iso_a", "opp_a", "iso_b", "opp_b"])
    T.index = pd.MultiIndex.from_tuples(T.index, names=["chrom", "tile"]); T = T.join(H[[f"{c}|{x}{sfx}" for c in have for x in ("iso", "opp")]], how="inner")
    F = pd.Series({c: sh[c] for c in have}); ok = pd.concat([(T[f"{c}|opp{sfx}"] >= HELD_MIN_OPP).rename(c) for c in have], axis=1)
    w = ok.mul(F, axis=1); tot = w.sum(1); keep = (tot / sum(sh.values())) >= 0.99; T, w, tot = T[keep], w[keep], tot[keep]
    if T.empty: out["reason"] = "no tile where the reference holds every cell given a share" + (f" (not in the reference: {', '.join(miss)})" if miss else ""); return out
    rate = sum((w[c] / tot) * (T[f"{c}|iso{sfx}"] / T[f"{c}|opp{sfx}"]) for c in have)
    O = float((T.iso_a + T.iso_b).sum()); n = (T.opp_a + T.opp_b).astype(float); E = float((n * rate).sum())
    out.update(A=round(O / E, 5) if E > 0 else None, held_errors=int(O), expected=round(E, 2), opportunities=int(n.sum()), tiles_read=int(len(T)),
               tiles_counted=len(tiles), counting_se=round(float(np.sqrt(O) / E), 5) if E > 0 else None, cells=sorted(have),
               not_in_reference=miss or None)
    return out

def deconv_reference_of(path=DECONV_REF):
    """The Deconvolver's sequencing reference as stage_v4.stage_d21 takes it: (R, markers), R = dict(mu, sd, cells, spread='full'); None when
    the file is absent (the reading then says it was read against IAM-Atlas v2.1)."""
    import pandas as pd
    if not os.path.exists(path): return None
    T = pd.read_parquet(path).set_index("probe"); cells = [c[:-3] for c in T.columns if c.endswith("|mu") and c[:-3] not in DECONV_DROP]
    mu = T[[c + "|mu" for c in cells]]; mu.columns = cells; sd = T[[c + "|sd" for c in cells]]; sd.columns = cells
    return dict(mu=mu, sd=sd, cells=cells, spread="full"), list(T.index)

DECONV_REF_V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "IAMCell_v3", "deconv_reference_v3.parquet")

def deconv_reference_v3(path=DECONV_REF_V3):
    """WIRE-DECONV (2026-12-09): the Deconvolver's sequencing reference from Atlas_IAMCell_v3 (74 cell types; markers = the atlas's stable
    identifiers, top brilliance per cell, held and unmethylated; index = CpG number). Built by jobs/deconv_ref_v3.py; None when absent."""
    return deconv_reference_of(path)

def levels_at(markers, Ccpg, min_calls=1):
    """The sample's methylation level at each marker CpG from the chain's own per-CpG counter (stage_law_sphere.count_pat_cpg: meth/calls,
    both read halves): {CpG number as text: level}, only where it has at least min_calls calls."""
    import numpy as np
    idx = np.array([int(k) for k in markers], dtype=np.int64)
    m = np.asarray(Ccpg["meth_a"], np.float64)[idx] + np.asarray(Ccpg["meth_b"], np.float64)[idx]
    n = np.asarray(Ccpg["calls_a"], np.float64)[idx] + np.asarray(Ccpg["calls_b"], np.float64)[idx]
    return {str(k): float(mm / nn) for k, mm, nn in zip(idx, m, n) if nn >= min_calls}, {str(k): float(nn) for k, nn in zip(idx, n) if nn >= min_calls}

def deconvolve_v3(beta, R, M, counts=None, boot=None, seed=None):
    """Cell shares of a sequenced sample on Atlas_IAMCell_v3 (R, M from deconv_reference_v3), solved exactly as the signed-off Deconvolver on
    main solves them (stage_deconv_v21.deconvolve): weighted NON-NEGATIVE least squares on the marker CpGs, each site weighted by
    1 / sqrt(sum_k f_k^2 sd_k^2 + laboratory term^2 + counting noise when calls are given), refined over passes from equal shares; the shares
    are reported normalised to sum 1 with their raw sum; the 95 % interval of each share from the resampled refits (marker sites resampled and
    each cell's profile redrawn from the reference's person spread). No share is below 0 and the shares sum to 1. The reference and its
    markers are the v3 reference (agreed); only the solver is main's. Restored 2026-12-11 (audit of the branch against main)."""
    import stage_deconv_v21 as D21
    y = pd.Series(beta, dtype="float64"); y.index = y.index.astype(str)
    c = None
    if counts is not None:
        c = pd.Series(counts, dtype="float64"); c.index = c.index.astype(str)
    try: u = unknown_level_v3([str(m) for m in M])   # UNKNOWN-CELL (2026-12-13): the unknown cell's column present when cells are called
    except Exception: u = None
    bg = None   # AT17 (2026-12-13): a free background column failed W5 (127/169 planted inside, pure 0.973; every miss low: it absorbs the cells'
    # bare markers). It returns as a foreground fitted after calibration, in the Planck-order rebuild (work item ID-TOOLBOX, stage 2), by agreed derivation.
    return deconvolve_called(y, R, [str(m) for m in M], counts=c, boot=D21.BOOT if boot is None else boot, seed=D21.SEED if seed is None else seed, ucol=u, bcol=bg)


def _bh_called(p, q=0.05):
    """Benjamini-Hochberg at q on one-sided p-values: True for the cells called present."""
    p = np.asarray(p); n = len(p); o = np.argsort(p); ok = p[o] <= q * np.arange(1, n + 1) / n
    k = int(np.max(np.nonzero(ok)[0]) + 1) if ok.any() else 0; called = np.zeros(n, bool); called[o[:k]] = True; return called


_UNK = {}


def unknown_level_v3(M):
    """The unknown cell's level at each v3 marker (stage_deconv_tools.unknown_column: the law's level of the state most atlas cells carry there,
    at the marker's median looseness and the atlas cells' median loose share, kappa pooled), as a Series on the marker names M; None when the
    atlas layout is not available. Cached per atlas."""
    import stage_deconv_tools as DT, stage_law_constants as LC, stage_iamcell_atlas as V3
    root = V3.root(None)
    if root is None: return None
    key = (root, len(M))
    if key not in _UNK:
        Rt = DT.load_v3()
        if Rt is None: _UNK[key] = None; return None
        lay = DT.marker_layout(Rt)
        if lay is None or not np.isfinite(np.asarray(lay["L"], float)).any(): _UNK[key] = None; return None
        Lu = float(np.nanmedian(lay["L"])); xu = np.nanmedian(lay["x"], axis=1); xu = np.where(np.isfinite(xu), xu, LC.L_STAR)
        col, _ = DT.unknown_column(Rt["A"], DT.unknown_states(xu, Lu, LC.KAPPA_POOLED), lay["cls"])
        _UNK[key] = pd.Series(col, index=[str(int(k)) for k in Rt["cpg"]])
    u = _UNK[key]
    return None if u is None else u.reindex([str(m) for m in M])


def background_level_v3(M):
    """The plasma background's level at each v3 marker (AT17, the CMB foreground template): a fully unmethylated writer, at the law's stray level
    1/(1 + D(x, L, kappa)) at the marker's median looseness and the atlas cells' median loose share. None without the atlas layout."""
    import stage_deconv_tools as DT, stage_law_constants as LC, stage_iamcell_atlas as V3
    if V3.root(None) is None: return None
    key = ("bg", V3.root(None), len(M))
    if key not in _UNK:
        Rt = DT.load_v3(); lay = None if Rt is None else DT.marker_layout(Rt)
        if lay is None or not np.isfinite(np.asarray(lay["L"], float)).any(): _UNK[key] = None; return None
        Lu = float(np.nanmedian(lay["L"])); xu = np.nanmedian(lay["x"], axis=1); xu = np.where(np.isfinite(xu), xu, LC.L_STAR)
        _UNK[key] = pd.Series(np.asarray(LC.STRAY_DOMAIN(xu, Lu, LC.KAPPA_POOLED), float), index=[str(int(k)) for k in Rt["cpg"]])
    u = _UNK[key]
    return None if u is None else u.reindex([str(m) for m in M])


def prepare_v3(Ccpg, M, r=None, axis_max=200000, law_axis=None, cells=None):
    """Stages 1-3 of identification, before the call (ID-TOOLBOX, 2026-12-13; Planck's order: mask, calibrate on a signal known from physics,
    noise model from the data's own splits). Ccpg: the per-CpG counter (stage_law_sphere.count_pat_cpg); M: the Deconvolver's marker CpGs.
      1. Masks (AT16): markers on a set-aside bit (sex chromosomes, chrM, allelic candidates) leave the call, as Planck masks the Galactic plane
         before it calibrates. The axis CpGs below are masked the same way.
      2. The platform calibration line (B07 with A11): level_read = a + b level_law, read on the atlas's all-held and all-bare CpGs (AT24),
         which every cell holds alike and so carry no identity; their expected levels are the law's (tier1 law_level, median over the cells).
         b < 1 is a gain below 1 or an admixture of fully unmethylated DNA (the plasma background): on bisulfite levels the two act the same,
         y = (1 - beta) level + beta stray, so the line removes the background before the call. a is the false-mark offset.
      3. Noise: the sample's own overdispersion phi from its two read halves at the markers (measure_phi); each marker's calls enter the call's
         weights as calls / phi.
    Returns dict(markers, levels, counts, line, record). law_axis: (held level, bare level) to use instead of the atlas layer (planted checks)."""
    import stage_atlas_layers as SAL, stage_iamcell_atlas as V3, stage_deconv_tools as DT
    rec = dict(stage="identification, stages 1-3 (mask, calibration line, noise)")
    idx = np.array([int(k) for k in M], np.int64)
    meth = np.asarray(Ccpg["meth_a"], float) + np.asarray(Ccpg["meth_b"], float)
    calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); n = len(calls) - 2
    root = V3.root(r) if law_axis is None else None
    mk = aside = None
    if root is not None:
        try: _, aside = SAL.mask_bits(root); mk, _ = SAL.mask_index(root, n)
        except Exception as e: rec["mask"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:160])
    if mk is not None:
        bad = (mk[np.clip(idx, 0, len(mk) - 1)] & aside) > 0
        rec["mask"] = dict(status="OK", markers_in=int(len(idx)), markers_masked=int(bad.sum()))
        idx = idx[~bad]
    else: rec.setdefault("mask", dict(status="NOT_AVAILABLE", reason="no atlas mask layer: every marker kept"))
    line = dict(status="NOT_AVAILABLE", a=0.0, b=1.0, applied=False)
    try:
        if law_axis is not None: ah, ab, lh, lb = law_axis["held"], law_axis["bare"], law_axis["law_held"], law_axis["law_bare"]
        else:
            Z = np.load(V3.tier0("percell_ref_v3.npz", r=root)); ah = np.asarray(Z["allheld"], np.int64); ab = np.asarray(Z["allbare"], np.int64)
            ah = ah[(ah >= 1) & (ah <= n)]; ab = ab[(ab >= 1) & (ab <= n)]
            if mk is not None: ah = ah[(mk[ah] & aside) == 0]; ab = ab[(mk[ab] & aside) == 0]
            ah = ah[calls[ah] > 0]; ab = ab[calls[ab] > 0]
            ah = ah[:: max(1, len(ah) // axis_max)]; ab = ab[:: max(1, len(ab) // axis_max)]
            Lh = SAL._levels_at(root, ah, cells); Lb = SAL._levels_at(root, ab, cells)
            lh = Lh.median(1).reindex(ah).to_numpy(float); lb = Lb.median(1).reindex(ab).to_numpy(float)
        ah, ab = np.asarray(ah, np.int64), np.asarray(ab, np.int64); lh, lb = np.asarray(lh, float), np.asarray(lb, float)
        kh, kb = np.isfinite(lh) & (calls[ah] > 0), np.isfinite(lb) & (calls[ab] > 0)
        Nh, Nb = calls[ah][kh].sum(), calls[ab][kb].sum()
        if Nh < 1000 or Nb < 1000: raise ValueError(f"too few calls on the axis CpGs (held {Nh:.0f}, bare {Nb:.0f}; at least 1,000 each)")
        ho, bo = meth[ah][kh].sum() / Nh, meth[ab][kb].sum() / Nb
        hl = float((lh[kh] * calls[ah][kh]).sum() / Nh); bl = float((lb[kb] * calls[ab][kb]).sum() / Nb)
        b = (ho - bo) / (hl - bl); a = bo - b * bl
        sh, sb = np.sqrt(ho * (1 - ho) / Nh), np.sqrt(bo * (1 - bo) / Nb)
        se_b = float(np.sqrt(sh ** 2 + sb ** 2) / (hl - bl)); se_a = float(np.sqrt(sb ** 2 + (bl * se_b) ** 2))
        line = dict(status="OK", a=round(float(a), 6), b=round(float(b), 6), se_a=round(se_a, 6), se_b=round(se_b, 6), applied=True,
                    held_axis=dict(cpgs=int(kh.sum()), calls=int(Nh), read=round(float(ho), 6), law=round(hl, 6)),
                    bare_axis=dict(cpgs=int(kb.sum()), calls=int(Nb), read=round(float(bo), 6), law=round(bl, 6)),
                    unmethylated_admixture_or_gain=round(float(1 - b), 6), unmethylated_admixture_or_gain_se=round(se_b, 6),
                    held_axis_loss_ratio=round(float((1 - ho) / (1 - hl)), 5) if hl < 1 else None,
                    certificate="the laboratory's line on CpGs every cell holds alike: a (false marks), b (gain, or 1 - the unmethylated admixture), and the held-axis loss ratio (the laboratory's held-call term with any admixture in it), each with its standard error",
                    what="level_read = a + b level_law on CpGs every cell holds alike; the call reads (level - a) / b")
    except Exception as e: line = dict(status="NOT_AVAILABLE", a=0.0, b=1.0, applied=False, reason=f"{type(e).__name__}: {e}"[:200])
    try:
        sub = dict(meth_a=np.asarray(Ccpg["meth_a"], float)[idx], calls_a=np.asarray(Ccpg["calls_a"], float)[idx],
                   meth_b=np.asarray(Ccpg["meth_b"], float)[idx], calls_b=np.asarray(Ccpg["calls_b"], float)[idx])
        _m = DT.measure_phi(sub, min_calls=2); ph = float(_m.get("phi") or 1.0)
        ph = max(1.0, ph) if np.isfinite(ph) else 1.0; _u = int(_m.get("units") or 0); _lim = 1 + 2 * np.sqrt(2.0 / max(_u, 1))
        rec["noise"] = dict(status="OK", phi=round(ph, 4), phi_raw=_m.get("phi_raw"), units=_u, source="the sample's two read halves at the markers",
                            null_test=dict(rule="the half-difference reads counting alone: phi within 1 + 2 sqrt(2/units)", limit=round(float(_lim), 4), passed=bool((_m.get("phi_raw") or ph) <= _lim)))
    except Exception as e: ph = 1.0; rec["noise"] = dict(status="NOT_AVAILABLE", phi=1.0, reason=f"{type(e).__name__}: {e}"[:160])
    nn = calls[idx]; ok = nn > 0; idx, nn = idx[ok], nn[ok]
    y = meth[idx] / nn
    rec.update(line=line, markers_used=int(len(idx)))
    return dict(markers=[str(k) for k in idx], levels={str(k): float(v) for k, v in zip(idx, y)}, counts={str(k): float(v / ph) for k, v in zip(idx, nn)},
                line=line, record=rec)


def apply_line(levels, line):
    """Stage 2 applied: the call reads (level - a) / b, clipped to [0, 1], when the line was read; levels unchanged otherwise."""
    if not line or not line.get("applied"): return levels
    a, b = float(line["a"]), float(line["b"])
    if not (b > 0.2): return levels
    return {k: float(min(1.0, max(0.0, (v - a) / b))) for k, v in levels.items()}



def counts_on_line(counts, line):
    """The effective calls on the calibrated scale: a level divided by b has its counting variance multiplied by 1/b^2, so each marker's
    effective calls are n b^2 (the weights then carry the calibration's own stretch of the noise). Unchanged when the line was not applied."""
    if not line or not line.get("applied") or counts is None: return counts
    b = float(line["b"])
    if not (b > 0.2): return counts
    return {k: float(v) * b * b for k, v in counts.items()} if isinstance(counts, dict) else counts * (b * b)

HALF_BLOCK = 10000   # CpGs per alternating genome block for the marker halves (about 1 Mb; 2026-12-14)

def deconvolve_called(beta, R, M, counts=None, boot=200, seed=2026, lab_sd=0.02, ucol=None, bcol=None, site_num=None):
    """The Deconvolver's sequencing solver (register DECONV-SOLVER OPTION E RESULT, 2026-12-11; W5's bars met: pure 74/74, absent-cell intervals
    contain 0 in 100 %, planted shares inside 94.7 %, no share below 0, sum 1).
    1. Main's signed-off fit: weighted non-negative least squares on every cell (stage_deconv_v21._solve), normalized; its interval from resampled
       refits (marker sites resampled, each cell's profile redrawn from the reference's person spread), re-centered on the point.
    2. Cells called present: Benjamini-Hochberg q <= 0.05 on z = f / se and f >= 2 se (se from step 1's interval), as main's toolkit calls them.
    3. The called cells refitted alone and normalized: absent cells no longer take a sliver each from the present ones (that sliver made present
       shares read about 0.009 low).
    4. The interval from bootstrapping the WHOLE procedure (fit, calling and refit in every replicate; a cell not called in a replicate counts 0
       there), re-centered on the point and floored at 0, so the uncertainty of which cells are present enters every share's interval."""
    import stage_deconv_v21 as D21
    from scipy.stats import norm
    cells = list(R["cells"]); K = len(cells)
    y = pd.Series(beta).reindex(M).astype(float); m = y.notna().values; sites = np.array(M)[m]
    nn = None if counts is None else pd.Series(counts).reindex(M).astype(float).values[m]
    A = R["mu"].loc[sites].values.astype(float); S = R["sd"].loc[sites].values.astype(float); yy = y.values[m]
    U = None if ucol is None else pd.Series(ucol).reindex(M).astype(float).values[m]   # UNKNOWN-CELL (2026-12-13): the unknown cell's law levels
    if U is not None and np.isfinite(U).all():
        A = np.column_stack([A, U]); S = np.column_stack([S, np.median(S, 1)])   # present in every fit; never called away; its spread the cells' median
    else: U = None
    Bg = None if bcol is None else pd.Series(bcol).reindex(M).astype(float).values[m]   # the plasma background (AT17): a foreground, always kept
    if Bg is not None and np.isfinite(Bg).all(): A = np.column_stack([A, Bg]); S = np.column_stack([S, np.zeros(len(Bg))])
    else: Bg = None
    KB = K + (U is not None)   # the background's column index when present
    KU = A.shape[1]   # the atlas cells, plus the unknown cell when its column is present
    full = R.get("spread", "mean_only") == "full"; lab_w = 0.0 if full else lab_sd
    norm1 = lambda g: g / g.sum() if g.sum() > 0 else g
    f = D21._solve(yy, A, S, lab_w, n=nn); tot = float(f.sum()); sh = norm1(f); rng = np.random.default_rng(seed); B = [sh]
    for _ in range(boot):
        i = rng.integers(0, len(yy), len(yy)); Ai = A[i]
        if full: Ai = np.clip(Ai + rng.normal(0, 1, Ai.shape) * S[i], 0, 1)
        B.append(norm1(D21._solve(yy[i], Ai, S[i], lab_w, n=None if nn is None else nn[i])))
    B = np.array(B); med = np.median(B, 0)
    lo = np.maximum(sh + (np.percentile(B, 2.5, 0) - med), 0.0); hi = np.maximum(sh + (np.percentile(B, 97.5, 0) - med), 0.0)
    se = np.maximum((hi - lo) / (2 * 1.96), 1e-9)
    def call(fa):   # the atlas cells called present, Benjamini-Hochberg over the atlas cells; the unknown cell, when present, is always kept
        c = np.zeros(KU, bool); c[:K] = _bh_called(1 - norm.cdf(fa[:K] / se[:K])) & (fa[:K] >= 2 * se[:K])
        c[K:] = True   # the unknown cell and the background are always kept
        return c
    def refit(yv, Av, Sv, nv, sel):
        out = np.zeros(KU); sup = np.flatnonzero(sel)
        if len(sup) == 0: return out
        g = D21._solve(yv, Av[:, sup], Sv[:, sup], lab_w, n=nv); out[sup] = norm1(g); return out
    c0 = call(sh)
    def _var(yv, Av, Sv, nv, g, sup):   # each marker's variance at the fitted mixture: the cells' person spread, the laboratory term, counting
        p = np.clip(Av[:, sup] @ g, 1e-4, 1 - 1e-4) if len(sup) else np.full(len(yv), 0.5)
        v = (Sv[:, sup] ** 2 * g[None, :] ** 2).sum(1) + lab_w ** 2 if len(sup) else np.full(len(yv), lab_w ** 2)
        return p, v + (p * (1 - p) / np.maximum(nv, 1.0) if nv is not None else 0.0)
    def confirm(yv, Av, Sv, nv, sel):   # stage 6 (ID-TOOLBOX): each called atlas cell kept only on its own stacked evidence, independent of its share
        keep = sel.copy(); z_of = {}
        for k in np.flatnonzero(sel[:K]):
            o_ = keep.copy(); o_[k] = False; sup = np.flatnonzero(o_)
            g = D21._solve(yv, Av[:, sup], Sv[:, sup], lab_w, n=nv) if len(sup) else np.zeros(0)
            p, v = _var(yv, Av, Sv, nv, g, sup); d = Av[:, k] - p   # k's contrast against what the others predict there (stacking, matched weights)
            den = float(np.sqrt((d ** 2 / v).sum())); z = float((d * (yv - p) / v).sum() / den) if den > 0 else 0.0
            z_of[cells[k]] = round(z, 3)
            if z < 2: keep[k] = False
        return keep, z_of
    c0, Zc = confirm(yy, A, S, nn, c0); rejected = call(sh) & ~c0; rejected[K:] = False
    banana = dict(status="NOT_RUN"); lineages = []; _blo = _bhi = None
    try:   # stage 6, faint shares (the banana: CosmoMC's bounded posterior at the zero wall) and cells the data cannot separate (lineages, Fisher)
        import stage_deconv_tools as _DT
        _s = np.flatnonzero(sh > 0); _p, _v = _var(yy, A, S, nn, sh[_s], _s); W_ = 1.0 / _v
        Hf = A.T @ (A * W_[:, None]); bf = A.T @ (W_ * yy)
        Dr = _DT.sample_simplex(Hf, bf, np.clip(sh, 1e-6, None), n_sweeps=300, burn=75, thin=3, seed=seed)
        pm, psd = Dr.mean(0), Dr.std(0); q95 = np.percentile(Dr, 95, 0); lo_, hi_ = np.percentile(Dr, 2.5, 0), np.percentile(Dr, 97.5, 0); _blo, _bhi = lo_, hi_
        names = cells + (["unknown cell"] if U is not None else []) + (["plasma background"] if Bg is not None else [])
        rd = {}
        for k in range(KU):
            if not (c0[k] or k >= K or sh[k] > 1e-3): continue
            det = bool(psd[k] > 0 and pm[k] / psd[k] >= 2)
            rd[names[k]] = (dict(reading="detected", mean=round(float(pm[k]), 5), interval_95=[round(float(lo_[k]), 5), round(float(hi_[k]), 5)]) if det
                            else dict(reading="not detected", upper_limit_95=round(float(q95[k]), 5), mean=round(float(pm[k]), 5)))
            if k < K and c0[k] and not det: c0[k] = False; rejected[k] = True   # a faint called cell the bounded posterior does not hold above zero
        banana = dict(status="OK", rule="each faint share read on the simplex posterior (flat prior, the zero wall kept): detected when its mean is at least 2 posterior standard deviations above 0; otherwise reported as an upper limit (95 %) and not called",
                      draws=int(len(Dr)), cells=rd,
                      samples={names[k]: [round(float(x), 6) for x in Dr[:, k]] for k in range(KU) if names[k] in rd})   # 2026-12-15: the posterior draws, so each found cell's score carries its share's own uncertainty (Planck's stage 8)
        cl = [k for k in range(K) if c0[k]]
        if len(cl) >= 2:
            Rr = np.corrcoef(Dr[:, cl].T); par = list(range(len(cl)))
            def _f(i):
                while par[i] != i: par[i] = par[par[i]]; i = par[i]
                return i
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    if np.isfinite(Rr[i, j]) and Rr[i, j] <= _DT.LINEAGE_RHO: par[_f(i)] = _f(j)
            G = {}
            for i in range(len(cl)): G.setdefault(_f(i), []).append(cl[i])
            for g in G.values():
                if len(g) < 2: continue
                ssum = Dr[:, g].sum(1)
                lineages.append(dict(cells=[cells[k] for k in g], share=round(float(ssum.mean()), 5), interval_95=[round(float(np.percentile(ssum, 2.5)), 5), round(float(np.percentile(ssum, 97.5)), 5)],
                                     what="cells whose shares the data cannot separate (posterior correlation at or below the lineage convention): their summed share is the reading; each one's share is not"))
    except Exception as _e_b: banana = dict(status="ERROR", reason=f"{type(_e_b).__name__}: {_e_b}"[:200])
    point = refit(yy, A, S, nn, c0) if c0[:K].any() else sh.copy()
    _sp = np.flatnonzero(point > 0); _p, _v = _var(yy, A, S, nn, point[_sp], _sp); _zr = (yy - _p) / np.sqrt(_v)   # stage 5: the confidence map
    _fl = np.abs(_zr) > 3.89   # two-sided 1e-4 per marker (Commander's chi2 confidence mask): where the named cells cannot explain the sample
    conf = dict(markers=int(len(yy)), flagged=int(_fl.sum()), flagged_share=round(float(_fl.mean()), 5), expected_share=1e-4,
                flagged_markers=[str(x) for x in sites[_fl][:200]], chi2_per_marker=round(float((_zr ** 2).mean()), 4),
                what="markers whose level the called cells, the unknown cell and the noise model cannot explain (|z| > 3.89): an unnamed writer, or the person's own departure")
    second = {}
    try:   # stage 5, a second method beside the call (as Planck runs NILC beside Commander): the unconstrained inverse-variance (GLS, ILC-type) solution
        _w2 = 1.0 / _v; _H = A.T @ (A * _w2[:, None]); _Hi = np.linalg.pinv(_H); _g = _Hi @ (A.T @ (_w2 * yy)); _gs = np.sqrt(np.clip(np.diag(_Hi), 0, None))
        for k in np.flatnonzero(c0[:K]):
            second[cells[k]] = dict(share=round(float(_g[k]), 5), se=round(float(_gs[k]), 5), agrees=bool(_g[k] >= 2 * _gs[k]))
    except Exception as _e_s: second = dict(status="ERROR", reason=f"{type(_e_s).__name__}: {_e_s}"[:160])
    halves = {}
    try:   # family 2 (2026-12-14): the call on two disjoint halves of the markers, alternating genome blocks of HALF_BLOCK CpGs, as Planck reads half-missions
        _nums = [(site_num.get(x) if site_num is not None else int(float(x))) for x in sites]   # arrays: each probe's CpG number from the atlas's key
        _hb = np.asarray([(int(v) // HALF_BLOCK) % 2 if v is not None and v == v else (abs(hash(str(x))) % 2) for v, x in zip(_nums, sites)]); _out = {}
        for h in (0, 1):
            ix = np.flatnonzero(_hb == h)
            if len(ix) < 50: raise ValueError(f"half {h} has {len(ix)} markers")
            _sp2 = np.flatnonzero(sh > 0); _p2, _v2 = _var(yy[ix], A[ix], S[ix], None if nn is None else nn[ix], sh[_sp2], _sp2)
            _w3 = 1.0 / _v2; _H3 = A[ix].T @ (A[ix] * _w3[:, None]); _Hi3 = np.linalg.pinv(_H3); _se3 = np.sqrt(np.clip(np.diag(_Hi3), 0, None))
            _f3 = norm1(D21._solve(yy[ix], A[ix], S[ix], lab_w, n=None if nn is None else nn[ix]))
            _out[h] = (_f3, _se3, len(ix))
        for k in np.flatnonzero(c0[:K]):
            fa, sa, fb, sb = _out[0][0][k], _out[0][1][k], _out[1][0][k], _out[1][1][k]
            halves[cells[k]] = dict(share_a=round(float(fa), 5), se_a=round(float(sa), 5), share_b=round(float(fb), 5), se_b=round(float(sb), 5),
                                    called_both=bool(fa >= 2 * sa and fb >= 2 * sb), shows_in_both=bool(fa >= sa and fb >= sb), agree=bool(abs(fa - fb) <= 2 * np.sqrt(sa ** 2 + sb ** 2)))
        halves = dict(status="OK", markers=[_out[0][2], _out[1][2]], block_cpgs=HALF_BLOCK, cells=halves,
                      rule="each half fitted alone (the signed-off fit), as Planck reads half-missions: detection stays with the full call; a cell is supported when it shows in each half (share >= 1 SE there) and the two halves agree within 2 combined SE; called_both (>= 2 SE in each) is reported beside")
    except Exception as _e_h: halves = dict(status="ERROR", reason=f"{type(_e_h).__name__}: {_e_h}"[:160])
    rel = {}
    try:   # stage 4: each called cell's reliability by injection (Planck's Monte Carlo quality assessment): the fitted mixture redrawn at the sample's own calls, the cell at its share
        _rg = np.random.default_rng(seed + 7); _nn = np.maximum(nn if nn is not None else np.full(len(yy), 20.0), 1).astype(int); _pp = np.clip(A[:, _sp] @ point[_sp], 0, 1)
        for k in np.flatnonzero(c0[:K]):
            hit = 0
            for _ in range(20):
                ys = _rg.binomial(_nn, _pp) / _nn; kk, zz = confirm(ys, A, S, nn, c0.copy()); hit += bool(kk[k])
            rel[cells[k]] = round(hit / 20, 2)
    except Exception as _e_r: rel = dict(status="ERROR", reason=f"{type(_e_r).__name__}: {_e_r}"[:160])
    confirmation = dict(halves=halves, rule="a called atlas cell is kept only when its own stacked evidence, against the mixture the other called cells predict, reads z >= 2 (k = 2)", reliability_by_injection=rel, second_method=second,
                        z=Zc, rejected=[cells[k] for k in np.flatnonzero(rejected[:K])], banana=banana, lineages=lineages)
    def _unk(pt, lo_=None, hi_=None):
        if U is None: return dict(status="NOT_AVAILABLE", reason="the atlas layout is not available: no unknown-cell column")
        d = dict(status="OK", share=round(float(pt[K]), 5), all_cell_fit=round(float(sh[K]), 5), name="unknown cell type (the law's levels in the majority state at each marker)")
        if lo_ is not None: d.update(interval_95=[round(float(lo_[K]), 5), round(float(hi_[K]), 5)], detected=bool(lo_[K] > 0))
        return d
    if boot <= 0:   # the point estimate only (as main's boot = 0)
        return dict(shares={c: float(v) for c, v in zip(cells, point)}, raw_sum=tot, interval_95={c: [float(v), float(v)] for c, v in zip(cells, point)},
                    all_cell_fit={c: float(v) for c, v in zip(cells, sh)}, called=[cells[k] for k in np.flatnonzero(c0[:K])], sites_used=int(m.sum()), boot=0, unknown_cell=_unk(point),
                    share_sum=float(point.sum()), min_share=float(point.min()), solver="called-cell refit (point only)", confirmation=confirmation, confidence_map=conf)
    _gn = [(site_num.get(x) if site_num is not None else int(float(x))) for x in sites]   # arrays: probes ordered by their CpG number
    _o = np.argsort(np.array([int(v) if v is not None and v == v else 10 ** 12 for v in _gn]), kind="stable"); _nb = max(1, len(yy) // 50)   # markers in genomic order, blocks of 50 (covariance along the genome)
    def _blocks(rg):
        e_ = np.linspace(0, len(yy), _nb + 1).astype(int); pick = rg.integers(0, _nb, _nb)
        return np.concatenate([_o[e_[b_]:e_[b_ + 1]] for b_ in pick])
    rng2 = np.random.default_rng(seed + 2); Bs = []
    for _ in range(boot):
        i = _blocks(rng2); Ai = A[i]; Si = S[i]; ni = None if nn is None else nn[i]
        if full: Ai = np.clip(Ai + rng2.normal(0, 1, Ai.shape) * Si, 0, 1)
        fa = norm1(D21._solve(yy[i], Ai, Si, lab_w, n=ni)); ci = call(fa) & ~rejected; Bs.append(refit(yy[i], Ai, Si, ni, ci) if ci[:K].any() else fa)
    Bs = np.array(Bs); mB = np.median(Bs, 0)
    l2 = np.maximum(point + np.percentile(Bs, 2.5, 0) - mB, 0.0); h2 = np.maximum(point + np.percentile(Bs, 97.5, 0) - mB, 0.0)
    if _blo is not None:   # each called share's interval: the wider of its two evaluations, the whole-procedure block bootstrap and the bounded posterior
        for k in np.flatnonzero(c0[:K]): l2[k] = min(l2[k], max(float(_blo[k]), 0.0)); h2[k] = max(h2[k], float(_bhi[k]))
    return dict(shares={c: float(v) for c, v in zip(cells, point)}, raw_sum=tot, interval_95={c: [float(a), float(b)] for c, a, b in zip(cells, l2, h2)},
                all_cell_fit={c: float(v) for c, v in zip(cells, sh)}, called=[cells[k] for k in np.flatnonzero(c0[:K])], sites_used=int(m.sum()),
                unknown_cell=_unk(point, l2, h2), background=(None if Bg is None else dict(status="OK", share=round(float(point[KB]), 5), all_cell_fit=round(float(sh[KB]), 5),
                    interval_95=[round(float(l2[KB]), 5), round(float(h2[KB]), 5)], detected=bool(l2[KB] > 0), level_median=round(float(np.median(Bg)), 5), name="plasma background (fully unmethylated, at the law's stray level)")), lab_sd=R.get("lab_sd", lab_sd), spread=R.get("spread", "mean_only"), boot=boot, share_sum=float(point.sum()), min_share=float(point.min()),
                solver="called-cell refit with whole-procedure bootstrap (option E), candidates confirmed by their own stacked evidence", confirmation=confirmation, confidence_map=conf)

DECONV_DROP = ()   # 2026-11-03 (run_sample.py --deconv-drop; development, diagnosis only): cells held out of the Deconvolver's sequencing reference

def metaa_reference(piece_dirs, out):
    """2026-10-29 (plan 35.30; author: the right ruler for each kind of instrument): each cell's IAM Sequencing Atlas values at its Met-A identity
    sites (the same sites, chosen by Met-A's rule on IAM-Atlas v2.1, so Met-A stays one instrument), as a long table: cell, probe, cpg and every
    stored column (uint16 as built; levels x 10,000, 65535 blank). Small enough to sit in the chain (Runtime Matrices/Seq_Atlas)."""
    import glob, pyarrow.parquet as pq, pandas as pd, stage_metaa_atlas as SA
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"]
    F = sorted(f for d in piece_dirs for f in glob.glob(os.path.join(d, "piece_*.parquet")))
    cells = sorted({c.rsplit("|", 1)[0] for f in F for c in pq.read_schema(f).names if c.endswith("|level")})
    want = {}; skipped = []
    for c in cells:
        try: S = [s for s in SA.identity_sites(c) if s in K.index]
        except KeyError: skipped.append(c); continue   # not a cell of IAM-Atlas v2.1 (the provisional megakaryocyte column): no Met-A sites
        want[c] = pd.Series(K.reindex(S).to_numpy(np.int64), index=S)
    cells = [c for c in cells if c in want]
    allc = np.unique(np.concatenate([v.to_numpy() for v in want.values()])); parts = []
    for f in F:
        sch = pq.read_schema(f).names; here = [c for c in cells if f"{c}|level" in sch]
        T = pq.read_table(f, columns=["cpg"] + [f"{c}|{x}" for c in here for x in METAA_COLS if f"{c}|{x}" in sch]).to_pandas()
        T = T[T.cpg.isin(allc)].set_index("cpg")
        if T.empty: continue
        for c in here:
            w = want[c]; w = w[w.isin(T.index)]
            if w.empty: continue
            X = T.loc[w.to_numpy(), [f"{c}|{x}" for x in METAA_COLS if f"{c}|{x}" in T.columns]]; X.columns = [x.rsplit("|", 1)[1] for x in X.columns]
            X.insert(0, "probe", w.index.to_numpy()); X.insert(0, "cell", c); parts.append(X.reset_index())
    R = pd.concat(parts, ignore_index=True).sort_values(["cell", "probe"]); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); R.to_parquet(out, index=False)
    return dict(cells=len(cells), rows=int(len(R)), per_cell=R.groupby("cell").size().astype(int).to_dict(), skipped_not_in_v21=skipped, output=os.path.basename(out))

FLOOR_SITES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "floor_sites_v1.parquet")
FLOOR_RULE = dict(unmarked_max=0.05, marked_min=0.95, min_reads=20)   # amended before any sample was read: 0.01 / 0.99 gave 4 sites (disclosed)

def floor_sites(piece_dirs, out, rule=FLOOR_RULE):
    """2026-10-29 (plan 35.30): the library floor's sites. Among IAM-Atlas v2.1's sites (its sequencing key), the CpGs where every cell of the
    IAM Sequencing Atlas (the 56 cells; the provisional megakaryocyte column is not used) has at least min_reads reads and a pooled level at or
    below unmarked_max (side 'unmarked') or at or above marked_min (side 'marked'). There a healthy cell carries no information, so an opposite
    call in a sample is the library's own: unconverted DNA, sequencing error, damage. Writes probe, cpg, side."""
    import glob, pyarrow.parquet as pq, pandas as pd, stage_metaa_atlas as SA
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe")
    K = K.drop_duplicates("loyfer_cpg_index").set_index("loyfer_cpg_index")["probe"]
    F = sorted(f for d in piece_dirs for f in glob.glob(os.path.join(d, "piece_*.parquet")))
    parts = []; ncell = None
    for f in F:
        sch = pq.read_schema(f).names; cells = sorted({c.rsplit("|", 1)[0] for c in sch if c.endswith("|level")} - {"megakaryocytes"})
        if not cells: continue   # the provisional megakaryocyte column's own pieces hold no other cell
        ncell = ncell or len(cells)
        T = pq.read_table(f, columns=["cpg"] + [f"{c}|{x}" for c in cells for x in ("reads", "meth")]).to_pandas(); T = T[T.cpg.isin(K.index)]
        if T.empty: continue
        R = np.stack([T[f"{c}|reads"].to_numpy() for c in cells], 1).astype(np.float64); M = np.stack([T[f"{c}|meth"].to_numpy() for c in cells], 1).astype(np.float64)
        ok = (R != BLANK) & (M != BLANK) & (R >= rule["min_reads"]); lv = np.where(ok, M / np.where(ok, R, 1), np.nan); allok = ok.all(1)
        un = allok & (np.nanmax(lv, 1) <= rule["unmarked_max"]); mk = allok & (np.nanmin(lv, 1) >= rule["marked_min"])
        cp = T.cpg.to_numpy()
        for side, k in (("unmarked", un), ("marked", mk)):
            if k.any(): parts.append(pd.DataFrame(dict(probe=K.reindex(cp[k]).to_numpy(), cpg=cp[k], side=side)))
    D = pd.concat(parts, ignore_index=True).sort_values("cpg"); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); D.to_parquet(out, index=False)
    return dict(rule=rule, cells=ncell, sites=int(len(D)), by_side=D.side.value_counts().astype(int).to_dict(), output=os.path.basename(out))

INPUT_FLOORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "input_floors_v1.parquet")
FLOORS_FILE = None   # 2026-11-02: a constructed floors file (run_sample.py --input-floors), for synthetics

def input_floors(samples_csv, out):
    """2026-11-02 (the laboratory floor): every atlas input's library floor (library_floor, from its own .beta at the floor sites), as a table
    gsm, cell, half, floor (the unmarked side's rate), calls. samples_csv: gsm, cell, half, file (a local path or the GEO address)."""
    import pandas as pd, tempfile, urllib.request
    S = pd.read_csv(samples_csv); D = pd.read_parquet(FLOOR_SITES); rows = []
    K = D[["probe", "cpg"]].drop_duplicates("probe")
    for r in S.itertuples():
        f = str(r.file).strip(); tmp = None
        if f.startswith(("http", "ftp")):
            tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(f)); urllib.request.urlretrieve(f, tmp); f = tmp
        a = np.fromfile(f, np.uint8).reshape(-1, 2).astype("float64"); m, n = a[K.cpg.to_numpy() - 1, 0], a[K.cpg.to_numpy() - 1, 1]
        with np.errstate(all="ignore"): b = pd.Series(np.where(n > 0, m / n, np.nan), index=K.probe.to_numpy())
        lf = library_floor(b, pd.Series(n, index=K.probe.to_numpy()))
        rows.append(dict(gsm=str(r.gsm).strip(), cell=str(r.cell).strip(), half=str(r.half).strip(), floor=(lf.get("unmarked") or {}).get("rate"), calls=(lf.get("unmarked") or {}).get("calls")))
        if tmp: os.remove(tmp)
        print(rows[-1]["gsm"], rows[-1]["floor"], flush=True)
    pd.DataFrame(rows).to_parquet(out, index=False); return dict(inputs=len(rows), output=os.path.basename(out))

def floors_of(gsms):
    """The library floor of each named atlas input (input_floors_v1.parquet, or FLOORS_FILE); NaN where not recorded."""
    import pandas as pd
    p = FLOORS_FILE or INPUT_FLOORS
    if not os.path.exists(p): return pd.Series(np.nan, index=list(gsms))
    return pd.read_parquet(p).drop_duplicates("gsm").set_index("gsm").floor.reindex(list(gsms))

def half_floor(half=None):
    """The mean library floor of the atlas inputs in one sealed half (every input when no half), the floor of that half's pooled reads."""
    import pandas as pd
    p = FLOORS_FILE or INPUT_FLOORS
    if not os.path.exists(p): return None
    T = pd.read_parquet(p)
    if str(half or "").upper() in ("A", "B"): T = T[T.half.str.upper() == str(half).upper()]
    return float(T.floor.mean()) if len(T) else None

def library_floor(beta, calls, path=FLOOR_SITES):
    """2026-10-29 (plan 35.30): a sequenced sample's library floor: at the floor sites, the share of opposite calls (methylated at unmarked sites,
    unmethylated at marked ones), each side and both pooled, from the sample's own calls (stage_seq_values). Development, flagged."""
    import pandas as pd
    if not os.path.exists(path): return None
    D = pd.read_parquet(path); out = dict(flag="not yet commissioned (library floor, plan 35.30)", sites=int(len(D)))
    tot_o = tot_n = 0
    for side in ("unmarked", "marked"):
        p = D[D.side == side].probe; b = pd.Series(beta).reindex(p); n = pd.Series(calls).reindex(p); g = b.notna() & n.notna() & (n > 0)
        k = (b[g] * n[g]).round(); opp = float(k.sum()) if side == "unmarked" else float((n[g] - k).sum()); nn = float(n[g].sum())
        out[side] = dict(sites_read=int(g.sum()), calls=int(nn), opposite=int(opp), rate=round(opp / nn, 6) if nn else None); tot_o += opp; tot_n += nn
    out["rate"] = round(tot_o / tot_n, 6) if tot_n else None; return out

def identity_side_table(cell, out, lo=0.2, hi=0.8):
    """2026-11-09 (development): the sites floor_by_position reads for one cell's Met-A instead of the floor: that cell's identity sites in the
    IAM Sequencing Atlas's Met-A reference (metaa_seq_reference_v1.parquet), each with the side the cell holds it on (level at most lo:
    unmarked; at least hi: marked; between: left out). The cell is the one the IAM-Deconvolver found, never the label. Writes probe, cpg, side."""
    import pandas as pd
    T = pd.read_parquet(os.path.join(os.path.dirname(FLOOR_SITES), "metaa_seq_reference_v1.parquet"), columns=["cpg", "cell", "probe", "level"])
    T = T[(T.cell == cell) & (T.level != 65535)].copy(); lv = T.level / 10000.0
    T["side"] = np.where(lv <= lo, "unmarked", np.where(lv >= hi, "marked", "")); T = T[T.side != ""]
    if T.empty: raise KeyError(f"no held identity sites for {cell!r}")
    T[["probe", "cpg", "side"]].to_parquet(out, index=False); return int(len(T))

def floor_by_position(pat, path=FLOOR_SITES, max_d=4):
    """2026-11-09 (development; the detector-split null test on sequencing, DEV-ATLAS-V21-01): a library's floor from its molecules, split by
    where each call sits on its molecule. At the floor sites (every healthy cell agrees completely), each call is opposite or not (methylated at
    an unmarked site, unmethylated at a marked one), counted by the call's distance in CpGs from the nearer outer end of its molecule (0 = the
    first or last CpG read, up to max_d and beyond) and, apart, beside a gap inside the molecule ('.' between the two reads of a pair, the
    reads' inner ends), per side as well (2026-11-10: a false C at an unmarked site and a false T at a marked one are different errors), and
    site-matched (end calls against inner calls at the same sites, Mantel-Haenszel, each side). Biology does not depend on where a CpG sits on a molecule; library chemistry at the read ends does (the M-bias of
    end repair). Counts only; nothing fitted. pat: a wgbstools .pat(.gz) file (chr, first CpG index, pattern, count)."""
    import pandas as pd, gzip
    D = pd.read_parquet(path); side = dict(zip(D.cpg.astype(np.int64), D.side)); B = {k: [0, 0] for k in list(range(max_d + 1)) + ["gap", "interior"]}
    BS = {sd: {k: [0, 0] for k in list(range(max_d + 1)) + ["gap", "interior"]} for sd in ("unmarked", "marked")}   # 2026-11-10: the same, per side
    op = gzip.open if str(pat).endswith(".gz") else open; mol = 0; SM = {}   # 2026-11-09: per site, [end opposite, end calls, inner opposite, inner calls]
    with op(pat, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4: continue
            s0, pt, n = int(p[1]), p[2], int(p[3]); L = len(pt); mol += n
            idx = [j for j, ch in enumerate(pt) if ch != "."]
            if not idx: continue
            lo, hi = idx[0], idx[-1]
            for j in idx:
                sd = side.get(s0 + j)
                if sd is None: continue
                ch = pt[j]; opp = (ch == "C") if sd == "unmarked" else (ch == "T")
                if ch not in "CT": continue
                d = min(j - lo, hi - j); k = d if d <= max_d else "interior"
                if 0 < j < L - 1 and (pt[j - 1] == "." or pt[j + 1] == ".") and k == "interior": k = "gap"
                B[k][0] += n * opp; B[k][1] += n
                if sd in BS: BS[sd][k][0] += n * opp; BS[sd][k][1] += n
                q = SM.setdefault((s0 + j, sd), [0, 0, 0, 0]); e = 0 if d == 0 else 2; q[e] += n * opp; q[e + 1] += n
    rows = {str(k): dict(calls=v[1], opposite=v[0], rate=round(v[0] / v[1], 6) if v[1] else None) for k, v in B.items()}
    end = B[0]; inn = B["interior"]
    # site-matched (Mantel-Haenszel over sites holding both end and inner calls): the end calls against the inner calls at the same sites, so the
    # mix of sites (inner calls only exist on long, CpG-dense molecules) cancels; and per side
    def mh(items):
        num = den = 0.0; ns = 0
        for eo, en, io, inn_ in items:
            if en and inn_: N = en + inn_; num += eo * inn_ / N; den += io * en / N; ns += 1
        return (round(num / den, 4) if den else None), ns
    sm = {}
    for sd in ("unmarked", "marked", "both"):
        r_, ns = mh([v for (c, s_), v in SM.items() if sd == "both" or s_ == sd]); sm[sd] = dict(end_over_inner=r_, sites=ns)
    by_side = {sd: {str(k): dict(calls=v[1], opposite=v[0], rate=round(v[0] / v[1], 7) if v[1] else None) for k, v in BS[sd].items()} for sd in BS}
    return dict(flag="not yet commissioned (floor by molecule position)", molecules=mol, by_distance_from_end=rows, by_side=by_side, site_matched=sm,
                end_over_interior=round((end[0] / end[1]) / (inn[0] / inn[1]), 4) if end[1] and inn[1] and inn[0] else None)

METAA_COUNTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "metaa_half_counts")   # metaa_half_counts_v1.parquet, built by --build seq-metaa-counts

def metaa_half_counts(samples_csv, out, ref=None):
    """2026-10-30 (Met-A site by site: 42 % of the unmarked identity sites had a reference level of exactly 0, read as exact): each cell's
    methylated and total reads at its Met-A identity sites in each sealed donor half (mA, nA, mB, nB), summed over that half's healthy inputs,
    so Met-A's expectation can carry the reference's own counting. samples_csv: gsm, title, cell, half, file (seq_atlas_inputs.csv, or a
    share of it); each .beta file is read whole once and only its own cell's identity sites are kept. Counts, never ratios; nothing fitted."""
    import pandas as pd
    R = pd.read_parquet(ref or METAA_REF, columns=["cell", "probe", "cpg"]); S = pd.read_csv(samples_csv)
    acc = {c: dict(cpg=g.cpg.to_numpy(np.int64), probe=g.probe.to_numpy(), m={"A": 0, "B": 0}, n={"A": 0, "B": 0}) for c, g in R.groupby("cell")}
    used = []
    for r in S.itertuples():
        c = str(r.cell).strip()
        if c not in acc: continue
        M, N = read_block(r.file, 0, HG19_CPGS); x = acc[c]; i = x["cpg"] - 1; h = str(r.half).strip().upper()
        x["m"][h] = x["m"][h] + M[i].astype(np.int64); x["n"][h] = x["n"][h] + N[i].astype(np.int64); used.append(r.gsm); del M, N
    parts = []
    for c, x in acc.items():
        z = np.zeros(len(x["cpg"]), np.int64); f = lambda v: v if isinstance(v, np.ndarray) else z
        parts.append(pd.DataFrame(dict(cell=c, probe=x["probe"], cpg=x["cpg"], mA=f(x["m"]["A"]), nA=f(x["n"]["A"]), mB=f(x["m"]["B"]), nB=f(x["n"]["B"]))))
    T = pd.concat(parts, ignore_index=True); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); T.to_parquet(out, index=False)
    return dict(inputs=len(used), cells=int(T.cell.nunique()), rows=int(len(T)), output=os.path.basename(out))

SPHERE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "sphere_cols")   # the sky sphere's input

def range_of_average(meth, reads, donor_sd, k):
    """2026-11-01 (checklist D4, derived, nothing fitted): each cell's pooled level at a site (meth over reads) and the 95 % range of the
    cell's average, by counting and donors. Two or more donors: standard error = donor spread (the sample standard deviation of the donors'
    levels, which already holds each donor's counting; the build leaves it blank where fewer than two donors measured the site) over the
    square root of the number of donors, the range level +/- t(0.975, k - 1) standard errors (the average of k donors: 12.71 for two, 4.30
    for three). One donor, or a blank spread: counting only, +/- 1.96. Counting's error is taken from (meth + 0.5) / (reads + 1) and is a
    used where the donors agree exactly (2026-11-01, version 3). Held inside 0 and 1. Returns level, lo, hi
    and the standard error, in levels (0..1); NaN where unmeasured."""
    from scipy.stats import t as _t
    meth = np.asarray(meth, "float64"); reads = np.asarray(reads, "float64"); p = np.where(reads > 0, meth / np.maximum(reads, 1), np.nan)
    sd = np.asarray(donor_sd, "float64"); don = np.isfinite(sd) & (k >= 2)
    # 2026-11-01 (the globe on sequencing: 77,361 neuron sites read exactly 0 or 1 and had no width): counting's error from the level with half
    # a read added each side, (meth + 0.5) / (reads + 1), so n reads never pin a level finer than about one read; the average of k donors is
    # never known better than its pooled counting allows. Version 3: where the donors differ their spread already holds counting and is
    # used as it is (t quantile); where they agree exactly (spread 0) counting is used (1.96). Version 2 (the larger of the two everywhere) is set aside.
    pj = np.where(reads > 0, (meth + 0.5) / (reads + 1), np.nan); cnt = np.sqrt(pj * (1 - pj) / np.maximum(reads, 1))
    sdk = sd / np.sqrt(max(k, 1)); use_d = don & (sdk > 0)   # version 3 (2026-11-01): counting only where the donors agree exactly (their spread, 0, says nothing)
    se = np.where(use_d, sdk, cnt); q = np.where(use_d, _t.ppf(0.975, max(k - 1, 1)), 1.959964)
    return p, np.clip(p - q * se, 0, 1), np.clip(p + q * se, 0, 1), se

def sphere_columns(out, cols=None, inputs=None):
    """The sky sphere's input in IAM-Atlas v2.1's layout (sites.parquet; mu, mu_lo, mu_hi, mu_se (2026-11-01: the standard error) and donor_sd
    (2026-11-01: the person-to-person spread, as stored in the array columns, for the report globe) in three parts, uint16 x 10,000, 65535 blank):
    mu is each cell's pooled level, mu_lo and mu_hi the 95 % range of its average (range_of_average). The donor count is the cell's
    number of healthy inputs (seq_atlas_inputs.csv); a site measured by fewer of them is not told apart (stated)."""
    import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, shutil, json as _j, stage_metaa_atlas as SA
    cols = cols or ARRAY_COLS; inputs = inputs or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doors", "data", "DEV_ATLAS_V21_01", "seq_atlas", "seq_atlas_inputs.csv")
    I = pd.read_csv(inputs); K = I.groupby(I.cell.str.strip()).size().to_dict(); os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(SA.ATLAS, "sites.parquet"), os.path.join(out, "sites.parquet")); one = []; dec = lambda a: np.where(a == BLANK, np.nan, a.astype("float64"))
    enc = lambda x: np.where(np.isfinite(x), np.rint(np.clip(x, 0, 1) * 1e4), BLANK).astype(np.uint16)
    for part in (1, 2, 3):
        R = {t: pq.read_table(os.path.join(cols, f"{t}_part{part}.parquet")) for t in ("meth", "reads", "donor_sd")}; M, L, Hh, SE, DS = {}, {}, {}, {}, {}
        for c in R["reads"].column_names:
            k = int(K.get(c, 1)); (one.append(c) if k < 2 else None)
            sd = dec(R["donor_sd"].column(c).to_numpy()) / 1e4
            p, lo, hi, _se = range_of_average(dec(R["meth"].column(c).to_numpy()), dec(R["reads"].column(c).to_numpy()), sd, k); M[c], L[c], Hh[c], SE[c] = enc(p), enc(lo), enc(hi), enc(_se); DS[c] = R["donor_sd"].column(c).to_numpy()
        for t, D in (("mu", M), ("mu_lo", L), ("mu_hi", Hh), ("mu_se", SE), ("donor_sd", DS)): pq.write_table(pa.table(D), os.path.join(out, f"{t}_part{part}.parquet"), compression="zstd")
    rep = dict(cells=sum(len(pq.read_schema(os.path.join(out, f"mu_part{k}.parquet")).names) for k in (1, 2, 3)), one_donor_counting_only=sorted(one),
               level="pooled (meth over reads)", range="95 % of the cell's average: donor spread / sqrt(donors) times t(0.975, donors - 1), or counting only (1.96) for one donor")
    _j.dump(rep, open(os.path.join(out, "sphere_cols.json"), "w"), indent=1); return rep

NOISE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "noise_cols")   # --build seq-noise-cols

def noise_maps(cols=None):
    """2026-11-01 (checklist C3, D1 to D3; derived, nothing fitted): the IAM Sequencing Atlas's two noise maps at IAM-Atlas v2.1's sites, per
    cell. Map 1: donor half A minus donor half B (donor-to-donor difference plus counting); map 2: read half A minus read half B over every
    donor (counting only). Returns {cell: (map1, map2)} in levels (NaN where a side is blank) and a summary row per cell: sites measured,
    each map's mean (a healthy split has none) and mean square, and the donor part (map 1's mean square minus map 2's)."""
    import pyarrow.parquet as pq
    cols = cols or NOISE_DIR; dec = lambda a: np.where(a == BLANK, np.nan, a.astype("float64") / 1e4); M, rows = {}, []
    for part in (1, 2, 3):
        T = {st: pq.read_table(os.path.join(cols, f"{st}_part{part}.parquet")) for st in ("halfA", "halfB", "readA", "readB")}
        for c in T["halfA"].column_names:
            m1 = dec(T["halfA"].column(c).to_numpy()) - dec(T["halfB"].column(c).to_numpy()); m2 = dec(T["readA"].column(c).to_numpy()) - dec(T["readB"].column(c).to_numpy())
            M[c] = (m1, m2); f1, f2 = np.isfinite(m1), np.isfinite(m2)
            ms1 = float(np.mean(m1[f1] ** 2)) if f1.any() else None; ms2 = float(np.mean(m2[f2] ** 2)) if f2.any() else None
            rows.append(dict(cell=c, sites_map1=int(f1.sum()), sites_map2=int(f2.sum()), mean_map1=round(float(m1[f1].mean()), 5) if f1.any() else None,
                             mean_map2=round(float(m2[f2].mean()), 5) if f2.any() else None, ms_map1=round(ms1, 6) if ms1 is not None else None,
                             ms_map2=round(ms2, 6) if ms2 is not None else None, donor_part=round(ms1 - ms2, 6) if ms1 is not None and ms2 is not None else None))
    return M, rows

def noise_check(cols=None, ref=METAA_REF):
    """The noise columns' known answer: at every Met-A identity site the committed reference (metaa_seq_reference_v1, built from the same
    pieces) holds the same four half values; returns the share identical, over the values both hold."""
    import pandas as pd, pyarrow.parquet as pq, stage_metaa_atlas as SA
    cols = cols or NOISE_DIR; R = pd.read_parquet(ref, columns=["cell", "probe", "halfA", "halfB", "readA", "readB"])
    ids = pd.Index(pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()); same = tot = 0
    for part in (1, 2, 3):
        for st in ("halfA", "halfB", "readA", "readB"):
            T = pq.read_table(os.path.join(cols, f"{st}_part{part}.parquet"))
            for c in T.column_names:
                g = R[R.cell == c]
                if g.empty: continue
                v = T.column(c).to_numpy()[ids.get_indexer(g.probe)]; w = g[st].to_numpy(); k = (v != BLANK) | (w != BLANK)
                same += int((v[k] == w[k]).sum()); tot += int(k.sum())
    return dict(values=tot, identical=same, share=round(same / tot, 6) if tot else None)

POOR_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doors", "data", "DEV_MAPPABILITY_01", "epic_v1_poor_mapping_probes.txt.gz")

def sky_mask_sites(ids):
    """2026-11-01 (checklist D5): the sites the sky statistics leave out, by v2.1 site id: the sex chromosomes (a healthy foreground,
    annotated, not subtracted) and the probes that cannot be placed uniquely in the genome (POOR_MAP, DEV-MAPPABILITY-01). Returns a bool array."""
    import gzip, pandas as pd, pyarrow.parquet as pq, stage_metaa_atlas as SA
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe").chrom_hg19
    poor = {l.strip() for l in gzip.open(POOR_MAP, "rt") if l.strip() and not l.startswith("#")}
    ch = pd.Series(ids).map(K).to_numpy(); return np.isin(ch, ["chrX", "chrY"]) | np.isin(np.asarray(ids, dtype=object), list(poor))

def sky_null(v, order, masked, n_perm=20, rng=None):
    """2026-11-01 (checklist D6 on the sphere, D10; nothing fitted): does a map in site order carry spatial structure beyond its own shuffled
    null? The values (masked sites set blank) are placed on the sky sphere as the atlas's maps are (sky_maps_v21: genome order, NSIDE 256
    NESTED), each NSIDE 128 pixel the mean of its four, reordered to RING, and read by sky_statistics.sky_spectrum_record with the apodised
    mask (C2, 2 degrees). A band shows structure when its power is above all n_perm shuffles. Returns band powers, the null's mean and max
    per band, and the bands above the null."""
    import sys as _s; _s.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas", "tools"))
    import healpy as hp, sky_statistics as SS, sky_maps_v21 as SM
    x = np.where(masked, np.nan, np.asarray(v, "float64"))[order]; m = SM.to_sky(x).astype("float64").reshape(-1, 4)
    with np.errstate(all="ignore"): m = np.where(np.isfinite(m).any(1), np.nanmean(m, 1), np.nan)
    ring = hp.reorder(m, n2r=True); r = SS.sky_spectrum_record(ring, n_perm=n_perm, rng=rng if rng is not None else np.random.default_rng(20261113), mask="apodised")
    nb = r["null_bandpowers"]; above = [int(k) for k in np.flatnonzero(r["bandpowers"] > nb.max(0))]
    return dict(bandpowers=[float(b) for b in r["bandpowers"]], null_mean=[float(b) for b in nb.mean(0)], null_max=[float(b) for b in nb.max(0)],
                ratio=[round(float(b / n), 4) for b, n in zip(r["bandpowers"], nb.mean(0))], bands_above_null=above, f_sky=r["f_sky"], bands=SS.BANDS)

MINK_NU = (-2.0, -1.0, 0.0, 1.0, 2.0)   # 2026-11-02 (D13, stated): thresholds in standard deviations of the map's unmasked pixels

def minkowski(ring, nu=MINK_NU):
    """2026-11-02 (checklist D13; derived, nothing fitted): the three Minkowski functionals of a RING map (blank pixels left out) at each
    threshold nu (standard deviations from the mean): V0 the share of pixels above; V1 the share of neighboring pixel pairs that cross the
    threshold (the boundary's length); V2 the patches above minus the patches below (the genus, connected through the 8 neighbors)."""
    import healpy as hp
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ring = np.asarray(ring, "float64"); ns = hp.npix2nside(len(ring)); ok = np.isfinite(ring); pix = np.flatnonzero(ok)
    z = (ring - ring[ok].mean()) / ring[ok].std(); nb = hp.get_all_neighbours(ns, pix).T   # (pixels, 8)
    i = np.repeat(pix, 8); j = nb.reshape(-1); g = (j >= 0) & ok[np.clip(j, 0, None)] & (i < np.clip(j, 0, None)); i, j = i[g], j[g]
    out = []
    for t in nu:
        up = z > t; v1 = float((up[i] != up[j]).mean())
        def comps(sel):
            k = sel[i] & sel[j]; n = len(ring); A = coo_matrix((np.ones(int(k.sum())), (i[k], j[k])), shape=(n, n))
            nc, lab = connected_components(A, directed=False); return len(np.unique(lab[np.flatnonzero(sel)]))
        out.append(dict(nu=t, V0=round(float(up[ok].mean()), 5), V1=round(v1, 5), V2=int(comps(up & ok) - comps(~up & ok))))
    return out

def sky_minkowski(v, order, masked, n_perm=20, rng=None):
    """2026-11-02 (D13): a site-ordered map placed on the sphere as sky_null places it, its Minkowski functionals, and those of n_perm
    shuffles of its own unmasked pixels (same values, no spatial structure), each shuffle among pixels averaging the same number of sites. A functional shows structure at a threshold when it lies
    outside every shuffle. V0 cannot (a shuffle keeps the values), so V1 and V2 carry the test."""
    import sys as _s; _s.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas", "tools"))
    import healpy as hp, sky_maps_v21 as SM
    rng = rng if rng is not None else np.random.default_rng(20261121)
    x = np.where(masked, np.nan, np.asarray(v, "float64"))[order]; m = SM.to_sky(x).astype("float64").reshape(-1, 4)
    kk = np.isfinite(m).sum(1).astype("float64")   # version 2 (2026-11-02, after synthetic 1): how many sites each pixel averages (1 to 4)
    with np.errstate(all="ignore"): m = np.where(kk > 0, np.nanmean(m, 1), np.nan)
    ring = hp.reorder(m, n2r=True); kr = hp.reorder(kk, n2r=True); obs = minkowski(ring); nulls = []
    for _ in range(n_perm):   # shuffled only among pixels that average the same number of sites, so the null keeps the map's uneven spread
        r2 = ring.copy()
        for q in (1, 2, 3, 4):
            ix = np.flatnonzero(np.isfinite(ring) & (kr == q)); r2[ix] = rng.permutation(ring[ix])
        nulls.append(minkowski(r2))
    rows = []
    for k, o in enumerate(obs):
        row = dict(o)
        for f in ("V1", "V2"):
            nv = np.array([nl[k][f] for nl in nulls], float); row[f + "_null_min"] = float(nv.min()); row[f + "_null_max"] = float(nv.max())
            row[f + "_outside_null"] = bool(o[f] < nv.min() or o[f] > nv.max())
        rows.append(row)
    return rows

def noise_minkowski(cols=None, man=None, n_perm=20):
    """Each cell's two noise maps (noise_maps) read by sky_minkowski, the masks of sky_mask_sites; one row per cell, map and threshold."""
    import sys as _s; _s.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas", "tools"))
    import pyarrow.parquet as pq, sky_maps_v21 as SM, stage_metaa_atlas as SA
    cols = cols or NOISE_DIR; ids = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
    order, _ = SM.genome_order(man, ids); msk = sky_mask_sites(ids); M, _r = noise_maps(cols); rows = []
    for c, (m1, m2) in M.items():
        for name, v in (("map1 donor halves", m1), ("map2 read halves", m2)):
            if not np.isfinite(v).any(): continue
            for r in sky_minkowski(v, order, msk, n_perm): rows.append(dict(cell=c, map=name, **r))
            print(c, name, sum(r["V1_outside_null"] or r["V2_outside_null"] for r in rows if r["cell"] == c and r["map"] == name), flush=True)
    return rows

def noise_null(cols=None, man=None):
    """Each cell's two noise maps (noise_maps) read by sky_null, the masks of sky_mask_sites; rows per cell and map."""
    import sys as _s; _s.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas", "tools"))
    import pyarrow.parquet as pq, sky_maps_v21 as SM, stage_metaa_atlas as SA
    cols = cols or NOISE_DIR; ids = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
    order, _ = SM.genome_order(man, ids); msk = sky_mask_sites(ids); M, _r = noise_maps(cols); rows = []
    for c, (m1, m2) in M.items():
        for name, v in (("map1 donor halves", m1), ("map2 read halves", m2)):
            if not np.isfinite(v).any(): continue
            r = sky_null(v, order, msk); rows.append(dict(cell=c, map=name, **{k: r[k] for k in ("ratio", "bands_above_null", "f_sky")})); print(c, name, r["bands_above_null"], flush=True)
    return rows

def bridge(cols=None):
    """2026-11-01 (checklist C4, D11; a measurement, nothing scored): each cell's sequencing level (the sphere columns' pooled level) against
    IAM-Atlas v2.1's at the sites both measure: sites, Pearson r, mean and median absolute difference (sequencing minus v2.1), and the share
    of v2.1 values inside the sequencing atlas's 95 % range of the cell's average. v2.1 drew in part on the same published sequencing atlas,
    so the agreement is not independent; the offsets are what this records."""
    import pyarrow.parquet as pq, stage_metaa_atlas as SA
    cols = cols or SPHERE_DIR; dec = lambda a: np.where(a == BLANK, np.nan, a.astype("float64") / 1e4); V = {}; rows = []
    for k in (1, 2, 3):
        t = pq.read_table(os.path.join(SA.ATLAS, f"mu_part{k}.parquet"))
        for c in t.column_names: V[c] = (k, c)
    for k in (1, 2, 3):
        S_, L_, H_ = (pq.read_table(os.path.join(cols, f"{st}_part{k}.parquet")) for st in ("mu", "mu_lo", "mu_hi"))
        for c in S_.column_names:
            if c not in V: continue
            v = dec(pq.read_table(os.path.join(SA.ATLAS, f"mu_part{V[c][0]}.parquet"), columns=[c]).column(c).to_numpy()); q = dec(S_.column(c).to_numpy())
            lo, hi = dec(L_.column(c).to_numpy()), dec(H_.column(c).to_numpy()); ok = np.isfinite(v) & np.isfinite(q); d = q[ok] - v[ok]
            rows.append(dict(cell=c, sites=int(ok.sum()), r=round(float(np.corrcoef(q[ok], v[ok])[0, 1]), 4), mean_diff=round(float(d.mean()), 4),
                             median_abs_diff=round(float(np.median(np.abs(d))), 4), inside_range=round(float(((v[ok] >= lo[ok]) & (v[ok] <= hi[ok])).mean()), 4)))
    return rows

GD_BINS = (0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)   # genome-distance bands (bases): under 1 kb, 1 to 10 kb, ... 10 to 100 Mb (stated)
GD_OFFSETS = tuple(sorted({int(round(1.5 ** k)) for k in range(0, 26)}))   # pairs: each site with the sites this many places further along its chromosome

def genome_spectrum(v, chrom, pos, bins=GD_BINS, offsets=GD_OFFSETS):
    """2026-11-01 (checklist D6; derived, nothing fitted): the correlation of a map's values at two sites, by the genome distance between
    them. Sites sorted by chromosome and position; each site paired with the sites `offsets` places further along on the same chromosome;
    values centered on the map's mean and scaled by its spread; per distance band, the mean product of the pair (the correlation) and the
    pairs counted. Blank values are left out."""
    import pandas as pd
    D = pd.DataFrame(dict(v=np.asarray(v, "float64"), c=np.asarray(chrom, dtype=object), p=np.asarray(pos, "float64"))).dropna().sort_values(["c", "p"])
    z = ((D.v - D.v.mean()) / D.v.std()).to_numpy(); c = D.c.to_numpy(); ps = D.p.to_numpy(); nb = len(bins) - 1; S_ = np.zeros(nb); N_ = np.zeros(nb)
    for k in offsets:
        if k >= len(z): break
        same = c[k:] == c[:-k]; d = (ps[k:] - ps[:-k])[same]; pr_ = (z[k:] * z[:-k])[same]; b = np.digitize(d, bins) - 1; ok = (b >= 0) & (b < nb)
        S_ += np.bincount(b[ok], pr_[ok], nb); N_ += np.bincount(b[ok], minlength=nb)
    return dict(bins=[(int(bins[i]), int(bins[i + 1])) for i in range(nb)], corr=[round(float(S_[i] / N_[i]), 5) if N_[i] else None for i in range(nb)], pairs=[int(x) for x in N_])

def noise_spectrum(cols=None):
    """Every cell's two noise maps read by genome_spectrum, at the autosome sites kept by sky_mask_sites; rows per cell and map."""
    import pyarrow.parquet as pq, stage_metaa_atlas as SA
    ids = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe").reindex(ids)
    keep = ~sky_mask_sites(ids) & K.chrom_hg19.notna().to_numpy(); M, _r = noise_maps(cols); rows = []
    for c, (m1, m2) in M.items():
        for name, v in (("map1 donor halves", m1), ("map2 read halves", m2)):
            if np.isfinite(v[keep]).sum() < 1000: continue
            r = genome_spectrum(v[keep], K.chrom_hg19.to_numpy()[keep], K.pos_hg19.to_numpy()[keep]); rows.append(dict(cell=c, map=name, corr=r["corr"], pairs=r["pairs"]))
    return rows

TERR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "terr_half_counts")   # terr_half_counts_v1.parquet
TERR_FILE = None   # 2026-11-01: a constructed per-half island counts file (run_sample.py --terr-counts), for synthetics

def terr_half_counts(samples_csv, out):
    """2026-11-01 (the islands on sequencing: the expectation from the reference's own reads): each cell's methylated and all reads at every
    island site (stage_metaa_atlas.territory_sets()['islands'], by its IAM-Atlas v2.1 probe) in each sealed donor half (mA, nA, mB, nB), summed
    over that half's healthy inputs. samples_csv: gsm, title, cell, half, file (seq_atlas_inputs.csv, or a share of it). Counts only."""
    import pandas as pd, pyarrow.parquet as pq, stage_metaa_atlas as SA
    P = pd.Index(SA.territory_sets()["islands"])
    K = pq.read_table(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet")).to_pandas().drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"]
    K = K.reindex(P).dropna().astype(np.int64); i = K.to_numpy() - 1; S = pd.read_csv(samples_csv); acc = {}; used = []
    for r in S.itertuples():
        c = str(r.cell).strip(); h = str(r.half).strip().upper(); M, N = read_block(r.file, 0, HG19_CPGS)
        x = acc.setdefault(c, {q: np.zeros(len(i), np.int64) for q in ("mA", "nA", "mB", "nB")}); x["m" + h] += M[i]; x["n" + h] += N[i]; used.append(r.gsm); del M, N
    T = pd.concat([pd.DataFrame(dict(cell=c, probe=K.index, **{q: np.minimum(v, 65534).astype(np.uint16) for q, v in x.items()})) for c, x in acc.items()], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); T.to_parquet(out, index=False)
    return dict(inputs=len(used), cells=int(T.cell.nunique()), sites=int(len(K)), rows=int(len(T)), output=os.path.basename(out))

def terr_counts_of(cells, half, probes, own_cell=None):
    """The given cells' reads at the given island probes (sites x cells, methylated and all), from the donor half given (A or B; another cell
    than own_cell with no donor in that half reads both halves),
    or both halves summed when none is given. None when the file is absent or a cell is missing from it."""
    import pandas as pd
    p = TERR_FILE or os.path.join(TERR_DIR, "terr_half_counts_v1.parquet")
    if not os.path.exists(p): return None
    T = pd.read_parquet(p, filters=[("cell", "in", list(cells))])
    if set(cells) - set(T.cell): return None
    h = str(half or "").upper(); T["m"] = T["m" + h].astype(np.int64) if h in ("A", "B") else T.mA.astype(np.int64) + T.mB.astype(np.int64)
    T["n"] = T["n" + h].astype(np.int64) if h in ("A", "B") else T.nA.astype(np.int64) + T.nB.astype(np.int64)
    if h in ("A", "B"):   # 2026-11-01: a cell other than the sample's own (own_cell) with no donor in that half reads both halves; the sample's reads sit only in its own cell's pool
        blank = T.groupby("cell").n.transform("sum") == 0; fb = blank & (T.cell != own_cell)
        T.loc[fb, "m"] = T.mA[fb].astype(np.int64) + T.mB[fb].astype(np.int64); T.loc[fb, "n"] = T.nA[fb].astype(np.int64) + T.nB[fb].astype(np.int64)
    M = T.pivot(index="probe", columns="cell", values="m").reindex(index=probes, columns=cells).fillna(0).to_numpy()
    N = T.pivot(index="probe", columns="cell", values="n").reindex(index=probes, columns=cells).fillna(0).to_numpy()
    return M, N

DONORS_FILE = None   # 2026-10-31: a constructed per-donor counts file (run_sample.py --seq-donors), for synthetics
METAA_DONORS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "metaa_donor_counts")   # metaa_donor_counts_v1.parquet

def metaa_donor_counts(samples_csv, out, ref=None):
    """2026-10-31 (Met-A on sequencing: the pooled level overstates one person's disorder, the median of a few donors understates it): each
    healthy input's own methylated and total reads (m, n) at its cell's Met-A identity sites, one row per input and site (cell, probe, cpg,
    gsm, half, m, n), so the expectation can be taken donor by donor. Counts, never ratios; nothing fitted."""
    import pandas as pd
    R = pd.read_parquet(ref or METAA_REF, columns=["cell", "probe", "cpg"]); S = pd.read_csv(samples_csv); G = {c: g for c, g in R.groupby("cell")}; parts = []
    for r in S.itertuples():
        c = str(r.cell).strip()
        if c not in G: continue
        g = G[c]; M, N = read_block(r.file, 0, HG19_CPGS); i = g.cpg.to_numpy(np.int64) - 1
        parts.append(pd.DataFrame(dict(cell=c, probe=g.probe.to_numpy(), cpg=g.cpg.to_numpy(np.int64), gsm=str(r.gsm).strip(), half=str(r.half).strip().upper(),
                                       m=M[i].astype(np.uint16), n=N[i].astype(np.uint16)))); del M, N
    T = pd.concat(parts, ignore_index=True); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); T.to_parquet(out, index=False)
    return dict(inputs=int(T.gsm.nunique()), cells=int(T.cell.nunique()), rows=int(len(T)), output=os.path.basename(out))

METAA_INNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "metaa_inner_reference", "metaa_inner_reference_v1.parquet")

def metaa_inner_reference(trimmed_counts, out, published=None):
    """2026-11-10 (development; sequencing step 1, each library calibrated on its own calls): the IAM Sequencing Atlas's level at every Met-A
    identity site without the atlas's own molecule-end calls: its healthy donors' counts after the one-call trim at each molecule end (the
    chain's trim_pat; the donors' count files made by run_sample.py --build seq-pat-lbeta --seq-trim-ends 1, then --build seq-metaa-donors),
    pooled over the cell's donors (meth_inner, reads_inner), and, with the published per-donor counts (metaa_donor_counts_v1), its end calls
    (meth_end, reads_end = published minus trimmed; a donor-site row with fewer published than trimmed reads is left out, counted). Counts only."""
    import pandas as pd
    T = pd.read_parquet(trimmed_counts); T["m"] = T.m.astype("int64"); T["n"] = T.n.astype("int64"); info = dict(trimmed_rows=int(len(T)))
    if published is None: published = os.path.join(METAA_DONORS_DIR, "metaa_donor_counts_v1.parquet")
    P = pd.read_parquet(published); M = P.merge(T, on=["cell", "probe", "cpg", "gsm", "half"], suffixes=("_p", ""))
    M["m_e"] = M.m_p.astype("int64") - M.m; M["n_e"] = M.n_p.astype("int64") - M.n
    bad = (M.n_e < 0) | (M.m_e < 0) | (M.m_e > M.n_e); info["rows_left_out"] = int(bad.sum()); M = M[~bad]
    G = M.groupby(["cell", "probe", "cpg"], as_index=False).agg(meth_inner=("m", "sum"), reads_inner=("n", "sum"), meth_end=("m_e", "sum"), reads_end=("n_e", "sum"), donors=("gsm", "nunique"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); G.to_parquet(out, index=False)
    info.update(rows=int(len(G)), cells=int(G.cell.nunique()), output=os.path.basename(out)); return info

def metaa_inner_of(cell, path=None):
    """One cell's rows of the inner reference, indexed by probe (meth_inner, reads_inner, meth_end, reads_end); None when absent."""
    import pandas as pd
    p = path or METAA_INNER
    if not os.path.exists(p): return None
    T = pd.read_parquet(p, filters=[("cell", "==", cell)]); return T.set_index("probe") if len(T) else None

def metaa_donors_of(cell, half=None, exclude=None):
    """One cell's per-donor counts at its identity sites as two arrays (sites x donors, NaN where a donor has no row), indexed by probe;
    only the given donor half when half is A or B; the sample itself left out when exclude names it. None when the file is absent."""
    import pandas as pd
    p = DONORS_FILE or os.path.join(METAA_DONORS_DIR, "metaa_donor_counts_v1.parquet")
    if not os.path.exists(p): return None
    T = pd.read_parquet(p, filters=[("cell", "==", cell)])
    if str(half or "").upper() in ("A", "B"): T = T[T.half == str(half).upper()]
    if exclude: T = T[T.gsm != exclude]
    if T.empty: return None
    return T.pivot(index="probe", columns="gsm", values="m").astype("float64"), T.pivot(index="probe", columns="gsm", values="n").astype("float64")

def beta_vs_pat(beta_src, pat_path, cell, ref=None):
    """2026-10-30 (the donor halves agree more closely than their stated reads allow): for one healthy input, its published .beta counts (M, N)
    against counts taken from its own molecule file (.pat: chrom, first CpG index, pattern of C/T/., count) at its cell's Met-A identity
    sites. Reports how often and by how much they differ, the mean level from each, and how many molecules cover two or more identity sites
    (reads sharing a molecule are not independent). Counts only; nothing fitted."""
    import gzip, pandas as pd
    R = pd.read_parquet(ref or METAA_REF, columns=["cell", "probe", "cpg"]); R = R[R.cell == cell]; cp = np.sort(R.cpg.to_numpy(np.int64)); want = set(cp.tolist())
    M, N = read_block(beta_src, 0, HG19_CPGS); Mb, Nb = M[cp - 1].astype(np.int64), N[cp - 1].astype(np.int64); del M, N
    pos = {c: i for i, c in enumerate(cp)}; Mp = np.zeros(len(cp), np.int64); Np = np.zeros(len(cp), np.int64); multi = mols = 0
    lo, hi = int(cp[0]), int(cp[-1])
    with (gzip.open if str(pat_path).endswith(".gz") else open)(pat_path, "rt") as fh:
        for line in fh:
            q = line.rstrip("\n").split("\t")
            if len(q) < 4: continue
            i0 = int(q[1]); pat = q[2]
            if i0 > hi or i0 + len(pat) - 1 < lo: continue
            n = int(q[3]); hits = 0
            for k, ch in enumerate(pat):
                j = i0 + k
                if ch != "." and j in want:
                    t = pos[j]; Np[t] += n; hits += 1
                    if ch == "C": Mp[t] += n
            if hits: mols += n; multi += n * (hits >= 2)
    b = (Nb > 0) & (Np > 0); lb = Mb[b] / Nb[b]; lp = Mp[b] / Np[b]
    return dict(cell=cell, sites=len(cp), sites_both=int(b.sum()), N_beta_median=float(np.median(Nb[b])) if b.any() else None,
                N_pat_median=float(np.median(Np[b])) if b.any() else None, N_equal_share=round(float((Nb[b] == Np[b]).mean()), 4) if b.any() else None,
                N_ratio_median=round(float(np.median(Np[b] / Nb[b])), 4) if b.any() else None, level_equal_share=round(float((np.abs(lb - lp) < 1e-9).mean()), 4) if b.any() else None,
                level_beta_mean=round(float(lb.mean()), 5) if b.any() else None, level_pat_mean=round(float(lp.mean()), 5) if b.any() else None,
                molecules_on_identity_sites=int(mols), share_on_two_or_more=round(multi / mols, 4) if mols else None, N_beta_at_255=int((Nb >= 255).sum()))

def noise_at_identity(path=METAA_REF):
    """2026-10-30 (Met-A on sequencing: counting explains a small part of healthy samples' excess): at each cell's Met-A identity sites, by side,
    the mean square of noise map 1 (donor half A minus donor half B: donor-to-donor difference plus counting) and of noise map 2 (random read
    halves over every donor: counting only), both stored in the atlas; their difference is the healthy donor-to-donor part, measured. Cells
    with one donor half blank are listed without map 1. Nothing fitted."""
    import pandas as pd
    R = pd.read_parquet(path); out = []
    for c in ("halfA", "halfB", "readA", "readB", "level"): R[c] = np.where(R[c] == BLANK, np.nan, R[c] / 1e4)
    R["side"] = np.where(R.level > 0.5, "marked", "unmarked")
    _mc = os.path.join(METAA_COUNTS_DIR, "metaa_half_counts_v1.parquet")   # 2026-10-30: each half's raw reads, for map 1's counting prediction
    if os.path.exists(_mc): R = R.merge(pd.read_parquet(_mc), on=["cell", "probe", "cpg"], how="left")
    for (c, sd), g in R.groupby(["cell", "side"]):
        m1 = (g.halfA - g.halfB) ** 2; m2 = (g.readA - g.readB) ** 2
        if "nA" in g:
            b = (g.nA > 0) & (g.nB > 0); pp = (g.mA + g.mB) / (g.nA + g.nB); e1 = (pp * (1 - pp) * (1 / g.nA + 1 / g.nB))[b]
            out_c = dict(map1_counting=round(float(e1.mean()), 6) if b.any() else None, map1_over_counting=round(float(m1[b].mean() / e1.mean()), 4) if b.any() else None,
                         nA_median=int(g.nA[b].median()) if b.any() else None, nB_median=int(g.nB[b].median()) if b.any() else None)
        else: out_c = {}
        out.append(dict(cell=c, side=sd, sites=len(g), donors_median=float(np.nanmedian(np.where(g.donors == BLANK, np.nan, g.donors))),
                        map1_ms=round(float(m1.mean()), 6) if m1.notna().any() else None, map2_ms=round(float(m2.mean()), 6) if m2.notna().any() else None,
                        donor_part=round(float(m1.mean() - m2.mean()), 6) if m1.notna().any() and m2.notna().any() else None, **out_c))
    return out

def metaa_reference_of(cell, path=METAA_REF):
    """One cell's rows of the Met-A sequencing reference, indexed by probe, levels as 0 to 1 (NaN where blank); None when the file or cell is absent."""
    import pandas as pd
    if not os.path.exists(path): return None
    R = pd.read_parquet(path, filters=[("cell", "==", cell)])
    if R.empty: return None
    R = R.set_index("probe")
    for c in ("level", "spread", "disorder", "halfA", "halfB", "readA", "readB"):
        if c in R: R[c] = np.where(R[c] == BLANK, np.nan, R[c] / 1e4)
    for c in ("meth", "reads"):   # 2026-10-31: pooled counts as numbers, blank where no donor has a read (the pooled level is meth / reads)
        if c in R: R[c] = np.where(R[c] == BLANK, np.nan, R[c].astype("float64"))
    _mc = os.path.join(METAA_COUNTS_DIR, "metaa_half_counts_v1.parquet")
    if os.path.exists(_mc) and "nA" not in R.columns:   # 2026-10-30: each donor half's own reads at the identity sites (metaa_half_counts)
        C = pd.read_parquet(_mc, filters=[("cell", "==", cell)]).set_index("probe")[["mA", "nA", "mB", "nB"]]
        R = R.join(C, how="left")
    return R

def held_reference(samples, out):
    """2026-10-29 (author; plan 35.30): each healthy cell's held error region by region, beside the atlas. samples: gsm, cell, half (the sealed
    donor half, A or B) and file, each file one sample's held-error counts by tile (run_sample.py --count-only --count-tiles: chrom,
    tile, iso_a, opp_a, iso_b, opp_b; a tile is 2,000 consecutive CpG indices; a and b are even and odd lines of the .pat, no shared molecule).
    Stored as counts, never ratios, per cell and tile: donors (with any held chance there), iso and opp (lone errors and their chances, all
    donors), iso_dA/opp_dA and iso_dB/opp_dB (the sealed donor halves), iso_rA/opp_rA and iso_rB/opp_rB (the two halves of every donor's
    molecules). The held error of a tile is iso/opp. Writes a parquet indexed by chrom and tile; returns a summary."""
    import pandas as pd
    S = samples if hasattr(samples, "iterrows") else pd.read_csv(samples, dtype=str); cols = {}; summ = dict(cells={})
    for cell, g in S.groupby("cell", sort=True):
        acc = None; nd = None
        for _, r in g.iterrows():
            T = pd.read_csv(r["file"], dtype={"chrom": str}).set_index(["chrom", "tile"])[["iso_a", "opp_a", "iso_b", "opp_b"]].astype(np.int64)
            dA = str(r.get("half", "A")).strip().upper() == "A"
            X = pd.DataFrame({"iso": T.iso_a + T.iso_b, "opp": T.opp_a + T.opp_b, "iso_dA": (T.iso_a + T.iso_b) * dA, "opp_dA": (T.opp_a + T.opp_b) * dA,
                              "iso_dB": (T.iso_a + T.iso_b) * (not dA), "opp_dB": (T.opp_a + T.opp_b) * (not dA),
                              "iso_rA": T.iso_a, "opp_rA": T.opp_a, "iso_rB": T.iso_b, "opp_rB": T.opp_b, "donors": ((T.opp_a + T.opp_b) > 0).astype(np.int64)})
            acc = X if acc is None else acc.add(X, fill_value=0)
        acc = acc.astype(np.int64)
        for c in acc.columns: cols[f"{cell}|{c}"] = acc[c]
        h = (acc.iso / acc.opp.where(acc.opp > 0)).dropna()
        summ["cells"][cell] = dict(donors=int(len(g)), half_A=int((g.half.str.upper() == "A").sum()), tiles=int((acc.opp > 0).sum()),
                                   held_error=round(float(acc.iso.sum() / max(acc.opp.sum(), 1)), 5), tile_median=round(float(h.median()), 5) if len(h) else None)
    R = pd.DataFrame(cols).fillna(0).astype(np.int64).sort_index(); R.reset_index().to_parquet(out, index=False)
    summ.update(tiles=int(len(R)), output=os.path.basename(out)); return summ

def compare_pair(a_path, b_path, min_reads=5):
    """2026-10-29 (plan 35.30): how far two samples (each an .lbeta or .beta on the hg19 numbering) sit from each other, at the CpGs where both
    have at least min_reads reads: the mean |level difference| and the depth-weighted score, the summed squared differences over the summed
    squared difference counting predicts (p(1 - p) N/(N - 1) (1/n_a + 1/n_b), p the pooled level, N the pooled reads): about 1 when both are
    the same cell read twice. Read block by block so a 16 GB machine holds two whole-genome files."""
    out = dict(sites=0); s_abs = s_w = s_e = 0.0; n = 0; B = 2_000_000
    for s0 in range(0, HG19_CPGS, B):
        e = min(s0 + B, HG19_CPGS); xa, na = read_block(a_path, s0, e); xb, nb = read_block(b_path, s0, e)
        k = (na >= min_reads) & (nb >= min_reads)
        if not k.any(): continue
        pa, pb = xa[k] / na[k], xb[k] / nb[k]; N = (na[k] + nb[k]).astype(np.float64); p = (xa[k] + xb[k]) / N
        # 2026-10-29: the squared differences and counting's expected squared difference are summed separately and divided (a per-site ratio is
        # 0 wherever both agree completely, which sparse reads near 0 or 1 nearly always do); p(1 - p) N / (N - 1) is counting's unbiased estimate
        s_abs += float(np.abs(pa - pb).sum()); s_w += float(((pa - pb) ** 2).sum()); s_e += float((p * (1 - p) * N / (N - 1) * (1 / na[k] + 1 / nb[k])).sum()); n += int(k.sum())
    out.update(sites=n, distance=round(s_abs / n, 5) if n else None, weighted=round(s_w / s_e, 4) if n and s_e else None, a=os.path.basename(a_path), b=os.path.basename(b_path))
    return out

def compare(lbeta, piece_dirs, min_reads=5):
    """How far one sample (an .lbeta or .beta on the hg19 numbering) sits from every cell of the atlas: at the CpGs where the sample has at least
    min_reads reads and every cell has a level, the mean |sample level - cell level|, per cell, and for each two-donor-half cell the mean
    |half A - half B| at the same CpGs (how far one half of the cell's own donors sits from the other). piece_dirs: folders of built pieces (the
    pieces of different folders may cover different blocks; each folder's pieces are joined by CpG index). Returns a dict, cells ranked."""
    import glob, pyarrow.parquet as pq
    a = (np.fromfile(lbeta, np.uint16) if str(lbeta).endswith(".lbeta") else np.fromfile(lbeta, np.uint8)).reshape(-1, 2).astype(np.int64)
    if len(a) != HG19_CPGS: raise ValueError(f"{lbeta}: not the hg19 numbering")
    full = {}
    for d in piece_dirs:   # pass 1: every cell's level over the whole numbering (uint16), from its folder's pieces
        for f in sorted(glob.glob(os.path.join(d, "piece_*.parquet"))):
            want = ["cpg"] + [c for c in pq.read_schema(f).names if c.endswith("|level")]
            T = pq.read_table(f, columns=want).to_pandas(); ix = T.cpg.to_numpy() - 1
            for c in want[1:]:
                if c not in full: full[c] = np.full(HG19_CPGS, BLANK, np.uint16)
                full[c][ix] = T[c].to_numpy()
    if not full: raise ValueError(f"no atlas pieces found in {piece_dirs}: nothing to compare with")   # 2026-10-29: an empty folder is refused, not read as no cells
    lv = sorted(full); ok = a[:, 1] >= min_reads
    for c in lv: ok &= full[c] != BLANK
    x = a[ok, 0] / a[ok, 1]; out = dict(sites=int(ok.sum()), min_reads=min_reads, cells={})
    for c in lv: out["cells"][c[:-6]] = dict(distance=round(float(np.mean(np.abs(x - full[c][ok] / 1e4))), 5))
    del full; acc = {}   # pass 2: each cell's half A and half B, at the compared CpGs only
    for d in piece_dirs:
        for f in sorted(glob.glob(os.path.join(d, "piece_*.parquet"))):
            want = ["cpg"] + [c for c in pq.read_schema(f).names if c.endswith(("|halfA", "|halfB"))]
            T = pq.read_table(f, columns=want).to_pandas(); k = ok[T.cpg.to_numpy() - 1]
            if not k.any(): continue
            for c in {w.rsplit("|", 1)[0] for w in want[1:]}:
                hA, hB = T[c + "|halfA"].to_numpy()[k], T[c + "|halfB"].to_numpy()[k]; g = (hA != BLANK) & (hB != BLANK)
                sm, n = acc.get(c, (0.0, 0)); acc[c] = (sm + float(np.abs(hA[g] / 1e4 - hB[g] / 1e4).sum()), n + int(g.sum()))
    for c, (sm, n) in acc.items():
        if n and c in out["cells"]: out["cells"][c]["halves_apart"] = round(sm / n, 5)
    # 2026-10-29 (donor 3's test: a column pooled from sparse reads carries counting scatter the plain distance treats as real): each CpG's
    # squared difference over the scatter counting gives it, the sample's (p(1-p)/n) plus the column's (p(1-p)/reads) plus its donors' spread
    # squared; the mean is 1 when the sample is a healthy cell of that column. Ranked by this score (weighted_ranked).
    ns = a[ok, 1].astype(np.float64); W2 = {}
    for d in piece_dirs:
        for f in sorted(glob.glob(os.path.join(d, "piece_*.parquet"))):
            sch = pq.read_schema(f).names; cells = sorted({w.rsplit("|", 1)[0] for w in sch if w.endswith("|reads")})
            T = pq.read_table(f, columns=["cpg"] + [f"{c}|{x}" for c in cells for x in ("reads", "meth", "spread")]).to_pandas(); idx = T.cpg.to_numpy() - 1; k = ok[idx]
            if not k.any(): continue
            pos = np.cumsum(ok)[idx[k]] - 1; xs = x[pos]; nn = ns[pos]
            for c in cells:
                rc = T[c + "|reads"].to_numpy()[k].astype(np.float64); mc = T[c + "|meth"].to_numpy()[k].astype(np.float64); sp = T[c + "|spread"].to_numpy()[k]
                g = (rc > 0) & (rc != BLANK) & (mc != BLANK); pc = np.where(g, mc / np.where(g, rc, 1), 0.5)
                s2 = np.where(sp != BLANK, (sp / 1e4) ** 2, 0.0); v = pc * (1 - pc) / nn + pc * (1 - pc) / np.where(g, rc, 1) + s2
                # 2026-10-30: summed squared differences over summed expected (a mean of per-site ratios reads near 0 where both agree completely;
                # the pair comparison's synthetic found it, disclosed)
                sm, se = W2.get(c, (0.0, 0.0)); W2[c] = (sm + float(((xs - pc) ** 2)[g].sum()), se + float(v[g].sum()))
    for c, (sm, se) in W2.items():
        if se and c in out["cells"]: out["cells"][c]["weighted"] = round(sm / se, 4)
    out["weighted_ranked"] = sorted([c for c in out["cells"] if "weighted" in out["cells"][c]], key=lambda k: out["cells"][k]["weighted"])
    out["ranked"] = sorted(out["cells"], key=lambda k: out["cells"][k]["distance"]); return out

def geo_url(gsm, title):
    """The hg19 .beta file of one published sequencing sample on GEO."""
    return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}_{title}.beta"


def ref_compare(cell, seq_cell=None, min_reads=10):
    """2026-11-12 (development; run_sample.py --build ref-compare): at one cell's Met-A identity sites, the array atlas's healthy level
    (IAM-Atlas v2.1 mu) against the IAM Sequencing Atlas's pooled healthy donors (metaa_inner_reference, interior calls, sites with at least
    min_reads reads), the mean per-site disorder H(level) in bits, split by side (array level above or below 0.5). seq_cell names the
    sequencing atlas's cell when its name differs (neutrophils -> granulocytes)."""
    import numpy as np, stage_metaa_atlas as SA
    H = lambda b: -(b * np.log2(b) + (1 - b) * np.log2(1 - b))
    S = SA.identity_sites(cell); mu = SA._col("mu", cell).reindex(S).clip(1e-6, 1 - 1e-6)
    I = metaa_inner_of(seq_cell or cell)
    if I is None: return dict(cell=cell, seq_cell=seq_cell, status="no sequencing reference for this cell")
    I = I.reindex(S).dropna(subset=["reads_inner"]); I = I[I.reads_inner >= min_reads]
    lv = (I.meth_inner / I.reads_inner).clip(1e-6, 1 - 1e-6); ma = mu.reindex(I.index)
    out = dict(cell=cell, seq_cell=seq_cell or cell, identity_sites=len(S), sites_compared=int(len(I)), min_reads=min_reads,
               all=dict(array_H=round(float(H(ma).mean()), 4), seq_H=round(float(H(lv).mean()), 4)))
    for side, m in (("marked", ma > 0.5), ("unmarked", ma <= 0.5)):
        out[side] = dict(sites=int(m.sum()), array_level=round(float(ma[m].mean()), 4), array_H=round(float(H(ma[m]).mean()), 4),
                         seq_level=round(float(lv[m].mean()), 4), seq_H=round(float(H(lv[m]).mean()), 4))
    return out


SWAPPABLE = ("ARRAY_COLS", "DECONV_REF", "METAA_REF", "HELD_REF", "FLOOR_SITES", "INPUT_FLOORS", "METAA_COUNTS_DIR", "SPHERE_DIR", "NOISE_DIR",
             "TERR_DIR", "METAA_DONORS_DIR", "METAA_INNER")   # edit 285: the Sequencing Atlas references a rebuilt folder may replace

def swap_dir(d):
    """Edit 285 (development, run_sample.py's rebuilt-atlas option (seq_atlas_dir)): read the rebuilt Sequencing Atlas in folder d in place of the committed one,
    for every reference d holds under the same name and place as under Runtime Matrices/Seq_Atlas (SWAPPABLE, and law_sphere/). Repoints the
    module path, every function default bound to the old path at import, and stage_metaa_atlas's floor-sites path. Returns the swapped names."""
    import sys as _s
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas"); mod = _s.modules[__name__]; done = []
    for nm in SWAPPABLE:
        old = getattr(mod, nm); new = os.path.join(d, os.path.relpath(old, base))
        if not os.path.exists(new): continue
        setattr(mod, nm, new); done.append(os.path.relpath(old, base))
        for f in list(vars(mod).values()):
            if callable(f) and getattr(f, "__defaults__", None) and old in f.__defaults__: f.__defaults__ = tuple(new if x == old else x for x in f.__defaults__)
    if os.path.isdir(os.path.join(d, "law_sphere")):
        import stage_law_sphere as _LS; _LS.REF_DIR = os.path.join(d, "law_sphere"); done.append("law_sphere/")
    return done


def drop_cells(seqref, drop):
    """The Deconvolver's sequencing reference (R, M) without the named cells (ID-CONFIRM-STRICT, 2026-12-14): their columns leave every table of R;
    the markers stay (a dropped cell's markers still inform the unknown-cell column)."""
    R, M = seqref; drop = set(drop or ())
    R2 = {}
    for k, v in R.items():
        if hasattr(v, "columns"): R2[k] = v.drop(columns=[c for c in v.columns if c in drop])
        elif k == "cells": R2[k] = [c for c in list(v) if c not in drop]
        else: R2[k] = v
    return (R2, M)
