#!/usr/bin/env python3
"""Stage: THE FRAGMENT FAMILY (wiring 2026-12-10, information-sphere branch). Instrument database rows AT15, AT17, AT28, B12, B14, B22, B23,
B24, B25, B28, C15 and K21 (K15, the CpG-density standardization, retired 2026-12-10: decision D15). Identify by the address, score by the performance: where and how the DNA was cut (its ends and its length)
is address, read with established nucleosome geometry; every score on IAM's Law comes from the law module (stage_law_constants), nothing
typed, nothing fitted, no control samples.

WHAT EACH INPUT CARRIES
  .pat (wgbstools)   each molecule's first CpG index and its CpG call pattern; NOT its two ends, so NOT its length.
  aligned BAM        each read pair's two ends, hence the fragment's length (TLEN) and midpoint; paired-end reads only.
The fragment channel (size profile, nucleosome footprint, positioning sharpness, fragment-versus-methylation check) therefore needs an aligned
paired-end BAM (--bam, or --fragment-bam beside --pat). On a .pat alone each of the four returns NOT_AVAILABLE with that reason, never a number.
The per-molecule readings (cell of origin per molecule, sibling-pair classes, unwritten runs at all-held CpGs, the molecule law states, the
all-bare-site background) need each molecule's CpG pattern: the .pat route. The BAM route's counter (stage_q2_selfref.count_bam) keeps tallies,
not molecule patterns, so there they return NOT_AVAILABLE with that reason.

ESTABLISHED GEOMETRY (not law numbers; credited where they are used)
  NUCLEOSOME_CORE_BP 147  DNA wrapped on one histone octamer (Luger et al. 1997)
  FRAGMENT_BP 167         the chromatosome (core plus linker-histone DNA), the mode of plasma cell-free DNA (Lo et al. 2010; Snyder et al. 2016)
  HELICAL_REPEAT_BP 10.4  the DNA helical repeat on the nucleosome surface
  SHORT_BP, LONG_BP       DELFI's short (100-150 bp) and long (151-220 bp) classes, 5 Mb bins, mapping quality 30 (Cristiano et al. 2019)
  CENTRE_BP, FLANK_BP     the footprint's centre (half a core) and flanks (Griffin, Doebley et al. 2022; window protection, Snyder et al. 2016)
"""
import os, math, bisect, collections
import numpy as np
import stage_law_constants as LC

HERE = os.path.dirname(os.path.abspath(__file__))
NUCLEOSOME_CORE_BP = 147
FRAGMENT_BP = 167
FRAGMENT_HALF_BP = FRAGMENT_BP // 2          # one fragment window: the CpGs within +-83 bp of a CpG
HELICAL_REPEAT_BP = 10.4
SHORT_BP = (100, 150)
LONG_BP = (151, 220)
DELFI_BIN_BP = 5_000_000
MAPQ_MIN = 30
TLEN_MAX = 1000                              # longer pairs are not single cell-free fragments (discordant pairs)
CENTRE_BP = NUCLEOSOME_CORE_BP // 2
FLANK_BP = (1000, 3000)
JACK_BLOCKS = 20                             # block jackknife for the sharpness's standard error
DECONV_REF_JSON = os.path.join(HERE, "Runtime Matrices", "IAMCell_v3", "deconv_reference_v3.json")
def deconv_ref_constants(path=None):
    """The two values the per-molecule readings take from the Deconvolver's v3 reference, read from its record (never typed): per_class, the
    markers per sibling pair, and sd_floor, the floor that keeps a marker level off exactly 0 or 1. (None, None) without the record: the
    reference itself is then absent too, and the readings that use these values return NOT_AVAILABLE (no Deconvolver reference)."""
    import json as _json
    try: J = _json.load(open(path or DECONV_REF_JSON, encoding="utf-8"))
    except FileNotFoundError: return None, None
    return int(J["per_class"]), float(J["sd_floor"])
SIBLING_MARKERS, MU_FLOOR = deconv_ref_constants()   # deconv_reference_v3.json per_class and sd_floor
BATCH = 20000                                # molecules per vectorised batch of the unwritten-run expectation
K_COUNT = 2                                  # coverage factor of every counting range (GUM, k = 2, the agreed bar)
AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))
NAMES = dict(
    windows="fragment-length windows: the CpGs one 167 bp cell-free fragment can carry together (nucleosome geometry)",
    F1="cfDNA fragment size profile, short/long ratio (DELFI; Cristiano et al. 2019), genome-wide, per 5 Mb bin and by the law's domains",
    F2="nucleosome footprint at each cell's unmethylated runs (cfDNA coverage dip; window protection, Snyder et al. 2016; Griffin, Doebley et al. 2022)",
    F3="nucleosome positioning sharpness by domain looseness (fragment-end phase about the 10.4 bp helical repeat; fuzziness, NucleoATAC, Schep et al. 2015)",
    F4="fragmentomics versus methylation discordance per cell (two independent meters on one sample; cross-calibration of independent experiments, as for CMB maps)",
    background="all-bare-site background: written calls and fully written molecules at CpGs every atlas cell keeps unmethylated, beside IAM's Law's stray level",
    assignment="read-level cell-of-origin assignment (each molecule's posterior over the cells present; UXM fragment-level deconvolution, Loyfer et al. 2023)",
    siblings="sibling-pair marker classes (each molecule classed between two lineage siblings at the markers that separate them most)",
    loss_runs="unmethylated runs at CpGs every atlas cell holds (three or more consecutive unwritten calls), beside IAM's Law's expectation",
    uxm="U/X/M molecule fractions on IAM's Law: each molecule's most likely law state (bare, held, or the coin flip of the full surface)",
)
PAT_NO_ENDS = ("a .pat file carries each molecule's first CpG index and its CpG calls, not its two ends: the fragment's length and midpoint "
               "need an aligned paired-end BAM of the same library (--bam, or --fragment-bam beside --pat)")
BAM_NO_PATTERNS = "needs each molecule's CpG call pattern (the .pat route); the BAM route's counter keeps tallies, not molecule patterns"
NO_ATLAS = "atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)"
NO_SHARES = "no Deconvolver shares on this sample: identify first (the law's expectation is built for the cells present)"


def _na(key, reason, **kw):
    return dict(name=NAMES[key], status="NOT_AVAILABLE", reason=reason, **kw)


def _r(v, n=6):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), n)


# ---------------------------------------------------------------- AT15: fragment-length windows
def windows(pos, half=FRAGMENT_HALF_BP):
    """For CpGs at sorted positions pos (bp, one chromosome): CpG k's window holds CpGs lo[k] .. hi[k] - 1 (itself included), the CpGs within
    +-half bp, i.e. those one 167 bp fragment centred on it can carry together. Genome geometry only; no law piece."""
    p = np.asarray(pos, np.int64)
    return np.searchsorted(p, p - half, "left"), np.searchsorted(p, p + half, "right")


def window_summary(pos_by_chrom, markers_by_chrom=None, published=None, column=None):
    """CpGs per fragment window over every CpG given, and, at the Deconvolver's marker CpGs (row numbers into each chromosome's positions),
    how many other markers share a marker's window. Decision D20 (2026-12-10): when the atlas v3 sites layer carries its published
    fragment-window column (published: {chromosome: the column's value per CpG, in the order of pos_by_chrom}; column: its name), the
    reading is the published column, and the recomputation from the positions is kept as its check (the share of CpGs where the two agree)."""
    n = []; other = []; pub = []
    for c, p in pos_by_chrom.items():
        lo, hi = windows(p); n.append(hi - lo)
        if published is not None and c in published: pub.append(np.asarray(published[c], float))
        else: pub.append(np.full(len(p), np.nan))
        mk = (markers_by_chrom or {}).get(c)
        if mk is not None and len(mk):
            pm = np.asarray(p, np.int64)[np.asarray(mk, np.int64)]; lo2, hi2 = windows(pm); other.append(hi2 - lo2 - 1)
    if not n: return _na("windows", "no CpG positions")
    n = np.concatenate(n); P = np.concatenate(pub); ok = np.isfinite(P)
    src = n.astype(float); source = "recomputed from the atlas v3 positions (the sites layer carries no fragment-window column)"
    out = dict(name=NAMES["windows"], status="OK", window_bp=2 * FRAGMENT_HALF_BP + 1, cpgs=int(len(n)))
    if ok.any():
        src = P[ok]; source = f"the atlas v3 sites layer's published column '{column}'"
        out["recomputation_check"] = dict(cpgs_compared=int(ok.sum()), agree_share=_r(float((P[ok] == n[ok]).mean()), 6),
                                          recomputed_mean=_r(float(n[ok].mean()), 4), published_mean=_r(float(P[ok].mean()), 4),
                                          rule="the CpGs within +-83 bp of each CpG, from the positions (windows); kept as the published column's check")
    out.update(source=source, cpgs_per_window=dict(mean=_r(float(src.mean()), 4), p10=int(np.percentile(src, 10)), median=int(np.median(src)), p90=int(np.percentile(src, 90))))
    if other:
        o_ = np.concatenate(other)
        out["markers"] = dict(markers=int(len(o_)), share_with_another_marker_in_window=_r((o_ > 0).mean(), 4), mean_other_markers_in_window=_r(o_.mean(), 4))
    return out


def published_window_column(names):
    """Decision D20: the atlas v3 sites layer's fragment-window column, found by its name (the first column whose name holds 'frag' or
    'window'); None when the layer carries none."""
    for c in names:
        k = str(c).lower()
        if k not in ("cpg", "pos") and ("frag" in k or "window" in k): return c
    return None


# ---------------------------------------------------------------- the fragment ends (BAM)
def fragments_from_bam(path, mapq_min=MAPQ_MIN, chroms=AUTOSOMES):
    """Each properly paired fragment once (the leftmost mate, TLEN > 0): {chrom: (start bp 0-based, length bp)}, plus the read tally.
    Unmapped, secondary, supplementary, duplicate and QC-failed reads are skipped. One pass; no index needed."""
    import pysam
    st = collections.defaultdict(list); ln = collections.defaultdict(list); tally = dict(reads=0, paired=0, used=0)
    with pysam.AlignmentFile(path, "rb", check_sq=False) as B:
        for r in B.fetch(until_eof=True):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail: continue
            tally["reads"] += 1
            if not r.is_paired: continue
            tally["paired"] += 1; t = r.template_length
            if not r.is_proper_pair or r.mapping_quality < mapq_min or t <= 0 or t > TLEN_MAX: continue
            c = r.reference_name if r.reference_name.startswith("chr") else "chr" + r.reference_name
            if chroms and c not in chroms: continue
            st[c].append(r.reference_start); ln[c].append(t); tally["used"] += 1
    return {c: (np.asarray(st[c], np.int64), np.asarray(ln[c], np.int64)) for c in st}, tally


def _classes(l):
    return (l >= SHORT_BP[0]) & (l <= SHORT_BP[1]), (l >= LONG_BP[0]) & (l <= LONG_BP[1])


def _ratio(s, l):
    if s <= 0 or l <= 0: return None, None
    r = s / l; return r, r * math.sqrt(1 / s + 1 / l)


# ---------------------------------------------------------------- B22 / F1: size profile
def size_profile(fr, x_at=None):
    """Short (100-150 bp) over long (151-220 bp) fragments: genome-wide with its counting standard error, every 5 Mb bin, the full length
    histogram, and, with x_at (chrom, midpoints -> domain looseness x or NaN), split at the law's l* = 1/e (firm x <= l*, loose x > l*)."""
    S = Lg = 0; bins = []; hist = np.zeros(TLEN_MAX + 1, np.int64); dom = dict(firm=[0, 0], loose=[0, 0]); unplaced = 0
    lstar = float(LC.L_STAR)
    for c in sorted(fr):
        s, l = fr[c]; sh, lo = _classes(l); S += int(sh.sum()); Lg += int(lo.sum())
        hist += np.bincount(np.clip(l, 0, TLEN_MAX), minlength=TLEN_MAX + 1)
        b = s // DELFI_BIN_BP
        for k in np.unique(b):
            m = b == k; a_, b_ = int(sh[m].sum()), int(lo[m].sum()); rr, _ = _ratio(a_, b_)
            bins.append([c, int(k) * DELFI_BIN_BP, a_, b_, _r(rr, 5)])
        if x_at is not None:
            x = np.asarray(x_at(c, s + l // 2), float); ok = np.isfinite(x); unplaced += int((~ok).sum())
            for key, m in (("firm", ok & (x <= lstar)), ("loose", ok & (x > lstar))):
                dom[key][0] += int((sh & m).sum()); dom[key][1] += int((lo & m).sum())
    if S + Lg == 0: return _na("F1", "no fragments in the short or long classes")
    r, se = _ratio(S, Lg)
    out = dict(name=NAMES["F1"], status="OK", short=S, long=Lg, ratio=_r(r), ratio_se=_r(se), bins_5mb=bins, bins_columns=["chrom", "start", "short", "long", "ratio"], places=size_places(bins, S, Lg),
               length_histogram=hist.tolist(), classes_bp=dict(short=list(SHORT_BP), long=list(LONG_BP)), credit="Cristiano et al. 2019 (DELFI)")
    if x_at is None:
        out["domains"] = dict(status="NOT_AVAILABLE", reason="no domain looseness on this input (atlas v3 not available, or the BAM is not on hg19, the atlas's numbering)")
        return out
    d = dict(split_at="l* = 1/e (law module L_STAR): firm x <= l*, loose x > l*", unplaced_fragments=unplaced)
    for key in ("firm", "loose"):
        rr, ss = _ratio(*dom[key]); d[key] = dict(short=dom[key][0], long=dom[key][1], ratio=_r(rr), ratio_se=_r(ss))
    if d["firm"]["ratio"] is not None and d["loose"]["ratio"] is not None:
        d["loose_minus_firm"] = _r(d["loose"]["ratio"] - d["firm"]["ratio"]); d["loose_minus_firm_se"] = _r(math.hypot(d["firm"]["ratio_se"], d["loose"]["ratio_se"]))
    out["domains"] = d
    return out


# ---------------------------------------------------------------- B23 / F2: nucleosome footprint
def footprint(fr, sites):
    """sites: {cell: {chrom: run centres (bp)}} at each cell's unique unmethylated runs (atlas v3 percell_ref_v3, run_kind 2). Per cell,
    fragment midpoints within +-CENTRE_BP of a centre against those in the flanks (FLANK_BP on both sides), per bp:
    footprint = 1 - centre density / flank density (the coverage dip where the cell's chromatin is open), counting standard error from the
    two Poisson counts. Shares by least squares on the unique runs: each cell's runs are open in that cell alone, so the design is the identity
    and the shares are the non-negative footprints over their sum."""
    mid = {c: np.sort(s + l // 2) for c, (s, l) in fr.items()}; per_run = []
    cw = 2 * CENTRE_BP + 1; fw = 2 * (FLANK_BP[1] - FLANK_BP[0] + 1); cells = {}
    for g, by in sites.items():
        nc = nf = runs = 0
        for c, cen in by.items():
            m = mid.get(c)
            if m is None or not len(cen): continue
            cen = np.asarray(cen, np.int64); runs += len(cen)
            kc = np.searchsorted(m, cen + CENTRE_BP, "right") - np.searchsorted(m, cen - CENTRE_BP, "left"); nc += int(kc.sum()); kf = np.zeros(len(cen), np.int64)
            for sg in (-1, 1):
                a_, b_ = np.minimum(cen + sg * FLANK_BP[0], cen + sg * FLANK_BP[1]), np.maximum(cen + sg * FLANK_BP[0], cen + sg * FLANK_BP[1])
                kf += np.searchsorted(m, b_, "right") - np.searchsorted(m, a_, "left")
            nf += int(kf.sum()); per_run.append((g, c, cen, kc, kf))
        if runs == 0 or nf == 0: cells[g] = dict(status="NOT_ASSESSABLE", runs=runs, reason="no fragments in the flanks of the cell's runs"); continue
        rho = (nc / cw) / (nf / fw); se = rho * math.sqrt((1 / nc if nc else 1.0) + 1 / nf)
        cells[g] = dict(status="OK", runs=runs, centre_fragments=nc, flank_fragments=nf, footprint=_r(1 - rho), footprint_se=_r(se))
    ok = {g: max(v["footprint"], 0.0) for g, v in cells.items() if v["status"] == "OK"}; tot = sum(ok.values())
    for g, v in cells.items():
        if g in ok and tot > 0: v["share"] = _r(ok[g] / tot); v["share_se"] = _r(v["footprint_se"] / tot)
    return dict(name=NAMES["F2"], status="OK" if ok else "NOT_ASSESSABLE", cells=cells, centre_bp=CENTRE_BP, flank_bp=list(FLANK_BP), places=footprint_places(per_run, cw, fw),
                shares_rule="least squares on each cell's unique unmethylated runs (identity design): non-negative footprint over the sum",
                credit="Snyder et al. 2016 (window protection); Doebley et al. 2022 (Griffin)")


# ---------------------------------------------------------------- B24 / F3: positioning sharpness
def _circ_sd(l):
    th = 2 * np.pi * np.asarray(l, float) / HELICAL_REPEAT_BP; R = float(np.hypot(np.cos(th).mean(), np.sin(th).mean()))
    return ((HELICAL_REPEAT_BP / (2 * np.pi)) * math.sqrt(-2 * math.log(R)) if 0 < R < 1 else None), R


def _sharp(l):
    l = np.asarray(l)
    if len(l) < 2 * JACK_BLOCKS: return dict(status="NOT_ASSESSABLE", fragments=int(len(l)), reason=f"fewer than {2 * JACK_BLOCKS} sub-nucleosomal fragments")
    sd, R = _circ_sd(l)
    if sd is None: return dict(status="NOT_ASSESSABLE", fragments=int(len(l)), reason="no phase concentration")
    idx = np.arange(len(l)) % JACK_BLOCKS; js = np.array([(_circ_sd(l[idx != b])[0] or np.nan) for b in range(JACK_BLOCKS)])
    se = math.sqrt((JACK_BLOCKS - 1) / JACK_BLOCKS * np.nansum((js - np.nanmean(js)) ** 2))
    return dict(status="OK", fragments=int(len(l)), phase_sd_bp=_r(sd, 4), phase_sd_se_bp=_r(se, 4), phase_concentration=_r(R, 5))


def sharpness(fr, x_at=None):
    """Sub-nucleosomal fragments (SHORT_BP[0] to NUCLEOSOME_CORE_BP - 1 bp): one end's position relative to the other, modulo the 10.4 bp
    helical repeat; the circular standard deviation of that phase in bp (smaller = sharper positioning), with a block-jackknife standard
    error. Overall and, with x_at, firm (x <= l*) and loose (x > l*) domains. The candidate tie to the law (fuzziness rising with looseness)
    is reported as loose minus firm; no law function is called."""
    ls, xs = [], []
    for c in sorted(fr):
        s, l = fr[c]; m = (l >= SHORT_BP[0]) & (l < NUCLEOSOME_CORE_BP); ls.append(l[m])
        if x_at is not None: xs.append(np.asarray(x_at(c, s[m] + l[m] // 2), float))
    if not ls: return _na("F3", "no fragments")
    L_ = np.concatenate(ls)
    out = dict(name=NAMES["F3"], status="OK", overall=_sharp(L_), helical_repeat_bp=HELICAL_REPEAT_BP, lengths_bp=[SHORT_BP[0], NUCLEOSOME_CORE_BP - 1],
               credit="Schep et al. 2015 (NucleoATAC); Snyder et al. 2016")
    if x_at is None:
        out["domains"] = dict(status="NOT_AVAILABLE", reason="no domain looseness on this input"); return out
    X = np.concatenate(xs); lstar = float(LC.L_STAR); d = dict(split_at="l* = 1/e (law module L_STAR)")
    for key, m in (("firm", np.isfinite(X) & (X <= lstar)), ("loose", np.isfinite(X) & (X > lstar))): d[key] = _sharp(L_[m])
    if d["firm"]["status"] == "OK" and d["loose"]["status"] == "OK":
        d["loose_minus_firm_bp"] = _r(d["loose"]["phase_sd_bp"] - d["firm"]["phase_sd_bp"], 4)
        d["loose_minus_firm_se_bp"] = _r(math.hypot(d["loose"]["phase_sd_se_bp"], d["firm"]["phase_sd_se_bp"]), 4)
    out["domains"] = d
    return out


# ---------------------------------------------------------------- B25 / F4: fragmentomics versus methylation
def discordance(fp, deconv_rows, k=K_COUNT):
    """Delta_X = footprint share - Deconvolver share, both renormalised over the cells both instruments read, with the standard error from
    the footprint's counting error and the Deconvolver's reported interval (half-width / k)."""
    if not fp or fp.get("status") != "OK": return _na("F4", "the nucleosome footprint was not read on this input")
    dv = {str(r["cell"]).strip().lower(): r for r in (deconv_rows or []) if r.get("share") is not None}
    if not dv: return _na("F4", "no Deconvolver shares on this input (the Deconvolver reads the .pat route: give --pat with --fragment-bam of the same library)")
    fc = {g.strip().lower(): v for g, v in fp["cells"].items() if v.get("status") == "OK"}; both = sorted(set(fc) & set(dv))
    if not both: return _na("F4", "no cell read by both instruments")
    ft = sum(max(fc[g]["footprint"], 0.0) for g in both); dt = sum(float(dv[g]["share"]) for g in both)
    if ft <= 0 or dt <= 0: return _na("F4", "no positive share in the cells both instruments read")
    cells = {}
    for g in both:
        f = max(fc[g]["footprint"], 0.0) / ft; s = float(dv[g]["share"]) / dt; iv = dv[g].get("interval_95")
        sd = ((float(iv[1]) - float(iv[0])) / (2 * k) / dt) if iv else 0.0; sf = fc[g]["footprint_se"] / ft
        cells[g] = dict(footprint_share=_r(f), deconvolver_share=_r(s), delta=_r(f - s), delta_se=_r(math.hypot(sf, sd)))
    return dict(name=NAMES["F4"], status="OK", cells=cells, renormalised_over=both,
                note="a cell missing from one instrument's reference gives a discordance that is not a bias of either instrument")


# ---------------------------------------------------------------- the atlas site tables for the per-molecule readings
def tables_from_arrays(cpg, cls, x250, present_rows, params, cells, allbare=None):
    """One chromosome, compact. cpg (N,) 1-based CpG numbers; cls (C, N) atlas classes of every cell (1 held, 2 bare); x250 (G, N) domain
    looseness x 250 of the PRESENT cells (rows aligned with present_rows, indices into cells); params {cell: {L, kappa}}. Returns the CpG
    numbers of the all-held and all-bare CpGs and, per present cell, the law's per-call unwritten probability at all-held CpGs, PH
    (q with q = T eps, eps = EPS_DOMAIN(x, L): framework section 4), and the law's stray level at all-bare CpGs, PB
    (STRAY_DOMAIN(x, L, kappa)). allbare: the atlas's own all-bare list (percell_ref_v3) when given, else every cell classed bare."""
    import stage_law_sphere as LS
    cpg = np.asarray(cpg, np.int64); cls = np.asarray(cls)
    held = (cls == 1).all(0)
    bare = (np.isin(cpg, np.asarray(allbare, np.int64)) if allbare is not None else (cls == 2).all(0)) & ~held
    G = len(present_rows); PH = np.zeros((int(held.sum()), G), np.float32); PB = np.zeros((int(bare.sum()), G), np.float32)
    for j in range(G):
        c = cells[present_rows[j]]; L, k = params[c]["L"], params[c]["kappa"]; x = np.clip(np.asarray(x250[j], float) / 250.0, 1e-3, 1.0)
        PH[:, j] = LS.loss_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(x[held], L)))
        PB[:, j] = LC.STRAY_DOMAIN(x[bare], L, k)
    return dict(held=cpg[held], bare=cpg[bare], PH=PH, PB=PB)


def merge_tables(parts, n_cpg):
    """Chromosome parts into one lookup: TYPE (1 all-held, 2 all-bare, by genome-wide CpG number), ROW (CpG number -> row of PH or PB)."""
    TYPE = np.zeros(n_cpg + 2, np.int8); ROW = np.full(n_cpg + 2, -1, np.int32); oh = ob = 0
    for t in parts:
        TYPE[t["held"]] = 1; TYPE[t["bare"]] = 2; ROW[t["held"]] = oh + np.arange(len(t["held"])); ROW[t["bare"]] = ob + np.arange(len(t["bare"]))
        oh += len(t["held"]); ob += len(t["bare"])
    return dict(TYPE=TYPE, ROW=ROW, PH=np.concatenate([t["PH"] for t in parts]), PB=np.concatenate([t["PB"] for t in parts]))


def atlas_tables(present, params, r=None, chroms=AUTOSOMES, allbare=None):
    """The site tables from the atlas v3 (tier1 cls of every cell, x250 of the present cells), one chromosome at a time, autosomes only (sex
    chromosomes carry single-copy and inactivated alleles), with each chromosome's CpG positions and first CpG number for the fragment
    windows. None without the atlas or when no present cell is an atlas cell."""
    import stage_iamcell_atlas as V3
    if V3.root(r) is None: return None
    parts = []; pos = {}; first = {}; n_cpg = 0; cells = None; pr = []; pub = {}; pcol = None   # decision D20: the sites layer's published fragment-window column, when present
    for c in chroms:
        try: C = V3.layer("cls", c, r=r)
        except (AssertionError, FileNotFoundError, KeyError, ValueError): continue
        cells = [k for k in C.columns if k not in ("cpg", "pos")]; low = {k.strip().lower(): i for i, k in enumerate(cells)}
        pr = [low[p.strip().lower()] for p in present if p.strip().lower() in low]
        if not pr: return None
        X = V3.layer("x250", c, [cells[i] for i in pr], r=r)
        parts.append(tables_from_arrays(C["cpg"].to_numpy(), C[cells].to_numpy().T, X[[cells[i] for i in pr]].to_numpy().T, pr, params, cells, allbare))
        try:   # decision D20: the published column read when the sites layer carries it; the recomputation stays as its check
            import pyarrow.parquet as _pq
            _col = published_window_column(_pq.ParquetFile(V3.checked(V3.root(r), f"tier1/sites/sites_{c}.parquet")).schema_arrow.names)
            if _col is not None:
                _S = V3.layer("sites", c, [_col], r=r); pub[c] = _S.set_index("cpg")[_col].reindex(C["cpg"].to_numpy()).to_numpy(np.float64); pcol = _col; del _S
        except (AssertionError, FileNotFoundError, KeyError, ValueError): pass
        pos[c] = C["pos"].to_numpy(np.int64); first[c] = int(C["cpg"].iloc[0]); n_cpg = max(n_cpg, int(C["cpg"].max())); del C, X
    if not parts: return None
    T = merge_tables(parts, n_cpg); T.update(cells=[cells[i] for i in pr], pos=pos, cpg_first=first, published_windows=pub or None, published_window_column=pcol)
    return T


# ---------------------------------------------------------------- the per-molecule pass (.pat)
def _no_run_prob(Q):
    """Q (n_mol, n_calls, G): per-call unwritten probabilities (0 = a break or padding). P(no run of 3 or more unwritten calls), (n_mol, G)."""
    a0 = np.ones((Q.shape[0], Q.shape[2])); a1 = np.zeros_like(a0); a2 = np.zeros_like(a0)
    for t in range(Q.shape[1]):
        q = Q[:, t, :]; s = a0 + a1 + a2; a0, a1, a2 = s * (1 - q), a0 * q, a1 * q
    return a0 + a1 + a2


def _law_states(L):
    """The three law states' per-call written probability at the reference point (x = l*) and the sample's loose share L: held 1 - q
    (q = T eps, eps = EPS_DOMAIN(l*, L)), bare STRAY_DOMAIN(l*, L, KAPPA_POOLED), the coin flip CEILING_EPS (the full surface)."""
    import stage_law_sphere as LS
    lstar = float(LC.L_STAR); q0 = float(LS.loss_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(lstar, L))))
    kp = float(LC.KAPPA_POOLED); s0 = float(LC.STRAY_DOMAIN(lstar, L, kp)); coin = float(LC.CEILING_EPS)
    return dict(held=1 - q0, bare=s0, coin=coin)


STATES = ("bare", "held", "coin")

def class_given_state(n, p):
    """For a molecule of n calls, P(most-likely class c | law state s) at the law's three levels p: a 3 x 3 array [s, c], exact over k = 0..n
    with the same most-likely rule as uxm_on_law."""
    A = np.zeros((3, 3))
    for k in range(n + 1):
        ll = [k * math.log(p[t]) + (n - k) * math.log(1 - p[t]) for t in STATES]; cc = int(np.argmax(ll))
        for i, t in enumerate(STATES): A[i, cc] += math.comb(n, k) * p[t] ** k * (1 - p[t]) ** (n - k)
    return A

def state_shares(nk, p, min_calls, sh, N):
    """The law-state shares behind the classified U/X/M shares: the classified shares unmixed through the confusion matrix the law gives
    (class_given_state, weighted by the sample's own molecule lengths), on the simplex (non-negative least squares, normalised); SE by the
    delta method from the multinomial counting of the classified shares."""
    from scipy.optimize import nnls
    ln = collections.Counter()
    for (n, k), w in nk.items():
        if n >= min_calls: ln[n] += w
    A = sum(w * class_given_state(int(n), p) for n, w in ln.items()) / max(sum(ln.values()), 1)
    o = np.array([sh[t] for t in STATES])
    x, _ = nnls(np.vstack([A.T, 10.0 * np.ones(3)]), np.r_[o, 10.0]); x = x / x.sum()
    try:
        Ai = np.linalg.inv(A.T); Co = (np.diag(o) - np.outer(o, o)) / N; Cx = Ai @ Co @ Ai.T; se = np.sqrt(np.clip(np.diag(Cx), 0, None))
    except np.linalg.LinAlgError: se = np.full(3, np.nan)
    return dict(U=_r(x[0]), M=_r(x[1]), X=_r(x[2]), U_se=_r(se[0]), M_se=_r(se[1]), X_se=_r(se[2]),
                confusion={t: {c: _r(A[i, j], 6) for j, c in enumerate(STATES)} for i, t in enumerate(STATES)},
                meaning="the shares of molecules in each law state, the classified shares corrected for the law's own misclassification at each molecule length")

def uxm_on_law(nk, L, min_calls):
    """nk: Counter {(calls, written): molecules}. Each molecule's most likely law state by its binomial likelihood; shares with counting
    standard errors. U = the bare state (unmethylated), M = the held state, X = the coin flip (every site of the molecule at 1/2)."""
    if L is None or not (0 < float(L) < 1): return _na("uxm", "needs the sample's PMD fraction (loose share) from the molecule count")
    p = _law_states(float(L)); tot = collections.Counter()
    for (n, k), w in nk.items():
        if n < min_calls: continue
        ll = {s: k * math.log(v) + (n - k) * math.log(1 - v) for s, v in p.items()}; tot[max(ll, key=ll.get)] += w
    N = sum(tot.values())
    if N == 0: return _na("uxm", f"no molecules with at least {min_calls} calls")
    sh = {s: tot[s] / N for s in ("bare", "held", "coin")}; se = {s: math.sqrt(v * (1 - v) / N) for s, v in sh.items()}
    st = state_shares(nk, p, min_calls, sh, N)
    return dict(name=NAMES["uxm"], status="OK", molecules=int(N), min_calls=min_calls, U=_r(sh["bare"]), X=_r(sh["coin"]), M=_r(sh["held"]),
                U_se=_r(se["bare"]), X_se=_r(se["coin"]), M_se=_r(se["held"]), state_shares=st, law_levels={k: _r(v, 8) for k, v in p.items()}, loose_share=_r(L, 5),
                rule="each molecule's most likely state among the law's three levels at l* = 1/e and the sample's loose share (kappa pooled, flagged); no cut-offs")


def pat_pass(lines, shares, T=None, dref=None, L=None, min_calls=None, sib_markers=SIBLING_MARKERS):
    """ONE pass over the sample's molecule lines (chrom, first CpG index, pattern, copies). shares: {cell: share} of the cells present (in
    T's column order when T is given). T: site tables (all-held / all-bare); dref: (mu DataFrame indexed by CpG number, cells) of the
    Deconvolver's v3 reference. Returns the per-molecule readings: uxm (C15), assignment (B12), siblings (B14), loss_runs (B28), background
    (K21, AT17)."""
    import stage_q2_selfref as Q2
    min_calls = min_calls or Q2.QUAL_MIN_CALLS
    present = list(shares); f = np.array([max(float(shares[c]), 0.0) for c in present]); f = f / f.sum() if f.sum() > 0 else f
    nk = collections.Counter(); MK = None; mols = []
    if dref is not None and present:
        mu, ref_cells = dref; low = {c.strip().lower(): c for c in ref_cells}; pc = [low.get(c.strip().lower()) for c in present]
        keep = [i for i, c in enumerate(pc) if c is not None]
        if keep:
            idx = np.array([int(k) for k in mu.index], np.int64); o_ = np.argsort(idx); MK = idx[o_]; MKl = MK.tolist()
            MU = np.clip(mu[[pc[i] for i in keep]].to_numpy(float)[o_], MU_FLOOR, 1 - MU_FLOOR)
    TY = None
    if T is not None and len(f): TY, RW, PH, PB = T["TYPE"], T["ROW"], T["PH"], T["PB"]
    st8 = dict(run_obs=0.0, run_mol=0.0, run_exp=0.0); buf = []
    bg = dict(calls=0.0, written=0.0, exp_written=0.0, mols=0.0, full=0.0, exp_full=0.0, full_calls=0.0, full_written=0.0)

    def flush():
        if not buf: return
        n = max(len(q) for q, _ in buf); Q = np.zeros((len(buf), n, PH.shape[1]))
        for i, (q, _) in enumerate(buf): Q[i, : len(q)] = q
        P = 1 - _no_run_prob(Q); w = np.array([w_ for _, w_ in buf], float); st8["run_exp"] += float((w[:, None] * P * f[None, :]).sum()); buf.clear()

    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i0, pat, w = int(p[1]), p[2], int(p[3]); arr = np.frombuffer(pat.encode(), np.uint8); called = arr != 46
        if not called.any(): continue
        y_all = arr == 67; n_c = int(called.sum()); k_c = int((y_all & called).sum()); nk[(n_c, k_c)] += w; e = i0 + len(pat) - 1
        if MK is not None:
            a = bisect.bisect_left(MKl, i0)
            if a < len(MKl) and MKl[a] <= e:
                rows = np.arange(a, bisect.bisect_right(MKl, e)); ps = MK[rows] - i0; ok = called[ps]
                if ok.any(): mols.append((rows[ok], y_all[ps[ok]].astype(np.int8), w))
        if TY is None or e >= len(TY) or p[0] not in AUTOSOMES: continue
        ty = TY[i0: e + 1]
        bm = (ty == 2) & called                                   # K21 / AT17: calls at all-bare CpGs
        if bm.any():
            s = PB[RW[i0 + np.nonzero(bm)[0]]]; yb = y_all[bm]; nb = int(bm.sum())
            bg["calls"] += w * nb; bg["written"] += w * int(yb.sum()); bg["exp_written"] += w * float((s @ f).sum())
            if nb >= 3:
                bg["mols"] += w; bg["exp_full"] += w * float(np.prod(s, 0) @ f)
                if yb.all(): bg["full"] += w; bg["full_calls"] += w * n_c; bg["full_written"] += w * k_c
        hm = (ty == 1) & called                                   # B28: consecutive called all-held CpGs
        if hm.sum() < 3: continue
        stretches = []; cur = []
        for j in np.nonzero(hm)[0].tolist():
            if cur and j != cur[-1] + 1: stretches.append(cur); cur = []
            cur.append(j)
        stretches.append(cur); stretches = [s_ for s_ in stretches if len(s_) >= 3]
        if not stretches: continue
        st8["run_mol"] += w; st8["run_obs"] += w * any("TTT" in "".join(pat[j] for j in s_) for s_ in stretches)
        q = []
        for s_ in stretches:
            if q: q.append(np.zeros(PH.shape[1]))
            q.extend(PH[RW[i0 + np.array(s_)]])
        buf.append((np.asarray(q), w))
        if len(buf) >= BATCH: flush()
    if TY is not None: flush()
    out = dict(uxm=uxm_on_law(nk, L, min_calls))
    if MK is None:
        why = "no Deconvolver shares or no v3 Deconvolver reference (Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet)"
        out["assignment"] = _na("assignment", why); out["siblings"] = _na("siblings", why)
    elif not mols:
        out["assignment"] = _na("assignment", "no molecule carries a marker CpG"); out["siblings"] = _na("siblings", "no molecule carries a marker CpG")
    else:
        ff = f[keep] / f[keep].sum(); out["assignment"], out["siblings"] = _identify(mols, MU, [present[i] for i in keep], ff, sib_markers)
    if TY is None:
        out["loss_runs"] = _na("loss_runs", NO_SHARES if not len(f) else NO_ATLAS); out["background"] = _na("background", NO_SHARES if not len(f) else NO_ATLAS)
        return out
    ro, rm, rx = st8["run_obs"], st8["run_mol"], st8["run_exp"]
    if rm == 0 or rx <= 0: out["loss_runs"] = _na("loss_runs", "no molecule with three consecutive calls at all-held CpGs")
    else:
        band = K_COUNT * math.sqrt(rx)
        out["loss_runs"] = dict(name=NAMES["loss_runs"], status="OK", molecules=int(rm), observed=int(ro), law_expected=_r(rx, 3),
                                observed_per_million=_r(1e6 * ro / rm, 3), law_expected_per_million=_r(1e6 * rx / rm, 3), ratio=_r(ro / rx, 4),
                                ratio_se=_r(math.sqrt(max(ro, 1.0)) / rx, 4),
                                state=("within counting (k = 2)" if abs(ro - rx) <= band else ("exceedance above" if ro > rx else "exceedance below")),
                                law="per call q with q = T eps(x, L) for each present cell (framework section 4), x the cell's own domain looseness; mixed by the Deconvolver's shares",
                                scope="autosomes; all-held = every atlas cell classed held (allelic and imprinted sites are not classed held)")
    if bg["calls"] == 0: out["background"] = _na("background", "no calls at all-bare CpGs")
    else:
        ob, ex, n = bg["written"], bg["exp_written"], bg["calls"]
        out["background"] = dict(name=NAMES["background"], status="OK", calls=int(n), written_calls_per_million=_r(1e6 * ob / n, 3),
                                 law_stray_per_million=_r(1e6 * ex / n, 3), excess_per_million=_r(1e6 * (ob - ex) / n, 3), excess_se_per_million=_r(1e6 * math.sqrt(max(ob, 1.0)) / n, 3),
                                 molecules_3plus=int(bg["mols"]), fully_written_molecules_per_million=_r(1e6 * bg["full"] / bg["mols"], 3) if bg["mols"] else None,
                                 law_fully_written_per_million=_r(1e6 * bg["exp_full"] / bg["mols"], 6) if bg["mols"] else None,
                                 whole_fragment_written_share=_r(bg["full_written"] / bg["full_calls"], 4) if bg["full_calls"] else None,
                                 term="the sample's own background (its excess over the law's stray level), carried as its own term before any unmethylated-side score; owned by no atlas cell (F539)")
    return out


def _lineage_groups():
    """The chain's sibling groups, read from stage_0_intake.py's LINEAGE and FAMILY tables as literals (one source; importing that module
    would also load the intake gate's thresholds): blood cells by lineage, other atlas cells by tissue family, as stage_0_intake.lineage_group."""
    import ast
    T = ast.parse(open(os.path.join(HERE, "stage_0_intake.py"), encoding="utf-8").read()); tab = {}
    for n in T.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("LINEAGE", "FAMILY"): tab[n.targets[0].id] = ast.literal_eval(n.value)
    lin = {c: g for g, cs in tab.get("LINEAGE", {}).items() for c in cs}; fam = {c: g for g, cs in tab.get("FAMILY", {}).items() for c in cs}
    return lambda c: fam.get(c) or lin.get(c) or c


def _identify(mols, MU, cells, f, sib_markers):
    """B12: each molecule's posterior over the present cells, P(g | calls) ~ f_g prod mu_g^y (1 - mu_g)^(1 - y); B14: sibling pairs."""
    group = _lineage_groups()
    lm, l1 = np.log(MU), np.log(1 - MU); LL = np.zeros((len(mols), len(cells))); W = np.zeros(len(mols)); NC = np.zeros(len(mols))
    for i, (rows, y, w) in enumerate(mols): LL[i] = y @ lm[rows] + (1 - y) @ l1[rows]; W[i] = w; NC[i] = len(rows)
    lp = LL + np.log(np.maximum(f, 1e-300)); lp -= lp.max(1, keepdims=True); P = np.exp(lp); P /= P.sum(1, keepdims=True)
    tw = W.sum(); asg = (W[:, None] * P).sum(0); mx = np.repeat(P.max(1), W.astype(np.int64))
    A = dict(name=NAMES["assignment"], status="OK", molecules=int(tw), mean_marker_calls=_r((W * NC).sum() / tw, 3),
             cells={c: dict(assigned_molecules=_r(asg[j], 2), assigned_share=_r(asg[j] / tw), prior_share=_r(f[j])) for j, c in enumerate(cells)},
             max_posterior={f"p{v}": _r(float(np.percentile(mx, v)), 4) for v in (50, 90, 99, 99.9)},
             scoring="each cell's errors weighted by these posteriors are read on the law by the per-cell stage (stage_percell_law, EM responsibilities)",
             credit="UXM fragment-level deconvolution (Loyfer et al. 2023)")
    pairs = {}
    for a in range(len(cells)):
        for b in range(a + 1, len(cells)):
            ga, gb = group(cells[a]), group(cells[b])
            if ga != gb or ga == cells[a]: continue
            top = np.zeros(len(MU), bool); top[np.argsort(-np.abs(MU[:, a] - MU[:, b]))[:sib_markers]] = True; na = nb_ = 0.0
            for i, (rows, y, w) in enumerate(mols):   # each molecule weighted by its posterior of belonging to the pair (B12), so other cells' molecules do not enter
                m = top[rows]; wp = w * (P[i, a] + P[i, b])
                if not m.any() or wp <= 0: continue
                rr, yy = rows[m], y[m]; llr = yy @ (lm[rr, a] - lm[rr, b]) + (1 - yy) @ (l1[rr, a] - l1[rr, b])
                if llr > 0: na += wp
                elif llr < 0: nb_ += wp
            n = na + nb_; key = f"{cells[a]} | {cells[b]}"
            if n == 0: pairs[key] = dict(status="NOT_ASSESSABLE", reason="no molecule at the pair's markers"); continue
            fa = na / n
            pairs[key] = dict(status="OK", markers=int(top.sum()), molecules_weighted=_r(n, 2), classed_first=_r(na, 2), classed_second=_r(nb_, 2), first_fraction=_r(fa, 4),
                              first_fraction_se=_r(math.sqrt(fa * (1 - fa) / n), 4), deconvolver_first_fraction=_r(f[a] / (f[a] + f[b]), 4) if f[a] + f[b] > 0 else None)
    S = dict(name=NAMES["siblings"], status="OK" if pairs else "NOT_ASSESSABLE", pairs=pairs, lineage_rule="stage_0_intake.lineage_group")
    if not pairs: S["reason"] = "no two present cells share a lineage group"
    return A, S


# ---------------------------------------------------------------- the chain's call
def _shares(o):
    rows = (o.get("cell_shares") or {}).get("cells") or []
    return {str(r["cell"]): float(r["share"]) for r in rows if r.get("share") is not None and float(r["share"]) > 0}, rows


def _x_lookup(pos, xw):
    """(chrom, midpoints) -> the weighted domain looseness at the nearest atlas CpG (hg19)."""
    def f(c, m):
        p = pos.get(c); x = xw.get(c); m = np.asarray(m, np.int64)
        if p is None or x is None or len(p) < 2: return np.full(len(m), np.nan)
        i = np.clip(np.searchsorted(p, m), 1, len(p) - 1); i = np.where(np.abs(p[i - 1] - m) <= np.abs(p[i] - m), i - 1, i); return x[i]
    return f


def atlas_fragment_maps(weights, r=None, chroms=AUTOSOMES, ref=None):
    """For the fragment channel: per chromosome the atlas CpG positions (hg19), the domain looseness weighted by the Deconvolver's shares
    (every atlas cell equally when there are none: nothing assumed absent) and every atlas cell's unique unmethylated run centres (bp) from
    percell_ref_v3. None without the atlas."""
    import stage_iamcell_atlas as V3, stage_percell_law as PL
    if V3.root(r) is None: return None
    ref = ref if ref is not None else PL.load_ref(); pos, xw, first = {}, {}, {}
    for c in chroms:
        try: X = V3.layer("x250", c, r=r)
        except (AssertionError, FileNotFoundError, KeyError, ValueError): continue
        cells = [k for k in X.columns if k not in ("cpg", "pos")]; low = {k.strip().lower(): k for k in cells}
        w = {low[k.strip().lower()]: v for k, v in (weights or {}).items() if k.strip().lower() in low} or {k: 1.0 for k in cells}; tw = sum(w.values())
        xw[c] = sum(X[k].to_numpy(float) * (v / tw) for k, v in w.items()) / 250.0; pos[c] = X["pos"].to_numpy(np.int64); first[c] = int(X["cpg"].iloc[0])
    sites = {}
    if ref is not None:
        for j, g in enumerate(str(x) for x in ref["cells"]):
            m = (ref["run_cell"] == j) & (ref["run_kind"] == 2); lo, hi = ref["run_lo"][m], ref["run_hi"][m]
            for c, p in pos.items():
                a = first[c]; k = (lo >= a) & (hi < a + len(p))
                if k.any(): sites.setdefault(g, {})[c] = (p[lo[k] - a] + p[hi[k] - a]) // 2
    return dict(pos=pos, x=xw, sites=sites)


def channel(a, o, cnt=None):
    """Every fragment-family reading for one run, written to the bundle at o['fragment_channel']. a: the run's arguments (pat, bam,
    fragment_bam, assembly); o: the bundle so far (cell_shares, development.law_sphere.control_free, iam_a.count); cnt: the Q2 count."""
    out = dict(stage="fragments", label="the fragment family: fragment ends and lengths (address) and per-molecule readings on IAM's Law (performance)",
               route="pat" if getattr(a, "pat", None) else ("bam" if getattr(a, "bam", None) else None))
    shares, rows = _shares(o)
    # decision D15 (2026-12-10): the CpG-density standardization (control-built weights) is retired
    fb = getattr(a, "fragment_bam", None) or getattr(a, "bam", None); out["fragment_source"] = os.path.basename(fb) if fb else None
    if not fb:
        for k in ("F1", "F2", "F3", "F4"): out[k] = _na(k, PAT_NO_ENDS)
    else:
        fr, tally = fragments_from_bam(fb); out["fragment_tally"] = tally
        if not fr:
            why = ("single-end reads carry one end only: the fragment length needs paired-end reads" if tally["paired"] == 0
                   else "no properly paired autosomal fragment passed the read filters (mapping quality, duplicates, length)")
            for k in ("F1", "F2", "F3", "F4"): out[k] = _na(k, why)
        else:
            asm = str(getattr(a, "assembly", "hg19") or "hg19"); maps = atlas_fragment_maps(shares) if asm == "hg19" else None
            xa = _x_lookup(maps["pos"], maps["x"]) if maps else None
            out["F1"] = size_profile(fr, xa); out["F3"] = sharpness(fr, xa)
            out["F2"] = footprint(fr, maps["sites"]) if maps and maps["sites"] else _na("F2", NO_ATLAS if asm == "hg19" else f"atlas v3 positions are hg19; this BAM is on {asm}")
            out["F4"] = discordance(out["F2"], rows)
    if getattr(a, "pat", None):
        import gzip, stage_percell_law as PL, stage_seq_atlas as SQ
        op = (lambda f_: gzip.open(f_, "rt")) if a.pat.endswith(".gz") else (lambda f_: open(f_))
        L = ((o.get("iam_a") or {}).get("count") or {}).get("loose_share", (cnt or {}).get("loose_share"))
        T = None
        if shares:
            ref = PL.load_ref(); _pp = PL.cell_params(list(shares)); _okL = [c for c in shares if (_pp.get(str(c)) or {}).get("L") is not None]   # A9: cells without L have no law tables
            T = atlas_tables(_okL, _pp, allbare=None if ref is None else ref.get("allbare")) if _okL else None
        dr = SQ.deconv_reference_v3(); dref = (dr[0]["mu"], dr[0]["cells"]) if dr is not None else None
        sh = shares
        if T is not None:
            low = {c.strip().lower(): c for c in shares}; sh = {c: shares[low[c.strip().lower()]] for c in T["cells"]}
            mk = {}
            if dref is not None:
                idx = np.array([int(k) for k in dref[0].index], np.int64)
                for c, p in T["pos"].items():
                    a0 = T["cpg_first"][c]; k = np.sort(idx[(idx >= a0) & (idx < a0 + len(p))] - a0)
                    if len(k): mk[c] = k
            out["windows"] = window_summary(T["pos"], mk, published=T.get("published_windows"), column=T.get("published_window_column"))
        else: out["windows"] = _na("windows", NO_SHARES if not shares else NO_ATLAS)
        with op(a.pat) as fh: out.update(pat_pass(fh, sh, T, dref, L))
        # build 2026-12-11 (rows B18, B15): a SECOND pass, after the background term is read: blocks on one molecule against the law's
        # Poisson-binomial tail, then the flagged molecules named by cell (stage_blocks.second_pass)
        import stage_blocks as _SB
        if T is not None:
            with op(a.pat) as fh: out.update(_SB.second_pass(fh, sh, T, dref, out.get("background")))
        else:
            for k in ("blocks", "anomalous"): out[k] = _SB._na(k, NO_SHARES if not shares else NO_ATLAS)
    else:
        out["windows"] = _na("windows", "read on the .pat route, from the atlas v3 positions, beside the per-molecule readings")
        import stage_blocks as _SB
        for k in ("assignment", "siblings", "loss_runs", "uxm", "background"): out[k] = _na(k, BAM_NO_PATTERNS)
        for k in ("blocks", "anomalous"): out[k] = _SB._na(k, BAM_NO_PATTERNS)   # their names live in stage_blocks (fix 2026-12-11: W_FRAG_BAM KeyError)
    cnt_o = (o.get("iam_a") or {}).get("count")
    if isinstance(cnt_o, dict):   # C15: the cut-off U/X/M shares (0.70, and 0.2 / 0.8 on a molecule's methylated fraction) leave the output
        out["removed_from_count"] = [k for k in ("mol_low_share", "mol_mid_share") if k in cnt_o]
        for k in out["removed_from_count"]: cnt_o.pop(k)
    return out


PLACES_FDR = 0.05     # Benjamini-Hochberg rate for the fragment places (2026-12-14)
PLACES_MAX = 500      # places kept per reading, most significant first
FOOTPRINT_BLOCK_BP = 1_000_000   # runs pooled per cell in 1 Mb blocks for the footprint places


def _bh(p):
    p = np.asarray(p, float); n = len(p)
    if not n: return p
    o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1.0)


def footprint_places(per_run, cw, fw, block_bp=None):
    """Blocks of a cell's unique unmethylated runs where the fragment coverage dips (2026-12-14): each cell's runs pooled in genome blocks of
    FOOTPRINT_BLOCK_BP (a single run's centre holds a few fragments at plasma depth); under no dip a midpoint near a run falls in the centre
    window with probability cw / (cw + fw); one-sided binomial p of the pooled centre count being as low as read, Benjamini-Hochberg at
    PLACES_FDR. Each place carries the cell whose runs it holds (a dip at an uncalled cell's runs is a lead to an unnamed tissue)."""
    from scipy.stats import binom
    bb = block_bp or FOOTPRINT_BLOCK_BP; acc = {}
    for cell, chrom, cen, kc, kf in per_run:
        for k in np.unique(cen // bb):
            m = (cen // bb) == k; r = acc.setdefault((cell, chrom, int(k)), [0, 0, 0]); r[0] += int(kc[m].sum()); r[1] += int(kf[m].sum()); r[2] += int(m.sum())
    rows = [(c, ch, k, nc, nf, nr) for (c, ch, k), (nc, nf, nr) in acc.items() if nc + nf >= 20]
    if not rows: return dict(status="NOT_ASSESSABLE", reason="no block of runs with at least 20 fragments near them", tested=0)
    p0 = cw / (cw + fw); pv = [float(binom.cdf(nc, nc + nf, p0)) for _, _, _, nc, nf, _ in rows]
    q = _bh(pv); keep = np.flatnonzero(q <= PLACES_FDR); keep = keep[np.argsort(q[keep])][:PLACES_MAX]
    pl = [dict(cell=rows[i][0], chr=rows[i][1], start=rows[i][2] * bb, end=(rows[i][2] + 1) * bb, runs=rows[i][5], centre_fragments=rows[i][3], flank_fragments=rows[i][4],
               dip=_r(1 - (rows[i][3] / cw) / max(rows[i][4] / fw, 1e-12), 4), p=pv[i], q=float(q[i])) for i in keep]
    by = {}
    for x in pl: by[x["cell"]] = by.get(x["cell"], 0) + 1
    tested_by = {}
    for r in rows: tested_by[r[0]] = tested_by.get(r[0], 0) + 1
    return dict(status="OK", tested=len(rows), called=int((q <= PLACES_FDR).sum()), kept=len(pl), by_cell=by, tested_by_cell=tested_by, block_bp=bb, places=pl,
                rule=f"each cell's runs pooled in {bb // 1_000_000} Mb blocks; centre count against flanks, one-sided binomial at cw / (cw + fw), Benjamini-Hochberg 5 %")


def size_places(bins, S, Lg):
    """5 Mb bins whose short share departs from the genome's other bins (2026-12-14): z = (bin share - median share) / sd, sd the larger of the
    bin's binomial error and the bins' robust spread (1.4826 x MAD), so the person's own spread across the genome is in the null (an empirical
    null, as Planck reads noise from the data); two-sided, Benjamini-Hochberg at PLACES_FDR; direction 'shorter' (more open) or 'longer'."""
    from scipy.stats import norm
    B = [(c, st, a_, b_) for c, st, a_, b_, _ in bins if a_ + b_ >= 50]
    if len(B) < 10: return dict(status="NOT_ASSESSABLE", reason=f"{len(B)} 5 Mb bins with at least 50 fragments (10 needed)", tested=len(B))
    sh = np.array([a_ / (a_ + b_) for _, _, a_, b_ in B]); med = float(np.median(sh)); mad = 1.4826 * float(np.median(np.abs(sh - med)))
    n = np.array([a_ + b_ for _, _, a_, b_ in B], float); sd = np.maximum(np.sqrt(med * (1 - med) / n), mad)
    z = (sh - med) / sd; pv = 2 * norm.sf(np.abs(z)); q = _bh(pv); keep = np.flatnonzero(q <= PLACES_FDR); keep = keep[np.argsort(q[keep])][:PLACES_MAX]
    pl = [dict(chr=B[i][0], start=B[i][1], end=B[i][1] + DELFI_BIN_BP, short=B[i][2], long=B[i][3], z=_r(float(z[i]), 3), q=float(q[i]),
               direction="shorter (more open)" if z[i] > 0 else "longer (more protected)") for i in keep]
    return dict(status="OK", tested=len(B), called=int((q <= PLACES_FDR).sum()), kept=len(pl), median_short_share=_r(med, 5), robust_sd=_r(mad, 6), places=pl,
                rule="each bin's short share against the median of all bins, sd the larger of binomial and the bins' robust spread (MAD), Benjamini-Hochberg 5 %")
