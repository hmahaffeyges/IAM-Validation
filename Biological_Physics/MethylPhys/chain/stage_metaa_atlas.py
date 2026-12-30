"""stage_metaa_atlas.py - Met-A read against IAM-Atlas v2.1, for any atlas cell (DEVELOPMENT, DEV-METAA-ATLAS-01, written 2026-10-21).

NOT COMMISSIONED. Every record this module returns carries flag = "read against IAM-Atlas v2.1; not commissioned by our standards". The
commissioned Met-A (stage_m_met_a.py, conductor_v3.py) reads neutrophils against purified arrays of the same cell and is not changed by
this module. Purified arrays exist for few cell types; IAM-Atlas v2.1 holds a reference with its uncertainty for all 79.

The instrument's job: a reference sample of a cell, read against that cell in IAM-Atlas v2.1 and tared against reference samples of the same
cell run the same way, reads Normal; a planted loss of the cell's pattern moves it by the shift the reading predicts.

  identity_sites(cell)   Met-A's own site rule (metA_floors_v1_2: healthy spread <= 0.05; mean 0.75-0.95 or 0.05-0.25; at most 3,000 per
                         side), applied to the atlas: spread = the atlas's person-to-person width (person-to-person spread, donor_sd, with the atlas's
                         own uncertainty, half its 95 % range over 1.96), mean = the atlas's best value. Where more than 3,000 sites qualify on
                         a side, the 3,000 of smallest person-to-person width are kept (DEV_METAA_ATLAS_01.md, design addition 1; fixed before reading).
  read(beta, cell)       A = mean H(beta) over the identity sites the sample measured / mean H(atlas best value) over the same sites, with
                         the shift a 1 % loss of the cell's pattern would make, and the detection-limit inputs. The atlas blends 21 sources
                         and sits slightly softer than one array (DEV-REFERENCES-01), so this A is not Normal-calibrated on its own: it is
                         printed "untared" until tare() reads it.
  tare(A, refs)          A_rel = A / median(A of at least 3 reference samples of the same cell run the same way), the chain's same-run tare
                         (conductor_v3.stage_t_tare's rule); it cancels any reference offset, whatever its size or sign. Never centered on the
                         sample itself (that hides a loss at every site: DEV-SELFTARE-03).
"""
import os, json, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ATLAS = os.path.join(HERE, "..", "atlas", "v2.1"); NA = 65535
SEQ_TERM = json.load(open(os.path.join(HERE, "Runtime Matrices", "Atlas_V21", "sequencing_term_v1.json")))   # the atlas's measured sequencing source term
FLAG = "read against IAM-Atlas v2.1; not commissioned by our standards (DEV-METAA-ATLAS-01)"
def _flag():   # 2026-11-03: the flag names the ruler actually used (the fixed FLAG said IAM-Atlas v2.1 on sequencing too; corrected, disclosed)
    return ("read against the IAM Sequencing Atlas; not commissioned by our standards (DEV-METAA-ATLAS-01)" if SEQ_ATLAS else FLAG)
RULE = dict(spread_max=0.05, high=(0.75, 0.95), low=(0.05, 0.25), per_side=3000, coverage_min=0.90, normal=(0.95, 1.05), min_refs=3)
SEQ_REFERENCE_STATE = "atlas ruler; laboratory part from this sample's own reads (no same-run healthy tare)"   # 2026-11-20 (edit 224)
SEQ_REFERENCE_RULE = {   # 2026-11-20 (edit 224; author 2026-11-07: 'healthy for comparisons MUST always come from the atlas's'): what each sequencing reading is referenced to
    "rule": "No sequencing reading is tared with same-run or same-laboratory healthy samples. The atlases are the only healthy reference; laboratory and library differences are measured from the sample's own reads.",
    "IAM-A": "self: its own line (held error against its own loose share); no atlas, no tare",
    "CP1 run lengths, islands meter, clock sites, copy timing, TERR/GLB line locality": "self: the sample against itself (independent losses, the islands' own zero, late against early copied DNA, tile against tile)",
    "IAM-A C-Score, whole-genome sequencing globe": "self: each region against the sample's own held error",
    "Deconvolver": "atlas: which cells and their shares (identity only)",
    "Coupling-A": "atlas: the type's healthy coupling",
    "Met-A sequencing (sorted cell, whole sample, each cell in the mix), Met-A-side C-Score, territories": "atlas, in this sample's own Deconvolver mix; laboratory part from its own reads: the islands meter (its own false-mark rate), the library floor at the sites read, the expectation at its own read count; for an atlas library, the other sealed donor half (--seq-ref-half, --seq-half-cols)",
    "IAM's Law Sphere": "the law's expected point, with the sample's own line (hold against self) and the atlas angle beside it",
    "legacy": "the word 'untared' and the optional same-run tare (A / median of >= 3 same-run healthy samples) are left from the array method that this rule retired; on sequencing neither applies",
}

def sequencing_reference(o):
    # 2026-11-20 (edit 224): for a sequenced sample, replace the legacy state 'untared' in every atlas-referenced reading with what it is referenced to, and put
    # SEQ_REFERENCE_RULE in the bundle. Returns the readings changed.
    changed = []
    def fix(d, name):
        if isinstance(d, dict) and (d.get("state") is None or str(d.get("state")).startswith("untared")) and (d.get("A") is not None or d.get("C") is not None or d.get("sets") or d.get("cells") or d.get("whole_genome")):
            d["state"] = SEQ_REFERENCE_STATE; changed.append(name)
    for k in ("met_a_whole", "met_a_each_cell", "territories", "cscore_each_cell"): fix(o.get(k), k)
    def deep(d, name):   # edit 242: every nested reading and note, not only the top of each block
        if isinstance(d, dict):
            for kk, v in list(d.items()):
                if kk == "state" and isinstance(v, str) and v.startswith("untared"): d[kk] = SEQ_REFERENCE_STATE; changed.append(name)
                elif kk == "note" and isinstance(v, str) and (v.startswith("untared") or "same series are the comparison" in v):
                    d[kk] = re.sub(r"^untared;?\s*", "", v).strip().replace("healthy samples of the same series are the comparison", "referenced to the IAM Sequencing Atlas in the sample's own mix (no same-run reference samples)") or SEQ_REFERENCE_STATE; changed.append(name + ".note")
                else: deep(v, name)
        elif isinstance(d, list):
            for v in d: deep(v, name)
    for k in ("met_a_whole", "met_a_each_cell", "territories", "cscore_each_cell"): deep(o.get(k), k)
    fix(o.get("metaa_atlas"), "metaa_atlas")
    o["reference_rule"] = SEQ_REFERENCE_RULE
    return changed

METAA_SEQ_READINGS = '### The three Met-A readings on a sequenced sample, and why they can differ on one library\n\nMet-A asks whether a cell\'s methylation record has become more disordered than a reference cell of the same type holds it (normalized methylation entropy against a cell-type-matched reference). On a sequenced sample the chain reads it three ways. Each uses a different set of sites and a different healthy expectation, so on one library the three need not agree.\n\n| Reading | Sites read | Healthy expectation | Question it answers |\n|---|---|---|---|\n| Sorted-cell Met-A | The identity sites of the library\'s own cell type (Met-A\'s site rule on IAM-Atlas v2.1) | That type\'s healthy people in the IAM Sequencing Atlas: each person\'s expected disorder at the sample\'s own read depth, averaged over the people, so the differences between healthy people enter as they are | Has this cell type\'s identity record moved? |\n| Met-A for each cell in the mix | Each found cell\'s identity sites | The atlas mixed in the sample\'s own cell shares (IAM-Deconvolver) at those sites | In a mixed sample, which cell has moved? |\n| Whole-sample Met-A | Every IAM-Atlas v2.1 site, each weighted by how firmly a reference sample of this mix holds it, \\|0.5 - e\\| | The atlas mixed in the sample\'s own cell shares, each type\'s level pooled over its reference donors | Has the sample as a whole departed? |\n\n**Why "whole sample" on a sorted library.** The name comes from blood, where a sample is a mix of cells. On a sorted library the same route still runs, with the IAM-Deconvolver\'s shares: most of the share goes to the library\'s own type and a few percent to close relatives (on a sorted heart-muscle library, for example, a few percent to lung epithelium and heart fibroblasts). Sorted-cell Met-A uses the library\'s own type only.\n\n**Status.** Whole-sample Met-A is development. On healthy atlas libraries never used to build the reference it reads below sorted-cell Met-A in most types; two causes are being tested (the pooled healthy expectation, and the mix weights on a sorted library), and the measurements are in the development log.\n'   # 2026-11-21 (edit 234): the three Met-A readings on sequencing, for the SOP, Decoder and report
V21_FALLBACK = False   # edit 280: off by default (the one button sets it from --v21-presence); edit 268: a found cell the IAM Sequencing Atlas lacks is read on IAM-Atlas v2.1 in sequencing units, flagged
V21_FOUND = set()     # edit 270: v2.1-only cells v2.1's presence reading found in this sample (share >= 1 %); only these (and V21_FORCE) take the fallback
V21_FORCE = set()     # edit 268, development: shared cells read on v2.1 instead (the agreement test of design PRIVATE-V21SEQ)
V21_USED = []         # edit 268: the cells read on v2.1 in this run (a list, so the bundle records it as JSON)
SEQ_ATLAS = None   # 2026-10-30: a folder of the IAM Sequencing Atlas at v2.1's sites (stage_seq_atlas.ARRAY_COLS); set for a sequenced sample, _col serves it
SEQ_LEVEL = "pooled"   # 2026-10-31: on sequencing the expectation is the pooled level (meth / reads); "median" reads the median of the donors (the earlier rule); "donors" reads sorted-cell Met-A donor by donor (donor_pair) and every column reading on the pooled level
SEQ_COUNTED = False   # 2026-10-31: the counted-reference expectation (expected_H_counted) is off: its synthetic was not met (DEV_METAA_ATLAS_CURVE_01)
WHOLE_SITE_OUT = None   # 2026-10-31: a path; when set, read_whole() writes its per-site table there (run_sample.py --whole-sites)
SITE_OUT = None   # 2026-10-30: a path; when set, read() writes the per-site table of a sequencing reading there (run_sample.py --metaa-sites)
_cache = {}

def _H(b):
    b = np.clip(np.asarray(b, dtype="float64"), 1e-6, 1 - 1e-6); return -(b * np.log2(b) + (1 - b) * np.log2(1 - b))

def _col(stem, cell):
    """One cell's atlas column (best value mu, mu_lo, mu_hi or donor_sd), as a Series over the atlas's sites; NaN where the atlas has none."""
    import pyarrow.parquet as pq
    k = (stem, cell, SEQ_ATLAS)
    if k in _cache: return _cache[k]
    if "ids" not in _cache: _cache["ids"] = pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist()
    if SEQ_ATLAS and (cell in V21_FORCE or (V21_FALLBACK and cell in V21_FOUND and not _in_seq_atlas(cell) and _in_v21(cell))):   # edit 268: v2.1's column in sequencing units
        V21_USED.append(cell) if cell not in V21_USED else None; v = _col_v21(stem, cell)
        _cache[k] = (v * SEQ_TERM["b"]) if stem == "donor_sd" else seq_units(v); return _cache[k]
    if SEQ_ATLAS:   # 2026-10-30 (plan 35.30): a sequenced sample's in-mix readings from the IAM Sequencing Atlas's counted levels, same sites
        s = "donor_sd" if stem == "donor_sd" else "mu"   # the sequencing atlas counts one level per site; mu_lo and mu_hi read it too
        if s == "mu" and SEQ_LEVEL in ("pooled", "donors") and os.path.exists(os.path.join(SEQ_ATLAS, "meth_part1.parquet")):
            # 2026-10-31: the expectation is the pooled level (methylated over all reads of the cell's reference donors). A reference sample's reads are
            # draws of the cell's methylation probability, which the pooled count measures; the median of 1 to 3 donors' levels sits at exactly
            # 0 or 1 where a donor has few reads (86 % of the B cells' unmarked identity sites against 49 % pooled; DEV_METAA_ATLAS_CURVE_01)
            for part in (1, 2, 3):
                pm, pr = (os.path.join(SEQ_ATLAS, f"{t}_part{part}.parquet") for t in ("meth", "reads"))
                if cell in pq.read_schema(pm).names:
                    m = pq.read_table(pm, columns=[cell]).column(0).to_numpy().astype("float64"); n = pq.read_table(pr, columns=[cell]).column(0).to_numpy().astype("float64")
                    v = np.where((n > 0) & (n != NA) & (m != NA), m / np.where(n > 0, n, 1), np.nan)
                    _cache[k] = pd.Series(v, index=_cache["ids"]); return _cache[k]
            _cache[k] = pd.Series(np.nan, index=_cache["ids"]); return _cache[k]
        for part in (1, 2, 3):
            p = os.path.join(SEQ_ATLAS, f"{s}_part{part}.parquet")
            if cell in pq.read_schema(p).names:
                u = pq.read_table(p, columns=[cell]).column(0).to_numpy(); v = u.astype("float64") / 1e4; v[u == NA] = np.nan
                _cache[k] = pd.Series(v, index=_cache["ids"]); return _cache[k]
        _cache[k] = pd.Series(np.nan, index=_cache["ids"]); return _cache[k]   # not a cell of the sequencing atlas: no level, never an array level
    for part in (1, 2, 3):
        p = os.path.join(ATLAS, f"{stem}_part{part}.parquet")
        if cell in pq.read_schema(p).names:
            u = pq.read_table(p, columns=[cell]).column(0).to_numpy(); v = u.astype("float64") / 1e4; v[u == NA] = np.nan
            _cache[k] = pd.Series(v, index=_cache["ids"]); return _cache[k]
    raise KeyError(f"'{cell}' is not a cell of IAM-Atlas v2.1")

def _in_seq_atlas(cell):
    """Edit 268: whether the IAM Sequencing Atlas folder in use holds this cell (its level files at v2.1's sites)."""
    import pyarrow.parquet as pq
    kk = ("in_seq", cell, SEQ_ATLAS)
    if kk not in _cache:
        names = set()
        for t in ("meth", "mu"):
            for part in (1, 2, 3):
                p = os.path.join(SEQ_ATLAS, f"{t}_part{part}.parquet")
                if os.path.exists(p): names |= set(pq.read_schema(p).names)
        _cache[kk] = cell in names
    return _cache[kk]

def _in_v21(cell):
    """Edit 268: whether IAM-Atlas v2.1 holds this cell (megakaryocytes, for one, it does not: no level from either atlas)."""
    import pyarrow.parquet as pq
    kk = ("in_v21", cell)
    if kk not in _cache: _cache[kk] = any(cell in pq.read_schema(os.path.join(ATLAS, f"mu_part{part}.parquet")).names for part in (1, 2, 3))
    return _cache[kk]

def _col_v21(stem, cell):
    """Edit 268: one cell's IAM-Atlas v2.1 column (array scale), whatever atlas is in use."""
    import pyarrow.parquet as pq
    for part in (1, 2, 3):
        p = os.path.join(ATLAS, f"{stem}_part{part}.parquet")
        if cell in pq.read_schema(p).names:
            u = pq.read_table(p, columns=[cell]).column(0).to_numpy(); v = u.astype("float64") / 1e4; v[u == NA] = np.nan
            return pd.Series(v, index=_cache["ids"])
    raise KeyError(f"'{cell}' is in neither atlas")

def width(cell):
    """The person-to-person width at each site: the person-to-person spread and the atlas's own uncertainty, combined."""
    un = (_col("mu_hi", cell) - _col("mu_lo", cell)) / 3.92
    return np.sqrt(_col("donor_sd", cell) ** 2 + un ** 2)

IDENTITY_OF = {"granulocytes": "neutrophils", "cord blood b cells": "naive b cells"}   # edit 287: cord blood B cells are mostly naive (PMC12354479)   # 2026-11-02 (the sequencing atlas's granulocyte column): IAM-Atlas v2.1 has no granulocyte
# column; blood granulocytes are mostly neutrophils, so the column is read at v2.1's neutrophil identity sites (stated, not fitted)

def identity_sites(cell):
    """Met-A's site rule on the atlas (see the module text). Returns the site names, high side then low side. A cell named in IDENTITY_OF is
    read at the sites of the v2.1 cell it names."""
    cell = IDENTITY_OF.get(cell, cell)
    k = ("sites", cell)
    if k in _cache: return _cache[k]
    global SEQ_ATLAS
    _keep, SEQ_ATLAS = SEQ_ATLAS, None   # 2026-10-30: the sites are always chosen on IAM-Atlas v2.1, so Met-A is one instrument with one set of sites
    try: mu, w = _col("mu", cell), width(cell)
    finally: SEQ_ATLAS = _keep
    ok = mu.notna() & w.notna() & (w <= RULE["spread_max"])
    out = []
    for lo, hi in (RULE["high"], RULE["low"]):
        s = w[ok & (mu >= lo) & (mu <= hi)].sort_values(kind="mergesort")
        out += list(s.index[:RULE["per_side"]])
    _cache[k] = out; return out

def specific_sites(cell, others, delta):
    """Identity sites held by this cell and not by the others (development, 2026-10-22, to-do 39.9; written before any comparison): Met-A's site
    rule (healthy width at most spread_max, level in the held windows), and at each kept site the cell's atlas value differs by at least delta
    from every other cell named that has a value there; then the tightest per_side a side, as identity_sites. others: the other cells of the
    sample's panel. With related cells in the panel, few sites survive a large delta; the count is recorded, never padded."""
    k = ("specific", cell, tuple(sorted(others)), float(delta))
    if k in _cache: return _cache[k]
    mu, w = _col("mu", cell), width(cell); ok = mu.notna() & w.notna() & (w <= RULE["spread_max"])
    for o in others:
        mo = _col("mu", o).reindex(mu.index); ok &= mo.isna() | ((mu - mo).abs() >= delta)
    out = []
    for lo, hi in (RULE["high"], RULE["low"]):
        out += list(w[ok & (mu >= lo) & (mu <= hi)].sort_values(kind="mergesort").index[:RULE["per_side"]])
    _cache[k] = out; return out

N_EXACT = 400   # expected_H_counts: above this many reads the k-of-n bias is below 0.2 % of H and H(p) is used (stated)
V21_CONV = "linear"   # edit 269: linear (sequencing_term_v1) | bounded (transfer_bounded_v21.json, F108) | none; development choice for the agreement test
_BOUNDED = None

def _bounded(v):
    """Edit 269: the adopted bounded transfer (monotone piecewise-linear, 42 knots, array level to sequencing level), F108."""
    global _BOUNDED
    if _BOUNDED is None:
        B = json.load(open(os.path.join(HERE, "..", "doors", "data", "DEV_ATLAS_V21_01", "transfer_bounded_v21.json"))); _BOUNDED = (np.asarray(B["knots_x"], float), np.asarray(B["knots_y"], float))
    return np.interp(np.asarray(v, dtype="float64"), *_BOUNDED)

def seq_units(p):
    """2026-10-28 (DEV-METAA-ATLAS-CURVE-01): an atlas level (array scale) in sequencing units, by the conversion the atlas's own build measured
    for the published sequencing atlas (sequencing_term_v1: a + b x level), clipped to 0 to 1. Used for every comparison of a sequencing sample
    against the atlas: its unmarked sites sit near 0.055 on the array scale, where sequencing reads 0."""
    if V21_CONV == "none": return pd.Series(p, dtype="float64") if isinstance(p, pd.Series) else np.asarray(p, dtype="float64")
    if V21_CONV == "bounded":
        if isinstance(p, pd.Series): q = pd.Series(p, dtype="float64"); return pd.Series(np.where(q.notna(), _bounded(q.fillna(0).to_numpy()), np.nan), index=q.index)
        return _bounded(p)
    return (pd.Series(p, dtype="float64") * SEQ_TERM["b"] + SEQ_TERM["a"]).clip(0, 1) if isinstance(p, pd.Series) else np.clip(np.asarray(p, dtype="float64") * SEQ_TERM["b"] + SEQ_TERM["a"], 0, 1)

COPIES = None   # 2026-11-06 (development, run_sample.py --seq-copies): the sample's own copy distribution (stage_seq_copies.copy_distribution);
                # when set, every expectation built on the sample's calls counts them as copies of fewer molecules (GSE186007: linear amplification)

def expected_H_counts(p, n):
    if COPIES is None: return _expected_H_binom(p, n)
    import stage_seq_copies as _SC
    return _SC.expected_H_copies(np.asarray(p, dtype="float64"), np.asarray(n, dtype="int64"), COPIES, _expected_H_binom)

def _expected_H_binom(p, n):
    """The exact expected entropy of a level measured as k of n reads when the true level is p (2026-10-22, to-do 40.3; derived, nothing fitted):
    E[H(k/n)] = sum_k C(n, k) p^k (1 - p)^(n - k) H(k/n), k ~ Binomial(n, p). A level made from few reads is 0 or 1 more often than p, and H(0) =
    H(1) = 0, so the measured disorder of a healthy site at depth n is this, not H(p). p, n: arrays by site. Above N_EXACT reads, H(p)."""
    from scipy.stats import binom
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6); n = np.asarray(n, dtype="int64"); out = np.full(p.shape, np.nan)
    big = n > N_EXACT; out[big] = np.asarray(_H(pd.Series(p[big])), dtype="float64") if big.any() else out[big]
    for m in np.unique(n[(n >= 1) & ~big]):
        i = n == m; k = np.arange(m + 1); hk = np.asarray(_H(pd.Series(k / m)), dtype="float64")
        out[i] = binom.pmf(k[None, :], m, p[i][:, None]) @ hk
    return out

def expected_H_counted(mref, nref, n):
    """2026-10-30 (Met-A site by site; derived, nothing fitted): the expected entropy of a reference sample's level, k of n reads, when the healthy
    level is itself counted, mref methylated of nref reads in the reference. Both are reads of the same healthy level, so given the reference
    counts the sample's k follows the beta-binomial with mref + 1/2 and nref - mref + 1/2 (Jeffreys' half counts, stated, the same as the
    atlas's stored range): E[H(k/n)] = sum_k BetaBinom(k; n, a, b) H(k/n). A reference level of 0 of 200 reads then predicts the disorder a
    reference level that small actually gives, not zero. Above N_EXACT sample reads, N_EXACT is used (the k-of-n bias there is below 0.2 % of H)."""
    from scipy.stats import betabinom
    a = np.asarray(mref, dtype="float64") + 0.5; b = np.asarray(nref, dtype="float64") - np.asarray(mref, dtype="float64") + 0.5
    n = np.minimum(np.asarray(n, dtype="int64"), N_EXACT); out = np.full(a.shape, np.nan)
    for m in np.unique(n[n >= 1]):
        i = n == m; k = np.arange(m + 1); hk = np.asarray(_H(pd.Series(k / m)), dtype="float64")
        out[i] = betabinom.pmf(k[None, :], m, a[i][:, None], b[i][:, None]) @ hk
    return out

def expected_H_donors(Md, Nd, n):
    """2026-10-31 (derived, nothing fitted): the expected entropy of one healthy person's level, k of n reads, from healthy donors' own
    counts (Md, Nd: sites x donors). For a donor with Nd >= n reads, the entropy of n of its reads drawn without replacement (the
    hypergeometric) is an exactly unbiased estimate of E[H(k/n)] at that donor's own level; only donors with at least n reads are used where
    any has them, and otherwise the binomial at each donor's own level m/N (stated: the only part not exact). The expectation is the mean over donors with reads, so differences between
    reference donors enter as they are, not through a pooled level (whose entropy is higher than any one donor's) or a median (which sits at
    0 or 1 where a donor has few reads)."""
    from scipy.stats import hypergeom, binom
    Md = np.asarray(Md, "float64"); Nd = np.asarray(Nd, "float64"); n = np.minimum(np.asarray(n, "int64"), N_EXACT)
    out = np.full(len(n), np.nan); memo = {}
    for i in range(len(n)):
        if n[i] < 1: continue
        k = np.arange(n[i] + 1); hk = None; vals = []
        deep = np.isfinite(Nd[i]) & (Nd[i] >= n[i])   # donors with at least n reads give the exact estimate; the shallower ones only when none do
        for M, N in zip(Md[i][deep] if deep.any() else Md[i], Nd[i][deep] if deep.any() else Nd[i]):
            if not np.isfinite(N) or N < 1: continue
            key = (int(M), int(N), int(n[i]))
            if key not in memo:
                if hk is None: hk = np.asarray(_H(pd.Series(k / n[i])), "float64")
                pk = hypergeom.pmf(k, int(N), int(M), int(n[i])) if N >= n[i] else binom.pmf(k, int(n[i]), M / N)
                memo[key] = float(pk @ hk)
            vals.append(memo[key])
        if vals: out[i] = float(np.mean(vals))
    return out

def donor_pair(k, n, Md, Nd, u_s=0.0, u_d=None):
    """2026-10-31 (derived, nothing fitted; after the donor-by-donor synthetic's run 1): the sample's measured disorder and one healthy
    person's expected disorder at each site, both at a common depth m = the smaller of the sample's reads n and the deepest donor's. The
    sample side: the exact expectation of H when its n reads (k methylated) are thinned to m without replacement (its own H(k/n) when n <= m).
    The healthy side: the mean over donors with at least m reads of the same thinning of each donor's own reads. Both exact. Returns
    (measured, expected); NaN where no donor has a read."""
    from scipy.stats import hypergeom
    k = np.asarray(k, "int64"); n = np.asarray(n, "int64"); Md = np.asarray(Md, "float64"); Nd = np.asarray(Nd, "float64")
    meas = np.full(len(n), np.nan); exp = np.full(len(n), np.nan); memo = {}; hv = {}
    u_d = np.zeros(Md.shape[1]) if u_d is None else np.asarray(u_d, "float64")   # 2026-11-02: each library's floor raised to the common floor
    def thin(K, N, m, u=0.0):
        key = (int(K), int(N), int(m), round(float(u), 9))
        if key not in memo:
            if (m, round(float(u), 9)) not in hv: hv[(m, round(float(u), 9))] = _Hj(m, u)
            j = np.arange(m + 1); memo[key] = float(hypergeom.pmf(j, int(N), int(K), int(m)) @ hv[(m, round(float(u), 9))])
        return memo[key]
    for i in range(len(n)):
        ok = np.isfinite(Nd[i]) & (Nd[i] >= 1)
        if n[i] < 1 or not ok.any(): continue
        m = int(min(n[i], N_EXACT, Nd[i][ok].max())); deep = ok & (Nd[i] >= m)
        meas[i] = thin(k[i], n[i], m, u_s); exp[i] = float(np.mean([thin(M, N, m, u) for M, N, u in zip(Md[i][deep], Nd[i][deep], u_d[deep])]))
    return meas, exp

def read(beta, cell, specimen="isolated", counts=None, seqref=None, half=None):
    """Met-A against the atlas cell (untared). beta: Series probe -> beta from Stage 1. 2026-10-29: with sequencing counts and seqref (the cell's
    rows of the IAM Sequencing Atlas's Met-A reference, stage_seq_atlas.metaa_reference_of), the healthy level at each identity site is the
    sequencing atlas's, counted from sequencing reads (half 'A' or 'B': that sealed donor half only, for a sample of the other half), not the
    array atlas's; the sites are the same."""
    S = identity_sites(cell); rec = dict(stage="M-atlas", reading="Met-A against IAM-Atlas v2.1", cell=cell, specimen=specimen, flag=_flag(),
                                         rule=RULE, n_identity_sites=len(S), A=None)
    if not S: rec["reason"] = f"no site of '{cell}' meets Met-A's site rule in the atlas"; return rec
    use_seq = counts is not None and seqref is not None
    if use_seq:
        col = {"A": "halfA", "B": "halfB"}.get(str(half or "").upper(), "level")
        if col == "level" and SEQ_LEVEL in ("pooled", "donors") and {"meth", "reads"} <= set(seqref.columns):   # 2026-10-31: the pooled level, not the donors' median
            col = "pooled"; seqref = seqref.copy(); seqref["pooled"] = seqref["meth"] / seqref["reads"].where(seqref["reads"] > 0)
        mu = seqref[col].reindex(S).astype("float64")
        rec.update(reading="Met-A against the IAM Sequencing Atlas (sequencing)", reference=f"IAM Sequencing Atlas, {col} at the identity sites (metaa_seq_reference_v1)",
                   flag="read against the IAM Sequencing Atlas; not commissioned by our standards (plan 35.30)")
    else: mu = _col("mu", cell).reindex(S)
    x = beta.reindex(S); ok = x.notna() & mu.notna()
    if ok.sum() < RULE["coverage_min"] * len(S):
        rec["reason"] = f"only {int(ok.sum())} of {len(S)} identity sites measured (at least {RULE['coverage_min']:.0%} needed)"; return rec
    href = float(_H(mu[ok]).mean())
    if counts is not None:   # sequencing: the healthy expectation at each site's own read count (40.3)
        # 2026-10-28 (DEV-METAA-ATLAS-CURVE-01, the shift's cause): the atlas is on the array scale, whose unmarked sites sit near 0.055 where
        # sequencing reads 0; the column is put in sequencing units by the atlas's own measured source term (Loyfer2023), clipped to [0, 1]
        mu = mu.copy()
        if not use_seq: mu[ok] = seq_units(mu[ok])
        _n = pd.Series(counts).reindex(mu[ok].index).fillna(0).astype("int64").to_numpy(); href = float(np.nanmean(expected_H_counts(mu[ok].to_numpy(), _n)))
        if SELFCAL is not None and use_seq:   # 2026-11-10 (development, run_sample.py --seq-self-cal): each library calibrated on its own calls
            _sc = self_calibrated(cell, mu[ok], counts, SELFCAL)
            if _sc.get("q") is not None:
                _sc.pop("p", None); _q = _sc.pop("q"); href = float(np.nanmean(expected_H_counts(_q.to_numpy(), _n))); rec["self_calibration"] = _sc
                rec["expectation"] = "k of n reads at each site's own depth, at the atlas's inner level shifted by this library's own measured end error (self_calibrated)"
            else: rec["self_calibration"] = _sc
        _h = str(half or "").upper()
        if SEQ_COUNTED and use_seq and _h in ("A", "B") and f"n{_h}" in seqref.columns and seqref[f"n{_h}"].reindex(mu[ok].index).notna().all():   # 2026-10-30: the counted reference
            _mr = seqref[f"m{_h}"].reindex(mu[ok].index).to_numpy(); _nr = seqref[f"n{_h}"].reindex(mu[ok].index).to_numpy()
            _e = expected_H_counted(_mr, _nr, _n); href = float(np.nanmean(_e)); rec["expectation_counted"] = True
            rec["expectation"] = ("k of n reads at each site's own depth, the reference level counted from donor half " + _h +
                                  "'s own reads (expected_H_counted: beta-binomial, Jeffreys half counts)")
        rec["expectation"] = ("k of n reads at each site's own depth (expected_H_counts), the IAM Sequencing Atlas's level" if use_seq else
                              "k of n reads at each site's own depth (expected_H_counts), the atlas column in sequencing units (sequencing_term_v1)")
        if use_seq and SEQ_LEVEL == "donors":   # 2026-10-31: the expectation donor by donor (expected_H_donors), the donor half when given
            import stage_seq_atlas as _SQd2
            _dc = _SQd2.metaa_donors_of(cell, half=half)
            if _dc is not None:
                _Md, _Nd = (z.reindex(mu[ok].index).to_numpy() for z in _dc); _k = np.rint(x[ok].to_numpy() * _n).astype("int64")
                _us, _ud = 0.0, None
                if FLOOR_EQUAL and SAMPLE_FLOOR is not None:   # 2026-11-02: the sample and every donor read at the common floor (the highest of them)
                    _fd = _SQd2.floors_of(_dc[0].columns).to_numpy(dtype="float64")
                    if np.isfinite(_fd).all():
                        _F = float(max(SAMPLE_FLOOR, _fd.max())); _us = floor_raise(SAMPLE_FLOOR, _F); _ud = np.array([floor_raise(f, _F) for f in _fd])
                        rec["floor"] = dict(sample=round(float(SAMPLE_FLOOR), 6), donors=[round(float(f), 6) for f in _fd], common=round(_F, 6), raise_sample=round(_us, 6))
                    else: rec["floor"] = dict(status="NOT_APPLIED", reason="a reference donor has no recorded floor")
                _hm, _e = donor_pair(_k, _n, _Md, _Nd, _us, _ud); _g = np.isfinite(_hm) & np.isfinite(_e); href = float(_e[_g].mean()); rec["expectation_counted"] = True
                _hmean = float(_hm[_g].mean())   # the sample's disorder at the same common depth (donor_pair)
                rec["expectation"] = ("donor by donor at a common depth (donor_pair): the sample's reads and each reference donor's thinned without replacement "
                                      f"to the smaller of the two depths, {_Md.shape[1]} donors" + (f" of half {str(half).upper()}" if str(half or '').upper() in ('A', 'B') else ""))
            else: rec["expectation_note"] = "no per-donor counts for this cell: the pooled level"
    A = float((_hmean if "_hmean" in locals() else _H(x[ok]).mean()) / href)
    if SITE_OUT and counts is not None:   # 2026-10-30 (development, run_sample.py --metaa-sites): every identity site's reads, levels and disorder
        _n2 = pd.Series(counts).reindex(mu[ok].index).fillna(0).astype("int64")
        pd.DataFrame(dict(site=mu[ok].index, reads=_n2.to_numpy(), sample_level=x[ok].to_numpy(), reference_level=mu[ok].to_numpy(),
                          H_measured=np.asarray(_hm if "_hm" in locals() else _H(x[ok]), dtype="float64"), H_expected=np.asarray(_e if rec.get("expectation_counted") else expected_H_counts(mu[ok].to_numpy(), _n2.to_numpy()), dtype="float64"))).to_csv(SITE_OUT, index=False)
        rec["sites_table"] = os.path.basename(SITE_OUT)
    if counts is not None:   # 2026-11-02 (B8): the distance to the entropy ceiling, counted the same way as A
        _nc = pd.Series(counts).reindex(mu[ok].index).fillna(0).astype("int64").to_numpy()
        if "_hmean" in locals():
            _hh, _ = donor_pair(np.rint(0.5 * _nc).astype("int64"), _nc, _Md, _Nd, _us, _ud); _As = float(np.nanmean(_hh[_g]) / href)
        else: _As = float(np.nanmean(expected_H_counts(np.full(len(_nc), 0.5), _nc)) / href)
        rec["ceiling"] = ceiling_counted(A, _As, x[ok].to_numpy(), mu[ok].to_numpy())
    xd = (x[ok] + 0.01 * (0.5 - mu[ok]))   # a 1 % loss of the cell's pattern: every identity site moved 1 % of the way to 0.5
    rec.update(A=round(A, 5), n_sites=int(ok.sum()), H_ref_atlas=round(href, 5),
               shift_per_1pct_loss=round(float(_H(xd).mean() / _H(x[ok]).mean() * A - A), 5),
               state="untared: read A_rel against same-run reference samples of the same cell (tare)")
    _hi, _lo = mu[ok] > 0.5, mu[ok] <= 0.5   # 2026-10-28 (DEV-METAA-ATLAS-CURVE-01, the shift's cause): recorded only, never used in A
    rec["levels_at_identity"] = dict(n_methylated=int(_hi.sum()), sample_median_methylated=round(float(x[ok][_hi].median()), 5) if _hi.any() else None,
                                     atlas_median_methylated=round(float(mu[ok][_hi].median()), 5) if _hi.any() else None, n_unmethylated=int(_lo.sum()),
                                     sample_median_unmethylated=round(float(x[ok][_lo].median()), 5) if _lo.any() else None,
                                     atlas_median_unmethylated=round(float(mu[ok][_lo].median()), 5) if _lo.any() else None)
    return rec


SELFCAL_MIX = False   # 2026-11-10 (run_sample.py --seq-self-cal-mix): the fourth form, mix_forward
SELFCAL_ENTROPY = False   # 2026-11-10 (run_sample.py --seq-self-cal-disorder): the disorder the library's end error adds taken out of the observed disorder
SELFCAL_REACH = None   # 2026-11-12 (run_sample.py --seq-self-cal-reach N): the seventh form; N = the unmarked side's reach in calls (the marked side's is 1)
SELFCAL_DATA = False   # 2026-11-10 (run_sample.py --seq-self-cal-data): the measured end error taken out of the library's own calls, not put into the expectation
SELFCAL = None   # 2026-11-10 (run_sample.py --seq-self-cal): dict(end_n=Series, end_m=Series) of the sample's molecule-end calls per probe

def self_calibrated(cell, level, counts, sc, lo=0.2, hi=0.8):
    """2026-11-10 (DEVELOPMENT; sequencing step 1, the Planck route: each detector calibrated on its own data and its measured response
    forward-modeled onto the expectation, nothing cut and nothing borrowed from other samples). Libraries differ at their molecules' ends, each
    in its own way and on its own side (a false T at marked sites, a false C at unmarked ones); biology does not depend on where a CpG sits on a
    molecule, so the difference between a library's end calls and its inner calls at the same cell's identity sites is its chemistry alone.
    The reference level at each identity site is the atlas's inner level (its donors' calls without their own molecule-end calls,
    stage_seq_atlas.metaa_inner_reference); this library's end excess per side is its end calls' opposite rate minus its inner calls' at the
    cell's identity sites held unmarked (level at most lo) and marked (at least hi); each site's expected level is the inner level moved by
    the library's own share of end calls at that site times its excess on that site's side (up for a site below 0.5, down above). Returns q
    (the expected levels) and what was measured. level: the published level at the identity sites read; a site with no inner level keeps
    it (counted). q is None, with the reason, when the inner reference is missing."""
    import stage_seq_atlas as _SQ
    I = _SQ.metaa_inner_of(cell)
    if I is None: return dict(q=None, reason=f"no inner reference for {cell!r}")
    sites = level.index; I = I.reindex(sites); n = pd.Series(counts).reindex(sites).fillna(0).astype("float64")
    ne = pd.Series(sc["end_n"]).reindex(sites).fillna(0).astype("float64"); me = pd.Series(sc["end_m"]).reindex(sites).fillna(0).astype("float64")
    mt = pd.Series(sc["all_m"]).reindex(sites).fillna(0).astype("float64"); ni = n - ne; mi = mt - me
    p = (I.meth_inner / I.reads_inner.where(I.reads_inner > 0)).astype("float64"); no_inner = int(p.isna().sum()); p = p.fillna(level.astype("float64"))
    good = p.notna() & (n > 0) & (ne >= 0) & (ni >= 0)
    out = dict(flag="each library calibrated on its own molecule-end calls (not commissioned)", sites=int(good.sum()), sites_published_level=no_inner)
    for side, sel in (("unmarked", good & (p <= lo)), ("marked", good & (p >= hi))):
        E, Ni = ne[sel].sum(), ni[sel].sum()
        if E <= 0 or Ni <= 0: out[side] = dict(end_calls=int(E), inner_calls=int(Ni), excess=0.0); continue
        oe = (me[sel].sum() if side == "unmarked" else E - me[sel].sum()) / E; oi = (mi[sel].sum() if side == "unmarked" else Ni - mi[sel].sum()) / Ni
        out[side] = dict(end_calls=int(E), inner_calls=int(Ni), end_rate=round(float(oe), 6), inner_rate=round(float(oi), 6), excess=round(float(oe - oi), 6))
    f = (ne / n.where(n > 0)).fillna(0.0); eu, em = out["unmarked"]["excess"], out["marked"]["excess"]
    q = (p + np.where(p <= 0.5, 1.0, -1.0) * f * np.where(p <= 0.5, eu, em)).clip(0.0, 1.0)
    q = q.where(good, p)
    out["end_share_median"] = round(float(f[good].median()), 4); out["q"] = q; out["p"] = p; return out

CURVE_EDGES = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1.0]   # step 3 v7's, stated

def read_on_curve(beta, cell):
    """2026-10-25 (DEVELOPMENT, plan 14.14; author: 'the atlas is our ruler'): Met-A with the atlas as the ruler and each array self-referenced.
    Sites: identity_sites(cell), chosen on the atlas, never on the array read. Ruler: the array's own response curve against the atlas cell's
    best value, measured at every atlas site that is not an identity site and that the array read: sites binned by the atlas level
    (CURVE_EDGES), each bin's mean atlas level and the array's mean reading make one point; straight segments between points, end values
    outside (step 3 version 7's rule, the atlas in place of a donor's molecules). The array's reference mark is the mean, over the identity sites, of the expected entropy of a reading at the curve's value
    with the array's own spread around its curve there (each bin's standard deviation of the readings about the curve; 21-point Gauss-Hermite); A = the array's own mean entropy there over that mark. Binned means only; nothing fitted; no cohort,
    no same-run references. Also returned: the mean of the array above its own curve at the identity sites, the selection check."""
    S = identity_sites(cell); mu = _col("mu", cell); x = beta.astype("float64")
    rec = dict(stage="M-atlas-curve", reading="Met-A with IAM-Atlas v2.1 as the ruler, on the array's own response curve", cell=cell, flag=_flag(),
               rule=dict(sites="identity_sites (atlas)", curve_edges=CURVE_EDGES, curve_sites="atlas sites read by the array, identity sites excluded"), A=None)
    ids = pd.Index(S); off = mu.index[mu.notna()].difference(ids).intersection(x.dropna().index)
    if len(off) < 10000: rec["reason"] = f"only {len(off)} curve sites read"; return rec
    P = pd.DataFrame({"m": mu[off], "a": x[off], "b": pd.cut(mu[off], CURVE_EDGES, include_lowest=True)}).groupby("b", observed=True).mean().sort_values("m")
    # the array's own scatter around its curve, bin by bin (run 3, disclosed: binned entropy, run 2, also averaged over the levels inside a bin)
    _r = x[off] - np.interp(mu[off].to_numpy(), P.m.to_numpy(), P.a.to_numpy())
    P["s"] = _r.groupby(pd.cut(mu[off], CURVE_EDGES, include_lowest=True), observed=True).std().reindex(P.index)
    k = ids.intersection(x.dropna().index).intersection(mu.dropna().index)
    if len(k) < RULE["coverage_min"] * len(S): rec["reason"] = f"only {len(k)} of {len(S)} identity sites read"; return rec
    # the reference mark includes the array's own scatter (synthetic run 1, disclosed: the entropy of the curve's mean reading alone left every
    # array about 0.8 % low, as scatter lowers mean entropy)
    c = np.interp(mu[k].to_numpy(), P.m.to_numpy(), P.a.to_numpy()); sd = np.interp(mu[k].to_numpy(), P.m.to_numpy(), P.s.to_numpy())
    gx, gw = np.polynomial.hermite_e.hermegauss(21); gw = gw / gw.sum()   # expected entropy of a reading at the curve with the array's own spread
    d = float((np.asarray(_H(pd.Series(np.clip(c[:, None] + sd[:, None] * gx[None, :], 1e-6, 1 - 1e-6).ravel()))).reshape(len(c), -1) @ gw).mean()); h = float(_H(x[k]).mean())
    rec.update(A=round(h / d, 5), n_sites=int(len(k)), n_curve_sites=int(len(off)), H_array=round(h, 5), H_mark=round(d, 5),
               above_curve=round(float((x[k].to_numpy() - c).mean()), 5), curve=[[round(float(u), 4), round(float(v), 4)] for u, v in zip(P.m, P.a)],
               state="Normal" if RULE["normal"][0] <= h / d <= RULE["normal"][1] else ("above Normal" if h / d > RULE["normal"][1] else "below Normal"))
    return rec

def tare(A, refs):
    """The same-run tare: A_rel = A / median(refs); spread of the references and the detection limit as conductor_v3.stage_t_tare."""
    r = [float(v) for v in refs if v is not None and np.isfinite(v)]
    out = dict(rule="A_rel = A / median(A of same-run reference samples of the same cell)", n_refs=len(r), flag=_flag())
    if A is None or len(r) < RULE["min_refs"]:
        out.update(A_rel=None, reason=f"{len(r)} same-run reference samples of this cell given; at least {RULE['min_refs']} needed"); return out
    m = float(np.median(r)); a = A / m; sp = float(np.std(np.array(r) / m, ddof=1)) if len(r) > 1 else None
    out.update(A_rel=round(a, 5), reference_median=round(m, 5), reference_spread=round(sp, 5) if sp is not None else None,
               state="Normal" if RULE["normal"][0] <= a <= RULE["normal"][1] else ("above Normal" if a > RULE["normal"][1] else "below Normal"))
    return out

def plant_all(beta, cell, loss=0.01):
    """A CONSTRUCTED loss of the cell's whole pattern, for tests only (2026-10-22): every atlas site the array measured where the cell has a value,
    moved loss of the way to 0.5, x + loss (0.5 - mu). A real loss of hold would reach every held site, not only the identity sites."""
    b = beta.copy(); mu = _col("mu", cell).reindex(b.index); ok = b.notna() & mu.notna()
    b.loc[ok] = (b[ok] + loss * (0.5 - mu[ok])).clip(1e-6, 1 - 1e-6); return b

RUNS, RUN_LEN = 10, 30   # plant_runs: 10 runs of 30 neighboring identity sites (300 of 6,000), the shape of a clustered loss (stated)
def plant_runs(beta, cell, loss=0.05, seed=20261022):
    """A CONSTRUCTED clustered loss, for tests only (2026-10-22, to-do 38.1): RUNS runs of RUN_LEN neighboring identity sites of the cell, in genome
    order (the frozen sky order, chain/Runtime Matrices/Atlas_V21/sky_order_v21.npz), chosen by a seeded draw; each site moved loss of the way to
    0.5, x + loss (0.5 - mu). The loss is concentrated in those runs, as a loss that spreads along the genome would be."""
    import pyarrow.parquet as pq
    Z = np.load(os.path.join(HERE, "Runtime Matrices", "Atlas_V21", "sky_order_v21.npz"))
    if "ids" not in _cache: _cache["ids"] = pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist()
    io = np.array(_cache["ids"], dtype=object)[Z["order"]]; pos = pd.Series(np.arange(len(io)), index=io)
    S = [x for x in identity_sites(cell) if x in pos.index and x in beta.index and pd.notna(beta.get(x))]
    S = sorted(S, key=lambda x: pos[x]); n = len(S) // RUN_LEN; rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(n, size=min(RUNS, n), replace=False)); sites = [x for k in pick for x in S[k * RUN_LEN:(k + 1) * RUN_LEN]]
    b = beta.copy(); mu = _col("mu", cell).reindex(sites); ok = mu.notna()
    b.loc[mu[ok].index] = (b.loc[mu[ok].index] + loss * (0.5 - mu[ok])).clip(1e-6, 1 - 1e-6); return b

def plant(beta, cell, loss=0.01):
    """A CONSTRUCTED loss of the cell's pattern, for tests only (the rule read() predicts its shift by): every identity site of the cell this
    array measured moved loss of the way to 0.5, x + loss (0.5 - mu). Returns a new Series; the input is unchanged."""
    S = identity_sites(cell); b = beta.copy(); x = b.reindex(S); mu = _col("mu", cell).reindex(S); ok = x.notna() & mu.notna()
    b.loc[x[ok].index] = (x[ok] + loss * (0.5 - mu[ok])).clip(1e-6, 1 - 1e-6); return b


READ_COVER_MIN_SEQ = 0.10   # 2026-10-23: on sequencing (read counts given), each cell is read with a tenth of its identity sites measured, flagged (stated)
READ_COVER_MIN = 0.50   # 2026-10-23: each cell is read when at least half its identity sites are measured, flagged below RULE coverage_min (stated)
MIX_COVER = 0.99   # read_in_mix: a site counts when the cells with an atlas value there hold at least this share of the sample (operational, stated)
_ABSENT = {}

def absent_cells(cells):
    """2026-11-09: the cells among these whose column holds no value at any site of the active ruler (for example the provisional megakaryocyte
    column, built on the whole genome, has none at IAM-Atlas v2.1's sites in the IAM Sequencing Atlas's array_sites tables). Cached per ruler."""
    out = []
    for k in cells:
        key = (k, SEQ_ATLAS, SEQ_LEVEL if SEQ_ATLAS else None)
        if key not in _ABSENT:
            try: _ABSENT[key] = not bool(_col("mu", k).notna().any())
            except Exception: _ABSENT[key] = True
        if _ABSENT[key]: out.append(k)
    return out

def _cover_den(F):
    """2026-11-09 (found on the trim reading: every sequenced library with megakaryocytes at 1 % or more lost every site, because that column has
    no value at these sites and MIX_COVER is 0.99): the share the cover is measured against leaves out cells whose column is absent at every site
    (absent_cells); MIX_COVER still applies to gaps inside a column. The expectation is mixed over the cells with a value, as before; the
    readings name the absent cells and their share (absent_from_ruler)."""
    ab = absent_cells(list(F.index)); return max(float(F.sum()) - float(F.reindex(ab).sum()), 1e-12)
NOT_FOUND_SHARE = 0.01   # 2026-10-24: below 1 % of the sample a cell is reported as not found; its Met-A is flagged, not withheld (stated)
COPY_FLOOR = 1.0   # 2026-11-02 (D7, stated): below one copy of a cell per site (its share times the site's reads) a cell's reading is flagged


_INNER_CACHE = {}

SELFCAL_AGREE = False   # 2026-11-11 (run_sample.py --seq-self-cal-agree): the fifth form, rates from agree_rates into mix_forward
_AGREE_CACHE = {}

def agree_rates(cells, counts, sc, lo=0.1, hi=0.9, shares=None):
    """2026-11-11 (DEVELOPMENT; the self-calibration's fifth form, after four synthetics failed most for a minority cell on the marked side).
    The four earlier forms measured the library's end error on sides set by the read cell's own level at its identity sites; at those sites
    the other cells of a mix hold the opposite state, so a minority cell's 'marked' side is mostly unmarked molecules and the measured rate is
    a blend of both errors. The error is the library's chemistry, the same at every CpG, so it is measured where every cell found agrees:
    the atlas sites at which every found cell's IAM-Atlas v2.1 level (in sequencing units) is at most lo, or every one at least hi (chosen on
    the atlas, never on the library, so the choice carries none of the library's noise). On each set the library's end calls and inner calls
    give one equation, end level minus inner level = unmarked (1 - inner level) - marked x inner level; the two sets solve the false-C rate on
    unmarked molecules (unmarked) and the false-T rate on marked ones (marked) exactly. Counts only; nothing fitted. One result per sample."""
    # 2026-11-11 (the canary: a provisional cell's column, missing at most array sites, left no site where every cell had a value): a site
    # qualifies when the cells with an atlas value there hold at least `known` of the sample's DNA (by its shares) and all of them agree
    known = 0.98
    key = (tuple(sorted(cells)), tuple(round(float(shares.get(k) or 0), 4) for k in sorted(cells)) if shares is not None else None)
    if key in _AGREE_CACHE: return _AGREE_CACHE[key]
    ne = pd.Series(sc["end_n"]).astype("float64"); me = pd.Series(sc["end_m"]).reindex(ne.index).fillna(0).astype("float64")
    n = pd.Series(counts).reindex(ne.index).fillna(0).astype("float64"); mt = pd.Series(sc["all_m"]).reindex(ne.index).fillna(0).astype("float64")
    ni, mi = n - ne, mt - me; good = (ne > 0) & (ni > 0)
    cols = []
    for k in cells:
        try: cols.append(seq_units(_col("mu", k).reindex(ne.index)).rename(k))
        except KeyError: cols.append(pd.Series(np.nan, index=ne.index, name=k))
    L = pd.concat(cols, axis=1)
    w = pd.Series({k: float((shares or {}).get(k) or 0) for k in cells}) if shares is not None else pd.Series(1.0, index=cells)
    w = w / w.sum(); has = L.notna(); cover = has.mul(w, axis=1).sum(axis=1)
    low = good & (cover >= known) & (L.where(has, 0.0) <= lo).all(axis=1); high = good & (cover >= known) & (L.where(has, 1.0) >= hi).all(axis=1)
    out = dict(rule=f"sites where the cells with an atlas value hold at least {known} of the sample's DNA and every one of them is at most {lo} or at least {hi}", sites_unmarked=int(low.sum()), sites_marked=int(high.sum()))
    if low.sum() < 100 or high.sum() < 100: out.update(unmarked=None, marked=None, reason="fewer than 100 agreement sites on a side"); _AGREE_CACHE[key] = out; return out
    xeu, xiu = me[low].sum() / ne[low].sum(), mi[low].sum() / ni[low].sum(); xem, xim = me[high].sum() / ne[high].sum(), mi[high].sum() / ni[high].sum()
    a_u, a_m = np.linalg.solve(np.array([[1 - xiu, -xiu], [1 - xim, -xim]]), np.array([xeu - xiu, xem - xim]))
    out.update(unmarked=round(float(a_u), 6), marked=round(float(a_m), 6), end_calls=int(ne[low | high].sum()), inner_calls=int(ni[low | high].sum()))
    _AGREE_CACHE[key] = out; return out

def end_corrected_levels(beta, counts, sc, rates):
    """2026-11-12 (DEVELOPMENT; the self-calibration's eighth form, run_sample.py --seq-end-cal). The seventh form read Met-A past each
    side's molecule-end reach, yet planted end errors still moved the reading, through the Deconvolver, which reads every call; cutting the
    calls before the Deconvolver costs it identity (deconv_trim_identity.csv). A library's end error is a bias, not noise, and a site's level
    is linear in it: with f the share of the site's calls that are molecule-end calls, the observed level is
    m_obs = m (1 - f e_m) + (1 - m) f e_u (e_m the false-T rate on marked molecules, e_u the false-C rate on unmarked ones, both measured by
    agree_rates), so m = (m_obs - f e_u) / (1 - f (e_u + e_m)) exactly in expectation. Every site's level is corrected so, clipped to 0-1.
    Returns the corrected levels (a Series by probe) and what was applied. Counts only; nothing fitted."""
    b = pd.Series(beta, dtype="float64"); n = pd.Series(counts).reindex(b.index).astype("float64")
    ne = pd.Series(sc["end_n"]).reindex(b.index).fillna(0).astype("float64")
    eu, em = rates.get("unmarked"), rates.get("marked")
    if eu is None or em is None: return b, dict(applied=False, reason=rates.get("reason") or "end error rates not measured")
    f = (ne / n).where(n > 0, 0.0).clip(0, 1); den = 1 - f * (eu + em)
    m = ((b - f * eu) / den.where(den > 0.05, np.nan)).clip(0, 1); m = m.where(m.notna(), b)
    return m, dict(applied=True, unmarked=eu, marked=em, end_share_median=round(float(f[n > 0].median()), 4), sites=int(b.notna().sum()),
                   mean_level_change=round(float((m - b).mean()), 6), rule="m = (m_obs - f e_u) / (1 - f (e_u + e_m)) at every site")

SELFCAL_DUMP = None   # 2026-11-12 (run_sample.py --seq-self-cal-dump PREFIX): each read cell's per-site self-calibration inputs written to PREFIX_<cell>.csv.gz
SELFCAL_OWN = False   # 2026-11-12 (run_sample.py --seq-self-cal-own): the sixth form, own_level_added

def own_level_added(sites, counts, sc, e_bin, bins=10):
    """2026-11-12 (DEVELOPMENT; the self-calibration's sixth form, after five forms: the rates were measured exactly at the fifth form's
    agreement sites, yet the reading still moved, and a library's end error differs between site sets). The disorder a library's molecule-end
    error adds is computed at the library's OWN level at each of the read cell's identity sites, not at the atlas's: an error near 0 or 1 adds
    disorder steeply, so the added amount depends on where the site truly sits. (1) The end error itself is measured at these same sites, as the
    difference between the library's end calls and its inner calls, in bins of the mixed atlas inner level (e_bin): biology is the same at a
    molecule's end and its middle, so within a bin the difference is the library's chemistry at exactly these sites and in their actual state mix.
    (2) Each site's own inner level (its inner calls) is the base; the added disorder is the counting expectation with that site's end share of
    calls moved by its bin's difference, minus the expectation without it. Returns the added disorder (mean over sites) and what was measured.
    Counts only; nothing fitted, no constant chosen."""
    ne = pd.Series(sc["end_n"]).reindex(sites).fillna(0).astype("float64").to_numpy(); me = pd.Series(sc["end_m"]).reindex(sites).fillna(0).astype("float64").to_numpy()
    n = pd.Series(counts).reindex(sites).fillna(0).astype("float64").to_numpy(); mt = pd.Series(sc["all_m"]).reindex(sites).fillna(0).astype("float64").to_numpy()
    ni, mi = n - ne, mt - me; w = pd.Series(e_bin).reindex(sites).astype("float64").to_numpy()
    b = np.minimum((np.nan_to_num(w, nan=0.5) * bins).astype(int), bins - 1); d = np.zeros(bins); used = np.zeros(bins, int)
    for j in range(bins):
        s = (b == j) & (ne > 0) & (ni > 0)
        if s.sum() >= 20: d[j] = me[s].sum() / ne[s].sum() - mi[s].sum() / ni[s].sum(); used[j] = int(s.sum())
    xi = np.where(ni > 0, mi / np.maximum(ni, 1), np.nan_to_num(w, nan=0.5)); f = np.where(n > 0, ne / np.maximum(n, 1), 0.0)
    nn = n.astype("int64"); added = float(np.nanmean(expected_H_counts(np.clip(xi + f * d[b], 0, 1), nn)) - np.nanmean(expected_H_counts(np.clip(xi, 0, 1), nn)))
    return added, dict(bins_difference=[round(float(v), 5) for v in d], bins_sites=used.tolist(), end_share_median=round(float(np.median(f)), 4), added_disorder=round(added, 6))

def mix_forward(sites, cells, F, counts, sc, unmarked, marked):
    """2026-11-10 (DEVELOPMENT; the self-calibration's fourth form, after the first three synthetics): the Planck forward model on the whole
    mixed expectation. Every cell found contributes its IAM Sequencing Atlas inner level (its donors without their molecule-end calls; the
    published level where it has none), mixed in this sample's shares as read_in_mix mixes the atlas; the library's own measured end error
    then flips calls in proportion to each state's share at each site, as an end error does: a false T at rate `marked` (its excess at sites
    held marked) on the marked share, a false C at rate `unmarked` on the unmarked share, on this library's share of end calls at that site:
    e = e_in + f (unmarked (1 - e_in) - marked e_in). Returns (e_in, e) at the sites given."""
    import stage_seq_atlas as _SQ
    cols = []
    for k in cells:
        if k not in _INNER_CACHE: _INNER_CACHE[k] = _SQ.metaa_inner_of(k)
        I = _INNER_CACHE[k]; m = _col("mu", k).reindex(sites)
        pk = (I.meth_inner / I.reads_inner.where(I.reads_inner > 0)).reindex(sites) if I is not None else pd.Series(np.nan, index=sites)
        cols.append(pk.astype("float64").where(pk.notna(), m).rename(k))
    P = pd.concat(cols, axis=1); have = P.notna(); Fk = pd.Series({k: float(F[k]) for k in cells})
    e_in = P.fillna(0.0).mul(Fk, axis=1).sum(1) / have.mul(Fk, axis=1).sum(1)
    n = pd.Series(counts).reindex(sites).astype("float64"); f = (pd.Series(sc["end_n"]).reindex(sites).astype("float64") / n.where(n > 0)).fillna(0.0)
    e = (e_in + f * (float(unmarked) * (1.0 - e_in) - float(marked) * e_in)).clip(0.0, 1.0)
    return e_in, e

def reach_read(cells, shares, sites, side_level, x_all, counts, sc, n_unmarked):
    """2026-11-12 (DEVELOPMENT; the seventh self-calibration form, the author's distance-relay zones: each side's fault located along the molecule,
    and the comparison made beyond its reach on both sides). Nothing modeled and nothing corrected: the sample is read on its calls past each
    side's reach (the marked side past its last call, the unmarked side past its last n_unmarked calls; each site's side is the read cell's own
    atlas level, at most 0.5 unmarked), against the IAM Sequencing Atlas's level past the same reach (its donors counted with the same trim:
    metaa_inner_of at the one-call and the n_unmarked-call references), every found cell's level mixed in the sample's shares. The atlas's donors
    carry the same end fault as the samples (DEV-ATLAS-V21-01, nine donors), so both sides of the comparison pass through the same cut.
    Returns (x_in, n_in, e_in) at the sites with calls past the reach, or None with a reason."""
    import stage_seq_atlas as _SQ
    p3 = _SQ.METAA_INNER.replace("_v1.parquet", f"_t{int(n_unmarked)}.parquet")
    if not os.path.exists(p3): return None, f"no atlas inner reference past {int(n_unmarked)} calls ({os.path.basename(p3)})"
    if f"end_n{int(n_unmarked)}" not in sc: return None, f"the sample's end calls at {int(n_unmarked)} calls were not counted"
    unm = (side_level.reindex(sites) <= 0.5).to_numpy()
    n = pd.Series(counts).reindex(sites).fillna(0).astype("float64").to_numpy(); mt = pd.Series(sc["all_m"]).reindex(sites).fillna(0).astype("float64").to_numpy()
    g = lambda k: pd.Series(sc[k]).reindex(sites).fillna(0).astype("float64").to_numpy()
    ne = np.where(unm, g(f"end_n{int(n_unmarked)}"), g("end_n")); me = np.where(unm, g(f"end_m{int(n_unmarked)}"), g("end_m"))
    n_in = n - ne; m_in = mt - me; ok = (n_in > 0) & (m_in >= 0) & (m_in <= n_in)
    cols, have = [], []
    for k in cells:
        I1 = _SQ.metaa_inner_of(k); I3 = _SQ.metaa_inner_of(k, path=p3); m = _col("mu", k).reindex(sites).astype("float64").to_numpy()
        l1 = ((I1.meth_inner / I1.reads_inner.where(I1.reads_inner > 0)).reindex(sites).astype("float64").to_numpy() if I1 is not None else np.full(len(sites), np.nan))
        l3 = ((I3.meth_inner / I3.reads_inner.where(I3.reads_inner > 0)).reindex(sites).astype("float64").to_numpy() if I3 is not None else np.full(len(sites), np.nan))
        lv = np.where(unm, l3, l1); lv = np.where(np.isnan(lv), m, lv); cols.append(lv)
    P = np.column_stack(cols); Fk = np.array([float(shares[k]) for k in cells]); hv = ~np.isnan(P)
    e_in = np.nansum(np.nan_to_num(P) * Fk, axis=1) / np.where(hv @ Fk > 0, hv @ Fk, np.nan)
    ok &= np.isfinite(e_in)
    x_in = pd.Series(np.where(ok, m_in / np.where(n_in > 0, n_in, 1), np.nan), index=sites)
    return (x_in[ok], n_in[ok].astype("int64"), pd.Series(e_in, index=sites)[ok]), None

HELD_MIN = 0.80   # a held identity site: the cell's own atlas level at least this (the held side of identity_side_table)
def derived_held(x, n, mu):
    """Met-A at held identity sites against the level derived from M alone (register S1 = A6; written before any sample is read). x: the library's
    level at the cell's identity sites, n: its read counts there, mu: the cell's own atlas level there. Sites with mu >= HELD_MIN are held; the
    expectation at each is the disorder of 1 - eps0 measured at that site's own read count (expected_H_counts); eps0 is the held error derived
    from M alone, read from derived_line_v1.json (never typed here). Returns A_derived_held = mean H(x) / mean expected H over those sites, the site
    count, and eps0; None where the derived line is absent or fewer than 200 held sites were read."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "IAM_A_SelfRef", "derived_line_v1.json")
    if not os.path.exists(f): return dict(A_derived_held=None, derived_held_note="no derived line in the chain")
    eps0 = float(json.load(open(f, encoding="utf-8"))["eps0"])
    x = np.asarray(x, dtype="float64"); n = np.asarray(n, dtype="int64"); mu = np.asarray(mu, dtype="float64")
    k = np.isfinite(x) & np.isfinite(mu) & (mu >= HELD_MIN) & (n > 0)
    if k.sum() < 200: return dict(A_derived_held=None, derived_held_note=f"only {int(k.sum())} held identity sites read (at least 200 needed)", eps0=eps0)
    he = float(np.nanmean(expected_H_counts(np.full(int(k.sum()), 1.0 - eps0), n[k])))
    hx = float(np.asarray(_H(pd.Series(x[k])), dtype="float64").mean())
    return dict(A_derived_held=round(hx / he, 5), derived_held_sites=int(k.sum()), eps0=eps0,
                derived_held_rule="held identity sites (the cell's atlas level >= 0.80); expectation: the disorder of 1 - eps0 (M alone) at each site's own read count")

LAB = None   # edit 276: {"q_sample", "q_atlas"} when the one button applied the laboratory correction to this sample (F302)

def _lab(e):
    """Edit 276: a healthy expectation from the atlas put on the sample's own conversion (the sample's levels stay uncorrected for entropy
    readings, which have no value below 0): e' = q_s + (e - q_atlas)(1 - q_s)/(1 - q_atlas); unchanged when the correction was not applied."""
    if not LAB: return e
    qs, qr = float(LAB["q_sample"]), float(LAB["q_atlas"])
    return (qs + (e - qr) * (1.0 - qs) / (1.0 - qr)).clip(0.0, 1.0)

def read_in_mix(beta, shares, counts=None, specific=None):
    """Met-A for each cell of a mixed sample (whole blood), against IAM-Atlas v2.1 mixed in this sample's own cell shares (development, written
    2026-10-22; author: read it and flag it until a sealed test passes). shares: {atlas cell: share} from the IAM-Deconvolver (Stage D21).
    For each cell c: its identity sites (identity_sites, Met-A's rule on the atlas); the healthy expectation e = sum_k f_k mu_k at those sites,
    the atlas's best values mixed in this sample's shares; A_c = mean H(beta) / mean H(e) over the sites both measured; and the shift a 1 % loss
    of c's pattern would make at this sample's share of c, beta + f_c x 0.01 x (0.5 - mu_c) (the rule conductor_v3.stage_m_blood uses for
    neutrophils), so a small share shows as a small shift. Untared: the same-run tare against reference samples of the same specimen is the step
    that makes A_c read 1 when healthy. Known from exploration (GRP-014, 2026-10-21): a loss at every one of a cell's sites is partly absorbed
    into the Deconvolver's share of that cell, so A_c reads a loss smaller than planted; the record says so."""
    cells = [c for c, f in shares.items() if f is not None]
    out = dict(stage="M-atlas-mix", reading="Met-A for each cell, against " + ("the IAM Sequencing Atlas" if SEQ_ATLAS else "IAM-Atlas v2.1") + " in this sample's own cell shares", flag=_flag(), cells=[],
               shares_from="IAM-Deconvolver (Stage D21)",
               note="untared; a loss at every site of a cell is partly absorbed into that cell's share (GRP-014), so a loss reads smaller than planted")
    if not cells: out["reason"] = "no cell shares"; return out
    if specific is not None: out.update(sites_rule=f"specific_sites: Met-A's site rule and at least {specific} from every other panel cell (development, 39.9)")
    for c in cells:
        try: S = identity_sites(c) if specific is None else specific_sites(c, [k for k in cells if k != c], specific)
        except KeyError:   # 2026-11-04: a cell outside IAM-Atlas v2.1 (e.g. the provisional megakaryocytes): no identity sites; named, and the other cells read
            out["cells"].append(dict(cell=c, share=round(float(shares[c]), 4), n_identity_sites=0, A=None, reason="not a cell of IAM-Atlas v2.1, where Met-A's identity sites are chosen")); continue
        r = dict(cell=c, share=round(float(shares[c]), 4), n_identity_sites=len(S), A=None)
        if float(shares[c]) < NOT_FOUND_SHARE:   # 2026-10-24: read and flagged, never presented as that cell's reading
            r["not_found_flag"] = (f"the IAM-Deconvolver found {float(shares[c]):.1%} of this cell in the sample, so its identity sites here carry "
                                   "other cells' DNA: this number is not a reading of this cell")
        if len(S) < (1 if specific is None else 200): r["reason"] = f"{len(S)} sites meet the site rule" + ("" if specific is None else f" with {specific} from every other cell (at least 200 needed)"); out["cells"].append(r); continue
        # 2026-10-22: the expectation is mixed over the cells with an atlas value at each site, renormalized, and a site is kept when those cells
        # hold at least MIX_COVER of the shares (on the full 79-cell panel a single small cell without a value had dropped about half the sites)
        MU = pd.concat([_col("mu", k).reindex(S).rename(k) for k in cells], axis=1); F = pd.Series({k: float(shares[k]) for k in cells})
        have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
        e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0)); x = beta.reindex(S); mu = _col("mu", c).reindex(S)
        if counts is not None and not SEQ_ATLAS: e = seq_units(e).where(e.notna())   # 2026-10-28: the mixed expectation in sequencing units on sequencing
        ok = x.notna() & e.notna() & mu.notna() & (cover >= MIX_COVER)
        _rmin = READ_COVER_MIN_SEQ if counts is not None else READ_COVER_MIN
        if ok.sum() < _rmin * len(S):   # 2026-10-23 (author: read and flag): withheld only below half (a tenth on sequencing); above that and below RULE's 90 %, read and flagged
            r["reason"] = f"only {int(ok.sum())} of {len(S)} identity sites measured (at least {_rmin:.0%} needed to read)"; out["cells"].append(r); continue
        if ok.sum() < RULE["coverage_min"] * len(S): r["coverage_flag"] = f"read on {int(ok.sum())} of {len(S)} identity sites ({ok.sum() / len(S):.0%}; below the {RULE['coverage_min']:.0%} of the commissioned rule)"
        he = float(_H(e[ok]).mean()); _xr = None
        if counts is not None:   # sequencing: the expectation at each site's own read count (40.3)
            _n = pd.Series(counts).reindex(e[ok].index).fillna(0).astype("int64").to_numpy(); he = float(np.nanmean(expected_H_spread(e[ok].to_numpy(), _n, _spread(cells, F, e[ok].index).to_numpy()) if SPREAD else expected_H_counts(e[ok].to_numpy(), _n)))   # edit 286
            if SELFCAL is not None:   # 2026-11-10 (development, --seq-self-cal): the found cell's own correction (its atlas column without the atlas's end
                # calls, moved by this library's measured end error) applied to the mixed expectation; exact for a sorted sample, an approximation in a mix
                _sc = self_calibrated(c, mu[ok], counts, SELFCAL)
                if _sc.get("q") is not None:
                    _q = _sc.pop("q"); _p = _sc.pop("p"); _he0 = he
                    e_cal = (e[ok] + (_q - mu[ok])).clip(0.0, 1.0); _he_exp = float(np.nanmean(expected_H_counts(e_cal.to_numpy(), _n)))
                    _sc["A_without"] = round(float(_H(x[ok]).mean() / _he0), 5)   # the same reading against the expectation without the calibration
                    _sc["A_expectation_side"] = round(float(_H(x[ok]).mean() / _he_exp), 5)   # the library's error put into the expectation
                    # 2026-11-10, after the first synthetic (a ratio of disorders moves unequally when the same error is added to a library that departs
                    # from 1 and to its expectation): each site's calls moved back by the library's own end share times its measured excess on that
                    # site's side, read against the atlas's inner level (no end calls on either side)
                    _x_dat = (x[ok] - (_q - _p)).clip(1e-6, 1 - 1e-6); _e_in = (e[ok] + (_p - mu[ok])).clip(0.0, 1.0)
                    _he_dat = float(np.nanmean(expected_H_counts(_e_in.to_numpy(), _n))); _sc["A_data_side"] = round(float(_H(_x_dat).mean() / _he_dat), 5)
                    # 2026-11-10, after the second synthetic (a level shift cannot undo an error that flips whole reads at a few sites): the
                    # disorder the library's end error adds, in expectation under counting (expectation with it minus without it), taken out of
                    # the observed disorder; the rest read against the atlas's inner level
                    _A_ent = float((_H(x[ok]).mean() - (_he_exp - _he_dat)) / _he_dat); _sc["A_disorder_side"] = round(_A_ent, 5)
                    # 2026-11-10 (fourth form): every found cell's inner level mixed in the sample's shares, the library's end error flipping calls in
                    # proportion to each state's share at each site (mix_forward)
                    _e4in, _e4 = mix_forward(e[ok].index, cells, shares, counts, SELFCAL, (_sc.get("unmarked") or {}).get("excess", 0.0), (_sc.get("marked") or {}).get("excess", 0.0))
                    _ok4 = _e4.notna().to_numpy()
                    _he4 = float(np.nanmean(expected_H_counts(_e4.fillna(e[ok]).to_numpy(), _n))); _sc["A_mix_forward"] = round(float(_H(x[ok]).mean() / _he4), 5)
                    _sc["mix_forward_sites"] = int(_ok4.sum())
                    # 2026-11-11 (fifth form): the same mixed forward model with the library's two rates measured where every found cell agrees
                    _ar = agree_rates(cells, counts, SELFCAL, shares=shares); _sc["agree_rates"] = _ar
                    if SELFCAL_REACH:   # 2026-11-12 (seventh form): both sides read past each side's reach, nothing corrected
                        _rr, _why = reach_read(cells, shares, e[ok].index, mu[ok], x[ok], counts, SELFCAL, SELFCAL_REACH)
                        if _rr is None: _sc["A_reach"] = None; _sc["reach_reason"] = _why
                        else:
                            _xi, _ni, _ei = _rr; _he7 = float(np.nanmean(expected_H_counts(_ei.to_numpy(), _ni)))
                            _sc["A_reach"] = round(float(_H(_xi.clip(1e-6, 1 - 1e-6)).mean() / _he7), 5); _sc["reach"] = dict(marked=1, unmarked=int(SELFCAL_REACH), sites=int(len(_xi)))
                    if _ar.get("marked") is not None:
                        _e5in, _e5 = mix_forward(e[ok].index, cells, shares, counts, SELFCAL, _ar["unmarked"], _ar["marked"])
                        _he5 = float(np.nanmean(expected_H_counts(_e5.fillna(e[ok]).to_numpy(), _n))); _sc["A_agree"] = round(float(_H(x[ok]).mean() / _he5), 5)
                    # 2026-11-12 (sixth form): the disorder the library's end error adds, computed at the library's own level at each site, with the end
                    # error measured at these sites in bins of the mixed atlas inner level; the rest read against the atlas's inner level mixed (_e4in)
                    _he6 = float(np.nanmean(expected_H_counts(_e4in.fillna(e[ok]).to_numpy(), _n)))
                    _ad6, _m6 = own_level_added(e[ok].index, counts, SELFCAL, _e4in.fillna(e[ok])); _sc["own_level"] = _m6
                    _sc["A_own_level"] = round(float((_H(x[ok]).mean() - _ad6) / _he6), 5)
                    if SELFCAL_DUMP:   # 2026-11-12 (DEVELOPMENT, run_sample.py --seq-self-cal-dump): every site's inputs to the self-calibration, for diagnosis
                        _ix = e[ok].index; _sv = lambda k: pd.Series(SELFCAL[k]).reindex(_ix).fillna(0).astype("int64")
                        pd.DataFrame(dict(reads=pd.Series(counts).reindex(_ix).fillna(0).astype("int64"), end_reads=_sv("end_n"), end_marked=_sv("end_m"),
                                          all_marked=_sv("all_m"), level=x[ok], atlas_inner_mixed=_e4in.reindex(_ix), atlas_published_mixed=e[ok],
                                          share=float(shares[c]))).to_csv(f"{SELFCAL_DUMP}_{c.replace(' ', '_')}.csv.gz")
                    if SELFCAL_OWN: he = _he6; _xr = None; _sc["applied"] = "the disorder the library's end error adds, at the library's own level at each site, end error measured at these sites by mixed atlas level, taken out; against the atlas's inner level mixed in this sample's shares (own_level_added)"
                    elif SELFCAL_AGREE and _sc.get("A_agree") is not None: he = _he5; _xr = None; _sc["applied"] = "every found cell's inner level mixed in this sample's shares, the library's two end-error rates measured where every found cell agrees (agree_rates, mix_forward)"
                    elif SELFCAL_MIX: he = _he4; _xr = None; _sc["applied"] = "every found cell's inner level mixed in this sample's shares, the library's measured end error flipping calls in proportion to each state's share (mix_forward)"
                    elif SELFCAL_ENTROPY: he = _he_dat; _xr = None; _sc["applied"] = "the disorder the library's measured end error adds, in expectation under counting, taken out of the observed disorder; against the atlas's inner level"
                    elif SELFCAL_DATA: he = _he_dat; _xr = _x_dat; _sc["applied"] = "taken out of this library's own calls, against the atlas's inner level mixed in this sample's shares"
                    else: he = _he_exp; _sc["applied"] = "to the mixed expectation at this cell's identity sites (exact when the sample is nearly all this cell)"
                r["self_calibration"] = {k: v for k, v in _sc.items() if k not in ("q", "p")}
        A = float(_H(_xr if _xr is not None else x[ok]).mean() / he)
        if SELFCAL_ENTROPY and not SELFCAL_MIX and (r.get("self_calibration") or {}).get("A_disorder_side") is not None: A = float(r["self_calibration"]["A_disorder_side"])
        if SELFCAL_OWN and (r.get("self_calibration") or {}).get("A_own_level") is not None: A = float(r["self_calibration"]["A_own_level"])
        if SELFCAL_REACH and (r.get("self_calibration") or {}).get("A_reach") is not None: A = float(r["self_calibration"]["A_reach"])   # 2026-11-12: the seventh form
        xd = (x[ok] + float(shares[c]) * 0.01 * (0.5 - mu[ok])).clip(1e-6, 1 - 1e-6)
        _hx = np.asarray(_H(x[ok]), dtype="float64"); _he = np.asarray(_H(e[ok]), dtype="float64")
        r["se_over_sites"] = round(float(np.sqrt(((_hx - A * _he) ** 2).sum()) / _he.sum()), 6)   # 2026-10-22: for the all-site comparison
        r.update(A=round(A, 5), n_sites=int(ok.sum()), H_expectation=round(he, 5), expectation_rule=f"mixed over the cells with an atlas value; site kept at >= {MIX_COVER:.0%} of the shares",
                 shift_per_1pct_loss=round(float(_H(xd).mean() / he - A), 5), state="untared")
        if counts is None: r["ceiling"] = {k: v for k, v in ceiling_reading(x[ok].to_numpy(), e[ok].to_numpy()).items() if k != "A"}   # 2026-10-23
        else: r["ceiling"] = ceiling_counted(A, float(np.nanmean(expected_H_counts(np.full(len(_n), 0.5), _n)) / he), x[ok].to_numpy(), e[ok].to_numpy())   # 2026-11-02 (B8)
        if counts is not None:   # derived held-site reading beside A (register S1 = A6)
            try: r.update(derived_held(x[ok].to_numpy(), _n, mu[ok].to_numpy()))
            except Exception as _e: r["derived_held_note"] = f"{type(_e).__name__}: {str(_e)[:120]}"
        if counts is not None:   # 2026-11-02 (sequencing atlas checklist D7, the cell-count floor): copies of this cell behind the reading
            _cp = float(shares[c]) * float(np.median(_n)); r["copies_per_site"] = round(_cp, 3); r["copies_behind_reading"] = round(float(shares[c]) * float(_n.sum()), 1)
            if _cp < COPY_FLOOR: r["below_cell_count_floor"] = (f"about {_cp:.2f} copies of this cell per site (its share {float(shares[c]):.3f} of {float(np.median(_n)):g} "
                                                               f"reads): fewer than {COPY_FLOOR:g}, so most sites carry none of this cell's DNA")
        if COUNTED_MIX and counts is not None and SEQ_ATLAS and r.get("A") is not None:   # 2026-11-20 (edit 226): this cell's identity sites at a common depth
            _c = counted_mix(x[ok], counts, {kk: float(shares[kk]) for kk in cells}); r["counted"] = _c
            if _c.get("A") is not None: r["A_plugin"] = r["A"]; r["A"] = _c["A"]
        out["cells"].append(r)
    return out


def departure_in_mix(beta, shares, cell):
    """The per-site departure behind Met-A for one cell of a mixed sample (development, 2026-10-22, for the globe's layer for each cell): at the
    cell's identity sites, H(beta) - H(e), e the atlas mixed in this sample's shares by read_in_mix's rule (MIX_COVER). A pd.Series by site id,
    or None when the cell has no identity sites. Positive: more disorder than this mix of reference cells holds there."""
    try: S = identity_sites(cell)
    except KeyError: return None   # 2026-11-04: a cell outside IAM-Atlas v2.1 has no identity sites
    if not S: return None
    cells = [c for c, f in shares.items() if f is not None]
    MU = pd.concat([_col("mu", k).reindex(S).rename(k) for k in cells], axis=1); F = pd.Series({k: float(shares[k]) for k in cells})
    have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
    e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0)); x = beta.reindex(S)
    ok = x.notna() & e.notna() & (cover >= MIX_COVER)
    return pd.Series(np.asarray(_H(x[ok]), dtype="float64") - np.asarray(_H(e[ok]), dtype="float64"), index=x[ok].index)   # site ids kept


def read_in_mix_allsites(beta, shares):
    """Met-A for each cell over EVERY IAM-Atlas v2.1 site (development, written 2026-10-22 before any comparison is run; author: "Met-A should be
    able to read 800K sites so long as they correspond to the cells in the atlas"). For cell c, each site s counts by how much a loss of c's
    pattern would move it, the chain's own shift rule (conductor_v3.stage_m_blood): w_s = f_c x |0.5 - mu_c,s|. Nothing is chosen or fitted:
    a site c does not hold firmly, or where c is a small share, counts for little by itself. A_c = sum w H(beta) / sum w H(e), e the atlas mixed
    in the sample's own shares (read_in_mix's rule, MIX_COVER); also the shift a 1 % loss of c would make, and the reading's own standard error
    over sites (weighted, from the per-site ratios), so the two versions can be compared by how far a planted loss moves each in its own error."""
    cells = [c for c, f in shares.items() if f is not None]
    out = dict(stage="M-atlas-mix-allsites", reading="Met-A for each cell over every atlas site, each site weighted by the shift a loss of that cell would make",
               flag=_flag(), cells=[], weight_rule="w = share x |0.5 - mu| (conductor_v3.stage_m_blood's shift)")
    if not cells: out["reason"] = "no cell shares"; return out
    x = pd.Series(beta, dtype="float64"); idx = x.dropna().index
    MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); F = pd.Series({k: float(shares[k]) for k in cells})
    have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
    e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0))
    ok = e.notna() & (cover >= MIX_COVER); xs, es = x.reindex(idx)[ok], e[ok]
    Hx = np.asarray(_H(xs), dtype="float64"); He = np.asarray(_H(es), dtype="float64")
    for c in cells:
        mu = MU[c][ok]; m = mu.notna().to_numpy(); f = float(shares[c]); w = f * np.abs(0.5 - mu.to_numpy()[m]); hx, he = Hx[m], He[m]
        r = dict(cell=c, share=round(f, 4), n_sites=int(m.sum()), A=None)
        if m.sum() < 1000 or w.sum() <= 0: r["reason"] = f"only {int(m.sum())} sites with a value"; out["cells"].append(r); continue
        A = float((w * hx).sum() / (w * he).sum())
        xd = np.clip(xs.to_numpy()[m] + f * 0.01 * (0.5 - mu.to_numpy()[m]), 1e-6, 1 - 1e-6)
        sh = float((w * np.asarray(_H(pd.Series(xd)), dtype="float64")).sum() / (w * he).sum() - A)
        # standard error over sites: the weighted sum's linearized error, from each site's departure from the reading
        dv = hx - A * he; se = float(np.sqrt((w ** 2 * dv ** 2).sum()) / (w * he).sum())
        neff = float(w.sum() ** 2 / (w ** 2).sum())
        r.update(A=round(A, 5), shift_per_1pct_loss=round(sh, 5), se_over_sites=round(se, 6), effective_sites=int(neff), state="untared")
        out["cells"].append(r)
    return out


CS_BLOCK = 10   # the commissioned C-Score's block: 10 neighboring sites (conductor_v3, clustering_block)
CS_FLAG_SHARE = 0.01   # every cell found is scored; below 1 % of the sample its C is flagged, because its departure map is then mostly the other cells' (stated, not derived)

def _clustering(z, w=CS_BLOCK):
    """The commissioned C-Score's statistic (conductor_v3._clustering), unchanged: the departures in genome order, the variance of the means of
    blocks of w neighboring sites (x sqrt(w)) over the variance of the sites. Departures independent from site to site give 1; departures that run
    along the genome give more. It does not depend on the size of the departures, only on how they are laid out."""
    o = np.asarray(z, dtype="float64"); o = o[np.isfinite(o)]; nb = len(o) // w
    if nb < 10 or float(np.var(o)) == 0.0: return None
    b = o[:nb * w].reshape(nb, w).mean(1) * np.sqrt(w); return float(np.var(b) / np.var(o))

def _genome_order(ids):
    """Site ids sorted in genome order: the order of IAM-Atlas v2.1's sites.parquet, the order plant_runs and the globe use."""
    import pyarrow.parquet as pq
    if "ids" not in _cache: _cache["ids"] = pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist()
    if "pos" not in _cache: _cache["pos"] = pd.Series(np.arange(len(_cache["ids"])), index=_cache["ids"])
    p = _cache["pos"].reindex(pd.Index(ids)); k = p.notna().to_numpy(); return list(pd.Index(ids)[k][np.argsort(p.to_numpy()[k])])

def cscore_in_mix(beta, shares, deps=None):
    """The C-Score for each cell found in a mixed sample, and for the whole genome (development, written 2026-10-23 before it runs; plan 41.2,
    41.3; author: 'I wish we had the C-Scores wired in ... they could potentially shine here'). For each cell c with a share of at least
    any share the IAM-Deconvolver found (the instrument says what is there; below CS_FLAG_SHARE the C is flagged, not withheld): its departure map at its identity sites (departure_in_mix: H(beta) - H(e), e the atlas mixed in this sample's own shares, the map
    the globe's layer for c draws), in genome order, read by the commissioned C-Score's statistic (_clustering, blocks of 10). Whole genome: the
    same at every atlas site the sample measured, e mixed by read_in_mix's rule. Untared: the commissioned C-Score reads after a same-run tare
    against healthy samples; here healthy samples of the same series are the comparison until a tare for these readings is built."""
    cells = [c for c, f in shares.items() if f is not None]
    out = dict(stage="C-atlas-mix", reading="C-Score for each cell and for the whole genome, against IAM-Atlas v2.1 in this sample's own shares",
               flag=_flag(), block_sites=CS_BLOCK, flag_share=CS_FLAG_SHARE, cells=[], note="untared; reference samples of the same series are the comparison")
    if not cells: out["reason"] = "no cell shares"; return out
    for c in cells:
        f = float(shares[c]); r = dict(cell=c, share=round(f, 4), C=None)
        if f <= 0: continue   # a cell the Deconvolver did not find
        if f < CS_FLAG_SHARE: r["share_flag"] = f"share below {CS_FLAG_SHARE}: the departure map at its sites is mostly the other cells'"
        d = (deps or {}).get(c)
        if d is None: d = departure_in_mix(beta, shares, c)
        d = None if d is None else pd.Series(d, dtype="float64").dropna()
        if d is None or len(d) < 10 * CS_BLOCK: r["reason"] = "too few identity sites with a departure"; out["cells"].append(r); continue
        C = _clustering(d.reindex(_genome_order(d.index)).to_numpy()); r.update(C=None if C is None else round(C, 4), n_sites=int(len(d))); out["cells"].append(r)
    x = pd.Series(beta, dtype="float64").dropna(); idx = x.index
    MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); F = pd.Series({k: float(shares[k]) for k in cells})
    have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
    e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0)); ok = e.notna() & (cover >= MIX_COVER)
    dw = pd.Series(np.asarray(_H(x[ok]), dtype="float64") - np.asarray(_H(e[ok]), dtype="float64"), index=x[ok].index)
    C = _clustering(dw.reindex(_genome_order(dw.index)).to_numpy()) if len(dw) >= 10 * CS_BLOCK else None
    out["whole_genome"] = dict(C=None if C is None else round(C, 4), n_sites=int(len(dw)))
    if C is not None:   # 2026-10-25 (DEV-CSCORE-LIMIT-01, development): the map's correlation between neighboring sites, lags 1-9, in genome order
        z = dw.reindex(_genome_order(dw.index)).to_numpy(); z = z - z.mean()
        out["whole_genome"]["neighbor_corr"] = [round(float(np.corrcoef(z[:-k], z[k:])[0, 1]), 4) for k in range(1, CS_BLOCK)]
    return out


def cscore_whole_departures(beta, shares):
    """2026-11-19 (edit 177): the whole-genome departure map behind cscore_in_mix's whole_genome C, in genome order, for the sky plate
    on sequencing (the same lines as cscore_in_mix; the smoke test checks _clustering of this map equals that C). None if too few sites."""
    cells = [c for c, f in shares.items() if f is not None]
    if not cells: return None
    x = pd.Series(beta, dtype="float64").dropna(); idx = x.index
    MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); F = pd.Series({k: float(shares[k]) for k in cells})
    have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
    e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0)); ok = e.notna() & (cover >= MIX_COVER)
    dw = pd.Series(np.asarray(_H(x[ok]), dtype="float64") - np.asarray(_H(e[ok]), dtype="float64"), index=x[ok].index)
    return dw.reindex(_genome_order(dw.index)) if len(dw) >= 10 * CS_BLOCK else None



# ---- cancer's own territories (2026-10-23; DEVELOPMENT, plan 48; author: 'we know what is missing and we can find it') ---------------------
# Met-A's identity sites are by rule at healthy 0.05-0.25 or 0.75-0.95 in the cell, so neither place early cancer acts is read by it. Two fixed
# rules on IAM-Atlas v2.1, over the sites measured in all 79 cell types; nothing is chosen by hand and nothing is fitted:
TERR_RULES = dict(islands="unmarked in every cell type: the highest of the 79 values below 0.2 (where Polycomb-island gains fall)",
                  domains="marked in most and loosely held in some: mean of the 79 at least 0.75, none below 0.2, at least one between 0.2 and 0.7")

def territory_sets():
    """The two site sets, computed from the atlas column by column (memory near one column at a time) and cached."""
    if "terr" in _cache: return _cache["terr"]
    import pyarrow.parquet as pq
    ids = None; S = MX = MN = C = MID = None
    for part in (1, 2, 3):
        t = pq.read_table(os.path.join(ATLAS, f"mu_part{part}.parquet"))
        for c in t.column_names:
            u = t.column(c).to_numpy(); ok = u != NA; x = u / 1e4
            if S is None:
                n = len(u); S = np.zeros(n); MX = np.full(n, -1.0); MN = np.full(n, 2.0); C = np.zeros(n, int); MID = np.zeros(n, int)
            S += np.where(ok, x, 0.0); C += ok; MX = np.where(ok, np.maximum(MX, x), MX); MN = np.where(ok, np.minimum(MN, x), MN); MID += ok & (x >= 0.2) & (x < 0.7)
        del t
        if ids is None: ids = pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist()
    full = C == C.max(); mu = S / np.maximum(C, 1); ids = np.asarray(ids, dtype=object)
    out = dict(islands=list(ids[full & (MX < 0.2)]), domains=list(ids[full & (mu >= 0.75) & (MN >= 0.2) & (MID >= 1)]))
    _cache["terr"] = out; return out

def ceiling_reading(xs, es, w=None):
    """Distance to the entropy ceiling (development, 2026-10-23; author: 'adding this so we can start collecting data'; CANON/foundation.json
    entry entropy_ceiling; DEV-CEILING-AUDIT-01). Derived, nothing fitted. A site's entropy peaks at 1 bit at beta = 0.5, so a reading of the
    form A = sum w H(beta) / sum w H(e) can rise no higher than its saturation A_sat = sum w / sum w H(e) (every site at 1 bit). Reported:
    A_sat; distance_to_ceiling = (A_sat - A) / (A_sat - 1), 1 at the healthy expectation and 0 at the ceiling; headroom_used = 1 - that;
    turnover_share, the weighted share of sites whose level has crossed 0.5 to the far side of their healthy state (past it the reading falls
    as loss continues, which the derivation says should not be reached); and the earlier diagnostic, the mean beta of the sites the expectation
    holds methylated and whether it has crossed one half."""
    x = np.asarray(xs, dtype="float64"); e = np.asarray(es, dtype="float64"); ok = np.isfinite(x) & np.isfinite(e)
    x, e = x[ok], e[ok]; w = np.ones(len(x)) if w is None else np.asarray(w, dtype="float64")[ok]
    if len(x) < 100: return {"reason": f"only {len(x)} sites"}
    he = np.asarray(_H(pd.Series(e)), dtype="float64"); hx = np.asarray(_H(pd.Series(x)), dtype="float64")
    den = float((w * he).sum())
    if den <= 0: return {"reason": "no reference entropy at these sites"}
    A = float((w * hx).sum()) / den; As = float(w.sum()) / den
    crossed = ((e > 0.5) & (x < 0.5)) | ((e < 0.5) & (x > 0.5)); hi = e > 0.5
    m = float(x[hi].mean()) if hi.any() else None
    return dict(A=round(A, 5), A_sat=round(As, 4), distance_to_ceiling=round((As - A) / (As - 1), 5) if As > 1 else None,
                headroom_used=round(1 - (As - A) / (As - 1), 5) if As > 1 else None,
                turnover_share=round(float((w * crossed).sum() / w.sum()), 5), methylated_sites_mean_beta=None if m is None else round(m, 4),
                past_entropy_ceiling=None if m is None else bool(m < 0.5), rule="(A_sat - A) / (A_sat - 1); A_sat = sum w / sum w H(e)")

def ceiling_counted(A, A_sat, x, e):
    """2026-11-02 (sequencing atlas checklist B8, development): the distance to the entropy ceiling on sequencing, where the reading is counted.
    A_sat is the reading the sample would give if every site's true level were one half, read at the sample's own reads by the same
    expectation as A (derived, nothing fitted); the rest as ceiling_reading: distance (A_sat - A) / (A_sat - 1), 1 at the healthy expectation
    and 0 at the ceiling; headroom used; the share of sites whose level has crossed one half from its healthy side."""
    x = np.asarray(x, dtype="float64"); e = np.asarray(e, dtype="float64"); ok = np.isfinite(x) & np.isfinite(e); x, e = x[ok], e[ok]
    if A is None or A_sat is None or not np.isfinite(A_sat) or len(x) < 100: return {"reason": "no counted ceiling"}
    crossed = ((e > 0.5) & (x < 0.5)) | ((e < 0.5) & (x > 0.5)); hi = e > 0.5; m = float(x[hi].mean()) if hi.any() else None
    return dict(A_sat=round(float(A_sat), 4), distance_to_ceiling=round((A_sat - A) / (A_sat - 1), 5) if A_sat > 1 else None,
                headroom_used=round(1 - (A_sat - A) / (A_sat - 1), 5) if A_sat > 1 else None, turnover_share=round(float(crossed.mean()), 5),
                methylated_sites_mean_beta=None if m is None else round(m, 4), past_entropy_ceiling=None if m is None else bool(m < 0.5),
                rule="(A_sat - A) / (A_sat - 1); A_sat: every site at one half, read at the sample's own reads by the reading's own expectation (counted)")

def territory_reading(beta, shares, counts=None):
    """The sample's disorder at each territory against IAM-Atlas v2.1 mixed in its own shares (read_in_mix's mix rule): A = mean H(beta) over
    mean H(e); also the mean level change (beta - e: positive a gain, negative a loss), the reading's standard error over sites, and how much of
    the set this array measures. Development, flagged; healthy is read first and its spread sets any line, not this function."""
    x = pd.Series(beta, dtype="float64"); cells = [c for c, f in shares.items() if f]; F = pd.Series({k: float(shares[k]) for k in cells})
    out = dict(stage="M-territories", reading="disorder at cancer's own territories, against the atlas in this sample's mix", flag=_flag(), rules=TERR_RULES, sets={})
    if not cells: out["reason"] = "no cell shares"; return out
    for name, S in territory_sets().items():
        idx = pd.Index(S).intersection(x.dropna().index)
        MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); have = MU.notna()
        cover = have.mul(F, axis=1).sum(1) / _cover_den(F); e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0))
        if counts is not None and not SEQ_ATLAS: e = seq_units(e).where(e.notna())   # 2026-10-28: the expectation in sequencing units on sequencing
        ok = e.notna() & (cover >= MIX_COVER); xs, es = x.reindex(idx)[ok], e[ok]; r = dict(set_size=len(S), measured=int(ok.sum()), A=None)
        if ok.sum() < 500: r["reason"] = f"only {int(ok.sum())} of {len(S)} sites measured"; out["sets"][name] = r; continue
        hx = np.asarray(_H(xs), dtype="float64"); he = _he(es, counts, _spread(cells, F, es.index) if (SPREAD and counts is not None) else None); A = float(hx.mean() / he.mean())   # edit 286
        if TERR_SITE_OUT:   # 2026-11-01 (development, run_sample.py --terr-sites): each territory site's reads, levels and disorder, and the main cell's level
            _n3 = pd.Series(counts).reindex(es.index).fillna(0).astype("int64").to_numpy() if counts is not None else np.zeros(len(es), "int64")
            _T = pd.DataFrame(dict(site=es.index, reads=_n3, sample_level=xs.to_numpy(), expected_level=es.to_numpy(), H_measured=hx, H_expected=he))
            _T["own_cell_level"] = MU[F.idxmax()].reindex(es.index).to_numpy(); _tp = TERR_SITE_OUT.replace(".csv.gz", f"_{name}.csv.gz")
            _T.to_csv(_tp, index=False, compression="gzip"); r["sites_table"] = os.path.basename(_tp)
        r["ceiling"] = ceiling_reading(xs.to_numpy(), es.to_numpy()) if counts is None else \
            ceiling_counted(A, float(np.mean(_he(pd.Series(0.5, index=es.index), counts)) / he.mean()), xs.to_numpy(), es.to_numpy())   # 2026-11-02 (B8): counted on sequencing
        se = float(np.std(hx - A * he, ddof=1) / np.sqrt(len(hx)) / he.mean()); d = (xs - es).to_numpy()
        r.update(A=round(A, 5), se_over_sites=round(se, 6), level_change=round(float(d.mean()), 5), level_change_se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 6),
                 coverage=round(ok.sum() / len(S), 4), state="untared")
        if name == "islands" and TERR_COUNTED and counts is not None and SEQ_ATLAS:   # 2026-11-01 (development): the expectation from the reference's own reads
            c_ = islands_counted(xs, counts, {kk: float(F[kk]) for kk in cells})
            r["counted"] = c_
            if c_.get("A") is not None:
                r["A_plugin"] = r["A"]; r["A"] = c_["A"]; r["ceiling"] = ceiling_counted(c_["A"], c_.get("A_sat"), xs.to_numpy(), es.to_numpy())   # 2026-11-02 (B8)
        elif COUNTED_MIX and counts is not None and SEQ_ATLAS:   # 2026-11-20 (edit 226): the domains (and the islands, when not read by islands_counted) at a common depth
            _c = counted_mix(xs, counts, {kk: float(F[kk]) for kk in cells}); r["counted"] = _c
            if _c.get("A") is not None: r["A_plugin"] = r["A"]; r["A"] = _c["A"]
        out["sets"][name] = r
    return out

def plant_territory(beta, name, frac, size, seed=20261023):
    """TESTS ONLY: a constructed change at one territory: at a seeded fraction frac of its measured sites, islands gain (beta + size(1 - beta))
    and domains lose (beta (1 - size)). Returns the planted values and how many sites moved."""
    b = pd.Series(beta, dtype="float64").copy(); S = pd.Index(territory_sets()[name]).intersection(b.dropna().index)
    pick = np.random.default_rng(seed).random(len(S)) < frac; s = S[pick]
    b.loc[s] = (b.loc[s] + size * (1 - b.loc[s])) if name == "islands" else (b.loc[s] * (1 - size))
    return b, int(pick.sum())



SPREAD = False   # edit 286 (development, run_sample.py's spread option): sequencing expectations beta-binomial with the atlas's donor spread

def expected_H_spread(p, n, v):
    """Edit 286 (development; F319): the expected disorder H(k/n) at each site when the sample's level is drawn around the reference level p with
    variance v (the atlas's person-to-person spread in the sample's shares) and then read as k of n reads: k ~ BetaBinomial(n, a, b) with mean
    p and variance v (a + b = p(1 - p)/v - 1). Where v is 0 (or above p(1 - p)), the exact binomial (_expected_H_binom). Nothing fitted."""
    from scipy.stats import betabinom
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6); n = np.asarray(n, dtype="int64"); v = np.nan_to_num(np.asarray(v, dtype="float64"))
    v = np.minimum(v, p * (1 - p) * 0.999); out = _expected_H_binom(p, n); use = (v > 1e-10) & (n >= 1) & (n <= N_EXACT)
    t = np.where(use, p * (1 - p) / np.maximum(v, 1e-12) - 1, 1.0)
    for mm in np.unique(n[use]):
        i = use & (n == mm); k = np.arange(mm + 1); hk = np.asarray(_H(pd.Series(k / mm)), dtype="float64")
        out[i] = betabinom.pmf(k[None, :], mm, (p[i] * t[i])[:, None], ((1 - p[i]) * t[i])[:, None]) @ hk
    return out

def _spread(cells, F, idx):
    """Edit 286: the variance of a reference sample's level at each site of idx, from the atlas's donor spread of each cell in the shares F:
    sum_k f_k^2 sd_k^2 over the cells with a column there, the shares renormalized over those cells (as the expectation's own mix rule)."""
    SD = pd.concat([_col("donor_sd", k).reindex(idx).rename(k) for k in cells], axis=1); have = SD.notna(); Fk = pd.Series({k: float(F[k]) for k in cells})
    w = have.mul(Fk, axis=1); w = w.div(w.sum(1).where(w.sum(1) > 0), axis=0)
    return (w.pow(2) * SD.fillna(0.0).pow(2)).sum(1)

def _he(es, counts, v=None):   # 2026-10-23: the healthy expectation of H, at each site's own read count on sequencing (expected_H_counts), else H(e)
    if counts is None: return np.asarray(_H(es), dtype="float64")
    n = pd.Series(counts).reindex(es.index).fillna(0).astype("int64").to_numpy()
    if SPREAD and v is not None: return np.asarray(expected_H_spread(es.to_numpy(), n, pd.Series(v).reindex(es.index).fillna(0.0).to_numpy()), dtype="float64")   # edit 286
    return np.asarray(expected_H_counts(es.to_numpy(), n), dtype="float64")

TERR_COUNTED = False   # 2026-11-01 (development, run_sample.py --terr-counted): the islands' expectation from the reference's own reads (expected_H_mix_counts)
TERR_HALF = None       # the donor half the islands are read against (run_sample.py --seq-ref-half); None: every donor
TERR_M = 20            # stated: both sides taken to a common depth of at most 20 reads, drawn without replacement, so the exact expectation stays cheap
TERR_SHARE_MIN = 0.01  # stated: cells holding at least 1 % of the sample, their shares renormalized

FLOOR_EQUAL = False   # 2026-11-02 (run_sample.py --floor-equal; development): read the sample and its reference at a common library floor
SAMPLE_FLOOR = None   # the sample's own floor (stage_seq_atlas.library_floor, unmarked side), set by the one command before the readings
FLOOR_CLASS = False   # 2026-11-07 (run_sample.py --floor-class; development): the floor of the sample and of its reference each measured at the
                      # very islands read, where the sample's own mix expects them unmarked, then both read at the higher (as FLOOR_EQUAL). Why: the
                      # islands take the whole floor in outside laboratories (1.001, 18 libraries) and in plasma (1.005) but 0.291 of it in the atlas's
                      # own laboratory (floor_by_site_class, 11-03 and 11-07), so a floor measured at the floor sites is not the islands' floor.
CLASS_UNMARKED = 0.01   # stated: an island is unmarked for this purpose when the mix's pooled reference level there is at most 1 %

COUNTED_MIX = False   # 2026-11-20 (run_sample.py --seq-counted-mix; on with --seq-half-cols; development): Met-A for the whole sample, each cell in the mix and the
                      # domains read with the expectation from the reference's own reads at a common depth (counted_mix), as the islands already are (islands_counted).
                      # Why: a held-out half holds one library per cell; its pooled level, taken as exact, sits at 0 or 1 where it has few reads (canary GSM5652179, 11-20:
                      # whole sample 0.966 -> 1.240, own cell 1.038 -> 0.761 against one half, sorted-cell Met-A, already depth-matched, unchanged at 0.9507).

def _cnt(cell, idx):
    """2026-11-20 (counted_mix): one cell's reference reads at the given sites, methylated and total (NaN where none), from the sequencing atlas columns in use
    (the held-out half when --seq-half-cols is given)."""
    import pyarrow.parquet as pq
    k = ("cnt", cell, SEQ_ATLAS)
    if k not in _cache:
        if "ids" not in _cache: _cache["ids"] = pq.read_table(os.path.join(ATLAS, "sites.parquet")).column("cpg").to_pylist()
        got = None
        for part in (1, 2, 3):
            pm, pr = (os.path.join(SEQ_ATLAS, f"{t}_part{part}.parquet") for t in ("meth", "reads"))
            if os.path.exists(pm) and cell in pq.read_schema(pm).names:
                m = pq.read_table(pm, columns=[cell]).column(0).to_numpy().astype("float64"); n = pq.read_table(pr, columns=[cell]).column(0).to_numpy().astype("float64")
                bad = (m == NA) | (n == NA) | (n < 1); m[bad] = np.nan; n[bad] = np.nan; got = (pd.Series(m, index=_cache["ids"]), pd.Series(n, index=_cache["ids"])); break
        _cache[k] = got
    g = _cache[k]
    if g is None: return np.full(len(idx), np.nan), np.full(len(idx), np.nan)
    return g[0].reindex(idx).to_numpy(), g[1].reindex(idx).to_numpy()

def counted_mix(xs, counts, F, w=None, Mk=None, Nk=None, m_max=None):
    """2026-11-20 (derived, nothing fitted; the islands' rule, islands_counted, for any set of sites): the sample's disorder and a healthy sample of this mix's
    expected disorder, both at a common depth m at each site, the smallest of the sample's reads, m_max and every kept cell's reference reads. The sample's own k of n reads are drawn down to m without replacement (thin_H);
    the expectation draws each of the m reads from a cell of the mix (shares F, cells under TERR_SHARE_MIN dropped and the rest renormalized) and from that cell's
    reference reads without replacement (expected_H_mix_counts; with one cell, thin_H of the reference's own reads). No level is taken as exact. A = sum w hm /
    sum w he (w: the reading's own site weights; equal when None). Sites where a kept cell has no reference read are left out and counted. Mk, Nk (sites x
    cells) may be given directly (tests)."""
    m_max = TERR_M if m_max is None else m_max
    Fk = pd.Series(F, dtype="float64"); Fk = Fk[Fk >= TERR_SHARE_MIN]; Fk = Fk / Fk.sum(); cells = list(Fk.index); idx = xs.index
    if Mk is None:
        got = [_cnt(c, idx) for c in cells]; Mk = np.column_stack([g[0] for g in got]); Nk = np.column_stack([g[1] for g in got])
    n = pd.Series(counts).reindex(idx).fillna(0).astype("int64").to_numpy(); k = np.rint(xs.to_numpy() * n).astype("int64")
    ok = np.isfinite(Nk).all(1) & (np.nan_to_num(Nk) >= 1).all(1) & (n >= 1)
    # the common depth: no deeper than the sample, m_max, or ANY kept cell's reference reads (donor_pair's rule), so every draw is exact (hypergeometric)
    m = np.minimum(np.minimum(n, m_max), np.nan_to_num(Nk, nan=0).min(1).astype("int64")) if Nk.size else np.minimum(n, m_max)
    w = np.ones(len(n)) if w is None else np.asarray(w, "float64"); hm = np.full(len(n), np.nan); he = np.full(len(n), np.nan)
    ok = ok & (m >= 2)   # at one read both sides are 0 disorder: no information
    for mm in np.unique(m[ok]):
        s = ok & (m == mm); mm = int(mm); hm[s] = thin_H(k[s], n[s], mm)
        if len(cells) == 1: he[s] = thin_H(Mk[s, 0].astype("int64"), Nk[s, 0].astype("int64"), mm)   # one cell: its own reference reads drawn down to m
        else: he[s] = expected_H_mix_counts(Mk[s], Nk[s], Fk.to_numpy(), mm)
    g = ok & np.isfinite(he) & np.isfinite(hm) & (he > 0)
    if g.sum() < 100: return dict(A=None, reason=f"only {int(g.sum())} sites with reference reads for every kept cell", left_out=int((~ok).sum()))
    A = float((w[g] * hm[g]).sum() / (w[g] * he[g]).sum()); dv = hm[g] - A * he[g]
    return dict(A=round(A, 5), se_over_sites=round(float(np.sqrt((w[g] ** 2 * dv ** 2).sum()) / (w[g] * he[g]).sum()), 6), sites=int(g.sum()), left_out=int((~ok).sum()),
                cells=[(c, round(float(f), 4)) for c, f in Fk.items()], common_depth_max=m_max, half=TERR_HALF,
                expectation="each read from a cell of the mix, drawn without replacement from that cell's reference reads; the sample's reads drawn down to the same depth (counted_mix)")

def _Hj(m, u=0.0):
    """2026-11-02 (the laboratory floor; derived, nothing fitted): the disorder of j methylated of m reads, j = 0..m, after each of the m - j
    unmethylated reads is turned methylated with probability u (a library's floor raised by u): sum over t of Binomial(t; m - j, u) H((j + t) / m).
    u = 0 gives H(j / m) itself."""
    from scipy.stats import binom
    j = np.arange(m + 1); H0 = np.asarray(_H(pd.Series(j / m)), "float64")
    if not u or u <= 0: return H0
    return np.array([float(binom.pmf(np.arange(m - jj + 1), m - jj, u) @ H0[jj:]) for jj in j])

def floor_raise(f_low, F):
    """The probability u that turns a library at floor f_low into one at floor F >= f_low: f_low + (1 - f_low) u = F."""
    return 0.0 if f_low is None or F is None or F <= f_low else float((F - f_low) / (1 - f_low))

def thin_H(k, n, m, u=0.0):
    """The exact expected disorder of k methylated of n reads drawn down to m reads without replacement (H(k/n) itself when m == n)."""
    from scipy.stats import hypergeom
    k = np.asarray(k, "int64"); n = np.asarray(n, "int64"); j = np.arange(m + 1); Hj = _Hj(m, u)   # 2026-11-02: u raises the floor (FLOOR_EQUAL)
    return np.nan_to_num(hypergeom.pmf(j[None, :], n[:, None], k[:, None], m)) @ Hj

def expected_H_mix_counts(Mk, Nk, F, m, block=8000, u=0.0):
    """2026-11-01 (derived, nothing fitted): the expected disorder, at m reads, of a healthy sample of this mix, from each cell's reference reads
    (Mk methylated of Nk, sites x cells; F the cells' shares). Each of the m reads comes from cell k with probability F_k and is one of that
    cell's reference reads drawn without replacement; a subset of independent reads is itself independent, so this is an exactly unbiased
    estimate, with no level treated as exact. Where a cell has fewer than the reads drawn from it, the binomial at its own m/N (stated: the
    only part not exact). Computed by summing over how many reads each cell gives (multinomial) and their hypergeometric counts."""
    from scipy.stats import hypergeom, binom
    import math
    Mk = np.asarray(Mk, "float64"); Nk = np.asarray(Nk, "float64"); F = np.asarray(F, "float64"); S, K = Mk.shape
    j = np.arange(m + 1); Hj = _Hj(m, u); lg = np.array([math.lgamma(a + 1) for a in range(m + 1)]); out = np.empty(S)   # 2026-11-02: u raises the floor
    for s0 in range(0, S, block):
        sl = slice(s0, min(S, s0 + block)); W = np.zeros((sl.stop - sl.start, m + 1, m + 1)); W[:, 0, 0] = 1.0
        for k in range(K):
            N = Nk[sl, k][:, None, None]; M = Mk[sl, k][:, None, None]; a = j[None, :, None]; b = j[None, None, :]
            with np.errstate(all="ignore"):
                P = np.where(N >= a, hypergeom.pmf(b, np.maximum(N, 1).astype("int64"), M.astype("int64"), a), binom.pmf(b, a, np.where(N > 0, M / np.maximum(N, 1), 0.0)))
            P = np.nan_to_num(P); c = np.exp(j * math.log(F[k]) - lg) if F[k] > 0 else (j == 0).astype("float64"); Wn = np.zeros_like(W)
            for aa in range(m + 1):
                for bb in range(aa + 1):
                    w = c[aa] * P[:, aa, bb]
                    if w.any(): Wn[:, aa:, bb:] += w[:, None, None] * W[:, :m + 1 - aa, :m + 1 - bb]
            W = Wn
        out[sl] = math.exp(lg[m]) * (W[:, m, :] @ Hj)
    return out

_FP = {}
def _floor_probes():
    """The library-floor sites (Seq_Atlas floor_sites_v1, side 'unmarked': every cell of the IAM Sequencing Atlas unmarked), by probe."""
    if "p" not in _FP:
        import pyarrow.parquet as _pq
        t = _pq.read_table(__import__("stage_seq_atlas").FLOOR_SITES).to_pandas()   # edit 285: the module path (swap_dir may repoint it)
        _FP["p"] = set(t.loc[t.side == "unmarked", "probe"])
    return _FP["p"]

def islands_counted(xs, counts, F):
    """The islands read with the expectation from the reference's own reads: the sample's cells holding at least TERR_SHARE_MIN (shares
    renormalized), each cell's reads from the donor half TERR_HALF (stage_seq_atlas.terr_counts_of; every donor when no half is given), and
    both sides at a common depth m = min(reads, TERR_M), the sample's own reads drawn down without replacement (thin_H). Sites where a kept
    cell has no reference read are left out and counted."""
    import stage_seq_atlas as _SQt
    Fk = pd.Series(F, dtype="float64"); Fk = Fk[Fk >= TERR_SHARE_MIN]; Fk = Fk / Fk.sum()
    got = _SQt.terr_counts_of(list(Fk.index), TERR_HALF, list(xs.index), own_cell=Fk.idxmax())
    if got is None: return dict(reason="no per-half island counts (terr_half_counts_v1.parquet)")
    Mk, Nk = got; n = pd.Series(counts).reindex(xs.index).fillna(0).astype("int64").to_numpy(); k = np.rint(xs.to_numpy() * n).astype("int64")
    ok = (Nk >= 1).all(1) & (n >= 1); m = np.minimum(n, TERR_M); hm = np.full(len(n), np.nan); he = np.full(len(n), np.nan)
    us = ur = 0.0; fl = None
    if FLOOR_CLASS and ok.any():   # 2026-11-07: both floors counted at the islands read, where the mix expects them unmarked
        with np.errstate(all="ignore"): lev = (np.where(Nk > 0, Mk / np.maximum(Nk, 1), 0.0) * Fk.to_numpy()[None, :]).sum(1)
        # 2026-11-07 (class-floor synthetic not met: the islands the mix expects unmarked still hold real low methylation, which the first
        # version counted as false calls): only the library-floor sites inside islands, where every cell of the atlas is unmarked
        um = ok & np.asarray(pd.Index(xs.index).isin(_floor_probes()))
        if um.sum() >= 100:
            fs = float(k[um].sum() / max(n[um].sum(), 1)); fr = float((Fk.to_numpy() * (Mk[um].sum(0) / np.maximum(Nk[um].sum(0), 1))).sum())
            Fc = max(fs, fr); us, ur = floor_raise(fs, Fc), floor_raise(fr, Fc)
            fl = dict(measured_at="the library-floor sites inside the islands read (every cell unmarked)", sites=int(um.sum()), sample=round(fs, 6), reference=round(fr, 6), common=round(Fc, 6))
        else: fl = dict(measured_at="the islands read", sites=int(um.sum()), reason="under 100 unmarked islands; no class floor applied")
    elif FLOOR_EQUAL and SAMPLE_FLOOR is not None:   # 2026-11-02: the sample and the reference half's pooled reads at their common floor
        fr = _SQt.half_floor(TERR_HALF)
        if fr is not None:
            Fc = max(float(SAMPLE_FLOOR), fr); us, ur = floor_raise(SAMPLE_FLOOR, Fc), floor_raise(fr, Fc)
            fl = dict(sample=round(float(SAMPLE_FLOOR), 6), reference=round(fr, 6), common=round(Fc, 6))
    for mm in np.unique(m[ok]):
        s = ok & (m == mm); hm[s] = thin_H(k[s], n[s], int(mm), us); he[s] = expected_H_mix_counts(Mk[s], Nk[s], Fk.to_numpy(), int(mm), u=ur)
    g = ok & np.isfinite(he) & (he > 0) if ok.any() else ok
    hs = np.full(len(n), np.nan)   # 2026-11-02 (B8): the same thinning of a sample at one half at every site, for the counted ceiling
    for mm in np.unique(m[g]):
        s = g & (m == mm); hs[s] = thin_H(np.rint(0.5 * n[s]).astype("int64"), n[s], int(mm), us)
    return dict(A=round(float(hm[g].sum() / he[g].sum()), 5) if g.any() else None, A_sat=round(float(hs[g].sum() / he[g].sum()), 5) if g.any() else None, sites=int(g.sum()), left_out=int((~ok).sum()), cells=[(c, round(float(f), 4)) for c, f in Fk.items()],
                half=TERR_HALF, common_depth_max=TERR_M, floor=fl, expectation="each read from a cell of the mix, drawn without replacement from that cell's reference reads (expected_H_mix_counts)")

TERR_SITE_OUT = None   # 2026-11-01: a path (NAME_terr_sites.csv.gz); when set, territory_reading() writes each set's per-site table (run_sample.py --terr-sites)
RULER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Stage_T", "atlas_ruler_v1.json")
GH_NODES = 20   # Gauss-Hermite points for the expectation over the array's noise (stated; 20 is exact to well below the reading's own error)

def _ruler():
    if "ruler" not in _cache:
        import json as _j; R = _j.load(open(RULER)); _cache["ruler"] = (pd.Series(R["design"]), {k: list(v) for k, v in R["sets"].items()}, R["ref_anchors"])
    return _cache["ruler"]

LINE_CENSORED = False   # 2026-11-07 (run_sample.py --line-censored; development, DEV-METAA-HEALTHY-01 synthetic test 3): the array's line measured
                        # with readings at exactly 0 or 1 counted as censored (known only to be at or beyond the bound), not as values

def _line_censored(x, e, a0, b0, s0):
    """The line x = a + b e with noise N(0, s^2), readings clipped to [0, 1]: the maximum of the censored-normal likelihood over (a, b, s), started at
    the plain estimate. Identical to the plain estimate when nothing is at a bound. It measures the array's response at the anchor sites, where every
    reference cell agrees; nothing is fitted to any reading."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    x = np.asarray(x, dtype="float64"); e = np.asarray(e, dtype="float64"); lo, hi = x <= 0.0, x >= 1.0; mid = ~(lo | hi)
    if not (lo.any() or hi.any()): return a0, b0, s0
    def nll(t):
        a_, b_, ls = t; s_ = np.exp(ls); m = a_ + b_ * e
        return -(norm.logpdf(x[mid], m[mid], s_).sum() + norm.logcdf((0.0 - m[lo]) / s_).sum() + norm.logsf((1.0 - m[hi]) / s_).sum())
    r = minimize(nll, [a0, b0, np.log(max(s0, 1e-4))], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-7, maxiter=4000))
    return float(r.x[0]), float(r.x[1]), float(np.exp(r.x[2]))

LINE_WIDE = False   # 2026-11-08 (run_sample.py --line-wide; development, DEV-METAA-HEALTHY-01 width diagnostic): the array's line measured on every
                    # site this sample's own mix holds firmly (below 0.05 or above 0.95), the identity sites of the cells found set aside, instead of
                    # only the ruler's anchors (held so in all 79 cells). Offline on the width synthetic's people: the anchors' line moves from person
                    # to person by about 0.0004 in slope (each person's own small differences at about 8,000 anchors), which moves a cell's Met-A by
                    # about 0.25 %, three times the healthy spread between people; on about 110,000 firmly held sites the slope moves by 0.00006.
def array_blur(xs, es, exclude=None):
    """The array's own straight line and noise, per probe design (development, DEV-METAA-HEALTHY-01; 2026-10-24). At the atlas ruler's anchor
    sites (held below about 0.05 or above about 0.95 in every one of the 79 cell types): the line x = a + b e through the means of the array's
    low and high anchors against the atlas's means there, and the noise s = 1.4826 x the median absolute residual from that line. Measured on
    the array, nothing fitted to any reading."""
    des, sets, _ = _ruler(); out = {}
    if LINE_WIDE:
        ix0 = xs.index.intersection(es.index); ix0 = ix0[~ix0.isin(list(exclude or ()))]; e0 = es.reindex(ix0); dd0 = des.reindex(ix0)
    for d in ("I", "II"):
        if LINE_WIDE: lo, hi = ix0[((dd0 == d) & (e0 < 0.05)).to_numpy()], ix0[((dd0 == d) & (e0 > 0.95)).to_numpy()]
        else: lo, hi = [pd.Index(sets[f"{d}_{k}"]).intersection(xs.index) for k in ("low", "high")]
        if len(lo) < 200 or len(hi) < 200: continue
        xl, xh, el, eh = xs[lo].mean(), xs[hi].mean(), es[lo].mean(), es[hi].mean()   # means: x = a + b e holds for means exactly (run 1 used medians)
        if not (eh - el) > 0.5: continue
        b_ = float((xh - xl) / (eh - el)); a_ = float(xl - b_ * el); res = pd.concat([xs[lo], xs[hi]]) - (a_ + b_ * pd.concat([es[lo], es[hi]]))
        s_ = float(1.4826 * np.median(np.abs(res - np.median(res))))
        if LINE_CENSORED:   # 2026-11-07: readings at 0 or 1 counted as censored
            ix = lo.append(hi); a_, b_, s_ = _line_censored(xs[ix].to_numpy(), es[ix].to_numpy(), a_, b_, s_)
        out[d] = dict(a=round(a_, 5), b=round(b_, 5), s=round(s_, 5), anchors=int(len(lo) + len(hi))) | ({"line": "censored"} if LINE_CENSORED else {}) | ({"sites": "firmly held in this mix"} if LINE_WIDE else {})
    return out

def predicted_healthy(xs, es, w, blur=None, min_sites=10000, exclude=None):   # 2026-11-07: min_sites (a cell's identity sites are at most 6,000; cell_prediction passes 500, the by-place readings' floor)
    """Met-A's healthy middle line predicted from the array itself (development, DEV-METAA-HEALTHY-01). At each site, the disorder this array
    would show if the sample were exactly the atlas in its own mix: E[H(clip(a_d + b_d e + noise, 0, 1))] over noise N(0, s_d^2), by
    Gauss-Hermite quadrature, with d the site's probe design; A_pred = sum w E[H] / sum w H(e). A reference sample should read A / A_pred = 1."""
    blur = blur if blur is not None else array_blur(xs, es, exclude=exclude)
    if not blur: return dict(reason="too few anchor sites on this array for its own line and noise")
    des, _, _ = _ruler(); dd = des.reindex(xs.index).to_numpy(); e = es.to_numpy(); EH = np.full(len(e), np.nan)
    z, wz = np.polynomial.hermite_e.hermegauss(GH_NODES); wz = wz / wz.sum()
    for d, q in blur.items():
        m = dd == d
        if not m.any(): continue
        mu = q["a"] + q["b"] * e[m]; v = np.clip(mu[:, None] + q["s"] * z[None, :], 1e-6, 1 - 1e-6)
        EH[m] = (-(v * np.log2(v) + (1 - v) * np.log2(1 - v)) * wz[None, :]).sum(1)
    k = np.isfinite(EH); he = np.asarray(_H(es), dtype="float64")
    if k.sum() < min_sites: return dict(reason=f"only {int(k.sum())} sites carry a recorded probe design", blur=blur)
    return dict(A_pred=round(float((w[k] * EH[k]).sum() / (w[k] * he[k]).sum()), 5), sites=int(k.sum()), blur=blur)

PRED_RAW = False   # 2026-11-07 (run_sample.py --pred-raw; development, DEV-METAA-HEALTHY-01 test 6's capture): the healthy prediction of an
                  # array read on the array's own values even when the whole-sample reading is on the atlas ruler (--full-chain turns the
                  # ruler on; measuring the array's line again on ruler-mapped values handles its blur twice)
def read_whole(beta, shares, counts=None, raw=None):
    """Met-A for the whole sample over EVERY IAM-Atlas v2.1 site (development, 2026-10-23; author: 'adjust Met-A to read from the entire
    IAM-Atlas'). One reading per sample: e = the atlas mixed in the sample's own shares (read_in_mix's rule, MIX_COVER); each site counts by how
    firmly a reference sample of this mix holds it, w = |0.5 - e| (a site held near 0 or 1 counts most, a half-held one least; nothing chosen,
    nothing fitted); A = sum w H(beta) / sum w H(e). Reported with the shift a 1 % loss of the whole held pattern would make, the reading's
    standard error over sites, the effective number of sites, and the same reading split by where the sites lie: Met-A's identity sites of any
    cell found, the islands and the domains (territory_sets), and the rest. The per-cell readings say which cell; this one says whether the sample
    as a whole has departed."""
    x = pd.Series(beta, dtype="float64"); cells = [c for c, f in shares.items() if f]; F = pd.Series({k: float(shares[k]) for k in cells})
    out = dict(stage="M-whole", reading="Met-A for the whole sample over every atlas site, against the atlas in this sample's mix", flag=_flag(),
               weight_rule="w = |0.5 - e|, e the atlas in the sample's shares", A=None)
    if not cells: out["reason"] = "no cell shares"; return out
    idx = x.dropna().index
    MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); have = MU.notna()
    cover = have.mul(F, axis=1).sum(1) / _cover_den(F); e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0))
    ok = e.notna() & (cover >= MIX_COVER); xs, es = x.reindex(idx)[ok], e[ok]
    _ab = absent_cells(cells)
    if _ab: out["absent_from_ruler"] = {k: round(float(F[k]), 4) for k in _ab}   # 2026-11-09: cells with no column at these sites, set aside from the cover
    if ok.sum() < 10000: out["reason"] = f"only {int(ok.sum())} sites with an expectation"; return out
    w = np.abs(0.5 - es.to_numpy()); hx = np.asarray(_H(xs), dtype="float64"); he = _he(es, counts, _spread(cells, F, es.index) if (SPREAD and counts is not None) else None)   # edit 286
    if WHOLE_SITE_OUT:   # 2026-10-31 (development, run_sample.py --whole-sites): every site's level, expectation, reads, weight and disorder
        _T = territory_sets(); _n = pd.Series(counts).reindex(xs.index).fillna(0).astype("int64").to_numpy() if counts is not None else np.zeros(len(xs), np.int64)
        pd.DataFrame(dict(site=xs.index, reads=_n, sample_level=xs.to_numpy(), expected_level=es.to_numpy(), weight=w, H_measured=hx, H_expected=he,
                          island=xs.index.isin(_T["islands"]), domain=xs.index.isin(_T["domains"]))).to_csv(WHOLE_SITE_OUT, index=False)
        out["sites_table"] = os.path.basename(WHOLE_SITE_OUT)
    def one(m):
        if m.sum() < 500: return None
        A = float((w[m] * hx[m]).sum() / (w[m] * he[m]).sum()); dv = hx[m] - A * he[m]
        if counts is None: _c = ceiling_reading(xs.to_numpy()[m], es.to_numpy()[m], w[m])   # 2026-10-23: distance to the entropy ceiling, for this group of sites
        else:   # edit 301 (F348): counted, the same expectation as A (every site's level one half, read at the sample's own reads)
            _h5 = _he(pd.Series(0.5, index=es.index), counts); _c = ceiling_counted(A, float((w[m] * _h5[m]).sum() / (w[m] * he[m]).sum()), xs.to_numpy()[m], es.to_numpy()[m])
        return dict(A=round(A, 5), se_over_sites=round(float(np.sqrt((w[m] ** 2 * dv ** 2).sum()) / (w[m] * he[m]).sum()), 6), sites=int(m.sum()),
                    ceiling={k: v for k, v in _c.items() if k != "A"})
    allm = np.ones(len(xs), bool); r = one(allm)
    xd = np.clip(xs.to_numpy() + 0.01 * (0.5 - es.to_numpy()), 1e-6, 1 - 1e-6)
    sh = float((w * np.asarray(_H(pd.Series(xd)), dtype="float64")).sum() / (w * he).sum() - r["A"])
    ident = set()
    for c in cells:   # 2026-11-04: a cell outside IAM-Atlas v2.1 has no identity sites to set aside
        try: ident |= set(identity_sites(c))
        except KeyError: pass
    T = territory_sets(); isl, dom = set(T["islands"]), set(T["domains"]); ix = xs.index
    mi = np.fromiter((i in ident for i in ix), bool, len(ix)); ms = np.fromiter((i in isl for i in ix), bool, len(ix)); md = np.fromiter((i in dom for i in ix), bool, len(ix))
    out.update(A=r["A"], se_over_sites=r["se_over_sites"], sites=r["sites"], ceiling=r["ceiling"], shift_per_1pct_loss=round(sh, 5),
               effective_sites=int(w.sum() ** 2 / (w ** 2).sum()), state="untared",
               by_place={"identity sites of the cells found": one(mi), "islands": one(ms), "domains": one(md), "the rest": one(~mi & ~ms & ~md)})
    if COUNTED_MIX and counts is not None and SEQ_ATLAS:   # 2026-11-20 (edit 226): the expectation from the reference's own reads at a common depth
        _c = counted_mix(xs, counts, {kk: float(F[kk]) for kk in cells}); out["counted"] = _c
        if _c.get("A") is not None: out["A_plugin"] = out["A"]; out["A"] = _c["A"]; out["se_over_sites"] = _c["se_over_sites"]
    if counts is None:   # 2026-10-24 (DEV-METAA-HEALTHY-01): arrays; sequencing's own blur is the read count, already in _he
        try:
            if PRED_RAW and raw is not None:   # 2026-11-07: the prediction and its A both on the array's own values, the same sites and mix
                xr = pd.Series(raw, dtype="float64").reindex(xs.index); k_ = xr.notna().to_numpy(); xr, er, wr = xr[k_], es[k_], w[k_]
                hp = predicted_healthy(xr, er, wr, exclude=ident); Ar = float((wr * np.asarray(_H(xr), dtype="float64")).sum() / (wr * np.asarray(_H(er), dtype="float64")).sum())
                hp.update(values="the array's own values (the whole-sample A beside it is on the atlas ruler)", A_raw=round(Ar, 5), sites_raw=int(k_.sum()))
                out["healthy_prediction"] = hp
                if hp.get("A_pred"): hp["A_over_pred"] = round(Ar / hp["A_pred"], 5)
            else:
                hp = predicted_healthy(xs, es, w, exclude=ident); out["healthy_prediction"] = hp
                if hp.get("A_pred"): hp["A_over_pred"] = round(r["A"] / hp["A_pred"], 5)
        except Exception as ex: out["healthy_prediction"] = {"reason": f"{type(ex).__name__}: {ex}"[:200]}
    return out



# ---- the C-Score's healthy upper limit (DEVELOPMENT; 2026-10-27; DEV-CSCORE-LIMIT-01, plan 14.12) ----------------------------------------
# Derived, nothing measured: with departures independent from site to site, C = (n / nb) SSB / (SSB + SSW) over nb = n // 10 blocks, and
# SSB / (SSB + SSW) follows Beta((nb - 1) / 2, (n - nb) / 2); the limit is its 95th percentile. On a 450K array, neighboring sites move
# together very slightly, so the whole genome's limit is multiplied by a platform term measured once on spent healthy 450K bloods and frozen
# (Runtime Matrices/CScore_Limits/platform_term_450k.json; calibrated). EPIC is unchanged. Each cell's limit carries no term (its identity
# sites lie far apart on the genome).
def cscore_limit(n_sites, q=0.95, w=CS_BLOCK):
    from scipy.stats import beta as _beta
    nb = int(n_sites) // w; n = nb * w
    return None if nb < 10 else float(n / nb * _beta.ppf(q, (nb - 1) / 2, (n - nb) / 2))


def _cs_cell_factor(cell):
    """The cell's C-Score limit factor from Runtime Matrices/CScore_Limits/cell_factors_v1.json (measured on IAM-Atlas v2.1's own healthy
    donors, cells whose donors span five or more laboratories), or None (the derived limit stands)."""
    if "csf" not in _cache:
        p_ = os.path.join(HERE, "Runtime Matrices", "CScore_Limits", "cell_factors_v1.json"); _cache["csf"] = json.load(open(p_))["cells"] if os.path.exists(p_) else {}
    return (_cache["csf"].get(IDENTITY_OF.get(cell, cell)) or {}).get("factor")

def cscore_limits(cs, array_type):
    """Adds each reading's limit to the C-Score record from cscore_in_mix: limit, within (C at or below it) and the rule used."""
    if not isinstance(cs, dict): return cs
    for c in cs.get("cells") or []:
        if c.get("C") is not None and c.get("n_sites"):
            l = cscore_limit(c["n_sites"]); rule = "derived"
            fa = _cs_cell_factor(c["cell"])   # 2026-11-09: the cell's factor measured on the atlas's own donors, where five or more laboratories hold it
            if l is not None and fa: l *= fa; rule = "derived x the cell's factor measured on IAM-Atlas v2.1's donors"
            c.update(limit=None if l is None else round(l, 4), within=None if l is None else bool(c["C"] <= l), limit_rule=rule)
    w = cs.get("whole_genome") or {}
    if w.get("C") is not None and w.get("n_sites"):
        l = cscore_limit(w["n_sites"]); rule = "derived"
        if l is not None and array_type == "HM450K":
            t = json.load(open(os.path.join(HERE, "Runtime Matrices", "CScore_Limits", "platform_term_450k.json"))); l *= t["factor"]; rule = "derived x the 450K platform term (calibrated)"
        w.update(limit=None if l is None else round(l, 4), within=None if l is None else bool(w["C"] <= l), limit_rule=rule)
    return cs


METAA_ATLAS_COMMISSIONED = dict(record="COMMISSION-METAA-SORTED-01 (doors/COMMISSIONING_NOTE_METAA_ATLAS_SORTED.md)", date="2026-11-09",
                                scope={("neutrophils", "HM450K"), ("monocytes", "EPIC_v1"), ("monocytes", "HM450K")},
                                records={("neutrophils", "HM450K"): "COMMISSION-METAA-SORTED-01", ("monocytes", "EPIC_v1"): "COMMISSION-METAA-SORTED-01",
                                         ("monocytes", "HM450K"): "COMMISSION-MONO450-01"})
CSCORE_ATLAS_COMMISSIONED = dict(record="COMMISSION-MONO450-01 (doors/COMMISSIONING_NOTE_CSCORE_ATLAS_SORTED.md)", date="2026-11-09",
                                 scope={("monocytes", "HM450K")})
# 2026-11-09 (COMMISSION-MONO450-01): the C-Score against IAM-Atlas v2.1 alone (its limit times the cell's factor measured on the atlas's
# own donors), commissioned for the top cell found in a sorted sample on these (cell, platform) pairs only.
# 2026-11-09: Met-A against IAM-Atlas v2.1 alone, commissioned for the cell the IAM-Deconvolver finds most of in a sorted sample, on these
# (cell, platform) pairs only; every other row stays development and says so.

def _sorted_route(o):
    """LABEL-NEVER-STEERS: a sorted sample is one cell type by its own evidence (stage_0_intake.mixture_check on the call's found cells), never by
    its label. Takes the bundle (o); a bare specimen string (older callers) is not enough to decide and returns False."""
    import stage_0_intake as _S0
    if not isinstance(o, dict): return False
    cs = o.get("cell_shares")
    if not (cs or {}).get("cells") or not _S0.cells_found(cs): return False
    return not _S0.mixture_check(cs).get("mixed")

def metaa_status(o, row, is_top):
    """'commissioned (record)' when this row is in METAA_ATLAS_COMMISSIONED's scope (a sorted sample, the top cell found, that cell on that
    platform, a state measured against the cell's width); else 'development'."""
    ok = (is_top and row.get("met_a_state") in ("Normal", "above Normal", "below Normal") and _sorted_route(o)
          and (row.get("cell"), o.get("array_type")) in METAA_ATLAS_COMMISSIONED["scope"])
    if not ok: return "development"
    rec = (METAA_ATLAS_COMMISSIONED.get("records") or {}).get((row.get("cell"), o.get("array_type")), METAA_ATLAS_COMMISSIONED["record"])
    return f"commissioned ({rec})"

def cscore_status(o, row, is_top):
    """'commissioned (record)' when this row's C-Score is in CSCORE_ATLAS_COMMISSIONED's scope (a sorted sample, the top cell found, that cell
    on that platform, a limit scaled by the cell's factor measured on the atlas's donors); else 'development'."""
    ok = (is_top and row.get("c_within") is not None and "factor measured" in str(row.get("c_limit_rule") or "") and _sorted_route(o)
          and (row.get("cell"), o.get("array_type")) in CSCORE_ATLAS_COMMISSIONED["scope"])
    return f"commissioned ({CSCORE_ATLAS_COMMISSIONED['record']})" if ok else "development"

def cells_found(o):
    """2026-11-07 (author: 'we dont score bundles of cells we score individual cells that are found by the deconvolver in a sample'; 'Each cell
    has a score for each of the instruments that can read it'): the sample's result, one row per cell the IAM-Deconvolver found, each with every
    instrument's reading of that cell against its own atlas reference, from what the chain already read (met_a_each_cell, cscore_each_cell,
    IAM-A's cell). A cell is found exactly when the chain did not mark it not found (not_found_flag); no threshold is chosen here. Whole-sample
    Met-A stays a side line, outside this list. Measured (share synthetic, DEV-METAA-HEALTHY-01): a cell's Met-A in a mix moves with a change
    in the cell and a change around it in proportion to the DNA each holds at its identity sites, so each row states its own fraction (the
    cell's share): of a change in this reading, that share would be the cell's own. Above 90 % the row reads the cell itself."""
    M = [c for c in ((o.get("met_a_each_cell") or {}).get("cells") or []) if not c.get("not_found_flag")]
    C = {c["cell"]: c for c in ((o.get("cscore_each_cell") or {}).get("cells") or [])}
    q = o.get("iam_a") or {}
    _iv = {x.get("cell"): x.get("interval_95") for x in ((o.get("cell_shares") or {}).get("cells") or []) if isinstance(x, dict)}   # F794: the call's own 95 % interval
    rows = []
    for m in sorted(M, key=lambda x: -(x.get("share") or 0)):
        c = C.get(m["cell"]) or {}
        r = dict(cell=m["cell"], share=m.get("share"), met_a=(m.get("ratio") if m.get("ratio") is not None else m.get("A")), met_a_untared=m.get("A"), met_a_pred=m.get("A_pred"), met_a_se=m.get("se_over_sites"), met_a_note=m.get("coverage_flag") or m.get("reason"),
                 c_score=c.get("C"), c_limit=c.get("limit"), c_within=c.get("within"), c_limit_rule=c.get("limit_rule"),
                 own_fraction=m.get("share"),
                 reads=("the cell itself (it is nearly all the sample)" if (m.get("share") or 0) >= 0.9 else
                        f"the sample at this cell's identity sites: of a change here, about {100 * (m.get('share') or 0):.0f} % would be this cell's own"))
        _i = _iv.get(m["cell"])
        if isinstance(_i, (list, tuple)) and len(_i) == 2 and _i[0] is not None:
            r["share_interval_95"] = _i; r["distinguished_from_zero"] = bool(_i[0] > 0)
            if not r["distinguished_from_zero"]:
                r["zero_note"] = "the share's 95 % interval reaches 0: this cell is not distinguished from absent; its readings are shown for completeness, not as a finding"
        if q.get("maintenance_error_rate") is not None and q.get("cell") == m["cell"]: r.update(maintenance_error_rate=q.get("maintenance_error_rate"), maintenance_error_rate_se=q.get("maintenance_error_rate_se"), maintenance_state=q.get("state"))
        _ws = width_state(m["cell"], r.get("met_a"), r.get("share")) if not (o.get("sequencing_values") or o.get("sequencing_ruler")) else {}   # arrays: the widths are measured on arrays
        if _ws: r.update(met_a_state=_ws.pop("state"), met_a_gauge=_ws)
        r["met_a_status"] = metaa_status(o, r, not rows)   # 2026-11-09: commissioned only inside METAA_ATLAS_COMMISSIONED's scope
        r["c_status"] = cscore_status(o, r, not rows)   # 2026-11-09: commissioned only inside CSCORE_ATLAS_COMMISSIONED's scope
        rows.append(r)
    return dict(rule="each cell the IAM-Deconvolver found, each instrument against that cell's own atlas reference, in the sample's own shares",
                flag="development: each row's readings carry their own status; not commissioned unless an instrument's row says so", cells=rows)


def cell_prediction(each, beta, shares, blur):
    """2026-11-07 (the width synthetic, not met: each cell's Met-A carried the array's own line and noise, which only the whole-sample reading
    divided out). For each cell of met_a_each_cell with a reading, on arrays: the same healthy prediction the whole-sample reading uses
    (predicted_healthy, with the array's line and noise per probe design measured once on the whole array, blur), at that cell's identity sites
    in this sample's mix, every site weighted alike as A_c is. Adds A_raw (A_c on the array's own values), A_pred and ratio = A_raw / A_pred
    (a healthy cell reads 1) to the row; nothing fitted. Rows without a reading, and sequencing (whose expectation already counts the reads), are
    left as they were."""
    if not isinstance(each, dict) or not each.get("cells") or not blur: return each
    cells = [c for c, f in shares.items() if f is not None]; F = pd.Series({k: float(shares[k]) for k in cells})
    for r in each["cells"]:
        if r.get("A") is None: continue
        try:
            S = identity_sites(r["cell"]); MU = pd.concat([_col("mu", k).reindex(S).rename(k) for k in cells], axis=1)
            have = MU.notna(); cover = have.mul(F, axis=1).sum(1) / _cover_den(F)
            e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0)); x = beta.reindex(S)
            ok = x.notna() & e.notna() & (cover >= MIX_COVER); x, e = x[ok], e[ok]; w = pd.Series(1.0, index=e.index)
            Ar = float(np.asarray(_H(x), dtype="float64").mean() / np.asarray(_H(e), dtype="float64").mean())
            hp = predicted_healthy(x, e, w, blur=blur, min_sites=500)
            if not hp.get("A_pred"): r["prediction"] = "not made: " + str(hp.get("reason")); continue
            r.update(A_raw=round(Ar, 5), A_pred=hp.get("A_pred"), ratio=round(Ar / hp["A_pred"], 5) if hp.get("A_pred") else None,
                     prediction="the array's own line and noise (measured once on the whole array) applied to the atlas in this sample's mix at this cell's identity sites")
        except Exception as ex: r["prediction"] = f"not made: {type(ex).__name__}: {str(ex)[:120]}"
    each["prediction_rule"] = "ratio = A_raw / A_pred at each cell's identity sites (cell_prediction); a cell at its reference reads 1"
    return each


def territory_prediction(terr, beta, shares, blur):
    """2026-11-09 (the instrument check: healthy arrays, a sorted neutrophil among them, read the islands at 0.84 and the domains at 0.86 to
    0.95, because the territories alone carried no healthy prediction). For each territory set, on arrays: the same healthy prediction the
    whole-sample and per-cell readings use (predicted_healthy, the array's own line and noise per probe design measured once on the whole
    array, blur), on the array's own values (not the ruler's), at the set's sites in this sample's mix. Adds A_raw, A_pred and ratio = A_raw /
    A_pred beside the set's A; a healthy sample reads 1. Arrays only; on sequencing the expectation already counts the reads."""
    if not terr or not terr.get("sets") or not blur: return terr
    x0 = pd.Series(beta, dtype="float64"); cells = [c for c, f in shares.items() if f]; F = pd.Series({k: float(shares[k]) for k in cells})
    for name, S in territory_sets().items():
        r = terr["sets"].get(name)
        if not r or r.get("A") is None: continue
        try:
            idx = pd.Index(S).intersection(x0.dropna().index); MU = pd.concat([_col("mu", k).reindex(idx).rename(k) for k in cells], axis=1); have = MU.notna()
            cover = have.mul(F, axis=1).sum(1) / _cover_den(F); e = _lab(MU.fillna(0.0).mul(F, axis=1).sum(1) / have.mul(F, axis=1).sum(1).where(cover > 0))
            ok = e.notna() & (cover >= MIX_COVER); xs, es = x0.reindex(idx)[ok], e[ok]; w = pd.Series(1.0, index=es.index)
            Ar = float(np.asarray(_H(xs), dtype="float64").mean() / np.asarray(_H(es), dtype="float64").mean()); hp = predicted_healthy(xs, es, w, blur=blur, min_sites=500)
            if not hp.get("A_pred"): r["prediction"] = "not made: " + str(hp.get("reason")); continue
            r.update(A_raw=round(Ar, 5), A_pred=hp["A_pred"], ratio=round(Ar / hp["A_pred"], 5),
                     prediction="the array's own line and noise (measured once on the whole array) applied to the atlas in this sample's mix at this set's sites")
        except Exception as ex: r["prediction"] = f"not made: {type(ex).__name__}: {str(ex)[:120]}"
    terr["prediction_rule"] = "ratio = A_raw / A_pred at each set's sites (territory_prediction); a sample at its reference reads 1"
    return terr

WIDTHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Met_A_Widths", "donor_widths_v1.json")

def width_state(cell, a, share=None):
    """2026-11-08 (array step 5; the author: Normal is measured, not chosen; 1 is the middle; no fixed band). The state of one cell's Met-A against
    that cell's healthy width measured on IAM-Atlas v2.1's own donors (WIDTHS): Normal within 1 +/- k x width (k: the prediction interval for one
    new reading from n donors), else above or below Normal, with the distance from 1 in widths. A cell without a measured width says so."""
    k_ = ("w", ); W = _cache.get(k_)
    if W is None: W = _cache[k_] = json.load(open(WIDTHS))["cells"] if os.path.exists(WIDTHS) else {}
    w = W.get(IDENTITY_OF.get(cell, cell))
    if a is None: return dict(state=None)
    if not w: return dict(state="no person-to-person width measured for this cell on the atlas's donors", distance_from_1=round(a - 1, 5))
    if share is not None and share < w.get("share_min", 0): return dict(state=f"no healthy width measured at {100 * share:.1f} % of the sample (measured where this cell held {100 * w['share_min']:.0f} % or more)", distance_from_1=round(a - 1, 5))
    lim = w["k"] * w["width"]; z = (a - 1) / w["width"]
    st = "Normal" if abs(a - 1) <= lim else ("above Normal" if a > 1 else "below Normal")
    return dict(state=st, normal=(round(1 - lim, 4), round(1 + lim, 4)), widths_from_1=round(z, 2), width=w["width"], donors=w["n"],
                **({"middle_note": f"the atlas's own donors of this cell read their middle at {w['median']:.4f}, more than 2 widths from 1: not commissioned"} if w["middle_off"] else {}))

# ---- edit 236: Met-A's tare on sequencing (register F266)
SPILL_FLOOR = 0.05   # the Deconvolver's measured spill on pure healthy atlas-type libraries (95th percentile 0.053, spill25)
ID_ONLY = ("megakaryocytes",)   # identification only, never a reference
TARE_OWN = {"cord blood b cells"}   # edit 292 (F325): columns of a different life stage of a lineage; Met-A's tare never pools them with their siblings

def tare_shares(shares, floor=None, declared=None, support=None):
    """Met-A's mix for its healthy expectation on a sequenced sample. shares: {cell: share} from the Deconvolver. The largest share is the main cell;
    shares in the main cell's tissue family (stage_0_intake.lineage_group) count as the main cell (the Deconvolver's near-miss between near-identical
    references); a cell in another family keeps its share only at or above the floor; identification-only cells are left out; the rest is renormalized.
    declared: the type a sorted sample's label names (stage_0_intake.atlas_cell_of). It is RECORDED, never used: when it differs from the
    Deconvolver's main cell the disagreement is flagged (label_disagrees, label_note) and the Deconvolver's call is used (register F267).
    For sorted (isolated, purified) samples only: in whole blood, plasma and tissue no cell is assumed absent and the Deconvolver decides. Returns (mix, record)."""
    import stage_0_intake as _S0
    f = SPILL_FLOOR if floor is None else float(floor)
    sh = {c: float(v) for c, v in (shares or {}).items() if v and v > 0 and c not in ID_ONLY}
    if not sh: return dict(shares or {}), dict(status="NOT_RUN", reason="no shares")
    called = max(sh, key=sh.get); fam = _S0.lineage_group(called) if called not in TARE_OWN else None; main = called   # edit 292: TARE_OWN keeps its own share
    lo = (support or {}).get(declared, 0.0) if declared else 0.0   # the declared type's own lower 95 % bound, recorded only
    # 2026-11-21 (register F267): the label NEVER names the main cell. Tested on three podocyte libraries the Deconvolver calls kidney tubular epithelium:
    # read against the label's type (glomerular) Met-A moved AWAY from 1 (1.208 -> 1.271, 1.016 -> 1.092); the molecules side with the Deconvolver.
    out = {main: 0.0}; moved, dropped = {}, {}
    for c, v in sh.items():
        if c == main: out[main] += v
        elif fam and c not in TARE_OWN and _S0.lineage_group(c) == fam: out[main] += v; moved[c] = round(v, 5)
        elif v >= f: out[c] = out.get(c, 0.0) + v
        else: dropped[c] = round(v, 5)
    t = sum(out.values()); out = {c: v / t for c, v in out.items()}
    return out, dict(status="OK", main=main, deconvolver_main=called, declared=declared, declared_lower_95=round(float(lo), 5) if declared else None, label_disagrees=bool(declared and declared != called), label_note=("the sorted label names " + str(declared) + "; the Deconvolver's main cell is " + called + " (the Deconvolver's call is used)") if (declared and declared != called) else None, family=fam, floor=f, counted_as_main=moved, left_out=dropped, mix={c: round(v, 5) for c, v in out.items()},
                     rule="sorted samples only: shares in the main cell's tissue family (stage_0_intake.lineage_group) count as the main cell, never renamed by the label (a disagreeing label is flagged); other families only at or above the floor (edit 236, register")
METAA_TARE_TEXT = "### The Deconvolver and Met-A's tare on sorted sequenced samples\n\n#### How the sequencing Deconvolver works (Stage D21 on the IAM Sequencing Atlas)\n\n- **The rule:** Splits a sample into the 57 reference cell types of the IAM Sequencing Atlas. For every marker CpG it solves the sample's level as a non-negative mix of the types' reference levels (non-negative least squares), each site weighted by the atlas's person-to-person spread at that site times the current shares, plus a laboratory term; three passes, each re-weighting from the last shares. Shares are normalized to 1. 95 % intervals from 200 resamplings of the marker sites, each also drawing that person's cells from the atlas's spread (seed 2026).\n- **Why it is needed:** Every reading that compares a sample with its healthy expectation needs to know which reference cells it is made of. In whole blood, plasma and tissue the Deconvolver decides what is there: no cell is assumed absent (the rule of 2026-11-07).\n- **Physics:** Not a step of IAM's Law: linear unmixing (a sample's level at a site is the share-weighted sum of its cells' levels). The cosmology analogue is component separation of foregrounds (credited: Tegmark, de Oliveira-Costa & Hamilton 2003, Phys. Rev. D 68:123523).\n- **Where the data comes from:** deconv_reference_v1.parquet (chain Runtime Matrices/Seq_Atlas): for each of 5,699 marker CpGs (named by array probe; mapped to the sequencing CpG index by atlas/v2.1/sites_sequencing_key.parquet) each type's reference level (|mu) and person-to-person spread (|sd), from the IAM Sequencing Atlas's own donors. Markers: for each type, the 50 sites where it sits most above and the 50 most below its NEAREST other type, in units of their combined spread (stage_deconv_v21.markers_compute, PER_CELL = 50). The sample's level and read count at each marker.\n- **The numbers:** 57 types, 5,699 markers (2026-10-30 build: 56 types, 5,599 markers; megakaryocytes added later as an identification-only column). On the build day 8 of 9 planted mixes read their shares; the ninth gave 8 % to close relatives; a pure cell gives others 1-2 % from counting alone (development log 2026-10-30). On 25 pure never-used healthy libraries (2026-11-21): median non-main share 0.006, 95th percentile 0.053, largest 0.305 (spill25.csv).\n- **Method and standard:** Weighted non-negative least squares (scipy.optimize.nnls) with iterative re-weighting; intervals by resampling (bootstrap). Error bars are labeled 'information, not calibrated'. A share outside its own 95 % range is flagged 'not resolved from its close relatives'.\n- **Known-answer test:** Planted mixtures through the one button (2026-11-21, plantmix_14.csv): planted share recovered 0/0.043/0.134/0.159/0.216/0.320/0.522 (heart + liver) and 0/0.046/0.082/0.126/0.177/0.263/0.459 (oligodendrocytes + acinar) at 0/0.05/0.10/0.15/0.20/0.30/0.50.\n- **Limits:** Near-identical types trade share (kidney tubular and glomerular epithelium: podocyte libraries read tubular 0.48-0.69 and glomerular 0.21-0.26); types missing from the atlas appear as spread 'ghost' shares; same laboratory as the atlas.\n- **Where the result goes:** bundle cell_shares (each cell's share, 95 % interval, resampled median, status); used by Met-A, IAM-A in the mix, the mixture check, each cell's Met-A, the globe's weights, and the report.\n- **Code:** stage_v4.stage_d21; stage_deconv_v21.deconvolve, _solve, markers, markers_compute (LAB_SD 0.02, PER_CELL 50, BOOT 200, SEED 2026); stage_seq_atlas.deconv_reference_of, DECONV_REF, DECONV_DROP\n- **How to rebuild it:** From the IAM Sequencing Atlas's per-type levels and spreads: run markers_compute (50 above and 50 below the nearest other type per type), keep those sites' |mu and |sd as deconv_reference_v1.parquet; deconvolve each sample with stage_deconv_v21.deconvolve (seed 2026).\n\n| A researcher may ask | Answer |\n|---|---|\n| How are the marker sites chosen? | For each of the 57 types, the 50 CpGs where it sits furthest above, and the 50 furthest below, its nearest other type, measured in their combined person-to-person spread; 5,699 sites in all. |\n| How is the mix solved? | Weighted non-negative least squares: each site weighted by the expected spread of a mixed reference sample (the types' spreads times the shares) plus a laboratory term, re-weighted three times. |\n| What do the 95 % intervals mean? | 200 resamplings of the marker sites, each also drawing that person's cells from the atlas's spread; labeled information, not calibrated. |\n| Does it assume which cells are in a sample? | No. In whole blood, plasma and tissue every atlas type is allowed and the data decide. A sorted label is never used to choose a cell; a disagreeing label is only flagged. |\n| How well does it recover known mixes? | Planted two-cell mixtures read 0.043-0.522 for planted 0.05-0.50 (heart + liver) and 0.046-0.459 (oligodendrocytes + acinar); pure healthy libraries give others a median 0.006. |\n| What happens with a cell type the atlas lacks? | Its signal spreads over related types as small 'ghost' shares; an identification-only column (as for megakaryocytes) is added only when real samples show it. |\n\n#### Met-A's tare on sequencing: the Deconvolver's spill inside a tissue family\n\n- **The rule:** SORTED (isolated, purified) sequenced samples only; in whole blood, plasma and tissue Met-A keeps the Deconvolver's shares and no cell is assumed absent. Inside Met-A's healthy expectation: the Deconvolver's largest share is the main cell; a share in the main cell's tissue family (stage_0_intake.lineage_group) counts as the main cell; a cell in another family keeps its share only at or above SPILL_FLOOR = 0.05; megakaryocytes are left out (identification only); the rest is renormalized. The sorted label is recorded but never used: when it names a different type, the Deconvolver's call is used and the disagreement is flagged (tested: reading against the label's type moved Met-A away from 1). The Deconvolver, its reported shares, IAM-A in the mix and the mixture check are unchanged.\n- **Why it is needed:** On healthy pure libraries the Deconvolver names the main cell but gives a few per cent to related references in the same tissue family (colon epithelium -> colon enteroendocrine 0.190; heart fibroblasts -> smooth muscle 0.238; tongue base -> tonsil palatine 0.305). Taken as real cells, those shares make Met-A's expected disorder too high at the sites where those references differ, so a reference sample read low: median whole-sample Met-A 0.938 on 31 never-used healthy libraries (sorted-cell Met-A on the same libraries 1.004). In grid terms: the meter and relay are right; the setpoint was built with phantom load added in.\n- **Physics:** Not a step of IAM's Law: a calibration of the reference that Met-A (the disorder of the record against its healthy expectation) is read against. Met-A's expectation is the entropy of the atlas mixed in the sample's shares; entropy is steep near 0 and 1, so a few per cent of a related type at a firmly held site raises the expected disorder much more than it changes the level (the reason small shares bias Met-A, recorded 2026-11-21).\n- **Where the data comes from:** (1) The Deconvolver's shares for the sample (Stage D21, deconv_reference_v1, 5,699 marker CpGs, 57 types). (2) The chain's tissue families (stage_0_intake.lineage_group, the same map the mixture check uses). (3) SPILL_FLOOR from spill25.csv: every non-main share on 25 pure healthy libraries of atlas types (GSE186458, never used to build the atlas; real types from each GEO file name, lib49_real_types.csv).\n- **The numbers:** Spill on the 25 pure libraries: 326 non-main shares, median 0.006, 95th percentile 0.053, largest 0.305; 15 of 19 shares of 0.05 or more stay in the main cell's family. Whole-sample Met-A on the 31 never-used atlas-type libraries: median 0.938 with the Deconvolver's shares, 1.016 with the rule; correlation with sorted-cell Met-A 0.18 -> 0.51; 27 of 31 within the GUM bar. Outside: GSM5652341 Prostate-Epithelial 0.865 (z -6.27, k 4.3); GSM5652237 Liver-Hepatocytes 1.200 (z 2.33, k 2.0); GSM5652330 Tongue_base-Epithelial 1.166 (z 4.84, k 4.3); GSM5652261 Kidney-Glomerular-Podocytes 1.208 (z 5.30, k 4.3).\n- **Method and standard:** Bar by the GUM (JCGM 100:2008): u = each cell type's person-to-person standard deviation of held-out sorted-cell Met-A (held-out pass 8, each atlas library read against the other donor half), pooled 0.086 over 137 libraries where a type has fewer than 3; coverage factor Student's t at n - 1 degrees of freedom for the type's library count (k = 4.30 for 3 libraries; Student 1908), 2 for large n. Not yet in u (both widen the bar): each read's counting noise and the shares' own uncertainty. The floor is the 95th percentile of measured spill, set from spill25.csv before the run; the prediction was written first.\n- **Known-answer test:** Inject and recover (jobs/plant_mix.py: two healthy libraries' molecules mixed at known fractions, seeded binomial thinning): cardiomyocyte GSM5652214 + hepatocyte GSM5652236, and oligodendrocytes GSM5652222 + pancreatic acinar GSM5652246, at 0/0.05/0.10/0.15/0.20/0.30/0.50, read through the one button. With the rule, pair 1 reads 0.984/1.055/0.969/0.993/0.994/0.998/1.015 and pair 2 1.016/1.098/1.019/1.015/1.005/0.999/0.988 (with the Deconvolver's shares: 0.894/0.897/0.922/0.956/0.973/0.996/0.996 and 0.952/0.969/0.977/0.980/0.974/0.974/0.976). The chain's tare_shares is checked to give exactly the tested mixes.\n- **Limits:** (1) A real admixture below 0.05 from another family reads as pure (the detection limit; the 5 % plantings read 1.055 and 1.098). (2) A real mixture inside one family (e.g. fibroblasts with smooth muscle) is read as the main cell: its size is not yet measured (owed: a planted within-family mixture). (3) A large false share from another family stays (cortex neuron GSM5652232: striated muscle 0.244 kept, Met-A 0.861). (4) The within-family name can be wrong (podocytes called kidney tubular epithelium) while the family is right: Met-A's mix is unaffected, the name is. (5) Same laboratory as the atlas; a second laboratory's healthy libraries are owed. (6) Sequencing only; arrays untested. (7) The tissue families are broad (all 26 epithelia are one family, hepatocytes and pancreatic acinar included): stromal (6): adipocytes, cardiomyocyte, colon fibroblasts, heart fibroblasts, smooth muscle, striated muscle; endothelial (6): aorta endothelium, kidney glomerular endothelium, kidney tubular endothelium, lung alveolar endothelium, pancreas endothelium, vascular saphenous endothelium; B cells (2): b cells, memory b cells; epithelial (26): bladder epithelium, breast basal epithelium, breast luminal epithelium, colon enteroendocrine, colon epithelium, endometrium epithelium, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium, gastric fundus epithelium, hepatocyte, kidney glomerular epithelium, kidney tubular epithelium, lung alveolar epithelium, lung bronchus epithelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium, small intestine epithelium, thyroid epithelium, tongue epithelium, tonsil palatine epithelium, tonsil pharyngeal epithelium; T cells (8): cd4 t cells, cd8 t cells, effector memory cd8 t cells, naive cd4 t cells, naive cd8 t cells, t central memory cd4, t effector cell cd8, t effector memory cd4; monocytes and macrophages (4): colon macrophages, lung alveolar macrophages, lung interstitial macrophages, monocytes; neural (2): cortical neurons, oligodendrocytes; erythrocyte progenitors (1): erythrocyte progenitors; granulocytes (1): granulocytes; nk cells (1): nk cells. (8) Labels can be wrong (outside 'sorted' samples were 24-80 % their label, 2026-11-06/07; three podocyte libraries read further from 1 against their label's type, 1.208 -> 1.271 and 1.016 -> 1.092): the label is never used, only flagged. (9) The test sets' 'real types' are GEO file names: the best available truth, still labels.\n- **Where the result goes:** bundle met_a_tare (main cell, family, floor, shares counted as main, shares left out, the mix); every Met-A reading of a sorted sequenced sample (whole sample, each cell in the mix, departure and C-Score in the mix) uses that mix; the report states the shares the tare moved under Met-A.\n- **Code:** stage_metaa_atlas.tare_shares, SPILL_FLOOR, ID_ONLY; MethylPhys_Interface/run_sample.py (the edit-236 lines in the Met-A block: the sorted-sample switch and the mix); stage_0_intake.lineage_group\n- **How to rebuild it:** 1. List every non-main Deconvolver share on pure healthy libraries whose real type (GEO name) is an atlas type -> spill25.csv; the floor is its 95th percentile. 2. For each library, apply the rule to its Deconvolver shares -> tare_rules.json. 3. Read each library through the one button with those shares (--shares) on Google -> whole-sample Met-A. 4. Judge each against 1 with u from held-out pass 8 and Student's t coverage. 5. Plant two-library mixtures (plant_mix.py, seeds = CRC32 of the job name) and read them the same way.\n\n| A researcher may ask | Answer |\n|---|---|\n| Why not fix the Deconvolver instead? | Its job is identification, and it names the main cell correctly; its shares are still reported unchanged. The bias comes only from how Met-A used near-miss shares between related references, so the correction sits in Met-A's tare. |\n| Was the 0.05 floor tuned to make Met-A read 1? | No. It is the 95th percentile (0.053) of every non-main share measured on 25 pure healthy libraries (spill25.csv), set before the run; the prediction was written in the design sheet before any read. |\n| Doesn't this hide real mixtures? | Not across families at 10 % or more: planted mixtures keep their mix and read 0.969-1.019. Below 0.05 a cross-family admixture reads as pure (detection limit). Inside one family a real mixture is read as the main cell; its effect is not yet measured and is owed. |\n| Why is sorted-cell Met-A the comparison? | It reads only the type's identity sites against each reference donor separately, so it does not depend on the shares. It is the independent route; the rule moved whole-sample Met-A toward it (correlation 0.18 -> 0.51). |\n| How were the pass/fail bars set? | By the GUM (JCGM 100:2008): each type's person-to-person standard deviation from held-out readings, with Student's t coverage for small library counts. No chosen number. |\n| Which libraries, and were they used to build the atlas? | 49 sorted GSE186458 libraries never used to build the IAM Sequencing Atlas; real types from each GEO file name; 31 are atlas types and are the test set. |\n| Why do four libraries fall outside? | GSM5652341 Prostate-Epithelial 0.865 (z -6.27, k 4.3); GSM5652237 Liver-Hepatocytes 1.200 (z 2.33, k 2.0); GSM5652330 Tongue_base-Epithelial 1.166 (z 4.84, k 4.3); GSM5652261 Kidney-Glomerular-Podocytes 1.208 (z 5.30, k 4.3). Two are read against a different site or the wrong type within the family, one is the prostate reference (thin donors), one matches its own sorted-cell reading. |\n| Is this independent of the atlas's own laboratory? | Not yet: every library here comes from the atlas's laboratory. A second laboratory's healthy libraries (already aligned cord-blood B cells and CD4 T cells) are the owed independent check. |\n| Does it change array readings? | No. It applies only to sorted sequenced samples; arrays are untested and unchanged. |\n| Can it be rebuilt from public data? | Yes: the libraries are public (GEO GSE186458), the chain is public, and the tables, job scripts and seeds are in the development record. |\n| Isn't trusting the sorted label what went wrong before? | Yes, and it was tested here too. A step that let a sorted label name the main cell inside its family was tried on three podocyte libraries: read against the label's type, Met-A moved away from 1 (1.208 -> 1.271, 1.016 -> 1.092), so the molecules sided with the Deconvolver. The label is never used; a disagreeing label is only flagged. |\n| Why only sorted samples? | Because only there is one cell type expected; in whole blood, plasma and tissue a few per cent of any cell may be real (e.g. liver DNA in plasma), so dropping small shares there would assume absence. The rule was tested only on sorted libraries. |\n| What is a tissue family? | The chain's existing grouping (stage_0_intake.lineage_group), also used by the mixture check: stromal (6): adipocytes, cardiomyocyte, colon fibroblasts, heart fibroblasts, smooth muscle, striated muscle; endothelial (6): aorta endothelium, kidney glomerular endothelium, kidney tubular endothelium, lung alveolar endothelium, pancreas endothelium, vascular saphenous endothelium; B cells (2): b cells, memory b cells; epithelial (26): bladder epithelium, breast basal epithelium, breast luminal epithelium, colon enteroendocrine, colon epithelium, endometrium epithelium, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium, gastric fundus epithelium, hepatocyte, kidney glomerular epithelium, kidney tubular epithelium, lung alveolar epithelium, lung bronchus epithelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium, small intestine epithelium, thyroid epithelium, tongue epithelium, tonsil palatine epithelium, tonsil pharyngeal epithelium; T cells (8): cd4 t cells, cd8 t cells, effector memory cd8 t cells, naive cd4 t cells, naive cd8 t cells, t central memory cd4, t effector cell cd8, t effector memory cd4; monocytes and macrophages (4): colon macrophages, lung alveolar macrophages, lung interstitial macrophages, monocytes; neural (2): cortical neurons, oligodendrocytes; erythrocyte progenitors (1): erythrocyte progenitors; granulocytes (1): granulocytes; nk cells (1): nk cells. |\n"   # edit 236: the Deconvolver and Met-A's tare, for the SOP, Decoder and report
