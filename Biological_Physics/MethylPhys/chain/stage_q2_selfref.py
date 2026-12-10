#!/usr/bin/env python3
"""Stage Q2 - IAM-A self-reference (COMMISSIONED 2026-10-17 on healthy blood CD8 T cells, whole-genome bisulfite; IAMA_COMMISSIONING). Written 2026-10-15 to move the own-read loose share, the held
error and the self-reference line out of side scripts (development/loose_share_2026-10-15/, doors/data/DEV_SECONDLAB_01/) into the chain.
Author's rule (2026-10-15): side scripts are for exploration only; every logged test runs through the chain, and the gate checks the stamp.

ONE COUNTER, two readers of the same molecules:
  count_pat(lines, tiles)          wgbstools .pat lines (hg19 CpG-index tiles): an exact port of own_reads_loose.one()
  count_bam(bam, ref, ...)         aligned reads (gemBS tag XB, or Bismark tag XM), GRCh38 or hg19, read pairs merged: port of secondlab.py
Both: molecules alternate EVEN -> loose share, ODD -> held error (no molecule used twice).
  loose share = tiles of 2,000 consecutive CpGs whose molecules' mean call is below CUT (0.70), over tiles with >= MIN_TILE_CALLS calls
  held error  = on molecules with >= 6 CpG calls and >= 80 % methylated, isolated unmethylated interior calls / interior calls
THE LINE lives only here, in its runtime matrix (Runtime Matrices/IAM_A_SelfRef/selfref_line_v*.json), on the RAW held-error axis this counter
writes. There is no scale factor anywhere: the 0.7412824486 factor of the development line (opensea_line.py) is gone, so a raw value can never
be compared with a scaled line again (the DEV-SECONDLAB-01 error). predict() and residual() are the only way to use it.
STAMP: every output this stage writes carries chain_stamp = {stage, chain_sha (sha256 of the chain's .py files), payload_sha256, inputs,
utc}. CANON/repro_check.py rule 23 recomputes the payload hash and checks chain_sha against CANON/chain_versions.json."""
import os, sys, json, glob, gzip, hashlib, datetime, collections, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
LINE_DIR = os.path.join(HERE, "Runtime Matrices", "IAM_A_SelfRef")
CUT, TILE, MIN_TILE_CALLS = 0.70, 2000, 200
QUAL_MIN_CALLS, QUAL_MIN_METH = 6, 0.8
QUAL_MAX_METH = 0.2   # 2026-10-24 (DEV-METAA-HEALTHY-01 layer 1): the gain side's mirror of QUAL_MIN_METH, a molecule held unmarked (stated)
STAGE = "Q2 self-reference"
HG19_CPGS = [("chr1",2284470),("chr2",2164335),("chr3",1623646),("chr4",1473930),("chr5",1506454),("chr6",1475569),("chr7",1568666),("chr8",1309135),
             ("chr9",1226821),("chr10",1351291),("chr11",1289987),("chr12",1277218),("chr13",803708),("chr14",859154),("chr15",825117),("chr16",1047108),
             ("chr17",1138298),("chr18",650016),("chr19",1009963),("chr20",693212),("chr21",340133),("chr22",554124)]   # PROC-CHANNEL-01 make_windows.py

# ---------------------------------------------------------------- stamp
def chain_sha():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))): h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()
def _canon(obj): return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=float).encode()
def payload_sha(obj): return hashlib.sha256(_canon({k: v for k, v in obj.items() if k != "chain_stamp"})).hexdigest()
def file_sha(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""): h.update(b)
    return h.hexdigest()
# Manifest link (author 2026-10-16: "when the chain runs, it should have a certain amount of updates that happen automatically from the chain
# script"). Every result names the Master Testing Manifest rows it belongs to, in its stamp (manifest=[...] or env IAM_MANIFEST="ID,ID").
# The stamp's manifest field is outside the payload hash, so it never changes a result. CANON/chain_events.py reads these stamps at every
# checkpoint and writes each row's chain outputs and verdicts into CANON/manifest.json; CANON/manifest_fresh.py refuses a push with a stamped
# result (written from 2026-10-16) that names no row.
def _rows(manifest):
    m = manifest if manifest is not None else [x for x in os.environ.get("IAM_MANIFEST", "").split(",") if x.strip()]
    return sorted({str(x).strip() for x in m})
def stamp(obj, inputs=(), manifest=None):
    """Attach the chain stamp to a result dict. inputs: [{'name':..., 'sha256':..., 'size':...}] (file_sha of each input where possible).
    manifest: the Master Testing Manifest row IDs this result belongs to."""
    obj = {k: v for k, v in obj.items() if k != "chain_stamp"}
    obj = json.loads(json.dumps(obj, default=float))   # hash what will be stored: JSON turns number keys into text (2026-10-16, found on the GSE49627 count, run 2)
    obj["chain_stamp"] = dict(stage=STAGE, chain_sha=chain_sha(), payload_sha256=payload_sha(obj), inputs=list(inputs), manifest=_rows(manifest),
                              utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return obj
def write_json(obj, path, inputs=(), manifest=None):
    """Write a stamped result. A result with a 'verdict' field (MET, NOT MET, INCONCLUSIVE, NOT ASSESSED, REPRODUCED, DIFFERS) is recorded
    as a run on each named manifest row by CANON/chain_events.py."""
    o = stamp(obj, inputs, manifest); json.dump(o, open(path, "w", encoding="utf-8"), indent=1, default=float)
    assert payload_sha(json.load(open(path, encoding="utf-8"))) == o["chain_stamp"]["payload_sha256"], f"{path}: stored result does not verify"
    return o
def write_csv(df, path, inputs=(), manifest=None):
    df.to_csv(path, index=False); s = dict(stage=STAGE, chain_sha=chain_sha(), payload_sha256=file_sha(path), inputs=list(inputs), manifest=_rows(manifest),
                                            utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    json.dump({"chain_stamp": s}, open(path + ".stamp.json", "w"), indent=1); return s

# ---------------------------------------------------------------- tiles and the .pat reader (exact port of own_reads_loose.one)
TILE_SOURCE = "table"   # 2026-10-25 (plan 14.9, development): "dictionary" builds the tiles from the genome dictionary's own chromosome ranges
def hg19_tiles():
    """{chrom: array of [start, end) CpG-index tiles}, consecutive 2,000-CpG tiles, partial last tile dropped (own_reads_genome.tiles).
    TILE_SOURCE "table" (the commissioned line's tiles): chromosome counts from HG19_CPGS, exact for chr1-chr13 and short for chr14-chr22, so
    tiles from chr15 on sit at shifted addresses and many chr21-chr22 molecules fall in no tile (plan 14.9). "dictionary" (development): each
    chromosome's range from Runtime Matrices/IAM_A_Positions/hg19_cpg_chrom_ranges.json (wgbstools init_genome hg19), the ranges intake checks."""
    T = collections.defaultdict(list)
    if TILE_SOURCE == "dictionary":
        import json as _j
        R = _j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "IAM_A_Positions", "hg19_cpg_chrom_ranges.json")))["ranges"]
        for c, _ in HG19_CPGS:
            a0, b0 = R[c]
            for s in range(a0, b0 - TILE + 2, TILE): T[c].append((s - 1, s - 1 + TILE))
        return {c: np.array(v) for c, v in T.items()}
    off = 1
    for c, n in HG19_CPGS:
        for s in range(off, off + n - TILE + 1, TILE): T[c].append((s - 1, s - 1 + TILE))
        off += n
    return {c: np.array(v) for c, v in T.items()}
def _finish(tile_calls, e_iso, e_opp, extra=None, g_iso=None, g_opp=None):
    m = np.array([a[0] / a[1] for a in tile_calls.values() if a[1] >= MIN_TILE_CALLS])
    out = dict(loose_share=float((m < CUT).mean()) if len(m) else None, tiles=int(len(m)), held_err=e_iso / max(e_opp, 1), held_opp=int(e_opp),
               cut=CUT, tile_cpgs=TILE, min_tile_calls=MIN_TILE_CALLS,
               # the tile distribution's shape, for the sample-shape check (COM-IAMA-053, added 2026-10-15): percentiles of the tile means
               tile_p10=float(np.quantile(m, 0.10)) if len(m) else None, tile_p50=float(np.quantile(m, 0.50)) if len(m) else None,
               tile_p90=float(np.quantile(m, 0.90)) if len(m) else None)
    if g_opp is not None:   # 2026-10-24: the gain side, the mirror of held_err: a lone methylated call between two unmethylated ones, on molecules held unmarked
        out.update(gain_err=g_iso / max(g_opp, 1), gain_opp=int(g_opp))
    if extra: out.update(extra)
    return out
def _mol(M):
    """2026-10-24 (DEVELOPMENT, plan 40.11): the molecule-level loose shares, recorded beside the tile loose share and used by no reading yet.
    mol_low_share: of the molecules with at least QUAL_MIN_CALLS calls on the tile half, the share whose methylated fraction is below CUT (the
    tile rule applied to each molecule); mol_mid_share: the share held neither marked nor unmarked (between QUAL_MAX_METH and QUAL_MIN_METH).
    Both add linearly when cell types are mixed, so a mix of cells with the same shares reads the same share; the tile loose share does not
    (synthetic test cfDNA 1)."""
    return dict(mol_n=int(M[0]), mol_low_share=(M[1] / M[0] if M[0] else None), mol_mid_share=(M[2] / M[0] if M[0] else None))
def qual_iso_expect(L, e):
    """2026-11-03 (plan 40.11, development; derived, nothing fitted): on a molecule of L calls, each call independently lost with probability e,
    the expected number of isolated losses (a T between two C, the held error's count) given that the molecule qualifies (at least
    QUAL_MIN_CALLS calls, at least QUAL_MIN_METH methylated). Exact, by a walk over every pattern (state: losses so far, the last two calls)."""
    if L < QUAL_MIN_CALLS: return None
    st = {(0, None, 0): [1 - e, 0.0], (1, None, 1): [e, 0.0]}
    for _ in range(1, L):
        new = {}
        for (k, a, b), (p, s) in st.items():
            for x, px in ((0, 1 - e), (1, e)):
                w = p * px; add = 1.0 if (a == 0 and b == 1 and x == 0) else 0.0; r = new.setdefault((k + x, b, x), [0.0, 0.0]); r[0] += w; r[1] += s * px + w * add
        st = new
    q = [(p, s) for (k, a, b), (p, s) in st.items() if (L - k) >= QUAL_MIN_METH * L]
    P = sum(p for p, _ in q); return sum(s for _, s in q) / P if P else None
def held_err_length(by_len):
    """2026-11-03 (plan 40.11, development, recorded only): the held error with the qualifying rule's length bias removed. Short molecules that
    carry a second loss fail to qualify, so the isolated losses counted per opportunity fall with molecule length (synthetic test cfDNA 1).
    by_len: {L: [qualifying molecules, isolated losses, opportunities]}. The per-call loss e is the value at which the expected isolated losses
    of the molecules actually counted, length by length (qual_iso_expect), equal the isolated losses counted; returned as the held error a
    molecule would show with no qualifying rule, e (1 - e)^2, on the same axis as held_err."""
    from scipy.optimize import brentq
    obs = sum(v[1] for v in by_len.values())
    if not by_len or obs <= 0: return dict(held_err_length=None, held_e_call=None)
    f = lambda e: sum(v[0] * qual_iso_expect(int(L), e) for L, v in by_len.items()) - obs
    lo, hi = 1e-6, 0.2
    if f(lo) > 0 or f(hi) < 0: return dict(held_err_length=None, held_e_call=None)
    e = brentq(f, lo, hi, xtol=1e-10); return dict(held_err_length=float(e * (1 - e) ** 2), held_e_call=float(e))
METER_END_MAX = 0.002   # 2026-11-10: a library whose molecule-end damage exceeds this is a noisy meter (PHY-050 records; the CD8 laboratory GSE98837)

def meter_end_damage(by_dist, limit=None):
    """2026-11-10 (the library-noise rule, applied to every library alike): each library's own molecule-end damage, from count_pat's
    held_by_distance tally: the lone-loss rate one and two calls from the molecule's nearer end minus the rate four to six calls in, on the
    same held molecules. A copier that damages molecule ends (end repair, over-conversion) adds false lone losses there; healthy chromatin
    has no reason to. Above METER_END_MAX the library is flagged a noisy meter: it is still read and scored, and cannot serve as a healthy
    reference. The limit was set on the 18 spent sorted libraries (three laboratories, PHY-050 records) and applies to libraries read
    after it."""
    limit = METER_END_MAX if limit is None else limit
    r = {int(k): v[0] / v[1] for k, v in (by_dist or {}).items() if v[1]}
    near = [r[k] for k in (1, 2) if k in r]; far = [r[k] for k in (4, 5, 6) if k in r]
    if not near or not far: return dict(end_damage=None, meter="not measured (molecules too short for the distance tally)")
    d = sum(near) / len(near) - sum(far) / len(far)
    return dict(end_damage=round(d, 5), meter=("noisy meter: end damage above %.3f; not used as a reference library" % limit) if d > limit else "ok")


VMASK = None   # edit 289 (development, run_sample.py's variant-mask option): a boolean per hg19 CpG index, True where the CpG is a common variant
VMASK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Variant_Mask", "variant_cpg_mask_v1.npz")

def load_variant_mask(path=VMASK_FILE):
    """Edit 289: the common-variant CpG mask (sorted hg19 CpG indices, the wgbstools numbering) as a boolean array by index."""
    ix = np.load(path)["cpg_index"].astype(np.int64); m = np.zeros(int(ix.max()) + 2, dtype=bool); m[ix] = True; return m

def held_counts(i, pat, s):
    """Edit 289: isolated held errors and their chances on one held molecule (start index i, pattern pat, calls s = pat without '.'): a
    middle call is a chance; a T with C on both sides is an error. With VMASK set, a call at a masked CpG is not a chance (it still counts as a
    neighbour). Without VMASK, exactly the count used before: chances len(s) - 2."""
    if VMASK is None:
        return sum(1 for q in range(1, len(s) - 1) if s[q] == "T" and s[q - 1] == "C" and s[q + 1] == "C"), len(s) - 2
    ix = [i + j for j, x in enumerate(pat) if x != "."]; L = len(VMASK)
    mid = [k for k in range(1, len(s) - 1) if not (ix[k] < L and VMASK[ix[k]])]
    return sum(1 for k in mid if s[k] == "T" and s[k - 1] == "C" and s[k + 1] == "C"), len(mid)

POS = None   # read once, step 3 (OW-READ-ONCE; F388): hg19 CpG positions (bp) by index; set by load_positions() to tally held error by molecule CpG density
POS_FILE = os.environ.get("IAM_Q2_POSITIONS")   # hg19 CpG positions (F383; public genome; in the bucket and on Zenodo, too large for the repository), given by --q2-positions
DENSITY_EDGES = (0, 2, 3, 4, 5, 6, 8, 10, 15, 1000)   # called CpGs per 100 bp of the molecule's span (F388; jobs/density_test.py)

def load_positions(path=POS_FILE):
    """Read once, step 3: the hg19 CpG positions (bp) by CpG index (wgbstools numbering, index i at POS[i - 1]); built from the public genome (F383)."""
    return np.load(path)["pos"]

class Q2Counter:
    """Read once, step 3 (OW-READ-ONCE, design private READ_ONCE_DESIGN_2026-12-01): count_pat as an accumulator. add() takes one molecule line
    (chromosome, start index, pattern, copies, line number); finish() returns exactly count_pat's result; state() gives the raw tallies before
    any reading, and from_state() rebuilds the counter from them, so every Stage Q2 reading can be recomputed from a stored count file.
    With POS set, held error is also tallied by molecule CpG density (held_by_density: bin -> [isolated losses, opportunities]); without it,
    nothing changes."""
    def __init__(self, tiles):
        self.tiles = tiles; self.tile_calls = {}; self.e_iso = self.e_opp = self.g_iso = self.g_opp = 0; self.M = [0, 0, 0]; self.QL = {}; self.QD = {}
        self.TE = {}; self.RL = [0, 0, 0, 0, 0]; self.RE = [0.0, 0.0, 0.0, 0.0, 0.0]; self.DV = [0, 0, 0, 0, 0, 0]; self.K = [0, 0, 0, 0, 0]; self.QDEN = {}
        self.KDEN = {}; self.RLDEN = {}; self.REDEN = {}; self.DVDEN = {}; self.GDEN = {}; self.MDEN = {}; self.CK = {}   # edit 337: stored-count tallies only (state v2)
    def add(self, c, i, pat, n, k):
        s = [x for x in pat if x != "."]
        if not s: return
        tiles = self.tiles
        _b7 = None   # edit 337: the molecule's CpG-density bin (called CpGs per 100 bp of span), only with POS set
        if POS is not None and i - 1 + len(pat) - 1 < len(POS): _b7 = int(np.searchsorted(DENSITY_EDGES, 100.0 * len(s) / (int(POS[i - 1 + len(pat) - 1] - POS[i - 1]) + 2), side="right") - 1)
        if k % 2 == 1 and len(s) >= QUAL_MIN_CALLS: _ck = (min(len(s), 60), s.count("C")); self.CK[_ck] = self.CK.get(_ck, 0) + n   # edit 337: (calls, marked) of the error pass
        if k % 2 == 0:
            w = tiles.get(c)
            if w is None: return
            j = np.searchsorted(w[:, 0], i, side="right") - 1
            if j < 0 or i > w[j, 1]: return
            a = self.tile_calls.setdefault((c, j), [0, 0]); a[0] += n * s.count("C"); a[1] += n * len(s)
            if len(s) >= QUAL_MIN_CALLS:
                f = s.count("C") / len(s); self.M[0] += n; self.M[1] += n * (f < CUT); self.M[2] += n * (QUAL_MAX_METH < f < QUAL_MIN_METH)
                if _b7 is not None: _m7 = self.MDEN.setdefault(_b7, [0, 0, 0]); _m7[0] += n; _m7[1] += n * (f < CUT); _m7[2] += n * (QUAL_MAX_METH < f < QUAL_MIN_METH)
        elif len(s) >= QUAL_MIN_CALLS and s.count("C") >= QUAL_MIN_METH * len(s):
            _iso, _opp = held_counts(i, pat, s); self.e_opp += n * _opp; self.e_iso += n * _iso
            _ql = self.QL.setdefault(len(s), [0, 0, 0]); _ql[0] += n; _ql[1] += n * _iso; _ql[2] += n * _opp
            if POS is not None and i - 1 + len(pat) - 1 < len(POS):
                _span = int(POS[i - 1 + len(pat) - 1] - POS[i - 1]) + 2; _dn = 100.0 * len(s) / _span
                _b = int(np.searchsorted(DENSITY_EDGES, _dn, side="right") - 1); _qd = self.QDEN.setdefault(_b, [0, 0]); _qd[0] += n * _iso; _qd[1] += n * _opp
            _w = tiles.get(c)
            if _w is not None:
                _j = np.searchsorted(_w[:, 0], i, side="right") - 1
                if _j >= 0 and i <= _w[_j, 1]: _te = self.TE.setdefault((c, int(_j)), [0, 0]); _te[0] += n * _iso; _te[1] += n * _opp
            for q in range(1, len(s) - 1):
                _d = min(q, len(s) - 1 - q, 6); _qd = self.QD.setdefault(_d, [0, 0]); _qd[1] += n; _qd[0] += n * (s[q] == "T" and s[q - 1] == "C" and s[q + 1] == "C")
            _L = len(s); _tt = s.count("T"); DV = self.DV; DV[0] += n; DV[1] += n * _tt; DV[2] += n * _tt * _tt; DV[3] += n * _L; DV[4] += n * _L * _tt; DV[5] += n * _L * _L
            _t = s.count("T"); K = self.K; K[0] += n * _t; K[1] += n * len(s); K[2] += n * sum(1 for q in range(1, len(s)) if s[q] == "T" and s[q - 1] == "T"); K[3] += n * _t * (_t - 1) / len(s); K[4] += n * max(_t - 1, 0)
            _rl = 0
            for _c in list(s) + ["C"]:
                if _c == "T": _rl += 1
                elif _rl: self.RL[min(_rl, 5) - 1] += n; _rl = 0
            if _t:
                _e = _runs_expected(len(s), _t)
                for _r in range(5): self.RE[_r] += n * _e[_r]
            if _b7 is not None:   # edit 337: coupling, runs and dispersion of held molecules by density (same increments as K, RL, RE, DV above)
                _k7 = self.KDEN.setdefault(_b7, [0, 0, 0, 0, 0]); _k7[0] += n * _t; _k7[1] += n * len(s); _k7[2] += n * sum(1 for q in range(1, len(s)) if s[q] == "T" and s[q - 1] == "T"); _k7[3] += n * _t * (_t - 1) / len(s); _k7[4] += n * max(_t - 1, 0)
                _d7 = self.DVDEN.setdefault(_b7, [0, 0, 0, 0, 0, 0]); _d7[0] += n; _d7[1] += n * _tt; _d7[2] += n * _tt * _tt; _d7[3] += n * _L; _d7[4] += n * _L * _tt; _d7[5] += n * _L * _L
                _rl7 = self.RLDEN.setdefault(_b7, [0, 0, 0, 0, 0]); _r7 = 0
                for _c in list(s) + ["C"]:
                    if _c == "T": _r7 += 1
                    elif _r7: _rl7[min(_r7, 5) - 1] += n; _r7 = 0
                if _t:
                    _re7 = self.REDEN.setdefault(_b7, [0.0, 0.0, 0.0, 0.0, 0.0])
                    for _r in range(5): _re7[_r] += n * _e[_r]
        elif len(s) >= QUAL_MIN_CALLS and s.count("C") <= QUAL_MAX_METH * len(s):
            self.g_opp += n * (len(s) - 2); self.g_iso += n * sum(1 for q in range(1, len(s) - 1) if s[q] == "C" and s[q - 1] == "T" and s[q + 1] == "T")
            if _b7 is not None: _g7 = self.GDEN.setdefault(_b7, [0, 0, 0]); _g7[0] += n * sum(1 for q in range(1, len(s) - 1) if s[q] == "C" and s[q - 1] == "T" and s[q + 1] == "T"); _g7[1] += n * (len(s) - 2); _g7[2] += n   # edit 337: the meter by density
    def finish(self):
        QL, QD, tc = self.QL, self.QD, self.tile_calls
        out = _finish(tc, self.e_iso, self.e_opp, dict(reader="pat", assembly="hg19", **_mol(self.M), **_coupling(self.K), **_dispersion(self.DV), **_loss_runs(self.RL, self.RE), **_tile_line(tc, self.TE), **held_err_length(QL), held_by_length={str(k): v for k, v in sorted(QL.items())},
                      held_by_distance={str(k): v for k, v in sorted(QD.items())}, **meter_end_damage({str(k): v for k, v in QD.items()})), self.g_iso, self.g_opp)
        if self.QDEN:   # only with POS set: held error by molecule CpG density (development, F388; recorded beside, used by no reading yet)
            out["held_by_density"] = {f"{DENSITY_EDGES[b]}-{DENSITY_EDGES[b + 1]}": v for b, v in sorted(self.QDEN.items())}
        return out
    def state(self):
        """The raw tallies, as plain lists (json-safe); from_state(state, tiles).finish() equals finish()."""
        return dict(version=2, scalars=[self.e_iso, self.e_opp, self.g_iso, self.g_opp], M=self.M, RL=self.RL, RE=self.RE, DV=self.DV, K=self.K,
                    tile_calls=[[c, int(j), a[0], a[1]] for (c, j), a in self.tile_calls.items()], TE=[[c, int(j), a[0], a[1]] for (c, j), a in self.TE.items()],
                    QL=[[k, *v] for k, v in self.QL.items()], QD=[[k, *v] for k, v in self.QD.items()], QDEN=[[k, *v] for k, v in self.QDEN.items()],
                    KDEN=[[k, *v] for k, v in self.KDEN.items()], RLDEN=[[k, *v] for k, v in self.RLDEN.items()], REDEN=[[k, *v] for k, v in self.REDEN.items()],
                    DVDEN=[[k, *v] for k, v in self.DVDEN.items()], GDEN=[[k, *v] for k, v in self.GDEN.items()], MDEN=[[k, *v] for k, v in self.MDEN.items()],
                    CK=[[a, b, v] for (a, b), v in self.CK.items()], density_edges=list(DENSITY_EDGES))
    @classmethod
    def from_state(cls, st, tiles):
        q = cls(tiles); q.e_iso, q.e_opp, q.g_iso, q.g_opp = st["scalars"]; q.M = list(st["M"]); q.RL = list(st["RL"]); q.RE = list(st["RE"]); q.DV = list(st["DV"]); q.K = list(st["K"])
        q.tile_calls = {(c, j): [a, b] for c, j, a, b in st["tile_calls"]}; q.TE = {(c, j): [a, b] for c, j, a, b in st["TE"]}
        q.QL = {int(r[0]): list(r[1:]) for r in st["QL"]}; q.QD = {int(r[0]): list(r[1:]) for r in st["QD"]}; q.QDEN = {int(r[0]): list(r[1:]) for r in st.get("QDEN", [])}
        for _nm in ("KDEN", "RLDEN", "REDEN", "DVDEN", "GDEN", "MDEN"): setattr(q, _nm, {int(r[0]): list(r[1:]) for r in st.get(_nm, [])})   # edit 337; absent in v1 files
        q.CK = {(int(a), int(b)): v for a, b, v in st.get("CK", [])}
        return q

def count_pat(lines, tiles, counter=None):
    """The held error, loose share and every Stage Q2 tally from .pat lines, through Q2Counter (read once, step 3). Pass counter= to keep the
    raw tallies (counter.state()); the result is exactly what count_pat returned before the accumulator."""
    q = counter if counter is not None else Q2Counter(tiles)
    for k, line in enumerate(lines):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        q.add(p[0], int(p[1]), p[2], int(p[3]), k)
    return q.finish()

def _dispersion(DV):
    """Register A8 (development, recorded only): how the held losses spread across held molecules. p = pooled loss share; index = observed
    sum (t - L p)^2 over the binomial sum L p (1 - p). An even per-site rate keeps it near (a little below) 1 under the held rule's cut; a
    damaged share of cells (a minority of molecules with many losses) raises it. Compared across cell types. Nothing fitted."""
    n, S1, S2, SL, SLt, SL2 = DV
    if not SL or not n: return dict(loss_dispersion=None)
    q = S1 / SL; obs = S2 - 2 * q * SLt + q * q * SL2; exp = q * (1 - q) * SL
    return dict(loss_dispersion=(obs / exp) if exp > 0 else None, loss_dispersion_molecules=int(n))

def _coupling(K):
    """2026-10-25 (plan 49.5, development, recorded only; from the published information-theory study's nearest-neighbor coupling): whether held
    errors cluster along a molecule. On the held molecules (the held error's own rule), the adjacent pairs of unmethylated calls are counted
    and set against the number random placement gives each molecule from its own length L and its own count k of unmethylated calls,
    k (k - 1) / L. coupling = observed / that expectation: 1 when errors fall independently (whatever the held rule removes, since each
    molecule is taken as it is), above 1 when they cluster. Nothing fitted. (Run 1 of its synthetic used pairs over the error share squared,
    which the held rule pulls to 0.87 under independence; disclosed.)"""
    q = K[0] / K[1] if K[1] else None
    return dict(coupling=(K[2] / K[3]) if K[3] else None, coupling_err_share=q, coupling_pair_share=K[2] / max(K[1], 1), coupling_pairs=int(K[2]), coupling_max=(K[4] / K[3]) if K[3] else None)

_RUNS_CACHE = {}
def _runs_expected(L, k):
    """2026-11-16 (CP1, development, recorded only; book p6_06b 'Run-length spectrum of losses'): expected number of maximal runs of exactly r
    consecutive losses (r = 1..4, and 5 or more pooled) when a molecule's own k losses fall at random among its L calls. A run of length r < L
    starting inside the molecule needs both neighbours unlost (L - r - 1 starts; the other k - r losses among L - r - 2 calls); starting at either
    end needs one neighbour unlost (2 starts; k - r losses among L - r - 1 calls); all divided by C(L, k). Exact, nothing fitted."""
    key = (L, k)
    if key in _RUNS_CACHE: return _RUNS_CACHE[key]
    from math import comb
    tot = comb(L, k); out = [0.0] * 5
    for r in range(1, k + 1):
        e = (1.0 if k == L else 0.0) if r == L else ((L - r - 1) * (comb(L - r - 2, k - r) if 0 <= k - r <= L - r - 2 else 0) + 2 * (comb(L - r - 1, k - r) if 0 <= k - r <= L - r - 1 else 0)) / tot
        out[min(r, 5) - 1] += e
    _RUNS_CACHE[key] = tuple(out); return _RUNS_CACHE[key]

def _loss_runs(RL, RE):
    """2026-11-16 (CP1): the run-length spectrum of losses on held molecules against random placement; loss_run_ratio = observed runs / expected
    runs: 1 when losses fall independently, below 1 when they come in stretches (a processive or double-loss mechanism)."""
    lab = ("1", "2", "3", "4", "5+"); o, e = sum(RL), sum(RE)
    o2, e2, o3, e3 = sum(RL[1:]), sum(RE[1:]), sum(RL[2:]), sum(RE[2:])   # edit 230: the excess by length (single losses dominate o / e)
    return dict(loss_runs=dict(obs={lab[i]: int(RL[i]) for i in range(5)}, exp={lab[i]: round(RE[i], 3) for i in range(5)}), loss_run_ratio=(o / e) if e else None,
                loss_run_excess_2=(o2 / e2) if e2 else None, loss_run_excess_3=(o3 / e3) if e3 else None)

def _tile_line(tile_calls, TE):
    """2026-11-16 (TERR/GLB locality test, development, recorded only): the held error pooled in tiles judged firm (mean call >= CUT) and loose
    (mean call < CUT), the tile's mean call taken from the even half and its held error from the odd half, so no half judges itself; and the held
    error in four bands of tile mean call (< 0.5, 0.5-0.7, 0.7-0.85, >= 0.85). If IAM-A's line holds inside one sample, firm tiles read the line
    at loose share 0 and loose tiles at loose share 1. Tiles with fewer than MIN_TILE_CALLS calls are left out, as in the loose share."""
    edges = (0.5, CUT, 0.85); F = [0, 0]; L = [0, 0]; B = [[0, 0] for _ in range(4)]; nf = nl = 0
    for key, (cm, ca) in tile_calls.items():
        if ca < MIN_TILE_CALLS or key not in TE: continue
        mean = cm / ca; e = TE[key]
        if mean >= CUT: F[0] += e[0]; F[1] += e[1]; nf += 1
        else: L[0] += e[0]; L[1] += e[1]; nl += 1
        bi = sum(mean >= x for x in edges); B[bi][0] += e[0]; B[bi][1] += e[1]
    lab = ("<0.5", "0.5-0.7", "0.7-0.85", ">=0.85")
    return dict(held_err_firm_tiles=(F[0] / F[1]) if F[1] else None, held_err_loose_tiles=(L[0] / L[1]) if L[1] else None,
                tile_line_n=dict(firm=nf, loose=nl, firm_opp=int(F[1]), loose_opp=int(L[1])),
                held_err_by_tile_call={lab[k]: ((B[k][0] / B[k][1]) if B[k][1] else None) for k in range(4)})

def count_pat_tile_errors(lines, tile=TILE):
    """2026-10-25 (DEV-ERASE-01, the graded maintenance test; plan 14.1): the held error tile by tile, in two independent halves. Held
    molecules and lone errors by count_pat's own rules (at least QUAL_MIN_CALLS calls, at least QUAL_MIN_METH methylated; a lone unmethylated
    call between two methylated ones, over the len - 2 interior opportunities). A molecule belongs to the tile of its first CpG, tiles being
    blocks of `tile` consecutive CpG indices on each chromosome (index // tile), so the tiling needs no genome table and works on any genome.
    Half A takes the even lines, half B the odd lines, so the two halves share no molecule. Returns {(chrom, tile): [iso_A, opp_A, iso_B, opp_B]}."""
    T = {}
    for k, line in enumerate(lines):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        c, i, pat, n = p[0], int(p[1]), p[2], int(p[3]); s_ = [x for x in pat if x != "."]
        if len(s_) < QUAL_MIN_CALLS or s_.count("C") < QUAL_MIN_METH * len(s_): continue
        a = T.setdefault((c, i // tile), [0, 0, 0, 0]); h = 2 * (k % 2)
        a[h + 1] += n * (len(s_) - 2); a[h] += n * sum(1 for q in range(1, len(s_) - 1) if s_[q] == "T" and s_[q - 1] == "C" and s_[q + 1] == "C")
    return T

def count_pat_tile_calls(lines, tile=TILE):
    """2026-11-14 (PHY-087 step 2): each tile's calls and methylated calls over ALL its molecules (any number of calls), by the same tiling
    as count_pat_tile_errors (a molecule belongs to the tile of its first CpG; index // tile). The tile's mean call = methylated / calls;
    its looseness is 1 - mean call. Returns {(chrom, tile): [calls, methylated]}."""
    T = {}
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        s_ = [x for x in p[2] if x != "."]
        if not s_: continue
        n = int(p[3]); a = T.setdefault((p[0], int(p[1]) // tile), [0, 0]); a[0] += n * len(s_); a[1] += n * s_.count("C")
    return T

def count_pat_sites(lines, sites):
    """2026-10-24 (DEV-METAA-HEALTHY-01 step 3 version 2): the held error counted only at a set of sites (genome-wide CpG indices, the .pat
    numbering), by count_pat's own rules: the same split (odd lines), the same held and held-absent molecules, classed from ALL their calls
    (at least QUAL_MIN_CALLS; marked share at least QUAL_MIN_METH, or at most QUAL_MAX_METH), the same isolated error; only the calls
    counted, errors and opportunities, are those at the given sites. Returns the loss and gain sides with their opportunities."""
    S = set(int(x) for x in sites); e_iso = e_opp = g_iso = g_opp = 0
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, n = int(p[1]), p[2], int(p[3])
        pos = [i + q for q, x in enumerate(pat) if x != "."]; s_ = [x for x in pat if x != "."]
        if len(s_) < QUAL_MIN_CALLS: continue
        f = s_.count("C") / len(s_)
        for q in range(1, len(s_) - 1):
            if pos[q] not in S: continue
            if f >= QUAL_MIN_METH: e_opp += n; e_iso += n * (s_[q] == "T" and s_[q - 1] == "C" and s_[q + 1] == "C")
            elif f <= QUAL_MAX_METH: g_opp += n; g_iso += n * (s_[q] == "C" and s_[q - 1] == "T" and s_[q + 1] == "T")
    return dict(held_iso=int(e_iso), held_opp=int(e_opp), held_err=(e_iso / e_opp if e_opp else None),
                gain_iso=int(g_iso), gain_opp=int(g_opp), gain_err=(g_iso / g_opp if g_opp else None), n_sites=len(S))

def timing_runs(path=None):
    """2026-11-18 (register A8L2): the frozen replication-timing thirds (Runtime Matrices/Replication_Timing/hg19_cpg_timing_thirds_v1.npz):
    run starts on the CpG index and each run's label (0 no timing value, 1 early, 2 mid, 3 late)."""
    import numpy as _np
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Replication_Timing", "hg19_cpg_timing_thirds_v1.npz")
    z = _np.load(path); return z["starts"].tolist(), z["labels"].tolist(), [float(x) for x in z["cuts"]]

def count_pat_timing(lines, starts, labels):
    """2026-11-18 (register A8L2): Stage Q2's held and gain counts by the replication-timing third of each molecule's first CpG (the rule of
    DEV-METHIONINE-01's lag_split.py), by count_pat_sites' own rules: the same split (odd lines), the same molecule classes from ALL their calls,
    the same isolated error at interior calls. Returns {early, mid, late: counts}; molecules whose first CpG has no timing value are counted as 'none'."""
    import bisect as _b
    names = {1: "early", 2: "mid", 3: "late"}; acc = {k: [0, 0, 0, 0, 0] for k in ("early", "mid", "late", "none")}
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, n = int(p[1]), p[2], int(p[3])
        j = _b.bisect_right(starts, i) - 1; lab = names.get(labels[j] if j >= 0 else 0, "none"); A = acc[lab]; A[4] += n
        s_ = [x for x in pat if x != "."]
        if len(s_) < QUAL_MIN_CALLS: continue
        f = s_.count("C") / len(s_)
        for q in range(1, len(s_) - 1):
            if f >= QUAL_MIN_METH: A[1] += n; A[0] += n * (s_[q] == "T" and s_[q - 1] == "C" and s_[q + 1] == "C")
            elif f <= QUAL_MAX_METH: A[3] += n; A[2] += n * (s_[q] == "C" and s_[q - 1] == "T" and s_[q + 1] == "T")
    return {k: dict(held_iso=int(v[0]), held_opp=int(v[1]), held_err=(v[0] / v[1] if v[1] else None), gain_iso=int(v[2]), gain_opp=int(v[3]),
                    gain_err=(v[2] / v[3] if v[3] else None), molecules=int(v[4])) for k, v in acc.items()}

def count_pat_timing_sets(lines, sets):
    """2026-11-18 (register A8, A8L2T EXPLORATION): count_pat_timing for several timing references in ONE pass over the file.
    sets = {name: (starts, labels)}; returns {name: {early, mid, late, none: counts}} by count_pat_timing's own rules."""
    import bisect as _b
    names = {1: "early", 2: "mid", 3: "late"}
    acc = {nm: {k: [0, 0, 0, 0, 0] for k in ("early", "mid", "late", "none")} for nm in sets}
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, n = int(p[1]), p[2], int(p[3])
        s_ = [x for x in pat if x != "."]
        f = s_.count("C") / len(s_) if s_ else 0.0
        hi, hn, gi, gn = 0, 0, 0, 0
        if len(s_) >= QUAL_MIN_CALLS:
            for q in range(1, len(s_) - 1):
                if f >= QUAL_MIN_METH: hn += 1; hi += (s_[q] == "T" and s_[q - 1] == "C" and s_[q + 1] == "C")
                elif f <= QUAL_MAX_METH: gn += 1; gi += (s_[q] == "C" and s_[q - 1] == "T" and s_[q + 1] == "T")
        for nm, (st, lb) in sets.items():
            j = _b.bisect_right(st, i) - 1; A = acc[nm][names.get(lb[j] if j >= 0 else 0, "none")]
            A[0] += n * hi; A[1] += n * hn; A[2] += n * gi; A[3] += n * gn; A[4] += n
    return {nm: {k: dict(held_iso=int(v[0]), held_opp=int(v[1]), held_err=(v[0] / v[1] if v[1] else None), gain_iso=int(v[2]), gain_opp=int(v[3]),
                         gain_err=(v[2] / v[3] if v[3] else None), molecules=int(v[4])) for k, v in a.items()} for nm, a in acc.items()}

def count_pat_site_classes(lines, groups):
    """2026-10-24 (DEV-METAA-HEALTHY-01 step 3 version 3): every call at given sites, by group (groups: site index -> label, e.g. the cell's
    held and held-absent identity sites), split by the molecule's class from ALL its calls, Stage Q2's own rules: held (marked share at least
    QUAL_MIN_METH), held absent (at most QUAL_MAX_METH), loose (in between), or short (fewer than QUAL_MIN_CALLS calls; counted in the level,
    not classed). Both halves of the file are read (the level uses every molecule). Returns, per group: calls and marked calls per class, the
    site level (marked calls over all calls), each class's share of the classed calls and its own level."""
    G = {int(k): v for k, v in groups.items()}; T = {}
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, n = int(p[1]), p[2], int(p[3]); pos = [i + q for q, x in enumerate(pat) if x != "."]; s_ = [x for x in pat if x != "."]
        hit = [(G[pp], x) for pp, x in zip(pos, s_) if pp in G]
        if not hit: continue
        f = s_.count("C") / len(s_)
        k = "short" if len(s_) < QUAL_MIN_CALLS else ("held" if f >= QUAL_MIN_METH else ("absent" if f <= QUAL_MAX_METH else "loose"))
        for g, x in hit:
            a = T.setdefault(g, {c: [0, 0] for c in ("held", "absent", "loose", "short")}); a[k][0] += n; a[k][1] += n * (x == "C")
    out = {}
    for g, a in T.items():
        tot = sum(v[0] for v in a.values()); cl = sum(a[c][0] for c in ("held", "absent", "loose"))
        out[g] = dict(calls=int(tot), level=(sum(v[1] for v in a.values()) / tot if tot else None),
                      **{f"{c}_calls": int(a[c][0]) for c in a}, **{f"{c}_share": (a[c][0] / cl if cl else None) for c in ("held", "absent", "loose")},
                      **{f"{c}_level": (a[c][1] / a[c][0] if a[c][0] else None) for c in a})
    return out

# ---------------------------------------------------------------- the aligned-read reader (port of secondlab.py, plus Bismark XM)
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
def _cpg_index(seq):
    b = np.frombuffer(seq.upper().encode(), dtype=np.uint8); return np.flatnonzero((b[:-1] == ord("C")) & (b[1:] == ord("G")))
def _calls_of(r, ref, ref0, sub):
    q = r.query_sequence; out = {}; nc = [0, 0]; at = [0, 0, 0, 0]   # at: A/T mismatches, A/T read; then T->C (top) / A->G (bottom) at quality >= 20, positions read
    bq = r.query_qualities   # 2026-11-15 (PHY-091 amendment 2): tc_err, the substitution that can fake a mark, measured where no bisulfite is involved
    if q is None: return out, nc, at
    xm = r.get_tag("XM") if r.has_tag("XM") else None; xb = r.get_tag("XB") if r.has_tag("XB") else None
    if xb is None and r.has_tag("YD"): xb = {"f": "C", "r": "G"}.get(r.get_tag("YD"))   # 2026-11-14 (PHY-091): bwa-meth marks the original strand
    # with YD:Z:f (top, C read as T) or YD:Z:r (bottom), not XB; before this every bwa-meth read was skipped on the BAM route
    if xm is None and xb not in ("C", "G"): return out, nc, at
    top = (r.get_tag("XG") == "CT") if (xm is not None and r.has_tag("XG")) else (xb == "C")
    pairs = r.get_aligned_pairs(matches_only=True); L = len(pairs)
    for j, (qi, ri) in enumerate(pairs):
        if j < 3 or j >= L - 3: continue
        k = ri - ref0
        if k < 1 or k + 1 >= len(ref): continue
        rb, qb = ref[k], q[qi]
        if sub and rb in "AT":
            at[1] += 1; at[0] += qb != rb
            if (top and rb == "T") or ((not top) and rb == "A"):
                if bq is None or bq[qi] >= 20: at[3] += 1; at[2] += qb == ("C" if top else "G")
        if xm is not None:
            z = xm[qi]
            if z in "Zz": out[ri if top else ri - 1] = z == "Z"
            elif z in "XxHh": nc[1] += 1; nc[0] += z in "XH"
            continue
        if top and rb == "C":
            if ref[k + 1] == "G":
                if qb in "CT": out[ri] = qb == "C"
            elif qb in "CT": nc[1] += 1; nc[0] += qb == "C"
        elif (not top) and rb == "G":
            if ref[k - 1] == "C":
                if qb in "GA": out[ri - 1] = qb == "G"
            elif qb in "GA": nc[1] += 1; nc[0] += qb == "G"
    return out, nc, at
def _merge(a, b):
    m = dict(a)
    for p, v in b.items():
        if p in m and m[p] != v: m[p] = None
        elif p not in m: m[p] = v
    return [(p, v) for p, v in sorted(m.items()) if v is not None]
def count_bam_region(args):
    """One region of one alignment file -> partial counts. args = (bam, ref_fasta, chrom, start, end)."""
    bam, fa, chrom, s0, e0 = args
    import pysam
    B = pysam.AlignmentFile(bam, "rb"); F = pysam.FastaFile(fa)
    cp = _cpg_index(F.fetch(chrom)); ntile = len(cp) // TILE
    T = collections.defaultdict(lambda: [0, 0]); st = collections.Counter(); buf = {}; k = [0]; nh = collections.Counter()
    def done(calls):
        if not calls: return
        st["molecules"] += 1; k[0] += 1
        if k[0] % 2 == 0:
            rk = int(np.searchsorted(cp, calls[0][0]))
            if rk < len(cp) and cp[rk] == calls[0][0] and rk // TILE < ntile:
                a = T[rk // TILE]; a[0] += sum(v for _, v in calls); a[1] += len(calls)
        else:
            n = len(calls); mm = sum(v for _, v in calls)
            if n >= QUAL_MIN_CALLS and mm >= QUAL_MIN_METH * n:
                nh[min(n, 200)] += 1   # calls per QUALIFYING molecule (stage TL's response curve). Until 2026-10-18 every molecule was counted here,
                                       # including unmethylated ones that never qualify, which biased the curve (LESSONS C23, DEV-CFDNA-SHORT-01)
                st["qualifying"] += 1; st["e_opp"] += n - 2
                st["e_iso"] += sum(1 for i in range(1, n - 1) if (not calls[i][1]) and calls[i - 1][1] and calls[i + 1][1])
            elif n >= QUAL_MIN_CALLS and mm <= QUAL_MAX_METH * n:   # 2026-10-24: the gain side
                st["g_opp"] += n - 2; st["g_iso"] += sum(1 for i in range(1, n - 1) if calls[i][1] and (not calls[i - 1][1]) and (not calls[i + 1][1]))
    for r in B.fetch(chrom, s0, e0):
        if r.reference_start < s0 or r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.mapping_quality < 10: continue
        st["reads"] += 1
        ref0 = r.reference_start - 1; ref = F.fetch(chrom, max(ref0, 0), r.reference_end + 1).upper()
        if ref0 < 0: ref = "N" + ref
        c, n1, a1 = _calls_of(r, ref, ref0, st["reads"] % 20 == 0)
        st["nc_m"] += n1[0]; st["nc_t"] += n1[1]; st["at_mm"] += a1[0]; st["at_n"] += a1[1]; st["tc_m"] += a1[2]; st["tc_n"] += a1[3]
        if r.is_paired and not r.mate_is_unmapped and r.next_reference_name == chrom and r.next_reference_start >= s0:
            if r.query_name in buf: done(_merge(buf.pop(r.query_name), c)); continue
            if r.next_reference_start >= r.reference_start and r.next_reference_start < e0: buf[r.query_name] = c; continue
        done(sorted(c.items()))
    for c in buf.values(): done(sorted(c.items()))
    return dict(chrom=chrom, tiles={int(t): v for t, v in T.items()}, n_hist={int(a): int(b) for a, b in nh.items()}, **{x: int(st[x]) for x in ("e_iso", "e_opp", "g_iso", "g_opp", "molecules", "qualifying", "reads", "nc_m", "nc_t", "at_mm", "at_n", "tc_m", "tc_n")})
def combine_bam(parts, assembly):
    T = {}; s = collections.Counter()
    for p in parts:
        for t, v in p["tiles"].items():
            a = T.setdefault((p["chrom"], int(t)), [0, 0]); a[0] += v[0]; a[1] += v[1]
        for x in ("e_iso", "e_opp", "g_iso", "g_opp", "molecules", "qualifying", "reads", "nc_m", "nc_t", "at_mm", "at_n", "tc_m", "tc_n"): s[x] += p.get(x, 0)
    return _finish(T, s["e_iso"], s["e_opp"], g_iso=s["g_iso"], g_opp=s["g_opp"], extra=dict(reader="aligned reads", assembly=assembly, sub_err=s["at_mm"] / max(s["at_n"], 1),
                   tc_err=(s["tc_m"] / s["tc_n"]) if s["tc_n"] else None,
                   conv_fail=s["nc_m"] / max(s["nc_t"], 1), molecules=int(s["molecules"]), qualifying=int(s["qualifying"]), reads=int(s["reads"])))
LAMBDA_CONTIGS = ("NC_001416.1", "lambda", "J02459.1", "chrL", "Lambda_NEB")
def lambda_meter(bam, fa):
    """2026-11-15 (PHY-091 amendment 3): the meter's conversion failure read on the unmethylated lambda spike-in, where no cytosine is methylated,
    so every C read as C (CpG and non-CpG alike) is the meter's false mark; unlike conv_fail at genomic non-CpG sites it carries no real CpH
    methylation (neurons, stem and progenitor cells). Same read rules and end skip as the genomic count. Returns None when the reference has no
    lambda contig or no lambda reads."""
    import pysam
    F = pysam.FastaFile(fa); B = pysam.AlignmentFile(bam, "rb")
    ctg = next((c for c in LAMBDA_CONTIGS if c in set(F.references) and c in set(B.references)), None)
    if ctg is None: return None
    m = t = reads = 0
    for r in B.fetch(ctg):
        if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.mapping_quality < 10: continue
        if r.query_alignment_length < 50: continue   # guard: short partial alignments of genomic reads onto the small lambda genome
        reads += 1; ref0 = r.reference_start - 1; ref = F.fetch(ctg, max(ref0, 0), r.reference_end + 1).upper()
        if ref0 < 0: ref = "N" + ref
        c, n1, _a = _calls_of(r, ref, ref0, False)
        m += n1[0] + sum(1 for v in c.values() if v); t += n1[1] + len(c)
    return dict(contig=ctg, reads=reads, cytosines=t, conv_fail_lambda=(m / t) if t else None)

def count_bam(bam, fa, workers, assembly, chroms=AUTOSOMES, span=10_000_000):
    import pysam, multiprocessing as mp
    F = pysam.FastaFile(fa); jobs = [(bam, fa, c, s, min(F.get_reference_length(c), s + span)) for c in chroms for s in range(0, F.get_reference_length(c), span)]
    with mp.get_context("fork").Pool(workers) as P: parts = P.map(count_bam_region, jobs, chunksize=1)
    return combine_bam(parts, assembly)

# ---------------------------------------------------------------- the line
def build_line(per_sample):
    """per_sample: DataFrame with cell, loose_share, held_err, held_opp (RAW counter output). Per cell: median loose share, opportunity-weighted
    held error; Theil-Sen line across cells (as opensea_line.py, without its scale factor)."""
    from scipy.stats import theilslopes
    g = per_sample.dropna(subset=["loose_share", "held_err"]).groupby("cell")
    eps = pd.Series({c: (x.held_err * x.held_opp).sum() / x.held_opp.sum() for c, x in g}).rename_axis("cell")   # same arithmetic as before, on any pandas (requirements pin 1.5.3; the clean room found include_groups needs 2.2, 2026-10-16)
    C = pd.DataFrame({"L": g["loose_share"].median(), "eps": eps, "n": g.size()})
    s, i, _, _ = theilslopes(C.eps.values, C.L.values); res = C.eps.values - (i + s * C.L.values)
    return dict(axis="raw counter held error (no scale factor)", firm=float(i), slope=float(s), cells=int(len(C)), samples=int(C.n.sum()),
                residual_abs_median=float(np.median(abs(res))), within_0_003=int((abs(res) <= 0.003).sum()), cut=CUT, tile_cpgs=TILE), C.reset_index()
LINE_DEFAULT = 1   # the commissioned line (COMMISSIONING_NOTE_IAMA.md); a new line becomes default only by changing this, with a new rehearsal
def line(version=None):
    fs = sorted(glob.glob(os.path.join(LINE_DIR, "selfref_line_v*.json")))
    if not fs: raise RuntimeError("no self-reference line in the chain yet (Runtime Matrices/IAM_A_SelfRef): build it with build_line() first")
    f = [x for x in fs if x.endswith(f"_v{version or LINE_DEFAULT}.json")][0]; J = json.load(open(f))   # pinned (overhaul E1): never the newest file by default
    if payload_sha(J) != J["chain_stamp"]["payload_sha256"]: raise RuntimeError(f"{os.path.basename(f)} has been edited after the chain wrote it")
    return J
def predict(loose_share, version=None):
    J = line(version); return J["firm"] + J["slope"] * float(loose_share)
def residual(rec, version=None):
    """rec: a count from count_pat / count_bam (RAW). Returns the self-reference reading against the chain's line."""
    J = line(version); p = J["firm"] + J["slope"] * rec["loose_share"]
    return dict(loose_share=rec["loose_share"], held_err=rec["held_err"], predicted=p, residual=rec["held_err"] - p,
                line_version=J["version"], axis=J["axis"])

# ---- the derived line (2026-11-16, register A4/A5/A6, F033): read beside the measured line on every sample
def derived_line():
    f = os.path.join(LINE_DIR, "derived_line_v1.json")
    if not os.path.exists(f): return None
    J = json.load(open(f, encoding="utf-8"))
    if payload_sha(J) != J["chain_stamp"]["payload_sha256"]: raise RuntimeError("derived_line_v1.json has been edited after the chain wrote it")
    return J
def derived_reading(rec):
    """A on the derived line: held error / (derived intercept at the sample's own coupling + measured slope x loose share). The intercept is
    the held error from M alone through this counter (forward table); never extrapolated beyond the table. Returns {} if no derived line."""
    J = derived_line()
    if J is None: return {}
    c = [float(x[0]) for x in J["firm_by_coupling"]]; v = [float(x[1]) for x in J["firm_by_coupling"]]; k = rec.get("coupling")
    if k is None: return dict(A_derived=None, derived_note="no coupling in this count")
    if not (c[0] <= float(k) <= c[-1]): return dict(A_derived=None, derived_note=f"coupling {float(k):.3f} outside the derived table ({c[0]:.3f}-{c[-1]:.3f}); not extrapolated")
    f = float(np.interp(float(k), c, v)); p = f + J["slope"] * float(rec["loose_share"])
    ad = rec["held_err"] / p
    out = dict(A_derived=ad, predicted_derived=p, firm_derived=f, derived_line="derived_line_v1 (intercept from M alone through the counter; slope measured)")
    fb = os.path.join(LINE_DIR, "band_v2.json")
    if os.path.exists(fb):
        B2 = json.load(open(fb, encoding="utf-8"))
        if payload_sha(B2) != B2["chain_stamp"]["payload_sha256"]: raise RuntimeError("band_v2.json has been edited after the chain wrote it")
        out.update(state_derived="Normal" if B2["lo"] <= ad <= B2["hi"] else ("above Normal" if ad > B2["hi"] else "below Normal"),
                   band_derived=dict(lo=B2["lo"], hi=B2["hi"], version=2, status="in commissioning"))
    return out

# ---- IAM-A at one stated CpG-density mix (edit 341, 2026-12-04; F388, F424, F441), development: read beside A, never instead of it
STANDARD_DENSITY_MIX = dict(version=1, edges=list(DENSITY_EDGES), share=[0.0082, 0.0792, 0.1633, 0.1952, 0.1764, 0.2248, 0.0944, 0.0524, 0.0061],
    source="mean share of held-error opportunities per molecule CpG-density bin over 55 IAM Sequencing Atlas libraries (GSE186458) read on main 8ba41a9b, each weighted equally")
DENSITY_MIN_COVER = 0.95   # the bins the sample has opportunities in must carry at least this share of the standard mix, or it is not read
def density_standardized(rec, version=None):
    """Held error reweighted to STANDARD_DENSITY_MIX from the count's held_by_density (only present when the read was made with positions):
    sum over bins of share x (losses / opportunities), over the bins the sample covers, divided by their share. A_std = that held error over the
    measured line's prediction at the sample's own loose share; A_derived_std the same on the derived line. Returns {} without held_by_density."""
    H = rec.get("held_by_density")
    if not H: return {}
    W = STANDARD_DENSITY_MIX["share"]; E = STANDARD_DENSITY_MIX["edges"]; num = 0.0; den = 0.0; var = 0.0; used = []
    for b in range(len(W)):
        v = H.get(f"{E[b]}-{E[b + 1]}")
        if not v or not v[1]: continue
        r = v[0] / v[1]; num += W[b] * r; den += W[b]; var += W[b] ** 2 * r / v[1]; used.append(b)
    out = dict(mix_version=STANDARD_DENSITY_MIX["version"], mix_source=STANDARD_DENSITY_MIX["source"], cover=round(den, 4), bins_used=used,
               status="DEVELOPMENT (edit 341): read beside A, not instead of it")
    if den < DENSITY_MIN_COVER:
        out["note"] = f"the sample's density bins cover {den:.3f} of the standard mix (below {DENSITY_MIN_COVER}): not read"; return out
    he = num / den; se = var ** 0.5 / den; p = residual(rec, version)["predicted"]
    out.update(held_err_std=he, held_err_std_counting=se, held_err_raw=rec["held_err"], std_over_raw=he / rec["held_err"] if rec["held_err"] else None, A_std=he / p)
    d = derived_reading(dict(rec, held_err=he))
    if d.get("A_derived") is not None: out["A_derived_std"] = d["A_derived"]
    elif d.get("derived_note"): out["derived_note"] = d["derived_note"]
    return out

# ---- sample-shape check (COM-IAMA-053; author: "Seal as drafted", 2026-10-15) --------------------------------------------------------------
# A sample is read only if its tile 10th percentile is no more than MARGIN below the lowest healthy sample of its own cell type. MARGIN is the
# 90th percentile, over cell types with at least 2 healthy samples, of the within-type spread (max - min) of the tile 10th percentile; it is
# computed from the reference, never typed. A cell type with no healthy reference is not read.
SHAPE_Q = 0.90
def build_shape_reference(records):
    """records: chain counts (count_pat/count_bam output with cell and tile_p10). Returns the reference dict (write it with write_json)."""
    G = {}
    for r in records:
        if r.get("tile_p10") is not None: G.setdefault(r["cell"], []).append(float(r["tile_p10"]))
    spread = [max(v) - min(v) for v in G.values() if len(v) >= 2]
    return dict(kind="IAM-A sample-shape reference", margin=float(np.quantile(spread, SHAPE_Q)), margin_basis=f"{SHAPE_Q:.0%} quantile of within-type spread of tile_p10 over {len(spread)} cell types",
                cells={c: dict(min_p10=min(v), n=len(v)) for c, v in sorted(G.items())}, samples=int(sum(len(v) for v in G.values())))
SHAPE_DEFAULT = 1   # the commissioned shape reference; v2 (granulocytes, megakaryocytes) becomes default only with a rehearsal
SHAPE_FALLBACK = 2   # edit 303: v1 plus the atlas granulocytes (edit 302), used only for types v1 does not hold
def shape_reference(version=None):
    fs = sorted(glob.glob(os.path.join(LINE_DIR, "shape_reference_v*.json")))
    if not fs: raise RuntimeError("no shape reference in the chain yet: build it with build_shape_reference()")
    f = [x for x in fs if x.endswith(f"_v{version or SHAPE_DEFAULT}.json")][0]; J = json.load(open(f))   # pinned (overhaul E1): never the newest file by default
    if payload_sha(J) != J["chain_stamp"]["payload_sha256"]: raise RuntimeError(f"{os.path.basename(f)} has been edited after the chain wrote it")
    return J
def shape_check(rec, cell, version=None, ref=None):
    """Returns dict(read=bool, reason, ...). ref: a reference dict (for tests); else the chain's stored reference."""
    J = ref if ref is not None else shape_reference(version); c = J["cells"].get(cell); _ver = J.get("version")
    if c is None and ref is None and version is None:   # edit 303: a type v1 does not hold (granulocytes) is read against v2; v1's types stay on v1
        try:
            J2 = shape_reference(SHAPE_FALLBACK); c2 = J2["cells"].get(cell)
            if c2 is not None: J, c, _ver = J2, c2, J2.get("version")
        except (IndexError, RuntimeError): pass
    if c is None: return dict(read=False, reason=f"not read: no healthy reference of this type ({cell})", cell=cell)
    lo = c["min_p10"] - J["margin"]; p = rec.get("tile_p10")
    if p is None: return dict(read=False, reason="not read: no tile shape in this count", cell=cell)
    ok = p >= lo
    return dict(read=bool(ok), cell=cell, tile_p10=p, healthy_min_p10=c["min_p10"], margin=J["margin"], limit=lo, healthy_n=c["n"], shape_reference_version=_ver,
                reason="read" if ok else f"not read: its lowest tenth of tiles reads {p:.3f}, below its healthy type's limit {lo:.3f} (sample shape outside healthy)")   # 2026-10-25: plain words; the report may not print "percentile"

# ---------------------------------------------------------------- the reading and its healthy band (COM-IAMA-054, sealed by the author 2026-10-16)
def reading(rec, version=None):
    """IAM-A self-reference reading: A = measured held error / what the sample's own loose share predicts on the line. 1 = on the healthy
    line; above 1 = more holes than its own line predicts (right on the gauge)."""
    q = residual(rec, version); return dict(A=rec["held_err"] / q["predicted"], **q)
def build_band(healthy, version=None):
    """healthy: counts of healthy samples from every laboratory, each already through the shape check (a refused sample is not passed in).
    Band = 2.5th to 97.5th percentile of their readings, pooled (sealed 2026-10-16: 'Seal as drafted'). Returns the band with its counts."""
    a = np.array([reading(o, version)["A"] for o in healthy], dtype=float); labs = collections.Counter(o.get("lab", "unknown") for o in healthy)
    return dict(lo=float(np.percentile(a, 2.5)), hi=float(np.percentile(a, 97.5)), median=float(np.median(a)), n=int(len(a)), labs=dict(labs),
                rule="2.5th to 97.5th percentile of pooled healthy readings, A = held error / line prediction (COM-IAMA-054)", line_version=version or line()["version"])

# ---------------------------------------------------------------- the grand sealed test (COM-IAMA-052), drafted 2026-10-16
GRAND_SHARE = 0.75; GRAND_MIN_READ = 8
CD8_SHAPE_TYPE = {"naive": "naive cd8 t cells", "tem": "effector memory cd8 t cells", "tcm": "cd8 t cells", "tscm": "cd8 t cells"}
def band(version=1):
    J = json.load(open(os.path.join(LINE_DIR, f"band_v{version}.json"), encoding="utf-8")); assert payload_sha(J) == J["chain_stamp"]["payload_sha256"]; return J
IAMA_COMMISSIONING = {"status": "COMMISSIONED", "date": "2026-10-17", "record": "Biological_Physics/MethylPhys/doors/COMMISSIONING_NOTE_IAMA.md",
    "specimens": ["healthy blood CD8 T cells"], "chemistry": ["whole-genome bisulfite"], "band": [0.7787, 1.0551],
    "files": {"selfref_line_v1.json": "4a61d83585178fe1914b8985ab252eb6e7d4cde2b766dca7b041198c66273cef", "band_v1.json": "2ea104136c0169407aec899908c8bec473e547d87a3c9bb93e074bd473b7979f", "shape_reference_v1.json": "3d5b32c4e42ffb1f033888c8c86a004cd9ce3eb647f25f5e20437499d56d0957"}}
def commissioned_files_ok():
    """True when the line, band and shape reference the chain loads are byte-for-byte the files IAM-A was commissioned on (payload checksums in
    IAMA_COMMISSIONING['files']); otherwise (False, which file differs). The commissioned label is given only when this is True."""
    bad = []
    for f, h in IAMA_COMMISSIONING["files"].items():
        J = json.load(open(os.path.join(LINE_DIR, f), encoding="utf-8"))
        if payload_sha(J) != h: bad.append(f)
    return (not bad, bad)
def grand_verdict(records, version=1, B=None, ref=None):
    """records: [(count, shape type)] for each healthy sample. Each is shape-checked first (refused = listed, not counted); each read sample's
    reading A must lie inside IAM-A's band v1. MET if at least GRAND_SHARE of the read samples are inside and at least GRAND_MIN_READ were read;
    NOT ASSESSED if fewer were read."""
    B = B or band(version); rows = []
    for rec, typ in records:
        s = shape_check(rec, typ, ref=ref); r = dict(sample=rec.get("sample") or rec.get("run"), shape_type=typ, shape=s["reason"], read=s["read"])
        if s["read"]: A = reading(rec)["A"]; r.update(A=A, inside=bool(B["lo"] <= A <= B["hi"]))
        rows.append(r)
    n = sum(r["read"] for r in rows); k = sum(r.get("inside", False) for r in rows)
    v = "NOT ASSESSED" if n < GRAND_MIN_READ else ("MET" if k >= GRAND_SHARE * n else "NOT MET")
    return dict(verdict=v, read=n, inside=k, of=len(rows), band=dict(lo=B["lo"], hi=B["hi"]), rows=rows)
