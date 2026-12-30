"""Planted checks for rows A03 (coverage per chromosome), A10 (split-half agreement), B09 (declared cell against the Deconvolver), C17 (late
against early replication), G08 and G09 (place names and array-blind places), 2026-12-12. Bars written first: register 'ROW CHECKS 2 plan'.
Run alone: python3 wire_checks_rows2.py W_COVERAGE"""
import json, math, os, sys, tempfile
import numpy as np

R = 16
T975 = 2.131


def W_COVERAGE():
    """A03. On IAM-Atlas v2.1's own site key: (a) a value at every site: OK; (b) 10 % of sites at random: OK; (c) chromosomes 1-8 only:
    REFUSED with chromosomes 9-22 named short."""
    import pandas as pd, stage_seq_values as SV
    key = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "atlas", "v2.1", "sites_sequencing_key.parquet")
    K = pd.read_parquet(key, columns=["probe", "chrom_hg19"]).drop_duplicates("probe")
    full = pd.Series(0.5, index=K.probe.values)
    rng = np.random.default_rng(3); thin = full[rng.random(len(full)) < 0.10]
    part = full[K.chrom_hg19.isin([f"chr{i}" for i in range(1, 9)]).values]
    a, b, c = SV.genome_coverage(full), SV.genome_coverage(thin), SV.genome_coverage(part)
    short = set(c.get("short") or [])
    want = {f"chr{i}" for i in range(9, 23)}
    ok = a["status"] == "OK" and b["status"] == "OK" and c["status"] == "REFUSED" and want <= set(map(str, short))
    return ok, dict(full=a["status"], thin=b["status"], partial=c["status"], partial_short=sorted(map(str, short))[:22])


def _sphere(seed, shift_b=0.0):
    """W3's synthetic atlas (3 cells, 6,000 CpGs, 50-CpG pixels) and a sample at the mixture's law level; half b (even lines) optionally drawn
    at levels shifted per pixel by Normal(0, shift_b). Returns the Law Sphere's whole-sample record."""
    import pandas as pd, hashlib, stage_law_sphere as LS, stage_law_constants as LC
    rng = np.random.default_rng(seed); N, B = 6000, 50; nU = N // B; cells = ["b cells", "monocytes", "neutrophils"]; sh = {"B cells": 0.2, "Monocytes": 0.3, "neutrophils": 0.5}
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    cls_u = rng.choice([1, 2, 3], size=(3, nU), p=[0.6, 0.3, 0.1])
    lvl_u = np.where(cls_u == 1, 1 - rng.uniform(0.03, 0.06, (3, nU)), np.where(cls_u == 2, rng.uniform(0.01, 0.04, (3, nU)), rng.uniform(0.3, 0.7, (3, nU))))
    cls = np.repeat(cls_u, B, 1); lvl = np.repeat(lvl_u, B, 1); cpg = np.arange(1, N + 1); base = dict(cpg=cpg, pos=cpg * 9)
    nn = np.full((3, N), 30.0); mm = np.round(nn * lvl)
    for name, arr in (("law_level", lvl), ("cls", cls), ("m", mm), ("n", nn)):
        os.makedirs(f"{d}/tier1/{name}"); pd.DataFrame(dict(base, **{c: arr[j] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{name}/{name}_chr1.parquet")
    os.makedirs(f"{d}/tier1/sites"); pd.DataFrame(dict(base, territory=np.repeat(np.arange(nU) % 4, B).astype(np.int8))).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q, d), bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    lvq = lvl.copy(); hm = cls == 1; lvq[hm] = 1 - np.clip(LC.EPS_LAB(1 - lvl[hm]), 0.0, 1.0)
    w = np.array([0.2, 0.3, 0.5]); e_a = w @ lvq
    e_b = np.clip(e_a + np.repeat(rng.normal(0, shift_b, nU), B) if shift_b else e_a, 0.0, 1.0)
    lines = []
    for k in range(N * 40 // 8):
        e_true = e_b if k % 2 == 0 else e_a
        i = int(rng.integers(1, N - 8)); pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(8), e_true[i - 1:i + 7])); lines.append(f"chr1\t{i}\t{pat}\t1")
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap)
    X = LS.expect_v3(Cc, umap, sh, r=d, mols=LS.held_molecules(lines))
    rec, _ = LS.reading_v3(C, X)
    return rec["whole"]


def W_HALVES(seeds=12):
    """A10. (a) both halves at the same levels: over SEEDS independent syntheses the mean halves reading meets 1 within 2 measured standard
    errors of the mean (the agreed bar, k = 2; one synthesis alone misses a 2-sigma bar about one time in twenty by construction, as seed 5 did);
    (b) half b's levels shifted per pixel by Normal(0, 0.03): halves above 1 by more than 2 sqrt(1 / (2U))."""
    hs = [_sphere(s).get("halves") for s in range(1, seeds + 1)]; ua = _sphere(1).get("halves_units") or 0
    Bw = _sphere(105, shift_b=0.03); hb, ub = Bw.get("halves"), Bw.get("halves_units") or 0
    ok_a = all(h is not None for h in hs)
    m = float(np.mean(hs)) if ok_a else float("nan"); sem = float(np.std(hs, ddof=1) / math.sqrt(len(hs))) if ok_a else float("nan")
    bar_b = 2 * math.sqrt(1 / (2 * max(ub, 1)))
    ok = ok_a and abs(m - 1) <= 2 * sem and hb is not None and hb - 1 > bar_b
    return ok, dict(at_law_mean=round(m, 4), at_law_sem=round(sem, 4), seeds=seeds, units=ua, planted=hb, planted_units=ub, planted_bar=round(bar_b, 4))

def W_LABEL():
    """B09. stage_0_intake.label_check: (a) claimed cell first: agrees True; (b) another cell first: agrees False, the note names both;
    (c) no Deconvolver result: agrees None; (d) a specimen naming no single cell: agrees None."""
    import stage_0_intake as S0
    cells = [c for c in S0.atlas_cells() if c != "neutrophils"]
    spec, claimed = None, None
    for c in cells:
        for w in S0.ATLAS_CELL_WORDS:
            if S0.atlas_cell_of(w + c) == c: spec, claimed = w + c, c; break
        if spec: break
    if spec is None: return False, dict(error="no specimen wording maps to an atlas cell")
    other = next(c for c in cells if c != claimed)
    sh = lambda rows: {"cells": [dict(cell=c, share=s) for c, s in rows]}
    a = S0.label_check(spec, sh([(claimed, 0.7), (other, 0.3)])); b = S0.label_check(spec, sh([(other, 0.8), (claimed, 0.2)]))
    c_ = S0.label_check(spec, None); d = S0.label_check("plasma", sh([(other, 0.8), (claimed, 0.2)]))
    ok = (a["agrees"] is True and a["claimed_share"] == 0.7 and b["agrees"] is False and other in b["note"] and claimed in b["note"]
          and c_["agrees"] is None and d["agrees"] is None)
    return ok, dict(specimen=spec, claimed=claimed, other=other, a=a["agrees"], b=b["agrees"], b_note=b["note"][:160], c=c_["agrees"], d=d["agrees"])


def W_TIMING(seed0=1):
    """C17. stage_q2_selfref.count_pat_timing: early, mid and late thirds at per-call loss 0.03, 0.045, 0.06: (a) each third's held_err meets
    its exact expectation under the qualifying rule; (b) late above early by more than t x the combined SE."""
    import stage_q2_selfref as Q2, wire_checks_counter as WC
    RT = 200   # 200 replicate sets (the diagnosis of 12-25: 16 sets left each third's mean too coarse to judge against its exact value; the counter is unbiased over 200)
    TT = 1.97  # two-sided 97.5 % point of t with 199 degrees of freedom
    q = {"early": 0.03, "mid": 0.045, "late": 0.06}; starts, labels, span = [1, 20001, 40001], [1, 2, 3], 20000
    res = {k: [] for k in q}
    for s in range(seed0, seed0 + RT):
        g = np.random.default_rng(s); lines = []
        for j, k in enumerate(("early", "mid", "late")):
            lines += WC._lines(g, 8000, (lambda qq: (lambda L: np.full(L, qq)))(q[k]), start0=starts[j], span=span)
        g.shuffle(lines); r = Q2.count_pat_timing(lines, starts, labels)
        for k in q: res[k].append(r[k]["held_err"])
    out, ok = {}, True
    for k in q:
        m, se = float(np.mean(res[k])), float(np.std(res[k], ddof=1) / math.sqrt(RT)); ex = WC._iso_rate_exact(q[k])
        out[k] = dict(mean=round(m, 6), se=round(se, 6), exact=round(ex, 6)); ok &= abs(m - ex) <= TT * se
    ok &= (out["late"]["mean"] - out["early"]["mean"]) > TT * math.hypot(out["late"]["se"], out["early"]["se"])
    return bool(ok), dict(out, replicates=RT)


def W_NAMES_BLIND():
    """G08, G09. stage_where.name on a constructed positions table (units 1-10; units 3 and 7 with no array probe): (a) every called place in the
    table gets exactly its planted fields; (b) array_blind_called equals the planted count, losses and gains separately; (c) a called place
    absent from the table gets no name and is not counted."""
    import pandas as pd, stage_where as SW
    INT = {"unit", "start", "end", "cpgs", "array_probes", "tss_distance_refseq"}
    rows = []
    for u in range(1, 11):
        r = {c: (u * 100 if c in ("start",) else u * 100 + 99 if c == "end" else 0 if (c == "array_probes" and u in (3, 7)) else 2 if c == "array_probes" else u if c in INT else f"{c}_{u}") for c in SW.NAME_COLS}
        r["unit"] = u; rows.append(r)
    d = tempfile.mkdtemp(); pd.DataFrame(rows).to_parquet(os.path.join(d, SW.POSITIONS))
    keep = SW.REF_DIR; SW.REF_DIR = d
    try:
        out = SW.name({"loss": {"places": [dict(unit=1), dict(unit=3), dict(unit=5), dict(unit=11)]}, "gain": {"places": [dict(unit=7), dict(unit=8)]}})
    finally:
        SW.REF_DIR = keep
    L, G = out["loss"]["places"], out["gain"]["places"]
    named = all(p.get("nearest_gene_refseq") == f"nearest_gene_refseq_{p['unit']}" and p.get("chr") == f"chr_{p['unit']}" for p in L + G if p["unit"] <= 10)
    missing_ok = "nearest_gene_refseq" not in L[3] and "array_visible" not in L[3]
    vis = [p.get("array_visible") for p in L[:3]] == [True, False, True] and [p.get("array_visible") for p in G] == [False, True]
    ok = named and missing_ok and vis and out["loss"]["array_blind_called"] == 1 and out["gain"]["array_blind_called"] == 1
    return ok, dict(named=named, absent_place_unnamed=missing_ok, visible_flags=vis, loss_blind=out["loss"]["array_blind_called"], gain_blind=out["gain"]["array_blind_called"])


CHECKS = dict(W_COVERAGE=W_COVERAGE, W_HALVES=W_HALVES, W_LABEL=W_LABEL, W_TIMING=W_TIMING, W_NAMES_BLIND=W_NAMES_BLIND)

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for k in (sys.argv[1:] or list(CHECKS)):
        ok, info = CHECKS[k]()
        print(("PASS " if ok else "FAIL ") + k + " " + json.dumps(info, default=str))
