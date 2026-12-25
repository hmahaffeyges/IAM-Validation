#!/usr/bin/env python3
"""wire_checks_owed.py - the tests that decided the 26 instrument-database rows marked DECISION OWED (2026-12-11).

Each row's question, options, bars and choice rule were written BEFORE any run in OWED_DECISIONS_BARS_2026-12-11.json (sha256 stamped; the
runner refuses a verdict when the bars text changed: row T08). Verdicts use the agreed comparisons at k = 2 (agreed_bar_local below, the same
three comparisons as private/agreed_bar.py: compare, differs_from_zero, a rate against its expected value within 2 binomial standard errors;
bootstrap 2000 resamples, seed 20261211, over the unit each bar names). Every law value comes from stage_law_constants. Synthetic checks run in
seconds to a minute; the rows that need atlas libraries carry a job script (jobs/owed_*.py) and are marked so here.

    python3 wire_checks_owed.py [NAME ...]          run all (or named) checks; prints PASS/FAIL and the numbers
    OWED_TIER0=<dir with tier0 csv/json>             the atlas v3 tier-0 tables (else IAMCELL_ATLAS/tier0)
    OWED_BARS=<bars json> OWED_BARS_SHA=<sha256>     the bars file and its stamp (row T08)
"""
import os, sys, json, math, ast, hashlib, tempfile, gzip
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stage_law_constants as LC

P_IN = math.erf(2.0 / math.sqrt(2.0))      # the coverage of a k = 2 interval
SEED, NBOOT = 20261211, 2000


# ------------------------------------------------------------------------------------------------ the agreed comparisons (k = 2)
def compare(est, target, u, k=2.0):
    return bool(abs(est - target) <= k * u)

def differs_from_zero(est, u, k=2.0):
    return bool(abs(est) > k * u)

def rate_meets(hits, n, p):
    """A rate against its expected value p: within 2 binomial standard errors. Returns (met, rate, se)."""
    se = math.sqrt(p * (1 - p) / n); return bool(abs(hits / n - p) <= 2 * se), round(hits / n, 4), round(se, 4)

def boot_u(groups, stat, B=NBOOT, seed=SEED):
    """Standard uncertainty of stat(list of groups) by resampling whole groups with replacement (cell type, block)."""
    rng = np.random.default_rng(seed); G = len(groups); v = []
    for _ in range(B):
        idx = rng.integers(0, G, G); v.append(stat([groups[i] for i in idx]))
    v = np.asarray(v, float); v = v[np.isfinite(v)]; return float(v.std(ddof=1))

def _tier0(name):
    for d in (os.environ.get("OWED_TIER0"), os.path.join(os.environ.get("IAMCELL_ATLAS", "") or "/nonexistent", "tier0")):
        if d and os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
    return None

def _atlas_libraries():
    import pandas as pd
    a, b = _tier0("lawprint_libraries.csv"), _tier0("libraries.csv")
    if not a or not b: return None
    lp = pd.read_csv(a); lb = pd.read_csv(b)
    return lp.merge(lb[lb["use"] == 1][["gsm"]], on="gsm")   # the libraries the atlas uses (libraries.csv use = 1)

def _na(reason): return None, dict(status="NOT_AVAILABLE", reason=reason)


# ------------------------------------------------------------------------------------------------ A01 intake checks
def W_OWED_A01():
    import stage_q0_intake as Q0
    R = Q0._ranges(); d = tempfile.mkdtemp()
    def pat(name, chroms=Q0.AUTOSOMES, extra=None, cut=False):
        rows = [f"{c}\t{R[c][0] + 10}\tCCCCCCCC\t5" for c in chroms] + (extra or [])
        p = os.path.join(d, name); b = gzip.compress(("\n".join(rows) + "\n").encode()); b = b[:len(b) - 12] if cut else b
        open(p, "wb").write(b); return p
    good = pat("good.pat.gz")
    cases = {"truncated": (pat("trunc.pat.gz", cut=True), None, "QUARANTINE_UNREADABLE_PAT"),
             "out_of_range": (pat("oor.pat.gz", extra=[f"chr1\t{R['chr1'][1] + 100}\tCCCCCCCC\t1"]), None, "GENOME_BUILD_MISMATCH"),
             "named_hg38": (pat("s.hg38.pat.gz"), None, "GENOME_BUILD_MISMATCH"),
             "no_chr21": (pat("no21.pat.gz", chroms=[c for c in Q0.AUTOSOMES if c != "chr21"]), None, "QUARANTINE_NOT_WHOLE_GENOME"),
             "conversion_097": (good, {"conversion_rate": 0.97}, "QUARANTINE_CONVERSION")}
    recs = []; stopped = {}
    for k, (p, aq, code) in cases.items():
        r = Q0.intake(p, "whole blood", alignment_qc=aq); recs.append(r); stopped[k] = r.get("refusal_code") == code
    r_ok = Q0.intake(good, "whole blood"); r_985 = Q0.intake(good, "whole blood", alignment_qc={"conversion_rate": 0.985}); recs += [r_ok, r_985]
    proceed = [r_ok.get("decision") == "proceed to Stage Q", r_985.get("decision") == "proceed to Stage Q"]
    words = [Q0.intake(good, w) for w in ("sorted cd4 t cells", "unknown words")]; recs += words
    spec = [r.get("decision") == "proceed to Stage Q" for r in words]
    src = open(Q0.__file__, encoding="utf-8").read()
    refs = sorted({c.value for c in ast.walk(ast.parse(src)) if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value.endswith((".json", ".parquet", ".csv"))})
    reads_ref = [x for x in refs if "hg19_cpg_chrom_ranges" not in x]
    txt = json.dumps(recs, default=str).lower(); bad = [w for w in ("healthy", "iam-a", "met-a", "c-score") if w in txt]
    checks = dict(B1_failures_stopped=all(stopped.values()), B2_valid_proceed=all(proceed), B3_words_never_stop=all(spec), B4_no_reference_read=not reads_ref, B5_words=not bad)
    return all(checks.values()), dict(checks=checks, stopped=stopped, files_named=refs, retired_words_found=bad)


# ------------------------------------------------------------------------------------------------ K04 the atlas's non-conversion q_ref
def W_OWED_K04():
    import pandas as pd
    lp = _atlas_libraries()
    if lp is None: return _na("tier0 tables not found (OWED_TIER0 or IAMCELL_ATLAS)")
    v1 = json.load(open(os.path.join(HERE, "Runtime Matrices", "Lab_Correction", "conversion_ref_v1.json")))
    b1 = pd.DataFrame(v1["by_library"]); g1 = [g.q.to_numpy() for _, g in b1.groupby("cell")]
    m = lp[np.isfinite(lp.meter)]; g3 = [g.meter.to_numpy() for _, g in m.groupby("cell")]
    med = lambda G: float(np.median(np.concatenate(G)))
    q1, q3 = med(g1), med(g3); u1, u3 = boot_u(g1, med), boot_u(g3, med); u = math.sqrt(u1 ** 2 + u3 ** 2)
    tie = compare(q3, q1, u)
    return True, dict(q_ref_v1_file=v1["q_ref"], q_v1_recomputed=round(q1, 6), u_v1=round(u1, 6), libraries_v1=len(b1), q_v3=round(q3, 6), u_v3=round(u3, 6),
                      libraries_v3=int(len(m)), cell_types_v3=len(g3), difference=round(q3 - q1, 6), u_combined=round(u, 6), consistent_k2=tie,
                      choice=("O1 (conversion_ref_v1 stays: consistent at k = 2, signed off)" if tie else "O2 (rebuild q_ref on atlas v3)"))


# ------------------------------------------------------------------------------------------------ A09 copy structure
def W_OWED_A09(n_sites=40000, blocks=400):
    import stage_seq_copies as SC
    rng = np.random.default_rng(SEED); qv = np.array([1, 2, 3, 4]); qp = np.array([0.60, 0.25, 0.10, 0.05]); mean_true = float((qv * qp).sum())
    stray_ref = float(LC.STRAY_DOMAIN(0.05, 0.16, LC.KAPPA_POOLED))   # the law's stray level at a firm, tight site
    p_v3 = stray_ref + json.load(open(os.path.join(HERE, "Runtime Matrices", "Lab_Correction", "conversion_ref_v1.json")))["q_ref"]
    out = {}; ok = True
    for tag, p in (("older_floor_p0.002", 0.002), ("v3_all_bare", p_v3)):
        mol = rng.poisson(12, n_sites); tot = int(mol.sum()); c = rng.choice(qv, tot, p=qp); fal = rng.random(tot) < p
        site = np.repeat(np.arange(n_sites), mol); n = np.bincount(site, c, n_sites).astype(np.int64); m = np.bincount(site, c * fal, n_sites).astype(np.int64)
        r = SC.copy_distribution(m, n); G = np.array_split(np.arange(n_sites), blocks)
        def st_mean(gs):
            ix = np.concatenate(gs); x = SC.copy_distribution(m[ix], n[ix]); return x["mean"] if x else np.nan
        def st_rate(gs):
            ix = np.concatenate(gs); return m[ix].sum() / n[ix].sum()
        um, ur = boot_u(G, st_mean), boot_u(G, st_rate)
        b1, b2 = compare(r["mean"], mean_true, um), compare(r["rate"], p, ur); ok &= b1 and b2
        out[tag] = dict(p_planted=round(p, 5), mean_copies=round(r["mean"], 4), u_mean=round(um, 4), B1=b1, rate=round(r["rate"], 5), u_rate=round(ur, 6), B2=b2, two_molecule_share=r["two_molecule_share"])
    return ok, dict(mean_copies_planted=mean_true, **out)


# ------------------------------------------------------------------------------------------------ A12 layout inside the commissioned range
def W_OWED_A12():
    lp = _atlas_libraries()
    if lp is None: return _na("tier0 tables not found")
    import stage_bare_side as BS
    L = lp.L.to_numpy(float); L = L[np.isfinite(L)]; n = len(L); flags = 0
    for i in range(n):
        o = np.delete(L, i); flags += int(L[i] < o.min() or L[i] > o.max())
    b1 = rate_meets(flags, n, 2.0 / n)
    rec = BS.layout_range(0.62, libraries=lp) if hasattr(BS, "layout_range") else None
    b2 = bool(rec and rec["inside"] is False)
    return bool(b1[0] and b2), dict(libraries=n, L_range=[round(float(L.min()), 4), round(float(L.max()), 4)], loo_flags=flags, expected=round(2 / n, 4), B1=b1,
                                   planted_062=rec, B2=b2, B3="O1 reads the lowest reference sample of the type (a reference-sample comparison): not a candidate")


# ------------------------------------------------------------------------------------------------ K13 counter transfer on the held line
def W_OWED_K13():
    lp = _atlas_libraries()
    if lp is None: return _na("tier0 tables not found")
    m = lp[np.isfinite(lp.n_h) & np.isfinite(lp.L)].copy(); m["law"] = LC.N_HELD(m.L); m["r"] = m.n_h / m.law
    G = [g[["r", "n_h", "law"]].to_numpy() for _, g in m.groupby("cell")]
    med = lambda gs: float(np.median(np.concatenate([g[:, 0] for g in gs])))
    def slope(gs):
        X = np.concatenate(gs); return float(np.polyfit(X[:, 2], X[:, 1], 1)[0])
    r, ur = med(G), boot_u(G, med); s, us = slope(G), boot_u(G, slope)
    out = dict(libraries=len(m), cell_types=len(G), median_ratio=round(r, 4), u_ratio=round(ur, 4), B1_O1=compare(r, 1.0, ur),
               slope=round(s, 4), u_slope=round(us, 4), B2_O1=compare(s, 1.0, us), law_amount_range=[round(float(m.law.min()), 4), round(float(m.law.max()), 4)])
    for gq in (1.5, 1.8): out[f"B3_O2_gain_{gq}"] = dict(ratio=round(r / gq, 4), met=compare(r / gq, 1.0, ur / gq))
    return True, out


# ------------------------------------------------------------------------------------------------ K14 depth dilution of the counted looseness
def W_OWED_K14(n_units=150000, blocks=300):
    import stage_bare_side as BS, stage_law_sphere as LS
    rng = np.random.default_rng(SEED); BX = np.asarray(BS.BX); L = 0.16
    x_true = np.clip(rng.beta(1.3, 6.0, n_units), 1e-3, 0.999); rate = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(x_true, L)), float)
    opp = np.full(n_units, 40.0); err = rng.binomial(40, rate).astype(float); blk = np.array_split(np.arange(n_units), blocks)
    def sums(x, e, o=None):
        o = opp[:len(x)] if o is None else o; bi = np.clip(np.searchsorted(BX, x, side="right") - 1, 0, len(BX) - 2)
        return np.stack([np.bincount(bi, o, len(BX) - 1), np.bincount(bi, o * x, len(BX) - 1), np.bincount(bi, e, len(BX) - 1)])
    def est(S, extra=1.0):
        o, ox, e = S; k = (o > 0) & (e > 0); return -BS._wfit(ox[k] / o[k], BS._E(e[k] / o[k]), e[k])[1] * extra
    known = est(sums(x_true, opp * rate))    # the estimator on the true looseness at the expected counts: the planted answer
    def boot(x, extra=1.0):
        P = np.asarray([sums(x[ix], err[ix], opp[ix]) for ix in blk]); r = np.random.default_rng(SEED)
        v = [est(P[r.integers(0, len(blk), len(blk))].sum(0), extra) for _ in range(NBOOT)]
        return est(P.sum(0), extra), float(np.std(v, ddof=1))
    res = {}; ok = {"O1": True, "O2": True, "O3": True}
    for mean_N in (600, 120, 60, 30):
        N = np.maximum(rng.poisson(mean_N, n_units), 1); x_obs = rng.binomial(N, x_true) / N
        v = x_obs * (1 - x_obs) / N; lam = float(1 - v.mean() / np.var(x_obs))
        o1, u1 = boot(x_obs); o2, u2 = boot(x_obs, 1.0 / lam); xc, lam3 = LS.dilution_calibrate(x_obs, N); o3, u3 = boot(np.asarray(xc, float))
        row = dict(lambda_=round(lam, 4), O1=round(o1, 4), u1=round(u1, 4), O1_met=compare(o1, known, u1), O2=round(o2, 4), u2=round(u2, 4), O2_met=compare(o2, known, u2),
                   O3=round(o3, 4), u3=round(u3, 4), O3_met=compare(o3, known, u3))
        for k in ok: ok[k] &= row[f"{k}_met"]
        res[f"depth_{mean_N}"] = row
    return True, dict(known_answer=round(known, 4), law_amount=round(float(LC.N_HELD(L)), 4), rows=res, every_depth=ok)


def W_OWED_K13_O4(n_units=150000, blocks=300):
    """Addendum (bars OWED_DECISIONS_BARS_ADDENDUM_K13_K14_2026-12-11.json, written before this run): the held-line amount read like for like,
    observed over the law pushed through the same counter and bins (stage_bare_side.held_line_forward)."""
    import stage_bare_side as BS
    if not hasattr(BS, "held_line_forward"): return False, dict(reason="stage_bare_side.held_line_forward not present")
    rng = np.random.default_rng(SEED); BX = np.asarray(BS.BX); L = 0.16; T = LC.ATLAS_TERM_LAW
    x_true = np.clip(rng.beta(1.3, 6.0, n_units), 1e-3, 0.999); eps_law = np.asarray(LC.EPS_DOMAIN(x_true, L), float); opp = np.full(n_units, 40.0)
    blk = np.array_split(np.arange(n_units), blocks); res = {}; ok = True
    def sums(x, e, o):
        bi = np.clip(np.searchsorted(BX, x, side="right") - 1, 0, len(BX) - 2)
        return np.stack([np.bincount(bi, o, len(BX) - 1), np.bincount(bi, o * x, len(BX) - 1), np.bincount(bi, e, len(BX) - 1)])
    def est(S):
        o, ox, e = S; k = (o > 0) & (e > 0); return -BS._wfit(ox[k] / o[k], BS._E(e[k] / o[k]), e[k])[1]
    for amount in (1.0, 1.2):
        e_hold = float(LC.E_HOLD)   # planted amount scales the law's domain term
        E = e_hold - amount * (e_hold - np.asarray(LC.E_DOMAIN(x_true, L), float)); rate = T / (1 + np.exp(E)); err = rng.binomial(40, rate).astype(float)
        for mean_N in (600, 120, 60, 30):
            N = np.maximum(rng.poisson(mean_N, n_units), 1); x_obs = rng.binomial(N, x_true) / N
            f = BS.held_line_forward(x_obs, opp, err, eps_law)
            ee = opp * np.asarray(LC.EPS_LAB(eps_law), float)
            Po = np.asarray([sums(x_obs[ix], err[ix], opp[ix]) for ix in blk]); Pe = np.asarray([sums(x_obs[ix], ee[ix], opp[ix]) for ix in blk]); r = np.random.default_rng(SEED); v = []
            for _ in range(NBOOT):
                i = r.integers(0, len(blk), len(blk)); v.append(est(Po[i].sum(0)) / est(Pe[i].sum(0)))
            u = float(np.std(v, ddof=1)); met = compare(f["ratio"], amount, u); ok &= met
            res[f"amount_{amount}_depth_{mean_N}"] = dict(ratio=round(f["ratio"], 4), u=round(u, 4), met=met, n_h_observed=round(f["n_h_observed"], 4), n_h_law_through_counter=round(f["n_h_law_through_counter"], 4))
    return bool(ok), res


# ------------------------------------------------------------------------------------------------ K17 the atlas column calibration flag
def W_OWED_K17(reps=400, sigma=0.08):
    import pandas as pd
    b = _tier0("libraries.csv")
    if not b: return _na("tier0 tables not found")
    lb = pd.read_csv(b); ncell = lb[lb.use == 1].groupby("cell").size().to_numpy()
    rng = np.random.default_rng(SEED); K = len(ncell); off = np.zeros(K, bool); off[rng.choice(K, 10, replace=False)] = True
    um = {int(n): float(np.std(np.median(rng.normal(0, sigma, (200000, n)), 1))) for n in sorted(set(ncell))}   # u of a column's median, by role
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    dl = abs(math.log(0.75)); power = np.array([1 - Phi(2 - dl / um[int(n)]) + Phi(-2 - dl / um[int(n)]) for n in ncell[off]])
    ff2 = fd2 = ff3 = fd3 = 0
    for _ in range(reps):
        med = np.array([np.median(rng.normal(math.log(0.75) if o else 0.0, sigma, n)) for n, o in zip(ncell, off)])
        u = np.array([um[int(n)] for n in ncell]); f2 = np.abs(med) > 2 * u; f3 = (np.exp(med) < 0.90) | (np.exp(med) > 1.10)
        ff2 += int(f2[~off].sum()); fd2 += int(f2[off].sum()); ff3 += int(f3[~off].sum()); fd3 += int(f3[off].sum())
    n0, n1 = reps * int((~off).sum()), reps * int(off.sum())
    O2 = dict(false_flag=rate_meets(ff2, n0, 1 - P_IN), detection=rate_meets(fd2, n1, float(power.mean())))
    O3 = dict(false_flag=rate_meets(ff3, n0, 1 - P_IN), detection=round(fd3 / n1, 4))
    return bool(O2["false_flag"][0] and O2["detection"][0]), dict(columns=int(K), libraries_per_column={int(k): int(v) for k, v in pd.Series(ncell).value_counts().sort_index().items()},
                                                                 u_median_by_n={k: round(v, 4) for k, v in um.items()}, expected_power=round(float(power.mean()), 4), O2_k2=O2, O3_band=O3)


def W_OWED_K17_BUILD():
    """K17 canary: the v3 column calibration builds from a per-library table and the one button's reader prefers it. The stored tier-0
    lawprint A_control_free (old per-CpG form, term 1.109) stands in for the exact-read table of the job; the numbers are not the calibration."""
    import pandas as pd, stage_atlas_layers as AL
    lp = _atlas_libraries()
    if lp is None: return _na("tier0 tables not found")
    t = lp[["gsm", "cell"]].assign(reading=lp.A_control_free / lp.A_control_free.median()); d = tempfile.mkdtemp(); out = os.path.join(d, "cal_v3.json")
    rec = AL.column_calibration_build(t, out=out); back = AL.column_calibration(out)
    ok = len(rec["columns"]) == t.cell.nunique() and back["columns"] == rec["columns"] and back["laboratory_terms"]["ATLAS_TERM_LAW"] == LC.ATLAS_TERM_LAW
    return bool(ok), dict(columns=len(rec["columns"]), flagged=sorted(c for c, v in rec["columns"].items() if not v["on_the_law"]), stand_in="lawprint A_control_free normalised to its median (old per-CpG form): a canary of the builder only")


# ------------------------------------------------------------------------------------------------ AT14 array visibility
def W_OWED_AT14():
    import pandas as pd
    p = os.path.join(HERE, "..", "atlas", "v2.1", "sites_sequencing_key.parquet")
    if not os.path.exists(p): return _na("atlas/v2.1/sites_sequencing_key.parquet not present")
    K = pd.read_parquet(p).dropna(subset=["loyfer_cpg_index"]).drop_duplicates("probe"); rng = np.random.default_rng(SEED); bit32 = set(K.loyfer_cpg_index.astype(int))
    import stage_array_law as AL2
    res = {}; ok = True; KI = K.set_index("probe")
    for tag, share in (("450K_like", 0.55), ("EPIC_like", 1.0)):
        probes = K.probe[rng.random(len(K)) < share]; beta = pd.Series(rng.uniform(0, 1, len(probes)), index=probes.values); beta[rng.random(len(beta)) < 0.01] = np.nan
        truth = set(KI.loc[beta.dropna().index].loyfer_cpg_index.astype(int))
        o3 = AL2.readable_cpgs(beta, K) if hasattr(AL2, "readable_cpgs") else None
        res[tag] = dict(truth=len(truth), O1_bit32=len(bit32), O1_exact=len(bit32) == len(truth), O3=None if o3 is None else o3["n_cpgs"],
                        O3_exact=(o3 is not None and set(o3["cpgs"]) == truth))
        ok &= res[tag]["O3_exact"]
    return ok, res


# ------------------------------------------------------------------------------------------------ AT18 the unknown cell in the main Deconvolver
def _law_state_atlas(rng, K=13, N=4000, L=0.16):
    import pandas as pd, stage_deconv_tools as DT
    x = np.clip(rng.beta(1.3, 6.0, N), 0.01, 0.95); U = DT.unknown_states(x, L, LC.KAPPA_POOLED)    # held, bare, loose levels at each CpG
    base = rng.choice(3, N, p=(0.70, 0.25, 0.05)); st = np.repeat(base[:, None], K, 1)
    for j in range(K):   # each cell's identity: 150 CpGs flipped held <-> bare
        ix = rng.choice(N, 150, replace=False); st[ix, j] = np.where(st[ix, j] == 0, 1, 0)
    A = U[np.arange(N)[:, None], st]; S = np.full((N, K), 0.03)
    cells = [f"cell {j}" for j in range(K)]; idx = [str(i) for i in range(N)]
    return pd.DataFrame(A, index=idx, columns=cells), pd.DataFrame(S, index=idx, columns=cells), U, cells

def W_OWED_AT18(n_mix=40, depth=30):
    import pandas as pd, stage_deconv_v21 as D, stage_deconv_tools as DT
    rng = np.random.default_rng(SEED); A, S, U, cells = _law_state_atlas(rng); K = len(cells); seen = cells[:-1]
    R1 = dict(mu=A[seen], sd=S[seen], cells=seen, spread="full"); M = D.markers_compute(R1, 50)
    ucol, states = DT.unknown_column(A[seen].to_numpy(), U, None)
    R3 = dict(mu=A[seen].assign(unknown=ucol), sd=S[seen].assign(unknown=0.03), cells=seen + ["unknown"], spread="full")
    def draw(f):
        lvl = np.clip(A.to_numpy() @ f, 0, 1); n = np.maximum(rng.poisson(depth, len(lvl)), 1); return pd.Series(rng.binomial(n, lvl) / n, index=A.index)
    fd = cov1 = cov3 = tot = 0; cov_hid = []; sh_hid = []
    for _ in range(n_mix):   # atlas-only mixtures
        f = np.zeros(K); f[:-1] = rng.dirichlet(np.ones(K - 1)); y = draw(f)
        r1 = D.deconvolve(y, R1, M, boot=200); r3 = D.deconvolve(y, R3, M, boot=200)
        fd += int(r3["interval_95"]["unknown"][0] > 0)
        for j, c in enumerate(seen):
            tot += 1; cov1 += int(r1["interval_95"][c][0] <= f[j] <= r1["interval_95"][c][1]); cov3 += int(r3["interval_95"][c][0] <= f[j] <= r3["interval_95"][c][1])
    for _ in range(n_mix):   # a cell the reference lacks, at 0.20
        f = np.zeros(K); f[:-1] = 0.8 * rng.dirichlet(np.ones(K - 1)); f[-1] = 0.20; y = draw(f)
        r3 = D.deconvolve(y, R3, M, boot=200); lo, hi = r3["interval_95"]["unknown"]; cov_hid.append(lo <= 0.20 <= hi); sh_hid.append(r3["shares"]["unknown"])
    B1 = rate_meets(fd, n_mix, 0.025); se_c = math.sqrt(P_IN * (1 - P_IN) / tot); B2 = bool(cov3 / tot >= cov1 / tot - 2 * se_c)
    B3 = rate_meets(int(np.sum(cov_hid)), n_mix, 0.95)
    return bool(B1[0] and B2 and B3[0]), dict(markers=len(M), majority_states=states, B1_false_detection=B1, coverage_O1=round(cov1 / tot, 4), coverage_O3=round(cov3 / tot, 4), B2=B2,
                                            B3_absent_cell_coverage=B3, absent_cell_share_mean=round(float(np.mean(sh_hid)), 4), absent_cell_share_sd=round(float(np.std(sh_hid)), 4))


# ------------------------------------------------------------------------------------------------ AT22 unit rule of the count tables
def W_OWED_AT22():
    import stage_law_sphere as LS
    return True, dict(unit_map_present=hasattr(LS, "unit_map"), note="the builder (atlas_onepass.py) is not in this repository: its unit rule and the m, n, k equality on five libraries are read by the job (jobs/owed_unit_tables.py)")


# ------------------------------------------------------------------------------------------------ B26 lineage groups for every v3 cell
def W_OWED_B26():
    import stage_0_intake as S0
    p = _tier0("dictionary.json")
    if not p: return _na("tier0 dictionary.json not found")
    cells = list(json.load(open(p))["cells"].keys()); nm = lambda c: " ".join(c.lower().replace("-", " ").split())
    known = {nm(k) for k in list(S0.LINEAGE_OF) + list(S0.FAMILY_OF)}; miss = [c for c in cells if nm(c) not in known]
    sh = lambda d: {"cells": [{"cell": c, "share": v} for c, v in d.items()]}
    cases = [({"erythrocyte progenitors": 0.85, "megakaryocytes": 0.15}, False), ({"liver endothelium": 0.86, "aorta endothelium": 0.14}, False), ({"cd4 t cells": 0.6, "hepatocyte": 0.4}, True)]
    got = [S0.mixture_check(sh(d))["mixed"] == want for d, want in cases]
    txt = json.dumps(S0.mixture_check(sh(cases[2][0]))).lower(); bad = [w for w in ("iam-a", "met-a", "c-score", "healthy") if w in txt]
    checks = dict(B1_every_cell_grouped=not miss, B2_siblings_and_mixture=all(got), B3_words=not bad)
    return all(checks.values()), dict(checks=checks, ungrouped=miss, cases=got, words_found=bad)


# ------------------------------------------------------------------------------------------------ C16 clock keys
def W_OWED_C16():
    import pandas as pd
    K = pd.read_parquet(os.path.join(HERE, "..", "atlas", "v2.1", "sites_sequencing_key.parquet"))
    P = pd.read_csv(os.path.join(HERE, "Runtime Matrices", "Clock_Sites", "epitoc2_sites.csv"), comment="#")
    V = pd.read_csv(os.path.join(HERE, "Runtime Matrices", "Clock_Sites", "epitoc2_sites_v3.csv"), comment="#")
    o1 = K[K.probe.isin(set(P.probe))].drop_duplicates("probe").set_index("probe").loyfer_cpg_index.dropna().astype(int).to_dict()
    o2 = V.dropna(subset=["cpg"]).set_index("probe").cpg.astype(int).to_dict()
    same = o1 == o2
    return bool(same), dict(probes=len(P), O1_keyed=len(o1), O2_keyed=len(o2), B1_identical=same, unkeyed=len(P) - len(o2), O3="job jobs/owed_clock_key.py")


# ------------------------------------------------------------------------------------------------ C19 density standardisation
def W_OWED_C19(n=300000, blocks=300):
    rng = np.random.default_rng(SEED); T = LC.ATLAS_TERM_LAW; L = 0.16; classes = ((1, 9), (2, 6), (3, 4)); out = {}
    def sample(mix):
        d = rng.choice(3, n, p=mix); x = np.empty(n)
        for k, (a, b) in enumerate(classes): x[d == k] = rng.beta(a, b, int((d == k).sum()))
        x = np.clip(x, 1e-3, 0.999); e = np.asarray(LC.EPS_DOMAIN(x, L), float); err = rng.binomial(40, T * e).astype(float); return d, e, err
    w = np.full(3, 1 / 3)   # O1's fixed weights (the 55-library weights are no longer in the chain; equal weights, stated)
    S = {k: sample(m) for k, m in (("mix_1", (0.6, 0.3, 0.1)), ("mix_2", (0.2, 0.3, 0.5)))}; G = np.array_split(np.arange(n), blocks); est = {}
    for k, (d, e, err) in S.items():
        A = lambda gs: float(err[np.concatenate(gs)].sum() / (40 * T * e[np.concatenate(gs)].sum()))
        def eps_std(gs):
            ix = np.concatenate(gs); dd, ee = d[ix], err[ix]; return float(sum(w[c] * ee[dd == c].sum() / (40 * (dd == c).sum()) for c in range(3)))
        a, ua = A(G), boot_u(G, A); s, us = eps_std(G), boot_u(G, eps_std); est[k] = (s, us)
        out[k] = dict(law_reading=round(a, 4), u=round(ua, 4), B1=compare(a, 1.0, ua), eps_std=round(s, 5), u_eps_std=round(us, 5))
    (s1, u1), (s2, u2) = est["mix_1"], est["mix_2"]; out["B2_O1_consistent"] = compare(s1 - s2, 0.0, math.sqrt(u1 ** 2 + u2 ** 2))
    return bool(out["mix_1"]["B1"] and out["mix_2"]["B1"]), out


# ------------------------------------------------------------------------------------------------ F07 the held-versus-lost balance
def _W_OWED_F07_one(seed=23):
    import wire_checks as WC, stage_law_sphere as LS
    KQ = getattr(LC, "BALANCE_OF_EPS", None)
    if KQ is None: return False, dict(B1="BALANCE_OF_EPS not in the law module")
    q_law, eps_law = float(LC.Q_CELL), float(LC.EPS_LAW); b1 = abs(float(KQ(eps_law)) - q_law) < 1e-12
    rng = np.random.default_rng(seed); N, B = 8000, 50; nU = N // B; cells = ["cell a", "cell b", "cell c"]; sh = {"cell a": 0.6, "cell b": 0.3, "cell c": 0.1}
    Lc = (0.15, 0.35, 0.25); kap = (0.8, 0.7, 0.9); pk = ((0.7, 0.2, 0.1), (0.5, 0.15, 0.35), (0.4, 0.5, 0.1))
    cls = np.zeros((3, N), np.int64); xx = np.zeros((3, N)); lvl = np.zeros((3, N)); per = np.zeros((3, N))
    for j in range(3):   # the W_EXACT planted atlas and sample (wire_checks._W_EXACT_one, part a)
        i = 0
        while i < N:
            k = int(rng.integers(1, 9)); c = int(rng.choice([1, 2, 3], p=pk[j])); x0 = rng.uniform(0.05, 0.5); cls[j, i:i + k] = c; xx[j, i:i + k] = x0; i += k
        eps = np.asarray(LC.EPS_DOMAIN(xx[j], Lc[j]), float); st = np.asarray(LC.STRAY_DOMAIN(xx[j], Lc[j], kap[j]), float); lo = rng.uniform(0.55, 0.85, N)
        lvl[j] = np.where(cls[j] == 1, 1 - eps, np.where(cls[j] == 2, st, lo)); per[j] = np.where(cls[j] == 1, 1 - WC._q_of_eps(eps), lvl[j])
    cpg = np.arange(1, N + 1); nn = np.full((3, N), 30.0)
    d = WC._atlas_dir(cells, {"law_level": (cpg, lvl), "cls": (cpg, cls), "m": (cpg, np.round(nn * lvl)), "n": (cpg, nn), "sites": (cpg, np.repeat(np.arange(nU) % 3, B).astype(np.int8))}, {c: {} for c in cells})
    lines = WC._draw_whole(rng, per, [sh[c] for c in cells], 60000); umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); Mo = LS.held_molecules(lines); X = LS.expect_v3(Cc, umap, sh, r=d, mols=Mo)
    with WC._lab(1.0):
        rec, Lay = LS.reading_v3(C, X)
        pile = LS.pileup_mask(C["calls_a"] + C["calls_b"]); rx = LS.exact_ratio(X.get("exact_held") or X["exact"], ~pile)   # 2026-12-13: the record reads held-only molecules (register THE HELD-CALL TERM IS 1)
        q_obs, q_law = float(KQ(LC.A_CONTROL_FREE(rx["rate_obs"], 1.0))), float(KQ(rx["rate_exp"]))
    W = rec["whole"]; dq = lambda r: (1.0 / 3.0) / (1 - r) ** 2
    u2 = dq(rx["rate_obs"]) * rx["rate_obs"] * rx["raw_se"] / rx["raw"]
    mh = (C["opp"] > 0) & np.isfinite(X["eps"]) & ~pile
    hp = float(C["err"][mh].sum() / C["opp"][mh].sum()); el = float((C["opp"][mh] * X["eps"][mh]).sum() / C["opp"][mh].sum())
    q2b, q2b_law = float(KQ(hp)), float(KQ(el)); u2b = dq(hp) * math.sqrt(hp * (1 - hp) / C["opp"][mh].sum())
    rec_keys = {k: W.get(k) for k in ("held_lost_balance", "held_lost_balance_law", "held_lost_balance_se")}
    b2, b3 = compare(q_obs, q_law, u2), compare(q2b, q2b_law, u2b)
    wired = rec_keys["held_lost_balance"] is not None and abs(rec_keys["held_lost_balance"] - round(q_obs, 5)) < 2e-5 and abs(rec_keys["held_lost_balance_law"] - round(q_law, 5)) < 2e-5
    jobs_ok = all(("held_lost_balance" in j) for j in rec["jobs"].values() if j.get("hold_vs_law") is not None)
    return bool(b1 and b2 and wired and jobs_ok), dict(B1_identity=b1, Q_CELL=LC.Q_CELL, O2=dict(observed=round(q_obs, 5), law=round(q_law, 5), u=round(u2, 6), met=b2),
                                                        O2b=dict(observed=round(q2b, 5), law=round(q2b_law, 5), u=round(u2b, 6), met=b3), record=rec_keys, wired=wired, every_job=jobs_ok)



def W_OWED_F07(seeds=40, first=1):
    """The restore-balance record (F07) judged by the agreed seed test (2026-12-25): the record reads held-only molecules since 2026-12-13
    (register THE HELD-CALL TERM IS 1), and one seed's 2-SE window is a coin toss at 5 %; over 40 seeds the mean pull of the observed balance
    from the law's, (observed - law) / u, must sit within 2 standard errors of the mean of 0, every seed must carry the record (wired) and the
    identity B1 must hold. Single-seed form: _W_OWED_F07_one."""
    z, wired, b1 = [], [], []
    for s in range(first, first + seeds):
        _, inf = _W_OWED_F07_one(seed=s); o = inf["O2"]; z.append((o["observed"] - o["law"]) / o["u"]); wired.append(bool(inf["wired"] and inf["every_job"])); b1.append(bool(inf["B1_identity"]))
    z = np.array(z); sem = z.std(ddof=1) / np.sqrt(len(z)); ok = abs(z.mean()) <= 2 * sem and all(wired) and all(b1)
    return bool(ok), dict(seeds=seeds, mean_pull=round(float(z.mean()), 3), sem=round(float(sem), 3), sd_pull=round(float(z.std(ddof=1)), 3),
                          beyond_2=int((abs(z) > 2).sum()), wired=f"{sum(wired)}/{seeds}", B1_identity=all(b1))

# ------------------------------------------------------------------------------------------------ T13 symmetrical components
def W_OWED_T13(n=5000):
    rng = np.random.default_rng(SEED); a = np.exp(2j * np.pi / 3)
    h = rng.normal(0, 1, n); l = 0.5 * h + rng.normal(0, 0.8, n); u = -0.4 * h + rng.normal(0, 0.9, n)
    def seq(x, y, z):   # three readings as phasors at 0, 240 and 120 degrees (phase order a, b, c); zero, positive, negative sequence magnitudes
        Ia, Ib, Ic = x + 0j, y * a ** 2, z * a
        return np.array([np.mean(np.abs((Ia + Ib + Ic) / 3)), np.mean(np.abs((Ia + a * Ib + a * a * Ic) / 3)), np.mean(np.abs((Ia + a * a * Ib + a * Ic) / 3))])
    s1, s2 = seq(h, l, u), seq(h, u, l); inv = bool(np.allclose(s1, s2, rtol=1e-9))
    return True, dict(order_held_lost_unmethylated=np.round(s1, 4).tolist(), order_held_unmethylated_lost=np.round(s2, 4).tolist(), B1_invariant=inv,
                      corr_planted=dict(held_lost=round(float(np.corrcoef(h, l)[0, 1]), 3), held_unmethylated=round(float(np.corrcoef(h, u)[0, 1]), 3)))


# ------------------------------------------------------------------------------------------------ T33 constrained ILC on arrays
def _array_blood(cells=None):
    import pandas as pd, pyarrow.parquet as pq, stage_deconv_v21 as D
    cells = cells or D.BLOOD; at = os.path.join(HERE, "..", "atlas", "v2.1")
    def part(k):
        X = []
        for n in (1, 2, 3):
            p = os.path.join(at, f"{k}_part{n}.parquet"); have = [c for c in pq.ParquetFile(p).schema_arrow.names if c in cells]
            if have: X.append(pd.read_parquet(p, columns=have))
        X = pd.concat(X, axis=1)[cells].astype("float32"); return X.where(X != 65535) / 10000.0
    mu, lo, hi, ds = part("mu"), part("mu_lo"), part("mu_hi"), part("donor_sd")
    return cells, mu, ((hi - lo) / 3.92), ds

def W_OWED_T33(n_mix=30, noise=0.02):
    import pandas as pd, stage_comp_methods as CM
    cells, mu, se, ds = _array_blood(); ok = mu.notna().all(1) & se.notna().all(1) & ds.notna().all(1) & ((mu.max(1) - mu.min(1)) >= 0.2)
    mu, se, ds = mu[ok].to_numpy(float), se[ok].to_numpy(float), ds[ok].to_numpy(float); sites = np.arange(len(mu))
    N = CM.NILC(sites, cells, mu, se ** 2 + ds ** 2, cov="atlas", sigma=noise); rng = np.random.default_rng(SEED); hit = tot = 0; sums = []
    for _ in range(n_mix):
        f = rng.dirichlet(np.ones(len(cells))); y = np.clip(np.clip(mu + rng.normal(0, 1, mu.shape) * ds, 0, 1) @ f + rng.normal(0, noise, len(mu)), 0, 1)
        r = N.deconvolve(pd.Series(y, index=sites)); fr = np.array([r["fractions"][c] for c in cells]); sd = np.array([r["noise_sd"][c] for c in cells])
        hit += int((np.abs(fr - f) <= 2 * sd).sum()); tot += len(cells); sums.append(r["sum"])
    B1 = rate_meets(hit, tot, P_IN); B2 = bool(np.max(np.abs(np.array(sums) - 1)) <= 1e-9)
    return bool(B1[0] and B2), dict(sites=int(len(mu)), cells=len(cells), B1_coverage=B1, B2_sum=B2, sum_range=[round(min(sums), 4), round(max(sums), 4)])


# ------------------------------------------------------------------------------------------------ J01 direction / J02 trace / J04 brightness (arrays)
SU = {"I_low": 0.015, "I_high": 0.02, "II_low": 0.02, "II_high": 0.025}

def _bc_profiles():
    import pandas as pd, stage_toolkit as DS
    B = DS._bc(); S = pd.Index(B["neutrophil_sites"]); P = {g: pd.Series(v, index=S, dtype="float64") for g, v in B["profiles_at_neutrophil_sites"].items()}
    return DS, B, S, P

def W_OWED_J01(n=60, delta=0.04, noise=0.02):
    import stage_array_law as AL2
    DS, B, S, P = _bc_profiles(); e = P["NEU"].dropna(); rng = np.random.default_rng(SEED); agree = det = called = 0; rows = []
    for i in range(n):
        dlt = (0.0, delta, -delta)[i % 3]; x = (e + dlt * np.sign(0.5 - e) + rng.normal(0, noise, len(e))).clip(0.001, 0.999)
        dd = (e - 0.5).abs() - (x - 0.5).abs(); D_, uD = float(dd.mean()), float(dd.std(ddof=1) / math.sqrt(len(dd)))
        z = np.asarray(AL2.oriented_z(x.to_numpy(), e.to_numpy(), np.full(len(e), noise)), float); mz, uz = float(np.nanmean(z)), float(np.nanstd(z, ddof=1) / math.sqrt(np.isfinite(z).sum()))
        if differs_from_zero(D_, uD):
            called += 1; agree += int(np.sign(D_) == np.sign(mz)); det += int(differs_from_zero(mz, uz))
        rows.append((dlt, round(D_, 4), round(mz, 3)))
    return bool(called > 0 and agree == called and det == called), dict(arrays=n, D_called=called, sign_agrees=agree, z_called_too=det, sites=len(e), first=rows[:3])

def W_OWED_J02(n=40, noise=0.02):
    import pandas as pd, stage_toolkit as DS, stage_deconv_v21 as D
    B = DS._bc(); M = pd.DataFrame(B["mu_markers"], index=B["markers"])[B["groups"]].dropna(); rng = np.random.default_rng(SEED)
    R = dict(mu=M, sd=pd.DataFrame(0.02, index=M.index, columns=M.columns), cells=list(M.columns), spread="mean_only")
    g = "MONO" if "MONO" in M.columns else [c for c in M.columns if c != "NEU"][0]; out = {}
    for share in (0.0, 0.02, 0.05):
        c3 = c2 = cd = 0
        for _ in range(n):
            f = pd.Series(0.0, index=M.columns); f["NEU"] = 1 - share; f[g] += share
            y = pd.Series(np.clip(M.to_numpy() @ f.to_numpy() + rng.normal(0, noise, len(M)), 0, 1), index=M.index)
            t3 = DS.trace_cell(y, su=SU, line=3.0); t2 = DS.trace_cell(y, su=SU, line=2.0)
            c3 += int(g in t3["called"]); c2 += int(g in t2["called"]); r = D.deconvolve(y, R, list(M.index), boot=200); cd += int(r["interval_95"][g][0] > 0)
        out[share] = dict(J02_line3=c3 / n, J02_k2=c2 / n, deconvolver=cd / n)
    B1 = {k: rate_meets(int(round(out[0.0][k] * n)), n, 0.025) for k in ("J02_line3", "J02_k2", "deconvolver")}
    def better(k):
        a_, b_ = out[0.05][k], out[0.05]["deconvolver"]; se = math.sqrt(max(a_ * (1 - a_) + b_ * (1 - b_), 1e-12) / n); return bool(differs_from_zero(a_ - b_, se) and a_ > b_)
    return True, dict(trace_group=g, rates={str(k): v for k, v in out.items()}, B1_false_calls=B1, B2_better_than_deconvolver={k: better(k) for k in ("J02_line3", "J02_k2")}, markers=len(M))

def W_OWED_J04(seeds=30):
    import stage_toolkit as DS, stage_m_met_a as SM
    DS_, B, S, P = _bc_profiles(); e = P["NEU"].dropna(); rng = np.random.default_rng(SEED)
    x = (e + rng.normal(0, 0.02, len(e))).clip(0.001, 0.999); hw = []
    for s in range(seeds):
        r = DS.brightness(x, "isolated neutrophils", None, su=SU, seed=1000 + s)
        if r.get("status") != "OK": return _na(f"brightness not run: {r.get('reason')}")
        hw.append(r["half_width"])
    s_i = DS.s_for(x.index, e.reindex(x.index).values, SU).values; b = np.clip(x.values, 1e-6, 1 - 1e-6); dH = np.log2((1 - b) / b)
    den = SM._floors()["platforms"]["EPIC"]["neutrophils"]["floor"]; sd_A = float(np.sqrt(np.sum((dH * s_i) ** 2)) / len(b) / den)
    analytic = 1.96 * sd_A; mc = float(np.mean(hw)); u = float(np.std(hw, ddof=1))
    return True, dict(mc_half_width=round(mc, 5), mc_se=round(u, 5), analytic_half_width=round(analytic, 5), B1=compare(mc, analytic, u))


# ------------------------------------------------------------------------------------------------ I02 group shift
def W_OWED_I02():
    import pandas as pd, stage_groupa as GA
    rng = np.random.default_rng(SEED); a = rng.normal(1.02, 0.03, 30); b = rng.normal(1.00, 0.03, 25); r1, r2 = rng.normal(0.99, 0.03, 20), rng.normal(1.05, 0.03, 20)
    t_law = GA.welch(a, b)["t"]; w1 = GA.welch(a / np.median(r1), b / np.median(r1)); w2 = GA.welch(a / np.median(r2), b / np.median(r2))
    o2 = GA.compare_law(pd.DataFrame(dict(A=list(a) + list(b), group=["x"] * 30 + ["y"] * 25)), "group", "x", "y") if hasattr(GA, "compare_law") else None
    B1 = abs(t_law - w1["t"]) < 1e-3 and abs(t_law - w2["t"]) < 1e-3
    B2 = o2 is not None and abs(o2["difference"] - round(float(a.mean() - b.mean()), 5)) < 1e-9 and w1["difference"] != w2["difference"]
    return bool(B1 and B2), dict(t_law=t_law, t_rel_ref1=w1["t"], t_rel_ref2=w2["t"], shift_rel_ref1=w1["difference"], shift_rel_ref2=w2["difference"],
                                 O2=None if o2 is None else {k: o2[k] for k in ("difference", "se", "t", "call")}, B1=B1, B2=B2)


# ------------------------------------------------------------------------------------------------ T08 bars first
def bars_stamp_ok(path, sha):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() == sha

def W_OWED_T08():
    p, sha = os.environ.get("OWED_BARS"), os.environ.get("OWED_BARS_SHA")
    if not p or not sha: return _na("OWED_BARS and OWED_BARS_SHA not given")
    ok1 = bars_stamp_ok(p, sha); t = tempfile.mktemp(); b = open(p, "rb").read(); open(t, "wb").write(b[:-2] + (b"X" if b[-2:-1] != b"X" else b"Y") + b[-1:])
    ok2 = not bars_stamp_ok(t, sha)
    return bool(ok1 and ok2), dict(verify=ok1, refuse_changed=ok2, sha256=sha)


# ------------------------------------------------------------------------------------------------ T23 per-unit readings
def W_OWED_T23():
    r = np.linspace(0.01, 0.2, 7); e = np.linspace(0.02, 0.09, 7); g = float(np.abs(LC.A_CONTROL_FREE(r[:, None], e[None, :]) - r[:, None] / np.asarray(LC.EPS_LAB(e[None, :]), float)).max())
    bad = []
    for f in ("stage_law_expect.py", "stage_bare_side.py", "stage_percell_law.py", "stage_atlas_layers.py", "stage_law_sphere.py"):
        src = open(os.path.join(HERE, f), encoding="utf-8").read()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, float) and len(repr(n.right.value).split(".")[-1]) >= 3:
                bad.append(f"{f}:{n.lineno} / {n.right.value}")
        if "median(A_ref" in src or "median(refs" in src: bad.append(f"{f}: a reference median")
    return bool(g < 1e-15 and not bad), dict(B1_max_diff=g, B2_typed_or_reference_divisors=bad)


CHECKS = dict(W_OWED_A01=W_OWED_A01, W_OWED_K04=W_OWED_K04, W_OWED_A09=W_OWED_A09, W_OWED_A12=W_OWED_A12, W_OWED_K13=W_OWED_K13, W_OWED_K14=W_OWED_K14, W_OWED_K13_O4=W_OWED_K13_O4,
              W_OWED_K17=W_OWED_K17, W_OWED_K17_BUILD=W_OWED_K17_BUILD, W_OWED_AT14=W_OWED_AT14, W_OWED_AT18=W_OWED_AT18, W_OWED_AT22=W_OWED_AT22, W_OWED_B26=W_OWED_B26, W_OWED_C16=W_OWED_C16,
              W_OWED_C19=W_OWED_C19, W_OWED_F07=W_OWED_F07, W_OWED_T13=W_OWED_T13, W_OWED_T33=W_OWED_T33, W_OWED_J01=W_OWED_J01, W_OWED_J02=W_OWED_J02,
              W_OWED_J04=W_OWED_J04, W_OWED_I02=W_OWED_I02, W_OWED_T08=W_OWED_T08, W_OWED_T23=W_OWED_T23)

if __name__ == "__main__":
    import time
    names = sys.argv[1:] or list(CHECKS); out = {}
    for k in names:
        t = time.time()
        try: ok, info = CHECKS[k]()
        except Exception as e:
            import traceback; ok, info = False, dict(error=f"{type(e).__name__}: {e}", where=traceback.format_exc()[-600:])
        out[k] = dict(ok=None if ok is None else bool(ok), s=round(time.time() - t, 1), info=info)
        print(("NOT_AVAILABLE" if ok is None else "PASS" if ok else "FAIL"), k, f"{out[k]['s']}s", json.dumps(info, default=str)[:1800], flush=True)
    if os.environ.get("OWED_OUT"): json.dump(out, open(os.environ["OWED_OUT"], "w"), indent=1, default=str)
