#!/usr/bin/env python3
"""wire_checks_decisions.py - planted checks of the tool-family decisions D2-D20 (2026-12-10), each with a known answer, judged at k = 2 (the
agreed bar). Registered in wire_checks.CHECKS; runnable alone: python3 wire_checks_decisions.py [NAME ...]. Each runs in seconds, synthetic.
W_PLATFORM_METER  D3   the laboratory correction is the one correction on the levels: planted non-conversion (the sample's meter 0.03 against
                       the atlas's 0.004, large enough for the control arm to see) is removed before the fit; the planted shares lie inside share +/- 2 u at the stated rate; the
                       platform line is never applied (a = 0, b = 1 in the fit) and, metered beside it, reads a = 0 and b = 1 (mean z within
                       2 standard errors); without the correction the meter sees the laboratory's offset (mean z of a above 2).
W_SET_ASIDE       D8   on a synthetic atlas v3 (mask bits chrX, allelic candidate, array-visible): the set-aside CpGs (chrX, chrY, chrM, allelic)
                       are zeroed in every count array and only they; their calls are recorded first, per bit, exactly; the atlas-layer
                       readings take the same record; without the atlas nothing is changed and the record says why.
W_GOF_COV         D9   the chi-square variance under the genome covariance equals the brute-force double sum (1e-9); with no correlation by
                       lag it is N; a Monte Carlo of correlated residuals has the variance it states (within 2 Monte Carlo standard errors);
                       the goodness of fit widens its null when correlated pairs exist and says which basis it used.
W_RETIRED         D13 D14 D15 D18   the one button no longer sets the copy structure, the older sky, territories, information sphere or region
                       globe; the older entropy-ratio, clustering, sky and globe calls and the library floor sit behind their development
                       options; the specimen gate, the shape check and the density standardization are gone from the chain.
W_FRAG_PUBLISHED  D20  the published fragment-window column is the reading when present, the recomputation its check (agreement share exact);
                       absent, the recomputation is the reading.
W_CLOCK_V3        D15  the clock CpGs keyed by CpG number: the shipped file reads back exactly; the builder keys a planted probe list exactly.
W_LAWREF_MAIN     D2   the main Deconvolver's law-level reference: every held and unmethylated level equals the law channel's, every loose level
                       the measured one, the spread unchanged; Stage D21 reads a planted sample on it; without the layout the measured
                       reference is read and the record says why.
"""
import os, sys, json, math, ast, tempfile, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
P_IN = math.erf(2.0 / math.sqrt(2.0))


def _synth_ref(rng, K=10, N=1500):
    A = np.where(rng.random((N, K)) < 0.5, rng.uniform(0.85, 0.97, (N, K)), rng.uniform(0.02, 0.12, (N, K)))
    for g in range(K): A[g * (N // K):(g + 1) * (N // K), g] = 1 - A[g * (N // K):(g + 1) * (N // K), g]
    return dict(cells=[f"cell {g}" for g in range(K)], cpg=(np.arange(1, N + 1) * 997).astype(np.int64), A=A.clip(0, 1), S=rng.uniform(0.02, 0.05, (N, K)), version="synthetic")


def _counts(R, lvl, depth, rng):
    N = len(lvl); n = int(R["cpg"].max()) + 2; out = {}
    na, nb = rng.poisson(depth / 2, N), rng.poisson(depth / 2, N)
    for k, v in (("meth_a", rng.binomial(na, lvl)), ("calls_a", na), ("meth_b", rng.binomial(nb, lvl)), ("calls_b", nb)):
        x = np.zeros(n, np.int32); x[R["cpg"]] = v; out[k] = x
    return out


def W_PLATFORM_METER(seed=41, n_mix=16, depth=20, q_s=0.03, q_ref=0.0):   # 2026-12-25: q_ref 0 (stage_conv_corr.Q_REF_CONVERSION: a true count is removed entirely)
    import stage_deconv_tools as DT
    rng = np.random.default_rng(seed); R = _synth_ref(rng); K = len(R["cells"]); S = R["S"]
    sc = {"conversion": {"rate": q_s, "opportunities": 10 ** 7}}; lr = {"q_ref": q_ref, "libraries": 1}   # 2026-12-25: non-conversion from a true count (non-CpG or spike-in), never island marks (decision 2026-12-12, e8a159107)
    inside, za, zb, za_raw, applied, never = [], [], [], [], [], []
    for _ in range(n_mix):
        k = int(rng.integers(2, 5)); pick = rng.choice(K, k, replace=False); w = rng.dirichlet(np.ones(k)); f = np.zeros(K); f[pick] = w
        t = np.clip(R["A"] @ f, 1e-3, 1 - 1e-3); pv = np.minimum((S ** 2) @ (f ** 2), 0.9 * t * (1 - t)); kk = t * (1 - t) / pv - 1
        atl = rng.beta(t * kk, (1 - t) * kk); m = (atl - q_ref) / (1 - q_ref); obs = np.clip(m + (1 - m) * q_s, 0, 1)   # the sample's own non-conversion
        G = _counts(R, obs, depth, rng)
        o = DT.read(G, ref=R, layout=None, sweeps=40, seed=1, site_counts=sc, lab_ref=lr)
        cells = {c["cell"]: c for c in o["cells"]}; applied.append(bool((o.get("laboratory_correction") or {}).get("applied")))
        never.append(o["instrument"].get("applied") is False)
        for j in pick: c = cells[R["cells"][j]]; inside.append(abs(c["share"] - f[j]) <= 2 * c["se"])
        za.append(o["instrument"]["a"] / max(o["instrument"]["a_se"], 1e-12)); zb.append((o["instrument"]["b"] - 1) / max(o["instrument"]["b_se"], 1e-12))
        o2 = DT.read(G, ref=R, layout=None, sweeps=20, seed=1)   # no correction given: the meter must see the laboratory's line
        za_raw.append(o2["instrument"]["a"] / max(o2["instrument"]["a_se"], 1e-12))
    za, zb, za_raw = map(np.array, (za, zb, za_raw)); sem = lambda v: v.std(ddof=1) / math.sqrt(len(v)); cov = float(np.mean(inside)); se_c = math.sqrt(P_IN * (1 - P_IN) / len(inside))
    fit = DT.fit_v3(np.array([0.5, 0.4, 0.6, 0.55]), np.full(4, 10.0), np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.3], [0.6, 0.5]]), np.full((4, 2), 0.03), 1.0)
    checks = dict(correction_applied=all(applied), line_never_applied=all(never) and fit["a"] == 0.0 and fit["b"] == 1.0 and fit.get("line_applied") is False,
                  coverage=cov >= P_IN - 2 * se_c, meter_offset_zero=abs(za.mean()) <= 2 * sem(za), meter_gain_one=abs(zb.mean()) <= 2 * sem(zb),
                  meter_sees_uncorrected=za_raw.mean() > 2)
    return all(checks.values()), dict(checks=checks, planted=len(inside), coverage=round(cov, 3), expected=round(P_IN, 3), coverage_se=round(se_c, 3),
                                      meter_z_a=round(float(za.mean()), 3), meter_z_b=round(float(zb.mean()), 3), meter_z_a_uncorrected=round(float(za_raw.mean()), 2))


def W_SET_ASIDE():
    """The atlas dictionary's set-aside bits, the chain's ENCODE Blacklist bit switched off (it has its own check, W_SET_ASIDE_BLACKLIST)."""
    import stage_atlas_layers as AL
    _bl = AL.BLACKLIST; AL.BLACKLIST = None
    try: return _W_SET_ASIDE()
    finally: AL.BLACKLIST = _bl


def W_SET_ASIDE_BLACKLIST():
    """The ENCODE Blacklist bit (2026-12-14) on the synthetic atlas (13,000 CpGs on chr1 at 9 bp spacing): a planted list of two regions,
    chr1:9,000-18,000 and chr1:45,000-45,900 (BED, half-open), plus one on chr2 the atlas does not have. (a) Exactly the CpGs inside take bit 64
    (1,000 + 100) and nothing else changes; (b) they leave the readings beside the dictionary's own set-aside bits and are named; (c) with the
    file absent the bit is not named and nothing more is set aside."""
    import gzip, tempfile, stage_atlas_layers as AL, wire_checks as WC
    n = 13000; d, P = WC._WAL_atlas(n); f = os.path.join(tempfile.mkdtemp(), "bl.bed.gz")
    o = WC._WAL_POS0   # the planted regions follow the synthetic atlas wherever it sits (it was moved off the real blacklist region)
    with gzip.open(f, "wt") as fh: fh.write(f"chr1\t{o + 9000}\t{o + 18000}\tHigh Signal Region\nchr1\t{o + 45000}\t{o + 45900}\tLow Mappability\nchr2\t0\t100000\tHigh Signal Region\n")
    _bl = AL.BLACKLIST
    try:
        AL.BLACKLIST = None; mk0, _ = AL.mask_index(d, n)
        AL.BLACKLIST = f; mk1, _ = AL.mask_index(d, n); bits, aside = AL.mask_bits(d)
        pos = np.arange(1, n + 1) * 9; want = ((pos >= 9000) & (pos < 18000)) | ((pos >= 45000) & (pos < 45900))
        got = (mk1[1:n + 1] & AL.BLACKLIST_BIT) > 0
        ok_a = bool((got == want).all()) and int(got.sum()) == int(want.sum()) and bool(((mk1 & ~np.uint8(AL.BLACKLIST_BIT)) == mk0).all())
        ok_b = bits.get(AL.BLACKLIST_BIT) == AL.BLACKLIST_NAME and bool(aside & AL.BLACKLIST_BIT)
        AL.BLACKLIST = f + ".absent"; bits2, aside2 = AL.mask_bits(d); mk2, _ = AL.mask_index(d, n)
        ok_c = AL.BLACKLIST_BIT not in bits2 and bool((mk2 == mk0).all())
    finally: AL.BLACKLIST = _bl
    return ok_a and ok_b and ok_c, dict(in_regions=int(got.sum()), expected=int(want.sum()), checks=dict(exact=ok_a, named=ok_b, absent=ok_c))


def _W_SET_ASIDE():
    import stage_atlas_layers as AL, stage_law_sphere as LS, wire_checks as WC
    n = 13000; d, P = WC._WAL_atlas(n); rng = np.random.default_rng(3)
    C = {k: rng.integers(1, 9, n + 2).astype(np.float64) for k in ("err", "opp", "meth_a", "calls_a", "meth_b", "calls_b", "held", "unm", "loose", "gerr", "gopp")}
    before = {k: v.copy() for k, v in C.items()}; mk, _ = AL.mask_index(d, n); bits, aside = AL.mask_bits(d); sel = (mk & aside) > 0
    want = {nm: int((before["calls_a"] + before["calls_b"])[(mk & b) > 0].sum()) for b, nm in bits.items()}
    rec = AL.apply_set_aside(C, r=d)
    zeroed = all((C[k][sel] == 0).all() and (C[k][~sel] == before[k][~sel]).all() for k in C)
    calls_ok = all(rec["by_bit"][nm]["calls"] == want[nm] for nm in want) and rec["cpgs_left_out"] == int(sel.sum()) == 1200
    names_ok = sorted(rec["set_aside_from_readings"]) == sorted(["chrX", "chrY", "chrM", "allelic candidate"])
    o = AL.read(C, r=d, shares={"X": 0.05, "Y": 0.01}, block=50, n_units=100, set_aside=rec)
    same = o["set_aside"] == {k: v for k, v in rec.items() if k != "_mask"} and o["constitutive_background"]["cpgs_set_aside"] == 1000
    umap = np.arange(n + 2) // 50; U = LS.to_units(C, umap); units_ok = U["calls_a"][int(5001 // 50)] < before["calls_a"][5000:5050].sum()
    C2 = {k: v.copy() for k, v in before.items()}; old = os.environ.pop("IAMCELL_ATLAS", None)
    try: rec2 = AL.apply_set_aside(C2, r=os.path.join(d, "no_such_atlas"))
    except Exception as e: rec2 = dict(status=f"raised {type(e).__name__}")
    finally:
        if old is not None: os.environ["IAMCELL_ATLAS"] = old
    absent_ok = rec2.get("applied") is False and all((C2[k] == before[k]).all() for k in C2)
    checks = dict(zeroed_only_set_aside=bool(zeroed), calls_recorded=bool(calls_ok), names=names_ok, atlas_layers_same_record=bool(same), units=bool(units_ok), no_atlas_no_change=bool(absent_ok))
    return all(checks.values()), dict(checks=checks, cpgs_left_out=rec["cpgs_left_out"], by_bit={k: v["calls"] for k, v in rec["by_bit"].items()}, no_atlas=rec2.get("reason") or rec2.get("status"))


def W_GOF_COV(seed=9, draws=4000):
    import stage_atlas_layers as AL, stage_deconv_tools as DT
    rng = np.random.default_rng(seed); N, K = 60, 3
    cpg = np.sort(np.concatenate([1000 + np.sort(rng.choice(80, 20, replace=False)), 50000 + np.sort(rng.choice(60, 20, replace=False)), 9000000 + rng.choice(10 ** 6, 20, replace=False)]))
    S = rng.uniform(0.03, 0.08, (N, K)); f = np.array([0.6, 0.3, 0.1]); v = (S ** 2) @ (f ** 2) + rng.uniform(0.001, 0.004, N)
    rho = [{"1": 0.4, "5": 0.3, "20": 0.15, "50": 0.05}, {}, {"2": 0.2, "10": 0.1, "100": 0.02}]
    def r_g(r, lag):
        ls = sorted(int(x) for x in r); below = [x for x in ls if x <= lag]
        return 0.0 if (not ls or not below) else float(r[str(max(below))])   # AT08: between lags the nearer below; beyond a cell's last lag its value
    reach = 100; Rm = np.eye(N)
    for i in range(N):
        for j in range(N):
            lag = abs(int(cpg[j]) - int(cpg[i]))
            if i != j and lag <= reach: Rm[i, j] = sum(f[g] ** 2 * S[i, g] * S[j, g] * r_g(rho[g], lag) for g in range(K)) / math.sqrt(v[i] * v[j])
    brute = float((Rm ** 2).sum()); s2, pairs = AL.correlated_chi2_var(cpg, S, f, v, rho)
    ok_brute = abs(s2 - brute) < 1e-9; ok_none = AL.correlated_chi2_var(cpg, S, f, v, [{}, {}, {}]) == (float(N), 0)
    Lc = np.linalg.cholesky(Rm); Z = rng.standard_normal((draws, N)) @ Lc.T; chi = (Z ** 2).sum(1)
    vh = chi.var(ddof=1); se_v = vh * math.sqrt(2.0 / (draws - 1)); ok_mc = abs(vh - 2 * s2) <= 2 * se_v
    A = rng.uniform(0, 1, (N, K)); fit = dict(f=f, b=1.0); y = A @ f + rng.normal(0, 1, N) * np.sqrt(v)
    g0 = DT.gof_v3(y, A @ f, v, A, fit); g1 = DT.gof_v3(y, A @ f, v, A, fit, S=S, cpg=cpg, rho=rho)
    ok_gof = g1["null_halfwidth_k2"] > g0["null_halfwidth_k2"] and g1["correlated_pairs"] == pairs > 0 and "independent" in g0["null_basis"] and "genome covariance" in g1["null_basis"]
    checks = dict(brute_force=ok_brute, no_correlation=ok_none, monte_carlo=bool(ok_mc), gof_widens=bool(ok_gof))
    return all(checks.values()), dict(checks=checks, sum_R2=round(s2, 4), independent=N, pairs=pairs, mc_var=round(float(vh), 2), stated_var=round(2 * s2, 2), mc_se=round(float(se_v), 2),
                                      halfwidth_independent=g0["null_halfwidth_k2"], halfwidth_covariance=g1["null_halfwidth_k2"])


def _guarded(src, calls, flag):
    """Every call to a name in `calls` sits under an `if` whose test names `flag`."""
    T = ast.parse(src); par = {}
    for n in ast.walk(T):
        for c in ast.iter_child_nodes(n): par[c] = n
    hits, bad = 0, []
    for n in ast.walk(T):
        if isinstance(n, ast.Call):
            nm = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else None)
            if nm in calls or ast.unparse(n.func) in calls:
                hits += 1; p = n; ok = False
                while p in par:
                    p = par[p]
                    if isinstance(p, (ast.If, ast.IfExp)) and flag in ast.unparse(p.test): ok = True; break
                    if isinstance(p, ast.FunctionDef): break
                if not ok: bad.append(f"{nm} at line {n.lineno}")
    return hits, bad


def W_RETIRED():
    rs = open(os.path.join(HERE, "MethylPhys_Interface", "run_sample.py"), encoding="utf-8").read(); T = ast.parse(rs)
    main = next(n for n in T.body if isinstance(n, ast.FunctionDef) and n.name == "main"); msrc = ast.get_source_segment(rs, main)
    fc = msrc[msrc.index("if a.full_chain:"): msrc.index("a._full_chain = dict(on=on, not_run=skip)")]
    code_lines = "\n".join(l.split("#")[0] for l in fc.split("\n"))
    off_button = not any(s in code_lines for s in ("seq_copies = True", "info_sphere = True", "territories = True", "genome_globe = True", '"sky")'))
    # The retired sequencing readings stay behind the old_readings flag. The array per-cell Met-A and C-Score (read_in_mix, cscore_in_mix) were restored
    # on purpose for arrays only (run_sample.py: d45ead0 had removed them with the flag and left arrays with no per-cell reading): each call must sit
    # under an array-only test (one that refuses the sequencing route, naming _seqv), so it can never run on a sequenced sample.
    # The signed-off restore (commit 106900801): the signed-off Met-A whole reading, territories, C-Score sky, sequencing reference record and
    # sequencing globe were taken out on 12-10 without a failing known answer and restored beside the law readings, so they are no longer retired: the check
    # now requires them PRESENT on the sequencing route, and only the two older sky drawings stay behind the old_readings flag.
    h1, b1 = _guarded(msrc, {"atlas_sky_png", "changes_sky_png"}, "old_readings")
    restored_present = all(s in msrc for s in ("SA.read_whole(", "SA.sequencing_reference(", "RG.build(", "cscore_sky("))
    h1a, b1a = _guarded(msrc, {"read_in_mix", "cscore_in_mix"}, "_seqv"); h1 += h1a; b1 = b1 + b1a
    # The library floor: retired. Every remaining call must be behind its flag; no call left at all is the stricter state and passes.
    h2, b2 = _guarded(msrc, {"library_floor", "copy_distribution"}, "library_floor")
    site = next(n for n in T.body if isinstance(n, ast.FunctionDef) and n.name == "_site_counts"); ssrc = ast.get_source_segment(rs, site)
    no_v21_key = "clock_cpgs" in ssrc   # the signed-off restore brought back the signed-off site counts, which place sites by the v2.1 key (the signed-off Met-A reads at v2.1's sites); the clock sites must still be counted
    chain = [os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith(".py") and not f.startswith(("wire_check", "build_", "dev_"))] + [os.path.join(HERE, "MethylPhys_Interface", "run_sample.py")]
    dens = [os.path.basename(p) for p in chain if "density_standardized(" in open(p, encoding="utf-8").read() or "density_on_law(" in open(p, encoding="utf-8").read()]
    v4 = open(os.path.join(HERE, "stage_v4.py"), encoding="utf-8").read(); q0 = open(os.path.join(HERE, "stage_q0_intake.py"), encoding="utf-8").read()
    no_shape = "shape_check(" not in v4 and "shape_check(" not in rs
    no_q07 = not any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "chk" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "Q0.7 specimen" for n in ast.walk(ast.parse(q0)))
    checks = dict(off_button=off_button, old_readings_guarded=(not b1), restored_signed_off_present=restored_present, library_floor_guarded=(not b2), no_older_atlas_key=no_v21_key,
                  density_retired=not dens, shape_check_retired=no_shape, specimen_gate_retired=no_q07)
    return all(checks.values()), dict(checks=checks, old_calls=h1, array_only_calls=h1a, library_floor_calls=h2, unguarded=b1 + b2, density_left_in=dens)


def W_FRAG_PUBLISHED(seed=13):
    import stage_fragments as SF
    rng = np.random.default_rng(seed); pos = np.unique(rng.integers(1, 300_000, 5000)); lo, hi = SF.windows(pos); n = (hi - lo).astype(float)
    a = SF.window_summary({"chr1": pos}); b = SF.window_summary({"chr1": pos}, published={"chr1": n}, column="frag_window")
    pert = n.copy(); idx = rng.choice(len(n), 500, replace=False); pert[idx] += 1; c = SF.window_summary({"chr1": pos}, published={"chr1": pert}, column="frag_window")
    checks = dict(recomputed_when_absent=a["source"].startswith("recomputed") and "recomputation_check" not in a,
                  published_when_present=b["source"].startswith("the atlas v3 sites layer") and b["recomputation_check"]["agree_share"] == 1.0,
                  check_counts_disagreement=abs(c["recomputation_check"]["agree_share"] - round(1 - 500 / len(n), 6)) < 1e-9 and c["cpgs_per_window"]["mean"] == round(float(pert.mean()), 4),
                  column_found=SF.published_window_column(["cpg", "pos", "territory", "array", "mask", "frag_win167"]) == "frag_win167" and SF.published_window_column(["cpg", "pos", "mask"]) is None)
    return all(checks.values()), dict(checks=checks, agree_perturbed=c["recomputation_check"]["agree_share"])


def W_CLOCK_V3():
    import stage_entropy_law as SE, pandas as pd
    cp, what = SE.clock_cpgs(); shipped = len(cp) > 0 and cp == sorted(set(cp)) and all(isinstance(x, int) for x in cp)
    d = tempfile.mkdtemp(); pc = os.path.join(d, "p.csv"); kp = os.path.join(d, "k.parquet"); out = os.path.join(d, "o.csv")
    open(pc, "w").write("# planted\nprobe,delta,beta0\ncg1,0.1,0.01\ncg2,0.2,0.02\ncg3,0.3,0.03\n")
    pd.DataFrame(dict(probe=["cg1", "cg2", "cg9"], chrom_hg19=["chr1", "chr2", "chr3"], pos_hg19=[10, 20, 30], loyfer_cpg_index=[111, 222, 999])).to_parquet(kp)
    r = SE.build_clock_key(pc, kp, out); cp2, _ = SE.clock_cpgs(out)
    checks = dict(shipped_file=shipped, builder=(r["probes"] == 3 and r["keyed"] == 2 and cp2 == [111, 222]))
    return all(checks.values()), dict(checks=checks, clock_cpgs=len(cp), what=what)


def W_LAWREF_MAIN(seed=17):
    import stage_deconv_tools as DT, stage_seq_atlas as SQ, stage_v4 as V4, pandas as pd, wire_checks_lawref as WL
    R = DT.load_v3(); dsr = SQ.deconv_reference_v3()
    if R is None or dsr is None: return False, dict(reason="deconv_reference_v3.parquet missing")
    rng = np.random.default_rng(seed); lay = WL._layout(R["A"], rng); AL_, used, _ = DT.law_reference(R["A"], lay)
    (Rl, M), rec = DT.law_reference_v3(dsr, layout=lay)
    mu = Rl["mu"]; idx = [int(float(k)) for k in mu.index]; pos = {c: i for i, c in enumerate(R["cpg"].tolist())}; rows = [pos[c] for c in idx]
    cols = [R["cells"].index(c) for c in mu.columns]; got = mu.to_numpy(float); want = AL_[np.ix_(rows, cols)]; meas = R["A"][np.ix_(rows, cols)]
    u = used[np.ix_(rows, cols)]; law_ok = float(np.abs(got[u] - want[u]).max()) < 1e-12; loose_ok = float(np.abs(got[~u] - meas[~u]).max()) < 1e-6
    sd_ok = Rl["sd"].equals(dsr[0]["sd"])
    f = np.zeros(len(R["cells"])); f[[0, 5, 9]] = [0.5, 0.3, 0.2]; lvl = AL_ @ f
    y = pd.Series(lvl, index=[str(int(c)) for c in R["cpg"]]); cnt = pd.Series(np.full(len(lvl), 30.0), index=y.index)
    r = V4.stage_d21(y, None, sequencing=True, seqref=(Rl, M), counts=cnt); sh = {c["cell"]: c["share"] for c in r.get("cells") or []}
    read_ok = all(abs(sh[R["cells"][j]] - f[j]) < 0.02 for j in (0, 5, 9))
    old = os.environ.pop("IAMCELL_ATLAS", None)
    try: back, rec0 = DT.law_reference_v3(dsr)
    finally:
        if old is not None: os.environ["IAMCELL_ATLAS"] = old
    fallback_ok = back is dsr and rec0["reference"] == "measured levels" and "not available" in rec0["reason"]
    checks = dict(law_levels=law_ok, loose_levels=bool(loose_ok), spread=bool(sd_ok), stage_d21_reads=read_ok, fallback=fallback_ok, main=DT.LAW_REFERENCE_MAIN is True)
    return all(checks.values()), dict(checks=checks, law_levels_used=rec["law_levels_used"], cells_on_the_law=rec["cells_on_the_law"], planted={R["cells"][j]: round(sh[R["cells"][j]], 4) for j in (0, 5, 9)})


CHECKS = dict(W_PLATFORM_METER=W_PLATFORM_METER, W_SET_ASIDE=W_SET_ASIDE, W_SET_ASIDE_BLACKLIST=W_SET_ASIDE_BLACKLIST, W_GOF_COV=W_GOF_COV, W_RETIRED=W_RETIRED, W_FRAG_PUBLISHED=W_FRAG_PUBLISHED,
              W_CLOCK_V3=W_CLOCK_V3, W_LAWREF_MAIN=W_LAWREF_MAIN)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    sys.exit(1 if bad else 0)
