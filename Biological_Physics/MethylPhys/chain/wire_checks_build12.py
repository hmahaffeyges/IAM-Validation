#!/usr/bin/env python3
"""wire_checks_build12.py - planted checks of the twelve rows built 2026-12-11 (instrument database rows B18, B15, B10, AT20, AT21, V01, V02,
V04, V05, S02). Each check builds a synthetic input with a KNOWN answer, runs the built function and judges it by its own uncertainty, k = 2
(the agreed bar; the bars were written before the first run: BARS_BUILD12_2026-12-11.md). Registered in wire_checks.CHECKS; also runnable
alone:  python3 wire_checks_build12.py [W_BLOCKS ...]
W_BLOCKS          B18: written blocks at all-bare and unwritten blocks at all-held CpGs equal the law's exact expectation (null) and the planted
                  count over it (planted), the sample's background read by the fragment channel's own pass.
W_ANOMALOUS       B15: stage 1 flags at the law's exact rate; planted blocks in one cell's molecules are flagged and named to that cell.
W_JOINT_UNKNOWN   B10: a hidden column with law states, solved jointly across 40 plasmas: shares unbiased and covered, states recovered,
                  cross-validated detection at its derived null 1/2.
W_LABSPLIT_BUILD  AT20: two synthetic laboratories: uniform terms recovered, z on 1 outside a planted regional block, the block's z recovered;
                  the chain's reader reads the built files.
W_SIMSET          AT21: the simulation-set generator through stage_percell_law.read and the signed-off NNLS: scores and shares recovered.
W_DYAD            V01: dyad triple on the law and with coupled strands.
W_SUDDEN          V02: restore balance by region on the law and near the sudden point; the push inverts the slow-write rule.
W_COIN            V04: ATP by cell type: the law's own constants without a measured ATP; the law at a measured ATP.
W_DONOR           V05: methyl-donor pressure arithmetic.
W_SAFEGUARDS      S02: claim scan, development labels, scope and red flags on planted reports and bundles.
"""
import os, sys, json, math, tempfile, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def _within(est, true, se, k=2.0):
    return est is not None and abs(float(est) - float(true)) <= k * float(se)


def _qbis(e):
    """The per-call loss at a maintained CpG in the planted copies: the law's held error itself, per site (stated here independently of the chain)."""
    return np.clip(np.asarray(e, float), 0.0, 1.0)


# ---------------------------------------------------------------- B18 / B15: a tiny atlas with held, bare and interleaved bare + marker CpGs
def _blocks_world(seed):
    import stage_law_constants as LC, pandas as pd
    from wire_checks_fragments import _atlas
    rng = np.random.default_rng(seed); cells = ["cd4 t cells", "cd8 t cells", "monocytes"]; share = np.array([0.3, 0.2, 0.5])
    dic = {"cd4 t cells": dict(L=0.15, kappa=0.80), "cd8 t cells": dict(L=0.20, kappa=0.85), "monocytes": dict(L=0.25, kappa=0.90)}
    NH, NB, R = 2000, 1000, 100; NI = R * 12; N = NH + NB + NI; cpg = np.arange(1, N + 1); pos = cpg * 50
    cls = np.zeros((3, N), np.int8); cls[:, :NH] = 1; cls[:, NH:NH + NB] = 2
    inter = np.arange(NH + NB, N); seg = (inter - NH - NB) % 12; cls[:, inter[seg < 6]] = 2; cls[:, inter[seg >= 6]] = 3
    x250 = (rng.uniform(0.1, 0.9, (3, N)) * 250).astype(np.uint16); x = np.clip(x250 / 250.0, 1e-3, 1.0)
    allbare = cpg[(cls == 2).all(0)]
    percell = dict(cells=np.array(cells), cls=cls[:, :1], x250=x250[:, :1], lvl=np.zeros((3, 1), np.uint16), cpg=np.array([1]), run_lo=np.array([1]),
                   run_hi=np.array([1]), run_cell=np.array([0]), run_kind=np.array([1]), allbare=allbare)
    r = _atlas(tempfile.mkdtemp(), cells, cpg, pos, cls=cls, x250=x250, dictionary=dic, percell=percell)
    q = np.stack([_qbis(LC.EPS_LAB(LC.EPS_DOMAIN(x[g], dic[c]["L"]))) for g, c in enumerate(cells)])
    s = np.stack([LC.STRAY_DOMAIN(x[g], dic[c]["L"], dic[c]["kappa"]) for g, c in enumerate(cells)])
    mk = cpg[inter[seg >= 6]]; typ = np.arange(len(mk)) % 3; mu = np.full((len(mk), 3), 0.1); mu[np.arange(len(mk)), typ] = 0.9
    dref = (pd.DataFrame(mu, index=[str(v) for v in mk], columns=cells), cells)
    return dict(rng=rng, cells=cells, share=share, dic=dic, NH=NH, NB=NB, R=R, N=N, r=r, q=q, s=s, mk=mk, mu=mu, dref=dref, inter0=NH + NB)


def _blocks_draw(W, n_held=40000, n_bare=40000, n_inter=20000, bg=0.003, plant_bare=0, plant_held=0, plant_inter_cell=None, plant_inter=0):
    """Molecules drawn whole: held molecules (12 calls) at 1 - q, bare molecules (8 calls) at s + bg, interleaved molecules (6 bare + 6 marker
    calls). Planted: plant_bare fully written bare molecules, plant_held fully unwritten held molecules, plant_inter interleaved molecules of
    one cell with their 6 bare calls all written. Returns lines and the planted counts."""
    rng, q, s, mu = W["rng"], W["q"], W["s"], W["mu"]; share = W["share"]; lines = []
    own = rng.choice(3, n_held, p=share)
    for k_, g in enumerate(own):
        a = int(rng.integers(1, W["NH"] - 12)); pat = "T" * 12 if k_ < plant_held else "".join("T" if u < v else "C" for u, v in zip(rng.random(12), q[g, a - 1:a + 11]))
        lines.append(f"chr1\t{a}\t{pat}\t1")
    own = rng.choice(3, n_bare, p=share)
    for k_, g in enumerate(own):
        a = int(rng.integers(W["NH"] + 1, W["NH"] + W["NB"] - 8)); pp = np.clip(s[g, a - 1:a + 7] + bg, 0, 1)
        pat = "C" * 8 if k_ < plant_bare else "".join("C" if u < v else "T" for u, v in zip(rng.random(8), pp))
        lines.append(f"chr1\t{a}\t{pat}\t1")
    own = rng.choice(3, n_inter, p=share); planted = 0
    for g in own:
        r_ = int(rng.integers(0, W["R"])); a = W["inter0"] + r_ * 12 + 1; pp = np.clip(s[g, a - 1:a + 5] + bg, 0, 1)
        if plant_inter_cell is not None and g == plant_inter_cell and planted < plant_inter: bp = "C" * 6; planted += 1
        else: bp = "".join("C" if u < v else "T" for u, v in zip(rng.random(6), pp))
        mp = "".join("C" if u < v else "T" for u, v in zip(rng.random(6), mu[r_ * 6:(r_ + 1) * 6, g]))
        lines.append(f"chr1\t{a}\t{bp + mp}\t1")
    return lines, planted


def _blocks_tables(W):
    import stage_fragments as SF, stage_iamcell_atlas as V3, stage_percell_law as PL
    os.environ["IAMCELL_ATLAS"] = W["r"]; V3._sha_ok.clear()
    try:
        params = PL.cell_params(W["cells"]); T = SF.atlas_tables(W["cells"], params, chroms=("chr1",), allbare=PL.load_ref()["allbare"])
    finally: os.environ.pop("IAMCELL_ATLAS", None)
    return T


def W_BLOCKS(seed=31):
    import stage_fragments as SF, stage_blocks as SB
    W = _blocks_world(seed); T = _blocks_tables(W); sh = {c: float(v) for c, v in zip(W["cells"], W["share"])}
    res = {}
    for arm, kw in (("null", dict()), ("planted", dict(plant_bare=60, plant_held=60))):
        lines, _ = _blocks_draw(W, n_inter=0, **kw)
        bg = SF.pat_pass(lines, sh, T, None, L=0.2)["background"]            # the sample's own background term, read by the fragment channel
        o = SB.second_pass(lines, sh, T, None, bg)["blocks"]; res[arm] = (o, bg.get("excess_per_million"))
    nb, nh = res["null"][0]["written_blocks_at_all_bare"], res["null"][0]["unwritten_blocks_at_all_held"]
    pb, ph = res["planted"][0]["written_blocks_at_all_bare"], res["planted"][0]["unwritten_blocks_at_all_held"]
    checks = dict(null_bare=_within(nb["blocks"], nb["law_expected"], nb["excess_se"]), null_held=_within(nh["blocks"], nh["law_expected"], nh["excess_se"]),
                  planted_bare=_within(pb["excess"], 60, pb["excess_se"]), planted_held=_within(ph["excess"], 60, ph["excess_se"]),
                  background_from_sample=res["null"][0]["background_source"].startswith("the sample's own"))
    info = dict(checks=checks, **{f"{a}_{side}": {k: o[k] for k in ("molecules", "blocks", "law_expected", "excess", "excess_se", "state")}
                                  for a in ("null", "planted") for side, o in (("bare", res[a][0]["written_blocks_at_all_bare"]), ("held", res[a][0]["unwritten_blocks_at_all_held"]))},
                background_per_million={a: res[a][1] for a in res}, planted=60)
    return all(checks.values()), info


def W_ANOMALOUS(seed=37, n_plant=60):
    import stage_fragments as SF, stage_blocks as SB
    W = _blocks_world(seed); T = _blocks_tables(W); sh = {c: float(v) for c, v in zip(W["cells"], W["share"])}
    out = {}
    for arm, kw in (("null", dict()), ("planted", dict(plant_inter_cell=2, plant_inter=n_plant))):
        lines, planted = _blocks_draw(W, n_held=20000, n_bare=20000, n_inter=30000, **kw)
        bg = SF.pat_pass(lines, sh, T, W["dref"], L=0.2)["background"]
        out[arm] = (SB.second_pass(lines, sh, T, W["dref"], bg)["anomalous"], planted)
    A0, A1 = out["null"][0], out["planted"][0]; planted = out["planted"][1]
    s0, s1 = A0["stage1"], A1["stage1"]; c1 = A1["stage2"]["cells"]; c0 = A0["stage2"]["cells"] if A0["stage2"].get("status") == "OK" else {}
    n1 = A1["stage2"]["flagged_with_markers"]; mono = c1["monocytes"]
    known_mono = (planted + mono["law_expected_flags"]) / n1                       # the planted molecules plus monocytes' own law flags, over all flagged with markers
    se_mono = math.sqrt(known_mono * (1 - known_mono) / n1 + float(mono["flagged_share_se"]) ** 2)   # register CHECK FIXES: the reading's own assignment uncertainty with the count's
    checks = dict(stage1_null=_within(s0["flagged"], s0["law_expected"], s0["excess_se"]), stage1_planted=_within(s1["excess"], planted, s1["excess_se"]),
                  stage2_named=_within(mono["flagged_share"], known_mono, se_mono),
                  stage2_null_per_cell=all(_within(v["flagged_assigned"], v["law_expected_flags"], max(math.sqrt(max(v["law_expected_flags"], 1.0)), 1.0)) for v in c0.values()) if c0 else True)
    return all(checks.values()), dict(checks=checks, null_stage1=s0, planted_stage1=s1, planted_count=planted, monocyte_share=mono["flagged_share"],
                                      monocyte_known=round(known_mono, 4), monocyte_se=round(se_mono, 4), planted_cells=c1, null_cells=c0,
                                      max_posterior_median=A1["stage2"].get("max_posterior_median"))


# ---------------------------------------------------------------- B10: the joint unknown component
def _ju_world(rng, nS=40, K=8, N=1500, depth=15, hidden=True):
    import stage_deconv_tools as DT, stage_law_constants as LC
    A = np.clip(rng.beta(0.6, 2.5, (N, K)), 0.01, 0.99); top = np.arange(N) % K; A[np.arange(N), top] = np.clip(rng.beta(6, 1.5, N), 0.5, 0.99)
    S = np.full((N, K), 0.03); x = rng.uniform(0.05, 0.9, N); L = rng.uniform(0.1, 0.3, nS)
    U = np.stack([DT.unknown_states(x, l, LC.KAPPA_POOLED) for l in L])                 # plasmas x markers x 3: the law's three levels
    z = rng.choice(3, N, p=[0.45, 0.45, 0.10]); Y = np.zeros((nS, N)); Nn = np.zeros((nS, N)); fu = np.zeros(nS)
    for s in range(nS):
        k = int(rng.integers(2, 7)); pick = rng.choice(K, k, replace=False); w = rng.dirichlet(np.ones(k)); f = np.zeros(K); f[pick] = w
        u = float(rng.uniform(0.05, 0.25)) if hidden else 0.0; fu[s] = u; f = f * (1 - u)
        lvl = np.clip(A @ f + u * U[s][np.arange(N), z], 1e-4, 1 - 1e-4)
        pv = np.minimum((S ** 2) @ (f ** 2), 0.9 * lvl * (1 - lvl)); t = lvl * (1 - lvl) / np.maximum(pv, 1e-12) - 1; lvl = rng.beta(lvl * t, (1 - lvl) * t)
        n = rng.poisson(depth, N); Nn[s] = n; Y[s] = np.where(n > 0, rng.binomial(n, lvl) / np.maximum(n, 1), 0.0)
    return A, S, U, z, Y, Nn, fu


def W_JOINT_UNKNOWN(seed=41, nS=40):
    import stage_joint_unknown as JU
    rng = np.random.default_rng(seed); out = {}
    for arm in ("null", "planted"):
        A, S, U, z, Y, Nn, fu = _ju_world(rng, nS=nS, hidden=(arm == "planted"))
        out[arm] = (JU.read(Y, Nn, A, S, U, [f"c{i}" for i in range(A.shape[1])], boot=200, seed=seed), z, fu)
    r1, z1, fu1 = out["planted"]; r0 = out["null"][0]
    sh = np.array(r1["share"]); d = sh - fu1; bias_ok = abs(d.mean()) <= 2 * d.std(ddof=1) / math.sqrt(len(d))
    cov = float(np.mean([a <= t <= b for (a, b), t in zip(r1["interval_95"], fu1)])); cov_ok = cov >= 0.95 - 2 * math.sqrt(0.95 * 0.05 / len(fu1))
    res = r1["_resolved"]; wrong = float(np.mean(r1["_states"][res] != z1[res])) if res.any() else 1.0; nres = int(res.sum())
    st_ok = wrong <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / max(nres, 1))
    D0, D1 = r0["detection"], r1["detection"]
    checks = dict(planted_bias=bias_ok, planted_coverage=cov_ok, planted_states=st_ok, null_not_detected=abs(D0["T"] - 0.5) <= 2 * D0["se"],
                  planted_detected=D1["T"] - 0.5 > 2 * D1["se"])
    return all(checks.values()), dict(checks=checks, planted_mean_bias=round(float(d.mean()), 5), planted_bias_sem=round(float(d.std(ddof=1) / math.sqrt(len(d))), 5),
                                      planted_coverage=round(cov, 3), coverage_limit=round(0.95 - 2 * math.sqrt(0.95 * 0.05 / len(fu1)), 3),
                                      resolved_markers=nres, wrong_state_share_resolved=round(wrong, 4), wrong_limit=round(0.05 + 2 * math.sqrt(0.05 * 0.95 / max(nres, 1)), 4),
                                      null_detection=D0, planted_detection=D1, null_mean_share=r0["mean_share"], planted_states_read=r1["states"],
                                      planted_states_true={s_: int((z1 == j).sum()) for j, s_ in enumerate(("held", "bare", "coin"))}, iterations=(r0["iterations"], r1["iterations"]))


# ---------------------------------------------------------------- AT20: the laboratory-split map builder
def W_LABSPLIT_BUILD(seed=43, libs=3, NH=2000, NB=1000, block=150, held_term=1.15, bare_term=0.90, block_factor=1.6, sd_lib=0.10):
    import build_lab_split as BL, stage_atlas_layers as AL
    from wire_checks import _manifest_dir
    rng = np.random.default_rng(seed); N = NH + NB; held_u = np.arange(N) < NH
    r_true = np.where(held_u, 0.05, 0.013) * np.exp(rng.normal(0, 0.3, N)); fac = np.where(held_u, held_term, bare_term); fac[:block] *= block_factor
    def lab(f):
        n = np.where(held_u, rng.poisson(600, (libs, N)), rng.poisson(1500, (libs, N))).astype(float)
        p = np.clip(r_true * f * np.exp(rng.normal(0, sd_lib, (libs, N))), 0, 0.9); k = rng.binomial(n.astype(int), p).astype(float); return k, n
    kA, nA = lab(1.0); kB, nB = lab(fac)
    hm = held_u.astype(float); bm = 1 - hm
    held = {"X": (kA * hm, nA * hm, kB * hm, nB * hm)}; bare = {"X": (kA * bm, nA * bm, kB * bm, nB * bm)}
    d = tempfile.mkdtemp(); S = BL.build(["X"], held, bare, d); z = np.load(os.path.join(d, "tier0/labsplit/labsplit_X.npz"))["z"].astype(float)
    h, b = S["X"]["held"], S["X"]["bare"]
    ok1 = _within(h["ln_ratio"], math.log(held_term), h["ln_ratio_se"]) and _within(b["ln_ratio"], math.log(bare_term), b["ln_ratio_se"])
    out = np.isfinite(z) & (np.arange(N) >= block); n_out = int(out.sum()); z2 = float(np.mean(z[out] ** 2)); big = float(np.mean(np.abs(z[out]) > 3))
    p3 = math.erfc(3 / math.sqrt(2)); ok2 = abs(z2 - 1) <= 2 * math.sqrt(2.0 / n_out) and abs(big - p3) <= 2 * math.sqrt(p3 * (1 - p3) / n_out)
    # the block's expected z, unit by unit, from the counts and the person variances the builder measured
    K_A, N_A, K_B, N_B = kA.sum(0), nA.sum(0), kB.sum(0), nB.sum(0)
    rr = (K_A + K_B) / (N_A + N_B * math.exp(h["ln_ratio"])); rbb = rr * math.exp(h["ln_ratio"])
    var = (1 - rr) / (N_A * rr) + (1 - rbb) / (N_B * rbb) + h["person_variance_A"] + h["person_variance_B"]
    blk = np.arange(block)[np.isfinite(z[:block])]; zexp = math.log(block_factor) / np.sqrt(var[blk]); dz = z[blk] - zexp
    ok3 = abs(float(dz.mean())) <= 2 / math.sqrt(len(blk))
    _manifest_dir(d); rd = AL.lab_split(d, where={"loss": {"places": [{"unit": 5}, {"unit": NH + 7}]}}, n_units=N)
    zz = [p_["z"]["X"] for p_ in rd["places"]["rows"]]
    ok4 = rd["status"] == "OK" and rd["places"]["status"] == "OK" and zz == [round(float(z[5]), 3), round(float(z[NH + 7]), 3)] and rd["cell_types"]["X"]["KA5_held_ln_ratio"] == h["ln_ratio"]
    checks = dict(uniform_terms=ok1, outside_block_on_1=ok2, block_z=ok3, reader_round_trip=ok4)
    return all(checks.values()), dict(checks=checks, held_ln_ratio=(h["ln_ratio"], h["ln_ratio_se"], round(math.log(held_term), 6)), bare_ln_ratio=(b["ln_ratio"], b["ln_ratio_se"], round(math.log(bare_term), 6)),
                                      mean_z2_outside=round(z2, 4), limit=round(2 * math.sqrt(2.0 / n_out), 4), share_gt3_outside=round(big, 5), expected_gt3=round(p3, 5),
                                      block_mean_dz=round(float(dz.mean()), 4), block_limit=round(2 / math.sqrt(len(blk)), 4), reader_places=zz, person_source=h["person_source_A"])


# ---------------------------------------------------------------- AT21: the simulation-set generator through the chain's per-cell stage
def _simset_one(seed, person_noise, held_X=1.3, shares=(0.6, 0.4)):
    import stage_percell_law as S, stage_simulation_set as G, stage_deconv_v21 as D21
    from wire_checks import _atlas_dir, _lab
    R, K, Gp, NB = 400, 5, 3, 8000
    per = 2 * (K + Gp); n = R * per; N = n + NB; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.full((2, n), 3, np.int8); lvl = np.full((2, n), 65535, np.uint16); x = np.full((2, N), 0.30); x[:, n:] = 0.20; lo, hi, rc, rk = [], [], [], []
    for r_ in range(R):
        a = r_ * per; cls[0, a:a + K] = 1; cls[1, a:a + K] = 2; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(1)
        b = a + K + Gp; cls[0, b:b + K] = 2; cls[1, b:b + K] = 1; lo.append(cpg[b]); hi.append(cpg[b + K - 1]); rc.append(0); rk.append(2)
        lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(1); rk.append(2); lo.append(cpg[b]); hi.append(cpg[b + K - 1]); rc.append(1); rk.append(1)   # Y's own runs
    lvl[cls == 3] = 32767
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x[:, :n] * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.arange(n + 1, N + 1, dtype=np.int64))
    par = {"X": dict(L=0.20, kappa=0.70), "Y": dict(L=0.30, kappa=0.90)}
    d = _atlas_dir(["X", "Y"], {"x250": (np.arange(1, N + 1), (x * 250).astype(np.uint16))}, par)
    cfull = np.concatenate([cls, np.full((2, NB), 2, np.int8)], 1)
    with _lab(1.0):
        lines, key = G.generate(cfull, x, {0: par["X"], 1: par["Y"]}, shares, N, seed=seed, held_factor=[held_X, 1.0], person_noise=person_noise, cells=["X", "Y"])
        out = S.read(lines, {"X": shares[0], "Y": shares[1]}, ref=ref, r=d)
        Q, Sb, _ = G.law_levels(cfull, x, {0: par["X"], 1: par["Y"]})
    # shares by the signed-off weighted NNLS at the run CpGs (each run separates X from Y), from the generated molecules' own counts
    meth = np.zeros(N + 2); calls = np.zeros(N + 2)
    for ln_ in lines:
        _, i0, pat, _ = ln_.split("\t"); i0 = int(i0); a = np.frombuffer(pat.encode(), np.uint8)
        idx = i0 + np.nonzero(a != 46)[0]; calls[idx] += 1; meth[idx] += (a[a != 46] == 67)
    mk = np.nonzero((cls[0] != 3) & (calls[1:n + 1] > 0))[0]
    Alev = np.where(cfull[:, mk] == 1, 1 - Q[:, mk], Sb[:, mk]).T
    f = D21._solve(meth[mk + 1] / calls[mk + 1], Alev, np.full(Alev.shape, 0.01), 0.0, n=calls[mk + 1]); f = f / f.sum()
    c = out["cells"]
    return dict(A=[c["X"]["held"]["A_cell"], c["Y"]["held"]["A_cell"]], B=[c["X"]["bare"]["B_cell"], c["Y"]["bare"]["B_cell"]], key=key, shares=list(f))


def W_SIMSET(seeds=10, seed0=1):
    import stage_known_limits as KL   # the stated known limits (Handbook rows B01 and B17)
    res = {}
    for arm, pn in (("law", False), ("person", True)):
        R = [_simset_one(s, pn) for s in range(seed0, seed0 + seeds)]
        tA = np.array([r["key"]["effective_held"] for r in R]); tB = np.array([r["key"]["effective_bare"] for r in R])
        dA = np.array([r["A"] for r in R]) - tA; dB = np.array([r["B"] for r in R]) - tB; dS = np.array([r["shares"] for r in R]) - np.array([r["key"]["shares"] for r in R])
        sem = lambda v: v.std(0, ddof=1) / math.sqrt(len(v))
        res[arm] = dict(A_mean=np.round(np.array([r["A"] for r in R]).mean(0), 4).tolist(), A_known=np.round(tA.mean(0), 4).tolist(), dA=np.round(dA.mean(0), 4).tolist(), dA_sem=np.round(sem(dA), 4).tolist(),
                        B_mean=np.round(np.array([r["B"] for r in R]).mean(0), 4).tolist(), B_known=np.round(tB.mean(0), 4).tolist(), dB=np.round(dB.mean(0), 4).tolist(), dB_sem=np.round(sem(dB), 4).tolist(),
                        dShare=np.round(dS.mean(0), 5).tolist(), dShare_sem=np.round(sem(dS), 5).tolist(),
                        ok_A=bool(np.all(np.abs(dA.mean(0)) <= 2 * sem(dA))), ok_B=bool(np.all(np.abs(dB.mean(0)) <= KL.LIMITS["NEIGHBOUR_BARE_CARRY"] + 2 * sem(dB))), ok_S=bool(np.all(np.abs(dS.mean(0)) <= KL.LIMITS["SHARE_CARRY"] + 2 * sem(dS))))
    checks = {f"{a}_{k}": res[a][k] for a in res for k in ("ok_A", "ok_B", "ok_S")}
    return all(checks.values()), dict(checks=checks, **res)


# ---------------------------------------------------------------- V01, V02, V04, V05
def W_DYAD(seed=47, n=60000, L=0.2):
    import stage_sphere_inputs as SI, stage_law_constants as LC
    rng = np.random.default_rng(seed); x = rng.uniform(0.1, 0.9, n); e = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(x, L)), float); q = _qbis(e)
    a, b = rng.random(n) < q, rng.random(n) < q; nM, nH, nU = (~a & ~b).astype(float), (a ^ b).astype(float), (a & b).astype(float)
    r = SI.dyad_triple(nM, nH, nU, x=x, L=L); law = r["law"]["shares"]
    ok1 = all(_within(r["shares"][k], law[k], r["shares_se"][k]) for k in ("U", "H", "M")) and _within(r["H_over_independent"], 1.0, r["H_over_independent_se"])
    c = q / 2; qq = (q - c) / (1 - c); both = rng.random(n) < c; a2 = both | (rng.random(n) < qq); b2 = both | (rng.random(n) < qq)
    r2 = SI.dyad_triple((~a2 & ~b2).astype(float), (a2 ^ b2).astype(float), (a2 & b2).astype(float))
    ok2 = r2["H_over_independent"] < 1 - 2 * r2["H_over_independent_se"]
    return ok1 and ok2, dict(independent=dict(read=r["shares"], law=law, H_ind_ratio=(r["H_over_independent"], r["H_over_independent_se"]), long_form_H=r["law"]["H_long_form_per_site"],
                                              three_state=r["three_state_measure"]), coupled=dict(H_ind_ratio=(r2["H_over_independent"], r2["H_over_independent_se"]), state=r2["coupling_state"]),
                             checks=dict(on_law=ok1, coupled_seen=ok2))


def W_SUDDEN(seed=53, L=0.2, n=200000):
    import stage_sphere_inputs as SI, stage_law_constants as LC
    rng = np.random.default_rng(seed); regs = {}
    for xv in (0.1, 0.3, float(LC.L_STAR), 0.6, 0.9):
        q = float(_qbis(np.array([LC.EPS_LAB(LC.EPS_DOMAIN(xv, L))]))[0]); regs[f"x={xv:.3f}"] = dict(losses=int(rng.binomial(n, q)), calls=n, x=xv)
    # bar 2: a region at restore odds 1.5 (site error 0.4), planted at the per-call loss PER_CALL_LOSS(0.4) x T (the per-site held error), read
    # apart from the law (state not 'within counting') with its odds read back as 1.5 within 2 SE
    eps_s = 1 / (1 + 1.5); t_lab = float(LC.ATLAS_TERM_LAW); qs = float(LC.PER_CALL_LOSS(eps_s)) * t_lab; plantable = qs <= 1.0
    regs["sudden"] = dict(losses=int(rng.binomial(n, qs)), calls=n, x=float(LC.L_STAR))
    r = SI.restore_balance(regs, L); sd = r["regions"].pop("sudden")
    ok1 = all(v["state"] == "within counting (k = 2)" for v in r["regions"].values())
    k_s = regs["sudden"]["losses"]; e_hat = (k_s / n) / t_lab; se_e = (k_s ** 0.5 / n) / t_lab; odds_hat = (1 - e_hat) / e_hat; se_odds = se_e / e_hat ** 2
    ok2 = plantable and sd["state"] != "within counting (k = 2)" and abs(odds_hat - 1.5) <= 2 * se_odds
    grid = [1.01, 1.5, 3.0, 10.0, float(LC.G_OVER_F), 100.0]; ok3 = all(abs(LC.ODDS_OF_PUSH(SI.push_of_odds(o)) - o) < 1e-9 * o for o in grid)
    return ok1 and ok2 and ok3, dict(checks=dict(on_law=ok1, sudden_region_read=ok2, push_inverts=ok3), sudden=dict(state=sd["state"], odds=round(odds_hat, 4), odds_se=round(se_odds, 4)),
                                           regions={k: (v["Q"], v["Q_se"], v["Q_law"], v["z"], v["push_coins"], v["push_coins_law"]) for k, v in r["regions"].items()},
                                           )


def W_COIN():
    import stage_sphere_inputs as SI, stage_law_constants as LC
    r = SI.coin_by_type(["a", "b"], table={"b": dict(dg=57100.0, source="planted")})
    a, b = r["cells"]["a"], r["cells"]["b"]; Lb = LC.law(DG_ATP=57100.0); Mb = Lb["M"]
    ok1 = a["flagged"] is not None and a["M"] == round(LC.M, 6) and a["EPS_LAW"] == round(LC.EPS_LAW, 6)
    ok2 = abs(b["M"] - Mb) < 1e-6 and b["E_HOLD"] == round(Lb["E_HOLD"], 6) and b["flagged"] is None
    return ok1 and ok2, dict(checks=dict(no_coin=ok1, measured_coin=ok2), a=a, b=b, independent_M=Mb)


def W_DONOR():
    import stage_sphere_inputs as SI, stage_law_constants as LC
    r = SI.donor_pressure(5.6); M = LC.M
    ok = abs(r["kT"] - round(math.log(5.6), 6)) < 1e-12 and abs(r["coins"] - round(math.log(5.6) / M, 6)) < 1e-12 and abs(r["share_of_work_per_restore"] - round(math.log(5.6) / (2 * M), 6)) < 1e-12
    ok_nt = getattr(LC, "DONOR_RATIO_BY_TISSUE", None) is None and SI.donor_pressure(None)["status"] == "NOT_AVAILABLE"
    return ok and ok_nt, dict(reading=r, checks=dict(arithmetic=ok, no_default_table=ok_nt))


# ---------------------------------------------------------------- S02
def W_SAFEGUARDS():
    import stage_report_safeguards as RS
    o = {"specimen": "plasma", "x": {"name": "joint unknown component: one column", "label": "development"}}
    bad = ("<p>Specimen plasma, platform sequencing.</p><p>This sample shows cancer.</p><p>The healthy reference is met.</p>"
           "<p>Met-A reads 1.02.</p><p>As found in F702 the term holds.</p><p>joint unknown component reads 0.03.</p><p>The laboratory term is the atlas laboratory's.</p>")
    good = ("<p>Specimen plasma, platform sequencing. Research use only. Not a diagnostic test.</p><p>joint unknown component (development) reads 0.03.</p>"
            "<p>The laboratory term is the atlas laboratory's.</p><p>The maintenance error rate reads 1.01 against the reference point 1.</p>")
    rb, rg = RS.read(o, bad), RS.read(o, good)
    kinds = set(rb["claim_scan"]["kinds"]); ok1 = {"claim", "healthy", "retired_name", "internal_id"} <= kinds and len(rb["development_unlabelled"]) == 1 \
        and set(rb["scope"]["missing_lines"]) == {"research_use", "not_diagnostic"} and rb["status"] == "FAIL"
    ok2 = rg["status"] == "PASS" and rg["claim_scan"]["count"] == 0
    flags = RS.red_flags({"a": {"state": "exceedance above"}, "b": {"status": "NOT_AVAILABLE", "reason": "r"}, "c": {"kappa_pooled": True}})
    codes = [f["code"] for f in flags]; ok3 = sorted(codes) == sorted(["EXCEEDANCE", "NOT_AVAILABLE", "KAPPA_POOLED", "DEVELOPMENT_BUILD"])
    return ok1 and ok2 and ok3, dict(checks=dict(violations_found=ok1, clean_passes=ok2, red_flags=ok3), bad_kinds=sorted(kinds), bad_dev=rb["development_unlabelled"],
                                     bad_scope=rb["scope"]["missing_lines"], good_hits=rg["claim_scan"]["hits"], flags=codes)


BUILD12_CHECKS = dict(W_BLOCKS=W_BLOCKS, W_ANOMALOUS=W_ANOMALOUS, W_JOINT_UNKNOWN=W_JOINT_UNKNOWN, W_LABSPLIT_BUILD=W_LABSPLIT_BUILD, W_SIMSET=W_SIMSET,
                      W_DYAD=W_DYAD, W_SUDDEN=W_SUDDEN, W_COIN=W_COIN, W_DONOR=W_DONOR, W_SAFEGUARDS=W_SAFEGUARDS)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(BUILD12_CHECKS); bad = 0
    for k in pick:
        try: ok, info = BUILD12_CHECKS[k]()
        except Exception as e:
            import traceback; traceback.print_exc(); ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks_build12: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
