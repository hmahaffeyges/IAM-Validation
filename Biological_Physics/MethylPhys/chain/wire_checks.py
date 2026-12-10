#!/usr/bin/env python3
"""wire_checks.py - the planted checks of the wiring edit (2026-12-09; register ### WEAVE plan, step (5) of every stage).
Each check builds a small synthetic input with a KNOWN answer, runs the wired stage function on it, and compares the result with the
answer by its own counting uncertainty (k = 2, as the agreed bar). Exit 0 only when every check passes. Runs on a GitHub or Google machine.
    python3 wire_checks.py            all checks
    python3 wire_checks.py W2         one check
W1  stage_iamcell_atlas: a synthetic atlas folder is read through its manifest; a slice returns the planted rows; a one-bit change is refused.
W3  stage_law_sphere on the atlas v3: per-CpG counts summed into pixels; expected point and held error against brute force; alarm at its floor.
W2  stage_percell_law: two cells mixed half and half; cell X's molecules planted at the law's own held error (T eps(x, L)) and stray level
    (1/(1 + D)) at its unique runs; X's held score A and bare score B read 1 within 2 standard errors.
W4  stage_bare_side.score: planted at the law's own D (n_b from the cell's own kappa) reads 1; a layout without kappa takes KAPPA_POOLED, flagged.
W6  the maintenance block and the bare side on IAM's Law: a synthetic sample planted on the law reads maintenance 1 and bare score 1 within
    2 standard errors (cell's own kappa from a synthetic atlas v3 dictionary); 1.3 x the law's held error reads 1.3, exceedance above; the
    block carries no retired key; the run summary line carries no retired word.
"""
import os, sys, json, hashlib, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def W1():
    import pandas as pd, stage_iamcell_atlas as V
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); os.makedirs(f"{d}/tier1/law_level")
    json.dump({"cells": {"monocytes": {}, "b_cells": {}}}, open(f"{d}/tier0/dictionary.json", "w"))
    pd.DataFrame(dict(cpg=np.arange(1, 1001), pos=np.arange(1, 1001) * 7, monocytes=np.linspace(0, 1, 1000), b_cells=0.5)).to_parquet(
        f"{d}/tier1/law_level/law_level_chr1.parquet", row_group_size=250)
    rows = []
    for rel in ("tier0/dictionary.json", "tier1/law_level/law_level_chr1.parquet"):
        p = f"{d}/{rel}"; rows.append(dict(file=rel, bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    t = V.layer("law_level", "chr1", ["monocytes"], r=d, cpg_range=(101, 200))
    ok1 = len(t) == 100 and int(t.cpg.min()) == 101 and int(t.cpg.max()) == 200 and V.door(d)["state"] == "checked"
    # the published layer archives unpack without the tier1 folder: the same layer at the root must read and check the same
    import shutil; d2 = tempfile.mkdtemp(); shutil.copytree(f"{d}/tier0", f"{d2}/tier0"); shutil.copytree(f"{d}/tier1/law_level", f"{d2}/law_level"); shutil.copy(f"{d}/manifest.csv", d2)
    t2 = V.layer("law_level", "chr1", ["monocytes"], r=d2, cpg_range=(101, 200)); ok1 = ok1 and t2.equals(t) and V.door(d2)["ok"] is True
    f = f"{d}/tier1/law_level/law_level_chr1.parquet"; b = bytearray(open(f, "rb").read()); b[100] ^= 1; open(f, "wb").write(bytes(b)); V._sha_ok.clear()
    try: V.layer("law_level", "chr1", r=d); ok2 = False
    except ValueError: ok2 = True
    return ok1 and ok2, dict(slice_rows=len(t), refused_corrupt=ok2)


def _W2_one(seed=3):
    import stage_percell_law as S, stage_law_constants as LC
    rng = np.random.default_rng(seed); R, K = 400, 5                       # runs per kind, CpGs per run
    n = 4 * R * K; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.zeros((2, n), np.int8); x = np.full((2, n), 0.30); lvl = np.full((2, n), 65535, np.uint16)
    lo, hi, rc, rk = [], [], [], []
    for r in range(2 * R):                                                 # cell 0's unique runs: held (cell 1 bare) then bare (cell 1 held)
        a = r * K; kind = 1 if r < R else 2
        cls[0, a:a + K] = kind; cls[1, a:a + K] = 3 - kind; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(kind)
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.array([], np.int64))
    params = S.cell_params(["X", "Y"]); P, EPS, STR = S.law_levels(ref, params)
    lines = []
    for r in range(2 * R):
        a = r * K
        for _ in range(12):                                                # 12 molecules per run, half from each cell
            j = int(rng.random() < 0.5); p = P[j, a:a + K]
            pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(K), p)); lines.append(f"chr1\t{int(cpg[a])}\t{pat}\t1")
    out = S.read(lines, {"X": 0.5, "Y": 0.5}, ref=ref)["cells"]["X"]
    h, b = out["held"], out["bare"]
    okA = abs(h["A_cell"] - 1) <= 2 * h["A_se"]; okB = abs(b["B_cell"] - 1) <= 2 * b["B_se"]
    return okA and okB, dict(A=h["A_cell"], A_se=h["A_se"], B=b["B_cell"], B_se=b["B_se"], eps_law=round(h["eps_law"], 5), q_law=round(b["q_law"], 5))


def W3(seed=5):
    """Law Sphere on the atlas v3 (### WIRE-SPHERE): a synthetic atlas of 3 cells on 6,000 CpGs (levels constant within each 50-CpG pixel), a
    sample drawn per call at the mixture's law level. Checks: (a) per-CpG counts summed into pixels equal counting on the pixels; (b) each pixel's
    expected level and held error equal a brute-force sum; (c) the whole-sample maintenance error rate equals sum err / sum(opp x law eps);
    (d) the angle to the law sits at its counting floor: alarm within 2 standard errors of 1 (SE = sqrt(2 / pixels) / 2)."""
    import pandas as pd, stage_law_sphere as LS, stage_iamcell_atlas as V
    rng = np.random.default_rng(seed); N, B = 6000, 50; nU = N // B; cells = ["b cells", "monocytes", "neutrophils"]; sh = {"B cells": 0.2, "Monocytes": 0.3, "neutrophils": 0.5}
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    cls_u = rng.choice([1, 2, 3], size=(3, nU), p=[0.6, 0.3, 0.1]); lvl_u = np.where(cls_u == 1, 1 - rng.uniform(0.03, 0.06, (3, nU)), np.where(cls_u == 2, rng.uniform(0.01, 0.04, (3, nU)), rng.uniform(0.3, 0.7, (3, nU))))
    cls = np.repeat(cls_u, B, 1); lvl = np.repeat(lvl_u, B, 1); cpg = np.arange(1, N + 1); base = dict(cpg=cpg, pos=cpg * 9)
    nn = np.full((3, N), 30.0); mm = np.round(nn * lvl)
    for name, arr in (("law_level", lvl), ("cls", cls), ("m", mm), ("n", nn)):
        os.makedirs(f"{d}/tier1/{name}"); pd.DataFrame(dict(base, **{c: arr[j] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{name}/{name}_chr1.parquet")
    os.makedirs(f"{d}/tier1/sites"); pd.DataFrame(dict(base, territory=np.repeat(np.arange(nU) % 4, B).astype(np.int8))).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(root, f); rel = os.path.relpath(q, d); rows.append(dict(file=rel, bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    # WIRE-SPHERE amendment 1: the per-call level at a held CpG is 1 - q, q(1 - q)^2 = eps; solved here INDEPENDENTLY of the chain (bisection)
    def _q_bisect(eps):
        lo = np.zeros_like(eps); hi = np.full_like(eps, 1 / 3)
        for _ in range(60):
            mid = (lo + hi) / 2; f = mid * (1 - mid) ** 2 - eps; lo = np.where(f < 0, mid, lo); hi = np.where(f < 0, hi, mid)
        return (lo + hi) / 2
    import stage_law_constants as _LC0; lvq = lvl.copy(); hm = cls == 1; lvq[hm] = 1 - _q_bisect(_LC0.EPS_LAB(1 - lvl[hm]))   # amendment 2
    w = np.array([0.2, 0.3, 0.5]); e_true = w @ lvq
    lines = []
    for _ in range(N * 40 // 8):
        i = int(rng.integers(1, N - 8)); pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(8), e_true[i - 1:i + 7])); lines.append(f"chr1\t{i}\t{pat}\t1")
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); Cd = LS.count_pat_units(lines, umap)
    ok_a = all(np.allclose(C[k], Cd[k]) for k in Cd)
    X = LS.expect_v3(Cc, umap, sh, r=d); calls = Cc["calls_a"] + Cc["calls_b"]; u = umap[1:N + 1]
    e_bf = np.bincount(u, calls[1:N + 1] * e_true, nU) / np.maximum(np.bincount(u, calls[1:N + 1], nU), 1)
    hw = (cls == 1).T @ w; ep = np.where(hw > 0, ((cls == 1) * (1 - lvl)).T @ w / np.where(hw > 0, hw, 1), np.nan); o = Cc["opp"][1:N + 1]; okh = hw > 0
    eps_bf = np.bincount(u[okh], (o * ep)[okh], nU) / np.bincount(u[okh], o[okh], nU)
    m = np.isfinite(eps_bf) & np.isfinite(X["eps"])
    ok_b = np.allclose(X["e"], e_bf, atol=1e-9) and np.allclose(X["eps"][m], eps_bf[m], atol=1e-9) and (np.isfinite(eps_bf) == np.isfinite(X["eps"])).all()
    rec, Lay = LS.reading_v3(C, X); W = rec["whole"]
    mh = (C["opp"] > 0) & np.isfinite(X["eps"]) & ~LS.pileup_mask(C["calls_a"] + C["calls_b"])
    hv_bf = (C["err"][mh].sum() / C["opp"][mh].sum()) / ((C["opp"][mh] * X["eps"][mh]).sum() / C["opp"][mh].sum())
    import stage_law_constants as _LC; hv_bf = hv_bf / _LC.ATLAS_TERM_LAW   # the law's scale (F687 rule)
    ok_c = abs(W["hold_vs_law"] - hv_bf) <= 1e-4
    se = np.sqrt(2.0 / max(int(np.isfinite(Lay["alarm_law"]).sum()), 1)) / 2; ok_d = abs(W["alarm_law"] - 1) <= 2 * se
    return ok_a and ok_b and ok_c and ok_d, dict(units_equal=ok_a, expect_equal=ok_b, hold_vs_law=W["hold_vs_law"], brute=round(float(hv_bf), 4),
                                                   alarm_law=W["alarm_law"], alarm_se=round(float(se), 4), territories=len(rec["jobs"]), unmatched=rec["unmatched_cells"])


def W4():
    """Bare-side score on the law (### WIRE-BARE; ### WIRE-MAINT): a planted rec at the law's own D (n_b from the cell's own kappa) reads 0 in ln and
    1 as the score; lowered by 0.2 in ln D it reads +0.2; a layout given without a kappa takes KAPPA_POOLED and is flagged."""
    import stage_bare_side as BS, stage_law_constants as LC
    k, L, Lr = 0.60, 0.20, 0.16; law = LC.LND_LAW(LC.NB_BARE(k, L), L, Lr)
    lay = dict(L=Lr, kappa=k, cell="planted", kappa_pooled=False, kappa_source="planted", L_source="planted")
    r0 = BS.score(dict(lnD=law, L=L, lnD_counting_se=0.02), None, ref=lay)
    r1 = BS.score(dict(lnD=law - 0.2, L=L, lnD_counting_se=0.02), None, ref=lay)
    r2 = BS.score(dict(lnD=law, L=L, lnD_counting_se=0.02), None, ref=(Lr, "planted"))
    ok = (abs(r0["more_writing_lnD"]) < 1e-9 and abs(r0["bare_score"] - 1) < 1e-9 and abs(r1["more_writing_lnD"] - 0.2) < 1e-4
          and r2["kappa_pooled"] and r2["kappa"] == round(float(LC.KAPPA_POOLED), 4))
    return ok, dict(score_at_law=r0["more_writing_lnD"], bare_score_at_law=r0["bare_score"], score_lowered=r1["more_writing_lnD"],
                    operating_halfwidth_lnD=r0["operating_halfwidth_lnD"], pooled_flagged=r2["kappa_pooled"])


def W5(seed=11, n_mix=40, depth=10):
    """The Deconvolver on Atlas_IAMCell_v3 (### WIRE-DECONV plan): (a) each cell type's own atlas levels, read at `depth` calls per marker, come
    back as that type at share >= 0.9; (b) planted mixtures of 2 to 6 types at shares 0.01 to 0.6: each planted share inside its own 95 %
    interval in >= 90 % of planted cells; (c) a type planted at 0 has an interval that includes 0 in >= 90 % of cases."""
    import pandas as pd, stage_seq_atlas as SQ, stage_v4 as V4
    ref = SQ.deconv_reference_v3()
    if ref is None: return False, dict(reason="Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet missing")
    R, M = ref; mu = R["mu"].clip(0.0, 1.0); cells = list(R["cells"]); rng = np.random.default_rng(seed)
    def read(level):   # WIRE-DECONV 2026-12-10: the calls go with the levels, as levels_at gives them to the chain
        level = np.clip(level, 0.0, 1.0); n = rng.poisson(depth, len(level)); keep = n > 0; ix = np.asarray(M)[keep]
        return pd.Series(rng.binomial(n[keep], level[keep]) / n[keep], index=ix), pd.Series(n[keep].astype(float), index=ix)
    pure = {}
    for c in cells:
        y, nn = read(mu[c].to_numpy()); r = V4.stage_d21(y, sequencing=True, seqref=ref, counts=nn)
        sh = {x["cell"]: x["share"] for x in r.get("cells") or []}; pure[c] = round(sh.get(c, 0.0), 3)
    ok_a = sum(v >= 0.9 for v in pure.values()) / len(pure)
    hit = tot = z_hit = z_tot = 0; worst = []
    for _ in range(n_mix):
        k = int(rng.integers(2, 7)); pick = list(rng.choice(cells, k, replace=False))
        w = rng.dirichlet(np.ones(k)); w = np.clip(w, 0.01, 0.6); w = w / w.sum()
        lvl = sum(wi * mu[c].to_numpy() for wi, c in zip(w, pick))
        y, nn = read(lvl); r = V4.stage_d21(y, sequencing=True, seqref=ref, counts=nn)
        got = {x["cell"]: x for x in r.get("cells") or []}
        for wi, c in zip(w, pick):
            lo, hi = got[c]["interval_95"]; tot += 1; inside = lo - 1e-9 <= wi <= hi + 1e-9; hit += inside
            if not inside: worst.append((c, round(float(wi), 3), got[c]["share"], [lo, hi]))
        for c in rng.choice([x for x in cells if x not in pick], 3, replace=False):
            lo, hi = got[c]["interval_95"]; z_tot += 1; z_hit += lo <= 1e-9
    d = dict(pure_share_ge_0p9=round(ok_a, 3), pure_lowest=sorted(pure.items(), key=lambda t: t[1])[:6], planted_inside=f"{hit}/{tot}",
             zero_inside=f"{z_hit}/{z_tot}", misses=worst[:8], markers=len(M), cells=len(cells), depth=depth)
    return (ok_a >= 0.9 and hit >= 0.9 * tot and z_hit >= 0.9 * z_tot), d


def W2(seeds=10):
    """Per-cell planted check judged as the agreed seed test (register WIRE CHECKS W2 over 40 seeds): one seed fails k = 2 about 1 time in 20 by chance,
    so the mean of A and of B over the seeds is judged against 1 with its standard error of the mean (k = 2)."""
    R = [_W2_one(seed=s)[1] for s in range(1, seeds + 1)]
    A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R])
    sa, sb = A.std(ddof=1) / np.sqrt(len(A)), B.std(ddof=1) / np.sqrt(len(B))
    ok = abs(A.mean() - 1) <= 2 * sa and abs(B.mean() - 1) <= 2 * sb
    return ok, dict(seeds=seeds, A_mean=round(float(A.mean()), 4), A_sem=round(float(sa), 4), B_mean=round(float(B.mean()), 4), B_sem=round(float(sb), 4))


def W5U(seeds=20, n_mix=40, depth=10):
    """WIRE-DECONV (2026-12-10): the Deconvolver on Atlas_IAMCell_v3, unbiased shares and intervals at their stated rate, over `seeds` seeds.
    Each mixture: 2 to 6 cell types at shares from a Dirichlet, clipped 0.01-0.6 and renormalised; levels A f at the markers; each person's
    own cells drawn from the reference's person spread (normal, sd sqrt(sum f_k^2 S_k^2) per site); calls Poisson(depth); methylated calls
    binomial. Two arms: the chain's path (calls given) and the path without calls (interval from the residuals).
    Known answers: mean(planted - read) = 0; the share of planted cells inside share +/- 2 u = P(|z| <= 2); the same for 3 absent cells per
    mixture (true share 0). Judged by the check's own standard errors, k = 2 (bias: its standard error of the mean; coverage: the binomial
    standard error sqrt(p(1 - p)/N))."""
    import math, pandas as pd, stage_seq_atlas as SQ, stage_v4 as V4
    ref = SQ.deconv_reference_v3()
    if ref is None: return False, dict(reason="Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet missing")
    R, M = ref; MU = R["mu"].to_numpy(dtype=np.float64).clip(0.0, 1.0); SD = R["sd"].to_numpy(dtype=np.float64); cells = list(R["cells"])
    p_in = math.erf(2.0 / math.sqrt(2.0)); out = {}; ok = True
    for arm in ("calls", "no_calls"):
        b, cov, zc = [], [], []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            for _ in range(n_mix):
                k = int(rng.integers(2, 7)); pick = rng.choice(len(cells), k, replace=False)
                w = rng.dirichlet(np.ones(k)); w = np.clip(w, 0.01, 0.6); w = w / w.sum()
                lvl = np.clip(MU[:, pick] @ w, 0.0, 1.0); n = rng.poisson(depth, len(lvl)); keep = n > 0; ix = np.asarray(M)[keep]
                y = rng.binomial(n[keep], lvl[keep]) / n[keep] + rng.normal(0.0, 1.0, int(keep.sum())) * np.sqrt((SD[keep][:, pick] ** 2 * w ** 2).sum(1))
                r = V4.stage_d21(pd.Series(y, index=ix), sequencing=True, seqref=ref,
                                 counts=(pd.Series(n[keep].astype(float), index=ix) if arm == "calls" else None))
                got = {x["cell"]: x for x in r.get("cells") or []}
                for wi, j in zip(w, pick):
                    g = got[cells[j]]; b.append(wi - g["share"]); lo, hi = g["interval_95"]; cov.append(lo <= wi <= hi)
                for j in rng.choice(np.setdiff1d(np.arange(len(cells)), pick), 3, replace=False):
                    lo, hi = got[cells[j]]["interval_95"]; zc.append(lo <= 0.0 <= hi)
        b = np.array(b); N = len(b); se_b = float(b.std(ddof=1) / math.sqrt(N)); c = float(np.mean(cov)); z = float(np.mean(zc))
        se_c = math.sqrt(p_in * (1 - p_in) / N); se_z = math.sqrt(p_in * (1 - p_in) / len(zc))
        pas = abs(b.mean()) <= 2 * se_b and abs(c - p_in) <= 2 * se_c and abs(z - p_in) <= 2 * se_z; ok = ok and pas
        out[arm] = dict(planted=N, bias_planted_minus_read=round(float(b.mean()), 5), bias_se=round(se_b, 5), coverage=round(c, 4),
                        coverage_expected=round(p_in, 4), coverage_se=round(se_c, 4), absent=len(zc), absent_coverage=round(z, 4),
                        absent_coverage_se=round(se_z, 4), passed=bool(pas))
    out.update(seeds=seeds, mixtures_per_seed=n_mix, depth=depth, markers=len(M), cells=len(cells))
    return ok, out


def W6(seed=17):
    """The maintenance block and the bare side on IAM's Law (### WIRE-MAINT). A synthetic sample of 12,000 Law Sphere units in five blocks of fixed
    domain looseness x (0.06 to 0.24); units within 61 of a block edge carry no chances, so every read unit's counted x is its block's x exactly.
    Loose share L = 0.20. Planted ON the law: firm units' held errors drawn at the law's held error as the atlas laboratory reads it (EPS_LAB of
    EPS_DOMAIN(x, L)); bare units' strays drawn at the law's stray level STRAY_DOMAIN(x, L, kappa) with the planted cell's own kappa 0.60 from a
    synthetic atlas v3 dictionary (L_ref = L: no layout shift). Known answers, each judged against its own counting standard error (k = 2):
    (a) the maintenance error rate reads 1, state 'inside the operating range'; (b) the bare score D_law / D reads 1 with the cell's own kappa
    (not pooled); (c) a cell with no kappa in the dictionary takes KAPPA_POOLED, flagged; (d) a second sample planted at 1.3 x the law's held
    error reads 1.3, state 'exceedance above'; (e) the block keeps the raw counts and carries none of the retired keys; a Stage Q0 stop is not
    read; (f) the run summary line (sequencing and array branches, read and not read) carries no retired word."""
    import re, pandas as pd, stage_law_constants as LC, stage_law_expect as LE, stage_bare_side as BS, stage_law_sphere as LS
    sys.path.insert(0, os.path.join(HERE, "MethylPhys_Interface")); import run_sample as RS
    rng = np.random.default_rng(seed); F = (0.06, 0.09, 0.12, 0.17, 0.24); U, EDGE, NM = 2400, 61, 1000
    f = np.repeat(F, U); pos = np.tile(np.arange(U), len(F)); n = len(f); inner = (pos >= EDGE) & (pos < U - EDGE)
    firm = inner & (pos % 2 == 0); bare = inner & (pos % 2 == 1); meter = pos < 20; uu = np.where(meter)[0].tolist()
    Lsam, kap = 0.20, 0.60
    loose = np.round(f * NM); held = NM - loose; unm = np.zeros(n); ca = np.full(n, 30.0); cb = np.full(n, 30.0)
    ma = np.where(firm, 29.0, np.where(bare | meter, 1.0, 15.0)); mb = np.where(firm, 29.0, np.where(bare | meter, 0.0, 15.0))
    opp = np.where(firm, 4000.0, 0.0); gopp = np.where(bare, 6000.0, np.where(meter, 2000.0, 0.0))
    p_held = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(f, Lsam)), float)        # the law's held error, as the atlas laboratory's counter reads it
    p_stray = np.asarray(LC.STRAY_DOMAIN(f, Lsam, kap), float)            # the law's stray level at the planted cell's own kappa (L_ref = L)
    def counts(scale):
        return dict(held=held, unm=unm, loose=loose, opp=opp, gopp=gopp, meth_a=ma, meth_b=mb, calls_a=ca, calls_b=cb,
                    err=rng.binomial(opp.astype(np.int64), np.clip(scale * p_held, 0, 1)).astype(float),
                    gerr=np.where(bare, rng.binomial(gopp.astype(np.int64), p_stray), 0).astype(float))
    ref = dict(table=pd.DataFrame(dict(unit=np.where(firm)[0])))
    C = counts(1.0); cf = LE.read(C, ref, Lsam); rec = BS.read(C, ref, Lsam, uu, LS.pileup_mask)
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {"planted cell": {"L": Lsam, "kappa": kap}, "other cell": {"L": 0.30}}}, open(f"{d}/tier0/dictionary.json", "w"))
    p = f"{d}/tier0/dictionary.json"; pd.DataFrame([dict(file="tier0/dictionary.json", bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())]).to_csv(f"{d}/manifest.csv", index=False)
    sc = BS.score(rec, "planted cell", r=d); sp = BS.score(rec, "other cell", r=d)
    ok_b = sc.get("status") == "OK" and abs(sc["bare_score"] - 1) <= 2 * sc["bare_score_se"] and not sc["kappa_pooled"] and sc["kappa"] == kap
    ok_c = sp.get("status") == "OK" and sp["kappa_pooled"] and sp["kappa"] == round(float(LC.KAPPA_POOLED), 4) and bool(sp["flags"])
    old = dict(stage="Q2", reading="IAM-A", cell="planted cell", A=0.91, band=dict(lo=0.78, hi=1.06), state="Normal", predicted=0.045, derived_line="derived_line_v1",
               band_derived=dict(lo=0.87, hi=1.18), state_derived="Normal", A_derived=1.0, predicted_derived=0.04, counting=dict(A_95=[0.90, 0.92]),
               development="DEVELOPMENT - commissioned on healthy blood CD8 T cells", reference="the sample's own loose share (self-reference line v1)",
               held_err=float(C["err"].sum() / opp.sum()), loose_share=Lsam, sites=dict(islands={}), A_control_free=cf.get("A_control_free"),
               count=dict(loose_share=Lsam, held_err=float(C["err"].sum() / opp.sum()), held_opp=float(opp.sum())))
    o = dict(iam_a=dict(old), development=dict(law_sphere=dict(control_free=cf)), cell_shares=dict(cells=[dict(cell="planted cell", share=1.0)]))
    RS._maintenance_block(o); q = o["iam_a"]
    ok_a = q.get("maintenance_error_rate") is not None and abs(q["maintenance_error_rate"] - 1) <= 2 * q["maintenance_error_rate_se"] and q["state"] == "inside the operating range"
    C2 = counts(1.3); o2 = dict(iam_a=dict(old), development=dict(law_sphere=dict(control_free=LE.read(C2, ref, Lsam)))); RS._maintenance_block(o2); q2 = o2["iam_a"]
    ok_d = q2.get("maintenance_error_rate") is not None and abs(q2["maintenance_error_rate"] - 1.3) <= 2 * q2["maintenance_error_rate_se"] and q2["state"] == "exceedance above"
    gone = ("A", "band", "predicted", "derived_line", "band_derived", "state_derived", "A_derived", "predicted_derived", "counting", "development", "reference", "A_control_free")
    o3 = dict(iam_a=dict(stage="Q2", reading="IAM-A", cell="planted cell", A=None, refusal_code="Q01_FILE", refusal="Stage Q0 stopped the file: IAM-A cannot read a truncated file"),
              development=dict(law_sphere=dict(control_free=cf)))
    RS._maintenance_block(o3); q3 = o3["iam_a"]
    ok_e = (not any(k in q for k in gone) and q["count"] == old["count"] and q["reading"] == "maintenance error rate" and q["sites"] == old["sites"]
            and q3["maintenance_error_rate"] is None and "IAM-A" not in str(q3.get("refusal")))
    lines = [RS._summary_line(o, "PLANTED", True), RS._summary_line(o3, "PLANTED_STOPPED", True), RS._summary_line(dict(iam_a={}), "NO_SEQ", True),
             RS._summary_line(dict(o, met_a=dict(A=0.98, state="Normal"), tare=dict(A_rel=1.01), met_a_cscore=dict(C=1.0)), "PLANTED_ARRAY", False)]
    retired = re.compile(r"IAM-A|Met-A|C-Score|healthy|Normal", re.I); ok_f = not any(retired.search(s) for s in lines)
    ok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f
    return ok, dict(maintenance=q.get("maintenance_error_rate"), maintenance_se=q.get("maintenance_error_rate_se"), state=q.get("state"),
                    operating_range=q.get("operating_range"), held_errors=q.get("held_errors_counted"),
                    maintenance_at_1p3=q2.get("maintenance_error_rate"), maintenance_at_1p3_se=q2.get("maintenance_error_rate_se"), state_at_1p3=q2.get("state"),
                    bare_score=sc.get("bare_score"), bare_score_se=sc.get("bare_score_se"), D=sc.get("D"), D_law=sc.get("D_law"), kappa=sc.get("kappa"),
                    kappa_sample=round(float(rec.get("kappa", float("nan"))), 4), bare_bins=len(rec.get("bare_bins") or []),
                    pooled_kappa=sp.get("kappa"), pooled_flagged=sp.get("kappa_pooled"), checks=dict(a=ok_a, b=ok_b, c=ok_c, d=ok_d, e=ok_e, f=ok_f),
                    summary_line=lines[0].strip())


CHECKS = dict(W1=W1, W2=W2, W3=W3, W4=W4, W5=W5, W5U=W5U, W6=W6)

def W_LOCATOR(seed=17, n_plant=100, phi_true=1.6, half_depth=4, excess_over_limit=1.5, copies=20):
    """The Locator on the law (Locator wiring 2026-12-10). A synthetic atlas v3 of 3 cells on 240,000 CpGs (4,800 pixels of 50 CpGs): per pixel and
    cell a class, held (p 0.6) or unmethylated, with the law module's levels at a domain looseness x drawn per pixel and cell (held 1 - EPS_DOMAIN(x, L),
    unmethylated STRAY_DOMAIN(x, L, KAPPA_POOLED), L = 0.2). The sample: shares 0.2 / 0.3 / 0.5; per CpG and read half Poisson(half_depth) calls; per
    pixel and half the methylated calls beta-binomial at the law's per-call level (held CpGs at 1 - q, q(1 - q)^2 = T eps, solved here by bisection),
    with copy overdispersion phi_true, after ONE person-to-person shift per side drawn from the law module's widths (SD_PERSON_LN_HELD in ln of a
    held pixel's unmethylated share, SD_PERSON_LND_BARE in ln D).
    (a) `copies` unplanted copies (each its own person and counts): the share of side-copies with any place called <= q + 2 SE (the false discovery
    rate's own promise when nothing is planted: at most q of copies carry a false place; SE binomial over 2 x copies); and, per side, the mean share
    of tested pixels with p <= 0.05 <= 0.05 + 2 SE (SE over copies): the null is not too narrow in its body.
    (b) the planted copy: n_plant held pixels with the unmethylated share and n_plant unmethylated pixels with the methylated share raised to
    F x the law's expected share, F = 1 + excess_over_limit x (T - 1), T the stage's own detection limit (times expected) on the unplanted copy, at
    the sample's own depth; named on the planted side >= 80 % (fraction - 0.8 >= -2 SE); false places among those called <= q + 2 SE."""
    import pandas as pd, stage_law_sphere as LS, stage_law_constants as LC, stage_where as SW, stage_deconv_tools as DT
    from scipy.special import expit, logit
    rng = np.random.default_rng(seed); N, B = 240000, 50; nU = N // B; cells = ["b cells", "monocytes", "neutrophils"]
    sh = {"B cells": 0.2, "Monocytes": 0.3, "neutrophils": 0.5}; w = np.array([0.2, 0.3, 0.5]); Lsh = 0.2
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    cls_u = np.where(rng.random((3, nU)) < 0.6, 1, 2); x_u = np.exp(rng.uniform(np.log(0.1), np.log(1.0), (3, nU)))
    lvl_u = np.where(cls_u == 1, 1 - LC.EPS_DOMAIN(x_u, Lsh), LC.STRAY_DOMAIN(x_u, Lsh, LC.KAPPA_POOLED))
    cls = np.repeat(cls_u, B, 1); lvl = np.repeat(lvl_u, B, 1); cpg = np.arange(1, N + 1); base = dict(cpg=cpg, pos=cpg * 9)
    nn = np.full((3, N), 30.0); mm = np.round(nn * lvl)
    for nm_, arr in (("law_level", lvl), ("cls", cls), ("m", mm), ("n", nn)):
        os.makedirs(f"{d}/tier1/{nm_}"); pd.DataFrame(dict(base, **{c: arr[j] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{nm_}/{nm_}_chr1.parquet")
    os.makedirs(f"{d}/tier1/sites"); pd.DataFrame(dict(base, territory=np.repeat(np.arange(nU) % 4, B).astype(np.int8))).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q_ = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q_, d), bytes=os.path.getsize(q_), sha256=hashlib.sha256(open(q_, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    def _q_bisect(eps):   # the per-call loss q with q(1 - q)^2 = eps, solved independently of the chain
        lo = np.zeros_like(eps); hi = np.full_like(eps, 1 / 3)
        for _ in range(60):
            mid = (lo + hi) / 2; f_ = mid * (1 - mid) ** 2 - eps; lo = np.where(f_ < 0, mid, lo); hi = np.where(f_ < 0, hi, mid)
        return (lo + hi) / 2
    lvq_u = np.where(cls_u == 1, 1 - _q_bisect(LC.EPS_LAB(1 - lvl_u)), lvl_u); e_law = w @ lvq_u   # the law's expected per-call level per pixel
    held_side = e_law > LC.CEILING_EPS
    def person():   # one person: one shift per side from the law module's widths
        d_h, d_b = rng.normal(0, LC.SD_PERSON_LN_HELD), rng.normal(0, LC.SD_PERSON_LND_BARE)
        return np.where(held_side, 1 - np.clip((1 - e_law) * np.exp(d_h), 0, 1), expit(logit(e_law) + d_b)), (d_h, d_b)
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N); u = umap[1:N + 1]
    ca = np.zeros(N + 2); cb = np.zeros(N + 2); ca[1:N + 1] = rng.poisson(half_depth, N); cb[1:N + 1] = rng.poisson(half_depth, N)
    def draw(level):   # per pixel and half: beta-binomial methylated calls at `level`, spread over the pixel's CpGs by their calls
        out = {}
        for key, cc in (("a", ca), ("b", cb)):
            n_pix = np.bincount(u, cc[1:N + 1], nU).astype(int); rho = (phi_true - 1) / np.maximum(n_pix - 1, 1); c_ = 1 / rho - 1
            lv_ = np.clip(level, 1e-6, 1 - 1e-6); k_pix = rng.binomial(n_pix, rng.beta(lv_ * c_, (1 - lv_) * c_)); m_ = np.zeros(N + 2)
            for j in range(nU):
                sl = slice(j * B + 1, (j + 1) * B + 1); m_[sl] = rng.multivariate_hypergeometric(cc[sl].astype(np.int64), int(k_pix[j]))
            out[key] = m_
        return dict(meth_a=out["a"], calls_a=ca.copy(), meth_b=out["b"], calls_b=cb.copy(), opp=ca + cb)
    e_person, (d_h, d_b) = person(); Cc0 = draw(e_person); X = LS.expect_v3(Cc0, umap, sh, r=d)
    fe = np.isfinite(X["e"]); ok_e = bool(fe.sum() >= 0.99 * nU and np.allclose(X["e"][fe], e_law[fe], atol=1e-9))   # the stage's expected point is the law's
    C0 = LS.to_units(Cc0, umap); r0 = SW.run(C0, X, phi=DT.measure_phi(C0)); q = SW.FDR
    any_call, p05 = [], {"loss": [], "gain": []}
    for k_ in range(copies):
        Ck = C0 if k_ == 0 else LS.to_units(draw(person()[0]), umap); phk = DT.measure_phi(Ck); rk = r0 if k_ == 0 else SW.run(Ck, X, phi=phk); Pk = SW.pixel_sides(Ck, X)
        for side in ("loss", "gain"):
            any_call.append(rk[side]["called"] > 0); S_ = Pk[side]; m_ = S_["mask"]
            pk = SW.null_p(S_["x"][m_], Pk["n"][m_], S_["s"][m_], phk["phi"] or 1.0, S_["width"], side); p05[side].append(float((pk <= 0.05).mean()))
    fa = float(np.mean(any_call)); allow_a = q + 2 * np.sqrt(q * (1 - q) / len(any_call)); ok_a = fa <= allow_a
    body = {s_: dict(mean=round(float(np.mean(v)), 4), allowance=round(float(0.05 + 2 * np.std(v, ddof=1) / np.sqrt(len(v))), 4)) for s_, v in p05.items()}
    ok_a = ok_a and all(b_["mean"] <= b_["allowance"] for b_ in body.values())
    P0 = SW.pixel_sides(C0, X); level = e_person.copy(); planted = {}
    for side in ("loss", "gain"):
        T = r0[side]["detection_limit"]["times_expected"]; F = 1 + excess_over_limit * (T - 1); pick = rng.choice(np.where(P0[side]["mask"])[0], n_plant, replace=False)
        level[pick] = (1 - F * (1 - e_law[pick])) if side == "loss" else F * e_law[pick]; planted[side] = dict(F=round(float(F), 3), T=T, pixels=set(int(i) for i in pick))
    C1 = LS.to_units(draw(level), umap); PH1 = DT.measure_phi(C1); r1 = SW.run(C1, X, phi=PH1)
    named = {s: sum(int(p["unit"]) in planted[s]["pixels"] for p in r1[s]["places"]) for s in planted}
    called = r1["loss"]["called"] + r1["gain"]["called"]; Np = 2 * n_plant; frac = (named["loss"] + named["gain"]) / Np; se_f = np.sqrt(max(frac * (1 - frac), 1 / Np) / Np)
    ok_b = frac - 0.8 >= -2 * se_f
    false1 = called - named["loss"] - named["gain"]; fdp = false1 / max(called, 1); se_q = np.sqrt(q * (1 - q) / max(called, 1)); ok_c = fdp <= q + 2 * se_q
    info = dict(pixels=nU, expected_point_equals_law=ok_e, phi_planted=phi_true, phi_measured=round(float(PH1["phi"] or 0), 3),
                person_shift=dict(ln_held=round(float(d_h), 4), ln_D=round(float(d_b), 4)),
                unplanted=dict(copies=copies, tested_per_copy=r0["loss"]["tested"] + r0["gain"]["tested"], side_copies_with_a_call=f"{int(np.sum(any_call))}/{len(any_call)}",
                               share=round(fa, 4), allowance=round(float(allow_a), 4), share_p_le_0_05=body, first_copy_called=r0["loss"]["called"] + r0["gain"]["called"]),
                planted=dict(per_side=n_plant, factor={s: planted[s]["F"] for s in planted}, detection_limit_times_expected={s: planted[s]["T"] for s in planted},
                             median_calls=r0["loss"]["detection_limit"]["median_calls"], named=named, named_fraction=round(frac, 4), named_se=round(float(se_f), 4),
                             called=called, false_places=false1, false_fraction=round(fdp, 4), false_allowance=round(float(q + 2 * se_q), 4)),
                names=r1.get("names", "named"))
    return ok_e and ok_a and ok_b and ok_c, info


CHECKS["W_LOCATOR"] = W_LOCATOR

def W_WINDOW(seed=23, n_windows=60, pix_per_window=20, n_plant=10, mols_per_window=3000, cluster=1.5, copies=5):
    """The window reader on the law (Locator wiring 2026-12-10, the author's decision: independence at each site's own held error). A synthetic atlas
    v3 of 2 cells (shares 0.4 / 0.6) on 60,000 CpGs (1,200 pixels of 50; 60 windows of 20 pixels), every CpG held in both cells at the law module's
    level 1 - EPS_DOMAIN(x, L) with its own domain looseness x per cell (log-uniform 0.02 to 5, L = 0.2), so the held error differs from site to
    site and from cell to cell. Molecules: 3,000 per window, each from one cell by the shares, 10 to 30 consecutive CpGs with about 8 % uncalled,
    every call lost independently at that cell's per-call loss q (q(1 - q)^2 = T eps, solved here by bisection).
    (d) the stage's per-site q (site_q_v3) equals the law's, solved independently (largest difference <= 1e-6);
    (a) `copies` unplanted copies (each its own molecules): each kind's reading pooled over the copies (coupling; runs of 2, 3, 4 or more; sum
    observed / sum expected) within 2 standard errors of 1 (SE = 1 / sqrt(sum expected), counting);
    (b) planted copy: in n_plant windows the losses cluster (a loss after a loss at cluster x q, the marginal held at q): >= 80 % of them called on
    coupling (fraction - 0.8 >= -2 SE); (c) false windows among those called on coupling <= q_FDR + 2 SE."""
    import pandas as pd, stage_law_sphere as LS, stage_law_constants as LC, stage_where_shape as WS
    rng = np.random.default_rng(seed); B = 50; nU = n_windows * pix_per_window; N = nU * B; cells = ["b cells", "monocytes"]
    sh = {"B cells": 0.4, "Monocytes": 0.6}; w = np.array([0.4, 0.6]); Lsh = 0.2
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    x = np.exp(rng.uniform(np.log(0.02), np.log(5.0), (2, N))); lvl = 1 - LC.EPS_DOMAIN(x, Lsh); cpg = np.arange(1, N + 1); base = dict(cpg=cpg, pos=cpg * 9)
    for nm_, arr in (("law_level", lvl), ("cls", np.ones((2, N), np.int8))):
        os.makedirs(f"{d}/tier1/{nm_}"); pd.DataFrame(dict(base, **{c: arr[j] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{nm_}/{nm_}_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q_ = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q_, d), bytes=os.path.getsize(q_), sha256=hashlib.sha256(open(q_, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    def _q_bisect(eps):
        lo = np.zeros_like(eps); hi = np.full_like(eps, 1 / 3)
        for _ in range(60):
            mid = (lo + hi) / 2; f_ = mid * (1 - mid) ** 2 - eps; lo = np.where(f_ < 0, mid, lo); hi = np.where(f_ < 0, hi, mid)
        return (lo + hi) / 2
    qc = _q_bisect(LC.EPS_LAB(1 - lvl)); q_law = w @ qc                       # per cell, and the law's mix over the cells holding each CpG
    q_stage, qrec = WS.site_q_v3(sh, N, r=d); ok_d = qrec["status"] == "OK" and float(np.max(np.abs(q_stage[1:N + 1] - q_law))) <= 1e-6
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N); win = np.arange(nU) // pix_per_window
    nm = n_windows * mols_per_window; wid = np.repeat(np.arange(n_windows), mols_per_window); Lm = rng.integers(10, 31, nm); W0 = wid * pix_per_window * B
    st = W0 + 1 + rng.integers(0, pix_per_window * B - 31, nm); cell = (rng.random(nm) < w[1]).astype(int); J = np.arange(30)
    Q = qc[cell[:, None], np.minimum(st[:, None] + J[None, :] - 1, N - 1)]; dot = rng.random((nm, 30)) < 0.08; dot[:, 0] = False; dot[np.arange(nm), Lm - 1] = False
    def molecules(planted):
        U = rng.random((nm, 30)); lost = np.zeros((nm, 30), bool); lost[:, 0] = U[:, 0] < Q[:, 0]; pl = np.isin(wid, list(planted))
        for j in range(1, 30):
            after = np.minimum(1.0, cluster * Q[:, j]); other = Q[:, j] * (1 - cluster * Q[:, j - 1]) / (1 - Q[:, j - 1])   # marginal kept at q
            lost[:, j] = np.where(pl, np.where(lost[:, j - 1], U[:, j] < after, U[:, j] < other), U[:, j] < Q[:, j])
        ch = np.where(dot, ".", np.where(lost, "T", "C")); lines = []
        for r_ in range(nm):
            pat = "".join(ch[r_, :Lm[r_]]); ln = f"chr1\t{int(st[r_])}\t{pat}\t1"; lines += [ln, ln]   # even line (levels) and odd line (classes): the same molecule
        return lines
    wins = {pix_per_window: (win, n_windows)}
    rs = [WS.read_all(molecules(set()), sh, um=umap, windows=wins, atlas=d) for _ in range(copies)]; r0 = rs[0]
    pooled = {}
    for k in WS.KINDS:
        Ot = sum(r["whole"][k]["observed"] for r in rs); Et = sum(r["whole"][k]["expected"] for r in rs); se = 1 / np.sqrt(Et)
        pooled[k] = dict(reading=round(Ot / Et, 4), se=round(float(se), 4), expected=round(Et, 1), within_2se=bool(abs(Ot / Et - 1) <= 2 * se),
                         per_copy=[r["whole"][k]["reading"] for r in rs])
    ok_a = all(v["within_2se"] for v in pooled.values())
    wcalled = {k: sum(r["windows"][str(pix_per_window)][k]["called"] for r in rs) for k in WS.KINDS}
    planted = set(int(i) for i in rng.choice(n_windows, n_plant, replace=False)); r1 = WS.read_all(molecules(planted), sh, um=umap, windows=wins, atlas=d)
    c1 = r1["windows"][str(pix_per_window)]["coupling"]; called = [p["window"] for p in c1["places"]]
    hit = sum(c in planted for c in called); frac = hit / n_plant; se_f = np.sqrt(max(frac * (1 - frac), 1 / n_plant) / n_plant); ok_b = frac - 0.8 >= -2 * se_f
    false1 = len(called) - hit; fdp = false1 / max(len(called), 1); se_q = np.sqrt(WS.FDR * (1 - WS.FDR) / max(len(called), 1)); ok_c = fdp <= WS.FDR + 2 * se_q
    pw = [p for p in c1["places"] if p["window"] in planted]
    info = dict(site_q_equal=ok_d, molecules=nm, stored=r0["molecules"],
                unplanted=dict(copies=copies, pooled=pooled, windows_called_over_copies=wcalled, windows_tested_per_copy=n_windows),
                planted=dict(windows=n_plant, cluster=cluster, called_planted=hit, fraction=round(frac, 3), se=round(float(se_f), 3), called=len(called), false=false1,
                             false_allowance=round(float(WS.FDR + 2 * se_q), 4), planted_reading_median=round(float(np.median([p["times_expected"] for p in pw])), 3) if pw else None,
                             detection_limit=c1["detection_limit"]))
    return ok_d and ok_a and ok_b and ok_c, info


CHECKS["W_WINDOW"] = W_WINDOW

# ===== BEGIN FRAGMENT FAMILY CHECKS (wiring 2026-12-10; wire_checks_fragments.py) =====
from wire_checks_fragments import W_FRAG_WINDOWS, W_FRAG_BAM, W_FRAG_PAT, W_FRAG_DENSITY
CHECKS["W_FRAG_WINDOWS"] = W_FRAG_WINDOWS
CHECKS["W_FRAG_BAM"] = W_FRAG_BAM
CHECKS["W_FRAG_PAT"] = W_FRAG_PAT
CHECKS["W_FRAG_DENSITY"] = W_FRAG_DENSITY
# ===== END FRAGMENT FAMILY CHECKS =====

def W_LAWPRINT(seed=23):
    """Fingerprints family (wiring 2026-12-10; readings: law fingerprint per library, cell-type consistency check). A synthetic atlas v3
    folder (manifest-checked tier0: dictionary.json, libraries.csv, lawprint_libraries.csv) and a two-cell mixture read by stage_percell_law.
    Cell X is planted OFF the law's reference point (held score A_true, stray level B_true x the law's) and its type's libraries carry the
    same point, so the known answers are: (a) at A = 1 the held numbers return the law module's E_HOLD, PHI and L_STAR exactly; (b) X is
    inside its type's operating range on both axes, its own type is the nearest named by the law, a far type is not inside, and a library
    with use = 0 is not used; (c) the same cell planted with 3 x its type's stray writing is an exceedance right of its type's point
    (more writing) on the bare axis and stays inside on the held axis."""
    import pandas as pd, stage_percell_law as S, stage_law_constants as LC, stage_lawprint as LP, stage_iamcell_atlas as V
    rng = np.random.default_rng(seed); A_true, B_true = 1.2, 0.75
    lay = dict(X=dict(L=0.2, kappa=0.7), Y=dict(L=0.15, kappa=0.9))
    h1 = LP._held_numbers(1.0, lay["X"]["L"])
    ok_a = abs(h1["E_hold_read_kT"] - LC.E_HOLD) < 1e-9 and abs(h1["phi_read"] - LC.PHI) < 1e-9 and abs(h1["l_star_read"] - LC.L_STAR) < 1e-9
    R, K, NM = 400, 5, 24; n = 4 * R * K; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.zeros((2, n), np.int8); x = np.full((2, n), 0.30); lvl = np.full((2, n), 65535, np.uint16); lo, hi, rc, rk = [], [], [], []
    for r in range(2 * R):
        a = r * K; kind = 1 if r < R else 2
        cls[0, a:a + K] = kind; cls[1, a:a + K] = 3 - kind; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(kind)
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.array([], np.int64))
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); old = os.environ.get("IAMCELL_ATLAS")
    json.dump({"cells": lay, "ATLAS_TERM_LAW": LC.ATLAS_TERM_LAW}, open(f"{d}/tier0/dictionary.json", "w"))
    try:
        os.environ["IAMCELL_ATLAS"] = d
        def manifest():
            rows = [dict(file=rel, bytes=os.path.getsize(f"{d}/{rel}"), sha256=hashlib.sha256(open(f"{d}/{rel}", "rb").read()).hexdigest())
                    for rel in ("tier0/dictionary.json", "tier0/libraries.csv", "tier0/lawprint_libraries.csv") if os.path.exists(f"{d}/{rel}")]
            pd.DataFrame(rows, columns=["file", "bytes", "sha256"]).to_csv(f"{d}/manifest.csv", index=False); V._sha_ok.clear()
        manifest()
        params = S.cell_params(["X", "Y"]); P, EPS, STR = S.law_levels(ref, params)
        def plant(b_mult):
            Q = P.copy(); held = cls[0] == 1; bare = cls[0] == 2
            Q[0, held] = 1 - A_true * (1 - P[0, held]); Q[0, bare] = b_mult * P[0, bare]
            lines = []
            for r in range(2 * R):
                a = r * K
                for _ in range(NM):
                    j = int(rng.random() < 0.5); p = Q[j, a:a + K]
                    lines.append(f"chr1\t{int(cpg[a])}\t" + "".join("C" if u < q else "T" for u, q in zip(rng.random(K), p)) + "\t1")
            return S.read(lines, {"X": 0.5, "Y": 0.5}, ref=ref)
        q0 = float(STR[0, cls[0] == 2].mean()); L, k = lay["X"]["L"], lay["X"]["kappa"]
        lnD_X = float(LC.LND_DOMAIN(LC.L_STAR, L, k)) + float(LC.E_OF_EPS(B_true * q0)) - float(LC.E_OF_EPS(q0))
        lib = [dict(gsm="G1", cell="X", A_control_free=A_true, lnD=lnD_X + 0.01, lnD_counting_se=0.01, L=L, kappa=k),
               dict(gsm="G2", cell="X", A_control_free=A_true, lnD=lnD_X - 0.01, lnD_counting_se=0.01, L=L, kappa=k),
               dict(gsm="G3", cell="X", A_control_free=5.0, lnD=lnD_X - 3.0, lnD_counting_se=0.01, L=L, kappa=k),      # use = 0: must not enter
               dict(gsm="G4", cell="Z", A_control_free=A_true * 1.5, lnD=lnD_X - 0.6, lnD_counting_se=0.01, L=0.3, kappa=0.8),
               dict(gsm="G5", cell="Y", A_control_free=0.9, lnD=lnD_X + 0.5, lnD_counting_se=0.01, L=0.15, kappa=0.9)]
        pd.DataFrame(lib).to_csv(f"{d}/tier0/lawprint_libraries.csv", index=False)
        pd.DataFrame(dict(gsm=["G1", "G2", "G3", "G4", "G5"], cell=["X", "X", "X", "Z", "Y"], use=[1, 1, 0, 1, 1])).to_csv(f"{d}/tier0/libraries.csv", index=False)
        manifest()
        o1 = LP.attach(plant(B_true)); f1 = o1["cells"]["X"]["law_fingerprint"]
        ok_b = (f1["status"] == "OK" and f1["consistent_with_type"] is True and f1["type_point"]["libraries"] == 2
                and f1["named_by_law"]["nearest"][0]["cell"] == "X" and "Z" not in f1["named_by_law"]["types_inside"])
        o2 = LP.attach(plant(3 * B_true)); f2 = o2["cells"]["X"]["law_fingerprint"]
        ok_c = f2["bare"]["distance"] > 1 and abs(f2["held"]["distance"]) <= 1 and f2["consistent_with_type"] is False and "right" in f2["bare"]["state"]
        # (d) a refused file: one changed byte in lawprint_libraries.csv after the manifest is written is refused, nothing read
        b = bytearray(open(f"{d}/tier0/lawprint_libraries.csv", "rb").read()); b[-3] = ord("9") if b[-3] != ord("9") else ord("8")
        open(f"{d}/tier0/lawprint_libraries.csv", "wb").write(bytes(b)); V._sha_ok.clear()
        try: LP.type_points(); ok_d = False
        except ValueError: ok_d = True
    finally:
        if old is None: os.environ.pop("IAMCELL_ATLAS", None)
        else: os.environ["IAMCELL_ATLAS"] = old
    return ok_a and ok_b and ok_c and ok_d, dict(law_point_identity=ok_a, planted_A=A_true, planted_B=B_true,
        read_A=o1["cells"]["X"]["held"]["A_cell"], read_B=o1["cells"]["X"]["bare"]["B_cell"],
        held_distance=f1["held"]["distance"], bare_distance=f1["bare"]["distance"], nearest=f1["named_by_law"]["nearest"][0]["cell"],
        types_inside=f1["named_by_law"]["types_inside"], libraries_used_X=f1["type_point"]["libraries"],
        three_x_bare_distance=f2["bare"]["distance"], three_x_held_distance=f2["held"]["distance"], refused_changed_file=ok_d)


CHECKS["W_LAWPRINT"] = W_LAWPRINT


# ===== IDENT checks (identification family wiring 2026-12-10): the Deconvolver's development tools on Atlas_IAMCell_v3 (wire_checks_ident.py) =====
from wire_checks_ident import W_IDENT_SHARES, W_IDENT_READ, W_IDENT_UNKNOWN, W_IDENT_ORIGIN, W_IDENT_MEMORY, W_IDENT_LAYOUT
CHECKS["W_IDENT_SHARES"] = W_IDENT_SHARES
CHECKS["W_IDENT_READ"] = W_IDENT_READ
CHECKS["W_IDENT_UNKNOWN"] = W_IDENT_UNKNOWN
CHECKS["W_IDENT_ORIGIN"] = W_IDENT_ORIGIN
CHECKS["W_IDENT_MEMORY"] = W_IDENT_MEMORY
CHECKS["W_IDENT_LAYOUT"] = W_IDENT_LAYOUT


# ===== W_ATLAS_LAYERS (wiring edit 2026-12-10, family: the atlas layers; register ### WIRE-ATLAS-LAYERS) =====
def _WAL_atlas(n):
    """A synthetic atlas v3 folder for stage_atlas_layers, with its manifest: two cells X (donor halves, measured covariance) and Y (one half)."""
    import pandas as pd
    d = tempfile.mkdtemp()
    for sub in ("tier0/labsplit", "tier1/sites"): os.makedirs(f"{d}/{sub}")
    rho = {"1": 0.3, "2": 0.25, "5": 0.2, "10": 0.15, "25": 0.1, "50": 0.05, "100": 0.02}
    json.dump({"cells": {"X": {"L": 0.2, "kappa": 0.6, "person_covariance_by_lag": rho}, "Y": {"L": 0.3, "kappa": 0.7, "person_covariance_by_lag": {}}},
               "mask_bits": {"1": "chrX", "2": "chrY", "4": "chrM", "8": "allelic candidate", "16": "all-bare (plasma background template)", "32": "array-visible"}},
              open(f"{d}/tier0/dictionary.json", "w"))
    mask = np.zeros(n, np.uint8); mask[5000:6000] = 8; mask[9500:9700] = 1; mask[10000:10500] = 32     # allelic in the all-held set; chrX among X's identifiers
    pd.DataFrame(dict(cpg=np.arange(1, n + 1), pos=np.arange(1, n + 1) * 9, mask=mask)).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet", row_group_size=5000)
    np.savez_compressed(f"{d}/tier0/percell_ref_v3.npz", allheld=np.arange(1, 6001, dtype=np.int64), allbare=np.arange(12001, 12501, dtype=np.int64))
    iX = np.arange(7001, 9701); held = iX <= 8000
    lX = np.where(held, 0.95, 0.03); oX = np.where(held, 0.05, 0.85)
    iY = np.arange(10001, 11001); lY = np.full(len(iY), 0.9); oY = np.full(len(iY), 0.1)
    rng = np.random.default_rng(1)
    I = pd.DataFrame(dict(cpg=np.r_[iX, iY], cell=["X"] * len(iX) + ["Y"] * len(iY), cls=np.r_[np.where(held, 1, 2), np.ones(len(iY))].astype(np.int8),
                          law_level=np.r_[lX, lY].astype(np.float32), others_mean=np.r_[oX, oY].astype(np.float32), brill10=rng.uniform(1, 3, len(iX) + len(iY)).astype(np.float32)))
    I.to_parquet(f"{d}/tier0/identifiers_stable.parquet")
    pd.DataFrame(dict(gsm=["g1", "g2", "g3", "g4"], cell=["X", "X", "Y", "Y"], half=["A", "B", "A", None], purity=[0.95] * 4, condition=[""] * 4, use=[1, 1, 1, 1], flag=[""] * 4)).to_csv(f"{d}/tier0/libraries.csv", index=False)
    z = np.arange(100, dtype=np.float32) / 10
    np.savez_compressed(f"{d}/tier0/labsplit/labsplit_X.npz", z=z)
    json.dump({"X": {"units_ok": 100, "mean_z2": 1.0, "KA5_held_ln_ratio": 0.0}}, open(f"{d}/tier0/labsplit/labsplit_summary.json", "w"))
    rows = []
    for root, _, files in os.walk(d):
        for fn in files:
            p = os.path.join(root, fn); rows.append(dict(file=os.path.relpath(p, d), bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
    import pandas as _pd; _pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    return d, dict(iX=iX, lX=lX, oX=oX, iY=iY, lY=lY, oY=oY)


def _WAL_sample(n, P, seed, held_factor=1.0, fX=0.05):
    """Per-CpG counts planted on the law: held errors at the all-held CpGs at held_factor x the law's held error as the atlas laboratory reads
    it; X's identifiers at X's share fX, Y absent; the set-aside CpGs planted far off (every opportunity an error, every call written)."""
    import stage_law_constants as LC
    rng = np.random.default_rng(seed); Z = lambda: np.zeros(n + 2)
    C = dict(err=Z(), opp=Z(), meth_a=Z(), calls_a=Z(), meth_b=Z(), calls_b=Z())
    C["opp"][1:6001] = 50; C["err"][1:6001] = rng.binomial(50, held_factor * LC.EPS_LAB(LC.EPS_LAW), 6000)
    C["err"][5001:6001] = 50                                                    # allelic-candidate CpGs: must be left out
    for idx, l, o, f in ((P["iX"], P["lX"], P["oX"], fX), (P["iY"], P["lY"], P["oY"], 0.0)):
        p = o + f * (l - o); k = rng.binomial(30, p)
        C["calls_a"][idx] = 15; C["calls_b"][idx] = 15; C["meth_a"][idx] = k // 2; C["meth_b"][idx] = k - k // 2
    C["meth_a"][9501:9701] = C["calls_a"][9501:9701]; C["meth_b"][9501:9701] = C["calls_b"][9501:9701]   # chrX identifiers: must be left out
    return C


def W_ATLAS_LAYERS(seeds=10):
    """The atlas layers (stage_atlas_layers) on a synthetic atlas v3 with known answers, judged by the agreed seed test (mean over seeds against
    the planted value with its standard error of the mean, k = 2): (a) the constitutive background planted on the law's held error reads 1, and
    at 1.3 x reads 1.3 with an exceedance above in every seed; the allelic-candidate CpGs (planted all errors) are left out; (b) X's identifiers
    stacked with brilliance weights recover the planted share 0.05, Y's (absent) recover 0; the chrX identifiers (planted all written) are left
    out; (c) the covariance sum factor equals the brute-force sum of the correlation matrix (to 1e-9), and 1 + 0.2 (n - 1) at constant 0.2;
    (d) X's noise is its own, Y's borrowed; (e) the Locator's places carry the laboratory-split z at their unit exactly; (f) the run summary
    carries no retired word."""
    import stage_atlas_layers as AL
    n = 13000; d, P = _WAL_atlas(n); A1, A13, ex13, fX, fY, seX, seY, aside = [], [], [], [], [], [], [], []
    where = {"loss": {"places": [{"unit": 5}, {"unit": 37}]}, "gain": {"places": [{"unit": 99}]}}
    for s in range(1, seeds + 1):
        o1 = AL.read(_WAL_sample(n, P, s), r=d, shares={"X": 0.05, "Y": 0.01}, where=where, block=50, n_units=100)
        o13 = AL.read(_WAL_sample(n, P, 1000 + s, held_factor=1.3), r=d, where=where, block=50, n_units=100)
        cb = o1["constitutive_background"]; A1.append(cb["reading"]); aside.append(cb["cpgs_set_aside"])
        A13.append(o13["constitutive_background"]["reading"]); ex13.append(bool(o13["constitutive_background"]["exceedance"]))
        st = o1["identifier_stack"]["cells"]; fX.append(st["X"]["stacked_share"]); seX.append(st["X"]["stacked_share_se"])
        fY.append(st["Y"]["stacked_share"]); seY.append(st["Y"]["stacked_share_se"])
    A1, A13, fX, fY = map(np.array, (A1, A13, fX, fY)); sem = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    ok_a = abs(A1.mean() - 1) <= 2 * sem(A1) and abs(A13.mean() - 1.3) <= 2 * sem(A13) and all(ex13) and all(a == 1000 for a in aside)
    ok_b = abs(fX.mean() - 0.05) <= 2 * sem(fX) and abs(fY.mean()) <= 2 * sem(fY) and o1["identifier_stack"]["identifiers_left_out"] == 200
    rho = {"1": 0.3, "2": 0.25, "5": 0.2, "10": 0.15, "25": 0.1, "50": 0.05, "100": 0.02}; lags = sorted(int(k) for k in rho)
    def r_of(k): return 1.0 if k == 0 else rho[str(lags[max(j for j in range(len(lags)) if lags[j] <= k)])]
    brute = lambda m: sum(r_of(abs(i - j)) for i in range(m) for j in range(m)) / m
    ok_c = all(abs(AL.sum_factor(rho, m) - brute(m)) < 1e-9 for m in (1, 2, 7, 50, 130)) and \
        abs(AL.sum_factor({str(k): 0.2 for k in lags}, 50) - (1 + 0.2 * 49)) < 1e-9 and o1["person_covariance"]["cells"]["X"]["sum_factor_at_pixel"] == round(brute(50), 3) \
        and o1["person_covariance"]["cells"]["Y"]["measured"] is False
    ns = o1["noise_source"]; ok_d = ns["cells"]["X"] == "own donor halves" and ns["borrowed"] == ["Y"]
    pl = o1["lab_split"]["places"]["rows"]; ok_e = [(p["unit"], p["z"]["X"]) for p in pl] == [(5, 0.5), (37, 3.7), (99, 9.9)]
    txt = json.dumps(o1).lower(); ok_f = not any(w in txt for w in ("healthy", "iam-a", "met-a", "c-score"))
    info = dict(seeds=seeds, background_A_mean=round(float(A1.mean()), 4), background_A_sem=round(float(sem(A1)), 4), background_A13_mean=round(float(A13.mean()), 4),
                exceedance_at_1_3=f"{sum(ex13)}/{seeds}", set_aside=aside[0], stack_X_mean=round(float(fX.mean()), 5), stack_X_sem=round(float(sem(fX)), 5),
                stack_X_mean_se=round(float(np.mean(seX)), 5), stack_Y_mean=round(float(fY.mean()), 5), stack_Y_sem=round(float(sem(fY)), 5),
                covariance=ok_c, noise_source=ok_d, lab_split_places=ok_e, no_retired_word=ok_f)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f, info


CHECKS["W_ATLAS_LAYERS"] = W_ATLAS_LAYERS


from wire_check_entropy import W_ENTROPY   # held-bare-entropy wiring 2026-12-10: the planted check lives in its own file (run alone: python3 wire_check_entropy.py)
CHECKS["W_ENTROPY"] = W_ENTROPY


# ===== Sphere-Globe family (2026-12-10): planted checks in wire_checks_sphere_globe.py =====
from wire_checks_sphere_globe import W_SPHERE, W_GLOBE
CHECKS["W_SPHERE"] = W_SPHERE
CHECKS["W_GLOBE"] = W_GLOBE


if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
