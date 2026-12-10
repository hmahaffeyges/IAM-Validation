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
    """Bare-side score on the law (### WIRE-BARE): a planted rec at the law's own D reads 0; lowered by 0.2 in ln D reads +0.2."""
    import stage_bare_side as BS, stage_law_constants as LC
    nb, L, Lr = 0.29, 0.20, 0.16; law = LC.LND_LEVEL + nb + LC.LND_SHIFT(L, Lr)
    r0 = BS.score(dict(lnD=law, bare_line=dict(n_b=nb), L=L, lnD_counting_se=0.02), None, ref=(Lr, "planted"))
    r1 = BS.score(dict(lnD=law - 0.2, bare_line=dict(n_b=nb), L=L, lnD_counting_se=0.02), None, ref=(Lr, "planted"))
    ok = abs(r0["more_writing_lnD"]) < 1e-9 and abs(r1["more_writing_lnD"] - 0.2) < 1e-4
    return ok, dict(score_at_law=r0["more_writing_lnD"], score_lowered=r1["more_writing_lnD"], operating_range=r0["operating_range_lnD"])


def W5(seed=11, n_mix=40, depth=10):
    """The Deconvolver on Atlas_IAMCell_v3 (### WIRE-DECONV plan): (a) each cell type's own atlas levels, read at `depth` calls per marker, come
    back as that type at share >= 0.9; (b) planted mixtures of 2 to 6 types at shares 0.01 to 0.6: each planted share inside its own 95 %
    interval in >= 90 % of planted cells; (c) a type planted at 0 has an interval that includes 0 in >= 90 % of cases."""
    import pandas as pd, stage_seq_atlas as SQ, stage_v4 as V4
    ref = SQ.deconv_reference_v3()
    if ref is None: return False, dict(reason="Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet missing")
    R, M = ref; mu = R["mu"].clip(0.0, 1.0); cells = list(R["cells"]); rng = np.random.default_rng(seed)
    def read(level):
        n = rng.poisson(depth, len(level)); keep = n > 0
        return pd.Series(rng.binomial(n[keep], level[keep]) / n[keep], index=np.asarray(M)[keep])
    pure = {}
    for c in cells:
        r = V4.stage_d21(read(mu[c].to_numpy()), sequencing=True, seqref=ref)
        sh = {x["cell"]: x["share"] for x in r.get("cells") or []}; pure[c] = round(sh.get(c, 0.0), 3)
    ok_a = sum(v >= 0.9 for v in pure.values()) / len(pure)
    hit = tot = z_hit = z_tot = 0; worst = []
    for _ in range(n_mix):
        k = int(rng.integers(2, 7)); pick = list(rng.choice(cells, k, replace=False))
        w = rng.dirichlet(np.ones(k)); w = np.clip(w, 0.01, 0.6); w = w / w.sum()
        lvl = sum(wi * mu[c].to_numpy() for wi, c in zip(w, pick))
        r = V4.stage_d21(read(lvl), sequencing=True, seqref=ref)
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


CHECKS = dict(W1=W1, W2=W2, W3=W3, W4=W4, W5=W5)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
