#!/usr/bin/env python3
"""wire_checks.py - the planted checks of the wiring edit (2026-12-09; register ### WEAVE plan, step (5) of every stage).
Each check builds a small synthetic input with a KNOWN answer, runs the wired stage function on it, and compares the result with the
answer by its own counting uncertainty (k = 2, as the agreed bar). Exit 0 only when every check passes. Runs on a GitHub or Google machine.
    python3 wire_checks.py            all checks
    python3 wire_checks.py W2         one check
W1  stage_iamcell_atlas: a synthetic atlas folder is read through its manifest; a slice returns the planted rows; a one-bit change is refused.
W3  stage_law_sphere on the atlas v3: per-CpG counts summed into pixels; expected point and held error against brute force; the maintenance
    error rate against a dictionary-walk brute force of the counter's exact expectation (F702); alarm at its floor.
W2  stage_percell_law: two cells X, Y (shares 1/2); molecules drawn WHOLE (F702) across unique runs, loose CpGs and all-bare CpGs, each from
    one cell at its per-call level everywhere (laboratory of term 1); X's held score A (per-call loss against the law's per-call loss) and bare
    score B (meter = the excess over the law at the all-bare CpGs) read 1: 10-seed means against their standard errors (k = 2).
W4  stage_bare_side.score: planted at the law's own D (n_b from the cell's own kappa) reads 1; a layout without kappa takes KAPPA_POOLED, flagged.
W6  the maintenance block and the bare side on IAM's Law: molecules drawn whole on the law in firm units read the maintenance error rate 1 on
    the counter's exact expectation (F702) and the bare score 1, within 2 standard errors; per-call losses at 1.3 x the law's held error read
    their known answer (the exact expectations' ratio, molecule by molecule), exceedance above; the block carries no retired key; the run
    summary line carries no retired word.
W_EXACT  F702: molecules drawn whole on the law read 1 on the Law Sphere and on the control-free reading (10-seed means), the old per-CpG
    form reads off 1 on the same molecules, and the atlas laboratory's term is a pure divisor.
W_PUBLISHED, W_PERCELL_NO_L and the new forms of W_DOMAINS (exact expectation, each cell's own domains, meter removed), W_ARRAY_GLOBE
    (one Benjamini-Hochberg family, new seeds) and W_ATLAS_LAYERS (a) (exact expectation): second array-atlas patch 2026-12-11, bars in its results note.
W_ARRAY_LAWTEST, W_ARRAY_SWITCH, W_ARRAY_LAWROUTE, W_ARRAY_ENTROPY, W_ARRAY_CLUSTERING (ARRAY-LAW round 3, 2026-12-11): the ARRAY-LAW test's
    machinery, its switch, the array readings on the law route (R09-R12), R06 and R07 on arrays; bars in ARRAY_LAW_BARS_2026-12-11.md, written first.
W_SPHERE_TOOLS, W_WINDOW_SPAN, W_WHERE_NAMES, W_WHERE_GROUPS, W_WHERE_JUDGE, W_FRAG_REF, W_PLANT_TOOL (chain-defect patch 2026-12-11,
    wire_checks_defects.py): the older Law Sphere path retired and the sweep and fit on the v3 reading; window spans in kilobases; both gene
    relations in the names; region families; the judge; the fragment family's reference values read from their record; the planted-copy tool.
W_PURITY, W_DOMAINS, W_ARRAY_GLOBE, W_ARRAY_DISTANCE, W_ARRAY_TRANSFER (array-atlas wiring 2026-12-11): rule K18 (library purity), loose and
    firm domains at l* = 1/e and bare runs on the sample, the array address map, the Fisher-Rao angle from the expected state on arrays, and
    the law's levels carried onto the array scale (built, not yet a reading); bars in the results note, written before the first run.
"""
import os, sys, json, hashlib, tempfile, contextlib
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


@contextlib.contextmanager
def _lab(term):
    """A planted laboratory whose term is `term` (F702): the law module's calibration input ATLAS_TERM_LAW set for the duration of one check and
    restored after. The exact expectation carries no laboratory term and every reading divides by it, so molecules drawn on the law at its own
    per-call levels are a laboratory of term 1."""
    import stage_law_constants as LC
    old = LC.ATLAS_TERM_LAW; LC.ATLAS_TERM_LAW = term
    try: yield
    finally: LC.ATLAS_TERM_LAW = old


def _q_of_eps(eps):
    """The per-call loss at a maintained CpG in the planted copies: the law's held error itself, per site (stated here independently of the chain)."""
    return np.clip(np.asarray(eps, float), 0.0, 1.0)


def _atlas_dir(cells, layers, dictionary):
    """A synthetic atlas v3 folder: tier0/dictionary.json and tier1/<layer>/<layer>_chr1.parquet (cpg, pos and one column per cell), with its manifest."""
    import pandas as pd
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": dictionary}, open(f"{d}/tier0/dictionary.json", "w"))
    for name, (cpg, arr) in layers.items():
        os.makedirs(f"{d}/tier1/{name}", exist_ok=True)
        cols = {c: arr[j] for j, c in enumerate(cells)} if arr.ndim == 2 else {"territory": arr}
        pd.DataFrame(dict(cpg=cpg, pos=cpg * 9, **cols)).to_parquet(f"{d}/tier1/{name}/{name}_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q, d), bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False); return d


def _draw_whole(rng, level, shares, n_mol, lmin=6, lmax=12, dot=0.03):
    """Molecules drawn WHOLE (F702): each from one cell picked by the shares, every call at that cell's per-call level at its CpG (level: cells x
    CpGs, the probability a call reads 'C'), a few calls missing ('.'). Lines alternate, so both read halves carry molecules. Returns pat lines."""
    nC, N = level.shape; w = np.asarray(shares, float) / np.sum(shares); lines = []
    cell = rng.choice(nC, n_mol, p=w); ln = rng.integers(lmin, lmax + 1, n_mol); st = rng.integers(1, N - lmax, n_mol)
    for c, L, i in zip(cell, ln, st):
        p = level[c, i - 1:i - 1 + L]; u = rng.random(L); pat = np.where(u < p, "C", "T"); pat[rng.random(L) < dot] = "."
        lines.append(f"chr1\t{int(i)}\t{''.join(pat)}\t1")
    return lines


def _W2_one(seed=3):
    """One seed of W2. Two cells X, Y (shares 1/2) on 400 X-held runs (Y bare there) and 400 X-bare runs (Y held), 5 CpGs each, 3 loose CpGs
    between runs, then 8,000 all-bare CpGs (the meter counted well below the bare score's own error); molecules of 6-12 calls drawn WHOLE across runs, gaps and all-bare CpGs, each from one cell at its
    per-call level at every CpG (held 1 - q, q = EPS_DOMAIN(x, L_c); bare STRAY_DOMAIN(x, L_c, kappa_c); loose the atlas level 0.5), in a
    laboratory of term 1. X's held score A (fitted per-call loss over the law's per-call loss) and bare score B (meter = the excess over the law
    at the all-bare CpGs, 0 here up to counting) should read 1."""
    import stage_percell_law as S, stage_law_constants as LC
    rng = np.random.default_rng(seed); R, K, G, NB = 400, 5, 3, 8000
    per = 2 * (K + G); n = R * per; N = n + NB; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.full((2, n), 3, np.int8); lvl = np.full((2, n), 65535, np.uint16); x = np.full((2, N), 0.30); x[:, n:] = 0.20
    lo, hi, rc, rk = [], [], [], []
    for r in range(R):
        a = r * per
        cls[0, a:a + K] = 1; cls[1, a:a + K] = 2; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(1)               # X holds, Y bare
        b = a + K + G; cls[0, b:b + K] = 2; cls[1, b:b + K] = 1; lo.append(cpg[b]); hi.append(cpg[b + K - 1]); rc.append(0); rk.append(2)   # X bare, Y holds
    lvl[cls == 3] = 32767
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x[:, :n] * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.arange(n + 1, N + 1, dtype=np.int64))
    par = {"X": dict(L=0.20, kappa=0.70), "Y": dict(L=0.30, kappa=0.90)}
    d = _atlas_dir(["X", "Y"], {"x250": (np.arange(1, N + 1), (x * 250).astype(np.uint16))}, par)
    cfull = np.concatenate([cls, np.full((2, NB), 2, np.int8)], 1); level = np.empty((2, N))
    for j, c in enumerate(["X", "Y"]):
        eps = np.asarray(LC.EPS_DOMAIN(x[j], par[c]["L"]), float); stray = np.asarray(LC.STRAY_DOMAIN(x[j], par[c]["L"], par[c]["kappa"]), float)
        level[j] = np.where(cfull[j] == 1, 1 - _q_of_eps(eps), np.where(cfull[j] == 2, stray, 0.5))
    lines = _draw_whole(rng, level, [0.5, 0.5], int(1.0 * N))
    with _lab(1.0): out = S.read(lines, {"X": 0.5, "Y": 0.5}, ref=ref, r=d)
    h, b = out["cells"]["X"]["held"], out["cells"]["X"]["bare"]
    okA = abs(h["A_cell"] - 1) <= 2 * h["A_se"]; okB = abs(b["B_cell"] - 1) <= 2 * b["B_se"]
    return okA and okB, dict(A=h["A_cell"], A_se=h["A_se"], B=b["B_cell"], B_se=b["B_se"], loss_law=round(h["loss_law"], 5), q_law=round(b["q_law"], 5),
                             A_old_form=round(h["loss_cell"] / h["eps_law"], 4), meter=out["meter"].get("meter"), meter_excess=out["meter"].get("excess"), meter_status=out["meter"].get("status"))


def _walk_dict(q):
    """P(qualify) and E[isolated losses x 1{qualify}] for one molecule with per-call losses q, by a dictionary walk over its patterns (the F702
    diagnostic's walk, independent of the chain's array walk): state (losses so far, last two calls), losses capped at the qualifying maximum."""
    import stage_q2_selfref as Q2
    Lc = len(q); kmax = max(k for k in range(Lc + 1) if (Lc - k) >= Q2.QUAL_MIN_METH * Lc); st = {(0, None, None): (1.0, 0.0)}
    for j in range(Lc):
        new = {}
        for (k, a, b), (p, s_) in st.items():
            for x, px in ((0, 1 - q[j]), (1, q[j])):
                if k + x > kmax or px <= 0: continue
                add = 1.0 if (b == 1 and a == 0 and x == 0) else 0.0; key = (k + x, b, x); P0, S0 = new.get(key, (0.0, 0.0)); pp = p * px
                new[key] = (P0 + pp, S0 + s_ * px + add * pp)
        st = new
    return sum(v[0] for v in st.values()), sum(v[1] for v in st.values())


def W3(seed=5):
    """Law Sphere on the atlas v3 (### WIRE-SPHERE): a synthetic atlas of 3 cells on 6,000 CpGs (levels constant within each 50-CpG pixel), a
    sample drawn per call at the mixture's law level. Checks: (a) per-CpG counts summed into pixels equal counting on the pixels; (b) each pixel's
    expected level and held error equal a brute-force sum; (c) the whole-sample maintenance error rate equals the counter's isolated losses
    over a dictionary-walk brute force of its exact expectation on every qualifying molecule (F702), on the laboratory's term;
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
    # the per-call level at a held CpG is 1 - q with q = eps, the law's held error per site (stated here independently of the chain)
    def _q_bisect(eps):
        return np.clip(np.asarray(eps, float), 0.0, 1.0)
    import stage_law_constants as _LC0; lvq = lvl.copy(); hm = cls == 1; lvq[hm] = 1 - _q_bisect(_LC0.EPS_LAB(1 - lvl[hm]))   # amendment 2
    w = np.array([0.2, 0.3, 0.5]); e_true = w @ lvq
    lines = []
    for _ in range(N * 40 // 8):
        i = int(rng.integers(1, N - 8)); pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(8), e_true[i - 1:i + 7])); lines.append(f"chr1\t{i}\t{pat}\t1")
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); Cd = LS.count_pat_units(lines, umap)
    ok_a = all(np.allclose(C[k], Cd[k]) for k in Cd)
    X = LS.expect_v3(Cc, umap, sh, r=d, mols=LS.held_molecules(lines)); calls = Cc["calls_a"] + Cc["calls_b"]; u = umap[1:N + 1]
    e_bf = np.bincount(u, calls[1:N + 1] * e_true, nU) / np.maximum(np.bincount(u, calls[1:N + 1], nU), 1)
    hw = (cls == 1).T @ w; ep = np.where(hw > 0, ((cls == 1) * (1 - lvl)).T @ w / np.where(hw > 0, hw, 1), np.nan); o = Cc["opp"][1:N + 1]; okh = hw > 0
    eps_bf = np.bincount(u[okh], (o * ep)[okh], nU) / np.bincount(u[okh], o[okh], nU)
    m = np.isfinite(eps_bf) & np.isfinite(X["eps"])
    ok_b = np.allclose(X["e"], e_bf, atol=1e-9) and np.allclose(X["eps"][m], eps_bf[m], atol=1e-9) and (np.isfinite(eps_bf) == np.isfinite(X["eps"])).all()
    rec, Lay = LS.reading_v3(C, X); W = rec["whole"]
    import stage_law_constants as _LC, stage_q2_selfref as _Q2
    pile = LS.pileup_mask(C["calls_a"] + C["calls_b"]); mh = (C["opp"] > 0) & np.isfinite(X["eps"]) & ~pile
    hv_old = (C["err"][mh].sum() / C["opp"][mh].sum()) / ((C["opp"][mh] * X["eps"][mh]).sum() / C["opp"][mh].sum()) / _LC.ATLAS_TERM_LAW   # the old per-CpG form, shown
    qc = np.where(cls == 1, _q_bisect(1 - lvl), 1 - lvl); ob = ex_bf = obh = exh = 0.0       # each cell's per-call loss, no laboratory term (F702)
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        i, pat = int(line.split("\t")[1]), line.split("\t")[2]
        if len(pat) < _Q2.QUAL_MIN_CALLS or pat.count("C") < _Q2.QUAL_MIN_METH * len(pat) or pile[umap[i]]: continue
        o_ = sum(1 for j in range(1, len(pat) - 1) if pat[j] == "T" and pat[j - 1] == "C" and pat[j + 1] == "C")
        PS = [_walk_dict(qc[c, i - 1:i - 1 + len(pat)].tolist()) for c in range(3)]; e_ = (w @ [p_[1] for p_ in PS]) / (w @ [p_[0] for p_ in PS])
        ob += o_; ex_bf += e_
        if (cls[:, i - 1:i - 1 + len(pat)] == 1).all(): obh += o_; exh += e_   # 2026-12-13 (register THE HELD-CALL TERM IS 1): the headline hold reads held-only molecules, every call held by every cell
    hv_bf = ob / ex_bf / _LC.ATLAS_TERM_LAW; hv_bfh = obh / exh / _LC.ATLAS_TERM_LAW
    ok_c = abs(W["hold_vs_law"] - hv_bfh) <= 1e-4 and abs(W["hold_vs_law_all_molecules"] - hv_bf) <= 1e-4
    se = np.sqrt(2.0 / max(int(np.isfinite(Lay["alarm_law"]).sum()), 1)) / 2; ok_d = abs(W["alarm_law"] - 1) <= 2 * se
    return ok_a and ok_b and ok_c and ok_d, dict(units_equal=ok_a, expect_equal=ok_b, hold_vs_law=W["hold_vs_law"], brute_held_only=round(float(hv_bfh), 4), all_molecules=W.get("hold_vs_law_all_molecules"), brute=round(float(hv_bf), 4), old_per_cpg_form=round(float(hv_old), 4),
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
    return ok, dict(seeds=seeds, A_mean=round(float(A.mean()), 4), A_sem=round(float(sa), 4), B_mean=round(float(B.mean()), 4), B_sem=round(float(sb), 4),
                    A_old_form_mean=round(float(np.mean([r["A_old_form"] for r in R])), 4), meter_mean=round(float(np.mean([r["meter"] for r in R])), 6))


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
    (not pooled); (c) a cell with no kappa in the dictionary takes KAPPA_POOLED, flagged; (d) a second sample whose per-call losses give 1.3 x
    the law's held error reads its known answer, the counter's exact expectation there over the law's (stage_q2_selfref.qual_iso_expect, molecule
    by molecule, 1.26 on these 6-10-call molecules: the qualifying rule compresses a departure), state 'exceedance above'; (e) the block keeps the raw counts and carries none of the retired keys; a Stage Q0 stop is not
    read; (f) the run summary line (sequencing and array branches, read and not read) carries no retired word.
    F702: the maintenance error rate is read on molecules (each unit 10 CpGs; 20 molecules of 6-10 calls per firm unit, one in ten reaching
    into the bare unit beside it and so left out), drawn whole at the law's per-call loss q, q = EPS_DOMAIN(x, L), in a laboratory of
    term 1; the counts above still give the layout (x, firm units) and the bare side."""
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
    BU = 10; umap = np.concatenate([[-1], np.repeat(np.arange(n), BU), [-1]]).astype(np.int64); fu = np.nonzero(firm)[0]
    def molecules(scale, per=20):
        """Molecules drawn whole on the law in the firm units (per-call loss q at scale x the law's held error); returns lines and the known answer's parts."""
        import stage_q2_selfref as Q2
        q = _q_of_eps(scale * np.asarray(LC.EPS_DOMAIN(f, Lsam), float)); q0 = _q_of_eps(np.asarray(LC.EPS_DOMAIN(f, Lsam), float)); lines, ka, kb, memo = [], 0.0, 0.0, {}
        for u in np.repeat(fu, per):
            Lm = int(rng.integers(6, BU + 1)); out = rng.random() < 0.1; s0 = int(rng.integers(0, BU - Lm + 1)) if not out else BU - Lm + int(rng.integers(1, 4))
            lv = np.array([1 - q[u] if s0 + t < BU else p_stray[u + 1] for t in range(Lm)]); pat = "".join(np.where(rng.random(Lm) < lv, "C", "T"))
            if len(lines) % 2 == 1 and not out and pat.count("C") >= Q2.QUAL_MIN_METH * Lm:   # a counted molecule: its known answer's parts
                for key, qq in (((Lm, u, 1), q[u]), ((Lm, u, 0), q0[u])):
                    if (Lm, f[u], key[2]) not in memo: memo[(Lm, f[u], key[2])] = Q2.qual_iso_expect(Lm, float(qq))
                ka += memo[(Lm, f[u], 1)]; kb += memo[(Lm, f[u], 0)]
            lines.append(f"chr1\t{int(u * BU + 1 + s0)}\t{pat}\t1")
        return lines, ka / kb
    C = counts(1.0); rec = BS.read(C, ref, Lsam, uu, LS.pileup_mask)
    lines1, K1 = molecules(1.0); lines2, K2 = molecules(1.3)
    with _lab(1.0): cf = LE.read(C, ref, Lsam, mols=LS.held_molecules(lines1), umap=umap)
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {"planted cell": {"L": Lsam, "kappa": kap}, "other cell": {"L": 0.30}}}, open(f"{d}/tier0/dictionary.json", "w"))
    p = f"{d}/tier0/dictionary.json"; pd.DataFrame([dict(file="tier0/dictionary.json", bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())]).to_csv(f"{d}/manifest.csv", index=False)
    sc = BS.score(rec, "planted cell", r=d); sp = BS.score(rec, "other cell", r=d)
    ok_b = sc.get("status") == "OK" and abs(sc["bare_score"] - 1) <= 2 * sc["bare_score_se"] and not sc["kappa_pooled"] and sc["kappa"] == kap
    ok_c = sp.get("status") == "OK" and sp["kappa_pooled"] and sp["kappa"] == round(float(LC.KAPPA_POOLED), 4) and bool(sp["flags"])
    old = dict(stage="Q2", reading="IAM-A", cell="planted cell", A=0.91, band=dict(lo=0.78, hi=1.06), state="Normal", predicted=0.045, derived_line="derived_line_v1",
               band_derived=dict(lo=0.87, hi=1.18), state_derived="Normal", A_derived=1.0, predicted_derived=0.04, counting=dict(A_95=[0.90, 0.92]),
               development="commissioned on healthy blood CD8 T cells", reference="the sample's own loose share (self-reference line v1)",
               held_err=float(C["err"].sum() / opp.sum()), loose_share=Lsam, sites=dict(islands={}), A_control_free=cf.get("A_control_free"),
               count=dict(loose_share=Lsam, held_err=float(C["err"].sum() / opp.sum()), held_opp=float(opp.sum())))
    o = dict(iam_a=dict(old), law_sphere=dict(control_free=cf), cell_shares=dict(cells=[dict(cell="planted cell", share=1.0)]))
    with _lab(1.0): RS._maintenance_block(o)
    q = o["iam_a"]
    ok_a = q.get("maintenance_error_rate") is not None and abs(q["maintenance_error_rate"] - 1) <= 2 * q["maintenance_error_rate_se"] and q["state"] == "inside the operating range"
    with _lab(1.0): o2 = dict(iam_a=dict(old), law_sphere=dict(control_free=LE.read(C, ref, Lsam, mols=LS.held_molecules(lines2), umap=umap))); RS._maintenance_block(o2)
    q2 = o2["iam_a"]
    ok_d = q2.get("maintenance_error_rate") is not None and abs(q2["maintenance_error_rate"] - K2) <= 2 * q2["maintenance_error_rate_se"] and q2["state"] == "exceedance above"
    gone = ("A", "band", "predicted", "derived_line", "band_derived", "state_derived", "A_derived", "predicted_derived", "counting", "development", "reference", "A_control_free")
    o3 = dict(iam_a=dict(stage="Q2", reading="IAM-A", cell="planted cell", A=None, refusal_code="Q01_FILE", refusal="Stage Q0 stopped the file: IAM-A cannot read a truncated file"),
              law_sphere=dict(control_free=cf))
    RS._maintenance_block(o3); q3 = o3["iam_a"]
    ok_e = (not any(k in q for k in gone) and q["count"] == old["count"] and q["reading"] == "maintenance error rate" and q["sites"] == old["sites"]
            and q3["maintenance_error_rate"] is None and "IAM-A" not in str(q3.get("refusal")))
    lines = [RS._summary_line(o, "PLANTED", True), RS._summary_line(o3, "PLANTED_STOPPED", True), RS._summary_line(dict(iam_a={}), "NO_SEQ", True),
             RS._summary_line(dict(o, met_a=dict(A=0.98, state="Normal"), tare=dict(A_rel=1.01), met_a_cscore=dict(C=1.0)), "PLANTED_ARRAY", False)]
    retired = re.compile(r"IAM-A|Met-A|C-Score|healthy|Normal", re.I); ok_f = not any(retired.search(s) for s in lines)
    ok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f
    return ok, dict(maintenance=q.get("maintenance_error_rate"), maintenance_se=q.get("maintenance_error_rate_se"), state=q.get("state"),
                    operating_range=q.get("operating_range"), held_errors=q.get("held_errors_counted"),
                    maintenance_at_1p3=q2.get("maintenance_error_rate"), known_answer_at_1p3=round(float(K2), 4), known_answer_at_1=round(float(K1), 4), maintenance_at_1p3_se=q2.get("maintenance_error_rate_se"), state_at_1p3=q2.get("state"),
                    bare_score=sc.get("bare_score"), bare_score_se=sc.get("bare_score_se"), D=sc.get("D"), D_law=sc.get("D_law"), kappa=sc.get("kappa"),
                    kappa_sample=round(float(rec.get("kappa", float("nan"))), 4), bare_bins=len(rec.get("bare_bins") or []),
                    pooled_kappa=sp.get("kappa"), pooled_flagged=sp.get("kappa_pooled"), checks=dict(a=ok_a, b=ok_b, c=ok_c, d=ok_d, e=ok_e, f=ok_f),
                    summary_line=lines[0].strip())



def W_COMPSEP(line=None):
    """PERCELL-VISIBILITY part c: the component-separation estimator recovers planted per-cell scores in a mixture. Three cells (shares
    0.70, 0.20, 0.10) on 300,000 CpGs with random classes and the law's levels; planted held scores A = (1.0, 1.5, 0.8) and unmethylated-side
    scores B = (1.0, 2.0, 1.0); calls Poisson(8) per CpG, drawn binomially; 40 seeds (12 left the SE-to-scatter ratio itself too uncertain to judge). Passes when every planted value lies within 2 SE of its
    mean reading and the stated SE matches the seed-to-seed scatter within a factor of 1.5. W_COMPSEP_LINE: the same sample read through an
    instrument line (a = 0.028, b = 0.967, pd01's own), the scorer given the line (Planck's stage 8)."""
    import numpy as np, stage_percell_law as PL, stage_law_constants as LC
    K, Ns = 3, 300_000; f = np.array([0.70, 0.20, 0.10]); A = np.array([1.0, 1.5, 0.8]); B = np.array([1.0, 2.0, 1.0])
    R = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        cl = rng.choice([1, 2, 3], size=(Ns, K), p=[0.6, 0.3, 0.1]).astype(np.int8)
        L = np.where(cl == 1, 1 - LC.EPS_LAW * rng.uniform(0.6, 1.6, (Ns, K)), np.where(cl == 2, rng.uniform(0.005, 0.04, (Ns, K)), rng.uniform(0.3, 0.7, (Ns, K))))
        mu = np.where(cl == 1, 1 - A * (1 - L), np.where(cl == 2, B * L, L)); p = np.clip(mu @ f, 0, 1) if line is None else np.clip(line[0] + line[1] * (mu @ f), 0, 1)
        n = rng.poisson(8, Ns).astype(float); ok = n > 0; y = rng.binomial(n[ok].astype(int), p[ok]) / n[ok]
        S = dict(gg=np.zeros((2 * K, 2 * K)), gh=np.zeros((2 * K, K)), gy=np.zeros(2 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=["a", "b", "c"])
        PL._acc_arrays(S, cl[ok], L[ok], y, n[ok], f, line=line)
        o = PL.compsep_solve(S, f, None)
        R.append([[o["cells"][c][t] for c in "abc"] for t in ("A", "B")] + [[o["cells"][c][t + "_se"] for c in "abc"] for t in ("A", "B")])
    R = np.array(R, float); mean = R[:, :2].mean(0); sd = R[:, :2].std(0, ddof=1); se = R[:, 2:].mean(0); truth = np.array([A, B])
    pulls = np.abs(mean - truth) / (se / np.sqrt(len(R))); ratio = se / sd
    ok = bool((np.abs(mean - truth) <= 2 * se).all() and (ratio > 1 / 1.5).all() and (ratio < 1.5).all())
    return ok, dict(mean_A=mean[0].round(4).tolist(), mean_B=mean[1].round(4).tolist(), se_A=se[0].round(4).tolist(), se_B=se[1].round(4).tolist(),
                    se_over_scatter=ratio.round(2).tolist(), pull_of_mean=pulls.round(2).tolist())


def W_COMPSEP_LOOSE(seeds=40):
    """PC01 (PERCELL-LOOSE plan): the three-side component separation recovers each cell's planted loose-side score C. The W_COMPSEP design
    (three cells 0.70 / 0.20 / 0.10, 300,000 CpGs, classes held / bare / loose at 0.6 / 0.3 / 0.1, Poisson(8) calls, 40 seeds); arm 1 C = (1, 1, 1),
    A = B = 1; arm 2 C = (1.0, 0.8, 1.2), A = (1.0, 1.5, 0.8), B = (1.0, 2.0, 1.0). K1 every planted C within 2 SE of its mean reading in both arms;
    K2 the stated SE of C matches the seed-to-seed scatter within a factor of 1.5; K3 no spill: the two-side A and B on the same data are identical
    whether or not the three-side solve runs."""
    import numpy as np, stage_percell_law as PL, stage_law_constants as LC
    K, Ns = 3, 300_000; f = np.array([0.70, 0.20, 0.10]); arms = {1: (np.ones(3), np.ones(3), np.ones(3)),
                                                                 2: (np.array([1.0, 1.5, 0.8]), np.array([1.0, 2.0, 1.0]), np.array([1.0, 0.8, 1.2]))}
    rep = {}; ok_all = True
    for arm, (A, B, Cl) in arms.items():
        R = []; spill = True
        for seed in range(seeds):
            rng = np.random.default_rng(1000 * arm + seed)
            cl = rng.choice([1, 2, 3], size=(Ns, K), p=[0.6, 0.3, 0.1]).astype(np.int8)
            L = np.where(cl == 1, 1 - LC.EPS_LAW * rng.uniform(0.6, 1.6, (Ns, K)), np.where(cl == 2, rng.uniform(0.005, 0.04, (Ns, K)), rng.uniform(0.3, 0.7, (Ns, K))))
            mu = np.where(cl == 1, 1 - A * (1 - L), np.where(cl == 2, B * L, np.clip(Cl * L, 0, 1))); p = np.clip(mu @ f, 0, 1)
            n = rng.poisson(8, Ns).astype(float); ok = n > 0; y = rng.binomial(n[ok].astype(int), p[ok]) / n[ok]
            def two():
                S2 = dict(gg=np.zeros((2 * K, 2 * K)), gh=np.zeros((2 * K, K)), gy=np.zeros(2 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=["a", "b", "c"])
                PL._acc_arrays(S2, cl[ok], L[ok], y, n[ok], f); return PL.compsep_solve(S2, f, None)
            o2a = two() if seed < 3 else None
            S3 = PL.stats3(["a", "b", "c"]); PL._acc_arrays3(S3, cl[ok], L[ok], y, n[ok], f); o3 = PL.compsep3_solve(S3, f)
            if seed < 3: spill &= (o2a == two())
            R.append([o3["cells"][c]["C"] for c in "abc"] + [o3["cells"][c]["C_se"] for c in "abc"])
        R = np.array(R, float); mean = R[:, :3].mean(0); sd = R[:, :3].std(0, ddof=1); se = R[:, 3:].mean(0); ratio = se / sd
        k1 = bool((np.abs(mean - Cl) <= 2 * se).all()); k2 = bool(((ratio > 1 / 1.5) & (ratio < 1.5)).all())
        ok_all &= k1 and k2 and spill
        rep[f"arm{arm}"] = dict(planted_C=Cl.tolist(), mean_C=mean.round(4).tolist(), se_C=se.round(4).tolist(), se_over_scatter=ratio.round(2).tolist(), K1=k1, K2=k2, K3_no_spill=bool(spill))
    return ok_all, rep


def W_ATTRIB_POSTERIOR(n=200_000, boots=40):
    """PC02 step 1 (PERCELL-COPY K1, synthetic): posterior attribution recovers the planted shares of whole molecules. Cases: marker levels 0.9/0.1
    and 0.8/0.2 (each cell high at its own markers, low elsewhere), molecules of 3 and 5 CpGs, three cells at shares 0.70 / 0.20 / 0.10 and a
    fourth case at 0.90 / 0.05 / 0.05; 200,000 molecules each. K1: every share within 2 SE of the truth (SE by molecule bootstrap)."""
    import numpy as np, stage_percell_law as PL
    rep = {}; ok_all = True
    for hi, lo in ((0.9, 0.1), (0.8, 0.2)):
        for k in (3, 5):
            for fs in ((0.70, 0.20, 0.10), (0.90, 0.05, 0.05)):
                rng = np.random.default_rng(int(hi * 100) + k * 7 + int(fs[0] * 100)); K = 3; f = np.array(fs)
                src = rng.choice(K, size=n, p=f); mk = rng.integers(0, K, size=n)   # each molecule sits at one cell's markers
                lev = np.full((n, k, K), lo); lev[np.arange(n), :, mk] = hi
                Y = (rng.random((n, k)) < lev[np.arange(n), :, src]).astype(float)
                o = PL.attribute_posterior(Y, lev, np.ones(K) / K)
                B = []
                for b in range(boots):
                    ix = rng.integers(0, n, n); B.append(PL.attribute_posterior(Y[ix], lev[ix], o["shares"])["shares"])
                se = np.std(np.array(B), 0, ddof=1); ok = bool((np.abs(o["shares"] - f) <= 2 * se).all()); ok_all &= ok
                rep[f"{hi}/{lo} k{k} {fs}"] = dict(shares=o["shares"].round(4).tolist(), se=se.round(4).tolist(), other_weight=np.round(o["weight_from_other_cells"], 3).tolist(), K1=ok)
    return ok_all, rep

CHECKS = dict(W1=W1, W2=W2, W3=W3, W4=W4, W5=W5, W5U=W5U, W6=W6)


def W_COMPSEP_LINE():
    return W_COMPSEP(line=(0.028, 0.967))

def W_LOCATOR(seed=17, n_plant=100, phi_true=1.6, half_depth=4, excess_over_limit=1.5, copies=20):
    """The Locator on the law (Locator wiring 2026-12-10). A synthetic atlas v3 of 3 cells on 240,000 CpGs (4,800 pixels of 50 CpGs): per pixel and
    cell a class, held (p 0.6) or unmethylated, with the law module's levels at a domain looseness x drawn per pixel and cell (held 1 - EPS_DOMAIN(x, L),
    unmethylated STRAY_DOMAIN(x, L, KAPPA_POOLED), L = 0.2). The sample: shares 0.2 / 0.3 / 0.5; per CpG and read half Poisson(half_depth) calls; per
    pixel and half the methylated calls beta-binomial at the law's per-call level (held CpGs at 1 - q, q = T eps per site),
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
    def _q_bisect(eps):
        return np.clip(np.asarray(eps, float), 0.0, 1.0)   # the per-call loss is the law's held error per site, q = eps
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
    C0 = LS.to_units(Cc0, umap); r0 = SW.run_law(C0, X, phi=DT.measure_phi(C0)); q = SW.FDR
    any_call, p05 = [], {"loss": [], "gain": []}
    for k_ in range(copies):
        Ck = C0 if k_ == 0 else LS.to_units(draw(person()[0]), umap); phk = DT.measure_phi(Ck); rk = r0 if k_ == 0 else SW.run_law(Ck, X, phi=phk); Pk = SW.pixel_sides(Ck, X)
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
    C1 = LS.to_units(draw(level), umap); PH1 = DT.measure_phi(C1); r1 = SW.run_law(C1, X, phi=PH1)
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
    """The window reader on the law (Locator wiring 2026-12-10, as decided: independence at each site's own held error). A synthetic atlas
    v3 of 2 cells (shares 0.4 / 0.6) on 60,000 CpGs (1,200 pixels of 50; 60 windows of 20 pixels), every CpG held in both cells at the law module's
    level 1 - EPS_DOMAIN(x, L) with its own domain looseness x per cell (log-uniform 0.02 to 5, L = 0.2), so the held error differs from site to
    site and from cell to cell. Molecules: 3,000 per window, each from one cell by the shares, 10 to 30 consecutive CpGs with about 8 % uncalled,
    every call lost independently at that cell's per-call loss q (q = T eps per site).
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
        return np.clip(np.asarray(eps, float), 0.0, 1.0)   # the per-call loss is the law's held error per site, q = eps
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
from wire_checks_fragments import W_FRAG_WINDOWS, W_FRAG_BAM, W_FRAG_PAT
CHECKS["W_FRAG_WINDOWS"] = W_FRAG_WINDOWS
CHECKS["W_FRAG_BAM"] = W_FRAG_BAM
CHECKS["W_FRAG_PAT"] = W_FRAG_PAT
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
_WAL_POS0 = 2_100_000   # the synthetic CpGs sit in chr1:2.10-2.22 Mb, clear of the ENCODE Blacklist v2 (hg19 chr1:0-750,100 is blacklisted, and the set-aside marks blacklisted CpGs by position)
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
    pd.DataFrame(dict(cpg=np.arange(1, n + 1), pos=_WAL_POS0 + np.arange(1, n + 1) * 9, mask=mask)).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet", row_group_size=5000)
    np.savez_compressed(f"{d}/tier0/percell_ref_v3.npz", allheld=np.arange(1, 6001, dtype=np.int64), allbare=np.arange(12001, 12501, dtype=np.int64))
    os.makedirs(f"{d}/tier1/x250"); xr = np.random.default_rng(7)   # decision D7: each cell's domain looseness (x250) at every CpG
    pd.DataFrame(dict(cpg=np.arange(1, n + 1), pos=_WAL_POS0 + np.arange(1, n + 1) * 9, X=xr.uniform(10, 250, n).astype(np.float32), Y=xr.uniform(10, 250, n).astype(np.float32))).to_parquet(f"{d}/tier1/x250/x250_chr1.parquet")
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
    return d, dict(iX=iX, lX=lX, oX=oX, iY=iY, lY=lY, oY=oY, x250=pd.read_parquet(f"{d}/tier1/x250/x250_chr1.parquet"))


def _WAL_eps(P, shares=(("X", 0.05, 0.2), ("Y", 0.01, 0.3))):
    """Decision D7: the law's held error at CpGs 1-6000 (the all-held set), EPS_DOMAIN at each CpG's own looseness and each cell's loose share
    (the synthetic dictionary's L), mixed in the read's shares."""
    import stage_law_constants as LC
    X = P["x250"].iloc[:6000]; w = np.array([s for _, s, _ in shares]); w = w / w.sum(); e = np.zeros(6000)
    for (c, _, L), wk in zip(shares, w): e += wk * np.asarray(LC.EPS_DOMAIN(np.clip(X[c].to_numpy(float) / 250.0, 1e-3, 1.0), L), float)
    return e


def _WAL_sample(n, P, seed, held_factor=1.0, fX=0.05):
    """Per-CpG counts planted on the law: held errors at the all-held CpGs at held_factor x the law's held error as the atlas laboratory reads
    it; X's identifiers at X's share fX, Y absent; the set-aside CpGs planted far off (every opportunity an error, every call written)."""
    import stage_law_constants as LC
    rng = np.random.default_rng(seed); Z = lambda: np.zeros(n + 2)
    C = dict(err=Z(), opp=Z(), meth_a=Z(), calls_a=Z(), meth_b=Z(), calls_b=Z())
    C["opp"][1:6001] = 50; C["err"][1:6001] = rng.binomial(50, held_factor * LC.EPS_LAB(_WAL_eps(P)), 6000)   # decision D7: the law at each CpG
    C["err"][5001:6001] = 50                                                    # allelic-candidate CpGs: must be left out
    for idx, l, o, f in ((P["iX"], P["lX"], P["oX"], fX), (P["iY"], P["lY"], P["oY"], 0.0)):
        p = o + f * (l - o); k = rng.binomial(30, p)
        C["calls_a"][idx] = 15; C["calls_b"][idx] = 15; C["meth_a"][idx] = k // 2; C["meth_b"][idx] = k - k // 2
    C["meth_a"][9501:9701] = C["calls_a"][9501:9701]; C["meth_b"][9501:9701] = C["calls_b"][9501:9701]   # chrX identifiers: must be left out
    return C


def _WAL_mols(P, seed, held_factor=1.0, n_mol=60000, w=(5 / 6, 1 / 6)):
    """A4 (2026-12-11): molecules drawn WHOLE over CpGs 1-6000 of the W_ATLAS_LAYERS atlas from X or Y by the read's shares (0.05 : 0.01), each
    call at its cell's per-call loss q, q = held_factor x EPS_DOMAIN(x_c, L_c) per site (_q_of_eps); the allelic-candidate CpGs
    5001-6000 at a coin flip (must be left out). Returns (qualifying molecules, the known answer over the molecules lying wholly in CpGs 1-5000)."""
    import stage_law_constants as LC, stage_law_sphere as LS
    X = P["x250"].iloc[:6000]; eps = np.vstack([np.asarray(LC.EPS_DOMAIN(np.clip(X[c].to_numpy(float) / 250.0, 1e-3, 1.0), L), float) for c, L in (("X", 0.2), ("Y", 0.3))])
    q_true, q_law = _q_of_eps(held_factor * eps), _q_of_eps(eps); q_true[:, 5000:] = 0.5
    lines = _draw_whole(np.random.default_rng(seed), 1 - q_true, list(w), n_mol, dot=0.0); mols = LS.held_molecules(lines)
    pad = lambda q: np.hstack([np.full((2, 1), np.nan), q, np.full((2, 1), np.nan)])
    member = np.zeros(6002, bool); member[1:5001] = True
    return mols, _known_exact(mols, member, pad(q_true), pad(q_law), np.asarray(w))


def W_ATLAS_LAYERS(seeds=40, first=101):   # register ATLAS-LAYERS BACKGROUND (2026-12-11): 40 fresh seeds 101-140; the 10-seed bar on 1-10 stays NOT MET on record
    """The atlas layers (stage_atlas_layers) on a synthetic atlas v3 with known answers, judged by the agreed seed test (mean over seeds against
    the planted value with its standard error of the mean, k = 2): (a) the constitutive background on the counter's exact expectation (A4, 2026-12-11), molecules drawn whole on the law, reads 1, and
    at 1.3 x the held error reads its known answer (sum E_planted / sum E_law) with an exceedance above in every seed; the allelic-candidate CpGs (planted all errors) are left out; (b) X's identifiers
    stacked with brilliance weights recover the planted share 0.05, Y's (absent) recover 0; the chrX identifiers (planted all written) are left
    out; (c) the covariance sum factor equals the brute-force sum of the correlation matrix (to 1e-9), and 1 + 0.2 (n - 1) at constant 0.2;
    (d) X's noise is its own, Y's borrowed; (e) the Locator's places carry the laboratory-split z at their unit exactly; (f) the run summary
    carries no retired word."""
    import stage_atlas_layers as AL
    n = 13000; d, P = _WAL_atlas(n); A1, A13, ex13, fX, fY, seX, seY, aside = [], [], [], [], [], [], [], []; K13 = []
    where = {"loss": {"places": [{"unit": 5}, {"unit": 37}]}, "gain": {"places": [{"unit": 99}]}}
    for s in range(first, first + seeds):
        m1, _ = _WAL_mols(P, s, 1.0); m13, k13 = _WAL_mols(P, 1000 + s, 1.3); K13.append(k13)
        with _lab(1.0):   # A4 (2026-12-11): the constitutive background on the counter's exact expectation, molecules drawn whole on the law
            o1 = AL.read(_WAL_sample(n, P, s), r=d, shares={"X": 0.05, "Y": 0.01}, where=where, block=50, n_units=100, mols=m1)
            o13 = AL.read(_WAL_sample(n, P, 1000 + s, held_factor=1.3), r=d, shares={"X": 0.05, "Y": 0.01}, where=where, block=50, n_units=100, mols=m13)
        cb = o1["constitutive_background"]; A1.append(cb["reading"]); aside.append(cb["cpgs_set_aside"])
        A13.append(o13["constitutive_background"]["reading"]); ex13.append(bool(o13["constitutive_background"]["exceedance"]))
        st = o1["identifier_stack"]["cells"]; fX.append(st["X"]["stacked_share"]); seX.append(st["X"]["stacked_share_se"])
        fY.append(st["Y"]["stacked_share"]); seY.append(st["Y"]["stacked_share_se"])
    A1, A13, fX, fY = map(np.array, (A1, A13, fX, fY)); sem = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    ok_a = abs(A1.mean() - 1) <= 2 * sem(A1) and abs(A13.mean() - np.mean(K13)) <= 2 * sem(A13) and all(ex13) and all(a == 1000 for a in aside)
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
    info = dict(seeds=seeds, background_A_mean=round(float(A1.mean()), 4), background_A_sem=round(float(sem(A1)), 4), background_A13_mean=round(float(A13.mean()), 4), background_A13_known=round(float(np.mean(K13)), 4),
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


# ===== BEGIN EXACT-EXPECTATION CHECK (F702, 2026-12-10) =====
def _W_EXACT_one(seed=23):
    """One seed of W_EXACT. F702: a sample drawn exactly on IAM's Law reads 1 on the held-error counter's exact expectation, on the Law Sphere AND on the control-free
    reading; the old per-CpG form reads off 1 on the same molecules. Laboratory of term 1 (_lab); a last leg restores the atlas term and checks it
    enters as a pure divisor.
    (a) Law Sphere: a synthetic atlas v3 of 3 cells on 8,000 CpGs (50-CpG pixels), each cell's class (held, bare, loose) in runs of 1-8 CpGs drawn
        independently, so molecules cross classes; law levels from the law module (held 1 - eps, eps = EPS_DOMAIN(x, L); bare STRAY_DOMAIN; loose
        0.55-0.85). 60,000 molecules of 6-12 calls drawn WHOLE (one cell by the shares 0.6/0.3/0.1, every call at that cell's per-call level:
        held 1 - q with q = eps, else the law level). Whole-sample hold_vs_law within 2 SE of 1; the old per-CpG form (the counter's rate
        over the opportunity-weighted eps of the holding cells) beside it.
    (b) control-free: one layout of 2,400 units of 10 CpGs in three blocks of fixed domain looseness (0.08, 0.15, 0.25), firm units in pairs (20
        CpGs) between a bare and a loose unit, loose share 0.20; molecules of 6-14 calls drawn whole along the CpGs (firm calls at the law's per-call
        loss at the unit's x, bare at the stray level, loose at 0.6), so many cross into bare or loose units and are left out by design. The
        maintenance error rate within 2 SE of 1; the old per-CpG form (the counter's rate at the firm units over the law's eps) shown beside it.
    (c) with the atlas laboratory's term restored (2026-12-13): the term sits in the exact expectation on held calls, so the reading is not divided
        (hold_vs_law equals hold_vs_law_raw) and a laboratory of term 1 read with T < 1 reads above 1."""
    import pandas as pd, stage_law_constants as LC, stage_law_sphere as LS, stage_law_expect as LE
    rng = np.random.default_rng(seed)
    # ---- (a) the Law Sphere
    N, B = 8000, 50; nU = N // B; cells = ["cell a", "cell b", "cell c"]; sh = {"cell a": 0.6, "cell b": 0.3, "cell c": 0.1}
    Lc = (0.15, 0.35, 0.25); kap = (0.8, 0.7, 0.9); pk = ((0.7, 0.2, 0.1), (0.5, 0.15, 0.35), (0.4, 0.5, 0.1))
    cls = np.zeros((3, N), np.int64); xx = np.zeros((3, N)); lvl = np.zeros((3, N)); per = np.zeros((3, N))
    for j in range(3):
        i = 0
        while i < N:
            k = int(rng.integers(1, 9)); c = int(rng.choice([1, 2, 3], p=pk[j])); x0 = rng.uniform(0.05, 0.5); cls[j, i:i + k] = c; xx[j, i:i + k] = x0; i += k
        eps = np.asarray(LC.EPS_DOMAIN(xx[j], Lc[j]), float); st = np.asarray(LC.STRAY_DOMAIN(xx[j], Lc[j], kap[j]), float); lo = rng.uniform(0.55, 0.85, N)
        lvl[j] = np.where(cls[j] == 1, 1 - eps, np.where(cls[j] == 2, st, lo)); per[j] = np.where(cls[j] == 1, 1 - _q_of_eps(eps), lvl[j])
    cpg = np.arange(1, N + 1); nn = np.full((3, N), 30.0)
    d = _atlas_dir(cells, {"law_level": (cpg, lvl), "cls": (cpg, cls), "m": (cpg, np.round(nn * lvl)), "n": (cpg, nn),
                           "sites": (cpg, np.repeat(np.arange(nU) % 3, B).astype(np.int8))}, {c: {} for c in cells})
    lines = _draw_whole(rng, per, [sh[c] for c in cells], 60000)
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); M = LS.held_molecules(lines)
    with _lab(1.0): X = LS.expect_v3(Cc, umap, sh, r=d, mols=M); rec, Lay = LS.reading_v3(C, X)   # 2026-12-13: T sits in the expectation, so the term-1 laboratory builds it at T = 1
    W = rec["whole"]; ok_a = W.get("hold_vs_law") is not None and abs(W["hold_vs_law"] - 1) <= 2 * W["hold_vs_law_se"]
    pile = LS.pileup_mask(C["calls_a"] + C["calls_b"]); mh = (C["opp"] > 0) & np.isfinite(X["eps"]) & ~pile
    old_a = float((C["err"][mh].sum() / C["opp"][mh].sum()) / ((C["opp"][mh] * X["eps"][mh]).sum() / C["opp"][mh].sum()))
    # ---- (c) the atlas laboratory's term restored: a pure divisor
    Xt = LS.expect_v3(Cc, umap, sh, r=d, mols=M); rec_t, _ = LS.reading_v3(C, Xt); Wt = rec_t["whole"]   # the atlas term restored: in the expectation
    ok_c = abs(Wt["hold_vs_law"] - Wt["hold_vs_law_raw"]) <= 2e-4 and (LC.ATLAS_TERM_LAW == 1.0 or Wt["hold_vs_law"] > W["hold_vs_law"])   # 2026-12-13: T sits in the expectation on held calls (no division); a laboratory of term 1 read with T < 1 reads above 1
    # ---- (b) the control-free reading
    F = (0.08, 0.15, 0.25); U, BU, EDGE, NM, Lsam = 800, 10, 61, 1000, 0.20
    f = np.repeat(F, U); pos = np.tile(np.arange(U), len(F)); n = len(f); inner = (pos >= EDGE) & (pos < U - EDGE)
    firm = inner & (pos % 4 < 2); bare = pos % 4 == 2; loo = pos % 4 == 3
    loose = np.round(f * NM); held = NM - loose; ca = np.full(n, 30.0)
    ma = np.where(firm, 29.0, np.where(bare, 1.0, 15.0)); opp = np.where(firm, 4000.0, 0.0)
    Cb = dict(held=held, unm=np.zeros(n), loose=loose, opp=opp, gopp=np.zeros(n), meth_a=ma, meth_b=ma, calls_a=ca, calls_b=ca, err=np.zeros(n), gerr=np.zeros(n))
    ref = dict(table=pd.DataFrame(dict(unit=np.where(firm)[0])))
    umap_b = np.concatenate([[-1], np.repeat(np.arange(n), BU), [-1]]).astype(np.int64)
    pu = np.where(firm, 1 - _q_of_eps(np.asarray(LC.EPS_DOMAIN(f, Lsam), float)), np.where(bare, np.asarray(LC.STRAY_DOMAIN(f, Lsam, 0.8), float), 0.6))
    lines_b = _draw_whole(rng, np.repeat(pu, BU)[None, :], [1.0], 160000, lmin=6, lmax=14, dot=0.0)
    M_b = LS.held_molecules(lines_b)
    with _lab(1.0): cf = LE.read(Cb, ref, Lsam, mols=M_b, umap=umap_b)
    law = cf.get("law") or {}; ok_b = cf.get("status") == "OK" and abs(cf["A_control_free"] - 1) <= 2 * law["A_law_se"]
    Cu = LS.count_pat_units(lines_b, umap_b); uu = np.asarray(ref["table"]["unit"]); ep = np.asarray(LC.EPS_DOMAIN(f[uu], Lsam), float)
    old_b = float((Cu["err"][uu].sum() / Cu["opp"][uu].sum()) / ((Cu["opp"][uu] * ep).sum() / Cu["opp"][uu].sum()))
    return ok_c, dict(law_sphere=dict(hold_vs_law=W.get("hold_vs_law"), se=W.get("hold_vs_law_se"), losses=W.get("held_losses_counted"), expected=W.get("held_losses_expected"),
                                    molecules=W.get("held_molecules"), old_per_cpg_form=round(old_a, 4), exact_cells=rec.get("exact_cells")),
                    control_free=dict(maintenance=cf.get("A_control_free"), se=law.get("A_law_se"), losses=law.get("A_law_errors"), expected=law.get("A_law_expected_count"),
                                      molecules=law.get("A_law_molecules"), of_qualifying=law.get("molecules_qualifying"), old_per_cpg_form=round(old_b, 4)),
                    atlas_term=dict(hold_vs_law=Wt.get("hold_vs_law"), raw=Wt.get("hold_vs_law_raw"), term=LC.ATLAS_TERM_LAW),
                    checks=dict(a=ok_a, b=ok_b, c=ok_c))


def W_EXACT(seeds=10):
    """F702 exact-expectation check, judged as the agreed seed test: over `seeds` seeds (_W_EXACT_one), the mean whole-sample maintenance error rate
    on the Law Sphere and the mean control-free maintenance error rate each within 2 standard errors of the mean of 1 (k = 2); the old per-CpG
    form's mean on the Law Sphere at least 3 standard errors of the mean above 1 (F702 measured 1.254 on the planted copy); on every seed the
    atlas laboratory's term enters as a pure divisor (leg c)."""
    R = [_W_EXACT_one(seed=s) for s in range(1, seeds + 1)]
    a = np.array([r[1]["law_sphere"]["hold_vs_law"] for r in R]); b = np.array([r[1]["control_free"]["maintenance"] for r in R])
    oa = np.array([r[1]["law_sphere"]["old_per_cpg_form"] for r in R]); ob = np.array([r[1]["control_free"]["old_per_cpg_form"] for r in R])
    sem = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    ok_a = abs(a.mean() - 1) <= 2 * sem(a); ok_b = abs(b.mean() - 1) <= 2 * sem(b); ok_old = oa.mean() >= 1 + 3 * sem(oa); ok_c = all(r[0] for r in R)
    return ok_a and ok_b and ok_old and ok_c, dict(seeds=seeds, law_sphere_mean=round(float(a.mean()), 4), law_sphere_sem=round(sem(a), 4),
        law_sphere_se_per_seed=round(float(np.mean([r[1]["law_sphere"]["se"] for r in R])), 4), law_sphere_old_per_cpg_form_mean=round(float(oa.mean()), 4),
        control_free_mean=round(float(b.mean()), 4), control_free_sem=round(sem(b), 4), control_free_se_per_seed=round(float(np.mean([r[1]["control_free"]["se"] for r in R])), 4),
        control_free_old_per_cpg_form_mean=round(float(ob.mean()), 4), term_pure_divisor_every_seed=ok_c, seed1=R[0][1],
        checks=dict(law_sphere=ok_a, control_free=ok_b, old_form_above=ok_old, term=ok_c))
# ===== END EXACT-EXPECTATION CHECK =====

CHECKS["W_EXACT"] = W_EXACT

# ===== family-decisions wiring (2026-12-10, decisions D2-D20): planted checks in wire_checks_lawref.py and wire_checks_decisions.py =====
from wire_checks_lawref import W_LAWREF
CHECKS["W_LAWREF"] = W_LAWREF
from wire_checks_decisions import W_PLATFORM_METER, W_SET_ASIDE, W_SET_ASIDE_BLACKLIST, W_GOF_COV, W_RETIRED, W_FRAG_PUBLISHED, W_CLOCK_V3, W_LAWREF_MAIN
CHECKS["W_PLATFORM_METER"] = W_PLATFORM_METER
CHECKS["W_SET_ASIDE"] = W_SET_ASIDE
CHECKS["W_SET_ASIDE_BLACKLIST"] = W_SET_ASIDE_BLACKLIST
CHECKS["W_GOF_COV"] = W_GOF_COV
CHECKS["W_RETIRED"] = W_RETIRED
CHECKS["W_FRAG_PUBLISHED"] = W_FRAG_PUBLISHED
CHECKS["W_CLOCK_V3"] = W_CLOCK_V3
CHECKS["W_LAWREF_MAIN"] = W_LAWREF_MAIN
# ===== the 26 owed decisions (2026-12-11): planted checks in wire_checks_owed.py, bars written first (OWED_DECISIONS_BARS_2026-12-11.json) =====
import wire_checks_owed as _WCO
for _k in ("W_OWED_A01", "W_OWED_B26", "W_OWED_C16", "W_OWED_F07", "W_OWED_I02", "W_OWED_K13_O4", "W_OWED_T23", "W_OWED_AT14", "W_OWED_K17", "W_OWED_K17_BUILD", "W_OWED_J01"):
    CHECKS[_k] = _WCO.CHECKS[_k]


def W_PERSON():
    """P7 (2026-12-10): the within-person readings on synthetic persons. Bars written before the run (register ### P7 plan):
    each person: a person offset ~ N(0, PERSON_SHARE W^2) shared by K = 4 cells, each cell its own N(0, (1 - PERSON_SHARE) W^2) and metering
    N(0, se^2) with se = 0.011 (held side, W = SD_PERSON_LN_HELD). 4,000 persons, seed 7.
    (a) false 'departs' calls, cell against own cells, no plant: between 0.02 and 0.08 (nominal two-sided k = 2: 0.0455);
    (b) one cell planted at +2 x its own half-width: called 'departs above' in at least 0.90;
    (c) false 'shared offset' calls, no plant: between 0.02 and 0.08;
    (d) all four cells shifted together by 2 x the shared half-width: called in at least 0.90; and the per-cell 'departs' rate under that shift
        stays within (a)'s bar (a whole-sample shift is not read as one organ);
    (e) the half-width with the 1/6 is narrower than without it."""
    import numpy as np, stage_within_person as WP, stage_law_constants as LC
    rng = np.random.default_rng(7); W = LC.SD_PERSON_LN_HELD; se = 0.011; K = 4; N = 4000; ps = LC.PERSON_SHARE
    def rec(x):
        return dict(status="OK", cells={f"c{j}": dict(held=dict(status="OK", A_cell=float(np.exp(x[j])), A_se=float(se * np.exp(x[j])))) for j in range(K)})
    hw1 = float(LC.WITHIN_PERSON_HALFWIDTH(np.hypot(se, se * np.sqrt(K - 1) / (K - 1)), W, K - 1)); hw0 = float(LC.SHARED_OFFSET_HALFWIDTH(se / np.sqrt(K), W, K))
    fa = fb = fc = fd = fdc = 0
    for _ in range(N):
        x = rng.normal(0, np.sqrt(ps) * W) + rng.normal(0, np.sqrt(1 - ps) * W, K) + rng.normal(0, se, K)
        r = WP.within_sample(rec(x))["held"]; fa += sum(v["state"] != "with the person's own cells" for v in r["cells"].values()) / K
        fc += r["shared_offset"]["state"].startswith("shared offset beyond")
        y = x.copy(); y[0] += 2 * hw1; rb = WP.within_sample(rec(y))["held"]; fb += rb["cells"]["c0"]["state"] == "departs above the person's own cells"
        z = x + 2 * hw0; rd = WP.within_sample(rec(z))["held"]; fd += rd["shared_offset"]["state"].startswith("shared offset beyond")
        fdc += sum(v["state"] != "with the person's own cells" for v in rd["cells"].values()) / K
    a, b, c, d, dc = fa / N, fb / N, fc / N, fd / N, fdc / N
    full = 2 * np.sqrt(se ** 2 + se ** 2 / (K - 1) + W ** 2 * (1 + 1 / (K - 1)))
    ok = (0.02 <= a <= 0.08) and b >= 0.90 and (0.02 <= c <= 0.08) and d >= 0.90 and (0.02 <= dc <= 0.08) and hw1 < full
    return ok, dict(false_cell=round(a, 4), planted_cell_called=round(b, 4), false_shared=round(c, 4), shared_called=round(d, 4), cells_under_shared_shift=round(dc, 4),
                    half_width_cell=round(hw1, 4), half_width_without_sixth=round(float(full), 4), half_width_shared=round(hw0, 4))
CHECKS["W_PERSON"] = W_PERSON



# ===== ARRAY-ATLAS WIRING (2026-12-11): rule K18 (purity), loose and firm domains (AT11), bare runs (AT12), the array address map (R09), the
# Fisher-Rao angle from the expected state on arrays (R10), the law's levels on the array scale (R11/R12, built, not yet a reading).
# Bars written in the results note before the first run. =====
def _manifest_dir(d):
    import pandas as pd
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f == "manifest.csv": continue
            q = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q, d), bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False); return d


def _no_retired(rec):
    """No retired name (IAM-A, Met-A, C-Score) and not the word 'healthy', as whole words (the atlas's own name IAM-Atlas is not IAM-A)."""
    import re
    txt = json.dumps(rec, default=str).lower(); return not re.search(r"\bhealthy\b|\biam-a\b|\bmet-a\b|\bc-score\b", txt)


def W_PURITY():
    """Rule K18 (F663): coefficients from atlas libraries use only libraries at purity >= 0.85 (stage_atlas_layers.purity_rule), applied in the
    noise source and in the law fingerprint's type points (stage_lawprint.type_points). Bars in the results note (a)-(e)."""
    import pandas as pd, stage_atlas_layers as AL, stage_lawprint as LP, stage_iamcell_atlas as V
    T = pd.DataFrame(dict(gsm=["g1", "g2", "g3", "g4", "g5", "g6"], cell=["X"] * 6, purity=[0.95, 0.90, 0.85, 0.849, None, 0.99], use=[1, 1, 1, 1, 1, 0]))
    kept, rec = AL.purity_rule(None, table=T)
    ok_a = list(kept["gsm"]) == ["g1", "g2", "g3"] and rec["libraries_left_out"] == 2 and sorted(x["library"] for x in rec["left_out"]) == ["g4", "g5"]
    kept_b, rec_b = AL.purity_rule(None, table=T.drop(columns=["purity"]))
    ok_b = rec_b["status"] == "NOT_CHECKED" and rec_b["applied"] is False and len(kept_b) == 5
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {"X": {"L": 0.2, "kappa": 0.6}, "Y": {"L": 0.3, "kappa": 0.7}}}, open(f"{d}/tier0/dictionary.json", "w"))
    lib = dict(gsm=["p1", "p2", "p3", "i1", "i2", "i3", "y1", "y2"], cell=["X"] * 6 + ["Y"] * 2, half=["A", "B", None, None, None, None, "A", "B"],
               purity=[0.95, 0.90, 0.86, 0.6, 0.6, 0.6, 0.95, 0.50], use=[1] * 8)
    pd.DataFrame(lib).to_csv(f"{d}/tier0/libraries.csv", index=False)
    pd.DataFrame(dict(gsm=lib["gsm"], cell=lib["cell"], A_control_free=[0.98, 1.00, 1.02, 0.3, 0.3, 0.3, 1.0, 1.0], lnD=[4.0] * 8, lnD_counting_se=[0.01] * 8,
                      L=[0.2] * 6 + [0.3] * 2, kappa=[0.6] * 6 + [0.7] * 2)).to_csv(f"{d}/tier0/lawprint_libraries.csv", index=False)
    _manifest_dir(d); V._sha_ok.clear()
    tp = LP.type_points(r=d); px = tp["types"]["X"]; pr = tp["source"]["purity_rule"]
    ok_c = abs(px["A"] - 1.0) < 1e-12 and px["libraries"] == 3 and pr["libraries_left_out"] == 4 and sum(1 for x in pr["left_out"] if x["cell"] == "X") == 3
    ns = AL.noise_source(d); ok_d = ns["cells"]["X"] == "own donor halves" and ns["cells"]["Y"].startswith("borrowed") and ns["purity_rule"]["applied"] is True
    n = 13000; d2, P = _WAL_atlas(n); o = AL.read(_WAL_sample(n, P, 1), r=d2, shares={"X": 0.05, "Y": 0.01}, block=50, n_units=100)
    pe = o.get("purity_rule") or {}; ok_e = pe.get("status") == "OK" and pe.get("applied") is True and pe.get("libraries_left_out") == 0
    info = dict(a_kept=list(kept["gsm"]), a_left_out=[x["library"] for x in rec["left_out"]], b_status=rec_b["status"], c_type_point_A=px["A"], c_libraries=px["libraries"],
                c_left_out=pr["libraries_left_out"], d_noise=ns["cells"], e_read=dict(status=pe.get("status"), applied=pe.get("applied"), left_out=pe.get("libraries_left_out")))
    return ok_a and ok_b and ok_c and ok_d and ok_e, info


def _known_exact(mols, member, q_true, q_law, shares):
    """The known answer of an exact-form reading (W6's rule, molecule by molecule): over the qualifying molecules lying wholly on CpG numbers
    where member is True, sum E_true / sum E_law, each the counter's expected isolated losses (stage_law_sphere.expect_molecules) with the
    planted per-call losses q_true (cells x CpG numbers) and the law's q_law; the expected observed count over the expected law count."""
    import stage_law_sphere as LS
    Ln = np.asarray(mols["length"], np.int64); P = np.asarray(mols["pos"], np.int64); mol = np.repeat(np.arange(len(Ln)), Ln)
    whole = (np.bincount(mol, ~member[P], len(Ln)) == 0) & (Ln > 0); sel = np.nonzero(whole)[0]
    if not len(sel): return np.nan
    st = np.cumsum(Ln) - Ln; ci = np.repeat(st[sel], Ln[sel]) + (np.arange(int(Ln[sel].sum())) - np.repeat(np.cumsum(Ln[sel]) - Ln[sel], Ln[sel]))
    w = np.asarray(mols["w"], float)[sel]
    Et = LS.expect_molecules(Ln[sel], q_true[:, P[ci]].T, shares, step=1); El = LS.expect_molecules(Ln[sel], q_law[:, P[ci]].T, shares, step=1)
    ok = np.isfinite(Et) & np.isfinite(El); return float((w[ok] * Et[ok]).sum() / (w[ok] * El[ok]).sum())


def _WDOM_atlas():
    """The synthetic atlas of W_DOMAINS (layout in the results note of the second array-atlas patch): chr1, 31,200 CpGs at 100 bp; cells X
    (L 0.2, kappa 0.6) and Y (L 0.3, kappa 0.7) each with its OWN loose blocks; planted bare runs; all-bare CpGs (pairs between held CpGs)."""
    import pandas as pd, stage_law_constants as LC
    n = 31200; cpg = np.arange(1, n + 1); x = np.vstack([np.full(n, 0.15), np.full(n, 0.12)])
    for a, b in ((3000, 6000), (9000, 12000), (14000, 14500), (17000, 20000)): x[0, a:b] = 0.60
    for a, b in ((6000, 12000), (20000, 24000), (1500, 2000)): x[1, a:b] = 0.70
    cls = np.ones((2, n), np.int8)
    for s0, m in ((1000, 3), (1100, 5), (1200, 8)): cls[:, s0:s0 + m] = 2
    cls[:, 1300:1303] = 2; cls[:, 1303] = 0; cls[:, 1304:1307] = 2           # 3 + unclassed + 3: one run of 6 bare CpGs
    cls[:, 1400:1404] = 2; cls[:, 1405:1409] = 2                             # 4 + held + 4: two runs
    cls[:, 1500:1502] = 2                                                     # 2: not a run
    cls[0, 1600:1605] = 2                                                     # bare in X only: not bare in every present cell
    for r_ in range(200): a = 26000 + 8 * r_; cls[:, a:a + 5] = 2              # 200 runs of 5 bare CpGs between 3 held CpGs
    ab = np.array([i for i in range(27600, n) if (i - 27600) % 3 != 2]); cls[:, ab] = 2   # all-bare pairs between held CpGs: never a run
    Ls, ks = (0.2, 0.3), (0.6, 0.7)
    lv = np.vstack([np.where(cls[j] == 2, LC.STRAY_DOMAIN(x[j], Ls[j], ks[j]), 1 - LC.EPS_DOMAIN(x[j], Ls[j])) for j in range(2)])
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0")
    json.dump({"cells": {"X": {"L": 0.2, "kappa": 0.6}, "Y": {"L": 0.3, "kappa": 0.7}}, "mask_bits": {"1": "chrX"}}, open(f"{d}/tier0/dictionary.json", "w"))
    np.savez_compressed(f"{d}/tier0/percell_ref_v3.npz", allheld=np.arange(1, 11, dtype=np.int64), allbare=(ab + 1).astype(np.int64))
    for name, arr in (("x250", (x * 250.0).astype(np.float32)), ("cls", cls), ("law_level", lv.astype(np.float32))):
        os.makedirs(f"{d}/tier1/{name}"); pd.DataFrame(dict(cpg=cpg, pos=cpg * 100, X=arr[0], Y=arr[1])).to_parquet(f"{d}/tier1/{name}/{name}_chr1.parquet")
    _manifest_dir(d)
    return d, dict(n=n, x=x, Ls=Ls, ks=ks, cls=cls, lv=lv, allbare=np.isin(np.arange(n), ab))


def _WDOM_draw(P, seed, n_mol, loose_factor=1.0, bare_factor=1.0, c_f=0.01, w=(0.6, 0.4)):
    """Molecules drawn WHOLE (_draw_whole) from X or Y by share, every call at its cell's level: held 1 - q, q = EPS_DOMAIN(x_c, L_c)
    (solved here by bisection, _q_of_eps), with loose_factor x the held error at X's own loose-domain CpGs for X's molecules; bare
    STRAY_DOMAIN(x_c, L_c, kappa_c), times bare_factor at the bare-run CpGs only (the all-bare CpGs stay at the law's level), plus conversion
    false marks c_f on the unmarked calls. Returns (lines, q_true, q_law) with
    q (2 x (n + 2)) per-call losses by CpG number for the known answers."""
    import stage_law_constants as LC
    n = P["n"]; eps = np.vstack([np.asarray(LC.EPS_DOMAIN(P["x"][j], P["Ls"][j]), float) for j in range(2)])
    planted = eps.copy(); planted[0] = np.where(P["x"][0] > LC.L_STAR, loose_factor * eps[0], eps[0])
    q_law, q_true = _q_of_eps(eps), _q_of_eps(planted)
    bare = P["cls"] == 2; s = np.vstack([np.asarray(LC.STRAY_DOMAIN(P["x"][j], P["Ls"][j], P["ks"][j]), float) for j in range(2)])
    s = np.where(bare & ~P["allbare"][None, :], bare_factor * s, s)   # the stray level raised at the bare runs only; the meter's all-bare CpGs stay at the law's
    level = np.where(bare, s + c_f * (1 - s), 1 - q_true * (1 - c_f))   # non-conversion acts on every unmarked call: a lost mark at a held CpG reads as held with probability c_f (the chain removes it by 1/(1 - c) when c is measured)
    lines = _draw_whole(np.random.default_rng(seed), level, list(w), n_mol, dot=0.0)
    pad = lambda q: np.hstack([np.full((2, 1), np.nan), q, np.full((2, 1), np.nan)])
    return lines, pad(np.where(bare, 1 - level, q_true)), pad(np.where(bare, 1 - level, q_law))


_WDOM_CONV = 0.01   # 2026-12-25: the planted conversion false marks c_f = 0.01, given as the measured non-conversion rate the chain removes since 2026-12-12 (stage_percell_law.meter_conversion; nothing removed without it)
def W_DOMAINS(seeds=30, n_mol=100000, seed0=1):   # 30 seeds: on 10 the neighbour's carried reading sat 2.5 SE high and on two fresh sets of 10 it sat low (pooled on its known answer)
    """Loose and firm domains of EACH present cell on its own layout (A5), read on the counter's exact expectation (A4), and bare runs with the
    islands meter's excess removed (A8): stage_atlas_layers.domains_and_runs. Bars (a)-(g) in the second results note."""
    import stage_atlas_layers as AL, stage_law_sphere as LS, stage_law_constants as LC
    d, P = _WDOM_atlas(); sh = {"X": 0.6, "Y": 0.4}; ww = np.array([0.6, 0.4]); n = P["n"]
    sets = {}
    for j, c in enumerate(("X", "Y")):
        for kind in ("loose", "firm"):
            flag = P["x"][j] > LC.L_STAR if kind == "loose" else P["x"][j] < LC.L_STAR
            mem = np.zeros(n, bool)
            for a, b in AL._stretches(flag, np.arange(1, n + 1) * 100, AL.DOMAIN_MIN_BP): mem[a:b + 1] = True
            sets[(c, kind)] = np.r_[False, mem & (P["cls"][j] == 1), False]
    R1 = {k: [] for k in sets}; R15 = {k: [] for k in sets}; K15 = {k: [] for k in sets}; ex1 = []; ex15 = []; B1, B2, B1raw = [], [], []
    with _lab(1.0):
        for s in range(seed0, seed0 + seeds):
            for factor, R in ((1.0, R1), (1.5, R15)):
                lines, qt, ql = _WDOM_draw(P, 1000 * s + int(10 * factor), n_mol, loose_factor=factor)
                mols = LS.held_molecules(lines); C = LS.count_pat_cpg(lines, n)
                dm, rn = AL.domains_and_runs(C, d, shares=sh, mols=mols, conv=_WDOM_CONV)
                for (c, kind) in sets:
                    rec = dm["cells"][c][kind]; R[(c, kind)].append(rec["reading"]); (ex1 if factor == 1.0 else ex15).append(((c, kind), rec.get("exceedance")))
                    if factor == 1.5: K15[(c, kind)].append(_known_exact(mols, sets[(c, kind)], qt, ql, ww))
                if factor == 1.0: B1.append(rn["reading"]); B1raw.append(rn["stray_rate"] / rn["law_stray_rate"]); dm1, rn1 = dm, rn
            lines, _, _ = _WDOM_draw(P, 7000 + s, n_mol, bare_factor=2.0); _, rn2 = AL.domains_and_runs(LS.count_pat_cpg(lines, n), d, shares=sh, mols=LS.held_molecules(lines), conv=_WDOM_CONV)   # (e'): planting corrected to the bar as written, new seeds
            B2.append(rn2["reading"])
        dm_none, _ = AL.domains_and_runs(LS.count_pat_cpg(lines, n), d, shares=sh, mols=None, conv=_WDOM_CONV)
    sem = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))); near = lambda v, t: abs(np.mean(v) - t) <= 2 * sem(v)
    import stage_known_limits as KL
    nearL = lambda v, t: abs(np.mean(v) - t) <= KL.LIMITS["DOMAIN_READING_REL"] * abs(t) + 2 * sem(v)   # the stated known limit (Handbook row AT11)
    cnt = {(c, k): (dm1["cells"][c][k]["domains"], dm1["cells"][c][k]["cpgs_in_domains"]) for (c, k) in sets}
    ok_a = cnt == {("X", "loose"): (3, 9000), ("X", "firm"): (5, 21700), ("Y", "loose"): (2, 10000), ("Y", "firm"): (4, 20700)}
    ok_b = all(nearL(R1[k], 1.0) for k in sets) and not any(e for _, e in ex1)
    ok_c = all(nearL(R15[k], float(np.mean(K15[k]))) for k in sets) and all(e is not None and e.startswith("above") for k, e in ex15 if k == ("X", "loose"))
    ok_d = (rn1["runs"], rn1["cpgs"]) == (206, 1030)
    ok_e = near(B1, 1.0) and near(B2, 2.0 - 0.01) and np.mean(B1raw) > 1 + 2 * sem(B1)
    ok_f = _no_retired(dm1) and _no_retired(rn1)
    ok_g = all(dm_none["cells"][c][k]["status"] == "NOT_RUN" for (c, k) in sets)
    r4 = lambda v: (round(float(np.mean(v)), 4), round(sem(v), 4))
    info = dict(domains={f"{c} {k}": v for (c, k), v in cnt.items()}, at_law={f"{c} {k}": r4(v) for (c, k), v in R1.items()},
                planted_15={f"{c} {k}": dict(read=r4(R15[(c, k)]), known=round(float(np.mean(K15[(c, k)])), 4)) for (c, k) in sets},
                exceedances_at_law=sum(1 for _, e in ex1 if e), X_loose_above_at_15=f"{sum(1 for k, e in ex15 if k == ('X', 'loose') and e and e.startswith('above'))}/{seeds}",
                runs=(rn1["runs"], rn1["cpgs"]), bare_at_law=r4(B1), bare_without_meter=r4(B1raw), bare_2x=r4(B2), meter=rn1["meter"].get("meter"),
                no_molecules=dm_none["cells"]["X"]["loose"].get("status"), no_retired_word=ok_f)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g, info


def _WAG_sites(n, seed, wlo, whi):
    rng = np.random.default_rng(seed); e = rng.uniform(0.15, 0.85, n); w = rng.uniform(wlo, whi, n); rank = rng.permutation(n)
    return rng, e, w, rank


def W_ARRAY_GLOBE(n=20000, copies=40, planted_copies=20, nside=16):
    """The array address map (R09) with ONE Benjamini-Hochberg family over both directions (A1, second array-atlas patch), on NEW seeds;
    stage_array_law.globe_core. Bars (a)-(h) in the second results note, written before this run."""
    import stage_array_law as AW, stage_where as LW
    from scipy.stats import norm
    rng, e, w, rank = _WAG_sites(n, 141, 0.01, 0.03); site_of_rank = np.argsort(rank); held = e > 0.5; nb = n // AW.BLOCK
    b0 = e + w * rng.standard_normal(n); g0 = AW.globe_core(b0, e, w, rank, n, nside=nside, stats=True, seed=15)
    z0, _ = AW.oriented_z(b0, e, w); m, v = float(z0.mean()), float(z0.var(ddof=1))
    ok_a = abs(m) <= 2 * np.sqrt(v / n) and abs(v - 1) <= 2 * np.sqrt(2 / (n - 1))
    rc = np.random.default_rng(142); any_call = [AW.globe_core(e + w * rc.standard_normal(n), e, w, rank, n, nside=nside, stats=False)["blocks_changed"] > 0 for _ in range(copies)]
    fa = float(np.mean(any_call)); ok_b = fa <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / copies)
    rp = np.random.default_rng(143); fshare, own, opposite, first = [], 0, 0, None
    for cpy in range(planted_copies):
        pick = rp.choice(nb, 30, replace=False); right, left = pick[:15], pick[15:]; b1 = e + w * rp.standard_normal(n)
        for blocks, sgn in ((right, 1.0), (left, -1.0)):
            for j in blocks:
                s = site_of_rank[j * AW.BLOCK:(j + 1) * AW.BLOCK]; b1[s] = np.where(held[s], e[s] - sgn * 3 * w[s], e[s] + sgn * 3 * w[s])
        g1 = AW.globe_core(b1, e, w, rank, n, nside=nside, stats=(cpy == 0), seed=15)
        br = rank[g1["_block_sites"][:, 0]] // AW.BLOCK; cr, cl = g1["_call_right"], g1["_call_left"]; called = int(cr.sum() + cl.sum())
        false = int((cr & ~np.isin(br, right)).sum() + (cl & ~np.isin(br, left)).sum()); fshare.append(false / called if called else 0.0)
        own += int(np.isin(right, br[cr]).sum() + np.isin(left, br[cl]).sum()); opposite += int(np.isin(right, br[cl]).sum() + np.isin(left, br[cr]).sum())
        if cpy == 0: first = (g1, b1)
    fs = np.array(fshare); sem_f = float(fs.std(ddof=1) / np.sqrt(len(fs))); own_share = own / (30 * planted_copies)
    ok_c = fs.mean() <= 0.05 + 2 * sem_f and own_share >= 0.8 - 2 * np.sqrt(0.8 * 0.2 / (30 * planted_copies)) and opposite == 0
    g1, b1 = first; zb = AW.oriented_z(b1, e, w)[0][g1["_block_sites"]].sum(1) / np.sqrt(AW.BLOCK)
    keep, _, cut = LW.bh(np.r_[norm.sf(zb), norm.cdf(zb)], AW.FDR)
    ok_d = bool(np.array_equal(keep[:len(zb)], g1["_call_right"]) and np.array_equal(keep[len(zb):], g1["_call_left"])) and abs(g1["p_cut"] - cut) < 1e-15 and "one family" in g1["rule"]
    one = np.full(n, np.nan); k0 = 4321; s0 = int(site_of_rank[k0]); one[s0] = e[s0] - 2 * w[s0] if held[s0] else e[s0] + 2 * w[s0]
    sky, cnt = AW._paint(AW.oriented_z(one, e, w)[0], rank, np.isfinite(one), n, nside); npix = 12 * nside * nside
    ok_e = np.isfinite(sky).sum() == 1 and abs(sky[k0 * npix // n] - 2.0) < 1e-12 and int(g0["_counts"].sum()) == g0["sites_placed"]
    zz, _ = AW.oriented_z([0.80, 0.20], [0.90, 0.10], [0.05, 0.05]); ok_f = bool(zz[0] > 0 and zz[1] > 0)
    c0, c1 = g0["clustering"], g1["clustering"]
    ok_g = c1.get("C", 0) > c1.get("limit", np.inf) and c0.get("C", np.inf) <= c0.get("limit", -np.inf) and all((g1.get(k) or {}).get("status") == "OK" for k in ("spectrum", "tilt", "morphology"))
    ok_h = _no_retired({k: v for k, v in g1.items() if not k.startswith("_")})
    info = dict(unplanted_z_mean=round(m, 5), unplanted_z_var=round(v, 5), copies_with_any_call=f"{sum(any_call)}/{copies}", planted_copies=planted_copies,
                false_share_mean=round(float(fs.mean()), 4), false_share_sem=round(sem_f, 4), own_direction_called=round(own_share, 4), opposite_direction_called=opposite,
                one_family=ok_d, single_site_pixel=ok_e, orientation=ok_f, clustering_unplanted=(c0.get("C"), c0.get("limit")), clustering_planted=(c1.get("C"), c1.get("limit")),
                spectrum_tilt_morphology=[(g1.get(k) or {}).get("status") for k in ("spectrum", "tilt", "morphology")], no_retired_word=ok_h)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g and ok_h, info


def W_ARRAY_DISTANCE(n=20000, copies=20):
    """The Fisher-Rao angle from the expected state on arrays (R10), stage_array_law.distance_core. Bars (a)-(d) in the results note."""
    import stage_array_law as AW, stage_law_sphere as LS
    rng, e, w, rank = _WAG_sites(n, 43, 0.005, 0.02)
    b0 = np.clip(e + w * rng.standard_normal(n), 0, 1); r0 = AW.distance_core(b0, e, w, rank)
    near = lambda s: abs(s["ratio"] - 1) <= 2 * s["ratio_se"]
    ok_a = near(r0["whole"]) and near(r0["held_side"]) and near(r0["unmethylated_side"])
    anyc = []
    for c in range(copies):
        bc = np.clip(e + w * rng.standard_normal(n), 0, 1); anyc.append(AW.distance_core(bc, e, w, rank)["site_groups"]["called"] > 0)
    ok_b = float(np.mean(anyc)) <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / copies)
    nb = n // AW.BLOCK; pick = rng.choice(nb, 30, replace=False); site_of_rank = np.argsort(rank); b1 = np.clip(e + w * rng.standard_normal(n), 0, 1)
    for j in pick:
        s = site_of_rank[j * AW.BLOCK:(j + 1) * AW.BLOCK]; b1[s] = np.clip(e[s] + rng.choice((-1.0, 1.0)) * 4 * w[s], 0, 1)
    r1 = AW.distance_core(b1, e, w, rank); br = rank[r1["_block_sites"][:, 0]] // AW.BLOCK; cc = r1["_call"]
    f = float(np.isin(pick, br[cc]).mean()); called = int(cc.sum()); false = int((cc & ~np.isin(br, pick)).sum())
    ok_c = f >= 0.8 - 2 * np.sqrt(0.8 * 0.2 / 30) and called > 0 and false / called <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / called) \
        and r1["whole"]["ratio"] > r0["whole"]["ratio"] + 2 * r1["whole"]["ratio_se"]
    th = np.arccos(np.clip(np.sqrt(b1 * e) + np.sqrt((1 - b1) * (1 - e)), -1, 1)); ok_d = float(np.max(np.abs(np.asarray(LS._theta(b1, e)) - th))) <= 1e-15
    info = dict(unplanted=dict(whole=(r0["whole"]["ratio"], r0["whole"]["ratio_se"]), held=(r0["held_side"]["ratio"], r0["held_side"]["ratio_se"]),
                               unmethylated=(r0["unmethylated_side"]["ratio"], r0["unmethylated_side"]["ratio_se"])),
                copies_with_any_call=f"{sum(anyc)}/{copies}", planted_called=f, called=called, false_called=false,
                planted_whole=(r1["whole"]["ratio"], r1["whole"]["ratio_se"]), one_angle=ok_d, no_retired_word=_no_retired({k: v for k, v in r1.items() if not k.startswith("_")}))
    return ok_a and ok_b and ok_c and ok_d and info["no_retired_word"], info


def W_ARRAY_TRANSFER():
    """The law's levels on the array scale (R11/R12; built, not yet a reading), stage_array_law.law_to_array / law_levels_on_array. Bars (a)-(e)
    in the results note."""
    import stage_array_law as AW, stage_law_constants as LC, stage_law_sphere as LS
    a, b, _ = AW.transfer_term(); xg = np.linspace(0.01, 0.99, 99)
    pa = AW.law_to_array(a + b * xg); ok_a = float(np.max(np.abs(pa["linear"] - xg))) <= 1e-12
    kx, ky, _ = AW.transfer_curve(); rng = np.random.default_rng(3); seg = np.flatnonzero(np.diff(ky) > 0)
    j = rng.choice(seg, 200); t = rng.uniform(0.01, 0.99, 200); xs = kx[j] + t * (kx[j + 1] - kx[j]); ys = np.interp(xs, kx, ky)
    pb = AW.law_to_array(ys); ok_b1 = float(np.max(np.abs(pb["curve"] - xs))) <= 1e-9 and not any(pb["flags"])
    flat = [ky[i] for i in np.flatnonzero(np.diff(ky) <= 0)]; probe = np.array([ky.max() + 0.01, max(ky.min() - 0.005, 0.0)] + flat)
    pf = AW.law_to_array(probe); ok_b2 = all(bool(f) for f in pf["flags"]) if ky.min() > 0 else all(bool(f) for f in pf["flags"][[0] + list(range(2, len(probe)))])
    pc = AW.law_to_array(np.array([0.35, 0.95, 0.05, 0.9]), curve=(np.array([0, 0.5, 0.9, 1.0]), np.array([0.1, 0.6, 0.9, 0.9])))
    ok_c = abs(pc["curve"][0] - 0.25) <= 1e-12 and pc["flags"][0] == "" and "above" in pc["flags"][1] and "below" in pc["flags"][2] and "flat" in pc["flags"][3]
    x = np.logspace(-2, 0, 60); L = 0.2
    H = AW.law_levels_on_array(x, L, LC.KAPPA_POOLED, np.ones(60, bool)); U = AW.law_levels_on_array(x, L, LC.KAPPA_POOLED, np.zeros(60, bool))
    mono = lambda v, s: bool(np.all(s * np.diff(np.asarray(v, float)) >= -1e-15))
    ok_d = mono(H["sequencing"], -1) and mono(H["linear"], -1) and mono(H["curve"], -1) and mono(U["sequencing"], 1) and mono(U["linear"], 1) and mono(U["curve"], 1)
    h1 = AW.law_levels_on_array(np.array([LC.L_STAR]), L, LC.KAPPA_POOLED, np.array([True]))
    ok_d = ok_d and abs(h1["sequencing"][0] - (1 - LS.loss_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(LC.L_STAR, L))))) <= 1e-15
    ok_e = all("NOT YET A READING" in r["status"] for r in (pa, pb, pc, H, U, h1))
    info = dict(linear_max_err=float(np.max(np.abs(pa["linear"] - xg))), curve_max_err=float(np.max(np.abs(pb["curve"] - xs))), curve_range=pb["curve_range"],
                flat_stretch=pb["flat_stretch"], planted_curve=dict(level_035=float(pc["curve"][0]), flags=list(pc["flags"])), monotone=ok_d,
                held_at_lstar=dict(sequencing=float(h1["sequencing"][0]), array_linear=float(h1["linear"][0]), array_curve=float(h1["curve"][0]), flag=str(h1["flags"][0])),
                stray_at_lstar=dict(sequencing=float(AW.law_levels_on_array(np.array([LC.L_STAR]), L, LC.KAPPA_POOLED, np.array([False]))["sequencing"][0])),
                status=h1["status"])
    return ok_a and ok_b1 and ok_b2 and ok_c and ok_d and ok_e, info


CHECKS["W_PURITY"] = W_PURITY
CHECKS["W_DOMAINS"] = W_DOMAINS
CHECKS["W_ARRAY_GLOBE"] = W_ARRAY_GLOBE
CHECKS["W_ARRAY_DISTANCE"] = W_ARRAY_DISTANCE
CHECKS["W_ARRAY_TRANSFER"] = W_ARRAY_TRANSFER
def W_PUBLISHED():
    """A6: the atlas v3's published tier0 tables (loose_domains, runs, dict_runs) reported by columns through the manifest
    (stage_atlas_layers.published_tables). Bars (a)-(f) in the second results note."""
    import pandas as pd, stage_atlas_layers as AL, stage_iamcell_atlas as V
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": {"X": {}}}, open(f"{d}/tier0/dictionary.json", "w"))
    T = {"loose_domains.parquet": pd.DataFrame(dict(cell=["X"] * 5, chrom=["chr1"] * 5, start=np.arange(5, dtype=np.int64) * 1000, end=np.arange(1, 6, dtype=np.int64) * 1000, x_mean=np.linspace(0.4, 0.8, 5).astype(np.float32))),
         "runs.parquet": pd.DataFrame(dict(cell=["X"] * 7, kind=np.array([1, 2] * 3 + [1], np.int8), cpg_first=np.arange(7, dtype=np.int64), cpg_last=np.arange(7, dtype=np.int64) + 3)),
         "dict_runs.parquet": pd.DataFrame(dict(cell=["X"] * 3, kind=np.array([1, 2, 2], np.int8), context=["a", "b", "c"]))}
    import pyarrow as pa, pyarrow.parquet as pq
    TY = {"loose_domains.parquet": (pa.string(), pa.string(), pa.int64(), pa.int64(), pa.float32()), "runs.parquet": (pa.string(), pa.int8(), pa.int64(), pa.int64()),
          "dict_runs.parquet": (pa.string(), pa.int8(), pa.string())}
    for k, v in T.items(): pq.write_table(pa.table({c: pa.array(v[c].tolist(), type=t) for c, t in zip(v.columns, TY[k])}), f"{d}/tier0/{k}")
    _manifest_dir(d); V._sha_ok.clear()
    rec, fr = AL.published_tables(d, rows=True)
    want = {k: [dict(name=c, type=str(t)) for c, t in zip(v.columns, TY[k])] for k, v in T.items()}
    ok_a = rec["status"] == "OK" and all(rec["tables"][k]["status"] == "OK" and rec["tables"][k]["columns"] == want[k] and rec["tables"][k]["rows"] == len(T[k]) for k in T)
    ok_b = all(fr[k].reset_index(drop=True).equals(T[k]) for k in T)
    M = pd.read_csv(f"{d}/manifest.csv"); M[M["file"] != "tier0/dict_runs.parquet"].to_csv(f"{d}/manifest.csv", index=False); V._sha_ok.clear()
    r2 = AL.published_tables(d); ok_c = r2["tables"]["dict_runs.parquet"]["status"] == "NOT_READ" and r2["tables"]["runs.parquet"]["status"] == "OK"
    p = f"{d}/tier0/runs.parquet"; b = bytearray(open(p, "rb").read()); b[200] ^= 1; open(p, "wb").write(bytes(b)); V._sha_ok.clear()
    r3 = AL.published_tables(d); ok_d = r3["tables"]["runs.parquet"]["status"] == "NOT_READ" and "sha256" in r3["tables"]["runs.parquet"]["reason"]
    old = os.environ.pop("IAMCELL_ATLAS", None)
    try: ok_e = AL.published_tables(None)["status"] == "NOT_AVAILABLE"
    finally:
        if old is not None: os.environ["IAMCELL_ATLAS"] = old
    nW = 13000; dW, PW = _WAL_atlas(nW); o = AL.read(_WAL_sample(nW, PW, 1), r=dW, shares={"X": 0.05, "Y": 0.01}, block=50, n_units=100)
    pt = o.get("published_tables") or {}; ok_f = pt.get("status") == "OK" and all(v.get("status") == "NOT_READ" for v in (pt.get("tables") or {}).values()) and len(pt.get("tables") or {}) == 3
    info = dict(columns={k: [c["name"] + ":" + c["type"] for c in rec["tables"][k]["columns"]] for k in T}, rows={k: rec["tables"][k]["rows"] for k in T},
                frames_equal=ok_b, not_in_manifest=r2["tables"]["dict_runs.parquet"].get("reason"), changed_byte=r3["tables"]["runs.parquet"].get("reason"), no_atlas=ok_e, in_read=ok_f)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f, info


def W_PERCELL_NO_L(seed=7):
    """A9: stage_percell_law with a cell the atlas dictionary gives no loose share L: no typed L; that cell NOT_ASSESSABLE with the reason; the
    other cells still scored; the meter uses only cells with L. Bars (a)-(e) in the second results note."""
    import inspect, stage_percell_law as S, stage_law_constants as LC
    rng = np.random.default_rng(seed); R, K, G, NB = 150, 5, 3, 3000
    per = 2 * (K + G); n = R * per; N = n + NB; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.full((2, n), 3, np.int8); lvl = np.full((2, n), 65535, np.uint16); x = np.full((2, N), 0.30); x[:, n:] = 0.20; lo, hi, rc, rk = [], [], [], []
    for r_ in range(R):
        a = r_ * per; cls[0, a:a + K] = 1; cls[1, a:a + K] = 2; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(1)
        b = a + K + G; cls[0, b:b + K] = 2; cls[1, b:b + K] = 1; lo.append(cpg[b]); hi.append(cpg[b + K - 1]); rc.append(0); rk.append(2)
    lvl[cls == 3] = 32767; lvl[1, cls[1] == 1] = 64000; lvl[1, cls[1] == 2] = round(0.02 * 65534)   # 2026-12-25: Y's measured bare level, the level its molecules are drawn at (missing, it read 0.5 and Y's coin-flip component took X's lossy molecules, so X's held fit sat at 0)
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x[:, :n] * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.arange(n + 1, N + 1, dtype=np.int64))
    par = {"X": dict(L=0.20, kappa=0.70), "Y": dict(kappa=0.90)}
    d = _atlas_dir(["X", "Y"], {"x250": (np.arange(1, N + 1), (x * 250).astype(np.uint16))}, par)
    P = S.cell_params(["X", "Y"], r=d)
    ok_a = P["Y"]["L"] is None and P["Y"]["assessable"] is False and "no loose share L" in P["Y"]["source"] and P["X"]["L"] == 0.2 and P["X"]["assessable"] is True
    ok_b = "0.16" not in inspect.getsource(S.cell_params)
    Pl, EPS, STR = S.law_levels(ref, P); meas = np.where(lvl[1] == 65535, np.nan, lvl[1] / 65534.0)
    ok_c = bool(np.allclose(Pl[1], np.clip(np.where(np.isfinite(meas), meas, 0.5), 1e-6, 1 - 1e-6))) and bool(np.isnan(EPS[1]).all() and np.isnan(STR[1]).all())
    cfull = np.concatenate([cls, np.full((2, NB), 2, np.int8)], 1); level = np.empty((2, N))
    eps = np.asarray(LC.EPS_DOMAIN(x[0], 0.2), float); stray = np.asarray(LC.STRAY_DOMAIN(x[0], 0.2, 0.7), float)
    level[0] = np.where(cfull[0] == 1, 1 - _q_of_eps(eps), np.where(cfull[0] == 2, stray, 0.5)); level[1] = np.where(cfull[1] == 1, 64000 / 65534.0, np.where(cfull[1] == 2, 0.02, 0.5))
    lines = _draw_whole(rng, level, [0.5, 0.5], int(1.0 * N))
    with _lab(1.0): out = S.read(lines, {"X": 0.5, "Y": 0.5}, ref=ref, r=d)
    y = out["cells"]["Y"]; xx = out["cells"]["X"]
    ok_d = y.get("status") == "NOT_ASSESSABLE" and "no loose share L" in y.get("reason", "") and xx["held"].get("status") == "OK" and xx["bare"].get("status") == "OK" \
        and abs(xx["held"]["A_cell"] - 1) <= 2 * xx["held"]["A_se"]   # 2026-12-25: X's held reading on its known answer, 1 within 2 SE (a status alone passed a fit stuck at 0)
    ok_e = out["island_excess"].get("cells") == ["X"] and out["island_excess"].get("cells_without_L") == ["Y"] and out["meter"].get("meter") == 0.0   # 2026-12-12: island excess read, never subtracted
    info = dict(Y_params=P["Y"], X_params=P["X"], no_typed_L=ok_b, measured_levels_for_Y=ok_c, Y_row=y, X_held=xx["held"].get("A_cell"), X_bare=xx["bare"].get("B_cell"),
                meter_cells=out["island_excess"].get("cells"), meter_without_L=out["island_excess"].get("cells_without_L"))
    return ok_a and ok_b and ok_c and ok_d and ok_e, info


CHECKS["W_PUBLISHED"] = W_PUBLISHED
CHECKS["W_PERCELL_NO_L"] = W_PERCELL_NO_L
# ===== end ARRAY-ATLAS WIRING checks =====

# ===== chain-defect patch 2026-12-11 (wire_checks_defects.py; bars in its results note, written before the first run) =====
from wire_checks_defects import CHECKS as _DEFECT_CHECKS
CHECKS.update(_DEFECT_CHECKS)


# ===== ARRAY-LAW round 3 (2026-12-11): the ARRAY-LAW test's machinery, its switch, the law route of the array readings, R06 and R07 on
# arrays. Bars (a)-(g) per check in ARRAY_LAW_BARS_2026-12-11.md, written before the first run; judged by the agreed seed test.
def _seed_ok(vals, target):
    """The agreed seed test: the mean over seeds within 2 standard errors of the mean of the planted value."""
    v = np.asarray(vals, float); sem = float(v.std(ddof=1) / np.sqrt(len(v))); return bool(abs(v.mean() - target) <= 2 * sem), round(float(v.mean()), 6), round(sem, 6)


def _WLT_synth(seed, form="line", route="built", held_shift=0.0, n_cells=8, n_chrom=3000):
    """Synthetic ARRAY-LAW data: 8 cells on chr1-chr4 (even chr2, chr4 fit the transfer; odd chr1, chr3 are compared). Each cell: L, kappa,
    per site x and class (0 unclassed, 1 held, 2 unmethylated); the law's sequencing level at classed sites (route), a uniform level at
    unclassed sites; arrays drawn through a planted transfer (the stored line, or the stored bounded curve) with posterior sd 0.01, and
    sequencing pairs with the same error. held_shift is added to the array level at odd-chromosome held sites."""
    import pandas as pd, stage_array_law as AW
    rng = np.random.default_rng(seed); a0, b0, _ = AW.transfer_term(); kx, ky, _ = AW.transfer_curve(); T0 = dict(a=a0, b=b0, kx=kx, ky=ky)
    chrom = np.repeat(["chr1", "chr2", "chr3", "chr4"], n_chrom); pos = np.concatenate([np.sort(rng.integers(0, 50_000_000, n_chrom)) for _ in range(4)])
    even = np.isin(chrom, ["chr2", "chr4"]); cells = {}
    for i in range(n_cells):
        L, kap = float(rng.uniform(0.05, 0.4)), float(rng.uniform(0.6, 1.0)); cls = rng.choice([0, 1, 2], len(chrom), p=[0.2, 0.5, 0.3])
        x = np.exp(rng.uniform(np.log(0.01), 0.0, len(chrom))); lv = AW.law_level_sequencing(x, L, kap, cls, route)
        if form == "line":
            seq = np.where(cls == 0, rng.uniform(0, 1, len(chrom)), lv); arr = (seq - a0) / b0
        else:   # the platform responds by the planted curve everywhere: pairs y = g(array) + error; classed sites sit at g^-1(law level)
            arr = np.where(cls == 0, rng.uniform(kx.min(), kx.max(), len(chrom)), AW.to_array(lv, T0, "curve")); seq = np.interp(arr, kx, ky)
        mu = arr + rng.normal(0, 0.01, len(chrom)) + np.where((cls == 1) & ~even, held_shift, 0.0); y = seq + rng.normal(0, 0.01, len(chrom))
        cells[f"cell{i}"] = dict(L=L, kappa=kap, cls=cls, x=x, mu=mu, y=y, post_sd=np.full(len(chrom), 0.01), level=lv)
    return dict(cells=cells, chrom=chrom, pos=pos, even=even, a0=a0, b0=b0)


def _WLT_run(S, form, route, boot=200, seed=0):
    import pandas as pd, stage_array_law as AW
    ev = S["even"]; pairs = {c: pd.DataFrame(dict(x=v["mu"][ev], y=v["y"][ev])) for c, v in S["cells"].items()}
    T = AW.fit_transfer(pairs, boot=boot, seed=seed, curve=(form == "curve")); blocks = np.char.add(S["chrom"].astype(str), (S["pos"] // AW.GENOME_BLOCK_BP).astype(str))
    per = {c: AW.cell_statistics(v["mu"][~ev], v["post_sd"][~ev], v["level"][~ev], v["cls"][~ev], blocks[~ev], T, form, boot=boot, seed=seed) for c, v in S["cells"].items()}
    return T, per, {s: AW.pooled_statistics(per, s, boot=boot, seed=seed) for s in AW.SIDES.values()}


def W_ARRAY_LAWTEST(seeds=10):
    """The ARRAY-LAW test's machinery on planted data (bars (a)-(g))."""
    import stage_array_law as AW
    A, B, sp, C0, C1, H, R0, R1, F0, F1, d_ci = [], [], True, [], [], [], [], [], [], [], True
    for s in range(seeds):
        S = _WLT_synth(1000 + s); T, per, pool = _WLT_run(S, "line", "built", seed=s)
        A.append(T["a"]); B.append(T["b"]); sp &= (len(T["units"]) == 8) and T["pairs"] == int(S["even"].sum()) * 8
        C0.append(pool["held"]["median_of_cell_medians"]); C1.append(pool["unmethylated"]["median_of_cell_medians"])
        S2 = _WLT_synth(2000 + s, held_shift=-0.03); _, _, p2 = _WLT_run(S2, "line", "built", seed=s); H.append(p2["held"]["median_of_cell_medians"])
        lo, hi = p2["held"]["by_cell_type_ci95"]; d_ci &= hi < 0
        S3 = _WLT_synth(3000 + s, route="record"); _, _, p3 = _WLT_run(S3, "line", "record", seed=s)
        R0.append(p3["held"]["median_of_cell_medians"]); R1.append(p3["unmethylated"]["median_of_cell_medians"])
        S4 = _WLT_synth(4000 + s, form="curve"); _, _, p4 = _WLT_run(S4, "line", "built", seed=s)   # the decided route (Deming line, ARRAYS ROUND 3) on curve-shaped plants
        F0.append(p4["held"]["median_of_cell_medians"]); F1.append(p4["unmethylated"]["median_of_cell_medians"])
    a0, b0 = S["a0"], S["b0"]
    ok_a = _seed_ok(A, a0)[0] and _seed_ok(B, b0)[0]
    ok_b = sp   # the fit received exactly the even-chromosome pairs (8 cells x even sites); cell_statistics received only odd sites by construction
    ok_c = _seed_ok(C0, 0.0)[0] and _seed_ok(C1, 0.0)[0]
    ok_d = _seed_ok(H, -0.03)[0] and d_ci
    ok_e = _seed_ok(R0, 0.0)[0] and _seed_ok(R1, 0.0)[0]
    import stage_known_limits as KL
    ok_f = all(abs(_seed_ok(F, 0.0)[1]) <= KL.LIMITS["ARRAY_CURVE_BEND"] + 2 * _seed_ok(F, 0.0)[2] for F in (F0, F1))   # the stated known limit (Handbook row R11)
    m, na = AW.assessable(["b cells", "neutrophils", "monocytes"], ["b cells", "monocytes", "granulocytes"])
    ok_g = m == ["b cells", "monocytes"] and list(na) == ["neutrophils"] and "NOT ASSESSABLE" in na["neutrophils"]
    info = dict(line_a=(_seed_ok(A, a0), a0), line_b=(_seed_ok(B, b0), b0), split=ok_b, built_line_held=_seed_ok(C0, 0.0), built_line_unmethylated=_seed_ok(C1, 0.0),
                planted_minus_003_held=_seed_ok(H, -0.03), planted_ci_excludes_0_every_seed=d_ci, record_held=_seed_ok(R0, 0.0), record_unmethylated=_seed_ok(R1, 0.0),
                curve_held=_seed_ok(F0, 0.0), curve_unmethylated=_seed_ok(F1, 0.0), not_assessable=na, seeds=seeds, resamples_per_seed=200)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g, info


def _WAS_plant(n=30000, cells=("b cells", "monocytes", "nk cells"), shares=(0.5, 0.3, 0.2), seed=7):
    """A planted array sample on the chain's IAM-Atlas v2.1 compact copy, a planted layout table and planted records (temporary files)."""
    import pandas as pd, pyarrow.parquet as pq, stage_metaa_atlas as SA, stage_array_law as AW
    rng = np.random.default_rng(seed); ids = pq.read_table(os.path.join(SA.ATLAS, "sites.parquet")).column("cpg").to_pylist()
    pick = [ids[i] for i in np.sort(rng.choice(len(ids), n, replace=False))]; sh = dict(zip(cells, shares))
    D, _ = AW.array_expected(pd.Series(0.5, index=pick), sh); idx = D.index
    lay = pd.DataFrame(index=idx); a, b, _ = AW.transfer_term()
    for c in cells: lay[f"x250::{c}"] = rng.integers(1, 251, len(idx)).astype(float); lay[f"cls::{c}"] = rng.choice([0, 1, 2], len(idx), p=[0.1, 0.7, 0.2])
    lay["design::EPIC"] = rng.choice(["I", "II"], len(idx)); lay["design::450K"] = lay["design::EPIC"]
    rec = dict(layout={c: dict(L=float(rng.uniform(0.1, 0.3)), kappa=float(rng.uniform(0.7, 0.95))) for c in cells},
               transfer={p: {d: dict(a=a, b=b) for d in AW.DESIGNS} for p in AW.PLATFORMS}, verdicts={}, summary="planted record (wire check)")
    return sh, idx, lay, rec


def _WAS_write(rec, verdicts):
    r = dict(rec, verdicts=verdicts); f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(r, f); f.close(); return f.name


def W_ARRAY_SWITCH():
    """The switch and the expected state it builds (bars (a)-(e))."""
    import pandas as pd, stage_array_law as AW
    sh, idx, lay, rec = _WAS_plant(); beta = pd.Series(0.5, index=idx); cells = list(sh)
    s0 = AW.array_law_switch("EPIC", path=os.path.join(tempfile.mkdtemp(), "absent.json"))
    ok_a = not any(v["on"] for v in s0["cells"].values()) and "IAM-Atlas v2.1" in s0["why"]
    p_on = _WAS_write(rec, {"EPIC": {"II": {"held": {"verdict": "CONSISTENT", "stamp": "AB-planted"}}}})
    s1 = AW.array_law_switch("EPIC v1", path=p_on); on = [k for k, v in s1["cells"].items() if v["on"]]
    D0, _ = AW.array_expected(beta, sh); D1, _, r1 = AW.expected_state(beta, sh, "EPIC v1", layout=lay, result_path=p_on)
    allheld = np.all(np.vstack([lay[f"cls::{c}"].reindex(D1.index).to_numpy() == 1 for c in cells]), axis=0) & (lay["design::EPIC"].reindex(D1.index).to_numpy() == "II")
    none_on = np.all(np.vstack([~((lay[f"cls::{c}"].reindex(D1.index).to_numpy() == 1) & (lay["design::EPIC"].reindex(D1.index).to_numpy() == "II")) for c in cells]), axis=0)
    lawmix = sum(sh[c] * AW.law_on_array(D1.index, c, "EPIC", lay, json.load(open(p_on)))[0] for c in cells) / sum(sh.values())
    err_on = float(np.nanmax(np.abs(D1.e.to_numpy()[allheld] - lawmix[allheld]))); err_off = float(np.max(np.abs(D1.e.to_numpy()[none_on] - D0.e.reindex(D1.index).to_numpy()[none_on])))
    ok_b = on == [("II", "held")] and allheld.sum() > 100 and err_on <= 1e-9 and err_off <= 1e-12 and r1["sites_wholly_on_law"] == int(allheld.sum())
    p_ns = _WAS_write(rec, {"EPIC": {"II": {"held": {"verdict": "CONSISTENT", "stamp": None}}}}); ok_c = not any(v["on"] for v in AW.array_law_switch("EPIC", path=p_ns)["cells"].values())
    p_nc = _WAS_write(rec, {"EPIC": {"II": {"held": {"verdict": "NOT CONSISTENT", "stamp": "AB-planted"}}}}); ok_d = not any(v["on"] for v in AW.array_law_switch("EPIC", path=p_nc)["cells"].values())
    ok_e = not any(v["on"] for v in AW.array_law_switch("HM450K", path=p_on)["cells"].values())
    info = dict(on=on, sites_all_held_epic_ii=int(allheld.sum()), max_err_on_law=err_on, max_err_v21=err_off, record=r1, unstamped_off=ok_c, not_consistent_off=ok_d, other_platform_off=ok_e)
    return ok_a and ok_b and ok_c and ok_d and ok_e, info


def W_ARRAY_LAWROUTE():
    """The array readings on the law route (bars (a)-(e))."""
    import pandas as pd, stage_array_law as AW
    sh, idx, lay, rec = _WAS_plant(seed=11); cells = list(sh)
    p_on = _WAS_write(rec, {"EPIC": {d: {s: {"verdict": "CONSISTENT", "stamp": "AB-planted"} for s in AW.SIDES.values()} for d in AW.DESIGNS}})
    p_off = os.path.join(tempfile.mkdtemp(), "absent.json"); kw = dict(platform="EPIC", layout=lay, result_path=p_on)
    D, _, r = AW.expected_state(pd.Series(0.5, index=idx), sh, **kw); rng = np.random.default_rng(12)
    _m = np.clip(D.e.to_numpy(float), 1e-4, 1 - 1e-4); _v = np.minimum(D.w.to_numpy(float) ** 2, 0.9 * _m * (1 - _m)); _k = _m * (1 - _m) / _v - 1
    b = pd.Series(rng.beta(_m * _k, (1 - _m) * _k), index=D.index)   # register CHECK FIXES 2026-12-11: a bounded draw whose mean IS the law's level (clipping a normal moved the mean)
    g = AW.array_globe(b, sh, **kw); n = g["sites_placed"]; m, sd = g["site_z"]["mean"], g["site_z"]["sd"]; v = sd ** 2
    ok_a = abs(m) <= 2 * np.sqrt(v / n) and abs(v - 1) <= 2 * np.sqrt(2 / (n - 1)) and g["expected_state"]["sites_on_law"] > 0
    import stage_law_sphere as _LS   # register ARRAYS ROUND 3 decision: the known answer is the plant's EXACT ratio (the first-order reference angle is exact only for small angles)
    _e = D.e.to_numpy(float); _ok = np.isfinite(_e) & (D.w.to_numpy(float) > 0) & (_e > 0) & (_e < 1); _rk = np.random.default_rng(99)
    _th2 = np.mean([np.asarray(_LS._theta(_rk.beta(_m * _k, (1 - _m) * _k), _e), float)[_ok] ** 2 for _ in range(200)], axis=0)
    known = float(np.sqrt(np.mean(_th2) / np.mean((D.w.to_numpy(float) ** 2 / (4 * _e * (1 - _e)))[_ok])))
    dist = AW.array_distance(b, sh, **kw); ok_b = abs(dist["whole"]["ratio"] - 1) <= 2 * dist["whole"]["ratio_se"]
    p0 = AW.array_law_projection(b, sh, platform="EPIC", layout=lay, result_path=p_off); p1 = AW.array_law_projection(b, sh, **kw)
    ok_c = p0["status"] == "NOT_RUN" and p1["status"] == "OK" and abs(p1["whole"]["ratio"] - 1) <= 2 * p1["whole"]["ratio_se"]
    Dw = D[D.on_law >= 1.0]; R = json.load(open(p_on)); S, C = {}, {}
    for c in cells: _, S[c], C[c], des = AW.law_on_array(Dw.index, c, "EPIC", lay, R)
    lv = sum(sh[c] * S[c] for c in cells) / sum(sh.values()); a, b_, _ = AW.transfer_term(); one = np.all(np.vstack([C[c] == C[cells[0]] for c in cells]), axis=0)
    exact = pd.Series(0.5, index=idx); exact.loc[Dw.index] = (lv - a) / b_
    r12 = AW.array_derived(exact, sh, **kw); bd = r12.get("by_design", {})
    ok_d1 = all(abs(bd[d][s]["ratio"] - 1) <= 1e-9 for d in bd for s in ("held", "unmethylated") if s in bd[d]) and len(bd) == 2
    lv15 = np.where(C[cells[0]] == 1, 1 - 1.5 * (1 - lv), lv); ex15 = exact.copy(); ex15.loc[Dw.index] = (lv15 - a) / b_
    bd15 = AW.array_derived(ex15, sh, **kw).get("by_design", {}); ok_d2 = all(abs(bd15[d]["held"]["ratio"] - 1.5) <= 1e-9 and abs(bd15[d]["unmethylated"]["ratio"] - 1) <= 1e-9 for d in bd15)
    ok_e = all(_no_retired({k: v for k, v in x.items() if not k.startswith("_")}) for x in (g, dist, p0, p1, r12))
    info = dict(sites_on_law=r["sites_on_law"], globe_z=(m, v, n), distance=(dist["whole"]["ratio"], dist["whole"]["ratio_se"]), known_ratio=round(known, 5), projection_off=p0.get("reason"),
                projection_on=(p1.get("whole") or {}).get("ratio"), derived_exact={d: {s: bd[d][s]["ratio"] for s in bd[d]} for d in bd},
                derived_15={d: bd15[d]["held"]["ratio"] for d in bd15}, no_retired_word=ok_e)
    return ok_a and ok_b and ok_c and ok_d1 and ok_d2 and ok_e, info


def _gh_EH(e, w, k=64):
    """E[H(clip(e + w Z, 0, 1))], Z standard normal, per site by Gauss-Hermite quadrature (the planted known answer)."""
    import stage_array_law as AW
    t, wt = np.polynomial.hermite.hermgauss(k); b = np.clip(e[:, None] + w[:, None] * np.sqrt(2) * t[None, :], 0, 1)
    return (AW._H(b) * wt[None, :]).sum(1) / np.sqrt(np.pi)


def W_ARRAY_ENTROPY(seeds=10, n=20000):
    """R06 on arrays, entropy_core and entropy_z (bars (a)-(d))."""
    import stage_array_law as AW
    rng = np.random.default_rng(61); e = np.where(rng.random(n) < 0.6, rng.uniform(0.85, 0.97, n), rng.uniform(0.02, 0.12, n)); w = rng.uniform(0.01, 0.03, n); rank = rng.permutation(n)
    r0 = AW.entropy_core(e, e, rank); ok_a = abs(r0["ratio"] - 1) <= 1e-12 and float(np.max(np.abs(AW.entropy_z(e, e, w)))) == 0.0
    He = AW._H(e).sum(); EH = _gh_EH(e, w); k_b = float(EH.sum() / He)
    flip = rng.random(n) < 0.3; k_c = float((np.where(flip, 1.0, EH)).sum() / He)
    vb, vc, above = [], [], True
    for s in range(seeds):
        r = np.random.default_rng(600 + s); b = np.clip(e + w * r.standard_normal(n), 0, 1); vb.append(AW.entropy_core(b, e, rank)["ratio"])
        bc = np.where(flip, 0.5, b); rc = AW.entropy_core(bc, e, rank); vc.append(rc["ratio"]); above &= rc["ratio"] > 1 + 2 * rc["ratio_se"]
    ok_b = _seed_ok(vb, k_b)[0]; ok_c = _seed_ok(vc, k_c)[0] and above
    z = AW.entropy_z(np.array([0.90, 0.10]), np.array([0.95, 0.05]), np.array([0.02, 0.02])); ok_d = bool(np.all(z > 0))
    return ok_a and ok_b and ok_c and ok_d, dict(identity=r0["ratio"], known_b=round(k_b, 6), read_b=_seed_ok(vb, k_b), known_c=round(k_c, 6), read_c=_seed_ok(vc, k_c),
                                                 every_seed_above=above, z_toward_coin_flip=z.round(3).tolist())


def W_ARRAY_CLUSTERING(copies=40, n=20000):
    """R07 on arrays, clustering_core and array_clustering (bars (a)-(c))."""
    import pandas as pd, stage_array_law as AW
    rng = np.random.default_rng(71); rank = rng.permutation(n); ch = np.full(n, "genome"); over = []
    for c in range(copies):
        r = AW.clustering_core(rng.standard_normal(n), rank, ch, seed=c); over.append(r["C"] > r["limit"])
    fa = float(np.mean(over)); ok_a = fa <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / copies)
    site_of_rank = np.argsort(rank); nb = n // AW.BLOCK; planted_all = True
    for c in range(copies):
        z = rng.standard_normal(n); pick = rng.choice(nb, int(0.05 * nb), replace=False)
        for j in pick: z[site_of_rank[j * AW.BLOCK:(j + 1) * AW.BLOCK]] += 1.0
        r = AW.clustering_core(z, rank, ch, seed=c); planted_all &= r["C"] > r["limit"]
    sh, idx, lay, rec = _WAS_plant(seed=13); D, _ = AW.array_expected(pd.Series(0.5, index=idx), sh)
    b = pd.Series(np.clip(D.e + D.w * np.random.default_rng(14).standard_normal(len(D)), 0, 1), index=D.index)
    rc = AW.array_clustering(b, sh, platform="EPIC", layout=lay, result_path=os.path.join(tempfile.mkdtemp(), "absent.json"))
    ok_c = rc.get("status") == "OK" and "expected_state" in rc and _no_retired(rc)
    return ok_a and planted_all and ok_c, dict(false_alarm_share=fa, copies=copies, planted_all_above=planted_all, real_path=dict(status=rc.get("status"), C=rc.get("C"), limit=rc.get("limit")))


CHECKS["W_ARRAY_LAWTEST"] = W_ARRAY_LAWTEST
CHECKS["W_ARRAY_SWITCH"] = W_ARRAY_SWITCH
CHECKS["W_ARRAY_LAWROUTE"] = W_ARRAY_LAWROUTE
CHECKS["W_ARRAY_ENTROPY"] = W_ARRAY_ENTROPY
CHECKS["W_ARRAY_CLUSTERING"] = W_ARRAY_CLUSTERING


# ===== BUILD12 checks (build 2026-12-11: rows B18, B15, B10, AT20, AT21, V01, V02, V04, V05, S02; wire_checks_build12.py) =====
from wire_checks_build12 import BUILD12_CHECKS
CHECKS.update(BUILD12_CHECKS)
# ===== end BUILD12 checks =====

# >>> WIRE_ARRAY_ATLAS (2026-12-12): the six array and atlas-layer rows on the one button (wire_checks_array_atlas.py)
from wire_checks_array_atlas import W_WIRE_ARRAY_ATLAS
CHECKS["W_WIRE_ARRAY_ATLAS"] = W_WIRE_ARRAY_ATLAS
# <<< WIRE_ARRAY_ATLAS


def W_SEX():
    """Sample sex first (2026-12-11). Bars written before the run: (a) synthetic per-chromosome molecule counts of a male (chrX 0.5, chrY 0.25 of the
    autosomes' density, Poisson at 30 molecules per 1,000 CpG positions) read M and a female (chrX 1.0, chrY 0.02) read F, in 200 of 200 draws each;
    (b) a male declared F reads DISAGREES; (c) no record sex reads NO SEX GIVEN; (d) 'sample_sex' is the first key of the bundle and 'sex_reading' is gone."""
    import stage_q0_intake as Q0
    R = Q0._ranges(); rng = np.random.default_rng(5)
    if R is None: return False, dict(reason="no chromosome ranges")
    n = {c: R[c][1] - R[c][0] + 1 for c in R}
    def draw(x, y):
        return {c: int(rng.poisson(0.03 * n[c] * (x if c == "chrX" else y if c == "chrY" else 1.0))) for c in n if c != "chrM"}
    m_ok = sum(Q0.sex_reading(draw(0.5, 0.25))["read_sex"] == "M" for _ in range(200)); f_ok = sum(Q0.sex_reading(draw(1.0, 0.02))["read_sex"] == "F" for _ in range(200))
    o = Q0.sex_first({"each_cell": {}, "sex_reading": Q0.sex_reading(draw(0.5, 0.25), "F")}); o2 = Q0.sex_first({"sex_reading": Q0.sex_reading(draw(1.0, 0.02))})
    ok = m_ok == 200 and f_ok == 200 and o["sample_sex"]["agreement"] == "DISAGREES" and o2["sample_sex"]["agreement"] == "NO SEX GIVEN" \
         and list(o)[0] == "sample_sex" and "sex_reading" not in o
    return ok, dict(male_read_M=m_ok, female_read_F=f_ok, mislabeled=o["sample_sex"]["agreement"], undeclared=o2["sample_sex"]["agreement"], first_key=list(o)[0])
CHECKS["W_SEX"] = W_SEX

def _meters_bam(d, p_nc, e_tc, p_lam, seed):
    """A planted alignment file: chr1 (20 kb random) and a lambda contig (3 kb); 100 bp top-strand reads (bwa-meth YD:Z:f), quality 30.
    Genome: CpG C read as C with probability 0.8 (methylation), non-CpG C read as C with p_nc (non-conversion), reference T read as C with e_tc
    (T>C miscall). Lambda: every C read as C with p_lam (no methylation there). Returns (bam, fasta)."""
    import pysam, os
    rng = np.random.default_rng(seed); B = "ACGT"
    g = "".join(rng.choice(list(B), 20000)); lam = "".join(rng.choice(list(B), 3000))
    fa = os.path.join(d, "ref.fa"); open(fa, "w").write(f">chr1\n{g}\n>lambda\n{lam}\n"); pysam.faidx(fa)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(g)}, {"SN": "lambda", "LN": len(lam)}]}
    raw = os.path.join(d, "raw.bam"); bam = os.path.join(d, "s.bam")
    with pysam.AlignmentFile(raw, "wb", header=hdr) as out:
        for tid, ref, n, pc in ((0, g, 24000, None), (1, lam, 4000, p_lam)):
            for k in range(n):
                st = int(rng.integers(1, len(ref) - 102)); r = list(ref[st:st + 100])
                for j, b in enumerate(r):
                    if b == "C":
                        cpg = st + j + 1 < len(ref) and ref[st + j + 1] == "G"
                        keep = (rng.random() < pc) if pc is not None else (rng.random() < (0.8 if cpg else p_nc))
                        r[j] = "C" if keep else "T"
                    elif b == "T" and pc is None and rng.random() < e_tc: r[j] = "C"
                a = pysam.AlignedSegment(); a.query_name = f"r{tid}_{k}"; a.query_sequence = "".join(r); a.flag = 0; a.reference_id = tid
                a.reference_start = st; a.mapping_quality = 60; a.cigarstring = "100M"; a.query_qualities = pysam.qualitystring_to_array("?" * 100)
                a.set_tag("YD", "f"); out.write(a)
    pysam.sort("-o", bam, raw); pysam.index(bam); return bam, fa

def W_METERS():
    """Planted checks of the bisulfite non-conversion meter (CpH; lambda spike-in) and the T>C miscall meter (CK1, 2026-12-11), through the counter's
    own aligned-read path (count_bam_region, combine_bam, lambda_meter). Bars written before the run: (a) planted non-conversion 0.005, T>C 0.002 and
    lambda 0.004 each read within 2 binomial SE of the planted rate (SE from the meter's own denominators); (b) with nothing planted each reads 0 within
    2 SE (here exactly 0: no other source of a C)."""
    import tempfile, stage_q2_selfref as Q2
    out = {}; ok = True
    for tag, (pn, et, pl) in (("planted", (0.005, 0.002, 0.004)), ("none", (0.0, 0.0, 0.0))):
        with tempfile.TemporaryDirectory() as d:
            bam, fa = _meters_bam(d, pn, et, pl, 17)
            part = Q2.count_bam_region((bam, fa, "chr1", 0, 20000)); R = Q2.combine_bam([part], "planted")
            ex = R.get("extra", R); lam = Q2.lambda_meter(bam, fa)
            nc_t, tc_n, cy = part["nc_t"], part["tc_n"], lam["cytosines"]
            for name, val, p, n in (("non_conversion", ex["conv_fail"], pn, nc_t), ("t_to_c", ex["tc_err"], et, tc_n), ("lambda", lam["conv_fail_lambda"], pl, cy)):
                se = max(np.sqrt(max(p, 1.0 / max(n, 1)) * (1 - p) / max(n, 1)), 1e-12); good = val is not None and abs(val - p) <= 2 * se
                ok &= bool(good); out[f"{tag}_{name}"] = dict(read=None if val is None else round(float(val), 6), planted=p, se=round(float(se), 6), n=int(n), ok=bool(good))
    return ok, out
CHECKS["W_METERS"] = W_METERS

# >>> WIRE_ROWS (2026-12-12): rows V03, D09, J03, T10 and the one button's input layers (wire_checks_rows.py; bars in each docstring)
from wire_checks_rows import ROWS_CHECKS
CHECKS.update(ROWS_CHECKS)
# <<< WIRE_ROWS

def W_ATLAS_DOOR():
    """FIN-A2 (2026-12-12): the atlas door on planted copies. Bars written before the run: (a) a complete copy reads 'checked' with no missing
    archive; (b) one tier-1 layer removed reads 'partial copy' and names exactly that archive, with the fetch command; (c) build markers
    (chrdone/) absent do not make a copy partial; (d) a file of the wrong size reads 'refused' (ok False)."""
    import tempfile, csv, shutil, stage_iamcell_atlas as V3
    d = tempfile.mkdtemp(); F = {"README.md": b"r", "tier0/dictionary.json": b"{}", "tier1/m/m_chr1.parquet": b"m1", "tier1/x250/x250_chr1.parquet": b"x1",
                                 "chrdone/chr1.json": b"{}"}
    with open(os.path.join(d, "manifest.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["file", "bytes", "sha256", "rows", "row_groups", "cpg_first", "cpg_last"])
        for k, v in F.items(): wr.writerow([k, len(v), "", "", "", "", ""])
    def put(skip=()):
        for k, v in F.items():
            p = os.path.join(d, k)
            if k in skip:
                if os.path.exists(p): os.remove(p)
                continue
            os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(v)
    put(skip=("chrdone/chr1.json",)); A = V3.door(d)
    put(skip=("chrdone/chr1.json", "tier1/x250/x250_chr1.parquet")); B = V3.door(d)
    put(skip=("chrdone/chr1.json",)); open(os.path.join(d, "tier1/m/m_chr1.parquet"), "wb").write(b"wrong size"); C = V3.door(d)
    shutil.rmtree(d)
    ok = (A["state"] == "checked" and not A["missing_archives"] and B["state"] == "partial copy" and B["missing_archives"] == ["Atlas_IAMCell_v3_tier1_x250.tar"]
          and bool(B["fetch"]) and C["ok"] is False and C["state"] == "refused")
    return ok, dict(complete=A["state"], one_layer_removed=B["state"], named=B["missing_archives"], markers_absent_counted=A["missing"], wrong_size=C["state"])
CHECKS["W_ATLAS_DOOR"] = W_ATLAS_DOOR



def W_STACK_MIX(seeds=20, first=301):
    """FIN-B7 (2026-12-12): the identifier stack in a real mixture. A synthetic atlas of three cells, B (the sample's background, share 0.95),
    X (present, 0.05) and Y (absent), 600 identifiers each for X and Y, with others_mean set to the unweighted mean of a wider panel and so NOT
    the sample's background (as in a real atlas of 74 types). The sample is drawn from the true mixture: each identifier's level is
    sum over cells of share x law level, 30 calls. Bars written before the run (seed test, k = 2 on the mean over 20 seeds): (a) X's stacked share
    within 2 standard errors of 0.05; (b) Y's within 2 standard errors of 0; (c) every identifier read on the sample's own background.
    Recorded beside them (no bar): Y's mean on the old others_mean background, the size of the mismatch the fix removes."""
    import pandas as pd, csv, shutil, stage_atlas_layers as AL
    n, nid = 6000, 600; rng0 = np.random.default_rng(5); cells = ["B", "X", "Y"]
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); os.makedirs(f"{d}/tier1/law_level")
    json.dump({"cells": {c: {"L": 0.2, "kappa": 0.6} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    L = {c: rng0.choice([0.96, 0.04], n, p=[0.6, 0.4]) for c in cells}
    iX = np.arange(1, nid + 1); iY = np.arange(nid + 1, 2 * nid + 1)
    L["X"][iX - 1] = np.where(np.arange(nid) < nid // 2, 0.96, 0.04); L["B"][iX - 1] = 1 - L["X"][iX - 1]; L["Y"][iX - 1] = L["B"][iX - 1]
    L["Y"][iY - 1] = np.where(np.arange(nid) < nid // 2, 0.96, 0.04); L["B"][iY - 1] = 1 - L["Y"][iY - 1]; L["X"][iY - 1] = L["B"][iY - 1]
    cpg = np.arange(1, n + 1)
    pd.DataFrame(dict(cpg=cpg, pos=cpg * 9, **{c: L[c].astype(np.float32) for c in cells})).to_parquet(f"{d}/tier1/law_level/law_level_chr1.parquet")
    om = lambda idx, own: np.clip(0.5 * (1 - L[own][idx - 1]) + 0.5 * rng0.uniform(0.3, 0.7, len(idx)), 0, 1)   # a wider panel's mean, not B
    I = pd.DataFrame(dict(cpg=np.r_[iX, iY], cell=["X"] * nid + ["Y"] * nid, cls=np.r_[np.where(L["X"][iX - 1] > 0.5, 1, 2), np.where(L["Y"][iY - 1] > 0.5, 1, 2)].astype(np.int8),
                          law_level=np.r_[L["X"][iX - 1], L["Y"][iY - 1]].astype(np.float32), others_mean=np.r_[om(iX, "X"), om(iY, "Y")].astype(np.float32),
                          brill10=rng0.uniform(1, 3, 2 * nid).astype(np.float32)))
    I.to_parquet(f"{d}/tier0/identifiers_stable.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(root, f); rel = os.path.relpath(q, d)
            rows.append(dict(file=rel, bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest(), rows="", row_groups="",
                             cpg_first=1 if rel.startswith("tier1/") else "", cpg_last=n if rel.startswith("tier1/") else ""))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    sh = {"B": 0.95, "X": 0.05, "Y": 0.0}; lev = sum(sh[c] * L[c] for c in cells)
    fX, fY, fYold, onbg, tot = [], [], [], [], []
    for sd in range(first, first + seeds):
        rng = np.random.default_rng(sd); Z = lambda: np.zeros(n + 2); C = dict(err=Z(), opp=Z(), meth_a=Z(), calls_a=Z(), meth_b=Z(), calls_b=Z())
        k = rng.binomial(30, lev); C["calls_a"][1:n + 1] = 15; C["calls_b"][1:n + 1] = 15; C["meth_a"][1:n + 1] = k // 2; C["meth_b"][1:n + 1] = k - k // 2
        new = AL.identifier_stack(C, d, shares={"B": 0.95, "X": 0.05}); old = AL.identifier_stack(C, d)
        fX.append(new["cells"]["X"]["stacked_share"]); fY.append(new["cells"]["Y"]["stacked_share"]); fYold.append(old["cells"]["Y"]["stacked_share"])
        onbg.append(new["identifiers_on_the_sample_background"]); tot.append(new["identifiers_on_the_sample_background"] + new["identifiers_on_others_mean"])
    shutil.rmtree(d)
    fX, fY, fYold = map(np.asarray, (fX, fY, fYold)); sem = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    ok = abs(fX.mean() - 0.05) <= 2 * sem(fX) and abs(fY.mean()) <= 2 * sem(fY) and all(a == b for a, b in zip(onbg, tot))
    return ok, dict(X_mean=round(float(fX.mean()), 5), X_sem=round(sem(fX), 5), Y_mean=round(float(fY.mean()), 5), Y_sem=round(sem(fY), 5),
                    on_sample_background=f"{min(onbg)}/{max(tot)}", Y_mean_on_old_others_mean=round(float(fYold.mean()), 5))
CHECKS["W_STACK_MIX"] = W_STACK_MIX



def W_PUBLIC_NAMES():
    """FIN-B8 (2026-12-12): the public names. Bars written before the run: (a) a record holding iam_a and iam_a_intake is written with maintenance and
    sequencing_intake in the same places, contents unchanged; (b) no top-level key of the record carries a retired name afterwards; (c) a second
    pass changes nothing; (d) every chain key in the IAMRCell readings file names a section by a public name (no iam_a, met_a, cscore or group_a)."""
    import importlib.util, json as _j, re
    sp = importlib.util.spec_from_file_location("RS_pub", os.path.join(os.path.dirname(os.path.abspath(__file__)), "MethylPhys_Interface", "run_sample.py"))
    RS = importlib.util.module_from_spec(sp); sp.loader.exec_module(RS)
    o = dict(sample_sex={"read": "male"}, iam_a_intake={"status": "ok"}, cell_shares={"cells": []}, iam_a={"count": {"held_opp": 5}}, globe={})
    before = [k for k in o]; got = RS._public_names(o); after = [k for k in o]
    ok_a = after == ["sample_sex", "sequencing_intake", "cell_shares", "maintenance", "globe"] and o["maintenance"] == {"count": {"held_opp": 5}} and o["sequencing_intake"] == {"status": "ok"}
    retired = re.compile(r"(?i)iam_a|met_a|cscore|group_a|healthy"); ok_b = not any(retired.search(k) for k in o)
    ok_c = RS._public_names(o) == [] and [k for k in o] == after
    R = _j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "IAMRCell", "readings_v1.json")))
    keys = [str(r.get("chain_key") or "") for r in R["readings"]]; bad = [k for k in keys if retired.search(k)]
    ok_d = not bad
    return ok_a and ok_b and ok_c and ok_d, dict(renamed=got, order=after, readings_keys_with_old_names=bad[:10])
CHECKS["W_PUBLIC_NAMES"] = W_PUBLIC_NAMES



from wire_checks_counter import W_END_DAMAGE, W_DISPERSION, W_COUPLING, W_TILE_LINE   # rows A08, C10, C11, C13 (2026-12-12; register 'COUNTER ROW CHECKS plan')
for _k, _f in (("W_END_DAMAGE", W_END_DAMAGE), ("W_DISPERSION", W_DISPERSION), ("W_COUPLING", W_COUPLING), ("W_TILE_LINE", W_TILE_LINE)): CHECKS[_k] = _f


from wire_checks_rows2 import W_COVERAGE, W_HALVES, W_LABEL, W_TIMING, W_NAMES_BLIND   # rows A03, A10, B09, C17, G08, G09 (2026-12-12; register 'ROW CHECKS 2 plan')
for _k, _f in (("W_COVERAGE", W_COVERAGE), ("W_HALVES", W_HALVES), ("W_LABEL", W_LABEL), ("W_TIMING", W_TIMING), ("W_NAMES_BLIND", W_NAMES_BLIND)): CHECKS[_k] = _f




def W_PERCELL_ORIGIN(seed=11, reps=40):
    """Read by origin (2026-12-12): a cell X (share 0.15) at its unique held runs (others bare), with an unnamed cell (share 0.05) whose molecules
    are loose (level 1/2), held or bare in equal parts. The cell's loss rate must come back at its planted value with the full-surface component
    (mean within 2 SE over the replicates; each replicate's 2-SE interval covering the truth at >= 0.85), and the plain two-component fit is shown
    beside it. Without an unnamed cell the full-surface fit must equal the plain fit's reading (no bias added)."""
    import stage_percell_law as S
    rng = np.random.default_rng(seed); th = 0.03; stray = 0.01; L = 8
    def draw(n_mol, f_unk):
        mols = []
        for _ in range(n_mol):
            u = rng.random(); cols = np.arange(L)
            if u < 0.15: p = 1 - th
            elif u < 0.15 + f_unk: p = [0.5, 1 - 0.01, stray][rng.integers(3)]
            else: p = stray
            mols.append((cols, (rng.random(L) < p).astype(np.int8), 1))
        return mols
    Po = np.full((1, L), stray); w_o = np.array([1.0])
    R = {"surface": [], "plain": [], "cover": [], "null_diff": [], "su": []}
    for k in range(reps):
        m = draw(4000, 0.05)
        a = S.em_cell(m, None, Po, w_o, True, surface=True); b = S.em_cell(m, None, Po, w_o, True, surface=False)
        R["surface"].append(a["rate"]); R["plain"].append(b["rate"]); R["su"].append(a["se_unnamed"]); R["cover"].append(abs(a["rate"] - th) <= 2 * a["se"])
        if k < 10:
            m0 = draw(4000, 0.0); a0 = S.em_cell(m0, None, Po, w_o, True, surface=True); b0 = S.em_cell(m0, None, Po, w_o, True, surface=False)
            R["null_diff"].append(abs(a0["rate"] - b0["rate"]) / b0["se"])
    s = np.array(R["surface"]); sem = s.std(ddof=1) / np.sqrt(len(s))
    ok_a = abs(s.mean() - th) <= 2 * float(np.sqrt(sem ** 2 + np.mean(R["su"]) ** 2)); ok_b = float(np.mean(R["cover"])) >= 0.85; ok_c = max(R["null_diff"]) <= 0.5   # the unnamed-cell term in the mean's bar
    return ok_a and ok_b and ok_c, dict(planted=th, surface_mean=round(float(s.mean()), 5), surface_sem=round(float(sem), 5), plain_mean=round(float(np.mean(R["plain"])), 5),
                                        coverage=round(float(np.mean(R["cover"])), 3), se_unnamed_mean=round(float(np.mean(R["su"])), 5), null_max_diff_in_se=round(float(max(R["null_diff"])), 3))
CHECKS["W_PERCELL_ORIGIN"] = W_PERCELL_ORIGIN



def W_PASS_CACHE(seed=3):
    """2026-12-12: a molecule pass stored in the cache (IAM_PASS_CACHE) and read back is identical to the pass run fresh; a different molecule
    file does not reuse it; a run with no cache folder stores nothing."""
    import tempfile, gzip, pickle, importlib, stage_prefetch as PF
    rng = np.random.default_rng(seed); d = tempfile.mkdtemp(); cache = os.path.join(d, "cache")
    def pat(fn, n):
        with gzip.open(fn, "wt") as f:
            for k in range(n):
                L = int(rng.integers(6, 14)); f.write(f"chr1\t{1 + 3 * k}\t{''.join(rng.choice(list('CCCCCCCT'), L))}\t{int(rng.integers(1, 3))}\n")
    a, b = os.path.join(d, "a.pat.gz"), os.path.join(d, "b.pat.gz"); pat(a, 3000); pat(b, 3000)
    def once(fn, env):
        importlib.reload(PF)
        if env: os.environ[PF.CACHE_ENV] = cache
        else: os.environ.pop(PF.CACHE_ENV, None)
        PF._STATE["pat"] = fn; PF._KEY[0] = None
        v = PF.get("held_molecules", lambda: PF._held_molecules(fn, None)); return v, dict(PF._STATE)
    fresh, _ = once(a, False); first, s1 = once(a, True); second, s2 = once(a, True); other, s3 = once(b, True)
    same = pickle.dumps(fresh) == pickle.dumps(first) == pickle.dumps(second)
    ok = same and "held_molecules" in s1.get("stored", []) and "held_molecules" in s2.get("from_cache", []) and "held_molecules" not in s3.get("from_cache", [])
    os.environ.pop(PF.CACHE_ENV, None)
    return ok, dict(identical=same, first_stored=s1.get("stored"), second_from_cache=s2.get("from_cache"), other_file_from_cache=s3.get("from_cache"), files=sorted(os.listdir(cache)))
CHECKS["W_PASS_CACHE"] = W_PASS_CACHE


def W_STOP_BUNDLE():
    """2026-12-12: a sample stopped at intake (a damaged IDAT pair) exits 2 and leaves a bundle: status STOPPED, its reasons, the chain commit."""
    import tempfile, subprocess, json as _j
    d = tempfile.mkdtemp(); g, r = os.path.join(d, "x_Grn.idat"), os.path.join(d, "x_Red.idat")
    for f in (g, r): open(f, "w").write("x")
    rs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MethylPhys_Interface", "run_sample.py")
    p = subprocess.run([sys.executable, rs, "--grn", g, "--red", r, "--specimen", "whole blood", "--id", "t", "--out", os.path.join(d, "t.html")], capture_output=True, text=True, timeout=600)
    bp = os.path.join(d, "t_bundle.json"); B = _j.load(open(bp)) if os.path.exists(bp) else {}
    ok = p.returncode == 2 and B.get("status") == "STOPPED" and len(B.get("reasons") or []) >= 1 and bool((B.get("versions") or {}).get("chain_commit"))
    return ok, dict(rc=p.returncode, status=B.get("status"), reasons=[x.get("check") for x in B.get("reasons") or []], commit=(B.get("versions") or {}).get("chain_commit"))
CHECKS["W_STOP_BUNDLE"] = W_STOP_BUNDLE


def W_NO_DEV_OPTIONS():
    """2026-12-12: the one button has no development options: no option name begins --dev-, and a run given an old --dev- name stops before
    reading anything and names the new option."""
    import subprocess, re as _re
    rs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MethylPhys_Interface", "run_sample.py"); src = open(rs).read()
    n_dev = len(_re.findall(r'add_argument\("--dev-', src))
    r = subprocess.run([sys.executable, rs, "--dev-seq-beta", "x.beta", "--id", "t"], capture_output=True, text=True, timeout=120)
    ok_b = r.returncode != 0 and "--dev-seq-beta -> --seq-beta" in (r.stderr + r.stdout)
    return n_dev == 0 and ok_b, dict(dev_options=n_dev, old_name_refused=ok_b, message=(r.stderr or r.stdout).strip()[-160:])
CHECKS["W_NO_DEV_OPTIONS"] = W_NO_DEV_OPTIONS


def W_SEQ_NO_OLDREF():
    """2026-12-12 (P10-2 group E): the one button sets no older sequencing reference, and a sequenced sorted cell's Met-A is not read against one:
    it returns NOT_RUN naming the reading that scores the cell (IAM-A against the law on Atlas_IAMCell_v3, section each_cell)."""
    import importlib, types
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "MethylPhys_Interface")); RS = importlib.import_module("run_sample")
    src = open(RS.__file__).read()
    ok_a = 'a.seq_ref = "auto"' not in src and 'a.seq_level = "donors"' not in src and "a.terr_counted = True" not in src
    a = types.SimpleNamespace(_seqv=1, seq_ref=None, metaa_atlas="b cells", specimen="sorted cells")
    r = RS._metaa_atlas(a, None); ok_b = r.get("status") == "NOT_RUN" and "each_cell" in r.get("reason", "")
    return ok_a and ok_b, dict(no_defaults=ok_a, sequenced_metaa=r)
CHECKS["W_SEQ_NO_OLDREF"] = W_SEQ_NO_OLDREF


def W_NILC(seed=29, reps=40):
    """Array composition by the constrained internal linear combination (row T33, 2026-12-13): planted whole-blood-like mixtures of the 12 atlas
    templates, each site drawn from the template plus its own template and donor spread (Normal) and 0.02 technical noise. Each cell's fraction
    must come back unbiased (mean error within 2 SE over the replicates) and inside its own reported 2-sigma interval in at least 0.90 of the
    cell-replicates (k = 2 gives 0.954)."""
    import stage_toolkit as TK, pandas as pd
    D, N, CM = TK._atlas_e(None); rng = np.random.default_rng(seed); K = len(N.cells)
    base = np.array([0.01, 0.06, 0.03, 0.04, 0.08, 0.10, 0.50, 0.05, 0.04, 0.04, 0.03, 0.02][:K]); base = base / base.sum()
    err = []; cov = []
    for _ in range(reps):
        f = rng.dirichlet(base * 200)
        sd = np.sqrt((N.v * f[None, :] ** 2).sum(1) + 0.02 ** 2)
        y = pd.Series(np.clip(N.mu @ f + rng.normal(0, sd), 0, 1), index=N.sites)
        r = N.deconvolve(y); fr = np.array([r["fractions"][c] for c in N.cells]); s = np.array([r["noise_sd"][c] for c in N.cells])
        err.append(fr - f); cov.append(np.abs(fr - f) <= 2 * s)
    E = np.array(err); m = E.mean(0); se = E.std(0, ddof=1) / np.sqrt(reps)
    ok_a = bool(np.all(np.abs(m) <= 2 * se + 1e-4)); c = float(np.mean(cov)); ok_b = c >= 0.90
    return ok_a and ok_b, dict(cells=K, sites=len(N.sites), coverage=round(c, 3), worst_bias=round(float(np.max(np.abs(m))), 5),
                               worst_bias_in_se=round(float(np.max(np.abs(m) / np.maximum(se, 1e-9))), 2))
CHECKS["W_NILC"] = W_NILC




def W_EXACT_TERM(seeds=6):
    """The counter at the laboratory's term (PERCELL-FIX, 2026-12-13). W_EXACT plants held losses at q = eps (a laboratory of term 1). Here the held
    calls are planted at q = T eps with T = ATLAS_TERM_LAW, as the known-answer harness plants them, on W_EXACT's synthetic atlas (3 cells, 8,000
    CpGs, 60,000 whole molecules). Read three ways on the same molecules:
      raw        counted isolated losses over the exact expectation built from the atlas law levels (1 - eps), the chain's hold_vs_law_raw;
      reported   raw / T, the chain's hold_vs_law;
      truth      counted over the exact expectation built from the planted levels (1 - T eps): must be 1 (the expectation is exact at any q).
    Since 2026-12-13 T sits in the expectation on held calls, so raw (= reported) must equal the truth reading, 1.
    Predicted from the counting alone: raw = the ratio of the two expectations (printed as raw_predicted). Passes when truth is within 2 SE of 1
    and raw within 2 SE of raw_predicted, on the mean over seeds; the numbers decide where the known-answer offset sits."""
    import stage_law_constants as LC, stage_law_sphere as LS
    T = float(LC.ATLAS_TERM_LAW); out = []
    for seed in range(1, seeds + 1):
        rng = np.random.default_rng(seed)
        N, B = 8000, 50; nU = N // B; cells = ["cell a", "cell b", "cell c"]; sh = {"cell a": 0.6, "cell b": 0.3, "cell c": 0.1}
        Lc = (0.15, 0.35, 0.25); kap = (0.8, 0.7, 0.9); pk = ((0.7, 0.2, 0.1), (0.5, 0.15, 0.35), (0.4, 0.5, 0.1))
        cls = np.zeros((3, N), np.int64); xx = np.zeros((3, N)); lvl = np.zeros((3, N)); lvT = np.zeros((3, N)); per = np.zeros((3, N))
        for j in range(3):
            i = 0
            while i < N:
                k = int(rng.integers(1, 9)); c = int(rng.choice([1, 2, 3], p=pk[j])); x0 = rng.uniform(0.05, 0.5); cls[j, i:i + k] = c; xx[j, i:i + k] = x0; i += k
            eps = np.asarray(LC.EPS_DOMAIN(xx[j], Lc[j]), float); st = np.asarray(LC.STRAY_DOMAIN(xx[j], Lc[j], kap[j]), float); lo = rng.uniform(0.55, 0.85, N)
            lvl[j] = np.where(cls[j] == 1, 1 - eps, np.where(cls[j] == 2, st, lo)); lvT[j] = np.where(cls[j] == 1, 1 - T * eps, lvl[j])
            per[j] = np.where(cls[j] == 1, 1 - _q_of_eps(T * eps), lvl[j])
        cpg = np.arange(1, N + 1); nn = np.full((3, N), 30.0); site = (cpg, np.repeat(np.arange(nU) % 3, B).astype(np.int8))
        d = _atlas_dir(cells, {"law_level": (cpg, lvl), "cls": (cpg, cls), "m": (cpg, np.round(nn * lvl)), "n": (cpg, nn), "sites": site}, {c: {} for c in cells})
        dT = _atlas_dir(cells, {"law_level": (cpg, lvT), "cls": (cpg, cls), "m": (cpg, np.round(nn * lvT)), "n": (cpg, nn), "sites": site}, {c: {} for c in cells})
        lines = _draw_whole(rng, per, [sh[c] for c in cells], 60000)
        umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
        Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); M = LS.held_molecules(lines)
        X = LS.expect_v3(Cc, umap, sh, r=d, mols=M); rec, _ = LS.reading_v3(C, X); W = rec["whole"]
        with _lab(1.0): XT = LS.expect_v3(Cc, umap, sh, r=dT, mols=M); recT, _ = LS.reading_v3(C, XT)
        WT = recT["whole"]
        out.append(dict(raw=W["hold_vs_law_raw"], reported=W["hold_vs_law"], se=W["hold_vs_law_se"], truth=WT["hold_vs_law"], truth_se=WT["hold_vs_law_se"],
                        raw_predicted=W["held_losses_expected"] and WT["held_losses_expected"] / W["held_losses_expected"]))
    m = {k: float(np.mean([o[k] for o in out])) for k in ("raw", "reported", "truth", "raw_predicted")}
    sem = lambda k: float(np.std([o[k] for o in out], ddof=1) / np.sqrt(len(out)))
    ok_t = abs(m["truth"] - 1) <= 2 * max(sem("truth"), 1e-4); ok_r = abs(m["reported"] - 1) <= 2 * max(sem("reported"), 1e-4)   # 2026-12-13: the chain's own reading reads 1
    return ok_t and ok_r, dict(T=T, seeds=seeds, raw_mean=round(m["raw"], 5), raw_predicted=round(m["raw_predicted"], 5), raw_sem=round(sem("raw"), 5),
                               reported_mean=round(m["reported"], 5), truth_mean=round(m["truth"], 5), truth_sem=round(sem("truth"), 5),
                               reported_predicted=round(m["raw_predicted"] / T, 5), checks=dict(truth_is_1=ok_t, reading_is_1=ok_r))
CHECKS["W_EXACT_TERM"] = W_EXACT_TERM




def W_PERCELL_SEP(seeds=20):
    """Each cell by component separation (PERCELL-VISIBILITY, 2026-12-13), planted per-CpG counts. Four called cells (shares 0.55, 0.2, 0.15, 0.1),
    300,000 CpGs held by all, depth 20; each cell's domain looseness x at a CpG shares a common part with the others (correlation about 0.7, as
    neighbouring cells share domains), eps = EPS_DOMAIN(x, L_c); the laboratory's term T = ATLAS_TERM_LAW on held calls; unexplained loss
    b = 0.002 (an unnamed cell). Planted readings: (a) every cell on the law (a = 1); (b) a = (1, 1.4, 0.8, 1.2). Each seed's shares are
    perturbed by their stated standard errors (0.02) before the fit, as the Deconvolver's would be. Passes when, over the seeds, every cell's mean
    a lies within 2 SE of the mean of its planted value, each cell's 2-SE interval covers its planted value in at least 85 % of seeds, and b is
    recovered within 2 SE of the mean."""
    import stage_percell_sep as SEP, stage_law_constants as LC
    T = float(LC.ATLAS_TERM_LAW); f0 = np.array([0.55, 0.2, 0.15, 0.1]); Lc = np.array([0.08, 0.15, 0.25, 0.35]); K = 4; N = 300_000; b0 = 0.002
    res = {}
    for case, a_true in (("on_the_law", np.ones(K)), ("planted", np.array([1.0, 1.4, 0.8, 1.2]))):
        A, COV, B = [], [], []
        for sd in range(seeds):
            rng = np.random.default_rng(100 * sd + (case == "planted"))
            z0 = rng.uniform(0.05, 0.5, N); x = np.clip(0.7 * z0[:, None] + 0.3 * rng.uniform(0.05, 0.5, (N, K)), 0.02, 0.9)
            E = np.column_stack([np.asarray(LC.EPS_DOMAIN(x[:, c], Lc[c]), float) for c in range(K)])
            q = np.clip(b0 + T * E @ (f0 * a_true), 0, 1); n = rng.poisson(20, N).astype(float); u = rng.binomial(n.astype(int), q).astype(float)
            fh = np.clip(f0 + rng.normal(0, 0.02, K), 0.01, None)
            r = SEP.fit(E, n, u, fh, T, sd_f=np.full(K, 0.02))
            A.append([r["cells"][c]["A_sep"] for c in range(K)]); COV.append([abs(r["cells"][c]["A_sep"] - a_true[c]) <= 2 * r["cells"][c]["A_se"] for c in range(K)]); B.append(r["unexplained_loss"])
        A = np.array(A); COV = np.array(COV); sem = A.std(0, ddof=1) / np.sqrt(seeds)
        okm = bool(np.all(np.abs(A.mean(0) - a_true) <= 2 * sem)); okc = bool(np.all(COV.mean(0) >= 0.85))
        okb = abs(np.mean(B) - b0) <= 2 * np.std(B, ddof=1) / np.sqrt(seeds)
        res[case] = dict(planted=a_true.tolist(), mean=np.round(A.mean(0), 4).tolist(), sem=np.round(sem, 4).tolist(), coverage=np.round(COV.mean(0), 3).tolist(),
                         b_mean=round(float(np.mean(B)), 5), ok=okm and okc and okb)
    return all(v["ok"] for v in res.values()), res
CHECKS["W_PERCELL_SEP"] = W_PERCELL_SEP




def W_PERCELL_SEP_NOISE(seeds=20):
    """Noise map 1 does its job in the separated reading (PERCELL-MAPS, 2026-12-13). As W_PERCELL_SEP (four cells, 300,000 all-held CpGs, depth
    20, T on held calls, an unnamed cell's loss), with each cell's level at each CpG departing person to person: a draw from N(0, sigma2_c,i),
    sigma2 per site lognormal around 0.0015 (person sd about 0.04 on the level). Read with the person term (S2 = the planted sigma2, as noise
    map 1 gives it) and without. Passes when, with the person term: the Pearson dispersion is within 0.9 to 1.1 (the maps explain the scatter),
    every cell's mean a is within 2 SE of its planted value and each 2-SE interval covers in at least 85 % of seeds; and without it the
    dispersion exceeds 1.1 (the person term is needed)."""
    import stage_percell_sep as SEP, stage_law_constants as LC
    T = float(LC.ATLAS_TERM_LAW); f0 = np.array([0.55, 0.2, 0.15, 0.1]); Lc = np.array([0.08, 0.15, 0.25, 0.35]); K = 4; N = 300_000; b0 = 0.002
    a_true = np.array([1.0, 1.4, 0.8, 1.2]); A, COV, PH, PH0 = [], [], [], []
    for sd in range(seeds):
        rng = np.random.default_rng(500 + sd)
        z0 = rng.uniform(0.05, 0.5, N); x = np.clip(0.7 * z0[:, None] + 0.3 * rng.uniform(0.05, 0.5, (N, K)), 0.02, 0.9)
        E = np.column_stack([np.asarray(LC.EPS_DOMAIN(x[:, c], Lc[c]), float) for c in range(K)])
        S2 = 0.0015 * np.exp(rng.normal(0, 0.5, (N, K)) - 0.125)
        dev = rng.normal(0, np.sqrt(S2))                                     # each cell's person departure in level at each CpG
        q = np.clip(b0 + T * E @ (f0 * a_true) - dev @ f0, 1e-5, 0.999)       # level up = fewer losses
        n = rng.poisson(20, N).astype(float); u = rng.binomial(n.astype(int), q).astype(float)
        fh = np.clip(f0 + rng.normal(0, 0.02, K), 0.01, None)
        r = SEP.fit(E, n, u, fh, T, sd_f=np.full(K, 0.02), S2=S2); r0 = SEP.fit(E, n, u, fh, T, sd_f=np.full(K, 0.02))
        A.append([r["cells"][c]["A_sep"] for c in range(K)]); COV.append([abs(r["cells"][c]["A_sep"] - a_true[c]) <= 2 * r["cells"][c]["A_se"] for c in range(K)])
        PH.append(r["dispersion"]); PH0.append(r0["dispersion"])
    A = np.array(A); COV = np.array(COV); sem = A.std(0, ddof=1) / np.sqrt(seeds)
    ok_d = 0.9 <= np.mean(PH) <= 1.1; ok_m = bool(np.all(np.abs(A.mean(0) - a_true) <= 2 * sem)); ok_c = bool(np.all(COV.mean(0) >= 0.85)); ok_0 = np.mean(PH0) > 1.1
    return ok_d and ok_m and ok_c and ok_0, dict(planted=a_true.tolist(), mean=np.round(A.mean(0), 4).tolist(), sem=np.round(sem, 4).tolist(), coverage=np.round(COV.mean(0), 3).tolist(),
                                                 dispersion_with_person_term=round(float(np.mean(PH)), 3), dispersion_without=round(float(np.mean(PH0)), 3),
                                                 checks=dict(dispersion_near_1=ok_d, means=ok_m, coverage=ok_c, person_term_needed=ok_0))
CHECKS["W_PERCELL_SEP_NOISE"] = W_PERCELL_SEP_NOISE




def W_PERCELL_MAPS(seeds=400):
    """The atlas maps in the unique-runs per-cell reading (PERCELL-MAPS, 2026-12-13). (a) Masks (AT16): a planted unique run whose middle CpGs are
    set aside; every molecule's calls there leave the reading, the rest stay. (b) Person term (AT05): a cell's held-loss rate over 200 sites,
    depth 100, with a planted person departure per site (sigma2 0.0003, no clipping at 0): the counting error alone covers the truth well under 95 %; counting plus
    person_se covers 0.90 to 0.99. (c) Covariance along the genome (AT08): with correlation 0.5 at lag 1 (0 beyond), person_se's factor over a
    run of 200 consecutive sites equals sum_factor (1 + 2 x 0.5 x 199/200)."""
    import stage_percell_law as PL, stage_atlas_layers as AL
    # (a)
    ref = dict(run_lo=np.array([100]), run_hi=np.array([109]), cpg=np.arange(100, 110), allbare=np.array([], np.int64))
    aside = np.zeros(200, bool); aside[104:107] = True
    lines = ["chr1\t100\tCCCCCCCCCC\t1\n", "chr1\t103\tCCCC\t2\n"]
    runs, _ = PL.gather(lines, ref, aside=aside); runs0, _ = PL.gather(lines, ref)
    cols = sorted(int(c) for m in runs[0] for c in m[0]); cols0 = sorted(int(c) for m in runs0[0] for c in m[0])
    ok_a = cols == [0, 1, 2, 3, 7, 8, 9, 3] or (set(cols) == {0, 1, 2, 3, 7, 8, 9} and 4 not in cols and len(cols0) == 14)
    # (b)
    rng = np.random.default_rng(7); K = 200; s2 = np.full(K, 0.0003); q0 = 0.04; cov0 = cov1 = 0   # person sd 0.017: no clipping at 0
    for _ in range(seeds):
        q = np.clip(q0 + rng.normal(0, np.sqrt(s2)), 0, 1); n = rng.poisson(100, K); u = rng.binomial(n, q)
        rate = u.sum() / n.sum(); se_c = np.sqrt(rate * (1 - rate) / n.sum())
        sp, _f = PL.person_se(np.repeat(np.arange(K), n), np.ones(n.sum()), s2, None); se_t = np.sqrt(se_c ** 2 + sp ** 2)
        cov0 += abs(rate - q0) <= 1.96 * se_c; cov1 += abs(rate - q0) <= 1.96 * se_t
    c0, c1 = cov0 / seeds, cov1 / seeds; ok_b = c0 < 0.9 and 0.9 <= c1 <= 0.99
    # (c)
    rho = {"1": 0.5, "2": 0.0}; _, fac = PL.person_se(np.arange(K), np.ones(K), s2, rho); ok_c = abs(fac - AL.sum_factor(rho, K)) < 1e-3
    return ok_a and ok_b and ok_c, dict(masked_cols=cols, unmasked_cols=len(cols0), coverage_counting_only=round(c0, 3), coverage_with_person=round(c1, 3),
                                        covariance_factor=fac, sum_factor=round(AL.sum_factor(rho, K), 3), checks=dict(masks=ok_a, person=ok_b, covariance=ok_c))
CHECKS["W_PERCELL_MAPS"] = W_PERCELL_MAPS




def W_ID_ORDER(seed=5):
    """Identification in Planck's order, end to end on a small planted sky (ID-TOOLBOX, 2026-12-13). Eight cells on 2,400 markers (each cell
    unmethylated at its own 300, held elsewhere), held axis CpGs (law 0.955) and bare axis CpGs (law 0.013). The sample: cells 0, 1, 2 at
    0.6, 0.2, 0.1 of the cellular DNA, plus a fully unmethylated background at 0.1 of all DNA and a false-mark offset 0.005, depth 20.
    (a) the calibration line recovers b = 0.9 and a = 0.1 x 0.013 + 0.005 within 2 SE;
    (b) after the line, the call names exactly cells 0, 1, 2 and each planted share (0.667, 0.222, 0.111) lies inside its 95 % interval;
    (c) no planted cell is rejected by its own stacked evidence (z >= 2), and an absent cell's z stays below 2;
    (d) the confidence map flags at most 0.5 % of markers on this clean sample, and more than twice that when an unnamed cell (0.25 at depth 60,
        its own unmethylated markers at 300 random sites: a departure of about 0.2 there, 4 standard errors) is added; the unknown column's share
        then rises above 0. (At 0.1 and depth 20 the same departure is about 1.3 standard errors per marker, below the map's 3.89: the unknown
        column takes the cell's share, 0.109 against 0.1 planted, and no single marker is flagged.)
    (f) each planted cell's reliability by injection is at least 0.9, the read halves pass their null test, and the certificate carries the
        held-axis loss ratio.
    (g) the second method (unconstrained inverse-variance solution) agrees on each planted cell.
    (e) the banana reads the three planted cells as detected and the absent unknown cell as not detected (an upper limit).
    Without the line (the background left in), the planted shares are reported beside it."""
    import pandas as pd, stage_seq_atlas as SQ
    rng = np.random.default_rng(seed); K, per, dep = 8, 300, 20
    Mk = np.arange(1, K * per + 1); mu = np.full((K * per, K), 0.9)
    for k in range(K): mu[k * per:(k + 1) * per, k] = 0.05
    mu = np.clip(mu + rng.normal(0, 0.02, mu.shape), 0.01, 0.99); sd = np.full(mu.shape, 0.03)
    cells = [f"c{k}" for k in range(K)]; Ms = [str(x) for x in Mk]
    R = dict(cells=cells, mu=pd.DataFrame(mu, index=Ms, columns=cells), sd=pd.DataFrame(sd, index=Ms, columns=cells), spread="mean_only")
    nH, nB = 20000, 20000; H = np.arange(K * per + 1, K * per + 1 + nH); B = H[-1] + 1 + np.arange(nB); n = int(B[-1])
    f_true = np.zeros(K); f_true[:3] = [0.6, 0.2, 0.1]; beta, a0, stray = 0.1, 0.005, 0.013
    def sample(unk=0.0, depth=dep):
        lev = np.zeros(n + 2); fc = f_true / f_true.sum() * (1 - unk)
        lm = mu @ fc
        if unk:
            u = np.full(K * per, 0.9); u[rng.choice(K * per, 300, replace=False)] = 0.05; lm = lm + unk * u
        lev[Mk] = lm; lev[H] = 0.955; lev[B] = stray
        lev = (1 - beta) * lev + beta * stray; lev = a0 + (1 - a0) * lev
        calls = np.zeros(n + 2); calls[1:n + 1] = rng.poisson(depth, n); ca = rng.binomial(calls.astype(int), 0.5); cb = calls.astype(int) - ca
        pl = np.clip(lev, 0, 1); ma = rng.binomial(ca, pl); mb = rng.binomial(cb, pl)   # each read half drawn on its own (two independent halves)
        return dict(meth_a=ma.astype(float), calls_a=ca.astype(float), meth_b=mb.astype(float), calls_b=cb.astype(float), opp=np.zeros(n + 2))
    law_axis = dict(held=H, bare=B, law_held=np.full(nH, 0.955), law_bare=np.full(nB, stray))
    ucol = pd.Series(np.where((mu > 0.5).mean(1) > 0.5, 0.9, 0.05), index=Ms)
    def run(Cc, line=True):
        P = SQ.prepare_v3(Cc, Ms, law_axis=law_axis); y = SQ.apply_line(P["levels"], P["line"]) if line else P["levels"]
        d = SQ.deconvolve_called(pd.Series(y), R, P["markers"], counts=pd.Series(SQ.counts_on_line(P["counts"], P["line"]) if line else P["counts"]), boot=60, seed=seed, ucol=ucol)
        return P, d
    _hb0 = SQ.HALF_BLOCK; SQ.HALF_BLOCK = 150
    try: P, d = run(sample())
    finally: SQ.HALF_BLOCK = _hb0
    L = P["line"]
    b_true = (1 - beta) * (1 - a0); a_true = a0 + (1 - a0) * beta * stray
    ok_a = L["status"] == "OK" and abs(L["b"] - b_true) <= 2 * L["se_b"] + 1e-3 and abs(L["a"] - a_true) <= 2 * L["se_a"] + 1e-3
    tgt = f_true / f_true.sum(); inside = [d["interval_95"][cells[k]][0] - 1e-3 <= tgt[k] <= d["interval_95"][cells[k]][1] + 1e-3 for k in range(3)]
    ok_b = set(d["called"]) == {"c0", "c1", "c2"} and all(inside)
    z = d["confirmation"]["z"]; ok_c = not (set(d["confirmation"]["rejected"]) & {"c0", "c1", "c2"}) and all(z.get(c, 0) >= 2 for c in ("c0", "c1", "c2"))
    clean = d["confidence_map"]["flagged_share"]
    P2, d2 = run(sample(unk=0.25, depth=60)); dirty = d2["confidence_map"]["flagged_share"]; u2 = (d2.get("unknown_cell") or {}).get("share", 0)
    ok_d = clean <= 0.005 and dirty > 2 * max(clean, 1e-4) and u2 > 0
    bn = d["confirmation"].get("banana") or {}; bc = bn.get("cells") or {}
    ok_e = bn.get("status") == "OK" and all((bc.get(c) or {}).get("reading") == "detected" for c in ("c0", "c1", "c2")) and (bc.get("unknown cell") or {}).get("reading") == "not detected"
    rl = d["confirmation"].get("reliability_by_injection") or {}; nt = (P["record"].get("noise") or {}).get("null_test") or {}
    ok_f = all((rl.get(c) or 0) >= 0.9 for c in ("c0", "c1", "c2")) and bool(nt.get("passed")) and P["line"].get("held_axis_loss_ratio") is not None
    sm = d["confirmation"].get("second_method") or {}; ok_g = all((sm.get(c) or {}).get("agrees") for c in ("c0", "c1", "c2"))
    hv = ((d["confirmation"].get("halves") or {}).get("cells") or {}); ok_h = all((hv.get(c) or {}).get("shows_in_both") and (hv.get(c) or {}).get("agree") for c in ("c0", "c1", "c2"))
    _, d0 = run(sample(), line=False)
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g and ok_h, dict(halves=hv, second_method=sm, reliability=rl, null_test=nt, held_axis_loss_ratio=P["line"].get("held_axis_loss_ratio"), banana={k: v for k, v in list(bc.items())[:5]}, line=dict(a=L["a"], b=L["b"], se_a=L["se_a"], se_b=L["se_b"], a_true=round(a_true, 6), b_true=round(b_true, 6)),
        called=d["called"], shares={c: round(d["shares"][c], 4) for c in cells[:4]}, inside=inside, z=z, rejected=d["confirmation"]["rejected"],
        flagged_clean=clean, flagged_with_unnamed=dirty, unknown_with_unnamed=u2, called_with_unnamed=d2["called"],
        without_line=dict(called=d0["called"], shares={c: round(d0["shares"][c], 4) for c in cells[:4]}, unknown=(d0.get("unknown_cell") or {}).get("share")),
        checks=dict(line=ok_a, call=ok_b, confirmation=ok_c, confidence_map=ok_d, banana=ok_e, reliability_null_certificate=ok_f, second_method=ok_g))
CHECKS["W_ID_ORDER"] = W_ID_ORDER




def W_ID_WITNESSES():
    """Stage 6 witnesses (ID-TOOLBOX, 2026-12-13) on a planted bundle: cell X with every witness for it, cell Y (a false call) with its
    stacked birthmarks, matched filter, own unique runs and sibling markers against it, cell Z of X's lineage with mixed witnesses (one against).
    (a) X is confirmed with no witness against; (b) Y is not confirmed, its each_cell record says so and its separated score reads NOT_CONFIRMED;
    (c) Z stays confirmed (one witness against is not enough); (d) the sibling and molecule-assignment witnesses are read."""
    import stage_witnesses as WT
    o = dict(each_cell=dict(status="OK", cells={"X": dict(bare=dict(status="OK", pi=0.3, se=0.02), held=dict(status="OK", pi=0.3, se=0.03), law_fingerprint=dict(consistent_with_type=True)),
                                                 "Y": dict(bare=dict(status="OK", pi=0.001, se=0.01)), "Z": dict(bare=dict(status="OK", pi=0.1, se=0.02))},
                                separated=dict(cells={"X": dict(status="OK"), "Y": dict(status="OK"), "Z": dict(status="OK")})),
             atlas_layers=dict(identifier_stack=dict(cells={"X": dict(stacked_share_over_se=8.0), "Y": dict(stacked_share_over_se=0.4), "Z": dict(stacked_share_over_se=0.9)})),
             deconv_tools=dict(cells=[dict(cell="X", filter_share=0.3, filter_se=0.03, stack_z=9.0), dict(cell="Y", filter_share=0.0, filter_se=0.02, stack_z=0.3),
                                      dict(cell="Z", filter_share=0.1, filter_se=0.03, stack_z=3.1)]),
             fragment_channel=dict(assignment=dict(molecules=5000, cells={"X": dict(assigned_share=0.3), "Y": dict(assigned_share=0.0002), "Z": dict(assigned_share=0.1)}),
                                   siblings=dict(status="OK", pairs={"X | Z": dict(status="OK", first_fraction=0.75, first_fraction_se=0.03), "Y | Z": dict(status="OK", first_fraction=0.01, first_fraction_se=0.02)})))
    WT.witnesses(o)
    cw = o["candidate_witnesses"]; W = cw["cells"]
    ok_a = W["X"]["confirmed"] and W["X"]["against"] == 0
    ok_b = (not W["Y"]["confirmed"]) and o["each_cell"]["cells"]["Y"].get("confirmed") is False and o["each_cell"]["separated"]["cells"]["Y"]["status"] == "NOT_CONFIRMED"
    ok_c = W["Z"]["confirmed"] and W["Z"]["against"] == 1
    ok_d = "sibling_markers" in W["X"]["witnesses"] and "molecules_assigned" in W["Y"]["witnesses"]
    return ok_a and ok_b and ok_c and ok_d, dict(witnesses=W, not_confirmed=cw["not_confirmed"], checks=dict(confirmed=ok_a, false_call=ok_b, one_against=ok_c, read=ok_d))
CHECKS["W_ID_WITNESSES"] = W_ID_WITNESSES




def W_ID_COMPARE():
    """The side-by-side table (2026-12-14) on a planted record: cell X read alike by every tool (all agree), cell Y whose birthmark stack
    disagrees, cell Z named only by its birthmarks (it gets a row, not called). Each reading is taken from its own section."""
    import stage_compare as SC
    o = dict(cell_shares=dict(cells=[dict(cell="X", share=0.5, interval_95=[0.46, 0.54]), dict(cell="Y", share=0.04, interval_95=[0.02, 0.06]), dict(cell="Z", share=0.0, interval_95=[0, 0])],
                              cells_called=["X", "Y"], confirmation=dict(second_method=dict(X=dict(share=0.49, se=0.02), Y=dict(share=0.035, se=0.01)), z=dict(X=30, Y=6),
                              banana=dict(cells=dict(X=dict(reading="detected", mean=0.5, interval_95=[0.47, 0.53]), Y=dict(reading="detected", mean=0.04, interval_95=[0.02, 0.06]))))),
             atlas_layers=dict(identifier_stack=dict(cells=dict(X=dict(stacked_share=0.51, stacked_share_se=0.01, stacked_share_over_se=51), Y=dict(stacked_share=-0.03, stacked_share_se=0.002, stacked_share_over_se=-15),
                                                                Z=dict(stacked_share=0.05, stacked_share_se=0.01, stacked_share_over_se=5)))),
             deconv_tools=dict(cells=[dict(cell="X", share=0.5, se=0.02, filter_share=0.52, filter_se=0.03)], read_origin=dict(cells=dict(X=dict(read_share=0.5, read_share_se=0.02)))))
    R = {r["cell"]: r for r in SC.table(o)["cells"]}
    ok = set(R) == {"X", "Y", "Z"} and R["X"]["agreement"]["agree"] == R["X"]["agreement"]["made"] == 6 and "birthmarks" in R["Y"]["agreement"]["disagree"] and not R["Z"]["called"]
    return ok, {k: v["agreement"] for k, v in R.items()}
CHECKS["W_ID_COMPARE"] = W_ID_COMPARE




def W_WHERE_COMPARE():
    """The where table (2026-12-14) on a planted record, every place source: place 1 flagged by the Locator (gain), the Globe (right), a region
    family and a confidence-map marker (four readings, first); place 2 by the Locator only; place 3 by an unmethylated run only; one marker
    that cannot be placed is listed with its reason. (b) run_places calls a planted run with ten times the stray marks and not its neighbours.
    (c) the real gene library names chr17:42295862-42296000 as the UBTF promoter island."""
    import stage_compare as SC, stage_atlas_layers as AL, stage_where as SW
    pl = lambda u, st, en, z: dict(unit=u, chr="chr1", start=st, end=en, kind="island", nearest_gene_refseq="G" + str(u), z=z, times_expected=3.0, q=1e-6)
    lib = {1: pl(1, 100, 200, 0), 2: pl(2, 1000, 1100, 0), 3: pl(3, 5000, 5100, 0)}
    o = dict(where=dict(gain=dict(places=[pl(1, 100, 200, 5.0), pl(2, 1000, 1100, 9.0)])), cell_shares=dict(confidence_map=dict(flagged_markers=["7", "8"])),
             globe=dict(places=[dict(unit=1, direction="right", side="held", z=6.0)]),
             where_regions=dict(families=dict(default=dict(clock_sites=dict(places=[dict(group=0, units=[1], times_expected=2.0, z=4.0, q=0.01)])))),
             atlas_layers=dict(bare_runs=dict(places=[dict(chr="chr1", start=5010, end=5050, times_expected=4.0, z=7.0)])))
    nm = lambda fl: {7: dict(lib[1], pos=150, distance_bp=0), 8: dict(chr="chr1", reason="no positions file")}
    nu = lambda us: {int(u): lib[int(u)] for u in us if int(u) in lib}
    npos = lambda items: {k: dict(lib[3], distance_bp=0) for k in items}
    R = SC.where_table(o, name=nm, name_units=nu, name_pos=npos); P = R["places"]
    ok_a = P[0]["unit"] == 1 and P[0]["readings"] == 4 and {x["unit"] for x in P} == {1, 2, 3} and len(R["unplaced"]) == 1 and R["places_flagged_by_two_or_more"] == 1
    RP = [("chr1", 10 * k, 10 * k + 9, k, k + 3, (50.0 if k == 5 else 5.0), 400.0, 4.0) for k in range(40)]
    rp = AL.run_places(RP); ok_b = [x["cpg_first"] for x in rp["places"]] == [5]
    try: v = SW.name_positions({0: ("chr17", 42295862, 42296000)})[0]; ok_c = v.get("nearest_gene_refseq") == "UBTF" and v.get("distance_bp") == 0
    except Exception as e: v = dict(error=str(e)[:120]); ok_c = False
    return ok_a and ok_b and ok_c, dict(order=[(x["unit"], x["readings"]) for x in P], runs_called=[x["cpg_first"] for x in rp["places"]], gene=v.get("nearest_gene_refseq"), checks=dict(table=ok_a, runs=ok_b, library=ok_c))
CHECKS["W_WHERE_COMPARE"] = W_WHERE_COMPARE




def W_ID_FAMILIES(seed=21):
    """The evidence families (2026-12-14). (a) The Sphere's with-and-without test on 30,000 planted pixels: cells A, B, C at 0.6, 0.3, 0.1 of
    the sample, each with its own levels; the law's expected point is built with A, B, C and a false cell F at 0.02. Removing A, B or C raises
    the angle (z >= 2); removing F does not (z < 2); pixels holding the call's markers are excluded. (b) The restore balance: a cell's held
    molecules on the law support it; at three times the law's loss, or with no share of the molecules, they do not. (c) The family rule:
    family 1 alone is not enough; family 1 with one independent witness for and none against confirms; two against one does not."""
    import stage_id_families as F
    rng = np.random.default_rng(seed); nU = 30000
    lv = np.clip(rng.beta(0.6, 0.6, (nU, 4)), 0.01, 0.99)
    wt = np.array([0.6, 0.3, 0.1, 0.0]); n = rng.poisson(30, nU).astype(float); m = rng.binomial(n.astype(int), lv @ wt).astype(float)
    ma = rng.binomial(m.astype(int), 0.5).astype(float); na = rng.binomial(n.astype(int), 0.5).astype(float); ma = np.minimum(ma, na)
    Cc = dict(meth_a=ma, calls_a=na, meth_b=m - ma, calls_b=n - na)
    wx = np.array([0.6, 0.3, 0.08, 0.02]); X = dict(status="OK", e_cell=lv.astype(np.float32), e_cells=["A", "B", "C", "F"], e_weights=list(wx))
    sp = F.sphere_witness(Cc, X, exclude_units=list(range(0, 500)))
    ok_a = sp.get("status") == "OK" and all(sp["cells"][c]["supports"] for c in "ABC") and not sp["cells"]["F"]["supports"] and sp["pixels"] <= nU - 500
    import stage_law_constants as LC
    ll = float(LC.EPS_LAW); base = dict(status="OK", loss_law=ll, se=0.002, pi=0.2, molecules=3000)
    b1 = F.balance_witness(dict(base, loss_cell=ll)); b2 = F.balance_witness(dict(base, loss_cell=3 * ll)); b3 = F.balance_witness(dict(base, loss_cell=ll, pi=0.0))
    ok_b = b1["supports"] and not b2["supports"] and not b3["supports"]
    v1 = F.verdict(dict(second_method_gls=True), True); v2 = F.verdict(dict(second_method_gls=True, marker_halves=True), True)
    v3 = F.verdict(dict(marker_halves=True, birthmarks_stacked=False, sphere_with_without=False), True); v4 = F.verdict(dict(marker_halves=True), False)
    ok_c = (not v1["confirmed"]) and v2["confirmed"] and (not v3["confirmed"]) and (not v4["confirmed"])
    return ok_a and ok_b and ok_c, dict(sphere={c: (v["z"], v["supports"]) for c, v in (sp.get("cells") or {}).items()}, balance=[b1["supports"], b2["supports"], b3["supports"]],
                                        rule=[v1["confirmed"], v2["confirmed"], v3["confirmed"], v4["confirmed"]], checks=dict(sphere=ok_a, balance=ok_b, rule=ok_c))
CHECKS["W_ID_FAMILIES"] = W_ID_FAMILIES




def W_ARRAY_ID(seed=9):
    """Identification in Planck's order on an array (2026-12-14), on a planted array atlas: 8 cells, 2,400 marker probes (each cell unmethylated
    at its own 300), 300 of them on chrX. The sample: cells 0, 1, 2 at 0.6, 0.3, 0.1, probe noise SD 0.03.
    (a) the chrX probes are set aside before the call; (b) exactly cells 0, 1, 2 are called with every planted share inside its 95 % interval;
    (c) each called cell shows in both marker halves and the halves agree; (d) the array witness rule confirms the three planted cells from the
    halves and the second method, and records that molecule witnesses do not exist on arrays; (e) a false cell planted into the called list
    with nothing behind it is not confirmed."""
    import pandas as pd, stage_array_identify as AI, stage_array_law as AW, stage_witnesses as WT
    rng = np.random.default_rng(seed); K, per = 8, 300; M = [f"cg{k:07d}" for k in range(K * per)]
    mu = np.full((K * per, K), 0.9)
    for k in range(K): mu[k * per:(k + 1) * per, k] = 0.05
    mu = np.clip(mu + rng.normal(0, 0.02, mu.shape), 0.01, 0.99); cells = [f"c{k}" for k in range(K)]
    R = dict(cells=cells, mu=pd.DataFrame(mu, index=M, columns=cells), sd=pd.DataFrame(np.full(mu.shape, 0.03), index=M, columns=cells), spread="mean_only", lab_sd=0.02)
    chrom = np.array(["chr1"] * len(M)); chrom[rng.choice(len(M), 300, replace=False)] = "chrX"
    _sc, _key = AW.site_chromosomes, AI._key
    AW.site_chromosomes = lambda ids: np.array([chrom[M.index(x)] for x in ids])
    AI._key = lambda: pd.Series(np.arange(len(M)) * 400 + 1, index=M)   # 400 CpG numbers apart: alternate halves every 25 probes
    try:
        f = np.zeros(K); f[:3] = [0.6, 0.3, 0.1]
        beta = pd.Series(np.clip(mu @ f + rng.normal(0, 0.03, len(M)), 0, 1), index=M)
        d = AI.identify(beta, R, M, boot=60, seed=seed)
    finally: AW.site_chromosomes, AI._key = _sc, _key
    ok_a = d["array"]["masks"]["set_aside_markers"] == 300 and not any(chrom[M.index(x)] == "chrX" for x in d["marker_ids"])
    ins = [d["interval_95"][c][0] - 1e-3 <= f[k] <= d["interval_95"][c][1] + 1e-3 for k, c in enumerate(cells[:3])]
    ok_b = set(d["called"]) == {"c0", "c1", "c2"} and all(ins)
    hv = d["confirmation"]["halves"]["cells"]; ok_c = all(hv[c]["shows_in_both"] and hv[c]["agree"] for c in ("c0", "c1", "c2"))
    o = dict(cell_shares=dict(cells_called=list(d["called"]) + ["c7"], confirmation=d["confirmation"], cells=[dict(cell=c, share=d["shares"][c]) for c in cells]))
    o["cell_shares"]["confirmation"]["halves"]["cells"]["c7"] = dict(shows_in_both=False, agree=True)
    WT.witnesses_array(o); W = o["candidate_witnesses"]
    ok_d = all(W["cells"][c]["confirmed"] for c in ("c0", "c1", "c2")) and "molecule witnesses" in W["not_on_arrays"]
    ok_e = not W["cells"]["c7"]["confirmed"]
    return ok_a and ok_b and ok_c and ok_d and ok_e, dict(called=d["called"], shares={c: round(d["shares"][c], 4) for c in cells[:4]}, inside=ins, halves={c: hv[c] for c in ("c0", "c1", "c2")},
        confirmed={c: W["cells"][c]["confirmed"] for c in W["cells"]}, reasons={c: W["cells"][c]["reason"] for c in W["cells"] if not W["cells"][c]["confirmed"]},
        checks=dict(masks=ok_a, call=ok_b, halves=ok_c, confirm=ok_d, false_cell=ok_e))
CHECKS["W_ARRAY_ID"] = W_ARRAY_ID




def W_ARRAY_FORWARD(seeds=10):
    """ARR-FORWARD on the W_ARRAY_LAWTEST plants (2026-12-14). The response fitted forward on even chromosomes (array level from the law's level,
    classed sites, every cell pooled), the odd chromosomes' mean of (array level - g(law level)) read per side. Reports, for both forms:
    (f) line and curve plants: mean over seeds within 2 SEM of 0 (the bar (f) of W_ARRAY_LAWTEST as written, on this route);
    (c) held shift -0.03 on odd chromosomes only: the held reading's mean;
    (s) held shift -0.03 on EVERY chromosome (fit included): the share of the shift the reading keeps (1 = all seen, 0 = absorbed by the fit).
    PASS requires (f) and (c) for at least one form; (s) is reported, not judged (it says whether the route can test the law or only calibrate)."""
    import stage_array_law as AW
    def run(S, form):
        ev = S["even"]; L0, A0, L1, A1, C1 = [], [], [], [], []
        for v in S["cells"].values():
            m = v["cls"] > 0; L0.append(v["level"][ev & m]); A0.append(v["mu"][ev & m]); L1.append(v["level"][~ev & m]); A1.append(v["mu"][~ev & m]); C1.append(v["cls"][~ev & m])
        g, _ = AW.fit_forward(np.concatenate(L0), np.concatenate(A0), form)
        l1, a1, c1 = np.concatenate(L1), np.concatenate(A1), np.concatenate(C1); r = a1 - g(l1)
        return float(r[c1 == 1].mean()), float(r[c1 == 2].mean())
    out = {}
    for form in ("logit", "iso"):
        rec = {}
        for nm, base, kw in (("line", 1000, dict()), ("curve", 4000, dict(form="curve")), ("shift_odd", 2000, dict(held_shift=-0.03))):
            H, U = zip(*[run(_WLT_synth(base + s, **kw), form) for s in range(seeds)])
            rec[nm] = dict(held=round(float(np.mean(H)), 5), held_sem=round(float(np.std(H, ddof=1) / np.sqrt(seeds)), 5), unmeth=round(float(np.mean(U)), 5), unmeth_sem=round(float(np.std(U, ddof=1) / np.sqrt(seeds)), 5))
        ks = []
        for s_ in range(seeds):
            S = _WLT_synth(5000 + s_)
            for v in S["cells"].values(): v["mu"] = v["mu"] + np.where(v["cls"] == 1, -0.03, 0.0)
            ks.append(run(S, form)[0] / -0.03)
        rec["shift_everywhere_kept"] = round(float(np.mean(ks)), 3)
        f_ok = all(abs(rec[k]["held"]) <= 2 * rec[k]["held_sem"] + 1e-4 and abs(rec[k]["unmeth"]) <= 2 * rec[k]["unmeth_sem"] + 1e-4 for k in ("line", "curve"))
        c_ok = abs(rec["shift_odd"]["held"] - (-0.03)) <= 2 * rec["shift_odd"]["held_sem"] + 2e-3
        rec["checks"] = dict(f=f_ok, c=c_ok); out[form] = rec
    return any(r["checks"]["f"] and r["checks"]["c"] for r in out.values()), out
CHECKS["W_ARRAY_FORWARD"] = W_ARRAY_FORWARD




def W_FRAG_PLACES(seed=13):
    """Fragment places and the footprint witness (2026-12-14), on planted fragments over 3 chromosomes of 20 Mb at about 30x (plasma-like depth). Three cells' unique
    unmethylated runs (400 each): A at share 0.7 and B at 0.3 leave coverage dips of share x 0.8 at their runs; C is absent (no dip) but sits
    in the called list at 0.2. Three of the twelve 5 Mb bins carry 30 % more short fragments.
    (a) footprint places (1 Mb blocks of a cell's runs): C's blocks within the 5 % false-call rate of its tested blocks, and A's call rate above
        three times that rate (single blocks hold a few runs at plasma depth: a locator of limited power, reported as A's called share; the
        per-cell witness pools every run); (b) size places: the three planted bins called,
    direction 'shorter', at most one other bin; (c) the witness: calibrated on A; A and B support; C is against, and C (one independent witness
    for, one against before) is no longer confirmed after it; (d) the where table lists footprint and size places through the naming function."""
    import stage_fragments as SF, stage_witnesses as WT, stage_compare as CM
    rng = np.random.default_rng(seed); chroms = ["chr1", "chr2", "chr3"]; Lc = 20_000_000; dens = 0.18   # about 30x (plasma-like depth)
    sites = {c: {} for c in "ABC"}; dip = {"A": 0.7 * 0.8, "B": 0.3 * 0.8, "C": 0.0}
    fr = {}; short_bins = {("chr1", 1), ("chr2", 3), ("chr3", 0)}
    for ch in chroms:
        mids = rng.uniform(0, Lc, int(Lc * dens)).astype(np.int64); keep = np.ones(len(mids), bool)
        for cell in "ABC":
            cen = np.sort(rng.integers(1_000_000, Lc - 1_000_000, 400 // len(chroms) + 1)); sites[cell][ch] = cen
            if dip[cell] > 0:
                j = np.searchsorted(cen, mids); near = np.zeros(len(mids), bool)
                for jj in (j - 1, np.minimum(j, len(cen) - 1)):
                    near |= np.abs(mids - cen[np.clip(jj, 0, len(cen) - 1)]) <= SF.CENTRE_BP
                keep &= ~(near & (rng.random(len(mids)) < dip[cell]))
        mids = mids[keep]; b = mids // SF.DELFI_BIN_BP
        p_short = np.where(np.isin(b, [k for c_, k in short_bins if c_ == ch]), 0.45 * 1.3, 0.45)
        is_short = rng.random(len(mids)) < p_short
        l = np.where(is_short, rng.integers(SF.SHORT_BP[0], SF.SHORT_BP[1] + 1, len(mids)), rng.integers(SF.LONG_BP[0], SF.LONG_BP[1] + 1, len(mids)))
        fr[ch] = (mids - l // 2, l)
    F2 = SF.footprint(fr, sites); F1 = SF.size_profile(fr); P2 = F2["places"]; P1 = F1["places"]
    byc = P2.get("by_cell") or {}; tb = P2.get("tested_by_cell") or {}; ok_a = P2["status"] == "OK" and byc.get("C", 0) <= max(1, 0.05 * tb.get("C", 0)) and byc.get("A", 0) > 0.15 * tb.get("A", 1)
    got = {(x["chr"], x["start"] // SF.DELFI_BIN_BP) for x in P1.get("places") or []}
    ok_b = short_bins <= got and len(got - short_bins) <= 1 and all(x["direction"].startswith("shorter") for x in P1["places"] if (x["chr"], x["start"] // SF.DELFI_BIN_BP) in short_bins)
    W = {"A": dict(witnesses=dict(marker_halves=True), confirmed=True), "B": dict(witnesses=dict(marker_halves=True), confirmed=True),
         "C": dict(witnesses=dict(marker_halves=True, sphere_with_without=False), confirmed=True)}
    o = dict(candidate_witnesses=dict(cells=W, not_confirmed=[]), fragment_channel=dict(F1=F1, F2=F2),
             cell_shares=dict(cells=[dict(cell="A", share=0.7), dict(cell="B", share=0.3), dict(cell="C", share=0.2)]))
    WT.add_footprint(o); fp = o["candidate_witnesses"]["footprint"]
    ok_c = fp.get("calibrated_on") == "A" and fp["cells"]["A"]["supports"] and fp["cells"]["B"]["supports"] and fp["cells"]["C"]["against"] and not W["C"]["confirmed"] and W["A"]["confirmed"]
    fake = lambda spans: {k: dict(chr=v[0], unit=f"{v[0]}:{v[1] // 1000}", start=v[1], end=v[2], genes="G") for k, v in spans.items()}
    T = CM.where_table(o, name=lambda m: {}, name_units=lambda u: {}, name_pos=fake)
    srcs = {s for r in (T.get("places") or T.get("rows") or []) for s in r.get("flagged_by", {})}
    ok_d = any(s.startswith("nucleosome footprint") for s in srcs) and "fragment size" in srcs
    return ok_a and ok_b and ok_c and ok_d, dict(footprint_called=P2.get("called"), by_cell=byc, tested_by_cell=tb, size_called=sorted(got), witness=fp["cells"], full_dip=fp.get("full_dip"),
                                                 C_confirmed=W["C"]["confirmed"], where_sources=sorted(srcs)[:6], checks=dict(footprint_places=ok_a, size_places=ok_b, witness=ok_c, where=ok_d))
CHECKS["W_FRAG_PLACES"] = W_FRAG_PLACES




def W_ID_NEEDED(seed=7):
    """The needed-share test and the refit (ID-CONFIRM-STRICT, 2026-12-14), on planted molecule counts.
    A sample holds cells A (0.60) and B (0.30) and an unnamed tissue U (0.10); the call names A, B and a lookalike L at 0.03 standing in for U.
    At each named cell's own unmethylated runs (every other atlas cell methylated) unmethylated molecules come only from that cell (and from U
    where U shares the run; here it does not), so the molecule share there estimates the cell's true share.
    (a) A and B pass (z >= -2); (b) L fails (its runs carry 0.000-0.005, far below 0.03); (c) fewer than 30 molecules: not assessable (None);
    (d) drop_cells removes L's column from every table of the reference and keeps the markers."""
    import pandas as pd, stage_witnesses as W, stage_seq_atlas as SQ
    rng = np.random.default_rng(seed); phi = 2.0
    def row(true_share, n):
        k = rng.binomial(n, true_share); return dict(bare=dict(status="OK", pi=k / n, molecules=n))
    sh = dict(A=dict(share=0.62, interval_95=[0.57, 0.67]), B=dict(share=0.29, interval_95=[0.25, 0.33]), L=dict(share=0.03, interval_95=[0.012, 0.048]))
    rA = W.needed(row(0.60, 20000), sh["A"]); rB = W.needed(row(0.30, 8000), sh["B"]); rL = W.needed(row(0.002, 15000), sh["L"])
    rS = W.needed(dict(bare=dict(status="OK", pi=0.0, molecules=12)), sh["L"])
    ok_a = rA["needed"] and rB["needed"]; ok_b = not rL["needed"]; ok_c = rS is None
    R = dict(cells=["A", "B", "L"], mu=pd.DataFrame(np.ones((5, 3)), columns=["A", "B", "L"]), sd=pd.DataFrame(np.ones((5, 3)), columns=["A", "B", "L"]), spread="mean_only")
    R2, M2 = SQ.drop_cells((R, list("12345")), ["L"])
    ok_d = list(R2["cells"]) == ["A", "B"] and list(R2["mu"].columns) == ["A", "B"] and list(R2["sd"].columns) == ["A", "B"] and M2 == list("12345") and R2["spread"] == "mean_only"
    return ok_a and ok_b and ok_c and ok_d, dict(A=rA, B=rB, L=rL, too_few=rS, drop=dict(cells=list(R2["cells"]), mu=list(R2["mu"].columns)), checks=dict(true_cells=ok_a, lookalike=ok_b, not_assessable=ok_c, drop=ok_d))
CHECKS["W_ID_NEEDED"] = W_ID_NEEDED




def W_REPORT_PLACES(seed=11):
    """The per-sample report (REPORT-SAMPLE-MODE, 2026-12-14). A small bundle with planted readings: (a) every result of report_catalog.json has
    a place (an entry, not assessed with its reason, or the other route) and the build refuses otherwise; (b) a maintenance reading planted at 1.00
    with SE 0.011 reads inside its operating range, 2 sqrt(u^2 + W^2) with W = SD_PERSON_LN_HELD; (c) one planted at 1.30 reads as an exceedance
    right of 1; (d) the band against the same person's earlier sample (K = 1) is wider than the band against the law (the person's sixth cancels,
    each sample keeps its five sixths); (e) a per-cell field resolves under every cell's name."""
    import os, tempfile, sys, math
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "MethylPhys_Interface"))
    import report_hb as RH, stage_law_constants as L
    B = dict(sample_id="planted", law_sphere=dict(whole=dict(hold_vs_law=1.0, hold_vs_law_se=0.011)),
             maintenance=dict(maintenance_error_rate=1.30, maintenance_error_rate_se=0.011),
             each_cell=dict(cells={"c1": dict(held=dict(A_cell=1.0, A_se=0.02)), "c2": dict(held=dict(A_cell=0.9, A_se=0.03))}))
    d = tempfile.mkdtemp(); f = os.path.join(d, "planted_bundle.json"); json.dump(B, open(f, "w"))
    r = RH.render(f, os.path.join(d, "r.html")); h = open(os.path.join(d, "r.html")).read()
    n = len(json.load(open(os.path.join(os.path.dirname(RH.__file__), "report_catalog.json")))["results"])
    ok_a = r["entries"] == n
    (a1, b1), (a2, b2), u = RH.bands(1.0, 0.011, L.SD_PERSON_LN_HELD)
    ok_b = a1 <= 1.0 <= b1 and abs(math.log(b1) - 2 * math.sqrt(0.011 ** 2 + L.SD_PERSON_LN_HELD ** 2)) < 1e-9
    (c1, d1), _x, _u = RH.bands(1.30, 0.011, L.SD_PERSON_LN_HELD); ok_c = 1.30 > d1 and "exceedance, right of 1" in h
    ok_d = (b2 - a2) > (b1 - a1)
    x = RH.resolve(RH._merge(B), "each_cell.cells.held"); ok_e = isinstance(x, dict) and set(x) == {"c1", "c2"}
    return ok_a and ok_b and ok_c and ok_d and ok_e, dict(entries=r["entries"], catalog=n, band_law=[round(a1, 4), round(b1, 4)], band_same_person=[round(a2, 4), round(b2, 4)],
                                                        checks=dict(places=ok_a, inside=ok_b, exceedance=ok_c, sixth=ok_d, per_cell=ok_e))
CHECKS["W_REPORT_PLACES"] = W_REPORT_PLACES



def W_ARRAY_NEEDED_RELATIVE(seed=3):
    """The array needed-share test with close relatives (2026-12-14). Four atlas cells on 6,000 probes; c1 is c0's relative with no probe of its
    own (its unmethylated probes are half of c0's). (a) Sample c0 0.6 + c2 0.4, called with a false c1 at 0.10 and a false c3 at 0.05: c1 and c3
    read near 0 at their probes and are not needed; c0 and c2 are needed. (b) Sample c0 0.4 + c1 0.2 + c2 0.4: c1 reads its share (within
    0.03) and is needed. The probes for a cell with no probe of its own are those where its level differs from the other called cells' level by
    at least NEEDED_CONTRAST, either way."""
    import pandas as pd, stage_array_identify as SAI, stage_metaa_atlas as SA
    rng = np.random.default_rng(seed); P = 6000; idx = [f"cg{i}" for i in range(P)]
    mu = np.full((P, 4), 0.85); mu[:600, 0] = 0.05; mu[1000:1600, 2] = 0.05; mu[2000:2600, 3] = 0.05
    mu[:, 1] = mu[:, 0]; mu[:300, 1] = 0.85
    M = pd.DataFrame(mu, index=idx, columns=["c0", "c1", "c2", "c3"]); orig = SA._col; SA._col = lambda kind, c: M[c]
    try:
        y = 0.6 * mu[:, 0] + 0.4 * mu[:, 2]; b = pd.Series(np.clip(0.01 + 0.97 * y + rng.normal(0, 0.02, P), 0, 1), index=idx)
        R = SAI.array_needed(b, {"c0": 0.50, "c1": 0.10, "c2": 0.35, "c3": 0.05}, list(M.columns), {"c0": [0.45, 0.55], "c1": [0.07, 0.13], "c2": [0.31, 0.39], "c3": [0.03, 0.07]})
        y2 = 0.4 * mu[:, 0] + 0.2 * mu[:, 1] + 0.4 * mu[:, 2]; b2 = pd.Series(np.clip(0.01 + 0.97 * y2 + rng.normal(0, 0.02, P), 0, 1), index=idx)
        R2 = SAI.array_needed(b2, {"c0": 0.40, "c1": 0.20, "c2": 0.40}, list(M.columns), {"c0": [0.35, 0.45], "c1": [0.16, 0.24], "c2": [0.36, 0.44]})
    finally: SA._col = orig
    C, C2 = R["cells"], R2["cells"]
    ok_a = set(R["refit_without"]) == {"c1", "c3"} and C["c0"]["needed"] and C["c2"]["needed"]
    ok_b = C2["c1"].get("needed") is True and abs(C2["c1"]["share_at_own_probes"] - 0.2) <= 0.03
    return ok_a and ok_b, dict(absent={k: (v.get("share_at_own_probes"), v.get("needed"), v.get("basis")) for k, v in C.items()},
                               present_c1=(C2["c1"].get("share_at_own_probes"), C2["c1"].get("needed"), C2["c1"].get("basis")), checks=dict(absent=ok_a, present=ok_b))
CHECKS["W_ARRAY_NEEDED_RELATIVE"] = W_ARRAY_NEEDED_RELATIVE



def W_ARRAY_LINE(seed=4):
    """The array's calibration line before the call (2026-12-14). Planted array atlas: 8 cells on 2,400 marker probes (each cell unmethylated at
    its own 300), cell 7 a progenitor-like column held at 0.55 on every marker, plus 400 probes every cell holds (0.92) and 400 every cell keeps
    unmethylated (0.04). The array reads 0.06 + 0.85 x the true level (a platform offset and gain), noise SD 0.03; cells 0, 1, 2 at 0.6, 0.3, 0.1.
    (a) the line recovers g within 5 % and puts the fixed probes on the atlas levels; (b) with it, exactly cells 0, 1, 2 are called, each planted
    share inside its 95 % interval; (c) the progenitor-like column is not called; without the line it takes a share (reported beside)."""
    import pandas as pd, stage_array_identify as AI, stage_array_law as AW, stage_metaa_atlas as SA
    rng = np.random.default_rng(seed); K, per = 8, 300; nf = 400
    M = [f"cg{k:07d}" for k in range(K * per + 2 * nf)]
    mu = np.full((K * per, K), 0.9)
    for k in range(K - 1): mu[k * per:(k + 1) * per, k] = 0.05
    mu[:, K - 1] = 0.55; mu[(K - 1) * per:, :K - 1] = 0.9
    mu = np.clip(mu + rng.normal(0, 0.02, mu.shape), 0.01, 0.99)
    fix = np.vstack([np.full((nf, K), 0.92), np.full((nf, K), 0.04)]) + rng.normal(0, 0.01, (2 * nf, K)); mu_all = np.vstack([mu, fix])
    cells = [f"c{k}" for k in range(K)]
    MUdf = pd.DataFrame(mu_all, index=M, columns=cells)
    markers = M[:K * per]
    R = dict(cells=cells, mu=MUdf.loc[markers], sd=pd.DataFrame(np.full((len(markers), K), 0.03), index=markers, columns=cells), spread="mean_only", lab_sd=0.02)
    f = np.zeros(K); f[:3] = [0.6, 0.3, 0.1]
    beta = pd.Series(np.clip(0.06 + 0.85 * (mu_all @ f) + rng.normal(0, 0.03, len(M)), 0, 1), index=M)
    _sc, _key, _col = AW.site_chromosomes, AI._key, SA._col
    AW.site_chromosomes = lambda ids: np.array(["chr1"] * len(ids)); AI._key = lambda: pd.Series(np.arange(len(M)) * 400 + 1, index=M)
    SA._col = lambda kind, c: MUdf[c]
    try:
        d = AI.identify(beta, R, markers, boot=60, seed=seed)
        SA._col = lambda kind, c: (_ for _ in ()).throw(KeyError("no atlas"))   # the same call without the line
        d0 = AI.identify(beta, R, markers, boot=60, seed=seed)
    finally: AW.site_chromosomes, AI._key, SA._col = _sc, _key, _col
    L = d["array"]["calibration_line"]
    ok_a = L.get("status") == "OK" and abs(L["g"] - 1 / 0.85) / (1 / 0.85) < 0.05
    ins = [d["interval_95"][c][0] - 1e-3 <= f[k] <= d["interval_95"][c][1] + 1e-3 for k, c in enumerate(cells[:3])]
    ok_b = set(d["called"]) == {"c0", "c1", "c2"} and all(ins)
    ok_c = "c7" not in d["called"]
    return ok_a and ok_b and ok_c, dict(line=L, called=d["called"], shares={c: round(d["shares"][c], 4) for c in cells}, inside=ins,
                                        without_line=dict(called=d0["called"], c7=round(d0["shares"]["c7"], 4), line=d0["array"]["calibration_line"].get("status")),
                                        checks=dict(line=ok_a, call=ok_b, progenitor=ok_c))
CHECKS["W_ARRAY_LINE"] = W_ARRAY_LINE



def W_NEEDED_READABILITY():
    """The needed decision on sequencing (2026-12-14): present against stand-in, stage_witnesses.present_or_standin. (a) A present cell whose
    readability at its own runs is 0.68 (share 0.25, SE 0.03; molecule share 0.17, counting SE 0.01): needed; the earlier share test (2 SE below)
    would have removed it. (b) The same at 8 % (0.081, SE 0.01; 0.054, SE 0.008): needed. (c) A stand-in (share 0.038, SE 0.012; molecule share
    0.0019, SE 0.0005): not needed. (d) A present cell at readability 1 (0.52, SE 0.03; 0.51, SE 0.004): needed."""
    import stage_witnesses as WT
    a = WT.present_or_standin(0.17, 0.01, 0.25, 0.03); b = WT.present_or_standin(0.054, 0.008, 0.081, 0.01)
    c_ = WT.present_or_standin(0.0019, 0.0005, 0.038, 0.012); d = WT.present_or_standin(0.51, 0.004, 0.52, 0.03)
    old_a = (0.17 - 0.25) / (0.03 ** 2 + 0.01 ** 2) ** 0.5 >= -2
    ok = a["needed"] and b["needed"] and not c_["needed"] and d["needed"]
    return ok, dict(present_068=a, present_8pct=b, standin=c_, present_1=d, earlier_rule_keeps_present_068=bool(old_a))
CHECKS["W_NEEDED_READABILITY"] = W_NEEDED_READABILITY



def W_SEP_PHI(seed=6):
    """The separated score judged against the sample's own measured noise (2026-12-14). Three cells, 40,000 CpGs every called cell holds, about 20
    calls each, the losses drawn with copy overdispersion phi = 1.5 (beta-binomial, as copies make them). (a) Every writer named, phi_ref = 1.5
    (as the read halves give): every cell OK, each A within 2 SE of its planted 1; the earlier limit (counting alone) flags them all, reported
    beside. (b) A fourth writer at 0.25 left out of the shares, its losses at its own sites: MODEL_INCOMPLETE."""
    import stage_percell_sep as PS
    rng = np.random.default_rng(seed); N, K = 40000, 3; T = 1.0
    E = np.clip(rng.gamma(2.0, 0.02, (N, K)), 0.002, 0.4); n = rng.poisson(20, N).clip(4, None); f = np.array([0.5, 0.3, 0.2]); phi = 1.5
    def draw(q):
        rho = (phi - 1) / np.maximum(n - 1, 1); a_ = q * (1 - rho) / rho; b_ = (1 - q) * (1 - rho) / rho
        return rng.binomial(n, rng.beta(np.maximum(a_, 1e-6), np.maximum(b_, 1e-6)))
    u = draw(np.clip(E @ f, 1e-5, 0.5))
    r1 = PS.fit(E, n.astype(float), u.astype(float), f, T, phi_ref=phi); r0 = PS.fit(E, n.astype(float), u.astype(float), f, T)
    ok_a = all(v["status"] == "OK" and abs(v["A_sep"] - 1) <= 2 * v["A_se"] for v in r1["cells"].values())
    E4 = np.clip(rng.gamma(2.0, 0.06, N), 0.002, 0.6); f4 = np.array([0.5, 0.3, 0.2]) * 0.75
    u2 = draw(np.clip(E @ f4 + 0.25 * E4, 1e-5, 0.5))
    r2 = PS.fit(E, n.astype(float), u2.astype(float), f, T, phi_ref=phi)
    ok_b = all(v["status"] == "MODEL_INCOMPLETE" for v in r2["cells"].values())
    return ok_a and ok_b, dict(named=dict(dispersion=r1["dispersion_raw"], limit=r1["dispersion_counting_limit"], cells={k: (v["status"], v["A_sep"], v["A_se"]) for k, v in r1["cells"].items()}),
                               earlier_limit=dict(limit=r0["dispersion_counting_limit"], statuses=[v["status"] for v in r0["cells"].values()]),
                               missing_writer=dict(dispersion=r2["dispersion_raw"], limit=r2["dispersion_counting_limit"], statuses=[v["status"] for v in r2["cells"].values()]),
                               checks=dict(named=ok_a, missing=ok_b))
CHECKS["W_SEP_PHI"] = W_SEP_PHI



def W_STANDIN_NULL(seed=11):
    """The needed decision against the sample's own stand-in null (2026-12-15). Molecules at a cell's unmethylated runs (6 calls each) come from the
    called cells, which hold there (each call methylated with probability 0.95), plus a residue of fully unmethylated molecules at 0.004 that no
    called cell owns. (a) Twelve uncalled cells read by stage_percell_law.em_cell give the null: median within 0.003 of what the same fit reads
    for a cell whose own share is 0. (b) A stand-in called at 0.03 whose runs carry only that residue is NOT needed against the measured null and
    IS needed against a null of zero (the earlier form). (c) A cell present at 0.03 (readability 1) is needed. (d) A cell present at 0.25 with
    readability 0.68 is needed."""
    import stage_percell_law as PL, stage_witnesses as SW
    rng = np.random.default_rng(seed); ncol = 6; Pothers = np.full((2, ncol), 0.95); w_o = np.array([0.6, 0.4])
    def mols(n, own, resid=0.004):
        out = []
        for _ in range(n):
            u = rng.random()
            if u < own: y = (rng.random(ncol) < 0.02).astype(np.int8)
            elif u < own + resid: y = np.zeros(ncol, np.int8)
            else: y = (rng.random(ncol) < 0.95).astype(np.int8)
            out.append((np.arange(ncol), y, 1))
        return out
    def fit(ms):
        f = PL.em_cell(ms, None, Pothers, w_o, False); return float(f["pi"]), float(np.sqrt(max(f["pi"], 1e-6) * (1 - f["pi"]) * 2.0 / f["molecules"]))
    nulls = [fit(mols(20000, 0.0))[0] for _ in range(12)]; med = float(np.median(nulls)); sd = float(1.4826 * np.median(np.abs(np.array(nulls) - med)))
    ok_a = abs(med - fit(mols(20000, 0.0))[0]) <= 0.003
    m_b, se_b = fit(mols(30000, 0.0)); rb1 = SW.present_or_standin(m_b, se_b, 0.03, 0.01, med, sd); rb0 = SW.present_or_standin(m_b, se_b, 0.03, 0.01)
    m_c, se_c = fit(mols(30000, 0.03)); rc = SW.present_or_standin(m_c, se_c, 0.03, 0.01, med, sd)
    m_d, se_d = fit(mols(30000, 0.25 * 0.68)); rd = SW.present_or_standin(m_d, se_d, 0.25, 0.03, med, sd)
    ok = ok_a and (not rb1["needed"]) and rb0["needed"] and rc["needed"] and rd["needed"]
    return ok, dict(null_median=round(med, 5), null_spread=round(sd, 5), standin=dict(pi=round(m_b, 5), needed_with_null=rb1["needed"], needed_with_zero=rb0["needed"]),
                    present_003=dict(pi=round(m_c, 5), needed=rc["needed"]), present_025_r068=dict(pi=round(m_d, 5), needed=rd["needed"]))
CHECKS["W_STANDIN_NULL"] = W_STANDIN_NULL



def W_SPHERE_BLOCK_SE(seed=8, reps=40):
    """The whole-sample Sphere readings' SEs by genome blocks (2026-12-15). A Sphere of 3,000 units (expected level per unit drawn from held,
    unmethylated and loose classes; the law's held error 0.045 at held units), read 40 times with fresh counting noise (about 30 calls a unit,
    held chances binomial at the held error). For angle_law_rms, alarm_law, held_err, kicks_held, phi and halves the block SE of one sample
    (blocks of 50 units) lies within a factor 1.6 of the scatter of the reading across the 40 replicates (the SE it estimates). The hold readings
    (held_err, kicks_held, phi) take the counting SE derived from the sample's own counts; the same bar applies to them.)"""
    import stage_law_sphere as LS
    rng = np.random.default_rng(seed); nU = 3000
    cls = rng.choice([1, 2, 3], nU, p=[0.6, 0.3, 0.1]); e = np.where(cls == 1, 0.955, np.where(cls == 2, 0.02, rng.uniform(0.3, 0.7, nU)))
    eps = np.where(cls == 1, 0.045, np.nan)
    X = dict(status="OK", e=e, a=np.clip(e + rng.normal(0, 0.01, nU), 0.001, 0.999), eps=eps, territory=np.zeros(nU, int), n_cpg_units=np.full(nU, 20),
             shares_used={}, unmatched=[], chromosomes=["chr1"])
    keys = ("angle_law_rms", "alarm_law", "held_err", "kicks_held", "phi", "halves"); vals = {k: [] for k in keys}; ses = None
    _b = LS.BLOCK_UNITS; LS.BLOCK_UNITS = 50
    try:
        for k in range(reps):
            ca = rng.poisson(15, nU).astype(float); cb = rng.poisson(15, nU).astype(float); opp = np.where(cls == 1, rng.poisson(40, nU), 0).astype(float)
            C = dict(calls_a=ca, calls_b=cb, meth_a=rng.binomial(ca.astype(int), e).astype(float), meth_b=rng.binomial(cb.astype(int), e).astype(float),
                     opp=opp, err=rng.binomial(opp.astype(int), np.nan_to_num(eps)).astype(float))
            rec, _ = LS.reading_v3(C, dict(X)); W = rec["whole"]
            for q in keys: vals[q].append(W[q])
            if ses is None: ses = {q: W.get(q + "_se") for q in keys}; bse = W.get("block_se")
    finally: LS.BLOCK_UNITS = _b
    emp = {q: float(np.std(vals[q], ddof=1)) for q in keys}; ratio = {q: (ses[q] / emp[q] if ses.get(q) and emp[q] > 0 else None) for q in keys}
    ok = all(r is not None and 1 / 1.6 <= r <= 1.6 for r in ratio.values())
    return ok, dict(block_se=ses, replicate_sd={q: round(v, 6) for q, v in emp.items()}, ratio={q: (round(r, 3) if r else None) for q, r in ratio.items()}, record=bse)
CHECKS["W_SPHERE_BLOCK_SE"] = W_SPHERE_BLOCK_SE


def _W_PRESENT_one(seed, A_true):
    """One seed of W_PRESENT_ROUTE. Three cells X, Y, Z (shares 0.5, 0.3, 0.2) on 300 blocks: 4 CpGs where X is unmethylated and Y, Z hold
    (they tag a molecule from X), then 6 CpGs all three hold (X has no CpG of its own to hold: a granulocyte's case), then 3 loose CpGs.
    Molecules of 6-12 calls drawn whole, each from one cell at its per-call level; X's held loss planted at A_true times the law's. The roles
    come from stage_percell_law.present_roles; X's held score on the present route should read A_true."""
    import stage_percell_law as S, stage_law_constants as LC
    rng = np.random.default_rng(seed); R, T, H, G = 300, 4, 6, 3; per = T + H + G; n = R * per; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.full((3, n), 3, np.int8); x = np.full((3, n), 0.30)
    for b in range(R):
        a = b * per; cls[:, a:a + T] = 1; cls[0, a:a + T] = 2; cls[:, a + T:a + T + H] = 1
    role = S.present_roles(cls)
    par = {"X": dict(L=0.20, kappa=0.70, assessable=True), "Y": dict(L=0.30, kappa=0.90, assessable=True), "Z": dict(L=0.25, kappa=0.80, assessable=True)}
    level = np.empty((3, n))
    for j, c in enumerate("XYZ"):
        eps = np.asarray(LC.EPS_DOMAIN(x[j], par[c]["L"]), float); stray = np.asarray(LC.STRAY_DOMAIN(x[j], par[c]["L"], par[c]["kappa"]), float)
        q = _q_of_eps(eps) * (A_true if c == "X" else 1.0)
        level[j] = np.where(cls[j] == 1, 1 - q, np.where(cls[j] == 2, stray, 0.5))
    u = np.flatnonzero((role > 0).any(0)); runs = []
    for j in range(3):
        v = np.flatnonzero(role[j] > 0)
        if not len(v): continue
        cut = np.flatnonzero(np.diff(v) > 2 * S.FLANK + 1)
        for a_, b_ in zip(np.r_[0, cut + 1], np.r_[cut, len(v) - 1]): runs.append((j, cpg[v[a_]], cpg[v[b_]]))
    Rr = np.array(runs, np.int64)
    xref = dict(cells=np.array(["X", "Y", "Z"]), cpg=cpg[u], cls=cls[:, u], lvl=np.full((3, len(u)), 32767, np.uint16), x250=(x[:, u] * 250).astype(np.uint8),
                role=role[:, u], run_cell=Rr[:, 0], run_kind=np.full(len(Rr), 4), run_lo=Rr[:, 1], run_hi=Rr[:, 2], allbare=np.zeros(0, np.int64))
    lines = _draw_whole(rng, level, [0.5, 0.3, 0.2], int(1.5 * n))
    with _lab(1.0): out = S.read_present(lines, xref, {"X": 0.5, "Y": 0.3, "Z": 0.2}, par, ["X"])
    h = out["X"]
    return dict(A=h.get("A_cell"), A_se=h.get("A_se"), status=h.get("status"), roles=dict(fit_own=int((role[0] == 1).sum()), flank=int((role[0] == 2).sum()), tag=int((role[0] == 3).sum())),
                molecules=h.get("molecules"), tagged=h.get("molecules_tagged"))


def W_PRESENT_ROUTE(seeds=10):
    """PERCELL-ROUTES (2026-12-14): a cell with no CpG of its own to hold (no unique held runs, no present-relative held runs) is read on the
    molecules its own unmethylated CpGs tag. Planted A = 1 and A = 2; the mean over seeds is judged against the planted value with its standard
    error of the mean (k = 2), as W2."""
    out = {}; ok = True
    for A_true in (1.0, 2.0):
        R = [_W_PRESENT_one(s, A_true) for s in range(1, seeds + 1)]
        if any(r["status"] != "OK" for r in R): return False, dict(reason="not read", first=R[0])
        A = np.array([r["A"] for r in R]) / A_true; sem = A.std(ddof=1) / np.sqrt(len(A))
        good = abs(A.mean() - 1) <= 2 * sem; ok &= bool(good)
        out[f"A{A_true:g}"] = dict(mean=round(float(A.mean() * A_true), 4), sem=round(float(sem * A_true), 4), ok=bool(good), roles=R[0]["roles"], molecules=R[0]["molecules"], tagged=R[0]["tagged"])
    return ok, out


CHECKS["W_PRESENT_ROUTE"] = W_PRESENT_ROUTE


def W_BOUNDARY_FIT():
    """F714 (2026-12-15): a per-cell fit with no loss on a handful of calls sits at its bound and reports NOT_ASSESSABLE with the one-sided
    95 % upper limit (3 events over the effective calls), never a score of 0; a cell with ample calls at the law's rate still reads 1 (k = 2)."""
    import stage_percell_law as PL, stage_law_constants as LC
    rng = np.random.default_rng(7); P_o = np.full((1, 40), 0.5); w_o = np.array([1.0]); law = 0.03
    few = [(np.arange(i, i + 1), np.ones(1, int), 1.0) for i in range(7)]   # 7 held calls, none lost (held calls read 1 = methylated)
    f1 = PL.em_cell(few, None, np.full((1, 40), 0.02), w_o, True, surface=False); b1 = PL.at_bound(f1, law, True)
    many = []
    for i in range(4000):
        cols = np.arange(i % 30, i % 30 + 8); y = (rng.random(8) > law).astype(int); many.append((cols, y, 1.0))
    f2 = PL.em_cell(many, None, np.full((1, 40), 0.02), w_o, True, surface=False); b2 = PL.at_bound(f2, law, True)
    A2 = LC.A_CONTROL_FREE(f2["rate"], law) / LC.A_CONTROL_FREE(law, law); se2 = f2["se"] / law
    ok = bool(b1 and b1["status"] == "NOT_ASSESSABLE" and (b1["upper_limit_95"] or 0) > 1 and b2 is None and abs(A2 - 1) <= 2 * se2)
    return ok, dict(few=b1, many=dict(A=round(float(A2), 4), se=round(float(se2), 4), at_bound=b2 is not None))


CHECKS["W_BOUNDARY_FIT"] = W_BOUNDARY_FIT


CHECKS["W_COMPSEP"] = W_COMPSEP
CHECKS["W_COMPSEP_LOOSE"] = W_COMPSEP_LOOSE
CHECKS["W_ATTRIB_POSTERIOR"] = W_ATTRIB_POSTERIOR   # PC02 step 1 (PERCELL-COPY, development)   # PC01 (PERCELL-LOOSE, development)   # PERCELL-VISIBILITY part c (2026-12-15)
CHECKS["W_COMPSEP_LINE"] = W_COMPSEP_LINE   # Planck stage 8: scoring through the instrument line (2026-12-15)


def W_COMPSEP_BANANA():
    """The share's uncertainty carried through from the call's banana (Planck's stage 8). Three cells, the third faint: shares (0.78, 0.20, 0.02);
    the banana (the prior on the shares in the joint fit) is 400 draws from a posterior bounded at zero (gamma for the faint share, normal for the others, renormalized). Each of 40 seeds
    draws the TRUE shares from the banana, plants held scores A = (1.0, 1.2, 1.5) and unmethylated-side scores B = (1.0, 1.0, 2.0), and is scored
    by the joint fit of shares and scores (Commander). Passes when every planted value lies within 2 stated SE of its mean reading and the stated SE
    (counting and shares) matches the seed-to-seed scatter within a factor of 1.5."""
    import numpy as np, stage_percell_law as PL, stage_law_constants as LC
    K, Ns = 3, 300_000; A = np.array([1.0, 1.2, 1.5]); B = np.array([1.0, 1.0, 2.0]); g = np.random.default_rng(99)
    D = np.column_stack([g.normal(0.78, 0.02, 400), g.normal(0.20, 0.015, 400), g.gamma(4.0, 0.005, 400)]); D = np.clip(D, 0, None); D /= D.sum(1, keepdims=True)
    fm = D.mean(0); R = []
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed); ft = D[rng.integers(len(D))]
        cl = rng.choice([1, 2, 3], size=(Ns, K), p=[0.6, 0.3, 0.1]).astype(np.int8)
        L = np.where(cl == 1, 1 - LC.EPS_LAW * rng.uniform(0.6, 1.6, (Ns, K)), np.where(cl == 2, rng.uniform(0.005, 0.04, (Ns, K)), rng.uniform(0.3, 0.7, (Ns, K))))
        mu = np.where(cl == 1, 1 - A * (1 - L), np.where(cl == 2, B * L, L)); p = np.clip(mu @ ft, 0, 1)
        n = rng.poisson(30, Ns).astype(float); ok = n > 0; y = rng.binomial(n[ok].astype(int), p[ok]) / n[ok]
        S = dict(gg=np.zeros((2 * K, 2 * K)), gh=np.zeros((2 * K, K)), gy=np.zeros(2 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=["a", "b", "c"])
        PL._acc_arrays(S, cl[ok], L[ok], y, n[ok], fm)
        o = PL.compsep_joint(S, D, n_mc=3000, seed=seed)
        for c in "abc":
            for t in ("A", "B"): o["cells"][c][t + "_se_shares"] = 0.0
        R.append([[o["cells"][c][t] for c in "abc"] for t in ("A", "B")] + [[o["cells"][c][t + "_se"] for c in "abc"] for t in ("A", "B")] + [[o["cells"][c][t + "_se_shares"] for c in "abc"] for t in ("A", "B")])
    R = np.array(R, float); mean = R[:, :2].mean(0); sd = R[:, :2].std(0, ddof=1); se = R[:, 2:4].mean(0); sh = R[:, 4:6].mean(0); truth = np.array([A, B])
    ratio = se / sd
    ok = bool((np.abs(mean - truth) <= 2 * se).all() and (ratio > 1 / 1.5).all() and (ratio < 1.5).all())
    return ok, dict(mean_A=mean[0].round(4).tolist(), mean_B=mean[1].round(4).tolist(), se_A=se[0].round(4).tolist(), se_B=se[1].round(4).tolist(),
                    se_shares_A=sh[0].round(4).tolist(), se_shares_B=sh[1].round(4).tolist(), se_over_scatter=ratio.round(2).tolist())
CHECKS["W_COMPSEP_BANANA"] = W_COMPSEP_BANANA   # the banana carried into each cell's score (2026-12-15)



def W_COMPSEP_TEMPLATE():
    """Component separation on the law's template when real cells scatter around it. Three cells at shares 0.6, 0.3, 0.1 (the last two
    siblings). Each cell type's level departs from the law's level by a fixed amount per site that averages to zero (sd 0.4 x level x
    (1 - level), mean-preserving; siblings correlated 0.9), as the domain law requires (no type-specific level remains, long form 1e.8);
    this person departs again (sd 0.15 x level x (1 - level), mean-preserving, noise map 1). Planted readings on the law: A = 1.0, 1.3, 1.6
    (held), B = 1.0, 1.0, 2.0 (unmethylated). The scorer is given the law's level and the person variance, as compsep_accumulate reads them.
    20 seeds. Passes when each planted value is within 2 SE of the mean reading and the SE matches the scatter within 1.5."""
    import numpy as np, stage_percell_law as PL, stage_law_constants as LC
    K, Ns = 3, 300_000; A = np.array([1.0, 1.3, 1.6]); B = np.array([1.0, 1.0, 2.0]); f = np.array([0.6, 0.3, 0.1]); R = []
    for seed in range(20):
        rng = np.random.default_rng(900 + seed)
        cl = rng.choice([1, 2, 3], size=(Ns, K), p=[0.6, 0.3, 0.1]).astype(np.int8)
        L = np.where(cl == 1, 1 - LC.EPS_LAW * rng.uniform(0.6, 1.6, (Ns, K)), np.where(cl == 2, rng.uniform(0.005, 0.04, (Ns, K)), rng.uniform(0.3, 0.7, (Ns, K))))
        z = rng.normal(size=(Ns, 2)); dz = np.column_stack([rng.normal(size=Ns), z[:, 0], 0.9 * z[:, 0] + np.sqrt(0.19) * z[:, 1]])
        lv = np.clip(L + 0.4 * L * (1 - L) * dz, 0, 1)   # the cell type's own level at each site, scattered around the law with mean zero
        own = np.where(cl == 1, 1 - A * (1 - lv), np.where(cl == 2, np.clip(B * lv, 0, 1), lv))
        per = np.clip(own + 0.15 * own * (1 - own) * rng.normal(size=(Ns, K)), 0, 1)
        sg = (0.15 * L * (1 - L)) ** 2
        p = np.clip(per @ f, 1e-4, 1 - 1e-4); n = rng.poisson(30, Ns).astype(float); ok = n > 0; y = rng.binomial(n[ok].astype(int), p[ok]) / n[ok]
        S = dict(gg=np.zeros((2 * K, 2 * K)), gh=np.zeros((2 * K, K)), gy=np.zeros(2 * K), hh=np.zeros((K, K)), hy=np.zeros(K), yy=0.0, sites=0, calls=0.0, cells=["a", "b", "c"])
        PL._acc_arrays(S, cl[ok], L[ok], y, n[ok], f, tvar=sg[ok]); o = PL.compsep_solve(S, f, None)
        R.append([[o["cells"][c][t] for c in "abc"] for t in ("A", "B", "A_se", "B_se")])
    R = np.array(R, float); m = R[:, :2].mean(0); sd = R[:, :2].std(0, ddof=1); se = R[:, 2:].mean(0); r = se / sd
    ok = bool((np.abs(m - np.array([A, B])) <= 2 * se).all() and (r > 1 / 1.5).all() and (r < 1.5).all())
    return ok, dict(A=m[0].round(3).tolist(), B=m[1].round(3).tolist(), se_A=se[0].round(4).tolist(), se_B=se[1].round(4).tolist(), se_over_scatter=r.round(2).tolist())
CHECKS["W_COMPSEP_TEMPLATE"] = W_COMPSEP_TEMPLATE   # the law's template with real cells scattered around it (F722 correction)


if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
