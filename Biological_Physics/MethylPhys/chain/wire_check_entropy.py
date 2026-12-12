#!/usr/bin/env python3
"""wire_check_entropy.py - the planted check of the held-bare-entropy wiring (2026-12-10), registered in wire_checks.py as W_ENTROPY.
    python3 wire_check_entropy.py      runs it alone (exit 0 only on PASS)
A synthetic atlas v3 of 4 cells on 40,000 CpGs (3 found in the sample, 0.2 / 0.3 / 0.5, and one absent cell that decides 'unmethylated in every
cell type'): 60 islands of 25 CpGs first (islands 0-29 unmethylated in all four cells; 30-44 unmethylated in the three found cells and held in the
absent one; 45-59 drawn), then 50-CpG pixels with one class per pixel and cell (held, unmethylated or loose) and a domain looseness x per pixel and
cell. Law levels from the law module (held 1 - EPS_DOMAIN(x, L), unmethylated STRAY_DOMAIN(x, L, KAPPA_POOLED), L = 0.2). The sample: calls per
CpG Poisson in two halves, methylated calls binomial at the mixture's law level (held CpGs at the per-call level 1 - q, q = T eps per site
(law function PER_CALL_LOSS)); held errors binomial at T x the mixture's held error. Every expected entropy the bar uses is computed HERE by direct enumeration
(math.comb), independent of the stage's grouped binomial tables. Bars (written before the run). Deterministic on every seed: (b), the set in (e), the states in (g), (i), (j), and the set itself (k). Statistical,
 pooled over 8 independent plants (as W5U): every reading's z = (read - planted truth) / its own standard error; pooled mean z within 2/sqrt(count)
 of 0 and the share |z| <= 2 at least 95.45 % - 2 SE; the retention bands' pooled coverage of the law's E likewise. The readings:
 (a) planted on the law: identity ratio 1, headroom 1, each found cell's ratio 1, every compartment's ratio 1 and level change 0;
 (b) the stage's law bits, full-surface bits, floor ratio and 1 % loss sensitivity equal the direct enumeration (relative 1e-6 / absolute 2e-5);
 (c) identity CpGs planted at a coin flip: ratio = ratio_at_full_surface, headroom 0;
 (d) 30 % of held identity pixels planted at a coin flip: ratio = the enumeration's expected ratio;
 (e) never-marked islands: the set is exactly the islands unmethylated in all four cells (0-29 always, 30-44 never: the absent cell decides); stray level read 1 x the law, then 2 x the law planted reads 2;
     the off-array subset reads the CpGs with array = 0;
 (f) loose domains planted 0.1 below the law: level change -0.1;
 (g) whole-sample maintenance in the mixture (Law Sphere v3 whole): 1 inside the operating range; 1.3 x planted reads 1.3, exceedance above;
 (h) retention energy: whole E equals the law's E; the law's E inside >= 95.4 % - 2 SE of the pixel bands;
 (i) restore balance equals (1 + 1/D) x PUMP_CEILING, ln D = ln(g/f) + 1 + n_b recomputed from the law's own dictionary, at both n_b;
 (j) retire_old removes every replaced key; no output carries a retired word."""
import os, sys, json, math, hashlib, tempfile, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def _atlas(rng):
    import pandas as pd, stage_law_constants as LC
    N, B, NI, IL = 40000, 50, 60, 25; cells = ["b cells", "monocytes", "neutrophils", "hepatocytes"]; Lsh = 0.2
    isl_first = np.arange(NI) * IL + 1; isl_last = isl_first + IL - 1; nfree = N - NI * IL; nB = -(-nfree // B)
    cls = np.zeros((4, N + 1), np.int64); x = np.zeros((4, N + 1))
    for j in range(NI):                                             # islands
        sl = slice(isl_first[j], isl_last[j] + 1)
        for c in range(4):
            if j < 30: k = 2
            elif j < 45: k = 2 if c < 3 else 1
            else: k = int(rng.choice([1, 2], p=[0.3, 0.7]))
            cls[c, sl] = k; x[c, sl] = np.exp(rng.uniform(np.log(0.05), np.log(0.5)))
    for b in range(nB):                                             # 50-CpG pixels
        sl = slice(NI * IL + 1 + b * B, min(NI * IL + 1 + (b + 1) * B, N + 1))
        for c in range(4):
            cls[c, sl] = int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15])); x[c, sl] = np.exp(rng.uniform(np.log(0.05), np.log(0.5)))
    lvl = np.where(cls == 1, 1 - LC.EPS_DOMAIN(np.maximum(x, 1e-3), Lsh), np.where(cls == 2, LC.STRAY_DOMAIN(np.maximum(x, 1e-3), Lsh, LC.KAPPA_POOLED), 0.6))
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    cpg = np.arange(1, N + 1); base = dict(cpg=cpg, pos=cpg * 9); nn = np.full((4, N + 1), 30.0); mm = np.round(nn * lvl)
    for nm_, arr in (("law_level", lvl), ("cls", cls.astype(np.int8)), ("m", mm), ("n", nn)):
        os.makedirs(f"{d}/tier1/{nm_}"); pd.DataFrame(dict(base, **{c: arr[j, 1:] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{nm_}/{nm_}_chr1.parquet")
    arr_ = ((cpg // 5) % 2).astype(np.int8)                         # 'array' on alternate runs of 5 CpGs
    os.makedirs(f"{d}/tier1/sites"); pd.DataFrame(dict(base, territory=np.zeros(N, np.int8), array=arr_)).to_parquet(f"{d}/tier1/sites/sites_chr1.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q_ = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q_, d), bytes=os.path.getsize(q_), sha256=hashlib.sha256(open(q_, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    return d, dict(N=N, B=B, cells=cells, cls=cls, lvl=lvl, isl_first=isl_first, isl_last=isl_last, L=Lsh, array=np.concatenate([[0], arr_]))


def _q_bisect(eps):
    """the per-call loss at a held CpG: the law's held error is per site, q = eps (law function PER_CALL_LOSS; register PER-SITE HELD ERROR)."""
    import stage_law_constants as LC
    return np.clip(np.asarray(LC.PER_CALL_LOSS(np.asarray(eps, float)), float), 0.0, 0.5)


def _h(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _eh(n, p):   # direct enumeration of the expected plug-in entropy (independent of the stage)
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) * _h(k / n) for k in range(n + 1))


def _one(seed):
    import stage_law_constants as LC, stage_law_sphere as LS, stage_entropy_law as SE
    rng = np.random.default_rng(seed); d, A = _atlas(rng); N = A["N"]; cls = A["cls"][:3]; w = np.array([0.2, 0.3, 0.5])
    sh = {"B cells": 0.2, "Monocytes": 0.3, "neutrophils": 0.5}
    lv = A["lvl"][:3].copy(); held = cls == 1
    lvq = lv.copy(); lvq[held] = 1 - _q_bisect(LC.EPS_LAB(1 - lv[held])); e = w @ lvq                     # the mixture's law level per CpG
    hw = (held * w[:, None]).sum(0); ep = np.where(hw > 0, ((held * (1 - lv)) * w[:, None]).sum(0) / np.maximum(hw, 1e-12), 0.0)
    isl_first, isl_last = A["isl_first"], A["isl_last"]; umap = LS.unit_map(isl_first, isl_last, A["B"], N); NI = len(isl_first)
    idh = (cls == 1).all(0); idb = (cls == 2).all(0); ident = idh | idb; ident[0] = False
    ca = np.zeros(N + 2); cb = np.zeros(N + 2); ca[1:N + 1] = rng.poisson(6, N); cb[1:N + 1] = rng.poisson(6, N)
    opp = np.zeros(N + 2); opp[1:N + 1] = np.where(hw[1:] > 0, 300.0, 0.0)
    def sample(level, scale=1.0):
        lv_ = np.clip(np.concatenate([level, [0.0]]), 0, 1)
        return dict(meth_a=rng.binomial(ca.astype(np.int64), lv_).astype(float), calls_a=ca.copy(), meth_b=rng.binomial(cb.astype(np.int64), lv_).astype(float),
                    calls_b=cb.copy(), opp=opp.copy(), err=rng.binomial(opp.astype(np.int64), np.clip(scale * LC.EPS_LAB(np.concatenate([ep, [0.0]])), 0, 1)).astype(float))
    nm = SE.never_marked_islands(isl_first, isl_last, r=d)
    nmu = [j for j in range(NI) if (A["cls"][:, isl_first[j]:isl_last[j] + 1] == 2).all()]   # the planted truth: every one of the four cells unmethylated
    want = np.concatenate([np.arange(isl_first[j], isl_last[j] + 1) for j in nmu])
    ok_k = (nm["status"] == "OK" and nm["units"] == nmu and set(range(30)) <= set(nmu) and not set(range(30, 45)) & set(nmu) and np.array_equal(nm["cpg"], want)
            and SE.meter_units(isl_first, isl_last, r=d) == nmu)
    try: SE.meter_units(isl_first, isl_last, r=os.path.join(d, "absent")); ok_k = False
    except RuntimeError: pass
    out = {}
    # (a) on the law
    C0 = sample(e); R0 = SE.read(C0, umap, NI, sh, r=d, meter=0.001, nm=nm); I0 = R0["identity"]
    def within(v, t, se): return v is not None and se is not None and abs(v - t) <= 2 * se
    ok_a = within(I0["ratio"], 1, I0["ratio_se"]) and within(I0["headroom"], 1, I0["headroom_se"])
    ok_a = ok_a and all(within(v["ratio"], 1, v["ratio_se"]) for v in R0["each_cell"].values())
    comp = R0["by_compartment"]; ok_a = ok_a and all(v.get("status") == "OK" and within(v["ratio"], 1, v["ratio_se"]) and within(v["level_change"], 0, v["level_change_se"]) for v in comp.values())
    # (b) direct enumeration at identity CpGs read (>= 2 calls, no pile-ups)
    calls = ca + cb; pile = np.concatenate([[False], LS.pileup_mask(calls[1:])])
    sel = [i for i in range(1, N + 1) if ident[i] and calls[i] >= SE.MIN_CALLS and not pile[i]]
    Eb = sum(_eh(int(calls[i]), float(e[i])) for i in sel); Emb = sum(_eh(int(calls[i]), LC.CEILING_EPS) for i in sel); Efb = sum(_eh(int(calls[i]), LC.FLOOR) for i in sel)
    Elb = sum(_eh(int(calls[i]), float(max(e[i] - SE.LOSS_STEP, 0.0)) if idh[i] else float(e[i])) for i in sel)
    ok_b = (abs(I0["bits_law"] - Eb) <= 1e-6 * Eb + 1e-3 and abs(I0["bits_full_surface"] - Emb) <= 1e-6 * Emb + 1e-3 and abs(I0["ratio_at_floor"] - Efb / Eb) <= 1e-6
            and abs(I0["sensitivity_per_1pct_loss"] - (Elb - Eb) / Eb) <= 2e-5 and I0["cpgs"] == len(sel))
    # (c) identity at a coin flip
    Rc = SE.read(sample(np.where(ident, LC.CEILING_EPS, e)), umap, NI, sh, r=d, nm=nm)["identity"]
    ok_c = within(Rc["ratio"], Rc["ratio_at_full_surface"], Rc["ratio_se"]) and within(Rc["headroom"], 0, Rc["headroom_se"])
    # (d) 30 % of held identity pixels at a coin flip
    u_ = umap[:N + 1]; hp_units = np.unique(u_[np.where(idh)[0]]); pick = set(rng.choice(hp_units, int(0.3 * len(hp_units)), replace=False).tolist())
    pl = np.array([idh[i] and (u_[i] in pick) for i in range(N + 1)])
    Rd = SE.read(sample(np.where(pl, LC.CEILING_EPS, e)), umap, NI, sh, r=d, nm=nm)["identity"]
    Et = sum(_eh(int(calls[i]), LC.CEILING_EPS if pl[i] else float(e[i])) for i in sel); ok_d = within(Rd["ratio"], Et / Eb, Rd["ratio_se"])
    # (e) never-marked islands
    D0 = R0["_never_marked"]; nmc = [i for i in want if calls[i] >= SE.MIN_CALLS and not pile[i]]
    ok_e = D0["status"] == "OK" and within(D0["all"]["ratio"], 1, D0["all"]["ratio_se"]) and D0["all"]["cpgs"] == len(nmc)
    ok_e = ok_e and D0["off_array"]["cpgs"] == len([i for i in nmc if A["array"][i] == 0])
    nmm = np.zeros(N + 1, bool); nmm[want] = True
    D2 = SE.read(sample(np.where(nmm, 2 * e, e)), umap, NI, sh, r=d, nm=nm)["_never_marked"]; ok_e = ok_e and within(D2["all"]["ratio"], 2, D2["all"]["ratio_se"])
    # (f) loose domains 0.1 below the law
    loose = ((cls == 3) * w[:, None]).sum(0) > SE.MAJORITY
    Rf = SE.read(sample(np.where(loose, e - 0.1, e)), umap, NI, sh, r=d, nm=nm)["by_compartment"]["partially methylated domains (loose)"]
    ok_f = within(Rf["level_change"], -0.1, Rf["level_change_se"])
    # (g) whole-sample maintenance in the mixture, Law Sphere on the atlas v3
    #     F702: molecules drawn WHOLE from the three cells at their per-call levels (held 1 - q, q = EPS_LAB(eps)), the exact expectation per molecule
    import wire_checks as _WC
    def _mix(scale):
        lq = lv.copy(); lq[held] = 1 - _q_bisect(np.minimum(0.5, scale * LC.EPS_LAB(1 - lv[held])))
        ln = _WC._draw_whole(rng, lq[:, 1:], list(w), 60000); Cm = LS.count_pat_cpg(ln, N); Xm = LS.expect_v3(Cm, umap, sh, r=d, mols=LS.held_molecules(ln))
        return SE.mixture_maintenance(LS.reading_v3(LS.to_units(Cm, umap), Xm)[0]["whole"])
    mm1, mm13 = _mix(1.0), _mix(1.3)
    X = LS.expect_v3(C0, umap, sh, r=d)   # the count-based expectation, still read by the retention map below (its move to the exact expectation: work item E2)
    ok_g = (mm1.get("status") == "OK" and within(mm1["maintenance_error_rate"], 1, mm1["maintenance_error_rate_se"]) and mm1["state"] == "inside the operating range"
            and mm13.get("status") == "OK" and mm13["state"] == "exceedance above" and mm13["maintenance_error_rate"] > 1 + 2 * mm13["maintenance_error_rate_se"])
    info_g = dict(at_1=mm1.get("maintenance_error_rate"), at_1_se=mm1.get("maintenance_error_rate_se"), at_1p3=mm13.get("maintenance_error_rate"),
                  at_1p3_se=mm13.get("maintenance_error_rate_se"), note="the counter's ratio compresses departures (F702); W6's known answer at 1.3 is 1.262")
    # (h) retention energy
    rm = SE.retention_map(LS.to_units(C0, umap), X); se_E = (rm["E_whole_band"][1] - rm["E_whole_band"][0]) / 4
    p_in = 0.9545; se_in = math.sqrt(p_in * (1 - p_in) / rm["pixels"])
    ok_h = abs(rm["E_whole"] - rm["E_law_whole"]) <= 2 * se_E + 1e-4 and rm["law_inside_band_share"] >= p_in - 2 * se_in
    # (i) restore balance
    sc = dict(status="OK", n_b_sample=0.21, lnD_law_terms=dict(n_b_law=0.26)); rb = SE.restore_balance(sc); Lw = LC.law()   # the law's own dictionary, recomputed
    q_of = lambda nb: (1 + math.exp(-(math.log(Lw["G_OVER_F"]) + 1 + nb))) * Lw["PUMP_CEILING"]          # (1 + 1/D)/3 with ln D = E_hold + 1 + n_b at l* = 1/e
    ok_i = abs(rb["restore_balance"] - q_of(0.21)) <= 1e-6 and abs(rb["restore_balance_law"] - q_of(0.26)) <= 1e-6 and SE.restore_balance({})["status"] == "NOT_READ"
    # (j) retired keys and words
    o = {k: {"A": 1} for k in SE.RETIRED}; o["each_cell"] = {}; gone = SE.retire_old(o)
    txt = json.dumps([R0, mm1, rm, rb], default=str); retired = re.compile(r"IAM-A|Met-A|C-Score|healthy|\bNormal\b", re.I)
    ok_j = sorted(gone) == sorted(SE.RETIRED) and not any(k in o for k in SE.RETIRED) and not retired.search(txt)
    z = lambda v, t, se_: (v - t) / se_ if se_ else float("inf")
    zs = dict(identity=z(I0["ratio"], 1, I0["ratio_se"]), headroom=z(I0["headroom"], 1, I0["headroom_se"]),
              **{"cell " + c: z(v["ratio"], 1, v["ratio_se"]) for c, v in R0["each_cell"].items()},
              **{"ratio " + c: z(v["ratio"], 1, v["ratio_se"]) for c, v in comp.items()}, **{"level " + c: z(v["level_change"], 0, v["level_change_se"]) for c, v in comp.items()},
              ceiling=z(Rc["ratio"], Rc["ratio_at_full_surface"], Rc["ratio_se"]), ceiling_headroom=z(Rc["headroom"], 0, Rc["headroom_se"]), partial=z(Rd["ratio"], Et / Eb, Rd["ratio_se"]),
              never_marked=z(D0["all"]["ratio"], 1, D0["all"]["ratio_se"]), never_marked_2x=z(D2["all"]["ratio"], 2, D2["all"]["ratio_se"]), loose_change=z(Rf["level_change"], -0.1, Rf["level_change_se"]),
              mixture=z(mm1["maintenance_error_rate"], 1, mm1["maintenance_error_rate_se"]),
              retention=z(rm["E_whole"], rm["E_law_whole"], se_E))
    det = dict(b_enumeration=ok_b, e_sets=bool(D0["status"] == "OK" and D0["all"]["cpgs"] == len(nmc) and D0["off_array"]["cpgs"] == len([i for i in nmc if A["array"][i] == 0])),
               g_states=bool(mm1["state"] == "inside the operating range" and mm13["state"] == "exceedance above"), i_restore=ok_i, j_retired=ok_j, k_never_marked=ok_k)
    info = dict(identity_ratio=(I0["ratio"], I0["ratio_se"], I0["counting_se_at_reference"]), headroom=(I0["headroom"], I0["headroom_se"]), bits_law=(I0["bits_law"], round(Eb, 3)),
                ratio_at_floor=I0["ratio_at_floor"], ratio_at_full_surface=I0["ratio_at_full_surface"], sensitivity=(I0["sensitivity_per_1pct_loss"], round((Elb - Eb) / Eb, 5)),
                never_marked=(D0["all"]["ratio"], D0["all"]["ratio_se"], D2["all"]["ratio"], D2["all"]["ratio_se"]), mixture=(mm1["maintenance_error_rate"], mm13["maintenance_error_rate"]), mixture_detail=info_g,
                retention=(rm["E_whole"], rm["E_law_whole"], rm["law_inside_band_share"], rm["pixels"]), restore=(rb["restore_balance"], rb["restore_balance_law"]))
    return det, zs, (rm["law_inside_band_share"], rm["pixels"]), info


def W_ENTROPY(seeds=8):
    """Deterministic parts on every seed; the statistical readings pooled over `seeds` independent plants (as W5U): pooled bias mean z within
    2 / sqrt(count) of 0, coverage share |z| <= 2 within 2 SE of 95.45 % (or above), and the retention bands' pooled coverage likewise."""
    dets, Z, inb, info0 = [], [], [0.0, 0], None
    for sd in range(1, seeds + 1):
        det, zs, (sh_in, npx), info = _one(sd); dets.append(det); Z.append(zs); inb[0] += sh_in * npx; inb[1] += npx; info0 = info0 or info
    allz = np.array([v for zs in Z for v in zs.values()]); m = len(allz); p_in = 0.9545
    bias = float(allz.mean()); cov = float((np.abs(allz) <= 2).mean()); se_c = math.sqrt(p_in * (1 - p_in) / m); cb = inb[0] / inb[1]; se_b = math.sqrt(p_in * (1 - p_in) / inb[1])
    ok_det = all(all(bool(v) for v in d_.values()) for d_ in dets)
    ok_stat = abs(bias) <= 2 / math.sqrt(m) and cov >= p_in - 2 * se_c and cb >= p_in - 2 * se_b
    per = {k: round(float(np.mean([zs[k] for zs in Z])), 3) for k in Z[0]}
    return ok_det and ok_stat, dict(seeds=seeds, readings_per_seed=len(Z[0]), pooled_bias_z=round(bias, 4), bias_limit=round(2 / math.sqrt(m), 4),
                                    coverage=round(cov, 4), coverage_limit=round(p_in - 2 * se_c, 4), retention_band_coverage=round(cb, 4),
                                    retention_band_limit=round(p_in - 2 * se_b, 4), deterministic=dict((k, all(bool(d_[k]) for d_ in dets)) for k in dets[0]),
                                    mean_z_by_reading=per, seed1=info0)

if __name__ == "__main__":
    ok, info = W_ENTROPY(); print(("PASS " if ok else "FAIL ") + "W_ENTROPY", json.dumps(info, default=str)); sys.exit(0 if ok else 1)
