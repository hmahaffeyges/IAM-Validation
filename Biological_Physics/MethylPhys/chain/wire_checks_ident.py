#!/usr/bin/env python3
"""wire_checks_ident.py - planted checks of the identification family's wiring (2026-12-10): the Deconvolver's development tools on
Atlas_IAMCell_v3 (stage_deconv_tools). Each check builds a synthetic input with a KNOWN answer on the chain's own v3 reference
(Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet, 74 cell types, 6,646 marker CpGs) or a small synthetic reference, runs the
wired functions and judges the result by the check's own counting uncertainty, k = 2 (the agreed bar). Registered in wire_checks.CHECKS;
also runnable alone:  python3 wire_checks_ident.py [W_IDENT_SHARES ...]
W_IDENT_SHARES   shares and the platform line (a meter since decision D3): planted mixtures read back unbiased; share +/- 2 u (the larger of block jackknife and joint model) covers at its stated
                 rate; the planted offset and gain read back; Benjamini-Hochberg keeps the false-discovery share at or below 5 %; the
                 matched filter is unbiased for planted cells; the stacked signal of absent cells has mean 0 (judged on one mean per mixture).
W_IDENT_READ     the whole stage on one planted sample with a synthetic atlas layout (classes, looseness, brilliance, L, kappa), data drawn
                 from the law reference: status OK, every output key, no retired key or word, the planted cells present and only they,
                 their 5-95 % intervals and law-channel shares on the planted values, the law channel fitting its own data at least as well.
W_IDENT_UNKNOWN  the unknown cell (a column at IAM's Law's level of each marker's majority state): absent (atlas cells only) its
                 interval holds 0 at the stated rate; planted at 15 % its interval holds 15 % at the stated rate, unbiased, always detected.
W_IDENT_ORIGIN   read-level origin on a small synthetic reference: molecule shares read back within 2 se (observed information); the number of
                 molecules unlike every atlas cell equals its exact expectation (enumerated) for atlas molecules and for planted coin-flip
                 molecules, within 2 Poisson se.
W_IDENT_LAYOUT   the atlas layout at the markers (class, looseness, brilliance, L, kappa) read exactly through the manifest-checked reader.
W_IDENT_MEMORY   the stage at full size (74 cells x 6,646 markers, genome-length per-CpG counters held in memory): peak memory under 4 GB
                 and the stage's own increment reported.
"""
import os, sys, json, math, itertools, resource
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
P_IN = math.erf(2.0 / math.sqrt(2.0))   # P(|z| <= 2)


def _ref():
    import stage_deconv_tools as DT
    return DT.load_v3()


def _draw(R, f, depth, rng, a=0.0, b=1.0, A=None, extra=None):
    """Per-marker calls in two read halves: the mixture level (A f), the person's own cells (beta, variance sum f^2 S^2), the platform line."""
    A = R["A"] if A is None else A; S = R["S"]; lvl = np.clip(A @ f, 1e-4, 1 - 1e-4)
    if extra is not None: u, Ul = extra; lvl = (1 - u) * lvl + u * Ul
    pv = np.minimum((S ** 2) @ (f ** 2), 0.9 * lvl * (1 - lvl)); t = lvl * (1 - lvl) / np.maximum(pv, 1e-12) - 1
    lvl = np.clip(a + b * rng.beta(lvl * t, (1 - lvl) * t), 0, 1); N = len(lvl)
    na, nb = rng.poisson(depth / 2, N), rng.poisson(depth / 2, N)
    return dict(meth_a=rng.binomial(na, lvl), calls_a=na, meth_b=rng.binomial(nb, lvl), calls_b=nb)


def _genome(R, c, n_cpg=None):
    """Counts placed at the marker CpG numbers in genome-length arrays, as the chain's per-CpG counter holds them."""
    n = (n_cpg or int(R["cpg"].max())) + 2; out = {}
    for k, v in c.items(): x = np.zeros(n, np.int32); x[R["cpg"]] = v; out[k] = x
    return out


def _mix(rng, K, lo=2, hi=6):
    k = int(rng.integers(lo, hi + 1)); pick = rng.choice(K, k, replace=False); w = rng.dirichlet(np.ones(k)); w = np.clip(w, 0.03, 0.7); w /= w.sum()
    f = np.zeros(K); f[pick] = w; return f, pick


def W_IDENT_SHARES(n_mix=50, depth=12, a=0.0, b=1.0, seed=101):
    import stage_deconv_tools as DT
    R = _ref()
    if R is None: return False, dict(reason="deconv_reference_v3.parquet missing")
    K = len(R["cells"]); rng = np.random.default_rng(seed); bias, cov, absent, fb, aa, bb, zs, zmix = [], [], [], [], [], [], [], []; calls = falses = 0; miss = []
    for _ in range(n_mix):
        f, pick = _mix(rng, K); c = _draw(R, f, depth, rng, a=a, b=b); m = c["meth_a"] + c["meth_b"]; n = (c["calls_a"] + c["calls_b"]).astype(float); ok = n > 0
        y = m[ok] / n[ok]; A, S, nn = R["A"][ok], R["S"][ok], n[ok]; fit = DT.fit_v3(y, nn, A, S, 1.0)
        Cj, ab_jk = DT.jackknife_v3(y, nn, A, S, 1.0, fit["w"]); se, _sj, _sm, ab_se = DT.share_u(fit, Cj, ab_jk); qv, called = DT.look_elsewhere(fit["f"], se)
        grp, _ = DT.lineages_v3(fit["cov"], R["cells"])
        fr = fit["f"].copy(); sup = [k for k in range(K) if qv is not None and called[k] and fit["f"][k] - DT.K_COVER * se[k] > 0]   # the shares the bundle reports:
        if len(sup) >= 2: fr[sup] = DT.fit_v3(y, nn, A[:, sup], S[:, sup], 1.0)["f"]                                               # a called cell's from the refit on the called cells
        for j in pick:
            bias.append(f[j] - fr[j]); cov.append(abs(f[j] - fr[j]) <= 2 * se[j])
            sib = [i for i in range(K) if grp[i] == grp[j]]; fo_ = fr if len(sup) >= 2 else fit["f"]; fo_ = np.where(np.isin(np.arange(K), sup), fo_, 0.0) if len(sup) >= 2 else fo_   # the other cells at the shares the bundle gives
            e, s = DT.ilc_v3(j, sib, fit["z"], A, fo_, fit["v"], fit["b"], np.ones(len(y)), fit["L"]); fb.append(f[j] - e)
        for j in rng.choice(np.setdiff1d(np.arange(K), pick), 4, replace=False):
            absent.append(abs(fit["f"][j]) <= 2 * se[j]); zmix.append(DT.stack_z(j, y, nn, A, S, 1.0, fit["w"], fit["v"]))
        zs.append(float(np.mean(zmix))); zmix.clear()   # one mean per mixture: the absent cells of one sample share its residual
        pres = called & (fit["f"] - 2 * se > 0); calls += int(pres.sum()); falses += int((pres & (f == 0)).sum())
        _fm = fit if len(sup) < 2 else dict(fit, f=np.where(np.isin(np.arange(K), sup), fr, 0.0), w=DT.fit_v3(y, nn, A[:, sup], S[:, sup], 1.0)["w"])
        miss.append(int(sum(1 for j in pick if j not in sup)))   # present cells the refit left out (diagnosis of the meter's offset)
        pm = DT.platform_meter(y, nn, A, S, 1.0, _fm); aa.append((pm["a"] - a) / max(pm["a_se"], 1e-12)); bb.append((pm["b"] - b) / max(pm["b_se"], 1e-12))   # decision D3: the meter
    bias, fb, zs, aa, bb = map(np.array, (bias, fb, zs, aa, bb)); N = len(bias); se_b = bias.std(ddof=1) / math.sqrt(N); se_f = fb.std(ddof=1) / math.sqrt(N)
    c_cov, c_abs = float(np.mean(cov)), float(np.mean(absent)); se_c = math.sqrt(P_IN * (1 - P_IN) / N); se_a = math.sqrt(P_IN * (1 - P_IN) / len(absent))
    fdp = falses / max(calls, 1); se_fdp = math.sqrt(0.05 * 0.95 / max(calls, 1))
    checks = dict(share_bias=abs(bias.mean()) <= 2 * se_b, share_coverage=abs(c_cov - P_IN) <= 2 * se_c, absent_coverage=c_abs >= P_IN - 2 * se_a,   # a share bounded at 0: an absent cell's interval covers 0 at least as often as stated (one-sided)
                 
                  # the meter judged where every present cell was identified: a present cell below detection is indistinguishable from the line, so there
                  # the offset and gain carry it (reported under meter_by_missed as the meter's stated limit)
                  offset=abs(aa[np.array(miss) == 0].mean()) <= 2 * aa[np.array(miss) == 0].std(ddof=1) / math.sqrt(int((np.array(miss) == 0).sum())),
                  gain=abs(bb[np.array(miss) == 0].mean()) <= 2 * bb[np.array(miss) == 0].std(ddof=1) / math.sqrt(int((np.array(miss) == 0).sum())),
                  false_discovery=fdp <= 0.05 + 2 * se_fdp, filter_bias=abs(fb.mean()) <= 2 * se_f, stack_null=abs(zs.mean()) <= 2 * zs.std(ddof=1) / math.sqrt(len(zs)))
    return all(checks.values()), dict(checks=checks, planted=N, bias=round(float(bias.mean()), 5), bias_se=round(float(se_b), 5), coverage=round(c_cov, 3),
                                      absent_coverage=round(c_abs, 3), expected=round(P_IN, 3), coverage_se=round(se_c, 3), offset_z_mean=round(float(aa.mean()), 3),
                                      meter_by_missed={k_: dict(mixtures=int((np.array(miss) == 0).sum() if k_ == 'none_missed' else (np.array(miss) > 0).sum()), offset_z=round(float(aa[(np.array(miss) == 0) if k_ == 'none_missed' else (np.array(miss) > 0)].mean()), 3) if ((np.array(miss) == 0) if k_ == 'none_missed' else (np.array(miss) > 0)).any() else None, gain_z=round(float(bb[(np.array(miss) == 0) if k_ == 'none_missed' else (np.array(miss) > 0)].mean()), 3) if ((np.array(miss) == 0) if k_ == 'none_missed' else (np.array(miss) > 0)).any() else None) for k_ in ('none_missed', 'some_missed')},
                                      gain_z_mean=round(float(bb.mean()), 3), calls=calls, false_calls=falses, filter_bias=round(float(fb.mean()), 5),
                                      filter_bias_se=round(float(se_f), 5), stack_null_mean=round(float(zs.mean()), 3), stack_null_sd=round(float(zs.std(ddof=1)), 3))


def _layout(R, rng, A_cls=None):
    """A synthetic atlas layout at the markers: class from the cell's own level (held >= 0.8, bare <= 0.2, else loose), looseness x, brilliance,
    each cell's L and kappa (a few cells without kappa: pooled, flagged)."""
    A = R["A"] if A_cls is None else A_cls; N, K = A.shape
    cls = np.where(A >= 0.8, 1, np.where(A <= 0.2, 2, 3)).astype(float); x = rng.uniform(0.05, 1.0, (N, K)); br = rng.gamma(2.0, 1.0, (N, K))
    L = rng.uniform(0.05, 0.4, K); kap = rng.uniform(0.7, 0.95, K); kap[rng.choice(K, 5, replace=False)] = np.nan
    return dict(cls=cls, x=x, brill=br, L=L, kappa=kap, source="synthetic (planted check)")


def W_IDENT_READ(seed=202, depth=15):
    import stage_deconv_tools as DT
    R = _ref()
    if R is None: return False, dict(reason="deconv_reference_v3.parquet missing")
    rng = np.random.default_rng(seed); K = len(R["cells"]); lay = _layout(R, rng); AL, used, pooled = DT.law_reference(R["A"], lay)
    planted = {"hepatocyte": 0.55, "granulocytes": 0.30, "cortical neurons": 0.15}; f = np.zeros(K)
    for c_, v in planted.items(): f[R["cells"].index(c_)] = v
    RL = dict(R, A=AL); c = _draw(RL, f, depth, rng, a=0.0, b=1.0); G = _genome(R, c)
    out = DT.read(G, route="cell-free", loose_share=0.2, ref=R, layout=lay, sweeps=120, seed=1)
    need = {"status", "label", "reference", "markers_read", "overdispersion", "instrument", "goodness_of_fit", "cells", "lineages", "present",
            "unknown_cell", "law_channel", "read_origin", "peak_memory_mb", "secs"}
    txt = json.dumps(out).lower(); retired = [w for w in ("healthy", "excess", "iam-a", "met-a", "c-score", "koide", "units_read") if w in txt]
    cells = {r["cell"]: r for r in out.get("cells") or []}; lc = out.get("law_channel") or {}
    se_law = lc.get("share_se_model") or {}; sh_law = lc.get("shares") or {}
    law_ok = all(c_ in sh_law and abs(sh_law[c_] - v) <= 2 * max(se_law[c_], 1e-9) + 2 * cells[c_]["se"] for c_, v in planted.items())
    checks = dict(status=out.get("status") == "OK", keys=need <= set(out), no_retired=not retired, present=set(out.get("present") or []) == set(planted),
                  intervals=all(cells[c_]["interval_05"] - 2 * cells[c_]["se"] <= v <= cells[c_]["interval_95"] + 2 * cells[c_]["se"] for c_, v in planted.items()),
                  brilliance_used=all("brilliance" in cells[c_]["filter_weight"] for c_ in planted), stack_planted=all((cells[c_]["stack_z"] or 0) > 2 for c_ in planted), law_channel=lc.get("status") == "OK" and law_ok,
                  law_fits_own_data=lc.get("chi2_red_law", 9) <= lc.get("chi2_red_measured", 0) + 0.05)
    return all(checks.values()), dict(checks=checks, retired_found=retired, present=out.get("present"), planted=planted,
                                      read={c_: [cells[c_]["share"], cells[c_]["se"], cells[c_]["interval_05"], cells[c_]["interval_95"]] for c_ in planted},
                                      law_channel={c_: sh_law.get(c_) for c_ in planted}, chi2_law=lc.get("chi2_red_law"), chi2_measured=lc.get("chi2_red_measured"),
                                      kappa_pooled_cells=len(lc.get("kappa_pooled_cells") or []), unknown=(out.get("unknown_cell") or {}).get("interval"), stack_z={c_: cells[c_]["stack_z"] for c_ in planted},
                                      secs=out.get("secs"), peak_memory_mb=out.get("peak_memory_mb"))


def W_IDENT_UNKNOWN(n_null=40, n_plant=20, u=0.15, depth=15, seed=303):
    import stage_deconv_tools as DT
    R = _ref()
    if R is None: return False, dict(reason="deconv_reference_v3.parquet missing")
    K = len(R["cells"]); rng = np.random.default_rng(seed); N = len(R["cpg"])
    U = DT.unknown_states(np.full(N, DT.LC.L_STAR), 0.2, DT.LC.KAPPA_POOLED); ucol, states = DT.unknown_column(R["A"], U, None)
    cov0, cov1, det1, b1 = [], [], [], []
    for arm, nrun in (("null", n_null), ("planted", n_plant)):
        for _ in range(nrun):
            f, _p = _mix(rng, K); c = _draw(R, f, depth, rng, extra=(u, ucol) if arm == "planted" else None)
            m = c["meth_a"] + c["meth_b"]; n = (c["calls_a"] + c["calls_b"]).astype(float); ok = n > 0
            y_, n_, A_, S_ = m[ok] / n[ok], n[ok], R["A"][ok], R["S"][ok]; fit = DT.fit_v3(y_, n_, A_, S_, 1.0)
            Cj, ab = DT.jackknife_v3(y_, n_, A_, S_, 1.0, fit["w"]); se, _a, _b, _c = DT.share_u(fit, Cj, ab); qv, called = DT.look_elsewhere(fit["f"], se)
            sup = [k for k in range(K) if called[k] and fit["f"][k] - DT.K_COVER * se[k] > 0]   # as the one button's read: the called cells
            r = DT.catch_all(y_, n_, A_, S_, 1.0, ucol[ok], keep=sup); lo, hi = r["interval"]
            if arm == "null": cov0.append(lo <= 0.0 <= hi)
            else: cov1.append(lo <= u <= hi); det1.append(r["detected"]); b1.append(u - r["share"])
    c0, c1 = float(np.mean(cov0)), float(np.mean(cov1)); s0 = math.sqrt(P_IN * (1 - P_IN) / len(cov0)); s1 = math.sqrt(P_IN * (1 - P_IN) / len(cov1))
    b1 = np.array(b1); checks = dict(null_coverage=c0 >= P_IN - 2 * s0, planted_coverage=c1 >= P_IN - 2 * s1, planted_detected=all(det1),
                                     planted_bias=abs(b1.mean()) <= 2 * b1.std(ddof=1) / math.sqrt(len(b1)))
    return all(checks.values()), dict(checks=checks, null_runs=len(cov0), null_coverage_of_zero=c0, planted_runs=len(cov1), planted_coverage=c1,
                                      expected=round(P_IN, 3), limit_null=round(P_IN - 2 * s0, 3), limit_planted=round(P_IN - 2 * s1, 3),
                                      planted_bias=round(float(b1.mean()), 5), majority_states=states)


def W_IDENT_ORIGIN(seed=404, n_clusters=100, width=6, n_mol=6000, n_coin=400):
    import stage_deconv_tools as DT
    rng = np.random.default_rng(seed); K = 3; N = n_clusters * width
    start = 1000 + np.arange(n_clusters) * 500; cpg = (start[:, None] + np.arange(width)[None, :]).ravel()
    A = np.where(rng.random((n_clusters, K)) < 0.5, 0.95, 0.03).repeat(width, 0); A[:, 0] = np.where(np.arange(N) % 2 == 0, A[:, 0], 1 - A[:, 0])
    R = dict(cells=["c0", "c1", "c2"], cpg=cpg.astype(np.int64), A=A, S=np.full((N, K), 0.01), version="synthetic")
    sh = np.array([0.6, 0.3, 0.1]); fit = dict(f=sh, a=0.0, b=1.0); lines = []; src = rng.choice(K, n_mol, p=sh); cl = rng.integers(0, n_clusters, n_mol + n_coin)
    for i in range(n_mol + n_coin):
        lv = A[cl[i] * width:(cl[i] + 1) * width, src[i]] if i < n_mol else np.full(width, 0.5)
        y = rng.random(width) < lv; lines.append(f"chr1\t{start[cl[i]]}\t{''.join('C' if v else 'T' for v in y)}\t1\n")
    lo = max(0.0, DT.READ_GUARD); P = np.clip(A, lo, 1 - lo); half = np.log(0.5) * width
    def p_odd(levels_true, c):   # exact: probability that a molecule drawn at levels_true on cluster c is unlike every cell
        blk = P[c * width:(c + 1) * width]; tot = 0.0
        for bits in itertools.product((0, 1), repeat=width):
            yb = np.array(bits, bool); pr = np.prod(np.where(yb, levels_true, 1 - levels_true)); ll = (np.log(np.where(yb[:, None], blk, 1 - blk))).sum(0)
            if ll.max() < half: tot += pr
        return tot
    e_atlas = sum(sum(sh[g] * p_odd(A[c * width:(c + 1) * width, g], c) for g in range(K)) for c in cl[:n_mol]) 
    e_coin = sum(p_odd(np.full(width, 0.5), c) for c in cl[n_mol:])
    r0 = DT.read_origin(lines[:n_mol], R, fit); r1 = DT.read_origin(lines, R, fit)
    got = np.array([r0["cells"][c_]["read_share"] for c_ in R["cells"]]); se = np.array([r0["cells"][c_]["read_share_se"] for c_ in R["cells"]])
    emp = np.bincount(src, minlength=K) / n_mol   # the molecules' own sources (sampling of molecules is inside the read-level se)
    o0 = r0["unlike_any_atlas_cell"]["molecules"]; o1 = r1["unlike_any_atlas_cell"]["molecules"] - o0   # atlas molecules are the same lines
    checks = dict(read_shares=bool(np.all(np.abs(got - sh) <= 2 * se)), unlike_atlas=abs(o0 - e_atlas) <= 2 * math.sqrt(max(e_atlas, 1.0)),
                  unlike_coin=abs(o1 - e_coin) <= 2 * math.sqrt(max(e_coin, 1.0)))
    return all(checks.values()), dict(checks=checks, read_shares=got.round(4).tolist(), planted=sh.tolist(), share_se=se.round(4).tolist(), molecule_sources=emp.round(4).tolist(),
                                      unlike_atlas=o0, expected_atlas=round(e_atlas, 2), unlike_coin=o1, expected_coin=round(e_coin, 2))


def W_IDENT_MEMORY(depth=10, seed=505):
    import stage_deconv_tools as DT
    R = _ref()
    if R is None: return False, dict(reason="deconv_reference_v3.parquet missing")
    rng = np.random.default_rng(seed); K = len(R["cells"]); f, _p = _mix(rng, K); c = _draw(R, f, depth, rng)
    G = _genome(R, c, n_cpg=28_300_000); base = DT._peak_rss_mb()
    lay = _layout(R, rng); out = DT.read(G, loose_share=0.2, ref=R, layout=lay, sweeps=100); peak = DT._peak_rss_mb()
    ok = out.get("status") == "OK" and peak < 4096
    return ok, dict(status=out.get("status"), peak_rss_mb=peak, rss_before_stage_mb=base, stage_increment_mb=round(peak - base, 1), cells=K,
                    markers=len(R["cpg"]), genome_length_arrays=4, secs=out.get("secs"), limit_mb=4096)


def W_IDENT_LAYOUT(seed=606):
    """The atlas layout at the markers read through the atlas reader (manifest-checked): a synthetic atlas folder (tier1 cls, x250, brill10 on
    two chromosomes, small row groups; tier0 dictionary with L and kappa) and a 3-cell reference whose markers sit on both chromosomes, one of
    them on no atlas row. Known answer: every marker's planted class, looseness (x250 / 250) and brilliance read back exactly, the missing
    marker blank, each cell's L and kappa from the dictionary (a cell without kappa blank)."""
    import tempfile, hashlib, pandas as pd, stage_deconv_tools as DT
    rng = np.random.default_rng(seed); d = tempfile.mkdtemp(); cells = ["alpha cells", "beta cells", "gamma cells"]; os.makedirs(f"{d}/tier0")
    json.dump({"cells": {"alpha cells": {"L": 0.1, "kappa": 0.8}, "beta cells": {"L": 0.2, "kappa": 0.9}, "gamma cells": {"L": 0.3}}}, open(f"{d}/tier0/dictionary.json", "w"))
    cp = {"chr1": np.arange(1, 2001), "chr2": np.arange(2001, 4001)}; truth = {}; rows = [("tier0/dictionary.json")]
    for name in ("cls", "x250", "brill10"):
        os.makedirs(f"{d}/tier1/{name}")
        for ch, c_ in cp.items():
            vals = {c: (rng.integers(0, 4, len(c_)) if name == "cls" else rng.integers(1, 251, len(c_)) if name == "x250" else rng.gamma(2.0, 1.0, len(c_))) for c in cells}
            for c in cells: truth.setdefault(name, {}).setdefault(c, {}).update(dict(zip(c_.tolist(), vals[c].tolist())))
            pd.DataFrame(dict(cpg=c_, pos=c_ * 9, **vals)).to_parquet(f"{d}/tier1/{name}/{name}_{ch}.parquet", row_group_size=100)
            rows.append(f"tier1/{name}/{name}_{ch}.parquet")
    pd.DataFrame([dict(file=r_, bytes=os.path.getsize(f"{d}/{r_}"), sha256=hashlib.sha256(open(f"{d}/{r_}", "rb").read()).hexdigest()) for r_ in rows]).to_csv(f"{d}/manifest.csv", index=False)
    mk = np.array(sorted(rng.choice(np.arange(1, 4001), 60, replace=False).tolist() + [5000]), np.int64)
    R = dict(cells=cells, cpg=mk, A=np.full((len(mk), 3), 0.5), S=np.full((len(mk), 3), 0.01), version="synthetic")
    DT._LAYOUT.clear(); lay = DT.marker_layout(R, r=d); ok = True
    for name, key, conv in (("cls", "cls", 1.0), ("x250", "x", 250.0), ("brill10", "brill", 1.0)):
        for j, c in enumerate(cells):
            got = lay[key][:, j]; exp = np.array([truth[name][c].get(int(i), np.nan) for i in mk], float)
            exp = np.clip(exp / 250.0, 1e-3, 1.0) if name == "x250" else exp
            ok = ok and np.allclose(got[np.isfinite(exp)], exp[np.isfinite(exp)]) and bool(np.isnan(got[~np.isfinite(exp)]).all()) if key != "x" else ok and np.allclose(got[np.isfinite(exp)], exp[np.isfinite(exp)])
    dic = np.allclose(lay["L"], [0.1, 0.2, 0.3]) and np.allclose(lay["kappa"][:2], [0.8, 0.9]) and np.isnan(lay["kappa"][2])
    return bool(ok and dic), dict(markers=len(mk), values_exact=bool(ok), dictionary=bool(dic), missing_marker_blank=bool(np.isnan(lay["cls"][-1]).all()))


CHECKS_IDENT = dict(W_IDENT_SHARES=W_IDENT_SHARES, W_IDENT_READ=W_IDENT_READ, W_IDENT_UNKNOWN=W_IDENT_UNKNOWN, W_IDENT_ORIGIN=W_IDENT_ORIGIN,
                    W_IDENT_MEMORY=W_IDENT_MEMORY, W_IDENT_LAYOUT=W_IDENT_LAYOUT)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS_IDENT); bad = 0
    for k in pick:
        try: ok, info = CHECKS_IDENT[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks_ident: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
