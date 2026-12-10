#!/usr/bin/env python3
"""wire_checks_fragments.py - the planted checks of the fragment family (wiring 2026-12-10), registered in wire_checks.CHECKS.
Each builds a small synthetic input with a KNOWN answer, runs stage_fragments on it, and compares by its own counting uncertainty (k = 2).
W_FRAG_WINDOWS  fragment-length windows (+-83 bp) against brute force, and marker windows.
W_FRAG_BAM      a planted paired-end BAM through the BAM reader (junk reads skipped, counted exactly); a tiny atlas v3 folder (x250, percell runs)
                through the atlas loader; size profile, footprint, sharpness and the discordance against planted values; .pat-only, single-end and
                hg38 inputs return NOT_AVAILABLE with their reason and no number.
W_FRAG_PAT      planted molecules (.pat lines) from three cells at their shares, on a tiny atlas v3 folder: per-molecule assignment and sibling classes
                recover the planted shares; unwritten runs at all-held CpGs planted at the law's per-call loss read 1, at 1.6 x the loss exceed; the
                all-bare background planted at a known rate is recovered over the law's stray level; the law U/X/M shares recover planted states;
                the old cut-off U/X/M keys leave the bundle.
W_FRAG_DENSITY  the CpG-density standardization on the law against a hand computation; low cover and missing positions are not read.
"""
import os, sys, json, hashlib, tempfile, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def _within(est, true, se, k=2.0):
    return est is not None and abs(float(est) - float(true)) <= k * float(se)


def _atlas(d, cells, cpg, pos, cls=None, x250=None, dictionary=None, percell=None):
    """A tiny atlas v3 folder (chr1 only) with its manifest, read by stage_iamcell_atlas."""
    import pandas as pd
    os.makedirs(f"{d}/tier0", exist_ok=True)
    json.dump({"cells": dictionary or {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    base = dict(cpg=np.asarray(cpg, np.int64), pos=np.asarray(pos, np.int64))
    for nm, arr in (("cls", cls), ("x250", x250)):
        if arr is None: continue
        os.makedirs(f"{d}/tier1/{nm}", exist_ok=True)
        pd.DataFrame(dict(base, **{c: arr[j] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{nm}/{nm}_chr1.parquet")
    if percell is not None: np.savez(f"{d}/tier0/percell_ref_v3.npz", **percell)
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f == "manifest.csv": continue
            q = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q, d), bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    return d


def W_FRAG_WINDOWS(seed=5):
    import stage_fragments as SF
    rng = np.random.default_rng(seed); pos = np.unique(rng.integers(1, 400_000, 6000)); lo, hi = SF.windows(pos)
    sub = rng.choice(len(pos), 400, replace=False)
    brute = all(lo[k] == int(np.sum(pos < pos[k] - 83)) and hi[k] == int(np.sum(pos <= pos[k] + 83)) for k in sub)
    mk = np.sort(rng.choice(len(pos), 300, replace=False)); s = SF.window_summary({"chr1": pos}, {"chr1": mk})
    pm = pos[mk]; other = np.array([int(np.sum(np.abs(pm - v) <= 83)) - 1 for v in pm])
    ok = brute and s["status"] == "OK" and s["cpgs"] == len(pos) and s["cpgs_per_window"]["median"] == int(np.median(hi - lo)) \
        and abs(s["markers"]["mean_other_markers_in_window"] - round(float(other.mean()), 4)) < 1e-9 and s["window_bp"] == 167
    return ok, dict(cpgs=len(pos), brute_force_match=brute, median_cpgs_per_window=s["cpgs_per_window"]["median"], markers=s["markers"])


def _expected_circ_sd(sig, phase, ks, lo, hi, P=10.4):
    """The phase sd of integer lengths round(P k + phase + N(0, sig)), k uniform over ks, kept in [lo, hi]: exact over the integer lengths."""
    from scipy.stats import norm
    L = np.arange(lo, hi + 1); w = np.zeros(len(L))
    for k in ks: w += norm.cdf(L + 0.5, P * k + phase, sig) - norm.cdf(L - 0.5, P * k + phase, sig)
    w /= w.sum(); z = (w * np.exp(2j * np.pi * L / P)).sum(); R = abs(z)
    return P / (2 * np.pi) * np.sqrt(-2 * np.log(R))


def W_FRAG_BAM(seed=11, lam=0.08):
    import pysam, stage_fragments as SF, stage_iamcell_atlas as V3
    rng = np.random.default_rng(seed); cells = ["b cells", "monocytes", "neutrophils"]; share = np.array([0.5, 0.3, 0.2]); Dmax = 0.6
    nrun, spacing = 150, 6500; n_c = 3 * nrun; chrom_len = (n_c + 2) * spacing
    centres = (np.arange(n_c) + 1) * spacing; owner = np.arange(n_c) % 3
    half = chrom_len // 2; xfirm, xloose = 0.20, 0.60; ps_firm, ps_loose = 0.30, 0.50; sig_firm, sig_loose = 2.0, 3.0; phase = 3.0; ks = range(10, 14)
    # fragments: uniform midpoints, thinned at each cell's run centres by D = Dmax x share
    N = int(lam * chrom_len); mid = np.sort(rng.integers(5000, chrom_len - 5000, N))
    j = np.clip(np.searchsorted(centres, mid), 1, n_c - 1); j = np.where(np.abs(centres[j - 1] - mid) <= np.abs(centres[j] - mid), j - 1, j)
    inc = np.abs(centres[j] - mid) <= SF.CENTRE_BP; keep = ~(inc & (rng.random(N) < Dmax * share[owner[j]])); mid = mid[keep]; N = len(mid)
    loose = mid >= half; short = rng.random(N) < np.where(loose, ps_loose, ps_firm); L = np.zeros(N, np.int64)
    sig = np.where(loose, sig_loose, sig_firm)
    while True:
        need = short & ((L < 100) | (L > 146))
        if not need.any(): break
        L[need] = np.round(10.4 * rng.choice(list(ks), need.sum()) + phase + rng.normal(0, 1, need.sum()) * sig[need]).astype(np.int64)
    L[~short] = rng.integers(151, 221, (~short).sum()); start = mid - L // 2
    # the BAM: 50 bp mates, properly paired; then junk the reader must skip
    d = tempfile.mkdtemp(); bam = f"{d}/p.bam"; hdr = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": int(chrom_len + 10000)}]}
    def mate(name, pos_, tlen, first, flag_extra=0, mapq=60, paired=True):
        a = pysam.AlignedSegment(); a.query_name = name; a.query_sequence = "A" * 50; a.reference_id = 0; a.reference_start = int(pos_)
        a.cigarstring = "50M"; a.mapping_quality = mapq; a.query_qualities = pysam.qualitystring_to_array("I" * 50)
        if paired:
            a.flag = 0x1 | 0x2 | (0x40 if first else 0x80) | (0x20 if first else 0x10) | flag_extra; a.next_reference_id = 0
            a.next_reference_start = int(pos_ + tlen - 50) if first else int(pos_ - tlen + 50); a.template_length = int(tlen if first else -tlen)
        else: a.flag = flag_extra
        return a
    with pysam.AlignmentFile(bam, "wb", header=hdr) as B:
        for i in np.argsort(start):
            B.write(mate(f"f{i}", start[i], L[i], True))
        for i in range(30): B.write(mate(f"dup{i}", 20000 + i, 170, True, flag_extra=0x400))
        for i in range(30): B.write(mate(f"lowq{i}", 30000 + i, 170, True, mapq=5))
        for i in range(30): B.write(mate(f"se{i}", 40000 + i, 0, True, paired=False))
    se_bam = f"{d}/se.bam"
    with pysam.AlignmentFile(se_bam, "wb", header=hdr) as B:
        for i in range(50): B.write(mate(f"s{i}", 1000 + i, 0, True, paired=False))
    fr, tally = SF.fragments_from_bam(bam); ok_reader = tally["used"] == N and len(fr.get("chr1", ([], []))[0]) == N
    # the tiny atlas v3: CpGs every 100 bp, x by half, each cell's unique bare runs of 3 CpGs at its centres
    cpos = np.arange(100, chrom_len, 100); cpg = np.arange(1, len(cpos) + 1); x250 = np.tile(np.where(cpos >= half, xloose, xfirm) * 250, (3, 1)).astype(np.uint16)
    ci = np.searchsorted(cpos, centres); run_lo, run_hi = cpg[ci - 1], cpg[ci + 1]
    percell = dict(cells=np.array(cells), cls=np.zeros((3, 1), np.int8), x250=np.zeros((3, 1), np.uint16), lvl=np.zeros((3, 1), np.uint16), cpg=np.array([1]),
                   run_lo=run_lo, run_hi=run_hi, run_cell=owner.astype(np.int64), run_kind=np.full(n_c, 2), allbare=np.array([], np.int64))
    r = _atlas(tempfile.mkdtemp(), cells, cpg, cpos, x250=x250, percell=percell)
    ref = dict(np.load(f"{r}/tier0/percell_ref_v3.npz")); maps = SF.atlas_fragment_maps({}, r=r, chroms=("chr1",), ref=ref)
    xa = SF._x_lookup(maps["pos"], maps["x"])
    F1 = SF.size_profile(fr, xa); F2 = SF.footprint(fr, maps["sites"]); F3 = SF.sharpness(fr, xa)
    dv = [dict(cell=c, share=s, interval_95=[s - 0.04, s + 0.04]) for c, s in zip(cells, (0.45, 0.35, 0.20))]; F4 = SF.discordance(F2, dv)
    # known answers
    ok1 = all(_within(F1["domains"][k]["ratio"], p / (1 - p), F1["domains"][k]["ratio_se"]) for k, p in (("firm", ps_firm), ("loose", ps_loose)))
    ok1 = ok1 and F1["short"] == int(short.sum()) and F1["long"] == int((~short).sum())
    ok2 = all(_within(F2["cells"][c]["footprint"], Dmax * share[i], F2["cells"][c]["footprint_se"]) and _within(F2["cells"][c]["share"], share[i], F2["cells"][c]["share_se"]) for i, c in enumerate(cells))
    e_firm = _expected_circ_sd(sig_firm, phase, ks, 100, 146); e_loose = _expected_circ_sd(sig_loose, phase, ks, 100, 146)
    ok3 = _within(F3["domains"]["firm"]["phase_sd_bp"], e_firm, F3["domains"]["firm"]["phase_sd_se_bp"]) and _within(F3["domains"]["loose"]["phase_sd_bp"], e_loose, F3["domains"]["loose"]["phase_sd_se_bp"])
    ok4 = all(_within(F4["cells"][c]["delta"], share[i] - dv[i]["share"], F4["cells"][c]["delta_se"]) for i, c in enumerate(cells))
    # wiring: .pat only, single-end, hg38
    o = {"cell_shares": {"cells": dv}}
    c_pat = SF.channel(types.SimpleNamespace(pat=None, bam=None, fragment_bam=None, assembly="hg19"), o)
    c_se = SF.channel(types.SimpleNamespace(pat=None, bam=se_bam, fragment_bam=None, assembly="hg19"), o)
    c_38 = SF.channel(types.SimpleNamespace(pat=None, bam=bam, fragment_bam=None, assembly="hg38"), o)
    ok5 = all(c_pat[k]["status"] == "NOT_AVAILABLE" and ".pat" in c_pat[k]["reason"] and not any(isinstance(v, (int, float)) and not isinstance(v, bool) for kk, v in c_pat[k].items() if kk not in ("name",)) for k in ("F1", "F2", "F3", "F4"))
    ok5 = ok5 and all(c_se[k]["status"] == "NOT_AVAILABLE" and "single-end" in c_se[k]["reason"] for k in ("F1", "F2", "F3", "F4"))
    ok5 = ok5 and c_38["F1"]["status"] == "OK" and c_38["F1"]["domains"]["status"] == "NOT_AVAILABLE" and c_38["F2"]["status"] == "NOT_AVAILABLE" and "hg19" in c_38["F2"]["reason"]
    info = dict(fragments=N, reader=dict(tally, planted=N, ok=ok_reader),
                F1=dict(firm=F1["domains"]["firm"], loose=F1["domains"]["loose"], planted=dict(firm=round(ps_firm / (1 - ps_firm), 4), loose=round(ps_loose / (1 - ps_loose), 4))),
                F2={c: (F2["cells"][c]["footprint"], F2["cells"][c]["footprint_se"], F2["cells"][c]["share"], round(float(Dmax * share[i]), 3), float(share[i])) for i, c in enumerate(cells)},
                F3=dict(firm=(F3["domains"]["firm"]["phase_sd_bp"], F3["domains"]["firm"]["phase_sd_se_bp"], round(float(e_firm), 4)),
                        loose=(F3["domains"]["loose"]["phase_sd_bp"], F3["domains"]["loose"]["phase_sd_se_bp"], round(float(e_loose), 4))),
                F4={c: (F4["cells"][c]["delta"], F4["cells"][c]["delta_se"], round(float(share[i] - dv[i]["share"]), 3)) for i, c in enumerate(cells)},
                checks=dict(reader=ok_reader, F1=ok1, F2=ok2, F3=ok3, F4=ok4, not_available_routes=ok5))
    return ok_reader and ok1 and ok2 and ok3 and ok4 and ok5, info


def W_FRAG_PAT(seed=23, n_held=60000, n_bare=40000, n_mark=6000, bg_rate=0.003, loss_factor=1.6):
    import stage_fragments as SF, stage_law_constants as LC, stage_law_sphere as LS, stage_iamcell_atlas as V3, stage_percell_law as PL
    import pandas as pd
    rng = np.random.default_rng(seed); cells = ["cd4 t cells", "cd8 t cells", "monocytes"]; share = np.array([0.3, 0.2, 0.5])
    dic = {"cd4 t cells": dict(L=0.15, kappa=0.80), "cd8 t cells": dict(L=0.20, kappa=0.85), "monocytes": dict(L=0.25, kappa=0.90)}
    NA, NB, NC = 2000, 1000, 3000; N = NA + NB + NC + 1000; cpg = np.arange(1, N + 1); pos = cpg * 50
    cls = np.zeros((3, N), np.int8); cls[:, :NA] = 1; cls[:, NA:NA + NB] = 2; cls[:, NA + NB:] = 3
    x250 = (rng.uniform(0.1, 0.9, (3, N)) * 250).astype(np.uint16); x = np.clip(x250 / 250.0, 1e-3, 1.0)
    allbare = cpg[NA:NA + NB]
    percell = dict(cells=np.array(cells), cls=cls[:, :1], x250=x250[:, :1], lvl=np.zeros((3, 1), np.uint16), cpg=np.array([1]), run_lo=np.array([1]), run_hi=np.array([1]),
                   run_cell=np.array([0]), run_kind=np.array([1]), allbare=allbare)
    r = _atlas(tempfile.mkdtemp(), cells, cpg, pos, cls=cls, x250=x250, dictionary=dic, percell=percell)
    def qbis(e):   # per-call loss from q(1 - q)^2 = e, solved here by bisection, independently of the chain
        lo = np.zeros_like(e); hi = np.full_like(e, 1 / 3)
        for _ in range(60): m = (lo + hi) / 2; f = m * (1 - m) ** 2 - e; lo = np.where(f < 0, m, lo); hi = np.where(f < 0, hi, m)
        return (lo + hi) / 2
    q = np.stack([qbis(LC.EPS_LAB(LC.EPS_DOMAIN(x[g], dic[c]["L"]))) for g, c in enumerate(cells)])
    s = np.stack([LC.STRAY_DOMAIN(x[g], dic[c]["L"], dic[c]["kappa"]) for g, c in enumerate(cells)])
    # the Deconvolver's markers: 300 CpGs in the third region, one cell high at each
    mk = cpg[NA + NB: NA + NB + 300]; typ = np.arange(300) % 3; mu = np.full((300, 3), 0.1); mu[np.arange(300), typ] = 0.9
    dref = (pd.DataFrame(mu, index=[str(v) for v in mk], columns=cells), cells)
    def draw(factor):
        lines = []; owner = rng.choice(3, n_held + n_bare + n_mark, p=share); k = 0
        for _ in range(n_held):
            g = owner[k]; k += 1; a = int(rng.integers(1, NA - 12)); qq = np.clip(q[g, a - 1:a + 11] * factor, 0, 1)
            lines.append(f"chr1\t{a}\t{''.join('T' if u < v else 'C' for u, v in zip(rng.random(12), qq))}\t1")
        nfull = 0
        for _ in range(n_bare):
            g = owner[k]; k += 1; a = int(rng.integers(NA + 1, NA + NB - 8))
            if rng.random() < bg_rate: pat = "C" * 8; nfull += 1
            else: pat = "".join("C" if u < v else "T" for u, v in zip(rng.random(8), s[g, a - 1:a + 7]))
            lines.append(f"chr1\t{a}\t{pat}\t1")
        mcount = np.zeros(3)
        for _ in range(n_mark):
            g = owner[k]; k += 1; mcount[g] += 1; a = int(rng.integers(0, 300 - 6)); i0 = int(mk[a])
            lines.append(f"chr1\t{i0}\t{''.join('C' if u < v else 'T' for u, v in zip(rng.random(6), mu[a:a + 6, g]))}\t1")
        return lines, nfull, mcount
    os.environ["IAMCELL_ATLAS"] = r; V3._sha_ok.clear()
    try:
        params = PL.cell_params(cells); T = SF.atlas_tables(cells, params, chroms=("chr1",), allbare=PL.load_ref()["allbare"])
        sh = {c: float(v) for c, v in zip(cells, share)}
        lines1, nfull1, mc1 = draw(1.0); out1 = SF.pat_pass(lines1, sh, T, dref, L=0.2)
        lines2, _, _ = draw(loss_factor); out2 = SF.pat_pass(lines2, sh, T, dref, L=0.2)
        # the chain's call on a .pat file: per-molecule readings through the atlas loader; F1-F4 not available; the old cut-off keys removed
        d = tempfile.mkdtemp(); pat = f"{d}/s.pat"; open(pat, "w").write("\n".join(lines1[:3000] + lines1[n_held:n_held + 3000]) + "\n")
        o = {"cell_shares": {"cells": [dict(cell=c, share=float(v)) for c, v in zip(cells, share)]}, "iam_a": {"count": {"loose_share": 0.2, "mol_low_share": 0.3, "mol_mid_share": 0.1}}}
        ch = SF.channel(types.SimpleNamespace(pat=pat, bam=None, fragment_bam=None, assembly="hg19"), o)
    finally:
        os.environ.pop("IAMCELL_ATLAS", None)
    # known answers
    A = out1["assignment"]; tot = mc1.sum(); okA = all(_within(A["cells"][c]["assigned_share"], mc1[i] / tot, np.sqrt(share[i] * (1 - share[i]) / tot)) for i, c in enumerate(cells))
    S = out1["siblings"]["pairs"].get("cd4 t cells | cd8 t cells", {}); tf = mc1[0] / (mc1[0] + mc1[1])
    okS = S.get("status") == "OK" and _within(S["first_fraction"], tf, S["first_fraction_se"]) and len(out1["siblings"]["pairs"]) == 1
    R1, R2 = out1["loss_runs"], out2["loss_runs"]
    okR = _within(R1["ratio"], 1.0, R1["ratio_se"]) and R1["state"] == "within counting (k = 2)" and R2["state"] == "exceedance above" and R2["ratio"] > 1
    Bg = out1["background"]; nb_calls = n_bare * 8
    okB = _within(Bg["excess_per_million"], 1e6 * nfull1 * 8 / nb_calls * (1 - Bg["law_stray_per_million"] / 1e6), Bg["excess_se_per_million"]) and Bg["calls"] == nb_calls \
          and Bg["fully_written_molecules_per_million"] == round(1e6 * nfull1 / n_bare, 3) and Bg["whole_fragment_written_share"] == 1.0 \
          and Bg["law_stray_per_million"] < Bg["written_calls_per_million"]
    # U/X/M on the law: molecules of 10 calls drawn from the three law states (levels from the law module, through the same per-call relation)
    L = 0.2; ql = float(qbis(np.array([LC.EPS_LAB(LC.EPS_DOMAIN(LC.L_STAR, L))]))[0]); lev = dict(held=1 - ql, bare=float(LC.STRAY_DOMAIN(LC.L_STAR, L, LC.KAPPA_POOLED)), coin=0.5)
    st = rng.choice(["held", "bare", "coin"], 20000, p=[0.5, 0.3, 0.2]); ul = [f"chr1\t{N + 10}\t{''.join('C' if u < lev[z] else 'T' for u in rng.random(10))}\t1" for z in st]
    U = SF.pat_pass(ul, {}, None, None, L=L)["uxm"]; tru = {k: float(np.mean(st == v)) for k, v in (("U", "bare"), ("M", "held"), ("X", "coin"))}
    okU = all(_within(U[k], tru[k], U[k + "_se"]) for k in ("U", "M", "X"))
    okC = all(ch[k]["status"] == "NOT_AVAILABLE" and ".pat" in ch[k]["reason"] for k in ("F1", "F2", "F3", "F4")) and ch["removed_from_count"] == ["mol_low_share", "mol_mid_share"] \
          and "mol_low_share" not in o["iam_a"]["count"] and ch["loss_runs"]["status"] == "OK" and ch["background"]["status"] == "OK" and ch["uxm"]["status"] == "OK" \
          and ch["windows"]["status"] == "OK"
    bad_words = [w for w in ("healthy", "IAM-A", "Met-A", "C-Score") if w.lower() in json.dumps(ch).lower()]
    info = dict(assignment={c: (A["cells"][c]["assigned_share"], round(float(mc1[i] / tot), 4)) for i, c in enumerate(cells)}, max_posterior=A["max_posterior"],
                siblings=dict(read=S.get("first_fraction"), se=S.get("first_fraction_se"), planted=round(float(tf), 4)),
                loss_runs=dict(planted_on_law=(R1["ratio"], R1["ratio_se"], R1["state"]), planted_x1_6=(R2["ratio"], R2["ratio_se"], R2["state"])),
                background=dict(excess_per_million=Bg["excess_per_million"], se=Bg["excess_se_per_million"], law_stray_per_million=Bg["law_stray_per_million"],
                                planted_full=nfull1, fully_written_per_million=Bg["fully_written_molecules_per_million"]),
                uxm=dict(read={k: U[k] for k in ("U", "M", "X")}, planted={k: round(v, 4) for k, v in tru.items()}),
                channel=dict(removed=ch["removed_from_count"], windows=ch["windows"].get("cpgs_per_window"), retired_words=bad_words),
                checks=dict(assignment=okA, siblings=okS, loss_runs=okR, background=okB, uxm=okU, chain_call=okC, words=not bad_words))
    return okA and okS and okR and okB and okU and okC and not bad_words, info


def W_FRAG_DENSITY():
    import stage_fragments as SF, stage_q2_selfref as Q2, stage_law_constants as LC
    E = Q2.STANDARD_DENSITY_MIX["edges"]; W = Q2.STANDARD_DENSITY_MIX["share"]
    rates = [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07]; opp = [1000, 8000, 30000, 60000, 80000, 120000, 40000, 20000, 3000]
    H = {f"{E[b]}-{E[b + 1]}": [rates[b] * opp[b], opp[b]] for b in range(9)}
    cf = dict(status="OK", A_control_free=1.2, law=dict(A_law_errors=5000))
    hs = sum(w * r for w, r in zip(W, rates)) / sum(W); raw = sum(r * o for r, o in zip(rates, opp)) / sum(opp); want = 1.2 * hs / raw
    out = SF.density_on_law(dict(held_by_density=H), cf)
    ok1 = out["status"] == "OK" and abs(out["maintenance_error_rate_std"] - round(want, 4)) < 1e-9 and abs(out["composition_factor"] - round(hs / raw, 5)) < 1e-9
    hw = float(LC.OPERATING_HALFWIDTH(float(np.sqrt(sum(w * w * r / o for w, r, o in zip(W, rates, opp)) / sum(W) ** 2 / hs ** 2 + 1 / 5000)), LC.SD_PERSON_LN_HELD))
    ok1 = ok1 and abs(out["operating_halfwidth_ln"] - round(hw, 5)) < 1e-9
    H2 = {k: v for k, v in H.items() if not k.startswith(("5-", "6-"))}; out2 = SF.density_on_law(dict(held_by_density=H2), cf)
    out3 = SF.density_on_law({}, cf); out4 = SF.density_on_law(dict(held_by_density=H), {})
    ok2 = out2["status"] == "NOT_ASSESSABLE" and out3["status"] == "NOT_AVAILABLE" and "--q2-positions" in out3["reason"] and out4["status"] == "NOT_AVAILABLE"
    return ok1 and ok2, dict(read=out["maintenance_error_rate_std"], hand=round(want, 4), factor=out["composition_factor"], state=out["state"],
                             low_cover=out2.get("reason"), no_positions=out3["reason"], no_control_free=out4["reason"])


FRAGMENT_CHECKS = dict(W_FRAG_WINDOWS=W_FRAG_WINDOWS, W_FRAG_BAM=W_FRAG_BAM, W_FRAG_PAT=W_FRAG_PAT, W_FRAG_DENSITY=W_FRAG_DENSITY)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(FRAGMENT_CHECKS); bad = 0
    for k in pick:
        try: ok, info = FRAGMENT_CHECKS[k]()
        except Exception as e:
            import traceback; ok, info = False, dict(error=repr(e)[:300], tb=traceback.format_exc()[-1500:])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks_fragments: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
