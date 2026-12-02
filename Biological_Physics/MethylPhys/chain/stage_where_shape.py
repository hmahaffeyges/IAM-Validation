"""'Where it changed' for coupling (adjacent loss pairs along a molecule) and run lengths (runs of 2 or more losses), by window of consecutive
Law Sphere units along one chromosome (WINDOWS: 2,000 and 10,000 units). One pass over the sample's molecules by the chain's own rules
(stage_q2_selfref.count_pat: the held molecules of the b side, at least QUAL_MIN_CALLS calls and QUAL_MIN_METH methylated; a molecule belongs to the
unit of its first CpG): per window the observed pairs and runs and their independent-placement expectation (k(k-1)/L; _runs_expected).
Expected for the sample: its own independent-placement expectation x the mix of the healthy types' window ratios in its Deconvolver shares x the
sample's own overall ratio (so a change spread over the whole genome is absorbed and only local change is called). Each window is read against its
own healthy spread: the variance of its leave-one-out z over the 156 healthy atlas libraries, floored at counting noise (where_shape_ref_v1.npz,
built by build_where_shape.py). Negative binomial upper tail, Benjamini-Hochberg 5 % per window size and reading; a detection limit at the median
window. Nothing fitted."""
import os, gzip, json, numpy as np
WDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Where")
REF_PARTS = (os.path.join(WDIR, "where_shape_ref_v1.part1"), os.path.join(WDIR, "where_shape_ref_v1.part2"))   # the file in two parts (each edit carries one)
WINDOWS = (2000, 10000); READ = {"coupling": ("pairs_obs", "pairs_exp"), "run_lengths": ("run2_obs", "run2_exp")}; FDR = 0.05; TOP = 50

def unit_windows(win_units):
    """Each Law Sphere unit's window: units in order of their first CpG, cut every win_units along one chromosome (-1: none)."""
    import stage_law_sphere as LS
    Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Seq_Atlas", "law_sphere", "units.npz"))
    um = LS.unit_map(Z["isl_first"], Z["isl_last"], int(Z["block"][0]), int(Z["n_cpg"][0])); n = len(um) - 2; uid = um[1:n + 1]; nU = int(uid.max()) + 1
    first = np.full(nU, n + 1); np.minimum.at(first, uid, np.arange(1, n + 1))
    J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "IAM_A_Positions", "hg19_cpg_chrom_ranges.json")))
    rg = next(v for v in J.values() if isinstance(v, dict) and "chr1" in v); cs = np.array(sorted(int(v[0]) for v in rg.values()))
    chrom = np.searchsorted(cs, first, side="right"); order = np.argsort(first); win = np.full(nU, -1); g = 0
    for c in np.unique(chrom):
        q = order[chrom[order] == c]
        for i in range(0, len(q), win_units): win[q[i:i + win_units]] = g; g += 1
    return um, win, g

def count_units(lines, um):
    """Per-unit shape counts from molecule lines (.pat: chrom, first CpG index, pattern, count)."""
    import stage_q2_selfref as Q2
    nU = int(um.max()) + 1; A = {k: np.zeros(nU) for k in ("pairs_obs", "pairs_exp", "run2_obs", "run2_exp", "held_b")}
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, n = int(p[1]), int(p[3]); s = [x for x in p[2] if x != "."]
        if i >= len(um) or len(s) < Q2.QUAL_MIN_CALLS or s.count("C") < Q2.QUAL_MIN_METH * len(s): continue
        u = um[i]; L = len(s); t = s.count("T")
        A["held_b"][u] += n; A["pairs_obs"][u] += n * sum(1 for q in range(1, L) if s[q] == "T" and s[q - 1] == "T"); A["pairs_exp"][u] += n * t * (t - 1) / L
        rl = 0; r2 = 0
        for c in s + ["C"]:
            if c == "T": rl += 1
            elif rl: r2 += rl >= 2; rl = 0
        A["run2_obs"][u] += n * r2
        if t: A["run2_exp"][u] += n * sum(Q2._runs_expected(L, t)[1:])
    return A

def pval_w(obs, E, phi):
    """Negative binomial upper tail with each window's own measured phi (Poisson where phi is 1)."""
    from scipy.stats import nbinom, poisson
    p = np.where(phi <= 1.0001, poisson.sf(obs - 1, E), 1.0); m = phi > 1.0001
    if m.any(): r = E[m] / (phi[m] - 1); p[m] = nbinom.sf(obs[m] - 1, r, r / (r + E[m]))
    return np.clip(p, 1e-300, 1)

def read_window(W, w, ratio, phi, nW):
    """One reading at one window size. W: per-window observed and expected; w: the sample's shares on the atlas types; ratio, phi: the reference."""
    import stage_where as SW
    o, x = W
    Wt = np.where(np.isfinite(ratio), w[:, None], 0.0); r = np.nansum(np.nan_to_num(ratio) * Wt, 0) / np.maximum(Wt.sum(0), 1e-12); ok = (Wt.sum(0) > 0) & np.isfinite(phi)
    s = o[ok].sum() / max((x * r)[ok].sum(), 1e-12); E = np.where(ok, x * r * s, 0); m = ok & (E > 0)
    if not m.any(): return dict(status="NOT_RUN", reason="no window with a healthy reference and an expected count")
    p = np.ones(nW); p[m] = pval_w(o[m], E[m], phi[m]); keep, qv, cut = SW.bh(p[m]); idx = np.where(m)[0][keep]
    em = float(np.median(E[m])); pm = float(np.median(phi[m])); ks = np.arange(int(np.ceil(em)), int(np.ceil(em * 40)) + 2).astype(float)
    pk = pval_w(ks, np.full(len(ks), em), np.full(len(ks), pm)); okk = np.nonzero(pk <= cut)[0]
    pl = [dict(window=int(i), observed=round(float(o[i]), 1), expected=round(float(E[i]), 2), times_expected=round(float(o[i] / E[i]), 2)) for i in idx[np.argsort(-(o[idx] / E[idx]))]]
    return dict(status="OK", tested=int(m.sum()), called=int(len(idx)), sample_ratio=round(float(o.sum() / max(x.sum(), 1e-12)), 4), p_cut=float(cut),
                detection_limit=dict(median_expected=round(em, 2), median_phi=round(pm, 2), times_expected=round(float(ks[okk[0]] / em), 2) if len(okk) else None),
                places=pl[:TOP], places_in_bundle=min(len(pl), TOP))

def ref():
    """The reference: the .npz itself, or its two parts joined; ratios and spreads decoded from uint16 (0.001; 65535: none)."""
    import io
    raw = b"".join(open(p, "rb").read() for p in REF_PARTS)   # the reference is kept in two parts and joined here
    Z = np.load(io.BytesIO(raw), allow_pickle=False); out = {}
    for k in Z.files:
        a = Z[k]; out[k] = np.where(a == 65535, np.nan, a / 1000.0) if (k.startswith(("ratio_", "phi_")) and a.dtype == np.uint16) else a
    return out

def read_all(lines, shares, A=None):
    """Every reading at every window size on one sample's molecule lines (b side read); A, the unit counts, when already counted (edit 320)."""
    R = ref(); types = [str(t) for t in R["types"]]
    w = np.array([float(shares.get(t, 0.0)) for t in types]); tot = w.sum()
    if tot <= 0: return dict(status="NOT_RUN", reason="no Deconvolver share on the reference's cell types")
    w = w / tot; um, _, _ = unit_windows(1); A = count_units(lines, um) if A is None else A
    out = dict(status="OK", fdr=FDR, reference="where_shape_ref_v1.npz (156 healthy atlas libraries; each window's own healthy spread)", shares_on_reference=round(float(tot), 4), windows={})
    for wu in WINDOWS:
        _, win, nW = unit_windows(wu); m = win >= 0; res = {}
        for rd, (eo, ee) in READ.items():
            W = (np.bincount(win[m], A[eo][m], nW), np.bincount(win[m], A[ee][m], nW))
            res[rd] = read_window(W, w, R[f"ratio_{rd}_w{wu}"].astype(np.float64), R[f"phi_{rd}_w{wu}"].astype(np.float64), nW)
        out["windows"][str(wu)] = dict(units_per_window=wu, windows=int(nW), **res)
    return out
