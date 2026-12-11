"""'Where it changed' for coupling (adjacent loss pairs along a held molecule) and run lengths (maximal runs of r consecutive losses: r = 2, 3, and
4 or more), by window of consecutive Law Sphere pixels along one chromosome (WINDOWS: 2,000 and 10,000 pixels), read against IAM's Law.
Wiring edit 2026-12-10 (the author's decision): the law holds each methylated CpG by its own paid restore at its own held error eps(x, L); nothing in
the derivation couples one site to its neighbour, so the law's expected point is INDEPENDENCE at each site's own held error. Replaces the window
ratios and spreads measured on atlas libraries (where_shape_ref_v1), which are no longer read.

Counting: one pass over the sample's molecules by the chain's own rules (stage_q2_selfref: b-side lines; a held molecule has at least QUAL_MIN_CALLS
calls and at least QUAL_MIN_METH of them methylated; a molecule belongs to the pixel of its first CpG; adjacency is along the molecule's calls).
Per pixel the held molecules are counted, and every held molecule with at least two losses is kept (first CpG, pattern, count): only those can hold
a pair or a run of two or more.
Expected point: each called CpG's per-call loss q_i from the atlas v3 in the sample's own cell shares (site_q_v3: per share cell that holds the CpG,
q = loss_of_eps(EPS_LAB(eps)), eps = 1 - law_level, the convention of stage_law_sphere.expect_v3; mixed over the share cells that hold it).
The counter keeps a molecule only when it has few enough losses, so a molecule's own count of losses k is taken as given, as the chain's earlier
random-placement expectation did; under independence the k losses then fall on the molecule's calls with probability proportional to the product of
the odds w_i = q_i / (1 - q_i) of the sites lost and the flanking sites held. Expected adjacent pairs and maximal runs of each length are exact sums
of these products (elementary symmetric polynomials of the odds; mol_expect). With equal q along a molecule this is the random placement k(k - 1)/L.
Reading per window and kind: observed / expected (1 = the law; above 1 = losses cluster beyond independent sites). Null: counting (negative binomial,
variance phi x expected, phi the sample's own overdispersion from its two read halves; Poisson where phi is 1), mixed over the law module's
person-to-person width SD_PERSON_LN_HELD in ln of the reading; Benjamini-Hochberg 5 % across windows, per window size and kind. Each window carries
its reading in ln, the operating half-width at k = 2 (OPERATING_HALFWIDTH of the counting standard error and the person width) and exceedance.
Each kind also gets a whole-sample reading with its counting standard error. No control samples; nothing fitted.
Windows are counted in Law Sphere pixels, not kilobases (a pixel is a CpG island or 50 consecutive CpGs outside islands, so a window's length on
the genome varies with CpG density). Each window size therefore also prints the kilobase span its windows cover (window_spans, from the atlas v3
positions): on the genome (first CpG of the window's first pixel to last CpG of its last pixel) and on the sample (the same over the window's
pixels that carry the sample's held molecules), as a median and 5-95 % range over the windows, and for every listed place."""
import os, json, numpy as np
import stage_law_constants as LC   # IAM's Law: every law number and law function by name

WINDOWS = (2000, 10000); FDR = 0.05; TOP = 50; GH_NODES = 9   # Gauss-Hermite nodes for the person-to-person mixture
KINDS = ("coupling", "run_length_2", "run_length_3", "run_length_4plus")


def unit_windows(win_units):
    """Each Law Sphere pixel's window: pixels in order of their first CpG, cut every win_units along one chromosome (-1: none)."""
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


def cpg_pos_v3(n_cpg, r=None):
    """Each CpG's hg19 position from the atlas v3 (the law_level layer's pos column), indexed by CpG (1-based); -1 where the atlas has none.
    None when the atlas v3 is not available."""
    import stage_iamcell_atlas as V3
    r = V3.root(r)
    if r is None: return None
    pos = np.full(n_cpg + 2, -1, np.int64)
    for ch in sorted({f.split("/")[-1][len("law_level_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/law_level/")}):
        P = V3.layer("law_level", ch, [], r=r); i = P["cpg"].to_numpy(np.int64); ok = (i >= 1) & (i <= n_cpg); pos[i[ok]] = P["pos"].to_numpy(np.int64)[ok]
    return pos


def window_spans(win, nW, um, pos, held):
    """Per window, its span in kilobases: on the genome, from the first to the last CpG position of its pixels; on the sample, the same over its
    pixels with held molecules (held > 0). NaN where a window has no positioned CpG (or, on the sample, no read pixel)."""
    n = len(um) - 2; uid = np.asarray(um[1:n + 1], np.int64); p = np.asarray(pos, np.float64)[1:n + 1]; win = np.asarray(win)
    ok = (uid >= 0) & (uid < len(win)) & (p >= 0); uu = uid[ok]; w = win[uu]; m = w >= 0; uu, w, pp = uu[m], w[m], p[ok][m]
    def span(sel):
        lo = np.full(nW, np.inf); hi = np.full(nW, -np.inf); np.minimum.at(lo, w[sel], pp[sel]); np.maximum.at(hi, w[sel], pp[sel])
        return np.where(np.isfinite(lo), (hi - lo) / 1000.0, np.nan)
    return span(np.ones(len(w), bool)), span(np.asarray(held, float)[uu] > 0)


def _span_summary(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v): return dict(windows=0)
    q = np.percentile(v, [5, 50, 95]); return dict(windows=int(len(v)), median_kb=round(float(q[1]), 2), p05_kb=round(float(q[0]), 2), p95_kb=round(float(q[2]), 2))


def count_units(lines, um):
    """Per-pixel held molecules (held_b) from molecule lines (.pat: chrom, first CpG index, pattern, count; b side = odd lines), and the store of
    held molecules with at least two losses (mol_first, mol_pat, mol_n): their observed and expected pairs and runs are read in expect_units."""
    import stage_q2_selfref as Q2
    nU = int(um.max()) + 1; A = dict(held_b=np.zeros(nU)); mf, mp, mn = [], [], []
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, n, pat = int(p[1]), int(p[3]), p[2]; L = len(pat) - pat.count("."); t = pat.count("T")
        if i >= len(um) or L < Q2.QUAL_MIN_CALLS or L - t < Q2.QUAL_MIN_METH * L: continue
        A["held_b"][um[i]] += n
        if t >= 2: mf.append(i); mp.append(pat); mn.append(n)
    A.update(mol_first=np.asarray(mf, np.int64), mol_pat=mp, mol_n=np.asarray(mn, np.float64)); return A


def observed(s):
    """Adjacent loss pairs and maximal loss runs of length 2, 3 and 4 or more along a molecule's calls (s: the calls, C or T)."""
    pairs = sum(1 for j in range(1, len(s)) if s[j] == "T" and s[j - 1] == "T"); runs = [0, 0, 0]; rl = 0
    for c in s + "C":
        if c == "T": rl += 1
        else:
            if rl >= 2: runs[min(rl, 4) - 2] += 1
            rl = 0
    return pairs, runs


def _esp(w, k):
    """Prefix and suffix elementary symmetric polynomials of the odds w, up to degree k: pre[j][m] over w[:j], suf[j][m] over w[j:]."""
    L = len(w); pre = [[1.0] + [0.0] * k]; suf = [None] * (L + 2); suf[L] = [1.0] + [0.0] * k; suf[L + 1] = suf[L]
    for j in range(L):
        a = pre[-1]; pre.append([a[0]] + [a[m] + w[j] * a[m - 1] for m in range(1, k + 1)])
    for j in range(L - 1, -1, -1):
        b = suf[j + 1]; suf[j] = [b[0]] + [b[m] + w[j] * b[m - 1] for m in range(1, k + 1)]
    return pre, suf


def mol_expect(q, k):
    """Expected adjacent loss pairs and maximal runs of length 2, 3 and 4 or more on one molecule whose calls have per-call losses q (in order along
    the molecule) and which carries k losses, under independent sites: the k losses fall with probability proportional to the product of the odds
    of the sites lost, the other sites held (conditional Bernoulli)."""
    w = [x / (1 - x) for x in q]; L = len(w); pre, suf = _esp(w, k); ek = pre[L][k]
    if ek <= 0: return 0.0, [0.0, 0.0, 0.0]
    conv = lambda P, S, m: sum(P[j] * S[m - j] for j in range(m + 1)) if m >= 0 else 0.0
    pairs = sum(w[i] * w[i + 1] * conv(pre[i], suf[i + 2], k - 2) for i in range(L - 1)) / ek; runs = [0.0, 0.0, 0.0]
    for r in range(2, k + 1):
        for a in range(0, L - r + 1):
            pr = 1.0
            for x in w[a:a + r]: pr *= x
            P = pre[a - 1] if a >= 1 else pre[0]; S = suf[a + r + 1] if a + r + 1 <= L else suf[L]
            runs[min(r, 4) - 2] += pr * conv(P, S, k - r) / ek
    return pairs, runs


def site_q_v3(shares, n_cpg, r=None):
    """Each CpG's per-call loss on a held molecule from the atlas v3 in the sample's own shares: per share cell holding the CpG (cls 1),
    q = loss_of_eps(EPS_LAB(1 - law_level)) (stage_law_sphere.expect_v3's convention), mixed over those cells by share; NaN where no share cell holds
    it. Returns (float32 array of length n_cpg + 2, indexed by CpG, 1-based; a record)."""
    import stage_iamcell_atlas as V3, stage_law_sphere as LS
    r = V3.root(r)
    if r is None: return None, dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    s, miss = LS.match_cells(shares, V3.cells(r))
    if not s: return None, dict(status="NOT_RUN", reason="no share cell is a column of the atlas v3", unmatched=miss)
    cols = sorted(s); w = np.array([s[c] for c in cols]); q = np.full(n_cpg + 2, np.nan, np.float32)
    chroms = sorted({f.split("/")[-1][len("law_level_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/law_level/")})
    for ch in chroms:
        Lv = V3.layer("law_level", ch, cols, r=r); K = V3.layer("cls", ch, cols, r=r)
        i = Lv["cpg"].to_numpy(np.int64); ok = (i >= 1) & (i <= n_cpg)
        lv = Lv[cols].to_numpy(np.float64); hl = (K[cols].to_numpy(np.int64) == 1) & np.isfinite(lv)
        qc = np.where(hl, LS.loss_of_eps(LC.EPS_LAB(1 - np.where(hl, lv, 1.0))), 0.0); hw = hl @ w
        with np.errstate(invalid="ignore", divide="ignore"): qi = np.where(hw > 0, (qc @ w) / np.where(hw > 0, hw, 1), np.nan)
        q[i[ok]] = qi[ok]
    return q, dict(status="OK", shares_used={c: round(v, 4) for c, v in s.items()}, unmatched=miss, chromosomes=len(chroms))


def expect_units(A, q, um):
    """Per pixel, observed and expected (independent sites at their own q) pairs and runs, summed over the stored held molecules (count-weighted).
    A site with no q of its own takes the mean of the molecule's other sites; a molecule with none is left out (both counted in the record)."""
    nU = int(um.max()) + 1; O = {k: np.zeros(nU) for k in KINDS}; E = {k: np.zeros(nU) for k in KINDS}; filled = skipped = used = 0
    for i0, pat, n in zip(A["mol_first"], A["mol_pat"], A["mol_n"]):
        idx = [int(i0) + j for j, c in enumerate(pat) if c != "."]; s = "".join(c for c in pat if c != ".")
        if idx[-1] >= len(q): skipped += 1; continue
        qq = np.asarray(q[idx], np.float64); f = np.isfinite(qq) & (qq > 0) & (qq < 1)
        if not f.any(): skipped += 1; continue
        if not f.all(): qq[~f] = qq[f].mean(); filled += 1
        k = s.count("T"); u = um[int(i0)]; pr, ru = observed(s); ep, er = mol_expect(qq.tolist(), k); used += 1
        O["coupling"][u] += n * pr; E["coupling"][u] += n * ep
        for j, nm in enumerate(KINDS[1:]): O[nm][u] += n * ru[j]; E[nm][u] += n * er[j]
    return O, E, dict(molecules_two_or_more_losses=used, sites_filled_from_molecule=filled, molecules_without_law_point=skipped)


def null_p(obs, E, phi, width):
    """Upper-tail p of an observed count: negative binomial with variance phi x mean (Poisson where phi <= 1) at the expected count moved by the
    person-to-person width in ln of the reading (Gauss-Hermite mixture)."""
    from numpy.polynomial.hermite_e import hermegauss
    from scipy.stats import nbinom, poisson
    obs, E = np.asarray(obs, float), np.asarray(E, float); t, wt = hermegauss(GH_NODES); wt = wt / wt.sum(); p = np.zeros(len(obs))
    for tj, wj in zip(t, wt):
        mu = E * np.exp(width * tj)
        if phi <= 1.0001: p += wj * poisson.sf(obs - 1, mu)
        else: rr = mu / (phi - 1); p += wj * nbinom.sf(obs - 1, rr, rr / (rr + mu))
    return np.clip(p, 1e-300, 1)


def reading(O, E, phi, width):
    """Observed / expected, its counting standard error (phi), and the operating half-width in ln at k = 2."""
    O, E = float(O), float(E)
    if E <= 0: return dict(observed=O, expected=E, reading=None)
    se_ln = np.sqrt(phi / E); hw = float(LC.OPERATING_HALFWIDTH(se_ln, width)); rd = O / E
    return dict(observed=round(O, 1), expected=round(E, 3), reading=round(rd, 4), reading_se_at_law=round(float(se_ln), 4),
                operating_halfwidth_ln=round(hw, 4), exceedance=bool(O > 0 and np.log(rd) > hw))


def read_window(O, E, phi, width):
    """One kind at one window size: windows with an expected count are tested; Benjamini-Hochberg across windows; the detection limit at the median."""
    import stage_where as SW
    m = E > 0; idx = np.where(m)[0]
    if not len(idx): return dict(status="NOT_RUN", reason="no window with an expected count")
    p = null_p(O[idx], E[idx], phi, width); keep, qv, cut = SW.bh(p); sel = np.where(keep)[0]
    with np.errstate(divide="ignore"): rd = np.log(np.maximum(O[idx], 1e-300) / E[idx])
    hw = LC.OPERATING_HALFWIDTH(np.sqrt(phi / E[idx]), width); sel = sel[np.argsort(-rd[sel])]
    em = float(np.median(E[idx])); ks = np.arange(int(np.ceil(em)), int(np.ceil(em * 40)) + 2).astype(float); pk = null_p(ks, np.full(len(ks), em), phi, width); okk = np.nonzero(pk <= cut)[0]
    pl = [dict(window=int(idx[j]), observed=round(float(O[idx[j]]), 1), expected=round(float(E[idx[j]]), 2), times_expected=round(float(O[idx[j]] / E[idx[j]]), 3),
               reading_ln=round(float(rd[j]), 4), operating_halfwidth_ln=round(float(hw[j]), 4), exceedance=bool(rd[j] > hw[j]), q=float(qv[j]), p=float(p[j])) for j in sel]
    return dict(status="OK", tested=int(len(idx)), called=int(len(sel)), called_beyond_operating_limit=int(sum(pl_["exceedance"] for pl_ in pl)), p_cut=float(cut),
                whole=reading(O[idx].sum(), E[idx].sum(), phi, width),
                detection_limit=dict(median_expected=round(em, 2), times_expected=round(float(ks[okk[0]] / em), 2) if len(okk) else None),
                places=pl[:TOP], places_in_bundle=min(len(pl), TOP))


def read_all(lines, shares, A=None, phi=None, q=None, um=None, windows=None, atlas=None, pos=None):
    """Every kind at every window size on one sample. lines: the sample's molecule lines; shares: the Deconvolver's; A: the counts when already made
    (stage_prefetch); phi: the sample's overdispersion (measure_phi's record or a number); q, um, windows ({size: (window of each pixel, count)}),
    atlas and pos (each CpG's position): given by the planted check, otherwise built here (site_q_v3, unit_windows, cpg_pos_v3)."""
    import stage_where as SW
    ph, phrec = SW._phi_of(phi); width = LC.SD_PERSON_LN_HELD
    if um is None: um, _, _ = unit_windows(1)
    qrec = dict(status="OK", source="given")
    if q is None: q, qrec = site_q_v3(shares, len(um) - 2, r=atlas)
    if q is None: return dict(status=qrec.get("status", "NOT_RUN"), reason=qrec.get("reason"))
    A = count_units(lines, um) if A is None else A
    if "mol_pat" not in A: return dict(status="NOT_RUN", reason="the molecule counts were made by an earlier counter (no stored molecules); re-run without the prefetch")
    O, E, mrec = expect_units(A, q, um)
    out = dict(status="OK", fdr=FDR, overdispersion=phrec, person_width=dict(name="SD_PERSON_LN_HELD", value=width), sites=qrec, molecules=mrec,
               expected="the law's independence at each CpG's own held error (atlas v3, the sample's own shares); a molecule's own count of losses given",
               whole={k: reading(O[k].sum(), E[k].sum(), ph, width) for k in KINDS}, windows={})
    if windows is None: windows = {wu: unit_windows(wu)[1:] for wu in WINDOWS}
    if pos is None:
        try: pos = cpg_pos_v3(len(um) - 2, r=atlas)
        except Exception: pos = None
    for wu, (win, nW) in windows.items():
        m = win >= 0; res = {}
        for kd in KINDS:
            res[kd] = read_window(np.bincount(win[m], O[kd][m], nW), np.bincount(win[m], E[kd][m], nW), ph, width)
        if pos is not None:   # 2026-12-11: windows are pixels; the kilobases each covers, on the genome and on the sample
            gk, rk = window_spans(win, nW, um, pos, A["held_b"])
            span = dict(genome=_span_summary(gk), on_sample=_span_summary(rk), basis="hg19 positions of the atlas v3; on the sample: the window's pixels with held molecules")
            for kd in KINDS:
                for pl in (res[kd].get("places") or []):
                    j = pl["window"]; pl["span_kb"] = None if not np.isfinite(gk[j]) else round(float(gk[j]), 2); pl["span_kb_on_sample"] = None if not np.isfinite(rk[j]) else round(float(rk[j]), 2)
        else: span = dict(status="NOT_AVAILABLE", reason="no CpG positions (atlas v3 not available)")
        out["windows"][str(wu)] = dict(units_per_window=wu, pixels_per_window=wu, windows=int(nW), kb_span=span, **res)
    return out
