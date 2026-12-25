"""The atlas layers read as readings (wiring edit 2026-12-10, family: the atlas layers; register ### WIRE-ATLAS-LAYERS).

Every layer is read from Atlas_IAMCell_v3 through stage_iamcell_atlas (manifest size and sha256 checked before any read; no fallback to an
older atlas). Every law number comes from the law module (stage_law_constants) through its own functions; nothing here is fitted and no
control samples enter. One stage call, read(), writes the bundle key atlas_layers:

  constitutive_background  maintenance error rate at the constitutively methylated background: the CpGs every classed atlas cell holds
                           (tier0/percell_ref_v3.npz, array allheld; at least 50 classed cells, none bare or loose). Since 2026-12-11 (A4) the
                           sample's qualifying molecules lying wholly there, read on the counter's EXACT expectation (F702: each call at each
                           present cell's per-call loss from EPS_DOMAIN at the CpG's own looseness and the cell's L, mixed by share x P(qualify)),
                           on the atlas laboratory's term, A_CONTROL_FREE(observed rate, exact expected rate); its counting standard
                           error; the operating half-width OPERATING_HALFWIDTH(se of ln reading, SD_PERSON_LN_HELD); an exceedance when the
                           reading lies beyond it. It reads whatever DNA is present without naming its cell.
  identifier_stack         per atlas cell, signal stacking over its stable identifiers (tier0/identifiers_stable.parquet: identifiers that
                           are stable across persons with brilliance at 30 calls of at least 1): the matched filter
                               f = sum_i w_i sgn(l_i - o_i) (k_i - n_i o_i) / sum_i w_i n_i |l_i - o_i|
                           with w_i = brill10 (the atlas's stacking weight), l_i the law's level for the cell (law_level), o_i the other
                           cells' mean (others_mean, measured layout), k_i of n_i the sample's methylated calls; the counting error of f;
                           S_X = sum_i w_i k_i (the weighted written calls) beside its value with none of the cell's DNA, sum_i w_i n_i o_i.
  person_covariance        each cell's correlation of person differences at lags 1, 2, 5, 10, 25, 50, 100 CpGs (tier0/dictionary.json,
                           person_covariance_by_lag; measured by role, from noise map 1 with the counting part removed on the diagonal), and
                           the factor by which a sum over n consecutive CpGs carries person variance, 1 + 2 sum_{k<n} (1 - k/n) rho(k), at
                           the chain's pixel size (rho between measured lags held at the nearer measured lag below; beyond 100 CpGs at the
                           value at 100).
  noise_source             each cell's person variance (tier1 sigma2): its own donor halves, or borrowed from the cells with halves in the
                           same (class, level decile, territory) (tier0/libraries.csv: a cell's used libraries carry both halves A and B).
  set_aside                the sample's calls on each mask bit of tier1 sites (bits named in tier0/dictionary.json mask_bits); the readings
                           above leave out chrX, chrY, chrM and allelic candidates (sex chromosomes are read on their own tracks; an allelic
                           half is a fact of the genome, not the upper fixed point).
  lab_split                the laboratory-split map (tier0/labsplit; the atlas laboratory against a second laboratory, GSE173787, on the same
                           cell types): per cell type the mean z^2 per side, the share of units with |z| > 3 and the held-side ln ratio, and
                           the Locator's called places annotated with each cell type's z at their unit (z = d / sqrt(counting + person
                           variance), per unit of the Law Sphere). It calibrates the laboratory term: a uniform shift is the laboratory's
                           term; places where z is large are where a regional calibration would apply.
  purity_rule              rule K18 (F663): coefficients read across a type's atlas libraries use only libraries at purity >= PURITY_MIN
                           (tier0/libraries.csv); the libraries left out are named (wiring 2026-12-11). Applied in noise_source here and in
                           stage_lawprint.type_points; the dictionary's per-cell numbers (L, kappa, covariance) were built by the atlas v3 from
                           libraries at purity >= 0.85 (its README).
  loose_firm_domains       AT11 (wiring 2026-12-11; A4, A5): EACH present cell on its own layout: its loose domains x_c > L_STAR = 1/e and firm
                           domains x_c < L_STAR, each spanning >= DOMAIN_MIN_BP; at the CpGs the cell holds inside each kind, the sample's
                           qualifying molecules lying wholly there read on the counter's exact expectation (every present cell at its own share
                           and atlas law level), A_CONTROL_FREE, with its counting error and operating half-width.
  bare_runs                AT12 (wiring 2026-12-11; A8): runs of >= RUN_MIN_CPGS CpGs bare in every present cell; the sample's stray writing
                           there, less the islands meter's excess (stage_percell_law.meter_excess), against the atlas's law level mixed in the shares.
  published_tables         A6 (2026-12-11): the columns and row counts of the published tier0 loose_domains, runs and dict_runs tables (for the
                           comparison with the chain-formed domains and runs, on Google).
"""
import os, json
import numpy as np
import stage_law_constants as LC
import stage_iamcell_atlas as V3

BLACKLIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Mappability_Blacklist", "hg19-blacklist.v2.bed.gz")
BLACKLIST_BIT, BLACKLIST_NAME = 64, "ENCODE Blacklist v2 (problematic regions)"   # 2026-12-14: regions where reads pile up or cannot be placed uniquely
SET_ASIDE_NAMES = ("chrX", "chrY", "chrM", "allelic candidate", BLACKLIST_NAME)   # names of the mask bits set aside from autosomal readings
PURITY_MIN = 0.85   # rule K18 (F663, 2026-12-08): a coefficient read across a type's atlas libraries uses only libraries at this purity or above (a rule, not a law value)


def _dictionary(r):
    return json.load(open(V3.tier0("dictionary.json", r=r), encoding="utf-8"))


def mask_bits(r):
    """The dictionary's mask bits as {bit: name} and the bits set aside (an OR of the bits whose names are in SET_ASIDE_NAMES)."""
    mb = {int(k): str(v) for k, v in (_dictionary(r).get("mask_bits") or {}).items()}
    if BLACKLIST and os.path.exists(BLACKLIST): mb[BLACKLIST_BIT] = BLACKLIST_NAME   # the chain's own bit, beside the atlas dictionary's
    aside = 0
    for b, nm in mb.items():
        if nm in SET_ASIDE_NAMES: aside |= b
    return mb, aside


def mask_index(r, n):
    """Per CpG index (1-based, arrays of length n + 2) the mask bits of tier1 sites, every chromosome the manifest lists."""
    mk = np.zeros(n + 2, np.uint8); BL = blacklist()
    chroms = sorted(f.split("/")[-1][len("sites_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/sites/"))
    for ch in chroms:
        S = V3.layer("sites", ch, ["mask"], r=r); i = S["cpg"].to_numpy(np.int64); ok = (i >= 1) & (i <= n)
        mk[i[ok]] = S["mask"].to_numpy(np.uint8)[ok]
        if BL is not None and ch in BL and "pos" in S.columns:   # the ENCODE Blacklist v2 regions, by each CpG's hg19 position
            st, en = BL[ch]; pos = S["pos"].to_numpy(np.int64); k = np.searchsorted(st, pos, "right") - 1
            inb = (k >= 0) & (pos < en[np.clip(k, 0, len(en) - 1)]) & ok
            mk[i[inb]] |= np.uint8(BLACKLIST_BIT)
    return mk, chroms


def blacklist():
    """The ENCODE Blacklist v2 (hg19) as {chrom: (starts, ends)}, merged and sorted (BED, 0-based half-open); None when the file is absent."""
    if not BLACKLIST or not os.path.exists(BLACKLIST): return None
    import gzip
    R_ = {}
    for ln in gzip.open(BLACKLIST, "rt"):
        f = ln.split("\t")
        if len(f) >= 3: R_.setdefault(f[0], []).append((int(f[1]), int(f[2])))
    out = {}
    for ch, iv in R_.items():
        iv.sort(); m = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= m[-1][1]: m[-1][1] = max(m[-1][1], b)
            else: m.append([a, b])
        out[ch] = (np.array([x[0] for x in m], np.int64), np.array([x[1] for x in m], np.int64))
    return out


def set_aside_calls(Ccpg, mk, bits):
    """The sample's calls (both halves) on each mask bit."""
    calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); out = {}
    for b, nm in sorted(bits.items()):
        sel = (mk[:len(calls)] & b) > 0; out[nm] = dict(bit=b, cpgs=int(sel.sum()), calls=int(calls[sel].sum()))
    return dict(calls_total=int(calls.sum()), by_bit=out)


MOL_CHUNK = 2_000_000       # molecules per block when every qualifying molecule is walked (memory, not physics)


def _mol_chunks(mols, size=MOL_CHUNK):
    """The counter's qualifying molecules (stage_law_sphere.held_molecules) in blocks: (first molecule, last + 1, calls per molecule, each call's
    CpG number), so the whole library is never expanded call by call at once."""
    Ln = np.asarray(mols["length"], np.int64); St = np.cumsum(Ln) - Ln; P = np.asarray(mols["pos"], np.int64)
    for a in range(0, len(Ln), size):
        b = min(a + size, len(Ln)); s0 = int(St[a]) if b > a else 0; s1 = int(St[b - 1] + Ln[b - 1]) if b > a else 0
        yield a, b, Ln[a:b], P[s0:s1]


def _call_rows(mols, i):
    """One chromosome's genome-ordered CpG numbers i (ascending): the molecules keyed to it (first call inside [i.min, i.max], the Law Sphere's
    rule), their calls per molecule, and each call's row in i (-1 when its CpG is not a row)."""
    Mlen = np.asarray(mols["length"], np.int64); Mfirst = np.asarray(mols["first"], np.int64); Mst = np.cumsum(Mlen) - Mlen
    mi = np.nonzero((Mfirst >= i.min()) & (Mfirst <= i.max()) & (Mlen > 0))[0]
    if not len(mi): return mi, np.zeros(0, np.int64), np.zeros(0, np.int64)
    ln = Mlen[mi]; ci = np.repeat(Mst[mi], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
    pos = np.asarray(mols["pos"], np.int64)[ci]; j = np.clip(np.searchsorted(i, pos), 0, len(i) - 1)
    return mi, ln, np.where(i[j] == pos, j, -1)


def _whole_in(ln, row, member):
    """Per molecule: True when every one of its calls lies on a row where `member` is True (the molecule lies wholly in the set)."""
    mol = np.repeat(np.arange(len(ln)), ln); inside = (row >= 0) & member[np.maximum(row, 0)]
    return (np.bincount(mol, ~inside, len(ln)) == 0) & (ln > 0)


def _calls_of(ln, sel):
    """The call indexes (into a molecule block's calls) of the molecules sel."""
    st = np.cumsum(ln) - ln; return np.repeat(st[sel], ln[sel]) + (np.arange(int(ln[sel].sum())) - np.repeat(np.cumsum(ln[sel]) - ln[sel], ln[sel]))


def _exact_read(mols, idx, E, step, conv=None):
    """The counter's maintenance reading on the molecules idx: their isolated losses over the counter's EXACT expectation (F702;
    stage_law_sphere.exact_sums and exact_ratio, the functions W_EXACT checks), on the atlas laboratory's term (A_CONTROL_FREE), with its counting
    standard error, the operating half-width (OPERATING_HALFWIDTH with SD_PERSON_LN_HELD) and an exceedance beyond it."""
    import stage_law_sphere as LS
    idx = np.asarray(idx, np.int64)
    if not len(idx): return dict(status="NOT_ASSESSABLE", reason="no qualifying molecule lies wholly in these CpGs", molecules=0)
    sub = {k: np.asarray(mols[k])[idx] for k in ("w", "iso", "length")}
    rx = LS.exact_ratio(LS.exact_sums(sub, np.asarray(E, float)[idx], np.zeros(len(idx), np.int64), 1, step=step), conv=conv)   # 2026-12-25: measured non-conversion only
    if rx is None: return dict(status="NOT_ASSESSABLE", reason="nothing is expected on these molecules", molecules=float(sub["w"].sum()))
    A = float(LC.A_CONTROL_FREE(rx["rate_obs"], rx["rate_exp"])); se = float(LC.A_CONTROL_FREE(rx["raw_se"], 1.0))
    out = dict(status="OK", maintenance_error_rate=rx["rate_obs"], law_rate_exact=rx["rate_exp"], reading=round(A, 4), reading_se=round(se, 4),
               isolated_losses=rx["obs"], expected_losses=round(rx["exp"], 3), chances=rx["ch"], molecules=rx["molecules"], expectation_step=rx["step"])
    if A > 0:
        hw = float(LC.OPERATING_HALFWIDTH(se / A, LC.SD_PERSON_LN_HELD)); lnA = float(np.log(A))
        out.update(operating_halfwidth_ln=round(hw, 4), operating_range=[round(float(np.exp(-hw)), 4), round(float(np.exp(hw)), 4)],
                   exceedance=("above the upper operating limit (more writing)" if lnA > hw else ("below the lower operating limit" if lnA < -hw else None)))
    return out


def _exact_cells(shares, D):
    """The present cells matched to the atlas dictionary (share > 0), their shares renormalised, and those at or above the exact mixture's
    minimum share (stage_law_sphere.EXACT_MIN_SHARE, renormalised; the Law Sphere's rule)."""
    import stage_law_sphere as LS
    by = {str(c).strip().lower(): c for c in D}; f = {}
    for c, v in (shares or {}).items():
        k = by.get(str(c).strip().lower())
        if k is not None and v and float(v) > 0: f[k] = f.get(k, 0.0) + float(v)
    tot = sum(f.values()) or 1.0; f = {c: v / tot for c, v in f.items()}
    ex = {c: v for c, v in f.items() if v >= LS.EXACT_MIN_SHARE}; te = sum(ex.values()) or 1.0
    return f, {c: v / te for c, v in ex.items()}


def constitutive_background(Ccpg, r, mk=None, aside=0, shares=None, mols=None, conv=None):
    """Maintenance error rate at the CpGs every classed atlas cell holds (all-held; tier0/percell_ref_v3.npz), read on the counter's EXACT
    expectation (F702; A4, wiring 2026-12-11): the sample's qualifying molecules (stage_law_sphere.held_molecules) lying wholly in the all-held
    CpGs; each call at each present cell's per-call loss q, q = EPS_DOMAIN(x, L) at the CpG's own domain looseness x (atlas v3 x250) and
    the cell's own loose share L (tier0 dictionary), mixed over cells by share x P(qualify) (stage_law_sphere.expect_molecules); observed isolated
    losses over that expectation, on the atlas laboratory's term (A_CONTROL_FREE). Cell types differ by layout only; no control samples. The
    per-CpG form (held errors over held opportunities against the mixed held error) is gone from the output: on mixtures it read off 1 (W_EXACT)."""
    import stage_law_sphere as LS
    Z = np.load(V3.tier0("percell_ref_v3.npz", r=r)); ah = np.sort(np.asarray(Z["allheld"], np.int64))
    n = len(Ccpg["opp"]) - 2 if Ccpg is not None else int(ah.max(initial=0))
    ah = ah[(ah >= 1) & (ah <= n)]; n_all = int(len(ah)); left_out = 0
    if mk is not None and aside:
        keep = (mk[ah] & aside) == 0; left_out = int((~keep).sum()); ah = ah[keep]
    out = dict(label="maintenance error rate at the constitutively methylated background (CpGs every classed atlas cell holds)",
               reference=("the counter's exact expectation (F702) on the sample's qualifying molecules lying wholly in the all-held CpGs: each call at "
                          "each present cell's per-call loss from EPS_DOMAIN at the CpG's own looseness and the cell's own loose share, mixed by share x "
                          "P(qualify); on the atlas laboratory's term (A_CONTROL_FREE); no control samples"),
               cpgs=n_all, cpgs_set_aside=left_out)
    if mols is None or not len(mols["length"]):
        out.update(status="NOT_RUN", reason="the counter's exact expectation needs the sample's qualifying molecules (stage_law_sphere.held_molecules)"); return out
    D = _dictionary(r)["cells"]; f, fx = _exact_cells(shares, D)
    noL = sorted(c for c in fx if (D.get(c) or {}).get("L") is None)
    if not fx: out.update(status="NOT_ASSESSABLE", reason="needs the sample's cell shares on atlas v3 cells"); return out
    if noL: out.update(status="NOT_ASSESSABLE", reason="the atlas v3 dictionary gives no loose share L for " + ", ".join(noL) + "; the law's per-call loss there cannot be formed"); return out
    cells = sorted(fx); w = np.array([fx[c] for c in cells]); X, miss = _x_at(ah, cells, r)
    q = np.column_stack([np.asarray(LS.loss_of_eps(np.asarray(LC.EPS_DOMAIN(X[:, k], float(D[c]["L"])), float)), float) for k, c in enumerate(cells)])
    n_mol = len(mols["length"]); E = np.full(n_mol, np.nan); step = LS.exact_step(n_mol); idx = []
    for a, b, ln, pos in _mol_chunks(mols):
        j = np.clip(np.searchsorted(ah, pos), 0, max(len(ah) - 1, 0)); hit = (ah[j] == pos) if len(ah) else np.zeros(len(pos), bool)
        mol = np.repeat(np.arange(len(ln)), ln); whole = (np.bincount(mol, ~hit, len(ln)) == 0) & (ln > 0); sel = np.nonzero(whole)[0]
        if not len(sel): continue
        ci = _calls_of(ln, sel); E[a + sel] = LS.expect_molecules(ln[sel], q[j[ci]], w, step=step); idx.append(a + sel)
    out.update(_exact_read(mols, np.concatenate(idx) if idx else [], E, step, conv=conv))
    out.update(cells={c: round(float(x), 5) for c, x in zip(cells, w)}, cells_below_exact_share=sorted(set(f) - set(fx)), looseness_missing=int(miss),
               expectation="exact, on the sample's qualifying molecules lying wholly in the all-held CpGs (F702)")
    return out


def _levels_at(r, cpgs, cells):
    """The law level of each named cell at the given CpG numbers (tier1/law_level, every chromosome file whose manifest range meets them):
    a DataFrame indexed by CpG, one column per cell; CpGs no file carries are absent."""
    import pandas as pd
    M = V3.manifest(r); cpgs = np.unique(np.asarray(cpgs, np.int64)); parts = []
    for rel, v in M.items():
        if not (rel.startswith("tier1/law_level/") and rel.endswith(".parquet")): continue
        chrom = rel.rsplit("/", 1)[-1][len("law_level_"):-len(".parquet")]
        lo, hi = (int(float(v["cpg_first"])), int(float(v["cpg_last"]))) if v.get("cpg_first") and v.get("cpg_last") else (None, None)
        want = cpgs if lo is None else cpgs[(cpgs >= lo) & (cpgs <= hi)]
        if not len(want): continue
        T = V3.layer("law_level", chrom, cols=list(cells), r=r, cpg_range=None if lo is None else (int(want.min()), int(want.max())))
        parts.append(T[T["cpg"].isin(want)].set_index("cpg")[list(cells)])
    return pd.concat(parts) if parts else pd.DataFrame(columns=list(cells))


def identifier_stack(Ccpg, r, mk=None, aside=0, cells=None, table=None, shares=None):
    """Signal stacking with brilliance weights over each cell's stable identifiers (the matched filter in the module text)."""
    import pandas as pd
    I = table if table is not None else pd.read_parquet(V3.tier0("identifiers_stable.parquet", r=r),
                                                        columns=["cpg", "cell", "cls", "law_level", "others_mean", "brill10"])
    meth = np.asarray(Ccpg["meth_a"], float) + np.asarray(Ccpg["meth_b"], float)
    calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); n = len(calls) - 2
    i = I["cpg"].to_numpy(np.int64); l = I["law_level"].to_numpy(np.float64); o = I["others_mean"].to_numpy(np.float64)
    w = I["brill10"].to_numpy(np.float64)
    ok = (i >= 1) & (i <= n) & np.isfinite(l) & np.isfinite(o) & np.isfinite(w) & (w > 0) & (l != o)
    if mk is not None and aside: ok &= (mk[np.clip(i, 0, n + 1)] & aside) == 0
    cell = I["cell"].to_numpy()
    if cells is not None:
        want = {str(c).strip().lower() for c in cells}; ok &= np.array([str(c).strip().lower() in want for c in cell])
    i, l, o, w, cell = i[ok], l[ok], o[ok], w[ok], cell[ok]
    # FIN-B7 (2026-12-12): the background at each identifier is what THIS sample's other cells give there: the share-weighted law level of the
    # present cells other than the identifier's own cell (the Deconvolver's shares, renormalised without that cell), as stack_z (B19) reads
    # against the sample without the cell. The atlas's others_mean (an unweighted mean over every other cell type) is used only where that
    # cannot be formed (no shares, no law_level layer, or no other present cell with a law level there), and the record says how many.
    bg_from = np.zeros(len(i), bool)
    if shares:
        f, _ = _exact_cells(shares, _dictionary(r)["cells"])
        if f:
            try:
                Lv = _levels_at(r, i, list(f)).reindex(i)
                S = np.array([f[c] for c in Lv.columns]); A = Lv.to_numpy(float)
                own = np.array([[str(cn) == str(cc) for cc in Lv.columns] for cn in cell]).reshape(len(i), len(Lv.columns))
                Wt = np.where(np.isfinite(A) & ~own, S[None, :], 0.0); num = (np.where(Wt > 0, A, 0.0) * Wt).sum(1); den = Wt.sum(1)
                bg = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan); use = np.isfinite(bg)
                o = np.where(use, bg, o); bg_from = use
            except (AssertionError, OSError, KeyError, ValueError): pass
    k = meth[i]; nn = calls[i]; g = l - o; keep = g != 0
    i, l, o, w, cell, k, nn, g, bg_from = i[keep], l[keep], o[keep], w[keep], cell[keep], k[keep], nn[keep], g[keep], bg_from[keep]; sg = np.sign(g)
    D = pd.DataFrame(dict(cell=cell, num=w * sg * (k - nn * o), den=w * nn * np.abs(g), S=w * k, S0=w * nn * o, cov=(nn > 0).astype(np.int64),
                          calls=nn, one=1, w=w, g=g, o=o, nn=nn))
    G = D.groupby("cell")[["num", "den", "S", "S0", "cov", "calls", "one"]].sum()
    f = (G["num"] / G["den"].where(G["den"] > 0)).to_dict()
    p = np.clip(D["o"].to_numpy() + D["cell"].map(f).fillna(0.0).to_numpy() * D["g"].to_numpy(), 0.0, 1.0)   # the call rate under the stacked share
    D["var"] = (D["w"].to_numpy() ** 2) * D["nn"].to_numpy() * p * (1 - p)
    V = D.groupby("cell")["var"].sum()
    res = {}
    for c, row in G.iterrows():
        rec = dict(identifiers=int(row["one"]), identifiers_covered=int(row["cov"]), calls=int(row["calls"]),
                   S_X=round(float(row["S"]), 3), S_X_without_cell=round(float(row["S0"]), 3))
        if row["den"] > 0:
            se = float(np.sqrt(V[c]) / row["den"]); fx = float(f[c])
            rec.update(stacked_share=round(fx, 6), stacked_share_se=round(se, 6), stacked_share_over_se=round(fx / se, 3) if se > 0 else None)
        else: rec.update(stacked_share=None, reason="no call at this cell's identifiers")
        res[str(c)] = rec
    return dict(status="OK", label="each cell's identifiers stacked with brilliance weights (matched filter; signal stacking as in galaxy and CMB stacking)",
                weights="brill10 (the atlas's stacking weight)",
                reference="the law's level for the cell (law_level) against this sample's other cells: their law levels weighted by the Deconvolver's shares (the atlas's unweighted mean of every other cell type, others_mean, only where that cannot be formed)",
                identifiers_on_the_sample_background=int(bg_from.sum()), identifiers_on_others_mean=int((~bg_from).sum()),
                identifiers_left_out=int((~ok).sum()), left_out_because="outside the sample's CpG range, no law level or mean, zero weight, or on a set-aside mask bit", cells=res)


def sum_factor(rho, n):
    """Person variance of a sum over n consecutive CpGs over n times the per-CpG person variance: 1 + 2 sum_{k<n} (1 - k/n) rho(k).
    rho: {lag: correlation} at measured lags; between lags the nearer measured lag below; beyond the last lag its value."""
    lags = sorted(int(x) for x in rho)
    if not lags or n <= 1: return 1.0
    k = np.arange(1, int(n)); j = np.searchsorted(lags, k, side="right") - 1
    r = np.array([float(rho[str(lags[max(q, 0)])]) if q >= 0 else 0.0 for q in j])
    return float(1 + 2 * np.sum((1 - k / n) * r))


def rho_at(rho, lags):
    """Decision D9 (AT08): the person-difference correlation at CpG lags `lags` from a cell's measured correlation by lag (tier0 dictionary
    person_covariance_by_lag), by the rule sum_factor uses: between measured lags the nearer measured lag below; below the first measured lag 0.
    Lags beyond the last measured lag are not read here (the caller keeps only pairs inside the measured range)."""
    ls = sorted(int(x) for x in (rho or {}))
    k = np.asarray(lags, np.int64)
    if not ls: return np.zeros(len(k))
    j = np.searchsorted(ls, k, side="right") - 1; val = np.array([float(rho[str(x)]) for x in ls])
    return np.where(j >= 0, val[np.clip(j, 0, len(ls) - 1)], 0.0)


def correlated_chi2_var(cpg, S, f, v, rho):
    """Decision D9 (AT08): the variance factor of a chi-square summed over markers whose person differences correlate along the genome.
    cpg: the markers' CpG numbers (genomic order); S: each cell's person spread per marker (markers x cells); f: the shares; v: each marker's
    total variance; rho: per cell its correlation by lag ({} when not measured). Two markers closer than the largest measured lag share
    c_ij = sum_g f_g^2 S_ig S_jg rho_g(lag); their standardized residuals correlate R_ij = c_ij / sqrt(v_i v_j), and var(chi2) = 2 sum_ij R_ij^2.
    Returns (sum_ij R_ij^2, number of correlated pairs); sum_ij R_ij^2 = N when no pair correlates."""
    cpg = np.asarray(cpg, np.int64); N = len(cpg); f2 = np.asarray(f, float) ** 2; v = np.asarray(v, float)
    reach = max([max(int(x) for x in r) for r in rho if r] or [0])
    if reach <= 0 or N < 2: return float(N), 0
    i_all, j_all = [], []
    for d in range(1, N):
        gap = cpg[d:] - cpg[:-d]; ok = (gap > 0) & (gap <= reach)
        if not ok.any(): break
        i_all.append(np.nonzero(ok)[0]); j_all.append(np.nonzero(ok)[0] + d)
    if not i_all: return float(N), 0
    I = np.concatenate(i_all); J = np.concatenate(j_all); lag = cpg[J] - cpg[I]; c = np.zeros(len(I))
    for g, r in enumerate(rho):
        if r and f2[g] > 0: c += f2[g] * S[I, g] * S[J, g] * rho_at(r, lag)
    R = c / np.sqrt(v[I] * v[J]); return float(N + 2.0 * (R ** 2).sum()), int(len(I))


def apply_set_aside(Ccpg, r=None):
    """Decision D8 (2026-12-10): the sex chromosomes, chrM and allelic candidates leave every per-CpG law reading (Law Sphere, Locator, each
    cell), as the atlas-layer readings already do: a 1/2 from an allele is not the coin flip. The sample's calls on each mask bit are recorded
    first (set_aside_calls), then every count array of the per-CpG counter is set to 0 at the set-aside CpGs, in place (the identification by
    address has already read them). Returns the record; key '_mask' carries the per-CpG mask bits for the atlas-layer readings."""
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", applied=False, reason="atlas v3 not available (set IAMCELL_ATLAS): the set-aside CpGs cannot be named, nothing was left out")
    n = len(Ccpg["opp"]) - 2; bits, aside = mask_bits(r); mk, _ = mask_index(r, n)
    rec = dict(status="OK", applied=True, set_aside_from_readings=[bits[b] for b in sorted(bits) if b & aside], **set_aside_calls(Ccpg, mk, bits))
    sel = (mk & aside) > 0
    for k in list(Ccpg):
        a = Ccpg[k]
        if isinstance(a, np.ndarray) and a.shape[0] == len(sel): a[sel] = 0
    rec["cpgs_left_out"] = int(sel.sum()); rec["_mask"] = mk; rec["_aside"] = sel   # the set-aside CpGs, for readings that read molecules directly
    return rec


def _x_at(cpgs, cells, r):
    """Decision D7: the domain looseness x (x250 / 250) of the named cells at the given CpG numbers, from the atlas v3 x250 layer (every
    chromosome the manifest lists). A CpG without a value takes x = 1 (the law reference's convention); their number is returned."""
    cpgs = np.asarray(cpgs, np.int64); X = np.full((len(cpgs), len(cells)), np.nan)
    if not len(cpgs): return X, 0
    o = np.argsort(cpgs); cs = cpgs[o]
    for rel in sorted(f for f in V3.manifest(r) if f.startswith("tier1/x250/")):
        ch = rel.split("/")[-1][len("x250_"):-len(".parquet")]
        T = V3.layer("x250", ch, list(cells), r=r); cp = T["cpg"].to_numpy(np.int64)
        if not len(cp): continue
        so = np.argsort(cp); cp = cp[so]; j = np.clip(np.searchsorted(cp, cs), 0, len(cp) - 1); hit = cp[j] == cs
        for k, c in enumerate(cells):
            if c in T.columns: X[o[hit], k] = T[c].to_numpy(np.float64)[so][j[hit]]
    miss = int(np.isnan(X).any(1).sum())
    return np.clip(np.nan_to_num(X / 250.0, nan=1.0), 1e-3, 1.0), miss


def person_covariance(r, cells=None, block=None):
    D = _dictionary(r)["cells"]; out = {}
    for c, v in D.items():
        if cells is not None and c not in cells: continue
        rho = v.get("person_covariance_by_lag") or {}
        if not rho: out[c] = dict(measured=False, reason="no donor halves in the atlas libraries (person variance borrowed)"); continue
        rec = dict(measured=True, correlation_by_lag=rho)
        if block: rec["sum_factor_at_pixel"] = round(sum_factor(rho, int(block)), 3); rec["pixel_cpgs"] = int(block)
        out[c] = rec
    return dict(status="OK", label="covariance of person differences along the genome (CMB noise covariance, credited)", basis="measured by role", cells=out)


def noise_source(r, cells=None):
    import pandas as pd
    L, prule = purity_rule(r)   # rule K18 (wiring 2026-12-11): the person variance's source is read from the libraries at purity >= PURITY_MIN
    halves = L.groupby("cell")["half"].apply(lambda s: set(str(x) for x in s.dropna()))
    out = {}
    for c, s in halves.items():
        if cells is not None and c not in cells: continue
        own = {"A", "B"} <= s
        out[str(c)] = "own donor halves" if own else "borrowed: median person variance of the cells with halves in the same class, level decile and territory"
    return dict(status="OK", label="source of each cell's person variance (sigma2)", basis="measured by role", cells=out,
                borrowed=sorted(c for c, v in out.items() if v.startswith("borrowed")), purity_rule=prule)


def lab_split(r, where=None, n_units=None):
    S = json.load(open(V3.tier0("labsplit/labsplit_summary.json", r=r), encoding="utf-8"))
    keys = ("units_ok", "mean_z2", "mean_z2_held", "mean_z2_bare", "share_abs_z_gt3", "median_d_held", "median_d_bare", "KA5_held_ln_ratio")
    summ = {c: {k: v.get(k) for k in keys if k in v} for c, v in S.items() if isinstance(v, dict)}
    out = dict(status="OK", label="laboratory-split map (atlas laboratory against a second laboratory on the same cell types)", basis="measured by role (a calibration of the laboratory term)",
               cell_types=summ, held_ln_ratio_meaning="KA5_held_ln_ratio: ln of the second laboratory's held-side reading over the atlas laboratory's (the uniform part, the laboratory's term)")
    if not where or not isinstance(where, dict): return out
    M = V3.manifest(r); Z = {}
    for c in summ:
        rel = "tier0/labsplit/labsplit_" + c.replace(" ", "_") + ".npz"
        if rel in M: Z[c] = np.load(V3.checked(r, rel, M))["z"]
    if n_units is not None and any(len(z) != n_units for z in Z.values()):
        out["places"] = dict(status="NOT_ALIGNED", reason=f"the map has {sorted({len(z) for z in Z.values()})} units, the sample's pixels {n_units}"); return out
    places = []
    for side in ("loss", "gain"):
        for p in ((where.get(side) or {}).get("places") or []):
            u = p.get("unit")
            if u is None: continue
            u = int(u); zz = {c: (round(float(z[u]), 3) if u < len(z) and np.isfinite(z[u]) else None) for c, z in Z.items()}
            places.append(dict(side=side, unit=u, z=zz))
    out["places"] = dict(status="OK", called=len(places), rows=places)
    return out


def purity_rule(r, table=None):
    """Rule K18 (F663): a coefficient read across a cell type's atlas libraries uses only libraries at purity PURITY_MIN or above. Reads
    tier0/libraries.csv (or the DataFrame `table`): the libraries the atlas uses (use = 1) at or above the bar are kept; those below it, or with
    no purity listed, are named and left out. When the table lists no purity at all the rule cannot be checked here: status NOT_CHECKED, the
    libraries are kept and the record says so (the atlas v3 build removed libraries below 0.85, its README). Returns (kept DataFrame, record)."""
    import pandas as pd
    L = table if table is not None else pd.read_csv(V3.tier0("libraries.csv", r=r))
    L = L[L["use"].astype(int) == 1] if "use" in L.columns else L
    rec = dict(rule="K18: coefficients from atlas libraries use only libraries at purity >= " + str(PURITY_MIN) + " (F663)", bar=PURITY_MIN, libraries_listed=int(len(L)))
    if "purity" not in L.columns:
        rec.update(status="NOT_CHECKED", applied=False, reason="libraries.csv lists no purity; libraries kept as the atlas build chose them"); return L, rec
    p = pd.to_numeric(L["purity"], errors="coerce"); keep = p >= PURITY_MIN
    gone = L[~keep]; col = "gsm" if "gsm" in L.columns else L.columns[0]
    rec.update(status="OK", applied=True, libraries_kept=int(keep.sum()), libraries_left_out=int((~keep).sum()),
               left_out=[dict(library=str(g), cell=str(c), purity=(None if pd.isna(q) else float(q))) for g, c, q in zip(gone[col], gone.get("cell", [""] * len(gone)), p[~keep])])
    return L[keep], rec


DOMAIN_MIN_BP = 100_000     # a loose or firm domain spans at least 100 kb (long form 1f.40; layout, the field's PMD scale)
RUN_MIN_CPGS = 3            # a bare run: at least 3 consecutive unmethylated CpGs, unclassed CpGs bridged (long form 1f.41; layout)


def _stretches(flag, pos, min_bp):
    """Maximal runs of consecutive True in `flag` (genome order) whose span pos[last] - pos[first] is at least min_bp: list of (first, last)."""
    f = np.r_[False, np.asarray(flag, bool), False]; d = np.diff(f.astype(np.int8)); a = np.flatnonzero(d == 1); b = np.flatnonzero(d == -1) - 1
    return [(int(i), int(j)) for i, j in zip(a, b) if pos[j] - pos[i] >= min_bp]


def bare_runs_of(cls_row, min_cpgs=RUN_MIN_CPGS):
    """Bare runs along one genome-ordered class vector (0 unclassed, 1 held, 2 bare, 3 loose): the bare CpGs between two held or loose CpGs
    form one run (unclassed CpGs inside are bridged, never at the ends) when there are at least min_cpgs of them. Returns a list of
    (first, last) indexes of bare CpGs."""
    c = np.asarray(cls_row); seg = np.cumsum((c == 1) | (c == 3)); idx = np.flatnonzero(c == 2)
    if not len(idx): return []
    s = seg[idx]; br = np.flatnonzero(np.diff(s)) + 1; a = np.r_[0, br]; b = np.r_[br, len(idx)]
    return [(int(idx[x]), int(idx[y - 1])) for x, y in zip(a, b) if y - x >= min_cpgs]


def run_places(RP, meter=0.0, top=300, fdr=0.05):
    """Each unmethylated run as a place (2026-12-14): stray marks observed against the law's stray level mixed in the shares (plus the
    conversion meter), counting z with a binomial variance, Benjamini-Hochberg at fdr on the gain side; the top runs by z, with chromosome and
    hg19 span, for the where table. Counting only: the person-to-person width and overdispersion are not in this z (marked)."""
    from scipy.stats import norm
    R = [x for x in RP if x[6] > 0 and x[7] > 0]
    if not R: return dict(places=[], runs_tested=0)
    M = np.array([x[5] for x in R]); N = np.array([x[6] for x in R]); E = np.array([x[7] for x in R]) + meter * N
    pe = np.clip(E / N, 1e-9, 1 - 1e-9); z = (M - E) / np.sqrt(N * pe * (1 - pe)); p = norm.sf(z)
    o = np.argsort(p); m = len(p); thr = fdr * (np.arange(1, m + 1) / m); ok = p[o] <= thr; k = int(np.max(np.nonzero(ok)[0]) + 1) if ok.any() else 0
    sel = o[:k]; sel = sel[np.argsort(-z[sel])][:top]
    pl = [dict(chr=R[j][0], start=R[j][1], end=R[j][2], cpg_first=R[j][3], cpg_last=R[j][4], calls=int(N[j]), observed=int(M[j]), expected=round(float(E[j]), 2),
               times_expected=round(float(M[j] / E[j]), 2), z=round(float(z[j]), 2), p=float(p[j])) for j in sel]
    return dict(places=pl, runs_tested=int(m), runs_called=int(k), places_rule=f"runs with more stray marks than the law's stray level (Benjamini-Hochberg {fdr}), the {top} strongest; counting z only")


def domains_and_runs(Ccpg, r, mk=None, aside=0, shares=None, mols=None, conv=None):
    """AT11 and AT12 on the sample, from the atlas v3 layout of its present cells (tier1 x250, cls, law_level; tier0 percell_ref_v3.npz).
    loose_firm_domains  EACH present cell on its OWN layout (A5, wiring 2026-12-11): the cell's loose domains are stretches where its own domain
                        looseness x_c > L_STAR = 1/e spanning >= DOMAIN_MIN_BP, its firm domains x_c < L_STAR likewise; in each kind, at the
                        CpGs the cell holds (cls 1), the sample's qualifying molecules lying wholly there are read on the counter's EXACT
                        expectation (F702; A4): each call at each present cell's per-call level from the atlas law level (held: q with
                        q = the layer's held error, stage_law_sphere.loss_of_eps; otherwise 1 - level), mixed by share x P(qualify)
                        (stage_law_sphere.expect_molecules); reading = A_CONTROL_FREE(observed rate, exact expected rate), its counting
                        error, operating half-width and exceedance. The cell is read at its own share: the expectation mixes every present
                        cell at its share; the law expects looser domains to hold less, so both kinds read 1 at the reference point.
    bare_runs           runs of >= RUN_MIN_CPGS CpGs bare in every present cell (unclassed bridged): the sample's methylated calls over calls
                        there, LESS the islands meter's excess (A8: stage_percell_law.meter_excess at the all-bare CpGs of percell_ref_v3, the
                        laboratory's false marks), over the law's stray level (the atlas law level, STRAY_DOMAIN at each cell's layout) mixed in
                        the shares; 1 = the law's stray writing, right of 1 more writing. Runs unique to one cell are read per cell (each_cell).
    Returns (loose_firm_domains record, bare_runs record)."""
    import stage_law_sphere as LS, stage_percell_law as PL
    D = _dictionary(r)["cells"]; f, fx = _exact_cells(shares, D)
    na = dict(status="NOT_ASSESSABLE", reason="needs the sample's cell shares on atlas v3 cells")
    if not f: return dict(na), dict(na)
    cells = sorted(f); w = np.array([f[c] for c in cells]); jx = [cells.index(c) for c in sorted(fx)]; wx = np.array([fx[c] for c in sorted(fx)])
    meth = np.asarray(Ccpg["meth_a"], float) + np.asarray(Ccpg["meth_b"], float); calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float)
    n = len(calls) - 2
    acc = {c: {k: dict(domains=0, cpgs_in_domains=0, held_cpgs=0, idx=[]) for k in ("loose", "firm")} for c in sorted(fx)}
    R = dict(runs=0, cpgs=0, M=0.0, N=0.0, MN=0.0); RP = []   # RP: each run as a place (2026-12-14)
    have = mols is not None and len(mols["length"]) > 0
    if have: n_mol = len(mols["length"]); E = np.full(n_mol, np.nan); step = LS.exact_step(n_mol)
    chroms = sorted(f_.split("/")[-1][len("x250_"):-len(".parquet")] for f_ in V3.manifest(r) if f_.startswith("tier1/x250/"))
    for ch in chroms:
        X = V3.layer("x250", ch, cells, r=r); K = V3.layer("cls", ch, cells, r=r); LV = V3.layer("law_level", ch, cells, r=r)
        X = X.sort_values("cpg"); K = K.set_index("cpg").reindex(X["cpg"]); LV = LV.set_index("cpg").reindex(X["cpg"])
        i = X["cpg"].to_numpy(np.int64); pos = X["pos"].to_numpy(np.int64); ok = (i >= 1) & (i <= n)
        if mk is not None and aside: ok &= (mk[np.clip(i, 0, len(mk) - 1)] & aside) == 0
        xc = np.clip(np.nan_to_num(X[cells].to_numpy(np.float64) / 250.0, nan=1.0), 1e-3, 1.0)
        cl = np.nan_to_num(K[cells].to_numpy(np.float64), nan=0).astype(np.int64); lv = LV[cells].to_numpy(np.float64); ii = np.clip(i, 0, n + 1)
        if have:
            mi, ln, row = _call_rows(mols, i); union = np.zeros(len(mi), bool)
        for c in sorted(fx):
            k = cells.index(c)
            for kind, flag in (("loose", xc[:, k] > LC.L_STAR), ("firm", xc[:, k] < LC.L_STAR)):
                member = np.zeros(len(i), bool)
                for a, b in _stretches(flag, pos, DOMAIN_MIN_BP): member[a:b + 1] = True; acc[c][kind]["domains"] += 1; acc[c][kind]["cpgs_in_domains"] += b - a + 1
                member &= (cl[:, k] == 1) & ok; acc[c][kind]["held_cpgs"] += int(member.sum())
                if have and len(mi):
                    wm = _whole_in(ln, row, member); acc[c][kind]["idx"].append(mi[wm]); union |= wm
        if have and len(mi) and union.any():
            sel = np.nonzero(union)[0]; ci = _calls_of(ln, sel); rr = row[ci]
            lvx = lv[np.maximum(rr, 0)][:, jx]; hx = (cl[np.maximum(rr, 0)][:, jx] == 1) & np.isfinite(lvx)
            qx = 1 - lvx; qx[hx] = LS.loss_of_eps(qx[hx]); qx[rr < 0] = np.nan   # held: the per-call loss whose isolated losses are the layer's eps (no laboratory term)
            E[mi[sel]] = LS.expect_molecules(ln[sel], qx, wx, step=step)
        cmix = np.where((cl == 2).all(1), 2, np.where(((cl == 1) | (cl == 3)).any(1), 1, 0))
        good = (cmix == 2) & ok & np.isfinite(lv).all(1); lvs = np.where(good, np.nan_to_num(lv) @ w, 0.0)
        cs = lambda v: np.r_[0.0, np.cumsum(v)]
        rM, rN, rMN, rC = (cs(np.where(good, v, 0.0)) for v in (meth[ii], calls[ii], calls[ii] * lvs, np.ones(len(i))))
        for a, b in bare_runs_of(cmix):
            if rC[b + 1] - rC[a] <= 0: continue
            R["runs"] += 1; R["cpgs"] += int(rC[b + 1] - rC[a]); R["M"] += rM[b + 1] - rM[a]; R["N"] += rN[b + 1] - rN[a]; R["MN"] += rMN[b + 1] - rMN[a]
            RP.append((ch, int(pos[a]), int(pos[b]), int(i[a]), int(i[b]), float(rM[b + 1] - rM[a]), float(rN[b + 1] - rN[a]), float(rMN[b + 1] - rMN[a])))
    dom = dict(status="OK", label="loose and firm domains (PMDs and HMDs) of each present cell at the law's looseness l* = 1/e, read on the law",
               rule=f"each cell's own looseness x_c (its x250): loose x_c > L_STAR, firm x_c < L_STAR, spanning >= {DOMAIN_MIN_BP:,} bp; read at the CpGs the cell holds",
               reference=("the counter's exact expectation (F702) on the sample's qualifying molecules lying wholly in the cell's held CpGs of each kind, every "
                          "present cell at its own share and its atlas law level; on the atlas laboratory's term (A_CONTROL_FREE); no control samples"),
               cells={}, cells_below_exact_share=sorted(set(f) - set(fx)))
    for c in sorted(fx):
        rec = dict(share=round(float(fx[c]), 5))
        for kind in ("loose", "firm"):
            v = acc[c][kind]; rk = {k: v[k] for k in ("domains", "cpgs_in_domains", "held_cpgs")}
            if have: rk.update(_exact_read(mols, np.concatenate(v["idx"]) if v["idx"] else [], E, step, conv=conv))
            else: rk.update(status="NOT_RUN", reason="the counter's exact expectation needs the sample's qualifying molecules (stage_law_sphere.held_molecules)")
            rec[kind] = rk
        dom["cells"][c] = rec
    runs = dict(label="bare runs (unmethylated regions) of the present cells: stray writing against the law's stray level",
                rule=f">= {RUN_MIN_CPGS} consecutive CpGs bare in every present cell, unclassed bridged; never across a held or loose CpG",
                reference="the atlas's law level at bare CpGs (STRAY_DOMAIN at each cell's layout) mixed in the shares; the islands meter's excess removed (stage_percell_law.meter_excess)",
                runs=R["runs"], cpgs=R["cpgs"], methylated_calls=int(R["M"]), calls=int(R["N"]))
    try:
        ab = np.sort(np.asarray(np.load(V3.tier0("percell_ref_v3.npz", r=r))["allbare"], np.int64)); ab = ab[(ab >= 1) & (ab <= n)]
        isl = PL.meter_excess(dict(site_calls=calls[ab], site_meth=meth[ab]), dict(allbare=ab), f, PL.cell_params(cells, r=r), r=r)
        runs["island_excess"] = {("island_excess" if k == "meter" else k): v for k, v in isl.items() if k != "what"}   # a reading, never subtracted
        mt = PL.meter_conversion(conv)   # 2026-12-12: only the conversion check is removed
    except Exception as e: mt = dict(meter=0.0, status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    runs["meter"] = mt
    runs.update(run_places(RP, float(mt.get("meter") or 0.0)))
    if R["N"] > 0 and R["MN"] > 0:
        q = R["M"] / R["N"]; ql = R["MN"] / R["N"]; se = float(np.sqrt(max(q * (1 - q), 0.0) / R["N"])); m = float(mt.get("meter") or 0.0)
        runs.update(status="OK", stray_rate=q, meter_removed=m, law_stray_rate=ql, reading=round((q - m) / ql, 4), reading_se=round(se / ql, 4), law_value=1.0)
    else: runs.update(status="NOT_ASSESSABLE", reason="no call at the bare runs")
    return dom, runs


PUBLISHED_TABLES = ("loose_domains.parquet", "runs.parquet", "dict_runs.parquet")   # the atlas v3's own domain and run tables (tier0)


def published_tables(r=None, tables=PUBLISHED_TABLES, rows=False):
    """A6 (wiring 2026-12-11): the atlas v3's published tier0 tables of loose domains and of held and bare runs, read through the manifest
    (stage_iamcell_atlas.tier0: size and sha256), reported by their columns (name and type) and row count from the Parquet metadata, nothing
    loaded. With rows=True also returns the tables as DataFrames, for the comparison with the chain-formed domains and runs (domains_and_runs),
    which runs on Google; the chain keeps its own domains and runs until that comparison is read. Returns the record (and the frames)."""
    import pyarrow.parquet as pq
    rr = V3.root(r)
    if rr is None:
        rec = dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)"); return (rec, {}) if rows else rec
    rec = dict(status="OK", label="the atlas v3's published domain and run tables (columns reported; the chain still forms its own)", tables={}); frames = {}
    for t in tables:
        try:
            p = V3.tier0(t, r=rr); pf = pq.ParquetFile(p); sch = pf.schema_arrow
            rec["tables"][t] = dict(status="OK", rows=int(pf.metadata.num_rows), columns=[dict(name=nm, type=str(sch.field(nm).type)) for nm in sch.names])
            if rows: frames[t] = pf.read().to_pandas()
        except Exception as e: rec["tables"][t] = dict(status="NOT_READ", reason=f"{type(e).__name__}: {e}"[:200])
    return (rec, frames) if rows else rec


def read(Ccpg, r=None, shares=None, where=None, block=None, n_units=None, cpg_mask=None, set_aside=None, mols=None, conv=None):
    """The atlas-layers readings for one sample (bundle key atlas_layers). Ccpg: the per-CpG counts (stage_law_sphere.count_pat_cpg); mols: the
    counter's qualifying molecules (stage_law_sphere.held_molecules) for the readings on the counter's exact expectation (A4, 2026-12-11)."""
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    out = dict(status="OK", atlas="Atlas_IAMCell v3")
    n = len(Ccpg["opp"]) - 2; mk = None; aside = 0
    try:
        bits, aside = mask_bits(r)
        if isinstance(set_aside, dict) and set_aside.get("_mask") is not None:   # decision D8: counted before the per-CpG law readings left these CpGs out
            mk = set_aside["_mask"]; out["set_aside"] = {k: v for k, v in set_aside.items() if k != "_mask"}
        else:
            mk, chroms = (cpg_mask, None) if cpg_mask is not None else mask_index(r, n)
            out["set_aside"] = dict(status="OK", set_aside_from_readings=[bits[b] for b in sorted(bits) if b & aside], **set_aside_calls(Ccpg, mk, bits))
    except Exception as e: out["set_aside"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200]); mk = None
    named = None
    if shares:
        D = _dictionary(r)["cells"]; by = {str(c).strip().lower(): c for c in D}
        named = sorted({by[str(c).strip().lower()] for c, v in shares.items() if v and str(c).strip().lower() in by}) or None
    for key, fn in (("constitutive_background", lambda: constitutive_background(Ccpg, r, mk, aside, shares=shares, mols=mols, conv=conv)),
                    ("identifier_stack", lambda: identifier_stack(Ccpg, r, mk, aside, shares=shares)),
                    ("person_covariance", lambda: person_covariance(r, named, block)),
                    ("noise_source", lambda: noise_source(r, named)),
                    ("lab_split", lambda: lab_split(r, where, n_units)),
                    ("purity_rule", lambda: purity_rule(r)[1]),   # rule K18 (wiring 2026-12-11)
                    ("published_tables", lambda: published_tables(r))):   # A6 (2026-12-11): columns of the published domain and run tables
        try: out[key] = fn()
        except Exception as e: out[key] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    try: out["loose_firm_domains"], out["bare_runs"] = domains_and_runs(Ccpg, r, mk, aside, shares=shares, mols=mols, conv=conv)   # AT11, AT12 (wiring 2026-12-11; A4, A5, A8)
    except Exception as e: out["loose_firm_domains"] = out["bare_runs"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    return out


# ===== WIRE_ARRAY_ATLAS (2026-12-12): the atlas-layer rows' bundle keys on every sample =====
ROW_KEYS = (("purity_rule", "library purity rule for coefficients"),
            ("loose_firm_domains", "loose and firm domains at l* = 1/e"),
            ("bare_runs", "bare runs shared by every present cell"))


def ensure_keys(o, why):
    """The library purity rule, the loose and firm domains and the bare runs write their keys under the bundle key atlas_layers on every
    sample. Keys read() wrote are kept exactly as written. When atlas_layers is absent (an array sample, a sample without its molecules as
    a .pat file) it is written status NOT_RUN with the reason `why`, and each of the three keys NOT_RUN with the same reason; when
    atlas_layers is present but did not reach a key (the atlas not available, or a stage error), that key is written NOT_RUN with the
    stage's own status and reason. Returns {"atlas_layers.<key>": reason} for the keys written here."""
    al = o.get("atlas_layers"); done = {}
    if not isinstance(al, dict):
        al = o["atlas_layers"] = dict(status="NOT_RUN", reason=str(why)); own = str(why)
    else:
        own = "the atlas layers did not reach this reading (" + str(al.get("status")) + (": " + str(al.get("reason")) if al.get("reason") else "") + ")"
    for key, name in ROW_KEYS:
        if key not in al:
            al[key] = dict(stage=name, status="NOT_RUN", reason=own); done["atlas_layers." + key] = own
    return done


# ===== K17 (decision 2026-12-11): the atlas column calibration on Atlas_IAMCell_v3, the law module's one laboratory term, the k = 2 rule =====
CAL_V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Atlas_Law_Calibration", "atlas_law_calibration_v1.json")
CAL_V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Atlas_Law_Calibration", "atlas_law_calibration_v3.json")

def _u_median(n, width, draws=200000, seed=20261211):
    """The standard uncertainty (ln scale) of the median of n libraries whose readings spread with the person width (measured by role)."""
    rng = np.random.default_rng(seed); return float(np.std(np.median(rng.normal(0.0, width, (draws, int(n))), 1)))

def column_calibration_build(per_library, out=CAL_V3):
    """K17 (decision 2026-12-11; planted test W_OWED_K17: false flags 0.0447 against 0.0455, detection 0.984 against the analytic 0.983).
    per_library: rows with gsm, cell and reading, each atlas v3 library's maintenance reading on the law (observed isolated-loss rate over the
    counter's exact expectation, divided by the law module's ATLAS_TERM_LAW; 1 on the law). Per column: the median reading, its standard
    uncertainty u (ln scale) from the number of libraries and the measured person width SD_PERSON_LN_HELD, and the flag: off the law when
    |ln median| > 2 u (k = 2). Writes the v3 calibration file in the v1 file's form; returns it."""
    import pandas as pd
    D = pd.DataFrame(per_library); D = D[np.isfinite(D["reading"].astype(float)) & (D["reading"].astype(float) > 0)]; cols = {}
    for cell, g in D.groupby("cell"):
        n = len(g); med = float(np.median(g["reading"].astype(float))); u = _u_median(n, LC.SD_PERSON_LN_HELD)
        cols[str(cell)] = dict(on_the_law=bool(abs(np.log(med)) <= 2 * u), held=dict(residual=round(med, 4), u_ln=round(u, 4), n_libraries=int(n)), level_held_places=None)
    rec = dict(version="v3 (Atlas_IAMCell_v3)", laboratory_terms=dict(ATLAS_TERM_LAW=LC.ATLAS_TERM_LAW),
               _rule="a column is off the law when its median maintenance reading (over the law module's laboratory term) lies more than 2 u from 1 on the ln scale, u from its libraries and the person width SD_PERSON_LN_HELD (k = 2)",
               columns=cols)
    if out:
        with open(out, "w", encoding="utf-8") as fh: json.dump(rec, fh, indent=1)
    return rec

def column_calibration(path=None):
    """The column calibration the one button attaches (run_sample): the atlas v3 file when it has been built (column_calibration_build),
    else the earlier atlas's v1 file, labelled so (its terms 1.128 / 1.046 belong to the old per-CpG form)."""
    p = path or (CAL_V3 if os.path.exists(CAL_V3) else CAL_V1)
    rec = json.load(open(p, encoding="utf-8"))
    if p == CAL_V1: rec["version"] = f"{rec.get('version', 'v1')} (earlier atlas; the v3 file is built by stage_atlas_layers.column_calibration_build, decision K17)"
    return rec

def valley_witness(Ccpg, called, held_read, stray=0.013, r=None):
    """A witness for each called cell (ID-TOOLBOX stage 6, 2026-12-13): the sample's level over the cell's own unique bare valleys (runs.parquet:
    kind bare, size valley (>= 5 kb), unique), where every other cell holds. Present at share f, the cell lowers that level from the held axis's
    read toward the stray level by about f (held - stray). drop = held_read - level; z = drop / its binomial SE; the witness supports the
    cell when z >= 2. held_read: the calibration line's held-axis read in this sample (it carries any background), so the drop is the cell's own."""
    import pandas as pd
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available")
    R = pd.read_parquet(V3.tier0("runs.parquet", r=r), columns=["cell", "kind", "chr", "start", "end", "size", "unique"])
    R = R[(R.kind == "bare") & (R["size"] == "valley") & R["unique"].astype(bool) & R.cell.isin(list(called))]
    meth = np.asarray(Ccpg["meth_a"], float) + np.asarray(Ccpg["meth_b"], float); calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float)
    acc = {c: [0.0, 0.0, 0] for c in called}
    for ch, g in R.groupby("chr"):
        try: S = V3.layer("sites", ch, ["mask"], r=r)
        except Exception: continue
        pos = S["pos"].to_numpy(np.int64); cpg = S["cpg"].to_numpy(np.int64)
        for c, st, en in zip(g.cell, g.start, g.end):
            a, b = np.searchsorted(pos, st, "left"), np.searchsorted(pos, en, "right"); ix = cpg[a:b]; ix = ix[(ix >= 1) & (ix < len(calls))]
            acc[c][0] += meth[ix].sum(); acc[c][1] += calls[ix].sum(); acc[c][2] += 1
    out = {}
    for c, (m, n, k) in acc.items():
        if n < 50: out[c] = dict(status="NOT_ASSESSABLE", valleys=k, calls=int(n), reason="fewer than 50 calls in the cell's own valleys"); continue
        lev = m / n; se = np.sqrt(max(lev * (1 - lev), 1e-6) / n); drop = held_read - lev; z = drop / se
        out[c] = dict(status="OK", valleys=k, calls=int(n), level=round(float(lev), 5), drop=round(float(drop), 5), share_implied=round(float(drop / max(held_read - stray, 1e-6)), 4),
                      z=round(float(z), 2), supports=bool(z >= 2))
    return dict(status="OK", rule="the cell's own unique bare valleys (>= 5 kb) read lower than the held axis by at least 2 SE", cells=out)
