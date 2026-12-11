"""The atlas layers read as readings (wiring edit 2026-12-10, family: the atlas layers; register ### WIRE-ATLAS-LAYERS).

Every layer is read from Atlas_IAMCell_v3 through stage_iamcell_atlas (manifest size and sha256 checked before any read; no fallback to an
older atlas). Every law number comes from the law module (stage_law_constants) through its own functions; nothing here is fitted and no
control samples enter. One stage call, read(), writes the bundle key atlas_layers:

  constitutive_background  maintenance error rate at the constitutively methylated background: the CpGs every classed atlas cell holds
                           (tier0/percell_ref_v3.npz, array allheld; at least 50 classed cells, none bare or loose). The sample's held errors
                           over its held opportunities there (the chain's molecule rule, the same per-CpG counts the Law Sphere reads), read
                           against the law's held error on the atlas laboratory's term, A_CONTROL_FREE(rate, EPS_LAW); its counting standard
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
"""
import os, json
import numpy as np
import stage_law_constants as LC
import stage_iamcell_atlas as V3

SET_ASIDE_NAMES = ("chrX", "chrY", "chrM", "allelic candidate")   # names of the dictionary's mask bits set aside from autosomal readings


def _dictionary(r):
    return json.load(open(V3.tier0("dictionary.json", r=r), encoding="utf-8"))


def mask_bits(r):
    """The dictionary's mask bits as {bit: name} and the bits set aside (an OR of the bits whose names are in SET_ASIDE_NAMES)."""
    mb = {int(k): str(v) for k, v in (_dictionary(r).get("mask_bits") or {}).items()}
    aside = 0
    for b, nm in mb.items():
        if nm in SET_ASIDE_NAMES: aside |= b
    return mb, aside


def mask_index(r, n):
    """Per CpG index (1-based, arrays of length n + 2) the mask bits of tier1 sites, every chromosome the manifest lists."""
    mk = np.zeros(n + 2, np.uint8)
    chroms = sorted(f.split("/")[-1][len("sites_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/sites/"))
    for ch in chroms:
        S = V3.layer("sites", ch, ["mask"], r=r); i = S["cpg"].to_numpy(np.int64); ok = (i >= 1) & (i <= n)
        mk[i[ok]] = S["mask"].to_numpy(np.uint8)[ok]
    return mk, chroms


def set_aside_calls(Ccpg, mk, bits):
    """The sample's calls (both halves) on each mask bit."""
    calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); out = {}
    for b, nm in sorted(bits.items()):
        sel = (mk[:len(calls)] & b) > 0; out[nm] = dict(bit=b, cpgs=int(sel.sum()), calls=int(calls[sel].sum()))
    return dict(calls_total=int(calls.sum()), by_bit=out)


def constitutive_background(Ccpg, r, mk=None, aside=0, shares=None):
    """Maintenance error rate at the CpGs every classed atlas cell holds (all-held), against the law's held error at EACH of those CpGs
    (decision D7, AT24): EPS_DOMAIN at the CpG's own domain looseness x (atlas v3 x250) and each present cell's own loose share L (tier0
    dictionary), mixed in the sample's cell shares and weighted by the sample's own held opportunities; never the law's flat held error
    (cell types differ by layout only). Reading = A_CONTROL_FREE(the sample's held error, that law held error), on the atlas laboratory's
    term; no control samples."""
    Z = np.load(V3.tier0("percell_ref_v3.npz", r=r)); ah = np.asarray(Z["allheld"], np.int64)
    err = np.asarray(Ccpg["err"], float); opp = np.asarray(Ccpg["opp"], float); n = len(opp) - 2
    ah = ah[(ah >= 1) & (ah <= n)]; n_all = int(len(ah)); left_out = 0
    if mk is not None and aside:
        keep = (mk[ah] & aside) == 0; left_out = int((~keep).sum()); ah = ah[keep]
    E, O = float(err[ah].sum()), float(opp[ah].sum()); covered = int((opp[ah] > 0).sum())
    out = dict(label="maintenance error rate at the constitutively methylated background (CpGs every classed atlas cell holds)",
               reference=("the law's held error at each all-held CpG (EPS_DOMAIN at the CpG's own looseness and each present cell's own loose share), "
                          "mixed in the sample's cell shares, on the atlas laboratory's term (A_CONTROL_FREE); no control samples"),
               cpgs=n_all, cpgs_set_aside=left_out, cpgs_covered=covered, held_errors=int(E), held_opportunities=int(O))
    if O <= 0: out.update(status="NOT_ASSESSABLE", reason="no held opportunity at the constitutively methylated background"); return out
    D = _dictionary(r)["cells"]; by = {str(c).strip().lower(): c for c in D}; f = {}
    for c, v in (shares or {}).items():
        k = by.get(str(c).strip().lower())
        if k is not None and v and float(v) > 0 and (D.get(k) or {}).get("L") is not None: f[k] = f.get(k, 0.0) + float(v)
    if not f:
        out.update(status="NOT_ASSESSABLE", reason="the law's held error at each CpG needs the sample's cell shares on atlas v3 cells with their own loose share L"); return out
    cells = sorted(f); w = np.array([f[c] for c in cells]); w = w / w.sum()
    use = ah[opp[ah] > 0]; X, miss = _x_at(use, cells, r); eps = np.zeros(len(use))
    for k, c in enumerate(cells): eps += w[k] * np.asarray(LC.EPS_DOMAIN(X[:, k], float(D[c]["L"])), float)
    o_ = opp[use]; eps_law = float((o_ * eps).sum() / o_.sum())
    h = E / O; se_h = float(np.sqrt(max(h * (1 - h), 0.0) / O))
    A = float(LC.A_CONTROL_FREE(h, eps_law)); se = float(LC.A_CONTROL_FREE(se_h, eps_law))
    out.update(status="OK", maintenance_error_rate=h, rate_se=se_h, reading=round(A, 4), reading_se=round(se, 4), law_held_error=eps_law,
               law_held_error_as_read=float(LC.EPS_LAB(eps_law)), cells={c: round(float(x), 5) for c, x in zip(cells, w)}, looseness_missing=int(miss))
    if A > 0:
        hw = float(LC.OPERATING_HALFWIDTH(se / A, LC.SD_PERSON_LN_HELD)); lnA = float(np.log(A))
        out.update(operating_halfwidth_ln=round(hw, 4), operating_range=[round(float(np.exp(-hw)), 4), round(float(np.exp(hw)), 4)],
                   exceedance=("above the upper operating limit (more writing)" if lnA > hw else ("below the lower operating limit" if lnA < -hw else None)))
    out["counting"] = "binomial over held opportunities; losses on one molecule treated as independent (as the counting band)"
    return out


def identifier_stack(Ccpg, r, mk=None, aside=0, cells=None, table=None):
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
    k = meth[i]; nn = calls[i]; g = l - o; sg = np.sign(g)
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
                weights="brill10 (the atlas's stacking weight)", reference="the law's level for the cell (law_level) against the other cells' mean (others_mean, measured layout)",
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
    rec["cpgs_left_out"] = int(sel.sum()); rec["_mask"] = mk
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
    L = pd.read_csv(V3.tier0("libraries.csv", r=r)); L = L[L["use"].astype(int) == 1]
    halves = L.groupby("cell")["half"].apply(lambda s: set(str(x) for x in s.dropna()))
    out = {}
    for c, s in halves.items():
        if cells is not None and c not in cells: continue
        own = {"A", "B"} <= s
        out[str(c)] = "own donor halves" if own else "borrowed: median person variance of the cells with halves in the same class, level decile and territory"
    return dict(status="OK", label="source of each cell's person variance (sigma2)", basis="measured by role", cells=out,
                borrowed=sorted(c for c, v in out.items() if v.startswith("borrowed")))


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


def read(Ccpg, r=None, shares=None, where=None, block=None, n_units=None, cpg_mask=None, set_aside=None):
    """The atlas-layers readings for one sample (bundle key atlas_layers). Ccpg: the per-CpG counts (stage_law_sphere.count_pat_cpg)."""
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
    for key, fn in (("constitutive_background", lambda: constitutive_background(Ccpg, r, mk, aside, shares=shares)),
                    ("identifier_stack", lambda: identifier_stack(Ccpg, r, mk, aside)),
                    ("person_covariance", lambda: person_covariance(r, named, block)),
                    ("noise_source", lambda: noise_source(r, named)),
                    ("lab_split", lambda: lab_split(r, where, n_units))):
        try: out[key] = fn()
        except Exception as e: out[key] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    return out
