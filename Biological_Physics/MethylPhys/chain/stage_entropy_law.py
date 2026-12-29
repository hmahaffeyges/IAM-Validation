"""stage_entropy_law.py - the held-bare-entropy readings on IAM's Law and the atlas v3 (held-bare-entropy wiring, 2026-12-10).

Every expected level comes from the atlas v3 law layer (law_level: the law's level per CpG and cell, from M and the cell's layout) mixed in the
sample's own cell shares, with the laboratory's term entering at held CpGs exactly as the Law Sphere's expected point does (stage_law_sphere.
expect_v3: per-call loss q = T eps (the per-site held error)). Nothing is read from control samples, an older atlas or a fitted line.

  never_marked_islands(isl_first, isl_last, r)   CpG islands unmethylated (class 2) in EVERY atlas v3 cell type, per CpG and per island
                                                 pixel: the islands meter's set (library false-call floor) and the stray-writing set.
  read(Ccpg, umap, n_islands, shares, r, meter)  normalized methylation entropy at identity CpGs (whole sample and each cell), by compartment,
                                                 its headroom to the full surface, its sensitivity to a 1 % loss, the level change, and the
                                                 stray methylation at never-marked islands against the law's stray level.
  mixture_maintenance(whole, each_cell)          the whole-sample maintenance error rate in a mixture (the Law Sphere's pooled held error over
                                                 the law's held error in the sample's shares), with each cell's own score beside it.
  restore_balance(score)                         the restore balance of the unmethylated record, Q_BARE at the sample's own bare amount and at
                                                 the law's.
  retention_map(C, X, path)                      retention energy per pixel, E = E_OF_EPS(held error), with its counting band, beside the law's.
  retire_old(o)                                  removes the readings these replace from the bundle (nothing old stays in the output).
"""
import os, math
import numpy as np
import stage_law_constants as LC
import stage_law_sphere as LS

MIN_CALLS = 2          # a CpG enters the entropy readings with at least two calls: one call carries no entropy (a chain rule)
LOSS_STEP = 0.01       # E04: the sensitivity is quoted per 1 % methylation loss at held CpGs (the reading's definition)
MAJORITY = 0.5         # a CpG belongs to a loose domain when cells holding more than half the sample's share class it loose (a chain rule)
CHUNK = 4_000_000      # largest probability table built at once (memory guard)
LABEL = "normalized methylation entropy on IAM's Law (atlas v3, per CpG, at the sample's own depth)"
# SIGNOFF-RESTORE (2026-12-26, F746): the signed-off Met-A (each cell, whole sample), territories and IAM-A in the mix are kept beside the
# law readings that were to replace them, until those readings meet the signed-off known answers; only development variants leave.
RETIRED = ("met_a_each_cell_allsites", "met_a_each_cell_specific", "met_a_each_cell_selftare",
           # FIN-B8 (2026-12-12): sequencing sections with no instrument row; the shares on Atlas_IAMCell_v3 (74 types, megakaryocytes included) replace them
           "cell_shares_v21", "cell_shares_v21_unconverted", "v21_levels", "megakaryocyte_stand_in", "cell_shares_provisional")
REPLACED_BY = dict(met_a_whole="methylation_entropy.identity", territories="methylation_entropy.by_compartment",
                   met_a_each_cell="methylation_entropy.each_cell", iam_a_mix="maintenance_in_mixture",
                   cell_shares_v21="cell_shares (Atlas_IAMCell_v3)", cell_shares_v21_unconverted="cell_shares (Atlas_IAMCell_v3)", v21_levels="cell_shares (Atlas_IAMCell_v3)",
                   megakaryocyte_stand_in="cell_shares (Atlas_IAMCell_v3 holds megakaryocytes)", cell_shares_provisional="cell_shares (Atlas_IAMCell_v3 holds megakaryocytes)")
_NM = {}


def h2(p):
    """Binary entropy in bits (Shannon 1948): -p log2 p - (1 - p) log2 (1 - p), 0 at p = 0 and p = 1."""
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.nan_to_num(out, nan=0.0)


def expected_h(n, levels):
    """The expected plug-in entropy h2(k/n) when k of n calls are methylated at level p (k binomial), summed exactly over k; for each array in
    `levels` (scalars allowed), with its variance. n: integer calls per CpG (>= 1). Returns [(E, Var)] in the order of `levels`."""
    from scipy.stats import binom
    n = np.asarray(n, np.int64); L = [np.broadcast_to(np.asarray(p, float), n.shape) for p in levels]
    out = [(np.zeros(n.shape), np.zeros(n.shape)) for _ in L]
    for v in np.unique(n):
        idx = np.where(n == v)[0]; k = np.arange(v + 1); hk = h2(k / v); hk2 = hk * hk
        step = max(1, CHUNK // (v + 1))
        for a in range(0, len(idx), step):
            j = idx[a:a + step]
            for (E, V), P in zip(out, L):
                pm = binom.pmf(k[None, :], v, np.clip(P[j], 0.0, 1.0)[:, None]); e1 = pm @ hk
                E[j] = e1; V[j] = np.maximum(pm @ hk2 - e1 * e1, 0.0)
    return out


def _island_of(i, isl_first, isl_last):
    """Island id per CpG index (-1 outside every island), from the pixel map's island bounds."""
    f = np.asarray(isl_first, np.int64); l = np.asarray(isl_last, np.int64); j = np.searchsorted(f, i, side="right") - 1
    ok = (j >= 0) & (f[np.clip(j, 0, len(f) - 1)] > 0) & (i <= l[np.clip(j, 0, len(l) - 1)]) & (i >= f[np.clip(j, 0, len(f) - 1)])
    return np.where(ok, j, -1)


def _chroms(r):
    import stage_iamcell_atlas as V3
    return sorted({f.split("/")[-1][len("cls_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/cls/")})


def never_marked_islands(isl_first, isl_last, r=None):
    """CpG islands unmethylated in every atlas v3 cell type: island CpGs whose class (tier1 cls) is 2 (bare) in EVERY cell column of the atlas
    v3; an island pixel qualifies when every one of its CpGs in the atlas does. The address only (the atlas's classes); no level is read.
    Cached per process. Returns dict(cpg, units, cells, island_cpgs, islands, ...)."""
    import stage_iamcell_atlas as V3
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    key = (os.path.abspath(r), len(isl_first))
    if key in _NM: return _NM[key]
    cells = V3.cells(r); keep, tot_u, bad_u, n_isl = [], [], [], 0
    for ch in _chroms(r):
        K = V3.layer("cls", ch, None, r=r); i = K["cpg"].to_numpy(np.int64); isl = _island_of(i, isl_first, isl_last); m = isl >= 0
        if not m.any(): continue
        cl = K[[c for c in cells if c in K.columns]].to_numpy()[m]; allbare = (cl == 2).all(1); n_isl += int(m.sum())
        keep.append(i[m][allbare]); tot_u.append(isl[m]); bad_u.append(isl[m][~allbare])
    cpg = np.sort(np.concatenate(keep)) if keep else np.zeros(0, np.int64)
    seen = np.unique(np.concatenate(tot_u)) if tot_u else np.zeros(0, np.int64); bad = np.unique(np.concatenate(bad_u)) if bad_u else np.zeros(0, np.int64)
    units = np.setdiff1d(seen, bad)
    out = dict(status="OK", cpg=cpg, units=units.astype(int).tolist(), cells=len(cells), island_cpgs=n_isl, islands=int(len(seen)),
               never_marked_cpgs=int(len(cpg)), never_marked_islands=int(len(units)),
               rule="island CpGs classed unmethylated (cls 2) in every one of the atlas v3 cell types; an island pixel when all its CpGs are",
               source="Atlas_IAMCell_v3 tier1 cls (10.5281/zenodo.25001829)")
    _NM[key] = out; return out


def meter_units(isl_first, isl_last, r=None):
    """The bare side's meter pixels: the island pixels unmethylated in every atlas v3 cell type (never_marked_islands). Raises when the atlas v3
    is absent: the meter never falls back to an older atlas."""
    nm = never_marked_islands(isl_first, isl_last, r)
    if nm.get("status") != "OK": raise RuntimeError("the meter's islands need the atlas v3: " + str(nm.get("reason")))
    return nm["units"]


class _Set:
    """Sums for one CpG set: entropy read, the law's expected entropy (and its variance), at the ceiling, at the floor, after a 1 % loss; calls,
    methylated calls and expected methylated calls; per-pixel sums for the standard errors (the CpGs of one pixel share molecules)."""
    def __init__(self, floor=False):
        self.s = dict(H=0.0, E=0.0, V=0.0, Emax=0.0, Efl=0.0, Eloss=0.0, k=0.0, n=0.0, ne=0.0, cpgs=0); self.floor = floor; self.u = []

    def add(self, m, u, H, E, V, Emax, Efl, Eloss, k, n, e):
        if not m.any(): return
        s = self.s; s["H"] += H[m].sum(); s["E"] += E[m].sum(); s["V"] += V[m].sum(); s["Emax"] += Emax[m].sum(); s["Efl"] += Efl[m].sum()
        s["Eloss"] += Eloss[m].sum(); s["k"] += k[m].sum(); s["n"] += n[m].sum(); s["ne"] += (n[m] * e[m]).sum(); s["cpgs"] += int(m.sum())
        uq, inv = np.unique(u[m], return_inverse=True)
        self.u.append(np.stack([np.bincount(inv, H[m]), np.bincount(inv, E[m]), np.bincount(inv, k[m]), np.bincount(inv, n[m]),
                                np.bincount(inv, n[m] * e[m])], 1))

    def result(self):
        s = self.s
        if s["cpgs"] == 0 or s["E"] <= 0: return dict(status="NOT_READ", reason="no CpG of this set read at two or more calls", cpgs=s["cpgs"])
        U = np.concatenate(self.u); R = s["H"] / s["E"]; rr = U[:, 0] - R * U[:, 1]; seH = math.sqrt(float((rr * rr).sum()))
        b = s["k"] / s["n"]; bl = s["ne"] / s["n"]; rl = U[:, 2] - b * U[:, 3]; se_b = math.sqrt(float((rl * rl).sum())) / s["n"]
        den = s["Emax"] - s["E"]
        out = dict(status="OK", ratio=round(R, 5), ratio_se=round(seH / s["E"], 5), counting_se_at_reference=round(math.sqrt(s["V"]) / s["E"], 5),
                   cpgs=s["cpgs"], pixels=int(len(U)), bits_read=round(s["H"], 3), bits_law=round(s["E"], 3), bits_full_surface=round(s["Emax"], 3),
                   ratio_at_full_surface=round(s["Emax"] / s["E"], 5),
                   headroom=(round((s["Emax"] - s["H"]) / den, 5) if den > 0 else None), headroom_se=(round(seH / den, 5) if den > 0 else None),
                   sensitivity_per_1pct_loss=round((s["Eloss"] - s["E"]) / s["E"], 5),
                   level=round(b, 6), level_law=round(bl, 6), level_change=round(b - bl, 6), level_change_se=round(se_b, 6), calls=int(s["n"]))
        if self.floor: out["ratio_at_floor"] = float(s["Efl"] / s["E"])
        return out


def read(Ccpg, umap, n_islands, shares, r=None, meter=None, nm=None, mols=None, mx=None):
    """The entropy readings and the stray writing at never-marked islands, on the law, per CpG of the atlas v3.
    Ccpg: the sample's per-CpG counts (stage_law_sphere.count_pat_cpg: meth_a, calls_a, meth_b, calls_b); umap: CpG -> pixel (islands first);
    n_islands: the number of island pixels; shares: the Deconvolver's shares; meter: the sample's islands meter (reported beside, not removed).
    Per CpG i: e_i = sum_c s_c level_c,i (held CpGs at the per-call level 1 - q, q = EPS_LAB(1 - law_level), as the Law Sphere);
    H_i = h2(k_i / n_i) read; the law's expected entropy E_i = E[h2(k/n_i)] at e_i (exact binomial sum at the CpG's own calls n_i); the same at
    the full surface (CEILING_EPS) and, at identity CpGs, at the lower fixed point (FLOOR; the entropy is symmetric in p and 1 - p).
    ratio = sum H / sum E (1 = the law; right of 1 = more writing toward the full surface); headroom = (sum E_full - sum H) / (sum E_full - sum E)
    (1 at the law, 0 at the full surface); sensitivity = the ratio's change when held CpGs lose LOSS_STEP of level; level change = calls-weighted
    level read minus the law's. Standard errors: ratio-estimator residuals summed per pixel (the CpGs of a pixel share molecules)."""
    import stage_iamcell_atlas as V3
    r = V3.root(r)
    if r is None: return dict(status="NOT_AVAILABLE", label=LABEL, reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    cells = V3.cells(r); s, miss = LS.match_cells(shares, cells)
    if not s: return dict(status="NOT_RUN", label=LABEL, reason="no share cell is a column of the atlas v3", unmatched=miss)
    cols = sorted(s); w = np.array([s[c] for c in cols]); nC = len(cols)
    calls = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); meth = np.asarray(Ccpg["meth_a"], float) + np.asarray(Ccpg["meth_b"], float)
    pile = LS.pileup_mask(calls[1:]); pile = np.concatenate([[False], pile])
    nmask = np.zeros(len(calls), bool)
    if nm is not None and nm.get("status") == "OK":
        c_ = np.asarray(nm["cpg"], np.int64); nmask[c_[(c_ >= 0) & (c_ < len(calls))]] = True
    SETS = {"identity CpGs": _Set(True), "held identity CpGs": _Set(True), "unmethylated identity CpGs": _Set(True), "CpG islands": _Set(),
            "partially methylated domains (loose)": _Set(), "rest": _Set()}
    HX = mols is not None and mx is not None and mx.get("E") is not None   # ENTROPY-EXACT: held calls against the counter's exact expectation (F702)
    if HX:
        _w = np.asarray(mols["w"], float) * np.clip(np.nan_to_num(np.asarray(mx["r"], float), nan=1.0), 0, 1) if mx.get("r") is not None else np.asarray(mols["w"], float)
        _c = np.asarray(mols["length"], float) - 2; _E = np.asarray(mx["E"], float); _ok = np.isfinite(_E); _f = np.asarray(mx["first"], np.int64)
        _f = np.where((_f >= 0) & (_f < len(calls)), _f, 0); NC = len(calls)
        h_obs = np.bincount(_f, _w * np.asarray(mols["iso"], float), NC); h_ch = np.bincount(_f, _w * _c, NC)
        h_chS = np.bincount(_f[_ok], (_w * _c)[_ok], NC); h_eS = np.bincount(_f[_ok], (_w * _E)[_ok], NC)
    BASIS = {"held identity CpGs": [0.0, 0.0]}
    CELL = {c: _Set(True) for c in cols}; NMI = dict(all=[0.0, 0.0, 0.0, 0, []], off_array=[0.0, 0.0, 0.0, 0, []]); arr_col = None
    for ch in _chroms(r):
        Lv = V3.layer("law_level", ch, cols, r=r); K = V3.layer("cls", ch, cols, r=r)
        i = Lv["cpg"].to_numpy(np.int64); ok_i = (i >= 1) & (i < len(calls)) & (i < len(umap) - 1)
        if not ok_i.any(): continue
        lv = Lv[cols].to_numpy(np.float64); cl = K.set_index("cpg").reindex(i)[cols].to_numpy()
        cl = np.nan_to_num(cl.astype(float), nan=0).astype(np.int64)
        hl = (cl == 1) & np.isfinite(lv); lvq = lv.copy(); lvq[hl] = 1 - LS.loss_of_eps(LC.EPS_LAB(1 - lv[hl]))   # as stage_law_sphere.expect_v3
        e = lvq @ w; ii = np.clip(i, 0, len(calls) - 1); n = calls[ii]; k = meth[ii]
        use = ok_i & np.isfinite(lvq).all(1) & (n >= MIN_CALLS) & ~pile[ii]
        if not use.any(): continue
        i, e, n, k, cl = i[use], e[use], n[use], k[use], cl[use]; u = umap[i]
        idh = (cl == 1).all(1); idb = (cl == 2).all(1); ident = idh | idb
        loose = ((cl == 3) @ w) > MAJORITY; isl = u < n_islands; rest = ~ident & ~isl & ~loose
        ni = n.astype(np.int64); held_side = idh | ((cl == 1) @ w > MAJORITY)
        (E, V), (Emax, _), (Efl, _), (Eloss, _) = expected_h(ni, [e, LC.CEILING_EPS, LC.FLOOR, np.where(held_side, np.clip(e - LOSS_STEP, 0, 1), e)])
        H = h2(k / n)
        args = (u, H, E, V, Emax, Efl, Eloss, k, n, e)
        if HX:   # held side on the counter's held calls: each molecule keyed to its first call's CpG, as the counter keys it
            chi, obi = h_ch[i], h_obs[i]; rate = np.where(h_chS[i] > 0, h_eS[i] / np.maximum(h_chS[i], 1e-300), np.nan)
            mh_ = (chi >= MIN_CALLS) & np.isfinite(rate); nh_ = np.where(mh_, np.rint(chi), MIN_CALLS).astype(np.int64); eh_ = np.where(mh_, 1 - rate, 0.5)
            (Eh, Vh), (Emh, _), (Efh, _), (Elh, _) = expected_h(nh_, [eh_, LC.CEILING_EPS, LC.FLOOR, np.clip(eh_ - LOSS_STEP, 0, 1)])
            argh = (u, h2(np.where(mh_, 1 - obi / np.maximum(chi, 1e-300), 0.0)), Eh, Vh, Emh, Efh, Elh, np.where(mh_, chi - obi, 0.0), np.where(mh_, chi, 0.0), eh_)
            BASIS["held identity CpGs"][0] += n[idh].sum(); BASIS["held identity CpGs"][1] += chi[idh & mh_].sum()
            SETS["identity CpGs"].add(idh & mh_, *argh); SETS["identity CpGs"].add(idb, *args)
            SETS["held identity CpGs"].add(idh & mh_, *argh)
            for nm_, m in (("unmethylated identity CpGs", idb), ("CpG islands", isl), ("partially methylated domains (loose)", loose), ("rest", rest)): SETS[nm_].add(m, *args)
        else:
            for nm_, m in (("identity CpGs", ident), ("held identity CpGs", idh), ("unmethylated identity CpGs", idb), ("CpG islands", isl),
                           ("partially methylated domains (loose)", loose), ("rest", rest)):
                SETS[nm_].add(m, *args)
        for j, c in enumerate(cols):
            if nC == 1: m = ident
            else:
                oth = np.delete(cl, j, 1); m = ((cl[:, j] == 1) | (cl[:, j] == 2)) & ((oth == 1) | (oth == 2)).all(1) & (oth != cl[:, [j]]).all(1)
            if HX: CELL[c].add(m & (cl[:, j] == 1) & mh_, *argh)   # each found cell at its own held CpGs, on held calls (its bare-side CpGs wait for the stray-side expectation)
            else: CELL[c].add(m, *args)
        mn = nmask[i]
        if mn.any():
            onarr = np.zeros(len(i), bool)
            try:
                S = V3.layer("sites", ch, None, r=r)
                if "array" in S.columns:
                    arr_col = "array"; a_ = S.set_index("cpg").reindex(i)["array"].to_numpy(); onarr = np.nan_to_num(a_.astype(float), nan=0) != 0
            except Exception: pass
            for key, m in (("all", mn), ("off_array", mn & ~onarr)):
                if m.any():
                    acc = NMI[key]; acc[0] += k[m].sum(); acc[1] += n[m].sum(); acc[2] += (n[m] * e[m]).sum(); acc[3] += int(m.sum())
                    uq, inv = np.unique(u[m], return_inverse=True); acc[4].append(np.stack([np.bincount(inv, k[m]), np.bincount(inv, n[m] * e[m])], 1))
    ident = SETS["identity CpGs"].result()
    out = dict(stage="methylation entropy on IAM's Law (atlas v3, per CpG)", status=ident.get("status"), label=LABEL,
               reading="normalized methylation entropy: the sample's entropy over the law's reference entropy, CpG by CpG at the sample's own depth",
               field_names="methylation entropy (Xie et al. 2011); epipolymorphism (Landan et al. 2012)",
               beside="the information written on the surface, in bits (Shannon 1948); the full surface, every identity CpG at a coin flip, is the "
                      "saturated bound (Bekenstein 1973)",
               atlas="Atlas_IAMCell v3 (10.5281/zenodo.25001829)", shares_used={c: round(v, 4) for c, v in s.items()}, unmatched_cells=miss,
               identity=ident, by_compartment={k_: v.result() for k_, v in SETS.items() if k_ != "identity CpGs"},
               each_cell={c: dict(CELL[c].result(), share=round(float(s[c]), 4),
                                  set="CpGs where this cell's class (held or unmethylated) differs from every other found cell's") for c in cols},
               gauge="1 = IAM's Law at this sample's cells and depth; right of 1 = more writing toward the full surface (ratio_at_full_surface: every "
                     "CpG at a coin flip); left of 1 toward the lower fixed point (ratio_at_floor, identity CpGs); headroom 1 at the law, 0 at the full surface",
               law=dict(CEILING_EPS=LC.CEILING_EPS, FLOOR=LC.FLOOR, laboratory_term=LC.ATLAS_TERM_LAW),
               rules=dict(min_calls=MIN_CALLS, loss_step=LOSS_STEP, loose_majority=MAJORITY, pileups="left out (stage_law_sphere.pileup_mask)"),
               replaced=REPLACED_BY,
               basis=(dict(rule="held identity CpGs and each found cell's own held CpGs read on the counter's held calls (isolated losses over interior "
                               "calls on its qualifying molecules, each molecule at its first call's CpG) against the law's exact expectation for the same "
                               "molecules (the Law Sphere's, F702); unmethylated identity CpGs, islands, loose domains and the rest on every call; each "
                               "cell's unmethylated-side CpGs are not read until the stray side has its exact expectation (ENTROPY-EXACT)",
                          calls={k_: dict(all_calls=int(v[0]), held_calls_read=int(v[1])) for k_, v in BASIS.items()}) if HX
                      else dict(rule="every call (no qualifying molecules or exact expectation given)")))
    nmo = dict(reading="stray hypermethylation at never-marked CpG islands (CpG island methylator phenotype; Toyota et al. 1999), against the law's stray level",
               set=(nm or {}).get("rule"), meter_beside=meter,
               note="the islands meter (library false-call floor) is counted on the same islands; it is reported beside, not removed")
    for key, acc in NMI.items():
        if acc[1] <= 0 or acc[2] <= 0:
            nmo[key] = dict(status="NOT_READ", reason=("off-array subset needs the atlas sites layer's 'array' column" if key == "off_array" and arr_col is None
                                                     else "no never-marked island CpG read at two or more calls")); continue
        U = np.concatenate(acc[4]); ratio = acc[0] / acc[2]; rr = U[:, 0] - ratio * U[:, 1]
        nmo[key] = dict(status="OK", level=round(acc[0] / acc[1], 6), level_law=round(acc[2] / acc[1], 6), ratio=round(ratio, 4),
                        ratio_se=round(math.sqrt(float((rr * rr).sum())) / acc[2], 4), cpgs=acc[3], pixels=int(len(U)), calls=int(acc[1]))
    nmo["status"] = (nmo.get("all") or {}).get("status", "NOT_READ") if nm and nm.get("status") == "OK" else "NOT_AVAILABLE"
    out["_never_marked"] = nmo
    return out


def mixture_maintenance(whole, each_cell=None):
    """C18: the whole-sample maintenance error rate in a mixture, read from the Law Sphere on the atlas v3 (stage_law_sphere.reading_v3 'whole'):
    the pooled held error over the law's held error in the sample's own shares, on the atlas laboratory's term (A_CONTROL_FREE), with its counting
    standard error, the operating range OPERATING_HALFWIDTH(se, SD_PERSON_LN_HELD) (k = 2) and its state. A summary line: each found cell's own
    maintenance score on the law (each_cell) is listed beside it and is the answer."""
    w = whole or {}
    if w.get("hold_vs_law") is None or not w.get("hold_vs_law_se"):
        return dict(status="NOT_READ", reason="the Law Sphere on the atlas v3 gave no maintenance reading: " + str(w.get("hold_vs_law_status") or "no cell shares, or no held-error chances"))
    A = float(w["hold_vs_law"]); se_ln = float(w["hold_vs_law_se"]) / A; hw = float(LC.OPERATING_HALFWIDTH(se_ln, LC.SD_PERSON_LN_HELD)); lnA = math.log(A)
    state = "inside the operating range" if abs(lnA) <= hw else ("exceedance above" if lnA > 0 else "exceedance below")
    ep = float(w["law_held_err"]) if w.get("law_held_err") is not None else float(w["held_losses_expected"]) / max(float(w["held_chances"]), 1e-12)   # F702: the exact expectation's own rate
    cells = []
    for c, v in ((each_cell or {}).get("cells") or {}).items():
        h = (v or {}).get("held") or {}
        cells.append(dict(cell=c, maintenance_error_rate=h.get("A_cell"), se=h.get("A_se")))
    return dict(status="OK", reading="whole-sample maintenance error rate in a mixture (observed over the law in the sample's shares)",
                beside="a summary over the mixed sky (component separation reads each component; Planck Collaboration 2018)",
                maintenance_error_rate=round(A, 4), maintenance_error_rate_se=round(float(w["hold_vs_law_se"]), 4), state=state,
                operating_range=[round(math.exp(-hw), 4), round(math.exp(hw), 4)], operating_halfwidth_ln=round(hw, 5), person_width_ln=float(LC.SD_PERSON_LN_HELD),
                held_error=w.get("held_err"), law_held_error=ep, held_chances=w.get("held_opp"), laboratory_term=float(LC.ATLAS_TERM_LAW),
                floor=float(LC.A_CONTROL_FREE(LC.FLOOR, ep)), ceiling=float(LC.A_CONTROL_FREE(LC.CEILING_EPS, ep)),
                scope="the whole sample: a summary line; each cell's own score on the law is the answer", each_cell=cells,
                source="development.law_sphere.whole (stage_law_sphere.reading_v3 on the atlas v3)")


def restore_balance(score):
    """D08: the restore balance of the unmethylated record, the balance of the unwritten record at l* = 1/e (kept = unwritten, lost = a stray
    write): Q_BARE at the sample's own bare amount n_b (its bare line) and at the law's n_b (NB_BARE at the cell's kappa and the sample's loose
    share), beside the paid-pump ceiling. Read from the bare-side score; nothing typed."""
    sc = score or {}; nb_s = sc.get("n_b_sample"); nb_l = (sc.get("lnD_law_terms") or {}).get("n_b_law")
    if sc.get("status") != "OK" or nb_l is None:
        return dict(status="NOT_READ", reason="the bare-side score did not run (no bare line or no loose share)")
    return dict(status="OK", reading="restore balance of the unmethylated record at l* = 1/e",
                restore_balance=(round(float(LC.Q_BARE(float(nb_s))), 6) if nb_s is not None else None),
                restore_balance_law=round(float(LC.Q_BARE(float(nb_l))), 6), pump_ceiling=float(LC.PUMP_CEILING),
                n_b_sample=nb_s, n_b_law=nb_l, function="Q_BARE (IAM-Web eq:Q_BARE)")


def retention_map(C, X, path=None):
    """C20: retention energy per pixel, E_u = E_OF_EPS(h_u) with h_u = held errors / chances on the pixel (>= stage_law_sphere.MIN_OPP chances,
    pile-ups out), its counting band E_OF_EPS(h -/+ 2 se) (se binomial), and the law's E at the pixel, E_OF_EPS(EPS_LAB(law held error)).
    Writes the map (unit, E, band, law E) to `path` (.csv.gz) when given; returns a summary."""
    if X is None or X.get("status") != "OK": return dict(status="NOT_AVAILABLE", reason="the law's expected point on the atlas v3 was not built")
    nU = len(X["eps"]); err, opp = (np.asarray(C[k], float)[:nU] for k in ("err", "opp")); ex = np.asarray(X["eps"], float)
    calls = np.asarray(C["calls_a"], float)[:nU] + np.asarray(C["calls_b"], float)[:nU]; pile = LS.pileup_mask(calls)
    ok = (opp >= LS.MIN_OPP) & np.isfinite(ex) & (ex > 0) & ~pile & (err > 0) & (err < opp)
    if not ok.any(): return dict(status="NOT_READ", reason="no pixel with enough held-error chances")
    h = err[ok] / opp[ok]; se = np.sqrt(h * (1 - h) / opp[ok])
    E = LC.E_OF_EPS(h); lo = LC.E_OF_EPS(np.clip(h + 2 * se, 1e-12, 1 - 1e-12)); hi = LC.E_OF_EPS(np.clip(h - 2 * se, 1e-12, 1 - 1e-12))
    El = LC.E_OF_EPS(LC.EPS_LAB(ex[ok])); inside = (El >= lo) & (El <= hi)
    hp = float(err[ok].sum() / opp[ok].sum()); hl = float((opp[ok] * ex[ok]).sum() / opp[ok].sum()); se_w = math.sqrt(hp * (1 - hp) / float(opp[ok].sum()))
    q = np.quantile(E, [0.1, 0.5, 0.9])
    out = dict(status="OK", reading="retention energy per methylated CpG, pixel by pixel (kT)", beside="an energy map of the record, read like a sky map pixel by pixel",
               pixels=int(ok.sum()), E_whole=round(float(LC.E_OF_EPS(hp)), 4), E_whole_band=[round(float(LC.E_OF_EPS(hp + 2 * se_w)), 4), round(float(LC.E_OF_EPS(hp - 2 * se_w)), 4)],
               E_law_whole=round(float(LC.E_OF_EPS(LC.EPS_LAB(hl))), 4), E_hold=float(LC.E_HOLD), E_pixels_p10_p50_p90=[round(float(x), 4) for x in q],
               law_inside_band_share=round(float(inside.mean()), 4), below_law_share=round(float((hi < El).mean()), 4), above_law_share=round(float((lo > El).mean()), 4),
               band="counting, k = 2 (binomial on the pixel's own held errors)")
    if path:
        import pandas as pd
        pd.DataFrame(dict(unit=np.where(ok)[0], E=np.round(E, 4), E_lo=np.round(lo, 4), E_hi=np.round(hi, 4), E_law=np.round(El, 4), chances=opp[ok].astype(int))).to_csv(path, index=False)
        out["map_file"] = os.path.basename(path)
    return out


def retire_old(o):
    """Nothing old in the output: the readings these replace leave the bundle (git history keeps them). Returns the keys removed."""
    gone = [k for k in RETIRED if k in o]
    for k in gone: o.pop(k, None)
    return gone


CLOCK_V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runtime Matrices", "Clock_Sites", "epitoc2_sites_v3.csv")


def clock_cpgs(path=None):
    """Decision D15 (2026-12-10): the epiTOC2 mitotic-clock CpGs (Teschendorff 2020) keyed by CpG number, the hg19 CpG index the .pat files and
    Atlas_IAMCell_v3 share (its 'cpg'), from Runtime Matrices/Clock_Sites/epitoc2_sites_v3.csv. No older atlas is read at run time. Returns
    (CpG numbers, what) or ([], the reason)."""
    import csv
    p = path or CLOCK_V3
    if not os.path.exists(p): return [], "not counted: Runtime Matrices/Clock_Sites/epitoc2_sites_v3.csv is missing (build it with build_clock_key)"
    rows = [r for r in csv.DictReader(l for l in open(p, encoding="utf-8") if not l.startswith("#")) if (r.get("cpg") or "").strip()]
    return sorted({int(r["cpg"]) for r in rows}), (f"the epiTOC2 mitotic-clock CpGs ({len(rows)} of the clock's probes, keyed by CpG number; "
                                                  "Runtime Matrices/Clock_Sites/epitoc2_sites_v3.csv; register C3)")


def build_clock_key(probe_csv, key_parquet, out=None):
    """Decision D15: written once, off the button. The clock's probe list (epitoc2_sites.csv: probe, delta, beta0) keyed by CpG number from a
    probe-to-CpG table (columns probe, chrom_hg19, pos_hg19, loyfer_cpg_index: the hg19 CpG index the atlas v3 'cpg' uses). Writes probe,
    delta, beta0, chrom, pos_hg19, cpg; a probe without a CpG number keeps an empty cpg. Returns the counts."""
    import pandas as pd
    P = pd.read_csv(probe_csv, comment="#"); K = pd.read_parquet(key_parquet).drop_duplicates("probe").set_index("probe")
    P["chrom"] = P.probe.map(K["chrom_hg19"]); P["pos_hg19"] = P.probe.map(K["pos_hg19"]).astype("Int64"); P["cpg"] = P.probe.map(K["loyfer_cpg_index"]).astype("Int64")
    o = out or CLOCK_V3
    with open(o, "w", encoding="utf-8") as fh:
        fh.write("# The 163 epiTOC2 mitotic-clock CpGs (Teschendorff 2020, Genome Medicine 12:56) keyed by CpG number: the hg19 CpG index shared by the\n"
                 "# .pat files and Atlas_IAMCell_v3 ('cpg'). Built once by stage_entropy_law.build_clock_key from epitoc2_sites.csv (decision D15, 2026-12-10).\n")
        P[["probe", "delta", "beta0", "chrom", "pos_hg19", "cpg"]].to_csv(fh, index=False)
    return dict(probes=int(len(P)), keyed=int(P["cpg"].notna().sum()), out=o)
