"""'Where it changed' for instruments that read regions, not single places: the Locator's reading (stage_where) on GROUPS of Law Sphere units,
one region set per instrument, each read on the instrument's own side against its own measured healthy null.

Region sets (Runtime Matrices/Where/where_sets_v1.npz, built by build_where_groups.py from frozen files; nothing fitted):
  copy_timing_late / copy_timing_early  loss side: one group per replication-timing domain (a run of consecutive units of one timing third on one
                                        chromosome), for the default thirds and each family's own (blood, endothelial, epithelial), as the copy-timing
                                        instrument counts them
  clock_sites                           gain side: one group per epiTOC2 clock CpG (Teschendorff 2020), the units holding it and 25 CpGs either side
  islands_territory                     gain side: one group per CpG island unit
  islands_meter_runs                    gain side: the islands meter's own islands (the island sites every healthy type keeps unmarked) in runs of
                                        100 consecutive islands along one chromosome: a laboratory error raises every island alike and is absorbed
                                        by the sample's own rate; a local gain is named by its run (edit 297)
For a group: observed = the sum of the sample's counts over its units; expected = the sum of the Locator's per-unit expectations (healthy relative
rate in the sample's own Deconvolver mix, times the sample's own rate). The p value is negative binomial with the variance inflation measured on the
healthy leave-one-out null of the 156 atlas libraries in bins of expected count, per family, region set and side (where_groups_null_v4.json; a bin
with too few healthy groups takes the nearest measured bin's inflation);
Benjamini-Hochberg 5 % per sample, region set and side. Each set prints its detection limit at the median group."""
import os, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); WDIR = os.path.join(HERE, "Runtime Matrices", "Where")
SETS_FILE = os.path.join(WDIR, "where_sets_v3.npz"); NULL_FILE = os.path.join(WDIR, "where_groups_null_v5.json")
FAMILIES = ("default", "blood", "endothelial", "epithelial")   # the copy-timing families; clock sites and islands are the same in every family
TOP_GROUPS = 200   # places per region set kept in the bundle
EBG = np.array([0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 1e12])   # bins of expected count (groups reach thousands)

def load_sets(family, path=None):
    """{set name: (side, [groups of unit ids])} for one family, from the shipped region-set file."""
    Z = np.load(path or SETS_FILE); out = {}
    for k in Z.files:
        if k.startswith(f"{family}|") and k.endswith("|units"):
            b = k[:-6]; u, off = Z[k], Z[b + "|off"]; out[b.split("|", 1)[1]] = (str(Z[b + "|side"]), [u[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)])
    return out

def expected_per_unit(C, shares, side):
    """The Locator's per-unit observed and expected on one side (stage_where's own arithmetic), over the reference's units."""
    import stage_where as SW
    Rf = SW.load_ref(); u = Rf["unit"]; n = len(C["err"]); e, o = ("err", "opp") if side == "loss" else ("gerr", "gopp")
    w = np.array([float(shares.get(t, 0.0)) for t in Rf["types"]]); w = w / max(w.sum(), 1e-12)
    inr = u < n; obs = np.zeros(len(u)); opp = np.zeros(len(u)); obs[inr] = np.asarray(C[e])[u[inr]]; opp[inr] = np.asarray(C[o])[u[inr]]
    Rt = Rf[side].astype(np.float64); W = np.where(np.isfinite(Rt), w[:, None], 0.0); r = np.nansum(np.nan_to_num(Rt) * W, 0) / np.maximum(W.sum(0), 1e-12)
    ref_u = inr & (W.sum(0) > 0); s = float(obs[ref_u].sum() / max(opp[ref_u].sum(), 1)); E = np.where(ref_u, opp * s * r, 0.0)
    return u, obs, E

def group_counts(u, obs, E, groups):
    """Observed and expected summed over each group's units, and the number of its units the reference reads."""
    pos = {int(x): k for k, x in enumerate(u)}; O = np.zeros(len(groups)); X = np.zeros(len(groups)); nu = np.zeros(len(groups), int)
    for g, G in enumerate(groups):
        ks = [pos[x] for x in G if x in pos]
        if ks: O[g] = obs[ks].sum(); X[g] = E[ks].sum(); nu[g] = len(ks)
    return O, X, nu

def pval_g(obs, E, bins):
    """Upper-tail p: negative binomial with mean E and variance phi x E, phi measured per bin of expected count (EBG); Poisson when phi <= 1."""
    from scipy.stats import nbinom, poisson
    p = np.ones(len(obs)); b = np.clip(np.digitize(E, EBG) - 1, 0, len(EBG) - 2)
    meas = [k for k, B in enumerate(bins) if B.get("phi")]   # edit 297: a bin with too few healthy groups takes the nearest measured bin's phi, never Poisson
    for k, B in enumerate(bins):
        m = b == k
        if not m.any(): continue
        phi = B.get("phi") or (bins[min(meas, key=lambda j: (abs(j - k), -j))]["phi"] if meas else 1.0)
        if phi <= 1.0001: p[m] = poisson.sf(obs[m] - 1, E[m])
        else: r = E[m] / (phi - 1); p[m] = nbinom.sf(obs[m] - 1, r, r / (r + E[m]))
    return np.clip(p, 1e-300, 1)

def detection_limit_g(E, bins, cut):
    """At the median group's expected count: the smallest observed count, as a multiple of expected, whose p is below the sample's p cut."""
    if not len(E): return None
    e = float(np.median(E)); k = np.arange(int(np.ceil(e)), int(np.ceil(e * 40)) + 2, max(1, int(e // 200) or 1)).astype(float)
    p = pval_g(k, np.full(len(k), e), bins); ok = np.nonzero(p <= cut)[0]
    return dict(median_expected=round(e, 2), times_expected=round(float(k[ok[0]] / e), 2) if len(ok) else None)

def pval_own(obs, E, phi):
    """Edit 297: negative binomial upper tail with each group's own measured phi (its healthy spread; Poisson where phi is 1)."""
    from scipy.stats import nbinom, poisson
    p = np.where(phi <= 1.0001, poisson.sf(obs - 1, E), 1.0); m = phi > 1.0001
    if m.any(): r = E[m] / (phi[m] - 1); p[m] = nbinom.sf(obs[m] - 1, r, r / (r + E[m]))
    return np.clip(p, 1e-300, 1)

def _split_null(nl):
    """A region set's null: {'bins': [...], 'group_phi': [...]} (edit 297) or the earlier list of bins."""
    return (nl, None) if isinstance(nl, list) else (nl["bins"], nl.get("group_phi"))

def _pvals(O, X, m, nl):
    """Each group's own phi where it was measured (at least 50 healthy libraries), else the bin's (nearest measured bin)."""
    bins, gp = _split_null(nl); p = np.ones(len(O))
    if gp is None: p[m] = pval_g(O[m], X[m], bins); return p, None
    gp = np.array([np.nan if v is None else v for v in gp], float); own = m & np.isfinite(gp); rest = m & ~own
    if own.any(): p[own] = pval_own(O[own], X[own], gp[own])
    if rest.any(): p[rest] = pval_g(O[rest], X[rest], bins)
    return p, gp

def _limit(X, m, nl, gp, cut):
    """The detection limit at the median tested group: its expected count and, with own spreads, the median own phi."""
    bins, _ = _split_null(nl)
    if gp is None or not np.isfinite(gp[m]).any(): return detection_limit_g(X[m], bins, cut)
    e = float(np.median(X[m])); ph = float(np.nanmedian(gp[m])); k = np.arange(int(np.ceil(e)), int(np.ceil(e * 40)) + 2, max(1, int(e // 200) or 1)).astype(float)
    pk = pval_own(k, np.full(len(k), e), np.full(len(k), ph)); ok = np.nonzero(pk <= cut)[0]
    return dict(median_expected=round(e, 2), median_phi=round(ph, 2), times_expected=round(float(k[ok[0]] / e), 2) if len(ok) else None)

def read(C, shares, sets, null):
    """Grouped places for every region set given. null: {set name: bins}."""
    import stage_where as SW
    out = {}
    for name, (side, groups) in sets.items():
        if name not in null: out[name] = dict(status="NOT_RUN", reason="no measured null for this region set"); continue
        u, obs, E = expected_per_unit(C, shares, side); O, X, nu = group_counts(u, obs, E, groups); m = X > 0
        p, gp = _pvals(O, X, m, null[name]); keep, qv, cut = SW.bh(p[m]); idx = np.where(m)[0]; P = idx[keep]
        z = (O[P] - X[P]) / np.sqrt(X[P]); order = np.argsort(-z)
        pl = [dict(group=int(g), units=[int(x) for x in groups[g]][:60], observed=int(O[g]), expected=round(float(X[g]), 3), times_expected=round(float(O[g] / X[g]), 2), z=round(float(zz), 2))
              for g, zz in zip(P[order], z[order])]
        out[name] = dict(status="OK", side=side, groups=len(groups), tested=int(m.sum()), called=int(len(P)), p_cut=float(cut), detection_limit=_limit(X, m, null[name], gp, cut),
                         places=pl[:TOP_GROUPS], places_in_bundle=min(len(pl), TOP_GROUPS))
    return out

def read_all(C, shares):
    """Every region set of every family on one sample: copy timing for each family's timing lines; clock sites and islands once."""
    N = json.load(open(NULL_FILE))["sets"]; out = dict(status="OK", fdr=0.05, null="where_groups_null_v5.json (leave-one-out, 156 healthy atlas libraries, every unit; each group's own spread)", families={})
    for fam in FAMILIES:
        S = load_sets(fam)
        if fam != "default": S = {k: v for k, v in S.items() if k.startswith("copy_timing")}   # clock sites, islands and the meter runs are the same in every family
        out["families"][fam] = read(C, shares, S, {nm: N[f"{fam}|{nm}"] for nm in S if f"{fam}|{nm}" in N})
    return out
