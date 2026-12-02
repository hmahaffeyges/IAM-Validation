"""Builds the region sets of 'where it changed' for instruments that read regions (stage_where_groups.py) and their measured healthy null.
  python3 build_where_groups.py sets OUT.npz                      region sets from frozen files on main (timing thirds, epiTOC2 list, island units)
  python3 build_where_groups.py null ATLAS_CSV COUNTS_DIR SETS.npz OUT.json   the leave-one-out null from the healthy atlas libraries' all-unit counts
Region sets: copy-timing domains (runs of consecutive units of one timing third on one chromosome, per family), epiTOC2 clock sites (the units
holding each clock CpG and 25 CpGs either side), CpG islands. Null: each healthy library's counts against its own cell type's rate built without
it, summed per group; phi = var(z) per bin of expected count, per family, region set and side."""
import os, json, numpy as np

CHAIN = None
METER_RUN = 100   # islands per run of the islands meter's region set
DOMAIN_RUN = 100   # units per run of the loosely held domains' region set (seq.14.where)

def _chain():
    return CHAIN or os.environ.get("IAM_CHAIN") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

def unit_map():
    import sys; sys.path.insert(0, _chain()); import stage_law_sphere as LS
    Z = np.load(os.path.join(_chain(), "Runtime Matrices", "Seq_Atlas", "law_sphere", "units.npz"))
    return LS.unit_map(Z["isl_first"], Z["isl_last"], int(Z["block"][0]), int(Z["n_cpg"][0])), len(Z["isl_first"])

def region_sets(timing_family="blood"):   # timing_family None: the default thirds file
    """Returns {set name: (side, [groups of unit ids])}. Pure lookup of frozen files; nothing fitted."""
    import pandas as pd, pyarrow.parquet as pq
    um, nI = unit_map(); n = len(um) - 2; R = {}
    T = np.load(os.path.join(_chain(), "Runtime Matrices", "Replication_Timing", (f"hg19_cpg_timing_thirds_{timing_family}_v1.npz" if timing_family else "hg19_cpg_timing_thirds_v1.npz")))
    lab = np.zeros(n + 2, np.int8); st = T["starts"].astype(np.int64); lb = T["labels"].astype(np.int8)
    for k in range(len(st)):
        a = max(int(st[k]), 1); b = int(st[k + 1]) if k + 1 < len(st) else n + 1; lab[a:b] = lb[k]
    # each unit's timing third: the majority label of its CpGs (islands included)
    uid = um[1:n + 1]; L = lab[1:n + 1]; nU = int(uid.max()) + 1
    cnt = np.zeros((nU, 4)); np.add.at(cnt, (uid, L), 1); ulab = cnt[:, 1:].argmax(1) + 1; ulab[cnt[:, 1:].sum(1) == 0] = 0
    first = np.full(nU, n + 1); np.minimum.at(first, uid, np.arange(1, n + 1))
    chrom = np.searchsorted(_chrom_starts(), first, side="right")
    order = np.argsort(first); groups = {1: [], 2: [], 3: []}; cur = []; cl = None; cc = None
    for u in order:
        l, c = int(ulab[u]), int(chrom[u])
        if cur and (l != cl or c != cc):
            if cl in groups: groups[cl].append(cur)
            cur = []
        cur.append(int(u)); cl, cc = l, c
    if cur and cl in groups: groups[cl].append(cur)
    R["copy_timing_early"] = ("loss", groups[1]); R["copy_timing_late"] = ("loss", groups[3])
    K = pq.read_table(os.path.join(_chain(), "..", "atlas", "v2.1", "sites_sequencing_key.parquet"), columns=["probe", "loyfer_cpg_index"]).to_pandas()
    P = pd.read_csv(os.path.join(_chain(), "Runtime Matrices", "Clock_Sites", "epitoc2_sites.csv"), comment="#").probe
    ix = K[K.probe.isin(set(P))].dropna().loyfer_cpg_index.astype(int)
    R["clock_sites"] = ("gain", [sorted({int(um[i + d]) for d in range(-25, 26) if 1 <= i + d <= n}) for i in ix])
    R["islands_territory"] = ("gain", [[j] for j in range(nI)])
    # the islands meter's own islands (stage_metaa_atlas.territory_sets()["islands"]: the island sites every healthy type keeps unmarked), in runs
    # of METER_RUN consecutive islands along one chromosome: a laboratory error raises every island alike and is absorbed by the sample's own rate;
    # a local gain is named by its run
    import sys as _s; _s.path.insert(0, _chain()); import stage_metaa_atlas as SA
    mi = K[K.probe.isin(set(SA.territory_sets()["islands"]))].dropna().loyfer_cpg_index.astype(int).to_numpy(); mi = mi[(mi >= 1) & (mi <= n)]
    mu = np.unique(um[mi]); mu = mu[mu < nI]; mf = np.full(nI, n + 1); np.minimum.at(mf, um[1:n + 1][um[1:n + 1] < nI], np.arange(1, n + 1)[um[1:n + 1] < nI])
    mu = mu[np.argsort(mf[mu])]; mc = np.searchsorted(_chrom_starts(), mf[mu], side="right"); runs = []
    for c in np.unique(mc):
        q = mu[mc == c].tolist(); runs += [q[i:i + METER_RUN] for i in range(0, len(q), METER_RUN) if len(q[i:i + METER_RUN]) >= METER_RUN // 2]
    R["islands_meter_runs"] = ("gain", runs)
    # the territories' loosely held domains (stage_metaa_atlas.territory_sets()["domains"]: sites every healthy type keeps mostly marked, mean
    # >= 0.75, but loosely: some type at 0.2-0.7), on the LOSS side, in runs of DOMAIN_RUN consecutive units along one chromosome (seq.14.where)
    di = K[K.probe.isin(set(SA.territory_sets()["domains"]))].dropna().loyfer_cpg_index.astype(int).to_numpy(); di = di[(di >= 1) & (di <= n)]
    du = np.unique(um[di]); df_ = np.full(int(um.max()) + 1, n + 1); np.minimum.at(df_, um[1:n + 1], np.arange(1, n + 1))
    du = du[np.argsort(df_[du])]; dc = np.searchsorted(_chrom_starts(), df_[du], side="right"); druns = []
    for c in np.unique(dc):
        q = du[dc == c].tolist(); druns += [q[i:i + DOMAIN_RUN] for i in range(0, len(q), DOMAIN_RUN) if len(q[i:i + DOMAIN_RUN]) >= DOMAIN_RUN // 2]
    R["domains_runs"] = ("loss", druns)
    return R

def _chrom_starts():
    J = json.load(open(os.path.join(_chain(), "Runtime Matrices", "IAM_A_Positions", "hg19_cpg_chrom_ranges.json")))
    rg = next(v for v in J.values() if isinstance(v, dict) and "chr1" in v)
    return np.array(sorted(int(v[0]) for v in rg.values()))

def expected_per_unit(C, shares, side):
    """The Locator's per-unit observed and expected on one side (stage_where.read's own arithmetic), over the reference's units."""
    import stage_where as SW
    Rf = SW.load_ref(); u = Rf["unit"]; n = len(C["err"]); e, o = ("err", "opp") if side == "loss" else ("gerr", "gopp")
    w = np.array([float(shares.get(t, 0.0)) for t in Rf["types"]]); w = w / max(w.sum(), 1e-12)
    inr = u < n; obs = np.zeros(len(u)); opp = np.zeros(len(u)); obs[inr] = np.asarray(C[e])[u[inr]]; opp[inr] = np.asarray(C[o])[u[inr]]
    Rt = Rf[side].astype(np.float64); W = np.where(np.isfinite(Rt), w[:, None], 0.0); r = np.nansum(np.nan_to_num(Rt) * W, 0) / np.maximum(W.sum(0), 1e-12)
    ref_u = inr & (W.sum(0) > 0); s = float(obs[ref_u].sum() / max(opp[ref_u].sum(), 1)); E = np.where(ref_u, opp * s * r, 0.0)
    return u, obs, E

def group_counts(u, obs, E, groups):
    pos = {int(x): k for k, x in enumerate(u)}; O = np.zeros(len(groups)); X = np.zeros(len(groups)); nu = np.zeros(len(groups), int)
    for g, G in enumerate(groups):
        ks = [pos[x] for x in G if x in pos]
        if ks: O[g] = obs[ks].sum(); X[g] = E[ks].sum(); nu[g] = len(ks)
    return O, X, nu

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
    """Grouped places for every region set. null: {set name: bins} from null_of_groups (bins as stage_where's null)."""
    import stage_where as SW
    out = dict(status="OK", fdr=SW.FDR)
    for name, (side, groups) in sets.items():
        if name not in null: out[name] = dict(status="NOT_RUN", reason="no measured null for this region set yet"); continue
        u, obs, E = expected_per_unit(C, shares, side); O, X, nu = group_counts(u, obs, E, groups); m = X > 0
        p, gp = _pvals(O, X, m, null[name]); keep, qv, cut = SW.bh(p[m]); idx = np.where(m)[0]; P = idx[keep]
        z = (O[P] - X[P]) / np.sqrt(X[P]); order = np.argsort(-z)
        out[name] = dict(side=side, groups=len(groups), tested=int(m.sum()), called=int(len(P)), p_cut=float(cut),
                         detection_limit=_limit(X, m, null[name], gp, cut),
                         places=[dict(group=int(g), units=[int(x) for x in groups[g]][:60], observed=int(O[g]), expected=round(float(X[g]), 3),
                                      times_expected=round(float(O[g] / X[g]), 2), z=round(float(zz), 2)) for g, zz in zip(P[order], z[order])])
    return out

EBG = np.array([0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 1e12])   # groups reach expected counts in the thousands

def pval_g(obs, E, bins):
    """As stage_where.pval, on the extended bins EBG: negative binomial, mean E, variance phi x E (phi measured per bin); Poisson when phi <= 1."""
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

def save_sets(path, families=("blood", "endothelial", "epithelial", None)):
    """Every region set for each timing family, flattened for shipping: per (family, set) the side, the units and the group offsets."""
    D = {}
    for fam in families:
        for nm, (side, G) in region_sets(fam).items():
            k = f"{fam or 'default'}|{nm}"; D[k + "|units"] = np.concatenate([np.asarray(g, np.int64) for g in G]) if G else np.zeros(0, np.int64)
            D[k + "|off"] = np.cumsum([0] + [len(g) for g in G]).astype(np.int64); D[k + "|side"] = np.array(side)
    np.savez_compressed(path, **D); return sorted({k.rsplit("|", 1)[0] for k in D})

def load_sets(path, family):
    Z = np.load(path); out = {}
    for k in Z.files:
        if k.startswith(f"{family or 'default'}|") and k.endswith("|units"):
            b = k[:-6]; u, off = Z[k], Z[b + "|off"]; out[b.split("|", 1)[1]] = (str(Z[b + "|side"]), [u[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)])
    return out

def build_null(atlas_csv, cdir, sets_npz, out_json):
    """The measured null of every region set: each healthy library's per-unit counts against its own cell type's rate built WITHOUT it (the
    Locator's leave-one-out, stage where_null.build), summed per group; z = (O - E)/sqrt(E); phi = var(z) per bin of expected count (EBG), per
    timing family, region set and side. Pure arithmetic on stored counts."""
    import glob, pandas as pd, importlib.util as U
    sp = U.spec_from_file_location("wn", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_where_null.py")); WN = U.module_from_spec(sp); sp.loader.exec_module(WN)
    A = pd.read_csv(atlas_csv); L = []
    for g, c in zip(A.gsm, A.cell):
        f = glob.glob(os.path.join(cdir, f"*{g}_counts.npz"))
        if f: u, C, _ = WN.load(f[0]); L.append((g, c, u, C))
    U_ = np.unique(np.concatenate([x[2] for x in L])); ix = {v: i for i, v in enumerate(U_)}; n = len(U_)
    types = sorted({x[1] for x in L}); ti = {c: i for i, c in enumerate(types)}
    NE = np.zeros((2, len(types), n)); DE = np.zeros((2, len(types), n)); per = []
    for g, c, u, C in L:
        j = np.array([ix[v] for v in u]); t = ti[c]; row = {}
        for side, (e, o) in enumerate((("err", "opp"), ("gerr", "gopp"))):
            s_ = C[e].sum() / max(C[o].sum(), 1); NE[side, t, j] += C[e]; DE[side, t, j] += C[o] * s_; row[side] = (j, C[e], C[o] * s_)
        per.append((g, t, row))
    Z = np.load(sets_npz); fams = sorted({k.split("|")[0] for k in Z.files}); res = dict(kind="measured null of the 'where' region sets (leave-one-out, healthy atlas libraries)", libraries=len(L), bins_edges=EBG.tolist(), sets={})
    for fam in fams:
        S = load_sets(sets_npz, None if fam == "default" else fam)
        for nm, (side, G) in S.items():
            sd = 0 if side == "loss" else 1; gi = [np.array([ix[x] for x in g if x in ix], np.int64) for g in G]
            keepg = np.array([len(q) > 0 for q in gi], bool); gq = [q for q in gi if len(q)]; flat = np.concatenate(gq) if gq else np.zeros(0, np.int64); off = np.cumsum([0] + [len(q) for q in gq])[:-1]
            zs, Es = [], []; S1 = np.zeros(len(gq)); S2 = np.zeros(len(gq)); NN = np.zeros(len(gq))
            for g, t, row in per:
                j, e, os_ = row[sd]; ne = NE[sd, t, j] - e; de = DE[sd, t, j] - os_; ok = de > 0
                Eu = np.zeros(n); Ou = np.zeros(n); Eu[j[ok]] = os_[ok] * (ne[ok] / de[ok]); Ou[j[ok]] = e[ok]
                O = np.add.reduceat(Ou[flat], off) if len(flat) else np.zeros(0); X = np.add.reduceat(Eu[flat], off) if len(flat) else np.zeros(0); m = X > 0
                zz = (O[m] - X[m]) / np.sqrt(X[m]); zs.append(zz); Es.append(X[m]); S1[m] += zz; S2[m] += zz * zz; NN[m] += 1
            z = np.concatenate(zs); E = np.concatenate(Es); b = np.clip(np.digitize(E, EBG) - 1, 0, len(EBG) - 2)
            ph = np.full(len(G), np.nan); v = np.where(NN >= 50, (S2 - S1 * S1 / np.maximum(NN, 1)) / np.maximum(NN, 1), np.nan); ph[np.nonzero(keepg)[0]] = np.where(np.isfinite(v), np.maximum(1.0, v), np.nan)
            res["sets"][f"{fam}|{nm}"] = dict(bins=[dict(lo=float(EBG[k]), hi=float(EBG[k + 1]), n=int((b == k).sum()), phi=float(np.var(z[b == k])) if (b == k).sum() > 50 else None) for k in range(len(EBG) - 1)],
                                              group_phi=[None if not np.isfinite(x) else round(float(x), 4) for x in ph])   # edit 297: each group's own healthy spread (at least 50 libraries; floored at counting noise)
    res = compact_null(res); json.dump(res, open(out_json, "w"), separators=(",", ":")); return len(L), len(res["sets"])

def compact_null(res):
    """Edit 297: the shipped form. Each group's own spread (rounded to 0.01) for the sets of domains and runs; single islands (median expected below 1)
    keep the spread by bin, every bin measured from 100,000s of healthy islands; sets that are the same groups in every family stored once (default)."""
    out = {k: v for k, v in res.items() if k != "sets"}; out["sets"] = {}
    for k, v in res["sets"].items():
        fam, nm = k.split("|")
        if fam != "default" and not nm.startswith("copy_timing"): continue
        out["sets"][k] = dict(bins=v["bins"]) if nm == "islands_territory" else dict(bins=v["bins"], group_phi=[None if x is None else round(x, 2) for x in v["group_phi"]])
    out["note"] = ("edit 297: each group's own healthy spread (group_phi: variance of its leave-one-out healthy z, floored at 1) for the region sets of domains and runs; "
                   "single islands keep the spread by bin of expected count; clock sites, islands and the meter runs are the same groups in every family, stored once under default")
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "sets": print("region sets:", save_sets(sys.argv[2]))
    elif sys.argv[1] == "null": print("null:", build_null(*sys.argv[2:6]))
