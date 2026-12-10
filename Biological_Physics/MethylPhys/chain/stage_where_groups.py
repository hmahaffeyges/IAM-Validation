"""'Where it changed' for instruments that read regions, not single places: the Locator's reading (stage_where) on GROUPS of Law Sphere pixels,
one region set per instrument, each read on the instrument's own side against IAM's Law (wiring edit 2026-12-10, the Locator on Atlas_IAMCell_v3;
replaces the leave-one-out null of the atlas libraries and the 57-type relative rates).

Region sets (Runtime Matrices/Where/where_sets_v3.npz, built by build_where_groups.py from frozen files; layout only, nothing fitted; the unit ids
are the Law Sphere's pixel ids):
  copy_timing_late / copy_timing_early  loss side: one group per replication-timing domain (a run of consecutive pixels of one timing third on one
                                        chromosome), for the default thirds and each family's own (blood, endothelial, epithelial)
  clock_sites                           gain side: one group per epiTOC2 clock CpG (Teschendorff 2020), the pixels holding it and 25 CpGs either side
  islands_territory                     gain side: one group per CpG island pixel
  islands_meter_runs                    gain side: the islands meter's own islands in runs of 100 consecutive islands along one chromosome
For a group: observed = the departing calls summed over its pixels tested on the set's side (stage_where.pixel_sides: unmethylated calls at held
pixels for the loss side, methylated calls at unmethylated pixels for the gain side); expected = the sum of calls x the law's expected share. The
null: counting at the group's summed calls with the sample's own overdispersion (beta-binomial), mixed over the law module's person-to-person width
as ONE shift for the whole group (a person's shift moves every pixel of the group together). Benjamini-Hochberg 5 % per sample, region set and
side. Each set prints its detection limit at the median group.
"""
import os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); WDIR = os.path.join(HERE, "Runtime Matrices", "Where")
SETS_FILE = os.path.join(WDIR, "where_sets_v3.npz")
FAMILIES = ("default", "blood", "endothelial", "epithelial")   # the copy-timing families; clock sites and islands are the same in every family
TOP_GROUPS = 200   # places per region set kept in the bundle


def load_sets(family, path=None):
    """{set name: (side, [groups of pixel ids])} for one family, from the shipped region-set file."""
    Z = np.load(path or SETS_FILE); out = {}
    for k in Z.files:
        if k.startswith(f"{family}|") and k.endswith("|units"):
            b = k[:-6]; u, off = Z[k], Z[b + "|off"]; out[b.split("|", 1)[1]] = (str(Z[b + "|side"]), [u[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)])
    return out


def group_counts(P, side, groups):
    """Per group: departing calls, calls, expected departing calls (calls x the law's share), summed over its pixels tested on the side, and how many."""
    S = P[side]; nU = len(P["e"]); O = np.zeros(len(groups)); N = np.zeros(len(groups)); X = np.zeros(len(groups)); nu = np.zeros(len(groups), int)
    for g, G in enumerate(groups):
        ks = np.asarray([x for x in G if 0 <= x < nU], dtype=np.int64); ks = ks[S["mask"][ks]] if len(ks) else ks
        if len(ks): O[g] = S["x"][ks].sum(); N[g] = P["n"][ks].sum(); X[g] = (P["n"][ks] * S["s"][ks]).sum(); nu[g] = len(ks)
    return O, N, X, nu


def read(C, X3, sets, phi=None, P=None):
    """Grouped places for every region set given, on the law's expected point X3 (stage_law_sphere.expect_v3)."""
    import stage_where as SW
    ph, _ = SW._phi_of(phi); P = P or SW.pixel_sides(C, X3); out = {}
    for name, (side, groups) in sets.items():
        if side not in ("loss", "gain"): out[name] = dict(status="NOT_RUN", reason=f"unknown side {side}"); continue
        O, N, X, nu = group_counts(P, side, groups); m = (N > 0) & (X > 0); idx = np.where(m)[0]; w = P[side]["width"]
        s = X[idx] / N[idx]; p = SW.null_p(O[idx], N[idx], s, ph, w, side)
        keep, qv, cut = SW.bh(p) if len(p) else (np.zeros(0, bool), np.zeros(0), 0.0)
        rd, se = SW.reading_ln(O[idx], N[idx], s, ph, side); hw = SW.LC.OPERATING_HALFWIDTH(se, w); z = SW.K_COVER * rd / hw
        sel = np.where(keep)[0]; sel = sel[np.argsort(-z[sel])]
        pl = [dict(group=int(idx[j]), units=[int(x) for x in groups[idx[j]]][:60], pixels_tested=int(nu[idx[j]]), calls=int(N[idx[j]]), observed=int(O[idx[j]]),
                   expected=round(float(X[idx[j]]), 3), times_expected=round(float(O[idx[j]] / X[idx[j]]), 2), reading_ln=round(float(rd[j]), 4),
                   operating_halfwidth_ln=round(float(hw[j]), 4), exceedance=bool(rd[j] > hw[j]), z=round(float(z[j]), 2), q=float(qv[j]), p=float(p[j])) for j in sel]
        out[name] = dict(status="OK", side=side, groups=len(groups), tested=int(len(idx)), called=int(len(sel)), called_beyond_operating_limit=int((rd[sel] > hw[sel]).sum()),
                         p_cut=float(cut), detection_limit=SW.detection_limit(N[idx], s, ph, w, side, cut), places=pl[:TOP_GROUPS], places_in_bundle=min(len(pl), TOP_GROUPS))
    return out


def read_all(C, X3, phi=None, sets_path=None):
    """Every region set of every family on one sample: copy timing for each family's timing lines; clock sites and islands once."""
    import stage_where as SW
    if X3 is None: return dict(status="NOT_AVAILABLE", reason="atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)")
    if X3.get("status") != "OK": return dict(status="NOT_RUN", reason=X3.get("reason") or "the law's expected point was not built")
    _, phrec = SW._phi_of(phi); P = SW.pixel_sides(C, X3)
    out = dict(status="OK", fdr=SW.FDR, overdispersion=phrec,
               null="the law's expected point on Atlas_IAMCell v3 in the sample's own shares; counting at each group's calls with the sample's own overdispersion, mixed over the law module's person-to-person width (one shift per group)",
               families={})
    for fam in FAMILIES:
        S = load_sets(fam, sets_path)
        if fam != "default": S = {k: v for k, v in S.items() if k.startswith("copy_timing")}   # clock sites, islands and the meter runs are the same in every family
        out["families"][fam] = read(C, X3, S, phi, P)
    return out
