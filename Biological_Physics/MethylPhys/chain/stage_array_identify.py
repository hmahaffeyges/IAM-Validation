"""stage_array_identify.py: identification in Planck's order on arrays (450K, EPIC v1, EPIC v2), with the evidence families (2026-12-14).

Arrays carry one level per probe and no molecules, so the sequence keeps what an array can support:
  stage 1  masks: probes on chrX, chrY or unplaced leave the call (site_chromosomes, from the atlas's probe-to-CpG key)
  stage 2  the calibration line is NOT applied: the array transfer curve is not solved, so arrays stay on IAM-Atlas v2.1 (measured on purified
           cells); the record says so
  stage 3  noise: each probe weighted by the reference's spread and the laboratory term (no reads, so no read halves)
  stage 5  the call (stage_seq_atlas.deconvolve_called) on IAM-Atlas v2.1 with the unknown-cell column, the called-cell refit, the confirmation
           by each cell's own stacked contrast, the bounded posterior, lineages, the second method, reliability by injection, the confidence map,
           and the two marker halves (probes numbered by their CpG through the atlas's key)
  stage 6  witnesses: the marker halves and the birthmark stack on the probes that carry a cell's stable identifiers (family 2); the Information
           Sphere's with-and-without angle on the probes outside the call's markers (family 3). No molecule witnesses exist on arrays.
An array's probe value is taken as an effective ARRAY_NEFF calls (a counting SD of 0.05 at a level of one half) where a count is needed."""
import os, numpy as np, pandas as pd

ARRAY_NEFF = 100.0   # effective calls per probe where a witness needs a count (SD 0.05 at 0.5)
MASKED_CHROMS = ("chrX", "chrY", "unplaced")


def _key():
    import stage_metaa_atlas as SA
    K = pd.read_parquet(os.path.join(SA.ATLAS, "sites_sequencing_key.parquet"), columns=["probe", "loyfer_cpg_index"])
    return K.dropna().drop_duplicates("probe").set_index("probe")["loyfer_cpg_index"].astype("int64")


def unknown_levels(R, M):
    """The unknown cell's levels at the markers on the array atlas: the majority state of the atlas's cells at each marker (the median level of the
    cells on the majority side), as the sequencing unknown column takes the law's majority state."""
    mu = R["mu"].reindex(M).to_numpy(float); held = np.nanmean(mu > 0.5, 1) > 0.5
    med_h = np.nanmedian(np.where(mu > 0.5, mu, np.nan), 1); med_b = np.nanmedian(np.where(mu <= 0.5, mu, np.nan), 1)
    return pd.Series(np.where(held, med_h, med_b), index=M)


def identify(beta, R, M, boot=200, seed=2026):
    """Stages 1, 3, 5 and the marker halves on an array sample. Returns the deconvolve_called record with the array's masks and notes."""
    import stage_seq_atlas as SQ, stage_array_law as AW
    b = pd.Series(beta, dtype="float64"); b.index = b.index.astype(str)
    ch = AW.site_chromosomes(M); keep = [m for m, c in zip(M, ch) if c not in MASKED_CHROMS]
    try: K = _key(); num = {m: (int(K[m]) if m in K.index else None) for m in keep}
    except Exception: num = {m: None for m in keep}
    U = unknown_levels(R, keep)
    line = dict(status="NOT_APPLIED", reason="fewer than 50 fixed probes of either kind on this array")
    try:   # stage 2 before the call (2026-12-14), as on sequencing: the array's level scale read on its own fixed probes, the probes every atlas
        # cell holds (all >= 0.85) or keeps unmethylated (all <= 0.10); their levels are not a cell's, so a platform offset or gain there is
        # the instrument's. The call reads a + g x beta. Without it, a platform offset is absorbed by cells whose levels sit mid-range.
        import stage_metaa_atlas as SA
        bb = b.dropna(); MU = pd.concat([SA._col("mu", c).reindex(bb.index).rename(c) for c in R["cells"]], axis=1)
        ok = MU.notna().all(1); bb, MU = bb[ok], MU[ok]
        if len(bb) > 200:
            a_, g_, nlo, nhi = own_probe_line(bb.to_numpy(), MU.mean(1).to_numpy(), MU.to_numpy())
            if nlo >= 50 and nhi >= 50:
                b = (a_ + g_ * b).clip(0.0, 1.0)
                line = dict(status="OK", applied=True, a=round(float(a_), 6), g=round(float(g_), 6), probes_unmethylated=nlo, probes_held=nhi,
                            what="beta_called = a + g x beta, so the fixed probes read the atlas's levels: every atlas cell holds the first set and keeps the second unmethylated")
            else: line = dict(status="NOT_APPLIED", probes_unmethylated=nlo, probes_held=nhi, reason="fewer than 50 fixed probes of either kind")
    except Exception as _e: line = dict(status="ERROR", reason=f"{type(_e).__name__}: {_e}"[:200])
    d = SQ.deconvolve_called(b, R, keep, counts=None, boot=boot, seed=seed, lab_sd=float(R.get("lab_sd") or 0.02), ucol=U, site_num=num)
    d["array"] = dict(masks=dict(set_aside_markers=len(M) - len(keep), chromosomes=list(MASKED_CHROMS)), markers_used=len(keep),
                      calibration_line=line,
                      noise="each probe weighted by the reference's spread and the laboratory term (no reads on an array)",
                      marker_halves="probes numbered by their CpG through atlas/v2.1/sites_sequencing_key.parquet")
    d["marker_ids"] = keep
    return d


def array_stack(beta, shares, r=None):
    """The birthmark stack on an array (family 2): each cell's stable identifiers (atlas v3 tier0 identifiers_stable) at the probes that carry
    them, each probe an effective ARRAY_NEFF calls, read through stage_atlas_layers.identifier_stack in the sample's shares."""
    import stage_atlas_layers as AL, stage_iamcell_atlas as V3
    r = V3.root(r)
    if not r: return dict(status="NOT_AVAILABLE", reason="atlas v3 not mounted (IAMCELL_ATLAS)")
    K = _key(); b = pd.Series(beta, dtype="float64").dropna(); hit = K.reindex(b.index).dropna().astype("int64")
    n = int(max(hit.max(), 1)) + 2; meth = np.zeros(n, np.float32); calls = np.zeros(n, np.float32)
    calls[hit.to_numpy()] = ARRAY_NEFF; meth[hit.to_numpy()] = (b.reindex(hit.index).to_numpy() * ARRAY_NEFF).astype(np.float32)
    z = np.zeros(n, np.float32); Cc = dict(meth_a=meth, calls_a=calls, meth_b=z, calls_b=z)
    rec = AL.identifier_stack(Cc, r, cells=list(shares), shares=shares)
    if isinstance(rec, dict): rec.update(route="array: identifiers at the probes that carry them", probes_keyed=int(len(hit)), effective_calls_per_probe=ARRAY_NEFF)
    return rec


def array_sphere(beta, shares, exclude=None, blocks=40):
    """The Information Sphere's with-and-without test on an array (family 3): every probe outside the call's markers with a level and every
    cell's atlas level, the angle to the share-weighted expected level in chi-square form (each probe ARRAY_NEFF effective calls), each cell
    removed and the others renormalized, the error from a jackknife over genome blocks in the atlas's genome order."""
    import stage_metaa_atlas as SA, stage_array_law as AW, stage_id_families as F
    b = pd.Series(beta, dtype="float64").dropna(); b.index = b.index.astype(str)
    if exclude is not None: b = b.drop([x for x in exclude if x in b.index])
    cells = [c for c in shares if shares[c] > 0]
    MU = pd.concat([SA._col("mu", c).reindex(b.index).rename(c) for c in cells], axis=1)
    ok = MU.notna().all(1) & b.notna(); b, MU = b[ok], MU[ok]
    if len(b) < 10 * blocks: return dict(status="NOT_ASSESSABLE", reason=f"{len(b)} probes outside the call's markers")
    rank = AW.sky_rank(list(b.index))[0]; o = np.argsort(np.where(rank >= 0, rank, len(rank) + np.arange(len(rank))), kind="stable")
    bb = b.to_numpy()[o]; E = MU.to_numpy(float)[o]; n = np.full(len(bb), ARRAY_NEFF)
    C = dict(meth_a=bb * n, calls_a=n, meth_b=np.zeros(len(bb)), calls_b=np.zeros(len(bb)))
    X = dict(status="OK", e_cell=E, e_cells=cells, e_weights=[float(shares[c]) for c in cells])
    rec = F.sphere_witness(C, X, blocks=blocks, min_calls=1)
    if isinstance(rec, dict): rec.update(route="array: probes outside the call's markers, the atlas's levels (IAM-Atlas v2.1)", effective_calls_per_probe=ARRAY_NEFF)
    return rec


NEEDED_LOW, NEEDED_HIGH, NEEDED_MIN_PROBES = 0.2, 0.7, 20


def own_probe_line(b, E, mu_all):
    """The array's level scale read on its own fixed probes (2026-12-14): probes every atlas cell holds (all >= 0.85) and probes every atlas cell keeps
    unmethylated (all <= 0.10); the straight line that puts the array's medians there on the expected levels' medians. Returns (a, g, n_low, n_high)
    with calibrated = a + g * level; (0, 1, ...) when either set has fewer than 50 probes."""
    hi = (mu_all >= 0.85).all(1); lo = (mu_all <= 0.10).all(1)
    if hi.sum() < 50 or lo.sum() < 50: return 0.0, 1.0, int(lo.sum()), int(hi.sum())
    yl, yh = float(np.median(b[lo])), float(np.median(b[hi])); el, eh = float(np.median(E[lo])), float(np.median(E[hi]))
    g = (eh - el) / (yh - yl) if yh > yl else 1.0
    return el - g * yl, g, int(lo.sum()), int(hi.sum())


NEEDED_CONTRAST = 0.3   # least difference between a cell's atlas level and the other called cells' level at a contrast probe (2026-12-14)

def array_needed(beta, shares, panel, intervals=None, min_probes=NEEDED_MIN_PROBES):
    """The needed-share test on an array (ID-CONFIRM-STRICT, 2026-12-14). For each called cell c, the probes where c is unmethylated (atlas level
    <= 0.2) and every other atlas cell holds (>= 0.7): only c, or a tissue the atlas does not hold, lowers the level there. Where fewer than
    min_probes such probes exist (close relatives in the atlas), the probes where c's atlas level differs from the other called cells'
    share-weighted level by at least NEEDED_CONTRAST (0.3), either way: there the level moves with c's share alone among the called cells,
    so a cell standing in for a relative or for the platform's offset reads near 0. With the other called
    cells' share-weighted level h_p, each probe gives c's share s_p = (h_p - y_p) / (h_p - mu_cp), y_p on the array's own fixed-probe line
    (own_probe_line, so the platform's offset is not read as a cell). The cell is needed when the mean share is not more than 2 combined SE below
    its called share (the probe mean's SE from a jackknife over 20 blocks of probes; the share's from its 95 % interval)."""
    import stage_metaa_atlas as SA
    b = pd.Series(beta, dtype="float64").dropna(); b.index = b.index.astype(str)
    MU = pd.concat([SA._col("mu", c).reindex(b.index).rename(c) for c in panel], axis=1)
    ok = MU.notna().all(1); b, MU = b[ok], MU[ok]
    called = {c: float(s) for c, s in shares.items() if s and c in MU.columns}
    tot = sum(called.values()) or 1.0
    E = sum(MU[c] * (s / tot) for c, s in called.items())
    a_, g_, nlo, nhi = own_probe_line(b.to_numpy(), E.to_numpy(), MU.to_numpy())
    y = a_ + g_ * b
    out = {}
    for c, s in called.items():
        others = [k for k in MU.columns if k != c]
        U = (MU[c] <= NEEDED_LOW) & (MU[others] >= NEEDED_HIGH).all(1); basis = "every other atlas cell holds"
        if int(U.sum()) < min_probes:   # 2026-12-14: with close relatives in the atlas few probes are this cell's alone; the question is whether
            oc_ = [k for k in called if k != c]   # it is needed beyond the OTHER CELLS CALLED in this sample, so contrast with them
            if oc_:   # probes where c differs from the other called cells' share-weighted level by at least NEEDED_HIGH - NEEDED_LOW, either way
                _w = {k: called[k] for k in oc_}; _t = sum(_w.values()) or 1.0; _h = sum(MU[k] * (v / _t) for k, v in _w.items())
                U = (MU[c] - _h).abs() >= NEEDED_CONTRAST; basis = "this cell differs from the other called cells (either way)"
        n = int(U.sum())
        if n < min_probes: out[c] = dict(status="NOT_ASSESSABLE", probes=n, basis=basis, reason=f"fewer than {min_probes} probes where this cell is unmethylated and {basis}"); continue
        oc = {k: v for k, v in called.items() if k != c}; to = sum(oc.values())
        h = (sum(MU.loc[U, k] * (v / to) for k, v in oc.items()) if to > 0 else MU.loc[U, others].median(1))
        sp = ((h - y[U]) / (h - MU.loc[U, c])).clip(-1, 2).to_numpy()   # the share of c at each probe (either sign of the contrast)
        m = float(np.mean(sp)); B = 20 if n >= 40 else max(2, n // 2)
        blk = np.array_split(np.arange(n), B); jk = np.array([np.mean(np.delete(sp, ix)) for ix in blk])
        se = float(np.sqrt((B - 1) / B * np.sum((jk - jk.mean()) ** 2)))
        iv = (intervals or {}).get(c) or [s, s]; ses = (float(iv[1]) - float(iv[0])) / 3.92
        z = (m - s) / max((se ** 2 + ses ** 2) ** 0.5, 1e-9)   # arrays keep the share test: the probe estimate is linear (a present cell reads its full share) and a stand-in leaves a residue, not zero
        out[c] = dict(status="OK", probes=n, basis=basis, share=round(s, 5), share_se=round(ses, 5), share_at_own_probes=round(m, 5), se=round(se, 5), z=round(z, 3),
                      readability=round(m / s, 4) if s else None, needed=bool(z >= -2.0))
    return dict(status="OK", line=dict(a=round(a_, 5), g=round(g_, 5), probes_all_unmethylated=nlo, probes_all_held=nhi,
                                       what="the array's level scale on its own fixed probes, so the platform's offset is not read as a cell"),
                cells=out, refit_without=sorted(c for c, r in out.items() if r.get("status") == "OK" and not r["needed"]),
                rule="needed when the share read at the probes where this cell is unmethylated and every other atlas cell holds (or, where those are too few, every other called cell holds) is not more than 2 combined SE below its called share")
