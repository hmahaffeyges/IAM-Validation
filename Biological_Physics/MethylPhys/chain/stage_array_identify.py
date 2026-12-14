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
    d = SQ.deconvolve_called(b, R, keep, counts=None, boot=boot, seed=seed, lab_sd=float(R.get("lab_sd") or 0.02), ucol=U, site_num=num)
    d["array"] = dict(masks=dict(set_aside_markers=len(M) - len(keep), chromosomes=list(MASKED_CHROMS)), markers_used=len(keep),
                      calibration_line=dict(status="NOT_APPLIED", reason="the array transfer curve is not solved; arrays stay on IAM-Atlas v2.1 (measured on purified cells)"),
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
