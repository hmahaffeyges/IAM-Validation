"""stage_id_families.py: agreement counted across independent families of evidence (2026-12-14).

Planck used two kinds of agreement: different methods on the same maps (Commander, NILC, SEVEM, SMICA) and different data (half-missions,
detector sets, frequencies). A cell's presence is judged the same way, in three families:
  family 1  the same markers, different assumptions: the Deconvolver's call, the second method (inverse-variance), the matched filter (ILC),
            the tools' stack. Agreement here shows the answer does not hinge on one method; it is not new evidence.
  family 2  different CpGs: the call on two disjoint halves of the markers, the birthmarks stacked genome-wide, the cell's own unique runs
            (held and unmethylated), its own valleys, sibling markers.
  family 3  different physics: the law fingerprint (the cell's rates on IAM's Law name its type), the restore balance on the cell's own
            molecules, the Information Sphere's angle with and without the cell, molecules read by origin, fragments assigned, the nucleosome footprint at the cell's own unmethylated runs.
A cell is CONFIRMED when family 1 holds (called, and the bounded posterior detects it) and family 2 or family 3 backs it, with no more
independent witnesses (families 2 and 3) against it than for it. Otherwise its scores are withheld, with the reason."""
import numpy as np

FAMILY = {"second_method_gls": 1, "ilc_matched_filter": 1, "tools_stack": 1,
          "marker_halves": 2, "birthmarks_stacked": 2, "own_unique_runs_held": 2, "own_unique_runs_bare": 2, "own_valleys": 2, "sibling_markers": 2,
          "lawprint_names_the_type": 3, "restore_balance": 3, "nucleosome_footprint": 3, "sphere_with_without": 3, "molecules_read_by_origin": 3, "molecules_assigned": 3}
FAMILY_NAME = {1: "same markers, different method", 2: "different CpGs", 3: "different physics"}
SPHERE_BLOCKS = 40      # genome blocks for the Sphere witness's jackknife
SPHERE_MIN_CALLS = 10   # calls a pixel needs to enter the Sphere witness


def _theta(b, e):
    return np.arccos(np.clip(np.sqrt(np.clip(b, 0, 1) * np.clip(e, 0, 1)) + np.sqrt(np.clip(1 - b, 0, 1) * np.clip(1 - e, 0, 1)), -1, 1))


def sphere_witness(C, X, exclude_units=None, blocks=SPHERE_BLOCKS, min_calls=SPHERE_MIN_CALLS):
    """The Information Sphere's with-and-without test for each cell of the law's expected point (family 3).
    On every pixel with at least min_calls calls that holds none of the call's markers, the sample's Fisher-Rao (Bhattacharyya) angle theta to
    the law's expected point, in chi-square form 4 n theta^2. For each cell k: remove it, renormalize the others' shares, and read the rise
    delta_k = sum 4 n [theta^2(without k) - theta^2(with all)]. The genome is cut into `blocks` contiguous blocks of pixels; z = mean / SE over
    blocks (a delete-one jackknife), so the person's own departures and the overdispersion enter the error. A cell the sample really carries
    raises the angle everywhere when removed: supports when z >= 2."""
    if X is None or X.get("status") != "OK" or "e_cell" not in X: return dict(status="NOT_AVAILABLE", reason="the law's expected point carries no per-cell columns (more than ECELL_MAX cells, or no atlas)")
    E = np.asarray(X["e_cell"], float); cells = list(X["e_cells"]); w = np.asarray(X["e_weights"], float); w = w / w.sum(); nU = E.shape[0]
    calls = (np.asarray(C["calls_a"], float) + np.asarray(C["calls_b"], float))[:nU]; meth = (np.asarray(C["meth_a"], float) + np.asarray(C["meth_b"], float))[:nU]
    ok = (calls >= min_calls) & np.isfinite(E).all(1)
    if exclude_units is not None and len(exclude_units): ok[np.asarray([u for u in exclude_units if 0 <= u < nU], np.int64)] = False
    ix = np.flatnonzero(ok)
    if len(ix) < 10 * blocks: return dict(status="NOT_ASSESSABLE", reason=f"{len(ix)} pixels read outside the call's markers")
    b = meth[ix] / calls[ix]; n = calls[ix]; Ei = E[ix]; full = 4 * n * _theta(b, Ei @ w) ** 2
    blk = np.minimum((np.arange(len(ix)) * blocks) // len(ix), blocks - 1); out = {}
    for k, c in enumerate(cells):
        if w[k] <= 0: continue
        w2 = w.copy(); w2[k] = 0.0
        if w2.sum() <= 0: continue
        d = 4 * n * _theta(b, Ei @ (w2 / w2.sum())) ** 2 - full
        S = np.bincount(blk, d, blocks); tot = S.sum(); jk = (tot - S) * blocks / (blocks - 1)   # each block left out, scaled to the whole
        se = float(np.sqrt((blocks - 1) / blocks * ((jk - jk.mean()) ** 2).sum()))
        z = float(tot / se) if se > 0 else 0.0
        out[c] = dict(share=round(float(w[k]), 5), angle_rise_chi2=round(float(tot), 2), se=round(se, 2), z=round(z, 2), supports=bool(z >= 2))
    return dict(status="OK", pixels=int(len(ix)), blocks=blocks, cells=out,
                rule="remove the cell, renormalize the others, read the rise of 4 n theta^2 to the law's expected point outside the call's markers; z over genome blocks (jackknife); supports when z >= 2")


def balance_witness(held):
    """The restore balance on the cell's own molecules (family 3): at the cell's unique held runs, the molecules read as the cell's own keep a
    held-versus-lost balance BALANCE_OF_EPS(loss); a present cell runs at the law's balance for its looseness (its loss within the operating
    range of the law's), and its molecules are there (share at least 2 SE above 0). The balance is a one-to-one function of the loss rate, so
    this reads the same molecules as the cell's held score; it is a witness of presence because an absent cell's runs carry no maintained
    record at all. Single-strand bisulfite reads give no dyads directly; dyads (both strands of one CpG) need hairpin or duplex data."""
    import stage_law_constants as LC
    if not isinstance(held, dict) or held.get("status") != "OK": return None
    try:
        lc, ll, se, pi, pse = float(held["loss_cell"]), float(held["loss_law"]), float(held["se"]), float(held["pi"]), held.get("pi_se")
        mol = float(held.get("molecules") or 0)
    except Exception: return None
    if pse is None: pse = (max(pi * (1 - pi), 1e-12) / max(mol, 1.0)) ** 0.5
    qr, ql = float(LC.BALANCE_OF_EPS(lc)), float(LC.BALANCE_OF_EPS(ll))
    if lc <= 0 or ll <= 0: return None
    on_law = abs(np.log(lc / ll)) <= float(LC.OPERATING_HALFWIDTH(se / lc, LC.SD_PERSON_LN_HELD))   # on the law's log scale, with the person-to-person width
    present = pi >= 2 * pse
    return dict(balance_read=round(qr, 5), balance_law=round(ql, 5), on_law=bool(on_law), molecules_share=round(pi, 5), molecules_share_se=round(float(pse), 5), supports=bool(on_law and present))


def verdict(w, family1_holds):
    """The confirmation rule across families: w = {witness: True/False}."""
    by = {f: dict(for_=[k for k, v in w.items() if FAMILY.get(k) == f and v is True], against=[k for k, v in w.items() if FAMILY.get(k) == f and v is False]) for f in (1, 2, 3)}
    ind_for = len(by[2]["for_"]) + len(by[3]["for_"]); ind_against = len(by[2]["against"]) + len(by[3]["against"])
    ok = bool(family1_holds and ind_for >= 1 and ind_against <= ind_for)
    why = ("" if ok else ("family 1 does not hold (not called, or the bounded posterior does not detect it)" if not family1_holds else
           ("no independent witness (family 2 or 3) backs it" if ind_for == 0 else f"{ind_against} independent witnesses against, {ind_for} for")))
    return dict(confirmed=ok, families={FAMILY_NAME[f]: dict(for_=by[f]["for_"], against=by[f]["against"]) for f in (1, 2, 3)},
                independent_for=ind_for, independent_against=ind_against, reason=why)
