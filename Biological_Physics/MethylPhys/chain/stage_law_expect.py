"""Maintenance error rate on IAM's Law (control-free): a sample's firm sites' held error against IAM's Law, derived from M, at the sample's own map of loosely held territory.
Nothing fitted to biology. Each firm unit's expected held error is eps_law(x) = 1 / (1 + exp(E_law - Q_cell (1 - L) ln(x / l*))): E_law (the healthy
hold, the slow-write rule at x = 2M), Q_cell (the cell's restore balance) and l* = 1/e from M (law module); x the unit's counted domain looseness
(Law Sphere units within 60 on either side, the unit left out), L the sample's loose share from IAM-A's count. A_control_free = measured / expected,
read against its laboratory's term (the atlas laboratory's on this reading: ATLAS_TERM_LAW, measured by role, F653). Edit 370 (2026-12-08).
F702 (2026-12-10): 'measured' and 'expected' are the held-error counter's isolated losses on the sample's qualifying molecules that lie wholly in
the firm units read, and the counter's EXACT expectation on those same molecules (stage_law_sphere.expect_molecules: each call at the law's
per-call loss q, q = eps_law(x, L) of its unit, NO laboratory term; conditioned on the molecule qualifying). The reading divides by
the laboratory's term through A_CONTROL_FREE(observed rate, exact expected rate).
Input: the Law Sphere's per-unit counts, its reference units, the sample's loose share, its qualifying molecules (held_molecules) and the pixel map. Firm units: reference units with level >= 0.85 at
>= MIN_CALLS calls, pile-ups out.
"""
import numpy as np
import stage_law_sphere as LS

REACH = 60                                                  # Law Sphere units on either side
BINS = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001)
FIRM_LEVEL = 0.85
LABEL = "Maintenance error rate at methylated CpGs on IAM's Law, derived from M (control-free)"


def read(C, ref, loose_share, mols=None, umap=None, held_mol=None):
    """A_control_free = the firm units' isolated losses on qualifying molecules over the counter's exact expectation under the law at the sample's
    own loose territory (F702), divided by the laboratory's term. mols: stage_law_sphere.held_molecules of the sample; umap: CpG index -> unit."""
    if loose_share is None or not (0 < float(loose_share) < 1):
        return dict(status="NOT_RUN", label=LABEL, reason="needs the sample's PMD fraction from the molecule count")
    L = float(loose_share)
    held, unm, loose = (np.asarray(C[k], float) for k in ("held", "unm", "loose"))
    err, opp = np.asarray(C["err"], float), np.asarray(C["opp"], float)
    calls = np.asarray(C["calls_a"], float) + np.asarray(C["calls_b"], float); meth = np.asarray(C["meth_a"], float) + np.asarray(C["meth_b"], float)
    n = len(err); nm = held + unm + loose
    cl = np.concatenate([[0], np.cumsum(loose)]); cn = np.concatenate([[0], np.cumsum(nm)])
    lev = np.where(calls > 0, meth / np.maximum(calls, 1), np.nan); pile = LS.pileup_mask(calls)
    uT = ref["table"]["unit"].to_numpy(); u = uT[uT < n]
    fm = (calls[u] >= LS.MIN_CALLS) & (lev[u] >= FIRM_LEVEL) & ~pile[u] & (opp[u] > 0); u = u[fm]
    lo = np.maximum(u - REACH, 0); hi = np.minimum(u + REACH + 1, n)
    Ls = cl[hi] - cl[lo] - loose[u]; Ns = cn[hi] - cn[lo] - nm[u]; ok = Ns > 0
    u, x = u[ok], Ls[ok] / Ns[ok]; o, e = opp[u], err[u]
    x_counted = x; x, lam = LS.dilution_calibrate(x, Ns[ok])   # K14 (edit 379): depth dilution removed from the counted looseness
    if o.sum() <= 0: return dict(status="NOT_RUN", label=LABEL, reason="no firm units with held-error chances")
    bins, w_, pred_ = [], 0.0, 0.0
    for b0, b1 in zip(BINS[:-1], BINS[1:]):
        m = (x >= b0) & (x < b1); ob = float(o[m].sum())
        if ob <= 0: continue
        xm = float((o[m] * x[m]).sum() / ob); pb = float(eps_law(xm, L))
        bins.append(dict(bin=f"{b0}-{min(b1, 1)}", units=int(m.sum()), x_mean=round(xm, 6), held_err=float(e[m].sum() / ob), expected=round(float(pb), 6), opp=ob))
        w_ += ob; pred_ += ob * pb
    der = derived_level(bins, L)
    # MAINT-HELD-ONLY (F748): the law's held error describes CpGs the cell holds. A firm unit also contains CpGs the cell does not hold, whose
    # losses are not the held error (A ~ 1 + f (r/eps - 1)); read as built, a law copy (tools/plant_law_copy.py) read 1.40 and 1.34. The reading
    # counts only held-only molecules (every call at a CpG each called cell holds, the Law Sphere's own selection): 1.03 and 0.99 on the law copies.
    hinfo = None
    if held_mol is not None and mols is not None:   # held_mol, not held: 'held' below is the units' held counts (the first run lost the flags to that name)
        hm = np.asarray(held_mol, float) > 0; w0 = np.asarray(mols["w"], float)
        if len(hm) != len(w0): hinfo = dict(rule="held-only molecules", status="NOT_APPLIED", reason=f"{len(hm)} flags for {len(w0)} molecules")
        else:
            mols = dict(mols); mols["w"] = np.where(hm, w0, 0.0)
            hinfo = dict(rule="held-only molecules: every call at a CpG each called cell holds (the Law Sphere's selection)", share=round(float((w0 * hm).sum() / max(w0.sum(), 1e-12)), 4))
    law = law_read(u, x, o, e, L, mols=mols, umap=umap)
    if hinfo is not None and law.get("status") == "OK" and (law.get("A_law_errors") or 0) < MIN_HELD_ERRORS:
        return dict(status="NOT_RUN", label=LABEL, held_only=hinfo, reason=f"too few held-only molecules: {law.get('A_law_errors') or 0:.0f} isolated losses counted (at least {MIN_HELD_ERRORS} needed); the sample's molecules mostly touch CpGs its cells do not hold")
    if law.get("status") != "OK" or not law.get("A_law"): return dict(status="NOT_RUN", label=LABEL, reason=law.get("reason") or "no qualifying molecules wholly in firm units of the derivation's looseness range")
    A = LC.A_CONTROL_FREE(law["A_law_errors"] / law["A_law_chances"], law["A_law_expected_count"] / law["A_law_chances"])   # IAM-Web eq:A_CONTROL_FREE: observed rate, exact expected rate (F702)
    return dict(status="OK", label=LABEL, held_only=hinfo, A_control_free=round(A, 4), A_raw=law["A_law"], atlas_term_law=LC.ATLAS_TERM_LAW, law=law, derived_level=der,
                loose_share=L, reach=REACH, firm_units=int(len(u)), bins=bins, dilution=dict(reliability_lambda=round(lam, 4), x_counted_mean=round(float(np.mean(x_counted)), 6), note="K14: counted looseness regression-calibrated for depth (Part M)"),
                note="read against the atlas laboratory's term; a sample from another laboratory carries its own term")


# derived_level: the sample's own intercept read through the derived form E_hold = E_law - Q_cell (1 - L) ln(l_dom / l*), every term from M
# (l* = 1/e DERIVED 2026-12-07, F532, F593); reported with its distance from 1/e. Reach 60 units, x 0.05-0.30 as in the derivation.
import stage_law_constants as LC   # IAM's Law from M (generated from IAM's derivation record; CHAINAUDIT 2026-12-06)
E_LAW = LC.E_HOLD; Q_CELL = LC.Q_CELL   # from the law module (IAM-Web eq:E_HOLD, eq:Q_CELL)
L_STAR = LC.L_STAR   # edit 364: l* = 1/e DERIVED (author 2026-12-07), from the law module (IAM-Web eq:L_STAR)
def derived_level(bins, L):
    """The sample's own intercept on the derived healthy-level law, and its residual from the derived l* = 1/e (each sample's own intercept reported beside it)."""
    n = float(LC.N_HELD(float(L)))   # the law module's function (IAM-Web eq:N_HELD)
    use = [b for b in bins if 0.05 <= b["x_mean"] <= 0.30 and 0 < b["held_err"] < 1]
    if n <= 0.02 or not use: return dict(status="NOT_RUN", reason="too loose a cell (n = Q_cell (1 - L) near 0) or no neighbourhood bins in 0.05-0.30")
    w = np.array([b["opp"] for b in use]); E0s = np.array([LC.E_OF_EPS(b["held_err"]) + n * np.log(b["x_mean"]) for b in use])
    E0 = float((w * E0s).sum() / w.sum()); l_star = float(LC.LSTAR_OF_E0(E0, float(L)))   # IAM-Web eq:LSTAR_OF_E0
    return dict(status="OK", label="each cell type's reference level from IAM's Law (the held energy and the restore balance from M, the fall with the held share); the intercept read from this sample, not imposed",
                E_law=round(E_LAW, 4), Q_cell=round(Q_CELL, 5), n=round(n, 5), E0=round(E0, 4), l_star=round(l_star, 4),
                residual_from_l_star_kT=round(E0 - float(LC.E_DOMAIN(1.0, float(L))), 4), l_star_basis="l* = 1/e, the looseness term's stationary point (derived 2026-12-07)",
                bins_used=len(use), note="on the sample's raw scale; a laboratory's term (its law reading) moves l*: the atlas laboratory reads ~1/4 raw")


# ---- edit 370 (2026-12-08; register ### ALAW plan): the control-free reading on the DERIVED law (the only reading). Each firm unit's expected held error from IAM's Law alone:
#   eps_law(x) = 1 / (1 + exp(E_law - Q_cell (1 - L) ln(x / l*))),
# E_law, Q_cell and l* = 1/e from M (law module), x the unit's counted domain looseness (reach 60), L the sample's loose share. Nothing fitted.
# Primary: firm units with x in the derivation's tested range 0.05-0.30; all firm units reported beside it. Read on the laboratory's raw scale:
# a laboratory's term (its law reading) is reported, not divided out.
X_RANGE = (0.05, 0.30)
def eps_law(x, L):
    """The law's held error at domain looseness x in a cell of loose share L: IAM-Web eq:EPS_DOMAIN through the law module (nothing typed here)."""
    return LC.EPS_DOMAIN(np.clip(np.asarray(x, float), 1e-4, 1.0), float(L))

def law_read(u, x, o, e, L, mols=None, umap=None):
    """A_law = the counter's isolated losses / their EXACT expectation under IAM's Law (F702), on the sample's qualifying molecules that lie
    wholly in the firm units read (each call's unit firm, at the sample's own domain looseness x and loose share L). The law's per-call loss at
    each call is q with q = eps_law(x_unit, L) (stage_law_sphere.loss_of_eps; no laboratory term); the expectation conditions on the
    molecule qualifying (stage_law_sphere.expect_molecules). A_law over the units with x in the derivation's range; A_law_all_units over all
    firm units. Each with its counts (errors, chances, expected count, molecules) and its counting standard error."""
    if len(u) == 0 or o.sum() <= 0: return dict(status="NOT_RUN", reason="no firm units")
    if mols is None or umap is None or not len(mols["length"]):
        return dict(status="NOT_RUN", reason="the counter's exact expectation needs the sample's qualifying molecules (stage_law_sphere.held_molecules) and the pixel map")
    pe = eps_law(x, L); out = dict(status="OK", label="raw laboratory scale", n=round(LC.N_HELD(float(L)), 5), l_star=round(float(L_STAR), 5), x_range=list(X_RANGE),
                                    expectation="exact, on the sample's qualifying molecules wholly in firm units (F702)")
    umap = np.asarray(umap, np.int64); nU = int(umap.max()) + 1; qu = np.full(nU, np.nan); qu[u] = LS.loss_of_eps(pe)   # each firm unit's per-call loss on the law
    inr = np.zeros(nU, bool); inr[u[(x >= X_RANGE[0]) & (x <= X_RANGE[1])]] = True
    pos = np.asarray(mols["pos"], np.int64); okp = (pos >= 1) & (pos < len(umap) - 1); cu = np.where(okp, umap[np.clip(pos, 0, len(umap) - 1)], -1)
    qc = np.where(cu >= 0, qu[np.maximum(cu, 0)], np.nan); Ln = np.asarray(mols["length"], np.int64); mol = np.repeat(np.arange(len(Ln)), Ln)
    whole = np.bincount(mol, ~np.isfinite(qc), len(Ln)) == 0                                   # every call in a firm unit read
    inR = whole & (np.bincount(mol, (cu < 0) | ~inr[np.maximum(cu, 0)], len(Ln)) == 0)         # ... and every unit in the derivation's range
    E = np.full(len(Ln), np.nan); sel = np.nonzero(whole)[0]; xs = LS.exact_step(len(sel))   # every molecule, or every k-th for very deep libraries
    if len(sel):
        st = np.cumsum(Ln) - Ln; ci = np.repeat(st[sel], Ln[sel]) + (np.arange(int(Ln[sel].sum())) - np.repeat(np.cumsum(Ln[sel]) - Ln[sel], Ln[sel]))
        E[sel] = LS.expect_molecules(Ln[sel], qc[ci][:, None], [1.0], step=xs)
    for nm, mm, uu in (("A_law", inR, inr), ("A_law_all_units", whole, None)):
        rx = LS.exact_ratio(LS.exact_sums(mols, E, np.where(mm, 0, -1), 1, step=xs))
        if rx is None: out[nm] = None; continue
        out[nm] = round(rx["raw"], 4); out[nm + "_se"] = round(rx["raw_se"], 4); out[nm + "_measured"] = round(rx["rate_obs"], 6); out[nm + "_expected"] = round(rx["rate_exp"], 6)
        out[nm + "_units"] = int(uu.sum()) if uu is not None else int(len(u))
        out[nm + "_errors"] = rx["obs"]; out[nm + "_chances"] = rx["ch"]; out[nm + "_expected_count"] = rx["exp"]; out[nm + "_molecules"] = rx["molecules"]   # the counts behind the reading and its error
    out["molecules_qualifying"] = float(np.asarray(mols["w"], float).sum()); out["expectation_step"] = xs
    return out


# ---- the maintenance block (wiring 2026-12-09, ### WIRE-MAINT): ONE maintenance reading in the bundle's maintenance block, the control-free
# maintenance error rate read above, with its counting standard error and the operating range; the old fitted line's fields are dropped.
import math as _math
MIN_HELD_ERRORS = 200   # MAINT-HELD-ONLY: fewest isolated losses on held-only molecules for a reading (counting error about 7 %; a counting rule, not physics)
READING = "maintenance error rate"
STATES = ("inside the operating range", "exceedance above", "exceedance below")
KEEP = ("stage", "cell", "chemistry", "input", "count", "count_note", "held_err", "loose_share", "sites", "mixture", "per_cell", "refusal_code",
        "refusal", "intake", "pipeline", "cscore", "law_calibration")
RETIRED_WORDS = (("IAM-A's number", "the maintenance error rate"), ("IAM-A", "the maintenance error rate"))


def _words(s):
    """A text written by an earlier stage, with the retired instrument name replaced by the reading's field name."""
    s = str(s)
    for a, b in RETIRED_WORDS: s = s.replace(a, b)
    return s


def maintenance_block(q, cf, whole=None):
    """The maintenance block rebuilt around ONE reading: the control-free maintenance error rate (A_control_free of read() above: the firm units'
    held error over IAM's Law's held error at the sample's own domain looseness and loose share, on the atlas laboratory's term), with
      - its counting standard error: the law's expectation is fixed, so the reading's relative error is that of the held-error count,
        se(ln rate) = 1 / sqrt(held errors counted in the law's looseness range) (Poisson counting on the sample's own counts);
      - the operating half-width in ln around the reference point 1: the law module's OPERATING_HALFWIDTH(se, SD_PERSON_LN_HELD_ONLY) (k = 2);
      - state: 'inside the operating range', 'exceedance above' (more held errors than the law gives) or 'exceedance below';
      - the gauge's ends on the same scale: the lower fixed point FLOOR and the upper fixed point CEILING_EPS read through A_CONTROL_FREE at
        the law's expected held error.
    Kept: the raw counts and the block's identity (KEEP). Dropped: every other key (the old fitted line's A, band, state, prediction, derived
    line with its band and state, the counting error of the old A, the density-standardized and shape-check readings, commissioning text);
    their names are listed in 'dropped'. A file Stage Q0 stopped (any refusal code but MIXED_SAMPLE or NO_CHAIN_CELL) is not read; the law needs no chain cell. A mixture or a mixed
    specimen is read on the whole sample and marked as a summary line."""
    q = dict(q or {}); cf = cf or {}
    out = dict(stage=q.get("stage"), reading=READING, label=LABEL)
    out.update({k: q[k] for k in KEEP if k in q and k != "stage"})
    for k in ("refusal", "count_note", "per_cell"):
        if out.get(k) is not None: out[k] = _words(out[k])
    out["dropped"] = sorted(k for k in q if k not in KEEP)
    out.update(maintenance_error_rate=None, maintenance_error_rate_se=None, state=None)
    code = q.get("refusal_code")
    if code and code not in ("MIXED_SAMPLE", "NO_CHAIN_CELL"):   # 2026-12-10: the law needs no chain cell; only a file refusal stops the reading
        out["refusal"] = out.get("refusal") or f"maintenance error rate not read: Stage Q0 stopped the file ({code})"
        return out
    law = cf.get("law") or {}
    if cf.get("status") != "OK" or not law.get("A_law_errors") or cf.get("A_control_free") is None:
        why = cf.get("reason") or ("the Law Sphere's control-free reading was not run on this sample" if not cf else
                                   "the control-free record carries no held-error count (written before the count was kept): re-run the Law Sphere" if cf.get("status") == "OK" and "A_law_errors" not in law else
                                   "no held errors counted in the law's looseness range")
        out["refusal"] = out.get("refusal") or f"maintenance error rate not read: {_words(why)}"
        return out
    A = float(cf["A_control_free"]); n_err = float(law["A_law_errors"]); se_ln = 1.0 / _math.sqrt(n_err)
    hw = float(LC.OPERATING_HALFWIDTH(se_ln, LC.SD_PERSON_LN_HELD_ONLY)); lnA = _math.log(A); ep = float(law["A_law_expected"])
    state = STATES[0] if abs(lnA) <= hw else (STATES[1] if lnA > 0 else STATES[2])
    mixed = code == "MIXED_SAMPLE" or str(q.get("cell") or "").startswith(("mixed specimen", "mixture"))
    out.pop("refusal", None)
    w_ = whole or {}
    if mixed and w_.get("hold_vs_law") is not None and w_.get("hold_vs_law_se") is not None:
        # 2026-12-12 (whole-genome synthetic run): in a mixture a CpG firm in one cell is loose in another, so one sample-wide layout misplaces the
        # law's expectation (it read 1.70 at the law). The mixture's reading is the Law Sphere's: each called cell at its own atlas layout, in its share.
        A_m = float(w_["hold_vs_law"])
        if not A_m > 0:   # a mixture whose held calls carry no counted loss (a thin plasma chunk): no reading, stated, never a crash
            out["refusal"] = "maintenance error rate not read: the mixture's held calls carry no counted loss at this depth (the Information Sphere's whole-sample reading is 0)"
            return out
        se_m = float(w_["hold_vs_law_se"]) / max(A_m, 1e-12); hw_m = float(LC.OPERATING_HALFWIDTH(se_m, LC.SD_PERSON_LN_HELD_ONLY))
        st_m = STATES[0] if abs(_math.log(A_m)) <= hw_m else (STATES[1] if A_m > 1 else STATES[2])
        out.update(maintenance_error_rate=round(A_m, 4), maintenance_error_rate_se=round(A_m * se_m, 4), state=st_m, se_ln=round(se_m, 5),
                   person_width_ln=float(LC.SD_PERSON_LN_HELD_ONLY), operating_halfwidth_ln=round(hw_m, 5), operating_range=[round(_math.exp(-hw_m), 4), round(_math.exp(hw_m), 4)],
                   laboratory_term=float(LC.ATLAS_TERM_LAW), floor=float(LC.A_CONTROL_FREE(LC.FLOOR, ep)), ceiling=float(LC.A_CONTROL_FREE(LC.CEILING_EPS, ep)),
                   scope="the whole sample: a summary line (a mixture); each cell's own score on the law is the answer",
                   source="development.law_sphere.whole (each called cell at its own atlas layout, in its Deconvolver share)",
                   single_layout_reading=round(A, 4),
                   what="1 = IAM's Law for this mixture of cells, each at its own layout; right of 1 = more held errors than the law gives; a reading beyond the operating range is an exceedance to monitor and re-check")
        return out
    out.update(maintenance_error_rate=round(A, 4), maintenance_error_rate_se=round(A * se_ln, 4), state=state, se_ln=round(se_ln, 5),
               person_width_ln=float(LC.SD_PERSON_LN_HELD_ONLY), operating_halfwidth_ln=round(hw, 5),
               operating_range=[round(_math.exp(-hw), 4), round(_math.exp(hw), 4)],
               measured_held_error=law.get("A_law_measured"), law_expected_held_error=law.get("A_law_expected"),
               held_errors_counted=int(round(n_err)), held_chances_counted=law.get("A_law_chances"), firm_units=law.get("A_law_units"),
               laboratory_term=float(LC.ATLAS_TERM_LAW), floor=float(LC.A_CONTROL_FREE(LC.FLOOR, ep)), ceiling=float(LC.A_CONTROL_FREE(LC.CEILING_EPS, ep)),
               scope=("the whole sample: a summary line (a mixture); each cell's own score on the law is the answer" if mixed else "the named cell"),
               source="development.law_sphere.control_free (stage_law_expect.read)",
               what="1 = IAM's Law at this sample's own layout; right of 1 = more held errors than the law gives; a reading beyond the operating range is an exceedance to monitor and re-check")
    return out


def summary(q):
    """The run summary's maintenance part: the reading, its standard error and its state; or why it was not read."""
    if not q: return "maintenance error rate not run (no sequencing input)"
    if q.get("maintenance_error_rate") is None:
        why = str(q.get("refusal") or "")
        for p in ("the maintenance error rate not read: ", "maintenance error rate not read: "):
            if why.startswith(p): why = why[len(p):]
        return "maintenance error rate not read" + (f" ({why[:140]})" if why else "")
    lo, hi = q["operating_range"]
    return f"maintenance error rate {q['maintenance_error_rate']:.4f} ± {q['maintenance_error_rate_se']:.4f} ({q['state']}; operating range {lo:.3f} to {hi:.3f})"
