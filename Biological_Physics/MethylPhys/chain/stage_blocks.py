#!/usr/bin/env python3
"""Stage: BLOCKS ON ONE MOLECULE, THEN ORIGIN (build 2026-12-11, information-sphere branch). Instrument database rows B18 and B15.

B18  Sporadic de novo errors versus coordinated blocks. At a CpG every atlas cell keeps unmethylated (all-bare), each call is written with the
     law's stray level 1/(1 + D) (STRAY_DOMAIN at the CpG's looseness in the cell's own loose share), plus the sample's own measured background
     (the fragment channel's all-bare excess per call, carried as its own term, owned by no atlas cell). Strays are independent per call, so the
     number of written calls j among a molecule's k all-bare calls follows a Poisson-binomial law: the capacity-outage form (each call a unit
     with its own outage probability; the table built one unit at a time). A molecule whose j lies beyond the 1e-3 upper tail of that law,
     mixed over the present cells by the Deconvolver's shares, is a coordinated written block. The same at all-held CpGs for losses (the law's
     per-call loss q, q(1 - q)^2 = T eps(x, L)): an unwritten block. Each count is read against its EXACT law expectation, the sum over molecules
     of the tail probability at the molecule's own cut, so the zero comes from the law, not from a control sample.
B15  Score first, identify after. Stage 1 flags the molecules B18 calls blocks in either direction (the same rule, so its false-flag rate is the
     law's exact expectation); stage 2 names the flagged molecules' cell from their marker calls with the Deconvolver's v3 levels (the same
     atlas layout the Deconvolver uses), each molecule's posterior over the present cells, prior the shares.

The reading needs each molecule's call pattern (.pat). It is a SECOND pass over the molecule file, after the fragment channel's first pass has
read the sample's own background term (the per-call background must be known before any molecule's tail is judged).
Law pieces: STRAY_DOMAIN, EPS_DOMAIN, EPS_LAB (through the fragment channel's site tables); nothing typed, nothing fitted.
Counting choices (not physics): at least MIN_CALLS calls on the side read; the tail level TAIL (the row's 1e-3).
"""
import math, bisect, collections
import numpy as np

MIN_CALLS = 3          # a molecule judged on one side needs at least this many calls there (the fragment channel's own minimum)
TAIL = 1e-3            # the row's tail level: a block is a molecule beyond the 1e-3 tail of the law's Poisson-binomial count
K_COUNT = 2            # coverage factor of every counting range (GUM, k = 2, the agreed bar)
AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))
MU_FLOOR = 0.01        # the Deconvolver reference's sd floor (as stage_fragments)
NAMES = dict(
    blocks="sporadic stray writing versus coordinated blocks on one molecule: written blocks at all-bare CpGs and unwritten blocks at all-held CpGs, "
           "each molecule's count against the law's Poisson-binomial tail (capacity-outage form), beside the law's exact expectation",
    anomalous="score first, identify after: molecules flagged as blocks (either direction) against the law, then named by cell from their marker calls",
)


def _na(key, reason):
    return dict(name=NAMES.get(key, key), status="NOT_AVAILABLE", reason=reason)


def _r(v, n=6):
    return None if v is None else round(float(v), n)


def outage_table(p):
    """The capacity-outage probability table: p (k, G) per-call probabilities of k units for G cells; returns pmf (k + 1, G) of the number
    of units 'out' (written calls on the bare side, losses on the held side), built one unit at a time (exact Poisson-binomial)."""
    p = np.atleast_2d(np.asarray(p, float)); k, G = p.shape; pmf = np.zeros((k + 1, G)); pmf[0] = 1.0
    for i in range(k):
        nxt = pmf * (1.0 - p[i]); nxt[1:] += pmf[:-1] * p[i]; pmf = nxt
    return pmf


def mixed_tail(p, f):
    """Upper tail of the count, mixed over cells: T[j] = sum_c f_c P_c(J >= j), j = 0..k (T[0] = 1)."""
    pmf = outage_table(p); tail = np.cumsum(pmf[::-1], 0)[::-1]
    return tail @ f, tail


def judge(p, f, j_obs, tail=TAIL):
    """One molecule: observed tail probability, block flag, the cut j* (smallest j with mixed tail <= tail) and the law's probability of a
    block at that cut, overall and per cell (pi_c = P_c(J >= j*), so pi = sum_c f_c pi_c)."""
    T, Tc = mixed_tail(p, f); k = len(T) - 1
    cut = next((j for j in range(1, k + 1) if T[j] <= tail), None)
    pi_c = Tc[cut] if cut is not None else np.zeros(Tc.shape[1])
    return float(T[j_obs]), bool(cut is not None and j_obs >= cut), cut, float(pi_c @ f), pi_c


class _Side:
    def __init__(self, G):
        self.tested = 0.0; self.blocks = 0.0; self.exp = 0.0; self.var = 0.0; self.calls = 0.0; self.out_calls = 0.0; self.out_on_blocks = 0.0
        self.exp_c = np.zeros(G)

    def add(self, w, flag, pi, pi_c, f, n, j):
        self.tested += w; self.blocks += w * flag; self.exp += w * pi; self.var += w * w * pi * (1 - pi); self.calls += w * n
        self.out_calls += w * j; self.out_on_blocks += w * j * flag; self.exp_c += w * f * pi_c

    def summary(self, label, law):
        if self.tested == 0: return dict(status="NOT_AVAILABLE", reason=f"no molecule with at least {MIN_CALLS} calls at {label} CpGs")
        se = math.sqrt(max(self.var, 1e-300)); ex = self.blocks - self.exp; band = K_COUNT * se
        st = "within counting (k = 2)" if abs(ex) <= band else ("exceedance above" if ex > 0 else "exceedance below")
        return dict(status="OK", molecules=_r(self.tested, 2), blocks=_r(self.blocks, 2), law_expected=_r(self.exp, 4), excess=_r(ex, 4), excess_se=_r(se, 4),
                    blocks_per_million=_r(1e6 * self.blocks / self.tested, 3), law_expected_per_million=_r(1e6 * self.exp / self.tested, 4),
                    excess_per_million=_r(1e6 * ex / self.tested, 4), excess_se_per_million=_r(1e6 * se / self.tested, 4), state=st,
                    share_of_events_on_blocks=_r(self.out_on_blocks / self.out_calls, 5) if self.out_calls else None, law=law)


def second_pass(lines, shares, T, dref=None, background=None, tail=TAIL, min_calls=MIN_CALLS):
    """The B18 and B15 readings in one pass over the molecule lines (chrom, first CpG index, pattern, copies). shares {cell: share} in T's
    cell order; T the fragment channel's site tables (TYPE, ROW, PH, PB); dref (mu DataFrame indexed by CpG number, cells) of the v3
    Deconvolver reference; background the fragment channel's 'background' reading (its excess per million is the sample's own term)."""
    if T is None: return dict(blocks=_na("blocks", "needs the atlas v3 site tables and the Deconvolver's shares"), anomalous=_na("anomalous", "needs the atlas v3 site tables and the Deconvolver's shares"))
    present = list(shares); f = np.array([max(float(shares[c]), 0.0) for c in present]); f = f / f.sum()
    G = len(f); TY, RW, PH, PB = T["TYPE"], T["ROW"], T["PH"], T["PB"]
    b = 0.0; b_src = "no background reading: 0 (flagged)"
    if isinstance(background, dict) and background.get("status") == "OK" and background.get("excess_per_million") is not None:
        b = max(float(background["excess_per_million"]) / 1e6, 0.0); b_src = "the sample's own all-bare excess per call (fragment channel background), carried as its own term"
    MK = None
    if dref is not None:
        mu, ref_cells = dref; low = {c.strip().lower(): c for c in ref_cells}; pc = [low.get(c.strip().lower()) for c in present]
        keep = [i for i, c in enumerate(pc) if c is not None]
        if keep:
            idx = np.array([int(k) for k in mu.index], np.int64); o_ = np.argsort(idx); MK = idx[o_]; MKl = MK.tolist()
            MU = np.clip(mu[[pc[i] for i in keep]].to_numpy(float)[o_], MU_FLOOR, 1 - MU_FLOOR); lm, l1 = np.log(MU), np.log(1 - MU)
            fk = f[keep] / f[keep].sum(); lpf = np.log(np.maximum(fk, 1e-300))
    bare, held = _Side(G), _Side(G)
    fl = dict(tested=0.0, flagged=0.0, exp=0.0, var=0.0, with_markers=0.0, flagged_mk=0.0, exp_mk_c=np.zeros(G), assigned=None, maxpost=[])
    if MK is not None: fl["assigned"] = np.zeros(len(keep)); fl["exp_mk_c"] = np.zeros(len(keep))
    cache = {}
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 4 or p[0] not in AUTOSOMES: continue
        i0, pat, w = int(p[1]), p[2], float(p[3]); e = i0 + len(pat) - 1
        if e >= len(TY): continue
        arr = np.frombuffer(pat.encode(), np.uint8); called = arr != 46
        if not called.any(): continue
        ty = TY[i0: e + 1]; flag_any = False; pic_any = np.zeros(G); judged = False
        bm = (ty == 2) & called
        if bm.sum() >= min_calls:
            s = np.clip(PB[RW[i0 + np.nonzero(bm)[0]]].astype(float) + b, 0.0, 1.0); j = int((arr[bm] == 67).sum())
            _, flag, cut, pi, pic = judge(s, f, j, tail); bare.add(w, flag, pi, pic, f, int(bm.sum()), j); judged = True
            flag_any |= flag; pic_any = 1 - (1 - pic_any) * (1 - pic)
        hm = (ty == 1) & called
        if hm.sum() >= min_calls:
            q = PH[RW[i0 + np.nonzero(hm)[0]]].astype(float); j = int((arr[hm] == 84).sum())
            _, flag, cut, pi, pic = judge(q, f, j, tail); held.add(w, flag, pi, pic, f, int(hm.sum()), j); judged = True
            flag_any |= flag; pic_any = 1 - (1 - pic_any) * (1 - pic)
        if not judged: continue
        pi_any = float(pic_any @ f)   # P(flag) = sum_c f_c [1 - (1 - P_c(bare block))(1 - P_c(held block))]: the molecule comes from one cell
        fl["tested"] += w; fl["flagged"] += w * flag_any; fl["exp"] += w * pi_any; fl["var"] += w * w * pi_any * (1 - pi_any)
        if MK is None: continue
        a = bisect.bisect_left(MKl, i0)
        if not (a < len(MKl) and MKl[a] <= e): continue
        rows = np.arange(a, bisect.bisect_right(MKl, e)); ps = MK[rows] - i0; ok = called[ps]
        if not ok.any(): continue
        rows = rows[ok]; y = (arr[ps[ok]] == 67).astype(float)
        fl["with_markers"] += w; fl["exp_mk_c"] += w * fk * pic_any[keep]
        if flag_any:
            ll = y @ lm[rows] + (1 - y) @ l1[rows] + lpf; ll -= ll.max(); P = np.exp(ll); P /= P.sum()
            fl["flagged_mk"] += w; fl["assigned"] += w * P; fl["maxpost"].append(float(P.max()))
    law_b = "per call 1/(1 + D) = STRAY_DOMAIN(x, L, kappa) of each present cell, plus the sample's own background b per call; Poisson-binomial count, mixed by shares"
    law_h = "per call q with q(1 - q)^2 = T eps(x, L) (EPS_DOMAIN, EPS_LAB) of each present cell; Poisson-binomial count of losses, mixed by shares"
    out = dict(blocks=dict(name=NAMES["blocks"], status="OK" if (bare.tested or held.tested) else "NOT_AVAILABLE", tail=tail, min_calls=min_calls,
                           background_per_call=_r(b, 8), background_source=b_src, written_blocks_at_all_bare=bare.summary("all-bare", law_b),
                           unwritten_blocks_at_all_held=held.summary("all-held", law_h),
                           rule="a block is a molecule whose count lies beyond the law's 1e-3 tail at its own calls; the expectation is the sum over molecules of the tail probability at each one's cut (exact, no control sample)",
                           credit="read-level discordance and haplotype load (Landau et al. 2014; Landan et al. 2012); UXM (Loyfer et al. 2023) for molecule classes; capacity-outage probability tables (power-system reliability) for the count"))
    if fl["tested"] == 0: out["anomalous"] = _na("anomalous", f"no molecule with at least {min_calls} calls at all-bare or all-held CpGs"); return out
    se = math.sqrt(max(fl["var"], 1e-300)); ex = fl["flagged"] - fl["exp"]
    A = dict(name=NAMES["anomalous"], status="OK", stage1=dict(molecules=_r(fl["tested"], 2), flagged=_r(fl["flagged"], 2), law_expected=_r(fl["exp"], 4),
             excess=_r(ex, 4), excess_se=_r(se, 4), state="within counting (k = 2)" if abs(ex) <= K_COUNT * se else ("exceedance above" if ex > 0 else "exceedance below"),
             rule="flag = a block on either side (the B18 rule); false-flag rate = the law's exact expectation"))
    if MK is None: A["stage2"] = _na("anomalous", "no v3 Deconvolver reference: flagged molecules cannot be named")
    elif fl["flagged_mk"] == 0: A["stage2"] = dict(status="NOT_ASSESSABLE", reason="no flagged molecule carries a marker call", molecules_with_markers=_r(fl["with_markers"], 2))
    else:
        cells = [present[i] for i in keep]; n = fl["flagged_mk"]; asg = fl["assigned"]; ex_c = fl["exp_mk_c"]
        A["stage2"] = dict(status="OK", flagged_with_markers=_r(n, 2), molecules_with_markers=_r(fl["with_markers"], 2),
                           cells={c: dict(flagged_assigned=_r(asg[i], 3), flagged_share=_r(asg[i] / n, 5), flagged_share_se=_r(math.sqrt(max(asg[i] / n * (1 - asg[i] / n), 0) / n), 5),
                                          law_expected_flags=_r(ex_c[i], 4), excess=_r(asg[i] - ex_c[i], 4), excess_se=_r(math.sqrt(max(ex_c[i], 1.0)), 4)) for i, c in enumerate(cells)},
                           max_posterior_median=_r(float(np.median(fl["maxpost"])), 4),
                           rule="each flagged molecule's posterior over the present cells from its marker calls (Deconvolver v3 levels, prior the shares); the law's expected flags per cell assume sharp posteriors (median printed)")
    out["anomalous"] = A
    return out
