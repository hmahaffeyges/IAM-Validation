#!/usr/bin/env python3
"""Series stage: THE JOINT UNKNOWN COMPONENT (build 2026-12-11, information-sphere branch). Instrument database row B10.

Across many plasmas, the atlas cell types fixed (the Deconvolver's v3 reference, 74 types), ONE extra column u is solved jointly:
    beta_s = sum_g f_sg mu_g + f_su u_s,   u_s,i = the law's level, in plasma s, of the state z_i of marker i,
and each marker's state z_i is one of IAM's Law's three states, shared by every plasma: held (1 - q, q = T eps(x, L)), bare (the stray
level 1/(1 + D)) or the coin flip (the full surface). The profile is therefore not a free level per marker: it is a choice among three levels
the law fixes, so the series learns only which state the missing cell keeps at each marker. Levels from stage_deconv_tools.unknown_states
(law pieces EPS_DOMAIN, EPS_LAB, STRAY_DOMAIN, CEILING_EPS; nothing typed).

Solver: the signed-off Deconvolver's weighted NON-NEGATIVE least squares, normalised (stage_deconv_v21._solve: weights from the atlas spread of
the cells present and the counting noise of the plasma's own calls), alternated with the state choice per marker (the state with the least
weighted residual summed over plasmas), from the majority state (the per-sample unknown column's start) to convergence.
Uncertainty: each plasma's share by its marker bootstrap (the Deconvolver's own interval rule, 95 %); the profile by delete-a-group refits over
plasmas (a marker is resolved when every refit gives it the same state); detection cross-validated: on held-out plasmas, the drop in weighted
residual from adding the column learned on the others, scaled by the plasma's own residual per degree of freedom. With one non-negative
coefficient and a column independent of the held-out plasma, that drop is 0 half the time and chi-square(1) otherwise: mean 1/2, variance 5/4.
Detected when the mean exceeds 1/2 by more than 2 standard errors (k = 2).

Credit: learning one or more unknown components jointly across samples is published (CelFiE, Caggiano et al. 2021; MeDeCom, Lutsik et al.
2017; RefFreeCellMix, Houseman et al. 2016). What this stage adds: the unknown column constrained, marker by marker, to the law's three states.
A series tool: it cannot run inside the one-sample button; run it over the stored plasmas' marker counts (job script build12_google_job.py).
"""
import math, json
import numpy as np

K_COVER = 2; BOOT = 200; GROUPS = 10; MAX_ITER = 40
STATES = ("held", "bare", "coin")


SUM_ROW = True   # the DNA of a plasma comes wholly from cells: the shares, atlas and unknown together, sum to 1 (one weighted row, see _solve)


def _solve(y, A, S, n, passes=3):
    """The signed-off Deconvolver's weighted NNLS (stage_deconv_v21._solve: weights 1/sqrt(sum f^2 S^2 + counting p(1 - p)/n), refined from
    equal shares), with ONE added row when SUM_ROW: sum f = 1, weighted as heavily as all markers together. Without that row a column of the
    law's levels is not identified: a column at the coin flip with twice the share reads like a held column at its share (W_JOINT_UNKNOWN,
    first run 2026-12-11: states collapsed to bare and coin-flip, share +0.08). Returns raw shares (they sum to 1 within the row's weight)."""
    from scipy.optimize import nnls
    if not SUM_ROW:
        import stage_deconv_v21 as D21
        return D21._solve(y, A, S, 0.0, n=n)
    K = A.shape[1]; f = np.full(K, 1.0 / K)
    for _ in range(passes + 1):
        v = (S ** 2 * f[None, :] ** 2).sum(1); ph = np.clip(A @ f / max(float(f.sum()), 1e-9), 0.01, 0.99); v = v + ph * (1 - ph) / np.maximum(n, 1)
        w = 1.0 / np.sqrt(v); lam = float(np.sqrt((w * w).sum()))
        f, _ = nnls(np.vstack([A * w[:, None], lam * np.ones((1, K))]), np.concatenate([y * w, [lam]]))
    return f


def _rss(y, A, S, n, f):
    v = (S ** 2 * f[None, :] ** 2).sum(1); ph = np.clip(A @ f / max(float(f.sum()), 1e-9), 0.01, 0.99); v = v + ph * (1 - ph) / np.maximum(n, 1)
    r = y - A @ f; return float((r * r / v).sum()), v


def _fit_all(Y, Nn, A, S, U, st):
    """Shares of every plasma on [A | u_s(st)] and each plasma's marker weights at its fit."""
    Su = np.column_stack([S, np.median(S, 1)]); F = []; Wt = []
    for s in range(Y.shape[0]):
        ok = Nn[s] > 0; u = U[s][np.arange(len(st)), st]; Au = np.column_stack([A, u])
        f = np.zeros(A.shape[1] + 1); f_ = _solve(Y[s, ok], Au[ok], Su[ok], Nn[s, ok]); f[:] = f_
        _, v = _rss(Y[s], Au, Su, Nn[s], f); w = np.where(ok, 1.0 / v, 0.0); F.append(f); Wt.append(w)
    return np.array(F), np.array(Wt)


def _states(Y, Wt, A, F, U):
    """Each marker's state: the law state with the least weighted residual summed over plasmas (the shares held fixed)."""
    K = A.shape[1]; R = Y - F[:, :K] @ A.T                                         # plasmas x markers, residual after the atlas cells
    cost = np.stack([(Wt * (R - F[:, [K]] * U[:, :, j]) ** 2).sum(0) for j in range(3)], 1)
    return cost.argmin(1)


def solve(Y, Nn, A, S, U, st0=None, max_iter=MAX_ITER):
    """Y, Nn: plasmas x markers (level, calls); A, S: markers x cells; U: plasmas x markers x 3 (the law's three levels at each marker in each
    plasma) or markers x 3 (shared). Returns states, raw shares (plasmas x (cells + 1)), iterations, converged."""
    Y = np.nan_to_num(np.asarray(Y, float)); Nn = np.asarray(Nn, float); U = np.asarray(U, float)
    if U.ndim == 2: U = np.broadcast_to(U, (Y.shape[0],) + U.shape)
    st = np.where((A > 0.5).sum(1) * 2 > A.shape[1], 0, 1) if st0 is None else np.asarray(st0)
    for it in range(1, max_iter + 1):
        F, Wt = _fit_all(Y, Nn, A, S, U, st); new = _states(Y, Wt, A, F, U)
        if np.array_equal(new, st): return st, F, it, True
        st = new
    F, _ = _fit_all(Y, Nn, A, S, U, st); return st, F, max_iter, False


def read(Y, Nn, A, S, U, cells, boot=BOOT, groups=GROUPS, seed=0):
    """The B10 reading over a series of plasmas: the column's states and levels, each plasma's unknown share with its 95 % interval, the
    profile's stability, and the cross-validated detection against its derived null."""
    rng = np.random.default_rng(seed); Y = np.nan_to_num(np.asarray(Y, float)); Nn = np.asarray(Nn, float); U = np.asarray(U, float)
    if U.ndim == 2: U = np.broadcast_to(U, (Y.shape[0],) + U.shape)
    nS, nM = Y.shape; K = A.shape[1]
    st, F, it, conv = solve(Y, Nn, A, S, U)
    tot = F.sum(1); share = F[:, K] / np.where(tot > 0, tot, 1)
    Su = np.column_stack([S, np.median(S, 1)])
    lo, hi = np.zeros(nS), np.zeros(nS)
    for s in range(nS):
        ok = np.nonzero(Nn[s] > 0)[0]; Au = np.column_stack([A, U[s][np.arange(nM), st]]); B = []
        for _ in range(boot):
            i = ok[rng.integers(0, len(ok), len(ok))]; g = _solve(Y[s, i], Au[i], Su[i], Nn[s, i]); B.append(g[K] / g.sum() if g.sum() > 0 else 0.0)
        lo[s], hi[s] = np.percentile(B, 2.5), np.percentile(B, 97.5)
    # delete-a-group refits: profile stability and cross-validated detection
    grp = rng.permutation(nS) % groups; agree = np.zeros(nM); T = []
    for g in range(groups):
        tr, te = np.nonzero(grp != g)[0], np.nonzero(grp == g)[0]
        st_g, _, _, _ = solve(Y[tr], Nn[tr], A, S, U[tr], st0=st); agree += (st_g == st)
        for s in te:
            ok = Nn[s] > 0; f0 = _solve(Y[s, ok], A[ok], S[ok], Nn[s, ok]); r0, _v0 = _rss(Y[s, ok], A[ok], S[ok], Nn[s, ok], f0)
            Au = np.column_stack([A, U[s][np.arange(nM), st_g]]); f1 = _solve(Y[s, ok], Au[ok], Su[ok], Nn[s, ok])
            r1 = float(((Y[s, ok] - Au[ok] @ f1) ** 2 / _v0).sum())   # the same weights as r0 (the model without the column), so the drop is the plain chi-square drop
            dof = max(int(ok.sum()) - int((f0 > 0).sum()), 1); T.append((r0 - r1) / (r0 / dof))
    T = np.array(T); Tm = float(T.mean()); Tse = math.sqrt(1.25 / len(T)); resolved = agree == groups
    level = np.median(U[:, np.arange(nM), st], 0)
    return dict(name="joint unknown component: one column solved jointly across the plasmas, each marker at one of IAM's Law's three states",
                status="OK" if conv else "NOT_CONVERGED", plasmas=nS, markers=nM, iterations=it,
                states={z: int((st == j).sum()) for j, z in enumerate(STATES)}, resolved_markers=int(resolved.sum()),
                share=[round(float(v), 5) for v in share], interval_95=[[round(float(a), 5), round(float(b), 5)] for a, b in zip(lo, hi)],
                mean_share=round(float(share.mean()), 5), mean_share_se=round(float(share.std(ddof=1) / math.sqrt(nS)), 5) if nS > 1 else None,
                detection=dict(T=round(Tm, 4), null=0.5, se=round(Tse, 4), detected=bool(Tm - 0.5 > K_COVER * Tse), held_out=len(T),
                               rule="mean scaled drop in weighted residual on held-out plasmas; null 1/2 (one non-negative coefficient), variance 5/4; detected above 1/2 + 2 se"),
                cells=list(cells), _states=st, _resolved=resolved, _level=level,
                credit="CelFiE (Caggiano et al. 2021), MeDeCom (Lutsik et al. 2017), RefFreeCellMix (Houseman et al. 2016): joint unknown components; this stage constrains the column to the law's three states")


def public(rec):
    """The reading without its arrays (for a bundle or a JSON report)."""
    return {k: v for k, v in rec.items() if not k.startswith("_")}
