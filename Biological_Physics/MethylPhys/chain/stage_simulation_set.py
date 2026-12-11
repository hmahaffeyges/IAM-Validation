#!/usr/bin/env python3
"""THE SIMULATION SET: synthetic samples with a known answer (build 2026-12-11, information-sphere branch). Instrument database row AT21.

A library the whole-chain known-answer run calls: it plants cells at known shares ON IAM'S LAW'S LEVELS, with person-to-person variation at the
law module's measured-by-role widths (or the atlas's own per-CpG noise layer when given), optional correlation along the genome, planted
departures from the law's reference point, and counting noise by drawing whole molecules (F702), written in the counter's own .pat format so the
one command (run_sample.py --pat) reads it exactly as it reads a sample. The answer key travels beside it.

Per cell c and CpG i (class from the atlas layout: 1 held, 2 bare, 3 loose):
    held  per-call written probability 1 - q', q' = min(h_c e^(d_c) q, 1/3),   q(1 - q)^2 = T eps(x, L_c)  (EPS_DOMAIN, EPS_LAB)
    bare  per-call written probability 1/(1 + D e^(b_c)),                        1/(1 + D) = STRAY_DOMAIN(x, L_c, kappa_c)
    loose the atlas's own level when given, else the coin flip CEILING_EPS
h_c the planted held departure (1 = on the law), d_c ~ N(0, SD_PERSON_LN_HELD) the person's held offset, b_c ~ N(0, SD_PERSON_LND_BARE) the
person's ln D offset (ln D shifted by b_c), optionally plus a per-CpG person draw with lag-1 correlation rho along the genome.
The key carries, per cell: the share, the planted factors, the person draws, and the effective factors a reading should recover
(held: h_c e^(d_c), the per-call loss over the law's; bare: the mean over the cell's bare CpGs of the planted stray over the law's stray).
Generator only: every reading of the generated sample is made by the chain itself.
"""
import os, gzip, json
import numpy as np


def _q_of_eps(eps):
    """Per-call loss q with q(1 - q)^2 = eps (the chain's stage_law_sphere.loss_of_eps)."""
    import stage_law_sphere as LS
    return np.asarray(LS.loss_of_eps(eps), float)


def law_levels(cls, x, params, lvl=None):
    """Per-cell law levels at each CpG: (held per-call loss q, bare stray level s, loose level). cls (C, N); x (C, N) looseness; params
    {index: dict(L, kappa)} in row order; lvl (C, N) the atlas's own level at loose CpGs or None (coin flip)."""
    import stage_law_constants as LC
    C, N = cls.shape; Q = np.zeros((C, N)); S = np.zeros((C, N))
    for c in range(C):
        L, k = params[c]["L"], params[c]["kappa"]; Q[c] = _q_of_eps(LC.EPS_LAB(LC.EPS_DOMAIN(x[c], L))); S[c] = np.asarray(LC.STRAY_DOMAIN(x[c], L, k), float)
    loose = np.full((C, N), float(LC.CEILING_EPS)) if lvl is None else np.asarray(lvl, float)
    return Q, S, loose


def person(rng, C, held=True, bare=True, per_cpg_sd=None, rho=0.0, N=None):
    """The person's offsets: per cell (ln held loss, ln D) from the law module's measured-by-role widths; per_cpg_sd (C, N) adds a per-CpG
    held offset (the atlas noise layer) with lag-1 correlation rho along the genome."""
    import stage_law_constants as LC
    dh = rng.normal(0, LC.SD_PERSON_LN_HELD, C) if held else np.zeros(C); db = rng.normal(0, LC.SD_PERSON_LND_BARE, C) if bare else np.zeros(C)
    per = None
    if per_cpg_sd is not None:
        e = rng.normal(0, 1, (C, N)); 
        for i in range(1, N): e[:, i] = rho * e[:, i - 1] + np.sqrt(1 - rho * rho) * e[:, i]
        per = e * np.asarray(per_cpg_sd, float)
    return dh, db, per


def generate(cls, x, params, shares, n_mol, seed=0, held_factor=None, person_noise=True, per_cpg_sd=None, rho=0.0, lvl=None,
             cpg0=1, chrom="chr1", lmin=6, lmax=12, dot=0.03, cells=None):
    """Synthetic sample: returns (pat lines, key). cls, x (C, N) on CpG numbers cpg0 .. cpg0 + N - 1; params {row: dict(L, kappa)};
    shares (C,); held_factor (C,) the planted held departure (1 on the law)."""
    rng = np.random.default_rng(seed); cls = np.asarray(cls); C, N = cls.shape; w = np.asarray(shares, float) / np.sum(shares)
    Q, S, loose = law_levels(cls, x, params, lvl); h = np.ones(C) if held_factor is None else np.asarray(held_factor, float)
    dh, db, per = person(rng, C, person_noise, person_noise, per_cpg_sd, rho, N)
    qp = np.clip(Q * (h * np.exp(dh))[:, None] * (np.exp(per) if per is not None else 1.0), 0, 1 / 3)
    Dp = (1 / S - 1) * np.exp(db)[:, None]; sp = 1 / (1 + Dp)
    level = np.where(cls == 1, 1 - qp, np.where(cls == 2, sp, loose))
    cell = rng.choice(C, n_mol, p=w); ln = rng.integers(lmin, lmax + 1, n_mol); st = rng.integers(0, N - lmax, n_mol); lines = []
    for c, L_, i in zip(cell, ln, st):
        p = level[c, i:i + L_]; pat = np.where(rng.random(L_) < p, "C", "T"); pat[rng.random(L_) < dot] = "."
        lines.append(f"{chrom}\t{int(cpg0 + i)}\t{''.join(pat)}\t1")
    names = list(cells) if cells is not None else [f"cell{c}" for c in range(C)]
    eff_b = [float(np.mean(sp[c][cls[c] == 2] / S[c][cls[c] == 2])) if (cls[c] == 2).any() else None for c in range(C)]
    key = dict(generator="stage_simulation_set.generate", seed=seed, molecules=int(n_mol), cells=names, shares=[float(v) for v in w],
               molecules_per_cell=[int((cell == c).sum()) for c in range(C)], held_factor=[float(v) for v in h], person_ln_held=[float(v) for v in dh],
               person_ln_D=[float(v) for v in db], effective_held=[float(v) for v in h * np.exp(dh)], effective_bare=eff_b, per_cpg_noise=per is not None, rho=rho,
               law_inputs="levels from the law module at each CpG's looseness and each cell's own L, kappa (EPS_DOMAIN, EPS_LAB, STRAY_DOMAIN, CEILING_EPS)")
    return lines, key


def from_atlas(cells, chrom, cpg_range=None, r=None):
    """The generator's inputs read from Atlas_IAMCell_v3 for one chromosome (cls, x250, the loose level) and each cell's L, kappa from the
    per-cell stage's parameters. Returns (cls, x, params, lvl, cpg0)."""
    import stage_iamcell_atlas as V3, stage_percell_law as PL
    C_ = V3.layer("cls", chrom, list(cells), r=r, cpg_range=cpg_range); X = V3.layer("x250", chrom, list(cells), r=r, cpg_range=cpg_range)
    cls = C_[list(cells)].to_numpy().T; x = np.clip(X[list(cells)].to_numpy().T / 250.0, 1e-3, 1.0); P = PL.cell_params(list(cells), r=r)
    import stage_law_constants as LC
    params = {j: dict(L=P[c]["L"], kappa=P[c].get("kappa") if P[c].get("kappa") is not None else LC.KAPPA_POOLED, kappa_pooled=P[c].get("kappa") is None) for j, c in enumerate(cells)}
    try: lvl = V3.layer("law_level", chrom, list(cells), r=r, cpg_range=cpg_range)[list(cells)].to_numpy().T
    except Exception: lvl = None
    return cls, x, params, lvl, int(C_["cpg"].iloc[0])


def write(lines, key, path):
    """The sample as a gzipped .pat (sorted by first CpG, as the counter expects) and its key beside it (<path>.key.json)."""
    lines = sorted(lines, key=lambda s: (s.split("\t")[0], int(s.split("\t")[1])))
    with gzip.open(path, "wt") as fh: fh.write("\n".join(lines) + "\n")
    json.dump(key, open(path + ".key.json", "w"), indent=1); return path
