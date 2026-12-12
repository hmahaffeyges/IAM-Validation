"""Planted checks of the molecule counter's tallies (rows A08 read-end damage, C10 loss over-dispersion, C11 co-methylation loss between
neighbors, C13 error in firm and loose tiles), 2026-12-12. Bars written first: register 'COUNTER ROW CHECKS plan'.

Synthetic molecule lines go through the chain's own counter (stage_q2_selfref.count_pat). Every expected value is exact for the counter's
qualifying rule (at least QUAL_MIN_CALLS calls, at least QUAL_MIN_METH marked), from the binomial truncated by that rule; nothing fitted.
Run alone: python3 wire_checks_counter.py W_END_DAMAGE"""
import math, sys
import numpy as np

R = 16                      # replicates per condition
T975 = 2.131                # Student t, 0.975, 15 degrees of freedom
LENGTHS = np.arange(8, 17)  # molecule lengths in calls, equally often
N_MOL = 24000               # molecules per replicate
TILE_SPAN = 2000            # CpG indexes per tile


def _Q2():
    import stage_q2_selfref as Q2
    return Q2


def _lines(rng, n_mol, q_of, start0=1, span=TILE_SPAN * 20, marked_share=1.0, pair_p=0.0):
    """Molecule lines (chromosome, start index, pattern, copies). q_of(L) -> per-call loss array of length L. A molecule is marked
    (methylated) with probability marked_share, else every call is unmarked. pair_p: after a loss, the next call is also lost with that
    probability (planted clustering)."""
    out = []
    Ls = rng.choice(LENGTHS, n_mol); starts = rng.integers(start0, start0 + span - 20, n_mol); mk = rng.random(n_mol) < marked_share
    for L, i, m in zip(Ls, starts, mk):
        if not m:
            s = "T" * L
        else:
            lost = rng.random(L) < q_of(L)
            if pair_p:
                for k in range(L - 1):
                    if lost[k] and rng.random() < pair_p: lost[k + 1] = True
            s = "".join("T" if x else "C" for x in lost)
        out.append(f"chr1\t{int(i)}\t{s}\t1\n")
    return out


def _tiles(n_tiles=40, start0=1):
    return {"chr1": np.array([[start0 + k * TILE_SPAN, start0 + (k + 1) * TILE_SPAN - 1] for k in range(n_tiles)], dtype=np.int64)}


def _trunc(L, q):
    """pmf of the loss count t on a molecule of L calls at per-call loss q, kept by the qualifying rule (t <= (1 - QUAL_MIN_METH) L)."""
    Q2 = _Q2(); tmax = math.floor((1 - Q2.QUAL_MIN_METH) * L + 1e-9)
    p = np.array([math.comb(L, t) * q ** t * (1 - q) ** (L - t) for t in range(tmax + 1)])
    return p, p.sum()


def _stats(vals):
    v = np.asarray(vals, float); return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def _run(make, key, seeds):
    Q2 = _Q2(); tiles = _tiles()
    return [Q2.count_pat(make(np.random.default_rng(s)), tiles)[key] for s in seeds]


def W_END_DAMAGE():
    """A08. (a) independent losses q = 0.04: end_damage meets 0 (interior positions are exchangeable given the molecule's losses), and the
    replicates flagged at the law are no more than the expected false-flag count plus two standard deviations (from the replicates' own spread); (b) the two calls at each end lost at 0.06: end_damage detected above 0 and above METER_END_MAX, meter flags a noisy
    meter in at least 15 of 16 replicates."""
    Q2 = _Q2(); q = 0.04; tiles = _tiles()
    def law(L): return np.full(L, q)
    def ends(L): a = np.full(L, q); a[[0, 1, L - 2, L - 1]] = q + 0.02; return a
    A = [Q2.count_pat(_lines(np.random.default_rng(s), N_MOL, law), tiles) for s in range(1, R + 1)]
    B = [Q2.count_pat(_lines(np.random.default_rng(s), N_MOL, ends), tiles) for s in range(101, 101 + R)]
    ma, sa = _stats([r["end_damage"] for r in A]); mb, sb = _stats([r["end_damage"] for r in B])
    flags_a = sum(str(r["meter"]).startswith("noisy meter") for r in A); sd = sa * math.sqrt(R)
    p_flag = 0.5 * math.erfc(Q2.METER_END_MAX / (sd * math.sqrt(2))); flag_bar = R * p_flag + 2 * math.sqrt(R * p_flag * (1 - p_flag))   # register W_END_DAMAGE: CONDITION CORRECTED
    ok_a = abs(ma) <= T975 * sa and flags_a <= flag_bar
    flagged = sum(str(r["meter"]).startswith("noisy meter") for r in B)
    ok_b = mb > T975 * sb and mb > Q2.METER_END_MAX and flagged >= R - 1
    return ok_a and ok_b, dict(at_law=round(ma, 6), at_law_se=round(sa, 6), flagged_at_law=flags_a, flag_bar=round(flag_bar, 2), p_flag=round(p_flag, 4), planted=round(mb, 6), planted_se=round(sb, 6),
                               limit=Q2.METER_END_MAX, planted_flagged=flagged, replicates=R)


def _dispersion_exact(q):
    """The counter's loss_dispersion expected for independent losses at q under the qualifying rule, from the truncated binomial:
    ratio of the expected sums (S1, S2, SL, SLt, SL2 accumulate per held molecule; lengths equally often)."""
    S = np.zeros(5)   # n, S1 = sum t, S2 = sum t^2, SL = sum L, SLt = sum L t ; SL2 = sum L^2 separately
    SL2 = 0.0
    for L in LENGTHS:
        p, P = _trunc(int(L), q); t = np.arange(len(p))
        S += np.array([P, (p * t).sum(), (p * t * t).sum(), P * L, L * (p * t).sum()]); SL2 += P * L * L
    n, S1, S2, SL, SLt = S; qq = S1 / SL
    return (S2 - 2 * qq * SLt + qq * qq * SL2) / (qq * (1 - qq) * SL)


def W_DISPERSION():
    """C10. (a) independent losses q = 0.04: loss_dispersion meets its exact truncated-binomial expectation; (b) 10 % of molecules at 4q:
    detected above it."""
    q = 0.04; ex = _dispersion_exact(q)
    A = _run(lambda g: _lines(g, N_MOL, lambda L: np.full(L, q)), "loss_dispersion", range(1, R + 1))
    def mixed(g):
        return _lines(g, int(N_MOL * 0.9), lambda L: np.full(L, q)) + _lines(g, int(N_MOL * 0.1), lambda L: np.full(L, 4 * q))
    B = _run(mixed, "loss_dispersion", range(101, 101 + R))
    ma, sa = _stats(A); mb, sb = _stats(B)
    return abs(ma - ex) <= T975 * sa and mb - ex > T975 * sb, dict(exact=round(ex, 5), at_law=round(ma, 5), at_law_se=round(sa, 5), planted=round(mb, 5), planted_se=round(sb, 5), replicates=R)


def W_COUPLING():
    """C11. (a) independent losses q = 0.04: coupling meets 1 (given a molecule's k losses, adjacent lost pairs average k(k-1)/L exactly);
    (b) each loss followed by a second adjacent loss with probability 0.3: detected above 1."""
    q = 0.04
    A = _run(lambda g: _lines(g, N_MOL, lambda L: np.full(L, q)), "coupling", range(1, R + 1))
    B = _run(lambda g: _lines(g, N_MOL, lambda L: np.full(L, q), pair_p=0.3), "coupling", range(101, 101 + R))
    ma, sa = _stats(A); mb, sb = _stats(B)
    return abs(ma - 1) <= T975 * sa and mb - 1 > T975 * sb, dict(at_law=round(ma, 5), at_law_se=round(sa, 5), planted=round(mb, 5), planted_se=round(sb, 5), replicates=R)


def _iso_rate_exact(q):
    """The counter's held error (isolated losses over interior chances on qualifying molecules) at independent per-call loss q, lengths equally
    often: sum_L P(qualify) E[isolated | qualify] over sum_L P(qualify) (L - 2)."""
    Q2 = _Q2(); num = den = 0.0
    for L in LENGTHS:
        _, P = _trunc(int(L), q); num += P * Q2.qual_iso_expect(int(L), q); den += P * (L - 2)
    return num / den


def W_TILE_LINE():
    """C13. Firm tiles (every molecule marked, q_firm = 0.03) and loose tiles (half the molecules marked at q_loose = 0.09, half unmarked):
    (a) held_err_firm_tiles and held_err_loose_tiles each meet their exact expectation; (b) loose above firm by more than t x the combined SE."""
    Q2 = _Q2(); qf, ql = 0.03, 0.09; tiles = _tiles(40)
    def make(g):
        out = []
        for k in range(40):
            s0 = 1 + k * TILE_SPAN; firm = k % 2 == 0
            out += _lines(g, N_MOL // 40, lambda L: np.full(L, qf if firm else ql), start0=s0, span=TILE_SPAN, marked_share=1.0 if firm else 0.5)
        g.shuffle(out); return out
    res = [Q2.count_pat(make(np.random.default_rng(s)), tiles) for s in range(1, R + 1)]
    F = [r["held_err_firm_tiles"] for r in res]; Lo = [r["held_err_loose_tiles"] for r in res]
    ef, el = _iso_rate_exact(qf), _iso_rate_exact(ql); mf, sf = _stats(F); mlo, slo = _stats(Lo)
    ok = abs(mf - ef) <= T975 * sf and abs(mlo - el) <= T975 * slo and (mlo - mf) > T975 * math.hypot(sf, slo)
    return ok, dict(firm=round(mf, 6), firm_se=round(sf, 6), firm_exact=round(ef, 6), loose=round(mlo, 6), loose_se=round(slo, 6), loose_exact=round(el, 6),
                    tiles=res[0].get("tile_line_n"), replicates=R)


CHECKS = dict(W_END_DAMAGE=W_END_DAMAGE, W_DISPERSION=W_DISPERSION, W_COUPLING=W_COUPLING, W_TILE_LINE=W_TILE_LINE)

if __name__ == "__main__":
    import json, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for k in (sys.argv[1:] or list(CHECKS)):
        ok, info = CHECKS[k]()
        print(("PASS " if ok else "FAIL ") + k + " " + json.dumps(info))
