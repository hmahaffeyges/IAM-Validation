"""IAM's Law Sphere (sequencing; development). The information sphere of Atlas_IAMCell v3, read against IAM's Law.

The sphere's points are pixels: each UCSC hg19 CpG island is one pixel, and outside islands each block of 50 consecutive CpGs is one. The atlas v3
carries, per CpG and for each of its 74 cell types, the law's level, the CpG's class (held, unmethylated, loose), the counted level, and per CpG the
territory (job) its pixel belongs to.

A sample is counted per CpG from its molecules by the held-error counter (count_pat_units on the identity map, count_pat_cpg; stage_q2_selfref quality
floor: a molecule of at least 6 calls is held when at least 80 % of them are methylated, unmarked when at most 20 %, otherwise loose; a held error
is an interior T between two C's on a held molecule, a gain an interior C between two T's on an unmarked molecule; even lines give the levels, odd
lines the molecule classes, so no molecule is used twice); the per-CpG counts are summed into pixels (to_units). The law's expected point at every
CpG is built from the atlas v3 in the sample's own cell shares (the Deconvolver; expect_v3), and the maintenance error rate is the counter's
observed isolated losses over their exact expectation on the sample's own qualifying molecules, on the laboratory's term (reading_v3). Every layer
is per pixel and per job, each judged against its own counting floor (stage_info_sphere.counting_floor). sweep_v3 and fit_v3 (development tools)
read the v3 reading again over a range of one of its run-time inputs."""
import os, json, math, numpy as np, pandas as pd
import stage_q2_selfref as Q2

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "Runtime Matrices", "Seq_Atlas", "law_sphere")
import stage_law_constants as LC   # IAM's Law from M (generated from IAM's derivation record; CHAINAUDIT 2026-12-06)
def loss_of_eps(eps):
    """The per-call loss at a maintained CpG: the law's held error itself (law function PER_CALL_LOSS; the held error is per site, the steady-state
    probability that one site is in the lost state). The counter sees an isolated loss only with both neighbors held, so the exact expectation
    carries the factor (1 - eps)^2 itself (expect_molecules); it is counting geometry, not a laboratory property."""
    return np.clip(np.asarray(LC.PER_CALL_LOSS(np.asarray(eps, float)), float), 0.0, 1.0)
# ===== F702 (2026-12-10; register ### EXACT plan): the held-error counter's EXACT expectation on the sample's own molecules. The counter
# (the held-error counter's rule above) counts isolated losses only on molecules that qualify (>= QUAL_MIN_CALLS calls, >= QUAL_MIN_METH marked); a per-CpG
# law level cannot carry that selection nor the mixing of whole molecules from different cells (planted copy: 1.254 per-CpG,
# 1.011 exact). Each qualifying molecule's expectation is a walk over its own calls at each share cell's per-call level, conditioned on
# qualifying and mixed over cells by share x P(qualify | cell). The laboratory term is NOT inside: the reading divides by it (A_CONTROL_FREE). =====
EXACT_MIN_SHARE = 0.005   # share cells below this are left out of the molecule mixture and the rest renormalised (F702 diagnostic; counting cost, not physics)
EXACT_STEP = 1            # every k-th qualifying molecule carries the expectation; 1 = every molecule (the observed count always uses every molecule)
EXACT_MAX_MOLECULES = 3_000_000   # above this many, every k-th molecule carries the expectation (k = ceil(n / this)): about 4 min with 10 cells on one CPU (time budget, not physics)
EXACT_CHUNK = 1 << 17     # molecule-cell rows per walk block (memory, not physics)

def held_molecules(lines):
    """The counter's qualifying molecules, by the held-error counter's rule (count_pat_units): odd lines only (line index k % 2 == 1, every line counted),
    at least QUAL_MIN_CALLS calls ('.' is no call) and at least QUAL_MIN_METH of them marked ('C'). Returns flat arrays: length (calls per
    molecule), pos (each call's CpG index, molecule by molecule), lost (1 = the call is not 'C'), w (the line's count), iso (the counter's
    isolated losses on the molecule: an interior 'T' with 'C' on both sides), first (the first call's CpG index, the counter's key)."""
    F, P, W = [], [], []; mc, mm = Q2.QUAL_MIN_CALLS, Q2.QUAL_MIN_METH; parts = []
    for k, line in enumerate(lines):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        pat = p[2]; n = len(pat) - pat.count(".")
        if n < mc or pat.count("C") < mm * n: continue
        F.append(int(p[1])); P.append(pat); W.append(int(p[3]))
        if len(P) >= 500_000: parts.append(_mol_arrays(F, P, W)); F, P, W = [], [], []   # arrays as it goes (memory)
    if P or not parts: parts.append(_mol_arrays(F, P, W))
    if len(parts) == 1: return parts[0]
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}

def _mol_arrays(F, P, W):
    """held_molecules' arrays for one batch of qualifying lines (first CpG index, pattern, count)."""
    if not P: return dict(length=np.zeros(0, np.int64), pos=np.zeros(0, np.int32), lost=np.zeros(0, np.int8), w=np.zeros(0), iso=np.zeros(0), first=np.zeros(0, np.int32))
    raw = np.frombuffer("".join(P).encode("ascii"), np.uint8); rl = np.fromiter((len(s) for s in P), np.int64, len(P))
    mol = np.repeat(np.arange(len(P)), rl); off = np.arange(len(raw)) - np.repeat(np.cumsum(rl) - rl, rl); keep = raw != ord(".")
    mol, ch = mol[keep], raw[keep]; pos = np.asarray(F, np.int64)[mol] + off[keep]
    length = np.bincount(mol, minlength=len(P)).astype(np.int64); start = np.cumsum(length) - length
    isT, isC = ch == ord("T"), ch == ord("C"); j = np.arange(len(ch)) - start[mol]; inner = (j > 0) & (j < length[mol] - 1)
    hit = np.zeros(len(ch), bool); hit[1:-1] = isT[1:-1] & isC[:-2] & isC[2:]; hit &= inner
    pos = pos.astype(np.int32)   # CpG indices (28.2 M on hg19) fit 32 bits
    return dict(length=length, pos=pos, lost=(~isC).astype(np.int8), w=np.asarray(W, float), iso=np.bincount(mol[hit], minlength=len(P)).astype(float),
                first=pos[start])

def _qual_kmax(L):
    """The most losses a molecule of L calls may carry and still qualify: (L - k) >= QUAL_MIN_METH x L, the counter's own test."""
    return max(k for k in range(L + 1) if (L - k) >= Q2.QUAL_MIN_METH * L)

def counter_walk(q):
    """q: (R, L) per-call losses (probability a call reads unmarked) of R molecule rows of L calls. Returns (P_qualify, E[isolated losses x
    1{qualify}]), exact: a walk over the calls whose state is the losses so far (capped at the qualifying maximum) and the last two calls; an
    isolated loss is scored when a lost call has a marked call on each side. Two virtual lost calls before the first make the ends non-interior."""
    R, L = q.shape; K = _qual_kmax(L) + 1
    P = np.zeros((R, K, 2, 2)); S = np.zeros((R, K, 2, 2)); P[:, 0, 1, 1] = 1.0      # [row, losses, a = call before last, b = last call]
    for j in range(L):
        p1 = q[:, j][:, None, None]; p0 = 1.0 - p1
        PB = P.sum(2); SB = S.sum(2); nP = np.zeros_like(P); nS = np.zeros_like(S)
        nP[:, :, :, 0] = PB * p0; nS[:, :, :, 0] = SB * p0; nS[:, :, 1, 0] += P[:, :, 0, 1] * p0[:, :, 0]
        if K > 1: nP[:, 1:, :, 1] = PB[:, :-1] * p1; nS[:, 1:, :, 1] = SB[:, :-1] * p1
        P, S = nP, nS
    return P.sum((1, 2, 3)), S.sum((1, 2, 3))

def exact_step(n):
    """The step the expectation is read at for n qualifying molecules: EXACT_STEP, raised to ceil(n / EXACT_MAX_MOLECULES) for very deep libraries."""
    return max(int(EXACT_STEP), -(-int(n) // int(EXACT_MAX_MOLECULES)))

def origin_weights(Lmix, length, w, iters=50):
    """Read by origin (decision 2026-12-12): each qualifying molecule's weight of coming from a called cell. The called cells' mixture
    log-likelihood of its calls (Lmix, at their per-call levels in their shares) against the full surface, every call at a coin flip (the law's
    upper fixed point): writing no called cell gives, an unnamed cell's (a tumor's). The unnamed share u is fitted by EM over the molecules;
    r = (1 - u) e^Lmix / ((1 - u) e^Lmix + u e^Lsurf). A molecule with no called-cell level keeps weight 1. Returns r, the unnamed share and the
    unnamed molecules (count-weighted)."""
    lev_c = LC.CEILING_EPS; length = np.asarray(length, float); Ls = length * np.log(lev_c)
    ok = np.isfinite(Lmix); u = 0.01; r = np.ones(len(length))
    if ok.any():
        d = Lmix[ok] - Ls[ok]; ww = w[ok]
        for _ in range(iters):
            z = np.clip(np.log(u) - np.log(1 - u) - d, -700, 700); ru = 1.0 / (1.0 + np.exp(-z))
            u_n = float(np.clip((ww * ru).sum() / ww.sum(), 1e-6, 0.5))
            if abs(u_n - u) < 1e-9: u = u_n; break
            u = u_n
        z = np.clip(np.log(u) - np.log(1 - u) - d, -700, 700); r[ok] = 1.0 - 1.0 / (1.0 + np.exp(-z))
    return dict(r=r, unnamed_share=round(u, 6), unnamed_molecules=float((w * (1 - r)).sum()), molecules=float(w.sum()),
                rule="each qualifying molecule weighted by its posterior of coming from a called cell against the full surface (coin flip per call); the unnamed share fitted by EM")


def expect_molecules(length, loss, share, step=None):
    """The counter's expected isolated losses on each qualifying molecule (F702). length: calls per molecule; loss: (sum(length), C) per-call
    losses of the C share cells at each call (NaN where a cell has no level: the molecule's mean over that cell's other calls, else 0.5, as
    the F702 diagnostic); share: (C,) the cells' shares. Per molecule E = sum_c s_c E_c[iso 1{qualify}] / sum_c s_c P_c(qualify). Molecules
    off the step (index % step != 0) and molecules no cell can qualify are NaN. Returns E."""
    step = EXACT_STEP if step is None else int(step)
    length = np.asarray(length, np.int64); n = len(length); s = np.asarray(share, float); s = s / s.sum(); E = np.full(n, np.nan)
    if n == 0: return E
    loss = np.asarray(loss, float).reshape(len(loss), -1); start = np.cumsum(length) - length; C = loss.shape[1]
    fin = np.isfinite(loss); sm = np.add.reduceat(np.where(fin, loss, 0.0), start, 0); cn = np.add.reduceat(fin.astype(float), start, 0)
    fill = np.where(cn > 0, sm / np.maximum(cn, 1), 0.5); mol = np.repeat(np.arange(n), length)
    loss = np.clip(np.where(fin, loss, fill[mol]), 1e-9, 1 - 1e-9)
    take = np.arange(n) % step == 0
    for L in np.unique(length[take]):
        ids = np.nonzero(take & (length == L))[0]; L = int(L); per = max(1, EXACT_CHUNK // max(C, 1))
        for a in range(0, len(ids), per):
            b = ids[a:a + per]; idx = start[b][:, None] + np.arange(L)
            Q = loss[idx].transpose(0, 2, 1).reshape(len(b) * C, L); Pq, Sq = counter_walk(Q)
            Pq, Sq = Pq.reshape(len(b), C) @ s, Sq.reshape(len(b), C) @ s
            with np.errstate(invalid="ignore", divide="ignore"): E[b] = np.where(Pq > 0, Sq / Pq, np.nan)
    return E

def exact_sums(mols, E, key, nK, step=1, r=None):
    """Per key (pixel) the counter's sums on the qualifying molecules: obs (isolated losses) and ch (chances = interior calls) on every
    molecule; on the molecules carrying an expectation: chS, eS, and the pieces of the counting variance of any pooled ratio (oo, oe, ee =
    sum w iso^2, w iso E, w E^2) and of the expectation's sampling error when the step is above 1 (e2, ec2, c2 = sum w^2 E^2, w^2 E c, w^2 c^2)."""
    w = np.asarray(mols["w"], float); iso = np.asarray(mols["iso"], float); c = np.asarray(mols["length"], float) - 2; k = np.asarray(key, np.int64)
    if r is not None: w = w * np.clip(np.nan_to_num(np.asarray(r, float), nan=1.0), 0.0, 1.0)   # read by origin: each molecule at its weight of coming from a called cell
    ok = (k >= 0) & (k < nK); s = ok & np.isfinite(E); Ez = np.where(s, E, 0.0); kk = np.where(ok, k, 0); B = lambda v, m: np.bincount(kk[m], v[m], nK)
    return dict(step=int(step), obs=B(w * iso, ok), ch=B(w * c, ok), molecules=B(w, ok), chS=B(w * c, s), eS=B(w * Ez, s), moleculesS=B(w, s),
                oo=B(w * iso * iso, s), oe=B(w * iso * Ez, s), ee=B(w * Ez * Ez, s), e2=B(w * w * Ez * Ez, s), ec2=B(w * w * Ez * c, s), c2=B(w * w * c * c, s))

def exact_ratio(S, m=None, conv=None):
    """The pooled ratio observed / exact expected over the keys m (all keys when None), with its counting standard error. The observed rate
    is read on every molecule (obs / ch), the expected rate on the molecules carrying the expectation (eS / chS; every molecule when
    step 1). Counting variance: sum w (iso - R E)^2 on the molecules with an expectation, scaled to all. With a step k > 1 the
    expectation's sampling error (the ratio estimator's, (1 - 1/k) sum w^2 (E - r c)^2 / chS^2) is added in quadrature.
    conv: the laboratory's MEASURED non-conversion rate c (non-CpG, spike-in or plastid; never island marks). A lost call reads as held with
    probability c, so the observed isolated losses are (1 - c) of the true; they are divided by (1 - c) when c is measured (2026-12-25, planted
    check W_DOMAINS). With no measured c nothing is changed and conv_correction is 1.
    Returns dict(obs, exp, ch, rate_obs, rate_exp, raw, raw_se, molecules, molecules_with_expectation, step, conv_correction), or None when nothing is expected."""
    g = lambda k: float(np.asarray(S[k])[m].sum()) if m is not None else float(np.asarray(S[k]).sum())
    obs, ch, chS, eS = g("obs"), g("ch"), g("chS"), g("eS")
    if ch <= 0 or chS <= 0 or eS <= 0: return None
    ro, re = obs / ch, eS / chS; R = ro / re; xc = re * ch
    v = max(g("oo") - 2 * R * g("oe") + R * R * g("ee"), 0.0) * (ch / chS)
    rel2 = v / obs ** 2 if obs > 0 else 1.0 / xc
    st = int(S.get("step", 1))
    if chS < ch and st > 1: rel2 += (1 - 1 / st) * max(g("e2") - 2 * re * g("ec2") + re * re * g("c2"), 0.0) / chS ** 2 / re ** 2
    kc = 1.0 / (1.0 - float(conv)) if isinstance(conv, (int, float)) and conv == conv and 0.0 <= conv < 0.5 else 1.0   # measured non-conversion only
    obs, ro, R = obs * kc, ro * kc, R * kc
    return dict(obs=obs, exp=xc, ch=ch, rate_obs=ro, rate_exp=re, raw=R, raw_se=R * float(np.sqrt(rel2)), molecules=g("molecules"),
                molecules_with_expectation=g("moleculesS"), step=st, conv_correction=kc)

MIN_OPP = 200            # a unit's hold layers are drawn at >= 200 held-error opportunities (as stage_q2_globe)
PILEUP_X = 10            # edit 218: a unit read deeper than 10 x the sample's median calls per unit is a depth pile-up (repeats), left out of pooled hold
def dilution_calibrate(x, N):
    """K14, depth dilution (calibration Part M; F671, F675; the field's regression calibration, Fuller 1987): a unit's counted neighbourhood
    looseness x = loose / N molecules in its window carries counting noise var = x (1 - x) / N, which shrinks every slope fitted on x toward zero
    at low depth. Reliability lambda = 1 - mean(var) / var(x) over the units read; each x is replaced by its expected true value given the count,
    mean(x) + lambda (x - mean(x)). Derived from the sample's own counts; nothing fitted. Returns (x calibrated, lambda)."""
    x = np.asarray(x, float); N = np.asarray(N, float); ok = np.isfinite(x) & (N > 0)
    if ok.sum() < 20: return x, 1.0
    v = x[ok] * (1 - x[ok]) / N[ok]; vx = float(np.var(x[ok])); lam = float(np.clip(1 - v.mean() / vx, 0.05, 1.0)) if vx > 0 else 1.0
    m = float(x[ok].mean()); return np.where(ok, m + lam * (x - m), x), lam


def pileup_mask(calls):
    """Edit 218. True where a unit's calls exceed PILEUP_X times the median calls over the units read (a depth pile-up). A chain rule, not physics."""
    c = np.asarray(calls, float); r = c[c > 0]
    return c > PILEUP_X * float(np.median(r)) if len(r) else np.zeros(len(c), bool)
MIN_CALLS = 20           # a unit's level layers are drawn at >= 20 calls
LAYERS = [
    ("angle_law", "Angle to the law", "rad", "the angle between the sample's level and the law's expected level, in the sample's own cells"),
    ("alarm_law", "Angle to the law over its floor", "x floor", "the angle to the law divided by the angle counting alone gives at this depth (about 1 when the sample sits on the law)"),
    ("fidelity_law", "Fidelity to the law", "0 to 1", "cos^2 of the angle to the law: 1 is exactly the law's state"),
    ("power_factor", "Power-factor reading", "cos", "cos of the angle to the law (fidelity is its square); 1 is exactly in phase with the law (an analogy to the grid's power factor)"),
    ("angle_law_atlas", "Angle between the law and the atlas", "rad", "the angle between the law's expected point and the atlas's measured level, in the sample's cells: how far the atlas libraries sit from the law"),
    ("angle_atlas", "Angle to the atlas's measured level", "rad", "the angle between the sample's level and the atlas's measured level of the same cells (drift toward another job)"),
    ("hold_vs_law", "Hold against the law", "x law", "isolated losses on the pixel's qualifying molecules (keyed to each molecule's first call) over the counter's exact expectation under the law in the sample's own cells (F702), on the laboratory's term"),
    ("kicks_held", "Energy held per mark", "kT", f"ln((1 - h)/h): what each held mark carries, in thermal kicks (law: ln {LC.G_OVER_F:.2f} = {LC.E_HOLD:.3f})"),
    ("phi", "Share of each ATP kept as hold", "phi", f"kicks held over one ATP's {LC.M:.2f} (law {LC.PHI:.4f} = E_hold/M)"),
    ("coins_per_restore", "Implied ATP equivalents per restore", "ATP eq.", "the push the slow-write rule needs to give the measured hold, in ATP equivalents (law 2)"),
    ("held_lost_balance", "Held-versus-lost balance", "Q", "(1 + lost/held)/3 of the pixel's isolated-loss rate over the laboratory term (the counter's exact read, F702): 1/3 fully held, 2/3 a coin-flip write; BALANCE_OF_EPS"),
    ("held_lost_balance_law", "Held-versus-lost balance, the law's", "Q", f"the same balance of the law's expected rate through the counter at the pixel (BALANCE_OF_EPS of the exact expectation; {LC.Q_CELL:.4f} at the reference point)"),
    ("halves", "Halves agreement over its floor", "x floor", "the angle between the levels of the two halves of the file over their counting floor: the instrument's own check"),
    ("depth", "Calls per unit", "calls", "how deeply the unit was read: sets every floor")]

def unit_map(isl_first, isl_last, block, n):
    """CpG index (1-based) -> unit: islands first, then blocks of `block` consecutive CpGs outside islands."""
    u = np.full(n + 2, -1, np.int64)
    for j, (a, b) in enumerate(zip(isl_first, isl_last)):
        if a > 0 and b >= a: u[a:b + 1] = j
    nI = len(isl_first); idx = np.arange(1, n + 1); free = u[1:n + 1] < 0
    u[1:n + 1] = np.where(free, nI + (idx - 1) // block, u[1:n + 1]); return u

def load_ref(ref_dir=None):
    """The runtime reference: units.npz (island bounds, block size) and the per-unit table (seq_sphere_ref_part*.parquet)."""
    d = ref_dir or REF_DIR; Z = np.load(os.path.join(d, "units.npz"))
    parts = sorted(f for f in os.listdir(d) if f.startswith("seq_sphere_ref_part") and f.endswith(".parquet"))
    T = pd.concat([pd.read_parquet(os.path.join(d, f)) for f in parts]).sort_values("unit").reset_index(drop=True)
    return dict(isl_first=Z["isl_first"], isl_last=Z["isl_last"], block=int(Z["block"][0]), n=int(Z["n_cpg"][0]), table=T,
                cells=sorted({c.split("|")[0] for c in T.columns if c.endswith("|level")}))

def count_pat_units(lines, umap):
    """The held-error counter's molecule rule per unit (see the module text). Returns per-unit arrays."""
    nU = int(umap.max()) + 1; n = len(umap) - 2
    K = ("err", "opp", "gerr", "gopp", "meth_a", "calls_a", "meth_b", "calls_b", "held", "unm", "loose")
    A = {k: np.zeros(nU) for k in K}; buf = {k: [] for k in K}
    def flush():
        for k, b in buf.items():
            if b:
                x = np.array(b, dtype=np.int64).reshape(-1, 2); x = x[(x[:, 0] >= 1) & (x[:, 0] <= n)]
                A[k] += np.bincount(umap[x[:, 0]], x[:, 1], nU); b.clear()
    for k, line in enumerate(lines):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, w = int(p[1]), p[2], int(p[3]); pos = [i + q for q, x in enumerate(pat) if x != "."]; s = [x for x in pat if x != "."]
        if not s: continue
        side = "a" if k % 2 == 0 else "b"
        for q, x in zip(pos, s):
            buf["calls_" + side].extend((q, w))
            if x == "C": buf["meth_" + side].extend((q, w))
        if side == "b" and len(s) >= Q2.QUAL_MIN_CALLS:
            nc = s.count("C")
            if nc >= Q2.QUAL_MIN_METH * len(s):
                buf["held"].extend((pos[0], w))
                for q in range(1, len(s) - 1):
                    buf["opp"].extend((pos[q], w))
                    if s[q] == "T" and s[q - 1] == "C" and s[q + 1] == "C": buf["err"].extend((pos[q], w))
            elif nc <= (1 - Q2.QUAL_MIN_METH) * len(s):
                buf["unm"].extend((pos[0], w))
                for q in range(1, len(s) - 1):
                    buf["gopp"].extend((pos[q], w))
                    if s[q] == "C" and s[q - 1] == "T" and s[q + 1] == "T": buf["gerr"].extend((pos[q], w))
            else: buf["loose"].extend((pos[0], w))
        if len(buf["calls_a"]) > 4_000_000 or len(buf["calls_b"]) > 4_000_000: flush()
    flush(); return A

def _writes_expect(open_lines, umap, ok, minC, thr, ds):
    """Edit 295: per added conversion d, the expected gain errors over opportunities on the sample's own molecules (b side, unmarked class),
    exact over the number j of each molecule's T calls converted: a C between two T's survives with C(t-2, j)/C(t, j), a T between two T's
    becomes one with C(t-3, j-1)/C(t, j), and the molecule stays unmarked while its C count stays within the class bound."""
    from math import comb
    acc = {d: [0.0, 0.0] for d in ds}
    for k, line in enumerate(open_lines()):
        if k % 2 == 0: continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 4: continue
        i, pat, w = int(p[1]), p[2], int(p[3]); pos = [i + q for q, x in enumerate(pat) if x != "."]; sq = [x for x in pat if x != "."]; L = len(sq)
        if L < minC: continue
        nc0 = sq.count("C")
        if nc0 > thr * L: continue
        t = L - nc0; a = b = g = 0
        for q in range(1, L - 1):
            x = pos[q]
            if x < 1 or x >= len(umap) - 1 or not ok[umap[x]]: continue
            g += 1
            if sq[q - 1] == "T" and sq[q + 1] == "T":
                if sq[q] == "C": a += 1
                else: b += 1
        if not g: continue
        for d in ds:
            eg = eo = 0.0
            for j in range(0, t + 1):
                if nc0 + j > thr * L: break
                pj = comb(t, j) * d ** j * (1 - d) ** (t - j) if d > 0 else (1.0 if j == 0 else 0.0)
                if pj == 0.0: continue
                ct = comb(t, j)
                eg += pj * (a * (comb(t - 2, j) / ct if t >= 2 else 0.0) + b * (comb(t - 3, j - 1) / ct if (j >= 1 and t >= 3) else 0.0)); eo += pj * g
                if d == 0: break
            acc[d][0] += w * eg; acc[d][1] += w * eo
    return {d: v[0] / max(v[1], 1e-12) for d, v in acc.items()}

def writes_conversion(open_lines, umap, ref_units, C, q_s, q_ref):
    """Edit 295 (F334): the conversion term to take out of the sample's observed gain rate, moving it to the atlas's conversion q_ref.
    open_lines: returns the sample's molecule lines afresh. None without both rates."""
    if q_s is None or q_ref is None: return None
    u = np.asarray(ref_units); ok = np.zeros(len(C["gopp"]), bool); ok[u[C["gopp"][u] >= MIN_OPP]] = True
    thr = 1 - float(Q2.QUAL_MIN_METH); d = abs(float(q_s) - float(q_ref)) / (1 - float(q_ref))
    if d == 0: return dict(q_sample=q_s, q_ref=q_ref, d=0.0, term=0.0, method="the sample's conversion is the atlas's")
    if q_s > q_ref:
        R = _writes_expect(open_lines, umap, ok, Q2.QUAL_MIN_CALLS, thr, (0.0, d, 2 * d)); r_ref = 3 * R[0.0] - 3 * R[d] + R[2 * d]
        how = "quadratic extrapolation from R(0), R(d), R(2d) to R(-d)"
    else:
        R = _writes_expect(open_lines, umap, ok, Q2.QUAL_MIN_CALLS, thr, (0.0, d)); r_ref = R[d]; how = "exact R(+d)"
    return dict(q_sample=round(float(q_s), 6), q_ref=round(float(q_ref), 6), d=round(d, 6), R={str(round(k, 6)): round(v, 7) for k, v in R.items()},
                rate_at_ref=round(r_ref, 7), term=round(R[0.0] - r_ref, 7), method=how)


def _theta(b, e):
    return np.arccos(np.clip(np.sqrt(np.clip(b, 0, 1) * np.clip(e, 0, 1)) + np.sqrt(np.clip(1 - b, 0, 1) * np.clip(1 - e, 0, 1)), -1, 1))

_XG = np.logspace(-3, 5, 4000)
_OG = np.asarray(LC.ODDS_OF_PUSH(_XG), float)   # the law module's slow-write rule (IAM-Web eq:ODDS_OF_PUSH), inverted below
def push_for_odds(odds):
    """Invert the slow-write rule held/lost = (x/2)/(1 - (1 - e^-x)/x) (identity with A4's driven passage) for the push x, in kicks."""
    o = np.asarray(odds, float); return np.where(np.isfinite(o) & (o > _OG[0]), np.interp(np.log(np.clip(o, _OG[0], _OG[-1])), np.log(_OG), _XG), np.nan)

COUNT_KEYS = ("err", "opp", "gerr", "gopp", "meth_a", "calls_a", "meth_b", "calls_b", "held", "unm", "loose")
def save_counts(path, C, ref, shares, loose_share, conv=None, sample=""):
    """Edit 207: the sample's per-unit molecule counts on the sphere's units, with its shares and loose share, so the sweep and fit tools
    (sweep_v3, fit_v3) can take its shares again."""
    u = np.arange(len(C["err"]), dtype=np.int64)   # edit 273: every unit the counter counts (592,067), not only the sphere's 237,850
    try: uu = np.asarray(__import__("stage_entropy_law").meter_units(ref["isl_first"], ref["isl_last"]), int)   # decision D12 (Rule 0): the meter islands of atlas v3
    except Exception: uu = np.zeros(0, int)
    np.savez_compressed(path, unit=u, uu_unit=uu, **{"uu_" + k: C[k][uu].astype(np.float32) for k in ("meth_a", "calls_a", "meth_b", "calls_b")},
                        **{k: C[k][u].astype(np.float32) for k in COUNT_KEYS},
                        meta=np.array(json.dumps(dict(shares=shares, loose_share=loose_share, conv=conv, sample=sample))))
def load_counts(path, ref):
    """The saved counts, laid back onto unit indexes as count_pat_units returns them; and the saved shares, loose share, conversion."""
    Z = np.load(path, allow_pickle=False); u = Z["unit"]; n = int(max(u.max(), ref["table"]["unit"].max())) + 1
    C = {}
    for k in COUNT_KEYS: a = np.zeros(n); a[u] = Z[k]; C[k] = a
    return C, json.loads(str(Z["meta"]))
SWEEP_KEYS = {"ATLAS_TERM_LAW": "the laboratory term (the law module's calibration input; every v3 reading reads it at run time through EPS_LAB and A_CONTROL_FREE)",
              "share": "one cell's share (with cell=...; the other cells keep their proportions, renormalised)"}
import contextlib
@contextlib.contextmanager
def law_input(key, value):
    """One run-time input of the v3 reading set for the duration of one reading and restored after: the law module's calibration input
    ATLAS_TERM_LAW. Derived constants are never varied (they follow from M); varying one ATP or the temperature needs the atlas's law layers rebuilt."""
    if key != "ATLAS_TERM_LAW": raise ValueError(f"{key!r} is not a run-time law input of the v3 reading; keys: {sorted(SWEEP_KEYS)}")
    old = LC.ATLAS_TERM_LAW; LC.ATLAS_TERM_LAW = float(value)
    try: yield
    finally: LC.ATLAS_TERM_LAW = old

def _shares_with(shares, cell, v):
    """The sample's shares with `cell` at share v and the other cells scaled to 1 - v in their own proportions."""
    s = {c: float(x) for c, x in (shares or {}).items() if x and x > 0}; k = next((c for c in s if _norm(c) == _norm(cell)), cell)
    rest = {c: x for c, x in s.items() if c != k}; t = sum(rest.values())
    out = {c: (1.0 - float(v)) * x / t for c, x in rest.items()} if t > 0 else {}
    out[k] = float(v); return out

def sweep_v3(Ccpg, umap, shares, key, values, mols=None, cell=None, r=None, C=None):
    """F08 (development): the v3 reading (expect_v3, reading_v3) at each value of one run-time input; every whole-sample and per-job summary at
    each value. key: 'ATLAS_TERM_LAW' (the laboratory term) or 'share' (with cell). Ccpg: the sample's per-CpG counts (count_pat_cpg); mols: its
    qualifying molecules (held_molecules), for the exact expectation. Nothing is fitted; the law module's input is restored after each value."""
    if key not in SWEEP_KEYS: raise ValueError(f"{key!r} is not a run-time input of the v3 reading; keys: {sorted(SWEEP_KEYS)}")
    if key == "share" and not cell: raise ValueError("key 'share' needs cell=...")
    C = to_units(Ccpg, umap) if C is None else C; out = []
    for v in values:
        if key == "share":
            X = expect_v3(Ccpg, umap, _shares_with(shares, cell, v), r=r, mols=mols); rec, _ = reading_v3(C, X)
        else:
            with law_input(key, v): X = expect_v3(Ccpg, umap, shares, r=r, mols=mols); rec, _ = reading_v3(C, X)
        out.append(dict(value=float(v), status=rec.get("status"), whole=rec.get("whole") or {}, jobs=rec.get("jobs") or {}))
    return out

def fit_v3(Ccpg, umap, shares, key, lo, hi, n=21, mols=None, cell=None, r=None, target="alarm_law", C=None):
    """F08 (development): the value of one run-time input that brings the sample closest to the law: `target` (default the alarm, the angle over
    its counting floor) at its minimum over a grid of n values from lo to hi, for the whole sample and for each job. Returns the curve and the best
    value for each, with at_edge when the minimum sits on the grid's edge."""
    vals = list(np.linspace(float(lo), float(hi), int(n)))
    S = sweep_v3(Ccpg, umap, shares, key, vals, mols=mols, cell=cell, r=r, C=C)
    def best(get):
        y = np.array([get(x) if get(x) is not None else np.nan for x in S], float)
        if not np.isfinite(y).any(): return None
        i = int(np.nanargmin(y)); return dict(value=round(vals[i], 6), **{target: round(float(y[i]), 5)}, at_edge=i in (0, len(vals) - 1))
    jobs = sorted({j for x in S for j in x["jobs"]})
    return dict(key=key, cell=cell, target=target, values=[round(v, 6) for v in vals], about=SWEEP_KEYS[key],
                whole=best(lambda x: x["whole"].get(target)), jobs={j: best(lambda x, j=j: (x["jobs"].get(j) or {}).get(target)) for j in jobs},
                curve=[dict(value=round(x["value"], 6), whole=x["whole"].get(target)) for x in S])

# ---- edit 208: the Law Sphere as a page (the website's globe viewer, one layer per output, each a coded difference from its reference value)
TEX_H, TEX_W = 128, 256
BLOCK_UNITS, BLOCK_BOOT = 500, 200   # genome blocks for the whole-sample SEs: 500 contiguous units (about 2-3 Mb), 200 draws (2026-12-15)

GROUPS = [("Against the law", ["alarm_law", "angle_law", "fidelity_law", "power_factor"]),
          ("Hold (the record)", ["hold_vs_law", "kicks_held", "phi", "coins_per_restore", "held_lost_balance", "held_lost_balance_law"]),
          ("The atlas and the law", ["angle_law_atlas", "angle_atlas"]),
          ("Instrument", ["halves", "depth"])]
LAW_VALUE = dict(alarm_law=1.0, hold_vs_law=1.0, halves=1.0, kicks_held=LC.E_HOLD, phi=LC.PHI, coins_per_restore=2.0,
                 held_lost_balance=LC.Q_CELL, angle_law_atlas=0.0)

def departure(key, Lay):
    """Each unit's departure from its reference value: the law's value where there is one; for the angles, from the angle counting alone gives
    (angle / alarm); for depth, from the sample's own median (no law value; said in the layer's note)."""
    v = np.asarray(Lay[key], float)
    if key in LAW_VALUE: return v - LAW_VALUE[key], "the law's value " + f"{LAW_VALUE[key]:g}"
    fl = np.asarray(Lay["angle_law"], float) / np.asarray(Lay["alarm_law"], float)
    if key in ("angle_law", "angle_atlas"): return v - fl, "the angle counting alone gives"
    if key == "fidelity_law": return v - np.cos(fl) ** 2, "the fidelity counting alone allows"
    if key == "power_factor": return v - np.cos(fl), "the power-factor reading counting alone allows"
    if key == "depth": lv = np.log10(np.where(v > 0, v, np.nan)); return lv - np.nanmedian(lv), "the sample's own median depth (log10 calls)"
    return v - np.nanmedian(v), "the sample's own median"
def texture(X, v, H=TEX_H, W=TEX_W):
    """The mean of each unit's value in every cell of an equirectangular grid; direction (cos lat cos lon, sin lat, cos lat sin lon), as
    info_sphere_viewer.territories. NaN where no unit with a value falls."""
    X = np.asarray(X, float); ok = np.isfinite(v)
    lat = np.arcsin(np.clip(X[:, 1], -1, 1)); lon = np.arctan2(X[:, 2], X[:, 0])
    r = np.clip(((0.5 - lat / np.pi) * H).astype(int), 0, H - 1); c = np.clip(((lon + np.pi) / (2 * np.pi) * W).astype(int), 0, W - 1); k = r * W + c
    s = np.bincount(k[ok], v[ok], H * W); n = np.bincount(k[ok], minlength=H * W)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(H, W)
def spec(rec, Lay, positions, sample=""):
    """A globe_viewer spec: one group per family of outputs, one 'diff' layer per output (0 no unit; 1..255 = -0.5..+0.5 x scale)."""
    import io, base64
    from PIL import Image
    pu, X = positions["unit"], positions["X"]; order = {int(u): i for i, u in enumerate(rec.get("_units", []))}
    names = {k: (n, un, ab) for k, n, un, ab in LAYERS}; groups = []
    for gname, keys in GROUPS:
        layers = []
        for key in keys:
            if key not in Lay: continue
            d, against = departure(key, Lay); vv = np.full(len(pu), np.nan)
            idx = np.array([order.get(int(u), -1) for u in pu]); m = idx >= 0; vv[m] = d[idx[m]]
            T = texture(X, vv); fin = np.abs(T[np.isfinite(T)])
            if not len(fin): continue
            sc = float(max(2 * np.quantile(fin, 0.95), 1e-6)); code = np.where(np.isfinite(T), np.clip(np.round(128 + 254 * T / sc), 1, 255), 0).astype(np.uint8)
            b = io.BytesIO(); Image.fromarray(code, "L").save(b, "PNG", optimize=True)
            above = [round(float((fin > t * sc / 100).mean()), 4) for t in range(51)]
            n_, un, ab = names[key]
            layers.append(dict(kind="diff", name=n_, src="data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), scale=round(sc, 6), above=above, start=0,
                               note=f"{ab}. Colour: the departure from {against} ({un}); the slider hides departures smaller than the chosen size.",
                               share_text="of the sphere's measured cells depart by more than this"))
        if layers: groups.append(dict(name=gname, layers=layers))
    return dict(id="law_sphere", name=f"{sample}: IAM's Law Sphere".strip(": "), groups=groups,
                about=("IAM's Law Sphere (development). Each point of the sphere is a pixel of Atlas_IAMCell v3 (a CpG island, or 50 consecutive CpGs "
                       "outside islands). Each layer shows, for this sample, how far each pixel departs from IAM's Law: the law's expected point in the "
                       "sample's own cell shares. Departures are read from the sample's own molecules; where a point sits on the sphere is drawing layout only."))



# ===== Wiring edit 2026-12-09 (register ### WIRE-SPHERE plan): the sample counted PER CpG; the law's expected point from the IAMCell atlas v3
# (law_level, cls, m, n, sites) in the sample's own shares, per CpG; every pixel (island or block of 50) an exact sum of its CpGs. =====
def count_pat_cpg(lines, n_cpg):
    """The held-error counter's molecule rule (count_pat_units) on the identity map: one unit per CpG index (1-based). Arrays of length n_cpg + 2."""
    ident = np.arange(n_cpg + 2, dtype=np.int64); return count_pat_units(lines, ident)

def to_units(Ccpg, umap):
    """Per-CpG counts summed into the sphere's pixels: identical to counting on the pixels directly (a sum is a sum)."""
    n = len(umap) - 2; nU = int(umap.max()) + 1; u = umap[1:n + 1]
    return {k: np.bincount(u, weights=np.asarray(v, np.float64)[1:n + 1], minlength=nU) for k, v in Ccpg.items()}

def _norm(c):
    import re as _re; return _re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip()

def match_cells(shares, cells):
    """The sample's shares (Deconvolver names) on the atlas's columns, by name with case and punctuation ignored. Returns ({column: share}, unmatched)."""
    by = {_norm(c): c for c in cells}; out, miss = {}, []
    for c, v in (shares or {}).items():
        k = by.get(_norm(c))
        if k is None: miss.append(c)
        elif v and v > 0: out[k] = out.get(k, 0.0) + float(v)
    t = sum(out.values()); return ({c: v / t for c, v in out.items()} if t > 0 else {}), miss

ECELL_MAX = 40   # cells whose own expected columns are kept (2026-12-14)

def expect_v3(Ccpg, umap, shares, r=None, mols=None):
    """The law's expected point per pixel from the atlas v3, in the sample's own shares s_c:
       e_i = sum_c s_c law_level_c,i (a CpG where a share cell has no law level is left out); a_i = sum_c s_c m_c,i / n_c,i (the atlas's measured point);
       eps_i = sum_c s_c [cls_c,i = held] (1 - law_level_c,i) / sum_c s_c [cls_c,i = held] (the law's held error where the mixture holds).
       Pixel values are sums over the pixel's CpGs weighted by the sample's own calls (e, a) and held-error opportunities (eps); the pixel's job is
       the territory most of its CpGs carry.
       mols (held_molecules, F702): X["exact"] per pixel, the held-error counter's observed isolated losses and their EXACT expectation on the
       sample's own qualifying molecules (expect_molecules: each share cell with share >= EXACT_MIN_SHARE at its per-call level, held 1 - q with
       q = eps and NO laboratory term, bare and loose the law level; conditioned on qualifying; mixed by share x P(qualify | cell)),
       each molecule keyed to the pixel of its first call as the counter keys it."""
    import stage_iamcell_atlas as V3
    r = V3.root(r)
    if r is None: return None
    cells = V3.cells(r); s, miss = match_cells(shares, cells)
    if not s: return dict(status="NOT_RUN", reason="no share cell is a column of the atlas v3", unmatched=miss)
    cols = sorted(s); w = np.array([s[c] for c in cols])
    nU = int(umap.max()) + 1; Z = lambda: np.zeros(nU)
    Wc, Ec, Ac, Wo, Ho, Wn = Z(), Z(), Z(), Z(), Z(), Z(); TK = 32; Tc = np.zeros(nU * TK)
    keepE = len(cols) <= ECELL_MAX; Ecell = np.zeros((nU, len(cols)), np.float32) if keepE else None   # 2026-12-14: each cell's own expected column (the Sphere's with-and-without witness)
    Cu = np.full(nU, -1, np.int64)   # Sphere-Globe wiring 2026-12-10: each pixel's chromosome (index into X['chromosomes']), layout for the Globe
    calls_all = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); opp_all = np.asarray(Ccpg["opp"], float)
    chroms = sorted({f.split("/")[-1][len("law_level_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/law_level/")})
    ex_cols = [c for c in cols if s[c] >= EXACT_MIN_SHARE]; jx = [cols.index(c) for c in ex_cols]   # F702: the cells the exact expectation mixes
    if mols is not None:
        Mlen = np.asarray(mols["length"], np.int64); Mst = np.cumsum(Mlen) - Mlen; Mfirst = np.asarray(mols["first"], np.int64); Mpos = np.asarray(mols["pos"], np.int64)
        Eexact = np.full(len(Mlen), np.nan); xstep = exact_step(len(Mlen)); Hall = np.zeros(len(Mlen))   # 2026-12-13: held-only molecules (every call held by every exact cell)
        Lmix = np.full(len(Mlen), np.nan); Mlost = np.asarray(mols["lost"], np.float64)   # read by origin (2026-12-12): each molecule's log-likelihood under the called cells   # every molecule, or every k-th for very deep libraries (EXACT_MAX_MOLECULES)
    for ch in chroms:
        L = V3.layer("law_level", ch, cols, r=r); K = V3.layer("cls", ch, cols, r=r); Mm = V3.layer("m", ch, cols, r=r); Nn = V3.layer("n", ch, cols, r=r)
        S = V3.layer("sites", ch, ["territory"], r=r)
        i = L["cpg"].to_numpy(np.int64); ok_i = (i >= 1) & (i < len(umap) - 1)
        lv = L[cols].to_numpy(np.float64); cl = K[cols].to_numpy(np.int64); mm = Mm[cols].to_numpy(np.float64); nn = Nn[cols].to_numpy(np.float64)
        # WIRE-SPHERE amendment 1: the atlas layer holds 1 - eps at held CpGs (eps = the book's isolated-loss rate); the expected LEVEL there is
        # 1 - q with q = eps (loss_of_eps, the chain's conversion); the held error itself (ep below) stays eps
        hl = (cl == 1) & np.isfinite(lv)
        # amendment 2: the laboratory's term enters where it is measured (held molecules): per-call loss q from q = T eps
        lvq = lv.copy(); lvq[hl] = 1 - loss_of_eps(LC.EPS_LAB(1 - lv[hl]))
        e = lvq @ w; okE = np.isfinite(lvq).all(1) & ok_i
        with np.errstate(invalid="ignore", divide="ignore"): lvm = np.where(nn > 0, mm / nn, np.nan)
        a = lvm @ w; okA = np.isfinite(lvm).all(1) & ok_i
        hw = (cl == 1) @ w
        with np.errstate(invalid="ignore", divide="ignore"): ep = np.where(hw > 0, (((cl == 1) * (1 - np.nan_to_num(lv, nan=1.0))) @ w) / hw, np.nan)
        okH = (hw > 0) & np.isfinite(ep) & ok_i
        u = umap[np.clip(i, 0, len(umap) - 1)]; c = calls_all[np.clip(i, 0, len(calls_all) - 1)]; o = opp_all[np.clip(i, 0, len(opp_all) - 1)]
        Wc += np.bincount(u[okE], c[okE], nU); Ec += np.bincount(u[okE], (c * e)[okE], nU)
        if keepE:
            for j in range(len(cols)): Ecell[:, j] += np.bincount(u[okE], (c * lvq[:, j])[okE], nU).astype(np.float32)
        Wn += np.bincount(u[okA], c[okA], nU); Ac += np.bincount(u[okA], (c * a)[okA], nU)
        Wo += np.bincount(u[okH], o[okH], nU); Ho += np.bincount(u[okH], (o * ep)[okH], nU)
        t = np.clip(S["territory"].to_numpy(np.int64), 0, TK - 1); Tc += np.bincount((u * TK + t)[ok_i], minlength=nU * TK)
        if mols is not None and jx and len(i):   # F702: the molecules keyed to this chromosome (first call), each call at each exact cell's per-call level
            mi = np.nonzero((Mfirst >= i.min()) & (Mfirst <= i.max()))[0]
            if len(mi):
                ln = Mlen[mi]; ci = np.repeat(Mst[mi], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
                so = np.argsort(i, kind="stable"); row = so[np.minimum(np.searchsorted(i, Mpos[ci], sorter=so), len(i) - 1)]; hit = i[row] == Mpos[ci]
                lvx = np.where(hit[:, None], lv[row][:, jx], np.nan); hx = hit[:, None] & (cl[row][:, jx] == 1) & np.isfinite(lvx)
                qx = 1 - lvx; qx[hx] = loss_of_eps(LC.EPS_LAB(qx[hx]))   # held: the per-call loss of the law's eps on the laboratory's term (T enters on held calls only, where it is measured)
                Eexact[mi] = expect_molecules(ln, qx, [s[c] for c in ex_cols], step=xstep)
                Hall[mi] = (np.add.reduceat(hx.all(1).astype(np.int64), np.cumsum(ln) - ln) == ln).astype(float)
                qf = np.clip(np.where(np.isfinite(qx), qx, 0.5), 1e-9, 1 - 1e-9); yl = Mlost[ci][:, None]; st_ = np.cumsum(ln) - ln
                LLc = np.add.reduceat(yl * np.log(qf) + (1 - yl) * np.log(1 - qf), st_, 0)
                sw = np.array([s[c] for c in ex_cols], float); sw = sw / sw.sum(); mx = LLc.max(1)
                Lmix[mi] = mx + np.log((np.exp(LLc - mx[:, None]) * sw).sum(1))
        Cu[u[ok_i]] = chroms.index(ch)   # Sphere-Globe wiring 2026-12-10
    with np.errstate(invalid="ignore", divide="ignore"):
        X = dict(e=np.where(Wc > 0, Ec / Wc, np.nan), a=np.where(Wn > 0, Ac / Wn, np.nan), eps=np.where(Wo > 0, Ho / Wo, np.nan),
                 eps_opp=Wo, territory=Tc.reshape(nU, TK).argmax(1), n_cpg_units=Tc.reshape(nU, TK).sum(1), chrom=Cu)
    X.update(status="OK", shares_used={c: round(v, 4) for c, v in s.items()}, unmatched=miss, chromosomes=chroms)
    if keepE:
        with np.errstate(invalid="ignore", divide="ignore"): X["e_cell"] = np.where(Wc[:, None] > 0, Ecell / np.maximum(Wc, 1e-300)[:, None], np.nan).astype(np.float32)
        X["e_cells"] = list(cols); X["e_weights"] = [float(v) for v in w]
    if mols is not None:   # F702: per pixel, the counter's observed and exactly expected isolated losses, each molecule at its first call's pixel
        key = np.where((Mfirst >= 1) & (Mfirst < len(umap) - 1), umap[np.clip(Mfirst, 0, len(umap) - 1)], -1)
        X["origin"] = origin_weights(Lmix, Mlen, np.asarray(mols["w"], float))
        _r0 = X["origin"].pop("r"); X["exact"] = exact_sums(mols, Eexact, key, nU, step=xstep, r=_r0); X["exact_cells"] = {c: round(s[c], 4) for c in ex_cols}
        _rh = Hall if _r0 is None else np.nan_to_num(np.asarray(_r0, float), nan=1.0) * Hall
        X["exact_held"] = exact_sums(mols, Eexact, key, nU, step=xstep, r=_rh)   # the law per site on held calls: the headline hold (register THE HELD-CALL TERM IS 1)
        X["_mol_exact"] = dict(first=Mfirst, E=Eexact, r=_r0, step=xstep, held=Hall)   # MAINT-HELD-ONLY (F748): the held-only flags, read by the maintenance reading   # ENTROPY-EXACT: each molecule's exact expectation for the entropy stage (popped by the one button, never written)
    return X

def reading_v3(C, X, conv=None):
    """One sample on IAM's Law Sphere against the law's expected point from the atlas v3 (expect_v3). C: the sample's counts on the pixels (to_units).
    Layers per pixel: the angle to the law's point and its alarm over the counting floor; the angle to the atlas's measured point; the maintenance
    error rate (held error over the law's held error at that pixel, W1); kicks, phi and ATP equivalents per restore from the observed hold; the halves."""
    import stage_info_sphere as IS
    if X is None: return {"status": "NOT_AVAILABLE", "reason": "atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)"}, None
    _KQ = getattr(LC, "BALANCE_OF_EPS", None)   # F07 (decision 2026-12-11): the held-versus-lost balance, a law-module function, read like for like on the exact read
    if X.get("status") != "OK": return {k: v for k, v in X.items() if not isinstance(v, np.ndarray)}, None
    nU = len(X["e"]); e = X["e"]; a = X["a"]; ex = X["eps"]
    ma, ca, mb, cb = (np.asarray(C[k], float)[:nU] for k in ("meth_a", "calls_a", "meth_b", "calls_b")); calls = ca + cb
    b = np.where(calls > 0, (ma + mb) / np.maximum(calls, 1), np.nan); okL = (calls >= MIN_CALLS) & np.isfinite(e)
    th = np.where(okL, _theta(b, np.nan_to_num(e, nan=0.5)), np.nan); fl = np.sqrt(np.where(okL, IS.counting_floor(calls, np.nan_to_num(e, nan=0.5)), np.nan))
    _kc = 1.0 / (1.0 - float(conv)) if isinstance(conv, (int, float)) and conv == conv and 0.0 <= conv < 0.5 else 1.0   # 2026-12-25: a MEASURED non-conversion rate c hides (1 - c) of the losses; with none, nothing changes
    err, opp = (np.asarray(C[k], float)[:nU] for k in ("err", "opp")); err = err * _kc; okH = (opp >= MIN_OPP) & np.isfinite(ex) & (ex > 0)
    h = np.where(okH, err / np.maximum(opp, 1), np.nan); odds = np.where(okH & (h > 0), (1 - h) / np.maximum(h, 1e-12), np.nan); kicks = np.log(odds)
    ba = np.where(ca > 0, ma / np.maximum(ca, 1), np.nan); bb = np.where(cb > 0, mb / np.maximum(cb, 1), np.nan)
    okHv = (ca >= MIN_CALLS) & (cb >= MIN_CALLS) & np.isfinite(e); hfl = np.sqrt(np.where(okHv, IS.counting_floor(ca, np.nan_to_num(e, nan=0.5)) + IS.counting_floor(cb, np.nan_to_num(e, nan=0.5)), np.nan))
    XS = X.get("exact")   # F702: per pixel, isolated losses on its qualifying molecules over the counter's exact expectation (MIN_OPP chances)
    if XS is not None:
        okX = (XS["ch"] >= MIN_OPP) & (XS["chS"] > 0) & (XS["eS"] > 0)
        ro = np.where(okX, _kc * XS["obs"] / np.maximum(XS["ch"], 1), np.nan); rex = np.where(okX, XS["eS"] / np.maximum(XS["chS"], 1e-300), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"): hvr = ro / rex; hv = LC.A_CONTROL_FREE(ro, rex)
    else: hvr = hv = np.full(nU, np.nan)
    Lay = dict(angle_law=th, alarm_law=th / fl, fidelity_law=np.cos(th) ** 2, power_factor=np.cos(th), angle_atlas=np.where(okL & np.isfinite(a), _theta(b, np.nan_to_num(a, nan=0.5)), np.nan),
               angle_law_atlas=_theta(np.nan_to_num(e, nan=0.5), np.nan_to_num(a, nan=0.5)), hold_vs_law=hv, hold_vs_law_raw=hvr, kicks_held=kicks, phi=LC.PHI_OF_ODDS(odds),
               coins_per_restore=LC.COINS_OF_PUSH(push_for_odds(odds)), halves=np.where(okHv, _theta(ba, bb) / hfl, np.nan), depth=calls)
    pile = pileup_mask(calls)
    if _KQ is not None and XS is not None:   # F07 (decision 2026-12-11): per pixel, observed isolated-loss rate over the laboratory term, and the law's through the counter
        with np.errstate(invalid="ignore", divide="ignore"): Lay["held_lost_balance"] = np.where(okX, _KQ(LC.A_CONTROL_FREE(ro, 1.0)), np.nan); Lay["held_lost_balance_law"] = np.where(okX, _KQ(rex), np.nan)
    def summ(m):
        r = dict(units=int(m.sum()))
        t2, f2 = th[m & okL], fl[m & okL]
        if len(t2):
            r.update(angle_law_rms=round(float(np.sqrt(np.nanmean(t2 ** 2))), 5), floor_rms=round(float(np.sqrt(np.nanmean(f2 ** 2))), 5),
                     alarm_law=round(float(np.sqrt(np.nanmean(t2 ** 2)) / np.sqrt(np.nanmean(f2 ** 2))), 3), fidelity_law=round(float(np.cos(np.sqrt(np.nanmean(t2 ** 2))) ** 2), 5))
            r["power_factor"] = round(float(np.cos(r["angle_law_rms"])), 5)
        mh = m & ~pile & (opp > 0) & np.isfinite(ex)
        if mh.any():   # the observed hold (the counter's own rate at the pixels' interior CpGs): kicks, phi, ATP equivalents per restore
            hp = float(err[mh].sum() / max(opp[mh].sum(), 1)); od = (1 - hp) / max(hp, 1e-12)
            r.update(held_err=round(hp, 6), kicks_held=round(float(np.log(od)), 4), phi=round(float(LC.PHI_OF_ODDS(od)), 5),
                     coins_per_restore=round(float(LC.COINS_OF_PUSH(push_for_odds(od))), 4), held_opp=int(opp[mh].sum()))
        rx = exact_ratio(XS, m & ~pile, conv=conv) if XS is not None else None   # F702: the maintenance error rate, observed over the counter's exact expectation
        XSH = X.get("exact_held"); rxh = exact_ratio(XSH, m & ~pile, conv=conv) if XSH is not None else None   # 2026-12-13: on held-only molecules
        if rx is not None:
            r.update(hold_vs_law_all_molecules=round(float(rx["raw"]), 4), hold_vs_law_all_molecules_se=round(float(rx["raw_se"]), 4),
                     hold_vs_law_basis=("held-only molecules (every call held by every cell in the exact expectation), where the law applies per site" if rxh is not None else
                                        "all qualifying molecules (no held-only molecule carried an expectation); depends on the non-held calls' model"),
                     held_only_molecules=None if rxh is None else round(float(rxh["molecules"]), 1))
        if rxh is not None: rx = rxh
        if rx is not None:
            r.update(hold_vs_law=round(float(rx["raw"]), 4), hold_vs_law_se=round(float(rx["raw_se"]), 4),
                     hold_vs_law_raw=round(rx["raw"], 4), lab_term=LC.ATLAS_TERM_LAW, held_losses_counted=round(rx["obs"], 3), held_losses_expected=round(rx["exp"], 3),
                     held_chances=round(rx["ch"], 1), held_molecules=round(rx["molecules"], 1), expectation_molecules=round(rx["molecules_with_expectation"], 1), expectation_step=rx["step"])
            if isinstance(X.get("origin"), dict): r["origin"] = X["origin"]   # read by origin: the unnamed share and molecules set apart
        elif XS is None: r["hold_vs_law_status"] = "not read: the counter's exact expectation needs the sample's qualifying molecules (held_molecules)"
        mv = m & okHv & ~pile
        if mv.any(): r.update(halves=round(float(np.sqrt(np.nanmean(_theta(ba[mv], bb[mv]) ** 2)) / np.sqrt(np.nanmean(hfl[mv] ** 2))), 3), halves_units=int(mv.sum()))
        # Sphere-Globe wiring 2026-12-10 (F06): the angle to the atlas v3's counted level and the angle between the law and the atlas, rms over the pixels read
        ta = Lay["angle_atlas"][m & okL]; ta = ta[np.isfinite(ta)]
        if len(ta): r["angle_atlas_rms"] = round(float(np.sqrt(np.mean(ta ** 2))), 5)
        tl = Lay["angle_law_atlas"][m & okL & np.isfinite(a)]
        if len(tl): r["angle_law_atlas_rms"] = round(float(np.sqrt(np.mean(tl ** 2))), 5)
        if _KQ is not None and rx is not None:   # F07 (decision 2026-12-11; the undefined name of the 12-10 wiring removed): observed and law's balance on the same molecules
            _ro = float(LC.A_CONTROL_FREE(rx["rate_obs"], 1.0)); _dq = (1.0 / 3.0) / (1.0 - _ro) ** 2
            r.update(held_lost_balance=round(float(_KQ(_ro)), 5), held_lost_balance_law=round(float(_KQ(rx["rate_exp"])), 5),
                     held_lost_balance_se=round(float(_dq * _ro * rx["raw_se"] / max(rx["raw"], 1e-12)), 6))
        r.update(pileup_units=int((m & pile).sum())); return r
    def block_se(m, r, nb=BLOCK_BOOT, size=BLOCK_UNITS, seed=0):
        """SE of the whole-sample readings by genome blocks (2026-12-15): units lie in genome order, so runs of `size` contiguous units are
        genome blocks; the blocks are resampled with replacement (nb draws) and each reading is recomputed from the blocks' own subtotals, exactly
        as summ computes it from the units. Adds <reading>_se for every reading summ gives that has no SE of its own."""
        blk = np.arange(nU) // size; nB = int(blk.max()) + 1 if nU else 0
        if nB < 20: r["block_se"] = dict(status="NOT_ASSESSABLE", reason=f"{nB} genome blocks of {size} units; at least 20 are needed"); return r
        q = m & okL; mh = m & ~pile & (opp > 0) & np.isfinite(ex); mv = m & okHv & ~pile
        ta_ok = m & okL & np.isfinite(Lay["angle_atlas"]); tl_ok = m & okL & np.isfinite(a)
        bs = lambda v, mm: np.bincount(blk[mm], weights=np.asarray(v, float)[mm], minlength=nB)
        S = dict(t2=bs(th ** 2, q), f2=bs(fl ** 2, q), nq=bs(np.ones(nU), q), err=bs(err, mh), opp=bs(opp, mh),
                 hv=bs(np.nan_to_num(_theta(ba, bb)) ** 2, mv), hf=bs(np.nan_to_num(hfl) ** 2, mv), nv=bs(np.ones(nU), mv),
                 ta=bs(np.nan_to_num(Lay["angle_atlas"]) ** 2, ta_ok), nta=bs(np.ones(nU), ta_ok), tl=bs(np.nan_to_num(Lay["angle_law_atlas"]) ** 2, tl_ok), ntl=bs(np.ones(nU), tl_ok))
        rng = np.random.default_rng(seed); W = rng.multinomial(nB, np.full(nB, 1.0 / nB), size=nb).astype(float)   # nb x nB block counts
        T = {k: W @ v for k, v in S.items()}
        with np.errstate(invalid="ignore", divide="ignore"):
            ang = np.sqrt(T["t2"] / T["nq"]); flr = np.sqrt(T["f2"] / T["nq"]); hp = T["err"] / T["opp"]; od = (1 - hp) / hp
            D = dict(angle_law_rms=ang, floor_rms=flr, alarm_law=ang / flr, fidelity_law=np.cos(ang) ** 2, power_factor=np.cos(ang), held_err=hp, kicks_held=np.log(od),
                     phi=LC.PHI_OF_ODDS(od), coins_per_restore=LC.COINS_OF_PUSH(push_for_odds(od)), halves=np.sqrt(T["hv"] / T["nv"]) / np.sqrt(T["hf"] / T["nv"]),
                     angle_atlas_rms=np.sqrt(T["ta"] / T["nta"]), angle_law_atlas_rms=np.sqrt(T["tl"] / T["ntl"]))
        # the hold readings are counts: their SE is derived from the sample's own counts (F620's rule), the held error's binomial error on its
        # chances widened by the run's copy overdispersion (the read halves' agreement squared, K24), carried through the law's own functions
        hp0, n0 = r.get("held_err"), float(opp[mh].sum())
        if hp0 and 0 < hp0 < 1 and n0 > 0:
            phc = max(1.0, float(r.get("halves") or 1.0) ** 2)
            se_h = float(np.sqrt(hp0 * (1 - hp0) / n0 * phc)); od0 = (1 - hp0) / hp0
            dh = max(se_h * 1e-3, 1e-12)
            _d = lambda f: abs(float(f(hp0 + dh)) - float(f(hp0 - dh))) / (2 * dh) * se_h   # first-order propagation through the law module's own function
            r.update(held_err_se=float(f"{se_h:.3g}"), kicks_held_se=float(f"{_d(LC.E_OF_EPS):.3g}"), phi_se=float(f"{_d(lambda h: LC.PHI_OF_ODDS((1 - h) / h)):.3g}"),
                     coins_per_restore_se=float(f"{_d(lambda h: LC.COINS_OF_PUSH(push_for_odds((1 - h) / h))):.3g}"), hold_se_basis=f"counting: binomial on {int(n0):,} held chances x copy overdispersion {phc:.2f} (read halves), through the law's functions")
        for k, v in D.items():
            if k in ("held_err", "kicks_held", "phi", "coins_per_restore", "floor_rms"): continue   # counts (above) and the counting floor (an expectation from the depth)
            if k in r and (k + "_se") not in r:
                v = np.asarray(v, float); v = v[np.isfinite(v)]
                if len(v) >= nb // 2: r[k + "_se"] = float(f"{np.std(v, ddof=1):.3g}")
        r["block_se"] = dict(status="OK", blocks=nB, units_per_block=size, draws=nb, method="the genome-wide sums (angles, alarm, fidelity, power factor, halves): genome blocks of contiguous units resampled with replacement, each recomputed from the blocks' subtotals; the hold readings by counting")
        return r
    terr = np.asarray(X["territory"]); live = X["n_cpg_units"] > 0
    jobs = {f"territory_{int(t)}": summ(live & (terr == t)) for t in sorted(set(terr[live].tolist()))}
    rec = dict(stage="IAM's Law Sphere on the IAMCell atlas v3 (per CpG, summed into pixels)", status="OK", atlas="Atlas_IAMCell v3 (10.5281/zenodo.25001829)",
               shares_used=X["shares_used"], unmatched_cells=X["unmatched"], exact_cells=X.get("exact_cells"), chromosomes=len(X["chromosomes"]), whole=block_se(live, summ(live)), jobs=jobs,
               layers=[dict(key=k, name=nm_, unit=un, about=ab) for k, nm_, un, ab in LAYERS if k in Lay],
               law=dict(M=round(LC.M, 5), eps_law=round(LC.EPS_LAW, 6), E_hold=round(LC.E_HOLD, 4), floor=LC.FLOOR))
    if _KQ is None: rec["held_lost_balance"] = dict(status="NOT_RUN", reason="the law module has no BALANCE_OF_EPS (the held-versus-lost balance of a held error); never typed in the chain")
    elif XS is None: rec["held_lost_balance"] = dict(status="NOT_RUN", reason="read only on the counter's exact expectation (the sample's qualifying molecules); not read here")
    rec["_units"] = np.arange(nU).tolist(); return rec, Lay
