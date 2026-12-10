"""IAM's Law Sphere (sequencing; development, DEV-SPHERE-01). The information sphere of the IAM Sequencing Atlas, read against IAM's Law.

The sphere's points are the atlas's own units: each UCSC hg19 CpG island is one unit, and outside islands each block of 50 consecutive CpGs is
one; a unit has a place when its levels across the 58 healthy types vary beyond its own person-to-person and counting noise. Its job
(territory) is the family of the type where it departs most from its own level. The runtime reference (Runtime Matrices/Seq_Atlas/law_sphere)
carries, per unit and type, the pooled level and the share of the unit's CpGs that the type holds.

A sample is read from its molecules by IAM-A's own rule (stage_q2_globe.count_pat_regions; stage_q2_selfref quality floor: a molecule of at
least 6 calls is held when at least 80 % of them are methylated, unmarked when at most 20 %, otherwise loose; a held error is an interior T
between two C's on a held molecule, a gain an interior C between two T's on an unmarked molecule; even lines give the levels, odd lines the
molecule classes, so no molecule is used twice). The law's expected point at each unit is built in the sample's own cell shares (the
Deconvolver): held CpGs at 1 - p, where p is IAM-A's own predicted held error (the self-reference line from the sample's loose share), unmarked
CpGs at the law's stray level 1/(1 + D) less the eraser's clean-up, plus the meter. Every layer is per unit and per job, each judged against its
own counting floor (stage_info_sphere.counting_floor, edit 198)."""
import os, json, math, numpy as np, pandas as pd
import stage_q2_selfref as Q2

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "Runtime Matrices", "Seq_Atlas", "law_sphere")
import stage_law_constants as LC   # IAM's Law from M (generated from IAM's derivation record; CHAINAUDIT 2026-12-06)
EPS_LAW = LC.EPS_LAW     # the law's held error per site: from M and the two-coin push (driven passage, w = 2M)
M_COIN = LC.M            # kicks per ATP coin: dG_ATP / (N_A k_B T)
PUSH_LAW = LC.W          # two coins per restore
D_SELECT = 60            # the writer's selection (A15): stray rate 1/(1 + D)
ERASER_CLEAN = 0.18      # share of strays the eraser cleans (TET2 + TET3)
CONV_DEFAULT = 0.0044    # conversion failure when the sample's own is not given (A17)
R_GAS = 8.314462618     # J/(mol K)
CARD = dict(   # edit 207: every law input, defaults from the cell simulator's law card (minicell.law_card); --law-set KEY=VALUE or --law-card FILE
    T_K=LC.T_CELL,       # temperature (K), from the law module (edit 380a: no typed law value); with dG_ATP gives M = dG_ATP / (R T)
    dG_ATP=LC.DG_ATP,    # the coin's size, J/mol, from the law module (edit 380a; measured input, its band LC.DG_ATP_BAND)
    coins=2.0,           # ATP coins per restore (derived, A2; minicell SAM_cost)
    push=None,           # suddenness x in kicks; when set it replaces coins x M
    held="iama",         # 'iama': held error from IAM-A's own line for this sample; 'law': from the push (driven passage / slow-write rule)
    line_firm=None, line_slope=None,   # IAM-A's line (held error = firm + slope x loose share); None = the chain's committed line
    D=60.0,              # writer's selection: stray rate 1/(1 + D) (measured; minicell D_select)
    eraser_share=0.0,    # share of held losses made by the eraser (minicell eraser_share): held error = restore error / (1 - share)
    eraser_clean=0.18,   # share of strays the eraser cleans (measured; minicell eraser_stray_clean)
    conv=None,           # conversion failure; None = 0.0044 (measured; minicell conv_fail)
    by_type={},          # per cell type, any of: coins, push, eraser_share, held_mult (the per-type level written as a multiplier on held error)
    by_job={})           # per job (territory), held_mult: a job-specific multiplier
def card_of(over=None):
    """The default card with overrides (dict, or 'KEY=VALUE' strings); unknown keys are refused."""
    c = json.loads(json.dumps(CARD))
    if isinstance(over, (list, tuple)):
        o = {}
        for kv in over:
            k, v = kv.split("=", 1); k = k.strip()
            try: v = json.loads(v)
            except Exception: pass
            o[k] = v
        over = o
    for k, v in (over or {}).items():
        if k not in c: raise KeyError(f"unknown law-card input {k!r}; known: {sorted(c)}")
        c[k] = v
    return c
def odds_of_push(x):
    """Held over lost for a write of x kicks: (x/2)/(1 - (1 - e^-x)/x), the slow-write rule (identical to A4's driven passage)."""
    return float(LC.ODDS_OF_PUSH(float(x)))   # the law module's function (IAM-Web eq:ODDS_OF_PUSH)
def loss_of_eps(eps):
    """The per-call loss q whose isolated losses q(1 - q)^2 equal the counter's held error eps (IAM-A's counter and the book's eps count a
    loss only with both neighbours marked). Assumes losses are independent along the molecule; clustering (coupling) would change it."""
    e = np.asarray(eps, float); q = e.copy()
    for _ in range(30): f = q * (1 - q) ** 2 - e; d = (1 - q) * (1 - 3 * q); q = np.clip(q - f / d, 0, 1 / 3)
    return q
# ===== F702 (2026-12-10; register ### EXACT plan): the held-error counter's EXACT expectation on the sample's own molecules. The counter
# (IAM-A's rule above) counts isolated losses only on molecules that qualify (>= QUAL_MIN_CALLS calls, >= QUAL_MIN_METH marked); a per-CpG
# law level q(1 - q)^2 cannot carry that selection nor the mixing of whole molecules from different cells (planted copy: 1.254 per-CpG,
# 1.011 exact). Each qualifying molecule's expectation is a walk over its own calls at each share cell's per-call level, conditioned on
# qualifying and mixed over cells by share x P(qualify | cell). The laboratory term is NOT inside: the reading divides by it (A_CONTROL_FREE). =====
EXACT_MIN_SHARE = 0.005   # share cells below this are left out of the molecule mixture and the rest renormalised (F702 diagnostic; counting cost, not physics)
EXACT_STEP = 1            # every k-th qualifying molecule carries the expectation; 1 = every molecule (the observed count always uses every molecule)
EXACT_MAX_MOLECULES = 3_000_000   # above this many, every k-th molecule carries the expectation (k = ceil(n / this)): about 4 min with 10 cells on one CPU (time budget, not physics)
EXACT_CHUNK = 1 << 17     # molecule-cell rows per walk block (memory, not physics)

def held_molecules(lines):
    """The counter's qualifying molecules, by IAM-A's own rule (count_pat_units): odd lines only (line index k % 2 == 1, every line counted),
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

def exact_sums(mols, E, key, nK, step=1):
    """Per key (pixel) the counter's sums on the qualifying molecules: obs (isolated losses) and ch (chances = interior calls) on every
    molecule; on the molecules carrying an expectation: chS, eS, and the pieces of the counting variance of any pooled ratio (oo, oe, ee =
    sum w iso^2, w iso E, w E^2) and of the expectation's sampling error when the step is above 1 (e2, ec2, c2 = sum w^2 E^2, w^2 E c, w^2 c^2)."""
    w = np.asarray(mols["w"], float); iso = np.asarray(mols["iso"], float); c = np.asarray(mols["length"], float) - 2; k = np.asarray(key, np.int64)
    ok = (k >= 0) & (k < nK); s = ok & np.isfinite(E); Ez = np.where(s, E, 0.0); kk = np.where(ok, k, 0); B = lambda v, m: np.bincount(kk[m], v[m], nK)
    return dict(step=int(step), obs=B(w * iso, ok), ch=B(w * c, ok), molecules=B(w, ok), chS=B(w * c, s), eS=B(w * Ez, s), moleculesS=B(w, s),
                oo=B(w * iso * iso, s), oe=B(w * iso * Ez, s), ee=B(w * Ez * Ez, s), e2=B(w * w * Ez * Ez, s), ec2=B(w * w * Ez * c, s), c2=B(w * w * c * c, s))

def exact_ratio(S, m=None):
    """The pooled ratio observed / exact expected over the keys m (all keys when None), with its counting standard error. The observed rate
    is read on every molecule (obs / ch), the expected rate on the molecules carrying the expectation (eS / chS; every molecule when
    step 1). Counting variance: sum w (iso - R E)^2 on the molecules with an expectation, scaled to all. With a step k > 1 the
    expectation's sampling error (the ratio estimator's, (1 - 1/k) sum w^2 (E - r c)^2 / chS^2) is added in quadrature.
    Returns dict(obs, exp, ch, rate_obs, rate_exp, raw, raw_se, molecules, molecules_with_expectation, step), or None when nothing is expected."""
    g = lambda k: float(np.asarray(S[k])[m].sum()) if m is not None else float(np.asarray(S[k]).sum())
    obs, ch, chS, eS = g("obs"), g("ch"), g("chS"), g("eS")
    if ch <= 0 or chS <= 0 or eS <= 0: return None
    ro, re = obs / ch, eS / chS; R = ro / re; xc = re * ch
    v = max(g("oo") - 2 * R * g("oe") + R * R * g("ee"), 0.0) * (ch / chS)
    rel2 = v / obs ** 2 if obs > 0 else 1.0 / xc
    st = int(S.get("step", 1))
    if chS < ch and st > 1: rel2 += (1 - 1 / st) * max(g("e2") - 2 * re * g("ec2") + re * re * g("c2"), 0.0) / chS ** 2 / re ** 2
    return dict(obs=obs, exp=xc, ch=ch, rate_obs=ro, rate_exp=re, raw=R, raw_se=R * float(np.sqrt(rel2)), molecules=g("molecules"),
                molecules_with_expectation=g("moleculesS"), step=st)

def eps_of(card, cell=None, loose_share=None):
    """The held error the card predicts for one cell type."""
    t = (card.get("by_type") or {}).get(cell, {}) if cell else {}
    if card["held"] == "iama" and "coins" not in t and "push" not in t:
        if card.get("line_firm") is not None: e = float(card["line_firm"]) + float(card.get("line_slope") or 0) * float(loose_share or 0)
        else: e = float(Q2.predict(loose_share))
    else:
        M = card["dG_ATP"] / (R_GAS * card["T_K"]); x = t.get("push", card["push"] if card["push"] is not None else t.get("coins", card["coins"]) * M)
        e = 1.0 / (1.0 + odds_of_push(x))
    sh = float(t.get("eraser_share", card["eraser_share"])); e = e / max(1e-9, 1 - sh)
    return min(0.5, e * float(t.get("held_mult", 1.0)))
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
    ("hold_vs_self", "Hold against IAM-A's own line", "x predicted", "the unit's held error, from molecules, over the held error the sample's own loose share predicts"),
    ("hold_vs_law", "Hold against the law", "x law", "isolated losses on the pixel's qualifying molecules (keyed to each molecule's first call) over the counter's exact expectation under the law in the sample's own cells (F702), on the laboratory's term"),
    ("kicks_held", "Energy held per mark", "kT", f"ln((1 - h)/h): what each held mark carries, in thermal kicks (law: ln {LC.G_OVER_F:.2f} = {LC.E_HOLD:.3f})"),
    ("phi", "Share of each coin kept as hold", "phi", f"kicks held over the coin's {LC.M:.2f} (law {LC.PHI:.4f}; compact form ln M/M = {LC.PHI_COMPACT:.4f})"),
    ("coins_per_restore", "Implied coins per restore", "coins", "the push the slow-write rule needs to give the measured hold, in coins (law 2)"),
    ("koide_q", "Koide balance", "Q", f"(1 + lost/held)/3 with lost/held = h/(1 - h): 1/3 fully gentle, 2/3 Koide's sudden write (cell's law {LC.Q_CELL:.4f}; {LC.TAGS['Q_CELL'].lower()})"),
    ("write_vs_law", "Stray marks against the law", "x law", "the unit's gain error on unmarked molecules, the laboratory's conversion taken out on the sample's own molecules, over the law's stray level at the atlas's conversion"),
    ("loose_share", "Loose share", "share", "molecules neither held nor unmarked: marks still being settled"),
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
    """IAM-A's molecule rule per unit (see the module text). Returns per-unit arrays."""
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

def reading(C, ref, shares, loose_share, conv=None, card=None, wconv=None):
    """One sample on IAM's Law Sphere. C: count_pat_units output; ref: load_ref(); shares: {type: share} from the Deconvolver (types outside
    the reference are left out and the rest renormalised); loose_share: IAM-A's. Returns (record, per-unit layers)."""
    import stage_info_sphere as IS
    T = ref["table"]; cells = ref["cells"]; u = T["unit"].to_numpy()
    import stage_metaa_atlas as _SA   # edit 248: identification-only cells (megakaryocytes) are never part of the healthy expectation
    s = {c: float(v) for c, v in (shares or {}).items() if c in cells and v and v > 0 and c not in _SA.ID_ONLY}; tot = sum(s.values())
    if not s: return {"status": "NOT_RUN", "reason": "no cell share in the reference"}, None
    s = {c: v / tot for c, v in s.items()}
    card = card_of(card) if not isinstance(card, dict) or set(card) != set(CARD) else card
    ls_src = "IAM-A"
    if loose_share is None:   # edit 210: the sphere's own loose share when IAM-A gives none
        _nm = C["held"][u] + C["unm"][u] + C["loose"][u]; loose_share = float(C["loose"][u].sum() / max(_nm.sum(), 1)); ls_src = "the sphere's own units (IAM-A gave none)"
    M_c = float(card["dG_ATP"]) / (R_GAS * float(card["T_K"]))   # edit 237: the law's constants from the card, not fixed
    x_c = float(card["push"]) if card["push"] is not None else float(card["coins"]) * M_c
    eps_c = 1.0 / (1.0 + odds_of_push(x_c)); floor_c = 1.0 / (1.0 + math.exp(min(M_c, 700.0)))
    p = float(Q2.predict(loose_share)); cv = float(card["conv"]) if card["conv"] is not None else (CONV_DEFAULT if conv is None else float(conv))
    stray = (1 / (1 + float(card["D"]))) * (1 - float(card["eraser_clean"])); u_law = stray + cv * (1 - stray)
    pt = {c: eps_of(card, c, loose_share) for c in s}; terr0 = T["territory"].to_numpy()
    jm = np.ones(len(T))
    for j, v in (card.get("by_job") or {}).items(): jm[terr0 == j] = float((v or {}).get("held_mult", 1.0))
    e = np.zeros(len(T)); a = np.zeros(len(T))
    for c, w in s.items():
        hf = T[f"{c}|held"].to_numpy(np.float64); hf = np.where(np.isfinite(hf), hf, (T[f"{c}|level"].to_numpy(np.float64) >= 0.5))
        e += w * (hf * (1 - loss_of_eps(np.minimum(0.148, pt[c] * jm))) + (1 - hf) * u_law); a += w * T[f"{c}|level"].to_numpy(np.float64)
    ma, ca, mb, cb = (C[k][u] for k in ("meth_a", "calls_a", "meth_b", "calls_b")); calls = ca + cb
    b = np.where(calls > 0, (ma + mb) / np.maximum(calls, 1), np.nan); okL = calls >= MIN_CALLS
    th = np.where(okL, _theta(b, e), np.nan); fl = np.sqrt(np.where(okL, IS.counting_floor(calls, e), np.nan))
    th_la = _theta(e, a)   # edit 206: the angle between the law's and the atlas's expected points (no sample in it)
    err, opp = C["err"][u], C["opp"][u]; okH = opp >= MIN_OPP; h = np.where(okH, err / np.maximum(opp, 1), np.nan)
    odds = np.where(okH & (h > 0), (1 - h) / np.maximum(h, 1e-12), np.nan)
    gerr, gopp = C["gerr"][u], C["gopp"][u]; okG = gopp >= MIN_OPP
    _wt, _wu = (float(wconv["term"]), stray + float(wconv["q_ref"]) * (1 - stray)) if wconv else (0.0, u_law)   # edit 295: conversion out of the observed writes
    nm = C["held"][u] + C["unm"][u] + C["loose"][u]
    ba = np.where(ca > 0, ma / np.maximum(ca, 1), np.nan); bb = np.where(cb > 0, mb / np.maximum(cb, 1), np.nan)
    okHv = (ca >= MIN_CALLS) & (cb >= MIN_CALLS); hfl = np.sqrt(np.where(okHv, IS.counting_floor(ca, e) + IS.counting_floor(cb, e), np.nan))
    kicks = np.log(odds)
    Lay = dict(angle_law=th, alarm_law=th / fl, fidelity_law=np.cos(th) ** 2, power_factor=np.cos(th), angle_law_atlas=th_la, angle_atlas=np.where(okL, _theta(b, a), np.nan),
               hold_vs_self=h / p, hold_vs_law=h / eps_c, kicks_held=kicks, phi=kicks / M_c, coins_per_restore=push_for_odds(odds) / M_c,
               koide_q=(1 + h / np.maximum(1 - h, 1e-12)) / 3, write_vs_law=np.where(okG, (gerr / np.maximum(gopp, 1) - _wt) / _wu, np.nan),
               loose_share=np.where(nm >= 20, C["loose"][u] / np.maximum(nm, 1), np.nan),
               halves=np.where(okHv, _theta(ba, bb) / hfl, np.nan), depth=calls)
    pile = pileup_mask(calls)
    def summ(m):
        r = dict(units=int(m.sum()))
        if not m.any(): return r
        t2, f2 = th[m & okL], fl[m & okL]
        if len(t2): r.update(angle_law_rms=round(float(np.sqrt(np.nanmean(t2 ** 2))), 5), floor_rms=round(float(np.sqrt(np.nanmean(f2 ** 2))), 5),
                             alarm_law=round(float(np.sqrt(np.nanmean(t2 ** 2)) / np.sqrt(np.nanmean(f2 ** 2))), 3),
                             fidelity_law=round(float(np.cos(np.sqrt(np.nanmean(t2 ** 2))) ** 2), 5),
                             angle_atlas_rms=round(float(np.sqrt(np.nanmean(Lay["angle_atlas"][m & okL] ** 2))), 5))
        r.update(angle_law_atlas_rms=round(float(np.sqrt(np.nanmean(th_la[m] ** 2))), 5))
        if "angle_law_rms" in r: r["power_factor"] = round(float(np.cos(r["angle_law_rms"])), 5)
        mh = m & ~pile & (opp > 0)   # edit 218: all units of the set, pile-ups left out (was m & okH)
        if mh.any():
            hp = float(err[mh].sum() / max(opp[mh].sum(), 1)); od = (1 - hp) / max(hp, 1e-12)
            r.update(held_err=round(hp, 5), hold_vs_self=round(hp / p, 4), hold_vs_law=round(hp / eps_c, 4), kicks_held=round(float(np.log(od)), 4),
                     phi=round(float(np.log(od)) / M_c, 5), coins_per_restore=round(float(push_for_odds(od)) / M_c, 4), koide_q=round((1 + hp / (1 - hp)) / 3, 5),
                     held_opp=int(opp[mh].sum()))
        mv = m & okHv & ~pile   # edit 218: halves, the strand-to-strand angle over its counting floor
        if mv.any():
            _t = _theta(ba[mv], bb[mv]); r.update(halves=round(float(np.sqrt(np.nanmean(_t ** 2)) / np.sqrt(np.nanmean(hfl[mv] ** 2))), 3), halves_units=int(mv.sum()))
            _b = (ma + mb)[mv] / np.maximum(calls[mv], 1); _f2 = IS.counting_floor(ca[mv], _b) + IS.counting_floor(cb[mv], _b)   # edit 252, F285
            _ok = np.isfinite(_f2) & np.isfinite(_t); r.update(halves_excess=round(float(np.sqrt(max(0.0, float(np.mean(_t[_ok] ** 2) - np.mean(_f2[_ok]))))), 5))
        r.update(pileup_units=int((m & pile).sum()))
        mg = m & okG & ~pile
        if mg.any(): r.update(write_vs_law=round((float(gerr[mg].sum() / max(gopp[mg].sum(), 1)) - _wt) / _wu, 4))
        if (m & (nm > 0)).any(): r.update(loose_share=round(float(C["loose"][u][m].sum() / max(nm[m].sum(), 1)), 4))
        return r
    terr = T["territory"].to_numpy(); jobs = {t: summ(terr == t) for t in sorted(set(terr))}
    rec = dict(stage="IAM's Law Sphere (sequencing; development, DEV-SPHERE-01)", status="OK", units_in_reference=int(len(T)), card=card, loose_share=round(float(loose_share), 4), loose_share_source=ls_src,
               predicted_held_err_by_type={c: round(v, 5) for c, v in pt.items()},
               predicted_held_err=round(p, 5), law_held_err=round(eps_c, 6), law_stray_as_read=round(u_law, 5), conversion=cv, shares_used={c: round(v, 4) for c, v in s.items()},
               whole=summ(np.ones(len(T), bool)), jobs=jobs, layers=[dict(key=k, name=nm_, unit=un, about=ab) for k, nm_, un, ab in LAYERS],
               law=dict(eps=round(eps_c, 6), M=round(M_c, 5), push=round(x_c, 4), floor=floor_c, kicks_held=round(float(np.log((1 - eps_c) / eps_c)), 4),
                        phi=round(float(np.log((1 - eps_c) / eps_c)) / M_c, 5), coins_per_restore=round(x_c / M_c, 4), koide_q=round((1 + eps_c / (1 - eps_c)) / 3, 5),
                        held_to_lost=round((1 - eps_c) / eps_c, 4), lost_over_held=round(eps_c / (1 - eps_c), 6)))   # edit 241
    rec["_units"] = u.tolist()   # edit 208: unit order of the layers (popped before the bundle is written)
    return rec, Lay


COUNT_KEYS = ("err", "opp", "gerr", "gopp", "meth_a", "calls_a", "meth_b", "calls_b", "held", "unm", "loose")
def save_counts(path, C, ref, shares, loose_share, conv=None, sample=""):
    """Edit 207: the sample's per-unit molecule counts on the sphere's units, with its shares and loose share, so any card can be read again
    in seconds without the molecule file (count once, evaluate many)."""
    u = np.arange(len(C["err"]), dtype=np.int64)   # edit 273: every unit the counter counts (592,067), not only the sphere's 237,850
    try: uu = np.asarray(json.load(open(os.path.join(REF_DIR, "unused_islands_v1.json"), encoding="utf-8"))["units"], int)   # edit 248: the far islands too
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
def sweep(C, ref, shares, loose_share, key, values, base=None, conv=None, cell=None):
    """One input over a range (in by_type[cell] when cell is given); every whole-sample and per-job summary at each value."""
    out = []
    for v in values:
        c = card_of(base)
        if cell: c["by_type"] = dict(c.get("by_type") or {}); c["by_type"][cell] = dict(c["by_type"].get(cell, {}), **{key: v})
        else: c[key] = v
        r, _ = reading(C, ref, shares, loose_share, conv, c); out.append(dict(value=v, whole=r["whole"], jobs=r["jobs"]))
    return out
def fit(C, ref, shares, loose_share, key, lo, hi, n=41, base=None, conv=None, cell=None, target="alarm_law"):
    """The value of one input that brings the sample closest to the law: the alarm (angle over its counting floor) at its minimum, over a
    grid of n values from lo to hi, for the whole sample and for each job. Returns the curve and the best value for each."""
    vals = list(np.linspace(float(lo), float(hi), int(n)))
    S = sweep(C, ref, shares, loose_share, key, vals, base, conv, cell)
    def best(get):
        y = np.array([get(x) if get(x) is not None else np.nan for x in S], float)
        if not np.isfinite(y).any(): return None
        i = int(np.nanargmin(y)); return dict(value=round(vals[i], 6), **{target: round(float(y[i]), 5)}, at_edge=i in (0, len(vals) - 1))
    jobs = sorted(S[0]["jobs"]) if S else []
    return dict(key=key, cell=cell, target=target, values=[round(v, 6) for v in vals],
                whole=best(lambda x: x["whole"].get(target)), jobs={j: best(lambda x, j=j: (x["jobs"].get(j) or {}).get(target)) for j in jobs},
                curve=[dict(value=round(x["value"], 6), whole=x["whole"].get(target)) for x in S])

# ---- edit 208: the Law Sphere as a page (the website's globe viewer, one layer per output, each a coded difference from its healthy value)
TEX_H, TEX_W = 128, 256
GROUPS = [("Against the law", ["alarm_law", "angle_law", "fidelity_law", "power_factor"]),
          ("Hold (the record)", ["hold_vs_law", "hold_vs_self", "kicks_held", "phi", "coins_per_restore", "koide_q"]),
          ("Write and settling", ["write_vs_law", "loose_share"]),
          ("Healthy and the law", ["angle_law_atlas", "angle_atlas"]),
          ("Instrument", ["halves", "depth"])]
LAW_VALUE = dict(alarm_law=1.0, hold_vs_law=1.0, hold_vs_self=1.0, write_vs_law=1.0, halves=1.0, kicks_held=LC.E_HOLD, phi=LC.PHI, coins_per_restore=2.0,
                 koide_q=LC.Q_CELL, angle_law_atlas=0.0)
def departure(key, Lay):
    """Each unit's departure from its healthy value: the law's value where there is one; for the angles, from the angle counting alone gives
    (angle / alarm); for loose share and depth, from the sample's own median (no law value; said in the layer's note)."""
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

# ---- edit 212: the hold alarm (register F245-F248)
def type_positions():
    """Each healthy type's measured position on IAM-A's derived line (type_positions_v1.json; measured, not derived)."""
    return json.load(open(os.path.join(REF_DIR, "type_positions_v1.json"), encoding="utf-8"))
def hold_alarm(C, ref, cell, predicted_derived, blocks=100):
    """The sample's held error (all units, IAM-A's molecule rule) against the law, IAM-A's own derived line, and the line x the type's measured
    position. z = log(held / reference) / sqrt(se^2 + u^2): se from a block jackknife over the units in genome order (the measured spread between
    units and molecules), u the type's band uncertainty (only for the type reference). One cell type only: the line is defined per type."""
    # 2026-12-06 (test everything): a mixture is read against the law itself (cell-independent); the own-line and type references need one cell type
    one_type = predicted_derived is not None and bool(cell)
    u = ref["table"]["unit"].to_numpy(); err = np.asarray(C["err"], float)[u]; opp = np.asarray(C["opp"], float)[u]
    _pl = pileup_mask(np.asarray(C["calls_a"], float)[u] + np.asarray(C["calls_b"], float)[u])   # edit 218: pile-ups out of the alarm
    err = np.where(_pl, 0.0, err); opp = np.where(_pl, 0.0, opp)
    E, O = float(err.sum()), float(opp.sum())
    if O < 1e4: return dict(status="NOT_RUN", reason=f"too few held opportunities ({int(O)})")
    p = E / O; idx = np.array_split(np.arange(len(err)), blocks)
    jk = np.array([np.log((E - err[i].sum()) / max(O - opp[i].sum(), 1)) for i in idx]); se = float(np.sqrt((blocks - 1) / blocks * ((jk - jk.mean()) ** 2).sum()))
    P = type_positions()["types"].get(cell) if one_type else None; out = dict(status="OK", held_err=round(p, 5), held_opp=int(O), se_jackknife=round(se, 4), cell=cell if one_type else "mixture (whole sample)", refs={})
    for k, e, ub in (("law", EPS_LAW, 0.0), ("own_line", float(predicted_derived) if one_type else None, 0.0), ("type_position", float(predicted_derived) * P["centre"] if P else None, P["u_rel_k1"] if P else None)):
        if e is None: out["refs"][k] = dict(status="NOT_RUN", reason="no measured position for this type" if one_type else "a mixture: one cell type's line does not apply; read against the law"); continue
        z = float(np.log(p / e) / np.sqrt(se ** 2 + ub ** 2)); out["refs"][k] = dict(expected=round(e, 5), ratio=round(p / e, 4), z=round(z, 2), u_band=ub,
            state="within" if abs(z) <= 2 else ("above" if z > 0 else "below"))
    if P: out["type_position"] = dict(centre=P["centre"], u_rel_k1=P["u_rel_k1"], n=P["n"], basis="measured (each type's position on the derived line, from its healthy atlas libraries; checked out of sample)")
    return out

# ---- edit 215: the islands no healthy cell type writes
def unused_islands(C, shares, conv=None, q_ref=None):
    """Stray writing at the islands written in no healthy cell type (unused_islands_v1.json, measured from the IAM Sequencing Atlas). Every
    methylated call there is a stray. Returns the sample's pooled rate, the law's stray level as read (writer 1/(1 + D) after the eraser's
    clean-up, plus conversion failure) and the atlas's healthy level in the sample's own cell shares, each as a ratio with z from counting."""
    J = json.load(open(os.path.join(REF_DIR, "unused_islands_v1.json"), encoding="utf-8"))
    out = dict(status="OK", label="DEVELOPMENT - not commissioned", basis=J.get("basis"), islands=len(J["units"]), off_array=len(J["off_array"]))
    cv = CONV_DEFAULT if conv is None else float(conv); u_law = (1 / (1 + D_SELECT)) * (1 - ERASER_CLEAN); u_law = u_law + cv * (1 - u_law)
    import stage_metaa_atlas as _SA   # edit 248
    S = {c: float(w) for c, w in (shares or {}).items() if w and c in J["atlas_stray_by_type"] and c not in _SA.ID_ONLY}; tw = sum(S.values())
    e_atlas = sum(w * J["atlas_stray_by_type"][c] for c, w in S.items()) / tw if tw > 0.5 else None
    for name, ids in (("all", J["units"]), ("off_array", J["off_array"])):
        ids = np.asarray(ids, int); m = float((np.asarray(C["meth_a"], float)[ids] + np.asarray(C["meth_b"], float)[ids]).sum())
        n = float((np.asarray(C["calls_a"], float)[ids] + np.asarray(C["calls_b"], float)[ids]).sum())
        if n < 1000: out[name] = dict(status="NOT_RUN", reason=f"too few calls ({int(n)})"); continue
        r = m / n; r_at = r if (conv is None or q_ref is None) else max(0.0, q_ref + (r - float(conv)) * (1 - q_ref) / (1 - float(conv)))   # edit 246: on the atlas's conversion scale
        rec = dict(calls=int(n), stray=round(r, 6), stray_on_atlas_scale=round(r_at, 6))
        for k, e in (("law", u_law), ("atlas", e_atlas)):
            if e is None: rec[k] = dict(status="NOT_RUN", reason="cell shares cover less than half the sample"); continue
            rr = r if k == "law" else r_at; z = (rr - e) / np.sqrt(e * (1 - e) / n); rec[k] = dict(expected=round(e, 6), ratio=round(rr / e, 4), z_counting=round(float(z), 2))
        out[name] = rec
    return out


# ===== Wiring edit 2026-12-09 (register ### WIRE-SPHERE plan): the sample counted PER CpG; the law's expected point from the IAMCell atlas v3
# (law_level, cls, m, n, sites) in the sample's own shares, per CpG; every pixel (island or block of 50) an exact sum of its CpGs. =====
def count_pat_cpg(lines, n_cpg):
    """IAM-A's molecule rule (count_pat_units) on the identity map: one unit per CpG index (1-based). Arrays of length n_cpg + 2."""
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

def expect_v3(Ccpg, umap, shares, r=None, mols=None):
    """The law's expected point per pixel from the atlas v3, in the sample's own shares s_c:
       e_i = sum_c s_c law_level_c,i (a CpG where a share cell has no law level is left out); a_i = sum_c s_c m_c,i / n_c,i (the atlas's measured point);
       eps_i = sum_c s_c [cls_c,i = held] (1 - law_level_c,i) / sum_c s_c [cls_c,i = held] (the law's held error where the mixture holds).
       Pixel values are sums over the pixel's CpGs weighted by the sample's own calls (e, a) and held-error opportunities (eps); the pixel's job is
       the territory most of its CpGs carry.
       mols (held_molecules, F702): X["exact"] per pixel, the held-error counter's observed isolated losses and their EXACT expectation on the
       sample's own qualifying molecules (expect_molecules: each share cell with share >= EXACT_MIN_SHARE at its per-call level, held 1 - q with
       q(1 - q)^2 = eps and NO laboratory term, bare and loose the law level; conditioned on qualifying; mixed by share x P(qualify | cell)),
       each molecule keyed to the pixel of its first call as the counter keys it."""
    import stage_iamcell_atlas as V3
    r = V3.root(r)
    if r is None: return None
    cells = V3.cells(r); s, miss = match_cells(shares, cells)
    if not s: return dict(status="NOT_RUN", reason="no share cell is a column of the atlas v3", unmatched=miss)
    cols = sorted(s); w = np.array([s[c] for c in cols])
    nU = int(umap.max()) + 1; Z = lambda: np.zeros(nU)
    Wc, Ec, Ac, Wo, Ho, Wn = Z(), Z(), Z(), Z(), Z(), Z(); TK = 32; Tc = np.zeros(nU * TK)
    Cu = np.full(nU, -1, np.int64)   # Sphere-Globe wiring 2026-12-10: each pixel's chromosome (index into X['chromosomes']), layout for the Globe
    calls_all = np.asarray(Ccpg["calls_a"], float) + np.asarray(Ccpg["calls_b"], float); opp_all = np.asarray(Ccpg["opp"], float)
    chroms = sorted({f.split("/")[-1][len("law_level_"):-len(".parquet")] for f in V3.manifest(r) if f.startswith("tier1/law_level/")})
    ex_cols = [c for c in cols if s[c] >= EXACT_MIN_SHARE]; jx = [cols.index(c) for c in ex_cols]   # F702: the cells the exact expectation mixes
    if mols is not None:
        Mlen = np.asarray(mols["length"], np.int64); Mst = np.cumsum(Mlen) - Mlen; Mfirst = np.asarray(mols["first"], np.int64); Mpos = np.asarray(mols["pos"], np.int64)
        Eexact = np.full(len(Mlen), np.nan); xstep = exact_step(len(Mlen))   # every molecule, or every k-th for very deep libraries (EXACT_MAX_MOLECULES)
    for ch in chroms:
        L = V3.layer("law_level", ch, cols, r=r); K = V3.layer("cls", ch, cols, r=r); Mm = V3.layer("m", ch, cols, r=r); Nn = V3.layer("n", ch, cols, r=r)
        S = V3.layer("sites", ch, ["territory"], r=r)
        i = L["cpg"].to_numpy(np.int64); ok_i = (i >= 1) & (i < len(umap) - 1)
        lv = L[cols].to_numpy(np.float64); cl = K[cols].to_numpy(np.int64); mm = Mm[cols].to_numpy(np.float64); nn = Nn[cols].to_numpy(np.float64)
        # WIRE-SPHERE amendment 1: the atlas layer holds 1 - eps at held CpGs (eps = the book's isolated-loss rate); the expected LEVEL there is
        # 1 - q with q(1 - q)^2 = eps (loss_of_eps, the chain's conversion); the held error itself (ep below) stays eps
        hl = (cl == 1) & np.isfinite(lv)
        # amendment 2: the laboratory's term enters where it is measured (held molecules): per-call loss q from q(1 - q)^2 = T eps
        lvq = lv.copy(); lvq[hl] = 1 - loss_of_eps(LC.EPS_LAB(1 - lv[hl]))
        e = lvq @ w; okE = np.isfinite(lvq).all(1) & ok_i
        with np.errstate(invalid="ignore", divide="ignore"): lvm = np.where(nn > 0, mm / nn, np.nan)
        a = lvm @ w; okA = np.isfinite(lvm).all(1) & ok_i
        hw = (cl == 1) @ w
        with np.errstate(invalid="ignore", divide="ignore"): ep = np.where(hw > 0, (((cl == 1) * (1 - np.nan_to_num(lv, nan=1.0))) @ w) / hw, np.nan)
        okH = (hw > 0) & np.isfinite(ep) & ok_i
        u = umap[np.clip(i, 0, len(umap) - 1)]; c = calls_all[np.clip(i, 0, len(calls_all) - 1)]; o = opp_all[np.clip(i, 0, len(opp_all) - 1)]
        Wc += np.bincount(u[okE], c[okE], nU); Ec += np.bincount(u[okE], (c * e)[okE], nU)
        Wn += np.bincount(u[okA], c[okA], nU); Ac += np.bincount(u[okA], (c * a)[okA], nU)
        Wo += np.bincount(u[okH], o[okH], nU); Ho += np.bincount(u[okH], (o * ep)[okH], nU)
        t = np.clip(S["territory"].to_numpy(np.int64), 0, TK - 1); Tc += np.bincount((u * TK + t)[ok_i], minlength=nU * TK)
        if mols is not None and jx and len(i):   # F702: the molecules keyed to this chromosome (first call), each call at each exact cell's per-call level
            mi = np.nonzero((Mfirst >= i.min()) & (Mfirst <= i.max()))[0]
            if len(mi):
                ln = Mlen[mi]; ci = np.repeat(Mst[mi], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
                so = np.argsort(i, kind="stable"); row = so[np.minimum(np.searchsorted(i, Mpos[ci], sorter=so), len(i) - 1)]; hit = i[row] == Mpos[ci]
                lvx = np.where(hit[:, None], lv[row][:, jx], np.nan); hx = hit[:, None] & (cl[row][:, jx] == 1) & np.isfinite(lvx)
                qx = 1 - lvx; qx[hx] = loss_of_eps(qx[hx])   # held: the per-call loss whose isolated losses are the law's eps (the layer holds 1 - eps); no laboratory term
                Eexact[mi] = expect_molecules(ln, qx, [s[c] for c in ex_cols], step=xstep)
        Cu[u[ok_i]] = chroms.index(ch)   # Sphere-Globe wiring 2026-12-10
    with np.errstate(invalid="ignore", divide="ignore"):
        X = dict(e=np.where(Wc > 0, Ec / Wc, np.nan), a=np.where(Wn > 0, Ac / Wn, np.nan), eps=np.where(Wo > 0, Ho / Wo, np.nan),
                 eps_opp=Wo, territory=Tc.reshape(nU, TK).argmax(1), n_cpg_units=Tc.reshape(nU, TK).sum(1), chrom=Cu)
    X.update(status="OK", shares_used={c: round(v, 4) for c, v in s.items()}, unmatched=miss, chromosomes=chroms)
    if mols is not None:   # F702: per pixel, the counter's observed and exactly expected isolated losses, each molecule at its first call's pixel
        key = np.where((Mfirst >= 1) & (Mfirst < len(umap) - 1), umap[np.clip(Mfirst, 0, len(umap) - 1)], -1)
        X["exact"] = exact_sums(mols, Eexact, key, nU, step=xstep); X["exact_cells"] = {c: round(s[c], 4) for c in ex_cols}
    return X

def reading_v3(C, X, conv=None):
    """One sample on IAM's Law Sphere against the law's expected point from the atlas v3 (expect_v3). C: the sample's counts on the pixels (to_units).
    Layers per pixel: the angle to the law's point and its alarm over the counting floor; the angle to the atlas's measured point; the maintenance
    error rate (held error over the law's held error at that pixel, W1); kicks, phi and coins per restore from the observed hold; the halves."""
    import stage_info_sphere as IS
    if X is None: return {"status": "NOT_AVAILABLE", "reason": "atlas v3 not available (set IAMCELL_ATLAS to the unpacked Atlas_IAMCell_v3)"}, None
    _KQ = getattr(LC, "KOIDE_OF_EPS", None)   # Sphere-Globe wiring 2026-12-10 (F07): the held-versus-lost balance, only as a law-module function
    if X.get("status") != "OK": return {k: v for k, v in X.items() if not isinstance(v, np.ndarray)}, None
    nU = len(X["e"]); e = X["e"]; a = X["a"]; ex = X["eps"]
    ma, ca, mb, cb = (np.asarray(C[k], float)[:nU] for k in ("meth_a", "calls_a", "meth_b", "calls_b")); calls = ca + cb
    b = np.where(calls > 0, (ma + mb) / np.maximum(calls, 1), np.nan); okL = (calls >= MIN_CALLS) & np.isfinite(e)
    th = np.where(okL, _theta(b, np.nan_to_num(e, nan=0.5)), np.nan); fl = np.sqrt(np.where(okL, IS.counting_floor(calls, np.nan_to_num(e, nan=0.5)), np.nan))
    err, opp = (np.asarray(C[k], float)[:nU] for k in ("err", "opp")); okH = (opp >= MIN_OPP) & np.isfinite(ex) & (ex > 0)
    h = np.where(okH, err / np.maximum(opp, 1), np.nan); odds = np.where(okH & (h > 0), (1 - h) / np.maximum(h, 1e-12), np.nan); kicks = np.log(odds)
    ba = np.where(ca > 0, ma / np.maximum(ca, 1), np.nan); bb = np.where(cb > 0, mb / np.maximum(cb, 1), np.nan)
    okHv = (ca >= MIN_CALLS) & (cb >= MIN_CALLS) & np.isfinite(e); hfl = np.sqrt(np.where(okHv, IS.counting_floor(ca, np.nan_to_num(e, nan=0.5)) + IS.counting_floor(cb, np.nan_to_num(e, nan=0.5)), np.nan))
    XS = X.get("exact")   # F702: per pixel, isolated losses on its qualifying molecules over the counter's exact expectation (MIN_OPP chances)
    if XS is not None:
        okX = (XS["ch"] >= MIN_OPP) & (XS["chS"] > 0) & (XS["eS"] > 0)
        ro = np.where(okX, XS["obs"] / np.maximum(XS["ch"], 1), np.nan); rex = np.where(okX, XS["eS"] / np.maximum(XS["chS"], 1e-300), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"): hvr = ro / rex; hv = LC.A_CONTROL_FREE(ro, rex)
    else: hvr = hv = np.full(nU, np.nan)
    Lay = dict(angle_law=th, alarm_law=th / fl, fidelity_law=np.cos(th) ** 2, power_factor=np.cos(th), angle_atlas=np.where(okL & np.isfinite(a), _theta(b, np.nan_to_num(a, nan=0.5)), np.nan),
               angle_law_atlas=_theta(np.nan_to_num(e, nan=0.5), np.nan_to_num(a, nan=0.5)), hold_vs_law=hv, hold_vs_law_raw=hvr, kicks_held=kicks, phi=LC.PHI_OF_ODDS(odds),
               coins_per_restore=LC.COINS_OF_PUSH(push_for_odds(odds)), halves=np.where(okHv, _theta(ba, bb) / hfl, np.nan), depth=calls)
    pile = pileup_mask(calls)
    if _KQ is not None: Lay["koide_q"] = _KQ(LC.A_CONTROL_FREE(h, 1.0))   # (F07) per pixel, the observed held error on the law's scale
    def summ(m):
        r = dict(units=int(m.sum()))
        t2, f2 = th[m & okL], fl[m & okL]
        if len(t2):
            r.update(angle_law_rms=round(float(np.sqrt(np.nanmean(t2 ** 2))), 5), floor_rms=round(float(np.sqrt(np.nanmean(f2 ** 2))), 5),
                     alarm_law=round(float(np.sqrt(np.nanmean(t2 ** 2)) / np.sqrt(np.nanmean(f2 ** 2))), 3), fidelity_law=round(float(np.cos(np.sqrt(np.nanmean(t2 ** 2))) ** 2), 5))
            r["power_factor"] = round(float(np.cos(r["angle_law_rms"])), 5)
        mh = m & ~pile & (opp > 0) & np.isfinite(ex)
        if mh.any():   # the observed hold (the counter's own rate at the pixels' interior CpGs): kicks, phi, coins per restore
            hp = float(err[mh].sum() / max(opp[mh].sum(), 1)); od = (1 - hp) / max(hp, 1e-12)
            r.update(held_err=round(hp, 6), kicks_held=round(float(np.log(od)), 4), phi=round(float(LC.PHI_OF_ODDS(od)), 5),
                     coins_per_restore=round(float(LC.COINS_OF_PUSH(push_for_odds(od))), 4), held_opp=int(opp[mh].sum()))
        rx = exact_ratio(XS, m & ~pile) if XS is not None else None   # F702: the maintenance error rate, observed over the counter's exact expectation
        if rx is not None:
            r.update(hold_vs_law=round(float(LC.A_CONTROL_FREE(rx["rate_obs"], rx["rate_exp"])), 4), hold_vs_law_se=round(float(LC.A_CONTROL_FREE(rx["raw_se"], 1.0)), 4),
                     hold_vs_law_raw=round(rx["raw"], 4), lab_term=LC.ATLAS_TERM_LAW, held_losses_counted=round(rx["obs"], 3), held_losses_expected=round(rx["exp"], 3),
                     held_chances=round(rx["ch"], 1), held_molecules=round(rx["molecules"], 1), expectation_molecules=round(rx["molecules_with_expectation"], 1), expectation_step=rx["step"])
        elif XS is None: r["hold_vs_law_status"] = "not read: the counter's exact expectation needs the sample's qualifying molecules (held_molecules)"
        mv = m & okHv & ~pile
        if mv.any(): r.update(halves=round(float(np.sqrt(np.nanmean(_theta(ba[mv], bb[mv]) ** 2)) / np.sqrt(np.nanmean(hfl[mv] ** 2))), 3), halves_units=int(mv.sum()))
        # Sphere-Globe wiring 2026-12-10 (F06): the angle to the atlas v3's counted level and the angle between the law and the atlas, rms over the pixels read
        ta = Lay["angle_atlas"][m & okL]; ta = ta[np.isfinite(ta)]
        if len(ta): r["angle_atlas_rms"] = round(float(np.sqrt(np.mean(ta ** 2))), 5)
        tl = Lay["angle_law_atlas"][m & okL & np.isfinite(a)]
        if len(tl): r["angle_law_atlas_rms"] = round(float(np.sqrt(np.mean(tl ** 2))), 5)
        if _KQ is not None and mh.any(): r.update(koide_q=round(float(_KQ(LC.A_CONTROL_FREE(hp, 1.0))), 5), koide_q_law=round(float(_KQ(hl)), 5))   # (F07)
        r.update(pileup_units=int((m & pile).sum())); return r
    terr = np.asarray(X["territory"]); live = X["n_cpg_units"] > 0
    jobs = {f"territory_{int(t)}": summ(live & (terr == t)) for t in sorted(set(terr[live].tolist()))}
    rec = dict(stage="IAM's Law Sphere on the IAMCell atlas v3 (per CpG, summed into pixels)", status="OK", atlas="Atlas_IAMCell v3 (10.5281/zenodo.25001829)",
               shares_used=X["shares_used"], unmatched_cells=X["unmatched"], exact_cells=X.get("exact_cells"), chromosomes=len(X["chromosomes"]), whole=summ(live), jobs=jobs,
               layers=[dict(key=k, name=nm_, unit=un, about=ab) for k, nm_, un, ab in LAYERS if k in Lay],
               law=dict(M=round(LC.M, 5), eps_law=round(LC.EPS_LAW, 6), E_hold=round(LC.E_HOLD, 4), floor=LC.FLOOR))
    if _KQ is None: rec["koide_balance"] = dict(status="NOT_RUN", reason="awaiting the law function KOIDE_OF_EPS on IAM-Web (the held-versus-lost balance of a held error); never typed in the chain")
    rec["_units"] = np.arange(nU).tolist(); return rec, Lay
