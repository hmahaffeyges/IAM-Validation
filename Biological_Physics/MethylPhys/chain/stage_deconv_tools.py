"""IAM-Deconvolver, development tools (edit 358, development; author 2026-12-06: 'get them wired in so we can let them work and learn via EVERY
dataset that runs through the chain'; 'make sure they all work REGARDLESS of the type of sample'). Runs on every sequenced sample after the Law Sphere
has counted its units (tissue, whole blood, sorted cells, plasma and other cell-free DNA): the cells present and how sure, from the sample's own
per-unit counts against the Deconvolver's development reference (Runtime Matrices/Deconv_Tools, deconv_tools_ref_v1, built from the IAM Sequencing
Atlas's stored unit counts and the megakaryocyte column). The commissioned Deconvolver runs beside it unchanged until this one is accepted.
Tools (each documented in the Decoder):
  fit_all         shares from levels with Koide's affine instrument (a + b x level, pinned by axis units every cell holds alike) and from the
                  molecule classes (held, unwritten, loose molecules per unit), on the simplex
  jackknife       block jackknife over units: share errors that carry person-to-person mismatch and its correlation along the genome
  lineages        cells the reference cannot separate (its Fisher weak directions), reported together with their summed share and error
  sample          the posterior near the zero boundary (the banana): median and 5-95 % interval of a small share
  ilc             per-cell filter: unit response to one cell, zero to its lineage siblings and the instrument offset
  look_elsewhere  false-discovery control over every cell searched
  gof             goodness of fit: what the cells found fail to explain
  read            all of the above for one sample, with each cell's healthy-plasma range beside it on the cell-free route
Development, not commissioned: every reading is labelled development in the bundle and the report."""
import os, json, time, numpy as np
from scipy.optimize import nnls
from scipy.stats import norm
from scipy.special import ndtr, ndtri
HERE = os.path.dirname(os.path.abspath(__file__)); REF_DIR = os.path.join(HERE, "Runtime Matrices", "Deconv_Tools"); VERSION = "deconv_tools_ref_v1"
PHI = 1.0     # edit 380a: the counting floor (binomial, exact). Used ONLY when the sample's own phi cannot be measured (measure_phi), and then flagged
PHI_B = PHI   # the same, in the zero-boundary sampler
NB = 50; DEV_LABEL = "development (Deconvolver tools, edit 358; not commissioned)"


def _class_rows(y, Q, f, NR, phi=None):
    """Observed held and loose fractions per unit and their expected values and variances; NR here is each type's own class-count map (Nc)."""
    M = y["h"] + y["z"] + y["l"]; ok = M > 0
    obs = np.where(ok[:, None], np.stack([y["h"], y["l"]], 1) / np.maximum(M, 1)[:, None], 0.0)   # held and loose fractions (unmethylated = the rest)
    Qx = Q[:, :, [0, 2]]                                                                              # U x C x 2
    qm = np.clip(np.einsum("ucj,c->uj", Qx, f), 0.005, 0.995)
    V = (PHI if phi is None else phi) * qm * (1 - qm) / np.maximum(M, 1)[:, None] + np.einsum("ucj,c->uj", Qx * (1 - Qx) / np.maximum(NR, 1)[:, :, None], f ** 2) + 1e-6
    return ok, obs, Qx, V

def fit_all(y, P, Q, NR, SIG, G, axis, iters=15, wclass=1.0, NRc=None, phi=None):
    ph = PHI if phi is None else phi
    """Shares from levels (affine instrument) and molecule classes together. Returns f, Fisher se, a, b, and the row weights (for ilc and gof)."""
    U, C = P.shape; okl = y["n"] > 0; lev = np.where(okl, y["m"] / np.maximum(y["n"], 1), 0.0)
    Rv = P * (1 - P) / np.maximum(NR, 1.0); f = np.full(C, 1.0 / C); a, b = 0.0, 1.0
    for it in range(iters):
        pm = np.clip(a + b * (P @ f), 0.005, 0.995)
        Vl = ph * pm * (1 - pm) / np.maximum(y["n"], 1) + b * b * ((SIG * G[None, :] + Rv) @ (f ** 2)) + 1e-6
        okc, obs, Qx, Vc = _class_rows(y, Q, f, NR if NRc is None else NRc, phi=ph)
        wl = np.where(okl, 1 / np.sqrt(Vl), 0.0); wc = np.where(okc[:, None], np.sqrt(wclass) / np.sqrt(Vc), 0.0)
        A = np.vstack([(b * P) * wl[:, None], Qx[:, :, 0] * wc[:, [0]], Qx[:, :, 1] * wc[:, [1]], 300 * np.ones((1, C))])
        rhs = np.concatenate([(lev - a) * wl, obs[:, 0] * wc[:, 0], obs[:, 1] * wc[:, 1], [300.0]])
        fn, _ = nnls(A, rhs); fn = fn / max(fn.sum(), 1e-12)
        # the instrument from the axis units (every cell agrees there): lev = a + b * (P f)
        x = (P[axis] @ fn); yy = lev[axis]; ww = okl[axis] / Vl[axis]
        if ww.sum() > 0 and np.ptp(x) > 0.2:
            Xa = np.column_stack([np.ones_like(x), x]); Wd = Xa * ww[:, None]; ab = np.linalg.lstsq(Wd.T @ Xa, Wd.T @ yy, rcond=None)[0]; a, b = float(ab[0]), float(max(ab[1], 0.2))
        if np.abs(fn - f).max() < 1e-6: f = fn; break
        f = fn
    Wl = np.where(okl, 1 / Vl, 0.0); Wc = np.where(okc[:, None], wclass / Vc, 0.0)
    H = (b * P * Wl[:, None]).T @ (b * P) + sum((Qx[:, :, j] * Wc[:, [j]]).T @ Qx[:, :, j] for j in range(2))
    J = np.vstack([np.eye(C - 1), -np.ones((1, C - 1))]); Hr = J.T @ H @ J
    try: Vf = J @ np.linalg.inv(Hr) @ J.T
    except np.linalg.LinAlgError: Vf = J @ np.linalg.pinv(Hr) @ J.T
    return f, np.sqrt(np.clip(np.diag(Vf), 0, None)), a, b, dict(lev=lev, Wl=Wl, obs=obs, Qx=Qx, Wc=Wc)

def ilc(k, sibs, f, P, a, b, R):
    """Constrained ILC for cell k: residual after every cell except k and its siblings; GLS on [b*p_k, b*p_sibs, 1] (levels) and [q_k, q_sibs] (classes).
    Unit response to k, zero to the siblings and the offset. Returns share and its se."""
    keep = [k] + [j for j in sibs if j != k]; rest = [j for j in range(P.shape[1]) if j not in keep]
    rl = R["lev"] - a - b * (P[:, rest] @ f[rest]); X1 = np.column_stack([b * P[:, keep], np.ones(len(P))])
    rows = [(X1, rl, R["Wl"])]
    for j in range(2):
        rc = R["obs"][:, j] - R["Qx"][:, rest, j] @ f[rest]; Xc = np.column_stack([R["Qx"][:, keep, j], np.zeros(len(P))]); rows.append((Xc, rc, R["Wc"][:, j]))
    H = sum((X * w[:, None]).T @ X for X, _, w in rows); g = sum((X * w[:, None]).T @ r for X, r, w in rows)
    Ci = np.linalg.pinv(H); est = Ci @ g
    return float(est[0]), float(np.sqrt(max(Ci[0, 0], 0)))

def look_elsewhere(f, se, q=0.05):
    """Benjamini-Hochberg over all cells: z = share / se (one-sided), q-values; called = q-value <= q."""
    z = np.where(se > 0, f / np.maximum(se, 1e-12), 0.0); p = norm.sf(z); n = len(p); o = np.argsort(p)
    qv = np.empty(n); prev = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * n / (r + 1)); qv[i] = prev
    return qv, qv <= q

def gof(f, a, b, P, R):
    rl = (R["lev"] - a - b * (P @ f)) * np.sqrt(R["Wl"]); nl = int((R["Wl"] > 0).sum())
    rc = np.concatenate([(R["obs"][:, j] - R["Qx"][:, :, j] @ f) * np.sqrt(R["Wc"][:, j]) for j in range(2)]); nc = int((R["Wc"] > 0).sum())
    dof = max(nl + nc - P.shape[1] - 2, 1)
    return dict(chi2_red=round(float((rl ** 2).sum() + (rc ** 2).sum()) / dof, 4), out4_share=round(float(((np.abs(rl) > 4).sum() + (np.abs(rc) > 4).sum()) / max(nl + nc, 1)), 6),
                chi2_red_levels=round(float((rl ** 2).sum()) / max(nl - P.shape[1] - 2, 1), 4))

def gaussian_in_f(y, P, NR, SIG, G, f, s, phi=None):
    """Precision Hf and linear term b of the log-likelihood in f, the shift s marginalized (flat prior)."""
    ok = y["n"] > 0; lev = np.where(ok, y["m"] / np.maximum(y["n"], 1), 0.0)
    Rv = P * (1 - P) / np.maximum(NR, 1.0); pm = np.clip(P @ f + s, 0.01, 0.99)
    V = (PHI_B if phi is None else phi) * pm * (1 - pm) / np.maximum(y["n"], 1) + (SIG * G[None, :] + Rv) @ (f ** 2) + 1e-6
    w = np.where(ok, 1.0 / V, 0.0); C = P.shape[1]
    X = np.column_stack([P, np.ones(len(P))]); H = (X * w[:, None]).T @ X; c = (X * w[:, None]).T @ lev
    hss = max(H[C, C], 1e-12)
    Hf = H[:C, :C] - np.outer(H[:C, C], H[C, :C]) / hss          # Schur complement: s integrated out
    b = c[:C] - H[:C, C] * c[C] / hss
    return Hf, b

def _trunc_normal(mu, sd, lo, hi, rng):
    if hi - lo < 1e-15: return lo
    a, z = ndtr((lo - mu) / sd), ndtr((hi - mu) / sd)
    if z - a < 1e-12:                                            # all mass beyond one end: take the nearer bound
        return lo if abs(lo - mu) < abs(hi - mu) else hi
    u = rng.uniform(a, z); return float(np.clip(mu + sd * ndtri(u), lo, hi))

def sample(y, P, NR, SIG, G, f0, s0, n_sweeps=1500, burn=300, thin=5, seed=0, pairs_per_sweep=None, phi=None):
    rng = np.random.default_rng(seed); C = P.shape[1]
    Hf, b = gaussian_in_f(y, P, NR, SIG, G, f0, s0, phi=phi)
    f = np.clip(np.asarray(f0, float), 0, None); f = f / f.sum(); g = b - Hf @ f   # g = gradient of log L at f
    K = pairs_per_sweep or 4 * C; out = []
    for sw in range(n_sweeps):
        for _ in range(K):
            i, j = rng.choice(C, 2, replace=False)
            a = Hf[i, i] + Hf[j, j] - 2 * Hf[i, j]
            if a <= 1e-12: continue
            mu = (g[i] - g[j]) / a; t = _trunc_normal(mu, 1 / np.sqrt(a), -f[i], f[j], rng)
            if t == 0: continue
            f[i] += t; f[j] -= t; g -= t * (Hf[:, i] - Hf[:, j])
        if sw >= burn and (sw - burn) % thin == 0: out.append(f.copy())
    return np.array(out)

def load_ref(ref_dir=None):
    """The development reference: units, levels P, class maps, reference calls, class counts, person spread, and its record (types, lineages)."""
    d = ref_dir or REF_DIR; meta = json.load(open(os.path.join(d, VERSION + ".json"), encoding="utf-8")); z = lambda k: np.load(os.path.join(d, f"{VERSION}_{k}.npz"))
    u = z("units"); q = {k: z(k)[k] for k in ("Q_held", "Q_unm", "Q_loose")}   # three parts, each under the edit route's file size
    R = dict(meta=meta, units=u["units"].astype(np.int64), axis=u["axis"].astype(bool), P=z("P")["P"].astype(np.float64),
             Q=np.stack([q["Q_held"], q["Q_unm"], q["Q_loose"]], 2).astype(np.float64), N=z("N")["N"].astype(np.float64),
             Nc=np.maximum(z("Nc")["Nc"].astype(np.float64), 1.0), SIG=z("SIG")["SIG"].astype(np.float64), G=np.array(meta["G"], float), types=meta["types"])
    return R

def jackknife(y, R, nb=NB, phi=None):
    """Block jackknife: the units in nb contiguous blocks, the shares refitted with one block left out; returns the share covariance."""
    U = len(R["P"]); edges = np.linspace(0, U, nb + 1).astype(int); fs = []
    for k in range(nb):
        sl = np.ones(U, bool); sl[edges[k]:edges[k + 1]] = False
        fs.append(fit_all({x: v[sl] for x, v in y.items()}, R["P"][sl], R["Q"][sl], R["N"][sl], R["SIG"][sl], R["G"], R["axis"][sl], NRc=R["Nc"][sl], phi=phi)[0])
    fs = np.array(fs); return (nb - 1) / nb * ((fs - fs.mean(0)).T @ (fs - fs.mean(0)))

def measure_phi(C, units=None, min_calls=10):
    """P6 (NOISEKIT, 2026-12-08): the sample's own overdispersion from its two read halves, replacing the fixed PHI. Per unit with >= min_calls
    calls in each half: (p_a - p_b)^2 against its binomial expectation p(1-p)(1/n_a + 1/n_b) at the pooled level; phi = their summed ratio.
    It is the same unit-level overdispersion the share fit's variance needs (copies, within-unit heterogeneity, the meter's extra noise).
    The split is the counter's own random halves, so the person and the cell mix cancel (CMB half-mission noise map). Never below 1."""
    g = lambda k: np.asarray(C[k], np.float64) if units is None else np.asarray(C[k], np.float64)[units]
    ma, ca, mb, cb = g("meth_a"), g("calls_a"), g("meth_b"), g("calls_b")
    for mc in sorted({min_calls, 5, 3, 2}, reverse=True):   # edit 380a: thin samples are measured at fewer calls per half before giving up
        if mc > min_calls: continue
        ok = (ca >= mc) & (cb >= mc)
        if ok.sum() >= 200: break
    if ok.sum() < 200: return dict(phi=None, measured=False, units=int(ok.sum()), min_calls=2,
                                   note=f"not measurable: fewer than 200 units with 2 calls in each read half; the counting floor {PHI} used, so share intervals carry no copy noise")
    min_calls = mc
    pa, pb = ma[ok] / ca[ok], mb[ok] / cb[ok]; p = (ma[ok] + mb[ok]) / (ca[ok] + cb[ok]); ev = p * (1 - p) * (1 / ca[ok] + 1 / cb[ok])
    keep = ev > 0; d2 = float(((pa - pb) ** 2)[keep].sum()); Nt = (ca[ok] + cb[ok])[keep]; ratio = d2 / ev[keep].sum()
    for _ in range(20):   # the pooled level comes from the same calls: E[p(1-p) read] = p(1-p) (1 - phi/N), exact counting statistics, solved for phi
        new = d2 / float((ev[keep] / np.clip(1 - ratio / Nt, 0.05, None)).sum())
        if abs(new - ratio) < 1e-7: ratio = new; break
        ratio = new
    return dict(phi=max(ratio, 1.0), phi_raw=round(ratio, 4), measured=True, units=int(keep.sum()), min_calls=int(min_calls), note="measured from the sample's two read halves")

def sample_from_counts(C):
    """The sample's per-unit counts as the Law Sphere's counter holds them (meth/calls in two read halves, held/unwritten/loose molecules)."""
    g = lambda k: np.asarray(C[k], np.float64)
    return {"m": g("meth_a") + g("meth_b"), "n": g("calls_a") + g("calls_b"), "h": g("held"), "z": g("unm"), "l": g("loose")}

def read(C, route="cellular mixture", ref_dir=None, sweeps=400, seed=0):
    """Every tool on one sample. C: the Law Sphere counter's per-unit counts (dict of arrays over all units). route: the intake's route
    ('cell-free', 'cellular mixture' or 'named cell'); on the cell-free route each cell is also placed against its healthy-plasma range."""
    t0 = time.time(); R = load_ref(ref_dir); T = R["types"]; grp = R["meta"]["lineage_group"]; nC = len(T)
    Y = sample_from_counts(C); y = {k: v[R["units"]] for k, v in Y.items()}
    PH = measure_phi(C, R["units"]); ph = PH["phi"] if PH["phi"] is not None else PHI
    if (y["n"] > 0).sum() < 1000: return dict(status="NOT_RUN", label=DEV_LABEL, reason=f"{int((y['n'] > 0).sum())} reference units with calls (fewer than 1,000)")
    f, se_f, a, b, W = fit_all(y, R["P"], R["Q"], R["N"], R["SIG"], R["G"], R["axis"], NRc=R["Nc"], phi=ph)
    Cv = jackknife(y, R, phi=ph); se = np.sqrt(np.clip(np.diag(Cv), 0, None))
    qv, called = look_elsewhere(f, se); fit_q = gof(f, a, b, R["P"], W)
    S = sample(y, R["P"], R["N"], R["SIG"], R["G"], f, a, n_sweeps=sweeps, burn=sweeps // 4, thin=3, seed=seed, phi=ph)
    # 2026-12-06 (EDIT358 KNOWN ANSWER, first run not met): non-negative shares put noise mass on the absent cells, and the sum-to-one scaling
    # then shaves the same fraction (~2 %) off every real cell. The headline share of a CALLED cell is therefore refitted on the called cells
    # only (presence and calling stay decided on the all-cell fit, so the zero control is unchanged); the all-cell share is kept as share_all.
    sup = [k for k in range(nC) if called[k] and f[k] > 0 and f[k] >= 2 * se[k]]; f_on = np.zeros(nC); se_on = np.zeros(nC)
    Son = None; se_jk_on = np.zeros(nC)
    if len(sup) >= 2:
        fs_, ses_, a_on, _, _ = fit_all(y, R["P"][:, sup], R["Q"][:, sup], R["N"][:, sup], R["SIG"][:, sup], R["G"][sup], R["axis"], NRc=R["Nc"][:, sup], phi=ph)
        f_on[sup] = fs_; se_on[sup] = ses_
        # 2026-12-08 (edit 376, DECONV-INTERVAL, F673): the interval and se of a called cell come from the SAME fit as its headline share:
        # the block jackknife and the sampler are run on the called-cell refit (before, both ran on the all-cell fit, centred on share_all)
        Ron = dict(R, P=R["P"][:, sup], Q=R["Q"][:, sup], N=R["N"][:, sup], SIG=R["SIG"][:, sup], G=R["G"][sup], Nc=R["Nc"][:, sup])
        se_jk_on[sup] = np.sqrt(np.clip(np.diag(jackknife(y, Ron, phi=ph)), 0, None))
        Son = sample(y, Ron["P"], Ron["N"], Ron["SIG"], Ron["G"], fs_, a_on, n_sweeps=sweeps, burn=sweeps // 4, thin=3, seed=seed, phi=ph)
    H = (R["meta"].get("healthy_plasma") or {}).get("ranges") or {}
    cells = []
    for k, t in enumerate(T):
        sib = [j for j in range(nC) if grp[j] == grp[k]]; e_ilc, s_ilc = ilc(k, sib, f, R["P"], a, b, W)
        lin_sh = float(f[sib].sum()); lin_se = float(np.sqrt(max(Cv[np.ix_(sib, sib)].sum(), 0)))
        refit = k in sup and len(sup) >= 2
        Sk = Son[:, sup.index(k)] if (refit and Son is not None) else S[:, k]
        row = dict(cell=t, share=round(float(f_on[k] if refit else f[k]), 5), share_all=round(float(f[k]), 5), share_basis="refit on called cells" if refit else "all-cell fit",
                   se=round(float(se_jk_on[k] if refit else se[k]), 5), se_all=round(float(se[k]), 5), se_refit=round(float(se_on[k]), 5), se_fisher=round(float(se_f[k]), 5), present=bool(f[k] > 0 and f[k] >= 2 * se[k]),
                   q=round(float(qv[k]), 5), called_after_look_elsewhere=bool(called[k]),
                   interval_05=round(float(np.quantile(Sk, 0.05)), 5), interval_med=round(float(np.median(Sk)), 5), interval_95=round(float(np.quantile(Sk, 0.95)), 5),
                   interval_basis="sampler on the called-cell refit" if (refit and Son is not None) else "sampler on the all-cell fit",
                   interval_all_05=round(float(np.quantile(S[:, k], 0.05)), 5), interval_all_95=round(float(np.quantile(S[:, k], 0.95)), 5),
                   filter_share=round(e_ilc, 5), filter_se=round(s_ilc, 5), lineage=[T[j] for j in sib], lineage_share=round(lin_sh, 5), lineage_se=round(lin_se, 5),
                   class_profile_measured=bool(R["meta"]["has_classes"][k]))
        h = H.get(t)
        if h and route == "cell-free":
            sd = max(h["share_sd"], 1e-6); fsd = max(h["ilc_sd"], 1e-6)
            row.update(healthy_plasma_share=[round(h["share_q05"], 5), round(h["share_med"], 5), round(h["share_q95"], 5)], excess=round(float(f[k]) - h["share_med"], 5),
                       excess_z=round((float(f[k]) - h["share_med"]) / float(np.hypot(sd, se[k])), 2), filter_excess_z=round((e_ilc - h["ilc_med"]) / float(np.hypot(fsd, s_ilc)), 2),
                       above_healthy_plasma=bool(f[k] > h["share_q95"] and (f[k] - h["share_med"]) >= 2 * float(np.hypot(sd, se[k]))))
        cells.append(row)
    cells.sort(key=lambda r: -r["share"])
    lin = {}
    for k in range(nC):
        g = grp[k]
        if g not in lin: sib = [j for j in range(nC) if grp[j] == g]; lin[g] = dict(members=[T[j] for j in sib], share=round(float(f[sib].sum()), 5), se=round(float(np.sqrt(max(Cv[np.ix_(sib, sib)].sum(), 0))), 5))
    return dict(status="OK", label=DEV_LABEL, reference=R["meta"]["version"], route=route, units_read=int((y["n"] > 0).sum()), units=int(len(y["n"])),
                overdispersion=PH, instrument=dict(a=round(a, 5), b=round(b, 5), note="Koide's null channel: the laboratory's level line read from the axis units"),
                goodness_of_fit=fit_q, cells=cells, lineages=sorted(lin.values(), key=lambda r: -r["share"]),
                present=[r["cell"] for r in cells if r["present"] and r["called_after_look_elsewhere"]], secs=round(time.time() - t0, 1))
