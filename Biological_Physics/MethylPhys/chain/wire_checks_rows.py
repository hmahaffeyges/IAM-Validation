#!/usr/bin/env python3
"""wire_checks_rows.py - planted checks of the rows round (build 2026-12-12, tag WIRE_ROWS): V03, D09, J03, T10.
Each check's question, options and bars are written in its docstring BEFORE its first run; a failure is a cause to find in the code, never a
bar to move. Verdicts use the agreed comparisons at k = 2 (compare, differs_from_zero, a rate within 2 binomial standard errors of its
expected value). Every law value comes from stage_law_constants; synthetic data only.
    python3 wire_checks.py W_LAG W_D09 W_J03 W_T10
"""
import math, os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

P_IN = math.erf(2.0 / math.sqrt(2.0))      # coverage of a k = 2 interval
RETIRED = ("healthy", "iam-a", "met-a", "c-score")


def _cmp(est, target, u, k=2.0): return bool(abs(est - target) <= k * u)
def _dz(est, u, k=2.0): return bool(abs(est) > k * u)
def _rate(hits, n, p):
    se = math.sqrt(p * (1 - p) / n); return bool(abs(hits / n - p) <= 2 * se), round(hits / n, 4), round(se, 4)
def _mean_sem(v):
    v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
def _clean(rec): t = json.dumps(rec, default=str).lower(); return [w for w in RETIRED if w in t]


# ------------------------------------------------------------------------------------------------ V03 copy-timing lag
def W_LAG(seeds=40, n_cpg=3000, depth=10, tau=0.8, L=0.16, cycle=24.0):
    """V03 copy-timing lag layer (stage_sphere_inputs.copy_lag). Question: what restore time does a sample's nascent-strand time course read,
    on the law's mature level, and what share of held loss does the lag carry in a dividing population?
    Options: O1 as on main: not wired (no layer); O2 the layer as built (restore time by maximum likelihood on the law's mature level; late
    plateau against the law; lag share from a measured cycle time).
    Planted: 3,000 held CpGs, looseness x ~ Beta(1.3, 6) clipped to [0.01, 0.95], L 0.16; each CpG's mature marked level 1 - loss_of_eps(
    EPS_LAB(EPS_DOMAIN(x, L))); time points 0.25, 0.5, 1, 2, 4, 8, 16 h; calls per CpG and time Poisson(10); marked calls binomial at
    (1 - q_i)(1 - exp(-t / tau)), tau planted 0.8 h (a test value, no physical claim); 40 seeds.
    BARS (written before the first run):
      a1  mean read tau over seeds compare 0.8 within 2 sem.
      a2  share of seeds with |tau_read - 0.8| <= 2 se_read compare P_IN (0.9545) within 2 binomial se.
      b1  law arm: mean late-plateau loss ratio compare 1 within 2 sem.
      b2  mature loss planted at 1.3 x each CpG's law loss: mean (ratio - known) compare 0 within 2 sem, known = each seed's planted expected
          late losses over the layer's own expected late losses at its read tau; and the mean ratio exceeds 1 by more than 2 sem.
      c   lag_loss at the read tau and a 24 h cycle equals (1/2)(1/T_c) of the numerical integral of P exp(-t / tau) over one cycle to a
          relative 1e-8; without a cycle time the share reads NOT_READ and lag_loss is 0.
      d   no time course: NOT_AVAILABLE; no retired name or 'healthy' in any record.
    Choice rule: O2 if every bar is met (main has nothing: not wired); else not wired and the failure reported."""
    import stage_sphere_inputs as SI, stage_law_constants as LC, stage_law_sphere as LS
    from scipy.integrate import quad
    T = np.array([0.25, 0.5, 1, 2, 4, 8, 16], float); taus, cov, r_law, d_hi, r_hi, recs = [], 0, [], [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(3000 + s); x = np.clip(rng.beta(1.3, 6.0, n_cpg), 0.01, 0.95)
        e = np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(x, L)), float); q = np.asarray(LS.loss_of_eps(e), float)
        for arm, qq in (("law", q), ("hi", np.clip(1.3 * q, 0, 1))):
            M = np.zeros(len(T)); N = np.zeros(len(T)); Eexp = np.zeros(len(T))
            for j, t in enumerate(T):
                nn = rng.poisson(depth, n_cpg); p = (1 - qq) * (1 - math.exp(-t / tau)); M[j] = rng.binomial(nn, p).sum(); N[j] = nn.sum(); Eexp[j] = (nn * (1 - p)).sum()
            r = SI.copy_lag(T, M, N, x=x, L=L, cycle_hours=(cycle if s == 0 else None)); recs.append(r)
            if r.get("status") != "OK": return False, dict(seed=s, arm=arm, record=r)
            tr, se = r["restore_time_hours"], r["restore_time_hours_se"]; lp = r.get("late_plateau") or {}
            if arm == "law":
                taus.append(tr); cov += int(abs(tr - tau) <= 2 * se); r_law.append(lp.get("loss_ratio", np.nan))
            else:
                late = T >= 5 * tr; P = r["mature_level_law"]; ex = float(np.sum(N[late] * (1 - P * (1 - np.exp(-T[late] / tr)))))
                known = float(Eexp[late].sum() / ex); r_hi.append(lp.get("loss_ratio", np.nan)); d_hi.append(lp.get("loss_ratio", np.nan) - known)
    mt, st = _mean_sem(taus); a1 = _cmp(mt, tau, st); a2 = _rate(cov, seeds, P_IN)
    ml, sl = _mean_sem(r_law); b1 = _cmp(ml, 1.0, sl); md, sd_ = _mean_sem(d_hi); mh, sh = _mean_sem(r_hi); b2 = _cmp(md, 0.0, sd_) and (mh - 1) > 2 * sh
    r0 = recs[0]; P0, t0 = r0["mature_level_law"], r0["restore_time_hours"]
    num = 0.5 * quad(lambda t: P0 * math.exp(-t / t0), 0, cycle, epsabs=0, epsrel=1e-12)[0] / cycle; lay = SI.lag_loss(P0, t0, cycle)
    c = abs(lay / num - 1) <= 1e-8 and (recs[2].get("lag_share") or {}).get("status") == "NOT_READ" and SI.lag_loss(P0, t0, None) == 0.0
    na = SI.copy_lag(None, None, None); d = na.get("status") == "NOT_AVAILABLE" and not _clean(recs + [na])
    ok = a1 and a2[0] and b1 and b2 and c and d
    return ok, dict(tau_planted=tau, tau_mean=round(mt, 5), tau_sem=round(st, 5), a1=a1, a2_coverage=a2, b1_ratio=(round(ml, 5), round(sl, 5), b1),
                    b2=dict(mean_ratio=round(mh, 5), sem=round(sh, 5), mean_minus_known=round(md, 5), sem_diff=round(sd_, 5), met=b2),
                    c=dict(layer=lay, quadrature=num, met=c), d=d, lag_share_seed0=r0.get("lag_share"), choice=("O2 (the layer, wired)" if ok else "not wired"))


# ------------------------------------------------------------------------------------------------ D09 neighbor protection
def _d09_world(rng, n=120000, L=0.16, kappa=0.8, meter=0.003, extra=0.0, lam=3.4, depth=60):
    import stage_neighbor_protection as NP, stage_law_constants as LC
    mean_len = {"held": 25, "unm": 6, "loose": 40}; nxt = {"held": (("unm", "loose"), (0.7, 0.3)), "unm": (("held", "loose"), (0.8, 0.2)), "loose": (("held", "unm"), (0.6, 0.4))}
    cls = np.empty(n, dtype=object); i = 0; c = "held"
    while i < n:
        k = int(rng.geometric(1.0 / mean_len[c])); cls[i:i + k] = c; i += k; opts, pr = nxt[c]; c = opts[int(rng.choice(2, p=pr))]
    held = (cls == "held") * 6.0; unm = (cls == "unm") * 6.0; loose = (cls == "loose") * 6.0
    d = NP.distance_to_held(NP.unit_classes(held, unm, loose)); x = np.clip(NP.window_looseness(held, unm, loose), 1e-6, 1.0)
    opp = np.where(cls == "unm", rng.poisson(depth, n), 0).astype(float)
    p = np.asarray(LC.STRAY_DOMAIN(x, L, kappa), float) * (1 + extra * np.exp(-np.minimum(d, 10 ** 6) / lam)) + meter
    strays = rng.binomial(opp.astype(np.int64), np.clip(np.nan_to_num(p), 0, 1)).astype(float)
    return held, unm, loose, strays, opp, d, x


def W_D09(seeds=8, L=0.16, kappa=0.8, meter=0.003):
    """D09 protection of unmethylated CpGs by neighbors (stage_neighbor_protection.read). Question: do strays fall off with distance from held
    territory, and is that fall-off already the law's domain term? Options: O1 as on main, a research reading outside the chain; O2 no
    separate reading, the fall-off is the law's domain term (STRAY_DOMAIN through each CpG's counted looseness); O3 a reading of its own.
    The choice between them needs atlas libraries (the row's job: the law's curve reproduces the measured b 0.687 and lambda 3.4 at k = 2);
    this check tests the machinery that job uses, on synthetic samples.
    Planted: 120,000 units in runs (held mean 25, unmethylated mean 6, loose mean 40 units; transitions fixed), 6 CpGs per unit of its
    class; calls at unmethylated units Poisson(60); L 0.16, kappa 0.8, meter 0.003; law arm: strays binomial at STRAY_DOMAIN(x, L, kappa) +
    meter, x each unit's counted reach-60 looseness; departure arm: the law's stray level x (1 + 0.7 exp(-d / 3.4)) + meter, d the units to
    the nearest held unit. 8 seeds per arm; bootstrap 200 over 200 unit blocks.
    BARS (written before the first run):
      B1  law arm: mean over seeds of the difference in b (observed minus law) compare 0 within 2 sem.
      B2  law arm: per seed, Pearson chi-square of the observed per-distance strays against the law's expected (d = 1..30, distances with
          calls); its mean over seeds compare the mean number of distances with calls (its expectation) within 2 sem.
      B3  departure arm: every seed's difference in b differs from zero at k = 2 by its own bootstrap uncertainty (8/8), and is positive.
      B4  law arm: sd over seeds of the difference in b over the mean bootstrap uncertainty lies in 1 +/- 2/sqrt(2 (8 - 1)).
      B5  no retired name or 'healthy' in any record.
    Choice rule: the machinery is accepted if B1-B5 are met; the row's option stays O1 (as on main, not on the button) until the job reads
    the atlas libraries; met there: O2 (retired as a separate reading); not met: O1 stays research."""
    import stage_neighbor_protection as NP
    db, ub, chi, dep, recs, nbin = [], [], [], [], [], []
    for s in range(seeds):
        for arm, extra in (("law", 0.0), ("dep", 0.7)):
            rng = np.random.default_rng(9000 + 2 * s + (arm == "dep"))
            held, unm, loose, strays, opp, d, x = _d09_world(rng, L=L, kappa=kappa, meter=meter, extra=extra)
            r = NP.read(held, unm, loose, strays, opp, L, kappa, meter, boot=200, seed=s); recs.append(r)
            if r.get("status") != "OK": return False, dict(seed=s, arm=arm, record=r)
            if arm == "law":
                db.append(r["difference"]["b"]); ub.append(r["difference"]["b_se"])
                cls = NP.unit_classes(held, unm, loose); u = np.where((cls == "unm") & (opp > 0) & (d >= 1) & (d <= NP.DMAX))[0]
                So, Oo = NP._sums(d, strays, opp, u); Se, _ = NP._sums(d, NP.law_expected(x, opp, L, kappa, meter), opp, u); k = Se > 0
                chi.append(float(np.sum((So[k] - Se[k]) ** 2 / (Se[k] * (1 - Se[k] / Oo[k]))))); nbin.append(int(k.sum()))
            else: dep.append((r["difference"]["b"], r["difference"]["b_se"]))
    mb, sb = _mean_sem(db); B1 = _cmp(mb, 0.0, sb); mc, sc = _mean_sem(chi); B2 = _cmp(mc, float(np.mean(nbin)), sc)
    B3 = all(_dz(b, u) and b > 0 for b, u in dep); ratio = float(np.std(db, ddof=1) / np.mean(ub)); w = 2 / math.sqrt(2 * (seeds - 1)); B4 = 1 - w <= ratio <= 1 + w
    B5 = not _clean(recs); ok = B1 and B2 and B3 and B4 and B5
    return ok, dict(B1=(round(mb, 5), round(sb, 5), B1), B2=(round(mc, 3), round(sc, 3), float(np.mean(nbin)), B2), B3=dict(per_seed=[(round(b, 4), round(u, 4)) for b, u in dep], met=B3),
                    B4=(round(ratio, 3), [round(1 - w, 3), round(1 + w, 3)], B4), B5=B5, law_curve_seed0=recs[0].get("law"), observed_seed0=recs[0].get("observed"),
                    choice="machinery accepted; O1 (as on main) until the atlas job" if ok else "machinery not accepted")


# ------------------------------------------------------------------------------------------------ J03 foreign template fit (arrays)
SU = {"I_low": 0.015, "I_high": 0.02, "II_low": 0.02, "II_high": 0.025}

def W_J03(n=200):
    """J03 foreign DNA template fit on arrays (stage_toolkit.foreign_cell). Question: does a template not in the atlas (placenta) explain part of
    an array sample, at which call line? Options: O1 as on main: development flag --dev-foreign, NNLS with the blood groups, called at
    f > 3 se; O2 the same fit called at the agreed k = 2 (f > 2 se); (the law-built unknown column of AT18 was decided against: AT18 B3).
    Planted: the template file's sites, blood groups' profiles and template (Runtime Matrices/Development/dev_foreign_placenta_EPIC_v1.json);
    blood shares Dirichlet(1) over the groups, foreign share 0, 0.02, 0.05 (200 arrays each); per-site noise normal at the fit's own s_i
    (s_for at the template level with the per-site uncertainties SU), not clipped, so the planted answer is exact.
    BARS (written before the first run):
      B1  false calls at share 0 compare each line's one-sided normal rate (O1 1 - Phi(3), O2 1 - Phi(2)) within 2 binomial se.
      B2  at share 0.05, coverage of f +/- 2 se compare P_IN within 2 binomial se (the fit's own uncertainty; the same for both lines).
      B3  detection at 0.02 and 0.05 reported; one line is better only if its detection differs from the other's at k = 2.
    Choice rule: lines meeting B1 and B2; main (O1) wins ties; O2 only if O1 fails B1 or O2 is better by B3. Development flag either way."""
    import pandas as pd, stage_toolkit as DS
    T = DS._json("dev_foreign_placenta_EPIC_v1.json"); B = DS._bc(); sites = pd.Index(T["sites"])
    prof = pd.DataFrame(T["blood_profiles"], index=sites)[B["groups"]]; tmpl = pd.Series(T["template"], index=sites, dtype="float64")
    ok_ = prof.notna().all(1) & tmpl.notna(); prof, tmpl = prof[ok_], tmpl[ok_]
    s = DS.s_for(prof.index, tmpl.values, SU).values; rng = np.random.default_rng(20261212); G = len(B["groups"]); res = {}
    from scipy.stats import norm
    for ff in (0.0, 0.02, 0.05):
        c3 = c2 = cov = 0
        for _ in range(n):
            fb = rng.dirichlet(np.ones(G)) * (1 - ff); y = prof.to_numpy() @ fb + ff * tmpl.to_numpy() + rng.normal(0, 1, len(s)) * s
            r = DS.foreign_cell(pd.Series(y, index=prof.index), su=SU, line=3.0)
            if r.get("status") != "OK": return False, dict(record=r)
            f, se = r["f"], r["se"]; c3 += int(r["called"]); c2 += int(np.isfinite(se) and se > 0 and f > 2 * se); cov += int(abs(f - ff) <= 2 * se)
        res[ff] = dict(line3=c3 / n, line2=c2 / n, coverage=cov / n, n=n)
    B1 = dict(O1=_rate(int(round(res[0.0]["line3"] * n)), n, float(norm.sf(3))), O2=_rate(int(round(res[0.0]["line2"] * n)), n, float(norm.sf(2))))
    B2 = _rate(int(round(res[0.05]["coverage"] * n)), n, P_IN)
    def better(ff):
        a, b = res[ff]["line2"], res[ff]["line3"]; se = math.sqrt(max(a * (1 - a) + b * (1 - b), 1e-12) / n); return _dz(a - b, se) and a > b
    B3 = {str(ff): better(ff) for ff in (0.02, 0.05)}
    O1_ok, O2_ok = B1["O1"][0] and B2[0], B1["O2"][0] and B2[0]
    choice = "O1 (as on main: development flag, line 3)" if O1_ok and not any(B3.values()) else ("O2 (line 2)" if O2_ok else "none met: main stays, reported open")
    return bool(O1_ok or O2_ok), dict(sites=int(len(s)), rates={str(k): v for k, v in res.items()}, B1=B1, B2=B2, B3_line2_better=B3, choice=choice)


# ------------------------------------------------------------------------------------------------ T10 cross-calibration
def _ba_coverage_exact(n, z=1.959963984540054):
    """Expected share of new normal differences inside limits mean +/- z sd estimated from n normal differences (independent quadrature)."""
    from scipy.stats import norm, chi2
    gx, gw = np.polynomial.hermite_e.hermegauss(60); gw = gw / gw.sum()
    qs = (np.arange(400) + 0.5) / 400; s = np.sqrt(chi2.ppf(qs, n - 1) / (n - 1)); m = gx / math.sqrt(n)
    M, S = np.meshgrid(m, s, indexing="ij"); C = norm.cdf(M + z * S) - norm.cdf(M - z * S)
    return float((C.mean(1) * gw).sum())


def _t10_series(rng, G=12, per=5, Na=200000, Nb=100000, bias=0.0, x=None):
    import stage_law_constants as LC
    n = G * per; grp = np.repeat(np.arange(G), per); L = 0.16
    xx = np.full(n, float(LC.L_STAR)) if x is None else x; eps = np.asarray(LC.EPS_DOMAIN(xx, L), float)
    w_person = float(LC.SD_PERSON_LND_BARE)   # the law module's person width, passed through
    off = np.exp(rng.normal(0, w_person, n) + rng.normal(0, 0.05, G)[grp])
    pa = np.asarray(LC.EPS_LAB(eps), float) * off; pb = pa * math.exp(bias)
    a = np.asarray(LC.A_CONTROL_FREE(rng.binomial(Na, pa) / Na, eps), float); b = np.asarray(LC.A_CONTROL_FREE(rng.binomial(Nb, pb) / Nb, eps), float)
    return a, b, grp


def W_T10(R=200, boot=500):
    """T10 cross-calibration of two methods (stage_cross_calibration.bland_altman). Question: do two routes to the same reading (for example the
    whole-sample and sorted-cell routes of the maintenance error rate on sorted libraries) agree? Options: O1 as on main: not wired (main has
    nothing); O2 a commissioning record of the agreement (bias and 95 % limits by bootstrap by cell type), never a reading of a sample.
    Planted: 200 series of 60 libraries (12 cell types x 5); each library's held error EPS_DOMAIN(l*, 0.16) on the law with a person offset
    (ln normal at the law module's person width) and a cell-type offset (ln normal 0.05), shared by both routes; route a 200,000 and route b
    100,000 opportunities, losses binomial at the laboratory's level; readings A_CONTROL_FREE; null arm bias 0, bias arm ln 1.04 on route b.
    BARS (written before the first run):
      B1  null arm: share of series whose bias is consistent with 0 at k = 2 compare P_IN within 2 binomial se.
      B2  bias arm: mean bias over series compare ln 1.04 within 2 sem.
      B3  null arm: 60 new libraries per series; mean share inside that series' limits compare the exact expected coverage of limits estimated
          from 60 normal differences (independent quadrature) within 2 sem.
      B4  no retired name or 'healthy' in the record; the command line writes the same record from a table.
    Choice rule: O2 machinery accepted if B1-B4 are met; the commissioning record itself is written by the row's job on the stored atlas bundles
    (bias consistent with 0: the record; else the bias is stated and the routes stay development)."""
    import stage_cross_calibration as XC, tempfile, pandas as pd
    rng = np.random.default_rng(20261213); agree = 0; biases = []; covs = []; recs = []
    for r in range(R):
        a, b, g = _t10_series(rng); rec = XC.bland_altman(a, b, g, boot=boot, seed=r); agree += int(rec["agree"]); recs.append(rec)
        a2, b2, _ = _t10_series(rng); d2 = np.log(b2) - np.log(a2); lo, hi = rec["limits_95"]; covs.append(float(np.mean((d2 >= lo) & (d2 <= hi))))
        a3, b3, g3 = _t10_series(rng, bias=math.log(1.04)); biases.append(XC.bland_altman(a3, b3, g3, boot=50, seed=r)["bias"])
    B1 = _rate(agree, R, P_IN); mb, sb = _mean_sem(biases); B2 = _cmp(mb, math.log(1.04), sb)
    cov_exact = _ba_coverage_exact(60); mc, sc = _mean_sem(covs); B3 = _cmp(mc, cov_exact, sc)
    a, b, g = _t10_series(np.random.default_rng(7)); p = os.path.join(tempfile.mkdtemp(), "pairs.csv"); o = p + ".json"
    pd.DataFrame(dict(whole=a, sorted=b, cell=g)).to_csv(p, index=False)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): XC.main([p, "--a", "whole", "--b", "sorted", "--group", "cell", "--out", o])
    cli = json.load(open(o)); direct = XC.bland_altman(a, b, g)
    B4 = not _clean(recs[:5] + [cli]) and cli["bias"] == direct["bias"] and cli["limits_95"] == direct["limits_95"]
    ok = B1[0] and B2 and B3 and B4
    return ok, dict(B1_agree_share=B1, B2=(round(mb, 6), round(sb, 6), round(math.log(1.04), 6), B2), B3=(round(mc, 5), round(sc, 5), round(cov_exact, 5), B3), B4=B4,
                    example=dict((k, recs[0][k]) for k in ("bias", "bias_se", "limits_95", "verdict")), choice=("O2 machinery accepted; record by the job" if ok else "not accepted"))


# ------------------------------------------------------------------------------------------------ the one button carries the layers
def _wired_block(name="WIRE_ROWS", which=1):
    """The source of the run_sample.py block marked '# >>> WIRE_ROWS' that writes bundle sphere_inputs (the second such block)."""
    src = open(os.path.join(HERE, "MethylPhys_Interface", "run_sample.py"), encoding="utf-8").read().split("\n"); out, on, k = [], False, 0
    for ln in src:
        if ln.strip().startswith(f"# >>> {name}"): k += 1; on = (k == which + 1)
        if on: out.append(ln)
        if on and ln.strip().startswith(f"# <<< {name}"): break
    import textwrap; return textwrap.dedent("\n".join(out))


def W_ROWS_WIRED():
    """The one button's WIRE_ROWS block (run_sample.py) runs the Law Sphere's input layers V01, V03, V04, V05 into bundle sphere_inputs. The
    block's own source is executed on a stand-in run record (o) and arguments (a); nothing is copied into the check.
    BARS (written before the first run):
      a  no inputs given: sphere_inputs carries dyad_triple NOT_AVAILABLE, copy_lag NOT_AVAILABLE, donor_pressure NOT_AVAILABLE, each with a
         reason; coin_by_type NOT_RUN when the Deconvolver detected no cell.
      b  planted inputs: a nascent-strand table (the W_LAG world, seed 0) and a hairpin table on the law; copy_lag and dyad_triple read OK and
         equal, number for number, a direct call of the stage function on the same pooled inputs.
      c  coin_by_type lists exactly the cells whose 95 % interval lies above 0; donor_pressure OK with a given ratio.
      d  no retired name or 'healthy' in sphere_inputs."""
    import types, tempfile, pandas as pd, stage_sphere_inputs as SI, stage_law_constants as LC, stage_law_sphere as LS
    code = _wired_block()
    if "sphere_inputs" not in code: return False, dict(reason="the WIRE_ROWS bundle block is not in run_sample.py")
    def run(o, a):
        ns = dict(o=o, a=a); exec(compile(code, "run_sample.py:WIRE_ROWS", "exec"), ns); return o["sphere_inputs"]
    A0 = types.SimpleNamespace(hairpin_pairs=None, nascent=None, cycle_hours=None, cycle_hours_se=None, donor_ratio=None, donor_ratio_se=None)
    s0 = run(dict(iam_a=dict(count=dict(loose_share=0.16))), A0)
    a_ok = all((s0.get(k) or {}).get("status") == "NOT_AVAILABLE" and (s0.get(k) or {}).get("reason") for k in ("dyad_triple", "copy_lag", "donor_pressure")) \
        and (s0.get("coin_by_type") or {}).get("status") == "NOT_RUN"
    rng = np.random.default_rng(3000); L = 0.16; n_cpg = 3000; x = np.clip(rng.beta(1.3, 6.0, n_cpg), 0.01, 0.95)
    q = np.asarray(LS.loss_of_eps(np.asarray(LC.EPS_LAB(LC.EPS_DOMAIN(x, L)), float)), float); rows = []
    for t in (0.25, 0.5, 1, 2, 4, 8, 16):
        nn = rng.poisson(10, n_cpg); mm = rng.binomial(nn, (1 - q) * (1 - math.exp(-t / 0.8))); rows.append(pd.DataFrame(dict(hours=t, meth=mm, calls=nn, x=x)))
    d = tempfile.mkdtemp(); nas = pd.concat(rows); nas.to_csv(os.path.join(d, "nascent.csv"), index=False)
    hp = pd.DataFrame(dict(nM=rng.binomial(40, (1 - q) ** 2), nH=0, nU=0, x=x)); hp["nH"] = rng.binomial(40 - hp.nM, np.clip(2 * q * (1 - q) / np.clip(1 - (1 - q) ** 2, 1e-12, 1), 0, 1)); hp["nU"] = 40 - hp.nM - hp.nH
    hp.to_csv(os.path.join(d, "hairpin.csv"), index=False)
    cells = [dict(cell="monocytes", share=0.6, interval_95=[0.5, 0.7]), dict(cell="b cells", share=0.0, interval_95=[0.0, 0.02])]
    A1 = types.SimpleNamespace(hairpin_pairs=os.path.join(d, "hairpin.csv"), nascent=os.path.join(d, "nascent.csv"), cycle_hours=24.0, cycle_hours_se=None, donor_ratio=5.6, donor_ratio_se=1.0)
    s1 = run(dict(iam_a=dict(count=dict(loose_share=L)), cell_shares=dict(cells=cells)), A1)
    g = nas.groupby("hours")[["meth", "calls"]].sum().sort_index()
    direct = SI.copy_lag(g.index.to_numpy(float), g["meth"].to_numpy(float), g["calls"].to_numpy(float), x=nas["x"].to_numpy(float), L=L, weights=nas["calls"].to_numpy(float), cycle_hours=24.0)
    dyad = SI.dyad_triple(hp.nM.to_numpy(), hp.nH.to_numpy(), hp.nU.to_numpy(), x=hp.x.to_numpy(), L=L)
    b_ok = s1["copy_lag"].get("status") == "OK" and s1["copy_lag"] == direct and s1["dyad_triple"].get("status") == "OK" and s1["dyad_triple"] == dyad
    c_ok = sorted((s1["coin_by_type"].get("cells") or {}).keys()) == ["monocytes"] and s1["donor_pressure"].get("status") == "OK"
    d_ok = not _clean([s0, s1]); ok = a_ok and b_ok and c_ok and d_ok
    return ok, dict(a=a_ok, b=b_ok, c=c_ok, d=d_ok, tau_read=s1["copy_lag"].get("restore_time_hours"), dyad_H=(s1["dyad_triple"].get("shares") or {}).get("H"))


ROWS_CHECKS = dict(W_LAG=W_LAG, W_D09=W_D09, W_J03=W_J03, W_T10=W_T10, W_ROWS_WIRED=W_ROWS_WIRED)

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ROWS_CHECKS)):
        try: ok, info = ROWS_CHECKS[k]()
        except Exception as e:
            import traceback; ok, info = False, dict(error=repr(e)[:300], where=traceback.format_exc()[-800:])
        print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
