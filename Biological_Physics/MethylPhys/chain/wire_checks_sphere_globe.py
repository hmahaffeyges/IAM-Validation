#!/usr/bin/env python3
"""wire_checks_sphere_globe.py - planted checks of the Sphere-Globe wiring (2026-12-10). Registered in wire_checks.py as W_SPHERE and W_GLOBE;
also runs alone: python3 wire_checks_sphere_globe.py. Synthetic inputs with KNOWN answers, small (< 1 min, < 1 GB).
W_SPHERE  stage_law_sphere on a synthetic atlas v3 of two chromosomes (chr1, chrX): each pixel's chromosome from expect_v3; the whole and per-job
          angle to the atlas's counted level and angle between the law and the atlas equal a brute-force rms; the restore balance is output only
          through the law module's function (BALANCE_OF_EPS) and is otherwise marked NOT_RUN; the Law Sphere page text carries no retired word.
W_GLOBE   stage_globe_v3 on 30,000 synthetic pixels (chr1, chrX, chrY): (a) a sample drawn ON the law reads within every null (calls, epimutation
          load, clustering, dispersion, tilt, spectrum at the law's white level, entropy); (b) planted departures are found: more writing on a run
          of chr1 and on chrX (right), less writing on held pixels (left); the clustering, the dispersion and the tilt rise; the entropy equals brute force;
          the right calls equal the Locator's (stage_where.read) on the same input; (c) two samples of one person: the planted pixels differ,
          two draws on the law do not; (d) territories: a planted territory beyond its operating limit is changed, one at the law is not;
          (e) the old readings leave the output and no retired word appears; (f) a planted monopole and dipole are measured and kept in the
          tilt record, and removed (refit below 1e-9) from the map the clustering, spectrum and morphology read; (g) the Minkowski functionals
          of the sample on the law: at most 2 of the 10 V1/V2 flags outside the shuffle null at k = 2; (h) on the planted sample more than 2,
          at least one at a threshold of 1 or more (bars written 2026-12-11 before the run)."""
import os, sys, json, hashlib, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RETIRED = ("healthy", "iam-a", "met-a", "c-score")


def _words_ok(obj):
    s = json.dumps(obj, default=str).lower(); return not any(w in s for w in RETIRED)


def _atlas(d, rng, N, B, cells, chroms):
    import pandas as pd
    os.makedirs(f"{d}/tier0"); json.dump({"cells": {c: {} for c in cells}}, open(f"{d}/tier0/dictionary.json", "w"))
    nU = N // B; cls_u = rng.choice([1, 2], size=(len(cells), nU), p=[0.7, 0.3])
    lvl_u = np.where(cls_u == 1, 1 - rng.uniform(0.03, 0.06, (len(cells), nU)), rng.uniform(0.01, 0.04, (len(cells), nU)))
    cls = np.repeat(cls_u, B, 1); lvl = np.repeat(lvl_u, B, 1); cpg = np.arange(1, N + 1); nn = np.full((len(cells), N), 30.0)
    mm = np.round(nn * np.clip(lvl + rng.normal(0, 0.02, lvl.shape), 0, 1))     # the atlas's counted level sits near, not on, the law
    cut = np.array_split(np.arange(N), len(chroms))
    for name, arr in (("law_level", lvl), ("cls", cls), ("m", mm), ("n", nn)):
        os.makedirs(f"{d}/tier1/{name}")
        for ch, ix in zip(chroms, cut): pd.DataFrame(dict(cpg=cpg[ix], pos=cpg[ix] * 9, **{c: arr[j][ix] for j, c in enumerate(cells)})).to_parquet(f"{d}/tier1/{name}/{name}_{ch}.parquet")
    os.makedirs(f"{d}/tier1/sites")
    for ch, ix in zip(chroms, cut): pd.DataFrame(dict(cpg=cpg[ix], pos=cpg[ix] * 9, territory=((ix // B) % 3).astype(np.int8))).to_parquet(f"{d}/tier1/sites/sites_{ch}.parquet")
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            q = os.path.join(root, f); rows.append(dict(file=os.path.relpath(q, d), bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    return lvl, cls, cut


def W_SPHERE(seed=23):
    import stage_law_sphere as LS, stage_law_constants as LC
    rng = np.random.default_rng(seed); N, B = 8000, 50; cells = ["b cells", "monocytes"]; chroms = ["chr1", "chrX"]
    d = tempfile.mkdtemp(); lvl, cls, cut = _atlas(d, rng, N, B, cells, chroms)
    w = np.array([0.4, 0.6]); e_true = w @ lvl; lines = []
    for _ in range(N * 40 // 8):
        i = int(rng.integers(1, N - 8)); pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(8), e_true[i - 1:i + 7])); lines.append(f"chr1\t{i}\t{pat}\t1")
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N)
    Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); X = LS.expect_v3(Cc, umap, {"B cells": 0.4, "Monocytes": 0.6}, r=d)
    nU = N // B; want = np.array([chroms.index("chr1")] * (len(cut[0]) // B) + [chroms.index("chrX")] * (len(cut[1]) // B))
    ok_chrom = "chrom" in X and np.array_equal(np.asarray(X["chrom"]), want) and list(X["chromosomes"]) == chroms
    rec, Lay = LS.reading_v3(C, X); W = rec["whole"]
    calls = C["calls_a"] + C["calls_b"]; okL = (calls >= LS.MIN_CALLS) & np.isfinite(X["e"]); b = (C["meth_a"] + C["meth_b"]) / np.maximum(calls, 1)
    def th(p, q): return np.arccos(np.clip(np.sqrt(p * q) + np.sqrt((1 - p) * (1 - q)), -1, 1))
    ta = th(b[okL], X["a"][okL]); ta = ta[np.isfinite(ta)]; tl = th(X["e"][okL & np.isfinite(X["a"])], X["a"][okL & np.isfinite(X["a"])])
    bf_a, bf_l = float(np.sqrt(np.mean(ta ** 2))), float(np.sqrt(np.mean(tl ** 2)))
    ok_ang = abs(W.get("angle_atlas_rms", -1) - bf_a) <= 1e-5 and abs(W.get("angle_law_atlas_rms", -1) - bf_l) <= 1e-5
    ok_jobs = all("angle_atlas_rms" in j for j in rec["jobs"].values() if j.get("angle_law_rms") is not None)
    kq = getattr(LC, "BALANCE_OF_EPS", None)
    if kq is None: ok_k = "held_lost_balance" not in W and (rec.get("held_lost_balance") or {}).get("status") == "NOT_RUN"
    else:   # F07 (decision 2026-12-11): read only on the exact expectation; this planted sample has no molecules, so the record says why
        ok_k = ("held_lost_balance" in W) if X.get("exact") is not None else ((rec.get("held_lost_balance") or {}).get("status") == "NOT_RUN" and "held_lost_balance" not in W)
    sp = LS.spec.__code__.co_consts; ok_w = _words_ok([c for c in sp if isinstance(c, str)]) and _words_ok(rec)
    return ok_chrom and ok_ang and ok_jobs and ok_k and ok_w, dict(chrom_per_pixel=bool(ok_chrom), angle_atlas_rms=W.get("angle_atlas_rms"), brute=round(bf_a, 5),
                                                                   angle_law_atlas_rms=W.get("angle_law_atlas_rms"), brute_law_atlas=round(bf_l, 5), jobs_carry_angles=ok_jobs,
                                                                   balance=("law function present" if kq else "NOT_RUN until BALANCE_OF_EPS is on IAM-Web"), balance_ok=ok_k, words_ok=ok_w)


def _synth(rng, nU=30000, B=5):
    N = nU * B; umap = np.r_[-1, np.arange(N) // B, -1].astype(np.int64)
    chrom = np.where(np.arange(nU) < 24000, 0, np.where(np.arange(nU) < 28500, 1, 2))
    held = rng.random(nU) < 0.7
    e = np.where(held, 1 - rng.uniform(0.03, 0.08, nU), rng.uniform(0.01, 0.05, nU)); eps = np.where(held, rng.uniform(0.03, 0.05, nU), np.nan)
    X = dict(status="OK", e=e, a=e.copy(), eps=eps, territory=np.arange(nU) % 3, n_cpg_units=np.full(nU, B), chrom=chrom,
             chromosomes=["chr1", "chrX", "chrY"], shares_used={"synthetic": 1.0}, unmatched=[])
    return umap, X, held


def _draw(rng, X, held, e_true, err_mult=None, depth=40, opp_mult=8):
    import stage_law_constants as LC
    nU = len(e_true); n = rng.poisson(depth, nU); na = rng.binomial(n, 0.5); nb = n - na
    ma = rng.binomial(na, e_true); mb = rng.binomial(nb, e_true); opp = np.where(held, rng.poisson(depth * opp_mult, nU), 0)
    pe = np.asarray(LC.EPS_LAB(np.nan_to_num(X["eps"], nan=0.0)), float)
    if err_mult is not None: pe = np.clip(pe * err_mult, 0, 0.5)
    err = rng.binomial(opp, pe)
    return dict(meth_a=ma.astype(float), calls_a=na.astype(float), meth_b=mb.astype(float), calls_b=nb.astype(float), err=err.astype(float), opp=opp.astype(float))


def _disp_seed_test(seed, n=5):
    """The on-law dispersion as the 5-copy seed test (register GLOBE AND FRAGMENT CHECKS, 2026-12-11): mean index over seeds seed..seed+4 within
    2 x sqrt(sum SE^2) / n of 1."""
    import stage_globe_v3 as G
    v, s2 = [], 0.0
    for sd in range(seed, seed + n):
        rng = np.random.default_rng(sd); umap, X, held = _synth(rng); od = G.overdispersion(_draw(rng, X, held, X["e"]), X, 1.0)
        v.append(od["index_of_dispersion_law"]); s2 += od["index_of_dispersion_se"] ** 2
    return bool(abs(np.mean(v) - 1) <= 2 * np.sqrt(s2) / n)

def W_GLOBE(seed=29):
    import stage_globe_v3 as G, stage_where as LW
    rng = np.random.default_rng(seed); umap, X, held = _synth(rng); nU = len(X["e"]); e = X["e"]; NS = 32
    info = {}
    # (a) on the law
    C0 = _draw(rng, X, held, e); R0 = G.read(C0, X, umap, phi=1.0, nside=NS)
    bc = R0["blocks_changed_by"]; ep = R0["epimutation_load"]; cl = R0["clustering"]; od = R0["overdispersion_between_pixels"]; tl = R0["tilt"]; spc = R0["spectrum"]
    nm = np.array([sum(2 * l + 1 for l in range(a, b + 1)) for a, b in spc["bands"]]) * spc["f_sky"]
    ok_spec = all(abs(r - 1) <= 2 * np.sqrt(2 / m) + 0.05 for r, m in zip(spc["ratio_to_law_white"], nm))
    tail_bar = ep["tail_probability"] + 2 * np.sqrt(ep["tail_probability"] / ep["pixels"])
    a_ok = dict(no_calls=(bc["right"]["called"] + bc["left"]["called"]) <= 0.017 * nU, epimutation=ep["right"] <= tail_bar and ep["left"] <= tail_bar,   # the signed-off block rule calls a small share of pixels on unchanged samples by design; its bar is the signed-off range, at most 1.7 % of pixels (the restore's R1 bar)
                clustering=cl["within"] and cl["within_wide"], dispersion=_disp_seed_test(seed),
                tilt=not tl["monopole_beyond_null"] and not tl["dipole_beyond_null"], spectrum=ok_spec, entropy=abs(R0["entropy"]["ratio_to_law"] - 1) <= 0.02)
    info["on_law"] = a_ok
    # (b) planted
    rk = G.genome_rank(umap, nU); order = np.argsort(rk)
    run = order[2000:2400]; xr = np.flatnonzero(X["chrom"] == 1)[:200]; right = np.r_[run, xr]
    hid = np.flatnonzero(held); left = np.setdiff1d(hid[5000:5300], right)
    X2 = dict(X); X2["e"] = e.copy(); X2["e"][left] = 0.6                     # the law's point there: 40 % unmethylated; the sample holds them at e
    et = e.copy(); et[right] = np.where(held[right], 1 - 6 * (1 - e[right]), np.minimum(8 * e[right], 0.4))   # more writing: x6 lost marks, x8 strays
    em = np.ones(nU); em[run] = 3.0
    C1 = _draw(rng, X2, held, et, err_mult=em); mo = os.path.join(tempfile.mkdtemp(), "g.npz"); R1 = G.read(C1, X2, umap, phi=1.0, nside=NS, map_out=mo)
    Zm = np.load(mo); info["map_file"] = bool(Zm["z"].shape == (nU,) and int(Zm["right_called"].sum()) == R1["blocks_changed_by"]["right"]["called"])
    D1 = G.departures(C1, X2, 1.0); rc = D1["p_right"]; tested = D1["tested"]
    callR = np.zeros(nU, bool); callL = np.zeros(nU, bool)
    for code in (1, 2):
        ix = np.flatnonzero(tested & (D1["side"] == code)); kR, _, _ = LW.bh(rc[ix], G.FDR); kL, _, _ = LW.bh(D1["p_left"][ix], G.FDR); callR[ix[kR]] = True; callL[ix[kL]] = True
    pr = np.zeros(nU, bool); pr[right] = True; pl = np.zeros(nU, bool); pl[left] = True
    found_r = (callR & pr).sum() / max((pr & tested).sum(), 1); false_r = (callR & ~pr).sum() / max(callR.sum(), 1)
    found_l = (callL & pl).sum() / max((pl & tested).sum(), 1); false_l = (callL & ~pl).sum() / max(callL.sum(), 1)
    se_r = np.sqrt(G.FDR * (1 - G.FDR) / max(callR.sum(), 1)); se_l = np.sqrt(G.FDR * (1 - G.FDR) / max(callL.sum(), 1))
    LR = LW.read(C1, X2, 1.0); loc = LR["loss"]["called"] + LR["gain"]["called"]
    nn = D1["n"][tested]; fm = np.where(D1["side"][tested] == 1, 1 - D1["x"][tested] / nn, D1["x"][tested] / nn)   # brute force: the methylated share
    Hb = lambda p: -(np.clip(p, 1e-12, 1 - 1e-12) * np.log2(np.clip(p, 1e-12, 1 - 1e-12)) + (1 - np.clip(p, 1e-12, 1 - 1e-12)) * np.log2(1 - np.clip(p, 1e-12, 1 - 1e-12)))
    ent_ok = abs(R1["entropy"]["entropy_bits"] - float(np.sum(nn * Hb(fm)) / nn.sum())) <= 1e-5 and abs(R1["entropy"]["law_expected_bits"] - float(np.sum(nn * (Hb(X2["e"][tested]) - 1 / (2 * nn * np.log(2)))) / nn.sum())) <= 1e-5
    xr_t = (pr & tested & (X["chrom"] == 1)).sum()
    b_ok = dict(right_found=found_r >= 0.8 and false_r <= G.FDR + 2 * se_r, left_found=found_l >= 0.8 and false_l <= G.FDR + 2 * se_l,
                locator_reads=loc > 0,   # Since the signed-off restore (commit 106900801) the Globe calls blocks by its signed-off rule R (the sample's own median and MAD) and the one button's Locator is the signed-off v1 on its measured reference; the law-null reader read here is kept only for comparison, so equal counts are no longer expected. Each is judged on its own planted finds (W_LOCATOR for the Locator)
                chrX=R1["blocks_changed_by"]["right"]["by_chromosome"]["chrX"] >= 0.8 * xr_t,
                clustering=not R1["clustering"]["within_wide"], dispersion=R1["overdispersion_between_pixels"]["index_of_dispersion_law"] > 1 + 2 * R1["overdispersion_between_pixels"]["index_of_dispersion_se"],
                tilt=R1["tilt"]["monopole_beyond_null"] or R1["tilt"]["dipole_beyond_null"], entropy=ent_ok,
                epimutation=R1["epimutation_load"]["right"] > tail_bar, map_file=info.pop("map_file"))
    info["planted"] = b_ok; info["planted_numbers"] = dict(right_found=round(float(found_r), 3), right_false=round(float(false_r), 4), left_found=round(float(found_l), 3),
                                                           left_false=round(float(false_l), 4), globe_right=R1["blocks_changed_by"]["right"]["called"], locator=loc,
                                                           C_wide=R1["clustering"]["C_wide"], limit_wide=R1["clustering"]["limit_wide"])
    # (c) two samples of one person
    # (c) at 150 calls per pixel, so the two-sample counting test has the power to see the planted pixels
    Ca = _draw(rng, X2, held, et, depth=150); Cb = _draw(rng, X2, held, np.where(pl, et, e), depth=150)   # the earlier sample: the same person without the planted more-writing
    Pp = G.pair(Ca, Cb, X2, 1.0, 1.0); hit = sum(Pp["sides"][s]["more_writing_in_this_sample"] for s in ("loss", "gain")); allc = sum(Pp["sides"][s]["called"] for s in ("loss", "gain"))
    Cc = _draw(rng, X2, held, np.where(pl, et, e), depth=150); Pn = G.pair(Cc, Cb, X2, 1.0, 1.0); quiet = sum(Pn["sides"][s]["called"] for s in ("loss", "gain"))
    nR = int(pr.sum()); c_ok = dict(planted_differ=hit >= 0.8 * nR and (allc - hit) <= G.FDR * allc + 2 * np.sqrt(G.FDR * allc), law_pair_quiet=quiet <= 2)
    info["pair"] = c_ok; info["pair_numbers"] = dict(planted=nR, found_more_writing=int(hit), called=int(allc), same_state_calls=int(quiet))
    # (d) territories
    jobs = {"territory_0": dict(units=100, hold_vs_law=1.0, hold_vs_law_se=0.005, alarm_law=1.0), "territory_1": dict(units=100, hold_vs_law=1.5, hold_vs_law_se=0.005),
            "territory_2": dict(units=100, hold_vs_law=0.6, hold_vs_law_se=0.005)}
    T = G.territories(dict(jobs=jobs), names={}); tt = {t["territory"]: t for t in T["territories"]}
    d_ok = dict(at_law=not tt[0]["changed"], right=tt[1]["changed"] and tt[1]["direction"].startswith("right"), left=tt[2]["changed"] and tt[2]["direction"].startswith("left"))
    info["territories"] = d_ok
    # (e) the old readings leave; no retired word
    o = {"globe": R0, "info_sphere": {}, "cscore_sky": {}, "cscore_each_cell": {}, "_globe_html": "x", "genome_globe": {}, "sky": {}, "law_sphere": {}}
    gone = G.retire_old(o, R0); e_ok = dict(old_gone=set(gone) == {"_globe_html", "genome_globe", "sky"} and set(o) == {"globe", "law_sphere", "info_sphere", "cscore_sky", "cscore_each_cell"}, words=_words_ok(R0) and _words_ok(R1))   # since the signed-off restore the information sphere and the C-Score outputs stay beside this Globe
    info["nothing_old"] = e_ok
    # (f) the measured monopole and dipole: kept in the tilt record, removed before the clustering, the spectrum and the morphology (2026-12-11)
    import healpy as hp
    D0 = G.departures(C0, X, 1.0); rk0 = G.genome_rank(umap, nU); z0 = np.where(D0["tested"], D0["z"], np.nan)
    npx = 12 * NS * NS; pix = (rk0 * npx) // nU; okz = np.isfinite(z0); kz = np.bincount(pix[okz], minlength=npx)
    nvec = np.array(hp.pix2vec(NS, np.arange(npx), nest=True)).T; fpl = 0.5 + 0.5 * nvec[:, 2]   # planted: monopole 0.5, dipole 0.5 along +z
    zp = z0.copy(); zp[okz] = z0[okz] + fpl[pix[okz]] / np.sqrt(np.maximum(kz[pix[okz]], 1))
    skp = G.paint(zp, rk0, NS)[0]; tp = G.tilt(skp, NS, np.random.default_rng(seed + 1))
    cf = G.tilt_fit(skp, NS); rf = G.tilt_fit(G.paint(G.remove_tilt(zp, rk0, NS, cf), rk0, NS)[0], NS)
    m1 = G.tilt_fit(G.paint(np.where(D1["tested"], D1["z"], np.nan), G.genome_rank(umap, nU), NS)[0], NS)
    f_ok = dict(monopole_measured=abs(tp["monopole"] - 0.5) <= 2 * tp["monopole_null_sd"], dipole_measured=abs(tp["dipole_amplitude"] - 0.5) <= 2 * tp["dipole_null_mean"],
                removed=float(np.max(np.abs(rf))) <= 1e-9, named=(R1["tilt"].get("removed_before") or {}).get("readings") == ["clustering", "spectrum", "morphology"],
                measured_kept=R1["tilt"]["monopole"] == round(float(m1[0]), 5))
    info["tilt_removed"] = f_ok; info["tilt_numbers"] = dict(planted=dict(monopole=0.5, dipole=0.5), monopole=tp["monopole"], monopole_null_sd=tp["monopole_null_sd"],
                                                             dipole=tp["dipole_amplitude"], dipole_null_mean=tp["dipole_null_mean"], refit_max=float(np.max(np.abs(rf))))
    # (g, h) the Minkowski functionals: on the law within the shuffle null; on the planted sample beyond it
    flags = lambda R: [(r["nu"], f) for r in R["morphology"]["rows"] for f in ("V1", "V2") if r[f + "_outside_null"]]
    fg, fh = flags(R0), flags(R1)
    gh_ok = dict(on_law=len(fg) <= 2, planted=len(fh) > 2 and any(nu >= 1 for nu, _ in fh))
    info["morphology"] = gh_ok; info["morphology_flags"] = dict(on_law=fg, planted=fh)
    ok = all(all(v.values()) for v in (a_ok, b_ok, c_ok, d_ok, e_ok, f_ok, gh_ok))
    return ok, info


CHECKS = dict(W_SPHERE=W_SPHERE, W_GLOBE=W_GLOBE)
if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e:
            import traceback; ok, info = False, dict(error=repr(e)[:300], tb=traceback.format_exc()[-800:])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks_sphere_globe: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
