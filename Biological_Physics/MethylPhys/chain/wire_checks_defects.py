#!/usr/bin/env python3
"""wire_checks_defects.py - planted checks of the chain-defect patch (2026-12-11). Registered in wire_checks.py; also runs alone:
python3 wire_checks_defects.py [NAME ...]. Synthetic inputs with KNOWN answers, small (well under a minute each, < 1 GB). Bars written before the
first run (results note of the patch).
W_SPHERE_TOOLS  the older Law Sphere path is retired (no card, no self-reference line, no typed stray or conversion values); sweep_v3 at the law
                module's own laboratory term equals reading_v3; the maintenance error rate x T is constant over a swept laboratory term (a pure
                divisor); the law module's input is restored; a key that is not a run-time input is refused; fit_v3 returns its own curve's minimum.
W_WINDOW_SPAN   the window reader counts windows in Law Sphere pixels and prints the kilobases each covers, on the genome and on the sample,
                equal to brute force on a planted layout of irregular CpG spacing.
W_WHERE_NAMES   the naming step adds both gene relations of the gene library (RefSeq and UCSC known genes) to every called place; array-blind
                count; without the library it says so and leaves the places unchanged.
W_WHERE_GROUPS  the region families: per-group sums equal brute force; a planted group is called; groups on the law are not called beyond the
                false discovery bound.
W_WHERE_JUDGE   the judge lists exactly the readers that ran, with the false-discovery bound q x called, and 'changed' exactly where called > 0.
W_FRAG_REF      the fragment family's sibling-marker count and level floor are read from the Deconvolver reference's record, not typed.
W_PLANT_TOOL    the planted-copy generator (tools/plant_law_copy.py) keeps every molecule's layout and draws held calls at the law's per-call level."""
import os, sys, json, gzip, shutil, tempfile, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RETIRED = ("healthy", "iam-a", "met-a", "c-score", "koide")


def _q_bisect(eps):
    return np.clip(np.asarray(eps, float), 0.0, 1.0)   # the per-call loss is the law's held error per site, q = eps


def _manifest(d, extra=None):
    import pandas as pd, hashlib
    rows = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f == "manifest.csv": continue
            q = os.path.join(root, f); rel = os.path.relpath(q, d); row = dict(file=rel, bytes=os.path.getsize(q), sha256=hashlib.sha256(open(q, "rb").read()).hexdigest())
            row.update((extra or {}).get(rel, {})); rows.append(row)
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)


def W_SPHERE_TOOLS(seed=23):
    import stage_law_sphere as LS, stage_law_constants as LC
    from wire_checks_sphere_globe import _atlas
    gone = ("reading", "card_of", "CARD", "eps_of", "sweep", "fit", "hold_alarm", "type_positions", "odds_of_push", "D_SELECT", "ERASER_CLEAN", "CONV_DEFAULT", "R_GAS")
    keys = [k for k, *_ in LS.LAYERS]; txt = json.dumps([[t[1:] for t in LS.LAYERS], [g for g, _ in LS.GROUPS]]).lower()   # the text (names, units, abouts, group names), not the chain keys
    ok_a = not any(hasattr(LS, g) for g in gone) and not {"hold_vs_self", "write_vs_law", "loose_share"} & set(keys) and not any(w in txt for w in ("iam-a", "healthy", "koide"))
    rng = np.random.default_rng(seed); N, B = 8000, 50; cells = ["b cells", "monocytes"]; chroms = ["chr1", "chrX"]
    d = tempfile.mkdtemp(); lvl, cls, cut = _atlas(d, rng, N, B, cells, chroms)
    w = np.array([0.4, 0.6]); e_true = w @ lvl; lines = []
    for _ in range(N * 40 // 8):
        i = int(rng.integers(1, N - 8)); pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(8), e_true[i - 1:i + 7])); ln = f"chr1\t{i}\t{pat}\t1"; lines += [ln, ln]
    sh = {"B cells": 0.4, "Monocytes": 0.6}
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N); Cc = LS.count_pat_cpg(lines, N); C = LS.to_units(Cc, umap); HM = LS.held_molecules(lines)
    before = LC.ATLAS_TERM_LAW
    X = LS.expect_v3(Cc, umap, sh, r=d, mols=HM); rec, _ = LS.reading_v3(C, X)
    S0 = LS.sweep_v3(Cc, umap, sh, "ATLAS_TERM_LAW", [before], mols=HM, r=d, C=C)
    ok_b = json.dumps(S0[0]["whole"], sort_keys=True, default=str) == json.dumps(rec["whole"], sort_keys=True, default=str) and \
        json.dumps(S0[0]["jobs"], sort_keys=True, default=str) == json.dumps(rec["jobs"], sort_keys=True, default=str)
    Ts = [0.8, 1.0, 1.2]; S = LS.sweep_v3(Cc, umap, sh, "ATLAS_TERM_LAW", Ts, mols=HM, r=d, C=C)
    # 2026-12-13 (register THE LABORATORY TERM ACTS ON HELD CALLS): T sits in the expectation on held calls, so the reading is never divided by T
    # (hold_vs_law equals hold_vs_law_raw at every T) and a larger T raises the expected losses, so the reading falls as T rises
    rel = [abs(x["whole"]["hold_vs_law"] / x["whole"]["hold_vs_law_raw"] - 1) for x in S]; hv = [x["whole"]["hold_vs_law"] for x in S]
    ok_c = all(r_ <= 1e-3 for r_ in rel) and all(hv[i] > hv[i + 1] for i in range(len(hv) - 1))
    ok_d = LC.ATLAS_TERM_LAW == before
    try: LS.sweep_v3(Cc, umap, sh, "DG_ATP", [1.0], mols=HM, r=d, C=C); ok_e = False
    except ValueError: ok_e = True
    F = LS.fit_v3(Cc, umap, sh, "ATLAS_TERM_LAW", 0.8, 1.2, 5, mols=HM, r=d, C=C)
    cv = np.array([c_["whole"] if c_["whole"] is not None else np.nan for c_ in F["curve"]], float); ok_f = F["whole"]["value"] == F["values"][int(np.nanargmin(cv))]
    info = dict(retired_gone=ok_a, sweep_equals_reading=ok_b, T=Ts, hold_vs_law=[x["whole"]["hold_vs_law"] for x in S], raw=[x["whole"]["hold_vs_law_raw"] for x in S],
                rel_diff=[round(r_, 6) for r_ in rel], term_restored=ok_d, refused_other_key=ok_e, fit=F["whole"], fit_curve=[c_["whole"] for c_ in F["curve"]])
    return ok_a and ok_b and ok_c and ok_d and ok_e and ok_f, info


def W_WINDOW_SPAN(seed=31, n_pix=60, per=10, B=50):
    import pandas as pd, stage_law_sphere as LS, stage_where_shape as WS, stage_q2_selfref as Q2
    rng = np.random.default_rng(seed); N = n_pix * B; cpg = np.arange(1, N + 1); pos = np.cumsum(rng.integers(1, 400, N)).astype(np.int64)
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); json.dump({"cells": {"b cells": {}}}, open(f"{d}/tier0/dictionary.json", "w"))
    for nm, arr in (("law_level", np.full(N, 0.95)), ("cls", np.ones(N, np.int8))):
        os.makedirs(f"{d}/tier1/{nm}"); pd.DataFrame(dict(cpg=cpg, pos=pos, **{"b cells": arr})).to_parquet(f"{d}/tier1/{nm}/{nm}_chr1.parquet")
    _manifest(d)
    umap = LS.unit_map(np.zeros(0, np.int64), np.zeros(0, np.int64), B, N); win = np.arange(n_pix) // per; nW = n_pix // per
    read_pix = np.array([u for u in range(n_pix) if (u % per) not in (0, per - 1) and rng.random() < 0.7])   # the sample reads only some pixels
    L = max(Q2.QUAL_MIN_CALLS, 10); lines = []
    for u in read_pix:
        for _ in range(20):
            st = int(u * B + 1 + rng.integers(0, B - L)); pat = "".join("T" if (j in (3, 6) and rng.random() < 0.5) else "C" for j in range(L)); ln = f"chr1\t{st}\t{pat}\t1"; lines += [ln, ln]
    out = WS.read_all(lines, {"B cells": 1.0}, um=umap, windows={per: (win, nW)}, atlas=d, phi=1.0)
    W = out["windows"][str(per)]; A = WS.count_units(lines, umap)
    first = lambda u: u * B + 1; last = lambda u: u * B + B
    g_bf = np.array([(pos[last(j * per + per - 1) - 1] - pos[first(j * per) - 1]) / 1000.0 for j in range(nW)])
    r_bf = []
    for j in range(nW):
        us = [u for u in range(j * per, j * per + per) if A["held_b"][u] > 0]
        r_bf.append((pos[last(max(us)) - 1] - pos[first(min(us)) - 1]) / 1000.0 if us else np.nan)
    r_bf = np.array(r_bf); P = WS.cpg_pos_v3(N, r=d); gk, rk = WS.window_spans(win, nW, umap, P, A["held_b"])
    held_pix = set(int(u) for u in np.flatnonzero(A["held_b"] > 0))
    ok_a = (W.get("pixels_per_window") == per and np.allclose(gk, g_bf, rtol=0, atol=1e-12) and np.allclose(rk, r_bf, rtol=0, atol=1e-12, equal_nan=True)
            and W["kb_span"]["genome"]["median_kb"] == round(float(np.percentile(g_bf, 50)), 2) and W["kb_span"]["on_sample"]["windows"] == int(np.isfinite(r_bf).sum())
            and held_pix == set(int(u) for u in read_pix))
    pl_ok = all(p_["span_kb"] == round(float(g_bf[p_["window"]]), 2) for k in WS.KINDS for p_ in (W[k].get("places") or []))
    return bool(ok_a and pl_ok), dict(pixels_per_window=W.get("pixels_per_window"), kb_span=W["kb_span"], genome_kb_brute=[round(float(x), 3) for x in g_bf],
                                      on_sample_kb_brute=[None if not np.isfinite(x) else round(float(x), 3) for x in r_bf], places_checked=pl_ok)


def W_WHERE_NAMES():
    import pandas as pd, stage_where as SW
    d = tempfile.mkdtemp(); n = 12; u = np.arange(n)
    T = pd.DataFrame(dict(unit=u, chr="chr1", start=u * 1000, end=u * 1000 + 500, cpgs=50, array_probes=np.where(u % 3 == 0, 0, 2), island=u % 2 == 0,
                          gene=[f"G{i}" for i in u], gene_distance=u * 10, kind="island",
                          promoter_genes_refseq=[f"P{i}" for i in u], body_genes_refseq=[f"B{i}" for i in u], nearest_gene_refseq=[f"R{i}" for i in u],
                          tss_distance_refseq=u * 7, relation_refseq=np.where(u % 2 == 0, "promoter", "body"),
                          promoter_genes_known=[f"pk{i}" for i in u], body_genes_known=[f"bk{i}" for i in u], nearest_gene_known=[f"K{i}" for i in u],
                          tss_distance_known=u * 11, relation_known=np.where(u % 2 == 0, "body", "intergenic"), cpg_context="island"))
    T.to_parquet(os.path.join(d, SW.POSITIONS), index=False)
    old = SW.REF_DIR; SW.REF_DIR = d
    try:
        out = SW.name({"loss": {"places": [{"unit": 3}, {"unit": 7}]}, "gain": {"places": [{"unit": 6}]}})
        SW.REF_DIR = tempfile.mkdtemp(); miss = SW.name({"loss": {"places": [{"unit": 3}]}, "gain": {"places": []}})
    finally: SW.REF_DIR = old
    want = ("nearest_gene_refseq", "relation_refseq", "tss_distance_refseq", "promoter_genes_refseq", "body_genes_refseq",
            "nearest_gene_known", "relation_known", "tss_distance_known", "promoter_genes_known", "body_genes_known")
    rows = T.set_index("unit")
    ok_a = all(p_.get(c) == (rows.loc[p_["unit"], c].item() if hasattr(rows.loc[p_["unit"], c], "item") else rows.loc[p_["unit"], c])
               for s in ("loss", "gain") for p_ in out[s]["places"] for c in want)
    ok_b = out["loss"]["array_blind_called"] == 1 and out["gain"]["array_blind_called"] == 1   # units 3 and 6 have no probe, 7 has
    ok_c = str(miss.get("names", "")).startswith("not available") and miss["loss"]["places"] == [{"unit": 3}]
    return ok_a and ok_b and ok_c, dict(both_relations=ok_a, array_blind=ok_b, missing_library=ok_c, place=out["loss"]["places"][0])


def W_WHERE_GROUPS(seed=37, nU=6000, G=20, plant=5):
    import stage_where as SW, stage_where_groups as WG, stage_law_sphere as LS
    rng = np.random.default_rng(seed); held = rng.random(nU) < 0.7
    e = np.where(held, rng.uniform(0.90, 0.97, nU), rng.uniform(0.01, 0.05, nU)); eps = np.where(held, 1 - e, np.nan)
    X3 = dict(status="OK", e=e, eps=eps)
    def draw(planted):
        n = rng.poisson(60, nU) + LS.MIN_CALLS; p = e.copy()
        if planted is not None: m = np.zeros(nU, bool); m[planted * G:(planted + 1) * G] = True; p = np.where(m & held, 1 - 4 * (1 - e), p)
        k = rng.binomial(n, p); na = n // 2; ka = rng.hypergeometric(k, n - k, na) if True else None
        return dict(meth_a=ka.astype(float), calls_a=na.astype(float), meth_b=(k - ka).astype(float), calls_b=(n - na).astype(float))
    groups = [list(range(g * G, (g + 1) * G)) for g in range(nU // G)]; sets = {"loss_set": ("loss", groups), "gain_set": ("gain", groups)}
    C1 = draw(plant); R1 = WG.read(C1, X3, sets, phi=1.0); P = SW.pixel_sides(C1, X3)
    O, Nn, Xx, nu = WG.group_counts(P, "loss", groups)
    bf = [(sum(P["loss"]["x"][i] for i in g_ if P["loss"]["mask"][i]), sum(P["n"][i] for i in g_ if P["loss"]["mask"][i]), sum(P["n"][i] * P["loss"]["s"][i] for i in g_ if P["loss"]["mask"][i])) for g_ in groups]
    ok_a = np.allclose(O, [b[0] for b in bf], atol=1e-9) and np.allclose(Nn, [b[1] for b in bf], atol=1e-9) and np.allclose(Xx, [b[2] for b in bf], atol=1e-6)
    ok_a = ok_a and all(p_["observed"] == int(O[p_["group"]]) and p_["calls"] == int(Nn[p_["group"]]) for p_ in R1["loss_set"]["places"])
    called = [p_["group"] for p_ in R1["loss_set"]["places"]]; ok_b = plant in called
    false = len(called) - int(ok_b); ok_c1 = false <= SW.FDR * len(called) + 2 * np.sqrt(SW.FDR * len(called))
    R0 = WG.read(draw(None), X3, sets, phi=1.0); quiet = {k: v["called"] for k, v in R0.items()}; ok_c2 = all(v <= 2 for v in quiet.values())
    return bool(ok_a and ok_b and ok_c1 and ok_c2), dict(sums_equal_brute=bool(ok_a), planted_called=ok_b, called=len(called), false=false,
                                                        gain_set_called_planted_run=R1["gain_set"]["called"], on_law_called=quiet,
                                                        planted_place=next((p_ for p_ in R1["loss_set"]["places"] if p_["group"] == plant), None))


def W_WHERE_JUDGE():
    import stage_where_judge as WJ
    o = {"where": {"status": "OK", "fdr": 0.05, "loss": {"called": 3, "called_beyond_operating_limit": 1}, "gain": {"called": 0, "called_beyond_operating_limit": 0}},
         "where_regions": {"families": {"default": {"setA": {"status": "OK", "called": 2, "called_beyond_operating_limit": 1}, "setB": {"status": "OK", "called": 0},
                                                    "setC": {"status": "NOT_RUN", "reason": "planted: not run"}}}},
         "where_shape": {"windows": {"2000": {"units_per_window": 2000, "pixels_per_window": 2000, "windows": 10, "kb_span": {"genome": {"windows": 10}},
                                              "coupling": {"status": "OK", "called": 1, "fdr": 0.05}, "run_length_2": {"status": "OK", "called": 0}}}}}
    J = WJ.judge(o, "monocytes"); R = {r_["reader"]: r_ for r_ in J["readers"]}
    want = {"locator|places|all_places": 3, "regions|default|setA": 2, "regions|default|setB": 0, "where_shape|windows/2000|coupling": 1, "where_shape|windows/2000|run_length_2": 0}
    ok = set(R) == set(want) and all(R[k]["called"] == v and R[k]["false_places_expected_at_most"] == round(0.05 * v, 2) for k, v in want.items()) \
        and set(J["changed"]) == {k for k, v in want.items() if v > 0} and R["locator|places|all_places"]["beyond_operating_limit"] == 1
    return ok, dict(readers=sorted(R), changed=J["changed"])


def W_FRAG_REF():
    import importlib, stage_fragments as F
    J = json.load(open(F.DECONV_REF_JSON)); ok_a = F.SIBLING_MARKERS == int(J["per_class"]) and F.MU_FLOOR == float(J["sd_floor"])
    t = os.path.join(tempfile.mkdtemp(), "ref.json"); J2 = dict(J, per_class=7, sd_floor=0.02); json.dump(J2, open(t, "w"))
    ok_b = F.deconv_ref_constants(t) == (7, 0.02)
    src = open(F.__file__).read(); ok_c = "SIBLING_MARKERS = 50" not in src and "MU_FLOOR = 0.01" not in src
    return ok_a and ok_b and ok_c, dict(per_class=F.SIBLING_MARKERS, sd_floor=F.MU_FLOOR, follows_file=ok_b, no_typed=ok_c)


def W_PLANT_TOOL(seed=41, N=4000, n_mol=3000):
    import pandas as pd, stage_law_constants as LC
    rng = np.random.default_rng(seed); d = tempfile.mkdtemp(); cpg = np.arange(1, N + 1)
    x = np.exp(rng.uniform(np.log(0.05), np.log(2.0), N)); lvl = 1 - np.asarray(LC.EPS_DOMAIN(x, 0.2), float)
    for nm, arr in (("law_level", lvl), ("cls", np.ones(N, np.int8))):
        os.makedirs(f"{d}/tier1/{nm}"); pd.DataFrame(dict(cpg=cpg, pos=cpg * 9, **{"b cells": arr})).to_parquet(f"{d}/tier1/{nm}/{nm}_chr1.parquet")
    _manifest(d, {"tier1/law_level/law_level_chr1.parquet": dict(cpg_last=N)})
    bu = os.path.join(d, "bundle.json"); json.dump({"law_sphere": {"shares_used": {"b cells": 1.0}}}, open(bu, "w"))
    st = rng.integers(1, N - 20, n_mol); Lm = rng.integers(6, 15, n_mol); lines = []
    for s_, l_ in zip(st, Lm):
        pat = "".join("." if rng.random() < 0.1 else rng.choice(["C", "T"]) for _ in range(l_)); lines.append(f"chr1\t{s_}\t{pat}\t{int(rng.integers(1, 4))}")
    inp = os.path.join(d, "in.pat.gz"); out = os.path.join(d, "out.pat.gz")
    with gzip.open(inp, "wt") as f: f.write("\n".join(lines) + "\n")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "plant_law_copy.py"), d, inp, bu, out, "1.0"], capture_output=True, text=True)
    if r.returncode != 0: return False, dict(error=r.stderr[-300:])
    new = gzip.open(out, "rt").read().splitlines()
    ok_a = len(new) == len(lines) and all(a.split("\t")[0::2][:1] == b.split("\t")[0::2][:1] and a.split("\t")[1] == b.split("\t")[1] and a.split("\t")[3] == b.split("\t")[3]
                                          and [c == "." for c in a.split("\t")[2]] == [c == "." for c in b.split("\t")[2]] for a, b in zip(lines, new))
    p = 1 - _q_bisect(1 - lvl); obs = exp = var = 0.0
    for b in new:
        f_ = b.split("\t"); s_ = int(f_[1])
        for k, c in enumerate(f_[2]):
            if c == ".": continue
            q_ = p[s_ + k - 1]; obs += c == "C"; exp += q_; var += q_ * (1 - q_)
    ok_b = abs(obs - exp) <= 2 * np.sqrt(var)
    return bool(ok_a and ok_b), dict(lines=len(new), layout_kept=bool(ok_a), methylated_calls=int(obs), expected=round(exp, 1), se=round(float(np.sqrt(var)), 2),
                                    tool_record=json.load(open(out + ".json")))


CHECKS = dict(W_SPHERE_TOOLS=W_SPHERE_TOOLS, W_WINDOW_SPAN=W_WINDOW_SPAN, W_WHERE_NAMES=W_WHERE_NAMES, W_WHERE_GROUPS=W_WHERE_GROUPS,
              W_WHERE_JUDGE=W_WHERE_JUDGE, W_FRAG_REF=W_FRAG_REF, W_PLANT_TOOL=W_PLANT_TOOL)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks_defects: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
