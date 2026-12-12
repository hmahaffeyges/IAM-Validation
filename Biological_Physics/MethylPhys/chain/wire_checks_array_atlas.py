#!/usr/bin/env python3
"""wire_checks_array_atlas.py - the planted check of WIRE_ARRAY_ATLAS (2026-12-12): the six array and atlas-layer rows on the one button.
Run alone: python3 wire_checks_array_atlas.py (or python3 wire_checks.py W_WIRE_ARRAY_ATLAS). Synthetic inputs only; no atlas file is read."""
import os, sys, ast, json, copy, tempfile, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RUN_SAMPLE = os.path.join(HERE, "MethylPhys_Interface", "run_sample.py")
TAG = "WIRE_ARRAY_ATLAS"


def _block_source(path=RUN_SAMPLE, tag=TAG):
    """The text between '# >>> TAG' and '# <<< TAG' in run_sample.py (the marked block), dedented to run on its own; and the count of each marker."""
    L = open(path, encoding="utf-8").read().splitlines()
    a = [i for i, s in enumerate(L) if s.strip().startswith(f"# >>> {tag}")]; b = [i for i, s in enumerate(L) if s.strip().startswith(f"# <<< {tag}")]
    if len(a) != 1 or len(b) != 1 or b[0] <= a[0]: return None, (len(a), len(b))
    body = L[a[0] + 1:b[0]]; ind = min(len(s) - len(s.lstrip()) for s in body if s.strip())
    return "\n".join(s[ind:] for s in body), (1, 1)


def _run_block(src, o, args, seq, beta):
    """Execute the marked block from run_sample.py on a planted bundle o, inside a function so locals() behaves as in main()."""
    code = "def _blk(a, o, seq, beta):\n" + "\n".join("    " + s for s in src.splitlines()) + "\n    return o\n"
    ns = {}; exec(compile(code, "run_sample.py:" + TAG, "exec"), ns); return ns["_blk"](args, o, seq, beta)


def W_WIRE_ARRAY_ATLAS():
    """The array address map, the Fisher-Rao angle from the expected state and the angle to the law's predicted state (array route), and the
    library purity rule, the loose and firm domains and the bare runs (atlas layers, sequencing route) on the one button. Bars, written
    2026-12-12 before the first run (every bar must hold; no tolerance is involved except where stated):
    (a) wiring read from the source: run_sample.py calls array_globe and array_distance of stage_array_law and names array_law_projection
        in its array loop; it calls stage_atlas_layers.read; stage_atlas_layers.read writes the keys purity_rule, loose_firm_domains and
        bare_runs; the WIRE_ARRAY_ATLAS block appears exactly once (one opening, one closing marker, in that order) and calls ensure_keys of
        both modules.
    (b) the marked block itself, executed from run_sample.py's own text on planted bundles:
        (b1) a .pat sample whose atlas layers ran (the read() record of (c)): the three array keys are written status NOT_RUN with the reason
             'an array reading: this sample was read by sequencing'; atlas_layers equals (deep) its record before; full_chain not_run gains
             exactly the three array keys;
        (b2) an array sample whose array route wrote its three records: those records are the same objects, unchanged (deep); atlas_layers
             is written NOT_RUN and each of its three keys NOT_RUN, all with the sequencing reason; full_chain not_run gains exactly the
             three atlas_layers.<key> entries;
        (b3) an array refused before its cell shares (refusal set, refusal_code PLATFORM_REFUSED): the three array keys NOT_RUN with a
             reason naming PLATFORM_REFUSED;
        (b4) a .pat sample whose atlas_layers is status NOT_AVAILABLE with a reason: the three keys NOT_RUN, each reason naming NOT_AVAILABLE
             and carrying the stage's reason;
        (b5) the block run a second time on (b1)-(b4) writes nothing new (the bundles deep-equal after the first run); nothing written
             carries a retired name or retired word (wire_checks._no_retired).
    (c) read() on a planted atlas v3 (W_DOMAINS's synthetic atlas, plus a libraries.csv of four used libraries at purity 0.95, 0.95, 0.90
        and 0.60) with one planted draw on the law: purity_rule status OK, 3 libraries kept, 1 left out (the one at 0.60); loose_firm_domains
        status OK with (domains, CpGs in domains) X loose (3, 9000), X firm (5, 21700), Y loose (2, 10000), Y firm (4, 20700); bare_runs
        status OK with (runs, CpGs) = (206, 1030): the layout W_DOMAINS plants.
    (d) the angle to the law's predicted state stays NOT_RUN on arrays while the ARRAY-LAW record is absent: with a planted expected state
        (stage_array_law.array_expected replaced, for this check only, by 500 planted sites) and result_path an absent file,
        array_law_projection returns status NOT_RUN with reason equal to stage_array_law.NOT_READ and expected_state sites_on_law 0; the
        array address map and the Fisher-Rao angle on the same plant return status OK (they read IAM-Atlas v2.1 in the shares)."""
    import pandas as pd, stage_array_law as AW, stage_atlas_layers as AL, stage_law_sphere as LS
    import wire_checks as WC
    info = {}
    # (a) the wiring, from the source
    src_rs = open(RUN_SAMPLE, encoding="utf-8").read(); T = ast.parse(src_rs)
    attr_calls = {n.func.attr for n in ast.walk(T) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    attrs = {n.attr for n in ast.walk(T) if isinstance(n, ast.Attribute)}
    al_alias = {a_.asname or a_.name for n in ast.walk(T) if isinstance(n, ast.Import) for a_ in n.names if a_.name == "stage_atlas_layers"}
    al_read = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "read" and isinstance(n.func.value, ast.Name)
                  and n.func.value.id in al_alias for n in ast.walk(T))
    import inspect
    rd = inspect.getsource(AL.read)
    keys_in_read = all(f'"{k}"' in rd for k in ("purity_rule", "loose_firm_domains", "bare_runs"))
    blk, marks = _block_source()
    ok_a = ({"array_globe", "array_distance"} <= attr_calls and "array_law_projection" in attrs and al_read and keys_in_read and blk is not None
            and "_AWk.ensure_keys" in blk and "_ALk.ensure_keys" in blk)
    info["a"] = dict(array_calls={"array_globe", "array_distance"} <= attr_calls, projection_named="array_law_projection" in attrs,
                     atlas_layers_read=al_read, keys_in_read=keys_in_read, markers=marks)
    # (c) read() on a planted atlas v3
    d, P = WC._WDOM_atlas()
    pd.DataFrame(dict(gsm=["g1", "g2", "g3", "g4"], cell=["X", "X", "Y", "Y"], half=["A", "B", "A", "B"], purity=[0.95, 0.95, 0.90, 0.60],
                      condition=[""] * 4, use=[1, 1, 1, 1], flag=[""] * 4)).to_csv(f"{d}/tier0/libraries.csv", index=False)
    WC._manifest_dir(d)
    import stage_iamcell_atlas as V; V._sha_ok.clear()
    lines, _, _ = WC._WDOM_draw(P, 4242, 100000)
    with WC._lab(1.0): rec = AL.read(LS.count_pat_cpg(lines, P["n"]), r=d, shares={"X": 0.6, "Y": 0.4}, mols=LS.held_molecules(lines))
    pr, dm, rn = rec.get("purity_rule") or {}, rec.get("loose_firm_domains") or {}, rec.get("bare_runs") or {}
    cnt = {(c, k): (dm["cells"][c][k]["domains"], dm["cells"][c][k]["cpgs_in_domains"]) for c in ("X", "Y") for k in ("loose", "firm")} if dm.get("status") == "OK" else None
    ok_c = (pr.get("status") == "OK" and pr.get("libraries_kept") == 3 and pr.get("libraries_left_out") == 1
            and [x["library"] for x in pr.get("left_out", [])] == ["g4"] and dm.get("status") == "OK"
            and cnt == {("X", "loose"): (3, 9000), ("X", "firm"): (5, 21700), ("Y", "loose"): (2, 10000), ("Y", "firm"): (4, 20700)}
            and rn.get("status") == "OK" and (rn.get("runs"), rn.get("cpgs")) == (206, 1030))
    info["c"] = dict(purity=(pr.get("status"), pr.get("libraries_kept"), pr.get("libraries_left_out")), domains_status=dm.get("status"),
                     domains={f"{c} {k}": v for (c, k), v in (cnt or {}).items()}, runs=(rn.get("status"), rn.get("runs"), rn.get("cpgs")))
    # (b) the marked block, executed from run_sample.py's own text
    ok_b = False
    if blk is not None:
        A = lambda **kw: types.SimpleNamespace(**dict(dict(pat=None, bam=None, site_table=None, _seqv=None, _full_chain=dict(on=[], not_run={})), **kw))
        why_seq_arr = "an array reading: this sample was read by sequencing"
        a1 = A(pat="s.pat"); o1 = dict(atlas_layers=copy.deepcopy(rec)); before1 = copy.deepcopy(o1["atlas_layers"])
        o1 = _run_block(blk, o1, a1, True, None)
        b1 = (all(o1[k]["status"] == "NOT_RUN" and o1[k]["reason"] == why_seq_arr for k, _ in AW.ROW_KEYS) and o1["atlas_layers"] == before1
              and set(a1._full_chain["not_run"]) == {k for k, _ in AW.ROW_KEYS})
        arr = {k: dict(status="OK", planted=k) for k, _ in AW.ROW_KEYS}; ids = {k: id(v) for k, v in arr.items()}; before2 = copy.deepcopy(arr)
        a2 = A(); o2 = _run_block(blk, dict(arr), a2, False, {"cg1": 0.5})
        why_seq = "a sequencing reading: needs the sample's molecules as a .pat file"
        b2 = (all(id(o2[k]) == ids[k] and o2[k] == before2[k] for k in arr) and o2["atlas_layers"]["status"] == "NOT_RUN"
              and o2["atlas_layers"]["reason"] == why_seq and all(o2["atlas_layers"][k]["status"] == "NOT_RUN" and o2["atlas_layers"][k]["reason"] == why_seq for k, _ in AL.ROW_KEYS)
              and set(a2._full_chain["not_run"]) == {"atlas_layers." + k for k, _ in AL.ROW_KEYS})
        a3 = A(); o3 = _run_block(blk, dict(refusal="refused", refusal_code="PLATFORM_REFUSED"), a3, False, {"cg1": 0.5})
        b3 = all(o3[k]["status"] == "NOT_RUN" and "PLATFORM_REFUSED" in o3[k]["reason"] for k, _ in AW.ROW_KEYS)
        a4 = A(pat="s.pat"); o4 = _run_block(blk, dict(atlas_layers=dict(status="NOT_AVAILABLE", reason="atlas v3 not available (planted)")), a4, True, None)
        b4 = all(o4["atlas_layers"][k]["status"] == "NOT_RUN" and "NOT_AVAILABLE" in o4["atlas_layers"][k]["reason"]
                 and "atlas v3 not available (planted)" in o4["atlas_layers"][k]["reason"] for k, _ in AL.ROW_KEYS)
        snap = [copy.deepcopy(x) for x in (o1, o2, o3, o4)]
        again = [_run_block(blk, x, A(pat=p_), s_, b_) for x, p_, s_, b_ in ((o1, "s.pat", True, None), (o2, None, False, {"cg1": 0.5}),
                                                                             (o3, None, False, {"cg1": 0.5}), (o4, "s.pat", True, None))]
        b5 = all(x == y for x, y in zip(again, snap)) and all(WC._no_retired(x) for x in snap) and all("array_atlas_keys" not in x for x in snap)
        ok_b = b1 and b2 and b3 and b4 and b5
        info["b"] = dict(sequenced=b1, array=b2, refused=b3, atlas_not_available=b4, idempotent_and_words=b5)
    # (d) the angle to the law's predicted state stays NOT_RUN while the ARRAY-LAW record is absent
    rng = np.random.default_rng(20261212); ids_ = [f"cg{i:08d}" for i in range(500)]; e = rng.uniform(0.1, 0.9, 500); w = rng.uniform(0.02, 0.08, 500)
    Dp = pd.DataFrame(dict(beta=np.clip(e + w * rng.standard_normal(500), 0.001, 0.999), e=e, w=w), index=ids_)
    old_ae, old_rank = AW.array_expected, AW.sky_rank
    AW.array_expected = lambda beta, shares: (Dp.copy(), ["x cells"])
    AW.sky_rank = lambda ids, order=None, site_ids=None: (np.arange(len(ids), dtype=np.int64), len(ids), 16)
    try:
        absent = os.path.join(tempfile.mkdtemp(), "array_law_result_v1.json"); sh = {"x cells": 1.0}; b = Dp["beta"]
        p11 = AW.array_law_projection(b, sh, platform="EPIC", result_path=absent)
        g09 = AW.array_globe(b, sh, platform="EPIC", result_path=absent); d10 = AW.array_distance(b, sh, platform="EPIC", result_path=absent)
    finally: AW.array_expected, AW.sky_rank = old_ae, old_rank
    ok_d = (p11.get("status") == "NOT_RUN" and p11.get("reason") == AW.NOT_READ and (p11.get("expected_state") or {}).get("sites_on_law") == 0
            and g09.get("status") == "OK" and d10.get("status") == "OK")
    info["d"] = dict(projection=(p11.get("status"), (p11.get("expected_state") or {}).get("sites_on_law")), reason_is_not_read=p11.get("reason") == AW.NOT_READ,
                     address_map=g09.get("status"), distance=d10.get("status"), default_record_present=os.path.exists(AW.LAW_RESULT))
    info["bars"] = dict(a=ok_a, b=ok_b, c=ok_c, d=ok_d)
    return ok_a and ok_b and ok_c and ok_d, info


if __name__ == "__main__":
    ok, info = W_WIRE_ARRAY_ATLAS(); print(("PASS " if ok else "FAIL ") + "W_WIRE_ARRAY_ATLAS", json.dumps(info, default=str)); sys.exit(0 if ok else 1)
