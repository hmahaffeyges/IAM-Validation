#!/usr/bin/env python3
"""wire_checks.py - the planted checks of the wiring edit (2026-12-09; register ### WEAVE plan, step (5) of every stage).
Each check builds a small synthetic input with a KNOWN answer, runs the wired stage function on it, and compares the result with the
answer by its own counting uncertainty (k = 2, as the agreed bar). Exit 0 only when every check passes. Runs on a GitHub or Google machine.
    python3 wire_checks.py            all checks
    python3 wire_checks.py W2         one check
W1  stage_iamcell_atlas: a synthetic atlas folder is read through its manifest; a slice returns the planted rows; a one-bit change is refused.
W2  stage_percell_law: two cells mixed half and half; cell X's molecules planted at the law's own held error (T eps(x, L)) and stray level
    (1/(1 + D)) at its unique runs; X's held score A and bare score B read 1 within 2 standard errors.
"""
import os, sys, json, hashlib, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def W1():
    import pandas as pd, stage_iamcell_atlas as V
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/tier0"); os.makedirs(f"{d}/tier1/law_level")
    json.dump({"cells": {"monocytes": {}, "b_cells": {}}}, open(f"{d}/tier0/dictionary.json", "w"))
    pd.DataFrame(dict(cpg=np.arange(1, 1001), pos=np.arange(1, 1001) * 7, monocytes=np.linspace(0, 1, 1000), b_cells=0.5)).to_parquet(
        f"{d}/tier1/law_level/law_level_chr1.parquet", row_group_size=250)
    rows = []
    for rel in ("tier0/dictionary.json", "tier1/law_level/law_level_chr1.parquet"):
        p = f"{d}/{rel}"; rows.append(dict(file=rel, bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
    pd.DataFrame(rows).to_csv(f"{d}/manifest.csv", index=False)
    t = V.layer("law_level", "chr1", ["monocytes"], r=d, cpg_range=(101, 200))
    ok1 = len(t) == 100 and int(t.cpg.min()) == 101 and int(t.cpg.max()) == 200 and V.door(d)["state"] == "checked"
    f = f"{d}/tier1/law_level/law_level_chr1.parquet"; b = bytearray(open(f, "rb").read()); b[100] ^= 1; open(f, "wb").write(bytes(b)); V._sha_ok.clear()
    try: V.layer("law_level", "chr1", r=d); ok2 = False
    except ValueError: ok2 = True
    return ok1 and ok2, dict(slice_rows=len(t), refused_corrupt=ok2)


def W2(seed=3):
    import stage_percell_law as S, stage_law_constants as LC
    rng = np.random.default_rng(seed); R, K = 400, 5                       # runs per kind, CpGs per run
    n = 4 * R * K; cpg = np.arange(1, n + 1, dtype=np.int64)
    cls = np.zeros((2, n), np.int8); x = np.full((2, n), 0.30); lvl = np.full((2, n), 65535, np.uint16)
    lo, hi, rc, rk = [], [], [], []
    for r in range(2 * R):                                                 # cell 0's unique runs: held (cell 1 bare) then bare (cell 1 held)
        a = r * K; kind = 1 if r < R else 2
        cls[0, a:a + K] = kind; cls[1, a:a + K] = 3 - kind; lo.append(cpg[a]); hi.append(cpg[a + K - 1]); rc.append(0); rk.append(kind)
    ref = dict(cells=np.array(["X", "Y"]), cls=cls, x250=(x * 250).astype(np.uint16), lvl=lvl, cpg=cpg, run_lo=np.array(lo), run_hi=np.array(hi),
               run_cell=np.array(rc), run_kind=np.array(rk), allbare=np.array([], np.int64))
    params = S.cell_params(["X", "Y"]); P, EPS, STR = S.law_levels(ref, params)
    lines = []
    for r in range(2 * R):
        a = r * K
        for _ in range(12):                                                # 12 molecules per run, half from each cell
            j = int(rng.random() < 0.5); p = P[j, a:a + K]
            pat = "".join("C" if u < q else "T" for u, q in zip(rng.random(K), p)); lines.append(f"chr1\t{int(cpg[a])}\t{pat}\t1")
    out = S.read(lines, {"X": 0.5, "Y": 0.5}, ref=ref)["cells"]["X"]
    h, b = out["held"], out["bare"]
    okA = abs(h["A_cell"] - 1) <= 2 * h["A_se"]; okB = abs(b["B_cell"] - 1) <= 2 * b["B_se"]
    return okA and okB, dict(A=h["A_cell"], A_se=h["A_se"], B=b["B_cell"], B_se=b["B_se"], eps_law=round(h["eps_law"], 5), q_law=round(b["q_law"], 5))


CHECKS = dict(W1=W1, W2=W2)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(CHECKS); bad = 0
    for k in pick:
        try: ok, info = CHECKS[k]()
        except Exception as e: ok, info = False, dict(error=repr(e)[:300])
        bad += not ok; print(("PASS " if ok else "FAIL ") + k, json.dumps(info, default=str), flush=True)
    print(f"wire_checks: {len(pick) - bad} PASS, {bad} FAIL"); sys.exit(1 if bad else 0)
