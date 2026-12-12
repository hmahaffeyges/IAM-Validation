#!/usr/bin/env python3
"""Diagnosis of W_HALVES and W_TIMING on new seeds (register 'ROW CHECKS 2 DIAGNOSIS plan', 2026-12-12). The checks' own code, nothing changed.
Usage: python3 tools/diag_rows2.py halves|timing OUT.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, wire_checks_rows2 as R2
kind, out = sys.argv[1], sys.argv[2]; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
if kind == "halves":
    res = []
    for s in range(1001, 1041):
        w = R2._sphere(s); res.append(dict(seed=s, halves=w.get("halves"), units=w.get("halves_units"))); print(res[-1], flush=True)
        json.dump(res, open(out, "w"))
    v = np.array([r["halves"] for r in res], float); print(json.dumps(dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), sd=float(v.std(ddof=1)), n=len(v))))
else:
    res = []
    for k in range(5):
        ok, info = R2.W_TIMING(seed0=1001 + 100 * k); res.append(dict(set=k, ok=ok, **info)); print(json.dumps(res[-1]), flush=True)
        json.dump(res, open(out, "w"))
