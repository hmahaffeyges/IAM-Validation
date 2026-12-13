#!/usr/bin/env python3
"""Build Runtime Matrices/Atlas_Law_Calibration/atlas_law_calibration_v3.json from the atlas laboratory's per-library maintenance readings.
Input: a CSV with one row per library (gsm, cell type, column, status, reading, ...), the readings the one button gives each atlas library read as
its own cell type on Atlas_IAMCell v3 (status OK in column 4, the reading in column 6). Rule (decision K17): each column's residual is its median
reading over the law module's laboratory term ATLAS_TERM_LAW; its standard uncertainty on the ln scale is u = SD_PERSON_LN_HELD x sqrt(v_n), v_n the
variance of the median of n unit normal draws (n its libraries; v_1 = 1, v_2 = 1/2, v_3 = 0.449); a column is on the law when |ln residual| <= 2 u.
A library read more than once counts once. Usage: build_atlas_calibration.py READINGS.csv OUT.json"""
import sys, os, csv, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stage_law_constants as LC


def var_median(n, draws=400000, seed=0):
    if n <= 2: return 1.0 / n
    return float(np.var(np.median(np.random.default_rng(seed).standard_normal((draws, n)), 1)))


def build(src, out):
    one = {}
    for x in csv.reader(open(src)):
        if len(x) > 5 and x[3] == "OK": one.setdefault(x[0], x)
    T = collections.defaultdict(list)
    for x in one.values(): T[x[2]].append(float(x[5]))
    W = float(LC.SD_PERSON_LN_HELD); term = float(LC.ATLAS_TERM_LAW); cols = {}
    for t in sorted(T):
        n = len(T[t]); res = float(np.median(T[t])) / term; u = W * np.sqrt(var_median(n))
        cols[t] = dict(on_the_law=bool(abs(np.log(res)) <= 2 * u), held=dict(residual=round(res, 4), u_ln=round(float(u), 4), n_libraries=n), level_held_places=None)
    d = dict(version="v3 (Atlas_IAMCell_v3; decision K17)", laboratory_terms=dict(ATLAS_TERM_LAW=term),
             _rule="a column is off the law when its median maintenance reading (over the law module's laboratory term) lies more than 2 u from 1 on the ln scale, "
                   "u from its libraries and the person width SD_PERSON_LN_HELD (k = 2)",
             columns=cols)
    json.dump(d, open(out, "w"), indent=1); return d


if __name__ == "__main__":
    d = build(sys.argv[1], sys.argv[2]); print(len(d["columns"]), "columns;", sum(not c["on_the_law"] for c in d["columns"].values()), "off the law; term", d["laboratory_terms"]["ATLAS_TERM_LAW"])
