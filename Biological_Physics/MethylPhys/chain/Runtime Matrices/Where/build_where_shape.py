"""Builds the reference of 'where it changed' for coupling and run lengths (stage_where_shape.py): for each healthy cell type and window the ratio of
observed to independent-placement expected (each library's expected scaled by its own overall ratio), and each window's own healthy spread phi:
the variance over the healthy libraries of the leave-one-out z (each library against its type built without it), floored at 1, where at least
50 libraries give the window an expected count. Inputs: the atlas library list and the per-unit shape counts of each library (shape_units.py).
  python3 build_where_shape.py ATLAS_CSV SHAPE_DIR OUT.npz      (run with the chain folder on sys.path)"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import stage_where_shape as WS

def build(AC, SD, OUT):
    A = pd.read_csv(AC); L = []
    for gsm, cell in zip(A.gsm, A.cell):
        f = os.path.join(SD, f"su_{gsm}.npz")
        if os.path.exists(f): S = np.load(f); L.append((gsm, cell, {k: S[k].astype(np.float64) for k in ("pairs_obs", "pairs_exp", "run2_obs", "run2_exp")}))
    types = sorted({c for _, c, _ in L}); ti = {c: i for i, c in enumerate(types)}; out = dict(types=np.array(types), libraries=np.array([g for g, _, _ in L]))
    for wu in WS.WINDOWS:
        _, win, nW = WS.unit_windows(wu); m = win >= 0; ws = lambda a: np.bincount(win[m], a[:len(win)][m], nW)
        for rd, (eo, ee) in WS.READ.items():
            NE = np.zeros((len(types), nW)); DE = np.zeros((len(types), nW)); per = []
            for g, c, S in L:
                o, x = ws(S[eo]), ws(S[ee]); s = o.sum() / max(x.sum(), 1e-12); NE[ti[c]] += o; DE[ti[c]] += x * s; per.append((ti[c], o, x * s))
            ZM = np.full((len(per), nW), np.nan)
            for li, (t, o, d) in enumerate(per):
                ne, de = NE[t] - o, DE[t] - d; X = np.where(de > 0, d * ne / np.maximum(de, 1e-12), 0); k = X > 0; ZM[li, k] = (o[k] - X[k]) / np.sqrt(X[k])
            nz = np.isfinite(ZM).sum(0)
            with np.errstate(all="ignore"): v = np.nanvar(ZM, 0)
            out[f"ratio_{rd}_w{wu}"] = np.where(DE > 0, NE / np.maximum(DE, 1e-12), np.nan).astype(np.float32)
            out[f"phi_{rd}_w{wu}"] = np.where(nz >= 50, np.maximum(1.0, v), np.nan).astype(np.float32)
            print(wu, rd, "windows", nW, "with own spread", int((nz >= 50).sum()), "median phi", round(float(np.nanmedian(out[f"phi_{rd}_w{wu}"])), 3), flush=True)
    for k in list(out):   # stored to 0.001 as uint16 (65535: none), so the file travels in two edits; stage_where_shape.ref() decodes
        if k.startswith(("ratio_", "phi_")): a = out[k]; out[k] = np.where(np.isfinite(a), np.round(a * 1000), 65535).clip(0, 65535).astype(np.uint16)
    np.savez(OUT, **out); return len(L), len(types)

if __name__ == "__main__": print("built from", build(*sys.argv[1:4]))
