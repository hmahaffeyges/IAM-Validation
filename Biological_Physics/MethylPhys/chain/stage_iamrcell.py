"""IAMRCell: one section of the bundle that gathers every reading the instrument makes, in the field's words (edit 375, 2026-12-08; author: 'We use more
simple and organized and already familiar language ... The actual scoring and multi-point readings will be in the front with minimal explaining').
Nothing is computed here: each reading's value is taken from where the chain already computed it. The list of readings (field name, IAMRCell name,
units, basis, the value the law expects (the reference), the bundle path) is Runtime Matrices/IAMRCell/readings_v1.json, generated from IAM-Web (table mr_readings) by
private/board/mrcelldb.py; nothing here is typed by hand. The law's ATP band (stage_law_constants.BAND) is printed with the gauge.
A reading whose path is absent in this sample is listed with status 'not in this sample' (never dropped silently). One maintenance reading only:
C01 (IAM-A control-free on the law derived from M, edit 370); the fitted line (C03) is not gathered (RULE 0)."""
import os, re, json
HERE = os.path.dirname(os.path.abspath(__file__))
READINGS = os.path.join(HERE, "Runtime Matrices", "IAMRCell", "readings_v1.json")
SKIP = {"C03"}                    # retired: IAM-A on the fitted line (RULE 0; replaced by C01)
MAXV = 60                         # per-cell lists: at most this many cells gathered
TOP = ("cell_shares", "label_check", "where", "where_shape", "where_regions", "met_a_whole", "met_a_each_cell", "cells_found", "safeguards", "globe", "cscore_sky")

def _paths(key):
    """Bundle paths named in a reading's chain_key (free text from IAM-Web): dotted names and named top-level keys; bracketed notes ignored."""
    key = re.sub(r"\([^)]*\)", " ", key or "")
    return [t.replace(".*", "").rstrip(".") for t in re.findall(r"[A-Za-z_]\w*(?:\.[\w*]+)*", key) if "." in t or t in TOP]

def _get(o, path):
    """Walk a dotted path; at a list of per-cell records, gather {cell: value}."""
    cur = o; parts = path.split(".")
    for i, k in enumerate(parts):
        if isinstance(cur, dict):
            if k not in cur: return None
            cur = cur[k]
        elif isinstance(cur, list) and cur and isinstance(cur[0], dict):
            rest = ".".join(parts[i:]); out = {}
            for it in cur[:MAXV]:
                v = _get(it, rest)
                if v is not None: out[str(it.get("cell", len(out)))] = v
            return out or None
        else: return None
    return cur

def _small(v, depth=0):
    if isinstance(v, float): return float(f"{v:.6g}")
    if isinstance(v, dict):
        if depth >= 2: return f"(section of {len(v)} entries)"
        return {k: _small(x, depth + 1) for k, x in list(v.items())[:MAXV]}
    if isinstance(v, list): return v[:MAXV] if all(not isinstance(x, (dict, list)) for x in v) else f"(list of {len(v)})"
    return v

def assemble(o, platform=None):
    try: R = json.load(open(READINGS, encoding="utf-8"))
    except Exception as e: return dict(status="NOT_RUN", reason=f"{type(e).__name__}: {str(e)[:160]}")
    plat = platform or ("sequencing" if (o.get("sequencing_values") or o.get("iam_a_intake")) else ("array" if o.get("array_type") else "sequencing"))
    try:
        import stage_law_constants as LC
        gauge = dict(M=LC.M, floor=LC.FLOOR, reference_hold_kT=LC.E_HOLD, eps_law=LC.EPS_LAW, Q_cell=LC.Q_CELL, l_star=LC.L_STAR,
                     atp_band=dict(DG_ATP_J_per_mol=list(LC.DG_ATP_BAND), values={k: [float(f"{a:.6g}"), float(f"{b:.6g}")] for k, (a, b) in LC.BAND.items()}))
    except Exception as e: gauge = dict(status="NOT_RUN", reason=f"{type(e).__name__}: {str(e)[:120]}")
    o = dict(o, iamrcell=dict(gauge=gauge))   # the gauge is gathered like any reading (H10)
    fam = {}; n_in = n_out = 0
    for r in R["readings"]:
        if r["id"] in SKIP: continue
        if (r.get("platform") or "sequencing") not in (plat, "both"): continue
        vals = {}
        for p in _paths(r.get("chain_key")):
            v = _get(o, p)
            if v is not None: vals[p] = _small(v)
        row = dict(id=r["id"], reading=r["field_name"], name=r["sphere_name"], units=r["units"], reference_by_the_law=r.get("reference", ""), basis=r["basis"])
        if vals: row["value"] = vals; n_in += 1
        else: row["status"] = "not in this sample" if _paths(r.get("chain_key")) else "study level or to build"; n_out += 1
        fam.setdefault(r["family"], []).append(row)
    return dict(status="OK", label="IAMRCell: every reading of this sample in the field's words (gathered; nothing recomputed)", platform=plat,
                readings_version=R.get("version"), readings_sha256_12=R.get("sha256_12"), gathered=n_in, not_gathered=n_out,
                families={R["families"].get(k, k): v for k, v in sorted(fam.items())}, gauge=gauge)
