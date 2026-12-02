"""Where it changed, judged against healthy chance calls (edit 319, 2026-12-01; finding F379; cells seq.05-09.where and the Locator's).
Every 'where' reader calls some places in healthy libraries by chance. This stage reads each reader's called count already in the bundle
(o['where'], o['where_regions'], o['where_shape']) and labels it against the healthy allowance of the sample's main cell type
(Runtime Matrices/Where/where_rules_v1.json, measured on 34 independent healthy libraries): 'changed places found' when the count exceeds
the allowance, else 'within healthy chance calls'. The places themselves are unchanged and still listed either way."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); RULES = os.path.join(HERE, "Runtime Matrices", "Where", "where_rules_v1.json")
def load_rules():
    return json.load(open(RULES, encoding="utf-8"))
def allowance(R, key, cell):
    t = (R["types"].get(key) or {}).get((cell or "").lower())
    if t is not None: return float(t), "the larger of the type maximum (>= 3 independent healthy libraries) and the pooled 95th percentile"
    return float(R["pooled"][key]), "pooled 95th percentile (type has fewer than 3)"
def judge(o, cell, R=None):
    R = R or load_rules(); out = []
    def add(key, called):
        if key not in R["pooled"] or called is None: return
        a, basis = allowance(R, key, cell)
        out.append(dict(reader=key, called=int(called), allowance=a, basis=basis, label="changed places found" if called > a else "within healthy chance calls"))
    w = o.get("where") or {}
    if w.get("status") == "OK": add("locator|places|all_places", sum(int((w.get(k) or {}).get("called") or 0) for k in ("loss", "gain")))
    g = o.get("where_regions") or {}
    for fam, sets in (g.get("families") or {}).items():
        for st, v in (sets or {}).items():
            if isinstance(v, dict): add(f"regions|{fam}|{st}", v.get("called"))
    s = o.get("where_shape") or {}
    for win, x in (s.get("windows") or {}).items():
        for kind in ("coupling", "run_lengths"):
            v = (x or {}).get(kind)
            if isinstance(v, dict) and v.get("status") == "OK": add(f"where_shape|windows/{win}|{kind}", v.get("called"))
    return dict(status="OK", cell=cell, rules="where_rules_v1.json", readers=out, changed=[r["reader"] for r in out if r["label"] == "changed places found"])
