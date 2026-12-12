#!/usr/bin/env python3
"""A planted check on new seeds (register 'RESEED RULE', 2026-12-12): the check's own code and bars, run on N new seed sets; one line per set and
each condition's pass count. Used when a check fails on one or two conditions by 2 to 3 standard errors, to tell chance from a bias.
Usage: python3 tools/reseed.py CHECK N OUT.json"""
import inspect, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wire_checks as W
name, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
f = W.CHECKS[name]; ps = inspect.signature(f).parameters
key = "seed0" if "seed0" in ps else "seed" if "seed" in ps else None
if key is None: sys.exit(f"{name} takes no seed")
res, cnt = [], {}
for k in range(1, N + 1):
    ok, info = f(**{key: 100000 * k + 7}); res.append(dict(set=k, ok=bool(ok), info=info))
    for c, v in ((info.get("checks") or {}).items()):
        cnt.setdefault(c, 0); cnt[c] += str(v) == "True"
    print(json.dumps(dict(set=k, ok=bool(ok)), default=str), flush=True)
    json.dump(dict(check=name, sets=res, condition_passes=cnt, n=k), open(out, "w"), default=str)
print(json.dumps(dict(check=name, passed_sets=sum(r["ok"] for r in res), n=N, condition_passes=cnt)))
