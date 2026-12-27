"""Depth analysis on GitHub's free machines (development, not part of the chain).
Argument: a time-limited link to a manifest {label: link to a stored .map.npz}; each A/F pair is read by mapM.py
(pooled, common-pixel and fixed-grid monopole with block-bootstrap SE). Results to xout/ as the run's artifact."""
import json, os, sys, subprocess, urllib.request
os.makedirs("xout", exist_ok=True); os.makedirs("in", exist_ok=True)
man = json.load(urllib.request.urlopen(sys.argv[1]))
for lab, u in man.items():
    urllib.request.urlretrieve(u, f"in/{lab}.map.npz")
pairs = {}
for lab in man:
    pairs.setdefault(lab.rsplit("_", 1)[0], []).append(lab)
here = os.path.dirname(os.path.abspath(__file__)); out = {}
for key, labs in sorted(pairs.items()):
    args = [f"{l}=in/{l}.map.npz" for l in sorted(labs)]
    r = subprocess.run([sys.executable, os.path.join(here, "mapM.py"), f"xout/mapM_{key}.json"] + args, capture_output=True, text=True)
    if r.returncode: print(key, "FAILED", r.stderr[-400:]); continue
    o = json.load(open(f"xout/mapM_{key}.json")); out[key] = {k: v for k, v in o.items() if k != "_meta"}
    print(key, {k: (round(v["G_grid"], 4), round(v["G_se"], 4)) for k, v in out[key].items()})
json.dump(out, open("xout/depth_maps.json", "w"), indent=1)
