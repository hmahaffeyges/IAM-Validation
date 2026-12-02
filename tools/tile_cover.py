#!/usr/bin/env python3
"""Each Stage Q2 tile's calls and methylation for one or more molecule files (edit 324, 2026-12-02, finding F393). For every source:
  erase:<NAME>  the newest kept GitHub artifact erase-<NAME> (molecule-sized), its .pat.gz
  geo:<GSM>     the GSM's .pat.gz on GEO (public)
counts, on the EVEN lines exactly as stage_q2_selfref.count_pat does for the loose share, each tile's methylated and total calls, and
checks that its loose share equals count_pat's on the same file. Writes xout/tile_cover_<name>.npz (chrom, tile, meth, calls) and
xout/tile_cover_summary.csv. Usage (explore.yml): tools/tile_cover.py SRC [SRC ...]"""
import os, sys, io, re, gzip, glob, zipfile, csv, urllib.request, requests, numpy as np
CH = "Biological_Physics/MethylPhys/chain"; sys.path.insert(0, CH); import stage_q2_selfref as Q2
H = {"Authorization": "Bearer " + os.environ.get("GH_TOKEN", ""), "Accept": "application/vnd.github+json"}; R = "https://api.github.com/repos/" + os.environ.get("GITHUB_REPOSITORY", "")
def fetch_erase(name, d):
    best, page = None, 1
    while page <= 60:
        A = requests.get(f"{R}/actions/artifacts", headers=H, params={"per_page": 100, "page": page, "name": "erase-" + name}, timeout=120).json().get("artifacts", [])
        if not A: break
        for a in A:
            if a["name"] == "erase-" + name and not a["expired"] and a["size_in_bytes"] >= 1_500_000 and (best is None or a["created_at"] > best["created_at"]): best = a
        page += 1
    if best is None: return None
    zipfile.ZipFile(io.BytesIO(requests.get(best["archive_download_url"], headers=H, timeout=1800).content)).extractall(d)
    P = sorted(glob.glob(os.path.join(d, "**", "*.pat.gz"), recursive=True), key=os.path.getsize); return P[-1] if P else None
def fetch_geo(gsm, d):
    t = urllib.request.urlopen(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}&targ=self&form=text&view=brief", timeout=120).read().decode()
    u = [l.split("= ")[1].strip() for l in t.splitlines() if l.startswith("!Sample_supplementary_file") and l.strip().endswith(".pat.gz")]
    if not u: return None
    u = u[0].replace("ftp://", "https://"); p = os.path.join(d, os.path.basename(u)); urllib.request.urlretrieve(u, p); return p
os.makedirs("xout", exist_ok=True); tiles = Q2.hg19_tiles(); rows = []
for src in sys.argv[1:]:
    kind, name = src.split(":", 1); d = os.path.join("tc_in", name); os.makedirs(d, exist_ok=True)
    p = fetch_erase(name, d) if kind == "erase" else fetch_geo(name, d)
    if not p: print(f"::error::{src}: no molecule file"); rows.append(dict(src=src, status="no file")); continue
    TC = {}
    with gzip.open(p, "rt") as f:
        for k, line in enumerate(f):
            if k % 2: continue
            q = line.rstrip("\n").split("\t")
            if len(q) < 4: continue
            c, i, pat, n = q[0], int(q[1]), q[2], int(q[3]); s = [x for x in pat if x != "."]
            if not s: continue
            w = tiles.get(c)
            if w is None: continue
            j = np.searchsorted(w[:, 0], i, side="right") - 1
            if j < 0 or i > w[j, 1]: continue
            a = TC.setdefault((c, int(j)), [0, 0]); a[0] += n * s.count("C"); a[1] += n * len(s)
    K = sorted(TC); meth = np.array([TC[k][0] for k in K], np.int64); calls = np.array([TC[k][1] for k in K], np.int64)
    ok = calls >= Q2.MIN_TILE_CALLS; ls = float(((meth[ok] / calls[ok]) < Q2.CUT).mean()) if ok.any() else None
    with gzip.open(p, "rt") as fh: ref = Q2.count_pat(fh, tiles)
    np.savez_compressed(f"xout/tile_cover_{name}.npz", chrom=np.array([k[0] for k in K]), tile=np.array([k[1] for k in K], np.int32), meth=meth, calls=calls)
    rows.append(dict(src=src, status="ok", tiles_any=len(K), tiles_qualifying=int(ok.sum()), loose_share=ls, loose_share_count_pat=ref.get("loose_share"), held_err=ref.get("held_err"),
                     equal=(ls is not None and ref.get("loose_share") is not None and abs(ls - ref["loose_share"]) < 1e-12)))
    print(f"::notice::{src} tiles {int(ok.sum())} loose {ls} (count_pat {ref.get('loose_share')}) held {ref.get('held_err')}", flush=True)
    for f in glob.glob(os.path.join(d, "**", "*"), recursive=True):
        if os.path.isfile(f): os.remove(f)
with open("xout/tile_cover_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["src", "status", "tiles_any", "tiles_qualifying", "loose_share", "loose_share_count_pat", "held_err", "equal"]); w.writeheader(); [w.writerow(r) for r in rows]
open("xout/tile_cover_summary.txt", "w").write("\n".join(str(r) for r in rows) + "\n")
sys.exit(0 if all(r.get("equal") for r in rows) else 3)
