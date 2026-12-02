#!/usr/bin/env python3
"""The one button on a molecule file kept as a GitHub run artifact (edit 323, 2026-12-02). Finds the newest unexpired artifact named
erase-<NAME> of at least 1.5 MB (tools/artifact_inventory.py's rule), extracts the .pat.gz inside it, and runs
Biological_Physics/MethylPhys/chain/MethylPhys_Interface/run_sample.py --pat <file> <ARGS...> unchanged. Usage (explore.yml):
tools/read_stored_pat.py NAME ARGS...   e.g. SRR23279758 --specimen plasma --id pl_SRR23279758 --out xout/pl.html --bundle xout/pl.json"""
import os, sys, io, glob, zipfile, subprocess, requests
name, args = sys.argv[1], sys.argv[2:]
H = {"Authorization": "Bearer " + os.environ["GH_TOKEN"], "Accept": "application/vnd.github+json"}; R = "https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"]
C, page = [], 1
while page <= 60:
    A = requests.get(f"{R}/actions/artifacts", headers=H, params={"per_page": 100, "page": page, "name": "erase-" + name}, timeout=120).json().get("artifacts", [])
    if not A: break
    C += [a for a in A if a["name"] == "erase-" + name and not a["expired"] and a["size_in_bytes"] >= 1_500_000]
    page += 1
P = []
for best in sorted(C, key=lambda a: a["created_at"], reverse=True):   # edit 325: newest first, the first that holds a molecule file (a later report run keeps no .pat.gz)
    z = zipfile.ZipFile(io.BytesIO(requests.get(best["archive_download_url"], headers=H, timeout=1800).content))
    if not any(n.endswith(".pat.gz") for n in z.namelist()): print(f"::notice::artifact from run {best['workflow_run']['id']} ({best['created_at'][:10]}) holds no .pat.gz; trying the next"); continue
    d = os.path.join("stored_in", name); z.extractall(d); P = sorted(glob.glob(os.path.join(d, "**", "*.pat.gz"), recursive=True), key=os.path.getsize)
    print(f"::notice::artifact {best['name']} {round(best['size_in_bytes'] / 1e6, 1)} MB from run {best['workflow_run']['id']} ({best['created_at'][:10]})"); break
if not P: print(f"::error::no kept artifact erase-{name} holds a molecule file ({len(C)} tried)"); sys.exit(2)
print(f"::notice::molecule file {os.path.basename(P[-1])} {round(os.path.getsize(P[-1]) / 1e6, 1)} MB")
r = subprocess.run([sys.executable, "Biological_Physics/MethylPhys/chain/MethylPhys_Interface/run_sample.py", "--pat", P[-1]] + args)
sys.exit(r.returncode)
