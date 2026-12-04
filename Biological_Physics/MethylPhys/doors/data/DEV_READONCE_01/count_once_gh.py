"""Keep-every-count read of one published molecule file on GitHub's machines (OW-READ-ONCE step 3; F425; run by explore.yml).
Usage: count_once_gh.py GSM [KEY]. The chain fetches the sample's hg19 molecule file from GEO itself (--geo-pat, rule 23b), the hg19 CpG positions are built on the machine
from the public UCSC genome (build_cpg_positions.py, checked against the chain's numbering), and the ONE BUTTON reads it once with every stored
output the chain writes (bundle, Law Sphere counts and units, Globe blocks, Stage Q2's stored counter with density tallies). Everything goes into
xout/<KEY>_counts.tar.gz (kept as the run's artifact); nothing is judged here. Same command as the Google counting pass, so the files are alike."""
import os, sys, re, subprocess, tarfile, time, urllib.request
G = sys.argv[1]; KEY = sys.argv[2] if len(sys.argv) > 2 else f"full_{G}"
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, "..", "..", "..", "..", ".."))
CH = os.path.join(ROOT, "Biological_Physics", "MethylPhys", "chain"); X = os.path.join(ROOT, "xout"); W = os.path.join(ROOT, "w"); os.makedirs(X, exist_ok=True); os.makedirs(W, exist_ok=True)
def get(url, out, tries=6):
    for t in range(tries):
        try:
            urllib.request.urlretrieve(url, out); return True
        except Exception as e: print("fetch try", t + 1, url[-60:], e, flush=True); time.sleep(60 * (t + 1))
    return False
FA = os.path.join(W, "hg19.fa.gz"); POS = os.path.join(W, "pos.npz")
assert get("https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz", FA), "genome not fetched"
subprocess.run([sys.executable, os.path.join(H, "build_cpg_positions.py"), FA, CH, POS], check=True); os.remove(FA)
O = os.path.join(X, KEY); env = dict(os.environ, IAM_Q2_POSITIONS=POS)
cmd = [sys.executable, "run_sample.py", "--geo-pat", G, "--specimen", "sorted cells", "--id", KEY, "--out", O + ".html", "--bundle", O + "_bundle.json",
       "--law-counts-out", O + "_counts.npz", "--globe-blocks-out", O + "_blocks.npz", "--q2-counts-out", O + "_q2counts.json.gz", "--q2-positions", POS,
       "--law-sphere-out", O + "_law_sphere.npz"]
with open(O + "_run.txt", "w") as lg: rc = subprocess.run(cmd, cwd=os.path.join(CH, "MethylPhys_Interface"), stdout=lg, stderr=subprocess.STDOUT, env=env).returncode
print(KEY, "rc", rc, flush=True)
with tarfile.open(os.path.join(X, f"{KEY}_counts.tar.gz"), "w:gz") as tf:
    for s in ("_bundle.json", "_counts.npz", "_blocks.npz", "_q2counts.json.gz", "_law_sphere.npz", "_run.txt"):
        if os.path.exists(O + s): tf.add(O + s, arcname=os.path.basename(O + s))
open(os.path.join(X, f"{KEY}_summary.txt"), "w").write(f"{KEY} rc {rc}; kept: " + ", ".join(s for s in ("bundle", "q2counts", "law_sphere", "counts", "blocks") if os.path.exists(O + "_" + s + (".json" if s == "bundle" else ".json.gz" if s == "q2counts" else ".npz"))) + "\n")
sys.exit(0 if rc == 0 and os.path.exists(O + "_q2counts.json.gz") else 1)
