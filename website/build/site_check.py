#!/usr/bin/env python3
"""site_check.py - builds the web edition of the book exactly as website.yml does (LaTeXML, tectonic, the check buttons, the PDFs),
without publishing it, and reports the last lines of the build: used to test a branch before it reaches main.
Usage (explore workflow): python3 website/build/site_check.py"""
import os, subprocess, sys
os.makedirs("xout", exist_ok=True)
def run(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
r = run("sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive timeout 1500 apt-get install -y -q --no-install-recommends latexml "
        "texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-science poppler-utils imagemagick epubcheck")
print("install rc", r.returncode, flush=True)
r = run("curl -fsSL --retry 6 --retry-delay 20 -o /tmp/tectonic.tgz https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/"
        "tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz && sudo tar -xzf /tmp/tectonic.tgz -C /usr/local/bin tectonic")
print("tectonic rc", r.returncode, flush=True)
run("pip install -q numpy scipy sympy beautifulsoup4 matplotlib pillow pyarrow")
r = run("bash website/build/build.sh 2>&1")
out = (r.stdout or "") + (r.stderr or "")
open("xout/site_build_log.txt", "w").write(out)
lines = out.splitlines()
keys = [l for l in lines if any(k in l for k in ("rror", "fatal", "Traceback", "have no place", "check buttons", "site:"))]
print("build rc", r.returncode)
print("\n".join(keys[-40:]))
print("---- last lines ----")
print("\n".join(lines[-90:]))
for lg in ("website/_build/latexml.log", "website/_build/latexmlpost.log"):
    if os.path.exists(lg):
        L = open(lg, errors="replace").read().splitlines()
        hits = [i for i, l in enumerate(L) if l.startswith(("Error", "Fatal")) or "Error:" in l]
        print("====", lg, "lines", len(L), "error lines", len(hits))
        for i in hits[:12]: print("\n".join(L[max(0, i - 2): i + 6])); print("--")
        print("---- tail ----"); print("\n".join(L[-40:]))
sys.exit(r.returncode)
