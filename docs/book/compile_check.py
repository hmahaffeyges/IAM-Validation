#!/usr/bin/env python3
"""compile_check.py - compiles the whole book on a clean machine (GitHub's explore workflow) and reports every LaTeX error, the undefined
references and the page count; the PDF goes into the run's artifact. Usage: python3 docs/book/compile_check.py"""
import os, re, subprocess, sys, tarfile
B = os.path.join(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("xout", exist_ok=True)
def run(c, **k): return subprocess.run(c, shell=True, capture_output=True, text=True, **k)
pk = "texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-fonts-extra texlive-science texlive-pictures texlive-bibtex-extra lmodern latexmk biber"
r = run("sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq " + pk)
print("install rc", r.returncode, r.stderr[-400:])
main = open(os.path.join(B, "main.tex")).read()
eng = "-pdf"
# each pass is bounded, so a pass that never ends still leaves its log (the last file it was reading names the place)
for step in ("pdflatex", "bibtex", "pdflatex", "pdflatex"):
    r = run(("timeout 1200 pdflatex -interaction=nonstopmode -file-line-error main.tex" if step == "pdflatex" else "bibtex main"), cwd=B)
    print(step, "rc", r.returncode, flush=True)
    if r.returncode == 124: print("a pass did not finish in 20 minutes; stopped", flush=True); break
_lg = open(os.path.join(B, "main.log"), encoding="latin-1").read() if os.path.exists(os.path.join(B, "main.log")) else ""
_files = re.findall(r"\(\./([\w/.-]+\.tex)", _lg.replace("\n", ""))
open("xout/last_files.txt", "w").write("\n".join(_files[-15:]) + "\n" + _lg[-3000:])
log = open(os.path.join(B, "main.log"), encoding="latin-1").read() if os.path.exists(os.path.join(B, "main.log")) else ""
errs = re.findall(r"(?m)^(\./[^:\n]+:\d+: .*|! .*)$", log)
undef = sorted(set(re.findall(r"Reference `([^']+)' on page", log)))
pages = re.search(r"Output written on main\.pdf \((\d+) pages", log)
import collections
byfile = collections.Counter(e.split(":")[0] for e in errs if e.startswith("./"))
fatal = re.findall(r"(?m)^(! (?:Emergency stop|Fatal error|TeX capacity exceeded|==> Fatal).*)$", log) + re.findall(r"(?m)^(\*\* .*|.*No pages of output.*)$", log)
s = [f"pdflatex rc {r.returncode}", "last files read: " + ", ".join(_files[-4:]), f"pages {pages.group(1) if pages else 'none'}", f"errors {len(errs)}", "errors by file: " + ", ".join(f"{k} {v}" for k, v in byfile.most_common()), "fatal: " + " | ".join(fatal[:5])] + [e for e in errs if e.startswith("./")][:40] + [e for e in errs if e.startswith("!")][:20] + [f"undefined references {len(undef)}"] + undef[:80] + ["log ends:"] + [ln for ln in log.splitlines()[-45:]]
open("xout/compile_summary.txt", "w").write("\n".join(s) + "\n"); print("\n".join(s))
open("xout/main_log_tail.txt", "w").write(log[-20000:])
if os.path.exists(os.path.join(B, "main.pdf")):
    with tarfile.open("xout/book_pdf.tar.gz", "w:gz") as t: t.add(os.path.join(B, "main.pdf"), arcname="main.pdf")
sys.exit(0 if pages else 1)
