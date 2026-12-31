#!/usr/bin/env python3
"""run_folder.py: every sample in a folder through the one button, one after another.

Put your files in one folder and run
    python3 IAMCell_Instrument/chain/interface/run_folder.py MY_SAMPLES --out reports
Each sample found is read by run_sample.py with its defaults and gets its own report (HTML and PDF) and data bundle in --out.
A sample the one button refuses keeps its refusal record; the next sample still runs. summary.csv in --out lists every sample,
the command that read it, how it ended and where its report is.

What is found, by file name:
    NAME_Grn.idat[.gz] with NAME_Red.idat[.gz]     an Illumina array (EPIC v1, EPIC v2 or 450K)
    NAME.pat / NAME.pat.gz                          a molecule file of a sequencing library (wgbstools, hg19 CpG numbering)
    NAME.cov / .cov.gz / .bismark.cov.gz            a per-CpG methylation table (Bismark coverage); --genome gives its build
    NAME.bam                                        an aligned bisulfite or enzymatic sequencing BAM; needs --ref-fasta
Optional samples.csv in the folder (columns: name, then any of sex, age, specimen, id) adds what you know about a sample; each value
is passed to the one button as declared (see run_sample.py --help for how each declared value is used).
Sequencing samples need the IAMCell atlas v3 (IAMCELL_ATLAS); array samples do not."""
import argparse, csv, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = os.path.join(HERE, "run_sample.py")


def find(folder):
    """The samples in a folder: [(name, kind, [arguments for run_sample.py])], in name order."""
    fs = sorted(os.listdir(folder)); out = []; P = lambda f: os.path.join(folder, f)
    for f in fs:
        m = re.match(r"(.+)_Grn\.idat(\.gz)?$", f, re.I)
        if m:
            red = [g for g in fs if re.match(re.escape(m.group(1)) + r"_Red\.idat(\.gz)?$", g, re.I)]
            if red: out.append((m.group(1), "array", ["--grn", P(f), "--red", P(red[0])]))
            else: out.append((m.group(1), "array", None))
            continue
        for kind, rx, flag in (("sequencing molecules", r"(.+?)\.pat(\.gz)?$", "--pat"),
                               ("sequencing coverage", r"(.+?)(\.bismark)?\.cov(\.gz)?$", "--coverage"),
                               ("sequencing BAM", r"(.+?)\.bam$", "--bam")):
            m = re.match(rx, f, re.I)
            if m: out.append((m.group(1), kind, [flag, P(f)])); break
    return out


def known(folder):
    """samples.csv beside the files, if present: {name: {column: value}}."""
    p = os.path.join(folder, "samples.csv")
    if not os.path.exists(p): return {}
    with open(p, newline="", encoding="utf-8") as fh:
        return {r["name"].strip(): {k: (v or "").strip() for k, v in r.items() if k != "name" and (v or "").strip()} for r in csv.DictReader(fh) if r.get("name")}


def main():
    ap = argparse.ArgumentParser(description="Read every sample in a folder with the one button (run_sample.py).")
    ap.add_argument("folder", help="the folder holding your sample files")
    ap.add_argument("--out", default="reports", help="where the reports, bundles and summary.csv are written")
    ap.add_argument("--genome", default="hg19", choices=["hg19", "hg38"], help="the genome build of coverage tables")
    ap.add_argument("--ref-fasta", default=None, help="the indexed reference FASTA your BAM files were aligned to")
    ap.add_argument("--list", action="store_true", help="only list what would be read, and how")
    a, extra = ap.parse_known_args()
    S = find(a.folder); K = known(a.folder)
    if not S: sys.exit(f"no sample files found in {a.folder} (see run_folder.py --help for the names it looks for)")
    os.makedirs(a.out, exist_ok=True); rows = []
    for name, kind, args in S:
        if args is None:
            rows.append(dict(name=name, kind=kind, status="not run", reason="green IDAT without its red partner", report="", command=""))
            if a.list: print(kind.ljust(22), "NOT RUN:", rows[-1]["reason"], f"({name})")
            continue
        cmd = [sys.executable, ONE] + args + ["--id", K.get(name, {}).get("id", name), "--out", os.path.join(a.out, name + ".html")]
        if kind == "sequencing coverage": cmd += ["--genome", a.genome]
        if kind == "sequencing BAM":
            if not a.ref_fasta:
                rows.append(dict(name=name, kind=kind, status="not run", reason="a BAM needs --ref-fasta", report="", command=""))
                if a.list: print(kind.ljust(22), "NOT RUN:", rows[-1]["reason"], f"({name})")
                continue
            cmd += ["--ref-fasta", a.ref_fasta]
        for k in ("sex", "age", "specimen"):
            if K.get(name, {}).get(k): cmd += ["--" + k, K[name][k]]
        cmd += extra
        if a.list: print(kind.ljust(22), " ".join(cmd)); continue
        t = time.time(); print(f"[{len(rows) + 1}/{len(S)}] {name} ({kind})", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        open(os.path.join(a.out, name + ".log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
        tail = [l for l in (r.stdout + r.stderr).strip().splitlines() if l.strip()][-1:] or [""]
        rows.append(dict(name=name, kind=kind, status="read" if r.returncode == 0 else "refused or stopped",
                         reason="" if r.returncode == 0 else tail[0][:300], report=os.path.join(a.out, name + ".html") if r.returncode == 0 else "",
                         command=" ".join(cmd), minutes=round((time.time() - t) / 60, 1)))
    if a.list: return
    with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "kind", "status", "reason", "report", "minutes", "command"]); w.writeheader(); w.writerows(rows)
    n = sum(r["status"] == "read" for r in rows)
    print(f"{n} of {len(rows)} samples read; summary: {os.path.join(a.out, 'summary.csv')}")


if __name__ == "__main__":
    main()
