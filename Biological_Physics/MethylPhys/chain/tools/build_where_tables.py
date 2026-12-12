#!/usr/bin/env python3
"""Builds the Locator's place tables (where_units_v1/v2, where_regions_v1/v2) from public UCSC hg19 files and the chain's own array key and
Law Sphere units, by the two builders in Runtime Matrices/Where. Downloads hg19.fa.gz, cpgIslandExt, refGene, knownGene and kgXref from UCSC.
Usage: python3 tools/build_where_tables.py OUT_DIR"""
import os, subprocess, sys, urllib.request
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(CH, "Runtime Matrices", "Where"); out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
U = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19"; dl = os.path.join(out, "_dl"); os.makedirs(dl, exist_ok=True)
files = {"hg19.fa.gz": f"{U}/bigZips/hg19.fa.gz", "cpgIslandExt.txt.gz": f"{U}/database/cpgIslandExt.txt.gz", "refGene.txt.gz": f"{U}/database/refGene.txt.gz",
         "knownGene.txt.gz": f"{U}/database/knownGene.txt.gz", "kgXref.txt.gz": f"{U}/database/kgXref.txt.gz"}
for n, u in files.items():
    p = os.path.join(dl, n)
    if not os.path.exists(p): print("download", n, flush=True); urllib.request.urlretrieve(u, p)
key = os.path.join(CH, "..", "atlas", "v2.1", "sites_sequencing_key.parquet"); units = os.path.join(CH, "Runtime Matrices", "Seq_Atlas", "law_sphere", "units.npz")
v1 = os.path.join(out, "v1"); v2 = os.path.join(out, "v2")
subprocess.run([sys.executable, os.path.join(W, "build_where_ref.py"), os.path.join(dl, "hg19.fa.gz"), os.path.join(dl, "cpgIslandExt.txt.gz"), os.path.join(dl, "refGene.txt.gz"), key, units, v1], check=True)
subprocess.run([sys.executable, os.path.join(W, "build_where_genes_v2.py"), v1, os.path.join(dl, "refGene.txt.gz"), os.path.join(dl, "knownGene.txt.gz"), os.path.join(dl, "kgXref.txt.gz"), os.path.join(dl, "cpgIslandExt.txt.gz"), v2], check=True)
for d in (v1, v2):
    for f in sorted(os.listdir(d)): os.replace(os.path.join(d, f), os.path.join(out, f)); print("built", f, os.path.getsize(os.path.join(out, f)), flush=True)
