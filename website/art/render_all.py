#!/usr/bin/env python3
"""Draw every IAMCell illustration from IAMCell's equations script and copy the credited photos, into the clone's figures folder.
Run by iamcell_sync on every sync, so no illustration is ever edited by hand. Usage: render_all.py IAMCELL_CLONE"""
import os, sys, shutil, subprocess
A = os.path.dirname(os.path.abspath(__file__)); R = sys.argv[1]; D = os.path.join(R, "5_Explanatory_Supplement", "figures"); os.makedirs(D, exist_ok=True)
PLATES = {"make_iam_ill_universe.py": "iam_ill_universe.png", "make_iam_panel_memory.py": "iam_panel_memory.png", "make_iam_ill_chipstack.py": "iam_ill_chipstack.png",
          "make_iam_ill_hardwaretest.py": "iam_ill_hardwaretest.png", "make_iam_ill_volts.py": "iam_ill_volts.png", "make_iam_ill_controlledclose.py": "iam_ill_controlledclose.png",
          "make_iam_ill_datasheet.py": "iam_ill_datasheet.png", "make_iam_ill_regulation.py": "iam_ill_regulation.png", "make_iam_ill_samegenome.py": "iam_ill_samegenome.png",
          "make_iam_panel_twocircuits.py": "iam_panel_twocircuits.png", "make_iam_ill_gridtable.py": "iam_ill_gridtable.png", "make_iam_ill_serpentstaff.py": "iam_ill_serpentstaff.png"}
for s, out in PLATES.items():
    r = subprocess.run([sys.executable, os.path.join(A, s), R, os.path.join(D, out)], cwd=A, capture_output=True, text=True)
    if r.returncode: sys.exit(f"render_all: {s} failed: {r.stderr[-400:]}")
for f in os.listdir(os.path.join(A, "brand")):
    if f.endswith(".jpg"): shutil.copyfile(os.path.join(A, "brand", f), os.path.join(D, f))
for f in os.listdir(os.path.join(A, "photos")):
    if f.endswith(".jpg"): shutil.copyfile(os.path.join(A, "photos", f), os.path.join(D, f))
print(f"render_all: {len(PLATES)} plates and the photos written to {D}")
