#!/usr/bin/env python3
"""Hand-typed law formulas in the chain (2026-12-09; author: 'hand writing is kept at a minimum to prevent things from going stale').
Any arithmetic in a chain stage on a law-module value (LC.NAME, or a module-level alias NAME = LC.NAME) is a law formula typed by hand: it must
be an IAM-Web law function, generated into the law module, and called. Exempt only: a law function's own call, and passing a value through.
Usage: python3 CANON/law_formula_check.py [CHAIN_DIR] [--json OUT]. Exit 1 when any hit is found. Run by CANON/physics_audit.py on every push."""
import ast, glob, os, sys, json
CH = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Biological_Physics', 'MethylPhys', 'chain'); sys.path.insert(0, CH); import stage_law_constants as LC
FN = {f[0] for f in LC.FUNCTIONS}
NAMES = {n for n in dir(LC) if n.isupper() and not n.startswith("_")} - FN - {"INPUTS", "EQUATIONS", "FUNCTIONS", "SOURCES", "TAGS", "BAND", "DATABASE_FINGERPRINT"}
SKIP = ("stage_law_constants.py", "wire_checks.py")
out = []
for f in sorted(glob.glob(os.path.join(CH, "*.py")) + glob.glob(os.path.join(CH, "MethylPhys_Interface", "*.py"))):
    rel = os.path.relpath(f, CH)
    if rel in SKIP or rel.startswith(("release_check", "build_", "dev_")): continue
    try: s = open(f).read(); T = ast.parse(s)
    except Exception: continue
    mods = {a.asname or a.name for n in ast.walk(T) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names if a.name == "stage_law_constants"}
    if not mods: continue
    alias = set()
    for n in T.body:
        if isinstance(n, ast.Assign):
            for tgt, val in zip(n.targets[0].elts if isinstance(n.targets[0], ast.Tuple) else n.targets, n.value.elts if isinstance(n.value, ast.Tuple) else [n.value]):
                if isinstance(tgt, ast.Name) and isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name) and val.value.id in mods and val.attr in NAMES: alias.add(tgt.id)
    L = s.splitlines(); seen = set()
    for n in ast.walk(T):
        if isinstance(n, ast.BinOp) and n.lineno not in seen:
            used = {a.attr for a in ast.walk(n) if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id in mods and a.attr in NAMES}
            used |= {a.id for a in ast.walk(n) if isinstance(a, ast.Name) and a.id in alias}
            if used: seen.add(n.lineno); out.append(dict(file=rel, line=n.lineno, law_names=sorted(used), code=L[n.lineno - 1].strip()[:160]))
for o in out: print(f"{o['file']}:{o['line']} {o['law_names']} | {o['code']}")
print(f"law formula check: {len(out)} hand-typed law formula(s)")
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
sys.exit(1 if out else 0)
