#!/usr/bin/env python3
"""Physics audit of the chain (CHAINAUDIT, 2026-12-06; author: 'confirm ... that every single piece of the chain has the right equations ... as long
as you use the one button push, the code keeps you aligned'; 'anything that can come from M, MUST'). Refuses a push when:
  1. the law module (chain/stage_law_constants.py, generated from IAM's derivation record) does not re-evaluate to its own values: every formula in
     its EQUATIONS is evaluated here, independently, under a fixed grammar (numbers, + - * / **, exp, log, inputs and earlier names only);
  2. its inputs differ from the canon (CANON/iam_canon.json dG_ATP, T_cell) or its M from the canon's M_cell;
  3. any law value (M, the floor, g/f, eps_law, E_hold, phi and its compact form, Q_cell, 2 phi) is typed in the chain's or the cell simulator's
     code or printed strings anywhere else. The values looked for are computed from the module here, at 3-5 significant figures as people round them; comments and
     docstrings are exempt (they record history), printed labels are not.
Usage: python3 CANON/physics_audit.py [--list]"""
import ast, json, math, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CH = os.path.join(ROOT, "Biological_Physics", "MethylPhys", "chain")
sys.path.insert(0, CH); import stage_law_constants as L
bad = []
# 1. independent re-evaluation
OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.Constant, ast.Name, ast.Load, ast.Call)
env = dict(L.INPUTS)
for name, expr in L.EQUATIONS:
    T = ast.parse(expr, mode="eval")
    for n in ast.walk(T):
        if not isinstance(n, OK) or (isinstance(n, ast.Call) and getattr(n.func, "id", "") not in ("exp", "log")) or (isinstance(n, ast.Name) and n.id not in env and n.id not in ("exp", "log")):
            bad.append(f"1. {name}: formula outside the grammar: {expr}"); break
    else:
        v = eval(compile(T, name, "eval"), {"__builtins__": {}}, dict(env, exp=math.exp, log=math.log)); env[name] = v
        if abs(v - getattr(L, name)) > 1e-12 * max(1.0, abs(v)): bad.append(f"1. {name}: module {getattr(L, name)!r} but its formula gives {v!r}")
# 1b. every law FUNCTION re-evaluated from its expression on a grid, against the module's generated function (single-source design 2026-12-09)
import itertools, subprocess
GRID = (0.02, 0.16, 0.3678794411714423, 0.6, 0.95, 1.5, 3.0)
for name, params, expr in getattr(L, "FUNCTIONS", []):
    T = ast.parse(expr, mode="eval"); env1 = dict(env)
    for combo in itertools.product(GRID, repeat=len(params)):
        loc = dict(env1, **dict(zip(params, combo)), exp=math.exp, log=math.log)
        try: want = eval(compile(T, name, "eval"), {"__builtins__": {}}, loc)
        except (ValueError, ZeroDivisionError, OverflowError): continue
        got = float(getattr(L, name)(*combo))
        if abs(got - want) > 1e-10 * max(1.0, abs(want)): bad.append(f"1b. {name}{combo}: module {got!r} but its expression gives {want!r}"); break
# 1c. no law formula typed by hand in the chain (CANON/law_formula_check.py)
_r = subprocess.run([sys.executable, os.path.join(ROOT, "CANON", "law_formula_check.py"), CH], capture_output=True, text=True)
if _r.returncode: bad += ["1c. " + x for x in _r.stdout.strip().splitlines()]
# 2. inputs against the canon
K = json.load(open(os.path.join(ROOT, "CANON", "iam_canon.json"), encoding="utf-8"))["constants"]
if abs(L.DG_ATP - K["dG_ATP"]["value"]) > 1e-9: bad.append(f"2. DG_ATP {L.DG_ATP} but CANON dG_ATP {K['dG_ATP']['value']}")
if abs(L.T_CELL - K["T_cell"]["value"]) > 1e-9: bad.append(f"2. T_CELL {L.T_CELL} but CANON T_cell {K['T_cell']['value']}")
if round(L.M, 2) != round(K["M_cell"]["value"], 2): bad.append(f"2. M {L.M:.4f} but CANON M_cell {K['M_cell']['value']}")
# 3. typed law values anywhere else in the chain
LAW = {k: getattr(L, k) for k in ("M", "FLOOR", "G_OVER_F", "EPS_LAW", "E_HOLD", "PHI", "PHI_COMPACT", "Q_CELL", "N_TYPICAL")}
pats = {}
for k, v in LAW.items():
    for sig in (3, 4, 5):
        s = f"{v:.{sig}g}"
        if "e" in s: m, e = s.split("e"); pats[k + "@" + s] = re.compile(r"(?<![\d.])" + re.escape(m) + r"\d*\s*(?:e|E|\\times\s*10\^\{?|x\s*10\^?)\s*" + str(int(e)) + r"\b")
        elif len(s.replace(".", "").lstrip("0")) >= 3: pats[k + "@" + s] = re.compile(r"(?<![\d.])" + re.escape(s) + r"(?!\d)")
def code_text(path):
    src = open(path, encoding="utf-8").read(); T = ast.parse(src); doc = set()
    for n in ast.walk(T):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            doc.update(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    return [(i, l.split("#")[0] if not l.lstrip().startswith(("'", '"', "f'", 'f"')) else l) for i, l in enumerate(src.split("\n"), 1) if i not in doc and not l.lstrip().startswith("#")]
for dp, dn, fn in [x for d in (CH, os.path.join(ROOT, "Biological_Physics", "MethylPhys", "minicell")) for x in os.walk(d)]:
    for f in fn:
        if not f.endswith(".py") or f == "stage_law_constants.py": continue
        p = os.path.join(dp, f)
        for i, l in code_text(p):
            for k, rx in pats.items():
                if rx.search(l): bad.append(f"3. {os.path.relpath(p, ROOT)}:{i} types {k.split('@')[0]} ({k.split('@')[1]}): import it from stage_law_constants | {l.strip()[:140]}")
if "--list" in sys.argv or bad:
    for b in bad: print(b)
print(f"physics audit: {'REFUSED' if bad else 'ok'} ({len(L.EQUATIONS)} formulas re-evaluated, inputs against the canon, {len(pats)} law-value patterns scanned)")
sys.exit(1 if bad else 0)
