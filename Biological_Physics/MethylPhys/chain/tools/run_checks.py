#!/usr/bin/env python3
"""Run named planted checks of wire_checks.CHECKS, each in its own process with a time limit, and write one line per check.
Used by the check fan-out (one machine per batch of checks, all batches at once); the same lines as a single machine running every check.
Usage: python3 tools/run_checks.py --names W1,W2,... [--out xout/checks.txt] [--timeout 1800]
A check that needs the full Atlas_IAMCell v3 and finds no IAMCELL_ATLAS is written as NEEDS_ATLAS, so it is sent to a machine that holds the atlas."""
import argparse, json, os, subprocess, sys, time

CHAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(names, out, timeout):
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w") as fh:
        for k in names:
            t = time.time()
            try:
                r = subprocess.run([sys.executable, "wire_checks.py", k], cwd=CHAIN, capture_output=True, text=True, timeout=timeout)
                line = next((l for l in r.stdout.splitlines() if l.startswith(("PASS ", "FAIL "))), None)
                if line is None:
                    err = (r.stderr or r.stdout)[-400:]
                    kind = "NEEDS_ATLAS" if ("IAMCELL_ATLAS" in err or "partial copy" in err or "ATLAS_INCOMPLETE" in err) else "ERROR"
                    line = f"{kind} {k} " + json.dumps(dict(error=err))
            except subprocess.TimeoutExpired:
                line = f"TIMEOUT {k} (over {timeout} s on this machine)"
            fh.write(line + f"  [{time.time() - t:.0f}s]\n"); fh.flush(); print(line[:300], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--names", required=True); ap.add_argument("--out", default="xout/checks.txt"); ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    run([x for x in a.names.split(",") if x], os.path.abspath(a.out), a.timeout)
