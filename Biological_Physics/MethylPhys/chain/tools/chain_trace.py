#!/usr/bin/env python3
"""chain_trace.py: run the one button on one sample and record every stop it makes, for the chain map.

    python3 tools/chain_trace.py --trace-dir DIR -- <the run_sample.py options, as a researcher gives them>

The one button runs unchanged, in this process. Recorded, in order:
  functions   every chain function the first time it is called: file::name, the chain function that called it, the time, the process
              (the molecule passes run in forked worker processes; each process writes its own events as they happen, merged at the end)
  files       every file the run opens or looks for (open, gzip, numpy, pandas, pyarrow, pysam; existence checks on reference paths), with the
              chain function that touched it, whether it existed, and its size
  programs    every outside program the run starts (R for EPIC v2, git), with its command
  printed     every line the run prints (the stage narrative), with the time
  bundle      every section of the bundle the run writes, with its status and reason (a fork not taken says why)
Nothing is changed in any reading: the tracer only watches. Output: DIR/trace.json (and DIR/events_<pid>.jsonl, the raw events)."""
import sys, os, json, time, builtins, io, threading, runpy, subprocess as _sp

HERE = os.path.dirname(os.path.realpath(__file__)); CHAIN = os.path.dirname(HERE); ME = os.path.realpath(__file__)
RS = os.path.join(CHAIN, "MethylPhys_Interface", "run_sample.py")
T0 = time.time(); _seen = set(); _count = {}; _root = os.getpid(); _fin = [False]; _files_seen = set(); _lock = threading.RLock(); _busy = threading.local(); _codes = {}; _out = {}; DIR = None
_open0 = builtins.open


def _sink():
    pid = os.getpid()
    if pid not in _out: _out[pid] = _open0(os.path.join(DIR, f"events_{pid}.jsonl"), "a", buffering=1)
    return _out[pid]


def _write(ev):
    ev["t"] = round(time.time() - T0, 4); ev["pid"] = os.getpid()
    try:
        with _lock: _sink().write(json.dumps(ev, default=str) + "\n")
    except Exception: pass


def _emit(ev):
    if getattr(_busy, "on", False): return   # never record the tracer's own work
    _busy.on = True
    try: _write(ev)
    finally: _busy.on = False


def _rel(fn):
    return os.path.relpath(fn, CHAIN) if fn.startswith(CHAIN) else fn


def _norm(fn):
    """The chain file a code object belongs to (real path), or None for anything outside the chain and for the tracer itself."""
    r = _codes.get(fn, 0)
    if r == 0:
        q = os.path.realpath(os.path.abspath(fn)) if fn and not fn.startswith("<") else ""
        r = q if (q.startswith(CHAIN + os.sep) and q != ME and not q.endswith(os.sep + "chain_trace.py")) else None
        _codes[fn] = r
    return r


def _chain_frame(f):
    while f is not None:
        if _norm(f.f_code.co_filename): return f
        f = f.f_back
    return None


def _key(f):
    c = f.f_code; return f"{_rel(_norm(c.co_filename) or c.co_filename)}::{getattr(c, 'co_qualname', c.co_name)}"


def _prof(frame, event, arg):
    if event != "call" or getattr(_busy, "on", False): return
    c = frame.f_code; fn = _norm(c.co_filename)
    if not fn: return
    k = (fn, c.co_firstlineno); _count[k] = _count.get(k, 0) + 1
    if not _fin[0] and os.getpid() != _root:   # a forked worker: its counts are written when it exits
        _fin[0] = True
        try:
            import multiprocessing.util as _mu; _mu.Finalize(None, _dump_counts, exitpriority=100)
        except Exception: pass
    if k in _seen: return
    _seen.add(k); up = _chain_frame(frame.f_back)
    _emit(dict(kind="function", key=_key(frame), line=c.co_firstlineno, caller=_key(up) if up else None))


def _dump_counts():
    try:
        with _open0(os.path.join(DIR, f"counts_{os.getpid()}.json"), "w") as f: json.dump({f"{_rel(k[0])}:{k[1]}": n for k, n in _count.items()}, f)
    except Exception: pass


def _file(path, how, mode="r"):
    if getattr(_busy, "on", False): return
    _busy.on = True
    try:
        p = os.path.abspath(os.fspath(path))
        if p.startswith(DIR) or "/__pycache__/" in p or p.endswith(".pyc") or p.startswith(("/proc", "/dev", "/sys")): return
        if p.endswith(".py") and p.startswith(CHAIN): return
        up = _chain_frame(sys._getframe(2)); by = _key(up) if up else None; k = (p, how, by, mode[:1])
        if k in _files_seen: return
        _files_seen.add(k); ex = os.path.exists(p)
        _write(dict(kind="file", path=p, how=how, mode=mode, by=by, exists=ex, bytes=(os.path.getsize(p) if ex and os.path.isfile(p) else None)))
    except Exception: pass
    finally: _busy.on = False


def _wrap(mod, name, how, argpos=0, kw="path"):
    f0 = getattr(mod, name, None)
    if f0 is None: return
    def w(*a, **k):
        p = a[argpos] if len(a) > argpos else k.get(kw)
        if isinstance(p, (str, bytes, os.PathLike)): _file(p, how, str(k.get("mode", a[1] if how == "open" and len(a) > 1 and isinstance(a[1], str) else "r")))
        return f0(*a, **k)
    setattr(mod, name, w)


REF_HINTS = ("Runtime Matrices", "/atlas", "IAMCell", "Atlas", ".parquet", ".npz", ".bed", ".json", ".csv", ".tsv", ".gz", ".chain")


def _wrap_exists(mod, name):
    f0 = getattr(mod, name)
    def w(p, *a, **k):
        r = f0(p, *a, **k)
        try:
            s = os.fspath(p)
            if isinstance(s, str) and any(h in s for h in REF_HINTS): _file(s, "looked for")
        except Exception: pass
        return r
    setattr(mod, name, w)


def _wrap_programs():
    for name in ("run", "Popen", "check_output", "call"):
        f0 = getattr(_sp, name)
        def w(*a, _f0=f0, _n=name, **k):
            cmd = a[0] if a else k.get("args"); up = _chain_frame(sys._getframe(1))
            _emit(dict(kind="program", how=_n, command=cmd if isinstance(cmd, str) else [str(x) for x in (cmd or [])], by=_key(up) if up else None))
            return _f0(*a, **k)
        setattr(_sp, name, w)


class _Tee(io.TextIOBase):
    def __init__(self, s): self.s = s; self.buf = ""
    def write(self, x):
        self.s.write(x); self.buf += x
        while "\n" in self.buf:
            l, self.buf = self.buf.split("\n", 1)
            if l.strip(): _emit(dict(kind="printed", line=l[:2000]))
        return len(x)
    def flush(self): self.s.flush()


def _install():
    _wrap(builtins, "open", "open", 0, "file")
    import gzip, bz2, lzma
    for m in (gzip, bz2, lzma): _wrap(m, "open", "open", 0, "filename")
    try:
        import numpy as np; _wrap(np, "load", "numpy", 0, "file"); _wrap(np, "loadtxt", "numpy", 0, "fname")
    except Exception: pass
    try:
        import pandas as pd
        for n in ("read_parquet", "read_csv", "read_table", "read_json", "read_feather", "read_pickle"): _wrap(pd, n, "pandas", 0, "path" if n != "read_csv" else "filepath_or_buffer")
    except Exception: pass
    try:
        import pyarrow.parquet as pq
        for n in ("read_table", "read_schema", "read_metadata", "ParquetFile"): _wrap(pq, n, "pyarrow", 0, "source")
    except Exception: pass
    try:
        import pysam
        for n in ("AlignmentFile", "FastaFile", "TabixFile", "VariantFile"): _wrap(pysam, n, "pysam", 0, "filename")
    except Exception: pass
    for m in (os.path,): _wrap_exists(m, "exists"); _wrap_exists(m, "isfile")
    _wrap_programs()
    threading.setprofile(_prof); sys.setprofile(_prof)


def _bundle_path(argv):
    for k in ("--bundle",):
        if k in argv: return argv[argv.index(k) + 1]
    if "--out" in argv: return os.path.splitext(argv[argv.index("--out") + 1])[0] + "_bundle.json"
    return None


def _merge(argv, rc, wall):
    sys.setprofile(None); threading.setprofile(None)
    _dump_counts(); C = {}
    for n in os.listdir(DIR):
        if n.startswith("counts_"):
            for k, v in json.load(_open0(os.path.join(DIR, n))).items(): C[k] = C.get(k, 0) + v
    for f in _out.values():
        try: f.close()
        except Exception: pass
    ev = []
    for n in sorted(os.listdir(DIR)):
        if n.startswith("events_") and n.endswith(".jsonl"):
            for l in _open0(os.path.join(DIR, n)):
                try: ev.append(json.loads(l))
                except Exception: pass
    ev.sort(key=lambda e: e["t"]); root = os.getpid()
    for i, e in enumerate(ev):
        e["i"] = i; e["worker"] = e.pop("pid") != root
        if e["kind"] == "function": e["calls"] = C.get(f"{e['key'].split('::')[0]}:{e['line']}")
    B = {}; bp = _bundle_path(argv)
    if bp and os.path.exists(bp):
        b = json.load(_open0(bp))
        for k, v in b.items():
            if isinstance(v, dict): B[k] = dict(status=v.get("status") or v.get("state"), reason=(str(v.get("reason"))[:400] if v.get("reason") else None), keys=sorted(v)[:40])
            else: B[k] = dict(value=str(v)[:200])
    try: commit = _sp.run(["git", "-C", CHAIN, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception: commit = None
    T = dict(tool="chain_trace.py v3", chain_commit=commit, python=sys.version.split()[0], command=["run_sample.py"] + argv, exit_code=rc, wall_seconds=round(wall, 1),
             bundle=bp, bundle_sections=B, functions=[e for e in ev if e["kind"] == "function"], files=[e for e in ev if e["kind"] == "file"],
             programs=[e for e in ev if e["kind"] == "program"], printed=[e for e in ev if e["kind"] == "printed"])
    json.dump(T, _open0(os.path.join(DIR, "trace.json"), "w"), indent=1, default=str)
    sys.__stdout__.write(f"chain_trace: {len(T['functions'])} functions, {len(T['files'])} file touches, {len(T['programs'])} programs, "
                         f"{len(B)} bundle sections, exit {rc}, {wall:.0f} s\n")


def main():
    global DIR
    a = sys.argv[1:]
    if "--" not in a or "--trace-dir" not in a: sys.exit(__doc__)
    DIR = os.path.abspath(a[a.index("--trace-dir") + 1]); argv = a[a.index("--") + 1:]; os.makedirs(DIR, exist_ok=True)
    for n in os.listdir(DIR):
        if n.startswith(("events_", "counts_")): os.remove(os.path.join(DIR, n))
    sys.path.insert(0, os.path.dirname(RS)); sys.path.insert(0, CHAIN); sys.argv = [RS] + argv
    sys.stdout = _Tee(sys.__stdout__); _install(); t = time.time(); rc = 0
    try: runpy.run_path(RS, run_name="__main__")
    except SystemExit as e: rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e: rc = f"{type(e).__name__}: {e}"[:300]; _emit(dict(kind="printed", line=f"TRACE: the run raised {rc}"))
    finally:
        sys.stdout = sys.__stdout__; _merge(argv, rc, time.time() - t)


if __name__ == "__main__":
    main()
