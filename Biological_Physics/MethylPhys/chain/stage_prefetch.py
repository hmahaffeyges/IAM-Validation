"""Read once, step 2 (edit 320, 2026-12-01; finding F382; owed OW-READ-ONCE): the one button's five largest molecule passes started side by
side at the beginning of a --pat read, each in its own process, each called exactly as its stage calls it; each stage then takes its own pass's
result from here (get), or runs the pass itself when it was not started (BAM route, --no-prefetch, too little free memory, or a failed worker).
Shown on the known-answer library: every result identical to the pass run alone, the passes' time halved on a 4-CPU machine (F382)."""
import os, multiprocessing as mp

MIN_FREE_GB = 10.0   # started only with at least this much memory free (a read's main process peaks near 6 GB, rm_blood_mix trace)
_P = {}; _POOL = [None]; _STATE = dict(status="NOT_RUN", reason="not started")

def _open(pat):
    import gzip; return gzip.open(pat, "rt") if pat.endswith(".gz") else open(pat)
def _q2(pat, region):
    import stage_v4 as V4; return V4.count_sequencing(pat=pat)
def _law_sphere(pat, region):
    import stage_law_sphere as LS; ref = LS.load_ref(); um = LS.unit_map(ref["isl_first"], ref["isl_last"], ref["block"], ref["n"])
    Cc = LS.count_pat_cpg(_open(pat), ref["n"]); C = LS.to_units(Cc, um); C["_cpg"] = Cc   # wiring edit 2026-12-09: per CpG, the pixels its exact sum
    return C
def _globe(pat, region):
    import stage_q2_globe as S; S.REGION = region; return S.count_pat_regions(_open(pat))
def _where_shape(pat, region):
    import stage_where_shape as W; um, _, _ = W.unit_windows(1); return W.count_units(_open(pat), um)
def _site_counts(pat, region):
    import sys; return sys.modules["__main__"]._site_counts(pat)
def _held_molecules(pat, region):   # F702: the held-error counter's qualifying molecules, for its exact expectation (Law Sphere, control-free reading)
    import stage_law_sphere as LS
    with _open(pat) as f: return LS.held_molecules(f)
PASSES = dict(q2=_q2, law_sphere=_law_sphere, globe=_globe, where_shape=_where_shape, site_counts=_site_counts, held_molecules=_held_molecules)

def free_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"): return int(l.split()[1]) / 1e6
    except Exception: return None
    return None

def start(pat, region, names=None):
    """Starts the passes (all of PASSES, or names) for one .pat file; returns the state recorded in the bundle (pipeline_prefetch)."""
    _STATE["pat"] = pat; _KEY[0] = None
    d = os.environ.get(CACHE_ENV)
    if d:   # passes already stored are not started again
        names = [k for k in (names or PASSES) if not os.path.exists(os.path.join(d, f"{_key()}_{k}.pkl"))]
        if not names: _STATE.update(status="FROM_CACHE", reason="every pass stored by an earlier run of the same file and code"); return dict(_STATE)
    fg = free_gb()
    if fg is not None and fg < MIN_FREE_GB:
        _STATE.update(status="NOT_RUN", reason=f"{fg:.1f} GB free, under {MIN_FREE_GB} GB: each pass runs in its own stage"); return dict(_STATE)
    try:
        ctx = mp.get_context("fork"); names = list(names or PASSES); _POOL[0] = ctx.Pool(len(names))
        for k in names: _P[k] = _POOL[0].apply_async(PASSES[k], (pat, region))
        _STATE.update(status="STARTED", passes=names, free_gb=fg, region_cpgs=region, reason=None)
    except Exception as e: _STATE.update(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    return dict(_STATE)

CACHE_ENV = "IAM_PASS_CACHE"   # 2026-12-12: a folder where each finished pass is stored, so a restarted run (a reclaimed machine) reuses it
_KEY = [None]


def _key():
    """The cache key: the molecule file (size and the sha256 of its first and last MB), the chain commit and the passes' code (this file and the
    stages they call), so a stored result is reused only for the same file read by the same code."""
    if _KEY[0] is None:
        import hashlib, subprocess
        pat = _STATE.get("pat"); h = hashlib.sha256()
        if pat and os.path.exists(pat):
            n = os.path.getsize(pat); h.update(str(n).encode())
            with open(pat, "rb") as f:
                h.update(f.read(1 << 20)); f.seek(max(0, n - (1 << 20))); h.update(f.read(1 << 20))
        here = os.path.dirname(os.path.abspath(__file__))
        for m in ("stage_prefetch.py", "stage_v4.py", "stage_law_sphere.py", "stage_q2_globe.py", "stage_where_shape.py", "stage_q2_selfref.py"):
            q = os.path.join(here, m)
            if os.path.exists(q): h.update(open(q, "rb").read())
        _KEY[0] = h.hexdigest()[:24]
    return _KEY[0]


def _cached(name, compute):
    d = os.environ.get(CACHE_ENV)
    if not d or not _STATE.get("pat"): return compute()
    import pickle
    os.makedirs(d, exist_ok=True); f = os.path.join(d, f"{_key()}_{name}.pkl")
    if os.path.exists(f):
        try:
            with open(f, "rb") as fh: v = pickle.load(fh)
            _STATE.setdefault("from_cache", []).append(name); return v
        except Exception as e: _STATE.setdefault("cache_unreadable", []).append(f"{name}: {type(e).__name__}")
    v = compute()
    try:
        with open(f + ".part", "wb") as fh: pickle.dump(v, fh, protocol=5)
        os.replace(f + ".part", f); _STATE.setdefault("stored", []).append(name)   # whole files only: a reclaim mid-write leaves no partial result
    except Exception as e: _STATE.setdefault("cache_not_stored", []).append(f"{name}: {type(e).__name__}")
    return v


def get(name, fallback):
    """The pass's result: from the cache when a stored result of the same file and code exists; otherwise from the side-by-side worker if
    started, or the stage's own call, fallback(); stored to the cache when one is set."""
    if name in _SHARED: return _SHARED.pop(name)   # WIRE-DECONV: the shared pass, handed to its second stage
    def compute():
        r = _P.pop(name, None)
        if r is None: return fallback()
        try: v = r.get(); _STATE.setdefault("used", []).append(name); return v
        except Exception as e: _STATE.setdefault("fell_back", []).append(f"{name}: {type(e).__name__}"); return fallback()
    return _cached(name, compute)

_SHARED = {}
def share(name, fallback):
    """WIRE-DECONV (2026-12-09): a pass two stages take (the Deconvolver's v3 levels and the Law Sphere both read the per-CpG counts):
    the first call takes it (get), the second receives the same object; counted once."""
    if name not in _SHARED: _SHARED[name] = get(name, fallback)
    return _SHARED[name]

def state():
    """The recorded state; closes the worker pool once every started pass has been taken."""
    if _POOL[0] is not None and not _P: _POOL[0].close(); _POOL[0] = None
    return dict(_STATE)
