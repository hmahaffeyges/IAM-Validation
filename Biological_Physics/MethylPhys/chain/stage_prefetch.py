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
    fg = free_gb()
    if fg is not None and fg < MIN_FREE_GB:
        _STATE.update(status="NOT_RUN", reason=f"{fg:.1f} GB free, under {MIN_FREE_GB} GB: each pass runs in its own stage"); return dict(_STATE)
    try:
        ctx = mp.get_context("fork"); names = list(names or PASSES); _POOL[0] = ctx.Pool(len(names))
        for k in names: _P[k] = _POOL[0].apply_async(PASSES[k], (pat, region))
        _STATE.update(status="STARTED", passes=names, free_gb=fg, region_cpgs=region, reason=None)
    except Exception as e: _STATE.update(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    return dict(_STATE)

def get(name, fallback):
    """The pass's result from the side-by-side worker if started; otherwise (or if the worker failed) the stage's own call, fallback()."""
    if name in _SHARED: return _SHARED.pop(name)   # WIRE-DECONV: the shared pass, handed to its second stage
    r = _P.pop(name, None)
    if r is None: return fallback()
    try: v = r.get(); _STATE.setdefault("used", []).append(name); return v
    except Exception as e: _STATE.setdefault("fell_back", []).append(f"{name}: {type(e).__name__}"); return fallback()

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
