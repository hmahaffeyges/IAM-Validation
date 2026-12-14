"""The IAMCell atlas v3 (Atlas_IAMCell_v3), read by the chain (wiring edit, 2026-12-09).

The atlas is too large to sit in the repository (25.7 GB), so the chain reads it from ONE folder named by the environment variable
IAMCELL_ATLAS (the unpacked Atlas_IAMCell_v3: README.md, manifest.csv, tier0/, tier1/<layer>/<layer>_<chr>.parquet). Every file is
checked against the manifest before it is read: its size always, its sha256 the first time this process opens it. A file that
fails is refused and nothing is read from it. Readings never fall back silently to an older atlas: when the folder is absent, the
stages that need v3 say 'atlas v3 not available' in the bundle.

Layers (tier 1, one column per cell, plus cpg (1-based) and pos): m, n (calls), cls (0 unclassed, 1 held, 2 bare, 3 loose),
law_level (the law's level per CpG), d1, c1, sigma2 (noise map 1, donor halves), d2, c2 (noise map 2, read halves), brill10
(brilliance at 10 calls), x250 (domain looseness x 250), sites (territory, array, mask bits, fragment window, catch-all states),
identifiers (birth marks). Tier 0: dictionary.json, libraries.csv, runs.parquet, loose_domains.parquet, percell_ref_v3.npz, ...
"""
import os, csv, json, hashlib

LAYERS = ("m", "n", "cls", "law_level", "d1", "c1", "sigma2", "d2", "c2", "brill10", "x250", "sites", "identifiers")
CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX", "chrY", "chrM")
_sha_ok = {}


def root(path=None):
    """The atlas folder: the argument, else IAMCELL_ATLAS; None when neither names a folder holding manifest.csv."""
    p = path or os.environ.get("IAMCELL_ATLAS")
    return p if p and os.path.exists(os.path.join(p, "manifest.csv")) else None


def _cpgnum(x):
    """A CpG number from the manifest as an integer string ('12.0' and '12' both give '12'; empty gives None): the published manifest
    writes some ranges in float format (2026-12-14: int('1.0') stopped the calibration line on the full atlas)."""
    if x in (None, ""): return None
    try: return str(int(float(x)))
    except ValueError: return None


def manifest(r):
    """manifest.csv as {relative path: dict(bytes, sha256, rows, cpg_first, cpg_last)}."""
    out = {}
    with open(os.path.join(r, "manifest.csv"), newline="") as f:
        for row in csv.DictReader(f):
            out[row["file"]] = dict(bytes=int(row["bytes"]), sha256=row["sha256"], rows=row.get("rows") or None,
                                    cpg_first=_cpgnum(row.get("cpg_first")), cpg_last=_cpgnum(row.get("cpg_last")))
    return out


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def _where(r, rel):
    """The file on disk: r/rel, or, for a tier-1 layer, r/<layer>/... (the published layer archives unpack without the tier1 folder)."""
    p = os.path.join(r, rel)
    if not os.path.exists(p) and rel.startswith("tier1/"):
        q = os.path.join(r, rel[len("tier1/"):])
        if os.path.exists(q): return q
    return p


def checked(r, rel, M=None):
    """The full path of one atlas file after its check (size always, sha256 once per process). Raises ValueError when refused."""
    M = M or manifest(r); v = M.get(rel); p = _where(r, rel)
    if v is None: raise ValueError(f"atlas v3: {rel} is not in the manifest")
    if not os.path.exists(p): raise ValueError(f"atlas v3: {rel} is missing from {r}")
    if os.path.getsize(p) != v["bytes"]: raise ValueError(f"atlas v3: {rel} has the wrong size")
    if _sha_ok.get(p) is None: _sha_ok[p] = (_sha(p) == v["sha256"])
    if not _sha_ok[p]: raise ValueError(f"atlas v3: {rel} fails its sha256")
    return p


FETCH_COMMAND = "python3 Biological_Physics/MethylPhys/atlas/tools/fetch_atlas_v3.py ATLAS_FOLDER   (then set IAMCELL_ATLAS=ATLAS_FOLDER)"
BUILD_MARKERS = ("chrdone/",)   # the atlas build's per-chromosome progress markers: listed in the manifest, carried by no published archive, read by no stage


def door(r=None):
    """The reference door's v3 block: every manifest file present with the right size (sha256 is checked as each file is read)."""
    r = root(r)
    if r is None: return dict(ok=None, atlas="Atlas_IAMCell v3", state="not available (IAMCELL_ATLAS not set to an unpacked atlas)")
    M = manifest(r); missing, wrong = [], []
    for rel, v in M.items():
        p = _where(r, rel)
        if rel.startswith(BUILD_MARKERS): continue   # build progress markers: not data, read by no stage
        if not os.path.exists(p): missing.append(rel)
        elif os.path.getsize(p) != v["bytes"]: wrong.append(rel)
    arch = sorted({archive_of(x) for x in missing})
    return dict(ok=not wrong, atlas="Atlas_IAMCell v3", folder=r, files=len(M), missing=len(missing), wrong_size=wrong[:20],
                missing_archives=arch, fetch=FETCH_COMMAND if arch else None,
                state="checked" if not (missing or wrong) else ("partial copy" if not wrong else "refused"))


def archive_of(rel):
    """The published archive that carries a manifest file: tier0/... in Atlas_IAMCell_v3_tier0.tar, tier1/<layer>/... in
    Atlas_IAMCell_v3_tier1_<layer>.tar, top-level files (README.md) in the record itself."""
    parts = rel.split("/")
    if parts[0] == "tier0": return "Atlas_IAMCell_v3_tier0.tar"
    if parts[0] == "tier1" and len(parts) > 2: return f"Atlas_IAMCell_v3_tier1_{parts[1]}.tar"
    return "the record's top-level files"


def cells(r=None):
    """The atlas's cell names (the column names of every tier-1 layer), from tier0/dictionary.json."""
    r = root(r); return list(json.load(open(checked(r, "tier0/dictionary.json")))["cells"])


def layer(name, chrom, cols=None, r=None, cpg_range=None):
    """One layer on one chromosome as a pandas DataFrame (cpg, pos and the cell columns asked for), optionally a CpG index range."""
    import pyarrow.parquet as pq, pyarrow.compute as pc
    r = root(r); assert r, "atlas v3 not available"
    rel = f"tier1/{name}/{name}_{chrom}.parquet"; p = checked(r, rel)
    want = None if cols is None else ["cpg", "pos"] + [c for c in cols if c not in ("cpg", "pos")]
    if cpg_range is None: return pq.read_table(p, columns=want).to_pandas()
    a, b = cpg_range; t = pq.read_table(p, columns=want, filters=[("cpg", ">=", int(a)), ("cpg", "<=", int(b))])
    return t.to_pandas()


def tier0(rel, r=None):
    """The checked path of a tier-0 file (e.g. 'percell_ref_v3.npz')."""
    r = root(r); assert r, "atlas v3 not available"; return checked(r, "tier0/" + rel)
