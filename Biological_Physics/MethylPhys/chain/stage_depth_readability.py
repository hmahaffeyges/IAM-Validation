"""Depth readability: each reading's measured depth floor, applied to the sample's own depth.

The floors come from the readability table (depth_floors.json, generated from the project's records): four sorted healthy libraries, cut to cfDNA length and
thinned to 10, 5, 2, 1 and 0.5 calls per CpG, each reading judged against its healthy operating range at every depth. A reading whose floor lies
above this sample's depth is marked 'not readable at this depth'; its value stays in the bundle and the report does not print it as a result.
The sample's depth is its own measured calls over the CpGs of hg19 (the unit of the ladder). The specimen's label plays no part.
A cell is NOT ASSESSABLE in the per-cell readings when fewer than the per-cell molecule floor of its molecules were read."""
import os, json

_HERE = os.path.dirname(os.path.abspath(__file__))
_TABLE = None


def table():
    global _TABLE
    if _TABLE is None:
        with open(os.path.join(_HERE, "depth_floors.json"), encoding="utf-8") as fh: _TABLE = json.load(fh)
    return _TABLE


def _get(o, path):
    x = o
    for p in path.split("/"):
        if not isinstance(x, dict) or p not in x: return None
        x = x[p]
    return x


def sample_depth(o):
    """Calls per hg19 CpG from the sample's own intake count; None when the bundle carries no count."""
    c = _get(o, "sequencing_intake/measured/calls")
    if not isinstance(c, (int, float)): c = _get(o, "iam_a_intake/measured/calls")   # F794 : the rule runs before the bundle's sections take their public names; it never found the count, so no reading ever abstained
    if not isinstance(c, (int, float)) or c <= 0: return None
    return float(c) / table()["n_cpg"]


def read(o, depth=None):
    """The depth_readability record: every reading on the table that this sample carries, its floor, and whether it is readable here."""
    t = table(); d = sample_depth(o) if depth is None else float(depth)
    rows, withheld = [], []
    for f in t["floors"]:
        path = next((p for p in f["paths"] if _get(o, p) is not None), None)
        if path is None: continue
        ok = None if d is None else bool(d >= f["floor"])
        r = dict(reading=f["reading"], instrument=f["instrument"], path=path, floor=f["floor"], readable=ok)
        if f.get("note"): r["note"] = f["note"]
        rows.append(r)
        if ok is False: withheld.append(f["reading"])
    cells = {}
    for c, v in ((_get(o, "candidate_witnesses/needed") or {}).items() if isinstance(_get(o, "candidate_witnesses/needed"), dict) else []):
        m = (v or {}).get("molecules") if isinstance(v, dict) else None
        if isinstance(m, (int, float)) and m < t["per_cell_molecule_floor"]:
            cells[c] = f"NOT ASSESSABLE: {int(m)} molecules read, fewer than {t['per_cell_molecule_floor']}"
    return dict(reading="depth readability", unit=t["unit"], depth=None if d is None else round(d, 3),
                status="OK" if d is not None else "NO_DEPTH", reason=None if d is not None else "the bundle carries no intake count of calls",
                rule=t["rule"], readings=rows, not_readable_at_this_depth=withheld, cells_not_assessable=cells)
