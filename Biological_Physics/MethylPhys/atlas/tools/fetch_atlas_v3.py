#!/usr/bin/env python3
"""fetch_atlas_v3.py - fetch Atlas_IAMCell v3 from its public Zenodo record (10.5281/zenodo.25001829) and check every file. No account needed.

Downloads the record's manifest.csv, README.md and SHA256SUMS.txt, then each layer archive in turn: checks the archive against SHA256SUMS.txt,
unpacks it (tier0 into ATLAS_FOLDER, each tier-1 layer into ATLAS_FOLDER/tier1), deletes the archive to save disk, and records it as done, so
a run that stops can be started again and skips what is already unpacked. At the end it runs the chain's atlas door (stage_iamcell_atlas.door)
and prints 'Atlas_IAMCell v3 checked' only when every data file is present at its manifest size (each file's sha256 is checked again when
the chain reads it). Disk: about 26 GB unpacked, plus the largest archive (4 GB) while it unpacks.

    python3 fetch_atlas_v3.py ATLAS_FOLDER                       the whole atlas (a sequenced sample needs all of it)
    python3 fetch_atlas_v3.py ATLAS_FOLDER tier0 cls law_level   only the named archives (development; the one button refuses a partial copy)
Then: export IAMCELL_ATLAS=ATLAS_FOLDER
"""
import os, sys, hashlib, tarfile, urllib.request, urllib.error, json

RECORD = "25001829"
API = f"https://zenodo.org/api/records/{RECORD}/files"
LAYERS = ("tier0", "brill10", "c1", "c2", "cls", "d1", "d2", "identifiers", "law_level", "m", "n", "sigma2", "sites", "x250")


def archive(layer):
    return "Atlas_IAMCell_v3_tier0.tar" if layer == "tier0" else f"Atlas_IAMCell_v3_tier1_{layer}.tar"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def download(name, dest, tries=4):
    """The file from the record, resumed with an HTTP range when part of it is already on disk."""
    for k in range(tries):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        req = urllib.request.Request(f"{API}/{name}/content", headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have and r.status == 206 else "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 416: return dest   # the range starts at the end: already complete
            if k == tries - 1: raise
        except OSError:
            if k == tries - 1: raise
    return dest


def main():
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    out = os.path.abspath(sys.argv[1]); only = sys.argv[2:]; os.makedirs(os.path.join(out, "tier1"), exist_ok=True)
    bad = [x for x in only if x not in LAYERS]
    if bad: raise SystemExit(f"unknown layer(s) {bad}; the layers are {', '.join(LAYERS)}")
    for f in ("manifest.csv", "README.md", "SHA256SUMS.txt"):
        if not os.path.exists(os.path.join(out, f)): download(f, os.path.join(out, f))
    want = dict(l.split()[::-1] for l in open(os.path.join(out, "SHA256SUMS.txt")).read().strip().splitlines())
    donef = os.path.join(out, ".fetched.json"); done = json.load(open(donef)) if os.path.exists(donef) else {}
    for layer in (only or LAYERS):
        name = archive(layer)
        if done.get(name) == want[name]: print(name, "already unpacked", flush=True); continue
        p = os.path.join(out, name); print(name, "downloading", flush=True); download(name, p)
        if sha256(p) != want[name]:
            os.remove(p); raise SystemExit(f"{name}: checksum does not match the record's SHA256SUMS.txt; run again to download it afresh")
        with tarfile.open(p) as t: t.extractall(out if layer == "tier0" else os.path.join(out, "tier1"))
        os.remove(p); done[name] = want[name]; json.dump(done, open(donef, "w"), indent=1); print(name, "checked and unpacked", flush=True)
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "chain"))
    import stage_iamcell_atlas as V3
    d = V3.door(out)
    if d.get("state") == "checked": print(f"Atlas_IAMCell v3 checked: {d['files']} files. Set IAMCELL_ATLAS={out}")
    else:
        print(f"Atlas_IAMCell v3 {d.get('state')}: {d.get('missing')} files missing, in {', '.join(d.get('missing_archives') or [])}")
        sys.exit(0 if only else 1)


if __name__ == "__main__":
    main()
