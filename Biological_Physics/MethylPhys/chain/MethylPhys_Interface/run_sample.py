#!/usr/bin/env python3
"""run_sample.py - one command: IDAT pair (or a beta table, or single-molecule reads) to a MethylPhys report.

Chain v4. Commissioned: Met-A on isolated neutrophils (2026-10-09), the C-Score on whole blood (2026-10-15), IAM-Atlas v2.1 (2026-10-16), the
IAM-Deconvolver's shares of neutrophils, monocytes, CD4 T and CD8 T cells (2026-10-17), IAM-A on healthy blood CD8 T cells by whole-genome
bisulfite (2026-10-17) and Group-A (2026-10-20, chain/stage_groupa.py). A reading outside an instrument's commissioned scope is printed and
labeled preliminary. The order: Stage 0 intake -> Stage 1 IDAT calibration -> conductor_v3 (platform check, Stage T step 1, Stage A, Stage M,
the noise gate, Stage T step 2, Stage MC) -> Stage D21 cell shares and the sky (stage_v4) -> report_v4, plus Stage Q2 IAM-A when sequencing
input is given. Every stage, gate and function is explained in the Chain Decoder, manual/OM_v4_decoder.md.

    # an Illumina EPIC v1 IDAT pair (needs methylprep for Stage 1); --sex and --age are optional (recorded when given)
    python3 run_sample.py --grn S_Grn.idat.gz --red S_Red.idat.gz --specimen "whole blood" --id S001 --out S001.html

    # specimens: whole blood, buffy coat (whole-blood path, preliminary), isolated / sorted / purified neutrophils, constructed DNA mixtures of
    # blood cells (test material). Any other specimen is refused at intake with the reason.
    # identifiers: the bundle and the ledger carry the sha256 hash of --id (and of --patient-id); the printed report keeps the typed id.
    # development flags (DEVELOPMENT - not commissioned; written under bundle["development"], never part of the reading):
    #   --dev-direction --dev-trace --dev-foreign --dev-brightness --dev-nilc --dev-atlas-e --dev-percell-b --dev-sky
    #   --dev-selftare-ii is a no-op alias (2026-10-04): self-tare II is Stage T step 1 and always runs; the flag only copies its record
    #   to bundle["development"]["selftare_ii"], so recorded commands still run
    #   (--dev-nilc/--dev-atlas-e/--dev-percell-b/--dev-sky need --atlas-v2 <IAMAtlas_v2.parquet>; --dev-sky needs healpy)
    #   --dev-epic-v2 (an EPIC v2 IDAT pair through SeSAMe; needs --sesame-rscript <Rscript of an env with sesame>)

    # pass 2 of a batch: the same, with the same-run healthy references from pass 1
    python3 run_sample.py ... --slide-ref-table refs.csv        # column A (optional id): same-run healthy references; >= 3 rows -> median tare
    python3 run_sample.py ... --slide-ref-A 0.951,0.957,0.962   # plain A values -> median tare

    # a beta table already calibrated by this chain's Stage 1: two-column CSV cpg_id,beta (Stage 0 does not run)
    python3 run_sample.py --betas S.csv --id S001 --out S001.html

    # IAM-A from a wgbstools .pat file (pipeline loyfer_pat_v1), or from a per-site table with its pipeline named
    python3 run_sample.py --pat S.pat.gz --id S001 --out S001.html
    python3 run_sample.py --site-table S_sites.csv --seq-pipeline loyfer_pat_v1 --id S001 --out S001.html

The class-floor engine (v2) was retired on 2026-10-03 and is archived privately; chain v3 is the only engine.
"""
import re, os, sys, argparse, pickle, json

def _bio_root(start=None):
    """The directory that CONTAINS MethylPhys/ - i.e. Biological_Physics.

    Derived by ascending from this file until a directory holding 'MethylPhys' is found, rather than by counting
    dirname() calls. The 2026-09-22 move (CPG_Engine -> MethylPhys/chain, Testing_and_Code -> Record) changed the
    depth of every script by one; a counted chain resolved to MethylPhys and silently stopped finding Record/.
    """
    import os as _os
    d=_os.path.dirname(_os.path.abspath(start or __file__))
    for _ in range(8):
        if _os.path.isdir(_os.path.join(d,"MethylPhys")): return d
        if _os.path.basename(d)=="MethylPhys": return _os.path.dirname(d)
        nd=_os.path.dirname(d)
        if nd==d: break
        d=nd
    return _os.path.dirname(_os.path.dirname(_os.path.abspath(start or __file__)))

HERE=os.path.dirname(os.path.abspath(__file__)); ENG=os.path.dirname(HERE); BIO=_bio_root()
for d in (ENG, HERE): sys.path.insert(0,d)

def _conv_of(o):
    """The bisulfite non-conversion rate measured where no cell writes, when this input carries it: non-CpG cytosines, else the lambda spike-in,
    else the plastid (2026-12-12; the false-mark meter's only source). None on a .pat file."""
    c = ((o.get("iam_a") or o.get("maintenance") or {}).get("count") or {})
    for v in (c.get("conv_fail"), c.get("conv_fail_lambda"), (o.get("temperature") or {}).get("conv_fail")):
        if isinstance(v, (int, float)) and v == v: return float(v)
    return None


def _maintenance_block(o):
    """Wiring 2026-12-09 (### WIRE-MAINT): the maintenance block o['iam_a'] carries ONE maintenance reading, the control-free maintenance error rate
    on IAM's Law (stage_law_expect.read, stored by the Law Sphere at development.law_sphere.control_free), with its counting standard error and the
    operating range (law module OPERATING_HALFWIDTH, SD_PERSON_LN_HELD). The old fitted self-reference line's A, band, state, prediction and the
    derived-line fields are dropped; the raw counts stay. Built once, after every stage that writes the block and before the report reads it."""
    import stage_law_expect as _LE
    if not isinstance(o.get("iam_a"), dict): return
    cf = ((o.get("development") or {}).get("law_sphere") or {}).get("control_free") or {}
    o["iam_a"] = _LE.maintenance_block(o["iam_a"], cf, whole=((o.get("development") or {}).get("law_sphere") or {}).get("whole"))


PUBLIC_NAMES = (("iam_a_intake", "sequencing_intake"), ("iam_a", "maintenance"), ("met_a", "entropy_ratio_array"), ("met_a_cscore", "departure_clustering_array"))   # FIN-B8 (2026-12-12): the bundle's sections by what they read
# (IAM-Web readings families: A intake, C maintenance methylation); inside the run the older working names stay, the bundle file carries these.


def _public_names(o):
    """FIN-B8 (2026-12-12): every bundle section under the name of what it reads. Renames the top-level sections in PUBLIC_NAMES, keeping their
    order; run once, after the report is built from the run's record and before the readings are gathered (the readings table's chain keys use
    the public names). Returns the renames made."""
    done = []
    for old, new in PUBLIC_NAMES:
        if old in o and new not in o: done.append((old, new))
    if not done: return []
    ren = dict(done); items = [(ren.get(k, k), v) for k, v in o.items()]
    o.clear(); o.update(items); return done


def _summary_line(o, sid, seq):
    """Wiring 2026-12-09 (### WIRE-MAINT): the run's one summary line. Sequencing: the main cell, the maintenance error rate with its standard error
    and state, the Locator's places. Arrays: the array stage's numbers by what they read, then the maintenance error rate when a sequencing block exists."""
    import stage_law_expect as _LE
    q_ = o.get("iam_a") or {}
    if seq:
        _cs = sorted(((r["cell"], r["share"]) for r in ((o.get("cell_shares") or {}).get("cells") or [])), key=lambda x: -x[1])[:1]; _wh = o.get("where") or {}
        return (f"\n{sid}: main cell {(_cs[0][0] + ' ' + format(_cs[0][1], '.3f')) if _cs else 'none found'} | {_LE.summary(q_)}"
                + (f" | the Locator: {_wh['loss']['called']} loss and {_wh['gain']['called']} gain places" if _wh.get('status') == 'OK' else ""))
    m = o.get("met_a") or {}; t = o.get("tare") or {}
    return (f"\n{sid}: entropy ratio at the neutrophil identity sites (array) {m.get('A')} | clustering ratio {(o.get('met_a_cscore') or {}).get('C')} | "
            f"same-run tare {t.get('A_rel')}" + (f" | {_LE.summary(q_)}" if q_ else ""))


def _assign_run_id(ledger_path):
    """RUN-YYYYMMDD-NN, sequential within the day, read from the ledger this run is about to append to.

    A run is not a test: it makes no claim and passes no bar, so it is not a VAL and not a PROC. It is one
    execution of the chain on one specimen, and it needs an identifier so a reading can be pointed at a year
    from now. Assigned here, at the moment of the run, and written into the bundle, the ledger row and the
    report header (author's question, 2026-09-25).
    """
    import datetime
    day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
    n = 0
    try:
        with open(ledger_path, encoding="utf-8") as f:
            for line in f:
                if '"run_id": "RUN-' + day in line or '"run_id":"RUN-' + day in line:
                    n += 1
    except OSError:
        pass
    return "RUN-%s-%02d" % (day, n + 1)


def _covariates(a):
    """Phenotype and covariates for this run: --covariates JSON first, then --covariate key=value on top."""
    import json as _json
    cov = {}
    if getattr(a, "covariates", None):
        with open(a.covariates, encoding="utf-8") as f:
            loaded = _json.load(f)
        if not isinstance(loaded, dict):
            raise SystemExit("--covariates must contain a JSON object of key/value pairs")
        cov.update({str(k): loaded[k] for k in loaded})
    for kv in getattr(a, "covariate", None) or []:
        if "=" not in kv:
            raise SystemExit(f"--covariate expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        cov[k.strip()] = v.strip()
    return cov


def _sha12(path):
    import hashlib as _h
    try:
        h = _h.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
    except OSError:
        return None


def _versions(chain_dir):
    """Every input that can change a reading, with a short hash - so runs months apart are poolable.

    A matrix row that does not say which atlas and which band produced it cannot be pooled with one that
    used different files, and nothing in the reading itself reveals the difference.
    """
    import glob as _glob
    import json as _json
    import platform as _plat
    import subprocess as _sub
    import time as _time
    out = {"run_timestamp_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
           "python": _plat.python_version()}
    try:
        import methylprep as _mp
        out["methylprep"] = getattr(_mp, "__version__", "unknown")
    except Exception:
        out["methylprep"] = "not importable"
    try:
        out["chain_commit"] = _sub.run(["git", "-C", chain_dir, "rev-parse", "--short", "HEAD"],
                                       capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
        out["chain_dirty"] = bool(_sub.run(["git", "-C", chain_dir, "status", "--porcelain"],
                                           capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception:
        out["chain_commit"] = "unknown"
    files = {}
    for pat in ("Runtime Matrices/Met_A_Floors/metA_floors_v1_3.json", "Runtime Matrices/Met_A_Floors/metA_floors_v1_3_loo.csv",
                "Runtime Matrices/Met_A_Floors/neutrophil_reference_v1_2.json", "Runtime Matrices/Met_A_Floors/blood_composition_EPIC_v1.json",
                "Runtime Matrices/Met_A_Floors/noise_sites_EPIC_v1.json", "Runtime Matrices/Met_A_Floors/noise_gate_EPIC_v1.json",
                "Runtime Matrices/IAM_A_Positions/iama_positions_v2.json", "Runtime Matrices/IAM_A_Positions/hg19_cpg_chrom_ranges.json",
                "Runtime Matrices/Intake/intake_thresholds_v1.json",
                "conductor_v3.py", "stage_m_met_a.py", "stage_q_iam_a.py", "stage_q0_intake.py", "stage_0_intake.py", "stage_0_1_qc_handoff.py",
                "stage_1_idat_calibration.py", "MethylPhys_Interface/report_v3.py", "MethylPhys_Interface/run_sample.py"):
        for p in _glob.glob(os.path.join(chain_dir, pat), recursive=True):
            files[os.path.relpath(p, chain_dir)] = {"sha256_12": _sha12(p), "bytes": os.path.getsize(p)}
    # 2026-10-20 (Chain Decoder finding F2): the list above predates chain v4. Also every chain module this run actually loaded, every file
    # in Runtime Matrices, the lab-spread file the Deconvolver reads, and IAM-Atlas v2.1 by its manifest (which holds each part's hash; the
    # 408 MB of parts are checked by size, not re-hashed on every run).
    import sys as _sys
    cd = os.path.realpath(chain_dir)
    for m in list(_sys.modules.values()):
        f = os.path.realpath(getattr(m, "__file__", "") or "")
        if f.startswith(cd + os.sep) and f.endswith(".py"): files.setdefault(os.path.relpath(f, cd), {"sha256_12": _sha12(f), "bytes": os.path.getsize(f)})
    for p in sorted(_glob.glob(os.path.join(chain_dir, "Runtime Matrices", "**", "*"), recursive=True)):
        if os.path.isfile(p): files.setdefault(os.path.relpath(p, chain_dir), {"sha256_12": _sha12(p), "bytes": os.path.getsize(p)})
    for rel in (os.path.join("..", "doors", "data", "DEV_ATLAS_V21_01", "transfer_v21_final.json"), os.path.join("..", "atlas", "v2.1", "compact_manifest.json")):
        p = os.path.join(chain_dir, rel)
        if os.path.exists(p): files[os.path.normpath(rel)] = {"sha256_12": _sha12(p), "bytes": os.path.getsize(p)}
    ad = os.path.join(chain_dir, "..", "atlas", "v2.1")
    if os.path.isdir(ad):
        parts = sorted(x for x in os.listdir(ad) if x.endswith(".parquet"))
        files[os.path.normpath(os.path.join("..", "atlas", "v2.1")) + "/*.parquet"] = {"parts": len(parts), "bytes": sum(os.path.getsize(os.path.join(ad, x)) for x in parts),
                                                                                   "hashes": "in compact_manifest.json"}
    out["inputs"] = files
    return out


_STOP = dict(rec=None)


def _stop_bundle(code):
    """2026-12-12: a run that stops (exit 2: the sample stopped at intake or later; exit 3: the machine) writes a bundle with the stop and every
    reason, unless a bundle was already written. Before this, a Stage 0 quarantine left only its printed reasons. The bundle holds: status
    STOPPED, the exit code, the intake record (every check and its value), the reasons (stage0_explained), the command and the chain commit."""
    import json as _j, subprocess as _sp, datetime as _dt
    av = sys.argv; bp = None
    if "--no-bundle" in av: return None
    for k, f in (("--bundle", lambda v: v), ("--out", lambda v: os.path.splitext(v)[0] + "_bundle.json")):
        if k in av and av.index(k) + 1 < len(av): bp = f(av[av.index(k) + 1]); break
    if not bp or os.path.exists(bp): return None
    rec = _STOP.get("rec") or {}
    try: com = _sp.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: com = None
    o = dict(status="STOPPED", exit_code=code, stopped_by=("the machine (environment), not the sample" if code == 3 else "the sample's own data failed a check"),
             reasons=rec.get("stage0_explained") or [], verdict=rec.get("stage0_verdict"), hard_failures=rec.get("stage0_hard_fail"), intake=rec,
             command=["run_sample.py"] + av[1:], versions=dict(chain_commit=com, run_timestamp_utc=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"))
    _j.dump(o, open(bp, "w"), default=str, indent=1); print(f"stopped: bundle with the reasons written to {bp}", flush=True); return bp


def _why(rec, check, outcome, measured, limit, source, means, todo, provisional=False):
    """Every stop explained (author rule 2026-10-20; Chain Decoder finding F4): the same five parts Stage 0's gates print - what was measured,
    the limit, where the limit comes from, what it means, what to do - printed and kept in the record (stage0_explained)."""
    x = dict(check=check, outcome=outcome, measured=measured, limit=limit, limit_source=source, provisional=provisional, means=means, what_to_do=todo)
    if isinstance(rec, dict): rec.setdefault("stage0_explained", []).append(x)
    if isinstance(rec, dict): _STOP["rec"] = rec   # 2026-12-12: the record a stop bundle is written from
    print(f"\n  WHY: {check} - {outcome}\n    measured on this sample: {measured}\n    limit: {limit}\n    limit comes from: {source}"
          f"{' (PROVISIONAL)' if provisional else ''}\n    what it means: {means}\n    what to do: {todo}", flush=True)
    return x


def _hash_id(x):
    """sha256 (first 32 hex) of a typed identifier; an identifier that is already a hash (>= 16 alphanumerics) is kept (SOP 12)."""
    import hashlib as _h
    x = str(x); y = x.replace("_", "").replace("-", "")
    return x if (len(y) >= 16 and y.isalnum() and all(c in "0123456789abcdef" for c in y.lower())) else _h.sha256(x.encode()).hexdigest()[:32]


def _id_collides(sid):
    """2026-10-24 (provisional reference test 1: the id 'megakaryocytes' erased the cell's name in the bundle): True when the typed sample id
    is, ignoring case, the name of an IAM-Atlas v2.1 cell type or of a provisional column, the words the bundle must keep."""
    try:
        import pyarrow.parquet as _pq
        AT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1")
        names = {c.lower() for k in (1, 2, 3) for c in _pq.ParquetFile(os.path.join(AT, f"mu_part{k}.parquet")).schema.names}
        PD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Runtime Matrices", "Provisional_References")
        names |= {f.split("_v")[0].lower() for f in (os.listdir(PD) if os.path.isdir(PD) else []) if f.endswith(".parquet")}
        return str(sid).strip().lower() in names
    except Exception:
        return False

def _redact(obj, typed, hid):
    """Every whole-token occurrence of the typed id in strings of obj replaced by its hash (decision B: no typed id in bundle or ledger)."""
    import re as _re
    if not typed or typed == hid: return obj
    rx = _re.compile(r"(?<![A-Za-z0-9])" + _re.escape(str(typed)) + r"(?![A-Za-z0-9])")
    def f(v):
        if isinstance(v, str): return rx.sub(hid, v)
        if isinstance(v, dict): return {f(k) if isinstance(k, str) else k: f(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [f(x) for x in v]
        return v
    return f(obj)


def _metaa_atlas(a, b):
    """--dev-metaa-atlas (DEV-METAA-ATLAS-01): Met-A against IAM-Atlas v2.1 on the values Stage T step 1 maps (stage_t_selftare.selftare_map, the map the
    commissioned Met-A reads), then the same-run tare when >= 3 references are given. Development; the reading, gauge and tare are untouched."""
    import dev_stages as DV, stage_metaa_atlas as SA
    if getattr(a, "_seqv", None):   # 2026-10-22 (step 40): sequencing values; the self-tare maps the two array designs, so it does not apply
        SA.SEQ_LEVEL = getattr(a, "dev_seq_level", None) or SA.SEQ_LEVEL   # 2026-10-31: pooled (default) or median, the healthy level on sequencing
        if getattr(a, "dev_seq_donors", None): import stage_seq_atlas as _SQdf; _SQdf.DONORS_FILE = a.dev_seq_donors   # 2026-10-31: a constructed donor file
        if getattr(a, "dev_input_floors", None): import stage_seq_atlas as _SQff; _SQff.FLOORS_FILE = a.dev_input_floors   # 2026-11-02: a constructed floors file
        if getattr(a, "dev_floor_equal", False): import stage_metaa_atlas as _SAfe; _SAfe.FLOOR_EQUAL = True   # 2026-11-02: the common library floor
        import stage_metaa_atlas as _SAfc; _SAfc.FLOOR_CLASS = not getattr(a, "no_floor_class", False)   # edit 248: on for sequencing (was --dev-floor-class, 2026-11-07)
        if getattr(a, "dev_line_censored", False): import stage_metaa_atlas as _SAlc; _SAlc.LINE_CENSORED = True   # 2026-11-07
        _sr = None
        if getattr(a, "dev_seq_ref", None):   # 2026-10-29 (plan 35.30): the IAM Sequencing Atlas as the ruler for a sequenced sample
            import stage_seq_atlas as _SQr; _sr = _SQr.metaa_reference_of(a.dev_metaa_atlas, _SQr.METAA_REF if a.dev_seq_ref == "auto" else a.dev_seq_ref)
        if getattr(a, "dev_metaa_sites", None) and a.bundle:   # 2026-10-30: the per-site table beside the bundle
            SA.SITE_OUT = re.sub(r"(_bundle)?\.json$", "", a.bundle) + "_metaa_sites.csv.gz"   # 2026-10-30: any bundle name (NAME.json or NAME_bundle.json)
        r = SA.read(b, a.dev_metaa_atlas, specimen=a.specimen, counts=getattr(a, "_seqc", None), seqref=_sr, half=getattr(a, "dev_seq_ref_half", None))
        SA.SITE_OUT = None
        if getattr(a, "dev_seq_ref", None) and _sr is None: r["seq_reference"] = "not found for this cell; read against IAM-Atlas v2.1"
        rec = {"label": DV.DEV_LABEL, "status": "OK" if r.get("A") is not None else "NOT_READ", **r, "values": "sequencing values (stage_seq_values); no self-tare (arrays only)"}
        if a.metaa_atlas_ref_A: rec["tare"] = SA.tare(r.get("A"), [float(x) for x in a.metaa_atlas_ref_A.split(",") if x.strip()])
        return rec
    if getattr(a, "dev_metaa_curve", False):   # 2026-10-25 (plan 14.14): the atlas as the ruler, on Stage 1's values and the array's own curve
        r = SA.read_on_curve(b, a.dev_metaa_atlas)
        return {"label": DV.DEV_LABEL, "status": "OK" if r.get("A") is not None else "NOT_READ", **r, "values": "Stage 1 (no self-tare: the array's own curve is the ruler's map)"}
    import stage_t_selftare as _ST; bs, info = _ST.selftare_map(b)   # Stage T step 1 (F23: stage_t_selftare)
    if bs is None: return {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "Stage T step 1 could not run: " + str(info.get("reason"))}
    maps = info.get("maps") or {}
    if not all(maps.get(d) for d in ("I", "II")):
        return {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "Stage T step 1 mapped " + ", ".join(d for d in ("I", "II") if maps.get(d)) + " only; both designs are needed", "selftare": maps}
    r = SA.read(bs, a.dev_metaa_atlas, specimen=a.specimen)
    rec = {"label": DV.DEV_LABEL, "status": "OK" if r.get("A") is not None else "NOT_READ", **r, "selftare": {d: maps[d]["slope"] for d in ("I", "II")},
           "values": "Stage 1, then Stage T step 1 (self-tare II)"}
    if a.metaa_atlas_ref_A:
        rec["tare"] = SA.tare(r.get("A"), [float(x) for x in a.metaa_atlas_ref_A.split(",") if x.strip()])
    return rec


_ISV_ABOUT = '<h2>What you are looking at</h2>\n<p>Every point of light is one site on the human genome, one of 191,458 that IAM-Atlas v2.1 measured in all 79 of its healthy cell types and that vary between them. The address globes place each site by <i>where it sits on the DNA</i>. This sphere places each site by <i>how it behaves</i>: its methylation in the 79 cell types. Sites that behave alike land near each other, wherever they sit in the genome.</p>\n<h2>Nobody placed these sites. The math did.</h2>\n<p>No person and no program chose where any site, cell or tissue goes. Each site\'s position is computed from its 79 measured levels alone, in four fixed steps, and the same steps are applied to every site:</p>\n<ol>\n<li><b>Each site becomes a point on a sphere.</b> A site\'s level in a cell type is a probability b (methylated or not). Taking the square roots of b and 1&minus;b in every cell type gives a vector whose length is always exactly one, because b + (1&minus;b) = 1. Every site therefore lies on the surface of a sphere. The sphere is not a drawing choice; it is where probabilities naturally live.</li>\n<li><b>The site\'s own level is taken out.</b> Without this step, a site\'s average level would decide where it lands, and mostly-methylated sites would simply crowd together. With it, a site is placed only by <i>how it departs from its own level</i> across the cells: which cells it is higher in, and which lower.</li>\n<li><b>The three directions along which sites differ most are kept.</b> They hold 39 % of the differences between sites; the rest are not drawn.</li>\n<li><b>The positions are fixed.</b> Every sample is later read on this same sphere.</li>\n</ol>\n<p><b>Only then are the colors added.</b> Each site is labeled with the cell type where it departs most from its own level, and the 79 cell types are grouped into 15 families by tissue and lineage. That labeling is ours; the positions are not. The labels were laid on top of positions already computed, and nothing in the computation knew which cells are related.</p>\n<p><b>So what the picture shows is a finding, not a design.</b> The blood lineages ended up side by side: bone-marrow progenitors, B and NK cells, T cells and myeloid cells. Gut, pancreas, lung and airway, kidney, brain and muscle each hold their own region. The methylation alone put cells that share a developmental origin, and so share regulatory programs, next to each other. A further pattern the geometry produced on its own: each cell\'s methylated sites and its unmethylated sites gather on <i>opposite</i> sides of the sphere (for T cells, each side tightly at 0.88 and 0.86 on a scale where 1 is all in one place), because taking each site\'s level out turns "higher in this cell" and "lower in this cell" into opposite directions.</p>\n<h2>How to read it</h2>\n<ul>\n<li><b>Territories</b> (the colored glow) are where one family\'s identity sites are over-represented: its share of the sites there divided by its share of all identity sites, so a large family does not color the sphere by size alone. The <b>dark lanes</b> are where two families are nearly equal. Point at the sphere to read whose territory you are over and by how much.</li>\n<li><b>Colored points</b> are sites that stand apart in one cell type clearly, by at least 0.10 more than in any other: 41,241 of the 191,458. The rest carry no clear single-cell identity and are drawn as faint dust when "Every site" is on.</li>\n<li><b>The dark sky</b> (45 % of the sphere) holds no sites. It is masked, as cosmologists mask our galaxy on the microwave sky, rather than stretched to fill the sphere, because stretching would falsify the distances.</li>\n</ul>\n<h2>Why this geometry</h2>\n<p>The angle between two sites on this sphere is the Fisher&ndash;Rao distance of information geometry. For nearby states it is, up to a constant, the relative entropy between them: the same quantity IAM measures as disorder against a physical floor. The instruments and this sphere measure in one currency. The square-root geometry itself is decades-old mathematics, used for distances between probability distributions and between populations. What is new here is treating it as a sky: a masked spherical map of a whole methylome, read with the microwave-sky tools, with one individual compared against itself.</p>\n<h2>The two spheres</h2>\n<table><tr><th></th><th>Address globe</th><th>Information sphere</th></tr>\n<tr><td>A site\'s place is set by</td><td>where it sits on the DNA</td><td>how it behaves across the 79 cell types</td></tr>\n<tr><td>Neighbors are</td><td>sites next to each other on a chromosome</td><td>sites that act alike, wherever they are</td></tr>\n<tr><td>It answers</td><td>where on the genome a change is</td><td>what kind of change it is, and in which cell\'s program</td></tr>\n<tr><td>It cannot tell</td><td>that distant sites belong to one program</td><td>where on a chromosome a change is</td></tr></table>\n<p>A loss along one stretch of chromosome 2 is one patch on the address globe and scattered points here. A cell\'s whole program failing at sites spread over every chromosome is scattered dots on the address globe and one territory here. The two are kept together because each sees what the other cannot.</p>\n<h2>Reading one sample</h2>\n<p>A sample is read against its own expected healthy self: the atlas mixed at the cell shares the IAM-Deconvolver found in that sample, with no other person\'s sample involved. Each site\'s change is measured in that site\'s healthy width and in the sample\'s own spread, exactly as the address globe reads it. A territory has <b>changed</b> when its mean change stands beyond the line pure chance crosses less than once in 20 samples, judged against the sample\'s own other territories. The number of changed territories is fixed by the measurement; the slider only fades everything else to dark so the change stands alone. The sample\'s distance from its own expected healthy self is given as a Fisher&ndash;Rao angle.</p>\n<h2>Status</h2>\n<p>Development, not commissioned. On the atlas\'s real healthy cells, 11 of 12 groups of cell-marking sites land together beyond what their methylation level alone would give, and look-alike groups with the same levels do not (0 of 100). The sample reading is next tested on planted changes, then on healthy bloods, which should stay dark.</p>\n'   # the information sphere picture's explanation (DEV-SPHERE-01)

CONTROL_SITES = ("cg05575921", "cg03636183", "cg16867657")   # 2026-10-23: AHRR and F2RL3 (lowered in smokers' blood), ELOVL2 (rises with age)
CONTROL_SITES_ABOUT = {"cg05575921": "AHRR: lower in current smokers' blood", "cg03636183": "F2RL3: lower in current smokers' blood",
                       "cg16867657": "ELOVL2: rises with age in blood"}

def _build(a):
    """--build: the chain builds a reference and records how; the report goes to --bundle (JSON), the reference to --build-out."""
    import numpy as _np, pandas as _pd, stage_info_sphere as IS
    if a.build == "info-sphere":
        if not (a.build_input and a.build_out): print("--build info-sphere needs --build-input and --build-out"); return 2
        B = _pd.read_parquet(a.build_input) if a.build_input.endswith(".parquet") else _pd.read_csv(a.build_input, index_col=0)
        pos = {k: i for i, k in enumerate(B.index.astype(str))}; G = None
        if a.build_groups:
            G = {n: [pos[str(x)] for x in v if str(x) in pos] for n, v in json.load(open(a.build_groups)).items()}
        print(f"Build: information sphere from {os.path.basename(a.build_input)} ({B.shape[0]:,} sites x {B.shape[1]} cell types)", flush=True)
        L, rep = IS.build(B.values, G, n_random=a.build_random, construction=a.build_construction or "v1")
        _np.savez_compressed(a.build_out, sites=_np.array(B.index.astype(str)), cells=_np.array(B.columns.astype(str)), **L)
        rep.update(input=os.path.basename(a.build_input), groups_file=os.path.basename(a.build_groups) if a.build_groups else None, output=os.path.basename(a.build_out),
                   command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (DEV-SPHERE-01)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("command",)}, default=str)[:1500]); return 0
    if a.build == "seq-table":   # 2026-10-30 (plan 35.30, development): a published per-CpG table (hg19 or hg38) written as .lbeta on the hg19 numbering
        if not (a.build_input and a.build_out and a.build_samples): print("--build seq-table needs --build-input TABLE, --build-out OUT.lbeta and --build-samples FORMAT:GENOME:CPG_BED"); return 2
        import stage_seq_atlas as _SQt; _fm, _gn, _bed = a.build_samples.split(":", 2)
        rep = dict(_SQt.table_to_lbeta(a.build_input, a.build_out, _bed, _fm, _gn), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in rep.items() if k != "command"}, default=str)); return 0
    if a.build in ("law-sphere-sweep", "law-sphere-fit"):   # F08 (2026-12-11): one run-time input of the v3 Law Sphere reading over a range, on the sample's own molecules
        import stage_law_sphere as LS, gzip as _gz
        if not (a.pat and a.law_counts and a.law_vary): print(f"--build {a.build} needs --pat FILE (the molecules), --law-counts FILE (the run's saved counts: its shares) and --law-vary KEY=LO:HI:N, KEY one of {sorted(LS.SWEEP_KEYS)} (share with --law-vary-cell CELL)"); return 2
        ref = LS.load_ref(); _, meta = LS.load_counts(a.law_counts, ref); k, rng_ = a.law_vary.split("=", 1); lo, hi, n = rng_.split(":")
        umap = LS.unit_map(ref["isl_first"], ref["isl_last"], ref["block"], ref["n"]); _op = (lambda f_: _gz.open(f_, "rt")) if a.pat.endswith(".gz") else (lambda f_: open(f_))
        Ccpg = LS.count_pat_cpg(_op(a.pat), ref["n"])
        try:
            import stage_atlas_layers as _ALsw; _ALsw.apply_set_aside(Ccpg)   # decision D8: the same set-aside as the run's Law Sphere
        except Exception as e: print(f"set-aside not applied ({type(e).__name__}: {e})"[:200], flush=True)
        HM = LS.held_molecules(_op(a.pat))
        if a.build == "law-sphere-fit": rep = LS.fit_v3(Ccpg, umap, meta["shares"], k, float(lo), float(hi), int(n), mols=HM, cell=a.law_vary_cell)
        else: rep = dict(key=k, cell=a.law_vary_cell, about=LS.SWEEP_KEYS.get(k), steps=LS.sweep_v3(Ccpg, umap, meta["shares"], k, list(np.linspace(float(lo), float(hi), int(n))), mols=HM, cell=a.law_vary_cell))
        rep = dict(rep, sample=meta.get("sample"), label="DEVELOPMENT: IAM's Law Sphere on the atlas v3, one run-time input varied on the sample's own molecules", command=["run_sample.py"] + sys.argv[1:])
        if a.build_out: json.dump(rep, open(a.build_out, "w"), indent=1, default=float)
        print(json.dumps({x: rep.get(x) for x in ("key", "cell", "whole") if x in rep}, default=float)); return 0
    if a.build == "seq-beta-vs-pat":   # 2026-10-30 (plan 35.30, development): a healthy input's published .beta counts against its own .pat
        if not (a.build_input and a.pat and a.build_cell): print("--build seq-beta-vs-pat needs --build-input BETA (path or URL), --pat PAT and --build-cell CELL"); return 2
        import stage_seq_atlas as _SQb
        rep = dict(_SQb.beta_vs_pat(a.build_input, a.pat, a.build_cell), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - a check of the atlas's inputs (plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in rep.items() if k != "command"}, default=str)); return 0
    if a.build == "seq-noise-identity":   # 2026-10-30 (plan 35.30, development): noise maps 1 and 2 at the Met-A identity sites, by cell and side
        import stage_seq_atlas as _SQn
        rows = _SQn.noise_at_identity(); rep = dict(rows=rows, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - a measurement of the IAM Sequencing Atlas (plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        if a.build_out:
            import pandas as _pdn; _dn = _pdn.DataFrame(rows); _dn.to_csv(a.build_out, index=False); _L = []
            for _sd, _g in _dn.groupby("side"):
                _x = _g.map1_over_counting.dropna() if "map1_over_counting" in _g else _pdn.Series(dtype=float)
                if len(_x): _L.append(f"{_sd}: map 1 over counting, median {_x.median():.3f} of {len(_x)} cells, {_x.min():.3f} to {_x.max():.3f}; below 0.5 in {int((_x < 0.5).sum())}")
            open(a.build_out.rsplit(".", 1)[0] + "_summary.txt", "w").write("\n".join(_L) + "\n")
        print(len(rows), "cell-side rows"); return 0
    if a.build == "seq-terr-halves":   # 2026-11-01 (plan 35.30, development): each cell's reads at every island site, per sealed donor half
        if not (a.build_samples and a.build_out): print("--build seq-terr-halves needs --build-samples INPUTS.csv and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQth
        rep = dict(_SQth.terr_half_counts(a.build_samples, a.build_out), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(rep, default=str)); return 0
    if a.build == "seq-metaa-inner":   # 2026-11-10 (development, sequencing step 1): the atlas's level without its own molecule-end calls
        if not (a.build_input and a.build_out): print("--build seq-metaa-inner needs --build-input TRIMMED_DONOR_COUNTS.parquet and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQin
        rep = dict(_SQin.metaa_inner_reference(a.build_input, a.build_out), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        print(json.dumps(rep)); json.dump(rep, open(a.bundle, "w"), indent=1) if a.bundle else None; return 0
    if a.build == "seq-metaa-donors":   # 2026-10-31 (plan 35.30, development): each healthy input's own reads at its cell's Met-A identity sites
        if not (a.build_samples and a.build_out): print("--build seq-metaa-donors needs --build-samples INPUTS.csv and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQdc
        rep = dict(_SQdc.metaa_donor_counts(a.build_samples, a.build_out), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(rep, default=str)); return 0
    if a.build == "seq-metaa-counts":   # 2026-10-30 (plan 35.30, development): each donor half's reads at the Met-A identity sites
        if not (a.build_samples and a.build_out): print("--build seq-metaa-counts needs --build-samples INPUTS.csv and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQc
        rep = dict(_SQc.metaa_half_counts(a.build_samples, a.build_out), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(rep, default=str)); return 0
    if a.build in ("seq-array-cols", "seq-noise-cols"):   # 2026-10-30 (plan 35.30, development): the sequencing atlas at IAM-Atlas v2.1's sites, in v2.1's layout
        if not (a.build_samples and a.build_out): print("--build seq-array-cols needs --build-samples PIECE_DIR[,PIECE_DIR] and --build-out FOLDER"); return 2
        import stage_seq_atlas as _SQ
        rep = dict(_SQ.array_columns([d for d in a.build_samples.split(",") if d], a.build_out, _SQ.NOISE_FIELDS if a.build == "seq-noise-cols" else _SQ.ARRAY_FIELDS), command=["run_sample.py"] + sys.argv[1:],
                   label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: rep[k] for k in ("cells", "sites", "sites_with_every_cell")})); return 0
    if a.build == "seq-deconv-ref":   # 2026-10-30 (plan 35.30, development): the Deconvolver's reference for sequenced samples, from the sequencing atlas
        if not (a.build_samples and a.build_out): print("--build seq-deconv-ref needs --build-samples PIECE_DIR[,PIECE_DIR] and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQ
        rep = dict(_SQ.deconv_reference([d for d in a.build_samples.split(",") if d], a.build_out, with_mk=bool(getattr(a, "build_with_mk", False))), command=["run_sample.py"] + sys.argv[1:],
                   label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: rep[k] for k in ("cells", "markers", "sites_with_all_cells")})); return 0
    if a.build == "seq-pair":   # 2026-10-29 (plan 35.30, development): how far two samples sit from each other (depth-weighted)
        if not (a.build_input and a.build_samples and a.bundle): print("--build seq-pair needs --build-input A, --build-samples B and --bundle OUT.json"); return 2
        import stage_seq_atlas as _SQ; rep = _SQ.compare_pair(a.build_input, a.build_samples)
        rep.update(command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        json.dump(rep, open(a.bundle, "w"), indent=1, default=str); print(json.dumps({k: rep[k] for k in ("sites", "distance", "weighted")})); return 0
    if a.build == "seq-floor":   # 2026-10-29 (plan 35.30, development): the library floor's sites, where every healthy cell agrees completely
        if not (a.build_samples and a.build_out): print("--build seq-floor needs --build-samples PIECE_DIR[,PIECE_DIR] and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQ; rep = _SQ.floor_sites(a.build_samples.split(","), a.build_out)
        rep.update(command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (library floor, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(dict(sites=rep["sites"], by_side=rep["by_side"]))); return 0
    if a.build == "seq-pat-lbeta":   # 2026-11-09 (development): a molecule file counted into a per-CpG count file, with --dev-seq-trim-ends N calls left out at each end
        if not (a.pat and a.build_out): print("--build seq-pat-lbeta needs --pat FILE and --build-out OUT.lbeta"); return 2
        import stage_seq_values as _SVl; _, rep = _SVl.pat_to_lbeta(a.pat, a.build_out, 0); rep.update(trim_each_end=int(getattr(a, "dev_seq_trim_ends", None) or 0), trimmed=getattr(a, "_trim", None), command=["run_sample.py"] + sys.argv[1:])   # a.pat is already trimmed by then (one trim, trim_pat)
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: rep[k] for k in ("trim_each_end", "molecules", "calls_kept", "cpgs_with_calls")})); return 0
    if a.build == "ref-compare":   # 2026-11-12 (development): one cell's array reference against the sequencing atlas at its identity sites
        if not (a.build_cell and a.bundle): print("--build ref-compare needs --build-cell CELL[,SEQ_CELL] and --bundle OUT.json"); return 2
        import stage_seq_atlas as _SQ; _c = a.build_cell.split(","); rep = _SQ.ref_compare(_c[0], _c[1] if len(_c) > 1 else None)
        rep.update(command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned")
        json.dump(rep, open(a.bundle, "w"), indent=1, default=str); print(json.dumps({k: v for k, v in rep.items() if k != "command"})); return 0
    if a.build == "seq-floor-position":   # 2026-11-09 (development): the library floor split by where each call sits on its molecule
        if not a.build_input and a.pat: a.build_input = a.pat   # 2026-11-10: a GEO sample fetched by --geo-pat
        if not a.build_input: print("--build seq-floor-position needs --build-input PAT (or --geo-pat GSM) and --bundle OUT.json"); return 2
        import stage_seq_atlas as _SQfp
        if a.build_cell:   # 2026-11-09 (development): at the identity sites of the cell the IAM-Deconvolver found, not the floor
            _sp = (a.bundle or "fp") + ".sites.parquet"; _n = _SQfp.identity_side_table(a.build_cell, _sp); rep = _SQfp.floor_by_position(a.build_input, path=_sp)
            rep.update(sites="identity", cell=a.build_cell, held_identity_sites=_n); os.remove(_sp)
        else: rep = _SQfp.floor_by_position(a.build_input); rep.update(sites="floor")
        rep.update(command=[os.path.basename(sys.argv[0])] + sys.argv[1:], input=os.path.basename(a.build_input))
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(dict(molecules=rep["molecules"], end_over_interior=rep["end_over_interior"]))); return 0
    if a.build == "seq-metaa-ref":   # 2026-10-29 (plan 35.30, development): each cell's sequencing atlas values at its Met-A identity sites
        if not (a.build_samples and a.build_out): print("--build seq-metaa-ref needs --build-samples PIECE_DIR[,PIECE_DIR] and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQ; rep = _SQ.metaa_reference(a.build_samples.split(","), a.build_out)
        rep.update(command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(dict(cells=rep["cells"], rows=rep["rows"]))); return 0
    if a.build == "seq-held":   # 2026-10-29 (plan 35.30, development): each healthy cell's held error region by region, beside the sequencing atlas
        if not (a.build_samples and a.build_out): print("--build seq-held needs --build-samples CSV (gsm, cell, half, file of tile counts) and --build-out PARQUET"); return 2
        import stage_seq_atlas as _SQ; rep = _SQ.held_reference(a.build_samples, a.build_out)
        rep.update(samples_file=os.path.basename(a.build_samples), command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(dict(tiles=rep["tiles"], cells=len(rep["cells"])))); return 0
    if a.build == "seq-compare":   # 2026-10-29 (plan 35.30, development): how far one sample sits from every cell of the IAM Sequencing Atlas
        if not (a.build_input and a.build_samples and a.bundle): print("--build seq-compare needs --build-input SAMPLE.lbeta, --build-samples PIECE_DIR[,PIECE_DIR] and --bundle"); return 2
        import stage_seq_atlas as _SQ; rep = _SQ.compare(a.build_input, a.build_samples.split(","))
        rep.update(input=os.path.basename(a.build_input), command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        json.dump(rep, open(a.bundle, "w"), indent=1, default=str); print(json.dumps(dict(sites=rep["sites"], nearest=rep["ranked"][:5]))); return 0
    if a.build == "seq-lift":   # 2026-10-29 (plan 35.30, development): GRCh38 per-CpG read tables of one donor, pooled and moved to the hg19 numbering
        if not (a.build_samples and a.build_out and a.build_input): print("--build seq-lift needs --build-samples CSV (file), --build-input hg19 CpG.bed.gz and --build-out X.lbeta"); return 2
        import stage_seq_atlas as _SQ; S = _pd.read_csv(a.build_samples, dtype=str)
        print(f"Build: {len(S)} GRCh38 read tables moved to the hg19 numbering", flush=True)
        rep = _SQ.lift_to_hg19(list(S.file), a.build_out, a.build_input); rep.update(samples_file=os.path.basename(a.build_samples), command=[os.path.basename(sys.argv[0])] + sys.argv[1:],
                                                                                  label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in rep.items() if k != "command"}, default=str)); return 0
    if a.build == "seq-atlas":   # 2026-10-29 (plan 35.30, development): one block of the IAM Sequencing Atlas, counted from healthy donors' reads
        if not (a.build_samples and a.build_out and a.build_block): print("--build seq-atlas needs --build-samples CSV (gsm, cell, half, file), --build-block START:END and --build-out"); return 2
        import stage_seq_atlas as _SQ, warnings as _w; _w.filterwarnings("ignore", category=RuntimeWarning)
        s, e = (int(x) for x in a.build_block.split(":")); S = _pd.read_csv(a.build_samples, dtype=str)
        if "file" not in S.columns: S["file"] = [_SQ.geo_url(g, t) for g, t in zip(S.gsm, S.title)]
        print(f"Build: IAM Sequencing Atlas block {s:,}-{e:,} from {len(S)} healthy donors, {S.cell.nunique()} cells", flush=True)
        T, summ = _SQ.build_block(S, s, e, a.build_samples); T.to_parquet(a.build_out, compression="zstd", index=False)
        summ.update(output=os.path.basename(a.build_out), samples_file=os.path.basename(a.build_samples), command=[os.path.basename(sys.argv[0])] + sys.argv[1:],
                    label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)", stats=list(_SQ.STATS), blank=_SQ.BLANK, seed=_SQ.SEED)
        if a.bundle: json.dump(summ, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in summ.items() if k not in ("command", "cells")}, default=str)); return 0
    if a.build == "provisional":   # 2026-10-24 (plan 40.18, development): a provisional reference column, kept apart from IAM-Atlas v2.1
        if not (a.build_samples and a.build_cell): print("--build provisional needs --build-samples CSV and --build-cell NAME"); return 2
        import stage_provisional as _PV; m = _PV.build(a.build_cell, a.build_samples, os.path.join(os.path.dirname(a.build_out or ".") or ".", "_pool_work"), a.build_out)
        print(json.dumps(m, indent=1)); return 0
    if a.build == "info-globe":   # 2026-10-23 (DEV-SPHERE-01, development): the information sphere as a picture, from IAM-Atlas v2.1
        if not a.build_out: print("--build info-globe needs --build-out PAGE.html"); return 2
        import pyarrow.parquet as _pq, info_sphere_viewer as _ISV
        AT = a.build_input or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1"); parts, cells = [], []   # 2026-11-01: --build-input, another atlas in v2.1's layout
        _v21 = os.path.realpath(AT) == os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1")); _an = "IAM-Atlas v2.1" if _v21 else (a.build_name or os.path.basename(os.path.normpath(AT)))
        for n in (1, 2, 3):   # read part by part as stored (uint16, 65535 = no value), so memory stays near the atlas's own size
            t = _pq.read_table(os.path.join(AT, f"mu_part{n}.parquet")); cells += t.column_names
            parts.append(_np.column_stack([t.column(c).to_numpy(zero_copy_only=False) for c in t.column_names]).astype("uint16")); del t
        U16 = _np.hstack(parts); del parts; ok = (U16 != 65535).all(1); B = U16[ok].astype("float32") / 10000.0; del U16
        keep = B.std(1, ddof=1) > 0.08; B = B[keep]   # the pool of DEV-SPHERE-01 tests 8 to 11 (pandas spread, n - 1): measured in all 79 cell types, spread above 0.08
        print(f"Build: information sphere picture from {_an} ({B.shape[0]:,} sites x {B.shape[1]} cell types; construction v5)", flush=True)
        L, rep = IS.build(B, None, n_random=0, construction="v5")
        cell, sgn, size, margin, cf = IS.roles(B, cells)
        import hashlib as _hl
        _sid = _np.array(_pq.read_table(os.path.join(AT, "sites.parquet")).column("cpg").to_pylist(), dtype=object)[ok][keep]
        IS.save_layout(IS.LAYOUT if _v21 else re.sub(r"\.html?$", "", a.build_out) + "_layout.npz", _sid, L["X"], cell, sgn, size, margin, cells, cf, _hl.sha256(open(os.path.join(AT, "sites.parquet"), "rb").read()).hexdigest())
        r = _ISV.write(a.build_out, L["X"], cell, sgn, size, margin, cells, cf, IS.FAMILIES, "The information sphere", a.build_about or _ISV_ABOUT)
        X3 = L["X"].astype(float); fo = cf[cell]; clr = margin >= _ISV.CLEAR
        def _R(m): return round(float(_np.linalg.norm(X3[m].mean(0))), 2) if m.sum() >= 20 else None
        rep.update(margin_median=round(float(_np.median(margin)), 3), sites_clear=int(clr.sum()), clear_margin=_ISV.CLEAR,
                   concentration_by_family={f[0]: dict(all=_R(fo == k), methylated_there=_R((fo == k) & (sgn > 0)), unmethylated_there=_R((fo == k) & (sgn < 0)),
                                                        clear_methylated_there=_R(clr & (fo == k) & (sgn > 0)), clear_unmethylated_there=_R(clr & (fo == k) & (sgn < 0)))
                                            for k, f in enumerate(IS.FAMILIES)})
        rep.update(atlas=_an, picture=os.path.basename(a.build_out), page_bytes=r["bytes"], sites_by_family={f[0]: int((cf[cell] == k).sum()) for k, f in enumerate(IS.FAMILIES)},
                   command=[os.path.basename(sys.argv[0])] + sys.argv[1:], label="DEVELOPMENT - not commissioned (DEV-SPHERE-01)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("command",)}, default=str)[:1800]); return 0
    if a.build == "constructed-draw":   # TESTS ONLY (2026-10-22): a constructed draw with a known answer, built by the chain from spent values
        if not (a.build_input and a.build_out and a.build_mix is not None): print("--build constructed-draw needs --build-input (blood values), --build-mix TISSUE:SHARE,... ('' for none) and --build-out DIR"); return 2
        import stage_seq_values as _SVc
        bl = _pd.read_csv(a.build_input, index_col=0).iloc[:, 0]; add = {x.rsplit(":", 1)[0].strip(): float(x.rsplit(":", 1)[1]) for x in a.build_mix.split(",") if x.strip()}
        db, dp = (int(x) for x in (a.build_depth or "30,15").split(","))
        _pp = (a.dev_plant.split(":")[0], float(a.dev_plant.split(":")[1])) if a.dev_plant else None   # with --build: planted before the reads are counted (40.11)
        rec = _SVc.construct_draw(bl, add, db, dp, a.build_out, plant=_pp); rec["input"] = os.path.basename(a.build_input); rec["command"] = [os.path.basename(sys.argv[0])] + sys.argv[1:]
        json.dump(rec, open(os.path.join(a.build_out, "truth.json"), "w"), indent=1); print("Build: constructed draw", json.dumps({k: v for k, v in rec.items() if k != "command"})[:600]); return 0
    import reference_globes as RG
    if not a.build_out: print(f"--build {a.build} needs --build-out"); return 2
    if a.build in ("explorer-purified", "explorer-noise"):
        if a.build == "explorer-noise" and not a.build_input: print("--build explorer-noise needs --build-input (the noise maps folder)"); return 2
        spec = RG.purified() if a.build == "explorer-purified" else RG.noise(a.build_input); json.dump(spec, open(a.build_out, "w"))
        print(f"Build: {spec['id']} globe spec, {sum(len(g['layers']) for g in spec['groups'])} layers -> {a.build_out}"); return 0
    if a.build == "seq-sphere-cols":   # 2026-11-01 (plan 35.30, checklist D4, development): the sky sphere's input from the IAM Sequencing Atlas
        import stage_seq_atlas as _SQs
        rep = dict(_SQs.sphere_columns(a.build_out or _SQs.SPHERE_DIR, a.build_input, a.build_samples), command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT - not commissioned (IAM Sequencing Atlas, plan 35.30)")
        if a.bundle: json.dump(rep, open(a.bundle, "w"), indent=1, default=str)
        print(json.dumps(rep, default=str)); return 0
    if a.build == "seq-atlas-sphere":   # 2026-11-01 (plan 35.30, checklist C1, development): the IAM Sequencing Atlas on the sky sphere
        import stage_seq_atlas as _SQs; import reference_globes as RG
        RG.atlas_sphere(a.build_out, a.build_input or _SQs.SPHERE_DIR, RG.manifests(), name="IAM Sequencing Atlas (development)", pages=False); return 0
    if a.build == "seq-wg-layers":   # 2026-11-08: the Globe Viewer layers of the Sequencing Atlas Globe: slider codes, noise maps, the null, the mask
        import reference_globes as RG
        if not (a.build_input and a.build_samples and a.build_out): print("--build seq-wg-layers needs --build-input TEXTURES.npz[,MORE], --build-samples NOISE_MAPS.npz[,MORE] and --build-out DIR"); return 2
        RG.wg_layers(a.build_out, [x for x in a.build_input.split(",") if x], [x for x in a.build_samples.split(",") if x]); return 0
    if a.build == "seq-wg-sphere":   # 2026-11-07: the Globe Viewer pictures of the Sequencing Atlas Globe at every CpG, from the published textures
        import reference_globes as RG
        if not (a.build_input and a.build_out): print("--build seq-wg-sphere needs --build-input TEXTURES.npz[,MORE.npz] and --build-out DIR"); return 2
        RG.wg_sphere(a.build_out, [x for x in a.build_input.split(",") if x]); return 0
    if a.build == "seq-noise-sphere":   # 2026-11-01 (plan 35.30, checklist C3, development): the sequencing atlas's two noise maps on the sky sphere
        import stage_seq_atlas as _SQn2; import reference_globes as RG
        rep = RG.noise_sphere(a.build_out, a.build_input or _SQn2.NOISE_DIR, RG.manifests())
        if a.bundle: json.dump(dict(rep, command=["run_sample.py"] + sys.argv[1:]), open(a.bundle, "w"), indent=1, default=str)
        return 0
    if a.build == "seq-noise-null":   # 2026-11-01 (plan 35.30, checklist D5, D6, D10, development): each noise map against its shuffled null on the sphere
        import stage_seq_atlas as _SQnn; import reference_globes as RG
        rows = _SQnn.noise_null(a.build_input or _SQnn.NOISE_DIR, RG.manifests())
        if a.build_out: import pandas as _pdnn; _pdnn.DataFrame(rows).to_csv(a.build_out, index=False)
        if a.bundle: json.dump(dict(rows=rows, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (plan 35.30)"), open(a.bundle, "w"), indent=1, default=str)
        return 0
    if a.build == "seq-domain-disorder":   # 2026-11-03 (development): each cell's expected disorder at the domains (stage_seq_atlas.domain_disorder)
        import stage_seq_atlas as _SQdd; import pandas as _pddd
        rows = _SQdd.domain_disorder()
        if a.build_out: _pddd.DataFrame(rows).to_csv(a.build_out, index=False)
        if a.bundle: json.dump(dict(rows=rows, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (IAM Sequencing Atlas)"), open(a.bundle, "w"), indent=1)
        print(len(rows), "cells"); return 0
    if a.build == "seq-merge-pieces":   # 2026-11-02 (development): piece folders joined block by block (stage_seq_atlas.merge_pieces)
        import stage_seq_atlas as _SQmp
        rep = _SQmp.merge_pieces([d for d in a.build_samples.split(",") if d], a.build_out)
        if a.bundle: json.dump(dict(rep, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (IAM Sequencing Atlas, 57 cells)"), open(a.bundle, "w"), indent=1, default=str)
        print(rep["pieces"], "pieces,", rep["cells"], "cells"); return 0
    if a.build == "seq-input-floors":   # 2026-11-02 (development): every atlas input's library floor, from its own .beta
        import stage_seq_atlas as _SQif
        rep = _SQif.input_floors(a.build_samples, a.build_out or _SQif.INPUT_FLOORS)
        if a.bundle: json.dump(dict(rep, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (the laboratory floor)"), open(a.bundle, "w"), indent=1, default=str)
        return 0
    if a.build == "seq-noise-minkowski":   # 2026-11-02 (checklist D13, development): Minkowski functionals of each noise map against shuffles of its pixels
        import stage_seq_atlas as _SQmk; import reference_globes as RG
        rows = _SQmk.noise_minkowski(a.build_input or _SQmk.NOISE_DIR, RG.manifests())
        if a.build_out: import pandas as _pdmk; _pdmk.DataFrame(rows).to_csv(a.build_out, index=False)
        if a.bundle: json.dump(dict(rows=rows, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (plan 35.30)"), open(a.bundle, "w"), indent=1, default=str)
        return 0
    if a.build == "seq-bridge":   # 2026-11-01 (plan 35.30, checklist C4, D11, development): the sequencing atlas against IAM-Atlas v2.1, cell by cell
        import stage_seq_atlas as _SQb, pandas as _pdb
        rows = _SQb.bridge(a.build_input or _SQb.SPHERE_DIR)
        if a.build_out: _pdb.DataFrame(rows).to_csv(a.build_out, index=False)
        if a.bundle: json.dump(dict(rows=rows, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (plan 35.30)"), open(a.bundle, "w"), indent=1, default=str)
        print(len(rows), "cells"); return 0
    if a.build == "seq-noise-spectrum":   # 2026-11-01 (plan 35.30, checklist D6, development): each noise map's correlation by genome distance
        import stage_seq_atlas as _SQgs, pandas as _pdgs
        rows = _SQgs.noise_spectrum(a.build_input or _SQgs.NOISE_DIR)
        if a.build_out: _pdgs.DataFrame(rows).to_csv(a.build_out, index=False)
        if a.bundle: json.dump(dict(rows=rows, bins=_SQgs.GD_BINS, command=["run_sample.py"] + sys.argv[1:], label="DEVELOPMENT (plan 35.30)"), open(a.bundle, "w"), indent=1, default=str)
        print(len(rows), "rows"); return 0
    if a.build == "atlas-sphere":
        RG.atlas_sphere(a.build_out, a.build_input or RG.ATLAS, RG.manifests()); return 0
    if a.build == "atlas-masks":
        n, bad = RG.atlas_masks(a.build_out); return 1 if bad else 0
    return 2


def _law_sphere(a, cnt, o):
    """IAM's Law Sphere on Atlas_IAMCell v3. Each pixel read from the sample's molecules by the held-error counter, per CpG, and set against the
    law's expected point per CpG in the sample's own cell shares (stage_law_sphere.expect_v3, reading_v3). Written under bundle development.law_sphere."""
    import gzip, numpy as np, stage_law_sphere as LS, dev_stages as DV
    if not a.pat: return {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "needs --pat (the units are counted from molecules)"}
    sh = {r["cell"]: r["share"] for r in ((o.get("cell_shares") or {}).get("cells") or [])}
    op = (lambda f: gzip.open(f, "rt")) if a.pat.endswith(".gz") else (lambda f: open(f))
    print("Development: IAM's Law Sphere (pixels of the atlas v3, the held-error counter's molecule rule, the law's expected point)", flush=True)
    ref = LS.load_ref(); umap = LS.unit_map(ref["isl_first"], ref["isl_last"], ref["block"], ref["n"])
    C = __import__("stage_prefetch").get("law_sphere", lambda: (lambda _c: dict(LS.to_units(_c, umap), _cpg=_c))(LS.count_pat_cpg(op(a.pat), ref["n"]))); _Ccpg = C.pop("_cpg", None); _qs = None if getattr(a, "no_lab_correction", False) else (((getattr(a, "_site_counts", None) or {}).get("islands") or {}).get("gain_err")); _wc = (LS.writes_conversion((lambda: op(a.pat)), umap, ref["table"]["unit"].to_numpy(), C, _qs, __import__("stage_conv_corr").load_ref()["q_ref"]) if _qs is not None else None)
    # edit 378 (2026-12-08; author: 'It makes absolutely no sense to run any dataset ... UNTIL you have the entire chain wired in and functioning'): the units are counted
    # from the molecules alone, so the Deconvolver's tools, IAM-A control-free and the bare side run on every sequencing sample; Stage D21's withheld shares no longer stop them.
    # ===== IDENT-TOOLS (identification family wiring 2026-12-10): the Deconvolver's development tools on Atlas_IAMCell_v3 =====
    # read at the Deconvolver's v3 marker CpGs from the chain's own per-CpG counts (_Ccpg, the same counts Stage D21 and the Law Sphere read);
    # the unknown cell takes the sample's own loose share; read-level origin streams the molecule file once (memory: markers x cells only)
    try:
        import stage_deconv_tools as _DT, stage_0_intake as _S0dt
        _rt = _S0dt.specimen_route(getattr(a, "specimen", "") or ""); _rt = "cell-free" if _rt == "cell-free DNA" else ("named cell" if _rt in ("named cell", "isolated neutrophils") else "cellular mixture")
        _lsdt = ((o.get("iam_a") or {}).get("count") or {}).get("loose_share", cnt.get("loose_share"))
        print("Development: the Deconvolver's tools on Atlas_IAMCell_v3 (shares with block-jackknife errors, platform calibration line, lineages, small-share interval, "
              "matched filter per cell, look-elsewhere, goodness of fit, unknown cell, law channel, stacked per-cell signal, read-level origin)", flush=True)
        with op(a.pat) as _fhdt: o.setdefault("development", {})["deconv_tools"] = _DT.read(_Ccpg, route=_rt, C_units=C, loose_share=_lsdt, lines=_fhdt, site_counts=(getattr(a, "_site_counts", None) if (o.get("lab_correction") or {}).get("applied") else None))   # decision D3: one correction
    except Exception as e: o.setdefault("development", {})["deconv_tools"] = dict(status="ERROR", label="development (the Deconvolver's tools on Atlas_IAMCell_v3)", reason=f"{type(e).__name__}: {e}"[:200])
    # ===== end IDENT-TOOLS =====
    # ===== SET-ASIDE (decision D8, 2026-12-10): the sex chromosomes, chrM and allelic candidates leave every per-CpG law reading (Law Sphere,
    # Locator, Globe, entropy, bare side); identification by address above has read them; their calls are recorded first =====
    _sa = None
    if _Ccpg is not None:
        try:
            import stage_atlas_layers as _ALsa; _sa = _ALsa.apply_set_aside(_Ccpg)
            if _sa.get("applied"): C = LS.to_units(_Ccpg, umap)
            o["set_aside"] = {k: v for k, v in _sa.items() if k != "_mask"}
            print("Set aside from the law readings: " + (", ".join(_sa.get("set_aside_from_readings") or []) + f" ({_sa.get('cpgs_left_out')} CpGs)" if _sa.get("applied") else str(_sa.get("reason"))), flush=True)
        except Exception as e: o["set_aside"] = dict(status="ERROR", applied=False, reason=f"{type(e).__name__}: {e}"[:200])
    # ===== end SET-ASIDE =====
    _src = "the Deconvolver (weighted non-negative least squares on Atlas_IAMCell_v3, the called cells refitted): the one set of shares every law-referenced stage reads"
    # restored 2026-12-11 (audit against main): ONE set of shares feeds every stage. Without Stage D21's shares the share-dependent readings do not run
    # (as on main); the Deconvolver's development tools are never a second source of shares.
    try: _HM = __import__("stage_prefetch").get("held_molecules", lambda: LS.held_molecules(op(a.pat)))   # F702: the counter's qualifying molecules, for its exact expectation
    except Exception as e: _HM = None; print(f"the counter's qualifying molecules not read ({type(e).__name__}: {e})"[:200], flush=True)
    _X3 = None   # Locator wiring 2026-12-10: the law's expected point per pixel, built once and read by the Law Sphere and the Locator
    if sh:   # wiring edit 2026-12-09 (### WIRE-SPHERE; RULE 0): the law's expected point from the atlas v3 per CpG is THE reading; the 58-type table is gone from the output (git history keeps it)
        _X3 = LS.expect_v3(_Ccpg, umap, sh, mols=_HM) if _Ccpg is not None else None
        rec, Lay = LS.reading_v3(C, _X3, conv=_qs)
    else: rec, Lay = {"status": "NOT_RUN", "reason": "the law's expected point needs cell shares; neither Stage D21 nor the Deconvolver's tools called a cell"}, None
    rec["shares_source"] = _src; rec["writes_conversion"] = _wc; rec["conversion_used"] = dict(sample=_qs, source=("the sample's islands meter (edit 246)" if _qs is not None else "none (the sample's islands meter gave none)")); rec["label"] = DV.DEV_LABEL
    # work_list 1f (2026-12-09): the old hold alarm (bare eps_law with no layout, the fitted self-reference line, measured type positions) is removed;
    # the maintenance reading on the law is the control-free reading below and the v3 sphere's hold_vs_law.
    if C is not None:   # edit 378: on the counts, whatever the shares (was: the expected-point reading OK). edit 347 (A8 answered, P2): IAM-A with no per-type healthy value, from the sample's own loose territory
        try:
            import stage_law_expect as _LE; _ls = ((o.get("iam_a") or {}).get("count") or {}).get("loose_share", cnt.get("loose_share")); rec["control_free"] = _LE.read(C, ref, _ls, mols=_HM, umap=umap)
            if isinstance(o.get("iam_a"), dict) and rec["control_free"].get("status") == "OK": o["iam_a"]["A_control_free"] = rec["control_free"]["A_control_free"]
        except Exception as e: rec["control_free"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    if C is not None:   # edit 378: on the counts, whatever the shares. edit 364 (author 2026-12-07: links 2 and 3 derived, 'If it meets its bars and we agree that it fucking works ... that is derived'): IAM's Law on the bare side
        try:
            import stage_bare_side as _BS; _ls3 = ((o.get("iam_a") or {}).get("count") or {}).get("loose_share", cnt.get("loose_share"))
            _uu3 = __import__("stage_entropy_law").meter_units(ref["isl_first"], ref["isl_last"])   # HELD-BARE-ENTROPY wiring 2026-12-10: the meter islands from the atlas v3 classes (was the older sequencing atlas's unused_islands_v1.json)
            print("IAM's Law on the bare side: kappa, traffic power, eraser share, the drive (link 2) and the writer's selection step read through l* = 1/e", flush=True)
            _X3e = _X3 if "_X3" in dir() else None; _b3 = _BS.read(C, ref, _ls3, _uu3, LS.pileup_mask, eps_unit=(_X3e.get("eps") if isinstance(_X3e, dict) and _X3e.get("status") == "OK" else None)); _cc3 = (o.get("label_check") or {}).get("chain_cell") or (o.get("iam_a") or {}).get("cell")
            _b3["score"] = _BS.score(_b3, _cc3); rec["bare_side"] = _b3; o["bare_side"] = _b3   # a main reading (top-level bundle bare_side); every bin kept (author 2026-12-06: all data stays)
        except Exception as e: rec["bare_side"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    if sh and getattr(a, "pat", None):   # work_list 2a (2026-12-09): each cell found, scored on IAM's Law at its unique runs on atlas v3
        try:
            import stage_percell_law as _PL
            print("Each cell on IAM's Law: maintenance error rate and de novo rate at each cell's unique runs (atlas v3)", flush=True)
            _det = [x["cell"] for x in ((o.get("cell_shares") or {}).get("cells") or []) if (x.get("interval_95") or [0])[0] > 0]   # restored 2026-12-11: only cells the Deconvolver detects (95 % interval above 0); none detected = none scored
            with op(a.pat) as _fh: _pc = _PL.read(_fh, sh, detected=_det, conv=_conv_of(o))   # 2026-12-12: the meter is the conversion check only
            o["each_cell"] = _pc; rec["each_cell_status"] = _pc.get("status")
        except Exception as e: o["each_cell"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    # >>> FINGERPRINTS (wiring 2026-12-10): the law fingerprint of each found cell against its atlas type's (cell-type consistency check) >>>
    if isinstance(o.get("each_cell"), dict) and o["each_cell"].get("status") == "OK":
        try:
            import stage_lawprint as _LPR
            print("The law fingerprint of each found cell: its held and bare law numbers against its atlas cell type's (operating range, k = 2), and the types the law's numbers name", flush=True)
            _LPR.attach(o["each_cell"])
        except Exception as e: o["each_cell"]["law_fingerprint_reference"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    # <<< FINGERPRINTS <<<
    # >>> WITHIN-PERSON (P7, 2026-12-10): each cell against the person's own other cells, and the shared-offset check (the derived person share 1/6) >>>
    if isinstance(o.get("each_cell"), dict) and o["each_cell"].get("status") == "OK":
        try:
            import stage_within_person as _WP
            print("Within the person: each cell against the person's own other cells (the person's sixth cancels), and whether all cells moved together", flush=True)
            o["each_cell"]["within_person"] = _WP.within_sample(o["each_cell"])
        except Exception as e: o["each_cell"]["within_person"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    # <<< WITHIN-PERSON <<<
    # ==== HELD-BARE-ENTROPY wiring (2026-12-10; begin): methylation entropy and stray writing at never-marked islands on the atlas v3, the whole-sample
    # maintenance error rate in a mixture, the restore balance of the unmethylated record, the retention energy map. The readings these replace leave the bundle.
    try:
        import stage_entropy_law as _SE; _gone = _SE.retire_old(o)
    except Exception as e: _SE, _gone = None, [f"not retired: {type(e).__name__}: {e}"[:200]]
    if _SE is not None:
        try:
            _nm = _SE.never_marked_islands(ref["isl_first"], ref["isl_last"])
            if sh and _Ccpg is not None:
                print("Methylation entropy on IAM's Law (atlas v3, per CpG): identity CpGs, compartments, each cell, headroom; stray writing at never-marked islands", flush=True)
                _me = _SE.read(_Ccpg, umap, len(ref["isl_first"]), sh, meter=_qs, nm=_nm); o["never_marked_islands"] = _me.pop("_never_marked", None)
            else: _me = dict(status="NOT_RUN", reason="the law's expected entropy needs cell shares and the per-CpG counts")
            _me["retired_from_bundle"] = _gone; o["methylation_entropy"] = _me
        except Exception as e: o["methylation_entropy"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200], retired_from_bundle=_gone)
        try: o["maintenance_in_mixture"] = _SE.mixture_maintenance(rec.get("whole") if rec.get("status") == "OK" else None, o.get("each_cell"))
        except Exception as e: o["maintenance_in_mixture"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
        try:
            _bsd = o.get("bare_side") if isinstance(o.get("bare_side"), dict) else None
            if _bsd is not None and isinstance(_bsd.get("score"), dict): _bsd["score"]["restore_balance"] = _SE.restore_balance(_bsd["score"])
        except Exception as e: pass
        try:
            _rp = (os.path.splitext(os.path.abspath(a.out))[0] + "_retention_energy.csv.gz") if getattr(a, "out", None) else None
            rec["retention_energy"] = _SE.retention_map(C, _X3, path=_rp) if C is not None else dict(status="NOT_RUN", reason="no per-pixel counts")
        except Exception as e: rec["retention_energy"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    # ==== HELD-BARE-ENTROPY wiring (end) ====
    if rec.get("status") == "OK" and not getattr(a, "no_locator", False):   # edit 259: the Locator, from the same counts
        try:   # Locator wiring 2026-12-10: the sample's own copy overdispersion from its two read halves, shared by the Locator's readers
            import stage_deconv_tools as _DTL; _phiL = _DTL.measure_phi(C)
        except Exception as e: _phiL = dict(phi=None, measured=False, note=f"not measured ({type(e).__name__}: {e})"[:200])
        try:
            import stage_where as _SW; _wcsv = (os.path.splitext(os.path.abspath(a.out))[0] + "_where_places.csv") if getattr(a, "out", None) else None
            print("The Locator: where the sample departs from IAM's Law, pixel by pixel (loss at held pixels, gain at unmethylated pixels; counting with the sample's own overdispersion and the person-to-person width; 5 % false discovery rate)", flush=True)
            o["where"] = _SW.run(C, _X3, phi=_phiL, places_csv=_wcsv)
            if getattr(a, "pat", None) and any(((o["where"].get(k) or {}).get("called") or 0) for k in ("loss", "gain")):   # edit 277 (F304): the variant guard
                _SW.variant_check(a.pat, o["where"], ref["isl_first"], ref["isl_last"], ref["block"])
                if _wcsv and os.path.exists(_wcsv):
                    import pandas as _pdw; _T = _pdw.read_csv(_wcsv); _V = {(k, p_["unit"]): p_.get("probable_variant", "") for k in ("loss", "gain") for p_ in (o["where"].get(k) or {}).get("places") or []}
                    _T["probable_variant"] = [_V.get((sd, un), "") for sd, un in zip(_T["side"], _T["unit"])]; _T.to_csv(_wcsv, index=False)
                print("The Locator: " + "; ".join(f"{k} {(o['where'].get(k) or {}).get('called_changes')} changes and {(o['where'].get(k) or {}).get('probable_variants')} probable genetic variants" for k in ("loss", "gain")), flush=True)
        except Exception as e: o["where"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
        try:   # edit 296: where it changed, by each instrument's own regions (copy timing, clock sites, islands)
            import stage_where_groups as _WG; print("The Locator by region: copy-timing domains, clock sites and islands against the law's expected point", flush=True)
            o["where_regions"] = _WG.read_all(C, _X3, phi=_phiL)
        except Exception as e: o["where_regions"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
        try:   # window wiring 2026-12-10 (the author's decision): coupling and run lengths by window against the law's independence at each CpG's own held error
            if getattr(a, "pat", None):
                import stage_where_shape as _WSH; print("The Locator by window: coupling and run lengths against independent sites at each CpG's own held error (atlas v3)", flush=True)
                o["where_shape"] = _WSH.read_all(op(a.pat), sh, A=__import__("stage_prefetch").get("where_shape", lambda: None), phi=_phiL)
            else: o["where_shape"] = dict(status="NOT_RUN", reason="needs --pat (the windows are read from molecules)")
        except Exception as e: o["where_shape"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
        try:   # Locator wiring 2026-12-10: each where reader labelled by its own Benjamini-Hochberg control (no allowance file)
            import stage_where_judge as _WJ; o["where_judged"] = _WJ.judge(o, (o.get("label_check") or {}).get("chain_cell"))
            print("Where it changed (each reader at its 5 % false discovery rate): " + (", ".join(o["where_judged"]["changed"]) or "no reader called a place"), flush=True)
        except Exception as e: o["where_judged"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    elif getattr(a, "no_locator", False): o["where"] = dict(status="NOT_RUN", reason="switched off (--no-locator)")
    # ===== ATLAS-LAYERS (wiring edit 2026-12-10, family: the atlas layers; register ### WIRE-ATLAS-LAYERS): one stage call, stage_atlas_layers.read =====
    # the maintenance error rate at the constitutively methylated background, each cell's identifiers stacked with brilliance weights, person covariance
    # and noise source, the sample's calls on the set-aside mask bits, and the laboratory-split map with the Locator's places; bundle key atlas_layers
    if _Ccpg is not None:
        try:
            import stage_atlas_layers as _AL
            print("The atlas layers: maintenance error rate at the constitutively methylated background, identifiers stacked with brilliance weights, person covariance, noise source, set-aside sites, laboratory-split map, library purity rule, loose and firm domains at l* = 1/e, bare runs", flush=True)
            o["atlas_layers"] = _AL.read(_Ccpg, shares=sh, where=o.get("where"), block=ref.get("block"), n_units=len(C["opp"]), set_aside=_sa, mols=_HM, conv=_conv_of(o))   # decision D8; A4: the counter's qualifying molecules
        except Exception as e: o["atlas_layers"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    else: o["atlas_layers"] = dict(status="NOT_RUN", reason="needs the sample's per-CpG counts (--pat)")
    # ===== end ATLAS-LAYERS =====
    # ===== BEGIN SPHERE-GLOBE WIRING (2026-12-10): the Globe on Atlas_IAMCell v3 pixels (stage_globe_v3); identify by the address =====
    if C is not None:
        try:
            import stage_globe_v3 as _GL
            print("The Globe: each pixel at its genome address against IAM's Law (changed pixels both ways, clustering, dispersion, spectrum, tilt, shape, entropy, territories)", flush=True)
            _phG = locals().get("_phiL")
            if _phG is None:
                try: import stage_deconv_tools as _DTG; _phG = _DTG.measure_phi(C)
                except Exception as _e: _phG = dict(phi=None, measured=False, note=f"not measured ({type(_e).__name__}: {_e})"[:200])
            _prG = None
            if getattr(a, "prior_pat", None) and _X3 is not None:   # two samples of one person (difference imaging), on the same pixels
                with (gzip.open(a.prior_pat, "rt") if a.prior_pat.endswith(".gz") else open(a.prior_pat)) as _fhG: _CbG = LS.to_units(LS.count_pat_cpg(_fhG, ref["n"]), umap)
                _prG = (_CbG, __import__("stage_deconv_tools").measure_phi(_CbG))
            _moG = getattr(a, "globe_blocks_out", None) or ((os.path.splitext(os.path.abspath(a.out))[0] + "_globe_v3.npz") if getattr(a, "out", None) else None)
            o["globe"] = _GL.read(C, _X3, umap, rec=rec, phi=_phG, prior=_prG, map_out=_moG) if _X3 is not None else dict(stage=_GL.STAGE, status="NOT_RUN", drawn=False, reason=str(rec.get("reason") or "the law's expected point was not built"))
        except Exception as _e: o["globe"] = dict(stage="The Globe on Atlas_IAMCell v3", status="ERROR", drawn=False, reason=f"{type(_e).__name__}: {_e}"[:200])
        _gone = _GL.retire_old(o, o["globe"]) if "_GL" in locals() else []   # nothing old: the readings this Globe replaces leave the output
        print(f"The Globe: {o['globe'].get('status')}; {len(_gone)} replaced readings on older atlases left the output", flush=True)
    # ===== END SPHERE-GLOBE WIRING =====
    U_ = rec.pop("_units", None)
    if getattr(a, "out", None) and Lay is not None and U_ is not None:   # edit 208: the Law Sphere page beside the report
        try:
            import globe_viewer as GV; rec["_units"] = U_; P_ = np.load(os.path.join(LS.REF_DIR, "positions.npz")); sp_ = LS.spec(rec, Lay, {"unit": P_["unit"], "X": P_["X"]}, os.path.basename(a.out).rsplit(".", 1)[0]); rec.pop("_units", None)
            hp = os.path.splitext(os.path.abspath(a.out))[0] + "_law_sphere.html"; open(hp, "w", encoding="utf-8").write(GV.page([GV.dedupe(sp_)], "IAM's Law Sphere", intro=sp_["about"])); rec["html"] = os.path.basename(hp)
        except Exception as e: rec.pop("_units", None); rec["html_error"] = f"{type(e).__name__}: {e}"[:200]
    if getattr(a, "law_counts_out", None): LS.save_counts(a.law_counts_out, C, ref, sh, rec.get("loose_share", cnt.get("loose_share")), sample=os.path.basename(a.pat)); rec["counts_file"] = os.path.basename(a.law_counts_out)
    if getattr(a, "law_sphere_out", None) and Lay is not None:
        np.savez_compressed(a.law_sphere_out, unit=(np.asarray(U_) if U_ is not None else ref["table"]["unit"].to_numpy()), **{k: np.asarray(v, "float32") for k, v in Lay.items()}); rec["layers_file"] = os.path.basename(a.law_sphere_out)
    return rec

def _genome_globe(a, cnt, sid):
    """--dev-genome-globe (DEV-IAMA-GLOBE-01, development, not commissioned): the whole genome from the --pat file's molecules, cut into regions
    of --genome-region CpGs on the autosomes (stage_q2_globe), each drawn on every pixel of its span: the sample against its own predicted held
    error (its loose share, the self-reference line), and, with --prior-pat, against an earlier reading. Layers: methylation level, held error
    and the change. Written under bundle development.genome_globe; with --explorer-spec, the globe for the site's Globe Explorer."""
    import gzip, stage_q2_globe as S, dev_stages as DV
    if not a.pat: return {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "needs --pat (the regions are counted from molecules)"}
    S.REGION = a.genome_region; op = (lambda f: gzip.open(f, "rt")) if a.pat.endswith(".gz") else (lambda f: open(f))
    print(f"Development: whole-genome globe, regions of {a.genome_region} CpGs", flush=True)
    R = __import__("stage_prefetch").get("globe", lambda: S.count_pat_regions(op(a.pat))) if S.REGION == __import__("stage_prefetch")._STATE.get("region_cpgs", S.REGION) else S.count_pat_regions(op(a.pat)); groups = []; rec = {"label": DV.DEV_LABEL, "status": "OK", "region_cpgs": a.genome_region, "loose_share": cnt.get("loose_share")}
    if cnt.get("loose_share") is not None:
        sp, r1 = S.self_globe(R, cnt["loose_share"], "self", f"{sid} against its own prediction"); groups += sp["groups"]; rec["self"] = r1
    try:   # edit 216: IAM-A C-Score (v2 definition) on the globe's regions, every sequenced file; edit 312 (F372): each held line counted once
        rec["iama_cscore"] = S.cscore_regions(dict(err=R["err1"], opp=R["opp1"], region=R.get("region")))
        rec["iama_cscore"]["counting"] = "each held molecule line once, both halves (its identical copies are one draw; edit 312)"
        _cw = S.cscore_regions(R); rec["iama_cscore"]["copy_weighted"] = {k: _cw.get(k) for k in ("C", "rho", "regions", "eps")}
    except Exception as e: rec["iama_cscore"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
    if a.prior_pat:
        Rb = S.count_pat_regions(op(a.prior_pat)); sp, r2 = S.pair_globe(R, Rb, "prior", f"{sid} against {a.prior_name}", a.prior_name)
        groups += sp["groups"]; rec["against_prior"] = dict(r2, prior=os.path.basename(a.prior_pat))
    if a.explorer_spec and groups:
        import globe_viewer as GV
        json.dump(GV.dedupe(dict(id=sid, name=f"{sid}: the whole genome, molecule by molecule (development)", groups=groups,
                                 about=S.ABOUT.replace("__R__", str(a.genome_region)).replace("__WHAT__", "The sample against its own prediction" + (f", and against {a.prior_name}." if a.prior_pat else ".")))),
                  open(a.explorer_spec, "w")); rec["explorer_spec"] = os.path.basename(a.explorer_spec)
    return rec


def _dev_run(a, o, beta, intake):
    """Development flags (doors/DEV_FLAGS_01.md): each writes bundle['development'][stage], labelled DEVELOPMENT - not commissioned.
    None of them changes the reading, the gauge or the tare."""
    flags = [k for k in ("selftare_ii", "direction", "trace", "foreign", "brightness", "nilc", "atlas_e", "percell_b", "sky") if getattr(a, "dev_" + k, False)]
    if a.dev_epic_v2: flags.append("epic_v2")
    if getattr(a, "dev_metaa_atlas", None): flags.append("metaa_atlas")
    if not flags: return
    import pandas as _pd, dev_stages as DV, traceback as _tb
    dev = o.setdefault("development", {"label": DV.DEV_LABEL, "flags": flags})
    if "epic_v2" in flags:
        if not (a.grn and a.red): dev["epic_v2"] = {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "needs an IDAT pair"}
        elif not a.sesame_rscript: dev["epic_v2"] = {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "--sesame-rscript not given"}
        else:
            try:
                import conductor_v3 as C3
                bv, meta = DV.epicv2_calibrate(a.grn, a.red, a.sesame_rscript)
                rd = C3.run_neutrophil(bv, specimen=a.specimen, ref_A=None, array_type=None)
                dev["epic_v2"] = {"label": DV.DEV_LABEL, "status": "OK", "calibrator": meta, "reading_cross_version": {k: rd.get(k) for k in ("composition", "met_a", "tare")},
                                  "note": "EPIC v2 betas (SeSAMe) read against the EPIC v1 floor and profiles at the shared sites; no EPIC v2 neutrophil floor exists; no gauge"}
                if beta is None: beta = bv
            except Exception as e:
                dev["epic_v2"] = {"label": DV.DEV_LABEL, "status": "ERROR", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    if beta is None:
        for k in flags:
            dev.setdefault(k, {"label": DV.DEV_LABEL, "status": "NOT_RUN", "reason": "no beta vector on this specimen"})
        return
    b = _pd.Series(beta, dtype="float64") if not isinstance(beta, _pd.Series) else beta
    b.index = b.index.astype(str); comp = o.get("composition") or {}; fr = comp.get("fractions"); sp = a.specimen
    # 2026-12-06 (test everything): on sequencing there is no array composition (Stage A), so direction, brightness and the per-cell B reading
    # skipped every sample ('no composition'). They now take the Deconvolver's own shares, mapped to the eight blood groups and renormalized over
    # the blood share, which is recorded (eosinophils and basophils: no column in the sequencing atlas, 0).
    if not fr and (o.get("cell_shares") or {}).get("cells"):
        _G8 = {"granulocytes": "NEU", "neutrophils": "NEU", "monocytes": "MONO", "colon macrophages": "MONO", "lung alveolar macrophages": "MONO",
               "lung interstitial macrophages": "MONO", "b cells": "B", "memory b cells": "B", "naive b cells": "B", "nk cells": "NK"}
        _f = {}
        for r in o["cell_shares"]["cells"]:
            c = str(r["cell"]).lower(); g = _G8.get(c) or ("CD4T" if "cd4" in c else "CD8T" if "cd8" in c else None)
            if g and r.get("share"): _f[g] = _f.get(g, 0.0) + float(r["share"])
        _bs = sum(_f.values())
        if _bs > 0:
            fr = {g: _f.get(g, 0.0) / _bs for g in DV.BLOOD8}
            comp = dict(comp, fractions=fr, source="the Deconvolver's shares (sequencing), mapped to eight blood groups and renormalized",
                        blood_share=round(_bs, 4), flag=("" if _bs >= 0.5 else "less than half the sample is blood cells: the blood-group expectation covers only that part"))
    st1 = (o.get("tare") or {}).get("selftare_ii") or {}
    calls = {"selftare_ii": lambda: DV._rec("selftare_ii", status=st1.get("status", "NOT_RUN"), A_selftared=(o.get("met_a") or {}).get("A"),
                                            **({k: v for k, v in st1.items() if k not in ("step", "status", "note")} if st1 else {"reason": "Stage T did not run on this specimen"}),
                                            note="no-op alias: self-tare II is Stage T step 1 since 2026-10-04 and already ran (tare.selftare_ii); "
                                                 "A_selftared repeats met_a.A; nothing is recomputed"),
             "direction": lambda: DV.direction_record(b, sp, comp),
             "trace": lambda: DV.trace_cell(b), "foreign": lambda: DV.foreign_cell(b), "brightness": lambda: DV.brightness(b, sp, comp),
             "nilc": lambda: DV.nilc_e(b, a.atlas_v2) if not (getattr(a, "_seqv", None) is not None or getattr(a, "pat", None) or getattr(a, "bam", None)) else DV._rec("nilc_e", status="NOT_RUN", reason="the array route's composition method (12 array-measured circulating columns); on sequencing the composition is the Deconvolver's (cell_shares), and the array atlas misreads sequenced blood (monocytes and NK as tissue)"),
             "atlas_e": lambda: DV.atlas_e(b, a.atlas_v2) if not (getattr(a, "_seqv", None) is not None or getattr(a, "pat", None) or getattr(a, "bam", None)) else DV._rec("atlas_e", status="NOT_RUN", reason="the array route's composition method; on sequencing the composition is the Deconvolver's (cell_shares)"),
             "percell_b": lambda: DV.percell_b(b, fr, a.atlas_v2),
             "sky": lambda: DV.sky(b, fr, a.atlas_v2) if a.atlas_v2 else DV.sky_in_mix(b, {r["cell"]: r["share"] for r in (o.get("cell_shares") or {}).get("cells") or []}, counts=getattr(a, "_seqc", None)),
             "metaa_atlas": lambda: _metaa_atlas(a, b)}
    for k in flags:
        if k == "epic_v2": continue
        try: dev[k] = calls[k]()
        except Exception as e: dev[k] = {"label": DV.DEV_LABEL, "status": "ERROR", "reason": f"{type(e).__name__}: {str(e)[:300]}", "tb": _tb.format_exc()[-600:]}



def _site_counts(pat):
    """Register T1 and C3 (PHY-093, PHY-094), in every sequencing reading: the held and absent sides counted by Stage Q2's own rules
    (count_pat_sites) at the islands territory (each library's own meter) and at the epiTOC2 clock CpGs with 25 CpGs either side.
    Recorded beside IAM-A; it never changes a reading. Returns {set: count} or {set: {"error": ...}}."""
    import gzip as _gz, pyarrow.parquet as _pqs, pandas as _pdc, stage_q2_selfref as _Q2s, stage_metaa_atlas as _SAi
    here = os.path.dirname(os.path.abspath(__file__))
    # decision D15 (2026-12-10): no older atlas key is read here; the clock CpGs come keyed by CpG number (stage_entropy_law.clock_cpgs)
    # ==== HELD-BARE-ENTROPY wiring (2026-12-10; begin): the islands meter (library false-call floor) on the islands unmethylated in every atlas v3
    # cell type (stage_entropy_law.never_marked_islands, the atlas's classes, CpG indices directly); was the older array-keyed islands territory.
    try:
        import numpy as _npm, stage_law_sphere as _LSm, stage_entropy_law as _SEm
        _Zm = _npm.load(os.path.join(_LSm.REF_DIR, "units.npz")); _nmm = _SEm.never_marked_islands(_Zm["isl_first"], _Zm["isl_last"])
        _isl = (_nmm["cpg"].tolist(), "CpG islands unmethylated in every atlas v3 cell type (stage_entropy_law.never_marked_islands): each library's own meter (register T1)") \
            if _nmm.get("status") == "OK" else ([], "not counted: " + str(_nmm.get("reason")))
    except Exception as _em: _isl = ([], f"not counted: {type(_em).__name__}: {str(_em)[:120]}")
    sets = {"islands": _isl,
            "epitoc2": __import__("stage_entropy_law").clock_cpgs()}   # decision D15: (CpG numbers, what), keyed by CpG number
    out = {}
    for name, (probes, what) in sets.items():
        try:
            if not probes: raise ValueError(what)
            idx = list(probes)   # decision D15: both sets come as CpG numbers
    # ==== HELD-BARE-ENTROPY wiring (end) ====
            if name == "epitoc2": idx = sorted({i + d for i in idx for d in range(-25, 26) if i + d >= 1})
            with (_gz.open if str(pat).endswith(".gz") else open)(pat, "rt") as fh: c = _Q2s.count_pat_sites(fh, idx)
            out[name] = dict(sites=what, n_probes=len(probes), n_with_cpg_index=len(idx), **c)
        except Exception as e:
            out[name] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
    try:   # 2026-11-18 (register A8L2): held error by replication-timing third (Runtime Matrices/Replication_Timing), beside IAM-A
        _st, _lb, _cuts = _Q2s.timing_runs()
        with (_gz.open if str(pat).endswith(".gz") else open)(pat, "rt") as fh: _tc = _Q2s.count_pat_timing(fh, _st, _lb)
        out["timing"] = dict(sites="replication-timing thirds of each molecule's first CpG (15 ENCODE UW Repli-seq tracks; register A8L2)", cuts=_cuts, **_tc)
    except Exception as e:
        out["timing"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
    try:   # 2026-11-18 (register A8, A8L2T EXPLORATION): the same counts by each family's own timing lines (blood, endothelial, epithelial)
        _D = os.path.join(os.path.dirname(os.path.abspath(_Q2s.__file__)), "Runtime Matrices", "Replication_Timing")
        _sets = {}
        for _f in ("blood", "endothelial", "epithelial"):
            _a, _b2, _c = _Q2s.timing_runs(os.path.join(_D, f"hg19_cpg_timing_thirds_{_f}_v1.npz")); _sets[_f] = (_a, _b2)
        with (_gz.open if str(pat).endswith(".gz") else open)(pat, "rt") as fh: out["timing_by_family"] = _Q2s.count_pat_timing_sets(fh, _sets)
    except Exception as e:
        out["timing_by_family"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
    return out

def _lab_sites(a):
    """Edit 246: the meter and clock counts, counted once (before the Deconvolver when the laboratory correction ran) and reused here, with the
    clock's gain rate also on the atlas's conversion scale (stage_conv_corr.to_ref)."""
    sc = getattr(a, "_site_counts", None) or __import__("stage_prefetch").get("site_counts", lambda: _site_counts(a.pat))
    try:
        import stage_conv_corr as _CC; ref = _CC.load_ref(); q_s, _, _ = _CC.meter(sc)
        e = sc.get("epitoc2")
        if isinstance(e, dict) and e.get("gain_err") is not None and q_s is not None and not getattr(a, "no_lab_correction", False):
            e["gain_err_on_atlas_scale"] = round(_CC.to_ref(e["gain_err"], q_s, _CC.Q_REF_CONVERSION), 6)
    except Exception as _e:
        sc["lab_correction_error"] = f"{type(_e).__name__}: {str(_e)[:160]}"
    return sc


def main():
    ap=argparse.ArgumentParser(description="IDAT pair or beta table -> MethylPhys report")
    ap.add_argument("--grn", help="the array's green-channel raw file (IDAT, .gz allowed), given with --red: Illumina EPIC v1, EPIC v2 or 450K, read from the file's header"); ap.add_argument("--red", help="the array's red-channel raw file (IDAT, .gz allowed), given with --grn"); ap.add_argument("--betas", help="a table of methylation values per array site (CSV: site id, value) read as an array sample; the Deconvolver and every array reading run on it")
    ap.add_argument("--age", type=float, help="declared age in years, optional; recorded, read by no stage")
    ap.add_argument("--specimen", default="whole blood", help="what the sample is (whole blood, buffy coat, plasma, serum, tissue, sorted cells, ...); picks the route only, never the cell: the Deconvolver decides what is in it")
    ap.add_argument("--dev-seq-values", default=None, type=int, metavar="MIN_CALLS",
                    help="DEVELOPMENT (to-do step 40): with --pat, also make a value at each IAM-Atlas v2.1 site from the molecules (methylated calls over "
                         "calls, sites with at least MIN_CALLS calls; chain/stage_seq_values.py), so the IAM-Deconvolver, Met-A for each cell, Met-A against "
                         "the atlas and the globe read the same sequencing run IAM-A reads. The commissioned array readings (Met-A on neutrophils, the C-Score) "
                         "are not applied to sequencing values; every reading is flagged")
    ap.add_argument("--dev-thin", default=None, type=float, metavar="FRACTION",
                    help="TESTS ONLY (step 40): read a seeded thinned copy of --pat, each molecule kept with this probability (stage_seq_values.thin_pat), "
                         "so a deep sample stands in for a shallow one; IAM-A and the sequencing values both read the thinned copy; recorded and bannered")
    ap.add_argument("--cell-panel", default=None, metavar="PANEL",   # 2026-11-09: None = the default chain's choice (every atlas cell; with --commissioned-only, the six blood cells)
                    help="the cells the Deconvolver splits the sample into: 'atlas' (every cell type of the reference atlas: Atlas_IAMCell v3 for sequencing, IAM-Atlas v2.1 for arrays) or 'blood' (the six blood cells)")
    ap.add_argument("--build-construction", default=None, choices=("v1", "v5"), help="with --build info-sphere: the construction used")
    ap.add_argument("--build-mix", default=None, metavar="TISSUE:SHARE,...", help="with --build constructed-draw: atlas tissues added and their shares (test material only)")
    ap.add_argument("--build-depth", default=None, metavar="BUFFY,PLASMA", help="with --build constructed-draw: reads per site in each half")
    ap.add_argument("--dev-count-only", action="store_true",
                    help="DEVELOPMENT (to-do 14): with --pat, record Stage Q2's count (held error and opportunities) even where Stage Q0 refuses an IAM-A reading, flagged; for tests on samples without a healthy reference (cell lines, mouse)")
    ap.add_argument("--dev-count-genome", default="hg19", choices=("hg19", "mm10"), help="--dev-count-only: the genome the .pat was made on (recorded)")
    ap.add_argument("--dev-tiles", default="table", choices=["table", "dictionary"], help="DEVELOPMENT (plan 14.9): Stage Q2's tiles from the commissioned table (default) or from the genome dictionary's chromosome ranges")
    ap.add_argument("--dev-count-tiles", default=None, metavar="OUT.csv[.gz]", help="DEVELOPMENT (DEV-ERASE-01 graded maintenance test, 2026-10-25): with --dev-count-only, also write the held error tile by tile (2,000 consecutive CpGs per tile, two independent halves of the molecules)")
    ap.add_argument("--dev-count-sites", default=None, metavar="CELL", help="a comma list counts each set from the same file (2026-11-16, e.g. islands,epitoc2: the clock and its islands meter in one reading); DEVELOPMENT (DEV-METAA-HEALTHY-01 step 3 version 2): with --dev-count-only, also count the held error only at Met-A's commissioned identity sites of CELL (e.g. neutrophils), by Stage Q2's own rules (stage_q2_selfref.count_pat_sites); CELL = islands (2026-11-15, register T1): the islands territory, both the loss and the stray-mark side; CELL = epitoc2 (register C3): the mitotic clock's 163 CpGs and 25 CpGs either side")
    ap.add_argument("--dev-metaa-specific", default=None, metavar="DELTA[,DELTA]",
                    help="DEVELOPMENT (39.9): also read Met-A for each cell on sites held by that cell and differing by at least DELTA from every other cell of the panel")
    ap.add_argument("--dev-seq-beta", default=None, metavar="FILE.beta[.gz]",
                    help="DEVELOPMENT (40.10): read a .beta file of per-CpG counts (hg19 CpG numbering) as values at IAM-Atlas v2.1's sites; "
                         "every reader but IAM-A (no molecules); with --dev-seq-values N, sites with fewer than N reads have no value; "
                         "or CALL.bw,COV.bw, a GRCh38 bigWig pair of per-CpG levels and coverage (2026-10-24)")
    ap.add_argument("--dev-metaa-allsites", action="store_true",
                    help="DEVELOPMENT (2026-10-22): also read Met-A for each cell over every atlas site, each weighted by the shift a loss of that cell would make "
                         "(stage_metaa_atlas.read_in_mix_allsites), recorded beside the identity-site reading")
    ap.add_argument("--dev-territories", action="store_true", default=True, help="DEVELOPMENT (plan 48): disorder at cancer's own territories (islands unmarked in every cell type; loosely held domains), against the atlas in the sample's mix. On by default since 2026-10-23 (author: 'wire in the territories score')")
    ap.add_argument("--dev-ruler", action="store_true", help="DEVELOPMENT (plan 0.2): put the array on IAM-Atlas v2.1's scale (stage_t_selftare.ruler_map) before the whole-sample Met-A and the territories. Off until the many-level ruler passes (the two-anchor line overcorrects: healthy 1.113 untared, 0.938 on it)")
    ap.add_argument("--no-territories", dest="dev_territories", action="store_false", help="skip the territory readings")
    ap.add_argument("--dev-plant-territory", default=None, metavar="islands|domains:FRACTION:SIZE", help="TESTS ONLY: a constructed gain at islands or loss in domains, planted by the chain")
    ap.add_argument("--dev-plant", default=None, metavar="CELL:LOSS[:all|runs]",
                    help="TESTS ONLY (2026-10-22, author: tests run through the chain): plant a CONSTRUCTED loss of CELL's pattern (an IAM-Atlas v2.1 cell) in this "
                         "array's values after Stage 1, before every reading, by stage_metaa_atlas.plant; in whole blood the loss is scaled by CELL's share as the "
                         "IAM-Deconvolver reads it on the unplanted values. Every report and bundle says PLANTED; the bundle records the plant (key 'planted')")
    ap.add_argument("--banner", default=None, help="a statement printed at the top of the report and both PDFs (for example that a change was planted into the sample for a test)")
    ap.add_argument("--out", default="methylphys_report.html", help="the report (HTML) to write; the researcher and plain PDFs are written beside it"); ap.add_argument("--id", default=None, help="the sample's name in the report and bundle")
    ap.add_argument("--bundle", help="where to write the bundle (JSON): every stage's output")
    ap.add_argument("--covariate", action="append", default=[], metavar="KEY=VALUE",
                    help="a phenotype or covariate recorded with this run, repeatable (for example --covariate cohort=X); recorded, read by no stage")
    ap.add_argument("--covariates", help="a JSON object of covariates, merged with any --covariate")
    ap.add_argument("--no-bundle", action="store_true", help="do not write the bundle beside the report (it is written by default)")
    ap.add_argument("--ledger", default=None, help="append one row per run to this JSONL ledger (default: evidence_ledger.jsonl beside the report)")
    ap.add_argument("--sex", default=None, help="declared sex (F or M), optional; when given it is compared with the sample's own sex chromosomes, otherwise the sample's sex is recorded")
    ap.add_argument("--patient-id", default=None, help="an already-hashed identifier of the person; a cleartext one is hashed here")
    ap.add_argument("--array-type", default=None, choices=("HM450K", "EPIC_v1", "EPIC_v2"), help="the declared array type (EPIC_v1, EPIC_v2, HM450); omit to take it from the IDAT header")
    ap.add_argument("--intake-log", default=None, help="append intake and integrity records here")
    ap.add_argument("--manifest-dir", default=None, help="write the immutable per-sample manifest here")
    ap.add_argument("--no-intake", action="store_true", help="skip Stage 0 (recorded in the report as skipped)")
    ap.add_argument("--engine", default="v3", choices=("v3",), help="kept so recorded commands still run")
    ap.add_argument("--slide-ref-A", "--ref-A", dest="slide_ref_A", default=None, help="same-run control values to tare against: the field's comparison; IAM's gauge needs no controls")
    ap.add_argument("--slide-ref-table", "--ref-table", dest="slide_ref_table", default=None, help="same-run control samples to tare against: the field's comparison; IAM's gauge needs no controls")
    ap.add_argument("--bam", default=None, help="an aligned bisulfite or enzymatic sequencing BAM (bwa-meth or Bismark), given with --ref-fasta; the chain counts the molecules itself")
    ap.add_argument("--ref-fasta", default=None, help="the indexed reference FASTA the --bam was aligned to")
    ap.add_argument("--assembly", default="hg19", choices=("hg19", "hg38", "mm10"), help="the genome build of --bam (hg19; mm10 is read for counts only)")
    ap.add_argument("--workers", type=int, default=4, help="processes used to count --bam")
    ap.add_argument("--lambda-bam", default=None, help="the same reads aligned to the lambda spike-in genome alone, for the conversion meter on lambda")
    ap.add_argument("--lambda-fasta", default=None, help="the lambda genome FASTA (NC_001416.1) for --lambda-bam")
    # ===== BEGIN FRAGMENT FAMILY ARGUMENT (wiring 2026-12-10; stage_fragments) =====
    ap.add_argument("--coverage", default=None, help="a per-CpG methylation file: Bismark coverage (.cov), a CpG table (chrom, position, methylated, all reads) or a bedGraph of levels")
    ap.add_argument("--coverage-format", default="auto", choices=["auto", "bismark-cov", "cpg-table", "level-bedgraph"], help="the --coverage file's format: auto (read from its first line), bismark-cov, cpg-table or level-bedgraph")
    ap.add_argument("--genome", default="hg19", choices=["hg19", "hg38"], help="the genome build of --coverage positions: hg19, or hg38 (moved to hg19 with the UCSC chain)")
    ap.add_argument("--cpg-bed", default=os.environ.get("IAM_CPG_BED"), help="the hg19 CpG dictionary (CpG.bed.gz of the aligner index release hg19-bwameth-index-v1); needed with --coverage (or IAM_CPG_BED)")
    ap.add_argument("--fragment-bam", default=None, help="an aligned paired-end BAM of the same library as --pat, read only for fragment ends and lengths (size profile, nucleosome footprint, positioning sharpness, and their check against the Deconvolver's shares); with --bam that same file is read")
    # ===== END FRAGMENT FAMILY ARGUMENT =====
    ap.add_argument("--seq-chemistry", default="whole-genome bisulfite", help="the chemistry of the sequencing input (bisulfite or enzymatic conversion)")
    ap.add_argument("--dev-iama-position", action="store_true", help="development: read --pat with the retired position reading (Stage Q) instead of the commissioned self-reference (Stage Q2)")
    ap.add_argument("--geo-pat", default=None, metavar="GSM", help="a GEO sample accession (GSM...) whose molecule file is fetched and read as --pat")
    ap.add_argument("--prior-geo-pat", default=None, metavar="GSM", help="the same as --prior-pat, fetched from GEO")
    ap.add_argument("--geo-dir", default=None, help="where --geo-pat files are written (default: a temporary folder)")
    ap.add_argument("--pat", default=None, help="a molecule file of a bisulfite or enzymatic sequencing library (wgbstools .pat or .pat.gz, hg19 CpG numbering): every molecule with its CpG pattern")
    ap.add_argument("--dev-allow-partial-genome", action="store_true", help="development: skip the genome-coverage intake check (a synthetic that reads part of a genome on purpose); every reading is flagged")
    ap.add_argument("--dev-v21-cells", default=None, metavar="CELLS", help="DEVELOPMENT (edit 268): on sequencing, read these cells (comma-separated; underscores for spaces) on IAM-Atlas v2.1 in sequencing units even where the IAM Sequencing Atlas holds them: the agreement test before the v2.1 fallback is trusted")
    ap.add_argument("--dev-allow-partial-atlas", action="store_true", help="DEVELOPMENT: read a sequenced sample on a partial Atlas_IAMCell v3 copy (planted checks on part of the genome only); the bundle records it")
    ap.add_argument("--dev-v21-presence", action="store_true", help="DEVELOPMENT (edit 280): on sequencing, also read which cells are present against IAM-Atlas v2.1 and let cells only v2.1 holds take v2.1 levels. Off by default: on sequenced samples v2.1 misreads blood (presence test, finding and is not a healthy ruler (agreement test, F301); the IAM Sequencing Atlas is the only reference")
    ap.add_argument("--dev-v21-conv", default=None, choices=("linear", "bounded", "none"), help="DEVELOPMENT (edit 269): how an IAM-Atlas v2.1 level is put in sequencing units for Met-A and the readings built on it: linear (default), bounded (the adopted transfer) or none")
    ap.add_argument("--alignment-qc", default=None, help="a JSON from the alignment step with its conversion rate and duplicate fraction, read by intake")
    ap.add_argument("--iama-ref-table", default=None, help="same-run control samples to tare the maintenance reading against: the field's comparison")
    ap.add_argument("--site-table", default=None, help="the retired per-site table route of the earlier chain")
    ap.add_argument("--seq-pipeline", default=None, help="the pipeline that produced --site-table")
    ap.add_argument("--seq-cell", default=None, help="the cell type of a sorted or isolated sequenced sample, when known; otherwise the Deconvolver's main cell is used, never the specimen's words")
    ap.add_argument("--prior-betas", default=None, help="the values of an earlier array of the same person (as written by --save-betas), given with --prior-bundle, for the difference map")
    ap.add_argument("--prior-bundle", default=None, help="the bundle of that earlier sample; the difference is refused unless both carry the same identifier hash, array type and pipeline")
    ap.add_argument("--save-betas", default=None, help="also write the sample's calibrated array values (after the detection mask) as cpg_id,beta (.parquet or .csv)")
    ap.add_argument("--dev-selftare-ii", action="store_true", help="no-op alias, kept so recorded commands still run: self-tare II (DEV-SELFTARE-02) is Stage T step 1 since 2026-10-04 "
                    "and always runs (bundle tare.selftare_ii); the flag only copies that record to bundle['development']['selftare_ii'] and changes nothing else")
    for f, h in (("direction", "DEV-DIRECTION-02 signed move at the identity sites"),
                 ("trace", "DEV-TOOLKIT-ADDED-02 3b trace cell (isolated neutrophils)"), ("foreign", "DEV-TOOLKIT-ADDED-02 3c foreign cell (whole blood)"),
                 ("brightness", "DEV-TOOLKIT-ADDED-02 11b interval on Met-A"), ("nilc", "stage 4 array composition, constrained ILC in site space (needs --atlas-v2; decision T33)"), ("atlas-e", "stage 3 atlas_e (needs --atlas-v2)"),
                 ("percell-b", "stage 5 B cells, development floor (needs --atlas-v2)"), ("sky", "stages 11-12 sky with the block-shuffle null (needs --atlas-v2, healpy)"),
                 ("epic-v2", "DEV-EPIC-V2-01: read an EPIC v2 IDAT pair through SeSAMe (needs --sesame-rscript)")):
        ap.add_argument(f"--dev-{f}", action="store_true", help=f"DEVELOPMENT - not commissioned: {h}; written under bundle['development'], not part of the reading")
    ap.add_argument("--build", default=None, choices=("law-sphere-sweep", "law-sphere-fit", "ref-compare", "info-sphere", "info-globe", "provisional", "explorer-purified", "explorer-noise", "atlas-sphere", "atlas-masks", "constructed-draw", "seq-atlas", "seq-lift", "seq-compare", "seq-held", "seq-metaa-ref", "seq-floor", "seq-floor-position", "seq-pat-lbeta", "seq-pair", "seq-deconv-ref", "seq-array-cols", "seq-metaa-counts", "seq-noise-identity", "seq-beta-vs-pat", "seq-table", "seq-metaa-donors", "seq-metaa-inner", "seq-terr-halves", "seq-sphere-cols", "seq-atlas-sphere", "seq-noise-cols", "seq-noise-sphere", "seq-wg-sphere", "seq-wg-layers", "seq-noise-null", "seq-noise-minkowski", "seq-input-floors", "seq-merge-pieces", "seq-domain-disorder", "seq-bridge", "seq-noise-spectrum"),
                    help="build a reference or a reference picture instead of reading a sample (see the --build-* options)")
    ap.add_argument("--build-about", default=None, help="with --build info-globe: the explanation beside the picture")
    ap.add_argument("--build-input", default=None, help="with --build: the input file (a level matrix for info-sphere; a per-CpG table for seq-table)")
    ap.add_argument("--build-groups", default=None, help="with --build info-sphere: JSON {name: [site ids]} of site groups")
    ap.add_argument("--build-random", type=int, default=500, help="with --build info-sphere: random groups per named group (default 500)")
    ap.add_argument("--build-out", default=None, help="with --build: where the built file is written")
    ap.add_argument("--dev-provisional", default=None, metavar="CELL[,CELL]", help="DEVELOPMENT (plan 40.18): with the full atlas panel, a second deconvolution with provisional columns (stage_provisional) beside IAM-Atlas v2.1, recorded as cell_shares_provisional and flagged; the atlas's own shares are unchanged")
    ap.add_argument("--build-samples", default=None, help="with --build: the samples list or the table's FORMAT:GENOME:CPG_BED")
    ap.add_argument("--build-cell", default=None, help="with --build: the cell's name")
    ap.add_argument("--build-block", default=None, metavar="START:END", help="with --build seq-atlas: the block of hg19 CpGs, 0-based, end excluded")
    ap.add_argument("--explorer-spec", default=None, help="also write the report globe's layers as a Globe Explorer spec (JSON)")
    ap.add_argument("--dev-law-sphere", action="store_true", help="DEVELOPMENT (DEV-SPHERE-01, edit 205): with --pat, IAM's Law Sphere: each sequencing-sphere unit from the sample's molecules against the law's expected point (14 layers); on in the full chain")
    ap.add_argument("--no-floor-class", action="store_true", help="read the islands without the islands floor route")
    ap.add_argument("--no-prefetch", action="store_true", help="run each molecule pass on its own, one after another, instead of side by side (results are identical; uses less memory)")
    ap.add_argument("--no-locator", action="store_true", help="skip the Locator (where the sample changed, place by place)")
    ap.add_argument("--no-lab-correction", action="store_true", help="read without the laboratory correction")
    ap.add_argument("--globe-blocks-out", default=None, metavar="OUT.npz", help="save the Globe's score per block of 10 neighboring sites (kept for pooling across samples)")
    ap.add_argument("--q2-counts-out", default=None, metavar="OUT.json.gz", help="save the maintenance counter's raw tallies, stamped with the counter's fingerprint (kept for re-reading without the molecules)")
    ap.add_argument("--q2-positions", default=None, metavar="POS.npz", help="the hg19 CpG positions file (hg19_cpg_positions.npz; or IAM_Q2_POSITIONS): the counter also tallies the maintenance error by CpG density")
    ap.add_argument("--law-counts-out", default=None, metavar="OUT.npz", help="save the sample's per-unit molecule counts and its shares (what --build law-sphere-sweep and law-sphere-fit read)")
    ap.add_argument("--law-counts", default=None, metavar="FILE.npz", help="with --build law-sphere-sweep or law-sphere-fit: the run's saved counts (its shares), with --pat")
    ap.add_argument("--law-vary", default=None, metavar="KEY=LO:HI:N", help="with --build law-sphere-sweep or law-sphere-fit: the run-time input varied and its range, KEY=LO:HI:N")
    ap.add_argument("--law-vary-cell", default=None, metavar="CELL", help="with --law-vary share=LO:HI:N: the cell whose share is varied")
    ap.add_argument("--law-sphere-out", default=None, metavar="OUT.npz", help="save the Law Sphere's per-unit layers")
    ap.add_argument("--dev-genome-globe", action="store_true", help="DEVELOPMENT - not commissioned (DEV-IAMA-GLOBE-01): with --pat, the whole-genome globe "
                    "(methylation level, held error and the change against the sample's own prediction; with --prior-pat, against an earlier reading too)")
    ap.add_argument("--prior-pat", default=None, help="a molecule file of an earlier sample of the same person or specimen, for the genome globe's comparison")
    ap.add_argument("--prior-name", default="the earlier reading", help="what the earlier file is, as the globe names it")
    ap.add_argument("--genome-region", type=int, default=1000, help="with the genome globe: CpGs per region (default 1000)")
    ap.add_argument("--dev-info-sphere", action="store_true", default=True, help="DEVELOPMENT - not commissioned (DEV-SPHERE-01): the sample's change on the information sphere (page OUT_info_sphere.html; needs the layout from --build info-globe). On by default since 2026-10-23 (author: 'it still gets created by the chain and we learn each time it does')")
    ap.add_argument("--dev-globe-v21", action="store_true", help="DEVELOPMENT (plan 35.30): draw a sequenced sample's globe and information sphere against IAM-Atlas v2.1 instead of the IAM Sequencing Atlas (for comparison)")
    ap.add_argument("--no-info-sphere", dest="dev_info_sphere", action="store_false", help="skip the information sphere")
    ap.add_argument("--dev-metaa-curve", action="store_true", help="DEVELOPMENT (plan 14.14, 2026-10-25): with --dev-metaa-atlas CELL, read Met-A with the atlas as the ruler on the array's own response curve (stage_metaa_atlas.read_on_curve) instead of the same-run tare")
    ap.add_argument("--dev-metaa-atlas", default=None, metavar="CELL",
                    help="DEVELOPMENT - not commissioned (DEV-METAA-ATLAS-01, 2026-10-22): Met-A of an isolated CELL (an IAM-Atlas v2.1 cell name, e.g. monocytes) "
                         "against that cell in IAM-Atlas v2.1, read on the self-tared values (Stage T step 1, the same map the commissioned Met-A reads); "
                         "written under bundle['development']['metaa_atlas'], not part of the reading")
    ap.add_argument("--metaa-atlas-ref-A", default=None, help="control values to tare an array reading against: the field's comparison")
    ap.add_argument("--dev-seq-ref", default=None, metavar="auto|FILE", help="DEVELOPMENT (plan 35.30): with --dev-metaa-atlas on sequencing values, the healthy levels "
                    "from the IAM Sequencing Atlas's Met-A reference (auto: Runtime Matrices/Seq_Atlas/metaa_seq_reference_v1.parquet) instead of IAM-Atlas v2.1")
    ap.add_argument("--dev-deconv-ref", default=None, metavar="PARQUET", help="DEVELOPMENT, diagnosis only: read a sequenced sample's cell shares against this Deconvolver reference instead of the committed one (e.g. one built with --build-with-mk); flagged in the bundle")
    ap.add_argument("--build-with-mk", action="store_true", help="with --build seq-deconv-ref: keep the megakaryocyte column")
    ap.add_argument("--dev-deconv-drop", default=None, metavar="CELL,...", help="DEVELOPMENT, diagnosis only: hold these cells out of the Deconvolver's "
                    "sequencing reference (the IAM Sequencing Atlas), so their share goes to the cells that remain; flagged in the bundle")
    ap.add_argument("--dev-shares", default=None, metavar="CELL:SHARE,...", help="DEVELOPMENT, diagnosis only: read every share-based reading against these "
                    "declared shares instead of the Deconvolver's (which are kept under cell_shares_read)")
    ap.add_argument("--dev-seq-level", default=None, choices=("pooled", "median", "donors"), help="DEVELOPMENT: on sequencing, the healthy level the "
                    "expectation uses: pooled (methylated over all reads of the cell's donors; the default) or median (of the donors' own levels; the earlier rule)")
    ap.add_argument("--dev-seq-donors", default=None, help="DEVELOPMENT: a per-donor counts file in the committed format (cell, probe, cpg, gsm, half, m, n), for synthetics")
    ap.add_argument("--dev-terr-sites", action="store_true", help="DEVELOPMENT: write each territory set's per-site table beside the bundle (NAME_terr_sites_islands.csv.gz, NAME_terr_sites_domains.csv.gz)")
    ap.add_argument("--dev-whole-sites", action="store_true", help="DEVELOPMENT: write Met-A for the whole sample's per-site table (level, "
                    "expectation, reads, weight, disorder, territory) beside the bundle (NAME_whole_sites.csv.gz)")
    ap.add_argument("--dev-metaa-sites", action="store_true", help="DEVELOPMENT: with Met-A on sequencing, write every identity site's reads, levels and "
                    "measured and expected disorder beside the bundle (NAME_metaa_sites.csv.gz), for site-by-site diagnosis")
    ap.add_argument("--dev-seq-counted-mix", action="store_true", help="DEVELOPMENT (edit 226): Met-A whole and in the mix, and the territories, with the expectation from the reference's own reads at a common depth (counted_mix); on with --dev-seq-half-cols")
    ap.add_argument("--dev-seq-half-cols", default=None, metavar="DIR", help="DEVELOPMENT (edit 222): a folder with array_sites_halfA/B; with --dev-seq-ref-half every in-mix reading (Met-A whole and in the mix, territories, C-Score) is read against that donor half only")
    ap.add_argument("--dev-seq-ref-half", default=None, choices=("A", "B"), help="with --dev-seq-ref: that sealed donor half only (for a sample of the other half)")
    ap.add_argument("--build-name", default=None, help="the atlas's name on a picture built from --build-input")
    ap.add_argument("--dev-terr-counted", action="store_true", help="DEVELOPMENT: on sequencing, the islands' expectation from the reference's own reads in the sample's mix (expected_H_mix_counts), against --dev-seq-ref-half's donors when given")
    ap.add_argument("--dev-seq-copies", action="store_true", help="DEVELOPMENT: on sequencing, count the sample's calls as copies of fewer molecules, by its own copy distribution measured at the library-floor sites (linear-amplification libraries; DEV-ONE-DRAW-01)")
    ap.add_argument("--dev-line-wide", action="store_true", help="DEVELOPMENT (2026-11-08, DEV-METAA-HEALTHY-01): the array's line measured on every site this sample's own mix holds firmly (below 0.05 or above 0.95), the identity sites of the cells found set aside, instead of only the ruler's anchors")
    ap.add_argument("--dev-seq-variant-mask", action="store_true", help="DEVELOPMENT (edit 289): IAM-A's held errors and chances leave out CpGs that are common single-base variants (dbSNP 151 common, Runtime Matrices/Variant_Mask); a sample and its healthy line read alike")
    ap.add_argument("--dev-seq-spread", action="store_true", help="DEVELOPMENT (2026-11-27, edit 286): on sequencing, expectations beta-binomial with the atlas's person-to-person spread in the sample's shares, in place of the copy correction, for whole-sample Met-A, the territories and Met-A in the mix")
    ap.add_argument("--dev-line-censored", action="store_true", help="DEVELOPMENT (2026-11-07, DEV-METAA-HEALTHY-01): the array's line at the anchor sites measured with readings at exactly 0 or 1 counted as censored")
    ap.add_argument("--dev-floor-class", action="store_true", help="DEVELOPMENT (2026-11-07): the islands read with the sample's and the reference's floors each counted at the islands read, where the sample's own mix expects them unmarked, both at the higher (stage_metaa_atlas.FLOOR_CLASS)")
    ap.add_argument("--dev-floor-equal", action="store_true", help="DEVELOPMENT: read a sequenced sample and its reference at a common library floor (the higher of the two)")
    ap.add_argument("--dev-library-floor", action="store_true", help="DEVELOPMENT (decision D14, off the button): the library floor (A07) and its sample floor, until rebased on the law's stray level")
    ap.add_argument("--dev-old-readings", action="store_true", help="DEVELOPMENT (decision D18, off the button): the retired atlas-in-mix entropy ratio and clustering readings, their skies and the older globe, for comparison only")
    ap.add_argument("--dev-input-floors", default=None, help="DEVELOPMENT: an atlas input floors file in the committed format (gsm, cell, half, floor, calls), for synthetics")
    ap.add_argument("--dev-terr-counts", default=None, help="DEVELOPMENT: a per-half island counts file in the committed format (cell, probe, mA, nA, mB, nB), for synthetics")
    ap.add_argument("--dev-pred-raw", action="store_true", help="development (2026-11-07): the healthy prediction of an array on its own values, not on the atlas ruler's")
    ap.add_argument("--dev-curve-cal", action="store_true", help="DEVELOPMENT (2026-11-08, DEV-METAA-HEALTHY-01): arrays only; each probe design's response curve measured on this array's own calibrators (sites where every cell found holds the same atlas level, never islands or domains) and mapped onto IAM-Atlas v2.1 before the cell shares (stage_t_selftare.curve_cal)")
    ap.add_argument("--commissioned-only", action="store_true", help="read only the instruments commissioned on the earlier chain")
    ap.add_argument("--dev-plant-ends", default=None, metavar="END_CT,END_TC,ALL_CT", help="TESTS ONLY (2026-11-10, the self-calibration synthetic): on a .pat input, at each molecule's outermost call a C read T with probability END_CT and a T read C with END_TC, and at every call a C read T with ALL_CT (stage_seq_values.plant_ends); a PLANTED banner")
    ap.add_argument("--dev-seq-self-cal-mix", action="store_true", help="DEVELOPMENT (2026-11-10, with --dev-seq-self-cal): Met-A's expectation is every found cell's IAM Sequencing Atlas inner level mixed in this sample's shares, with this library's measured molecule-end error flipping calls in proportion to each state's share at each site (stage_metaa_atlas.mix_forward); every read records A_mix_forward beside the other forms")
    ap.add_argument("--dev-seq-self-cal-disorder", action="store_true", help="DEVELOPMENT (2026-11-10, with --dev-seq-self-cal): Met-A as the observed disorder minus the disorder this library's measured molecule-end error adds (in expectation under counting), against the IAM Sequencing Atlas's inner level; every read records A_disorder_side beside the other forms")
    ap.add_argument("--dev-seq-self-cal-dump", default=None, help="DEVELOPMENT (2026-11-12, with --dev-seq-self-cal): write each read cell's per-site self-calibration inputs (reads, end reads, end and all marked calls, the measured level, the atlas's inner and published levels mixed in the sample's shares) to PREFIX_<cell>.csv.gz, for diagnosis; changes no reading")
    ap.add_argument("--dev-seq-self-cal-own", action="store_true", help="DEVELOPMENT (2026-11-12, with --dev-seq-self-cal): the sixth form; the disorder the library's molecule-end error adds, computed at the library's own level at each of the cell's identity sites, the end error measured at those sites by mixed atlas level (stage_metaa_atlas.own_level_added), taken out of the observed disorder; every read records A_own_level beside the other forms")
    ap.add_argument("--dev-seq-self-cal-agree", action="store_true", help="DEVELOPMENT (2026-11-11, with --dev-seq-self-cal): the fifth form; the library's two molecule-end error rates measured where every found cell agrees (all at most 0.1 or all at least 0.9 on IAM-Atlas v2.1; stage_metaa_atlas.agree_rates), put into the mixed forward model (mix_forward); every read records A_agree beside the other forms")
    ap.add_argument("--dev-seq-end-cal", action="store_true", help="DEVELOPMENT (2026-11-12, with --dev-seq-self-cal; the self-calibration's eighth form): before the cell shares, a first Deconvolver pass finds the cells, the library's two molecule-end error rates are measured where those cells agree on the atlas (agree_rates), every site's level is corrected for them (end_corrected_levels), and the shares and every reading then use the corrected levels")
    ap.add_argument("--dev-seq-self-cal-reach", type=int, default=None, metavar="N", help="DEVELOPMENT (2026-11-12, with --dev-seq-self-cal; the seventh form): Met-A read on the library's calls past each side's reach (marked side: past the last call; unmarked side: past the last N calls), against the IAM Sequencing Atlas's level past the same reach (its inner references at one and N calls); nothing corrected; every read records A_reach beside the other forms")
    ap.add_argument("--dev-seq-self-cal-data", action="store_true", help="DEVELOPMENT (2026-11-10, with --dev-seq-self-cal): Met-A read on this library's own calls with its measured molecule-end error taken out, against the IAM Sequencing Atlas's inner level (stage_metaa_atlas.read_in_mix); every read also records A_without, A_expectation_side and A_data_side")
    ap.add_argument("--dev-seq-self-cal", action="store_true", help="DEVELOPMENT (2026-11-10, sequencing step 1): on a .pat input, Met-A's healthy expectation is the IAM Sequencing Atlas's inner level (its donors without their molecule-end calls) moved by this library's own measured end error per side (stage_metaa_atlas.self_calibrated); nothing cut, nothing borrowed from other samples")
    ap.add_argument("--dev-seq-trim-ends", type=int, default=None, metavar="N", help="DEVELOPMENT (2026-11-09): on a .pat input, the N outermost CpG calls at each end of every molecule left out before any reading (library chemistry at read ends; stage_seq_values.trim_pat)")
    ap.add_argument("--dev-seq-noise-weight", action="store_true", help="DEVELOPMENT (2026-11-09): on sequencing, the IAM-Deconvolver weights each site by its own read count's counting noise (from the model's prediction, as each sky pixel by its noise); off until its synthetic is met")
    ap.add_argument("--dev-seq-atlas-dir", default=None, metavar="DIR", help="DEVELOPMENT (2026-11-09): on sequencing, read against a rebuilt IAM Sequencing Atlas in DIR (DIR/array_sites/ for the in-mix readings, DIR/deconv_reference_v1.parquet for the Deconvolver) instead of the committed one; e.g. the atlas counted with the molecules' end calls left out, for samples read with --dev-seq-trim-ends; the bundle names it and the reference door records it as not door-checked")
    ap.add_argument("--dev-one-scale", action="store_true", help="DEVELOPMENT (2026-11-09): arrays; the per-cell readings (Met-A, C-Score, departures) on Stage 1's values, one scale with the array's own measured line (the self-tare map rescales only its 6,963 anchor probes and leaves the rest raw, so 3 to 7 percent of identity sites were corrected twice); the self-tare path's per-cell Met-A kept beside it as met_a_each_cell_selftare")
    ap.add_argument("--full-chain", action="store_true", help="every development reading beside the commissioned ones")
    ap.add_argument("--atlas-v2", default=os.environ.get("CPG_ATLAS_V2_PARQUET"), help="the earlier atlas v2 for development options")
    ap.add_argument("--sesame-rscript", default=os.environ.get("METHYLPHYS_SESAME_RSCRIPT"), help="the Rscript of an environment with Bioconductor sesame, for EPIC v2 arrays (default: Rscript on the PATH, or METHYLPHYS_SESAME_RSCRIPT)")
    # >>> WIRE_ROWS (2026-12-12): inputs of the Law Sphere's input layers (V01 dyad triple, V03 copy-timing lag, V05 methyl-donor pressure);
    # each is a measured input of the sample, read beside the readings; no score is moved by them
    ap.add_argument("--hairpin-pairs", default=None, metavar="CSV", help="double-stranded (hairpin-linked) pairs at held CpGs: columns nM, nH, nU (both, one, no strand marked) and optional x (looseness); without it the dyad triple is not available")
    ap.add_argument("--nascent", default=None, metavar="CSV", help="a pulse-labeled nascent-strand time course at held CpGs: columns hours, meth, calls, x; without it the copy-timing lag is not available")
    ap.add_argument("--cycle-hours", type=float, default=None, help="the measured cell-cycle time in hours; without it the lag's share of held loss is not read")
    ap.add_argument("--cycle-hours-se", type=float, default=None, help="the standard uncertainty of --cycle-hours")
    ap.add_argument("--donor-ratio", type=float, default=None, help="the measured SAM/SAH ratio of the sample's tissue; without it the methyl-donor pressure is not available")
    ap.add_argument("--donor-ratio-se", type=float, default=None, help="the standard uncertainty of --donor-ratio")
    # <<< WIRE_ROWS
    a=ap.parse_args()
    if getattr(a, "q2_counts_out", None): os.environ["IAM_Q2_COUNTS_OUT"] = os.path.abspath(a.q2_counts_out)   # edit 332: set before the side-by-side passes fork
    if getattr(a, "q2_positions", None): os.environ["IAM_Q2_POSITIONS"] = os.path.abspath(a.q2_positions)
    if getattr(a, "dev_line_wide", False): import stage_metaa_atlas as _SAlw0; _SAlw0.LINE_WIDE = True   # 2026-11-08: every route
    if getattr(a, "dev_seq_variant_mask", False): import stage_q2_selfref as _Q2vm; _Q2vm.VMASK = _Q2vm.load_variant_mask()   # edit 289
    if getattr(a, "dev_seq_spread", False): import stage_metaa_atlas as _SAsp0; _SAsp0.SPREAD = True   # edit 286
    if getattr(a, "dev_line_censored", False): import stage_metaa_atlas as _SAlc0; _SAlc0.LINE_CENSORED = True   # 2026-11-07: every route, arrays included (the first placement was inside the sequencing branches; synthetic test 4 ran without it)
    if getattr(a, "dev_pred_raw", False): import stage_metaa_atlas as _SApr0; _SApr0.PRED_RAW = True   # 2026-11-07
    if getattr(a, "dev_seq_atlas_dir", None):   # 2026-11-09 (development): a rebuilt sequencing atlas in place of the committed one
        import stage_seq_atlas as _SQdd
        for _p in ("array_sites/mu_part1.parquet", "deconv_reference_v1.parquet"):
            if not os.path.exists(os.path.join(a.dev_seq_atlas_dir, _p)): ap.error(f"--dev-seq-atlas-dir: {_p} not in {a.dev_seq_atlas_dir}")
        a._atlas_swapped = _SQdd.swap_dir(a.dev_seq_atlas_dir)   # edit 285: every reference the rebuilt folder holds
        print(f"DEVELOPMENT: read against the rebuilt sequencing atlas in {a.dev_seq_atlas_dir}", flush=True)
    if not getattr(a, "build", None):   # 2026-11-07, lock 1 (reference_door.py): the atlases checked against their checksums before any reading
        import reference_door as _RD; _rdc = _RD.check()
        if not _rdc["ok"]:
            print("  REFERENCE_REFUSED - an atlas file does not match its published checksum: " + "; ".join(_rdc["refused"][:5]), flush=True)
            if a.bundle: json.dump({"status": "REFERENCE_REFUSED", "id": a.id, "reference": _rdc, "command": ["run_sample.py"] + sys.argv[1:]}, open(a.bundle, "w"), indent=1, default=str)
            sys.exit(7)
    if not getattr(a, "build", None) and any(getattr(a, _k, None) for _k in ("pat", "geo_pat", "bam", "site_table", "dev_seq_beta")):   # FIN-A2 (2026-12-12): a sequenced sample needs the whole Atlas_IAMCell v3
        _v3d = (_rdc.get("atlas_v3") or {})
        if _v3d.get("state") != "checked" and not getattr(a, "dev_allow_partial_atlas", False):
            _why = ("IAMCELL_ATLAS is not set to an unpacked Atlas_IAMCell v3" if _v3d.get("ok") is None else
                    f"{_v3d.get('missing', 0)} atlas files missing, in: " + ", ".join(_v3d.get("missing_archives") or []))
            print("  ATLAS_INCOMPLETE - a sequenced sample is read on the whole Atlas_IAMCell v3 (10.5281/zenodo.25001829): " + _why +
                  ". Fetch it with: " + str(_v3d.get("fetch") or __import__("stage_iamcell_atlas").FETCH_COMMAND), flush=True)
            if a.bundle: json.dump({"status": "ATLAS_INCOMPLETE", "id": a.id, "atlas_v3": _v3d, "command": ["run_sample.py"] + sys.argv[1:]}, open(a.bundle, "w"), indent=1, default=str)
            sys.exit(8)
    if any(getattr(a, _k, None) for _k in ("pat", "geo_pat", "bam", "site_table", "dev_seq_beta")) and (getattr(a, "slide_ref_A", None) or getattr(a, "slide_ref_table", None) or getattr(a, "iama_ref_table", None)):   # edit 242
        print("REFUSED: a sequenced sample is referenced to the IAM Sequencing Atlas, with the laboratory part from its own reads (the 2026-11-07 rule); "
              "same-run healthy references (--slide-ref-A, --slide-ref-table, --iama-ref-table) are an array option and are not used on sequencing", flush=True); sys.exit(3)
    a._full_chain = None
    if not getattr(a, "commissioned_only", False): a.full_chain = True   # 2026-11-08 (author: 'They should always run but just be marked as development, not turned off'): the full chain is the default
    if a.full_chain:   # 2026-10-29 (author): every development reading that applies to the input is run beside the commissioned ones, each flagged;
        # a reading that cannot run here is recorded with its reason (bundle["full_chain"]), never left out silently
        on, skip = [], {}
        if a.cell_panel is None: a.cell_panel = "atlas"; on.append("atlas panel")   # 2026-11-09 (author: the Deconvolver decides what is in a sample, every cell found is scored)
        for f in ("foreign",): setattr(a, "dev_" + f, True); on.append(f)   # decision 2026-12-11: direction (J01), trace cell (J02) and brightness (J04) retired from the button
        for f in ("nilc", "atlas_e", "percell_b"): setattr(a, "dev_" + f, True); on.append(f)   # 2026-10-30: on the active atlas (v2.1, or the sequencing atlas)
        a.dev_ruler = True; on.append("ruler")
        # 2026-11-07 (author: one working chain): the two fixes whose synthetics were met are part of the full chain, not flags to remember:
        # the healthy line measured with censored anchors (DEV-METAA-HEALTHY-01 test 5) and the whole-sample prediction on the array's own values,
        # not the ruler's (the capture after test 6; test 7)
        a.dev_line_censored = True; a.dev_pred_raw = True; on += ["line_censored", "pred_raw"]
        import stage_metaa_atlas as _SAfc1; _SAfc1.LINE_CENSORED = True; _SAfc1.PRED_RAW = True   # the module values are read before this block, so set here too
        # decision D18 (2026-12-10): the territories and the information sphere on the older atlas are off the button (--dev-territories, --dev-info-sphere)
        # 2026-11-08 (author: nothing built that has not failed its own test sits switched off; each runs, flagged development):
        a.dev_line_wide = True; import stage_metaa_atlas as _SAfc2; _SAfc2.LINE_WIDE = True; on.append("line_wide")   # width test 3 and the rotation test ran with it
        if not a.dev_seq_ref: a.dev_seq_ref = "auto"
        if not a.dev_seq_level: a.dev_seq_level = "donors"
        a.dev_terr_counted = True   # decision D14 (2026-12-10): the copy structure stays development, off the button (--dev-seq-copies), until rebased on the law's stray level
        # FIN-B8 (2026-12-12): no default --dev-deconv-ref: a sequenced sample is identified on Atlas_IAMCell_v3 (74 types, megakaryocytes included)
        on += ["sequencing: identified on Atlas_IAMCell_v3 (74 cell types), the counted island expectation (sequencing input only)"]
        # stay off: the common and class library floors (failed their own tests), the measured middle (held until its spent test), --dev-curve-cal (until its synthetic)
        # FIN-B8 (2026-12-12): the provisional megakaryocyte column is off the button; Atlas_IAMCell_v3 holds megakaryocytes
        # decision D18: the whole-genome region globe is off the button (--dev-genome-globe); the Globe on Atlas_IAMCell v3 replaces it   # edit 209: a --geo-pat file is fetched after this check
        if a.pat or getattr(a, "geo_pat", None): a.dev_law_sphere = True; on.append("law_sphere")   # edits 205, 209
        if not a.sesame_rscript: skip["epic_v2"] = "EPIC v2 arrays only; needs --sesame-rscript"
        a._full_chain = dict(on=on, not_run=skip)
    if a.dev_tiles != "table":   # 2026-10-25 (plan 14.9, development)
        import stage_q2_selfref as _Q2tile; _Q2tile.TILE_SOURCE = a.dev_tiles
    if a.geo_pat or a.prior_geo_pat:   # 2026-10-22 (lesson C34): the chain fetches sequencing files from GEO itself, always on the build it reads
        import stage_q0_intake as _Q0g, tempfile as _tf
        _gd = a.geo_dir or _tf.mkdtemp(prefix="geo_pat_"); os.makedirs(_gd, exist_ok=True); _geo = {}
        for _attr, _g in (("pat", a.geo_pat), ("prior_pat", a.prior_geo_pat)):
            if not _g: continue
            if getattr(a, _attr): ap.error(f"give --{_attr.replace('_', '-')} or its --geo form, not both")
            print(f"Fetching {_g}'s {_Q0g.GEO_BUILD} .pat file from GEO", flush=True); _r = _Q0g.geo_pat(_g, _gd); setattr(a, _attr, _r["path"]); _geo[_attr] = dict(_r, gsm=_g)
            print(f"  {_r['name']} ({_r['size']:,} bytes; also on GEO: {', '.join(_r['other_files']) or 'nothing else'})", flush=True)
        a._geo_fetch = _geo
    if a.pat and str(a.pat).endswith(".gz") and not getattr(a, "build", None):   # edit 230 (relay test set): read a .gz molecule file to its end first
        import gzip as _gzc
        try:
            with _gzc.open(a.pat, "rb") as _fhc:
                while _fhc.read(1 << 24): pass
        except (EOFError, OSError) as _ec:
            _dmg = f"the molecule file is damaged or incomplete ({type(_ec).__name__}: {str(_ec)[:160]}); nothing was read from it"
            print("  INTAKE_REFUSED - " + _dmg, flush=True)
            if a.bundle: json.dump({"status": "INTAKE_REFUSED", "id": a.id, "reason": _dmg, "file": os.path.basename(a.pat), "command": ["run_sample.py"] + sys.argv[1:]}, open(a.bundle, "w"), indent=1)
            sys.exit(3)
    seq = bool(a.pat or a.site_table or a.bam)
    # 2026-11-07 (the Deconvolver decides what is in a sample; stage_0_intake.LABEL_RULE): a cell set by the operator is recorded as such, and on a
    # sequencing file the values are always made so the Deconvolver runs first; no reading takes its cell from the specimen's words
    a._operator_cell = {k: v for k, v in (("dev_metaa_atlas", a.dev_metaa_atlas), ("seq_cell", a.seq_cell)) if v}
    if a.pat and a.dev_seq_values is None and not (a.betas or a.grn or a.dev_seq_beta) and a.build != "seq-pat-lbeta":   # 2026-11-09: the counter route reads no sample values
        a.dev_seq_values = 1; print("The Deconvolver runs first: values made from the sequencing file (at least 1 call a site)", flush=True)
    a._seqv = None; a._thin = None; a._seqc = None
    a._trim = None
    if getattr(a, "dev_plant_ends", None):   # 2026-11-10 TESTS ONLY (the self-calibration synthetic): known end errors and a uniform change planted; 2026-11-12: applied before any trim, so a planted end error sits on the library's real outermost call
        if not a.pat: ap.error("--dev-plant-ends needs --pat")
        import stage_seq_values as _SVpe, tempfile as _tfpe
        _ect, _etc, _act = [float(x) for x in a.dev_plant_ends.split(",")]
        a.pat, _pe = _SVpe.plant_ends(a.pat, _ect, _etc, _act, os.path.join(_tfpe.mkdtemp(), "planted_" + os.path.basename(a.pat).replace(".gz", "") + ".gz"))
        a.banner = (a.banner + " | " if a.banner else "") + f"PLANTED (constructed for a test): end C->T {_ect:g}, end T->C {_etc:g}, every call C->T {_act:g}"
        print(a.banner, flush=True)
    if getattr(a, "dev_seq_trim_ends", None):   # 2026-11-09 (development): the molecules' outer calls left out (the floor by molecule position)
        if not a.pat: ap.error("--dev-seq-trim-ends needs --pat")
        import stage_seq_values as _SVtr, tempfile as _tftr
        _tp2, a._trim = _SVtr.trim_pat(a.pat, a.dev_seq_trim_ends, os.path.join(_tftr.mkdtemp(), "trimmed_" + os.path.basename(a.pat).replace(".gz", "") + ".gz"))
        a._trim["source"] = os.path.basename(a.pat); a._trim["flag"] = "DEVELOPMENT (DEV-ATLAS-V21-01)"; a.pat = _tp2
        print(f"The molecules' {a.dev_seq_trim_ends} outer calls at each end left out: {a._trim['calls_kept']} of {a._trim['calls_in']} calls kept", flush=True)
    if a.dev_thin is not None:   # 2026-10-22 (step 40): a deep sample thinned by the chain itself
        if not a.pat: ap.error("--dev-thin needs --pat (or --geo-pat)")
        import stage_seq_values as _SVt, tempfile as _tft
        _tp, a._thin = _SVt.thin_pat(a.pat, a.dev_thin, os.path.join(_tft.mkdtemp(), "thinned_" + os.path.basename(a.pat).replace(".gz", "") + ".gz"))
        a._thin["source"] = os.path.basename(a.pat); a.pat = _tp
        a.banner = (a.banner + " | " if a.banner else "") + f"THINNED (constructed for a test): {a.dev_thin:g} of the molecules kept ({a._thin['molecules_kept']:,} of {a._thin['molecules_in']:,})"
        print(a.banner, flush=True)
    if a.coverage:   # 2026-12-12: a per-CpG methylation file read through the chain's own converter, then as per-CpG sequencing values
        if a.betas or a.grn or a.pat or a.bam or a.dev_seq_beta: ap.error("--coverage is one input; do not also give --betas, IDATs, --pat, --bam or --dev-seq-beta")
        if not a.cpg_bed or not os.path.exists(a.cpg_bed): ap.error("--coverage needs the hg19 CpG dictionary: --cpg-bed CpG.bed.gz (or IAM_CPG_BED), from the aligner index release")
        import stage_seq_atlas as _SQc, tempfile as _tfc
        fm = a.coverage_format if a.coverage_format != "auto" else _SQc.detect_table_format(a.coverage)
        _lb = os.path.join(_tfc.mkdtemp(), "coverage.lbeta"); a._coverage = dict(_SQc.table_to_lbeta(a.coverage, _lb, a.cpg_bed, fm, a.genome), file=os.path.basename(a.coverage))
        print(f"Coverage file {os.path.basename(a.coverage)} ({fm}, {a.genome}): {a._coverage.get('cpgs_with_reads', 0):,} CpGs with reads", flush=True)
        a.dev_seq_beta = _lb; a.dev_seq_values = a.dev_seq_values or 1
    if a.dev_seq_beta:   # 2026-10-22 (40.10): a .beta file of per-CpG counts; values at the atlas sites, no molecules (IAM-A not read)
        if a.betas or a.grn or a.pat: ap.error("--dev-seq-beta makes the values itself; do not also give --betas, IDATs or --pat")
        import stage_seq_values as _SV, tempfile as _tf
        if a.dev_seq_beta.count(",") == 1 and all(x.strip().lower().endswith((".bw", ".bigwig")) for x in a.dev_seq_beta.split(",")):   # 2026-10-24: CALL.bw,COV.bw (GRCh38)
            _vb, _vc, a._seqv = _SV.values_from_bigwig(*[x.strip() for x in a.dev_seq_beta.split(",")], a.dev_seq_values or 1)
        else:
            _vb, _vc, a._seqv = _SV.values_from_beta(a.dev_seq_beta, a.dev_seq_values or 1)
        a._seqc = _vc
        a.betas = os.path.join(_tf.mkdtemp(), "sequencing_values.csv"); _vb.rename("beta").to_frame().to_csv(a.betas)
        print(f"Sequencing values from {os.path.basename(a.dev_seq_beta)}: {a._seqv['sites_with_value']:,} of {a._seqv['atlas_sites']:,} sites; median {a._seqv['calls_per_site_median']:.0f} calls", flush=True)
    elif a.dev_seq_values is not None:   # 2026-10-22 (step 40): the same molecules give a value at each atlas site
        if not a.pat: ap.error("--dev-seq-values needs --pat (or --geo-pat)")
        if a.betas or a.grn: ap.error("--dev-seq-values makes the values from --pat; do not also give --betas or IDATs")
        import stage_seq_values as _SV, tempfile as _tf
        print(f"Sequencing values: counting {os.path.basename(a.pat)} at IAM-Atlas v2.1's sites (at least {a.dev_seq_values} calls)", flush=True)
        _vb, _vc, a._seqv = _SV.values_from_pat(a.pat, a.dev_seq_values); a._seqc = _vc   # read counts per site, for Met-A's k-of-n expectation (40.3)
        if getattr(a, "dev_seq_self_cal", False):   # 2026-11-10 (development): this library's own molecule-end calls, for Met-A's self-calibrated expectation
            import stage_metaa_atlas as _SAsc; _en, _em = _SV.end_calls_from_pat(a.pat, 1)
            _SAsc.SELFCAL = dict(end_n=_en, end_m=_em, all_m=(_vb * _vc).round().astype("int64"))
            _SAsc.SELFCAL_DATA = bool(getattr(a, "dev_seq_self_cal_data", False))
            _SAsc.SELFCAL_ENTROPY = bool(getattr(a, "dev_seq_self_cal_disorder", False))
            _SAsc.SELFCAL_MIX = bool(getattr(a, "dev_seq_self_cal_mix", False))
            _SAsc.SELFCAL_AGREE = bool(getattr(a, "dev_seq_self_cal_agree", False))
            _SAsc.SELFCAL_DUMP = getattr(a, "dev_seq_self_cal_dump", None)   # 2026-11-12: per-site inputs, for diagnosis
            _SAsc.SELFCAL_OWN = bool(getattr(a, "dev_seq_self_cal_own", False))
            _SAsc.SELFCAL_REACH = getattr(a, "dev_seq_self_cal_reach", None)   # 2026-11-12: the seventh form
            if _SAsc.SELFCAL_REACH:
                _enN, _emN = _SV.end_calls_from_pat(a.pat, int(_SAsc.SELFCAL_REACH)); _SAsc.SELFCAL[f"end_n{int(_SAsc.SELFCAL_REACH)}"] = _enN; _SAsc.SELFCAL[f"end_m{int(_SAsc.SELFCAL_REACH)}"] = _emN   # 2026-11-12: the sixth form   # 2026-11-11: the fifth form   # 2026-11-10: Met-A read on the library's corrected calls
            print(f"  self-calibration: {int(_en.sum()):,} molecule-end calls of {int(_vc.sum()):,} at the atlas sites", flush=True)
        a.betas = os.path.join(_tf.mkdtemp(), "sequencing_values.csv"); _vb.rename("beta").to_frame().to_csv(a.betas)
        print(f"  {a._seqv['sites_with_value']:,} of {a._seqv['atlas_sites']:,} sites with a value; median {a._seqv['calls_per_site_median']:.0f} calls per site", flush=True)
    if a._seqv is not None and not getattr(a, "dev_allow_partial_genome", False):   # 2026-11-04: the genome-coverage intake check, before any reading
        _gc = _SV.genome_coverage(_vb); a._seqv["genome_coverage"] = _gc
        if _gc["status"] != "OK":
            print("  GENOME_COVERAGE_REFUSED - " + _gc["reason"], flush=True)
            _gcrec = {}   # 2026-11-12 (release check V11): this stop gives the same five parts as every other stop
            _why(_gcrec, "genome coverage (sequencing intake)", "refused",
                 f"autosomes under the limit: {', '.join(_gc.get('short') or []) or 'all'}; median autosome share of sites with a value {_gc.get('median_share')}",
                 f"each autosome's share at least {_gc.get('min_ratio')} of the median autosome's", "stage_seq_values.GENOME_COVERAGE_RULE (2026-11-04)",
                 "the sample was read only in part (a run read from its first read pairs while stored in genome order, a truncated download or a lost chunk), so a reading would describe only some chromosomes",
                 "read the whole library (every read pair) and run again; --dev-allow-partial-genome is for development counts only")
            if a.bundle:
                json.dump({"status": "GENOME_COVERAGE_REFUSED", "id": a.id, "sequencing_values": a._seqv, "reason": _gc["reason"],
                           "intake": {"stage0_explained": _gcrec.get("stage0_explained", [])},
                           "command": ["run_sample.py"] + sys.argv[1:]}, open(a.bundle, "w"), indent=1, default=str)
            sys.exit(3)
    if a._seqv is not None and (getattr(a, "dev_library_floor", False) or getattr(a, "dev_floor_equal", False) or getattr(a, "dev_seq_copies", False)):   # decision D14: development only, off the button;   # 2026-11-03: the sample's own floor, before any reading, for every sequencing input (.beta, bigWig and .pat; it was
        try:                  # set for .beta and bigWig only, so plasma's molecules never took --dev-floor-equal: found in plasma_seq_03, disclosed)
            import stage_seq_atlas as _SQf0, stage_metaa_atlas as _SAf0; _lf0 = _SQf0.library_floor(_vb, _vc)
            _SAf0.SAMPLE_FLOOR = ((_lf0 or {}).get("unmarked") or {}).get("rate")
            if getattr(a, "dev_floor_equal", False): _SAf0.FLOOR_EQUAL = True
            _SAf0.FLOOR_CLASS = not getattr(a, "no_floor_class", False)   # edit 248: on for every sequencing input
            if getattr(a, "dev_line_censored", False): import stage_metaa_atlas as _SAlc; _SAlc.LINE_CENSORED = True   # 2026-11-07
            if getattr(a, "dev_input_floors", None): _SQf0.FLOORS_FILE = a.dev_input_floors
            if getattr(a, "dev_seq_copies", False):   # 2026-11-06 (DEV-ONE-DRAW-01): the sample's own copy process, before any reading
                import stage_seq_copies as _SCc, pandas as _pdc
                _F = _pdc.read_parquet(_SQf0.FLOOR_SITES); _u = _F[_F.side == "unmarked"].probe
                _bb = _pdc.Series(_vb).reindex(_u); _nn = _pdc.Series(_vc).reindex(_u); _g = _bb.notna() & _nn.notna() & (_nn > 0)
                _nk = _nn[_g].astype("int64").to_numpy(); _mk = (_bb[_g].to_numpy() * _nk).round().astype("int64")
                _cd = _SCc.copy_distribution(_mk, _nk); a._copies = None
                if _cd is not None:
                    _SAf0.COPIES = _cd; a._copies = dict(flag="DEVELOPMENT - not commissioned (copies correction, DEV-ONE-DRAW-01)", mean_copies=round(_cd["mean"], 4),
                                                        floor_sites_with_a_false_call=_cd["sites"], two_molecule_share=_cd["two_molecule_share"], false_call_rate=round(_cd["rate"], 6))
                    print(f"  copies: the sample's calls are copies of about {_cd['mean']:.2f} each (measured at {_cd['sites']:,} floor sites); counted as molecules", flush=True)
                else: a._copies = dict(status="NOT_RUN", reason="fewer than 30 floor sites with a false call: the copy distribution is not measured")
        except Exception as _e0: print(f"library floor not measured: {type(_e0).__name__}: {str(_e0)[:120]}", flush=True)
    if a.build: sys.exit(_build(a))
    if not (a.betas or (a.grn and a.red) or seq): ap.error("give --betas, both --grn and --red, or --pat / --bam / --site-table")
    if sum(bool(x) for x in (a.pat, a.site_table, a.bam)) > 1: ap.error("give one of --pat, --bam or --site-table")
    if a.out and os.path.isdir(a.out): ap.error(f"--out {a.out} is a folder; give the report's file name, e.g. --out {os.path.join(a.out, 'report.html')} (the bundle and PDFs are written beside it)")
    if a.bam and not a.ref_fasta: ap.error("--bam needs --ref-fasta: the reference it was aligned to")
    if a.pat and not a.bam and not getattr(a, "no_prefetch", False):   # edit 320: the molecule passes side by side (stage_prefetch)
        _pfs = __import__("stage_prefetch").start(a.pat, a.genome_region); print(f"Molecule passes side by side: {_pfs.get('status')}" + (f" ({_pfs.get('reason')})" if _pfs.get("reason") else ""), flush=True)
    if a.site_table and not a.seq_pipeline: ap.error("--site-table needs --seq-pipeline: the pipeline that produced the table")
    if a.slide_ref_A and a.slide_ref_table: ap.error("give --slide-ref-A or --slide-ref-table, not both")

    intake = None; bead_ok = None; platform_stop = None; specimen_stop = None
    try:
        import stage_0_intake as _S0spec
    except ImportError:
        sys.path.insert(0, os.path.join(BIO, "MethylPhys/chain")); import stage_0_intake as _S0spec
    if not seq or a.betas or (a.grn and a.red):
        specimen_stop = _S0spec.specimen_refusal(a.specimen)   # 2026-12-06: no specimen is refused for its type (always None); kept as the stop check before anything is read
        if specimen_stop:
            print("  SPECIMEN_REFUSED - " + specimen_stop, flush=True)
            intake = {"status": "SPECIMEN_REFUSED", "stage0_verdict": "REFUSED_SPECIMEN", "substrate": a.specimen,
                      "flags": [f"SPECIMEN_REFUSED:{_S0spec.normalise_specimen(a.specimen) or 'not stated'}"], "declared_sex": a.sex,
                      "declared_chronological_age": float(a.age) if a.age is not None else None}
            _why(intake, "specimen (before Stage 0)", "refused", f"specimen given: {a.specimen!r}",
                 "whole blood, buffy coat, isolated / sorted / purified neutrophils, or a constructed DNA mixture of blood cells",
                 "stage_0_intake.ACCEPTED_SPECIMENS (fixed rule: the specimens the chain has a healthy reference for)",
                 "the chain has no healthy reference for this specimen, so any number it printed would have nothing to be read against",
                 "check the spelling of --specimen; for another specimen a healthy reference has to be built and commissioned first")
    if a.grn and a.red and not a.no_intake and not specimen_stop:
        # Stage 0 runs BEFORE calibration, and a quarantine stops the run: the gauge never sees a specimen
        # the chain of custody rejected. SOP sections 11-19.
        import hashlib, re as _re
        try:
            import stage_0_intake as S0
        except ImportError:
            sys.path.insert(0, os.path.join(BIO, "MethylPhys/chain")); import stage_0_intake as S0
        m = _re.search(r"(\d{9,12})[_-](R0\dC0\d)", os.path.basename(a.grn))
        sentrix = f"{m.group(1)}_{m.group(2)}" if m else os.path.basename(a.grn).split("_Grn")[0]
        pid = a.patient_id or (a.id or os.path.basename(a.grn).split("_")[0])
        if len(pid.replace("_", "").replace("-", "")) < 16 or not pid.replace("_", "").replace("-", "").isalnum():
            pid = hashlib.sha256(pid.encode()).hexdigest()[:32]   # SOP 12: the engine never sees a cleartext id
        nsnps, hdr = S0.read_idat_nsnps(a.grn)
        detected = S0._infer_platform(nsnps) if nsnps else None
        if detected and a.array_type and a.array_type != detected:
            print(f"  declared {a.array_type}, header says {detected} - Stage 0.1 will gate on the mismatch",
                  flush=True)
        declared = a.array_type or detected   # neither -> the manifest lacks array_type and Stage 0.1 quarantines
        print(f"  array type: {declared}" + (f" (header: {detected}, {nsnps:,} addresses)" if nsnps else
                                             f" (header unreadable: {hdr})"), flush=True)
        entry = {"sentrix_id": sentrix, "array_type": declared, "patient_id": pid,
                 "intake_date": __import__("datetime").date.today().isoformat(),
                 "substrate": a.specimen.replace(" ", "_"), "declared_sex": a.sex,
                 "declared_chronological_age": float(a.age) if a.age is not None else None}
        print("Stage 0: intake gates (SOP 11-19)", flush=True)

        def _stopped(r):
            """A quarantine ends intake. Without this the next step overwrites the status and the verdict
            names a downstream symptom instead of the cause (seen 2026-09-23: an array-type mismatch was
            reported as a detection failure because step 0.2 had already written MANIFEST_COMPLETE)."""
            return str(r.get("status") or "").startswith("QUARANTINE")

        rec = S0.step_0_1_idat_arrival(entry, a.grn, a.red, a.intake_log)
        if not _stopped(rec):
            rec = S0.step_0_2_manifest_creation(rec, None, a.manifest_dir, entry["intake_date"])
        if not _stopped(rec):
            rec = S0.step_0_3_integrity_hash(rec, a.grn, a.red, a.intake_log)
        if _stopped(rec) or (rec.get("integrity_status") not in (None, "INTEGRITY_OK")):
            # a quarantine at 0.1-0.2, or the same bytes already taken in against this intake log (0.3): stop before calibration
            print(f"  {rec['status']}  flags: {rec.get('flags')}", flush=True)
            rec = S0.step_0_9_decision_gate(rec, a.intake_log); _STOP["rec"] = rec
            print(f"Stage 0 verdict: {rec.get('stage0_verdict')}  "
                  f"hard failures: {rec.get('stage0_hard_fail')}", flush=True)
            for _x in rec.get("stage0_explained") or []:
                print(f"\n  WHY: {_x['check']} - {_x['outcome']}\n    measured on this array: {_x['measured']}\n    limit: {_x['limit']}\n"
                      f"    limit comes from: {_x['limit_source']}{' (PROVISIONAL)' if _x['provisional'] else ''}\n    what it means: {_x['means']}\n    what to do: {_x['what_to_do']}", flush=True)
            if not rec.get("stage0_explained"):
                _why(rec, "intake (Steps 0.1 to 0.3)", "stopped", f"status {rec.get('status')}; flags {rec.get('flags')}", "the rule named in the flag",
                     "stage_0_intake (fixed rules: both files present, a complete manifest, bytes not already taken in)",
                     "the files or their record failed a custody rule before anything was measured", "read the flag; correct the files or the intake log and re-run")
            print("\nQUARANTINE - the chain stops here and nothing is scored. "
                  "Stage 0 rejected the specimen before calibration.", flush=True)
            sys.exit(2)
        if (rec.get("array_type_detected") or declared) == "EPIC_v2":
            # 2026-12-12: EPIC v2 is read. Its pair is calibrated by SeSAMe (quality mask, type I channel, dye bias, pOOBAH, noob; the steps used are
            # recorded); replicate v2 probes of one CpG are averaged onto the EPIC v1 name, and every reading runs on the CpGs both arrays carry.
            import dev_stages as _DS, shutil as _sh
            _rs = getattr(a, "sesame_rscript", None) or _sh.which("Rscript")
            if not _rs:
                rec["status"] = "ENVIRONMENT_MISSING_SESAME"; rec.setdefault("flags", []).append("ENVIRONMENT_FAILURE:no Rscript")
                print("  ENVIRONMENT_MISSING_SESAME - an EPIC v2 array is calibrated with R and Bioconductor sesame, which this machine does not have "
                      "(install R and sesame, or give --sesame-rscript). The array is not judged.", flush=True)
                _why(rec, "EPIC v2 calibration (environment)", "stopped", "no Rscript on this machine", "R with Bioconductor sesame",
                     "EPIC v2 is calibrated by SeSAMe", "the machine cannot run the EPIC v2 calibrator", "install R and sesame, or give --sesame-rscript; re-run")
                sys.exit(3)
            try:
                _b2, _m2 = _DS.epicv2_calibrate(a.grn, a.red, _rs)
            except Exception as e:
                rec["status"] = "QUARANTINE_EPIC_V2_CALIBRATION"; rec.setdefault("flags", []).append(f"EPIC_V2_CALIBRATION_FAILED:{type(e).__name__}")
                _why(rec, "EPIC v2 calibration", "stopped", f"{type(e).__name__}: {str(e)[:160]}", "the pair calibrates",
                     "SeSAMe on the IDAT pair", "the files could not be calibrated", "check the pair's checksums and re-run")
                print("\nQUARANTINE - the chain stops here and nothing is scored (EPIC v2 calibration failed).", flush=True); sys.exit(2)
            _det = (_m2 or {}).get("detection") or {}; _df = _det.get("detected_fraction")
            _dp, _db = S0.DETECTION_PASS_FRACTION, S0.DETECTION_BORDERLINE_FRACTION   # the same limits as EPIC v1 (intake_thresholds_v2.json)
            _dstate = "NOT_MEASURED" if _df is None else ("PASS" if _df > _dp else ("BORDERLINE" if _df >= _db else "FAIL"))
            rec["epic_v2_detection"] = dict(_det, state=_dstate, pass_above=_dp, borderline_from=_db, metric="pOOBAH p <= 0.05 against the array's own out-of-band background, over the probes the quality mask kept")
            print(f"  EPIC v2 detection: {_df} of the quality-kept probes detected -> {_dstate} (pass above {_dp}, borderline from {_db})", flush=True)
            if _dstate == "FAIL":
                rec["status"] = "QUARANTINE_DETECTION"; rec.setdefault("flags", []).append(f"EPIC_V2_DETECTION_FAIL:{_df}")
                _why(rec, "EPIC v2 detection (Stage 0)", "stopped", f"{_df} of the probes detected", f"at least {_db}",
                     "Runtime Matrices/Intake/intake_thresholds_v2.json (the same detection limits as EPIC v1)", "too many probes are at background to trust the array's values",
                     "re-hybridize the specimen or check the array's signal; re-run")
                print("\nQUARANTINE - the chain stops here and nothing is scored (EPIC v2 detection below its limit).", flush=True); sys.exit(2)
            import tempfile as _tf2
            a.betas = os.path.join(_tf2.mkdtemp(), "epic_v2_values.csv"); _b2.rename("beta").to_frame().to_csv(a.betas)
            a._epic_v2 = dict(_m2, platform="EPIC v2", cpgs_on_v1_names=int(len(_b2)))
            rec["platform"] = "EPIC v2"; rec["epic_v2_calibration"] = a._epic_v2
            print(f"  EPIC v2: calibrated by {_m2.get('calibrator')}; {len(_b2):,} CpGs on EPIC v1 names (replicate probes averaged)", flush=True)
            intake = rec
        if platform_stop is None and getattr(a, "_epic_v2", None):
            # 2026-12-12: EPIC v2 control probes. The control addresses are shared by EPIC v1 and v2, so methylprep's control decode reads them (on the
            # GSE286313 pairs: bisulfite conversion 0.846 on EPIC v2 against 0.850 on the same DNA's EPIC v1). The same Stage 0 rules and limits as EPIC v1
            # grade them (bisulfite conversion, hybridization, extension); detection is SeSAMe's pOOBAH above; then Stage 0's decision gate.
            try:
                from stage_0_1_qc_handoff import decode_qc_inputs as _dq2
                _q2 = _dq2(a.grn, a.red, "EPIC_v2")
                rec = S0.step_0_4_control_probe_validation(rec, a.grn, a.red, _q2["control_summary"])
                rec["epic_v2_controls"] = "control probes decoded by methylprep (addresses shared by EPIC v1 and v2), graded on intake_thresholds_v2.json"
            except Exception as e:
                rec["ctrl_qc"] = "NOT_READ"; rec.setdefault("flags", []).append(f"EPIC_V2_CONTROLS_NOT_READ:{type(e).__name__}")
                rec["epic_v2_controls"] = f"not read: {type(e).__name__}: {str(e)[:160]}"
            print(f"  EPIC v2 control probes: {rec.get('ctrl_qc')}", flush=True)
            rec = S0.step_0_9_decision_gate(rec, a.intake_log); _STOP["rec"] = rec
            if rec.get("stage0_verdict") == "QUARANTINE":
                print(f"Stage 0 verdict: QUARANTINE  hard failures: {rec.get('stage0_hard_fail')}", flush=True)
                print("\nQUARANTINE - the chain stops here and nothing is scored.", flush=True); sys.exit(2)
        if platform_stop is None and not getattr(a, "_epic_v2", None):   # EPIC v2: calibrated above by SeSAMe; the EPIC v1 QC decode does not apply
            try:
                from stage_0_1_qc_handoff import decode_qc_inputs, _manifest as _qc_manifest
            except ImportError:
                decode_qc_inputs = None
            if decode_qc_inputs is not None:
                # the machine, not the array: the array-type manifest must load before the IDATs are judged (2026-10-03). A failure here
                # is an environment failure with its own status and exit code 3, never QUARANTINE_CORRUPT_IDAT.
                try:
                    _qc_manifest(rec.get("array_type_detected") or declared)
                except Exception as e:
                    rec["status"] = "ENVIRONMENT_MISSING_MANIFEST"
                    rec.setdefault("flags", []).append(f"ENVIRONMENT_FAILURE:{type(e).__name__}")
                    print(f"  ENVIRONMENT_MISSING_MANIFEST - the methylprep manifest for {rec.get('array_type_detected') or declared} could not be "
                          f"loaded on this machine ({type(e).__name__}: {str(e)[:200]}). The array is not judged; fix the environment and re-run.", flush=True)
                    _why(rec, "environment (before the QC decode)", "stopped, exit code 3 (the machine, not the array)", f"{type(e).__name__}: {str(e)[:160]}",
                         "the array manifest loads", "stage_0_1_qc_handoff._manifest (methylprep's manifest file for the array type)",
                         "this machine is missing the file that says which probe is which; the array was not examined",
                         "install the chain's environment (pip install -r Biological_Physics/MethylPhys/chain/requirements.txt) with network access once, so methylprep can fetch its manifest, and re-run")
                    sys.exit(3)
            try:
                if decode_qc_inputs is None: raise ImportError("stage_0_1_qc_handoff not importable")
                q = decode_qc_inputs(a.grn, a.red, rec.get("array_type_detected") or declared)
                rec = S0.step_0_4_control_probe_validation(rec, a.grn, a.red, q["control_summary"])
                rec = S0.step_0_5_detection_pvalue_qc(rec, q["probe_intensities"], q["neg_control_stats"])
                rec = S0.step_0_6_bead_count_qc(rec, q["bead_counts"])
                import numpy as _np
                dp = _np.asarray(S0.compute_detection_p(q["probe_intensities"], q["neg_control_stats"]["mu_bg"],
                                                        q["neg_control_stats"]["sigma_bg"]))
                rec = S0.step_0_7_call_rate(rec, dp < S0.DETECTION_P_THRESHOLD,
                                            _np.asarray(q["bead_counts"]) >= S0.BEAD_COUNT_MIN)
                rec = S0.step_0_8_sex_check(rec, q["sex_intensities"])
            except ImportError as e:
                # the module is missing, not the data: the gates report DEFERRED and say why; a deferred detection or call rate
                # quarantines at the gate below, before calibration
                print(f"  QC hand-off unavailable ({e}); those gates report DEFERRED", flush=True)
                q = None
                rec["ctrl_qc"] = "DEFERRED_PENDING_STAGE1_DECODER"; rec.setdefault("flags", []).append("CTRL_QC_DEFERRED:no_control_intensities")
                rec = S0.step_0_5_detection_pvalue_qc(rec); rec = S0.step_0_6_bead_count_qc(rec)
                rec = S0.step_0_7_call_rate(rec); rec = S0.step_0_8_sex_check(rec)
            except Exception as e:
                # the decoder reached the file and failed on it. That is a property of the specimen's files, so it
                # is a quarantine, not a deferral - a corrupt IDAT must not reach Stage 1 with its QC "deferred".
                # (2026-09-23: one array in a 732-pair local copy was truncated at the gzip level while passing the
                # 1 MB size floor, and the earlier wiring would have let it through with six gates unmeasured.)
                rec["status"] = "QUARANTINE_CORRUPT_IDAT"
                rec.setdefault("flags", []).append(f"IDAT_DECODE_FAILED:{type(e).__name__}")
                print(f"  QUARANTINE_CORRUPT_IDAT - the decoder failed on this pair: {type(e).__name__}: {e}",
                      flush=True)
                rec = S0.step_0_9_decision_gate(rec, a.intake_log); _STOP["rec"] = rec
                print(f"Stage 0 verdict: {rec.get('stage0_verdict')}  hard failures: {rec.get('stage0_hard_fail')}",
                      flush=True)
                _why(rec, "IDAT decode (QC hand-off)", "stopped", f"{type(e).__name__}: {str(e)[:160]}", "both IDAT files decode to their end",
                     "fixed rule: a file the decoder cannot read has no trustworthy intensities",
                     "the files are truncated or damaged (seen: a gzip cut short that still passed the 1 MB size check)",
                     "download the pair again and compare its checksum with the source's; re-run")
                print("\nQUARANTINE - the chain stops here and nothing is scored.", flush=True)
                sys.exit(2)
            # every hard intake failure stops the run here, before calibration (0.7b's 450K coverage needs the calibrated
            # beta and is gated again after Stage 1; on EPIC it is NA_EPIC)
            rec = S0.step_0_7b_platform_coverage(rec, None)
            rec = S0.step_0_9_decision_gate(rec, a.intake_log)
            _STOP["rec"] = rec
            if rec.get("stage0_verdict") == "QUARANTINE":
                print(f"Stage 0 verdict: QUARANTINE  hard failures: {rec.get('stage0_hard_fail')}", flush=True)
                for _x in rec.get("stage0_explained") or []:   # every stop explained (author rule 2026-10-20)
                    print(f"\n  WHY: {_x['check']} - {_x['outcome']}\n    measured on this array: {_x['measured']}\n    limit: {_x['limit']}\n"
                          f"    limit comes from: {_x['limit_source']}{' (PROVISIONAL)' if _x['provisional'] else ''}\n    what it means: {_x['means']}\n    what to do: {_x['what_to_do']}", flush=True)
                print("\nQUARANTINE - the chain stops here and nothing is scored. "
                      "Stage 0 rejected the specimen before calibration.", flush=True)
                sys.exit(2)
            if q is not None and q.get("probe_ids") is not None:   # the extracted bead mask, kept for the Stage-1 call rate below
                import pandas as _pdb, numpy as _npb
                bead_ok = _pdb.Series(_npb.asarray(q["bead_counts"]) >= S0.BEAD_COUNT_MIN, index=_pdb.Index(q["probe_ids"]).astype(str))
                bead_ok = bead_ok[~bead_ok.index.duplicated()]
            intake = rec

    stage1_meta=None
    if specimen_stop:
        beta = None; sid = a.id or os.path.basename(a.grn or a.betas or "specimen").split("_")[0].split(".")[0]
    elif a.betas:
        import pandas as pd
        d=pd.read_csv(a.betas, index_col=0).iloc[:,0].dropna(); beta=d.to_dict()
        sid=a.id or os.path.basename(a.betas).split(".")[0]
    elif a.grn and a.red and platform_stop:
        beta = None; sid = a.id or os.path.basename(a.grn).split("_")[0]
    elif a.grn and a.red:
        try:
            from stage_1_idat_calibration import calibrate_idat_to_beta
        except ImportError:
            for c in (os.path.join(BIO,"MethylPhys/chain"), os.path.join(BIO,"MethylPhys","Reproduction_Kit")):
                sys.path.insert(0,c)
            from stage_1_idat_calibration import calibrate_idat_to_beta
        print("Stage 1: calibrating the IDAT pair (methylprep noob) - about 25 s", flush=True)
        sid=a.id or os.path.basename(a.grn).split("_")[0]
        try:
            b,meta=calibrate_idat_to_beta(a.grn,a.red,return_mask=True)
        except ValueError as e:
            if "Unknown array type" not in str(e): raise
            b = meta = None   # an array type methylprep cannot calibrate (EPIC v2 read without intake): refused, not a crash
            platform_stop = f"array type not calibrated by Stage 1 ({e}): the chain reads EPIC v1 arrays only; nothing is scored."
            print("  PLATFORM_REFUSED - " + platform_stop, flush=True)
            _why(intake, "platform (Stage 1)", "refused", str(e)[:160], "an EPIC v1 array", "Stage 1's calibrator and the chain's EPIC v1 references",
                 "Stage 1 could not calibrate this array type, so there are no values to read", "read an EPIC v1 array")
        except (EOFError, OSError) as e:
            # the IDAT bytes could not be read (truncated or corrupt file): the specimen's files, not the chain - a named stop, not a traceback
            print(f"  QUARANTINE_CORRUPT_IDAT - Stage 1 could not read the IDAT pair: {type(e).__name__}: {e}", flush=True)
            _why(intake, "Stage 1 calibration (reading the IDAT pair)", "stopped", f"{type(e).__name__}: {str(e)[:160]}", "both IDAT files read to their end",
                 "fixed rule: a file the calibrator cannot read has no trustworthy values", "the files are truncated or damaged",
                 "download the pair again and compare its checksum with the source's; re-run")
            print("\nQUARANTINE - the chain stops here and nothing is scored.", flush=True)
            sys.exit(2)
        if b is None:
            beta = None
        else:
            b=b.iloc[:,0] if hasattr(b,"columns") else b
            beta=b.dropna().to_dict()
            stage1_meta=meta
        det=(meta or {}).get("detection") or {}
        if det.get("detection_available"):
            print(f"Stage 1: {det['n_detected']:,} of {det['n_probes']:,} probes detected ({det['pct_detected']*100:.2f} %); {det['n_masked']:,} at background removed", flush=True)
        if intake is not None and meta is not None:
            # Stage 1's own numbers are recorded beside the Stage 0 record, never over it: the gate above was decided on the
            # hand-off values (0.4 controls per matched pair, 0.5 detection p <= 0.01 against the negative-control background,
            # 0.6 bead counts, 0.7 call rate on both). Stage 1 adds: control medians, poobah (p <= 0.05) detection, and a call rate
            # on poobah AND the extracted bead mask. Recorded, not gated.
            import stage_0_intake as S0, numpy as _np
            # 2026-10-21 (Chain Decoder finding F16): Stage 1's two "bisulfite" medians are of two different control sets (all BS Conversion I
            # probes in green, all BS Conversion II in red), not a matched-pair conversion efficiency, so they are recorded and not graded here;
            # the conversion efficiency is Stage 0's, from each matched pair in its own channel (stage_0_1_qc_handoff).
            _c1 = {k: v for k, v in (meta.get("controls") or {}).items() if not k.startswith("bisulfite_conversion_")}
            _gradable = any(k in _c1 for k in ("hyb_high_median", "hyb_low_median", "extension_meth_median", "extension_unmeth_median"))
            cv = S0.validate_control_probes(_c1) if _gradable else {"ctrl_qc": "recorded, not graded (Stage 1 records control medians that no Stage 0 rule reads)", "metrics": _c1, "flags": []}
            s1 = {"ctrl_qc": cv["ctrl_qc"], "ctrl_metrics": cv["metrics"], "ctrl_flags": cv["flags"], "detection_statistic": "poobah p <= 0.05",
                  "bisulfite_note": "Stage 1's bisulfite medians (two different control sets) are recorded in intake.controls and not graded; the conversion efficiency is Stage 0's"}
            intake["controls"] = meta.get("controls")
            dm = meta.get("_detected_mask")
            if det.get("detection_available") and dm is not None:
                v = S0.validate_detection_p(_np.where(dm.to_numpy(bool), 0.0, 1.0))
                s1.update(detection_qc=v["detection_qc"], pct_probes_detected=v["pct_probes_detected_p_le_01"], n_probes=int(len(dm)))
                if bead_ok is not None:
                    common = dm.index.intersection(bead_ok.index)
                    s1["n_probes_bead_aligned"] = int(len(common))
                    if len(common) >= 0.5 * len(dm):
                        cr = S0.validate_call_rate(int((dm.loc[common].to_numpy(bool) & bead_ok.loc[common].to_numpy(bool)).sum()), int(len(common)))
                        s1.update(call_rate=cr["call_rate"], call_rate_status=cr["call_rate_status"])
                    else:
                        s1["call_rate_note"] = "bead mask and Stage-1 probes did not align (< 50 % shared probe names): call rate not computed"
                else:
                    s1["call_rate_note"] = "no extracted bead mask: call rate not computed"
            else:
                s1["detection_qc"] = "NOT_AVAILABLE (no poobah column from Stage 1)"
            intake["stage1_qc"] = s1
            for k in ("detection_qc", "call_rate_status", "ctrl_qc"):
                if str(s1.get(k, "")).startswith(("FAIL", "CALL_RATE_FAIL")):
                    intake.setdefault("flags", []).append(f"STAGE1_{k.upper()}:{s1[k]} (recorded, not gated)")
    else:
        beta = None; sid = a.id or os.path.basename(a.pat or a.site_table).split(".")[0]

    if intake is not None and not platform_stop and not specimen_stop:
        import stage_0_intake as S0
        ref = None
        try:
            import json as _json
            # coverage of the neutrophil identity sites the v3 reading uses
            fl = _json.load(open(os.path.join(BIO, "MethylPhys/chain/Runtime Matrices/Met_A_Floors/metA_floors_v1_3.json")))
            st = set(fl["platforms"].get("EPIC", {}).get("neutrophils", {}).get("sites", []))
            ref = len(st & set(beta)) / max(len(st), 1)
        except Exception:
            ref = None
        intake = S0.step_0_7b_platform_coverage(intake, ref)
        intake = S0.step_0_9_decision_gate(intake, a.intake_log)
        v = intake.get("stage0_verdict")
        if v == "QUARANTINE" and list(intake.get("stage0_hard_fail") or []) == ["hm450_coverage"]:
            # 2026-10-23 (author: read it and flag it; the EPIC-Italy smoke run): on a 450K array the coverage gate protects the commissioned
            # Met-A and C-Score, whose EPIC references a 450K chip only half covers; those readers refuse 450K themselves (conductor_v3,
            # PLATFORM_REFUSED), so the array goes on to the atlas readers, flagged, each with its own coverage. The gate's FAIL stays in the record.
            intake["stage0_verdict"] = "ADVANCE_FLAGGED_450K"; intake["stage0_hard_fail"] = []
            intake.setdefault("flags", []).append(f"HM450_COVERAGE_BELOW_COMMISSIONED_REFERENCE:{intake.get('hm450_reference_coverage')} (the commissioned readers refuse 450K; atlas readers only, flagged)")
            print(f"Stage 0: 450K coverage of the commissioned references {intake.get('hm450_reference_coverage')} (below {S0.HM450_COVERAGE_MIN:g}): the commissioned "
                  "Met-A and C-Score will refuse this array; the atlas readers read it, flagged", flush=True); v = intake["stage0_verdict"]
        print(f"Stage 0 verdict: {v}"
              + (f"  hard failures: {intake.get('stage0_hard_fail')}" if intake.get("stage0_hard_fail") else "")
              + (f"  deferred: {intake.get('stage0_deferred_qc')}" if intake.get("stage0_deferred_qc") else ""), flush=True)
        if v == "QUARANTINE":
            for _x in intake.get("stage0_explained") or []:   # every stop explained (author rule 2026-10-20; Decoder finding F4)
                print(f"\n  WHY: {_x['check']} - {_x['outcome']}\n    measured on this array: {_x['measured']}\n    limit: {_x['limit']}\n"
                      f"    limit comes from: {_x['limit_source']}{' (PROVISIONAL)' if _x['provisional'] else ''}\n    what it means: {_x['means']}\n    what to do: {_x['what_to_do']}", flush=True)
            if not intake.get("stage0_explained"):
                _why(intake, "Stage 0 after calibration (Step 0.7b)", "stopped", f"hard failures {intake.get('stage0_hard_fail')}", "the rule named in the failure",
                     "stage_0_intake", "the calibrated array failed an intake rule", "read the named failure; re-run on a complete EPIC v1 array")
            print("\nQUARANTINE - the chain stops here and nothing is scored. "
                  "Stage 0 rejected the specimen; see the reasons above.", flush=True)
            sys.exit(2)

    import pandas as _pd, json as _json, datetime as _dt, conductor_v3 as C3, report_v4 as R3
    planted_rec = None
    def _panel():   # --cell-panel (2026-10-22): the six blood cells (commissioned), every atlas cell, or a named list (development)
        import stage_v4 as _V4c
        p = (a.cell_panel or "blood").strip()
        if p == "blood": return None
        if p == "atlas": return _V4c.atlas_panel()
        cells = [c.strip() for c in p.split(",") if c.strip()]; have = set(_V4c.atlas_panel()); bad = [c for c in cells if c not in have]
        if bad: sys.exit(f"--cell-panel: not IAM-Atlas v2.1 cell names: {bad}")
        return cells
    if a.dev_plant_territory and beta is not None:   # 2026-10-23 (plan 48): TESTS ONLY, a constructed change at one territory
        import stage_metaa_atlas as _SAt
        _tn, _tf, _ts = a.dev_plant_territory.split(":"); _bt, _nt = _SAt.plant_territory(_pd.Series(beta, dtype="float64"), _tn, float(_tf), float(_ts)); beta = _bt.to_dict()
        a.banner = (a.banner + " | " if a.banner else "") + f"PLANTED (constructed for a test): {_tn} {'gain' if _tn == 'islands' else 'loss'} of {float(_ts):.0%} at {float(_tf):.0%} of the set, {_nt} sites"
        print(f"PLANTED: {a.banner}", flush=True)
    if a.dev_plant and beta is not None:   # 2026-10-22: a constructed loss planted by the chain itself, so a test is the one command end to end
        import stage_metaa_atlas as _SAp, stage_v4 as _V4p
        _pc, _, _pl = a.dev_plant.partition(":"); _pl, _, _scope = _pl.partition(":"); _pl = float(_pl or 0.01); _scope = _scope or "identity"; _b0 = _pd.Series(beta, dtype="float64")
        _mix = str(a.specimen).lower() in ("whole blood", "blood", "peripheral blood", "venous blood", "buffy coat")
        _sh = {r["cell"]: r["share"] for r in (_V4p.stage_d21(_b0, _panel()).get("cells") or [])} if _mix else {}
        _f = float(_sh.get(_pc, 0.0)) if _mix else 1.0
        if _mix and _pc not in _sh: sys.exit(f"--dev-plant {a.dev_plant}: '{_pc}' is not among the cells the IAM-Deconvolver read ({sorted(_sh)})")
        _bp = {"all": _SAp.plant_all, "runs": _SAp.plant_runs}.get(_scope, _SAp.plant)(_b0, _pc, _pl * _f); _n = int((_bp != _b0).sum()); beta = _bp.to_dict()
        planted_rec = dict(cell=_pc, loss=_pl, share=round(_f, 4), applied=round(_pl * _f, 6), sites_moved=_n, scope=_scope,
                           rule="x + loss (0.5 - mu) at " + {"all": "every atlas site the cell has a value (stage_metaa_atlas.plant_all)", "runs": "10 runs of 30 neighboring identity sites in genome order (stage_metaa_atlas.plant_runs)"}.get(_scope, "the cell's identity sites (stage_metaa_atlas.plant)"))
        a.banner = (a.banner + " | " if a.banner else "") + f"PLANTED (constructed for a test): a {_pl:.0%} loss of the {_pc} pattern" + (f" at its share {_f:.4f}" if _mix else "") + f", {_n} sites"
        print(f"PLANTED: {a.banner}", flush=True)
    refs = [float(x) for x in a.slide_ref_A.split(",") if x.strip()] if a.slide_ref_A else None
    if a.slide_ref_table:
        rt = _pd.read_csv(a.slide_ref_table)
        if "A" not in rt.columns: sys.exit(f"--slide-ref-table {a.slide_ref_table}: needs a column A (and C for the C-Score tare)")
        refs = [{k: (None if _pd.isna(r.get(k)) else r.get(k)) for k in ("A", "f_neu", "N", "C", "id", "gsm") if k in rt.columns} for r in rt.to_dict("records")]   # C carried (2026-10-18, LESSONS C26): the C-Score tare reads it
    it = intake or {}
    array_type = it.get("array_type_detected") or it.get("array_type") or a.array_type   # header first, then declared
    if specimen_stop:
        o = {"build": C3.BUILD, "specimen": a.specimen, "scope": "Met-A and the C-Score read the neutrophils; the cell shares cover six blood cells", "array_type": array_type, "refusal": specimen_stop,
             "refusal_code": "SPECIMEN_REFUSED"}
    elif platform_stop:
        o = {"build": C3.BUILD, "specimen": a.specimen, "scope": "Met-A and the C-Score read the neutrophils; the cell shares cover six blood cells", "platform": "EPIC_v2" if "EPIC v2" in platform_stop else None,
             "array_type": array_type, "refusal": platform_stop}
    elif beta is not None and _S0spec.is_plasma(a.specimen):   # 2026-10-22 (steps 39-40): plasma cell-free DNA, read on the full atlas panel, flagged
        o = {"build": C3.BUILD, "specimen": a.specimen, "array_type": array_type if not a._seqv else "sequencing values (development)",
             "scope": "plasma cell-free DNA (development): the IAM-Deconvolver splits it on IAM-Atlas v2.1's full panel and Met-A reads each source it "
                      "finds against the atlas in this sample's own shares; the commissioned Met-A and C-Score read whole blood and are not applied"}
        if a._seqv: o["sequencing_values"] = a._seqv
        if (a.cell_panel or "blood") == "blood": a.cell_panel = "atlas"
    elif beta is not None and _S0spec.is_tissue(a.specimen):   # 2026-10-23: solid tissue, tumor, or a specimen not named (blind runs), on the full atlas, flagged
        o = {"build": C3.BUILD, "specimen": a.specimen, "array_type": array_type if not a._seqv else "sequencing values (development)",
             "scope": "tissue or an unnamed specimen (development): the IAM-Deconvolver splits it on IAM-Atlas v2.1's full panel, so the reading says what "
                      "the sample is made of, and Met-A reads each cell it finds against the atlas in this sample's own shares; the commissioned Met-A and "
                      "C-Score read whole blood and are not applied"}
        if a._seqv: o["sequencing_values"] = a._seqv
        if (a.cell_panel or "blood") == "blood": a.cell_panel = "atlas"
    elif beta is not None and a._seqv:   # 2026-10-22 (step 40): sequencing values; the commissioned array readings are not applied
        o = {"build": C3.BUILD, "specimen": a.specimen, "array_type": "sequencing values (development)", "sequencing_values": a._seqv,
             "scope": "values made from sequencing molecules at IAM-Atlas v2.1's sites (development): the cell shares, Met-A for each cell and the globe read "
                      "them; the commissioned Met-A and C-Score read EPIC v1 arrays and are not applied"}
        # 2026-11-07: the sorted-cell Met-A's cell is set after Stage D21 from the Deconvolver's shares, never from the specimen's words
    elif beta is not None and (_S0spec.atlas_cell_of(a.specimen) or _S0spec.is_isolated(a.specimen)):   # 2026-10-22: an isolated IAM-Atlas v2.1 cell other than neutrophils; 2026-11-07: or any isolated sample ('sorted cells')
        o = {"build": C3.BUILD, "specimen": a.specimen, "array_type": array_type, "atlas_cell": _S0spec.atlas_cell_of(a.specimen),
             "scope": "an isolated " + (_S0spec.atlas_cell_of(a.specimen) or "cell") + " specimen: read by Met-A against IAM-Atlas v2.1 (development.metaa_atlas, not commissioned); "
                      "the commissioned Met-A and C-Score read neutrophils and whole blood and are not applied; the cell shares cover six blood cells"}
        # 2026-11-07: o['atlas_cell'] is the specimen's claim only; the cell read is the Deconvolver's (set after Stage D21)
    elif beta is not None:
        o = C3.run_neutrophil(_pd.Series(beta, dtype="float64"), specimen=a.specimen, ref_A=refs, array_type=array_type, sample_id=sid)
    else:
        o = {"build": C3.BUILD, "specimen": a.specimen, "scope": "Met-A and the C-Score read the neutrophils; the cell shares cover six blood cells", "note": "sequencing input only: no array reading"}
    _z = o.pop("_cscore_z", None)
    if getattr(a, "_thin", None): o["thinned"] = a._thin; o["banner"] = a.banner   # 2026-10-22: a thinned test copy is always recorded
    if getattr(a, "_trim", None): o["trimmed"] = a._trim   # 2026-11-09: the molecules' outer calls left out (development)
    _plat = ("EPIC v2" if (getattr(a, "_epic_v2", None) or str(array_type) == "EPIC_v2") else ("450K" if (o.get("platform") == "450K" or str(array_type) in ("HM450K", "HM450")) else None))
    _450 = bool(beta is not None and o.get("refusal_code") == "PLATFORM_REFUSED" and _plat)
    if _450:   # 2026-12-12: the platform check guarded only the earlier chain's EPIC v1 neutrophil reading (retired on this chain); every array reading
        # here reads IAM-Atlas v2.1 by site name, so a 450K or EPIC v2 array is read on the sites it carries (coverage recorded), and is not refused
        o["platform_coverage"] = f"{_plat} array: read on the IAM-Atlas v2.1 sites it carries ({len(beta):,} values)"
        o.pop("refusal", None); o.pop("refusal_code", None)
        print(o["platform_coverage"], flush=True)
    if beta is not None and (not o.get("refusal") or _450):   # chain v4: the cell shares (D21) and the C-Score drawn on the sphere
        import stage_v4 as V4
        _dsr = None
        if a._seqv and getattr(a, "dev_seq_ref", None):   # 2026-10-30 (plan 35.30): a sequenced sample split on the IAM Sequencing Atlas, flagged
            import stage_seq_atlas as _SQd, stage_metaa_atlas as _SAd
            if getattr(a, "dev_deconv_drop", None): _SQd.DECONV_DROP = tuple(x.strip().replace("_", " ") for x in a.dev_deconv_drop.split(",") if x.strip())   # underscores for spaces (sample lists pass flags unquoted)   # 2026-11-03: diagnosis only
            _dref = getattr(a, "dev_deconv_ref", None)   # 2026-11-04: --dev-deconv-ref, development, diagnosis only; a bare name is a file beside the committed reference
            if _dref and not os.path.exists(_dref): _dref = os.path.join(os.path.dirname(_SQd.DECONV_REF), os.path.basename(_dref))
            if _dref and not os.path.exists(_dref): print(f"--dev-deconv-ref {a.dev_deconv_ref}: not found"); return 2
            if os.path.exists(os.path.join(_SQd.ARRAY_COLS, "mu_part1.parquet")): _SAd.SEQ_ATLAS = _SQd.ARRAY_COLS   # and its in-mix readings against the sequencing atlas's counted levels
            if getattr(a, "dev_seq_counted_mix", False) or (getattr(a, "dev_seq_half_cols", None) and getattr(a, "dev_seq_ref_half", None)):   # 2026-11-20 (edit 226)
                _SAd.COUNTED_MIX = True; o["counted_mix"] = "on: in-mix expectations from the reference's own reads at a common depth (edit 226)"
            if getattr(a, "dev_seq_half_cols", None) and getattr(a, "dev_seq_ref_half", None):   # 2026-11-20 (edit 222): every in-mix reading against one donor half
                _hd = os.path.join(a.dev_seq_half_cols, f"array_sites_half{a.dev_seq_ref_half}")
                if not os.path.exists(os.path.join(_hd, "mu_part1.parquet")): print(f"--dev-seq-half-cols: {_hd} has no mu_part1.parquet"); return 2
                _SAd.SEQ_ATLAS = _hd; import hashlib as _hl
                o["seq_half_columns"] = dict(half=a.dev_seq_ref_half, folder=os.path.basename(_hd), flag="development (edit 222): outside the reference door; checksums recorded here",
                    sha256={f: _hl.sha256(open(os.path.join(_hd, f), "rb").read()).hexdigest() for f in sorted(os.listdir(_hd)) if f.endswith(".parquet")},
                    about=(json.load(open(os.path.join(_hd, f"array_sites_half{a.dev_seq_ref_half}.json"))) if os.path.exists(os.path.join(_hd, f"array_sites_half{a.dev_seq_ref_half}.json")) else None))
            if getattr(a, "dev_v21_cells", None): _SAd.V21_FORCE = {x.strip().replace("_", " ") for x in a.dev_v21_cells.split(",") if x.strip()}   # edit 268
            if getattr(a, "dev_v21_conv", None): _SAd.V21_CONV = a.dev_v21_conv   # edit 269
            _SAd.V21_FALLBACK = bool(getattr(a, "dev_v21_presence", False))   # edit 280: cells only v2.1 holds take no v2.1 levels unless asked
            _SAd.SEQ_LEVEL = getattr(a, "dev_seq_level", None) or _SAd.SEQ_LEVEL   # 2026-10-31: the expectation's level (pooled by default)
            o["v21_levels"] = _SAd.V21_USED   # edit 268: the cells read on v2.1, filled as the readings run
            o["sequencing_ruler"] = dict(deconvolver="IAM Sequencing Atlas" if _dsr else "IAM-Atlas v2.1", in_mix_levels="IAM Sequencing Atlas" if _SAd.SEQ_ATLAS else "IAM-Atlas v2.1 in sequencing units",
                                         metaa_sites="chosen on IAM-Atlas v2.1 (one instrument, one set of sites)", flag="development (plan 35.30)")
        _bv3 = _nv3 = _bv3_fit = None
        if a._seqv and a.pat:   # WIRE-DECONV (2026-12-09; author: 'no old atlas, no old anything'): every sequencing sample identified on Atlas_IAMCell_v3,
            import stage_seq_atlas as _SQv3, stage_law_sphere as _LSv3   # its levels from the chain's own per-CpG counts (the same counts the Law Sphere reads)
            _dsr = _SQv3.deconv_reference_v3()
            if _dsr is not None:
                def _cnt_v3():
                    import gzip as _gz; _r = _LSv3.load_ref(); _um = _LSv3.unit_map(_r["isl_first"], _r["isl_last"], _r["block"], _r["n"])
                    _cc = _LSv3.count_pat_cpg(_gz.open(a.pat, "rt") if a.pat.endswith(".gz") else open(a.pat), _r["n"]); _C = _LSv3.to_units(_cc, _um); _C["_cpg"] = _cc; return _C
                _Cv3 = __import__("stage_prefetch").share("law_sphere", _cnt_v3)
                _bv3, _nv3 = _SQv3.levels_at(_dsr[1], _Cv3["_cpg"])
            o["sequencing_ruler"] = dict(deconvolver="Atlas_IAMCell_v3 (74 cell types)" if _dsr is not None else "NOT AVAILABLE: Runtime Matrices/IAMCell_v3/deconv_reference_v3.parquet missing",
                                         markers=(len(_dsr[1]) if _dsr is not None else 0), markers_read=(len(_bv3) if _bv3 else 0))
        if getattr(a, "dev_seq_end_cal", False) and a._seqv:   # 2026-11-12 (development, the eighth form): the library's end error taken out of every level, before the shares
            try:
                import stage_metaa_atlas as _SAec; _b0ec = _pd.Series(beta, dtype="float64")
                _r0 = V4.stage_d21(_b0ec, _panel(), sequencing=True, seqref=_dsr, counts=None).get("cells") or []
                _sh0 = {r_["cell"]: r_["share"] for r_ in _r0 if (r_.get("share") or 0) >= 0.01}
                if _SAec.SELFCAL is None: raise RuntimeError("--dev-seq-end-cal needs --dev-seq-self-cal (the library's end calls)")
                _rt = _SAec.agree_rates(list(_sh0), a._seqc, _SAec.SELFCAL, shares=_sh0)
                _bec, _rep = _SAec.end_corrected_levels(_b0ec, a._seqc, _SAec.SELFCAL, _rt)
                o["end_cal"] = dict(_rep, first_pass_cells=_sh0, rates=_rt, flag="DEVELOPMENT (DEV-ATLAS-V21-01, the eighth self-calibration form)")
                if _rep.get("applied"): beta = _bec.to_dict()
                print("Stage E (development): the library's end error taken out of every level: " + (f"unmarked {_rep['unmarked']}, marked {_rep['marked']}, mean level change {_rep['mean_level_change']}" if _rep.get("applied") else "not applied: " + str(_rep.get("reason"))), flush=True)
            except Exception as e: o["end_cal"] = {"applied": False, "reason": f"{type(e).__name__}: {str(e)[:200]}"}; print("Stage E: not applied: " + o["end_cal"]["reason"], flush=True)
        if getattr(a, "dev_curve_cal", False) and not a._seqv:   # 2026-11-08 (development): each design's response on the array's own calibrators, before the shares
            try:
                import stage_t_selftare as _STcc; _b0cc = _pd.Series(beta, dtype="float64")
                _c0 = [r_["cell"] for r_ in (V4.stage_d21(_b0cc, _panel()).get("cells") or []) if (r_.get("share") or 0) >= 0.01]
                import stage_metaa_atlas as _SAcc; _bcc, o["curve_cal"] = _STcc.curve_cal(_b0cc, _c0, _SAcc._ruler()[0].to_dict())   # the full design table (2026-11-09: the self-tare's 6,963 anchors only, at first; my error); o["curve_cal"]["flag"] = "DEVELOPMENT (DEV-METAA-HEALTHY-01)"
                if any((x or {}).get("mapped") for x in o["curve_cal"]["designs"].values()): beta = _bcc
                print("Stage C: each design's response on its own calibrators: " + "; ".join(f"{k} {v.get('levels', 0)} levels, largest {v.get('largest_correction')}" if v.get("mapped") else f"{k} not mapped" for k, v in o["curve_cal"]["designs"].items()), flush=True)
            except Exception as e: o["curve_cal"] = {"mapped": False, "reason": f"{type(e).__name__}: {str(e)[:160]}"}
        print("Stage D21: cell shares against " + ("Atlas_IAMCell_v3" if _dsr else "IAM-Atlas v2.1 (arrays)"), flush=True)
        _beta_raw = _beta_fit = None   # edit 276
        if a.pat and getattr(a, "_seqv", None) and not getattr(a, "no_lab_correction", False):   # edit 246 (F275): the laboratory correction from the sample's own reads
            try:
                import stage_conv_corr as _CCv
                a._site_counts = __import__("stage_prefetch").get("site_counts", lambda: _site_counts(a.pat)); _beta_raw = beta; beta, o["lab_correction"] = _CCv.apply_levels(beta, a._site_counts, _CCv.load_ref(), clip=False)   # edit 276 (F302)
                if o["lab_correction"].get("applied"):
                    _beta_fit = beta; beta = ({k: (None if v is None else min(1.0, max(0.0, v))) for k, v in beta.items()} if (hasattr(beta, "items") and not hasattr(beta, "clip")) else beta.clip(0, 1))
                    import stage_metaa_atlas as _SAl; _SAl.LAB = dict(q_sample=o["lab_correction"]["q_sample"], q_atlas=o["lab_correction"]["q_atlas"])
                    o["lab_correction"]["applied_as"] = "level fits (Deconvolver readings): corrected levels unclipped; array entropy family: the sample's own levels against expectations put on its conversion; other readings: corrected levels clipped to [0, 1] (edit 276)"
                else: _beta_raw = None
                if o["lab_correction"].get("applied"): print(f"Laboratory correction: the sample's false-mark rate {o['lab_correction']['q_sample']:.5f}, the atlas's {o['lab_correction']['q_atlas']:.5f}; every site level put on the atlas's scale", flush=True)
            except Exception as _e: o["lab_correction"] = dict(applied=False, status="ERROR", reason=f"{type(_e).__name__}: {str(_e)[:200]}")
        elif a.pat and getattr(a, "_seqv", None): o["lab_correction"] = dict(applied=False, reason="--no-lab-correction (development)")
        if _bv3 is not None:   # WIRE-DECONV: the same laboratory correction on the v3 levels (unclipped for the fit, as edit 276)
            if (o.get("lab_correction") or {}).get("applied"): _bv3_fit, _ = _CCv.apply_levels(_bv3, a._site_counts, _CCv.load_ref(), clip=False)
            else: _bv3_fit = _bv3
        _dsr_id, _lawref = _dsr, None
        if _dsr is not None and _bv3 is not None:   # decision D2 (W_LAWREF met): the main Deconvolver identifies on the law-level reference
            try:
                import stage_deconv_tools as _DTm
                if _DTm.LAW_REFERENCE_MAIN: _dsr_id, _lawref = _DTm.law_reference_v3(_dsr)
            except Exception as _e2: _lawref = dict(reference="measured levels", reason=f"law reference not built: {type(_e2).__name__}: {str(_e2)[:160]}")
        o["cell_shares"] = V4.stage_d21(_pd.Series(_bv3_fit if _bv3_fit is not None else (beta if _beta_fit is None else _beta_fit), dtype="float64"), _panel(), sequencing=bool(a._seqv), seqref=_dsr_id, counts=((_nv3 if _bv3 is not None else a._seqc) if (a._seqv and getattr(a, "dev_seq_noise_weight", False) and (_nv3 if _bv3 is not None else a._seqc) is not None) else None))   # main's weighting: the calls enter the site weights only with --dev-seq-noise-weight (restored 2026-12-11)
        if _lawref is not None and isinstance(o.get("cell_shares"), dict): o["cell_shares"]["reference_levels"] = _lawref
        if a._seqv and _dsr is not None and not getattr(a, "dev_v21_presence", False):   # edit 280: the IAM Sequencing Atlas only
            o["cell_shares_v21"] = dict(status="NOT_RUN", reason="sequenced samples are read against the IAM Sequencing Atlas only; IAM-Atlas v2.1 is the array atlas (on sequenced blood it misreads monocytes and NK as tissue macrophages, presence test its levels are not a healthy ruler for sequencing, F301); development option --dev-v21-presence")
        if a._seqv and _dsr is not None and getattr(a, "dev_v21_presence", False):   # edit 267: which cells are present, also read against IAM-Atlas v2.1 (79 types), development
            try:
                import numpy as _np71   # edit 271: the sample's sequencing levels on v2.1's array scale (inverse of the adopted bounded transfer, F108)
                _TB = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doors", "data", "DEV_ATLAS_V21_01", "transfer_bounded_v21.json")))
                _bs = _pd.Series(beta if _beta_fit is None else _beta_fit, dtype="float64"); _ba = _pd.Series(_np71.interp(_bs.fillna(0).to_numpy(), _np71.asarray(_TB["knots_y"], float), _np71.asarray(_TB["knots_x"], float)), index=_bs.index).where(_bs.notna())
                _v21 = V4.stage_d21(_ba, _panel(), sequencing=True, seqref=None); _v21["sample_levels"] = "on v2.1's array scale: inverse of the adopted bounded transfer (transfer_bounded_v21.json)"
                _v21u = V4.stage_d21(_bs, _panel(), sequencing=True, seqref=None)
                o["cell_shares_v21_unconverted"] = {"cells": [c for c in (_v21u.get("cells") or []) if (c.get("share") or 0) >= 0.01], "note": "the same reading on the sequencing levels as they are (before edit 271), kept for the presence test"}
                _v21["commissioning"] = {"status": "DEVELOPMENT", "use": "which cells are present in a sequenced sample, against IAM-Atlas v2.1 (79 types)",
                                         "note": "presence only: every score stays on the IAM Sequencing Atlas; under test on known answers"}
                _v21["purpose"] = "presence"; o["cell_shares_v21"] = _v21
                try:
                    import stage_metaa_atlas as _SAf   # edit 270: the v2.1-only cells found here may take v2.1 levels
                    _SAf.V21_FOUND = {c["cell"] for c in (_v21.get("cells") or []) if (c.get("share") or 0) >= 0.01 and _SAf._in_v21(c["cell"]) and not (_SAf.SEQ_ATLAS and _SAf._in_seq_atlas(c["cell"]))}
                    _v21["v21_only_found"] = sorted(_SAf.V21_FOUND)
                except Exception as _e270: _v21["v21_only_found"] = f"not set: {type(_e270).__name__}"
                _f21 = [c["cell"] for c in (_v21.get("cells") or []) if (c.get("share") or 0) >= 0.01]
                _seqn = {c["cell"] for c in (o.get("cell_shares") or {}).get("cells", []) if (c.get("share") or 0) >= 0.01}
                print("Stage D21 (development): also against IAM-Atlas v2.1 for which cells are present: " + ", ".join(f"{c['cell']} {c['share']:.3f}" for c in (_v21.get("cells") or []) if (c.get("share") or 0) >= 0.01)
                      + ("; found only here: " + ", ".join(sorted(set(_f21) - _seqn)) if set(_f21) - _seqn else ""), flush=True)
            except Exception as _e21: o["cell_shares_v21"] = {"status": "ERROR", "reason": f"{type(_e21).__name__}: {str(_e21)[:200]}"}
        if not a._seqv and (a.cell_panel or "blood") != "blood":   # 2026-11-09: the commissioned six-cell reading beside the atlas panel's
            try: o["cell_shares_blood6"] = dict(V4.stage_d21(_pd.Series(beta if _beta_fit is None else _beta_fit, dtype="float64"), None), note="the six blood cells the IAM-Deconvolver is commissioned on, beside the atlas panel the chain reads with")
            except Exception as e: o["cell_shares_blood6"] = {"reason": f"{type(e).__name__}: {str(e)[:160]}"}
        import stage_0_intake as _S0L   # 2026-11-07 (the Deconvolver decides): the specimen's claim checked against what Stage D21 found, recorded
        o["label_check"] = _S0L.label_check(a.specimen, o["cell_shares"])
        if not a.dev_metaa_atlas and (_S0spec.atlas_cell_of(a.specimen) or _S0spec.is_isolated(a.specimen)):   # a sorted / isolated route: its single-cell Met-A reads the cell found most of
            a.dev_metaa_atlas = _S0L.chain_cell(o["cell_shares"])
            if a.dev_metaa_atlas: print(f"Sorted-cell Met-A reads {a.dev_metaa_atlas}, the cell the Deconvolver found most of ({o['label_check'].get('note')})", flush=True)
        if a._operator_cell: o["operator_cell"] = dict(a._operator_cell, flag="set by the operator, not by the Deconvolver: not a chain reading of what is in the sample")
        if _dsr is not None and getattr(a, "dev_deconv_drop", None) and isinstance(o["cell_shares"], dict):   # 2026-11-03: the hold-out, flagged
            o["cell_shares"]["held_out"] = dict(cells=list(_SQd.DECONV_DROP), flag="DEVELOPMENT, diagnosis only: these cells were held out of the Deconvolver's reference")
        if _dsr is not None and getattr(a, "dev_deconv_ref", None) and isinstance(o["cell_shares"], dict):   # 2026-11-04: the other reference, flagged
            o["cell_shares"]["reference_file"] = dict(file=os.path.basename(a.dev_deconv_ref), flag="DEVELOPMENT, diagnosis only: read against this Deconvolver reference, not the committed one")
        if _S0spec.is_plasma(a.specimen):   # 2026-11-02 (DEV-ONE-DRAW-01 absorption test 1): the megakaryocyte stand-in, read against the person's own level
            _SI = ("lung interstitial macrophages", "erythrocyte progenitors", "MEP (bone marrow)", "eosinophils"); _sh = {x["cell"]: x["share"] for x in ((o["cell_shares"] or {}).get("cells") or [])}
            if _dsr: o["megakaryocyte_stand_in"] = dict(status="NOT_READ", reason="measured on IAM-Atlas v2.1; the IAM Sequencing Atlas lacks " + ", ".join(c for c in _SI if c not in _dsr[0]["cells"]))
            else: o["megakaryocyte_stand_in"] = dict(share=round(float(sum(_sh.get(c, 0.0) for c in _SI)), 4), cells={c: round(float(_sh.get(c, 0.0)), 4) for c in _SI},
                                                      flag="DEVELOPMENT: the summed shares of the four atlas cells pure megakaryocyte DNA lands on (absorption test 1); it also holds real erythroid and macrophage DNA; read against the person's own level")
        if getattr(a, "dev_shares", None):   # 2026-10-30 (development, diagnosis only): every reading that uses the shares reads these declared shares instead
            _dec = {x.split(":")[0].strip(): float(x.split(":")[1]) for x in a.dev_shares.split(",") if ":" in x}
            o["cell_shares_read"] = o["cell_shares"].get("cells")
            o["cell_shares"]["cells"] = [{"cell": c, "share": round(f, 4), "interval_95": [round(f, 4), round(f, 4)], "status": "development", "declared": True} for c, f in _dec.items()]
            o["cell_shares"]["declared"] = "the shares were declared with --dev-shares for diagnosis; the Deconvolver's own shares are under cell_shares_read"
        if a.dev_provisional and _panel():   # 2026-10-24 (plan 40.18): read and flag, beside the atlas's own shares
            print("Stage D21: a second deconvolution with provisional columns (" + a.dev_provisional + "), flagged", flush=True)
            try: o["cell_shares_provisional"] = V4.stage_d21_provisional(_pd.Series(beta if _beta_fit is None else _beta_fit, dtype="float64"), _panel(), [c.strip() for c in a.dev_provisional.split(",") if c.strip()], sequencing=bool(a._seqv))
            except Exception as e: o["cell_shares_provisional"] = {"flag": "development", "reason": f"not read: {type(e).__name__}: {str(e)[:160]}"}   # 2026-11-15 (PHY-093 synthetic): a development reading that fails is recorded, never stops the run
        _neu_iso = _S0spec.ACCEPTED_SPECIMENS.get(_S0spec.normalise_specimen(a.specimen)) == "isolated neutrophils"   # 2026-11-09: sorted neutrophils get the atlas readings too (the first commissioning's branch still runs)
        _atlas_spec = (str(a.specimen).lower() in ("whole blood", "buffy coat") or _S0spec.is_plasma(a.specimen) or _S0spec.is_tissue(a.specimen) or _S0spec.is_isolated(a.specimen) or _S0spec.atlas_cell_of(a.specimen) or _neu_iso)
        if getattr(a, "dev_old_readings", False) and _atlas_spec and not (o["cell_shares"] or {}).get("cells"):   # 2026-10-25: say why the atlas readings did not run, instead of leaving them out
            _withheld_why = "not read: the cell shares were withheld (" + str((o["cell_shares"] or {}).get("withheld") or (o["cell_shares"] or {}).get("reason") or "no shares") + ")"
            for _k in ("met_a_each_cell", "met_a_whole", "territories", "cscore_each_cell"): o[_k] = {"flag": "development", "reason": _withheld_why}
        if getattr(a, "dev_old_readings", False) and (o["cell_shares"] or {}).get("cells") and (str(a.specimen).lower() in ("whole blood", "buffy coat") or _S0spec.is_plasma(a.specimen) or _S0spec.is_tissue(a.specimen) or _S0spec.is_isolated(a.specimen) or _S0spec.atlas_cell_of(a.specimen) or _neu_iso):   # 2026-10-22: Met-A for each cell, read and flagged (development); 2026-10-25: isolated atlas cells too (the cord-blood B cells read no Met-A)
            try:
                import stage_metaa_atlas as SA, stage_t_selftare as _ST
                _bs, _inf = (None, None) if a._seqv else _ST.selftare_map(_pd.Series(beta, dtype="float64"))   # the self-tare maps array designs; not sequencing
                if getattr(a, "dev_one_scale", False) and _bs is not None:   # 2026-11-09 (development): one scale; the old path's reading kept beside it
                    try: o["met_a_each_cell_selftare"] = SA.read_in_mix(_bs, {r["cell"]: r["share"] for r in o["cell_shares"]["cells"]}); o["met_a_each_cell_selftare"]["flag"] = "the self-tare path, for comparison (development)"
                    except Exception as e: o["met_a_each_cell_selftare"] = {"reason": f"{type(e).__name__}: {str(e)[:160]}"}
                    _bs = None
                _shr_d = {r["cell"]: r["share"] for r in o["cell_shares"]["cells"] if r.get("share")}   # edit 236: Met-A's tare on sequencing
                _tare_on = bool(a._seqv and _S0spec.is_isolated(a.specimen))   # edit 236: sorted, isolated or purified sequenced samples only
                if _tare_on: _shr_d, o["met_a_tare"] = SA.tare_shares(_shr_d, declared=_S0spec.atlas_cell_of(a.specimen), support={r["cell"]: (r.get("interval_95") or [0, 0])[0] for r in o["cell_shares"]["cells"]})
                o["met_a_each_cell"] = SA.read_in_mix(_bs if _bs is not None else _pd.Series(beta if _beta_raw is None else _beta_raw, dtype="float64"), _shr_d, counts=getattr(a, "_seqc", None))
                o["met_a_each_cell"]["values"] = "Stage 1, then Stage T step 1 (self-tare II)" if _bs is not None else ("Stage 1, one scale with the array's own line (--dev-one-scale, development)" if getattr(a, "dev_one_scale", False) else ("sequencing values (stage_seq_values); the self-tare is for arrays only" if getattr(a, "_seqv", None) else "Stage 1 (Stage T step 1 could not run)"))
                _vals = _bs if _bs is not None else _pd.Series(beta if _beta_raw is None else _beta_raw, dtype="float64"); _shr = {r["cell"]: r["share"] for r in (o.get("cell_shares") or {}).get("cells") or [] if r.get("share")}
                if _tare_on: _shr = _shr_d   # edit 236: every Met-A reading of a sorted sequenced sample uses Met-A's tare mix
                # 2026-11-07: removed the 10-28 override that set a 'sorted X' sample's mix to 100 % X; every reading here uses the Deconvolver's shares
                if (_S0spec.atlas_cell_of(a.specimen) or _S0spec.is_isolated(a.specimen) or _neu_iso): o["whole_sample_reference"] = "the atlas in the cell shares the Deconvolver measured in this sample, not the declared cell"
                a._cell_dep = {r["cell"]: SA.departure_in_mix(_vals, _shr, r["cell"]) for r in o["met_a_each_cell"].get("cells", []) if r.get("A") is not None}   # for the globe (2026-10-22)
                try: o["cscore_each_cell"] = SA.cscore_limits(SA.cscore_in_mix(_vals, _shr, a._cell_dep), o.get("array_type"))   # 2026-10-23 (41.2, 41.3); 2026-10-27: each reading's healthy limit
                except Exception as e: o["cscore_each_cell"] = {"flag": "development", "reason": f"{type(e).__name__}: {e}"[:200]}
                if a.dev_metaa_allsites: o["met_a_each_cell_allsites"] = SA.read_in_mix_allsites(_vals, _shr)
                _rv, o["atlas_ruler"] = (None, {"reason": "sequencing values are not mapped" if a._seqv else "the atlas ruler is off (--dev-ruler turns it on; development)"}) if (a._seqv or not a.dev_ruler) else _ST.ruler_map(_pd.Series(beta, dtype="float64"))   # 2026-10-23: the atlas ruler
                _vr = _rv if _rv is not None else _vals
                SA.WHOLE_SITE_OUT = (re.sub(r"(_bundle)?\.json$", "", a.bundle) + "_whole_sites.csv.gz") if getattr(a, "dev_whole_sites", False) and a.bundle else None   # 2026-10-31
                SA.TERR_SITE_OUT = (re.sub(r"(_bundle)?\.json$", "", a.bundle) + "_terr_sites.csv.gz") if getattr(a, "dev_terr_sites", False) and a.bundle else None   # 2026-11-01
                SA.TERR_COUNTED = bool(getattr(a, "dev_terr_counted", False)); SA.TERR_HALF = getattr(a, "dev_seq_ref_half", None)   # 2026-11-01: the islands from the reference's own reads
                if getattr(a, "dev_terr_counts", None): import stage_seq_atlas as _SQtf; _SQtf.TERR_FILE = a.dev_terr_counts   # 2026-11-01: a constructed island counts file
                try: o["met_a_whole"] = SA.read_whole(_vr, _shr, counts=getattr(a, "_seqc", None), raw=(_vals if _rv is not None else None)); o["met_a_whole"]["state"] = "on the atlas ruler" if _rv is not None else "untared"   # 2026-10-23: Met-A for the whole sample over every atlas site (development, flagged; on by default)
                except Exception as e: o["met_a_whole"] = {"flag": "development", "reason": f"{type(e).__name__}: {e}"[:200]}
                if getattr(a, "_seqc", None) is None:   # 2026-11-07: each cell's reading gets the same healthy prediction (the array's own line and noise)
                    try: o["met_a_each_cell"] = SA.cell_prediction(o.get("met_a_each_cell"), _vals, _shr, ((o["met_a_whole"] or {}).get("healthy_prediction") or {}).get("blur"))
                    except Exception as e: (o.get("met_a_each_cell") or {}).update(prediction_rule=f"not made: {type(e).__name__}: {str(e)[:120]}")
                if a.dev_territories:   # 2026-10-23 (plan 48): disorder at cancer's own territories, against the atlas in this sample's mix
                    try: o["territories"] = SA.territory_reading(_vr, _shr, counts=getattr(a, "_seqc", None)); o["territories"]["state"] = o["met_a_whole"].get("state")
                    except Exception as e: o["territories"] = {"flag": "development", "reason": f"{type(e).__name__}: {e}"[:200]}
                    if getattr(a, "_seqc", None) is None and isinstance(o.get("territories"), dict):   # 2026-11-09: the territories get the same healthy prediction (the array's own line and noise)
                        try: o["territories"] = SA.territory_prediction(o["territories"], _vals, _shr, ((o["met_a_whole"] or {}).get("healthy_prediction") or {}).get("blur"))
                        except Exception as e: o["territories"]["prediction_rule"] = f"not made: {type(e).__name__}: {str(e)[:120]}"
                if a.dev_metaa_specific:   # 2026-10-22 (39.9): the same reading on sites held by each cell and not by the others
                    o["met_a_each_cell_specific"] = {d.strip(): SA.read_in_mix(_vals, _shr, counts=getattr(a, "_seqc", None), specific=float(d)) for d in a.dev_metaa_specific.split(",") if d.strip()}
            except Exception as e: o["met_a_each_cell"] = {"flag": "development", "reason": f"{type(e).__name__}: {e}"[:200]}
        if getattr(a, "_seqv", None) and getattr(a, "dev_old_readings", False):   # 2026-11-20 (edit 224): on sequencing every atlas-referenced reading states its reference (no same-run tare)
            import stage_metaa_atlas as _SAr; o["reference_changed"] = _SAr.sequencing_reference(o)
        _m, _c, _t = o.get("met_a") or {}, o.get("met_a_cscore") or {}, o.get("tare") or {}
        _rd = "    ".join(x for x in (("" if str(_m.get("state", "")).startswith("withheld") else f"Met-A {_t['A_rel']:.3f} (tared)" if _t.get("A_rel") is not None else (f"Met-A {_m['A']:.3f}" if _m.get("A") is not None else "")),
                                     (f"C-score {_c['C_rel']:.2f} (tared)" if _c.get("C_rel") is not None else (f"C-score {_c['C']:.2f}" if _c.get("C") is not None else ""))) if x)
        o["banner"] = a.banner
        if planted_rec: o["planted"] = planted_rec
        _zseq = None   # 2026-11-19 (edit 177): a sequenced sample has no array C-Score map; the sky draws the sequencing C-Score's whole-genome departures
        if _z is None and getattr(a, "_seqv", False) and isinstance(o.get("cscore_each_cell"), dict) and (o["cscore_each_cell"].get("whole_genome") or {}).get("C") is not None:
            try:
                import stage_metaa_atlas as _SAz; _zseq = _SAz.cscore_whole_departures(_vals, _shr)
            except Exception: _zseq = None
        if getattr(a, "dev_old_readings", False): o["cscore_sky"] = V4.cscore_sky(_z if _z is not None else _zseq, os.path.splitext(os.path.abspath(a.out))[0] + "_cscore_sky.png", title=f"{sid}: C-Score departures on the sphere" + ("" if _z is not None or _zseq is None else " (sequencing, whole genome, against the atlas in this sample's shares)"), readings=_rd)
        if _z is None and _zseq is not None and isinstance(o.get("cscore_sky"), dict): o["cscore_sky"]["map"] = "sequencing C-Score whole-genome departures (development; edit 177)"
        if _z is not None and getattr(a, "dev_old_readings", False):   # 2026-10-18: the healthy neutrophil of IAM-Atlas v2.1 at the same sites, same pixels, drawn beside the sample's sky
            import report_figs_v4 as RF
            try: o["atlas_sky"] = RF.atlas_sky_png(os.path.splitext(os.path.abspath(a.out))[0] + "_atlas_sky.png", list(_z.index), "neutrophils",
                                                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1"), V4.nest_pix2ang,
                                                    title="Healthy neutrophils, IAM-Atlas v2.1, at Met-A's 6,000 neutrophil sites (the C-Score's sites)")
            except Exception as e: o["atlas_sky"] = {"drawn": False, "reason": f"{type(e).__name__}: {e}"[:200]}
            try: o["changes_sky"] = RF.changes_sky_png(os.path.splitext(os.path.abspath(a.out))[0] + "_changes_sky.png", _z, "neutrophils",   # the overlay (2026-10-18)
                                                       os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1"), V4.nest_pix2ang, readings=_rd)
            except Exception as e: o["changes_sky"] = {"drawn": False, "reason": f"{type(e).__name__}: {e}"[:200]}
        if getattr(a, "dev_old_readings", False):   # decision D18 (2026-12-10): the older globe and information sphere, off the button
          try:   # the turning globe in the HTML report (2026-10-21, step 13d): sample, its healthy reference, the difference, Met-A's departures
            import report_globe_v4 as RG
            if getattr(a, "_seqv", False) and getattr(a, "dev_seq_ref", None) and not getattr(a, "dev_globe_v21", False):   # 2026-11-01 (plan 35.30): a sequenced sample's globe and information sphere against the IAM Sequencing Atlas
                import stage_seq_atlas as _SQg; RG.use_atlas(_SQg.SPHERE_DIR, "IAM Sequencing Atlas (development)")
            _g = RG.build(_pd.Series(beta, dtype="float64"), a.specimen, {r["cell"]: r["share"] for r in (o.get("cell_shares") or {}).get("cells") or []}, z=_z,
                           fractions=(o.get("composition") or {}).get("fractions"),
                           sex=(intake or {}).get("declared_sex") or (intake or {}).get("predicted_sex"), out_html=os.path.splitext(os.path.abspath(a.out))[0] + "_globe.html",
                           cell_departures=getattr(a, "_cell_dep", None), counts=getattr(a, "_seqc", None) if getattr(a, "dev_seq_ref", None) and not getattr(a, "dev_globe_v21", False) else None)
            _bf = _g.pop("_blocks_fixed", None)   # edit 310
            if _bf is not None and getattr(a, "globe_blocks_out", None):
                import numpy as _npb; _npb.savez_compressed(a.globe_blocks_out, block=_bf["block"], n_measured=_bf["n_measured"], mean_z=_bf["mean_z"], first_site=_bf["first_site"].astype(str)); _g["blocks_file"] = os.path.basename(a.globe_blocks_out)
            _fr = _g.pop("fragment", ""); _spec = _g.pop("spec", None); o["_globe_prose"] = _g.pop("prose", ""); _sites = _g.pop("_sites", None); _sfloor = _g.pop("_sites_floor", None)
            if getattr(a, "_seqv", False) and getattr(a, "dev_seq_ref", None):   # 2026-11-01 (plan 35.30): the sequencing atlas's sphere columns pool every input donor
                _ins = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doors", "data", "DEV_ATLAS_V21_01", "seq_atlas", "seq_atlas_inputs.csv")
                if os.path.exists(_ins) and str(a.id).strip() in set(_pd.read_csv(_ins).gsm.astype(str).str.strip()):
                    _g["reference_includes_this_sample"] = True; _g["flag"] = "this sample is one of the IAM Sequencing Atlas's own donors, so its globe and information-sphere reference include it: not a self-free reading"
            if a.dev_info_sphere and _sites is None: o["info_sphere"] = {"reason": "the globe was not drawn, so there is no site-by-site change to place: " + str((o.get("globe") or {}).get("reason") or "")[:160]}   # 2026-10-23: never skip silently
            if a.dev_info_sphere and _sites is not None:   # 2026-10-23 (DEV-SPHERE-01, plan 35.2): the same change, on the information sphere
                try:
                    import stage_info_sphere as IS, info_sphere_viewer as ISV
                    _lay = IS.load_layout(); _id, _zg, _sm, _rf = _sites
                    _r, _x, _lit, _sg = IS.sample_reading(_pd.Series(_zg, index=_id), _lay, IS.FAMILIES, _pd.Series(_sm, index=_id), _pd.Series(_rf, index=_id), floor_by_id=(_pd.Series(_sfloor, index=_id) if _sfloor is not None else None))
                    _ch = [g for g in _r["territories"] if g["changed"]]
                    _fix = (f"Changed: {_r['territories_changed']} of {_r['territories_read']} territories (each family's clearly marking sites, methylated or unmethylated "
                            f"there), beyond the line {_r['line']}. This count is fixed; the slider never changes it.")
                    if _ch: _fix += " " + "; ".join(f"{g['family']}, {'methylated' if g['methylated_there'] else 'unmethylated'} there: {'up' if g['z'] > 0 else 'down'} ({g['z']:+.1f})" for g in _ch) + "."
                    if "fisher_rao_rms_rad" in _r: _fix += f" Distance from its own expected healthy self: {_r['fisher_rao_rms_rad']:.4f} rad (Fisher-Rao, root mean square over {_r['sites_measured']:,} sites)."
                    _ip = os.path.splitext(os.path.abspath(a.out))[0] + "_info_sphere.html"
                    ISV.write(_ip, _lay["X"].astype(float), _lay["cell"].astype(int), _lay["sgn"].astype(int), _lay["size"].astype(float), _lay["margin"].astype(float),
                              [str(c) for c in _lay["cells"]], _lay["cell_family"].astype(int), IS.FAMILIES, "This sample on the information sphere", _ISV_ABOUT,
                              sample=dict(x=_x, lit=_lit, sign=_sg, fixed=_fix))
                    _r["html"] = os.path.basename(_ip); _r["label"] = "DEVELOPMENT - not commissioned (DEV-SPHERE-01)"; o["info_sphere"] = _r
                except Exception as e: o["info_sphere"] = {"drawn": False, "reason": f"{type(e).__name__}: {e}"[:200]}
            if a.explorer_spec and _spec:   # 2026-10-22: the Globe Explorer takes this file as written; it never redraws a sample itself (rule 23b-f)
                json.dump(_spec, open(a.explorer_spec, "w")); _g["explorer_spec"] = os.path.basename(a.explorer_spec)
            if _g.get("html"): _fr = _fr.replace("<h2>The sample on the globe, against its healthy reference</h2>", "<h2>The sample on the globe, against its healthy reference</h2>"
                                                 f"<p><a href='{os.path.basename(_g['html'])}'>Open the globe on its own full page</a> (the same layers, larger, on a dark background).</p>", 1)
            o["_globe_html"] = _fr; o["globe"] = _g
          except Exception as e: o["globe"] = {"drawn": False, "reason": f"{type(e).__name__}: {e}"[:200]}
        if not getattr(a, "_seqv", None) and not (getattr(a, "pat", None) or getattr(a, "bam", None)):   # decision D17 (2026-12-10): arrays after sequencing
            for _k, _what in (("globe", "the Globe"), ("methylation_entropy", "methylation entropy and its headroom (the E rows)")):
                o[_k] = dict(status="WITHHELD", reason=f"{_what} on arrays waits for the array chunk (arrays after sequencing, decision D17)")
            # ===== ARRAY-LAW (array wiring 2026-12-11): the array address map (R09, bundle key array_globe) and the Fisher-Rao angle from the
            # expected state (R10, bundle key array_distance), both against IAM-Atlas v2.1 in the sample's own cell shares (stage_array_law) =====
            _shA = {r["cell"]: r["share"] for r in ((o.get("cell_shares") or {}).get("cells") or []) if r.get("share")}
            if beta is not None and _shA:
                import stage_array_law as _AW; _bA = _pd.Series(beta if locals().get("_beta_raw") is None else locals().get("_beta_raw"), dtype="float64")
                print("The array address map and the Fisher-Rao angle from the expected state (IAM-Atlas v2.1 in this sample's cell shares)", flush=True)
                _moA = (os.path.splitext(os.path.abspath(a.out))[0] + "_array_globe.npz") if getattr(a, "out", None) else None
                _plA = locals().get("array_type")   # ARRAY-LAW round 3: the platform decides which ARRAY-LAW verdicts apply (stage_array_law.expected_state)
                try: o["array_globe"] = _AW.array_globe(_bA, _shA, map_out=_moA, platform=_plA)
                except Exception as e: o["array_globe"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
                try: o["array_distance"] = _AW.array_distance(_bA, _shA, platform=_plA)
                except Exception as e: o["array_distance"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
                try:   # AT14 (decision 2026-12-11): what this array can see, from its own probes (the count; the CpG list stays in memory)
                    _rv = _AW.readable_cpgs(_bA); o["array_visibility"] = {k_: v_ for k_, v_ in _rv.items() if k_ != "cpgs"}
                except Exception as e: o["array_visibility"] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
                print("Arrays on the law where the ARRAY-LAW verdict allows: entropy (R06), clustering (R07), angle to the law (R11), derived physics (R12)", flush=True)
                for _k, _fn in (("array_entropy", _AW.array_entropy), ("array_clustering", _AW.array_clustering),
                                ("array_law_projection", _AW.array_law_projection), ("array_derived", _AW.array_derived)):
                    try: o[_k] = _fn(_bA, _shA, platform=_plA)
                    except Exception as e: o[_k] = dict(status="ERROR", reason=f"{type(e).__name__}: {e}"[:200])
            else:
                for _k in ("array_globe", "array_distance", "array_entropy", "array_clustering", "array_law_projection", "array_derived"):
                    o[_k] = dict(status="NOT_RUN", reason="needs the array's values and the Deconvolver's cell shares")
            # ===== end ARRAY-LAW =====
    if seq and (a.pat or a.bam) and not a.dev_iama_position:   # chain v4 Stage Q2 - IAM-A against the sample's own reference (commissioned 2026-10-17)
        import stage_v4 as V4, stage_q2_selfref as _Q2
        cells = set(_Q2.shape_reference()["cells"])
        _noq2 = None; _noq2c = "NO_CHAIN_CELL"; _auto = a.seq_cell is None
        if a.seq_cell is None:   # 2026-11-07: the cell the Deconvolver found most of among those IAM-A holds a reference for; never the specimen's words
            import stage_0_intake as _S0; _fq = [c for c, _ in _S0.cells_found(o.get("cell_shares"))]
            a.seq_cell = next((c for c in _fq if c in cells), None)
            if a.seq_cell: print(f"Stage Q2: the sequenced cell is {a.seq_cell} (the Deconvolver's; found: {', '.join(_fq[:4])})", flush=True)
            else: _noq2 = ("the Deconvolver found no cell in this sample that IAM-A holds a reference for (found: " + (", ".join(_fq[:4]) or "none")
                           + "); no cell is read from the specimen's words")
        if _auto and not _noq2:   # 2026-11-18 overhaul E2b: a mixture is not read as its largest cell
            import stage_0_intake as _S0m; _mx = _S0m.mixture_check(o.get("cell_shares")); o["mixture_check"] = _mx
            if _mx.get("mixed"): _noq2 = _mx["refusal"]; _noq2c = "MIXED_SAMPLE"; print("Stage Q2: " + _noq2, flush=True)
        src = {"pat": os.path.abspath(a.pat)} if a.pat else {"bam": os.path.abspath(a.bam), "ref_fasta": a.ref_fasta, "assembly": a.assembly}
        if _noq2:
            o["iam_a_intake"] = {"stage": "Q0", "status": "refused", "refusal_code": _noq2c, "refusal": _noq2}
            if a.pat:   # edit 271: the file checks and per-chromosome counts run on a mixture too; only IAM-A is turned away
                import stage_q0_intake as Q0
                print(f"Stage Q0: intake checks on {os.path.basename(a.pat)} (a mixture: IAM-A is not read; the file is still checked)", flush=True)
                _q0m = Q0.intake(a.pat, specimen=a.specimen, cell=a.seq_cell, alignment_qc=a.alignment_qc)
                o["iam_a_intake"].update(checks=_q0m.get("checks", []), measured=_q0m.get("measured"))
                _ff = [c for c in o["iam_a_intake"]["checks"] if c.get("result") == "REFUSED"]
                if _ff: o["iam_a_intake"]["file_checks_failed"] = [f"{c['step']}: {c['value']}" for c in _ff]; print("  file checks failed: " + "; ".join(o["iam_a_intake"]["file_checks_failed"]), flush=True)
                _sxr = Q0.sex_reading(((o.get("iam_a_intake") or {}).get("measured") or {}).get("per_chrom_molecules"), a.sex, a.age); o["sex_reading"] = _sxr
                print(f"Stage Q0: sex read from the molecules: {_sxr.get('read_sex')} (chrX {_sxr.get('x_ratio')}, chrY {_sxr.get('y_ratio')} of the autosomes); declared {a.sex or 'not declared'}: {_sxr.get('check')}", flush=True)
                if _sxr.get("check") == "MISMATCH": o.setdefault("flags", []).append("SEX_MISMATCH")
        elif a.pat:
            import stage_q0_intake as Q0
            print(f"Stage Q0: intake checks on {os.path.basename(a.pat)}", flush=True)
            o["iam_a_intake"] = Q0.intake(a.pat, specimen=a.specimen, cell=a.seq_cell, alignment_qc=a.alignment_qc, selfref_cells=cells)
            _sxr = Q0.sex_reading(((o.get("iam_a_intake") or {}).get("measured") or {}).get("per_chrom_molecules"), a.sex, a.age); o["sex_reading"] = _sxr   # edit 265
            print(f"Stage Q0: sex read from the molecules: {_sxr.get('read_sex')} (chrX {_sxr.get('x_ratio')}, chrY {_sxr.get('y_ratio')} of the autosomes); declared {a.sex or 'not declared'}: {_sxr.get('check')}", flush=True)
            if _sxr.get("check") == "MISMATCH": o.setdefault("flags", []).append("SEX_MISMATCH"); print("  SEX_MISMATCH: the declared sex disagrees with the molecules (a sample swap, a wrong manifest, or loss of chrY); the reading continues and the report flags it", flush=True)
        else:   # 2026-10-20 (Chain Decoder finding F3): say that Stage Q0 did not run and why, instead of leaving no intake record
            o["iam_a_intake"] = {"stage": "Q0", "status": "not run", "reason": "Stage Q0's file checks are written for the .pat format; on an aligned BAM, "
                                 "Stage Q2's counter records the bisulfite conversion failure (non-CpG calls) and the substitution rate (A and T); the "
                                 "rest of the chain reads the molecules"}
            print("Stage Q0: not run on a BAM (its checks are for .pat files); Stage Q2 records conversion and substitution rates", flush=True)
        qi = o.get("iam_a_intake") or {}
        if a.dev_count_only and a.pat:   # 2026-10-22 (to-do 14; read and flag): Stage Q2's count recorded even where intake refuses a reading
            print("Stage Q2: counting only (development, --dev-count-only): held error and its opportunities, flagged", flush=True)
            _c0 = __import__("stage_prefetch").get("q2", lambda: V4.count_sequencing(pat=a.pat))
            o["iam_a_count_only"] = dict(stage="Q2 count (development)", flag="DEVELOPMENT, NOT COMMISSIONED: Stage Q2's count only; no IAM-A reading",
                                         genome=a.dev_count_genome, intake_decision=qi.get("decision"), intake_refusal=qi.get("refusal"),
                                         count={k: _c0.get(k) for k in ("held_err", "held_opp", "loose_share", "tiles", "gain_err", "gain_opp", "mol_n", "mol_low_share", "mol_mid_share", "held_err_length", "held_e_call", "held_by_length", "held_by_distance", "end_damage", "meter", "tc_err", "conv_fail", "conv_fail_lambda", "loss_dispersion", "loss_dispersion_molecules", "coupling", "coupling_err_share", "coupling_pair_share", "coupling_pairs", "loss_runs", "loss_run_ratio", "loss_run_excess_2", "loss_run_excess_3", "held_err_firm_tiles", "held_err_loose_tiles", "tile_line_n", "held_err_by_tile_call")},
                                         note=(None if a.dev_count_genome == "hg19" else "the loose share uses hg19 tiles and has no meaning on " + a.dev_count_genome + "; the held error does not depend on the genome"))
            if a.dev_count_tiles:   # 2026-10-25 (DEV-ERASE-01 graded maintenance test): the held error tile by tile, two independent halves
                import gzip as _gzt, stage_q2_selfref as _Q2t
                with (_gzt.open if str(a.pat).endswith(".gz") else open)(a.pat, "rt") as _fh: _T = _Q2t.count_pat_tile_errors(_fh)
                with (_gzt.open if str(a.pat).endswith(".gz") else open)(a.pat, "rt") as _fh: _C = _Q2t.count_pat_tile_calls(_fh)   # 2026-11-14: each tile's mean call
                with (_gzt.open if str(a.dev_count_tiles).endswith(".gz") else open)(a.dev_count_tiles, "wt") as _fo:
                    _fo.write("chrom,tile,iso_a,opp_a,iso_b,opp_b,calls,mean_call\n")
                    for (c, j), v in sorted(_T.items()):
                        _cc = _C.get((c, j), [0, 0]); _fo.write(f"{c},{j},{v[0]},{v[1]},{v[2]},{v[3]},{_cc[0]}," + (f"{_cc[1] / _cc[0]:.5f}" if _cc[0] else "") + "\n")
                o["iam_a_count_only"]["count_tiles"] = dict(file=os.path.basename(a.dev_count_tiles), tiles=len(_T), tile_cpgs=_Q2t.TILE, halves="even and odd lines of the .pat (no shared molecule)")
                print(f"Stage Q2 held error by tile: {len(_T)} tiles written to {a.dev_count_tiles}", flush=True)
            if a.dev_count_sites:   # 2026-10-24 (step 3 version 2): the same count at Met-A's identity sites only
                _sets_all = [x.strip() for x in str(a.dev_count_sites).split(",") if x.strip()]; _first_set = _sets_all[0]; _cs_all = {}   # 2026-11-16: a comma list, one pass per set of the same file
                for _one_set in _sets_all:
                    a.dev_count_sites = _one_set
                    import gzip as _gz, pyarrow.parquet as _pqs, stage_q2_selfref as _Q2s
                    _K = _pqs.read_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1", "sites_sequencing_key.parquet")).to_pandas()
                    if a.dev_count_sites == "islands":   # 2026-11-15 (register T1): the islands territory, sites every healthy cell type keeps unmarked
                        import stage_metaa_atlas as _SAi
                        _MF = {"sites": list(_SAi.territory_sets()["islands"])}; _what = "the islands territory (stage_metaa_atlas.territory_sets, IAM-Atlas v2.1)"
                    elif a.dev_count_sites == "epitoc2":   # 2026-11-15 (register C3): the mitotic clock's 163 CpGs and 25 CpGs either side in genome order (their islands)
                        _MF = {"sites": _pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Runtime Matrices", "Clock_Sites", "epitoc2_sites.csv"), comment="#").probe.tolist()}
                        _what = "the epiTOC2 mitotic-clock sites (Teschendorff 2020) with 25 CpGs either side (Runtime Matrices/Clock_Sites/epitoc2_sites.csv)"
                    else:
                        _MF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Runtime Matrices", "Met_A_Floors", "metA_floors_v1_3.json")))["platforms"]["EPIC"][a.dev_count_sites]
                        _what = "Met-A's commissioned identity sites (metA_floors_v1_3.json, EPIC)"
                    _K = _K[_K.probe.isin(set(_MF["sites"]))]; _idx = _K.loyfer_cpg_index.dropna().astype(int).tolist()
                    if a.dev_count_sites == "epitoc2": _idx = sorted({i + d for i in _idx for d in range(-25, 26) if i + d >= 1})   # each clock CpG's neighborhood (its island)
                    with (_gz.open if str(a.pat).endswith(".gz") else open)(a.pat, "rt") as _fh: _cs = _Q2s.count_pat_sites(_fh, _idx)
                    o["iam_a_count_only"]["count_sites"] = dict(cell=a.dev_count_sites, sites=_what, n_probes=len(_MF["sites"]), n_with_cpg_index=len(_idx), **_cs)
                    # 2026-10-24 (step 3 version 3): every call at those sites by molecule class, the sites split by the atlas's level in the cell (>= 0.5 held)
                    if a.dev_count_sites not in ("islands", "epitoc2"):
                        _AT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas", "v2.1"); _ids = _pqs.read_table(os.path.join(_AT, "sites.parquet")).column("cpg").to_pylist()
                        _u = next(_pqs.read_table(os.path.join(_AT, f"mu_part{_n}.parquet"), columns=[a.dev_count_sites]).column(0).to_numpy() for _n in (1, 2, 3) if a.dev_count_sites in _pqs.ParquetFile(os.path.join(_AT, f"mu_part{_n}.parquet")).schema.names)
                        _lv = dict(zip(_ids, _u)); _grp = {int(r.loyfer_cpg_index): ("held" if _lv.get(r.probe, 65535) / 1e4 >= 0.5 else "absent") for r in _K.dropna(subset=["loyfer_cpg_index"]).itertuples() if _lv.get(r.probe, 65535) != 65535}
                        with (_gz.open if str(a.pat).endswith(".gz") else open)(a.pat, "rt") as _fh: o["iam_a_count_only"]["count_site_classes"] = _Q2s.count_pat_site_classes(_fh, _grp)
                        print("Stage Q2 molecule classes at the identity sites:", o["iam_a_count_only"]["count_site_classes"], flush=True)
                    print(f"Stage Q2 at {a.dev_count_sites} identity sites: {_cs}", flush=True)
                    _cs_all[_one_set] = dict(o["iam_a_count_only"]["count_sites"])
                a.dev_count_sites = ",".join(_sets_all)
                o["iam_a_count_only"]["count_sites_all"] = _cs_all; o["iam_a_count_only"]["count_sites"] = _cs_all[_first_set]
        if a.pat and getattr(a, "dev_seq_ref", None) and (o.get("cell_shares") or {}).get("cells"):   # 2026-10-30 (plan 35.30): IAM-A in the sample's own mix
            try:
                import gzip as _gzm, stage_q2_selfref as _Q2m, stage_seq_atlas as _SQm
                print("Stage Q2: IAM-A in the sample's mix, against the IAM Sequencing Atlas's held-error reference (development)", flush=True)
                with (_gzm.open if str(a.pat).endswith(".gz") else open)(a.pat, "rt") as _fh: _Tm = _Q2m.count_pat_tile_errors(_fh)
                o["iam_a_mix"] = _SQm.iama_in_mix(_Tm, {r["cell"]: r["share"] for r in o["cell_shares"]["cells"]}, half=getattr(a, "dev_seq_ref_half", None))
            except Exception as e: o["iam_a_mix"] = {"reading": "IAM-A in the sample's mix", "flag": "development", "reason": f"{type(e).__name__}: {e}"[:200]}
        _mixed = _S0spec.is_plasma(a.specimen) or _S0spec.is_tissue(a.specimen) or str(a.specimen).lower() in ("whole blood", "buffy coat")
        if a.dev_count_only and a.bam:   # 2026-11-14 (PHY-091): Stage Q2's count on an aligned BAM, any assembly the reference FASTA carries; it also
            # records the meter's own false marks (bisulfite conversion failure at non-CpG cytosines, conv_fail) and A/T substitutions (sub_err)
            # and, from 2026-11-15 (amendment 2), tc_err: T read as C (top) / A read as G (bottom) at quality >= 20, the substitution that can fake a mark
            import pysam as _psb
            _ch = [c for c in _Q2.AUTOSOMES if c in set(_psb.FastaFile(a.ref_fasta).references)]
            print(f"Stage Q2: counting only on {os.path.basename(a.bam)} ({a.assembly}, {len(_ch)} autosomes), with conversion failure", flush=True)
            _cb = _Q2.count_bam(a.bam, a.ref_fasta, a.workers, a.assembly, chroms=_ch)
            o["iam_a_count_only"] = dict(stage="Q2 count on an aligned BAM (development)", flag="DEVELOPMENT, NOT COMMISSIONED: Stage Q2's count only; no IAM-A reading",
                                         genome=a.assembly, chromosomes=len(_ch), count={k: _cb.get(k) for k in ("held_err", "held_opp", "gain_err", "gain_opp", "loose_share", "tiles",
                                         "conv_fail", "sub_err", "tc_err", "reads", "molecules", "qualifying")})
            print("Stage Q2 count on the BAM:", o["iam_a_count_only"]["count"], flush=True)
            _lm = _Q2.lambda_meter(a.lambda_bam or a.bam, a.lambda_fasta or a.ref_fasta)   # 2026-11-15 (PHY-091 amendment 3): the meter on the lambda spike-in, when the library has one
            o["iam_a_count_only"]["lambda_meter"] = _lm
            print("Stage Q2 lambda meter:", _lm if _lm else "no lambda contig or no lambda reads", flush=True)
        # 2026-12-06 (author: 'there are old guards that will stop things from running and that goes against our test everything policy'): a sample
        # the Deconvolver finds to be a mixture (MIXED_SAMPLE) is READ here too, on the cell-independent self-reference line and the law at the
        # sample's own loose share (A8, control-free), flagged; before, IAM-A counted its molecules and read nothing, and the Law Sphere was skipped.
        # A failed file check still stops the reading.
        elif (qi.get("refusal_code") == "MIXED_SAMPLE" and (a.pat or a.bam) and not qi.get("file_checks_failed")):   # 2026-10-23 (read and flag): a mixed specimen has no single cell's healthy shape, so
            # IAM-A is read on its cell-independent part, the self-reference line (the held error against the one predicted from the sample's own
            # loose share), with the shape check not applied, and flagged; every other intake rule still stops the file
            print("Stage Q2: a mixed specimen: molecules counted; the maintenance error rate is read on IAM's Law at the sample's own loose share, as a whole-sample summary line", flush=True)
            _cnt = __import__("stage_prefetch").get("q2", lambda: V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)) if a.pat and not a.bam else V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)
            _B = _Q2.band(1); _r = _Q2.reading(_cnt) if _cnt.get("held_opp") and _cnt.get("loose_share") is not None else None
            o["iam_a"] = {"stage": "Q2", "reading": "IAM-A", "cell": "mixed specimen (" + str(a.specimen) + ")", "input": src, "A": None,
                          "count": {k: _cnt.get(k) for k in ("loose_share", "held_err", "held_opp", "tiles", "tile_p10", "gain_err", "gain_opp", "mol_n", "mol_low_share", "mol_mid_share", "held_err_length", "held_e_call", "held_by_length", "held_by_distance", "end_damage", "meter", "tc_err", "conv_fail", "conv_fail_lambda", "loss_dispersion", "loss_dispersion_molecules", "coupling", "coupling_err_share", "coupling_pair_share", "coupling_pairs", "loss_runs", "loss_run_ratio", "loss_run_excess_2", "loss_run_excess_3", "held_err_firm_tiles", "held_err_loose_tiles", "tile_line_n", "held_err_by_tile_call")}, "band": {"lo": _B["lo"], "hi": _B["hi"]},
                          "development": "DEVELOPMENT - read and flagged: a mixed specimen, read at the sample's own loose share as a whole-sample summary line"}
            if _r is not None:
                _A = float(_r["A"]); o["iam_a"].update(A=round(_A, 4), predicted=round(_r["predicted"], 6), held_err=round(_r["held_err"], 6), loose_share=round(_r["loose_share"], 4),
                                                       state="Normal" if _B["lo"] <= _A <= _B["hi"] else ("above Normal" if _A > _B["hi"] else "below Normal"))
                o["iam_a"].update({k: (round(float(x), 6) if isinstance(x, float) else x) for k, x in _Q2.derived_reading(_cnt).items()})   # 2026-11-16: the derived line beside
                o["iam_a"]["counting"] = V4.counting_error(_cnt, _A, _B)
                # decision D15 (2026-12-10): the CpG-density standardization (control-built weights) is retired
            else: o["iam_a"]["refusal"] = "no qualifying molecules or tiles in this file: the maintenance error rate is not read"
            if a.pat: o["iam_a"]["sites"] = _lab_sites(a)   # register T1, C3: islands meter and clock sites, in every reading
            if a.dev_genome_globe and a.pat:   # edit 211: the whole-genome globe on mixtures too
                o.setdefault("development", {})["genome_globe"] = _genome_globe(a, _cnt, sid)
            if qi.get("refusal_code") == "MIXED_SAMPLE":   # 2026-12-06: the mixture's own record beside the reading; per-cell scores are the open part
                o["iam_a"].update(mixture=o.get("mixture_check"), cell="mixture (" + ", ".join(f"{g['group']} {g['share']:.0%}" for g in (o.get("mixture_check") or {}).get("groups", [])[:4]) + ")",
                                  per_cell="each found cell's own score on the law is not yet reliable in a mixture (unmixing held error between cells is biased; molecule-level assignment owed); "
                                           "this is the WHOLE-SAMPLE reading against the law at the sample's own loose share, a summary line")
            if getattr(a, "dev_law_sphere", False) and (a.pat or a.bam):   # 2026-12-06: IAM's Law Sphere (A8's control-free reading) on mixtures and mixed specimens too
                try: o.setdefault("development", {})["law_sphere"] = _law_sphere(a, _cnt, o)
                except Exception as _e: o.setdefault("development", {})["law_sphere"] = {"status": "NOT_RUN", "reason": f"{type(_e).__name__}: {_e}"[:240]}
        elif qi.get("refusal_code"):
            o["iam_a"] = {"stage": "Q2", "reading": "maintenance error rate", "cell": a.seq_cell, "A": None, "refusal_code": qi["refusal_code"], "refusal": (f"maintenance error rate not read: {qi['refusal']}" if qi.get('refusal_code') in ('NO_CHAIN_CELL', 'MIXED_SAMPLE') else f"Stage Q0 stopped the file: {qi['refusal']}"), "input": src}
            if qi.get("refusal_code") == "MIXED_SAMPLE" and (a.pat or a.bam):   # edit 239: IAM-A refused as a mixture; every other molecule reading still runs
                _cnt = __import__("stage_prefetch").get("q2", lambda: V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)) if a.pat and not a.bam else V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)
                o["iam_a"]["count"] = {k: _cnt.get(k) for k in ("loose_share", "held_err", "held_opp", "tiles", "tile_p10", "gain_err", "gain_opp", "mol_n", "loss_runs", "loss_run_ratio", "loss_run_excess_2", "loss_run_excess_3")}
                o["iam_a"]["count_note"] = "molecules counted for the other instruments (edit 239); for a mixture the maintenance error rate is a whole-sample summary line (each cell's own score on the law is the answer)"
                if a.pat: o["iam_a"]["sites"] = _lab_sites(a)   # register T1, C3: islands meter and clock sites
                if a.dev_genome_globe and a.pat: o.setdefault("development", {})["genome_globe"] = _genome_globe(a, _cnt, sid)
        else:
            print(f"Stage Q2: counting {os.path.basename(a.pat or a.bam)} (held error and loose share, one pass)", flush=True)
            _cnt = __import__("stage_prefetch").get("q2", lambda: V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)) if a.pat and not a.bam else V4.count_sequencing(pat=a.pat, bam=a.bam, ref_fasta=a.ref_fasta, workers=a.workers, assembly=a.assembly)
            o["iam_a"] = V4.stage_q2(_cnt, a.seq_cell, chemistry=a.seq_chemistry, source=src)
            import stage_coupling as _CP; o["coupling_a"] = _CP.read(o["iam_a"], a.seq_cell)   # 2026-10-28: coupling-A, in development (plan 49.5)
            if a.pat: o["iam_a"]["sites"] = _lab_sites(a)   # register T1, C3: islands meter and clock sites, in every reading
            if a.dev_genome_globe:   # 2026-10-22: the whole-genome globe, drawn by the one command (development)
                o.setdefault("development", {})["genome_globe"] = _genome_globe(a, _cnt, sid)
            if getattr(a, "dev_law_sphere", False):   # edit 205: IAM's Law Sphere (development)
                o.setdefault("development", {})["law_sphere"] = _law_sphere(a, _cnt, o)
    elif seq:   # Stage Q (v3, retired position reading): --site-table, or --pat with --dev-iama-position
        import stage_q_iam_a as Q
        if a.pat:
            if a.seq_pipeline and a.seq_pipeline != Q.PAT_PIPELINE:
                sys.exit(f"--pat is read by the {Q.PAT_PIPELINE} extractor; --seq-pipeline {a.seq_pipeline} does not apply")
            import stage_q0_intake as Q0
            print(f"Stage Q0: intake checks on {os.path.basename(a.pat)}", flush=True)
            o["iam_a_intake"] = Q0.intake(a.pat, specimen=a.specimen, cell=a.seq_cell, alignment_qc=a.alignment_qc)
            _sxr = Q0.sex_reading(((o.get("iam_a_intake") or {}).get("measured") or {}).get("per_chrom_molecules"), a.sex, a.age); o["sex_reading"] = _sxr   # edit 265
            print(f"Stage Q0: sex read from the molecules: {_sxr.get('read_sex')} (chrX {_sxr.get('x_ratio')}, chrY {_sxr.get('y_ratio')} of the autosomes); declared {a.sex or 'not declared'}: {_sxr.get('check')}", flush=True)
            if _sxr.get("check") == "MISMATCH": o.setdefault("flags", []).append("SEX_MISMATCH"); print("  SEX_MISMATCH: the declared sex disagrees with the molecules (a sample swap, a wrong manifest, or loss of chrY); the reading continues and the report flags it", flush=True)
            print(f"Stage Q: extracting per-site copy-error counts from {os.path.basename(a.pat)} ({Q.PAT_PIPELINE})", flush=True)
            T = Q.pat_site_table(a.pat); pipe = Q.PAT_PIPELINE
            src = {"pat": os.path.abspath(a.pat), **{k: T.attrs.get(k) for k in ("n_lines", "n_qualifying_lines", "n_molecules")}}
        else:
            T = _pd.read_csv(a.site_table); pipe = a.seq_pipeline; src = {"site_table": os.path.abspath(a.site_table)}
        qi = o.get("iam_a_intake") or {}
        if qi.get("refusal_code"):
            o["iam_a"] = {"stage": "Q", "reading": "maintenance error rate", "cell": a.seq_cell, "A": None, "refusal_code": qi["refusal_code"],
                          "refusal": (f"maintenance error rate not read: {qi['refusal']}" if qi.get('refusal_code') in ('NO_CHAIN_CELL', 'MIXED_SAMPLE') else f"Stage Q0 stopped the file: {qi['refusal']}"), "input": src}
        else:
            o["iam_a"] = Q.read(T, cell=a.seq_cell, pipeline=pipe, allow_partial=False); o["iam_a"]["input"] = src
            if getattr(a, "iama_ref_table", None):
                _rt = _pd.read_csv(a.iama_ref_table)
                if "A" not in _rt.columns: sys.exit(f"--iama-ref-table {a.iama_ref_table}: needs a column A")
                _rr = [{k: (None if _pd.isna(r.get(k)) else r.get(k)) for k in ("A", "id", "pipeline") if k in _rt.columns} for r in _rt.to_dict("records")]
                o["iam_a"]["tare"] = Q.tare(o["iam_a"], _rr, sample_id=a.id)
            if not a.pat: o["iam_a"]["intake"] = "Stage Q0 not run: a site table carries no molecules to check"
    if getattr(a, "dev_law_sphere", False) and a.pat and "law_sphere" not in (o.get("development") or {}):   # edit 210: samples IAM-A does not read (mixtures)
        try: o.setdefault("development", {})["law_sphere"] = _law_sphere(a, {}, o)
        except Exception as e: o.setdefault("development", {})["law_sphere"] = {"status": "FAILED", "reason": f"{type(e).__name__}: {e}"[:200]}
    # what stage 12b needs from every draw (recorded on every run so a later draw can be compared): the identifier hash and the pipeline
    if a.betas: o["pipeline"] = "chain Stage 1 (beta table)"
    if getattr(a, "_coverage", None): o["pipeline"] = "per-CpG coverage file (counts per CpG; no molecules)"; o["coverage_input"] = a._coverage
    if getattr(a, "_epic_v2", None): o["pipeline"] = "EPIC v2 IDAT pair, calibrated by SeSAMe"; o["epic_v2"] = a._epic_v2
    if a.betas and a.patient_id: o["patient_hash"] = a.patient_id if (len(a.patient_id) >= 16 and a.patient_id.isalnum()) else __import__("hashlib").sha256(a.patient_id.encode()).hexdigest()[:32]
    if a.prior_betas:   # stage 12b - difference map (per-address difference of two draws of one person; the sky drawing is not built)
        import serial_mode as SMd
        def _ctx(b, it, pipe):
            return {"context": {"patient_hash": (it or {}).get("patient_id") or b.get("patient_hash"), "array_type": b.get("array_type"), "pipeline": pipe}}
        pb = _json.load(open(a.prior_bundle)) if a.prior_bundle and os.path.exists(a.prior_bundle) else {}
        now_pipe = (stage1_meta or {}).get("pipeline") or o.get("pipeline")
        prior_pipe = (pb.get("stage1") or {}).get("pipeline") or pb.get("pipeline")
        ok_, why = SMd.check_same_person(_ctx(o, intake, now_pipe), _ctx(pb, pb.get("intake"), prior_pipe)) if pb else (False, "serial mode refused: --prior-bundle not given or not found")
        if not ok_ or beta is None:
            o["difference_map"] = {"stage": "12b", "status": "REFUSED", "reason": (why.replace("patient", "person identifier") if not ok_ else "no beta vector on this draw")}
        else:
            bp = _pd.read_parquet(a.prior_betas).iloc[:, 0] if a.prior_betas.endswith(".parquet") else _pd.read_csv(a.prior_betas, index_col=0).iloc[:, 0]
            bp.index = bp.index.astype(str); bn = _pd.Series(beta, dtype="float64"); bn.index = bn.index.astype(str)
            _d, summ = SMd.delta_sky(bn, bp.astype("float64"))
            o["difference_map"] = {"stage": "12b", "status": "OK", "same_person": why.replace("patient", "person identifier"), "prior_run_id": pb.get("run_id"), **summ,
                                   "note": "per-address beta difference on the addresses both draws measured; no expectation, no sigma; the difference drawn as a sky is not built"}
    _dev_run(a, o, beta, intake)
    # ===== BEGIN SPHERE-GLOBE WIRING (2026-12-10): where the v3 Globe was read, the residual sky on the older atlas leaves the output =====
    if str((o.get("globe") or {}).get("stage", "")).startswith("The Globe on Atlas_IAMCell v3"): (o.get("development") or {}).pop("sky", None)
    # ===== END SPHERE-GLOBE WIRING =====
    if a.save_betas and beta is not None:   # operator option: the calibrated vector this reading was made from, for re-reading without re-calibrating
        _bs = _pd.Series(beta, dtype="float32").rename("beta"); _bs.index.name = "cpg_id"
        os.makedirs(os.path.dirname(os.path.abspath(a.save_betas)), exist_ok=True)
        (_bs.to_frame().to_parquet(a.save_betas) if a.save_betas.endswith(".parquet") else _bs.to_frame().to_csv(a.save_betas))
        o["betas_saved"] = os.path.abspath(a.save_betas)
    o["command"] = [os.path.basename(sys.argv[0])] + sys.argv[1:]
    if getattr(a, "_geo_fetch", None): o["geo_fetch"] = a._geo_fetch   # which file the chain took from GEO, its build and checksum   # for the report's 'run it yourself' section
    cov = _covariates(a)
    o["intake"] = intake; o["intake_skipped"] = bool(a.no_intake); o["sample_id"] = sid; o["covariates"] = cov
    if beta is not None:   # 2026-10-23 (DEV-REPLICATE-01 R2, R3): the calibrated value at a few sites known from the literature, recorded so a replay
        # can check the chain's intake and calibration against a known effect; nothing is scored from them and no reading uses them
        o["control_sites"] = {"flag": "recorded only: calibrated values at known control sites, not a reading",
                              "values": {c: (round(float(beta[c]), 4) if c in beta and beta[c] == beta[c] else None) for c in CONTROL_SITES},
                              "sites": CONTROL_SITES_ABOUT}
    if intake is not None: intake.setdefault("covariates", {}).update(cov)
    if stage1_meta: o["stage1"] = {k: stage1_meta.get(k) for k in ("detection", "n_cpgs", "pipeline")}
    led = a.ledger or os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", "evidence_ledger.jsonl")
    # ===== BEGIN FRAGMENT FAMILY (wiring 2026-12-10; stage_fragments.channel; instrument database AT15 AT17 AT28 B12 B14 B22 B23 B24 B25 B28 C15 K15 K21) =====
    if getattr(a, "pat", None) or getattr(a, "bam", None):   # every sequencing run with molecules or fragments; written to the bundle at fragment_channel
        try:
            import stage_fragments as _SF
            print("The fragment family: fragment ends and lengths (an aligned paired-end BAM) and each molecule's readings on IAM's Law (.pat)", flush=True)
            o["fragment_channel"] = _SF.channel(a, o, locals().get("_cnt"))
        except Exception as _e_sf: o["fragment_channel"] = dict(stage="fragments", status="ERROR", reason=f"{type(_e_sf).__name__}: {_e_sf}"[:300])
    # ===== END FRAGMENT FAMILY =====
    # >>> WIRE_ROWS (2026-12-12): the Law Sphere's input layers on every sample (stage_sphere_inputs; rows V01, V03, V04, V05), under
    # bundle sphere_inputs; an input layer is printed beside the readings and moves no score; a layer without its measured input is written
    # NOT_AVAILABLE with its reason, never left out. (V02, the restore balance by region, waits on the per-site held-error decision.)
    try:
        import stage_sphere_inputs as _SIw, pandas as _pdw
        _Lw = ((o.get("iam_a") or {}).get("count") or {}).get("loose_share")
        if _Lw is None: _Lw = (o.get("bare_side") or {}).get("L")
        _siw = dict(label="input layers of the Law Sphere: measured inputs read beside the readings; no score is moved by them", loose_share=_Lw)
        if getattr(a, "hairpin_pairs", None):
            _hp = _pdw.read_csv(a.hairpin_pairs)
            _siw["dyad_triple"] = _SIw.dyad_triple(_hp["nM"].to_numpy(), _hp["nH"].to_numpy(), _hp["nU"].to_numpy(),
                                                   x=(_hp["x"].to_numpy() if "x" in _hp and _Lw is not None else None), L=_Lw)
        else: _siw["dyad_triple"] = dict(status="NOT_AVAILABLE", reason="no double-stranded pairs given (--hairpin-pairs; ordinary bisulfite reads carry one strand of a molecule)")
        if getattr(a, "nascent", None):
            _nc = _pdw.read_csv(a.nascent); _g = _nc.groupby("hours")[["meth", "calls"]].sum().sort_index()
            _siw["copy_lag"] = (_SIw.copy_lag(_g.index.to_numpy(float), _g["meth"].to_numpy(float), _g["calls"].to_numpy(float), x=_nc["x"].to_numpy(float), L=_Lw,
                                              weights=_nc["calls"].to_numpy(float), cycle_hours=getattr(a, "cycle_hours", None), cycle_hours_se=getattr(a, "cycle_hours_se", None))
                                if _Lw is not None else dict(status="NOT_RUN", reason="the law's mature level needs the sample's loose share L (the maintenance count did not run)"))
        else: _siw["copy_lag"] = _SIw.copy_lag(None, None, None)
        _cw = [x_["cell"] for x_ in ((o.get("cell_shares") or {}).get("cells") or []) if (x_.get("interval_95") or [0])[0] > 0]
        _siw["coin_by_type"] = _SIw.coin_by_type(_cw) if _cw else dict(status="NOT_RUN", reason="no cell detected by the Deconvolver (95 % interval above 0)")
        _siw["donor_pressure"] = _SIw.donor_pressure(getattr(a, "donor_ratio", None), getattr(a, "donor_ratio_se", None))
        o["sphere_inputs"] = _siw
    except Exception as _e_si: o["sphere_inputs"] = dict(status="ERROR", reason=f"{type(_e_si).__name__}: {_e_si}"[:300])
    # <<< WIRE_ROWS
    o["run_id"] = _assign_run_id(led)
    o["versions"] = _versions(ENG)   # every frozen input and chain module, with a short hash, so runs months apart are poolable
    typed = sid; hid = _hash_id(sid)
    _rtyped = typed
    if _id_collides(typed):   # 2026-10-24: the redaction below replaces every whole-word match of the id; an id that is a cell name would erase that name
        _rtyped = None; o.setdefault("safeguards", []).append("the sample id equals a cell name the chain uses; it is hashed in the id field only, and the text is not searched for it")
    _maintenance_block(o)   # wiring 2026-12-09 (### WIRE-MAINT): ONE maintenance reading in the block, before the report reads it
    r = R3.build(o, a.out, typed)    # the printed report keeps the operator's typed id (author decision B, 2026-10-04)
    try:   # build 2026-12-11 (row S02): the report safeguards on the rendered report (claim scan, development labels, scope, red flags), into the bundle
        import stage_report_safeguards as _RSG
        o["report_safeguards"] = _RSG.read(o, open(a.out, encoding="utf-8").read()) if a.out and os.path.exists(a.out) else dict(status="NOT_RUN", reason="no rendered report")
    except Exception as _e: o["report_safeguards"] = dict(status="ERROR", reason=repr(_e)[:300])
    _gf = o.pop("geo_fetch", None)   # 2026-10-22: a public GEO accession is the file's source address, not a person's id; kept as fetched so it can be re-fetched and checked
    o = _redact(o, _rtyped, hid); o["sample_id"] = hid; o["sample_id_hashed"] = True   # bundle and ledger carry the hash only
    if _gf: o["geo_fetch"] = _gf
    m = o.get("met_a") or {}; t = o.get("tare") or {}; q_ = o.get("iam_a") or {}
    print(_summary_line(o, sid, bool(getattr(a, "pat", None) or getattr(a, "counts", None) or o.get("sequencing_values"))))   # wiring 2026-12-09 (### WIRE-MAINT): the summary line prints the maintenance error rate
    # >>> WIRE_ARRAY_ATLAS (2026-12-12): the array address map, the Fisher-Rao angle from the expected state and the angle to the law's predicted
    # state (array route, stage_array_law), and the library purity rule, the loose and firm domains and the bare runs (atlas layers, sequencing
    # route, stage_atlas_layers.read) write their bundle keys on every sample; a reading that cannot run on this sample is written NOT_RUN with
    # its reason and listed under full_chain, never left out silently (each module's ensure_keys; keys the stages wrote are kept as written)
    try:
        import stage_array_law as _AWk, stage_atlas_layers as _ALk
        _sqk = bool(seq or getattr(a, "_seqv", None))
        _wak = ("an array reading: this sample was read by sequencing" if _sqk else
                (f"the chain refused this array before its cell shares ({o.get('refusal_code')})" if (locals().get("beta") is not None and o.get("refusal")) else
                 "needs the array's values and the Deconvolver's cell shares"))
        _wsk = ("a sequencing reading: needs the sample's molecules as a .pat file" if not getattr(a, "pat", None) else
                "the Law Sphere stage, which reads the atlas layers, did not run on this sample (it runs in the full chain)")
        _kk = dict(_AWk.ensure_keys(o, _wak), **_ALk.ensure_keys(o, _wsk))
        if a._full_chain is not None and _kk: a._full_chain.setdefault("not_run", {}).update(_kk)
    except Exception as _ek: o["array_atlas_keys"] = dict(status="ERROR", reason=f"{type(_ek).__name__}: {_ek}"[:200])
    # <<< WIRE_ARRAY_ATLAS
    if a._full_chain: o["full_chain"] = a._full_chain
    if getattr(a, "_copies", None): o.setdefault("development", {})["copies"] = a._copies
    if getattr(a, "_seqc", None) is not None and getattr(a, "betas", None) and getattr(a, "dev_library_floor", False):   # decision D14: off the button;   # 2026-10-29 (plan 35.30): the library floor of every sequenced sample, flagged
        try:
            import stage_seq_atlas as _SQf, pandas as _pdf; _bf = _pdf.read_csv(a.betas, index_col=0).iloc[:, 0]; _lf = _SQf.library_floor(_bf, a._seqc)
            if _lf: o.setdefault("development", {})["library_floor"] = _lf
        except Exception as _e: o.setdefault("development", {})["library_floor"] = dict(status="NOT_RUN", reason=f"{type(_e).__name__}: {str(_e)[:160]}")
    try: import stage_metaa_atlas as _SAcf; o["cells_found"] = _SAcf.cells_found(o)   # 2026-11-07: the result, cell by cell (author)
    except Exception as _e: o["cells_found"] = dict(status="NOT_ASSEMBLED", reason=f"{type(_e).__name__}: {str(_e)[:160]}")
    if getattr(a, "_seqv", None) and getattr(a, "dev_old_readings", False):   # 2026-11-20 (edit 224): again after the development stages (sorted-cell Met-A), before the bundle is written
        import stage_metaa_atlas as _SAr2; o["reference_changed"] = sorted(set((o.get("reference_changed") or []) + _SAr2.sequencing_reference(o)))
    try: import reference_door as _RD2; o["reference"] = _RD2.record(o)   # 2026-11-07, lock 1: the atlases read and every tare applied
    except Exception as _e: o["reference"] = dict(status="NOT_RECORDED", reason=f"{type(_e).__name__}: {str(_e)[:160]}")
    if getattr(a, "dev_seq_atlas_dir", None) and isinstance(o.get("reference"), dict):   # 2026-11-09: the rebuilt atlas named, and not door-checked
        o["reference"]["development_atlas"] = dict(folder=os.path.basename(os.path.normpath(a.dev_seq_atlas_dir)), files=getattr(a, "_atlas_swapped", ["array_sites/", "deconv_reference_v1.parquet"]), checked=False, megakaryocyte_column="left out (not in the rebuilt atlas)",
                                                   about="a development rebuild of the IAM Sequencing Atlas read in place of the committed one (--dev-seq-atlas-dir); not in the reference manifest")
    o["pipeline_prefetch"] = __import__("stage_prefetch").state()   # edit 320
    if not a.no_bundle:
        try:   # edit 354 (2026-12-06): each atlas column's calibration to IAM's Law beside EVERY reading that names an atlas cell (author: 'make sure it works
            # for anything that uses the atlas regardless of instrument'): Met-A, the C-Score, territories, the Deconvolver, the Law Sphere, IAM-A per cell,
            # whichever order a cell reaches its score in. Attached as a short record (on the law, the two residuals); the full record once in reference.
            _LC = __import__("stage_atlas_layers").column_calibration()   # decision K17 (2026-12-11): atlas v3 file when built, else v1 labelled as the earlier atlas
            _cal = {k.lower(): v for k, v in _LC["columns"].items()}; _seen = set()
            def _short(v): return dict(on_the_law=v["on_the_law"], held=(v.get("held") or {}).get("residual"), level=(v.get("level_held_places") or {}).get("residual"))
            def _walk(x, depth=0):
                if depth > 8: return
                if isinstance(x, dict):
                    c_ = x.get("cell")
                    if isinstance(c_, str) and c_.lower() in _cal and "law_calibration" not in x: x["law_calibration"] = _short(_cal[c_.lower()]); _seen.add(c_.lower())
                    for k_, v_ in list(x.items()):
                        if k_ != "reference": _walk(v_, depth + 1)
                elif isinstance(x, list):
                    for v_ in x: _walk(v_, depth + 1)
            _walk(o)
            o["reference"] = dict(o.get("reference") or {}, law_calibration=dict(version=_LC["version"], laboratory_terms=_LC["laboratory_terms"], rule=_LC["_rule"],
                                  columns_read_in_this_sample={c: _cal[c] for c in sorted(_seen)}, flagged_in_this_sample=sorted(c for c in _seen if not _cal[c]["on_the_law"])))
        except Exception as _e: o["reference"] = dict(o.get("reference") or {}, law_calibration=dict(status="NOT_RUN", reason=f"{type(_e).__name__}: {_e}"[:200]))
        _public_names(o)   # FIN-B8: the sections under the names of what they read, before the readings are gathered
        try: import stage_iamrcell as _IR; o["iamrcell"] = _IR.assemble(o)   # edit 375: every reading in the field's words, gathered from IAM-Web's readings table
        except Exception as _e: o["iamrcell"] = dict(status="NOT_RUN", reason=f"{type(_e).__name__}: {str(_e)[:160]}")
        # >>> SAMPLE_SEX_FIRST (2026-12-11): the sample's sex, read from its own molecules, is the first block of every bundle
        import stage_q0_intake as _Q0s
        o = _Q0s.sex_first(o)
        # <<< SAMPLE_SEX_FIRST
        bundle_path = a.bundle or (os.path.splitext(a.out)[0] + "_bundle.json")
        _json.dump(o, open(bundle_path, "w"), default=str)
        row = {"run_id": o["run_id"], "engine": "v4 (conductor_v3)", "sample_id": hid, "utc": _dt.datetime.utcnow().isoformat(timespec="seconds"),
               "report": _redact(os.path.abspath(a.out), typed, hid), "bundle": _redact(os.path.abspath(bundle_path), typed, hid), "specimen": a.specimen,
               "label": C3.BUILD, "refusal_code": o.get("refusal_code"),
               "platform": o.get("platform"), "array_type": o.get("array_type"), "refusal": o.get("refusal"),
               "floors_version": o.get("floors_version"), "reference_version": o.get("reference_version"),
               "stage0_verdict": it.get("stage0_verdict"), "call_rate_status": it.get("call_rate_status"),
               "f_neu": m.get("fraction"), "A": m.get("A"), "state": m.get("state", m.get("reason")), "n_sites": m.get("n_sites"),
               "shift_per_1pct_loss": m.get("shift_per_1pct_loss"), "past_entropy_ceiling": m.get("past_entropy_ceiling"),
               "C": (o.get("met_a_cscore") or {}).get("C"), "A_rel": t.get("A_rel"), "tare": t.get("state", t.get("reason")),
               "n_refs": t.get("n_refs"), "tare_method": t.get("method"), "noise_index": m.get("noise_index"),
               "detection_limit_pct_loss": t.get("detection_limit_pct_loss"),
               "maintenance_error_rate": q_.get("maintenance_error_rate"), "maintenance_error_rate_se": q_.get("maintenance_error_rate_se"), "maintenance_state": q_.get("state"), "maintenance_pipeline": q_.get("pipeline"), "covariates": cov}
        row = _redact(row, typed, hid)
        with open(led, "a", encoding="utf-8") as fh: fh.write(_json.dumps(row, default=str) + "\n")
        print(f"report: {r['out']} | bundle: {bundle_path} | evidence ledger: {led} (one row appended)")
    else:
        print(f"report: {r['out']} (no bundle, no ledger row: --no-bundle)")

if __name__=="__main__":
    try: main()
    except SystemExit as _e:
        if _e.code in (2, 3): _stop_bundle(_e.code)
        raise
