#!/usr/bin/env python3
"""Writes MethylPhys_CPG_SOP_v4.md, the operating procedure for chain v4, from the chain's own files (2026-10-18, OTH-074):
CANON/commissioning.json (what is commissioned, for what), chain/FROZEN_INPUTS_v4.json (every frozen file and its checksum),
chain/chain_sequence.json (the live stages), and the IAM-A shape reference (the cell types IAM-A can be declared for).
Nothing in the generated file is typed twice. --check refuses drift. Run by CANON/checkpoint.sh."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', 'CANON')); import sex_chromosomes as _sx
import json, os, sys
import sys as _cs; _cs.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "CANON")); from canon_fill import fill as _canon_fill   # 2026-11-06: physics values only from the canon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'chain')); import stage_0_intake as _S0   # the specimens intake accepts, read from the chain
HERE = os.path.dirname(os.path.abspath(__file__)); MP = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(MP)); CH = os.path.join(MP, "chain")
OUT = os.path.join(HERE, "MethylPhys_CPG_SOP_v4.md")
J = lambda p: json.load(open(p, encoding="utf-8"))
ATLAS_ROUTE_4G = '## 4g. How a sequenced sample is read against the atlases\n\n**One ruler for sequenced samples.** A sample read from molecules (a `.pat` file, a BAM, or a GEO accession) is read against the **IAM Sequencing Atlas** only: which cells are present and in what shares (the Deconvolver), every level reading (Met-A, the territories, the C-Scores), and every healthy range. **IAM-Atlas v2.1** is the array atlas; an array sample (IDAT) is read against it on its own sites and scale, with no conversion. The route is chosen by the data type of the input, never by the declared specimen, and the specimen never tells the Deconvolver which cells to expect.\n\n**Why not v2.1 on sequenced samples.** Two tests decided it, each through the one button.\n- *Presence:* six in-silico mixtures of never-used healthy sorted libraries, three repeats of a blood mixture, one at plasma depth (about 3 calls per site), one with 10 % erythrocyte progenitors and one of liver cells. The Sequencing Atlas read every blood mixture correctly, with no false cell above 5 %. On the same sequenced blood, v2.1 read monocytes and NK cells at 0 and put 26-36 % into lung macrophages; on the liver mixture the two agreed.\n- *Healthy ruler:* 17 never-used healthy libraries whose cell type both atlases hold, read on v2.1 with each of the three conversions of a sequenced level onto the array scale. None met the bar set beforehand (at least 15 of 17 inside the Sequencing Atlas\'s healthy range); the offset depends on the cell type, about 2-3 % for cardiomyocytes and up to 18-23 % for cortical neurons, so no single conversion makes v2.1 a fair healthy ruler for sequenced samples.\n\n**What this costs, said plainly.** Cells that only v2.1 holds (the six marrow progenitors, eosinophils, basophils and some T and NK subsets) are not named on sequenced samples, because no open sequenced data of those sorted cells was found (the survey and its candidates are listed in "What we could not test, and why"). Cells that only the Sequencing Atlas holds (granulocytes; megakaryocytes, for identification only) are named. The v2.1 presence reading and level fallback remain in the chain as development options for later tests; they are off by default and every bundle that uses one says so.\n\n**Adding a cell to the Sequencing Atlas.** A new column is built from its own healthy sorted inputs with the one command\'s atlas builds, and added without recounting any other cell; the other cells\' identity sites and per-input rows are checked unchanged. Each input is then read through the one button against the atlas rebuilt without it. The cord blood B cell column (three open CD19+ cord blood donors of GSE116229, the leukemia study\'s own healthy comparison) was added this way; it is read at IAM-Atlas v2.1\'s naive B cell identity sites, as the granulocyte column is read at the neutrophils\', because cord blood B cells are mostly naive.\n'   # edit 291: the atlas route for sequenced samples

def _seq_ref_rows():   # 2026-11-20 (edit 225): the sequencing reference table, read from the chain, never typed twice
    import importlib.util as _u; sp = _u.spec_from_file_location("_sma", os.path.join(CH, "stage_metaa_atlas.py")); src = open(sp.origin, encoding="utf-8").read()
    i = src.find("SEQ_REFERENCE_STATE = "); j = src.find("SEQ_ATLAS = None"); ns = {}; exec(src[i:j], ns); R = ns["SEQ_REFERENCE_RULE"]
    return ["| Reading | Referenced to |", "|---|---|"] + [f"| {k} | {v} |" for k, v in R.items() if k not in ("rule",)] + ["", R["rule"]]
def _metaa_three():   # 2026-11-21 (edit 234): the three Met-A readings on sequencing, read from the chain, never typed twice
    import importlib.util as _u; sp = _u.spec_from_file_location("_sma", os.path.join(CH, "stage_metaa_atlas.py")); src = open(sp.origin, encoding="utf-8").read()
    i = src.find("METAA_SEQ_READINGS = "); j = src.find("\n", i); ns = {}; exec(src[i:j], ns); return ns["METAA_SEQ_READINGS"].rstrip("\n").split("\n")
def _metaa_tare():   # edit 236: the Deconvolver and Met-A's tare on sorted sequenced samples, read from the chain, never typed twice
    import importlib.util as _u; sp = _u.spec_from_file_location("_sma", os.path.join(CH, "stage_metaa_atlas.py")); src = open(sp.origin, encoding="utf-8").read()
    i = src.find("METAA_TARE_TEXT = "); j = src.find("\n", i); ns = {}; exec(src[i:j], ns); return ns["METAA_TARE_TEXT"].rstrip("\n").split("\n")
def text():
    K = J(os.path.join(ROOT, "CANON", "commissioning.json"))["instruments"]; F = J(os.path.join(CH, "FROZEN_INPUTS_v4.json"))["files"]
    S = J(os.path.join(CH, "chain_sequence.json")); SH = sorted(J(os.path.join(CH, "Runtime Matrices", "IAM_A_SelfRef", "shape_reference_v1.json"))["cells"])
    rel = lambda p: os.path.relpath(os.path.join(ROOT, p), HERE).replace(os.sep, "/")
    L = ["# Official IAM Chain Operator Guide (chain v4)", "", "How to run the chain as it is built: what to install, what files go where, the commands, what the chain declines, and what it writes. Each stage is described from above; the line-by-line deep dive of every stage, gate and function is the Chain Decoder in the Official IAM Operations Manual: Instrument Diagnostics and Chain Decoder (`manual/`).", "",
         "Generated by `build_sop_v4.py` from the chain's own files. Do not edit by hand. Where this document and the code differ, the code is what runs.", "",
         (lambda _p: "#" + _canon_fill(open(_p, encoding="utf-8").read()).strip())(os.path.join(ROOT, "CANON", "physics_root.md")), "",   # 2026-11-03: the physics every instrument rests on, from one source
         "**The chain's job:** one sample goes in; every commissioned instrument reads it inside its commissioned scope, reads outside it with a plain note "
         "saying it has not yet been tested there, or declines with its reason. Research use only; not a diagnostic test.", "",
         "## 1. What is commissioned", "", "| Instrument and scope | Commissioned | Note |", "|---|---|---|"]
    L += [f"| {i['name']} | {i['date']} | [{os.path.basename(i['note'])}]({rel(i['note'])}) |" for i in K]
    L += ["", "Each was commissioned by a test sealed before its data were read. A reading outside these scopes is printed with the note "
          "\"This score (or share) is preliminary until ... is officially commissioned on ...\" and is not a commissioned result.", "",
          "## 2. Install", "", "From a fresh clone of the repository, Python 3.11:", "", "```",
          "git clone https://github.com/hmahaffeyges/IAM-Validation.git && cd IAM-Validation/Biological_Physics/MethylPhys/chain",
          "python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt", "```", "",
          "Stage 1 needs the Illumina manifest; methylprep downloads it on first use into `$HOME/.methylprep_manifest_files/`. "
          "Without it the run stops with `ENVIRONMENT_MISSING_MANIFEST` (exit 3) and the array is not judged.", "",
          "## 3. Check the chain (one command)", "", "```", "python3 release_check_v4.py", "```", "",
          "It runs every check of the chain, including real arrays from the chain's test data, planted samples for each instrument, and the checksum of every "
          "frozen file below. Every check must pass; a run that does not pass is not a commissioned chain.", "",
          "## 4. Read one sample", "", "Arrays (a raw IDAT pair, Illumina EPIC v1):", "", "```", "cd MethylPhys_Interface",
          "python3 run_sample.py --grn S_Grn.idat --red S_Red.idat --specimen \"whole blood\" --id S001 --out S001.html",
          "```", "", "Isolated neutrophils: `--specimen \"isolated neutrophils\"`. Optional: `--sex F|M`, `--age`, recorded when given. "
          "LEGACY (arrays, retired by the 2026-11-07 rule; arrays are being re-commissioned on IAM-Atlas v2.1): `--ref-table refs.csv`, a same-run median tare. Not used on sequencing, and not the method: see **Healthy references** below.", "",
          "Sequencing (whole-genome bisulfite), against the sample's own reference:", "", "```",
          "python3 run_sample.py --pat S.pat.gz --seq-cell \"cd8 t cells\" --id S002 --out S002.html",
          "python3 run_sample.py --bam S.bam --ref-fasta hg19.fa --assembly hg19 --seq-cell \"cd8 t cells\" --id S003 --out S003.html", "```", "",
          f"`--seq-cell` names the cell type; the sample-shape check has a healthy shape for {len(SH)} cell types: " + ", ".join(SH) + ".", "",
          "**Sex.** Give `--sex F` or `--sex M` when the sample's sex is known: Stage 0 compares it with the array's own X and Y signals and stops a "
          "mismatch (a swapped sample). Without it, the array's sex is recorded and printed on the report and the globe. How each instrument handles "
          "the X and Y:", "", "<!-- SEX-SECTION:BEGIN -->", _sx.section(_sx.facts())[0], "<!-- SEX-SECTION:END -->", "",
          "## 4b. What the chain works out for itself, and what you tell it", "",
          "**The chain reads from the files:** the array type, from the IDAT header (450K, EPIC v1, EPIC v2); the platform of a values file, "
          "from its probe names and count; the array's sex, from its X and Y signals; and a sequencing file's genome build, from its name and "
          "its CpG index ranges (Stage Q0). Nothing has to be switched by hand for the chain to pick its stages.", "",
          "**You tell it:** the specimen (`--specimen`); the file (`--grn` and `--red`, `--betas`, `--pat` or `--bam`); for sequencing, the "
          "cell type (`--seq-cell`). Nothing else: no healthy samples from the same run or laboratory are needed or used.", "",
          "**Healthy references (author 2026-11-07: 'healthy for comparisons MUST always come from the atlas's ... never tare our instruments with anything other than what we can be certain is healthy').** "
          "There is no list of approved laboratories, and no reading is tared with same-run or same-laboratory healthy samples: a laboratory rarely has three healthy samples of the same cell, "
          "and samples labeled healthy cannot be trusted to be. Every reading is referenced to the sample itself, the atlas, or the law, and every laboratory or library difference "
          "is measured from the sample's own reads. On sequencing (the chain's own table, `stage_metaa_atlas.SEQ_REFERENCE_RULE`, also in every bundle as `reference_rule`):", "",
          ] + _seq_ref_rows() + [""] + _metaa_three() + [""] + _metaa_tare() + ["",
          "**Specimens intake accepts:** " + ", ".join(f"`{x}`" for x in sorted(set(_S0.ACCEPTED_SPECIMENS.values()))) + "; and an "
          "isolated, sorted or purified cell of any IAM-Atlas v2.1 type, read by Met-A against the atlas and flagged as not commissioned.", "",
          "## 4c. Public samples and whole series", "",
          "A public sequencing sample, fetched by the chain on the genome build it reads (Decoder, genome builds):", "", "```",
          "python3 run_sample.py --geo-pat GSM5652282 --seq-cell \"cd8 t cells\" --id S004 --out S004.html", "```", "",
          "A public series of arrays: `run_series.py` runs the one command on every array of a list (columns `gsm` and `slide`): pass 1 reads "
          "each array; pass 2 (LEGACY, arrays only, retired by the 2026-11-07 rule) reads it again tared against the other healthy arrays of its series or slide. `run_series.py table` writes one "
          "row per bundle for a scorer, which reads the bundles only.", "",
          "## 4d. On GitHub's machines", "",
          "**Public data.** Fork the repository, turn on Actions, and run `series` (a list of GEO arrays) or `reproduce_all` (every "
          "reproduction). Each job runs up to six hours; up to twenty jobs run at once.", "",
          "**Your own samples.** A fork of a public repository stays public, so for samples that are not public make a private copy "
          "(GitHub's Import repository, or a copy pushed to a new private repository). Put each array's two IDAT files in one folder, "
          "commit, and run `my_samples` with that folder and the specimen (no healthy references are needed; the legacy array same-run CSV is retired"
          "). Every array is read by `run_sample.py`, unchanged; the reports, bundles and ledgers come back as the run's artifacts. "
          "A private repository uses the account's included Actions minutes. Tested on a public array (GSM7508429): one array took about 18 "
          "minutes on its machine, most of it installing the chain's packages, and read the same Met-A and C-Score as the committed example report.", "",
          "## 4e. Development readings (flagged in the report, not commissioned)", "",
          "- `--dev-metaa-atlas CELL` (with `--metaa-atlas-ref-A` for its tare): Met-A against a cell in IAM-Atlas v2.1, on the self-tared values.",
          "- `--dev-genome-globe` with `--pat` or `--geo-pat` (and `--prior-pat` / `--prior-geo-pat`, `--prior-name`): the whole-genome globe.",
          "- `--dev-law-sphere` with `--pat` or `--geo-pat` (`--law-sphere-out OUT.npz` for the per-unit layers): IAM's Law Sphere against the law (development; on in the full chain).",
          "- `--dev-seq-counted-mix` (development, edit 226): Met-A for the whole sample and in the mix, and the territories, read with the expectation from the reference's own reads at a common depth; on whenever `--dev-seq-half-cols` is given.",
          "- Law Sphere input card: `--law-set KEY=VALUE` (repeatable) or `--law-card FILE.json`; `--law-counts-out OUT.npz` saves the counts; `--build law-sphere-sweep|law-sphere-fit --law-counts FILE --law-vary KEY=LO:HI:N [--law-vary-cell CELL] --build-out OUT.json`.",
          "- `--build info-sphere | explorer-purified | explorer-noise | atlas-sphere | atlas-masks`: the chain builds a reference or a reference globe.",
          "- `--explorer-spec FILE`: the report globe's layers as a Globe Explorer file.",
          "- `--dev-count-only` with `--pat`: IAM-A's counts only (held error, stray marks, opportunities), flagged, for derivation tests on samples without a healthy",
          "  reference (cell lines, mouse); with `--bam` (2026-11-14) on any assembly its reference FASTA carries (`--assembly mm10`), also the meter's own false",
          "  marks: `conv_fail` (non-CpG cytosines read as methylated; also counts real CpH methylation in neurons and stem or progenitor cells, so it is the",
          "  meter alone only in mature blood), `tc_err` (T read as C at quality >= 20, 2026-11-15) and `sub_err`; with `--lambda-bam` and `--lambda-fasta`",
          "  (2026-11-15), `lambda_meter`: the meter read on the unmethylated lambda spike-in, valid in any cell type. Bismark and bwa-meth files (PHY-091).", "",
          "## 5. What the chain declines, and why", "", "- No sample is declined for its type: every specimen is read on one of three routes (section 4h). Only defects in the data stop a file, below.",
          "- An EPIC v2 array: refused at intake with one sentence (`PLATFORM_REFUSED`; Stage 1, methylprep 1.7.1, does not calibrate EPIC v2).",
          "- A 450K array is read: the atlas readers (the IAM-Deconvolver, and Met-A and the C-Score against IAM-Atlas v2.1) read it by site name, flagged with their own coverage; only the earlier same-run readers, built on EPIC v1 references, do not read it.",
          "- A sequencing file on another genome build than hg19: stopped at intake, by its name before any line is read, then by its CpG index ranges.",
          "- A failed array (Stage 0 quarantine): exit 2, no report.",
          "- A sequencing sample whose shape is outside the healthy shape of its declared cell type, or with too few qualifying molecules: IAM-A declines and says why.",
          "- A noisy array (the noise gate): the Met-A state is withheld and no gauge is drawn.", "",
          "## 5b. Operating: before a run, and when the chain stops", "",
          "Folded in from the operations manual (manual/OM_v4_chain.md, retired into this SOP on 2026-11-12).", "",
          "**Before a run.**", "",
          "1. Run the release check once per installation and after every update: `python3 release_check_v4.py`. Every check must pass.",
          "2. Arrays: the Illumina manifest must be in `$HOME/.methylprep_manifest_files/` (methylprep fetches it on first use). Read the first array of a batch alone, so the download is not raced.",
          "3. Sequencing: give the cell type with `--seq-cell`, and for a BAM the exact reference FASTA it was aligned to (`--ref-fasta`, indexed).",
          "4. Declare the specimen (`--specimen`) in your own words: whole blood, buffy coat and isolated neutrophils keep their commissioned readings; every other sample is read on one of three routes (section 4h). No sample is refused for its type.",
          "5. Healthy comes only from the atlases: no same-run or same-laboratory healthy references are needed.", "",
          "**When the chain stops.**", "",
          "| exit | printed | meaning | what to do |", "|---|---|---|---|",
          "| 0 | the report | read, or declined with a reason printed in the report (specimen, platform, sample shape) | read the report |",
          "| 1 | an argument message | a command-line input is missing or malformed | correct the command |",
          "| 2 | `QUARANTINE` and its code | Stage 0 failed the file (corrupt or truncated IDAT, missing channel, array type mismatch, low detection) | nothing is scored; check the file, rerun from the scanner output |",
          "| 3 | `ENVIRONMENT_MISSING_MANIFEST` or `GENOME_COVERAGE_REFUSED` | the Illumina manifest could not be fetched, or a sequencing file covers too little of the genome | put the manifest in place, or supply a fuller file; the sample was not judged |",
          "| 7 | `REFERENCE_REFUSED` | an atlas file does not match its published checksum | restore the atlas files from their Zenodo record; nothing was read |", "",
          "The commissioning tests and the headline results rebuild from public data with one command each: `Biological_Physics/MethylPhys/reproduce/README.md`.", "",
          "## 6. Outputs", "",
          "- `S001.html`: the report. At a glance; cell shares (IAM-Deconvolver against IAM-Atlas v2.1); Met-A; the C-score with its HEALPix sky plate; IAM-A; the turning globe (the sample, its healthy reference, the difference and Met-A's departures, the fixed change with a slider that fades only the healthy background; a picture, nothing scored from it; the same globe on its own full page is written beside the report as `S001_globe.html`); the technical record.",
          "- `S001_bundle.json`: every stage's output, with the chain's commit.", "- one row appended to `evidence_ledger.jsonl` beside the report.", "",
          "## 7. Stages in the live path", "", f"{len(S['live_path'])} steps, in order (from `chain/chain_sequence.json`):", "", "| Step | Code |", "|---|---|"]
    L += [f"| {x['step']} | `{x['where']}` |" for x in S["live_path"]]
    import ast as _ast, re as _re7   # edit 256
    _CHD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chain")
    _ust = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "CANON", "us_spelling.py"), encoding="utf-8").read()
    _i7 = _ust.index("MAP = {"); _US = _ast.literal_eval(_ust[_i7 + 6: _ust.index("}", _i7) + 1])
    _rx7 = _re7.compile(r"(?<![\w.])(" + "|".join(sorted(map(_re7.escape, _US), key=len, reverse=True)) + r")(?![\w])", _re7.I)
    L += ["", "## 7b. Every file of the chain", "", "Every Python file in `chain/` and `chain/MethylPhys_Interface/`, with the first line of its own description, read when this SOP is built. "
          "Each function in them has its entry in the Decoder.", "", "| File | What it does |", "|---|---|"]
    for _sub in ("", "MethylPhys_Interface"):
        for _f in sorted(x for x in os.listdir(os.path.join(_CHD, _sub)) if x.endswith(".py")):
            try: _ds = _ast.get_docstring(_ast.parse(open(os.path.join(_CHD, _sub, _f), encoding="utf-8").read())) or ""
            except Exception: _ds = ""
            _ds = " ".join(_ds.strip().split("\n\n")[0].split())[:300].replace("|", "/") or "no description in the file yet"
            _ds = _re7.sub(r"\s*\([^()]*(?:PRIVATE-|\bF\d{3}\b|finding|edit \d|plan \d)[^()]*\)", "", _ds)
            _ds = _rx7.sub(lambda m: _US[m.group(0).lower()] if m.group(0).islower() else _US[m.group(0).lower()].capitalize(), _ds)
            L.append(f"| `{(_sub + '/') if _sub else ''}{_f}` | {_ds} |")
    import sys as _s9; _s9.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manual")); import reference_inventory as _RI   # edit 257
    L += [""] + _RI.markdown(level=2, title="7c. How the references are split and loaded", counts=False)
    L += ["", "## 8. Frozen inputs", "", "Every reference the chain reads is a committed file; nothing is fitted at run time. The release check verifies each checksum.", "",
          "| File (in `chain/`) | SHA-256 |", "|---|---|"]
    L += [f"| `{k}` | `{v[:16]}…` |" for k, v in sorted(F.items())]
    import re   # edit 255
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manual")); import build_decoder as _BD   # edit 255
    _rows, _on = _BD.options()
    L += ["", "## 4f. Every option of the one button", "", "Read from `run_sample.py` when this SOP is built, so it cannot fall behind the code. "
          "\"On in the default chain\" means the default run turns it on.", "", "| Option | What it does | Default | On in the default chain |", "|---|---|---|---|"]
    L += [f"| `{o}` | {h.replace('|', '/')} | `{d}` | {'yes' if o[2:].replace('-', '_') in _on else ''} |" for o, h, d in _rows]
    _RM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chain", "Runtime Matrices")
    L += [""] + ATLAS_ROUTE_4G.strip("\n").split("\n")   # edit 291
    # edit 354 (2026-12-06): the operator prose kept in IAM-Web's database (private/board/sopdb.py), exported to sop/sop_text.json; never typed here
    _st = json.load(open(os.path.join(HERE, "sop_text.json"), encoding="utf-8"))
    L += ["", "## 4h. Every sample, and what the report shows", "", "From the operator text kept with the instruments (sop/sop_text.json, generated).", ""]
    for _sec in _st["sections"]: L += [f"### {_sec['title']}", "", _sec["text"], ""]
    L += ["", "## 8b. Reference folders and how each was built", "", "Every folder under `chain/Runtime Matrices`, its README's opening paragraph and its files, read when this SOP is built.", ""]
    for _d in sorted(x for x in os.listdir(_RM) if os.path.isdir(os.path.join(_RM, x)) and not x.startswith((".", "archive"))):
        _rd = os.path.join(_RM, _d, "README.md"); _t = open(_rd, encoding="utf-8").read() if os.path.exists(_rd) else ""
        _p = next((b.strip() for b in re.split(r"\n\s*\n", _t) if b.strip() and not b.lstrip().startswith("#")), "no README yet")
        _f = sorted(f for f in os.listdir(os.path.join(_RM, _d)) if not f.startswith(".") and os.path.isfile(os.path.join(_RM, _d, f)))
        _h = [x.strip("# ").strip() for x in _t.splitlines() if x.startswith("## ")]
        L += [f"### {_d}", "", " ".join(_p.split())] + ([""] + ["Sections of its README: " + "; ".join(_h) + "."] if _h else []) + ["", "Files: " + (", ".join(f"`{f}`" for f in _f[:40]) + (f" and {len(_f) - 40} more" if len(_f) > 40 else "")), ""]
    L += ["", "## 9. Rules", "",
          "- Synthetic first: every new test runs on planted data, read by the chain's exact rule, before any real data is opened.",
          "- Sealed before read: a test's samples, rule and bars are committed before its data is downloaded; it is scored once.",
          "- Clean clone: every chain change passes `release_check_v4.py` on a fresh clone, on a clean machine, before it is called tested.",
          "- One reading per instrument; no lines beyond Normal are printed until they are measured on the gauge.", "",
          "The earlier procedure, for chain v3, is kept as the record of how the chain was built: [MethylPhys_CPG_SOP_v3.md](MethylPhys_CPG_SOP_v3.md) (with its full version); neither is updated after 2026-11-12. This SOP is the one operating procedure.", ""]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manual")); import instrument_records as _IR   # edit 243.7
    L += ["", "## 10. Every instrument's record", "", "Generated from the instruments database (manual/instrument_records/), never typed here: for each sequencing instrument, what it is in the field's terms, "
          "how it measures, where IAM's Law enters, the tool it borrows, its credit, each rule's full record, the questions a researcher will ask with their answers and evidence, "
          "and its files in the repository. Every input and output, with all their fields, is in the Decoder.", ""] + _IR.markdown(level=3, io=False)
    return "\n".join(L)
if __name__ == "__main__":
    t = text()
    if "--check" in sys.argv:
        ok = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == t
        print("build_sop_v4: " + ("ok" if ok else "REFUSED: MethylPhys_CPG_SOP_v4.md differs from the chain's files (run python3 Biological_Physics/MethylPhys/sop/build_sop_v4.py)")); sys.exit(0 if ok else 1)
    open(OUT, "w", encoding="utf-8").write(t); print("build_sop_v4: written", len(t.splitlines()), "lines")
