# IAMCell Instrument

This folder is the instrument: the program that reads a DNA methylation sample on IAM's Law, and every reference file it opens. Start here to run a sample, to check the instrument yourself, or to find the file behind any reading. Nothing in this folder is fitted to a control group: the scale comes from the law, and the atlas says where each cell type keeps each CpG.

**Contents:** [Folders](#folders) · [What you need](#what-you-need) · [Quick start](#quick-start) · [Inputs](#inputs) · [What a run writes](#what-a-run-writes) · [How a sample travels through the chain](#how-a-sample-travels-through-the-chain) · [Reference files](#reference-files) · [Checking the instrument](#checking-the-instrument) · [Large inputs](#large-inputs) · [Where everything is explained](#where-everything-is-explained)

<a id="folders"></a>

## Folders

| Folder | What it holds | Files |
|---|---|---|
| [`atlas/tools/`](atlas/tools) | fetching the sequencing atlas v3 from Zenodo and checking every file; the array atlas's sky maps | 3 |
| [`atlas/v2.1/`](atlas/v2.1) | IAM-Atlas v2.1, the array atlas, with its posteriors and 95 % intervals | 18 |
| [`chain/`](chain) | the program: every stage of intake, identification and measurement | 308 |
| [`chain/interface/`](chain/interface) | the one command that runs a sample (run_sample.py) and the report builders | 20 |
| [`chain/Runtime Matrices/`](chain/Runtime%20Matrices) | the frozen reference files the chain reads (listed below) | 182 |
| [`chain/tools/`](chain/tools) | checking and building tools: the planted checks, the chain trace, the reference builders | 7 |
| [`doors/data/DEV_ATLAS_V21_01/`](doors/data/DEV_ATLAS_V21_01) | the transfer between the array scale and the sequencing scale | 4 |
| [`doors/data/DEV_ERASE_01/`](doors/data/DEV_ERASE_01) | alignment of raw reads on GitHub machines, for the raw-reads route | 3 |

<a id="what-you-need"></a>

## What you need

- **Python 3.11** and the packages in [`chain/requirements.txt`](chain/requirements.txt): `pip install -r IAMCell_Instrument/chain/requirements.txt`.
- **Arrays** (450K, EPIC v1, EPIC v2) need nothing else to download: IAM-Atlas v2.1, the array atlas, is in [`atlas/v2.1`](atlas/v2.1/README.md). EPIC v2 raw files are calibrated with R and Bioconductor's SeSAMe; 450K and EPIC v1 need only Python.
- **Sequencing** (whole-genome bisulfite or enzymatic) is read on the sequencing atlas v3, published on Zenodo ([10.5281/zenodo.25001829](https://doi.org/10.5281/zenodo.25001829)): about 26 GB unpacked. Plan on 16 to 32 GB of memory for a whole genome.

<a id="quick-start"></a>

## Quick start

```bash
pip install -r IAMCell_Instrument/chain/requirements.txt

# once, for sequenced samples: fetch and check the sequencing atlas v3
python3 IAMCell_Instrument/atlas/tools/fetch_atlas_v3.py ATLAS_FOLDER
export IAMCELL_ATLAS=ATLAS_FOLDER

# a whole folder of samples (IDAT pairs, .pat, coverage tables, BAM with --ref-fasta): one report per sample and reports/summary.csv
python3 IAMCell_Instrument/chain/interface/run_folder.py MY_SAMPLES --out reports

# or one sample at a time:
# a sequenced sample, as a molecule file
python3 IAMCell_Instrument/chain/interface/run_sample.py --pat SAMPLE.pat.gz --id S1 --out reports/S1.html

# a sequenced sample, as a per-CpG coverage file (Bismark .cov, CpG table or bedGraph)
python3 IAMCell_Instrument/chain/interface/run_sample.py --coverage SAMPLE.cov.gz --genome hg19 --id S2 --out reports/S2.html

# an array, from its raw IDAT pair
python3 IAMCell_Instrument/chain/interface/run_sample.py --grn S_Grn.idat.gz --red S_Red.idat.gz --id S3 --out reports/S3.html

# every option, with its help
python3 IAMCell_Instrument/chain/interface/run_sample.py --help
```

`run_folder.py` finds each sample by its file name (`NAME_Grn.idat` with `NAME_Red.idat`, `NAME.pat.gz`, `NAME.cov.gz`, `NAME.bam`), reads it with the one button's defaults, keeps going when one sample is refused, and lists how every sample ended in `summary.csv`. An optional `samples.csv` in the folder (columns: name, then any of sex, age, specimen, id) passes what you know about a sample to the one button as declared.

The fetch checks every archive against the record's checksums, unpacks it where the chain looks, and can be started again after a stop: it skips what is already unpacked. The chain will not read a sequenced sample on a partial atlas: it stops and names the archives still missing.

<a id="inputs"></a>

## Inputs

Each kind of input the one command takes (the full list of options, with what each one does and cannot do, is in the [Handbook, chapter 7](../5_Explanatory_Supplement/handbook/HB_7_running_iamcell.md)):

| Option | Takes |
|---|---|
| `--grn` | the array's green-channel raw file (IDAT, .gz allowed), given with --red: Illumina EPIC v1, EPIC v2 or 450K, read from the file's header |
| `--red` | the array's red-channel raw file (IDAT, .gz allowed), given with --grn |
| `--betas` | a table of methylation values per array site (CSV: site id, value) read as an array sample; the Deconvolver and every array reading run on it |
| `--pat` | a molecule file of a bisulfite or enzymatic sequencing library (wgbstools .pat or .pat.gz, hg19 CpG numbering): every molecule with its CpG pattern |
| `--geo-pat` | a GEO sample accession (GSM...) whose molecule file is fetched and read as --pat |
| `--geo-dir` | where --geo-pat files are written (default: a temporary folder) |
| `--bam` | an aligned bisulfite or enzymatic sequencing BAM (bwa-meth or Bismark), given with --ref-fasta; the chain counts the molecules itself |
| `--ref-fasta` | the indexed reference FASTA the --bam was aligned to |
| `--assembly` | the genome build of --bam (hg19; mm10 is read for counts only) |
| `--fragment-bam` | an aligned paired-end BAM of the same library as --pat, read only for fragment ends and lengths (size profile, nucleosome footprint, positioning sharpness, and their check against the Deconvolver's shares); with --bam that same file is read |
| `--coverage` | a per-CpG methylation file: Bismark coverage (.cov), a CpG table (chrom, position, methylated, all reads) or a bedGraph of levels |
| `--coverage-format` | the --coverage file's format: auto (read from its first line), bismark-cov, cpg-table or level-bedgraph |
| `--genome` | the genome build of --coverage positions: hg19, or hg38 (moved to hg19 with the UCSC chain) |
| `--cpg-bed` | the hg19 CpG dictionary (CpG.bed.gz of the aligner index release hg19-bwameth-index-v1); needed with --coverage (or IAM_CPG_BED) |
| `--alignment-qc` | a JSON from the alignment step with its conversion rate and duplicate fraction, read by intake |
| `--seq-beta` | a .beta file of per-CpG counts (hg19 CpG numbering), or CALL.bw,COV.bw, a GRCh38 bigWig pair of per-CpG levels and coverage: read as the sample's values at IAM-Atlas v2.1's sites; every reading but those that need molecules (Maintenance reading, the counter); with --seq-values N, sites with fewer than N reads have no value |

<a id="what-a-run-writes"></a>

## What a run writes

- **The report** (`--out`, HTML), with a researcher PDF and a plain PDF beside it.
- **The bundle** beside the report (`_bundle.json`): one named section per reading, every number the report shows and how it was reached.
- **A ledger row** (`evidence_ledger.jsonl`): one line per run, so a series of samples can be followed over time.

If a run stops, it still writes a stop bundle that names the reason.

<a id="how-a-sample-travels-through-the-chain"></a>

## How a sample travels through the chain

1. **Intake.** The file is read into each CpG's calls and each molecule's pattern, and the run takes its own meters: conversion, depth, duplicates, read halves, sample sex. The label on the sample is recorded and compared with what is found; it never chooses a cell.
2. **Identification.** The Deconvolver finds which cell types are present and in what shares, on the atlas.
3. **Measurement.** Each confirmed cell is read on IAM's Law at its own layout: its distance from the healthy hold and from the ceiling, each with its uncertainty.
4. **Report.** The bundle and report are written, every reading with its interval.

Stage by stage, with the file that runs each: [`chain/README.md`](chain/README.md). How each kind of sample is read: [HOW_EACH_SAMPLE_IS_READ](../5_Explanatory_Supplement/HOW_EACH_SAMPLE_IS_READ.md). Every function, explained: the [Chain Decoder](../5_Explanatory_Supplement/IAMCell_Chain_Decoder.md).

<a id="reference-files"></a>

## Reference files

Every file the chain reads at run time sits in [`chain/Runtime Matrices`](chain/Runtime%20Matrices), one folder per kind; each file is checked by its sha256 before it is used. The sequencing atlas v3 is the one large reference kept outside the repository (see Quick start).

| Folder | What it holds | Files |
|---|---|---|
| [`Atlas_Law_Calibration/`](chain/Runtime%20Matrices/Atlas_Law_Calibration/README.md) | each library's law calibration (laboratory terms) | 4 |
| [`Atlas_V21/`](chain/Runtime%20Matrices/Atlas_V21) | the array atlas v2.1 | 4 |
| [`Bare_Side/`](chain/Runtime%20Matrices/Bare_Side/README.md) | per-type measured D and spread (healthy_bare_side_v1) | 2 |
| [`CScore_Limits/`](chain/Runtime%20Matrices/CScore_Limits) | limits for spatial clustering of departures | 2 |
| [`Celltype_Marker/`](chain/Runtime%20Matrices/Celltype_Marker/README.md) | marker panels (older tools) | 6 |
| [`Clock_Sites/`](chain/Runtime%20Matrices/Clock_Sites) | age-clock sites | 2 |
| [`Coupling/`](chain/Runtime%20Matrices/Coupling) | coupling reference | 1 |
| [`Deconv_Tools/`](chain/Runtime%20Matrices/Deconv_Tools/README.md) | Deconvolver reference: class maps, levels, lineage groups, plasma ranges | 10 |
| [`Development/`](chain/Runtime%20Matrices/Development) | development references | 3 |
| [`Directional Panel/`](chain/Runtime%20Matrices/Directional%20Panel) | directional panel (unread) | 2 |
| [`Gauge/`](chain/Runtime%20Matrices/Gauge) | the gauge marks | 1 |
| [`IAMCell_v3/`](chain/Runtime%20Matrices/IAMCell_v3) | reference files | 2 |
| [`IAMRCell/`](chain/Runtime%20Matrices/IAMRCell) | IAMCell section readings list | 1 |
| [`IAM_A_Positions/`](chain/Runtime%20Matrices/IAM_A_Positions) | each type's position on the derived line | 3 |
| [`IAM_A_SelfRef/`](chain/Runtime%20Matrices/IAM_A_SelfRef/README.md) | self-reference line and its references | 8 |
| [`Info_Sphere/`](chain/Runtime%20Matrices/Info_Sphere) | the Information Sphere's pixel map | 1 |
| [`Intake/`](chain/Runtime%20Matrices/Intake) | intake rules | 2 |
| [`Lab_Correction/`](chain/Runtime%20Matrices/Lab_Correction) | conversion correction | 1 |
| [`Mappability_Blacklist/`](chain/Runtime%20Matrices/Mappability_Blacklist/README.md) | reference files | 2 |
| [`Met_A_Floors/`](chain/Runtime%20Matrices/Met_A_Floors/README.md) | entropy floors and identity sites (sequencing and arrays) | 9 |
| [`Met_A_Widths/`](chain/Runtime%20Matrices/Met_A_Widths) | per-type entropy widths | 1 |
| [`Patient_CMB/`](chain/Runtime%20Matrices/Patient_CMB/README.md) | per-patient sky maps (development) | 4 |
| [`Provisional_References/`](chain/Runtime%20Matrices/Provisional_References) | provisional references for unlisted types | 4 |
| [`Replication_Timing/`](chain/Runtime%20Matrices/Replication_Timing) | Repli-seq timing (ENCODE) | 4 |
| [`Report/`](chain/Runtime%20Matrices/Report) | report settings | 1 |
| [`Seq_Atlas/`](chain/Runtime%20Matrices/Seq_Atlas) | the sequencing atlas v1.x: held, floor and input references, Methylation entropy reading reference, deconvolution reference, half and donor counts, Information Sphere and noise columns | 66 |
| [`Stage_T/`](chain/Runtime%20Matrices/Stage_T) | self-tare references | 2 |
| [`Variant_Mask/`](chain/Runtime%20Matrices/Variant_Mask/README.md) | variant mask | 3 |
| [`Where/`](chain/Runtime%20Matrices/Where/README.md) | the Locator: per-place rates, nulls, gene relation (promoter genes within 2 kb, CpG-island context; build_where_genes_v2.py) | 30 |

<a id="checking-the-instrument"></a>

## Checking the instrument

Every part of the chain has a planted check: a sample built with a known answer, run through the chain, and compared with that answer. Run them yourself:

```bash
cd IAMCell_Instrument/chain
python3 tools/run_checks.py --names W1,W2 --out xout/checks.txt
```

Or run all of them on GitHub's machines from the repository's Actions page (the planted-checks workflow, [`planted_checks.yml`](../.github/workflows/planted_checks.yml)), one machine per batch. A check that needs the full sequencing atlas and finds none is written as NEEDS_ATLAS rather than failed.

<a id="large-inputs"></a>

## Large inputs

Raw reads and big public datasets have their own routes into the one command: raw reads aligned on up to 20 GitHub machines from their run accessions (with [`doors/data/DEV_ERASE_01`](doors/data/DEV_ERASE_01)); published per-CpG tables read one sample per job; GEO molecule files fetched by accession (`--geo-pat`). Each route is described in the [Handbook's annex](../5_Explanatory_Supplement/handbook/HB_A_annexes.md).

<a id="where-everything-is-explained"></a>

## Where everything is explained

| Document | What it covers |
|---|---|
| [IAMCell Instrument Handbook](../5_Explanatory_Supplement/IAMCell_Instrument_Handbook.md) | every instrument and reading: what it measures, how, and on what the law rests |
| [Running IAMCell](../5_Explanatory_Supplement/handbook/HB_7_running_iamcell.md) | getting the atlas, feeding the chain, reading the report, checking the instrument |
| [Chain Decoder](../5_Explanatory_Supplement/IAMCell_Chain_Decoder.md) | every function of the chain in plain words |
| [How each sample is read](../5_Explanatory_Supplement/HOW_EACH_SAMPLE_IS_READ.md) | the route each kind of sample takes |
| [`chain/README.md`](chain/README.md) | the stages and the files that run them |
| [IAMCell Primer](../5_Explanatory_Supplement/IAMCell_Primer.md) | the idea behind it all, illustrated |
