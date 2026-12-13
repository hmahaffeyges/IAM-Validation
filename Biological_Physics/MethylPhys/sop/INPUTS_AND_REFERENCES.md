# Inputs and reference files

_Generated from IAM-Web by private/board/inputs_doc.py; do not edit by hand._

What the chain can read, how a sample gets to the one button, and every file the chain reads to measure it.

## 1. Inputs of the one button (run_sample.py)

Every option is listed. Its help text at the terminal is generated from the same table, so the two cannot differ.

### Options under review before the release (renamed from development options; each is kept as a plain option, made internal, or deleted)

| Option | What it is |
|---|---|
| `--seq-values` | DEVELOPMENT (to-do step 40): with --pat, also make a value at each IAM-Atlas v2.1 site from the molecules (methylated calls over calls, sites with at least MIN_CALLS calls; chain/stage_seq_values.py), so the IAM-Deconvolver, Met-A for each cell, Met-A against the atlas and the globe read the same sequencing run IAM-A reads. The commissioned array readings (Met-A on neutrophils, the C-Score) are not applied to sequencing values; every reading is flagged |
| `--thin` | TESTS ONLY (step 40): read a seeded thinned copy of --pat, each molecule kept with this probability (stage_seq_values.thin_pat), so a deep sample stands in for a shallow one; IAM-A and the sequencing values both read the thinned copy; recorded and bannered |
| `--count-only` | DEVELOPMENT (to-do 14): with --pat, record Stage Q2's count (steady-state maintenance error and opportunities) even where Stage Q0 refuses an IAM-A reading, flagged; for tests on samples without a healthy reference (cell lines, mouse) |
| `--count-genome` | --count-only: the genome the .pat was made on (recorded) |
| `--tiles` | DEVELOPMENT (plan 14.9): Stage Q2's tiles from the commissioned table (default) or from the genome dictionary's chromosome ranges |
| `--count-tiles` | DEVELOPMENT (DEV-ERASE-01 graded maintenance test, 2026-10-25): with --count-only, also write the steady-state maintenance error tile by tile (2,000 consecutive CpGs per tile, two independent halves of the molecules) |
| `--count-sites` | a comma list counts each set from the same file (2026-11-16, e.g. islands,epitoc2: the clock and its islands meter in one reading); DEVELOPMENT (DEV-METAA-HEALTHY-01 step 3 version 2): with --count-only, also count the steady-state maintenance error only at Met-A's commissioned identity sites of CELL (e.g. neutrophils), by Stage Q2's own rules (stage_q2_selfref.count_pat_sites); CELL = islands (2026-11-15, register T1): the islands region, both the loss and the stray-mark side; CELL = epitoc2 (register C3): the mitotic clock's 163 CpGs and 25 CpGs either side |
| `--metaa-specific` | DEVELOPMENT (39.9): also read Met-A for each cell on sites held by that cell and differing by at least DELTA from every other cell of the panel |
| `--seq-beta` | DEVELOPMENT (40.10): read a .beta file of per-CpG counts (hg19 CpG numbering) as values at IAM-Atlas v2.1's sites; every reader but IAM-A (no molecules); with --seq-values N, sites with fewer than N reads have no value; or CALL.bw,COV.bw, a GRCh38 bigWig pair of per-CpG levels and coverage (2026-10-24) |
| `--metaa-allsites` | DEVELOPMENT (2026-10-22): also read Met-A for each cell over every atlas site, each weighted by the shift a loss of that cell would make (stage_metaa_atlas.read_in_mix_allsites), recorded beside the identity-site reading |
| `--territories` | DEVELOPMENT (plan 48): disorder at cancer's own regions (islands unmarked in every cell type; loosely held domains), against the atlas in the sample's mix. On by default. |
| `--ruler` | DEVELOPMENT (plan 0.2): put the array on IAM-Atlas v2.1's scale (stage_t_selftare.ruler_map) before the whole-sample Met-A and the regions. Off until the many-level ruler passes (the two-anchor line overcorrects: healthy 1.113 untared, 0.938 on it) |
| `--plant-territory` | TESTS ONLY: a constructed gain at islands or loss in domains, planted by the chain |
| `--plant` | TESTS ONLY (tests run through the chain): plant a CONSTRUCTED loss of CELL's pattern (an IAM-Atlas v2.1 cell) in this array's values after Stage 1, before every reading, by stage_metaa_atlas.plant; in whole blood the loss is scaled by CELL's share as the IAM-Deconvolver reads it on the unplanted values. Every report and bundle says PLANTED; the bundle records the plant (key 'planted') |
| `--iama-position` | development: read --pat with the retired position reading (Stage Q) instead of the commissioned self-reference (Stage Q2) |
| `--allow-partial-genome` | development: skip the genome-coverage intake check (a synthetic that reads part of a genome on purpose); every reading is flagged |
| `--v21-cells` | DEVELOPMENT (edit 268): on sequencing, read these cells (comma-separated; underscores for spaces) on IAM-Atlas v2.1 in sequencing units even where the IAM Sequencing Atlas holds them: the agreement test before the v2.1 fallback is trusted |
| `--allow-partial-atlas` | DEVELOPMENT: read a sequenced sample on a partial Atlas_IAMCell v3 copy (planted checks on part of the genome only); the bundle records it |
| `--v21-presence` | DEVELOPMENT (edit 280): on sequencing, also read which cells are present against IAM-Atlas v2.1 and let cells only v2.1 holds take v2.1 levels. Off by default: on sequenced samples v2.1 misreads blood (presence test, finding and is not a healthy ruler (agreement test, F301); the IAM Sequencing Atlas is the only reference |
| `--v21-conv` | DEVELOPMENT (edit 269): how an IAM-Atlas v2.1 level is put in sequencing units for Met-A and the readings built on it: linear (default), bounded (the adopted transfer) or none |
| `--selftare-ii` | no-op alias, kept so recorded commands still run: self-tare II (DEV-SELFTARE-02) is Stage T step 1 since 2026-10-04 and always runs (bundle tare.selftare_ii); the flag only copies that record to bundle['development']['selftare_ii'] and changes nothing else |
| `--provisional` | DEVELOPMENT (plan 40.18): with the full atlas panel, a second deconvolution with provisional columns (stage_provisional) beside IAM-Atlas v2.1, recorded as cell_shares_provisional and flagged; the atlas's own shares are unchanged |
| `--law-sphere` | DEVELOPMENT (DEV-SPHERE-01, edit 205): with --pat, IAM's Law Sphere: each sequencing-sphere unit from the sample's molecules against the law's expected point (14 layers); on in the full chain |
| `--genome-globe` | DEVELOPMENT - not commissioned (DEV-IAMA-GLOBE-01): with --pat, the whole-genome globe (methylation level, steady-state maintenance error and the change against the sample's own prediction; with --prior-pat, against an earlier reading too) |
| `--info-sphere` | DEVELOPMENT - not commissioned (DEV-SPHERE-01): the sample's change on the information sphere (page OUT_info_sphere.html; needs the layout from --build info-globe). On by default. |
| `--globe-v21` | DEVELOPMENT (plan 35.30): draw a sequenced sample's globe and information sphere against IAM-Atlas v2.1 instead of the IAM Sequencing Atlas (for comparison) |
| `--metaa-curve` | DEVELOPMENT (plan 14.14, 2026-10-25): with --metaa-atlas CELL, read Met-A with the atlas as the ruler on the array's own response curve (stage_metaa_atlas.read_on_curve) instead of the same-run tare |
| `--metaa-atlas` | DEVELOPMENT - not commissioned (DEV-METAA-ATLAS-01, 2026-10-22): Met-A of an isolated CELL (an IAM-Atlas v2.1 cell name, e.g. monocytes) against that cell in IAM-Atlas v2.1, read on the self-tared values (Stage T step 1, the same map the commissioned Met-A reads); written under bundle['development']['metaa_atlas'], not part of the reading |
| `--seq-ref` | DEVELOPMENT (plan 35.30): with --metaa-atlas on sequencing values, the healthy levels from the IAM Sequencing Atlas's Met-A reference (auto: Runtime Matrices/Seq_Atlas/metaa_seq_reference_v1.parquet) instead of IAM-Atlas v2.1 |
| `--deconv-ref` | DEVELOPMENT, diagnosis only: read a sequenced sample's cell shares against this Deconvolver reference instead of the committed one (e.g. one built with --build-with-mk); flagged in the bundle |
| `--deconv-drop` | DEVELOPMENT, diagnosis only: hold these cells out of the Deconvolver's sequencing reference (the IAM Sequencing Atlas), so their share goes to the cells that remain; flagged in the bundle |
| `--shares` | DEVELOPMENT, diagnosis only: read every share-based reading against these declared shares instead of the Deconvolver's (which are kept under cell_shares_read) |
| `--seq-level` | DEVELOPMENT: on sequencing, the healthy level the expectation uses: pooled (methylated over all reads of the cell's donors; the default) or median (of the donors' own levels; the earlier rule) |
| `--seq-donors` | DEVELOPMENT: a per-donor counts file in the committed format (cell, probe, cpg, gsm, half, m, n), for synthetics |
| `--terr-sites` | DEVELOPMENT: write each region set's per-site table beside the bundle (NAME_terr_sites_islands.csv.gz, NAME_terr_sites_domains.csv.gz) |
| `--whole-sites` | DEVELOPMENT: write Met-A for the whole sample's per-site table (level, expectation, reads, weight, disorder, region) beside the bundle (NAME_whole_sites.csv.gz) |
| `--metaa-sites` | DEVELOPMENT: with Met-A on sequencing, write every identity site's reads, levels and measured and expected disorder beside the bundle (NAME_metaa_sites.csv.gz), for site-by-site diagnosis |
| `--seq-counted-mix` | DEVELOPMENT (edit 226): Met-A whole and in the mix, and the regions, with the expectation from the reference's own reads at a common depth (counted_mix); on with --seq-half-cols |
| `--seq-half-cols` | DEVELOPMENT (edit 222): a folder with array_sites_halfA/B; with --seq-ref-half every in-mix reading (Met-A whole and in the mix, regions, C-Score) is read against that donor half only |
| `--seq-ref-half` | with --seq-ref: that sealed donor half only (for a sample of the other half) |
| `--terr-counted` | DEVELOPMENT: on sequencing, the islands' expectation from the reference's own reads in the sample's mix (expected_H_mix_counts), against --seq-ref-half's donors when given |
| `--seq-copies` | DEVELOPMENT: on sequencing, count the sample's calls as copies of fewer molecules, by its own copy distribution measured at the library-floor sites (linear-amplification libraries; DEV-ONE-DRAW-01) |
| `--line-wide` | DEVELOPMENT (2026-11-08, DEV-METAA-HEALTHY-01): the array's line measured on every site this sample's own mix holds firmly (below 0.05 or above 0.95), the identity sites of the cells found set aside, instead of only the ruler's anchors |
| `--seq-variant-mask` | DEVELOPMENT (edit 289): IAM-A's steady-state maintenance errors and chances leave out CpGs that are common single-base variants (dbSNP 151 common, Runtime Matrices/Variant_Mask); a sample and its healthy line read alike |
| `--seq-spread` | DEVELOPMENT (2026-11-27, edit 286): on sequencing, expectations beta-binomial with the atlas's person-to-person spread in the sample's shares, in place of the copy correction, for whole-sample Met-A, the regions and Met-A in the mix |
| `--line-censored` | DEVELOPMENT (2026-11-07, DEV-METAA-HEALTHY-01): the array's line at the anchor sites measured with readings at exactly 0 or 1 counted as censored |
| `--floor-class` | DEVELOPMENT (2026-11-07): the islands read with the sample's and the reference's floors each counted at the islands read, where the sample's own mix expects them unmarked, both at the higher (stage_metaa_atlas.FLOOR_CLASS) |
| `--floor-equal` | DEVELOPMENT: read a sequenced sample and its reference at a common library floor (the higher of the two) |
| `--library-floor` | DEVELOPMENT (decision D14, off the button): the library floor (A07) and its sample floor, until rebased on the law's stray level |
| `--old-readings` | DEVELOPMENT (decision D18, off the button): the retired atlas-in-mix entropy ratio and clustering readings, their skies and the older globe, for comparison only |
| `--input-floors` | DEVELOPMENT: an atlas input floors file in the committed format (gsm, cell, half, floor, calls), for synthetics |
| `--terr-counts` | DEVELOPMENT: a per-half island counts file in the committed format (cell, probe, mA, nA, mB, nB), for synthetics |
| `--pred-raw` | development (2026-11-07): the healthy prediction of an array on its own values, not on the atlas ruler's |
| `--curve-cal` | DEVELOPMENT (2026-11-08, DEV-METAA-HEALTHY-01): arrays only; each probe design's response curve measured on this array's own calibrators (sites where every cell found holds the same atlas level, never islands or domains) and mapped onto IAM-Atlas v2.1 before the cell shares (stage_t_selftare.curve_cal) |
| `--plant-ends` | TESTS ONLY (2026-11-10, the self-calibration synthetic): on a .pat input, at each molecule's outermost call a C read T with probability END_CT and a T read C with END_TC, and at every call a C read T with ALL_CT (stage_seq_values.plant_ends); a PLANTED banner |
| `--seq-self-cal-mix` | DEVELOPMENT (2026-11-10, with --seq-self-cal): Met-A's expectation is every found cell's IAM Sequencing Atlas inner level mixed in this sample's shares, with this library's measured molecule-end error flipping calls in proportion to each state's share at each site (stage_metaa_atlas.mix_forward); every read records A_mix_forward beside the other forms |
| `--seq-self-cal-disorder` | DEVELOPMENT (2026-11-10, with --seq-self-cal): Met-A as the observed disorder minus the disorder this library's measured molecule-end error adds (in expectation under counting), against the IAM Sequencing Atlas's inner level; every read records A_disorder_side beside the other forms |
| `--seq-self-cal-dump` | DEVELOPMENT (2026-11-12, with --seq-self-cal): write each read cell's per-site self-calibration inputs (reads, end reads, end and all marked calls, the measured level, the atlas's inner and published levels mixed in the sample's shares) to PREFIX_<cell>.csv.gz, for diagnosis; changes no reading |
| `--seq-self-cal-own` | DEVELOPMENT (2026-11-12, with --seq-self-cal): the sixth form; the disorder the library's molecule-end error adds, computed at the library's own level at each of the cell's identity sites, the end error measured at those sites by mixed atlas level (stage_metaa_atlas.own_level_added), taken out of the observed disorder; every read records A_own_level beside the other forms |
| `--seq-self-cal-agree` | DEVELOPMENT (2026-11-11, with --seq-self-cal): the fifth form; the library's two molecule-end error rates measured where every found cell agrees (all at most 0.1 or all at least 0.9 on IAM-Atlas v2.1; stage_metaa_atlas.agree_rates), put into the mixed forward model (mix_forward); every read records A_agree beside the other forms |
| `--seq-end-cal` | DEVELOPMENT (2026-11-12, with --seq-self-cal; the self-calibration's eighth form): before the cell shares, a first Deconvolver pass finds the cells, the library's two molecule-end error rates are measured where those cells agree on the atlas (agree_rates), every site's level is corrected for them (end_corrected_levels), and the shares and every reading then use the corrected levels |
| `--seq-self-cal-reach` | DEVELOPMENT (2026-11-12, with --seq-self-cal; the seventh form): Met-A read on the library's calls past each side's reach (marked side: past the last call; unmarked side: past the last N calls), against the IAM Sequencing Atlas's level past the same reach (its inner references at one and N calls); nothing corrected; every read records A_reach beside the other forms |
| `--seq-self-cal-data` | DEVELOPMENT (2026-11-10, with --seq-self-cal): Met-A read on this library's own calls with its measured molecule-end error taken out, against the IAM Sequencing Atlas's inner level (stage_metaa_atlas.read_in_mix); every read also records A_without, A_expectation_side and A_data_side |
| `--seq-self-cal` | DEVELOPMENT (2026-11-10, sequencing step 1): on a .pat input, Met-A's healthy expectation is the IAM Sequencing Atlas's inner level (its donors without their molecule-end calls) moved by this library's own measured end error per side (stage_metaa_atlas.self_calibrated); nothing cut, nothing borrowed from other samples |
| `--seq-trim-ends` | DEVELOPMENT (2026-11-09): on a .pat input, the N outermost CpG calls at each end of every molecule left out before any reading (library chemistry at read ends; stage_seq_values.trim_pat) |
| `--seq-noise-weight` | DEVELOPMENT (2026-11-09): on sequencing, the IAM-Deconvolver weights each site by its own read count's counting noise (from the model's prediction, as each sky pixel by its noise); off until its synthetic is met |
| `--seq-atlas-dir` | DEVELOPMENT (2026-11-09): on sequencing, read against a rebuilt IAM Sequencing Atlas in DIR (DIR/array_sites/ for the in-mix readings, DIR/deconv_reference_v1.parquet for the Deconvolver) instead of the committed one; e.g. the atlas counted with the molecules' end calls left out, for samples read with --seq-trim-ends; the bundle names it and the reference door records it as not door-checked |
| `--one-scale` | DEVELOPMENT (2026-11-09): arrays; the per-cell readings (Met-A, C-Score, departures) on Stage 1's values, one scale with the array's own measured line (the self-tare map rescales only its 6,963 anchor probes and leaves the rest raw, so 3 to 7 percent of identity sites were corrected twice); the self-tare path's per-cell Met-A kept beside it as met_a_each_cell_selftare |

### Sample data

| Option | Takes | What the chain does with it | What it cannot give | Runs on the branch | Status |
|---|---|---|---|---|---|
| `--grn` | the array's green-channel raw file (IDAT, .gz allowed), given with --red: Illumina EPIC v1, EPIC v2 or 450K, read from the file's header | EPIC v1 and 450K: Stage 0 custody, detection and control-probe checks, Stage 1 calibration (methylprep 1.7.1, pinned manifests); EPIC v2: the same detection limits (SeSAMe's pOOBAH) and the same control-probe checks, calibration by SeSAMe, replicate probes averaged onto EPIC v1 names; then every array reading on the IAM-Atlas v2.1 sites the array carries | 450K covers fewer of the atlas's sites; the coverage gate states how many. Arrays carry no molecules: the molecule readings (counter, coupling, run lengths, origin) do not apply | EPIC v1 and EPIC v2: 47 public whole-blood DNAs run on both platforms (GSE286313), being read now; 450K and EPIC v1 sorted cells: 27 held-out atlas arrays (25 cell types) through the isolated-cells route on the branch, 25 read to the end and 2 stopped at intake with their reason; the Deconvolver's top call was the array's own cell type in 23 of 25 | IN USE |
| `--red` | the array's red-channel raw file (IDAT, .gz allowed), given with --grn | as --grn | as --grn | not yet confirmed end to end | IN USE |
| `--betas` | a table of methylation values per array site (CSV: site id, value) read as an array sample; the Deconvolver and every array reading run on it | every array reading on the values as given | no custody or control-probe checks (no raw files); the calibration that produced the values is the provider's | not yet confirmed end to end | IN USE |
| `--pat` | a molecule file of a bisulfite or enzymatic sequencing library (wgbstools .pat or .pat.gz, hg19 CpG numbering): every molecule with its CpG pattern | every sequencing reading: intake and sex from chrX/chrY, the Deconvolver on Atlas_IAMCell v3, each cell scored on IAM's Law, the whole-sample count read by origin, the Law Sphere, the Locator, regions, the window reader | no fragment ends or lengths (give --fragment-bam beside it for the fragment family) | synthetic whole-genome samples with known answers (planted and at the law), run end to end; real samples: not yet | IN USE |
| `--geo-pat` | a GEO sample accession (GSM...) whose molecule file is fetched and read as --pat | as --pat | only samples GEO publishes as .pat files | not yet confirmed end to end | IN USE |
| `--geo-dir` | where --geo-pat files are written (default: a temporary folder) | - | - | not yet confirmed end to end | IN USE |
| `--bam` | an aligned bisulfite or enzymatic sequencing BAM (bwa-meth or Bismark), given with --ref-fasta; the chain counts the molecules itself | as --pat, plus the fragment family from the same file when it is paired-end, and the conversion rate from non-CpG cytosines | - | not yet confirmed end to end | IN USE |
| `--ref-fasta` | the indexed reference FASTA the --bam was aligned to | - | - | not yet confirmed end to end | IN USE |
| `--assembly` | the genome build of --bam (hg19; mm10 is read for counts only) | - | - | not yet confirmed end to end | IN USE |
| `--fragment-bam` | an aligned paired-end BAM of the same library as --pat, read only for fragment ends and lengths (size profile, nucleosome footprint, positioning sharpness, and their check against the Deconvolver's shares); with --bam that same file is read | the fragment family | - | not yet confirmed end to end | IN USE |
| `--coverage` | a per-CpG methylation file: Bismark coverage (.cov), a CpG table (chrom, position, methylated, all reads) or a bedGraph of levels | every reading made from per-CpG counts: the Deconvolver, regions, the globes, the residual sky | the molecule readings (counter, coupling, run lengths, origin): the file keeps no molecule linkage; the report says so | not yet: the same library as molecules and as a coverage file is in the route-map run | IN USE |
| `--coverage-format` | the --coverage file's format: auto (read from its first line), bismark-cov, cpg-table or level-bedgraph | - | - | not yet confirmed end to end | IN USE |
| `--genome` | the genome build of --coverage positions: hg19, or hg38 (moved to hg19 with the UCSC chain) | - | - | not yet confirmed end to end | IN USE |
| `--cpg-bed` | the hg19 CpG dictionary (CpG.bed.gz of the aligner index release hg19-bwameth-index-v1); needed with --coverage (or IAM_CPG_BED) | - | - | not yet confirmed end to end | IN USE |
| `--alignment-qc` | a JSON from the alignment step with its conversion rate and duplicate fraction, read by intake | - | - | not yet confirmed end to end | IN USE |

### About the sample

| Option | What it is |
|---|---|
| `--specimen` | what the sample is (whole blood, buffy coat, plasma, serum, tissue, sorted cells, ...); picks the route only, never the cell: the Deconvolver decides what is in it |
| `--sex` | declared sex (F or M), optional; when given it is compared with the sample's own sex chromosomes, otherwise the sample's sex is recorded |
| `--age` | declared age in years, optional; recorded, read by no stage |
| `--id` | the sample's name in the report and bundle |
| `--patient-id` | an already-hashed identifier of the person; a cleartext one is hashed here |
| `--covariate` | a phenotype or covariate recorded with this run, repeatable (for example --covariate cohort=X); recorded, read by no stage |
| `--covariates` | a JSON object of covariates, merged with any --covariate |
| `--array-type` | the declared array type (EPIC_v1, EPIC_v2, HM450); omit to take it from the IDAT header |
| `--seq-chemistry` | the chemistry of the sequencing input (bisulfite or enzymatic conversion) |
| `--seq-cell` | the cell type of a sorted or isolated sequenced sample, when known; otherwise the Deconvolver's main cell is used, never the specimen's words |
| `--cell-panel` | the cells the Deconvolver splits the sample into: 'atlas' (every cell type of the reference atlas: Atlas_IAMCell v3 for sequencing, IAM-Atlas v2.1 for arrays) or 'blood' (the six blood cells) |

### An earlier sample of the same person

| Option | What it is |
|---|---|
| `--prior-betas` | the values of an earlier array of the same person (as written by --save-betas), given with --prior-bundle, for the difference map |
| `--prior-bundle` | the bundle of that earlier sample; the difference is refused unless both carry the same identifier hash, array type and pipeline |
| `--prior-pat` | a molecule file of an earlier sample of the same person or specimen, for the genome globe's comparison |
| `--prior-geo-pat` | the same as --prior-pat, fetched from GEO |
| `--prior-name` | what the earlier file is, as the globe names it |

### Outputs

| Option | What it is |
|---|---|
| `--out` | the report (HTML) to write; the researcher and plain PDFs are written beside it |
| `--bundle` | where to write the bundle (JSON): every stage's output |
| `--no-bundle` | do not write the bundle beside the report (it is written by default) |
| `--ledger` | append one row per run to this JSONL ledger (default: evidence_ledger.jsonl beside the report) |
| `--intake-log` | append intake and integrity records here |
| `--manifest-dir` | write the immutable per-sample manifest here |
| `--save-betas` | also write the sample's calibrated array values (after the detection mask) as cpg_id,beta (.parquet or .csv) |
| `--globe-blocks-out` | save the Globe's score per block of 10 neighboring sites (kept for pooling across samples) |
| `--q2-counts-out` | save the maintenance counter's raw tallies, stamped with the counter's fingerprint (kept for re-reading without the molecules) |
| `--law-counts-out` | save the sample's per-unit molecule counts and its shares (what --build law-sphere-sweep and law-sphere-fit read) |
| `--law-sphere-out` | save the Law Sphere's per-unit layers |
| `--explorer-spec` | also write the report globe's layers as a Globe Explorer spec (JSON) |
| `--banner` | a statement printed at the top of the report and both PDFs (for example that a change was planted into the sample for a test) |

### Run controls

| Option | What it is |
|---|---|
| `--workers` | processes used to count --bam |
| `--q2-positions` | the hg19 CpG positions file (hg19_cpg_positions.npz; or IAM_Q2_POSITIONS): the counter also tallies the maintenance error by CpG density |
| `--sesame-rscript` | the Rscript of an environment with Bioconductor sesame, for EPIC v2 arrays (default: Rscript on the PATH, or METHYLPHYS_SESAME_RSCRIPT) |
| `--no-territories` | skip the region readings |
| `--no-locator` | skip the Locator (where the sample changed, place by place) |
| `--no-info-sphere` | skip the information sphere |
| `--no-prefetch` | run each molecule pass on its own, one after another, instead of side by side (results are identical; uses less memory) |
| `--no-intake` | skip Stage 0 (recorded in the report as skipped) |

### Measurements by role (readings that need a measurement no sequencing file carries)

| Option | What it is |
|---|---|
| `--hairpin-pairs` | double-stranded (hairpin-linked) pairs at held CpGs: columns nM, nH, nU (both, one, no strand marked) and optional x (looseness); without it the dyad triple is not available |
| `--nascent` | a pulse-labeled nascent-strand time course at held CpGs: columns hours, meth, calls, x; without it the copy-timing lag is not available |
| `--cycle-hours` | the measured cell-cycle time in hours; without it the lag's share of held loss is not read |
| `--cycle-hours-se` | the standard uncertainty of --cycle-hours |
| `--donor-ratio` | the measured SAM/SAH ratio of the sample's tissue; without it the methyl-donor pressure is not available |
| `--donor-ratio-se` | the standard uncertainty of --donor-ratio |

### Builders (tools; no sample is read)

| Option | What it is |
|---|---|
| `--build` | build a reference or a reference picture instead of reading a sample (see the --build-* options) |
| `--build-about` | with --build info-globe: the explanation beside the picture |
| `--build-input` | with --build: the input file (a level matrix for info-sphere; a per-CpG table for seq-table) |
| `--build-groups` | with --build info-sphere: JSON {name: [site ids]} of site groups |
| `--build-random` | with --build info-sphere: random groups per named group (default 500) |
| `--build-out` | with --build: where the built file is written |
| `--build-samples` | with --build: the samples list or the table's FORMAT:GENOME:CPG_BED |
| `--build-cell` | with --build: the cell's name |
| `--build-block` | with --build seq-atlas: the block of hg19 CpGs, 0-based, end excluded |
| `--build-name` | the atlas's name on a picture built from --build-input |
| `--build-construction` | with --build info-sphere: the construction used |
| `--build-mix` | with --build constructed-draw: atlas tissues added and their shares (test material only) |
| `--build-depth` | with --build constructed-draw: reads per site in each half |
| `--build-with-mk` | with --build seq-deconv-ref: keep the megakaryocyte column |
| `--law-counts` | with --build law-sphere-sweep or law-sphere-fit: the run's saved counts (its shares), with --pat |
| `--law-vary` | with --build law-sphere-sweep or law-sphere-fit: the run-time input varied and its range, KEY=LO:HI:N |
| `--law-vary-cell` | with --law-vary share=LO:HI:N: the cell whose share is varied |
| `--genome-region` | with the genome globe: CpGs per region (default 1000) |

### Options being removed from the finished one button

| Option | What it is |
|---|---|
| `--slide-ref-table` | same-run control samples to tare against: the field's comparison; IAM's gauge needs no controls |
| `--iama-ref-table` | same-run control samples to tare the maintenance reading against: the field's comparison |
| `--site-table` | the retired per-site table route of the earlier chain |
| `--seq-pipeline` | the pipeline that produced --site-table |
| `--slide-ref-A` | same-run control values to tare against: the field's comparison; IAM's gauge needs no controls |
| `--metaa-atlas-ref-A` | control values to tare an array reading against: the field's comparison |
| `--engine` | kept so recorded commands still run |
| `--commissioned-only` | read only the instruments commissioned on the earlier chain |
| `--full-chain` | every development reading beside the commissioned ones |
| `--atlas-v2` | the earlier atlas v2 for development options |
| `--no-floor-class` | read the islands without the islands floor route |
| `--no-lab-correction` | read without the laboratory correction |
| `--lambda-bam` | the same reads aligned to the lambda spike-in genome alone, for the conversion meter on lambda |
| `--lambda-fasta` | the lambda genome FASTA (NC_001416.1) for --lambda-bam |

## 2. Specimen routes

No specimen is refused for its type. Each word below was sent through the intake's own functions when this text was built.

| Specimen word | Route |
|---|---|
| whole blood | whole blood |
| buffy coat | buffy coat |
| PBMC | cellular mixture |
| plasma | cell-free DNA |
| serum | cell-free DNA |
| cfDNA | cell-free DNA |
| cell-free DNA | cell-free DNA |
| liquid biopsy | cell-free DNA |
| urine cfDNA | cell-free DNA |
| CSF cell-free DNA | cell-free DNA |
| urine | cellular mixture |
| saliva | cellular mixture |
| buccal swab | cellular mixture |
| stool | cellular mixture |
| CSF | cellular mixture |
| bone marrow | cellular mixture |
| tissue | cellular mixture |
| tumor | cellular mixture |
| biopsy | cellular mixture |
| FFPE tissue | cellular mixture |
| cell line | cellular mixture |
| cultured cells | cellular mixture |
| sorted CD8 T cells | named cell |
| isolated neutrophils | isolated neutrophils |
| sperm | cellular mixture |
| unknown | cellular mixture |
| (none given) | cellular mixture |

## 3. Routes into the one button

| Route | Takes | Where | What it does | Machine | Note |
|---|---|---|---|---|---|
| split_align | FASTQ in SRA (by run accession) | .github/workflows/split_align.yml with Biological_Physics/MethylPhys/doors/data/DEV_ERASE_01/erase_gh.sh | reads fetched in blocks from SRA (fastq-dump), aligned by bwa-meth to hg19 + lambda + pUC19 on up to 20 GitHub machines (the index streamed from the release hg19-bwameth-index-v1 and checked against its SHA256SUMS), duplicates marked, molecules written as .pat per chunk and merged (merge_pats.py), then read once by the one button | GitHub, up to 20 machines; a 30-60 GB run in a few hours | to finish: a researcher's own FASTQ files as well as SRA accessions; the one button called with no development option |
| cov_read | published per-CpG tables (Bismark .cov, CpG tables) | .github/workflows/cov_read.yml with a committed job script | the hg19 CpG dictionary taken once from the index release (checksum verified), each table written onto the chain's CpG numbering and read by the one button, one sample per job | GitHub | now also the one button's own --coverage option |
| geo_pat | GEO molecule files | .github/workflows/geo_pat.yml; the one button's --geo-pat | the .pat file fetched from GEO by accession and read as --pat | GitHub (the researcher's own fork) or the researcher's own machine | - |
| my_samples | IDAT pairs in a repository folder | .github/workflows/my_samples.yml | each IDAT pair in the folder read by the one button | GitHub | to update: it still offers same-run control references (the retired tare) and names older specimen words |
| own_machine | any input, whole genome | the researcher's own machine or their own cloud account | Atlas_IAMCell v3 downloaded from Zenodo and checked by atlas/tools/fetch_atlas_v3.py (one command), then the one button | about 25 GB of disk for the sequencing atlas, 16-32 GB of memory | arrays need only IAM-Atlas v2.1, which is in the repository |

## 4. Reference files

### 4.1 Outside the repository

| Release | Kind | Source | How it is fetched | How it is checked | Read by |
|---|---|---|---|---|---|
| Atlas_IAMCell_v3 (14 archives: tier0 and tier1 layers) | sequencing reference atlas | Zenodo 10.5281/zenodo.25001829 | tools/fetch_atlas_v3.py (resumable; each archive against SHA256SUMS.txt), then IAMCELL_ATLAS=<folder> | every archive's sha256 against the release's SHA256SUMS.txt; the reference door checks every manifest file's size and each file's sha256 when read (stage_iamcell_atlas.door) | stage_iamcell_atlas, stage_seq_atlas (Deconvolver reference v3), stage_law_sphere, stage_atlas_layers, stage_percell_law, stage_where |
| Illumina manifests: HumanMethylation450k_15017482_v3.csv.gz, MethylationEPIC_v-1-0_B4.CoreColumns.csv.gz, HumanMethylationEPIC_manifest_v2.csv.gz | array manifests | Illumina, through methylprep's manifest cache | methylprep downloads on first use (IAM_MANIFEST / --manifest-dir to point at a copy) | each pinned by sha256 in stage_1_idat_calibration._check_pins (450K b40e210b..., EPIC v1 855064a2..., EPIC v2 697a46f2...); any other manifest is refused | Stage 0 intake (array type), Stage 1 calibration (EPIC v1, 450K) |
| R + Bioconductor sesame and sesameData (EPICv2 annotation) | array calibrator (software and data) | Bioconductor (conda-forge / bioconda) | installed with R; sesameDataCache() once; the one button finds Rscript on the PATH, or METHYLPHYS_SESAME_RSCRIPT / --sesame-rscript | the steps SeSAMe used are recorded in the bundle (epic_v2.calibrator) | EPIC v2 IDAT pairs (dev_stages.epicv2_calibrate) |
| UCSC hg19 annotation (cpgIslandExt, refGene, rmsk and others for the Locator's place tables) | genome annotation | hgdownload.soe.ucsc.edu goldenPath/hg19/database | tools/build_where_tables.py (builds where_units_v2, where_regions_v2, where_ref_v2 into Runtime Matrices/Where) | the built tables are in the repository with their sha256 | stage_where (the Locator) |
| UCSC hg38ToHg19 chain | coordinate lift | UCSC, through pyliftover | pyliftover downloads on first use | positions that do not map, or map to several places, are dropped and counted | stage_seq_atlas.lift_to_hg19 (--coverage --genome hg38) |
| hg19-bwameth-index-v1 (GitHub release of the repository) | aligner index and CpG dictionary | github.com/hmahaffeyges/IAM-Validation/releases/tag/hg19-bwameth-index-v1 (built once by build_index.yml) | streamed in parts listed in its SHA256SUMS by the alignment jobs (erase_gh.sh) and the coverage workflow (cov_read.yml) | the whole stream's sha256 against SHA256SUMS ('stream' line); CpG.bed.gz must hold 28,217,448 CpGs | alignment (bwa-meth on hg19 + lambda + pUC19), wgbstools' CpG.bed.gz for stage_seq_atlas.table_to_lbeta (--coverage, --cpg-bed / IAM_CPG_BED) |
| hg19_cpg_positions.npz | CpG positions | built from the hg19 CpG dictionary (CpG.bed.gz in the public aligner index release hg19-bwameth-index-v1); to be published with the chain's release (too large for the repository) | IAM_Q2_POSITIONS=<file> or --q2-positions | its own length against the CpG dictionary | stage_q2_selfref (density tallies), stage_v4 |
| methylprep 1.7.1 | array calibrator (software) | PyPI | requirements.txt | version pinned in stage_1_idat_calibration._check_pins | Stage 1 (EPIC v1 and 450K IDAT pairs) |
| mm10-bwameth-index-v1 (GitHub release) | aligner index (mouse) | github.com/hmahaffeyges/IAM-Validation/releases/tag/mm10-bwameth-index-v1 | as hg19 (INDEX_TAG_MM10) | stream sha256 against SHA256SUMS | alignment of mouse libraries (test material only) |

### 4.2 In the repository

Each file's sha256 is its fingerprint at this build. 'Named in' lists the chain files whose code names the file (by name, or by folder and file stem).

#### Atlas_Law_Calibration: each library's law calibration (laboratory terms) (3 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 401 | `b88a220b3a7f3def` | - | stage_atlas_layers.py, stage_iamcell_atlas.py, wire_checks.py |
| atlas_law_calibration_v1.json | 18,471 | `19e4ba91351a5333` | JSON, keys: laboratory_terms, columns, version | build_atlas_calibration.py, stage_atlas_layers.py |
| atlas_law_calibration_v3.json | 12,610 | `080060f0b9067621` | JSON, keys: version, laboratory_terms, columns | build_atlas_calibration.py, stage_atlas_layers.py |

#### Atlas_V21: the array atlas v2.1 (4 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| sequencing_term_v1.json | 486 | `8413e6a5d5e16997` | JSON, keys: source, rule, a, b, basis, status, used_for | stage_array_law.py, stage_metaa_atlas.py |
| sex_chromosome_sites_v21.json | 497,321 | `7cbb4a517fe4ce66` | JSON, keys: about, atlas_sites, x_sites, y_sites, sites_without_chromosome, manifests_sha256, array_probes, X_array, Y_array, source, X, Y | report_globe_v4.py |
| sky_order_v21.npz | 2,538,475 | `c61c2f7efd8e6b2c` | arrays: order (813950,), unplaced (), nside (), sites_sha256 (), epic_manifest_sha256 (), hm450_manifest_sha256 () | report_globe_v4.py, stage_array_law.py, stage_metaa_atlas.py, stage_q2_globe.py |
| territories_seq_band_v1.json | 343 | `b75d17db575132c2` | JSON, keys: islands, domains, rule | no chain code |

#### Bare_Side: per-type measured D and spread (healthy_bare_side_v1) (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 423 | `9a405001b466564b` | - | stage_iamcell_atlas.py, wire_checks.py |
| healthy_bare_side_v1.json | 10,067 | `a399da6b692e60d6` | JSON, keys: within_type_sd_lnD, between_type_sd_lnD, central_D0, types, slope_lnD_per_L | stage_law_constants.py |

#### CScore_Limits: limits for spatial clustering of departures (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| cell_factors_v1.json | 690 | `e2b1754b825c5952` | JSON, keys: cells | stage_metaa_atlas.py |
| platform_term_450k.json | 597 | `218aa88e68238dae` | JSON, keys: platform, bloods, neighbor_corr_median, factor, rule, source, status, record | stage_metaa_atlas.py |

#### Celltype_Marker: marker panels (older tools) (6 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 843 | `8dbbd47e614ae525` | - | stage_iamcell_atlas.py, wire_checks.py |
| detection_panel_v3.json | 552,100 | `30b3f774a286859e` | JSON, keys: markers, blood_ref, foreign_ref, blood_columns, noise_floor, not_detectable. version v3; built 2026-09-27 | toolkit_foreign_detection.py |
| iamatlas_celltype_markers_v0_2.json | 200,311 | `e63d518f7cb08656` | JSON, keys: artifact_id, source_atlas, source_sha256, selection_method, selection_criterion, algorithm_provenance, n_top_per_celltype, n_celltypes, celltype_to_class, H_min_by_class, build_date, build_session ... | no chain code |
| iamatlas_celltype_markers_v0_3_TRIAL.json | 353,405 | `76b8f82a2b3da578` | JSON, keys: markers_by_celltype, report. version v0_3_TRIAL; built 2026-09-22 | no chain code |
| percell_exclusivity_v0.json | 20,373 | `bdbd8c3431f7dba6` | JSON, keys: entries | no chain code |
| twin_family_thresholds_v1.json | 1,258 | `ac7163ee1aaddfa7` | JSON, keys: twin_r, cross_source_r, cross_source_low_coverage, cross_source_high_coverage, min_separating_loci, sep_delta, min_celltype_coverage, n_celltype_markers_per_celltype. version v1; built 2026-09-27 | dev_comp_methods.py, stage_atlas_u3.py |

#### Clock_Sites: age-clock sites (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| epitoc2_sites.csv | 3,982 | `2839b1f6c1637063` | text table, 166 lines; header: # The 163 epiTOC2 mitotic-clock CpGs (Illumina probe IDs) with each site's per-round de novo methylation probability delta and fetal level beta0. | run_sample.py, stage_entropy_law.py, wire_checks_owed.py |
| epitoc2_sites_v3.csv | 6,210 | `7e7eddd052e3ba3d` | text table, 166 lines; header: # The 163 epiTOC2 mitotic-clock CpGs (Teschendorff 2020, Genome Medicine 12:56) keyed by CpG number: the hg19 CpG index shared by the | run_sample.py, stage_entropy_law.py, wire_checks_owed.py |

#### Coupling: coupling reference (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| coupling_reference_v1.json | 2,888 | `d80da242578ad1af` | JSON, keys: rule, reference, band, n_read, n_listed, source | stage_coupling.py |

#### Deconv_Tools: Deconvolver reference: class maps, levels, lineage groups, plasma ranges (10 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 332 | `8990e3c2edd64b96` | - | stage_iamcell_atlas.py, wire_checks.py |
| deconv_tools_ref_v1.json | 24,963 | `b38457db1993cf3d` | JSON, keys: version, built, types, lineage_group, G, has_classes, n_units, n_axis, rho, phi, healthy_plasma, source ... | no chain code |
| deconv_tools_ref_v1_N.npz | 18,255,103 | `f25b6276170b00bc` | arrays: N (143455, 58) | no chain code |
| deconv_tools_ref_v1_Nc.npz | 10,317,351 | `f0d57148123681c7` | arrays: Nc (143455, 58) | no chain code |
| deconv_tools_ref_v1_P.npz | 13,261,367 | `3431fe299e631b17` | arrays: P (143455, 58) | no chain code |
| deconv_tools_ref_v1_Q_held.npz | 12,099,647 | `a10f238afc4c3078` | arrays: Q_held (143455, 58) | no chain code |
| deconv_tools_ref_v1_Q_loose.npz | 12,434,856 | `d418bf2de89fb25d` | arrays: Q_loose (143455, 58) | no chain code |
| deconv_tools_ref_v1_Q_unm.npz | 11,454,368 | `f7f8ba3c0d0cfca7` | arrays: Q_unm (143455, 58) | no chain code |
| deconv_tools_ref_v1_SIG.npz | 5,235,118 | `ab32af58c933d3cb` | arrays: SIG (143455, 58) | no chain code |
| deconv_tools_ref_v1_units.npz | 212,128 | `5fd9b3d2410b0424` | arrays: units (143455,), axis (143455,) | no chain code |

#### Development: development references (3 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| dev_foreign_placenta_EPIC_v1.json | 287,112 | `667a984418e3d35d` | JSON, keys: version, label, name, template_arrays, sites, template, blood_profiles, rule, n_extra_sites | dev_stages.py, wire_checks_rows.py |
| dev_metA_450K_neutrophils_v0.json | 84,847 | `fef7a8e25f1ce960` | JSON, keys: version, label, date, platform, rule, refs, sites, floor, precision_heldout, note | no chain code |
| dev_selftare_450K_v0.json | 2,250,363 | `333d655115b9ad24` | JSON, keys: version, label, date, rule, ref_anchors, sets | dev_stages.py, stage_t_selftare.py |

#### Directional Panel: directional panel (unread) (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| bidirectional_decomposition.py | 22,485 | `76e5dd633948e1d5` | - | no chain code |
| directional_panels_v1_0.json | 5,108 | `db71413c3d20c454` | JSON, keys: version, date, schema_note, scoring_formula_reference, panels | no chain code |

#### Gauge: the gauge marks (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| cell_gauge_marks_v1.json | 5,221 | `f7071161476c8efe` | JSON, keys: book, floor, normal, breach, full_surface, left_region, right_region, direction_entry, normal_by_instrument, reading, misreading, forbidden ... | report_v3.py, report_v4.py |

#### IAMCell_v3 (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| deconv_reference_v3.json | 13,116 | `d9aa62f167ba8fb1` | JSON, keys: cells, markers, per_class, per_cell_kept, sd_floor, min_calls, thin_cell_cpg_pairs_from_law_level, rule, atlas_files_sha256, output_sha256 | run_sample.py, stage_deconv_tools.py, stage_fragments.py, stage_seq_atlas.py, stage_v4.py, wire_checks.py, wire_checks_ident.py, wire_checks_lawref.py |
| deconv_reference_v3.parquet | 2,659,064 | `4400367f787ba4e5` | table: 6,646 rows x 149 columns (probe, adipocytes/mu, aorta endothelium/mu, b cells/mu, bladder epithelium/mu, breast basal epithelium/mu, breast luminal epithelium/mu, cardiomyocyte/mu ...) | run_sample.py, stage_deconv_tools.py, stage_fragments.py, stage_seq_atlas.py, stage_v4.py, wire_checks.py, wire_checks_decisions.py, wire_checks_ident.py, wire_checks_lawref.py |

#### IAMRCell: IAMCell section readings list (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| readings_v1.json | 52,203 | `f673a87aa8aa6e21` | JSON, keys: version, families, readings, sha256_12 | stage_iamrcell.py, wire_checks.py |

#### IAM_A_Positions: each type's position on the derived line (3 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| hg19_cpg_chrom_ranges.json | 1,389 | `fb08d2fbfd159304` | JSON, keys: version, date, source, use, ranges | run_sample.py, stage_q0_intake.py, stage_q2_selfref.py, stage_where_shape.py |
| iama_positions_v1.json | 1,039 | `0bfaefa272739108` | JSON, keys: version, date, status, eps0, rule, cells, pipeline_note, evidence | run_sample.py, stage_q_iam_a.py |
| iama_positions_v2.json | 1,807 | `1bf9bf49b38c0ef5` | JSON, keys: version, date, status, eps0, rule, cells, pipeline_note, supersedes, evidence | run_sample.py, stage_q_iam_a.py |

#### IAM_A_SelfRef: self-reference line and its references (8 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 1,081 | `b08d2ac4014e05a9` | - | stage_iamcell_atlas.py, wire_checks.py |
| band_v1.json | 19,120 | `d4c32f760d98ad14` | JSON, keys: lo, hi, median, n, labs, rule, line_version, version, hansen_pooled, hansen_refused, chain_stamp | stage_q2_selfref.py |
| band_v2.json | 15,518 | `1bbb799403581d0e` | JSON, keys: lo, hi, median, n, labs, rule, line, version, status, check_v1, chain_stamp | stage_q2_selfref.py |
| build_shape_ref_v2.py | 3,317 | `1009c16d2f1ecaf4` | - | stage_q2_selfref.py |
| derived_line_v1.json | 1,540 | `8800b4e2a6599339` | JSON, keys: version, kind, axis, firm_by_coupling, slope, slope_kind, eps0, eraser_ratio, derivation, forward_model, forward_runs, note ... | stage_metaa_atlas.py, stage_q2_selfref.py |
| selfref_line_v1.json | 19,569 | `540157559b9e27bb` | JSON, keys: axis, firm, slope, cells, samples, residual_abs_median, within_0_003, cut, tile_cpgs, version, built_from, chain_stamp | stage_q2_selfref.py |
| shape_reference_v1.json | 23,769 | `41470faf73551699` | JSON, keys: kind, margin, margin_basis, cells, samples, version, built_from, chain_stamp | stage_q2_selfref.py |
| shape_reference_v2.json | 24,247 | `a68fa92eda25cda8` | JSON, keys: kind, margin, margin_basis, cells, samples, version, built_from, chain_stamp | stage_q2_selfref.py |

#### Info_Sphere: the Information Sphere's pixel map (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| layout_v5.npz | 2,708,275 | `4ac216bdaed1e691` | arrays: ids (191458,), X (191458, 3), cell (191458,), sgn (191458,), size (191458,), margin (191458,), cells (79,), cell_family (79,) ... | stage_info_sphere.py |

#### Intake: intake rules (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| intake_thresholds_v1.json | 1,479 | `58f7e6073e8f2a5c` | JSON, keys: call_rate, detection, bead, bisulfite_conversion. version v1; built 2026-09-27 | run_sample.py, stage_0_intake.py |
| intake_thresholds_v2.json | 3,761 | `c0941e5a58d2f95f` | JSON, keys: call_rate, detection, bead, bisulfite_conversion, hybridization, extension. version v2; built 2026-10-21 | run_sample.py, stage_0_intake.py |

#### Lab_Correction: conversion correction (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| conversion_ref_v1.json | 18,014 | `47f42efae9065084` | JSON, keys: q_ref, libraries, skipped, q_p05, q_p95, q_mean, q_sd, basis, by_library | stage_conv_corr.py, wire_checks_owed.py |

#### Met_A_Floors: entropy floors and identity sites (sequencing and arrays) (9 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 1,032 | `4a5c007c4f3d1b49` | - | stage_iamcell_atlas.py, wire_checks.py |
| blood_composition_EPIC_v1.json | 573,241 | `6ad3dfb0e01a70ee` | JSON, keys: version, date, groups, markers, mu_markers, profiles_at_neutrophil_sites, neutrophil_sites, group_of_cell, rule | conductor_v3.py, dev_comp_methods.py, dev_stages.py, reference_globes.py, release_check_v3.py, report_globe_v4.py, run_sample.py, stage_a_composition_v2.py, stage_atlas_u3.py |
| metA_floors_v1_2_ALLCELLS_development.json | 1,769,692 | `6e4b66b7541d880b` | JSON, keys: version, rule, platforms | conductor_v3.py, dev_stages.py, release_check_v3.py, report_v3.py, report_v4.py, run_sample.py, stage_m_met_a.py |
| metA_floors_v1_3.json | 85,068 | `2f64f8846f8a4b0d` | JSON, keys: version, date, platforms, change | conductor_v3.py, dev_stages.py, release_check_v3.py, report_v3.py, report_v4.py, run_sample.py, stage_m_met_a.py |
| metA_floors_v1_3_loo.csv | 439 | `73f090a7004bc7c7` | text table, 7 lines; header: platform,cell,ref,A_loo,A_loo_frozen_sites | conductor_v3.py, dev_stages.py, release_check_v3.py, report_v3.py, report_v4.py, run_sample.py, stage_m_met_a.py |
| neutrophil_reference_v1_1.json | 944,048 | `a03531f07369d90b` | JSON, keys: version, date, platform, sites_ordered, profiles_mean_beta, neutrophil_H_mean, neutrophil_H_sd_shrunk, clustering_block, healthy_clustering_LOO, healthy_clustering_median, n_neutrophils, sources ... | conductor_v3.py, release_check_v3.py, report_globe_v4.py, report_v3.py, run_sample.py |
| neutrophil_reference_v1_2.json | 944,490 | `820c9b1ecf824561` | JSON, keys: version, date, platform, sites_ordered, profiles_mean_beta, neutrophil_H_mean, neutrophil_H_sd_shrunk, clustering_block, healthy_clustering_LOO, healthy_clustering_median, n_neutrophils, sources ... | conductor_v3.py, release_check_v3.py, report_globe_v4.py, report_v3.py, run_sample.py |
| noise_gate_EPIC_v1.json | 857 | `825f64f7b6c7077a` | JSON, keys: version, date, N_max, rule, provenance, noise_sites_file, noise_sites_sha256, status | conductor_v3.py, report_v3.py, run_sample.py |
| noise_sites_EPIC_v1.json | 679,555 | `3531561783261c57` | JSON, keys: version, n, sites, rule | conductor_v3.py, release_check_v3.py, report_v3.py, run_sample.py |

#### Met_A_Widths: per-type entropy widths (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| donor_widths_v1.json | 4,717 | `c8e0231f6ef3f907` | JSON, keys: source, cells | stage_metaa_atlas.py |

#### Patient_CMB: per-patient sky maps (development) (4 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 625 | `01de8c678d7ce9e9` | - | stage_iamcell_atlas.py, wire_checks.py |
| build_healpix_mapping.py | 2,847 | `d48345b2fd2b2011` | - | no chain code |
| iamatlas_cpg_to_healpix_nside128.npz | 3,525,243 | `df9d0e56e6e74ac1` | arrays: cpg_id (483092,), pixel (483092,), nside (), n_missing (), chr_key (483092,) | dev_stages.py, stage_4_6_patient_cmb.py |
| presence_floors_v1.json | 408 | `8028199c8ffbd981` | JSON, keys: floors | stage_4_6_patient_cmb.py |

#### Provisional_References: provisional references for unlisted types (4 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| megakaryocytes_v1.json | 573 | `cbbe0cb87d3e50c4` | JSON, keys: cell, flag, samples, n_samples, sites, median_reads, annotation, annotation_sha256, transfer, column_sha256 | run_sample.py, stage_provisional.py |
| megakaryocytes_v1.parquet | 6,378,691 | `05c2a97ae641dac5` | table: 708,961 rows x 4 columns (mu, sd, n, __index_level_0__) | run_sample.py, stage_provisional.py |
| megakaryocytes_v2.json | 588 | `3b2b2037ead3d8a1` | JSON, keys: cell, version, flag, samples, n_samples, sites, median_reads, annotation, annotation_sha256, transfer, column_sha256 | run_sample.py, stage_provisional.py |
| megakaryocytes_v2.parquet | 2,006,923 | `171219d2b8d8baa9` | table: 197,580 rows x 4 columns (mu, sd, n, __index_level_0__) | run_sample.py, stage_provisional.py |

#### Replication_Timing: Repli-seq timing (ENCODE) (4 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| hg19_cpg_timing_thirds_blood_v1.npz | 9,464 | `84a6abdbf58292dd` | arrays: starts (2821,), labels (2821,), cuts (2,), n_cpg (1,), tracks (6,) | run_sample.py, stage_q2_selfref.py |
| hg19_cpg_timing_thirds_endothelial_v1.npz | 13,353 | `13372eebfa63d773` | arrays: starts (4252,), labels (4252,), cuts (2,), n_cpg (1,), tracks (1,) | run_sample.py, stage_q2_selfref.py |
| hg19_cpg_timing_thirds_epithelial_v1.npz | 10,255 | `2454f24260d0717d` | arrays: starts (3111,), labels (3111,), cuts (2,), n_cpg (1,), tracks (4,) | run_sample.py, stage_q2_selfref.py |
| hg19_cpg_timing_thirds_v1.npz | 9,714 | `f4a4835c8ff23dc7` | arrays: starts (2855,), labels (2855,), cuts (2,), n_cpg (1,), tracks (15,) | run_sample.py, stage_q2_selfref.py |

#### Report: report settings (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| report_text.json | 50,100 | `5b23a921f67adf48` | JSON, keys: intro, sections, sequencing | report_v4.py |

#### Runtime Matrices: trace detection panel (1 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| trace_detection_panel_v1.json | 2,685,457 | `c660883f2e077102` | JSON, keys: thresholds, addresses, class_means, class_sds | cmb_tools.py, stage_2c_trace_detection.py |

#### Seq_Atlas: the sequencing atlas v1.x: held, floor and input references, Met-A reference, deconvolution reference, half and donor counts, Law Sphere and noise columns (66 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 233 | `485a824863ea355b` | - | stage_iamcell_atlas.py, wire_checks.py |
| array_sites.json | 570 | `047a9bf0c289d3e1` | JSON, keys: cells, sites, sites_with_a_cpg, sites_with_every_cell, stems, layout, left_out, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| donor_sd_part1.parquet | 22,048,282 | `ce7876da7306d780` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| donor_sd_part2.parquet | 20,961,988 | `55e33d801ac47f1a` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| donor_sd_part3.parquet | 23,656,950 | `502ea631629f3b4f` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| meth_part1.parquet | 15,665,863 | `2ac0f089e573d0d2` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | stage_metaa_atlas.py |
| meth_part2.parquet | 15,385,492 | `85a4316dd1ed7e6f` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| meth_part3.parquet | 16,141,656 | `a2081ffea021f8d6` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| mu_part1.parquet | 20,614,746 | `67654319806c3385` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | run_sample.py |
| mu_part2.parquet | 20,431,974 | `bed1be1d8564dd1c` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| mu_part3.parquet | 20,172,011 | `bd69f722e3f2590c` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| reads_part1.parquet | 15,586,627 | `a296c77b45fa0004` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| reads_part2.parquet | 15,447,559 | `97993d7748e3e182` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| reads_part3.parquet | 15,885,471 | `d4747eda6181d25a` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| deconv_reference_mk_dev.json | 587 | `a6d90c0067d4d59f` | JSON, keys: cells, sites_with_all_cells, markers, per_cell, sd_floor, left_out, output, flag, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| deconv_reference_mk_dev.parquet | 1,480,171 | `99dc316337834ded` | table: 5,799 rows x 117 columns (probe, adipocytes/mu, aorta endothelium/mu, b cells/mu, bladder epithelium/mu, breast basal epithelium/mu, breast luminal epithelium/mu, cardiomyocyte/mu ...) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| deconv_reference_v1.json | 504 | `19fa391c2f1fab82` | JSON, keys: cells, sites_with_all_cells, markers, per_cell, sd_floor, left_out, output, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| deconv_reference_v1.parquet | 1,469,647 | `167fd67da0641383` | table: 5,699 rows x 115 columns (probe, adipocytes/mu, aorta endothelium/mu, b cells/mu, bladder epithelium/mu, breast basal epithelium/mu, breast luminal epithelium/mu, cardiomyocyte/mu ...) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| floor_sites_v1.json | 477 | `f2495f1653475f43` | JSON, keys: rule, cells, sites, by_side, output, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| floor_sites_v1.parquet | 744,339 | `ec4ab241a03463df` | table: 46,947 rows x 3 columns (probe, cpg, side) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| held_reference_v1.json | 8,110 | `0ada27780229572d` | JSON, keys: cells, tiles, output, samples_file, command, label | run_sample.py, stage_seq_atlas.py |
| held_reference_v1.parquet | 25,370,374 | `e16235966f95a8a3` | table: 14,133 rows x 629 columns (chrom, tile, adipocytes/iso, adipocytes/opp, adipocytes/iso_dA, adipocytes/opp_dA, adipocytes/iso_dB, adipocytes/opp_dB ...) | run_sample.py, stage_seq_atlas.py |
| input_floors_v1.json | 328 | `11234269d2895f6d` | JSON, keys: inputs, output, command, label | run_sample.py, stage_seq_atlas.py |
| input_floors_v1.parquet | 7,853 | `6a78fee8eddd61ac` | table: 156 rows x 5 columns (gsm, cell, half, floor, calls) | run_sample.py, stage_seq_atlas.py |
| README.md | 1,026 | `58fe108b0ac46e38` | - | stage_iamcell_atlas.py, wire_checks.py |
| positions.npz | 3,004,213 | `03f7cd47c8169ceb` | arrays: unit (237850,), X (237850, 3) | run_sample.py, stage_law_sphere.py, stage_seq_atlas.py, stage_where_shape.py |
| seq_sphere_ref_part1.parquet | 9,625,010 | `36e92831b3e7c65b` | table: 59,463 rows x 121 columns (unit, kind, top_type, region, direction, adipocytes/level, adipocytes/held, aorta endothelium/level ...) | stage_law_sphere.py |
| seq_sphere_ref_part2.parquet | 9,593,853 | `3f7951f9b1e41249` | table: 59,463 rows x 121 columns (unit, kind, top_type, region, direction, adipocytes/level, adipocytes/held, aorta endothelium/level ...) | stage_law_sphere.py |
| seq_sphere_ref_part3.parquet | 9,652,321 | `80db37c151093eea` | table: 59,462 rows x 121 columns (unit, kind, top_type, region, direction, adipocytes/level, adipocytes/held, aorta endothelium/level ...) | stage_law_sphere.py |
| seq_sphere_ref_part4.parquet | 9,670,339 | `a95aefd21a15d600` | table: 59,462 rows x 121 columns (unit, kind, top_type, region, direction, adipocytes/level, adipocytes/held, aorta endothelium/level ...) | stage_law_sphere.py |
| type_positions_v1.json | 5,552 | `0c2c149538293fdb` | JSON, keys: about, basis, types, version | no chain code |
| units.npz | 144,396 | `e202f6d8875bad50` | arrays: isl_first (27718,), isl_last (27718,), block (1,), n_cpg (1,), n_islands (1,) | build_where_tables.py, run_sample.py, stage_law_sphere.py, stage_metaa_atlas.py, stage_where_shape.py |
| unused_islands_v1.json | 54,806 | `43ea322c9a9f2123` | JSON, keys: about, version, basis, units, off_array, atlas_stray_by_type, atlas_calls_by_type | run_sample.py |
| README.md | 255 | `b70311b0aeed6f66` | - | stage_iamcell_atlas.py, wire_checks.py |
| metaa_donor_counts_v1.parquet | 12,776,758 | `bf326f8664ac127f` | table: 905,266 rows x 7 columns (cell, probe, cpg, gsm, half, m, n) | run_sample.py, stage_seq_atlas.py |
| README.md | 250 | `3e9971e01a417bb8` | - | stage_iamcell_atlas.py, wire_checks.py |
| metaa_half_counts_v1.parquet | 5,543,063 | `14b1d5097404cd2e` | table: 326,633 rows x 7 columns (cell, probe, cpg, mA, nA, mB, nB) | run_sample.py, stage_seq_atlas.py |
| README.md | 1,548 | `157c632282e6ca83` | - | stage_iamcell_atlas.py, wire_checks.py |
| metaa_inner_reference_t3.json | 447 | `99437d38429270ac` | JSON, keys: trimmed_rows, rows_left_out, rows, cells, output, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| metaa_inner_reference_t3.parquet | 5,538,290 | `d07f46168f37facc` | table: 326,553 rows x 8 columns (cell, probe, cpg, meth_inner, reads_inner, meth_end, reads_end, donors) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| metaa_inner_reference_v1.json | 670 | `de96764c6e347231` | JSON, keys: trimmed_rows, rows_left_out, rows, cells, output, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| metaa_inner_reference_v1.parquet | 5,609,489 | `88d3cd49cc7e8492` | table: 326,417 rows x 8 columns (cell, probe, cpg, meth_inner, reads_inner, meth_end, reads_end, donors) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| metaa_seq_reference_v1.json | 2,207 | `30666e57c383fc92` | JSON, keys: cells, rows, per_cell, skipped_not_in_v21, output, command, label | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| metaa_seq_reference_v1.parquet | 8,345,056 | `85b1ed6ce0f3b7aa` | table: 326,633 rows x 13 columns (cpg, cell, probe, donors, reads, meth, level, spread ...) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |
| README.md | 256 | `04b1491668406e1f` | - | stage_iamcell_atlas.py, wire_checks.py |
| README.md | 230 | `448cf1dd1b5c07dc` | - | stage_iamcell_atlas.py, wire_checks.py |
| donor_sd_part1.parquet | 22,048,282 | `ce7876da7306d780` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| donor_sd_part2.parquet | 20,961,988 | `55e33d801ac47f1a` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| donor_sd_part3.parquet | 23,656,950 | `502ea631629f3b4f` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| mu_hi_part1.parquet | 20,386,638 | `c54fce68b53063d1` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| mu_hi_part2.parquet | 20,223,719 | `e2d825ebd0189fe2` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| mu_hi_part3.parquet | 21,568,639 | `176bdc352b16c0cb` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| mu_lo_part1.parquet | 23,266,379 | `61309123dc0212fd` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| mu_lo_part2.parquet | 23,294,372 | `78cd97b06dbd5c9c` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| mu_lo_part3.parquet | 24,016,869 | `005643fe2674e7a9` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| mu_part1.parquet | 24,173,849 | `8a3c9b9484823989` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | run_sample.py |
| mu_part2.parquet | 23,908,702 | `652af132a8467519` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| mu_part3.parquet | 24,591,696 | `23d5698c3dd2988a` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| mu_se_part1.parquet | 21,540,182 | `87922bf41a5d0ecc` | table: 813,951 rows x 19 columns (adipocytes, aorta endothelium, b cells, bladder epithelium, breast basal epithelium, breast luminal epithelium, cardiomyocyte, cd4 t cells ...) | no chain code |
| mu_se_part2.parquet | 21,231,503 | `6dde6304ec334ccf` | table: 813,951 rows x 19 columns (gastric body epithelium, gastric fundus epithelium, granulocytes, heart fibroblasts, hepatocyte, kidney glomerular endothelium, kidney glomerular epithelium, kidney tubular endothelium ...) | no chain code |
| mu_se_part3.parquet | 21,678,678 | `76cb01921f4ed314` | table: 813,951 rows x 19 columns (oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha, pancreatic beta, pancreatic delta, pancreatic duct, prostate epithelium ...) | no chain code |
| sites.parquet | 2,836,049 | `fb5673f981cb508e` | table: 813,951 rows x 1 columns (cpg) | build_atlas_ruler.py, build_where_tables.py, reference_globes.py, release_check_v4.py, report_figs_v4.py, report_globe_v4.py, run_sample.py, stage_array_law.py, stage_deconv_v21.py, stage_law_sphere.py, stage_metaa_atlas.py, stage_provisional.py, stage_q2_globe.py, stage_seq_atlas.py, stage_where_shape.py, wire_checks.py |
| sphere_cols.json | 301 | `e88203f71fbcd8ac` | JSON, keys: cells, one_donor_counting_only, level, range | stage_seq_atlas.py |
| sphere_cols_build.json | 536 | `02cedd7d395f37fa` | JSON, keys: cells, one_donor_counting_only, level, range, command, label | no chain code |
| README.md | 249 | `3766e36c1d6676c0` | - | stage_iamcell_atlas.py, wire_checks.py |
| terr_half_counts_v1.parquet | 19,400,699 | `5fe496614606d976` | table: 3,818,202 rows x 6 columns (cell, probe, mA, nA, mB, nB) | run_sample.py, stage_metaa_atlas.py, stage_seq_atlas.py |

#### Stage_T: self-tare references (2 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| atlas_ruler_v1.json | 16,284,339 | `d633b40358fba1c7` | JSON, keys: version, label, rule, n, ref_anchors, sets, design, inputs | build_atlas_ruler.py, stage_metaa_atlas.py, stage_t_selftare.py |
| selftare_typeII_EPIC_v1.json | 9,982,764 | `652906dff10a0c33` | JSON, keys: version, label, date, rule, n, n_typeII_new, ref_arrays, ref_anchors, sets, ref_value, design, source_arrays ... | dev_stages.py, release_check_v3.py, stage_t_selftare.py |

#### Variant_Mask: variant mask (3 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 1,332 | `4871c91bc95b7360` | - | stage_iamcell_atlas.py, wire_checks.py |
| build_variant_mask.py | 3,697 | `4c246e116feef5b1` | - | no chain code |
| variant_cpg_mask_v1.npz | 3,126,818 | `d433cada07d68b99` | arrays: cpg_index (2139228,) | stage_q2_selfref.py |

#### Where: the Locator: per-place rates, nulls, gene relation (promoter genes within 2 kb, CpG-island context; build_where_genes_v2.py) (30 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 7,416 | `17ee8fa6081da41b` | - | stage_iamcell_atlas.py, wire_checks.py |
| build_where_genes_v2.py | 7,009 | `4998cff4ef238910` | - | build_where_tables.py, stage_where_groups.py |
| build_where_groups.py | 17,370 | `71ac016a7257bfab` | - | build_where_tables.py, stage_where_groups.py |
| build_where_null.py | 7,011 | `37d2e80bc36150b0` | - | build_where_tables.py, stage_where_groups.py |
| build_where_ref.py | 5,833 | `c704e30567452ce9` | - | build_where_tables.py, stage_where_groups.py |
| build_where_shape.py | 2,920 | `135250e3df0e27ba` | - | build_where_tables.py, stage_where_groups.py |
| where_groups_null_v5.json | 47,528 | `0c0027949d93f6bc` | JSON, keys: kind, libraries, bins_edges, sets, note | run_sample.py, stage_where_groups.py |
| where_null_v1.json | 313,934 | `1059ff2fbed78b37` | JSON, keys: kind, libraries, types, units, bins, rule | no chain code |
| where_null_v2.json | 310,442 | `aa3cd14cd4f8ebfd` | JSON, keys: kind, libraries, types, units, bins, rule | no chain code |
| where_rates_v1_part1.npz | 19,501,720 | `c0bd371ea48e580e` | arrays: unit (237850,), types (19,), loss (19, 237850), gain (19, 237850) | no chain code |
| where_rates_v1_part2.npz | 18,953,016 | `c17c72f081037781` | arrays: unit (237850,), types (19,), loss (19, 237850), gain (19, 237850) | no chain code |
| where_rates_v1_part3.npz | 20,047,099 | `1157d17af0b1afb1` | arrays: unit (237850,), types (19,), loss (19, 237850), gain (19, 237850) | no chain code |
| where_rates_v2_part1.npz | 19,717,386 | `3680c4af18451a74` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part2.npz | 18,531,635 | `ffb207f41aba5f37` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part3.npz | 21,058,759 | `19dd679a88c3a02d` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part4.npz | 20,125,575 | `b280b903c3111451` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part5.npz | 17,125,995 | `0c9eb45e1c75f35d` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part6.npz | 20,345,766 | `06cec52d4aae6426` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part7.npz | 19,803,290 | `208a88e42350f8db` | arrays: unit (592067,), types (8,), loss (8, 592067), gain (8, 592067) | no chain code |
| where_rates_v2_part8.npz | 3,358,039 | `6bccfa7d3520bc56` | arrays: unit (592067,), types (1,), loss (1, 592067), gain (1, 592067) | no chain code |
| where_ref_v1.json | 536 | `e87a1d36f951197b` | JSON, keys: kind, build, cpgs, units, regions, key_check, sources, array_blind_islands | no chain code |
| where_ref_v2.json | 1,634 | `1bb3d98d08248c14` | JSON, keys: kind, build, definitions, sources, stats | no chain code |
| where_regions_v1.parquet | 1,432,680 | `554c678242416d66` | table: 28,218 rows x 9 columns (region, chr, start, end, cpgs, array_probes, island, gene ...) | build_where_tables.py, run_sample.py, stage_where_judge.py |
| where_regions_v2.parquet | 3,300,209 | `545e42d7f909efe9` | table: 28,218 rows x 20 columns (region, chr, start, end, cpgs, array_probes, island, gene ...) | build_where_tables.py, run_sample.py, stage_where_judge.py |
| where_rules_v1.json | 4,583 | `59571d9faeb97f53` | JSON, keys: version, source, rule, pooled, types | stage_where_judge.py |
| where_sets_v3.npz | 3,382,823 | `25472a12c15d47cb` | arrays: blood/copy_timing_early/units (190943,), blood/copy_timing_early/off (687,), blood/copy_timing_early/side (), blood/copy_timing_late/units (187928,), blood/copy_timing_late/off (728,), blood/copy_timing_late/side (), blood/clock_sites/units (157,), blood/clock_sites/off (88,) ... | stage_where_groups.py |
| where_shape_ref_v1.part1 | 65,339 | `a92fedfe23f7fdbc` | - | stage_where_shape.py |
| where_shape_ref_v1.part2 | 38,375 | `e28253f73aa315f6` | - | stage_where_shape.py |
| where_units_v1.parquet | 13,723,187 | `c16ab272d8e674c8` | table: 592,067 rows x 10 columns (unit, chr, start, end, cpgs, array_probes, island, gene ...) | build_where_tables.py, stage_where.py |
| where_units_v2.parquet | 23,392,807 | `ab61d3ccdc8a9278` | table: 592,067 rows x 21 columns (unit, chr, start, end, cpgs, array_probes, island, gene ...) | build_where_tables.py, stage_where.py |

#### v2.1 (25 files)

| File | Bytes | sha256 (first 16) | What is inside | Named in |
|---|---|---|---|---|
| README.md | 27,271 | `e8a20ddf405a4639` | - | build_chain_sequence.py, stage_iamcell_atlas.py, wire_checks.py |
| compact_manifest.json | 2,025 | `fafb600b4545dabb` | JSON, keys: mu_hi_part1.parquet, mu_hi_part2.parquet, mu_hi_part3.parquet, mu_lo_part1.parquet, mu_lo_part2.parquet, mu_lo_part3.parquet, mu_part1.parquet, mu_part2.parquet, mu_part3.parquet, sites.parquet, donor_sd_part1.parquet, donor_sd_part2.parquet ... | reference_door.py, release_check_v4.py, run_sample.py |
| donor_sd_part1.parquet | 26,679,023 | `bc5d8fb18fc32f18` | table: 813,951 rows x 27 columns (CMP (bone marrow), GMP (bone marrow), HSC (bone marrow), L-MPP (bone marrow), MEP (bone marrow), MPP (bone marrow), adipocytes, aorta endothelium ...) | stage_deconv_v21.py, stage_provisional.py |
| donor_sd_part2.parquet | 28,102,699 | `5e6cf82a0e34a1e2` | table: 813,951 rows x 26 columns (effector memory cd8 t cells, embryonic stem cells, endometrium epithelium, eosinophils, erythrocyte progenitors, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium ...) | stage_deconv_v21.py, stage_provisional.py |
| donor_sd_part3.parquet | 27,903,250 | `a3d0f0b12ec7f7a9` | table: 813,951 rows x 26 columns (naive cd8 t cells, neutrophils, nk cells, oligodendrocyte precursors, oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha ...) | stage_deconv_v21.py, stage_provisional.py |
| mu_hi_part1.parquet | 35,043,544 | `ab21e3fcec4179a6` | table: 813,951 rows x 27 columns (CMP (bone marrow), GMP (bone marrow), HSC (bone marrow), L-MPP (bone marrow), MEP (bone marrow), MPP (bone marrow), adipocytes, aorta endothelium ...) | no chain code |
| mu_hi_part2.parquet | 36,845,244 | `393d5922cd8e1baf` | table: 813,951 rows x 26 columns (effector memory cd8 t cells, embryonic stem cells, endometrium epithelium, eosinophils, erythrocyte progenitors, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium ...) | no chain code |
| mu_hi_part3.parquet | 36,849,617 | `68307135a8e2acb1` | table: 813,951 rows x 26 columns (naive cd8 t cells, neutrophils, nk cells, oligodendrocyte precursors, oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha ...) | no chain code |
| mu_lo_part1.parquet | 35,306,569 | `725185f82078e65c` | table: 813,951 rows x 27 columns (CMP (bone marrow), GMP (bone marrow), HSC (bone marrow), L-MPP (bone marrow), MEP (bone marrow), MPP (bone marrow), adipocytes, aorta endothelium ...) | no chain code |
| mu_lo_part2.parquet | 37,175,551 | `89f622c61666b38d` | table: 813,951 rows x 26 columns (effector memory cd8 t cells, embryonic stem cells, endometrium epithelium, eosinophils, erythrocyte progenitors, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium ...) | no chain code |
| mu_lo_part3.parquet | 37,203,284 | `93fb04b70320ae61` | table: 813,951 rows x 26 columns (naive cd8 t cells, neutrophils, nk cells, oligodendrocyte precursors, oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha ...) | no chain code |
| mu_part1.parquet | 35,358,049 | `df4a73657da71e4c` | table: 813,951 rows x 27 columns (CMP (bone marrow), GMP (bone marrow), HSC (bone marrow), L-MPP (bone marrow), MEP (bone marrow), MPP (bone marrow), adipocytes, aorta endothelium ...) | run_sample.py |
| mu_part2.parquet | 37,200,090 | `f1542d1e40647245` | table: 813,951 rows x 26 columns (effector memory cd8 t cells, embryonic stem cells, endometrium epithelium, eosinophils, erythrocyte progenitors, fallopien tubes epithelium, gastric antrum epithelium, gastric body epithelium ...) | no chain code |
| mu_part3.parquet | 37,242,684 | `91d89da680bd23bd` | table: 813,951 rows x 26 columns (naive cd8 t cells, neutrophils, nk cells, oligodendrocyte precursors, oligodendrocytes, pancreas endothelium, pancreatic acinar, pancreatic alpha ...) | no chain code |
| sites.parquet | 2,836,049 | `fb5673f981cb508e` | table: 813,951 rows x 1 columns (cpg) | build_atlas_ruler.py, build_chain_sequence.py, build_where_tables.py, conductor_v3.py, dev_stages.py, info_sphere_viewer.py, reference_globes.py, release_check_v4.py, report_figs_v4.py, report_globe_v4.py, report_v3.py, report_v4.py, run_sample.py, stage_0_intake.py, stage_array_law.py, stage_atlas_commission.py, stage_atlas_u1.py, stage_atlas_u2.py, stage_atlas_u3.py, stage_deconv_v21.py, stage_groupa.py, stage_info_sphere.py, stage_m_met_a.py, stage_metaa_atlas.py, stage_provisional.py, stage_q2_globe.py, stage_seq_atlas.py, stage_seq_values.py, stage_t_selftare.py, stage_v4.py, wire_checks.py, wire_checks_array_atlas.py, wire_checks_owed.py, wire_checks_rows2.py |
| sites_key_hg38.json | 566 | `2059631da81b3eba` | JSON, keys: rule, source_url, source_sha256, sites, written | stage_seq_values.py |
| sites_key_hg38.parquet | 9,838,388 | `69520d2f1e860fd1` | table: 786,902 rows x 3 columns (probe, chrom_hg38, beg0_hg38) | stage_seq_values.py |
| sites_sequencing_key.parquet | 10,031,051 | `9b2a6635227b87fe` | table: 813,951 rows x 4 columns (probe, chrom_hg19, pos_hg19, loyfer_cpg_index) | build_where_tables.py, run_sample.py, stage_array_law.py, stage_metaa_atlas.py, stage_provisional.py, stage_q2_globe.py, stage_seq_atlas.py, stage_seq_values.py, wire_checks_owed.py, wire_checks_rows2.py |
| atlas_v21_plate.jpg | 2,498,564 | `61637dee0fd679b1` | - | no chain code |
| atlas_v21_uncertainty_plate.jpg | 1,457,449 | `46b0cbd44bc86c8b` | - | no chain code |
| cell_page_check_2026-10-18.csv | 5,332 | `3194d807c51f017f` | text table, 80 lines; header: cell,samples,studies,platforms,hw_median_atlas,hw_p90_atlas,hw_median_page,hw_p90_page,hw_median_map | no chain code |
| check_cell_pages.py | 2,364 | `b4c430e3468ddbdf` | - | no chain code |
| sky_maps_v21_synthetic.json | 160 | `26fc23649b583421` | JSON, keys: decode, one_value_per_chromosome_block, masked_where_unmeasured, pixels_filled, pixels_total, met | reference_globes.py, report_globe_v4.py, stage_seq_atlas.py |
| sky_v21_manifest.json | 588 | `424679b2047ae949` | JSON, keys: cells, sites, placed, without_position, nside, order, pixels, files, median_pixels_filled | no chain code |
| uncertainty_v21.json | 750 | `5528e34bb162991a` | JSON, keys: k, cells, scale, source, rule, median_spread, xy_median_spread | reference_globes.py |

