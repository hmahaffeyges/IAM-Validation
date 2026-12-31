# The IAM instrument catalogue

*Generated from CANON/catalogue.json; every status line comes from the Master Testing Manifest.*

## Physical Metrology of the Methylome: what this work claims, and why the chain works

**What the field already measures.** Methylation research already counts what this chain counts: isolated losses on methylated reads
(the maintenance failure rate, measured from hairpin bisulfite data, and discordance scores such as the proportion of discordant reads),
disorder (methylation entropy), neighboring CpGs lost together (co-methylation), each sample's mix of cells (reference-based
deconvolution) and where a change sits (calling of differentially methylated regions). The chain uses these methods and credits them.

**How the field decides what is healthy.** By comparison. A tumor is read against adjacent tissue, a patient against a reference cohort,
a methylation clock against the people it was trained on; even the statistical-physics models of methylation (energy landscapes) fit
their parameters to each sample. Healthy is whatever the chosen controls show, so the answer moves when the controls change, and the
scale has no zero and no ends. Analytical methylation metrology (reference materials, methylation ratios traceable to the SI) calibrates
how accurately a level is read; it does not say where healthy has to sit.

**What this work offers that does not yet exist: a scale fixed by physics.** IAM's Law sets the scale before any control is read. One
ATP's free energy at body temperature, M = 20.94 k_B T, sets the floor, 1/(1+e^M): the least error one coin can buy, the most
faithful record; no reading falls below it. The slow-write rule at x = 2M sets the healthy hold: 21.45 restores per loss,
3.066 k_B T per held mark, a share φ = E_hold/M = 0.1464 of each ATP (its compact form ln M/M = 0.1453 is about 0.8 % lower) (measured
0.1473), and a held error of 0.04454 per site before the eraser (healthy pool measured
0.0453). That held error is derived from M alone, before the cell's eraser acts. A blind test in a second laboratory, read with a measured eraser
share added, met the standard agreed before the test, with one cell type on watch (by the test's own stricter wording it was not met).
In mature blood cells the eraser's share appears to drop out: read with no eraser share, the same blind-test readings sit within a few
percent of the law's level (a lead); in stem and progenitor cells the share is measured. The other end is the
full surface: every identity site at a coin flip. Right of healthy is more writing, filling toward the full surface; a tumor reads there with its identity intact. Since the 2019
redefinition of the SI fixed the Boltzmann and Avogadro constants exactly, the scale traces to the SI's defining constants; its
uncertainty comes from the measured free energy of ATP and the cell's temperature.

**What that makes possible.**
1. **One sample is enough.** Each sample gets a distance from healthy and a distance to the full surface, each with its uncertainty,
   with no matched control group.
2. **The readings are predictions.** If healthy samples do not sit where the law says, the law fails. A comparison has nothing to
   predict, so it cannot fail that way.
3. **A direction.** A reading says which way and how far, not only "different": less writing to the left of healthy, more writing to
   the right, toward the full surface.

**What is derived, what is measured, and what is open.** For every reading on the gauge the two ends, the floor and the full surface,
are derived. The healthy middle is derived for IAM-A's derived line (A_derived): its held error at a firm hold is the law's value carried
through the chain's own counter; how that held error changes with a cell's loosely held share (the line's slope) is measured on the
atlas, and the line carries no eraser share. Each cell type's own level is set by the same law through the cell's own map of loosely held territory, with no constant per type; the two terms' form and constants are measured once (a local term set by the looseness of each
site's surrounding domain and a whole-cell term, no constant per type). Met-A's healthy middle, IAM-A's
default line and both healthy bands are measured on purified healthy cells, not chosen by the researcher. The atlas laboratory reads its
cells at 1.12 times the law's held error and a second laboratory at 0.96 to 1.03 times. That difference is the laboratories', not the cells':
the law's level is the same for every healthy person; donors' disease status does not move it (1.128 against 1.122), nor does age;
four cell types of one donor in the second laboratory shift together (-5.2 %); and at matched types the held error is equal
(0.99-1.02), the shift sitting in the loose share each laboratory reads. One term per laboratory corrects it; which step inside the
atlas laboratory produces it is open. Both lines are printed on every sample until one healthy band is shown to serve every cell type. The healthy spread is measured from healthy people. That the methyl mark is a record the law prices
is an identification of IAM, not yet a derivation. Most tissue references in the public sequencing atlas come from patients' organs;
blood comes from healthy donors. The plasma route, and with it a reading from one blood draw, is not yet signed off.

**Why the chain works.** Every reading this chain makes rests on one physical fact. A methyl mark on DNA is a stored record, and keeping a
record against heat costs energy. Landauer's principle sets the least energy that can hold one bit against thermal noise. IAM's Law is
that this price governs every physical record: a qubit, a transistor, the large-scale structure of the universe, and a methyl mark. Two
consequences make the instruments possible.

1. **The scale is derived, not learned.** The floor, the healthy hold and the full surface above follow from M. Counting single DNA
   molecules in 56 healthy human cell types, the energy that holds a methyl mark is 3.08 k_B T, about
   0.147 of the ATP the cell pays to keep each site, against 3.066 k_B T and
   0.1464 derived. The restore odds behind that share follow the same rule as a slowly ramped write; restored
   suddenly, a mark would be a coin flip. So a reading means the same thing in any laboratory, for any cell type, before anything has
   been trained.
2. **Disorder is counted, and counting has exact statistics.** A sample's disorder at a site is the binary entropy of its measured level,
   and the disorder that heat and counting alone would give at that site's number of reads follows exactly. So every instrument sets a
   measured disorder beside an expectation derived from the physics and from the sample's own reads. Nothing is fitted to the sample.

**How each part of the chain uses it.**
- **Met-A** reads a sample's disorder at its cells' identity sites against the disorder healthy cells of the same kind carry there, on
  the floor-to-ceiling scale; 1 is healthy.
- **IAM-A** reads the held error on single molecules against what the cell's own loosely held share predicts, on a line whose form comes
  from the holding physics and whose height and slope are measured on the atlas; A_derived reads the same held error against the law's
  derived line, beside it on every sample.
- **The C-Score** asks whether departures from the expected disorder are scattered along the genome, as ordinary wear is, or clustered,
  as when a whole region changes its holding.
- **The territories** make the same comparison at the islands every healthy cell holds unmethylated and the domains some cell types hold
  loosely.
- **Coupling-A** asks whether neighboring marks on one molecule were lost together, against its counted floor and ceiling.
- **The tumor gauge** reads the distance from the sample to the full surface.
- **Group-A** asks whether a whole group has moved against the healthy samples of its own series.
- **The atlases and the IAM-Deconvolver are the rulers.** They say which healthy cells a sample is made of and where healthy disorder
  sits for each, so the physics can be applied to each person's own mix of cells.
- **The library floor.** Every laboratory's chemistry adds a small rate of false "methylated" calls. The chain measures it at the sites
  no healthy cell marks, and reads it as a property of the library, not of the cell.

## Why a self-reference matters

Until now every instrument needed a reference: healthy cells of the same kind, often from the same laboratory, to say what normal looks like. That reference is the hardest thing in this field to get, and it is why most tests work in one lab and stumble in the next. Across 56 kinds of healthy human cells, we found that a cell's tagging mistakes follow one straight line set by how loosely it holds its own DNA. So a healthy cell's expected reading can come from its own sample. An instrument that carries its own reference does not need a library of other people's cells, does not inherit another lab's quirks, and can be pointed at any tissue, any lab, even any species that tags its DNA. That step is now commissioned: IAM-A reads each sample against its own reference.

## How they work together

Each instrument answers a different question about the same sample, so together they leave no blind side. IAM-Atlas v2.1 is the healthy reference every reading uses. The IAM-Deconvolver says whose DNA it is: which cells are in the sample, and in what shares. Met-A says how far each of those cells has drifted toward the ceiling. The C-Score says whether the pattern has started to clump. IAM-A says whether each mark is still held at its own healthy rate. Group-A says whether a whole group has moved, for studies rather than single patients. Every reading is also drawn on the globe, where it sits on the genome, against its healthy reference. A tumor that hides from one reading still has to answer to the others.

## What each instrument is referenced against, and who covers its blind spot

IAM-Atlas v2.1 comes first because nearly every other reading is made against it: it is the shared ruler, built once from healthy cells with a stated uncertainty at every site. No instrument here needs a healthy cohort from the same laboratory. Each is referenced against something it carries with it: the sample's own molecules, the atlas mixed in the person's own cells, the sample's own departures, or physics. Each also has a blind spot, and the last column names the instrument that sees what it cannot. No instrument stands alone.

| Instrument | Referenced against | Derived | Measured once | Blind to | Covered by | Status |
|---|---|---|---|---|---|---|
| **IAM-Atlas v2.1** | healthy cells from 21 published sources, arrays and sequencing, fit in one hierarchical model, with each source's own offset measured in a calibration stage and held apart from the cells | nothing: it is the measured ruler, with a stated uncertainty at every site | every site in each of its 79 cell types, built once and shared by every laboratory | cell types it does not hold, and sites no source measured (left blank, never filled in) | the IAM-Deconvolver's leftover and the unexpected-cell flag; a new cell type enters only through its own sealed test | commissioned: 79 cell types; met all three sealed bars against both published reference atlases; commissioned for three cell references and the colon and lung tissue tests |
| **IAM-A** | the sample's own molecules: its loose share predicts the held error a healthy cell of its kind makes | the floor, the ceiling and the self-reference line | the line's slope (being derived) | arrays: it needs single molecules, so a sequenced sample | Met-A, which reads arrays | commissioned: each sample against its own reference; sealed test on healthy blood CD8 T cells, whole-genome bisulfite |
| **Met-A, whole sample** | IAM-Atlas v2.1 mixed in the person's own cell shares, with the array's own blur measured on the atlas's anchor sites | the ceiling, the read-count correction, the array's blur | the atlas | a loss spread evenly over every site, the anchors included; which cell changed | Met-A for each cell, the territories, IAM-A | in development |
| **Met-A, each cell** | each cell's identity sites in IAM-Atlas v2.1 (commissioned: healthy references of the same cell on the same platform) | the ceiling, the read-count correction | the atlas | changes outside a cell's identity sites, such as the islands and loosely held domains | Met-A for the whole sample, the territories | commissioned: tested and commissioned against IAM-Atlas v2.1 alone on sorted neutrophils (450K) and sorted monocytes (EPIC v1, and 450K by COMMISSION-MONO450-01) (first commissioned on isolated neutrophils, EPIC v1, against a same-run tare); in a mix, each cell's reading is in development |
| **The territories (islands and loosely held domains)** | IAM-Atlas v2.1 at sites no healthy cell type marks, and at marked sites some cell types hold loosely | the expectation at each site's read count | the two site sets, by fixed rules on the atlas | changes at a cell's identity sites | Met-A for each cell | in development |
| **C-Score, neutrophils** | the sample's own departures: how they lie along the genome, not how large they are | its value for scattered departures, 1 | its healthy upper limit | an even shift with no layout; cells other than neutrophils | the other C-Scores, Met-A | commissioned: tested and commissioned on whole blood, EPIC v1; tested and commissioned against IAM-Atlas v2.1 alone on sorted monocytes (450K); the other cells' C-Scores are in development |
| **C-Score, whole genome** | the same statistic at every atlas site, against the atlas in the person's own mix | its value for scattered departures, 1 | its healthy limit, not set yet | which cell; an even shift | the C-Score for each cell, Met-A | in development |
| **C-Score, each cell** | each cell's departure map at its identity sites | its value for scattered departures, 1 | its healthy limit, not set yet | a loss spread evenly through one cell | Met-A for each cell | in development |
| **IAM-A's C-Score (version 2)** | each region's held error predicted from that region's own loose share | being derived | nothing yet | arrays | the array C-Scores | in development |
| **Group-A** | each person against IAM-Atlas v2.1, groups compared (first commissioned with each reading tared on its own chip; being re-commissioned) | the comparison, a difference in standard errors | nothing | one person: it reads groups | every per-person reading | commissioned: groups of whole bloods run in one series, EPIC v1 |
| **IAM-Deconvolver** | IAM-Atlas v2.1 | nothing: it is a fit to known healthy cells | the atlas | cells the atlas does not hold, which are absorbed into a share | its leftover reading and the unexpected-cell flag | commissioned: blood-cell shares on arrays, tested on neutrophils, monocytes, CD4 T and CD8 T cells |
| **The information sphere** | the person's own other territories | the geometry (the Fisher-Rao distance) | the layout, once, from the atlas | changes shared by the whole sample, which it scales away | its own Fisher-Rao distance, Met-A for the whole sample | in development |
| **Distance to the ceiling** | the entropy ceiling physics sets for the sample's own expectation | entirely | nothing | a sample in the healthy range, where it says nothing | every other reading | in development |

## Lab methods: what the chemistry and the machines give, and which instrument reads each

DNA's sequence is the same in every cell; the methyl tags are not, and a sequencer cannot see a tag directly. So the DNA is first treated so that tagged and untagged spots read as different letters. **Bisulfite** (a salt solution) turns every untagged C into a U, which reads as T; a tagged C stays C. **EM-seq** does the same with enzymes instead, and damages the DNA far less. After either, a tag shows up as a C and a missing tag as a T. **Conversion failure** is an untagged C the chemistry missed: it stays C and looks tagged. The chain measures it on every sample, from the C's outside CpG pairs, which are almost never tagged in blood and most body cells, and prints it in every report. Then the treated DNA is read, either by an **array** (millions of DNA probes that light up red or green, one pair of colors per site, so each site gives one average over all the cells in the sample) or by a **sequencer** (hundreds of millions of short pieces, each one molecule from one cell).

| Method | What it gives | Single molecules? | Who uses it | Which IAM instruments read it |
|---|---|---|---|---|
| **Methylation arrays (Illumina 450K, EPIC v1, EPIC v2)** | One average per site (beta value) over every cell in the sample; 450,000 to 935,000 chosen sites; two-color readout | no | Most aging clocks (Horvath, GrimAge) and most cohort studies | Met-A, C-Score, Group-A, IAM-Atlas v2.1, IAM-Deconvolver (the commissioned readings on EPIC v1; on 450K, the atlas, the Deconvolver and Met-A for each cell read and flagged development) |
| **Whole-genome bisulfite sequencing (WGBS)** | Every one of about 28 million CpG sites, on single molecules about 100-150 letters long | yes | Reference atlases of human cell types; research | IAM-A, IAM-Atlas v2.1; read and flagged development: the IAM-Deconvolver and Met-A for each cell from sequencing values (with the read-count correction), the C-Score's sequencing reading, and the whole-genome IAM-A globe |
| **EM-seq (enzymatic conversion)** | The same readout as WGBS with gentler chemistry: longer, less damaged molecules from less DNA | yes | Newer research and clinical labs | IAM-A, IAM-Atlas v2.1; read and flagged development: the IAM-Deconvolver and Met-A for each cell from sequencing values, and the whole-genome IAM-A globe |
| **RRBS (reduced representation)** | A cut-and-select step keeps only CpG-dense regions (islands and promoters), about 1 to 3 million sites | yes, islands only | Lower-cost research studies | the held error is counted on RRBS (the mouse reproduction); no IAM-A reading, because its loose share comes from the rest of the genome, which RRBS skips; the C-Score's sequencing reading failed on it |
| **Targeted methylation sequencing (capture panels)** | Molecules from selected regions only | yes, selected regions only | Blood tests for cancer such as GRAIL's Galleri, which match a sample against patterns learned from people with and without cancer | not yet assessed |
| **MeDIP and MRE (enrichment)** | Pull out methylated (or cut unmethylated) DNA in bulk; no reading per site or per molecule | no | Older and lower-cost studies | none: there is nothing per molecule to count (a thermometer handed a barometer's printout) |
| **Nanopore and PacBio long reads** | Read the tag directly on long native molecules, no conversion chemistry | yes, long | Growing research use | IAM-A: a reader is not built yet (planned) |

**How IAM differs from cohort methods.** Aging clocks and cancer blood tests learn patterns from large groups of people and score a new sample by how closely it matches them. IAM's instruments measure a physical quantity against a floor and a ceiling set by physics. IAM-A goes further: it reads each sample against its own loose share, like checking for a fever with the back of your own hand on your own forehead instead of against a crowd's average. The C-Score reads each sample against its own spread in the same way, so a laboratory's offset cancels without any healthy cohort.

## IAM-Atlas v2.1

**The question:** What does each healthy cell look like, at every site, and how sure are we?

A map of 79 kinds of healthy human cells, built from 21 public sources on arrays and sequencing, fitted as one model so every spot on the genome carries its value and its uncertainty. Like combining many sensors into one estimate, each weighted by how far it can be trusted.

**Reads:** arrays or sequencing. **Where it stands:** commissioned (79 cell types; met all three sealed bars against both published reference atlases; commissioned for three cell references and the colon and lung tissue tests).

**The tests behind it:**

- ATL-060 Head to head: atlas v2.1 against the source atlases' own references, on their own job: run; last run: met
- ATL-001 Atlas commissioning as a source of healthy references: run; last run: met

**Earlier rounds and side tests** (kept as recorded; the record says what each one taught):

- ATL-005 Atlas v2.1 joint fit: run; last run: not met

**Record:** [COMMISSIONING_NOTE_ATLAS_V21.md](doors/COMMISSIONING_NOTE_ATLAS_V21.md)

**Next:** Deposited with its DOIs (fitted atlas 10.5281/zenodo.23441999; posterior draws 10.5281/zenodo.23422688). On the site every cell turns in the Globe Viewer, the noise maps from the posterior draws are drawn, and every report carries the sample on the same globe against its healthy reference. In the works: the information sphere (below, In development) and each cell's change layer on the globe.

## IAM-Deconvolver

**The question:** How much of each cell is in a mixed sample?

Reads a mixed sample against IAM-Atlas v2.1 and reports each cell's share with its range, after a sample check that refuses arrays it cannot read. On 200 fresh mixtures from a laboratory the atlas never saw, the shares came back within 0.016 of the truth (mean absolute error). Read and flagged development: every one of the atlas's 79 cells in one run; nine known mixtures of tissue DNA in blood were found at the right size through the one command (mean error 0.0057, nothing that was not put in above 0.0030; `doors/data/DEV_ONE_DRAW_01/run_03/mixes_03_summary.txt`).

**Reads:** arrays; sequencing values (development). **Where it stands:** commissioned (blood-cell shares on arrays, tested on neutrophils, monocytes, CD4 T and CD8 T cells).

**The tests behind it:**

- ATL-066 Deconvolution tool version 2 on fresh mixtures: run; commissioned (the record says on which bars)

**Earlier rounds and side tests** (kept as recorded; the record says what each one taught):

- ATL-065 Deconvolution tool on atlas v2.1: run; last run: not met

**Record:** [COMMISSIONING_NOTE_DECONV_V21.md](doors/COMMISSIONING_NOTE_DECONV_V21.md)

**Next:** Commission the B and NK cell shares; then the full 79-cell panel and plasma, both already read and flagged.

## Met-A

**The question:** How far has a tissue's tagging level drifted toward the ceiling?

Reads the methylation level at each cell's identity sites, sites a healthy cell holds mostly marked or mostly unmarked, steadily from one healthy sample to the next, chosen away from the ends so that wear can show; against IAM-Atlas v2.1, on cheap and plentiful arrays. Commissioned on isolated neutrophils. Each cell is read at its own identity sites, the sites it holds (where a loss can raise disorder) and healthy people agree on; reading every site is more sensitive but cannot say which cell is losing hold (DEV-EACH-CELL-01 exploration 4). Read and flagged development: Met-A for every cell the IAM-Deconvolver finds, each against its own profile in IAM-Atlas v2.1, on arrays and on sequencing values.

**Reads:** arrays. **Where it stands:** commissioned against IAM-Atlas v2.1 alone (sorted neutrophils on 450K, sorted monocytes on EPIC v1 and 450K).

**The tests behind it:**

- COM-METAA-003 Met-A commissioning on isolated neutrophils, EPIC v1: run; commissioned (the record says on which bars)

**Earlier rounds and side tests** (kept as recorded; the record says what each one taught):

- COM-METAA-039 Met-A read against the sample's own line: run; last run: not met
- COM-METAA-032 Whole blood back into Met-A scope: designed

**Record:** [COMMISSIONING_NOTE_METAA_ATLAS_SORTED.md](doors/COMMISSIONING_NOTE_METAA_ATLAS_SORTED.md)

**Next:** Lymphocytes (they read 2 to 5 percent below 1 in a laboratory the atlas never held), neutrophils on EPIC with a fresh test, and cells inside whole blood, after the cross-laboratory work.

## C-Score (the clustering meter)

**The question:** Has the pattern started to clump?

Cancer does not only shift tagging levels; it clumps them into runs. The C-Score measures that clumping, against the sample's own scattered change. Its first healthy limit was set on healthy arrays from many studies; Healthy comes only from the atlases, so it is re-commissioned against IAM-Atlas v2.1 alone, first on sorted monocytes (450K). Its limit will come from the atlases alone: each site's spread between healthy donors, how neighboring sites move together between donors, and the array's own noise.

**Reads:** arrays. **Where it stands:** being re-commissioned against IAM-Atlas v2.1 alone (first commissioned against references from other samples: on whole blood, EPIC v1; tested and commissioned against IAM-Atlas v2.1 alone on sorted monocytes (450K)).

**The tests behind it:**

- COM-CSCORE-011 C-score healthy band test: run; last run: met
- COM-CSCORE-012 C-score last check: same-person repeatability on unspent replicate arrays: run; last run: met

**Record:** [COMMISSIONING_NOTE_CSCORE_ATLAS_SORTED.md](doors/COMMISSIONING_NOTE_CSCORE_ATLAS_SORTED.md)

**Next:** The healthy limit from the atlases alone; then its sealed test on held data; then real cancers, 450K, EPIC v2 and plasma. Its family (below, In development): the whole-genome C-Score against the atlas, and IAM-A's.

## IAM-A

**The question:** Is each mark still held at its own healthy rate?

Counts tagging mistakes one DNA molecule at a time, the most direct reading of informational fidelity we have, and reads them against the sample's own line. The physics end of the catalogue: the floor and ceiling are derived, and the baseline is read from the sample's own loose share, on a line whose form follows from the cell's design and whose two constants were measured once on 56 healthy cell types. Every reading states its own counting error: how many held-error chances it counted and the range that leaves.

**Reads:** single-molecule sequencing (bisulfite, EM-seq; nanopore next). **Where it stands:** commissioned (each sample against its own reference; sealed test on healthy blood CD8 T cells, whole-genome bisulfite).

**The tests behind it:**

- COM-IAMA-052 IAM-A atlas-free commissioning: one grand sealed test on fresh data: run; last run: met
- PHY-045 The loose rate read off the line: every healthy cell's held error from its own loose share: run; last run: met
- PHY-048 The loose-end line at the one-Landauer-bit cut: run; last run: met

**Earlier rounds and side tests** (kept as recorded; the record says what each one taught):

- PHY-049 The loose share from each sample's own molecules: run; last run: not met
- PHY-043 Tumor backbone against the writer's nameplate: run; last run: progressed

**Record:** [COMMISSIONING_NOTE_IAMA.md](doors/COMMISSIONING_NOTE_IAMA.md)

**Next:** Other healthy blood cells, then tissue and cell-free DNA; the tumor pairs read on the gauge; the firm rate derived again on the commissioned counter (the top physics item); the whole-genome IAM-A globe (development).

## Group-A

**The question:** Has a whole group moved (a trial arm, an exposure, a cohort)?

Single blood readings are too noisy for one person on arrays, but a group average is not. Group-A reads each person with the one command and compares the groups. It was first commissioned with each reading tared against healthy arrays run the same way; Healthy comes only from the atlases, so it is being re-commissioned against IAM-Atlas v2.1 alone. In that first commissioning, on 278 healthy people from a laboratory it had never read, women and men came out 0.36 % apart, and a 1 % loss planted into half of them was found at 7.253 standard errors.

**Reads:** arrays. **Where it stands:** being re-commissioned against IAM-Atlas v2.1 alone (first commissioned against references from other samples: groups of whole bloods run in one series, EPIC v1).

**The tests behind it:**

- GRP-004 Group-A on groups of whole bloods in one series: commissioning, then one cancer at a time: run; commissioned (the record says on which bars)

**Record:** [COMMISSIONING_NOTE_GROUPA.md](doors/COMMISSIONING_NOTE_GROUPA.md)

**Next:** Each person read against the atlas alone, then the groups compared; then one cancer at a time.

## Support tools

Not instruments: the steps and pictures every reading passes through.

- **Intake and calibration.** Takes an array's raw intensities, checks every control, and turns them into tagging levels on one fixed scale, refusing what it cannot read and saying why.
- **Same-run reference correction.** Reads each specimen against healthy references run beside it, so a laboratory's own offset cancels instead of passing for disease.
- **Composition.** For whole blood, works out which cells are in the sample and in what shares, so a change in the mix is not mistaken for a change in the cells.
- **Pipeline run and report.** Runs every stage in a fixed order, records every input and setting, and prints one report per sample with each instrument's reading, its status and its detection limit.
- **Array and Sequencing Atlas Globes, and the Globe Viewer.** Method: each atlas's sites placed on an equal-area HEALPix sphere (NSIDE 256, nested ordering) in genome order, each pixel holding a cell's methylation level and its 95 % range: the Array Atlas Globe (IAM-Atlas v2.1, 813,951 array sites) and the Sequencing Atlas Globe (the IAM Sequencing Atlas on the same 813,951-site layout; the atlas itself holds every one of the 28.2 million CpGs, and its globe at every CpG is built and published: all 28,217,448 CpGs at NSIDE 2048, Zenodo 10.5281/zenodo.24029332). Tested: on the Sequencing Atlas Globe the stated 95 % ranges match the true spread (stated over true variance 1.010 with two donors, 1.007 with three; coverage 0.955 and 0.948); a read-half noise map sits inside its shuffled null in all 56 cells, and a donor-half noise map shows where healthy people differ from one another. Adds: every site of every cell in one fixed place, so a cell, a sample and the uncertainty can be compared pixel for pixel, with the spectrum, mask and null methods built for all-sky maps. The Globe Viewer shows both atlases, every cell of each (79 and 57), and example readings.

## In development

Read and flagged development, by the same chain; each becomes an instrument only through its own sealed test.

### The IAM Sequencing Atlas

A second atlas, for sequenced samples only, beside IAM-Atlas v2.1 (which stays the reference for arrays). Measured, not fitted: for each of 58 healthy cell types (megakaryocytes provisional), at every one of the 28.2 million CpGs of the hg19 numbering, it holds the donors and reads, the methylated reads, the healthy level, the spread between donors, each donor's own measured disorder, and two noise maps (sealed donor halves, and random halves of every donor's reads, which stand in where a cell has one donor). Each cell has reads at 97 to 98 % of all CpGs, about 32 times the sites an array reads, so the sequencing instruments can read a sample's disorder at every CpG against healthy disorder of its own cell type. Built from the healthy sequencing inputs behind IAM-Atlas v2.1, with a granulocyte column added from three more donors, by the one command (run_sample.py --build seq-atlas), every step checked first on constructed data with a known answer; it rebuilds from the public files in minutes. Each kind of instrument reads the same biology through its own chemistry. An array reads a probe's light, which never quite reaches 0 or 1: a site no cell ever marks still reads at the array's floor, a few percent up. Sequencing counts reads, so the same site reads about 0. Healthy disorder is computed from those levels, and near the floor a small offset in level is a large offset in disorder; the offset also changes with each laboratory's chemistry and library. So each kind of instrument reads against a ruler measured with its own chemistry: arrays against IAM-Atlas v2.1, sequenced samples against the IAM Sequencing Atlas. The physics and the instruments are the same; only the ruler changes with the platform. Read against IAM-Atlas v2.1, healthy sequenced samples showed it: at the islands every healthy cell keeps unmarked they read about 14 where healthy reads 1, and Met-A followed each sample's source. Read against it, the healthy inputs it was built from read sorted-cell Met-A 1.0075, whole-sample Met-A 1.0059, the islands 1.0118, the domains 1.0014, the C-Score 1.0003 (they built it, so this checks the build, not a new person). It carries the sky-survey tools a faint signal on a sphere needs: each cell drawn on the sphere with the range of its average, its two noise maps and their null tests, the genome-distance spectrum, masks for the sex chromosomes and poorly mapping sites, and an information sphere. Each library's floor, the rate of false "methylated" calls its chemistry adds, is measured at the sites no healthy cell marks. The whole atlas at every CpG, with its runtime tables and a checksum for every piece, is deposited on Zenodo (DOI 10.5281/zenodo.24051846).

**Next:** Each cell commissioned on healthy sequenced samples from laboratories the atlas does not hold; columns for cells it lacks (megakaryocytes and later erythroid stages) as public data allows. **Record:** [DEV_ATLAS_V21_01.md](doors/DEV_ATLAS_V21_01.md)

### Array and Sequencing Information Spheres

Method: each site placed on a sphere by its methylation profile across the healthy cell types, with each site's average level removed first, so sites that behave alike land together wherever they sit on the DNA; distances follow the Fisher-Rao metric of information geometry. The Array Information Sphere holds 191,458 sites from IAM-Atlas v2.1's 79 cell types; the Sequencing Information Sphere 534,617 sites from 56 of the sequencing atlas's cell types (to be rebuilt with all 58). Tested on IAM-Atlas v2.1 against 1,000 level-matched random groups: 11 of 12 cell-marker groups land together beyond what their level alone gives; 0 of 100 look-alike groups of the same levels pass, so it does not invent groups; distance agreement 0.8065. Adds: a globe shows where on the genome a change is; an information sphere shows whether the changed sites belong to one cell program spread over many chromosomes.

**Next:** The test on the real atlas with level-matched lines; then a person's information sphere against their own healthy one. **Record:** [DEV_SPHERE_01.md](doors/DEV_SPHERE_01.md)

### C-Score variants

The C-Score reads how a change is laid out along the genome, not how large it is, against the sample's own spread, so a laboratory's offset cancels. Three versions: the commissioned one at Met-A's neutrophil sites; the whole-genome version on the globe's change map against IAM-Atlas v2.1; and IAM-A's, the clustering of held-error departures along the genome on single molecules.

**Next:** Each version read on healthy samples first, then on tumors. **Record:** [COMMISSIONING_NOTE_CSCORE.md](doors/COMMISSIONING_NOTE_CSCORE.md)

### Per-cell readings in a mixed sample

One run of the one command finds every cell of IAM-Atlas v2.1 in a sample and reads Met-A for each, against its own healthy profile; each cell also gets its own change layer on the globe. Each row states how much of its reading is the cell's own: a cell's reading at its identity sites also carries the DNA of the cells around it, in proportion to the DNA each holds there. Sites held by one cell alone are the next test, so a loss across a cell's whole pattern can be put on the right cell.

**Next:** Each cell's reading divided by its own healthy prediction, and each cell's healthy width measured from the atlas's own donors. **Record:** [DEV_EACH_CELL_01.md](doors/DEV_EACH_CELL_01.md)

### Buffy coat and plasma from one draw

One tube, two halves: the buffy coat (the person's own white cells, long DNA) and the plasma (cell-free DNA). The one command reads both and writes one record, including what the plasma holds that the person's own white cells do not explain, and IAM-Atlas v2.1 says which tissue it came from. Constructed draws with known answers test it; a public set of matched halves from healthy people is held unread for the test that counts. Plasma is read against the IAM Sequencing Atlas at about one read per site: Met-A at the identity sites of the cells found reads 0.9918 on healthy plasma, and the islands carry each library's floor, read 0.9272 at a common floor. Constructed healthy plasmas read Normal at 20 reads per site, so the instrument's own reach is known by depth. Cells are found in real healthy plasma down to about 1 % at one read per site for distinctive cells (colon epithelium, pancreatic acinar cells), never called when absent; look-alike siblings (the macrophages; megakaryocytes and erythroid cells) are found as one lineage. A per-cell score on the law from plasma is not yet reliable at any share and depth tested: unmixing held error between look-alike cells is biased even where counting error is small; a cell's own identity blocks carry too few molecules (about 100 colon molecules at a 10 % share in 8.6-fold plasma); and at sites every atlas cell keeps bare, healthy plasma carries about 9,800 fully written fragments per million against about 24 expected by the law, so a cell that sheds into plasma but is not in the atlas marks them (megakaryocytes the leading candidate, not yet checked). Per-cell scoring is shown where the cells are the sample: tissue, sorted cells, and local samples (stool, urine, ductal fluid).

**Next:** What the plasma DNA the Deconvolver gives to erythroid cells is; then the held set of matched halves. **Record:** [DEV_ONE_DRAW_01.md](doors/DEV_ONE_DRAW_01.md)

### Island and domain readings

Two fixed sets of sites the identity readings do not reach, each read on the A-score gauge against the atlas of the sample's own platform (IAM-Atlas v2.1 for arrays, the IAM Sequencing Atlas for sequencing) at each site's own read count: the islands, sites every healthy cell type keeps unmarked, where a mark gained is disorder; and the domains, marked sites some healthy cell types hold loosely, where the hold is lost first. Every run of the one command reads both, on arrays and on sequencing, so a change outside a cell's identity sites is seen where it starts. The synthetic tests pass, and tumors read above their own normal tissue on the islands. On sequencing the islands' expectation is counted from the reference's own reads; healthy sequenced inputs read the islands 1.0118 and the domains 1.0014. The idea came from the information-theory study of pediatric leukemia (Nature Biomedical Engineering, 2021, doi:10.1038/s41551-021-00703-2); IAM adds the reading of both places in one sample, against the atlas in that person's own cell mix, on a gauge whose ends are fixed by physics.

**Next:** Tumors and blood cancers against their own healthy cells, on arrays and on sequencing. **Record:** [DEV_TERRITORIES_01.md](doors/DEV_TERRITORIES_01.md)

### Nearest-neighbor coupling (Coupling-A)

Whether a molecule's held errors fall one at a time or together, read on the A-score gauge as coupling-A: the sample's coupling (neighboring CpGs that lost their mark together on held molecules, over what each molecule's own length and error count give at random) over the healthy coupling of its own cell type, so a healthy cell reads 1. The gauge's ends are counted: 0 when no two errors are ever neighbors, and the sample's own most clustered arrangement, every molecule's errors in one run. Its healthy reference comes from the 153 healthy sequencing samples behind IAM-Atlas v2.1, 56 cell types: errors cluster in every healthy cell, more in some, and read against its own cell type a healthy sample sits within 0.935 to 1.062. It asks a question from the information-theory study of methylation: is a mark kept site by site, or by a stretch of DNA as a unit? Every sequencing report draws it. The idea came from the information-theory study of pediatric leukemia (Nature Biomedical Engineering, 2021, doi:10.1038/s41551-021-00703-2); IAM adds the gauge, one sample against its own cell type's healthy coupling between counted ends.

**Next:** Healthy sorted B and T cells from laboratories the atlas has never held, read against the IAM Sequencing Atlas once the sequencing chain is working; then the first question, written before it is read: does switching off the maintenance machinery change how the errors cluster? **Record:** [DEV_ALL_INFO_01.md](doors/DEV_ALL_INFO_01.md)

### Met-A on sequencing

Met-A for a sample sequenced by whole-genome bisulfite, read against the IAM Sequencing Atlas, the ruler measured with sequencing's own chemistry. A sorted cell is read donor by donor: the sample's disorder at its cell's identity sites against that of each healthy donor of the same cell, both at the same number of reads, so counting is exact on both sides and nothing is fitted. A mixed sample is read against the atlas in its own cell shares.

**Next:** After the array instruments are commissioned: the sequencing chain working (each library's own false-call floor at the islands, and copies in amplified libraries), then samples from other laboratories read against the IAM Sequencing Atlas alone. **Record:** [DEV_METAA_ATLAS_CURVE_01.md](doors/DEV_METAA_ATLAS_CURVE_01.md)

### Genome-coverage check

Before a sequenced sample is read, the chain checks that its reads cover every chromosome evenly, and refuses, naming the missing chromosomes, a sample read only in part. A thin library, thin on every chromosome alike, passes. Its synthetic met every case.

**Next:** commissioned with the next fresh sequencing test **Record:** [DEV_SEQ_INTAKE_01.md](doors/DEV_SEQ_INTAKE_01.md)

### Distance to maximum disorder

How far a sample sits from the most disordered state its own cell type can reach, the ceiling the law sets for each cell, on the same gauge as every reading. Read and flagged on every run; on sequencing its counted ceiling met its synthetic.

**Next:** cancer researchers set where the lines fall on the gauge; commissioning on tumor and normal pairs from one laboratory **Record:** [DEV_CEILING_02.md](doors/DEV_CEILING_02.md)

### Sample Globe

Method: every site of the sample against the person's own expected healthy profile (each atlas cell's healthy level, mixed at the sample's own cell shares), in units of that site's healthy range; a block of 10 neighboring sites counts as changed only beyond a 5 % family-wise line, drawn on the atlas globe for its platform. Tested on sequencing: constructed healthy samples showed 2, 1 and 2 changed blocks (limit 50) and a planted change lit 231 of its 275 blocks (needed 139.5); on 35 outside healthy samples, pancreas reads level with the array version (156 against 158 changed blocks), while cortical neurons read 109 against 24, so the change count stays flagged. Adds: where on the genome a change sits, and whether it is clustered or scattered.

**Next:** its commissioning plan is written: healthy samples stay dark, planted changes light where planted **Record:** [DEV_GLOBE_COMMISSION_01.md](doors/DEV_GLOBE_COMMISSION_01.md)

### The Locator

Method: names the places where a sequenced sample departs from healthy, and the genes there. Every Law Sphere unit is a place (each CpG island, and each block of 50 CpGs between islands). At each place the sample's own count, held errors on the marked side and marks gained on the unmarked side, is set against what the healthy Sequencing Atlas expects at the sample's depth and cell mix, judged against the healthy spread measured across the atlas's 156 libraries, with the false-discovery rate held at 5 % (Benjamini and Hochberg). Each named place carries its chromosome and coordinates, its CpG-island context, the nearest gene and its relation (promoter, gene body, nearby), and whether any array probe covers it. A guard marks a place whose excess sits at one or two CpGs changed on nearly every molecule as a probable genetic variant, not a change in writing. Tested on the known-answer library: read as it is, with nothing planted, it names no gain place, and its one loss place is a genetic variant the guard marks; with planted changes it names 18 to 19 of 20 planted islands and nothing else, and 2, 8, 12 and 12 of 30 planted blocks at planted loss rates of 0.30, 0.50, 0.70 and 0.95, with no false place at any rate. On 34 healthy libraries that built none of its references, 255 places that are not variants were named in 21 libraries, most in a liver from a donor with liver disease, in cortical neurons (a reference of three people), in a prostate with benign enlargement and in cord blood read against adult references; its false-call rate is therefore stated per cell type. Adds: where a change sits and in which genes, including the places no array reads.

**Next:** the judging rule per cell type from the readability table, and its own section of the report **Record:** [README.md](doors/data/DEV_WHERE_01/README.md)

### Serial samples from one person

Two or more draws of the same person, read the same way: the later against the earlier, at every site both measured, so the person is their own reference.

**Next:** the tools are being moved onto the current chain's records; public data with repeated draws of the same healthy people is held for its test **Record:** [PROC_SERIAL_01_PREREG.md](doors/PROC_SERIAL_01_PREREG.md)

## Sex and the X chromosome

<!-- SEX-SECTION:BEGIN -->
**Why sex matters to a methylation reading.** A woman has two X chromosomes and silences one in every cell by methylating it (X inactivation). At the switch sites of hundreds of X genes a man's single X reads near 0 and a woman's two copies average about 0.5. The Y exists only in men. A comparison between people of different sex can therefore light up the X without any disease. Each instrument handles this as follows (numbers computed from the chain's own files by `CANON/sex_chromosomes.py`):

| Instrument | X and Y |
|---|---|
| Stage 0, intake | Predicts the array's sex from its X and Y probe brightness (step 0.8: female when log2 Y minus log2 X is below -2.0). When a sex is declared and the array disagrees, the array is stopped and the reason printed: a swapped sample is caught before any reading. |
| Met-A | 6,000 neutrophil identity sites: 32 on the X, 0 on the Y. They were chosen where the six purified reference arrays, one of them a woman's, agree. Group-A's sealed test read 75 women and 188 men the same after the tare (-0.36 %, 1.2 standard errors). |
| C-Score | The same 6,000 sites (32 on the X, 0 on the Y), in genome order; it reads how departures cluster, read against the same healthy reference. |
| Noise index | 48,528 sites, 95 on the X and 15 on the Y. Even if every one of them read at maximum noise, the index could move by at most 0.0023 bits (0.23 % of its 1-bit scale). |
| Stage A, the blood mix | 963 markers, 0 on the X or Y. |
| IAM-Deconvolver | 600 markers, 0 on the X, 0 on the Y. |
| IAM-A | Each sample is read against its own predicted error, so no other person, of either sex, enters its reading. Aligned files (BAM) are counted on chromosomes 1 to 22 only. From a .pat file the loose share is counted on chromosomes 1 to 22, and the held error on every chromosome the file holds (the route IAM-A was commissioned on). With the X and Y left out, IAM-A moves by -0.32 % on average (at most -0.71 %), well inside the band, so the line and the band are kept (Decoder finding F37). |
| Group-A | Compares groups run in the same series; its sealed bar 2 is a women-against-men null (above). |
| IAM-Atlas v2.1 and the globes | 813,951 atlas sites, 14,759 on the X and 3 on the Y. The atlas's donors are women and men, so it is 2.5 to 3.6 times less sure on the X and Y than elsewhere (the noise globe shows it). Every change count on a globe is also given on the X and Y, and the page prints the sex Stage 0 read. When a tumor is drawn against its own normal tissue (same person, same sex), its change is counted with and without the X and Y: in a tumor an X change can be real biology. |
<!-- SEX-SECTION:END -->

## Candidate instruments



Candidate instruments: every reading we could build on the methylation channel, each with the term of the law it reads, its substrate, its blind spot, its advantage, what would break it, and the next concrete step. The point is NOT to pick one - several instruments with different blind spots, agreeing on the same sample, is worth more than one instrument we trust. Priority is by (decides something) x (free or cheap) / (blocked).

### 1. Territory contrast: fidelity in fragile territory over fidelity in stable territory

- **Reads:** WHERE the loss happens first; a sustained energy shortfall should take the late-replicating, solo-WCGW territory before it touches housekeeping promoters
- **Substrate:** arrays (works today, no new data) · **Cost:** free (design, synthetic test, then existing arrays)
- **Where it stands:** RUN ONCE (DEV-TERRITORY-01): the balance equation's parameter-free prediction of the response ratio, 4.158 from healthy baselines alone, was met to 1 % (measured 4.12-4.20 at shortfalls of 2-20 %), and the declared blind spot was confirmed; but the NUISANCE bar FAILED
- **Still open:** v2: report both the difference and the normalized difference (one cancels each nuisance type), measure the beta-ceiling effect from fully held sites and subtract it, and leave composition to the mixture-predicted denominator the chain already uses
- **Advantage:** SELF-TARING; a ratio inside one array, so plate, batch and much of the composition effect cancel because numerator and denominator see the same cell mixture. It addresses the laboratory-to-laboratory spread that limits single whole-blood readings
- **Blind spot:** says nothing about absolute fidelity; a loss uniform across territories is invisible (confirmed, 0.1 % of the signal). And the practical failure: a difference cancels an ADDITIVE plate offset exactly but cannot cancel a MULTIPLICATIVE one; a 10 % composition change moves it about 5x what a 2 % shortfall does; while the beta = 1 ceiling makes offsets and noise one-sided
- **What would break it:** the ordering reversing; stable territory losing before fragile territory in a condition known to cost the cell energy
- **Next step:** write DEV-TERRITORY-02 with the two-number signature and the measured ceiling floor, bars first
- **Record:** [DEV_TERRITORY_01.md](doors/DEV_TERRITORY_01.md)

### 2. Met-A on whole blood: each cell in the mix, and the whole-sample reading

- **Reads:** total disorder above what the estimated cell mixture explains; the existing composition-aware reading, in a tube of blood
- **Substrate:** arrays · **Cost:** free (one laptop read of arrays already on disk)
- **Where it stands:** MEASURED on real healthy arrays, read by the chain itself (run_neutrophil, in the C-score band test), healthy people differ by 2.01 % (relative SD; 95th percentile +3.33 %), and the chain's leverage is 2.12 % of the reading per 1 % pattern loss, so about a 1.57 % loss clears the healthy 95th percentile. The first measurement (6.36 %) skipped the chain's self-tare step (Stage T step 1) and is withdrawn. GROUP ARM (DEV-GROUP-01): the sham passes; two healthy groups from two laboratories agree to 0.16 % after taring, but differ by 3.69 % UNTARED, at 6.5 standard errors. A group study is admissible only when patients and healthy comparisons are run in the SAME series. Read and flagged development: Met-A for each cell in a mix; and the every-site reading, more sensitive than the identity sites but unable to say which cell moved
- **Still open:** per-person detection in whole blood, now open: the corrected spread is one laboratory's 23 arrays and one leverage array; a sealed per-person test across laboratories decides it
- **Advantage:** group comparisons are within reach NOW: with 50 people a mean loss of about 0.27 % separates the group from healthy, and the function already exists in the chain
- **Blind spot:** an array averages molecules before anyone reads them, so one cell type can never be isolated. Across laboratories without a shared series the raw reading carries a 3.7 % offset, which is inside the tumor range, so every comparison needs the same-series tare
- **What would break it:** healthy people differing by more than the leverage of the signal we are looking for (then arrays cannot carry blood and sequencing is required)
- **Next step:** the every-site reading's healthy spread across Group-A's 278 bloods; then a sealed per-person test in whole blood, across laboratories
- **Record:** [DEV_BLOOD_SENSITIVITY_01.md](doors/DEV_BLOOD_SENSITIVITY_01.md)

### 3. Distance to the ceiling

- **Reads:** how close a sample sits to the derived entropy ceiling; the right-hand mark of the gauge, past which the reading stops rising with further loss
- **Substrate:** arrays and sequencing · **Cost:** free (arithmetic on readings we already have)
- **Where it stands:** the ceiling is in the foundation as derived. AUDIT DONE (DEV-CEILING-AUDIT-01): of 7,681 readings that record the flag, none is past the ceiling. Now READ BY THE CHAIN (development): every atlas reading (Met-A for the whole sample and for each cell, the territories) carries its saturation, its distance to the ceiling and its turnover share, and the report shows them
- **Still open:** re-read the three sealed tissue sets with the flag recorded (free, arrays on disk, reported as an audit that cannot change their sealed verdicts); collect the distance on every array the chain reads
- **Advantage:** derived with no free parameter, and it answers how far from the ceiling a tumor arrives
- **Blind spot:** only informative for samples near the ceiling; says nothing about a healthy-range sample
- **What would break it:** a sample reading past the ceiling, which the derivation forbids
- **Next step:** compute it for every sealed cancer reading already in the records and check none is past the turnover
- **Record:** [DEV_CEILING_AUDIT_01.md](doors/DEV_CEILING_AUDIT_01.md)

### 4. Run-length spectrum of losses

- **Reads:** the SHAPE of clustering; exponential against heavy-tailed, which separates a processive mechanism from independent point losses
- **Substrate:** sequencing only (needs several sites on one molecule) · **Cost:** laptop work on reads already in storage; no new sequencing
- **Where it stands:** not written
- **Still open:** the derivation of the expected shape under each mechanism, then a synthetic test. Gated: the head-of-run bias the trim rule was written for (it held the earlier sequencing reading, since retired) must be checked on IAM-A's commissioned counter before a per-molecule reading spans laboratories
- **Advantage:** same data as the clustering meter, different question; distinguishes mechanism rather than only size
- **Blind spot:** impossible on arrays; needs depth, so shallow libraries are out
- **What would break it:** the measured shape matching neither mechanism's prediction in a case where the mechanism is known
- **Next step:** after that check on IAM-A's commissioned counter
- **Record:** [DEV_IAMA_TRIM_01.md](doors/DEV_IAMA_TRIM_01.md)

### 5. Tail of fragments in plasma (the early-detection instrument)

- **Reads:** the few badly disordered MOLECULES in a plasma sample, not the average; because early cancer is a tiny minority of fragments and an average hides it by construction
- **Substrate:** sequencing of cell-free DNA · **Cost:** box time per sample; the expensive one
- **Where it stands:** not written; gated
- **Still open:** the head-of-run check on IAM-A's commissioned counter, and a healthy plasma reference; the one-draw work builds toward it, and a public set of matched halves is held unread for the test that counts
- **Advantage:** the highest reward on the whole board; it is the blood test, and a tail statistic is the right shape for early detection
- **Blind spot:** needs depth and fragment length; a shallow or heavily fragmented sample has no tail to read. Composition of plasma is itself a question
- **What would break it:** the tail in healthy plasma being as heavy as in known cancer plasma
- **Next step:** behind the head-of-run check and a healthy plasma reference
- **Record:** [DEV_IAMA_TRIM_01.md](doors/DEV_IAMA_TRIM_01.md)

### Not an instrument: the trim rule, and the head-of-run check it calls for

The earlier sequencing reading (Stage B) was held because the same kit read differently in two laboratories, and the cause is where in each file it read: at the head the failing libraries read 11-14 % below the controls read at the SAME position. Reading more places failed its planted test - pooling divides a bias rather than removing it. The remedy, DEV-IAMA-TRIM-01, excludes the unsettled head and decides how much from the raw reads' own chemistry (the non-CpG C-to-T fraction in windows, no alignment and no IAM-A): six planted bars, all met. That reading was since retired; IAM-A was commissioned on a different counter (Stage Q2). Whether the head-of-run bias touches the commissioned counter is checked before any per-molecule reading spans laboratories. Candidates 4 and 5 are both behind that check.

_Several instruments, each with a different blind spot, reading the same sample and agreeing - that is worth far more than one instrument we trust. Disagreement is also informative: a sample that reads normal on total disorder and abnormal on clustering is telling us which channel failed._


