# Questions and answers

The questions a methylation researcher, a physicist or a reviewer will ask about IAM, answered openly. Where there is an answer, it points to
the test or derivation behind it, and most of those tests can be rerun from public data with one command
([Biological_Physics/MethylPhys/reproduce/README.md](reproduce/README.md)). Where there is no answer yet, it says so and names the open question.

All of this work was done with public data alone, without funding or institutional support. That limits which questions could be asked: no
new samples, no clinical cohorts, no repeated draws from the same people over years. The open questions below are open for that reason, and
each is one a funded laboratory could answer. What is here was built to show they are worth asking.

**Start with [An Introduction to IAM and the Physics of Methylation](INTRODUCTION.md):** what each instrument and the atlas does, what every test showed, and how it differs from the usual methods. This Q&A answers the questions that follow.

## Where everything is

- **The book**, read online: https://hmahaffeyges.github.io/IAM-Validation/book/ (each answer below names its chapter).
- **Every headline result, rebuilt from public data by one command:** [Biological_Physics/MethylPhys/reproduce/README.md](reproduce/README.md), and in the book,
  [The commissioning record, reproduced](https://hmahaffeyges.github.io/IAM-Validation/book/ch_reproduced.html), with the pages of real reports.
- **IAM-Atlas v2.1 on Zenodo:** the atlas, https://doi.org/10.5281/zenodo.23441999 , and the fit's full outputs,
  https://doi.org/10.5281/zenodo.23422688 .
- **The chain and its procedures:** [START_HERE.md](START_HERE.md), the
  [operating procedure](sop/MethylPhys_CPG_SOP_v4.md) and the
  [operations manual](manual/MethylPhys_CPG_Operations_Manual.pdf).
- **Every test, its outcome and its record:** the Master Testing Manifest, [MANIFEST.md](../../MANIFEST.md); every rented-computer run with
  the code it ran, [RUNS.md](RUNS.md).
- **A result from your own samples:** the **Report a result** form,
  https://github.com/hmahaffeyges/IAM-Validation/issues/new/choose

## The hard questions first

**Is "healthy" defined on the same data the instruments are then tested on?**
No. Each reference was set on one set of healthy samples and commissioned on samples it had not seen: the C-Score's band held in three
laboratories, read after it was fixed (34 of 35, 22 of 23, 172 of 173); purified neutrophils from other laboratories read Met-A Normal
68 of 68; the Deconvolver was scored on 200 mixtures from a laboratory the atlas never saw; IAM-A on CD8 T-cell samples from a laboratory
it had never seen. The record also tracks every public dataset already read ([CANON/data_spent.csv](../../CANON/data_spent.csv), 203 datasets),
and the push gate refuses a new prediction on one of them unless it states what was read before.

**Isn't Group-A just a group statistic anyone could run?**
The comparison is: two tared means and their standard error, a test any statistician would recognize. What it compares is different.
Each person contributes one physical reading, Met-A, against an expected value built for that person's own cell mix, centered on healthy
arrays of the same run; nothing is fitted to either group and no site is selected by looking at the groups. On 278 healthy people from a
laboratory no IAM instrument had read, women and men read 0.36 % apart although their cell mixes differ, and a 1 % loss planted into half
of them was found at 7.253 standard errors ([commissioning note](doors/COMMISSIONING_NOTE_GROUPA.md)). Both groups must come from the
same series: across laboratories untared readings differ by several percent.

**How can anyone check that a rule was sealed before its data was read?**
Each rule is a note committed to the public repository, and git keeps the order of every change, so the commit of a rule can be checked
against the dated record of the run that read its data and the commit of its scoring. The push gate refuses a new seal that has not first passed a synthetic test, and a prediction on an already-read
dataset without its disclosure. **Open question:** commit times come from the committer's machine, so the order of commits and the dated
machine records are the evidence. An outside timestamp for each seal, such as a Zenodo deposit, would make the order checkable without
trusting the repository.

**How many tests were tried before the ones reported?**
All of them are listed. The Master Testing Manifest ([MANIFEST.md](../../MANIFEST.md)) holds 908 rows, each with its status, and 969 dated runs
with their outcomes, the 148 that failed and the 19 found invalid among them. The instruments that are commissioned are the ones whose
sealed tests passed; a test that failed stays in the record beside the claim it tested.

**Why should Landauer's bound matter to a cell that pays about one ATP to hold a mark, far more than k_B T ln 2?**
It sets the scale, not the price. k_B T ln 2 at body temperature (1.79 kJ/mol) is the least any record can cost per bit. One ATP is 54 kJ/mol,
M = 20.94 k_B T (30.2 in Landauer units). The gauge's floor is where thermal kicks would win even against one full ATP per site: a held
error of 8.1 × 10⁻¹⁰, or 2.5 × 10⁻⁸ bits. Healthy cells, measured on single molecules, hold their marks at 3.08 ± 0.12 k_B T per site (56 healthy cell types, counted by the chain), so a
healthy reading sits far above that floor. Book: [the Landauer chapter](https://hmahaffeyges.github.io/IAM-Validation/book/ch_landauer.html), [the gauge](https://hmahaffeyges.github.io/IAM-Validation/book/ch_gauge.html).

**The work says the gauge is not fitted, but the atlas is a fitted model and IAM-A uses a line.**
Both are measured references, and the distinction matters. IAM-Atlas v2.1 is a statistical fit to public healthy cells, and IAM-A's line is
drawn once through 56 kinds of healthy cells. The gauge's ends are derived from physics. Nothing is fitted to the samples being read or to
any cancer: every reference is a frozen file with a checksum, fixed before the samples it reads were opened.

**One author, outside an institution, not yet peer-reviewed. Why spend time on it?**
Because checking it costs little. Every headline result has a one-command rebuild from public data, each run from a fresh clone on a new
machine and compared number for number with the committed result ([Biological_Physics/MethylPhys/reproduce/README.md](reproduce/README.md)), and the chain's release
check runs on any machine in minutes. The code, the records and the reports are public. A result from your own known samples, agreeing or
not, is the most useful thing that can come back.

## What it is

**What does the chain measure?**
How well a cell holds the DNA methylation pattern that makes it the cell it is, in bits, on a gauge whose ends come from physics: a floor
(the least a cell can spend holding its marks against heat) and a saturation point (every identity site fully scrambled). Healthy reads 1:
for IAM-A that 1 is computed from the sample itself, for Met-A it is measured on healthy references run beside it.
Four commissioned instruments read one sample: Met-A (drift of a cell's identity sites) and the C-Score (whether that drift is scattered, as
aging leaves it, or clustered along the genome), both against purified healthy arrays of the same cell type run through the same chain;
IAM-A (a sequencing sample's own error rate, read against itself); and the IAM-Deconvolver (which cells are in a mixed sample), against
IAM-Atlas v2.1, a reference of 79 healthy cell types. A fifth, Group-A, compares whole groups of people run in the same series.

**What do the globes show, and is anything read from them?**
Every site the instruments read has one fixed place on a sphere laid out the way the microwave sky is mapped (HEALPix, equal-area pixels,
sites in genome order), so every cell, reference and sample can be compared pixel for pixel. The site's Globe Viewer turns IAM-Atlas
v2.1's 79 cells, Met-A's purified-array reference and example samples; every report carries its own sample on the same globe against its
healthy reference. The change is fixed by the measurement (each site's difference in its healthy width, in the sample's own spread,
read in blocks of 10 neighboring sites, as the C-Score reads them; a block has changed beyond the line pure chance crosses less than once in 20 genomes, so a healthy sample stays nearly dark and a change that runs along the genome lights up in clumps), and its count never moves; a slider only fades the healthy background so the change can be seen by itself. They are pictures: nothing is scored from a globe, and each layer is
labeled with the reference its instrument reads against
([the Globe Viewer](https://hmahaffeyges.github.io/IAM-Validation/atlas/sphere.html)).
Evidence: [Biological_Physics/MethylPhys/INSTRUMENTS.md](INSTRUMENTS.md), [Biological_Physics/MethylPhys/COMMISSIONING_REPORT.md](COMMISSIONING_REPORT.md). Book: [reading a report, step by step](https://hmahaffeyges.github.io/IAM-Validation/book/ch_walkthrough.html).

**Is it a diagnostic test?**
No. These are research instruments. They print readings and states, not diagnoses. Where on the gauge disease begins is for cancer
researchers to find; the instruments are built to let them find it.

**What does "commissioned" mean here?**
An instrument is commissioned for a named use when it met every bar of a test whose rule was written and sealed before its data were read,
scored once. A reading outside that use is still printed, with the line *This score is preliminary until [instrument] is officially
commissioned on [specimen]*. Evidence: the commissioning notes in [Biological_Physics/MethylPhys/doors/](doors).

## The physics

**What is the M number?**
One ATP carries 20.94 thermal kicks' worth of energy. A cell pays for its work in ATP: using one releases about 54 kJ per mole
(0.56 electron-volts for one molecule). Heat jostles every molecule without pause, and at body temperature (310.15 K) one
such thermal kick is k_B T, 2.58 kJ per mole (0.0267 electron-volts for one molecule). The M number is the ratio,
M = ΔG_ATP / RT = 54 / 2.58 = 20.94. A mole is only a counting unit (6.02 × 10²³, as a dozen is 12), so it
cancels: the ratio is the same for one molecule as for a mole, and M has no units. In bits (Landauer's k_B T ln 2 per bit) one ATP is worth
M / ln 2 = 30.2.
M is the budget each spend brings against disorder, not the energy a mark is held with. Healthy cells hold each methylation mark at about
3.08 k_B T (153 healthy samples of 56 cell types), which is φ = 0.147 of one ATP: the cell pays in coins worth 21
kicks each and holds each mark at about 3 kicks' worth. M sets the gauge's floor, the best a record could be held against thermal kicks,
1/(1 + e^M) = 8.0e-10; healthy cells sit far above it, at about 4.4 errors in a hundred. That level is now derived from M: a restore costs two ATP (one
S-adenosylmethionine, exactly two where adenylate kinase is at equilibrium), and a mark kept by a constant push of that size against
thermal kicks is lost 0.04454 of the time, with nothing fitted; a constant push is the best hold two coins can buy. The share it holds
is φ = 0.146, close to ln(M)/M = 0.145. With one independently measured input, the share of losses the TET erasers cause on purpose,
it passed a blind test on another laboratory's healthy blood cells (three cell types pass, B cells on watch).
M is IAM's Law in dimensionless form: the drive available for keeping a record over the thermal noise of the surface that keeps it. The same
ratio is computed for a chip (energy per switching event against its temperature), a qubit (its energy gap against its temperature) and a
black hole (its mass-energy against its Hawking temperature, which gives twice its entropy). Because the kick grows with temperature, M is
larger in the cold: 23.35 at 5 °C and 22.54 at 15 °C for the same energy per ATP.
Evidence: the book, [IAM's Law](https://hmahaffeyges.github.io/IAM-Validation/book/ch_iams_law.html) (the M number) and
[Landauer's bound in the cell](https://hmahaffeyges.github.io/IAM-Validation/book/ch_landauer.html); the values in `CANON/iam_canon.json` and
`CANON/foundation.json`; the derivation in the book's IAM-A chapter. The number itself is familiar to every biochemist, the free energy
of ATP in units of kT; what is new is its use as the drive of a held record. **Open question:** each cell type's own eraser share.

**And the middle mark, where healthy sits?**
For Met-A it is measured: the median of healthy reference arrays run beside the sample. For IAM-A it comes from the sample itself. A cell's
design holds part of its genome firmly and leaves a share L loosely held; the sample's own L sets its expected held error,
ε_pred(L) = firm rate + slope × L, and that is the healthy 1 on its gauge. The form of that line comes from the physics of a design that
holds firm only what it uses (the reasoning is in the [coffee and whiteboard session](whiteboard/2026-10-14_coffee_and_whiteboard.md)); its two
constants were counted once on 56 healthy cell types and are frozen ([selfref_line_v1.json](chain/Runtime%20Matrices/IAM_A_SelfRef/selfref_line_v1.json)).
An attempt to derive the firm rate from the copying enzyme's own error did not hold on the commissioned counter, so it stays measured. This is
what lets each person be read against their own sample.

**Where do the gauge's ends come from? Are they fitted?**
They are derived, not fitted. The floor comes from Landauer's bound, k_B T ln 2 per bit, at body temperature, with the cell paying about one
ATP per site to hold a mark (the M number, M = 20.94). The saturation end is every identity site fully scrambled: 3.03 for Met-A, and
0.5 / ε_pred(L) for IAM-A, the sample's own. Evidence: the book, [the gauge chapter](https://hmahaffeyges.github.io/IAM-Validation/book/ch_gauge.html), and its one-command derivation check (`python3 docs/book/verify_book.py`).

**Is there a test where the physics predicted a number before the data were read?**
Yes, in living mice. Mice that cannot make enough of the methyl donor should hold their marks worse by an amount the law fixes. The window
was written down first (1.016 to 1.135); the knockout mice read 1.124 against wild type (p 0.0003).
Evidence: [DEV_SAM_LEVER_01_OUTCOME.md](doors/DEV_SAM_LEVER_01_OUTCOME.md); rerun with
`python3 Biological_Physics/MethylPhys/reproduce/reproduce.py mice`; book: [the reproduced record](https://hmahaffeyges.github.io/IAM-Validation/book/ch_reproduced.html).

**Why should the same law apply to cosmology, qubits, chips and cells?**
Each domain stands on its own tests, and none of the cell instruments depends on the others. In cosmology the coupling is derived with no
free parameter; the fit to the Planck data matches the standard model (Δχ² = +0.54), and two predictions stated in advance are not yet tested:
the growth of structure 4.25 % below the standard model today, and two Hubble rates (67.16 and 72.26). In qubits and chips the energy floors
come from k_B T ln 2 and published specifications; the per-platform values are calibrated, so they are not predictions.
Evidence: [FOUR_DOMAINS.md](../../FOUR_DOMAINS.md), [REFERENCE.md](../../REFERENCE.md). **Open question:** the cosmology predictions, against the DESI
full-shape data.

**Does IAM show that methylation change causes cancer?**
No, and it does not claim to. It adds a physical scale where the field usually has an association: drift measured in bits, between ends set
by physics. Causation needs experiments IAM cannot run on public data.

## Samples, baselines and cell mix

<!-- RULER (generated by CANON/atlas_story.py from CANON/atlas_story.json; do not edit) -->
**What makes IAM's atlases a ruler for healthy, and could any published atlas be used instead?**

Most published methylation atlases are built for deconvolution: they answer which cells are in a sample, and for that they need the average level of each cell type at a set of marker sites. IAM's instruments ask a different question: has this sample's held pattern drifted from healthy, by more than a healthy sample of the same cell mix, measured the same way, would drift? A table of averages cannot answer that, because the drift IAM measures lives in what the averages throw away. A ruler for healthy has to keep it.

- **Every site, never filled in.** IAM-Atlas v2.1 holds 813,951 array sites and the IAM Sequencing Atlas all 28,217,448 CpGs of the genome, not a selected marker set. Where a cell was never measured the site is left blank, never imputed.
- **How healthy people vary, not only their average.** Each site carries the spread between healthy donors (v2.1's donor spread; the sequencing atlas's per-donor disorder), so the edges of Normal are measured, not assumed.
- **The raw counts, so the expectation fits each sample.** A shallow sample shows more disorder from counting alone. Because the sequencing atlas keeps every donor's read counts, the chain computes what a healthy sample would show at that sample's own depth and in its own cell mix. Averages cannot do this.
- **Each source's offset measured, not blended in.** IAM-Atlas v2.1 was fitted across 21 sources with each source's offset estimated alongside the cell values, the way a sky map is built from many detectors, with every value's uncertainty and a convergence check at every site.
- **Fixed, published and checked on every run.** Both atlases are on Zenodo with checksums. Every run of the chain checks them before reading anything and stops if a file differs, and every result records the atlas it was read against.
- **Calibrated to IAM's Law, column by column.** Each column of the IAM Sequencing Atlas serves twice: as the Deconvolver's reference for finding the cell and as Met-A's healthy middle for scoring it. So each is read against the law's derived healthy hold, not against other atlas libraries. On the held side, the laboratory that produced the atlas reads its healthy cells 1.128 times the law (95 % 1.084-1.147; 64 libraries from donors with no organ disease and purity at least 0.85): the instrument's offset, not a healthy band, since a second laboratory reads the same cell types at 0.956-1.030 of the law. After that one factor 45 of 57 columns sit within 10 % of the law; 13 are flagged by rules written before the table was computed, each with its likely cause (purity, donor condition, the neurons' 5-hydroxymethyl marks) or marked open, and they carry their flag into Met-A and the Deconvolver until fixed. The level side, each column's identity-site levels against the law, is in progress. IAM-A needs no atlas: it reads each sample against the law with one term for its laboratory.

Any atlas whose per-donor raw data are public can be rebuilt into a ruler the same way, by the chain's own build command. The IAM Sequencing Atlas is exactly that: it is rebuilt from the per-donor files of the published sequencing atlas of normal human cell types, whose work it rests on and credits. An atlas published only as a table of averages can serve the Deconvolver, but it cannot say whether a sample is healthy.

MCMC is not what makes an atlas a ruler: the IAM Sequencing Atlas is counted, not sampled. What makes either one a ruler is keeping the counts, the spread between people and the measurement terms, then fixing the result so everyone reads against the same one.

Who the donors were, for every group both atlases are built from, from each source's own record and paper (tables `seq_atlas_donor_sources.csv`, `atlas_v21_donor_sources.csv` and `atlas_v2_groups_donor_sources.csv` in Biological_Physics/MethylPhys/doors/data/DEV_ATLAS_V21_01/, the first under seq_atlas/):

- **IAM Sequencing Atlas:** 156 donor files, 57 cells: 119 are normal tissue left over from clinically needed surgery for something else, taken away from any known disease and confirmed with the surgeons or pathologists; 20 come from deceased organ donors and islet programs; 9 from adipose surgery and brain autopsies; 8 are commercial primary cells. Ages 3 to 83, median 52. Every cell type was purified by sorting and its purity checked. The 58th column, megakaryocytes, is provisional: built from single megakaryocytes of two healthy donors (33 and 19 cells), sequenced one cell at a time, because no healthy bulk megakaryocyte sequencing is open.
- **IAM-Atlas v2.1, groups carried from v2:** two sorted-blood reference libraries from healthy volunteers (37 donors screened for no history of heart, lung or kidney disease, asthma, blood disorders, autoimmune disease, cancer or diabetes; 56 anonymous healthy donors); an array cell reference made mostly of normal tissue from surgery; three adult post-mortem brains, their health not described in the text read.
- **IAM-Atlas v2.1, its 15 new sources (472 arrays):** 150 arrays from healthy volunteers or donors; 133 from the healthy control groups of disease studies (only the controls were used); 60 from a population twin cohort, all aged 19, not selected for disease; 88 from blood donors whose health is not otherwise described; 16 normal ovarian and tubal tissue from surgical patients without cancer; 16 children's normal intestinal tissue; 9 embryonic stem cell lines.

No source is a study's comparison group taken on its label, and none is tissue beside a tumor. The accurate description is healthy or verified-normal donors, purified to single cell types, not a cohort of people free of disease: most sequencing-atlas donors were having surgery for something else. Where a source says less about its donors, the tables say so. By the atlas's own sample table (diagnosis and procedure for each library), the 156 sequencing-atlas libraries IAM uses break down as: 64 from donors with no disease in that organ (blood donors, deceased organ donors, autopsy), 52 from organs with cancer (tissue taken away from the tumor), 30 from organs with a benign condition, 10 not stated. Only 20 of the 57 cell types have at least two disease-free donors: the blood cells, cortical neurons, oligodendrocytes, adipocytes, fallopian tube epithelium and the pancreas types. For the other 37 (including colon, kidney, lung, bladder, breast, prostate and thyroid) the healthy reference is histologically normal tissue from patients' organs; if an organ with disease reads to the right as a whole, those references sit to the right of truly healthy and under-read real change rather than invent it. Each report states, type by type, which kind of donor its reference came from; disease-free donors for those 37 types are a need IAM cannot meet from open data.

**Why is the atlas the only healthy reference, and not healthy samples run beside the sample?**

Two questions are kept apart. What does healthy look like? That comes only from the atlases, built from cells of healthy donors so that healthy is certain; never from other samples in the same run, laboratory or study, which are only labeled healthy and can carry the very signal being looked for. What did the instrument do to this measurement? That is calibration, a different job, answered by calibrators whose answer is already known, never by the sample's neighbors. Clinical laboratories calibrate this way: reference DNA of known methylation (fully methylated, unmethylated and mixes of the two) is run beside each sample, and it tells what the instrument did without saying what healthy is. Cosmology keeps the same separation: the sky model comes from the theory, and each detector is calibrated on sources whose answer is already known, never on the signal being measured. For public data, the atlas's donors play the calibrators' part: the same healthy cell types, measured in many laboratories, show what laboratories do to a measurement, and each cell's Normal width is measured from them. And because nothing is borrowed from the sample's neighbors, nothing the instrument does can cancel unseen: every reading compares like with like, against a reference that is certainly healthy.

**Why must the atlas go through the same processing as the sample?**

Because a comparison is fair only when both sides have passed through the same instrument and the same pipeline. Cosmologists work this way: they do not clean the instrument out of the data before comparing it with theory; they pass the theory, as simulated skies, through a model of the same instrument and the same processing (beams, filtering, masks, map-making), compare the data with theory processed identically, and carry the reference's own uncertainty (noise maps, half-mission maps, null tests) into every comparison. The atlas is used the same way. It is built from public data of purified healthy cells, and it serves as the model of healthy with its own measured uncertainty, compared to a sample only after both have taken the same path. On arrays, the atlas's donor arrays were calibrated from their raw files by the chain's own first stage, the stage every sample goes through, and each array's own measured response is then applied to the atlas before the comparison (the healthy prediction). On sequencing, the calls at the two ends of a DNA molecule carry the laboratory's library chemistry, a bias long known in bisulfite sequencing; so the IAM Sequencing Atlas is being counted again from its donors' molecules exactly as a sample is read, and tested on libraries from several laboratories.

<!-- /RULER -->

**What is a sample compared with? Who is the healthy control?**
Two ways. IAM-A reads a sequencing sample against itself: across 56 kinds of healthy human cells, a cell's error rate follows one line set by
how much of its DNA it keeps loosely tagged (53 of 56 on the line), so the healthy expectation comes from the sample's own reads. Met-A and the
C-Score on arrays are tared by three or more healthy arrays from the same run, so the laboratory's habits cancel. **Open question:** a
person's own earlier sample would be the strongest baseline of all; reading a person over years needs repeated draws that public data do not
hold. Evidence: [COMMISSIONING_NOTE_IAMA.md](doors/COMMISSIONING_NOTE_IAMA.md);
rerun the line with `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py iama_line`; book: [IAM-A](https://hmahaffeyges.github.io/IAM-Validation/book/ch_iama.html).

**Whole-blood differences are mostly differences in cell proportions. How does IAM handle that?**
It measures the mix and reads each cell on its own terms. The IAM-Deconvolver reports each cell's share with its 95 % interval; on 200
mixtures from a laboratory the atlas never saw, the shares came back within 0.016 of the truth (mean absolute error). Met-A is commissioned on isolated
neutrophils for exactly this reason, and the C-Score on whole blood, where its band was set. Evidence:
[COMMISSIONING_NOTE_DECONV_V21.md](doors/COMMISSIONING_NOTE_DECONV_V21.md); `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py deconv`.

**Ancestry, sex and age?**

IAM-A reads each sample against the line its own loose share predicts, so no population reference enters its reading; it has not yet been
tested across ancestries, and that test needs only healthy samples. Sex: Met-A's identity sites were required to agree on male and female
reference arrays, and its 32 identity sites on the X chromosome read the same on both. The reference donors were aged 20 to 39
([COMMISSIONING_NOTE_METAA_NEUTROPHILS.md](doors/COMMISSIONING_NOTE_METAA_NEUTROPHILS.md)).

**X inactivation?**

The sky map found it without being asked: one of the six reference arrays read as female, with 40 % of her X chromosome sites between
β = 0.3 and 0.7 against 8 % in the other five. The CMB's lesson applies: a whole-array map needs a sex mask, or a reference of the same sex,
before its structure means anything ([the sky tools chapter](https://hmahaffeyges.github.io/IAM-Validation/book/ch_skytools.html)).

**Does each instrument account for sex and the X chromosome?**

Yes, and each one differently.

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

**What if a sample holds a cell the reference does not?**
The tool checks before it reports. Each pure array must read as its own cell before it is used; in its commissioning test it refused six B-cell
arrays that did not. When a mixture holds cells outside the reference, the raw shares no longer sum to one, and the report shows it.

**Published references are built from fewer than ten sorted samples per cell type. How sure is IAM-Atlas v2.1?**
It says so, site by site. Every value carries its 95 % range and the person-to-person spread, and every cell's page states how many healthy
samples it was built from. Certainty follows that number: 17 cells rest on more than ten samples (median half-width ±0.012), 36 on one to three
(±0.067). On the jobs a reference atlas is used for, v2.1 met every bar against both published references. Evidence:
[COMMISSIONING_NOTE_ATLAS_V21.md](doors/COMMISSIONING_NOTE_ATLAS_V21.md), the cell pages on the website, the atlas on Zenodo
(https://doi.org/10.5281/zenodo.23441999); book: [the atlas](https://hmahaffeyges.github.io/IAM-Validation/book/ch_atlas.html).
**Open question:** more healthy samples of the cells with one to three would narrow their ranges.

**My samples are sequenced, not arrays. What are they read against?**
Against the IAM Sequencing Atlas, a ruler measured with sequencing's own chemistry. An array reads a probe's light, which never reaches 0
or 1; sequencing counts molecules, so a site no cell marks reads about 0. Near the floor a small offset in level is a large offset in
disorder, so each platform reads against a ruler measured on that platform: arrays against IAM-Atlas v2.1, sequenced samples against the
IAM Sequencing Atlas. The physics and the instruments are the same. The atlas holds 57 healthy cell types at all 28.2 million CpGs, counted
from healthy donors' reads with nothing fitted, and every healthy sequenced input reads Normal against it, 140 of 140: sorted-cell Met-A
1.0075, the islands 1.0118, the domains 1.0014. It is in development: each cell is commissioned when healthy samples from laboratories it
has never held read Normal against it.
Evidence: [DEV_ATLAS_V21_01.md](doors/DEV_ATLAS_V21_01.md),
[healthy_fullchain7_summary.txt](doors/data/DEV_METAA_ATLAS_CURVE_01/seq_atlas_01/healthy_fullchain7_summary.txt).

**Each laboratory's chemistry is different. How is that handled on sequencing?**
The chain measures each library's own floor before any reading: the rate of "methylated" calls at the sites no healthy cell marks.
Physics sets the cell's floor; the chemistry adds the library's. The chain reads the library's floor as a property of the library, not of
the cell. In healthy plasma it falls almost entirely on the islands (slope 0.939), and read at a common floor the islands come to 0.9272.
Inside one laboratory's healthy libraries, only part of the floor rate reaches the islands, so the common floor is a development setting,
off by default. **Open question:** how the floor reaches each kind of site, library by library.
Evidence: [DEV_ONE_DRAW_01.md](doors/DEV_ONE_DRAW_01.md),
[plasma_band_03_summary.txt](doors/data/DEV_ONE_DRAW_01/plasma_seq_03/plasma_band_03_summary.txt).

**Can it read plasma?**
In development. Healthy plasma is read against the IAM Sequencing Atlas at about one read per site: Met-A at the identity sites of the
cells found reads 0.9918, and the globe is quiet. Constructed healthy plasmas read Normal at 20 reads per site, so the instrument's reach is
known by depth. **Open question:** the domains read 0.8666 and follow the share the Deconvolver gives to erythroid cells, DNA that is
erythroid at the identity sites but more ordered at the domains than the atlas's bone-marrow cells. That needs data of that cell type.
Evidence: [DEV_ONE_DRAW_01.md](doors/DEV_ONE_DRAW_01.md),
[plasma_band_02_summary.txt](doors/data/DEV_ONE_DRAW_01/plasma_seq_02/plasma_band_02_summary.txt).

**Two laboratories read the same healthy cells about 12 % apart. Is that biology?**

No. It is the laboratories' reading. IAM's Law sets the healthy held error from physics that is the same in every healthy person (the ATP price and the temperature), so two laboratories that disagree on the same healthy cell type cannot both be reading the cells. The data agree: the atlas donors' disease status does not move it (1.128 against 1.122 of the law, p 0.75); age does not move it; four cell types of one donor in the second laboratory shift together by one amount (-5.2 %, spread 2.2 %); and at matched cell types the held error itself is equal in the two laboratories (ratio 0.99-1.02), the difference sitting entirely in how much of the genome each laboratory reads as loosely held. The second laboratory reads the law's level (0.96-1.03); the atlas laboratory reads 1.12. One term per laboratory corrects it. Which step inside the atlas laboratory produces it is still open: not molecule ends, not which stretches of the genome are covered, and sequencing error could give at most 1-2 %. This is the difference between comparing and measuring: a comparison against one laboratory's controls would carry that laboratory's 12 % into every answer; a reading against the law shows it as the laboratory's own term.

## Measurement quality

**Why are sequenced samples read only against the IAM Sequencing Atlas?**
IAM-Atlas v2.1 is built on array sites and the array scale. Read on sequenced samples, it misread blood: in five in-silico blood mixtures of real healthy molecules (planted granulocytes 0.60, T cells 0.25, monocytes 0.08, NK cells 0.07) it read monocytes and NK cells at 0 and put 0.26 to 0.36 in lung macrophages, while the IAM Sequencing Atlas read every mixture within a few points of the planted shares with no false cell, also at plasma depth. Its levels are not a healthy ruler for sequencing either: on 17 never-used healthy libraries the gap depended on the cell type (about 2 % for cardiomyocytes, up to 23 % for cortical neurons). So a sequenced sample has one ruler, the one that measured right; IAM-Atlas v2.1 stays the atlas for arrays. Cells only v2.1 holds (marrow progenitors, eosinophils, basophils, some T and NK subsets) have no open sequenced data of their own; the report says so. Evidence: the Decoder's section 'Atlas route on sequenced samples (edit 280)' and the [development log](METHYLPHYS_DEVELOPMENT_LOG.md).

**Can a genetic variant look like a change of methylation?**
Yes. Bisulfite turns every unmarked C into T, so a C that is really a T in the person's DNA reads as a missing mark, on every molecule that carries it. The Locator tells the two apart from the molecules: a change of methylation spreads over a place and varies from molecule to molecule, a variant changes one CpG on about half the molecules (one copy) or nearly all (two). In the healthy known-answer library (GSM5652214) one island in ABCA2 had 147 of its 160 lost marks at one CpG, changed on 147 of 152 molecules; the Locator now prints such a place as a probable genetic variant and does not count it. Evidence: `stage_where.variant_check` in the [Decoder](manual/OM_v4_decoder.md).

**Batch effects, slide position, laboratory?**
The same-run tare divides by healthy references from the same run, so the batch cancels instead of being modeled afterward. Identical DNA run
at three laboratories read alike: Met-A's technical repeats agreed within 0.0114 (bar 0.012, 10 of 10), and after the same-run tare the three
laboratories' readings of the same DNA spread by at most 0.006 (bar 0.02, 3 of 3). Evidence:
[DEV_EPIQC_ARRAY_01_OUTCOME.md](doors/DEV_EPIQC_ARRAY_01_OUTCOME.md); `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py three_labs`.

**Does the healthy range hold in laboratories that did not set it?**
Yes, for the C-Score: 34 of 35, 22 of 23 and 172 of 173 healthy people in three laboratories read inside a range fixed before any of them
was read, and the same person measured twice read the same (spread 0.038, bar 0.125). Evidence:
[COMMISSIONING_NOTE_CSCORE.md](doors/COMMISSIONING_NOTE_CSCORE.md); `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py cscore_band`; book: [the C-Score](https://hmahaffeyges.github.io/IAM-Validation/book/ch_cscore.html).

**Arrays detect changes of about 20 to 30 %. How can it see less?**
The C-Score reads the pattern across many sites at once, not one site at a time. Its commissioned detection limit is C_rel 1.5 when 5 % of
sites change together in clusters, and 0 of 120 planted scattered changes read above its band.

**What does the chain do with the raw intensity files?**

Stage 1 calibrates each array on its own: background and dye-bias correction and probe-type handling (noob), using only that array's
control probes, so no array changes another array's numbers. Every probe is tested against the same array's negative controls, and a probe
at background is removed before any stage reads its value. The array's own SNP probes measure its noise, which the sky maps use. Stage 0
refuses an array the chain cannot read (wrong platform, too few sites, a cell mix it cannot trust) and says why, instead of reading it.
Code: [stage_1_idat_calibration.py](chain/stage_1_idat_calibration.py); procedure: [the SOP](sop/MethylPhys_CPG_SOP_v4.md).

**Do I need technical replicates?**

Repeatability was measured, so each sample does not need its own replicate. Identical reference DNA on 30 arrays in three laboratories:
Met-A's spread between repeats was 0.0114, and after the same-run tare the laboratories differed by 0.006
([DEV_EPIQC_ARRAY_01_OUTCOME.md](doors/DEV_EPIQC_ARRAY_01_OUTCOME.md)). The C-Score on the same person measured twice: a spread of 0.0379
over 13 pairs ([COMMISSIONING_NOTE_CSCORE.md](doors/COMMISSIONING_NOTE_CSCORE.md)). The healthy references run beside a sample act as its
controls.

**FFPE tissue, or a small amount of DNA?**

Not yet read through the chain. Stage 0 measures each array's detected fraction and the noise of its own SNP probes, so a degraded array is
seen as degraded instead of being read as biology. Whether FFPE arrays pass intake is an open test, and a good one to run on samples you know.

**Which platforms?**
Met-A and the C-Score read Illumina EPIC v1 arrays; 450K and EPIC v2 are refused with one sentence, because no frozen reference exists for them.
IAM-A reads whole-genome bisulfite sequencing (a BAM aligned with Bismark, or a .pat file). **Open question:** 450K, EPIC v2, FFPE tissue and
other sequencing chemistries each need their own reference and commissioning test.

**Is everything reproducible?**
Every reference the commissioned instruments read is rebuilt from public data, identical, by committed code: `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py
metaa_rebuild`. Each test in [Biological_Physics/MethylPhys/reproduce/](reproduce/README.md) starts from public accessions, runs the chain, and compares with the committed
result; the book lists each one with its fresh-clone result ([the reproduced record](https://hmahaffeyges.github.io/IAM-Validation/book/ch_reproduced.html)). Every rule was sealed before its data, every scoring was done once, and every run is listed with its code in the run ledger.

## Results so far

**Has it been tested on cancer?**
On tissue, with the rule sealed before any tumor was opened, each tumor read against the same patient's own healthy tissue:

| cancer | tumors outside the healthy range | expected by chance |
|---|---|---|
| colorectal (88 patients) | 28 | about 4 |
| breast (53) | 23 | about 3 |
| liver (50) | 22 | about 2 |

In prostate cancer cells, both instruments found whole stretches of the pattern wiped out, far beyond healthy wear, and a second laboratory's
prostate cancer showed the same in 6 of 6 samples. These are development results: the instruments were not commissioned on tissue.
Evidence: the outcome records in [Biological_Physics/MethylPhys/doors/](doors); `python3 Biological_Physics/MethylPhys/reproduce/reproduce.py colon`, `breast` or `liver`.
**Open question:** where the lines on the gauge belong for each cancer, set by cancer researchers on cohorts with known outcomes.

**What about early detection, precancer, cell-free DNA?**
**Open questions.** For cell-free DNA, IAM-A's count has passed a planted short-fragment test, and the first real set (plasma from people with
lung cancer) is chosen but not yet read. For precancer, 140 public rectal biopsies with and without adenomas are set aside for a field test,
not yet run. Early detection needs samples with known follow-up, which public data rarely give.

**How large are the commissioning sets?**
Stated with each: 74 healthy sorted arrays from five laboratories the atlas never held for Met-A against IAM-Atlas v2.1 alone (neutrophils on 450K, monocytes on EPIC), 19 healthy sorted monocyte arrays on 450K from two laboratories for Met-A and the C-Score against the atlas, and 541 healthy neutrophil arrays from 18 series for its first commissioning; three laboratories for the C-Score; 731 held-out arrays for IAM-Atlas v2.1; 200 mixtures for the
Deconvolver; for IAM-A, 8 healthy CD8 T-cell samples read (7 Normal) after the sample-shape check declined 5 of 13; for Group-A, 278 healthy
people from one new laboratory (263 read). **Open question:** larger
sets, other cell types and other laboratories for IAM-A.

## Questions the field is asking now

These come from recent reviews of methylation-based cancer detection and of epigenetic drift, and from recent atlases of purified human
cells and of cell-free DNA (2024 to 2026).

**Methylation entropy and stochastic drift are already measured. What is different here?**
Published entropy measures are statistical: they summarize how disordered a sample's pattern is and compare it with a cohort. IAM puts the
measurement on a physical scale. The gauge's ends are derived (the floor from Landauer's bound and the cost of holding a mark, the
saturation end from every identity site fully scrambled), and healthy is read from the sample's own reference or same-run references, not
from a cohort average. The two can be compared site for site; that comparison has not been done.

**How is this different from an epigenetic clock?**

A clock estimates age from sites chosen because they track age in a cohort. IAM does not estimate age. The C-Score separates the two kinds
of change: scattered loss, the pattern of ordinary aging and wear, and clustered loss, the pattern tumors leave. Planted scattered losses in
real healthy arrays never read as a departure: 0 of 120 above the band
([COMMISSIONING_NOTE_CSCORE.md](doors/COMMISSIONING_NOTE_CSCORE.md)).

**Tumors are more variable than matched normal tissue. Is IAM just measuring that?**
In part, and it is meant to. Each tumor is read against the same patient's own healthy tissue, so the reading is how far that tumor's
pattern has moved from its own healthy state, at sites chosen so that cell mix cannot produce the signal. What IAM adds is the C-Score's
distinction between change scattered across the genome, as aging leaves it, and change clustered along it.

**Much age-related change tracks cell division. Is the signal just proliferation?**
**Open question.** IAM has not separated how often a cell divides from how well it holds its marks at each division. The mouse prediction
changed the methyl supply, not the division rate. A test that varies division at a fixed supply is the next experiment, and needs
controlled samples.

**Models trained on cancer and control samples can learn age or menopause instead of cancer. Is IAM exposed to that?**
The instruments are not trained on cancer at all: every reference is healthy, and every rule was fixed before any tumor was read. Age is
still a factor in what a healthy reading looks like. **Open question:** how Met-A and the C-Score move with age in healthy people,
measured across ages in one study.

**A fixed reference atlas cannot hold the variability between people.**
IAM-Atlas v2.1 stores, at every site, the spread a new person's cell shows around the average, and the Deconvolver uses that spread in its
95 % intervals. IAM-A does not use an atlas for its reading: it reads the sample against itself.

**Cell-free DNA from early tumors is a tiny fraction of the total. Can IAM see it?**
**Open question**, not yet tested (see above). The tissue results show the signal where tumor DNA is most of the sample; how far it survives
dilution in plasma has to be measured.

**Prediction models are never "validated" once and for all.**
Agreed. IAM does not claim a validated predictor. Each instrument is commissioned for a named use, on a sealed test, and every reading
outside that use is labeled preliminary. Each new use needs its own test.

**A recent atlas of the same purified cell types finds about 11 % of CpGs half-methylated inside a pure cell, from imprinting and
allele-specific methylation. Does IAM-A count those as errors?**
No. IAM-A's held error is counted only inside molecules with at least 6 CpG calls that are at least 80 % methylated, and only as an
isolated unmethylated call between methylated neighbors. A molecule from the unmethylated allele is far below 80 % and is never counted;
molecules from the methylated allele are read like any other. The healthy self-reference line was also measured on purified healthy cells,
which carry the same regions.

**In plasma, how cell-free DNA breaks apart depends on its methylation and its cell of origin. Does that affect IAM-A on cell-free DNA?**
It could, because IAM-A counts along single molecules and cell-free fragments are short (about 167 letters). A synthetic check of the
count at that fragment length came back within 0.3 % of the planted value (bar 3 %). **Open question:** whether the self-reference line
holds on real plasma, where fragments from different cells break differently. The first real plasma set is the next test.

**Library preparation can change methylation within a read (one study saw it in urine cell-free DNA with a double-stranded method). Is
IAM-A exposed to that?**
Yes, in principle: held error is a within-read quantity, so chemistry matters. IAM-A is commissioned on whole-genome bisulfite
sequencing. The meter's own error has been measured in a second laboratory's data (sequencing error 0.002 to 0.006, conversion failure
1.8 to 5.1 %). **Open question:** enzymatic conversion, single-stranded libraries and urine, each of which needs its own check.

**Is one person steady enough over time to be their own reference?**
A recent study that followed healthy people's plasma over time found each person's cell-of-origin profile stable, which its authors
attribute to set points in blood-cell production. IAM-A already reads each sample against its own reference, with no other person
involved. **Open question:** IAM-A on the same person's cells across years, which is a planned track.

**There is no standard for reporting quality control in these studies.**
Every report carries its quality record: Stage 0's checks on the raw file (detection, bead counts, call rate, channel checksums), the noise
gate, the chain's commit, the checksum of every frozen file it read, and one row in an evidence ledger.

**Sources for this section** (recent reviews and atlases the questions come from):
- On epigenetic stochasticity, entropy and cancer risk (2024): https://pubmed.ncbi.nlm.nih.gov/38432318/
- DNA methylation variability defines a fundamental dimension of tumor epigenomes (preprint, 2026): https://www.biorxiv.org/content/10.64898/2026.03.12.711303v1
- Mapping the temporal landscape of breast cancer using epigenetic entropy (2025): https://www.nature.com/articles/s42003-025-08867-2
- Current challenges of methylation-based liquid biopsies in cancer diagnostics (2024): https://doi.org/10.3390/cancers16112001
- Computational methods and challenges in cell-free DNA analysis for multi-cancer early detection (preprint, 2026): https://arxiv.org/abs/2606.20174
- Atlas of imprinted and allele-specific DNA methylation in the human body (2025): https://doi.org/10.1038/s41467-025-57433-1
- Longitudinal cell-free DNA methylome and fragmentome profiles in health (preprint, 2025): https://www.biorxiv.org/content/10.1101/2025.10.25.684551v1
- Library preparation and tissue-of-origin deconvolution methods for urine and plasma cell-free DNA methylomes: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10417284/

## Calibration to the law, the intercept and plasma

### Calibrating the reference atlas to IAM's Law

**Q. The atlas laboratory's healthy cells read 1.128 of the law (95 % 1.084-1.147). Healthy is supposed to be 1. Why is the range not centred on 1?**
A. The range is not the healthy band; it is the uncertainty of one laboratory's instrument offset. 1 is the law's healthy hold, derived from M (one ATP at 310 K); a healthy cell read by an instrument calibrated to the law reads 1. The atlas laboratory (Loyfer et al. 2023) reads its disease-free, high-purity healthy cells 12.8 % above the law (median of 64 libraries; all 182 libraries also 1.128). A second laboratory (GSE173787) reads the same blood cell types at 0.956-1.030 of the law. Same cells, different laboratory, different reading: the offset belongs to the laboratory's instrument, not to the cells. The range is narrow and excludes 1, which is the evidence that the offset is real. After dividing by this one factor, 45 of 57 atlas columns sit within 10 % of the law.

**Q. How is a library's "law reading" computed?**
A. The library's held error at zero loose share (PMD fraction), along IAM-A's line, divided by the law's held error through the counter at the library's own coupling: law_reading = (held error - 0.034625 x PMD fraction) / thermal(coupling). Disclosed: the slope 0.034625 is measured on the atlas; the second laboratory reading 1.00 through the same route supports it.

**Q. Which step of the atlas laboratory's process makes the 12.8 %?**
A. Open. Ruled out with stored data: the conversion and sequencing floor read on the bare side, the CpG-density mix of the library, calls per molecule, and end damage. The difference sits inside each molecule's reading.

**Q. Which atlas columns do not sit on the law after the laboratory term, and why?**
A. 13 of 57 are flagged by rules written before the table was computed (column median outside 0.90-1.10, or any library outside 0.85-1.15). Low: erythrocyte progenitors 0.71 (purity 0.76, benign-disease donors), cortical neurons 0.75 (5hmC read as a mark; purity), naive CD8 0.81 and naive CD4 0.84 (one library each, cause open), lung macrophages 0.85-0.86 (donors with cancer in the organ), hepatocyte 0.92 (purity, donors). High, 1.10-1.13: CD8 effector, tonsil palatine, central memory CD4, pancreas endothelium, pancreatic delta, striated muscle (purity or donor condition for four; open for two).

**Q. Which instruments use the calibrated atlas?**
A. Met-A and the Deconvolver. Each atlas column serves twice: as the Deconvolver's reference for finding the cell and as Met-A's healthy middle for scoring it, so each must be a healthy reference on the law. A column off the law is wrong for both jobs, and the flagged columns carry their flag into both until fixed. IAM-A needs no atlas: it reads each sample against the law with one term for its laboratory. This first calibration covers the held side (held error against the law); the level side, each column's identity-site levels against the law, is in progress, run together with the whole-atlas detection map on the same columns, so identification and the healthy reference are calibrated in one pass.

### The domain law's intercept

**Q. Earlier material says the domain law's intercept is l* = 1/4. Is it?**
A. No. 1/4 is what the atlas laboratory reads with its 1.12 term. The simulator confirms it on real genome geometry: a true intercept of 0.38 read through a held-error gain of 1.12 reads 0.256, the atlas's raw 0.253. The intercept is also not one number: it rises with the cell's PMD fraction by about 0.1 kT per e-fold. Put at a common PMD fraction and on each laboratory's own law reading, four of six laboratories agree within 0.09 kT and two (Johns Hopkins CD4, a sorted B series) read about 0.12 kT higher. Its laboratory component is therefore open, and it is not yet a single derived constant. The form of the law (the amount Q_cell from M, the (1 - L) dependence and the neighbourhood term) was met blind.

**Q. Was a test of a single intercept across laboratories run?**
A. Yes, and its verdict was withdrawn as mis-specified: it compared one value across laboratories whose cells differ, although it had already been measured that the intercept rises with the PMD fraction, and three laboratories' loose share had been counted by molecules instead of the agreed PMD fraction. The properly specified test was then run.

**Q. Can the reading route itself move the intercept?**
A. No. A known intercept planted into the 24 blind libraries' own geometry is recovered within 5 % in 72 of 72 runs (median 1.004). Measured effect of each instrument channel alone on the value read (true 0.38): held-error gain 1.12, x0.67; additive floor +0.002, x0.81; looseness counting gain 1.10, x1.16; the law acting at reach 10 read at 60, x1.13; at reach 200, x0.94.

**Q. The eraser ratio 0.8642 is close to the cosmic mu(0) = 1/(1 + beta_m) = 0.8638. Is that a result?**
A. No, a coincidence at present precision. 0.8642 is one of five eraser-knockout units (0.79-0.99, spread far beyond counting); the agreement is about 20 times finer than the ratio's own reproducibility.

### Plasma: what we detect, what we can score

**Q. How small a share of a cell type can be found in plasma?**
A. About 1 % at 1x depth for distinctive cells (colon, pancreatic acinar), never called when absent. Look-alike siblings (macrophages, megakaryocytes and erythroid cells) are found as a lineage, not as single cells.

**Q. Can each found cell be scored on the law from plasma?**
A. Not yet reliably at any share or depth tested, for measured reasons. Unmixing held error between cells is biased for look-alike siblings even when counting error is small (macrophages 0.52-0.62, erythroid progenitors 2.95, se ~0.05). Reading a cell's own identity blocks gives too few molecules (about 100 colon molecules at 10 % in 8.6x plasma). Scoring molecules first at sites every atlas cell keeps bare showed that healthy plasma itself carries about 9,800 fully written fragments per million there, against about 24 expected by the law: a cell that sheds into plasma but is not in the atlas marks those sites (candidate, not yet checked: megakaryocytes). Per-cell scoring is shown where the cells are the sample: tissue, sorted cells, and local samples (stool, urine, ductal fluid).

**Q. Is the Deconvolver free of sibling degeneracy?**
A. No. It reports look-alike siblings as one lineage with block-jackknife errors and a posterior that shows the trade-off openly, so it no longer gives a confident wrong split; it cannot yet separate them. The whole-atlas detection map (every column held out; pure, in plasma, in tissue) is running.

### Decisions recorded

- Cord blood (GSE116229) is not used as a control, calibrator or reference in any new test: its laboratory term and neonatal biology cannot be separated (law reading 0.86-0.89; its chemistry, density mix and instrument shape also read apart).
- The pre-B ALL study runs IAM-A and the gauge only; Met-A is not run there (no open same-type healthy reference; the counterpart, bone-marrow pre-B-II, is controlled access) and is shown on studies whose cells have purified atlas references.
- The field: Physical Metrology of the Methylome. Wording until replicated: "a physically derived reference scale for the methylome".

## Checking it on samples you already know

Run the chain on samples whose answer you know, and see whether it does what is written here. If it does not, that is a result, and it
belongs in the public record.

```bash
git clone https://github.com/hmahaffeyges/IAM-Validation.git && cd IAM-Validation/Biological_Physics/MethylPhys/chain
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python3 release_check_v4.py          # every check must pass on your machine first
```

The procedure is the [operating procedure](sop/MethylPhys_CPG_SOP_v4.md) and the
[operations manual](manual/MethylPhys_CPG_Operations_Manual.pdf).

| instrument | commissioned scope | on your known samples, it should | it does not hold if | its commissioning result |
|---|---|---|---|---|
| **Met-A** | isolated neutrophils, EPIC v1, tared by ≥ 3 same-run healthy references | read healthy neutrophils Normal (0.95-1.05); agree on one person's repeat arrays | fewer than 95 % of your healthy isolated neutrophils read Normal, or one person's repeats differ by SD > 0.020 | 525 of 541 healthy arrays Normal (97.0 %, 18 series); other laboratories' purified neutrophils 68 of 68; repeat SD 0.016 |
| **C-Score** | whole blood, EPIC v1, tared by ≥ 3 same-run healthy references | read healthy whole blood not above its band (C_rel ≤ 1.152); never read a scattered change above it; read a clustered change above it | more than 5 % of your healthy whole bloods read above 1.152, or a scattered change reads above it, or a clustered change at 5 % of sites stays below C_rel 1.5 | three laboratories: 34 of 35, 22 of 23, 172 of 173 not above; 0 of 120 planted scattered changes above |
| **IAM-Deconvolver** | shares of neutrophils, monocytes, CD4 T and CD8 T cells in blood mixtures, arrays | return mixtures of known composition at their true shares | mean absolute share error above 0.03 | 0.016 on 200 mixtures from a laboratory the atlas never saw |
| **IAM-A** | healthy blood CD8 T cells, whole-genome bisulfite, read against the sample's own loose share | read healthy samples Normal (0.779-1.055) | fewer than 75 % of at least 8 read healthy samples are Normal | 7 of 8 Normal, a laboratory it had never seen |
| **IAM-Atlas v2.1** | the uses in its [commissioning note](doors/COMMISSIONING_NOTE_ATLAS_V21.md) | place your healthy cells of those types inside its range | below the bar the note states for that use | e.g. 97.8 % of 45 cortical-neuron arrays, 100 % of 53 lung-bronchus arrays inside |

A refusal is not a failure: the chain declines what it cannot read and says why. A refusal of a sample it should have read, for a wrong
reason, is a result worth reporting. Nothing in the table is fitted to your data; every reference is a frozen file whose checksum the release
check verifies, so each line is a prediction made before your samples existed.

**To report a result,** open an issue with the **Report a result** form (Issues, New issue), attach the report, the bundle and the ledger row,
and say what you knew about the samples before you ran them. Every report is answered in public, and every result that holds goes into the
record beside the claim it tests.
