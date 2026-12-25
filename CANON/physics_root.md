# Physical Metrology of the Methylome: what this work claims, and why the chain works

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
ATP's free energy at body temperature, M = {{canon:M_cell:.2f}} k_B T, sets the floor, 1/(1+e^M): the least error one coin can buy, the most
faithful record; no reading falls below it. The slow-write rule at x = 2M sets the healthy hold: {{canon:odds_restore:.2f}} restores per loss,
{{canon:E_hold_candidate:.3f}} k_B T per held mark, a share φ = E_hold/M = {{canon:phi_candidate:.4f}} of each ATP (its compact form ln M/M = 0.1453 is about 0.8 % lower) (measured
{{canon:phi:.4f}}), and a held error of {{canon:eps0_candidate:.5f}} per site before the eraser (healthy pool measured
{{canon:eps_healthy_pool:.4f}}). That held error is derived from M alone, before the cell's eraser acts. A blind test in a second laboratory, read with a measured eraser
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
cells at {{canon:lab_reading_atlas:.2f}} times the law's held error and a second laboratory at {{canon:lab_reading_second_lo:.2f}} to {{canon:lab_reading_second_hi:.2f}} times. That difference is the laboratories', not the cells':
the law's level is the same for every healthy person; donors' disease status does not move it ({{canon:lab_donor_free:.3f}} against {{canon:lab_donor_patient:.3f}}), nor does age;
four cell types of one donor in the second laboratory shift together ({{canon:lab_shift_one_donor:.1f}} %); and at matched types the held error is equal
({{canon:lab_matched_held_lo:.2f}}-{{canon:lab_matched_held_hi:.2f}}), the shift sitting in the loose share each laboratory reads. One term per laboratory corrects it; which step inside the
atlas laboratory produces it is open. Both lines are printed on every sample until one healthy band is shown to serve every cell type. The healthy spread is measured from healthy people. That the methyl mark is a record the law prices
is an identification of IAM, not yet a derivation. Most tissue references in the public sequencing atlas come from patients' organs;
blood comes from healthy donors. The plasma route, and with it a reading from one blood draw, is not yet signed off.

**Why the chain works.** Every reading this chain makes rests on one physical fact. A methyl mark on DNA is a stored record, and keeping a
record against heat costs energy. Landauer's principle sets the least energy that can hold one bit against thermal noise. IAM's Law is
that this price governs every physical record: a qubit, a transistor, the large-scale structure of the universe, and a methyl mark. Two
consequences make the instruments possible.

1. **The scale is derived, not learned.** The floor, the healthy hold and the full surface above follow from M. Counting single DNA
   molecules in 56 healthy human cell types, the energy that holds a methyl mark is {{canon:E_hold_meth:.2f}} k_B T, about
   {{canon:phi:.3f}} of the ATP the cell pays to keep each site, against {{canon:E_hold_candidate:.3f}} k_B T and
   {{canon:phi_candidate:.4f}} derived. The restore odds behind that share follow the same rule as a slowly ramped write; restored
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
