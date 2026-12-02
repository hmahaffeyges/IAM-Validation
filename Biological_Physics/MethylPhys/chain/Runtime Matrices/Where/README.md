# Where: the positions reference (v1)

Built by `build_where_ref.py` from public files (UCSC hg19 sequence, cpgIslandExt, refGene) and the chain's sequencing key and Law Sphere units. `where_units_v1.parquet`: every Law Sphere unit (islands, then 50-CpG blocks) with chromosome, hg19 start and end, CpG count, array probe count (0 = arrays blind), the UCSC CpG island, the nearest gene by transcription start and the signed distance to it. `where_regions_v1.parquet`: the same for every Sequencing Globe region (1,000 consecutive CpG indexes). `where_ref_v1.json`: sizes, sources and the key check (all 813,951 array probes on their recorded chromosome and position).

Sources: UCSC Genome Browser hg19 (Kent et al. 2002, Genome Res. 12:996-1006); the CpG index numbering of wgbstools (Loyfer et al. 2023, Nature 613:355-364).

## The Locator's gene relation (v2)

Built by `build_where_genes_v2.py` from v1 and public UCSC hg19 files (refGene, knownGene with kgXref, cpgIslandExt). `where_units_v2.parquet` and `where_regions_v2.parquet` add to every place: the genes whose promoter it lies in (transcription start +/- 2 kb), the genes whose body it lies in, the nearest gene and signed distance, the relation (promoter, gene body, intergenic), each from NCBI RefSeq and from UCSC known genes, and the CpG-island context (island; shore, within 2 kb; shelf, 2-4 kb; open sea). The definitions follow Koldobskiy et al. 2021 (Nature Biomedical Engineering, Methods), so gene lists compare directly with that study's. `where_ref_v2.json`: definitions, sources and counts, and the check that v1's nearest gene agrees at every place.

Sources: UCSC Genome Browser hg19 (Kent et al. 2002, Genome Res. 12:996-1006); NCBI RefSeq (O'Leary et al. 2016, Nucleic Acids Res. 44:D733-D745); UCSC known genes (Hsu et al. 2006, Bioinformatics 22:1036-1046).

## The healthy reference and measured null (edit 259)

`where_rates_v1_part1.npz` to `where_rates_v1_part3.npz`: each Law Sphere unit's healthy relative rate on the loss side (held errors) and the gain side (stray marks), for 57 cell types over 237,850 units, split by groups of 19 cell types (every part holds every unit) so each file stays under the repository's upload limit. `where_null_v1.json`: the measured null, in bins of expected count, from 156 healthy atlas libraries, each read against the reference built without it (leave one out): each bin's variance inflation and upper-tail quantiles.

Built by `build_where_null.py build` (then `split`) from the per-unit counts the one button writes with `--law-counts-out` for each healthy GSE186458 library (Loyfer et al. 2023; molecule files: Zenodo 10.5281/zenodo.24518180). Read by `stage_where.py`, which the one button runs after the Law Sphere.

| File | SHA-256 |
|---|---|
| where_rates_v1_part1.npz | c0bd371ea48e580e59a8b02c1ad0e073b55f07b00c1167b794609366445c3fc3 |
| where_rates_v1_part2.npz | c17c72f081037781d97ea54283f61cda472dd8ae1eb561358dadc4df9485ddd9 |
| where_rates_v1_part3.npz | 1157d17af0b1afb1d7d35e098be50094ac8ca7c4588ae8efe042277dea7f91b8 |
| where_null_v1.json | 1059ff2fbed78b37ca52b250176f67f65e03873de7a049abb4eee4e5b3b484a1 |


## Reference v2 over every unit (edit 275)

`where_rates_v2_part1.npz` to `where_rates_v2_part3.npz` and `where_null_v2.json` replace the v1 files in the Locator. They cover every Law Sphere unit (592,067 units: each CpG island and each block of 50 CpGs between islands, over the 28,217,448 hg19 CpGs), built from the 156 healthy Sequencing Atlas input libraries (GSE186458) recounted on every unit with the chain's own counter (`doors/data/DEV_WHERE_01/recount_units.py`), by the same builder as v1 (`build_where_null.py`), rates split by groups of about 8 cell types into eight files (every part holds every unit; eight so each file stays under the repository's upload limit). v1 read only the 237,850 units whose level differs between cell types (the Law Sphere's units), so places alike in every healthy type, such as islands every healthy cell keeps unmethylated, were not read. On the units both share, the v2 rates correlate with v1 at 0.9999 (loss side) and 0.999 (gain side); they sit higher by a constant factor (about 1.05 and 1.55) because each library's own rate is now taken over every unit, which cancels in the reading (the sample's rate is taken over the same units). The v1 files stay for comparison.

## Region sets for instruments that read regions (edit 296)

`where_sets_v3.npz`: the region sets of 'where it changed' for instruments that read regions, built by `build_where_groups.py sets` from frozen files on main: copy-timing domains (runs of consecutive Law Sphere units of one replication-timing third on one chromosome, for the default thirds and the blood, endothelial and epithelial lines), epiTOC2 clock sites (the units holding each clock CpG and 25 CpGs either side; Teschendorff 2020) and CpG islands. `where_groups_null_v5.json`: their measured healthy null, built by `build_where_groups.py null` leave-one-out from the 156 healthy atlas libraries' counts on every unit: each library's counts against its own cell type's rate built without it, summed per group, the variance inflation phi per bin of expected count, per family, set and side. Read by `stage_where_groups.py` beside the Locator.

Edit 297: `where_sets_v3.npz` adds `islands_meter_runs` (the islands meter's own islands, the island sites every healthy type keeps unmarked, in runs of 100 consecutive islands along one chromosome). `where_groups_null_v5.json` gives each group of the domain and run sets its own healthy spread (`group_phi`: the variance of its leave-one-out healthy z over the 156 atlas libraries, floored at 1), built by `build_where_groups.py null`; single islands keep the spread by bin of expected count; sets that are the same groups in every family are stored once under `default`.

## Coupling and run lengths by window (edit 300)

`where_shape_ref_v1.part1` and `.part2` (joined: an .npz, fingerprint 715f73bd74f012aeade1167e8c45b8d56e2ba6cc2321b5e594b451a502b8b04e): for each of the 57 healthy cell types and each window of 2,000 and of 10,000 consecutive Law Sphere units along one chromosome, the ratio of observed to independent-placement expected adjacent loss pairs (coupling) and runs of 2 or more losses (run lengths) on held molecules, and each window's own healthy spread (variance of its leave-one-out z over the 156 healthy atlas libraries, floored at 1); stored to 0.001 as uint16 (65535: none). Built by `build_where_shape.py` from per-unit shape counts of the 156 libraries. Read by `stage_where_shape.py` (bundle block `where_shape`).

## where_rules_v1.json (edit 319)

Each where reader's healthy allowance of chance calls, measured on 34 independent healthy libraries (31 never-used GSE186458, GSM5652214, three cord blood donors; held-out pass 11): the pooled 95th percentile, and per cell type the larger of the type maximum and that percentile where at least 3 libraries of the type exist (findings F379, F381).

Edit 321: `where_sets_v3.npz` adds `domains_runs` (the territories' loosely held domains, the sites every healthy type keeps mostly marked but loosely, on the loss side in runs of 100 consecutive units along one chromosome); `where_groups_null_v5.json` adds its own healthy spread per run (the other sets' entries unchanged); `where_rules_v1.json` adds its healthy chance allowance (finding F385).
