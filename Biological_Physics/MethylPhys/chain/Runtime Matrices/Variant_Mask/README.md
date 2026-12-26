# Variant_Mask: CpGs that are common single-base variants

`variant_cpg_mask_v1.npz` (`cpg_index`): the hg19 CpG indices (the wgbstools numbering) whose C or G is a single-base variant found in at least 1 % of samples in dbSNP 151 (UCSC hg19 table `snp151Common`, class 'single', mapped once). A genetic C>T variant at a CpG reads, through bisulfite, as a lost mark on every molecule that carries it; the maintenance reading leaves these CpGs out as error sites when read with the variant-mask option, on a sample and on its healthy line alike.

Built by `build_variant_mask.py` from `snp151Common.txt.gz` (https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/) and the CpG dictionary of the repository's hg19 index release (`CpG.bed.gz`). The table's own limits apply: variants without frequency data are not in the common set, and a person's rare variants are not masked (the Locator's variant guard names those place by place).

The file holds the indices of every such CpG; its count is printed by the edit's own check when the file is read. Measured on two libraries: the CpGs at 95-100 % steady-state maintenance errors (both copies of a variant) fall by 85-94 %, the bump at 50 % (one copy) by 55-58 %, while 6 % of well-covered CpGs leave; on all 205 healthy libraries the maintenance reading's steady-state maintenance error falls 12.4 % at the median with the libraries' order kept.
