# ENCODE Blacklist v2, hg19

hg19-blacklist.v2.bed.gz: 834 regions (275.0 Mb; 'High Signal Region' 269.8 Mb, 'Low Mappability' 5.2 Mb) where short reads pile up or cannot be placed uniquely, whatever the assay. Source: Amemiya HM, Kundaje A, Boyle AP. The ENCODE Blacklist: Identification of Problematic Regions of the Genome. Sci Rep 9, 9354 (2019), doi:10.1038/s41598-019-45839-z; file lists/hg19-blacklist.v2.bed.gz of github.com/Boyle-Lab/Blacklist (sha256 1a4ba636f791936ab8952cb068f496ccbd55ec4753539547c5d3d055ed00642a).

Read by stage_atlas_layers.mask_index: every atlas CpG inside a region takes set-aside bit 64 and leaves every per-CpG law reading (the Information Sphere, the Locator, the Globe, entropy, the unmethylated side, each cell's score), like chrX, chrY, chrM and the allelic candidates. Identification by address reads before the set-aside. On the first real plasma read without it, 17 of the 20 strongest flagged places sat in these regions.
