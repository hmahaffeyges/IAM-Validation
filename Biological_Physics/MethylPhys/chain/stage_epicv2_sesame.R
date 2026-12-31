#!/usr/bin/env Rscript
# One EPIC v2 IDAT pair -> probe,beta CSV with SeSAMe, step by step so the detection counts are recorded (2026-12-12).
# usage: Rscript stage_epicv2_sesame.R <idat prefix (without _Grn.idat[.gz])> <out.csv>
# Steps: quality mask, infer the type I channel, non-linear dye bias (linear if the non-linear step fails), pOOBAH detection (masked probes -> NA),
# noob background. Writes <out.csv>.prep (the steps used) and <out.csv>.counts (probes, quality-masked, masked after pOOBAH), the intake's
# detection fraction being 1 - (masked after pOOBAH - quality-masked) / (probes - quality-masked). Needs sesameDataCache() once.
suppressPackageStartupMessages(library(sesame))
a <- commandArgs(trailingOnly = TRUE)
s <- readIDATpair(a[1]); n0 <- nrow(s)
s <- qualityMask(s); nq <- sum(s$mask); qm <- setNames(s$mask, s$Probe_ID)
s <- inferInfiniumIChannel(s)
dye <- "dyeBiasNL"
s <- tryCatch(dyeBiasNL(s), error = function(e) { dye <<- paste0("dyeBiasL (non-linear dye bias failed: ", conditionMessage(e), ")"); dyeBiasL(s) })
s <- pOOBAH(s); np <- sum(s$mask)
s <- noob(s); b <- getBetas(s)
# Sex (the earlier arrays' rule, stage_0_intake.predict_sex, minfi getSex): median log2 total signal of the chrY probes minus that of the chrX probes,
# over the probes SeSAMe's quality mask keeps (the masked ones cross-hybridize), placed by SeSAMe's EPIC v2 manifest. SeSAMe's own inferSex has no
# EPIC v2 model in the release used ("undefined columns selected"). Checked on 8 female and 6 male EPIC v2 arrays of GSE286313: females -4.47 to -4.14,
# males -0.11 to +0.02 (all probes instead: females -1.61 to -0.85, every one past the cutoff).
sx <- tryCatch({ gr <- sesameData_getManifestGRanges("EPICv2"); ti <- totalIntensities(resetMask(s)); ti <- ti[!is.na(qm[names(ti)]) & !qm[names(ti)]]; ch <- as.character(GenomicRanges::seqnames(gr))[match(names(ti), names(gr))]
  paste(median(log2(ti[which(ch == "chrX")]), na.rm = TRUE), median(log2(ti[which(ch == "chrY")]), na.rm = TRUE), sum(ch == "chrX", na.rm = TRUE), sum(ch == "chrY", na.rm = TRUE), sep = ",") },
  error = function(e) paste0("NA (", conditionMessage(e), ")"))
writeLines(sx, paste0(a[2], ".sexint"))
writeLines(paste("qualityMask, inferInfiniumIChannel,", dye, ", pOOBAH, noob"), paste0(a[2], ".prep"))
writeLines(c("probes,quality_masked,masked_after_poobah", paste(n0, nq, np, sep = ",")), paste0(a[2], ".counts"))
write.csv(data.frame(probe = names(b), beta = as.numeric(b)), a[2], row.names = FALSE)
