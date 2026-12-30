#!/usr/bin/env Rscript
# One EPIC v2 IDAT pair -> probe,beta CSV with SeSAMe, step by step so the detection counts are recorded (2026-12-12).
# usage: Rscript stage_epicv2_sesame.R <idat prefix (without _Grn.idat[.gz])> <out.csv>
# Steps: quality mask, infer the type I channel, non-linear dye bias (linear if the non-linear step fails), pOOBAH detection (masked probes -> NA),
# noob background. Writes <out.csv>.prep (the steps used) and <out.csv>.counts (probes, quality-masked, masked after pOOBAH), the intake's
# detection fraction being 1 - (masked after pOOBAH - quality-masked) / (probes - quality-masked). Needs sesameDataCache() once.
suppressPackageStartupMessages(library(sesame))
a <- commandArgs(trailingOnly = TRUE)
s <- readIDATpair(a[1]); n0 <- nrow(s)
s <- qualityMask(s); nq <- sum(s$mask)
s <- inferInfiniumIChannel(s)
dye <- "dyeBiasNL"
s <- tryCatch(dyeBiasNL(s), error = function(e) { dye <<- paste0("dyeBiasL (non-linear dye bias failed: ", conditionMessage(e), ")"); dyeBiasL(s) })
s <- pOOBAH(s); np <- sum(s$mask)
s <- noob(s); b <- getBetas(s)
sx <- tryCatch(as.character(inferSex(s)), error = function(e) paste0("NA (", conditionMessage(e), ")"))   # ROUTE-PRINT 2026-12-30: the sex from the array's own X and Y probes
writeLines(sx, paste0(a[2], ".sex"))
writeLines(paste("qualityMask, inferInfiniumIChannel,", dye, ", pOOBAH, noob"), paste0(a[2], ".prep"))
writeLines(c("probes,quality_masked,masked_after_poobah", paste(n0, nq, np, sep = ",")), paste0(a[2], ".counts"))
write.csv(data.frame(probe = names(b), beta = as.numeric(b)), a[2], row.names = FALSE)
