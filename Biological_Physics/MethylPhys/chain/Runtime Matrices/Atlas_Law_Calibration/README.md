# Atlas column calibration

This folder holds the calibration of each column of the sequencing atlas (Atlas_IAMCell_v3) against IAM's Law. It is a record about the reference, not an adjustment to any sample.

## The files

- `atlas_law_calibration_v3.json`: one record for each of the 73 atlas columns: the median of that column's library readings on IAM's Law, its standard uncertainty on the ln scale, the number of libraries, and whether the column is on the law. The file also records the laboratory term the readings were taken at (1).
- `atlas_law_calibration_v3_libraries.csv`: the 173 library readings the file is built from, one row per library: GEO accession (GSE186458), atlas column, reading, its standard error, the counted and expected isolated losses, and the number of held-only molecules read.
- `atlas_law_calibration_v1.json`: the calibration of the earlier atlas, kept for results made with it. The chain reads the v3 file whenever it is present.

## What the calibration does, and what it does not do

- **It never changes a reading.** The one-command run (`run_sample.py`) attaches each column's record beside every result that names that cell, after every reading has been made. No number is divided, shifted or corrected by it. The code is the block in `run_sample.py` that calls `stage_atlas_layers.column_calibration`.
- **It does not decide where a sample should read.** IAM's reference point 1 is derived from the drive of one ATP at body temperature (M = 20.94 thermal kicks). It is not fitted to any group of samples or to the atlas, and nothing in this folder can move it.
- **It reports where the reference itself sits off the law.** A column built from impure libraries, from an atypical donor, or from cells whose 5-hydroxymethylcytosine reads as methylation, reads off the law before any sample is scored. Every result that names such a cell carries the flag, so a reader can see whether an offset could come from the reference rather than the sample. 20 of the 73 columns are flagged; the JSON names each one, and five of them rest on a single library.

## How each number is measured

1. Each atlas library is read as its own cell type through the counter's exact expectation, on held-only molecules: molecules whose every call is at a CpG the cell holds, where the law applies site by site. Its reading is the counted isolated losses over the expected ones (1 on the law). The tool is `tools/atlas_heldonly_reading.py`.
2. A column's value is the median of its libraries' readings. Its standard uncertainty u on the ln scale comes from the number of libraries and the measured person-to-person width (SD_PERSON_LN_HELD = 0.04).
3. A column is flagged off the law when its median lies more than 2u from 1 on the ln scale (k = 2). The rule is fixed in the code before any reading; the planted check W_OWED_K17 tests it on simulated columns: it flags 0.0447 of on-law columns (0.0455 expected) and detects 0.984 of planted offsets (0.983 expected).

The laboratory term that enters every maintenance reading is 1. Measured on the atlas laboratory's own libraries it is 0.992 (95 % 0.975 to 1.013 across cell types), consistent with 1, so the law's value is used and the measurement is its check. No term is fitted.

## How to rebuild and check it

From the chain folder:

```python
import csv, stage_atlas_layers as L
rows = [dict(gsm=r["gsm"], cell=r["atlas_column"], reading=float(r["reading"]))
        for r in csv.DictReader(open("Runtime Matrices/Atlas_Law_Calibration/atlas_law_calibration_v3_libraries.csv"))]
rec = L.column_calibration_build(rows, out="my_calibration.json")
```

The result should equal `atlas_law_calibration_v3.json`. To measure the readings again from the raw data, read each library's molecule file (.pat, from GEO GSE186458) with `tools/atlas_heldonly_reading.py`.
