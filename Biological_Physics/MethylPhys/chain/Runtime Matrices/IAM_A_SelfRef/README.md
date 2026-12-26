# IAM_A_SelfRef: the maintenance reading's self-reference files (read by chain Stage Q2, stage_q2_selfref.py)

## Files
- selfref_line_v1.json: the measured self-reference line (153 atlas samples, 56 types; intercept and slope measured), the maintenance reading's default line.
- derived_line_v1.json: the derived line (intercept from M alone through the counter, eps0 0.04454; slope measured), read beside it on every sample.
- band_v1.json, band_v2.json: the maintenance reading's healthy bands.
- shape_reference_v1.json: the sample-shape reference (153 atlas samples, 56 types); the commissioned file and the default (SHAPE_DEFAULT = 1).
- shape_reference_v2.json: v1 plus the three atlas granulocyte libraries (edit 302); default only after its rehearsal is judged.
- build_shape_ref_v2.py: builds v2 from v1's stamped counts and the granulocyte counts (doors/data/DEV_CHAIN_Q2_01/shape_out and shape_out_v2) and writes the rehearsal.

## How each was built
Every file is written by the chain's own write_json with a chain stamp: v1 by doors/data/DEV_CHAIN_Q2_01/build_shape_ref_v1.py, v2 by build_shape_ref_v2.py in this folder.
