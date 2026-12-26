# chain/TOOLKIT.md - the development toolkit

Modules kept beside the chain that the one button does not run by default. A module with a development flag runs only when that flag is given; the others are the libraries and build scripts those modules use. None changes a reading on the one button's path. The release check imports every module listed here in a fresh interpreter (build-time scripts are byte-compiled). What each module does is in the Chain Decoder (5_Explanatory_Supplement/IAMCell_Chain_Decoder.md).

| Module | Development flag |
|---|---|
| `chain/stage_toolkit.py` | none |
| `chain/deconv_v2.py` | `--dev-atlas-e` |
| `chain/stage_a_composition_v2.py` | `--dev-atlas-e` |
| `chain/stage_comp_methods.py` | `--dev-atlas-e` |
| `chain/stage_2c_trace_detection.py` | `--dev-trace` |
| `chain/toolkit_foreign_detection.py` | `--dev-foreign` |
| `chain/nilc_celltype_deconvolver.py` | `--dev-nilc` |
| `chain/Lineage_Splitter/lineage_splitter.py` | none |
| `chain/Runtime Matrices/Directional Panel/bidirectional_decomposition.py` | `--dev-direction` |
| `chain/stage_4_6_patient_cmb.py` | `--dev-sky` |
| `chain/Runtime Matrices/Patient_CMB/build_healpix_mapping.py` | `--dev-sky` |
| `chain/toolkit_surface_brightness.py` | `--dev-brightness` |
| `chain/sky_statistics.py` | `--dev-sky` |
| `chain/CPG_Null_Runner/cpg_null_runner.py` | `--dev-sky` |
| `chain/cmb_tools.py` | `--dev-sky` |
| `chain/serial_mode.py` | `--prior-betas`, `--prior-bundle` |
