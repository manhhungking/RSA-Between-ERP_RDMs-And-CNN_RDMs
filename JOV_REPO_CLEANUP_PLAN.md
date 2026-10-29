# JOV repository cleanup plan

**Status:** REMOVE and active-tree ARCHIVE phases completed on 2026-10-29. KEEP files and canonical local inputs were preserved.
**Audited state:** branch `master`, commit `69e3e8960d1610c868c06bd8d523e787487a5bb7`.

## 1. Classification summary

The inventory covers every non-`.git` file currently present plus these two new reports. Categories are mutually exclusive by intended action.
Directory entries below are exhaustive file-level rules: every file recursively contained in a named directory receives that category unless a stated exception is listed. This avoids a 720-row repetition for `scenes_split` while still assigning every individual file a single action.

| Category | Files | Approx. size | Meaning |
|---|---:|---:|---|
| KEEP | 185 | 92.02 MB | Active code, canonical small outputs, final figures/tables, provenance, and documentation |
| ARCHIVE | 204 moved + 184 retained local | 394.14 MB | Historical material removed from the active Git tree; canonical-required/local legacy material retained at stable paths |
| REMOVE | 83 removed | 92.41 MB removed | Runtime files or exact duplicates with a verified retained copy |
| GITIGNORE | 742 | 1,336.61 MB | Required/reproducible large local inputs and binary outputs that should remain local |

The large VGG files and 720-image split dominate GITIGNORE size. Canonical binary caches remain locally essential despite being ignored.

## 2. KEEP — canonical and active

### Repository control and authoritative documentation (5 files)

- `.gitattributes`
- `.gitignore`
- `README.md`
- `JOV_RESEARCH_MASTER_HANDOFF.md`
- `JOV_REPO_CLEANUP_PLAN.md`

### EEG active pipeline (11 files)

- `EEG_Preprocessing/channel_locations.txt`
- `EEG_Preprocessing/Code_Preprocess_EEG_data_Step0_Prepare_For_ICA.m`
- `EEG_Preprocessing/Code_Preprocess_EEG_data_Step1-2.m`
- `EEG_Preprocessing/Code_Preprocess_EEG_data_Step3.m`
- `EEG_Preprocessing/Code_Preprocess_EEG_data_Step4-6.m`
- `EEG_Preprocessing/EEG_Preprocessing_Config.m`
- `EEG_Preprocessing/EEG_Preprocess_Step1_2_Core.m`
- `EEG_Preprocessing/EEG_Preprocess_Step3_Core.m`
- `EEG_Preprocessing/EEG_Preprocess_Step4_6_Core.m`
- `EEG_Preprocessing/plot_erp_midline_waveforms.m`
- `EEG_Preprocessing/README.md`

Safety condition: do not alter or archive these until the Step 4–6 source-manifest mismatch is resolved. The existing uncommitted change to `Code_Preprocess_EEG_data_Step1-2.m` belongs to ongoing work and must not be discarded.

### CNN/model code and compact classification output (17 files)

Keep all 16 non-binary files at `Model_FineTuning/*` (the model notebooks, `analyze_test_misclassifications.py`, `convert_saved_rsms_to_rdms.py`, and `standardize_preprocessing.py`) plus:

- `Model_FineTuning/Classification_Error_Analysis/test_misclassifications_all_models.xlsx`

The notebooks are large but unique extraction/training provenance; archive only after equivalent script-based pipelines exist.

### Active RSA code (50 files)

- `RSA_scripts/README.md`
- all 14 files under `RSA_scripts/Canonical_Eye0p80/`
- all 35 non-bytecode files under `RSA_scripts/Integrity_Audit/`

These scripts contain the canonical build/inference/validation path and the independent controls supporting it.

### Canonical and final output documents (87 files)

- 46 small/versionable files under `RSA_Outputs/Canonical_Eye0p80_2026/`: two Markdown reports, 30 figures, four provenance files, and ten CSV tables.
- all 22 files under `RSA_Outputs/JOV_Final_Analysis_Handoff/`.
- 19 non-MAT files under `RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/`.

The final-audit CSVs are currently caught by global `*.csv`. Before a future commit, add narrowly scoped exceptions for the JOV and BA `Tables/*.csv`; do not broadly unignore all CSV files.

### Figures (15 files)

- all 13 files under `Figures/Methodology/`.
- `Figures/Result/ERP_representative_waveforms_with_channels.pdf`
- `Figures/Result/ERP_representative_waveforms_with_channels.png`

These are the current methodology/ERP assets. The current ERP figure is the version using the verified 26-electrode map.

## 3. ARCHIVE — retain scientifically, remove from active paths later

Destination root: `Archive/Historical_Analyses_PreCanonicalEye0p80/`. Relative paths were preserved. The local archive contains 204 source files (106,951,174 bytes) plus `archive_manifest_sha256.csv`; manifest SHA-256 at creation was `30DAC8CB073D408C442A714322547B51DF9956265AA0975DBBC96E3C9A33ABE3`.

### Existing verified archive and historical outputs (276 files)

| Source | Files | Proposed destination | Reason |
|---|---:|---|---|
| `RSA_Outputs/Archive_Legacy_PreEye0p80_20261029/` | 79 | Kept in place, ignored | Existing verified legacy snapshot |
| `RSA_Outputs/Integrity_Audit/` | 105 | Kept in place, ignored | Contains four rebuilt AlexNet–ImageNet RDM inputs required by the canonical builder |
| `RSA_Outputs/legacy/` | 37 | `Archive/.../RSA_Outputs/legacy/` | Outputs of retained legacy code |
| `RSA_Outputs/Sensitivity_Rebuilt_ERP/` | 24 | `Archive/.../RSA_Outputs/Sensitivity_Rebuilt_ERP/` | Source of historical comparisons, not canonical |
| `RSA_Outputs/DeltaRSA/` | 17 | `Archive/.../RSA_Outputs/DeltaRSA/` | Superseded delta figures/tables |
| `RSA_Outputs/Condition_ROI/` | 10 | `Archive/.../RSA_Outputs/Condition_ROI/` | Superseded ROI pipeline outputs |
| `RSA_Outputs/Canonical_Manuscript_Results/` | 4 | `Archive/.../RSA_Outputs/Canonical_Manuscript_Results/` | Pre-Eye0.80 values; misleading active name |

The existing 79-file archive is ignored by Git; its checksum manifest remains versioned as canonical provenance. The other historical output rows were moved beneath the new archive root.

### Historical RSA code (47 files)

- all files in `RSA_scripts/AlexNet-ImageNet/`, `AlexNet-Places365/`, `ResNet18-ImageNet/`, `ResNet18-Places365/`, `ResNet50-ImageNet/`, and `ResNet50-Places365/` (12 files).
- `RSA_scripts/legacy/` (14).
- `RSA_scripts/Condition_ROI/` (4).
- `RSA_scripts/Delta_RSA/` (4).
- `RSA_scripts/Searchlight/` (3).
- five non-`test_GPU.m` files in `RSA_scripts/utilities/`.
- `Notebooks/FDR/` (2).
- `docs/statistics/` (3).

Reason: these scripts document historical methods but are not dependencies of `Canonical_Eye0p80`. Add an `ARCHIVE_README.md` explaining that they must not generate manuscript numbers.

### Historical figures/reports (65 files)

- `RSA_Difference_Significant/` (24): legacy delta figures.
- `Figures/Searchlight/` (28): unique searchlight analysis, outside the canonical time-resolved pipeline.
- six older ERP figure files in `Figures/Result/`: the `ERP_midline_*` and `ERP_representative8_*` PDF/PNG pairs.
- `IEEE_Access_EEG_CNN_corresponding.pdf` (1): previous manuscript/reference artifact.
- six EEG audit files: `Audit_Continuous_Stages.m`, `Audit_Event_Identity.m`, `Audit_Filter_Provenance.m`, `Compare_Rebuilt_and_Raw_ERPsets.m`, `ERP_Reconstruction_Audit_Report.md`, and `Identify_Removed_ICA_Components.m`.

The group totals above sum to the 388-file ARCHIVE classification. Some groups are already local archives; “archive” does not mean delete.

## 4. REMOVE — completed 2026-10-29

### Hash-verified duplicate outputs (48 files)

- `RSA_Outputs/cache/` (12).
- the six active standalone output directories `RSA_Outputs/{AlexNet-ImageNet,AlexNet-Places365,ResNet18-ImageNet,ResNet18-Places365,ResNet50-ImageNet,ResNet50-Places365}/` (36).

Every one of these 48 files was confirmed to have an exact SHA-256/size match in `RSA_Outputs/Archive_Legacy_PreEye0p80_20261029/` immediately before removal. The 79-file, 98.77-MB archive remains present.

### Disposable runtime files (35 files)

- `RSA_Outputs/matlab_jobs/` (22).
- all `__pycache__/` and `.pyc` files under `Model_FineTuning/` and `RSA_scripts/Integrity_Audit/` (12).
- `RSA_scripts/utilities/test_GPU.m` (1), a machine smoke test with no scientific dependency.

These files are regenerable and have no result provenance role. Total removed: 83 files. Post-removal validation found no remaining REMOVE root, Python bytecode, or `test_GPU.m`; all seven canonical RSA cache hashes still match the frozen manifest.

## 5. GITIGNORE — retain locally, do not commit

### Large model/stimulus inputs (724 files)

- `Model_FineTuning/scenes_split/` (720 image files, ~189 MB).
- `Model_FineTuning/best_model_VGG16_Imagenet.keras`.
- `Model_FineTuning/best_model_VGG16_Places365.keras`.
- `Model_FineTuning/training_history_VGG16_Imagenet.pkl`.
- `Model_FineTuning/training_history_VGG16_Places365.pkl`.

The current `.gitignore` already covers the four VGG binaries but should explicitly cover `Model_FineTuning/scenes_split/`. Preserve a source/checksum manifest before any external relocation.

### Canonical/audit binary results (18 files)

- `RSA_Outputs/Canonical_Eye0p80_2026/cache/` (7 `.mat` files).
- `RSA_Outputs/Canonical_Eye0p80_2026/Statistics/` (10 `.mat` files).
- `RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/BA_explanatory_audit_results.mat` (1).

These are required local scientific artifacts, not disposable files. Their hashes/provenance and the scripts that rebuild them must be versioned. Total GITIGNORE: 742 files.

Retain the existing rules for ERP/SET data, checkpoints, MATLAB/Jupyter runtime files, logs, and machine-specific artifacts. Never ignore Markdown provenance or small canonical tables.

## 6. Dependency map and deletion safety

```text
raw EEG (external/local ignored)
  -> EEG_Preprocessing active scripts + config
  -> frozen ERPsets (external/local ignored; SHA manifest versioned)
  -> Build_Canonical_Eye0p80_AllSix.m
       + validated CNN RDM inventory
  -> Canonical_Eye0p80_2026/cache (ignored, hashed)
  -> Run_Canonical_Eye0p80_Inference.m
  -> Canonical_Eye0p80_2026/Statistics (ignored, reproducible)
  -> canonical Tables/Figures + JOV/BA handoff outputs
```

Required safety checks before cleanup:

1. Save `git status --short` and do not overwrite unrelated/user changes.
2. Generate one SHA-256 inventory for every ARCHIVE and REMOVE candidate.
3. Search active code with `rg` for every source path proposed for removal.
4. Re-run `Validate_Canonical_Eye0p80.m` before and after cleanup; require identical canonical table hashes.
5. Confirm all seven cache and 34 ERP hashes against their manifests.
6. Resolve or document the Step 4–6 core source mismatch before declaring full reproducibility.
7. Test the canonical build in dry-run/input-validation mode. Do not trigger an expensive rebuild merely to test paths.
8. Ensure raw EEG, frozen ERPsets, CNN RDMs/checkpoints, canonical binaries, and unique audit results exist in at least two verified locations before moving anything.
9. Review staged files for raw data, credentials, machine paths, and binaries before any future commit.

## 7. Proposed cleaned structure

```text
EEG_Preprocessing/                 active EEG pipeline
Model_FineTuning/                  model/extraction code; large inputs local
RSA_scripts/
  Canonical_Eye0p80/               only active canonical analysis
  Integrity_Audit/                 retained reproducibility controls
RSA_Outputs/
  Canonical_Eye0p80_2026/          frozen canonical reports/tables/figures
  JOV_Final_Analysis_Handoff/      manuscript consolidation
  BA_Explanatory_Audit_.../        BA evidence and sensitivity
Figures/                           current manuscript assets
Archive/                           checksummed historical code/results
JOV_RESEARCH_MASTER_HANDOFF.md     source of truth
JOV_REPO_CLEANUP_PLAN.md           maintenance plan
```

## 8. Remaining maintenance steps

1. Resolve the frozen source-manifest discrepancy.
2. Keep the narrowly scoped `.gitignore` rules for `scenes_split/`, audit binaries, archive content, and final handoff CSV exceptions.
3. Revalidate the local archive manifest after any future archive change.
4. Run canonical validation and path/reference searches after structural changes.
5. Review the complete diff before each commit/push.

The REMOVE and active-tree ARCHIVE phases were explicitly authorized and are complete. Further destructive cleanup requires a separate instruction.
