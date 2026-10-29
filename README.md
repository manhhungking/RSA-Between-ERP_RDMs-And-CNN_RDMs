# EEG–CNN representational similarity analysis

This repository contains the reproducible MATLAB/Python workflow for the Journal of Vision EEG–CNN RSA study. The active analysis uses the frozen **Canonical_Eye0p80_2026** dataset and supersedes all legacy ERP/RSA results.

Start with:

- [`JOV_RESEARCH_MASTER_HANDOFF.md`](JOV_RESEARCH_MASTER_HANDOFF.md): authoritative methods, formulas, verified numbers, figure/table sources, limitations, and manuscript claims.
- [`JOV_REPO_CLEANUP_PLAN.md`](JOV_REPO_CLEANUP_PLAN.md): repository classification, dependency map, and completed cleanup record.
- [`CANONICAL_RESULTS_REPORT.md`](RSA_Outputs/Canonical_Eye0p80_2026/CANONICAL_RESULTS_REPORT.md): frozen result summary.
- [`CANONICAL_VALIDATION.md`](RSA_Outputs/Canonical_Eye0p80_2026/CANONICAL_VALIDATION.md): numerical validation.

## Canonical scope

- EEG dataset: `EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026`.
- N=34 participants, S6–S39 including S19.
- ICLabel thresholds: Eye ≥ 0.80; Muscle ≥ 0.90.
- Four conditions: good-attended (GA), bad-attended (BA), good-distracted (GD), and bad-distracted (BD).
- Time axis: −100:4:596 ms, 175 samples.
- CNN combinations: AlexNet, ResNet18, and ResNet50 × Places365 and ImageNet.
- Convolutional layer inventories: 5/17/49.
- EEG normalization: electrode-wise z-scoring across all accepted stimulus bins per participant/time point before condition splitting.
- Missing bins: excluded using `ERP.ntrials.accepted > 0`; never inserted as zero-valued observations.
- RDM definition: `1 - Spearman correlation`; RSA uses matched strict-lower-triangle stimulus pairs.

AlexNet–ImageNet uses the stored `features_0` RDM and independently checkpoint-rebuilt `features_3/6/8/10` RDMs. The rebuilt files remain locally under `RSA_Outputs/Integrity_Audit/Full_Rebuild/` and are required inputs to a clean canonical rebuild.

## Repository layout

```text
EEG_Preprocessing/                  active EEG preprocessing and ERP plotting
Model_FineTuning/                   CNN training/extraction notebooks and audits
RSA_scripts/
  Canonical_Eye0p80/                active build, inference, validation, figures
  Integrity_Audit/                  independent numerical/provenance controls
RSA_Outputs/
  Canonical_Eye0p80_2026/           frozen canonical reports/tables/figures
  BA_Explanatory_Audit_.../         BA descriptive and sensitivity results
  JOV_Final_Analysis_Handoff/       manuscript-ready summaries
  Integrity_Audit/                  local ignored binaries and rebuilt CNN RDMs
  Archive_Legacy_PreEye0p80_.../    local checksummed legacy snapshot
Figures/
  Methodology/                      current pipeline/channel assets
  Result/                           current ERP waveform/channel-map figure
JOV_RESEARCH_MASTER_HANDOFF.md      single scientific source of truth
JOV_REPO_CLEANUP_PLAN.md            maintenance and cleanup record
```

Historical scripts, figures, notebooks, sensitivity outputs, and superseded manuscript results were removed from the active tree. They remain locally in `Archive/Historical_Analyses_PreCanonicalEye0p80/`, which is intentionally Git-ignored and is not an input to the canonical workflow.

## Software

Validated environment:

- MATLAB R2023a
- EEGLAB and ERPLAB (`pop_loaderp` required)
- Statistics and Machine Learning Toolbox
- Parallel Computing Toolbox for parallelized analyses
- Python/Jupyter with PyTorch, torchvision, NumPy, SciPy, pandas, scikit-learn, Pillow, matplotlib, seaborn, tqdm, and UMAP where applicable

No environment, raw EEG, ERPset, checkpoint, or large `.mat` cache is committed.

## Required local inputs

The scripts expect the established project layout around this repository:

1. Canonical ERPsets: `EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026/06_ERP_real_world/S6.erp` through `S39.erp`.
2. CNN RDM inventory: `Stimulus/scenes/placenet365-fine-tuned-RSA/RDM_files/<Model-Pretraining>/`.
3. AlexNet–ImageNet rebuilt deep RDMs: `RSA_Outputs/Integrity_Audit/Full_Rebuild/alexnet_imagenet_features_{3,6,8,10}_rebuilt.mat`.
4. EEGLAB/ERPLAB on the MATLAB path for ERP loading and preprocessing.

The canonical provenance files are in `RSA_Outputs/Canonical_Eye0p80_2026/provenance/`. Verify hashes before analysis.

## Reproduce the canonical RSA analysis

Run MATLAB from the repository root:

```matlab
addpath('RSA_scripts/Canonical_Eye0p80');
Build_Canonical_Eye0p80_AllSix;
Run_Canonical_Eye0p80_Inference;
Validate_Canonical_Eye0p80;
Generate_Canonical_RSA_Figures;
Generate_Canonical_Tstat_Figures;
Generate_JOV_Final_Handoff;
```

Figure export can also be isolated in a fresh MATLAB process:

```powershell
powershell -ExecutionPolicy Bypass -File RSA_scripts/Canonical_Eye0p80/Export_Canonical_Figures_Isolated.ps1
```

Do not run an expensive rebuild merely to inspect the repository. Existing frozen caches may be validated directly against `canonical_rsa_cache_hashes_sha256.csv`.

## Statistical definitions

### Point-wise inference

One-sided one-sample t tests against zero. Benjamini–Yekutieli FDR is applied across the full `layer × condition × 175-time-point` family separately for each model–pretraining combination.

### Cluster permutation

- one-sided cluster-forming threshold `t(33) > 1.692` (`p < .05`)
- minimum two adjacent time samples
- cluster mass = `sum(t)`
- 10,000 participant-level sign flips
- one sign per participant across the complete time course
- maximum positive cluster mass across layers within each condition
- seed `20260907`

### ROI inference

Canonical ROIs are 80–200 and 250–350 ms. Four condition contrasts × two ROIs form an eight-test BY family within each model–pretraining combination. The 250–400-ms N300-aligned analysis is explicitly exploratory and does not replace the canonical ROI.

### Summary metrics

- Peak RSA: mean of the four condition-specific poststimulus maxima.
- Coverage: significant positive-cluster cells from 0–596 ms divided by `4 × layers × 150`.

## Canonical outputs

Versioned, manuscript-facing outputs:

- `RSA_Outputs/Canonical_Eye0p80_2026/Tables/`
- `RSA_Outputs/Canonical_Eye0p80_2026/Figures/`
- `RSA_Outputs/Canonical_Eye0p80_2026/provenance/`
- `RSA_Outputs/JOV_Final_Analysis_Handoff/`
- `RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/`
- `Figures/Result/ERP_representative_waveforms_with_channels.{pdf,png}`

Large binary caches remain local:

- `RSA_Outputs/Canonical_Eye0p80_2026/cache/`
- `RSA_Outputs/Canonical_Eye0p80_2026/Statistics/`
- `RSA_Outputs/Integrity_Audit/`

## EEG preprocessing

See [`EEG_Preprocessing/README.md`](EEG_Preprocessing/README.md). The paper-method sequence is average-mastoid reference, 1-Hz ICA copy, ICA-weight transfer, ICLabel ocular/muscle removal, 0.1–50-Hz filtering, 250-Hz resampling, event/bin assignment, −100-to-600-ms epoching, −100-to-0-ms baseline correction, and artifact rejection.

The frozen ERP/cache hashes pass. One source-provenance limitation remains: the current `EEG_Preprocess_Step4_6_Core.m` hash differs from the source hash recorded in the frozen ERP manifest. Resolve this before claiming bitwise raw-to-ERP source reproducibility; it does not change the verified frozen canonical cache values.

## Validation and scientific interpretation

- All six caches have dimensions `34 × layers × 4 × 175`.
- Combined and individual caches agree exactly.
- Independent t-statistic and BY checks pass.
- Canonical cache SHA-256 values match the frozen manifest.
- No canonical attention, representativeness, interaction, or BA−BD ROI contrast survives correction.
- The sole corrected pretraining ROI effect is ResNet18 BA at 80–200 ms.
- Differences between significance masks are not direct condition differences.
- Peak, coverage, cluster count, and BY-cell count are descriptive summaries, not corrected architecture comparisons.

Use `JOV_RESEARCH_MASTER_HANDOFF.md` for exact values and manuscript wording.

## Git and data policy

Tracked: active source/configuration, documentation, compact canonical tables, provenance manifests, manuscript-ready figures, and the consolidated classification workbook.

Ignored: raw EEG, ERPsets, `.mat` caches, checkpoints, training histories, stimulus splits, local environments, logs, runtime files, integrity-audit binaries, and the local historical archive.

Never commit raw participant data, credentials, machine-specific paths, or unverified regenerated outputs.
