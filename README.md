# RSA-Between-ERP_RSMs-And-Places365CNN-Activations

This repository contains the analysis workflow used in the IEEE Access paper:

**“Correspondences Between EEG Responses and CNN Layers in Visual Scene Perception: Effects of Attention and Representativeness”**

Main paper file in this repo: [IEEE_Access_EEG_CNN_corresponding.pdf](IEEE_Access_EEG_CNN_corresponding.pdf)

## Canonical analysis (Eye = 0.80, frozen 2026-10-29)

The current reproducible source of truth is the external ERP dataset
`EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026` (S6-S39, N=34), using
ICLabel Eye >= 0.80 and Muscle >= 0.90. The legacy ERP/RSA analysis is retained
only for sensitivity comparisons and must not be reported as if it came from
the new pipeline.

Run the canonical workflow in this order from MATLAB R2023a:

1. `RSA_scripts/Canonical_Eye0p80/Build_Canonical_Eye0p80_AllSix.m`
2. `RSA_scripts/Canonical_Eye0p80/Run_Canonical_Eye0p80_Inference.m`
3. `RSA_scripts/Canonical_Eye0p80/Validate_Canonical_Eye0p80.m`
4. `RSA_scripts/Canonical_Eye0p80/Export_Canonical_Figures_Isolated.ps1`

Figure exports are deliberately isolated from inference because repeated
`exportgraphics` calls can trigger a Windows MATLAB heap failure on this
workstation. A rendering failure therefore cannot invalidate or truncate the
statistical tables.

Then run `Freeze_Canonical_EEG_Provenance.ps1` to refresh SHA-256 manifests.
Large ERPsets, RSA caches, and the verified legacy archive remain local and
are Git-ignored. Small tables, figures, validation reports, configuration, and
provenance manifests are versioned under
`RSA_Outputs/Canonical_Eye0p80_2026/`.

Canonical invariants enforced by the scripts are: participant IDs S6-S39
including S19; time axis -100:4:596 ms; four bin ranges 1-360, 721-1080,
361-720, and 1081-1440 for good-attended, bad-attended, good-distracted, and
bad-distracted respectively; accepted bins defined by
`ERP.ntrials.accepted > 0`; electrode-wise z-scoring across all accepted bins
before condition splitting; and convolutional layer inventories 5/17/49.

For AlexNet-ImageNet, `features_0` uses the stored RDM, while
`features_3/6/8/10` use the independently checkpoint-rebuilt RDMs documented
by the integrity audit. See
[`CANONICAL_RESULTS_REPORT.md`](RSA_Outputs/Canonical_Eye0p80_2026/CANONICAL_RESULTS_REPORT.md)
and [`CANONICAL_VALIDATION.md`](RSA_Outputs/Canonical_Eye0p80_2026/CANONICAL_VALIDATION.md).

---

## 1) What this project does

This project compares representational structure in:

1. **EEG/ERP data** (human brain responses), and
2. **CNN layer activations** (computational model responses)

using **Representational Similarity Analysis (RSA)** over time.

The analysis is performed separately for four conditions:

- good attended
- bad attended
- good distracted
- bad distracted

and across multiple CNN architectures and pretraining types:

- AlexNet (Places365 vs ImageNet)
- ResNet18 (Places365 vs ImageNet)
- ResNet50 (Places365 vs ImageNet)

---

## 2) Paper-level workflow (conceptual)

From the paper and code, the end-to-end methodology is:

1. Prepare ERP data per participant.
2. Fine-tune CNNs on the 6-class scene dataset.
3. Extract per-layer CNN embeddings for all 720 images.
4. Build CNN RDMs as `1 - Spearman similarity` and save layer-wise `.mat` files.
5. For each ERP timepoint (−100 to 596 ms, 4 ms step), build an ERP RDM as `1 - Spearman correlation`.
6. For each condition and layer, correlate ERP RDM vs CNN RDM (Spearman) at participant level.
7. Run group statistics across participants:
  - point-wise one-sample t-test + FDR correction
  - cluster-based permutation test (time-only clusters, 10,000 permutations)
8. Compare Places365 vs ImageNet using Delta RSA analysis.

Pipeline figure: [Figures/Methodology/Pipeline.png](Figures/Methodology/Pipeline.png)

---

## 3) Repository structure (current)

```text
.
├── IEEE_Access_EEG_CNN_corresponding.pdf
├── README.md
├── Figures/
│   ├── Methodology/
│   ├── Result/             # ERP waveform figures
│   └── Searchlight/        # cluster heatmaps and summary boxplots
├── EEG_Preprocessing/
│   ├── Code_Preprocess_EEG_data_Step1-2.m
│   ├── Code_Preprocess_EEG_data_Step3.m
│   └── plot_erp_midline_waveforms.m
├── Model_FineTuning/
│   ├── AlexNet-ImageNet.ipynb
│   ├── AlexNet-Places365.ipynb
│   ├── ResNet18-ImageNet.ipynb
│   ├── ResNet18-Places365.ipynb
│   ├── ResNet50-ImageNet.ipynb
│   ├── ResNet50-Places365.ipynb
│   ├── Classification_Error_Analysis/
│   │   └── misclassified_images_by_model.xlsx # consolidated reader-facing audit
│   ├── analyze_test_misclassifications.py
│   ├── standardize_preprocessing.py
│   └── ... (other architecture notebooks)
├── RSA_scripts/
│   ├── AlexNet-ImageNet/
│   ├── AlexNet-Places365/
│   ├── ResNet18-ImageNet/
│   ├── ResNet18-Places365/
│   ├── ResNet50-ImageNet/
│   ├── ResNet50-Places365/
│   ├── Delta_RSA/          # Delta-RSA and canonical manuscript summaries
│   ├── Searchlight/        # participant RSM and cluster-level RSA scripts
│   ├── utilities/          # validation/import helper scripts
│   └── legacy/             # retained older variants, not the primary pipeline
├── Notebooks/
│   └── FDR/                # archived exploratory FDR notebooks
├── docs/
│   └── statistics/         # cluster/permutation method notes
├── RSA_Outputs/
│   ├── AlexNet-ImageNet/
│   ├── AlexNet-Places365/
│   ├── ResNet18-ImageNet/
│   ├── ResNet18-Places365/
│   ├── ResNet50-ImageNet/
│   ├── ResNet50-Places365/
│   ├── Canonical_Manuscript_Results/ # sole source for reported RSA values
│   ├── DeltaRSA/
│   ├── Searchlight/        # large participant outputs kept locally
│   ├── legacy/             # archived outputs from legacy scripts, local only
│   └── cache/              # local MAT caches (ignored by Git)
└── RSA_Difference_Significant/
   ├── AlexNet/
   ├── ResNet18/
   └── ResNet50/
```

---

## 4) Data and software prerequisites

## 4.1 Required data (not fully tracked in Git)

You need the following local datasets/files:

1. **ERP files** for participants 6–39, named like `S6.erp ... S39.erp`
2. **720 stimulus images** in naming format used by notebooks (`1a.jpg ... 360a.jpg, 1b.jpg ... 360b.jpg`)
3. **CNN RDM directories** generated by notebooks (layer `.mat` files)

Important: `.erp`, `.mat`, model weights (`.pth.tar`/`.keras`), training-history
pickles, and reproducible `.csv` exports are ignored by [`.gitignore`](.gitignore).
The six essential `RSA_timecourse_data_cache_*_rdm.mat` files are kept locally
under `RSA_Outputs/cache/` but are excluded from Git because of their size.
Participant-level searchlight RSMs and per-layer figures are likewise retained
locally under `RSA_Outputs/Searchlight/`; compact manuscript figures, text/JSON
summaries, and the consolidated misclassification `.xlsx` workbook are versioned.

## 4.2 MATLAB requirements

- MATLAB
- EEGLAB
- ERPLAB (`pop_loaderp` must be available)
- Parallel Computing Toolbox (optional but used by scripts)

## 4.3 Python requirements (for notebooks)

- Python + Jupyter
- PyTorch / torchvision
- numpy, scipy, pandas, scikit-learn, matplotlib, seaborn, tqdm, pillow
- torchinfo (for model summary)

---

## 5) Step-by-step: run the full workflow

This section is intentionally detailed.

### Step 0 — Decide your model + pretraining pair

Take turn select each of:

- AlexNet-Places365
- AlexNet-ImageNet
- ResNet18-Places365
- ResNet18-ImageNet
- ResNet50-Places365
- ResNet50-ImageNet

You will run:

1. the corresponding notebook in [Model_FineTuning](Model_FineTuning)
2. the corresponding MATLAB scripts in [RSA_scripts](RSA_scripts)

---

### Step 1 — Preprocess EEG dataset

Before any RSA, preprocess EEG to ERP and export participant ERP files.

Core preprocessing stages (from experiment pipeline):

1. Eye blink / saccade artifact removal.
2. Band-pass filtering.
3. Event relabeling.
4. Bin assignment.
5. Epoch extraction.
6. Bad-epoch/artifact rejection.
7. ERP averaging.

Expected output for RSA scripts:

- ERP files for participants 6–39, named `S6.erp ... S39.erp`
- Bin mapping compatible with 4 conditions used in MATLAB scripts.

Main formulas used in preprocessing/normalization:

- Channel-wise z-score (if enabled in scripts):
  $$z = \frac{x - \mu}{\sigma}$$
- ERP timepoint matrix (channels × trials/bins) is converted to an ERP RDM:
  $$\mathrm{RDM}^{ERP}_{ij}(t) = 1 - \rho_S\big(\mathbf{e}_i(t),\mathbf{e}_j(t)\big)$$
  with the diagonal set explicitly to zero.

---

### Step 2 — Fine-tune model and create CNN layer RDMs (Notebook)

Example notebook: [Model_FineTuning/ResNet50-Places365.ipynb](Model_FineTuning/ResNet50-Places365.ipynb)

The model notebooks follow this structure:

1. **Load pretrained backbone** (Places365/ImageNet version).
2. **Replace classifier head** to 6 classes.
3. **Compute dataset normalization statistics** (mean/std).
4. **Build stratified split** (80/10/10 train/val/test) and save split indices (`dataset_split_indices.pkl`).
5. **Train with early stopping** and save best checkpoint (`*.pth.tar`).
6. **Evaluate** (accuracy, precision, recall, F1, confusion matrix).
7. **Extract layer activations** for all 720 images using forward hooks.
8. **Compute an RDM for each layer** as one minus the Spearman correlation matrix.
9. **Save per-layer RDMs to `.mat` files** in `RDM_files/<Model-Dataset>/`.

The six primary AlexNet/ResNet18/ResNet50 notebooks and the two VGG16 notebooks
use the same deterministic
input preprocessing for fine-tuning, validation/test evaluation, and activation
extraction: conversion to RGB, resize to `256 x 256`, center crop to `224 x 224`,
conversion to a `[0, 1]` tensor, and channel-wise normalization with the
stimulus-set statistics `mean = [0.4548, 0.4673, 0.4480]` and
`std = [0.2186, 0.2170, 0.2328]`. No random image augmentation is used in these
eight pipelines. Run `python Model_FineTuning/standardize_preprocessing.py
--check` to audit this invariant.

To reproduce the image-level test error audit, run
`python Model_FineTuning/analyze_test_misclassifications.py`. The utility reads
the shared `dataset_split_indices.pkl` rather than a separately copied test
folder, evaluates the six primary fine-tuned checkpoints, and writes one row
per misclassified image and model to the single workbook
`Model_FineTuning/Classification_Error_Analysis/misclassified_images_by_model.xlsx`.
The workbook includes model architecture, pretraining dataset, image name,
true and predicted categories, good/bad exemplar label, prediction confidence,
true-category probability, and the full source-image path. The verified stimulus
naming rule is `a = good` and `b = bad`, as defined by the EEG event-relabeling code.

For ResNet50, layer list includes conv blocks from `conv1` through `layer4.*` and `fc` (saved with dots replaced by underscores in filenames).

Training/early-stopping details in the six main notebooks used for RSA:

| Model notebook | Max epochs (`num_epochs`) | Early stopping patience |
|---|---:|---:|
| AlexNet-Places365 | 20 | 5 |
| AlexNet-ImageNet | 20 | 5 |
| ResNet18-Places365 | 20 | 5 |
| ResNet18-ImageNet | 20 | 5 |
| ResNet50-Places365 | 20 | 5 |
| ResNet50-ImageNet | 20 | 5 |

Interpretation:

- Training runs **up to 20 epochs**.
- It stops early if validation loss does not improve for `patience` consecutive epochs.

Main formulas used in this step:

- Cross-entropy loss:
  $$\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log \hat{p}_c$$
- Softmax for class probability:
  $$\hat{p}_c = \frac{e^{z_c}}{\sum_{k=1}^{C} e^{z_k}}$$
- The notebooks save CNN layer RDMs for image embeddings directly:
  $$\mathrm{RDM}^{CNN}_{ij}(l) = 1 - \rho_S\big(\mathbf{f}_i^{(l)},\mathbf{f}_j^{(l)}\big)$$
  with the diagonal set explicitly to zero.

---

### Step 3 — Run time-course RSA with FDR correction (MATLAB)

Run one FDR script from [RSA_scripts](RSA_scripts):

- [RSA_scripts/AlexNet-Places365/RSA_AlexNet_Places365_FDR.m](RSA_scripts/AlexNet-Places365/RSA_AlexNet_Places365_FDR.m)
- [RSA_scripts/AlexNet-ImageNet/RSA_AlexNet_ImageNet_FDR.m](RSA_scripts/AlexNet-ImageNet/RSA_AlexNet_ImageNet_FDR.m)
- [RSA_scripts/ResNet18-Places365/RSA_ResNet18_Places365_FDR.m](RSA_scripts/ResNet18-Places365/RSA_ResNet18_Places365_FDR.m)
- [RSA_scripts/ResNet18-ImageNet/RSA_ResNet18_ImageNet_FDR.m](RSA_scripts/ResNet18-ImageNet/RSA_ResNet18_ImageNet_FDR.m)
- [RSA_scripts/ResNet50-Places365/RSA_ResNet50_Places365_Parallel_FDR.m](RSA_scripts/ResNet50-Places365/RSA_ResNet50_Places365_Parallel_FDR.m)
- [RSA_scripts/ResNet50-ImageNet/RSA_ResNet50_ImageNet_FDR.m](RSA_scripts/ResNet50-ImageNet/RSA_ResNet50_ImageNet_FDR.m)

What each FDR script does internally:

1. Initialize EEGLAB/ERPLAB.
2. Load all CNN layer RDM `.mat` files from `RDM_files/<Model-Dataset>/`.
3. Define time axis: `-100:4:596` ms (175 timepoints).
4. For each participant (6–39), each condition, each layer, each timepoint:
  - Compute the ERP RDM at that timepoint from selected channels (4:29).
  - Extract condition-specific ERP and CNN sub-RDMs by bin mapping.
  - Vectorize lower-triangle entries.
  - Compute participant-level Spearman rho.
5. Assemble `timecourse_RSA` with shape:
  - participants × layers × conditions × timepoints.
6. Run one-sample t-tests across participants.
7. Apply FDR correction (Benjamini-Yekutieli style in script comments/output).
8. Save outputs (`.mat`, `.csv`, and summary figure).

Caching behavior:

- Scripts save/load `RSA_timecourse_data_cache_*_rdm.mat`.
- If cache exists, RSA recomputation can be skipped.

Typical output files (per model folder in [RSA_Outputs](RSA_Outputs)):

- `timecourse_RSA_results.mat`
- `RSA_timecourse_ttest_results.csv`
- `<Model>_<Pretraining>_timecourse_RSA_all_conditions.png`

Main formulas used in this step:

- Lower-triangle vectorization (exclude diagonal):
  $$\mathbf{v}^{ERP}_{p,c,t} = \mathrm{vec}_{\triangle}\!\left(\mathrm{RDM}^{ERP}_{p,c,t}\right)$$
  $$\mathbf{v}^{CNN}_{p,c,l} = \mathrm{vec}_{\triangle}\!\left(\mathrm{RDM}^{CNN}_{l}[\mathcal I_{p,c},\mathcal I_{p,c}]\right)$$
- Participant-level RSA correlation:
  $$\rho_{p,c,l,t} = \rho_S\big(\mathbf{v}^{ERP}_{p,c,t},\mathbf{v}^{CNN}_{p,c,l}\big)$$
- One-sample t-test across participants:
  $$t_{c,l,t} = \frac{\bar{\rho}_{c,l,t}}{s_{c,l,t}/\sqrt{N}}$$
- FDR adjusted p-values (notation):
  $$p^{FDR}_{c,l,t} = \mathrm{FDRAdjust}(p_{c,l,t})$$

#### Valid EEG stimuli and participant-specific CNN subsets

The participant index on the CNN vector is intentional. The stored CNN RDM
for a layer is a common `720 x 720` matrix, but the matrix used in an RSA
correlation is subset separately for every participant and condition. Here,
`I_{p,c}` is the ordered set of canonical stimulus identities with a valid EEG
bin for participant `p` in condition `c`.

The MATLAB pipeline handles missing EEG responses before constructing an RDM:

1. It identifies `non_empty_bins`, retaining only ERP bins that contain at
   least one nonzero sample.
2. It constructs a compact EEG RDM from those retained bins; it does not create
   a `1440 x 1440` RDM containing zero-filled missing-stimulus rows or columns.
3. It selects the condition-specific EEG sub-RDM and maps the same ordered bin
   identities into the common CNN RDM.
4. It vectorizes the strict lower triangles of the matched EEG and CNN
   sub-RDMs. Consequently, diagonal zeros are excluded, while a genuine
   off-diagonal zero dissimilarity remains a valid observation.
5. The final Spearman correlation uses `rows='complete'`, so any NaN pair would
   be omitted without treating zero as missing.

An audit of the actual S6--S39 ERPsets found 545--720 retained bins per
participant and 102--180 stimuli per participant-condition. No retained
stimulus-time topography was constant across the 26 selected scalp channels,
and all six canonical participant-level RSA caches contained zero NaN values.
Thus, no zero placeholders enter the current RSA results, and the
participant-condition CNN sub-RDM is generally `n_{p,c} x n_{p,c}`, not always
`180 x 180`.

---

### Step 4 — Run cluster-based permutation test (MATLAB, time-only)

Run one cluster script from [RSA_scripts](RSA_scripts):

- [RSA_scripts/AlexNet-Places365/RSA_AlexNet_Places365_ClusterPermutation_TimeOnly.m](RSA_scripts/AlexNet-Places365/RSA_AlexNet_Places365_ClusterPermutation_TimeOnly.m)
- [RSA_scripts/AlexNet-ImageNet/RSA_AlexNet_ImageNet_ClusterPermutation_TimeOnly.m](RSA_scripts/AlexNet-ImageNet/RSA_AlexNet_ImageNet_ClusterPermutation_TimeOnly.m)
- [RSA_scripts/ResNet18-Places365/RSA_ResNet18_Places365_ClusterPermutation_TimeOnly.m](RSA_scripts/ResNet18-Places365/RSA_ResNet18_Places365_ClusterPermutation_TimeOnly.m)
- [RSA_scripts/ResNet18-ImageNet/RSA_ResNet18_ImageNet_ClusterPermutation_TimeOnly.m](RSA_scripts/ResNet18-ImageNet/RSA_ResNet18_ImageNet_ClusterPermutation_TimeOnly.m)
- [RSA_scripts/ResNet50-Places365/RSA_ResNet50_Places365_ClusterPermutation_TimeOnly.m](RSA_scripts/ResNet50-Places365/RSA_ResNet50_Places365_ClusterPermutation_TimeOnly.m)
- [RSA_scripts/ResNet50-ImageNet/RSA_ResNet50_ImageNet_ClusterPermutation_TimeOnly.m](RSA_scripts/ResNet50-ImageNet/RSA_ResNet50_ImageNet_ClusterPermutation_TimeOnly.m)

What these scripts do:

1. Load (or compute) `timecourse_RSA`.
2. Compute observed t-map (layer × timepoint).
3. Threshold using uncorrected cluster-forming alpha.
4. Form **time-only clusters** within each layer (no cross-layer clustering).
5. Run sign-flip permutations (`NUM_PERMUTATIONS = 10000`).
6. Build null distribution from maximum cluster mass.
7. Compute cluster-level p-values.
8. Save cluster result `.mat`, summary `.txt`, and combined figure.

Typical output files:

- `cluster_permutation_results.mat`
- `cluster_permutation_summary_timeonly.txt`
- `<model>_<pretraining>_cluster_permutation_combined_timeonly.png`

Main formulas used in this step:

- Cluster mass (time-only cluster within one layer):
  $$M_k = \sum_{(l,t)\in C_k} t_{l,t}^{+}$$
  where $t^{+}=\max(t,0)$ in the one-sided positive test.
- Sign-flip permutation (participant dimension):
  $$\rho^{*(b)}_{p,l,t} = s_p^{(b)}\rho_{p,l,t}, \quad s_p^{(b)}\in\{-1,+1\}$$
- Monte Carlo cluster p-value (with +1 correction):
  $$p_k = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(M_{\max}^{*(b)} \ge M_k\right)}{B+1}$$

---

### Step 5 — Compare Places365 vs ImageNet (Delta RSA MATLAB)

Run [RSA_scripts/Delta_RSA/Delta_RSA_ClusterPermutation.m](RSA_scripts/Delta_RSA/Delta_RSA_ClusterPermutation.m).

This script:

1. Loads both `timecourse_RSA_results.mat` files (Places365 and ImageNet).
2. Computes `ΔRSA = RSA_Places365 - RSA_ImageNet`.
3. Runs 1D temporal cluster permutation (per layer).
4. Produces model-specific outputs in [RSA_Difference_Significant](RSA_Difference_Significant).

Main formulas used in the Delta RSA script:

- Per-participant delta RSA:
  $$\Delta\rho_{p,c,l,t} = \rho^{Places365}_{p,c,l,t} - \rho^{ImageNet}_{p,c,l,t}$$
- Group mean delta map:
  $$\overline{\Delta\rho}_{c,l,t} = \frac{1}{N}\sum_{p=1}^{N} \Delta\rho_{p,c,l,t}$$
- One-sample test against zero:
  $$H_0: \mu_{\Delta\rho}=0$$
  $$t_{c,l,t}=\frac{\overline{\Delta\rho}_{c,l,t}}{s_{\Delta\rho,c,l,t}/\sqrt{N}}$$
- Temporal cluster mass per layer:
  $$M_k^{\Delta} = \sum_{t\in C_k} |t_{l,t}|$$
  One-sided variant used in positive-tail tests: $\sum t_{l,t}^{+}$.
- Permutation p-value for delta clusters:
  $$p_k^{\Delta} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(M_{\max}^{\Delta*(b)} \ge M_k^{\Delta}\right)}{B+1}$$

---

### Step 6 — Refresh the canonical manuscript result bundle

Run:

```matlab
Generate_Canonical_Manuscript_Results
```

from [RSA_scripts/Delta_RSA](RSA_scripts/Delta_RSA). By default this command
reruns the current overall RSA summary and ROI Delta-RSA summary, verifies that
the six `_rdm.mat` caches are identical to the corresponding participant-level
`timecourse_RSA_results.mat` arrays, and writes:

- `RSA_Outputs/Canonical_Manuscript_Results/Canonical_Manuscript_RSA_Results.mat`
- `RSA_Outputs/Canonical_Manuscript_Results/Canonical_Manuscript_RSA_Results.json`
- `RSA_Outputs/Canonical_Manuscript_Results/Canonical_Manuscript_RSA_Results.txt`

These files are the sole source for manuscript Peak RSA, significant-cluster
coverage, and ROI Delta-RSA values. Do not combine them with older standalone
exports. The bundle records the exact metric definitions, time axes, layer
counts, permutation settings, source-file provenance, and Git state. No NAS or
other composite alignment score is calculated or reported.

---

## 6) Results (paper + repository outputs)

### 6.1 Main findings from the paper

1. **Best model for EEG–CNN correspondence pipeline:** ResNet50 pretrained on Places365 (highest classification performance among tested models).
2. **Significant EEG–CNN correspondence exists** across conditions, concentrated mainly in **mid-to-deep CNN layers**.
3. In time-resolved maps, strongest effects are often in **early-to-mid latency (~80–220 ms)**, with condition-specific late effects extending into the broader N300 range.
4. **Condition differences:**
  - Good exemplars show robust alignment patterns.
  - Bad exemplars show attention-dependent differences (e.g., stronger/denser early effects in distracted than attended in reported maps).
5. Overall interpretation in the paper: correspondence pattern supports **mid/high-level visual representation involvement**, not purely low-level features.

### 6.2 Where results are saved in this repo

1. FDR time-course outputs: [RSA_Outputs](RSA_Outputs)
  - `timecourse_RSA_results.mat`
  - `<Model>_<Pretraining>_timecourse_RSA_all_conditions.png`
2. Cluster-permutation outputs (time-only): in each model’s cluster output folder
  - `cluster_permutation_results.mat`
  - `cluster_permutation_summary_timeonly.txt`
  - `<model>_<pretraining>_cluster_permutation_combined_timeonly.png`
3. Delta analysis outputs (Places365 − ImageNet): [RSA_Difference_Significant](RSA_Difference_Significant)
4. Canonical manuscript values: [RSA_Outputs/Canonical_Manuscript_Results](RSA_Outputs/Canonical_Manuscript_Results)

---

## 7) Exact condition/bin mapping used in MATLAB scripts

Condition bins are mapped as:

- `good_attended`: bins 1–360
- `good_distracted`: bins 361–720
- `bad_attended`: bins 721–1080
- `bad_distracted`: bins 1081–1440

The scripts remap these indices to match the 720-image CNN RDM index space before extracting condition submatrices.

The exact remapping is participant-specific because only that participant's
`non_empty_bins` are retained:

- `good_attended`: CNN index = ERP bin
- `good_distracted`: CNN index = ERP bin - 360
- `bad_attended`: CNN index = ERP bin - 360
- `bad_distracted`: CNN index = ERP bin - 720

The same ordered local indices select both the EEG sub-RDM and CNN sub-RDM, so
their lower-triangle vectors contain identical stimulus pairs in identical
order.

---

## 8) Reproducibility checklist (quick)

Before running scripts, verify:

1. EEGLAB and ERPLAB load without errors.
2. ERP files `S6.erp`…`S39.erp` exist in the configured ERP path.
3. `rdm_dir` in MATLAB script points to the correct RDM folder for your chosen model.
4. Output folder path (`result_dir`) is writable.
5. Cache files are removed if you need a fresh recomputation.

---

## 9) Known practical notes

1. Primary MATLAB scripts resolve output paths from their own location and save under [RSA_Outputs](RSA_Outputs); they do not depend on the current MATLAB working directory.
2. Long jobs (RSA computation + 10,000 permutations) are computationally expensive.
3. GPU helps in notebook feature extraction/training; MATLAB RSA scripts are primarily CPU/parallel-pool based.

---

## 10) Contact

For questions/collaboration:

- trinhmanhhung009@gmail.com

If you need the EEG/ERP source data, please contact the authors directly.
