# EEG–CNN RSA integrity audit (2026-10-26)

Scope: all 34 ERPsets (S6–S39); all six CNN model/pretraining RDM inventories; independent RSA checks at selected participants, layers, conditions, and times. This audit did not modify canonical caches, figures, statistics, or the manuscript. MATLAB R2023a with the Statistics and Machine Learning Toolbox was used; the audit reads `.erp` files directly as MAT files, without requiring an EEGLAB session.

## Decision

**No demonstrated stimulus-order or EEG-RDM/RSA indexing error explains the small RSA coefficients in the tested pipeline.** A small but real **legacy-cache provenance inconsistency** exists for ResNet50–Places365: old results copied into its RDM cache differ from recomputation using the presently available CNN RDM files. In the two tested ROIs, the condition-average correction is only about 0.0000001–0.0000008. This cannot explain RSA values around 0.002–0.015. Re-extracting CNN features from the original images and local fine-tuned checkpoints reproduced 22 of 24 tested RDM entries exactly; the two AlexNet–ImageNet final-layer entries differed by about 0.00003. The cause of that small discrepancy remains unresolved. It is **not yet justified to attribute the weak correspondence to EEG noise or to declare the complete end-to-end pipeline validated**, because the full 720-image CNN feature matrices and trial-level EEG reliability have not been independently reconstructed/tested.

| Component | Verdict | Evidence / limitation |
|---|---|---|
| Stimulus mapping, bin filtering, and ordering | **PASS for stored ERP-to-behavior-to-CNN filename mapping** | For every S6–S39 ERPset and all four conditions, every nonempty bin had an `EVENTLIST.eventinfo` record with matching `code == bini == bin`, the inferred image filename appeared in that participant's attended/distracted behavioral CSV, and the corresponding `scenes_all` JPEG existed (0 failures). Filtering preserved actual bin numbers; e.g., S6 GA starts at bin 2 and maps to CNN index 2, not index 1. SHA-256 hashes of all 720 **notebook-local** `placenet365-fine-tuned-RSA/scenes_all` images matched the original `good`/`bad` folders (0 missing/mismatches); the separate parent `scenes_all` copy also matched. [Event relabeling](../../EEG_Preprocessing/Code_Preprocess_EEG_data_Step3.m) defines the four offsets at lines 175–185; [CNN notebook](../../Model_FineTuning/ResNet50-Places365.ipynb) uses `a1…a360,b1…b360` order near line 2718. **Caveat:** the checked-in Step 3 script loops only S6–S10 (line 44), so the exact executed preprocessing source for S11–S39 is not proven by that script, despite their ERP/behavior metadata matching. |
| EEG channel/time selection and RDM construction | **PASS for tested samples; preprocessing provenance partially UNVERIFIED** | All 34 ERPsets have 30×175×1440 data and the expected 26 scalp labels at indices 4:29. At 100 ms there were no zero or constant 26-channel patterns in any of the four condition subsets. Direct two-pattern Spearman dissimilarities matched the reconstructed EEG RDM entries (examples below). The exact filtering/re-reference/baseline history cannot be fully inferred from the final `.erp` alone. The [RSA implementation](../../RSA_scripts/ResNet50-Places365/RSA_ResNet50_Places365_Parallel_FDR.m) applies `zscore(...,0,2)` across stimulus bins before `1-corr(...,'Spearman')` at lines 777–781; this **must be described** if Methods currently says only raw 26-electrode Spearman patterns. |
| CNN RDM files and model-layer inventory | **PASS for stored RDM structure; selected feature-to-RDM check FAIL in one endpoint** | All 142 convolutional RDMs (5/17/49 layers for each AlexNet/ResNet18/ResNet50 pretraining pair) were 720×720, finite, symmetric (maximum asymmetry 2.22e-16), diagonal zero, and equal to `1−RSM` (maximum error 2.22e-16). The 720 input JPEGs were hash-matched. The extraction notebooks specify 256×256 resize, 224 center crop, stimulus-set normalization, forward hooks, flattening, and `spearmanr(embeddings, axis=1)` (e.g. [ResNet50 notebook](../../Model_FineTuning/ResNet50-Places365.ipynb) near lines 2718–2813). Local `.pth.tar` checkpoints **were found**; [direct PyTorch re-extraction](../../RSA_scripts/Integrity_Audit/audit_cnn_feature_pairs.py) on CUDA with matching 32-image batches reproduced 22/24 first/last-layer RDM pair entries exactly. AlexNet–ImageNet `features.10` differed for `2a/3a` by −3.104e-5 and `1b/4b` by −2.937e-5. Full feature matrices were not saved, so the scope and source of this discrepancy remain unverified. |
| RSA vectorization/computation | **PASS except ResNet50–Places365 legacy-cache provenance FAIL** | S6/S19 pair traces are below. Self-RDM control was 1.000000000; 100 identity shuffles (seed 42) had mean 0.000813778, SD 0.010618467; synthetic related/reversed controls were +1/−1. Direct rank-Pearson RSA for conv1 at 100 ms matched the ResNet50–Places365 cache across all 34×4 cases to max absolute error 6.94e-18. A separate 576-case grid (3 participants × 4 conditions × 4 times × 2 endpoint layers × 6 model/pretraining combinations) matched five combinations to <=3.47e-18. ResNet50–Places365's last layer differed at 0/100/300 ms by up to 1.17e-5; the 596-ms entries matched. [Cache builder](../../RSA_scripts/utilities/build_exact_rdm_caches_from_valid_rsa.m) copies the first 174 legacy time points and recomputes only 596 ms (lines 89–118), establishing the provenance discontinuity. The reason the legacy values differ slightly from the current RDMs is not proven. |

## Explicit image-pair trace

The mapping is not a generic `720`-image subset per condition. At S6, 100 ms:

| Condition | ERP bins | Actual JPEGs | CNN indices | EEG dissimilarity (direct = matrix) | CNN dissimilarity |
|---|---|---|---|---:|---:|
| GA | 2, 3 | `2a.jpg`, `3a.jpg` | 2, 3 | 1.837948718 | 0.875020503 |
| BA | 721, 724 | `1b.jpg`, `4b.jpg` | 361, 364 | 1.489914530 | 1.172611057 |
| GD | 361, 364 | `1a.jpg`, `4a.jpg` | 1, 4 | 1.293675214 | 0.878341930 |
| BD | 1082, 1083 | `2b.jpg`, `3b.jpg` | 362, 363 | 1.588376068 | 0.890382180 |

S19, which was **not excluded**, had 166/166/102/111 valid GA/BA/GD/BD stimuli. Across all 34 participants the respective means were 176.912/177.059/174.500/174.324, with minima 152/152/102/111. S19's four condition/conv1/100-ms cache values were independently reproduced (0.011766, −0.000644, 0.010849, 0.021553).

## Where correspondence becomes weak

At conv1/100 ms, the participant-mean EEG–CNN RSA was GA 0.004957563, BA 0.000704589, GD 0.003890118, BD 0.003601196. The S6 GA EEG-RDM off-diagonal range was 0.066325–1.930256 and the matched CNN-RDM range 0.318618–1.646749; all 14,706 image pairs were finite. Thus the low RSA is not caused by constant or all-zero RDMs in that test.

Using a six-category binary reference RDM constructed from scene folders, the mean **CNN–category** RSA was GA 0.302218, BA 0.065742, GD 0.289153, BD 0.062205; the mean **EEG–category** RSA at the same time was 0.006635, 0.001590, 0.005674, 0.003512. This suggests much weaker category structure in these ERP scalp-pattern RDMs than in conv1 CNN RDMs at 100 ms, **not** a demonstrated measurement-noise mechanism. Reliability requires repeated-trial/split-half analysis. The category folder manifest has one housekeeping anomaly: `28b.jpg` is in `beach_good` rather than `beach_bad`; its bytes are identical to `scenes_all/28b.jpg` and `bad/28b.jpg`. Category labels in the audit are based on filename suffix and category name, not folder good/bad suffix. No RSA code was changed because of this.

Removing the across-stimulus channel z-score for a sensitivity check, while keeping the same image mappings and Spearman metrics, changed conv1/100-ms participant-mean RSA from [0.004957563, 0.000704589, 0.003890118, 0.003601196] to [0.004849916, 0.002243456, 0.001867138, 0.004954102] for GA/BA/GD/BD. The transform affects interpretation and Methods wording, but this one-time-point comparison does not demonstrate that it caused the generally small values. It is **not** proposed as a replacement canonical metric.

## ResNet50–Places365 layer-49 before/after, separate from canonical outputs

The [recalculation script](../../RSA_scripts/Integrity_Audit/recompute_resnet50_places365_layer49_roi.m) independently recomputed this layer for all 34 participants, all four conditions, and both ROIs from the current ERP/CNN RDM files. Its output is `resnet50_places365_layer49_roi_recomputed.mat` in this directory (ignored by Git). Values below average across participants and sampled times; this is a cache-integrity comparison, **not** a new inferential analysis.

| ROI (actual sampled times) | Condition | Legacy mean ρ | Current-RDM mean ρ | Difference |
|---|---|---:|---:|---:|
| 80–200 ms (31) | GA | 0.004098851 | 0.004098924 | +0.000000073 |
| 80–200 ms (31) | BA | 0.000637089 | 0.000637683 | +0.000000594 |
| 80–200 ms (31) | GD | 0.005777396 | 0.005778106 | +0.000000710 |
| 80–200 ms (31) | BD | 0.004503804 | 0.004502978 | −0.000000826 |
| 252–348 ms (25) | GA | 0.001925418 | 0.001925491 | +0.000000074 |
| 252–348 ms (25) | BA | 0.002677856 | 0.002677931 | +0.000000074 |
| 252–348 ms (25) | GD | 0.002615638 | 0.002615784 | +0.000000146 |
| 252–348 ms (25) | BD | 0.002297637 | 0.002297322 | −0.000000315 |

Maximum single participant×time×condition difference was 2.43e-5 in the first ROI and 1.88e-5 in the second. This is too small to explain the order of magnitude of the reported RSA. Because statistical thresholds can respond to small changes, **if the current RDM files are established as the source of truth**, the complete ResNet50–Places365 cache (all layers/time points) and its dependent FDR/cluster, peak, coverage, and figure outputs should be regenerated and compared before replacing any canonical result. This audit does not claim that the currently published inferential results are unchanged.

For AlexNet–ImageNet, the final-layer feature-to-RDM discrepancy must first be traced to the original extraction environment/checkpoint or reproduced across substantially more image pairs. If it is systematic rather than a two-pair numerical effect, regenerate its CNN RDMs and all dependent RSA/statistical outputs separately before changing canonical results. Neither this discrepancy nor the ResNet50 cache issue establishes a cause of the generally small RSA magnitude.

## Reproduce

From the repository root in MATLAB R2023a:

```matlab
run('RSA_scripts/Integrity_Audit/audit_rsa_integrity.m')
run('RSA_scripts/Integrity_Audit/audit_cnn_rdm_inventory.m')
run('RSA_scripts/Integrity_Audit/audit_rsa_spot_grid.m')
run('RSA_scripts/Integrity_Audit/audit_resnet50_cache_provenance.m')
run('RSA_scripts/Integrity_Audit/recompute_resnet50_places365_layer49_roi.m')
```

For feature re-extraction, use the local `py310` environment (PyTorch 1.12.1, torchvision 0.13.1, SciPy 1.11.2) with CUDA/RTX 3060 and run `RSA_scripts/Integrity_Audit/audit_cnn_feature_pairs.py`. It intentionally exits with a failed assertion for the two AlexNet–ImageNet discrepancies; the 22 passing pair entries are printed first. Using only a two-image batch or CPU instead of the notebook's CUDA batch of 32 changes deep-layer distances, so device/batch matching is essential for this control. Audit controls use fixed MATLAB RNG seeds 42 (100 identity shuffles) and 7 (synthetic relationship). All scripts read canonical inputs and write at most the separate layer-49 `.mat` audit artifact. No participant is excluded. Remaining requirements before a definitive biological interpretation: resolve AlexNet–ImageNet extraction-version/feature provenance, test more image pairs (ideally all 720) for every layer, verify the precise preprocessing history of S11–S39 and final ERP reference/baseline, and estimate EEG RDM reliability with independent trials/halves.

Run `RSA_scripts/Integrity_Audit/audit_image_hashes.ps1` in PowerShell to reproduce the 720-image SHA-256 comparison against both image copies; it exits nonzero on missing or mismatched files.
