# JOV EEG–CNN RSA research master handoff

**Audit date:** 2026-10-29

**Repository state audited:** branch `master`, commit `69e3e8960d1610c868c06bd8d523e787487a5bb7`

**Canonical result set:** `RSA_Outputs/Canonical_Eye0p80_2026`

**Verdict:** **PASS for the frozen ERP/RSA data and numerical inference; PARTIAL for end-to-end source provenance.**

This is the authoritative project handoff. Historical reports are evidence, not numerical authorities. Manuscript values must come from the frozen canonical caches, canonical statistical files, and the tables named below.

## 1. Frozen analysis definition

### EEG

- Dataset: `EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026`.
- Participants: 34, S6–S39, including S19.
- ICA rejection: ICLabel Eye probability `>=0.80`; Muscle probability `>=0.90`.
- Reference: average mastoids; ICA was trained on a 1-Hz high-pass copy and its weights transferred.
- Analysis filtering: 0.1–50 Hz; resampling: 1000 to 250 Hz.
- Epoch/baseline: −100 to 600 ms; baseline −100 to 0 ms. The RSA time axis is −100:4:596 ms (175 samples).
- Artifact rule: 100-µV moving-window threshold, 200-ms window, 100-ms step, scalp channels 4:29.
- Bin map: GA 1–360, GD 361–720, BA 721–1080, BD 1081–1440.
- Valid trial rule: `ERP.ntrials.accepted > 0`; missing bins are excluded, never represented as zero observations.
- EEG feature preparation: the 26 scalp electrodes are z-scored electrode-wise across all accepted stimulus bins for each participant and time point, before condition separation.
- EEG RDM: `1 - Spearman correlation` between stimulus-specific 26-electrode response vectors. RSA uses the strict lower triangle.

### CNN and stimulus alignment

- Six combinations: AlexNet, ResNet18, and ResNet50 × Places365 and ImageNet.
- Layer inventories: 5, 17, and 49 convolutional layers, respectively.
- CNN RDMs are 720×720, finite, symmetric dissimilarity matrices. Participant-specific condition subsets use the exact ordered stimulus identities present in that participant's EEG data.
- Image preprocessing used by the extraction code: resize to 256, center crop to 224, stimulus-set normalization mean `[0.4548, 0.4673, 0.4480]`, SD `[0.2186, 0.2170, 0.2328]`, and no augmentation.
- Activations are direct `Conv2d` outputs flattened over `C×H×W`; no activation pooling or L2 normalization precedes the Spearman RDM.
- AlexNet–ImageNet has explicit hybrid provenance: stored `features_0`; checkpoint-rebuilt `features_3/6/8/10`. This is the canonical five-layer inventory. The provenance of the discrepant historical deep RDMs remains unresolved and they must not be substituted.

### Statistical definitions

- **Point-wise RSA:** one-sided one-sample t tests against zero. Benjamini–Yekutieli FDR is applied over the complete `layer × 4 conditions × 175 times` family separately for each model–pretraining combination.
- **Temporal clusters:** one-sided cluster-forming threshold `t(33)>1.692` (`p<.05`), at least two adjacent samples, cluster mass `sum(t)`, and 10,000 participant sign flips. One sign is drawn per participant and applied across the full time course. The null statistic is the largest positive cluster mass across layers within each condition. Conditions are separate cluster families. Seed: `20260907`.
- **Condition ROI analysis:** 10,000 two-sided participant sign flips, seed 42. Four contrasts (attention, representativeness, interaction, BA−BD) × two predefined ROIs (80–200 and 250–350 ms) form an eight-test BY family within each model–pretraining combination. Layer-level correction is across `layers × 4 contrasts × 2 ROIs` within a combination.
- **Pretraining ΔRSA ROI:** Places365 − ImageNet. The four conditions × two ROIs form an eight-test BY family separately for each architecture.
- **Peak RSA:** calculate the group-mean RSA surface, find its poststimulus maximum separately for GA, BA, GD, and BD, then average those four maxima.
- **Cluster coverage:** number of 0–596-ms condition–layer–time cells belonging to significant positive clusters divided by `4 × number of layers × 150`.

Authoritative implementation: `RSA_scripts/Canonical_Eye0p80/Run_Canonical_Eye0p80_Inference.m`.

## 2. Verification performed in this audit

This audit did not merely copy the previous handoff.

- Recomputed dimensions, peaks, coverage, cluster counts, BY-cell counts, and condition-specific summaries directly from the six canonical caches and inference `.mat` files.
- Recomputed the ResNet50–Places365 coverage numerator under both the canonical poststimulus denominator and the historical whole-epoch denominator.
- Compared the alternate sensitivity cluster mask with the canonical mask to locate the remaining coverage difference.
- Verified all 34 ERP SHA-256 hashes and all seven canonical cache hashes against the frozen manifests.
- Confirmed combined-versus-individual cache equality, independent t-statistic controls, exact BY decisions, and the recorded permutation t-map tolerance in `CANONICAL_VALIDATION.md`.

The frozen cache manifest SHA-256 is `A373DC7A5D79600A97AE7523CF7EB510839178BC778D62417F2EE5F33B6ACD26`.

One provenance defect was found: the current tracked `EEG_Preprocessing/EEG_Preprocess_Step4_6_Core.m` does not match its frozen manifest entry. The manifest records SHA-256 `92466b06f5b20726eaf0a797134ab858fb55e8ceb0062f1296251616cc2393eb`; the current file is `a21c59633b241252523e9066dd1aecca0c7e4c55f2b88280884db366bbeb1d34` (2,775 versus 2,655 bytes). All frozen ERP and cache hashes still match. Therefore the data freeze is intact, but a future clean-room preprocessing reproduction must recover the exact frozen Step 4–6 source or document and validate this source change before claiming bitwise source-to-data reproducibility.

## 3. Authoritative numerical inventory

| Model | Pretraining | Layers | Peak RSA | Coverage | Clusters | BY cells |
|---|---|---:|---:|---:|---:|---:|
| AlexNet | Places365 | 5 | 0.012213015 | 0.253333333 | 27 | 104 |
| AlexNet | ImageNet | 5 | 0.012471022 | 0.247000000 | 27 | 103 |
| ResNet18 | Places365 | 17 | 0.012609988 | 0.142745098 | 47 | 140 |
| ResNet18 | ImageNet | 17 | 0.010497964 | 0.131176471 | 44 | 31 |
| ResNet50 | Places365 | 49 | 0.012895683 | 0.131836735 | 119 | 287 |
| ResNet50 | ImageNet | 49 | 0.013476173 | 0.121700680 | 107 | 173 |

Primary ResNet50–Places365 condition detail:

| Condition | Peak | Coverage | Clusters | BY cells |
|---|---:|---:|---:|---:|
| GA | 0.014577776 | 0.187346939 | 30 | 171 |
| BA | 0.010264622 | 0.052653061 | 14 | 4 |
| GD | 0.011679385 | 0.170748299 | 43 | 40 |
| BD | 0.015060950 | 0.116598639 | 32 | 72 |

Canonical condition ROI inference has **0/48 model-level BY-significant tests** and no BY-significant layer-level condition contrasts. The sole BY-significant pretraining ROI effect is ResNet18 BA, 80–200 ms: Δρ = `0.0008837679`, 95% CI `[0.0003699051, 0.0013976306]`, `dz=0.600085`, permutation `p=0.00209979`, BY `q=0.04565543`. This is a Places365-versus-ImageNet effect within BA, not evidence that BA differs from another condition.

Significant positive ΔRSA clusters occur for AlexNet BD (1), ResNet18 BA (2), GD (3), BD (1), and ResNet50 BA (3), GD (1); all other architecture/condition cells have zero. Cluster tables, not counts alone, are the inferential source.

## 4. Resolved historical discrepancies

### ResNet50–Places365 peak: 0.0150609 versus 0.012896

- `0.0150609498` is the **BD condition maximum** (and the largest of the four condition maxima). It came from the older sensitivity summary's global `max(...,'all')` calculation.
- `0.0128956834` is the canonical peak: the mean of `[0.0145777761, 0.0102646225, 0.0116793854, 0.0150609498]`.
- Historical source (local archive): `Archive/Historical_Analyses_PreCanonicalEye0p80/RSA_Outputs/Sensitivity_Rebuilt_ERP/ResNet50-Places365_ICLabelEye0p80/global_rsa_summary.csv`.
- Authority: `RSA_Outputs/Canonical_Eye0p80_2026/Tables/canonical_peak_coverage.csv` and the frozen cache.

### Coverage: 0.113586 versus 0.13184

- `0.1318367347` is canonical: significant cells divided by `49 × 4 × 150` poststimulus cells.
- `0.1135860058` used `49 × 4 × 175`, including prestimulus samples, and a sensitivity rerun with seed 42.
- Applying the wrong 175-sample denominator to the canonical masks gives `0.1130029155`.
- The sensitivity and canonical masks differ by 20 cells, all in GA; this changes poststimulus coverage from 0.18734694 to 0.19006803 in that condition. The other three condition masks are identical.
- Therefore the discrepancy has two causes: a denominator inconsistent with the published definition and a different permutation schedule. The value `0.113586` is not canonical.

Older values in `RSA_Outputs/Canonical_Manuscript_Results` predate the Eye-0.80 freeze and are superseded.

## 5. Evidence for the four research questions

### RQ1 — architecture and pretraining

Descriptively, all six pipelines show small positive peak RSA and corrected temporal structure. Peak and coverage do not establish an architecture ranking because layer counts differ and no corrected cross-architecture test was defined. There is no general Places365 advantage. The only corrected ROI pretraining result is the narrow ResNet18 BA effect above; its no-zscore sensitivity keeps the direction but is at the decision boundary (`q=0.05000`).

### RQ2 — temporal and layer-wise correspondence

Corrected effects are distributed over time and CNN depth. In the primary ResNet50–Places365 analysis, cluster envelopes span 56–560 ms/layers 7–48 (GA), 88–508 ms/layers 14–48 (BA), 84–528 ms/layers 1–49 (GD), and 60–520 ms/layers 6–49 (BD). These are envelopes containing gaps, not continuous effects. Exact clusters are in `RSA_Outputs/JOV_Final_Analysis_Handoff/Tables/primary_R50P_significant_clusters.csv`.

### RQ3 — attention, representativeness, interaction, and BA

No predefined condition contrast survives correction. BA is descriptively low in the early ROI: mean RSA across combinations is 0.00269 versus GA 0.00567, GD 0.00457, and BD 0.00466. The sparse BA masks are associated with lower means and fewer cluster-forming cells, not fewer accepted stimuli or larger participant variability. Different significance masks are not a significant condition difference.

Stimulus allocation is an unavoidable limitation: attention conditions contain complementary identities within participants and image-level counterbalancing is approximate. Accepted counts are comparable (GA 177.38, BA 177.26, GD 174.62, BD 174.41). Category balance and measured CNN category geometry do not explain the BA pattern, but unmeasured image/pair structure remains possible. S21 lacks four expected attended events in the available history.

The exploratory ResNet50–Places365 250–400-ms N300-aligned analysis changes no conclusion: attention mean −0.000334 (`q=1`), representativeness 0.000136 (`q=1`), interaction 0.000585 (`q=1`), and BA−BD −0.000626 (`q=1`). It is a separate four-test BY family and must remain labeled exploratory.

### RQ4 — complementary inference

BY-FDR asks which individual layer–condition–time cells survive a broad dependency-robust family. Cluster permutation asks which temporally contiguous positive effects have unusually large mass. Their masks need not coincide. For primary ResNet50–Places365, corrected cluster structure is much broader than the set of BY cells; this is expected and not contradictory. Neither method licenses comparisons between conditions without a direct contrast.

## 6. Normalization and reliability

Removing electrode-wise z-scoring materially changes RSA magnitude and structure. It is a sensitivity analysis, not a replacement chosen by significance. The corrected condition conclusions remain null; the ResNet18 BA pretraining direction persists but becomes borderline. Split-half group EEG-RDM reliability is near zero under the available overlap structure and does not provide a defensible individual-level noise ceiling. Weak RSA therefore cannot be attributed solely to EEG noise.

## 7. Manuscript source map

### Implications of Diane Beck's feedback

- Answer the attention and representativeness questions with the direct corrected ROI contrasts, not by comparing which condition panels contain more significant cells or clusters.
- Keep the original N300 window (250–400 ms at LMFr/RMFr) conceptually separate from the preregistered/canonical RSA ROIs. Report the 250–400-ms RSA result only as an ERP-motivated sensitivity analysis.
- State explicitly that attended and distracted conditions use complementary image identities within participants. Category-level balance reduces but does not remove this identity-level limitation.
- Present BA as a descriptive pattern requiring replication, because neither BA−BD nor the interaction survives correction.
- Treat architecture peak, coverage, cluster count, and BY-cell count as summaries. Do not turn them into architecture effects without a direct corrected comparison.
- Report the narrow ResNet18 BA pretraining result with its complete correction family and normalization sensitivity; do not generalize it to all models or conditions.

### Main manuscript

| Purpose | Authoritative source |
|---|---|
| Six-combination peak/coverage | `RSA_Outputs/Canonical_Eye0p80_2026/Tables/canonical_peak_coverage.csv` |
| BY and cluster summary | `RSA_Outputs/Canonical_Eye0p80_2026/Tables/canonical_BY_FDR_cluster_summary.csv` |
| Condition ROI | `RSA_Outputs/Canonical_Eye0p80_2026/Tables/canonical_condition_ROI_model_level.csv` |
| Pretraining ΔRSA ROI | `RSA_Outputs/Canonical_Eye0p80_2026/Tables/canonical_delta_RSA_ROI.csv` |
| Primary temporal/layer figure | `RSA_Outputs/Canonical_Eye0p80_2026/Figures/resnet50_places365_time_resolved_RSA.pdf` |
| Architecture/pretraining summary | `RSA_Outputs/JOV_Final_Analysis_Handoff/Figures/architecture_pretraining_summary.pdf` |
| ERP/channel figure | `Figures/Result/ERP_representative_waveforms_with_channels.pdf` |

### Appendix/supplement

- All six time-resolved and one-sample BY-FDR PDFs in `RSA_Outputs/Canonical_Eye0p80_2026/Figures`.
- Three architecture ΔRSA PDFs in the same folder.
- Stimulus counterbalancing, BA mechanism, and N300 sensitivity figures in `RSA_Outputs/JOV_Final_Analysis_Handoff/Figures` and `RSA_Outputs/BA_Explanatory_Audit_Canonical_Eye0p80/Figures`.
- Exact primary clusters: `RSA_Outputs/JOV_Final_Analysis_Handoff/Tables/primary_R50P_significant_clusters.csv`.
- Full authoritative inventory: `RSA_Outputs/JOV_Final_Analysis_Handoff/Tables/figure_inventory.csv`.

Figure labels must use Good-attended, Bad-attended, Good-distracted, and Bad-distracted consistently. ΔRSA panels may omit “Condition”; condition-only time-resolved panels may include it. First and last CNN layer ticks must remain visible.

## 8. Scientific claims

| Classification | Claim |
|---|---|
| Supported | EEG–CNN RSA contains small corrected positive temporal/layer structure in all six combinations. |
| Supported | No canonical attention, representativeness, interaction, or BA−BD ROI contrast survives BY correction. |
| Supported | BA has descriptively lower early RSA and fewer cluster-forming cells. |
| Supported | ResNet18 BA has a small early Places365−ImageNet ROI difference. |
| Supported | BY and cluster-mass inference provide complementary evidence. |
| Exploratory | Extending the primary-model N300-aligned ROI to 250–400 ms retains the null condition contrasts. |
| Unsupported | BA differs from BD because their significance masks differ. |
| Unsupported | Attention selectively suppresses bad-exemplar representations. |
| Unsupported | Places365 generally outperforms ImageNet, or one architecture is globally superior. |
| Unsupported | Weak RSA is explained primarily by EEG noise. |

## 9. Remaining blockers and limitations

1. The frozen Step 4–6 source hash mismatch prevents a clean **source-provenance PASS**, although ERP/cache hashes and canonical numerical results pass.
2. Original raw Step-0 EEG is not present in this repository, so acquisition-to-ERP reproduction cannot be independently executed here.
3. The historical AlexNet–ImageNet deep-RDM discrepancy is resolved operationally by the documented rebuild, but its original cause is unverified.
4. Full CNN activation extraction was not independently rerun for all other five combinations; stored RDM integrity and pair probes passed.
5. Exact OSF/published N300 equivalence statistics were not fully reproduced, although the rebuilt-versus-legacy N300 pattern was stable.
6. Identity-level stimulus composition and limited EEG-RDM reliability constrain mechanistic interpretation.

## 10. Reproduction order

1. Read `EEG_Preprocessing/README.md` and `EEG_Preprocessing/EEG_Preprocessing_Config.m`.
2. Build caches with `RSA_scripts/Canonical_Eye0p80/Build_Canonical_Eye0p80_AllSix.m`.
3. Run inference with `Run_Canonical_Eye0p80_Inference.m`.
4. Validate with `Validate_Canonical_Eye0p80.m`.
5. Generate canonical figures with the two canonical figure scripts.
6. Generate the JOV consolidation with `Generate_JOV_Final_Handoff.m`.

Do not use the archived `Canonical_Manuscript_Results`, `Sensitivity_Rebuilt_ERP`, standalone model outputs, or historical notebooks as manuscript numerical sources. These are preserved locally under `Archive/Historical_Analyses_PreCanonicalEye0p80/`.
