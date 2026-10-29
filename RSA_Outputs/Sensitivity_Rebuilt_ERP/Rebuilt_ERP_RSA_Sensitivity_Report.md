# Rebuilt-ERP RSA Sensitivity Audit

## Scope and isolation

This audit compares the preserved legacy ERP/RSA pipeline with the corrected automated
ERP reconstruction for S6--S39 (N=34, including S19). It does not overwrite or promote
legacy ERPsets, canonical RSA caches, figures, statistics, or manuscript files. All RSA
outputs below are sensitivity outputs stored under
`RSA_Outputs/Sensitivity_Rebuilt_ERP/ResNet50-Places365/`.

The primary-model analysis used ResNet50--Places365, 49 convolutional layers, four
conditions, and the full -100:4:596 ms time course. It preserved channels 4:29,
electrode-wise `zscore(...,0,2)`, Spearman EEG dissimilarities, canonical CNN RDMs,
participant-specific stimulus/bin mapping, and accepted-bin masking.

## Earliest cause for the eight preprocessing mismatches

The ICA back-projection was used to recover the exact original component indices whose
removal produced each saved dataset. Residual reconstruction errors were approximately
1e-5 microvolts, so these component identities are numerically determined rather than
inferred from component counts.

| Participant | Earliest cause | Legacy removal | Rebuilt removal | Verified explanation |
|---|---|---:|---:|---|
| S13 | ICA decision | IC 2 | none | Legacy used Eye >= .80; current ICLabel gives IC2 Eye=.831, below rebuilt .90 threshold. |
| S16 | ICA decision | ICs 2, 8 | IC 8 | Legacy used Eye >= .80; current Eye probabilities are .893 and .976. |
| S21 | ICA decision | ICs 4, 15 | IC 4 | Legacy used Eye >= .80; current Eye probabilities are .946 and .835. |
| S22 | ICA decision | ICs 1, 9 | none | Legacy used Eye >= .75; current Eye probabilities are .878 and .800. |
| S35 | ICA decision/version | ICs 2, 12 | none | Legacy history includes Eye thresholds .90 then .75. Current probabilities (.422, .840) explain IC12 under .75 but not IC2, indicating a changed ICLabel classification and/or a manual flag. |
| S36 | ICA decision/version | IC 1 | none | Both nominally use Eye >= .90, but current Eye=.893. This is consistent with a legacy ICLabel/plugin probability crossing the threshold. |
| S19 | filtering | component-removed data match exactly | component-removed data match exactly | Legacy and rebuilt histories specify 0.1-Hz high-pass then 50-Hz low-pass, but legacy filtering was executed in the older EEGLAB/FIR environment. Rebuilt versus legacy: r=.6473, RMSE=20.806 uV. |
| S31 | filtering | component-removed data match exactly | component-removed data match exactly | Same nominal filter calls but different saved numerical output/plugin provenance. The appropriate legacy generation gives r=.8809, RMSE=11.195 uV. |

Two preserved filtered-data generations were also checked. They contain identical S19
sample values despite different SET metadata. For S31, generation B is the lineage used
by the legacy pipeline (r=.8809 versus rebuilt); generation A is a separate, more divergent
rerun (r=.4823) and was not substituted into the comparison.

Thus the six ICA mismatches are caused by participant-specific legacy thresholds and
ICLabel decision/version differences. The two filtering mismatches begin only after
filtering and cannot be attributed to ICA removal. Exact legacy filter coefficients and
plugin build identifiers were not persisted, so the lower-level S19/S31 coefficient
difference remains **UNVERIFIED**.

## ResNet50--Places365 RSA comparison

Across all 34 x 49 x 4 x 175 RSA values:

| Metric | Value |
|---|---:|
| Legacy peak group-mean RSA | .0154364 |
| Rebuilt peak group-mean RSA | .0154323 |
| Mean absolute entry-wise change | .00273467 |
| Maximum absolute entry-wise change | .0629505 |

The eight preprocessing-discrepant participants have mean absolute RSA change .00464255,
compared with .00214763 in the other 26 participants (2.16 times larger). Their mean
participant-level maximum change is .0333665 versus .0167322. S22 is the largest contributor
(mean absolute change .0079958; maximum .0629505), followed by S19 and S16.

## ROI contrasts with matched permutations

The same 10,000 participant sign-flip schedule (seed 42) was used for legacy, rebuilt, and
paired rebuilt-minus-legacy tests. BY correction was applied across the eight ROI/contrast
tests. Contrasts were attention, representativeness, attention x representativeness, and
bad-attended minus bad-distracted (BA-BD), in 80--200 and 250--350 ms.

No ROI contrast is BY-significant in either pipeline. In 80--200 ms, the paired change in
BA-BD has uncorrected p=.00810 but BY q=.17610; it therefore does not support a corrected
change in the scientific conclusion. All paired-change BY q values are >=.176.

## Pointwise BY-FDR and cluster inference

The full layer x condition x time BY-FDR result is not numerically stable:

| Pipeline | BY-significant entries | Total | Proportion |
|---|---:|---:|---:|
| Legacy | 299 | 34,300 | .008717 |
| Rebuilt | 161 | 34,300 | .004694 |

Matched 10,000-sign cluster permutations used the same one-sided cluster-forming rule and
max-cluster-mass schedule. Overall significant-cluster coverage decreases from .119767 to
.109388, with 1,142 layer-condition-time mask entries changing.

| Condition | Legacy coverage | Rebuilt coverage | Mask Jaccard | Legacy/rebuilt clusters |
|---|---:|---:|---:|---:|
| Good-attended | .168746 | .159184 | .8236 | 33 / 32 |
| Bad-attended | .037668 | .041633 | .5179 | 10 / 13 |
| Good-distracted | .183673 | .153120 | .7653 | 51 / 45 |
| Bad-distracted | .088980 | .083615 | .6914 | 28 / 27 |

Peak RSA and the pre-specified ROI-level conclusions are stable, but pointwise BY-FDR,
cluster locations, cluster counts, and coverage are not interchangeable between pipelines.
Because the primary model failed the requested stability gate, the audit did not extend
the expensive reconstruction to the other five model-pretraining combinations. Doing so
would be required before any rebuilt ERP pipeline could replace the canonical analysis.

## Recommendation

- Event/bin mapping: **PASS**.
- Rebuilt ERP validity as a documented sensitivity pipeline: **PASS**.
- Exact legacy preprocessing reproduction: **PARTIAL**.
- Stability of peak and ROI-level ResNet50--Places365 conclusions: **PASS**.
- Stability of pointwise BY-FDR and cluster/coverage results: **FAIL**.
- Overall recommendation: **PARTIAL**.

Retain the legacy ERPsets and their derived RSA results as the canonical record of the
analysis actually reported. This recommendation is based on provenance, not on which
pipeline yields stronger significance. The automated rebuilt branch is more uniform and
reproducible, but raw Step 0 is unavailable locally, legacy ICLabel/filter versions are not
fully recoverable, and its cluster-level results differ materially. Do not promote rebuilt
ERPsets or update the manuscript until raw preprocessing provenance is recovered and all
six combinations plus all downstream analyses are rerun in a version-locked environment.

## Machine-readable outputs

- `global_rsa_summary.csv`
- `participant_rsa_differences.csv`
- `roi_contrasts_matched_permutations_BY.csv`
- `BY_FDR_comparison.csv` and `BY_FDR_masks.mat`
- `cluster_mask_coverage_comparison.csv`
- `cluster_coverage_overall.csv` and `cluster_masks_matched_permutations.mat`
- `ica_removed_component_provenance.csv`
- `filter_generation_provenance.csv`
- `resnet50_places365_rebuilt_erp_rsa.mat`

