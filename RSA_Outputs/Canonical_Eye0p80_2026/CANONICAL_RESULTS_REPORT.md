# Canonical Eye=.80 EEG-CNN RSA results

Generated 2026-10-29 from `EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026`.
This is the single results source for the revised manuscript. Legacy outputs
are sensitivity references only.

## Provenance and execution status

- Participants: S6-S39, N=34, including S19.
- ERP time axis: -100:4:596 ms (175 samples).
- Preprocessing: ICLabel Eye >= .80; Muscle >= .90.
- EEG RDM input: 26 scalp channels; electrode-wise z-scoring across all
  accepted stimulus bins at each participant/time point before condition
  splitting; missing/rejected bins excluded through
  `ERP.ntrials.accepted > 0`.
- Conditions: good-attended 1-360; good-distracted 361-720;
  bad-attended 721-1080; bad-distracted 1081-1440.
- Six independently rebuilt EEG-RSA caches passed dimensional, finite-value,
  participant, time, layer, and independent numerical controls.
- AlexNet-ImageNet provenance: stored `features_0`; checkpoint-rebuilt
  `features_3/6/8/10`. The legacy deep-layer RDM discrepancy was not propagated
  into the new caches.
- Statistics: one-sided one-sample t tests; BY-FDR within each complete
  layer-condition-time family; 10,000 participant-wise sign flips for
  one-sided max-cluster-mass inference; two-sided 10,000-sign ROI tests.

## Canonical peak and significant-cluster coverage

Peak RSA is the mean of the four condition-specific poststimulus maxima.
Coverage is the proportion of condition-layer-time cells from 0-596 ms that
belong to significant positive temporal clusters.

| Model | Pretraining | Peak RSA | Coverage | Significant clusters | BY-significant cells |
|---|---|---:|---:|---:|---:|
| AlexNet | Places365 | .0122130 | .253333 | 27 | 104 |
| AlexNet | ImageNet | .0124710 | .247000 | 27 | 103 |
| ResNet18 | Places365 | .0126100 | .142745 | 47 | 140 |
| ResNet18 | ImageNet | .0104980 | .131176 | 44 | 31 |
| ResNet50 | Places365 | .0128957 | .131837 | 119 | 287 |
| ResNet50 | ImageNet | .0134762 | .121701 | 107 | 173 |

The cache-level canonical-versus-legacy correlations are .9434-.9469. Mean
absolute changes are .00244-.00247. Cluster masks and pointwise BY decisions
are not identical, so old figures and exact counts must not be mixed with
these tables.

## Condition and ROI results

No model-level attention, representativeness, attention-by-representativeness,
or BA-BD contrast survives the predefined BY correction for either ROI
(80-200 or 250-350 ms) in any of the six combinations. No layer-wise ROI test
survives its model-specific BY family. The matched legacy reanalysis gives the
same corrected conclusion.

For the prioritized ResNet50-Places365 BA pattern, the 80-200 ms BA-BD
contrast is -0.0014255 (two-sided permutation p=.10549; BY q=1.0). Thus the
new canonical pipeline does not support a corrected BA-vs-BD ROI effect.

## Pretraining delta RSA

Participant-wise Places365 minus ImageNet delta RSA was recomputed directly,
not by subtracting group averages. The only ROI result surviving the
architecture-specific eight-test BY family is ResNet18 bad-attended at
80-200 ms: mean delta rho=.0008838, permutation p=.00210, BY q=.04566. The
matched legacy result is essentially identical (mean=.0008807, p=.00190,
q=.04131), so this is not introduced by the Eye=.80 preprocessing.

The significant delta-cluster pattern is also stable at the conclusion level:
AlexNet has one bad-distracted cluster; ResNet18 has two bad-attended, three
good-distracted, and one bad-distracted clusters; ResNet50 has three
bad-attended and one good-distracted clusters. Exact mask boundaries differ
slightly from legacy and must be reported from the canonical tables.

## Scientific assessment

The new preprocessing changes pointwise RSA and exact cluster extent but does
not create a corrected condition-level attention, representativeness,
interaction, or BA-BD effect. The principal robust pretraining result is the
small positive early ResNet18 bad-attended delta. Correlations remain small
(roughly the .002-.015 scale), and these analyses alone cannot distinguish
genuinely weak neural-model correspondence from an EEG reliability ceiling.
No stronger effect was selected to define preprocessing or statistics.

Remaining provenance limitations are historical rather than hidden in the
new pipeline: legacy S22/S35 ICA decisions and S19/S31 filter coefficients
cannot be reproduced exactly because their original complete metadata were
not persisted. The canonical dataset is nevertheless reproducible from its
explicit current configuration and hashes.

## Manuscript update guidance

1. Replace all reported peak, coverage, BY, cluster, ROI, and delta values
   with the tables in this directory; do not combine legacy values.
2. State the peak and coverage definitions above explicitly, including the
   0-596 ms denominator (150 sampled poststimulus time points).
3. Report the ResNet18 early bad-attended delta as the sole BY-significant
   delta ROI result; state that all condition-factor ROI contrasts are null
   after BY correction.
4. Remove or soften any claim that ResNet50-Places365 shows a corrected BA-BD
   ROI effect.
5. Document the AlexNet-ImageNet hybrid stored/rebuilt CNN-RDM provenance and
   the fixed 5/17/49 convolutional-layer inventories.

## Output inventory

- `Tables/canonical_peak_coverage.csv`
- `Tables/canonical_BY_FDR_cluster_summary.csv`
- `Tables/canonical_condition_ROI_model_level.csv`
- `Tables/canonical_condition_ROI_layer_level.csv`
- `Tables/canonical_delta_RSA_ROI.csv`
- `Tables/canonical_delta_RSA_cluster_comparison.csv`
- `Tables/canonical_vs_legacy_*.csv`
- `Figures/*_time_resolved_RSA.{pdf,png}` (six combinations)
- `Figures/*_one_sample_t_BY_FDR.{pdf,png}` (six combinations)
- `Figures/*_delta_RSA.{pdf,png}` (three architectures)
- `CANONICAL_VALIDATION.md` and `provenance/*sha256.csv`

