# Condition-level ROI analysis

`Generate_Condition_ROI_Analysis.m` tests attention, exemplar
representativeness, their interaction, and the bad-exemplar attention simple
effect using participant-level EEG–CNN RSA values. This pipeline is separate
from, and does not replace, the Places365-minus-ImageNet Delta RSA ROI
pipeline in `RSA_scripts/Delta_RSA`.

The input caches must have dimensions participants × CNN layers × four
conditions × time and use the condition order good-attended, bad-attended,
good-distracted, bad-distracted. The script verifies the six RDM-derived
caches, the exact `-100:4:596` ms axis, expected layer counts (5, 17, and 49),
and condition-level data completeness.

Two ROIs are analyzed: 80–200 ms and 250–350 ms. On the sampled time axis,
the second ROI contains the available samples 252–348 ms. Planned contrasts
are tested with 10,000 two-sided participant-level sign flips. Confidence
intervals use 10,000 bootstrap resamples of participants. The fixed random
seed is 42. The primary ResNet50–Places365 family comprises four contrasts
across two ROIs (eight tests). Each other model combination forms a separate
secondary family. Layer-wise Benjamini–Yekutieli FDR correction covers every
CNN layer, both ROIs, and all four contrasts within each model–pretraining
combination.

The script audits participant-specific valid bins directly from the ERPsets.
Because the four conditions contain disjoint stimulus identities and valid
stimulus counts can differ, the participant—not the image—is the paired unit.
It reports a primary N=34 analysis and a **post-hoc** sensitivity diagnostic
requiring at least 150 valid stimuli in every condition. The latter threshold
is not independently justified and must not be treated as the primary result.

Run in MATLAB R2023a:

```matlab
run('RSA_scripts/Condition_ROI/Generate_Condition_ROI_Analysis.m')
```

The canonical output is
`RSA_Outputs/Condition_ROI/Condition_ROI_Attention_Representativeness_Results.xlsx`,
with model-level results, layer-wise results, condition means with bootstrap
confidence intervals, participant-level condition scores, cache QC,
stimulus-count and mapping audits, and a clearly qualified temporal-stability
diagnostic. The optional t-test columns are descriptive; permutation p-values
are used for BY-FDR inference.

For the exploratory bad-attended cluster investigation, run
`Diagnose_Bad_Attended_Clusters.m` and `Audit_BA_BD_Trial_Quality.m`.
These write a direct two-contrast cluster test, trial-quality audit,
publication-resolution diagnostic PDF/PNG, and an interpretation report to
`RSA_Outputs/Condition_ROI/Exploratory_BA_Diagnosis/`. The direct cluster test
uses all 34 participants and corrects the maximum temporal cluster mass over
both contrasts, signs, 49 layers, and the complete 0–596-ms interval.
