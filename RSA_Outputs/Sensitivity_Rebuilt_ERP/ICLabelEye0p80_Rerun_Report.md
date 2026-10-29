# ICLabel Eye 0.80 ERP/RSA rerun

## Configuration and execution

The automated sensitivity pipeline was rerun for S6--S39 using a uniform
ICLabel Eye threshold of 0.80 and Muscle threshold of 0.90. The earlier
Eye-0.90 reconstruction, legacy ERPsets, canonical RSA caches, figures, and
manuscript were not overwritten.

Outputs are isolated under:

- EEG/ERP: `EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026/`
- RSA: `RSA_Outputs/Sensitivity_Rebuilt_ERP/ResNet50-Places365_ICLabelEye0p80/`

All 34 participants completed event relabeling and ERP construction. S21
retained its 716 genuinely acquired events; all other participants retained
720. Every saved ERP was reloaded and verified to contain 1,440 bins and the
-100:4:596 ms time axis. A rejection-aware grand average was also generated.

ERPLAB intermittently raised Windows heap-corruption errors after processing
1,440 bins. Steps 4--6 were therefore executed in participant-isolated MATLAB
processes with ERP checkpoints. Files written immediately before a process
exit were independently reloaded and structurally validated.

## ICA reconciliation

Linear ICA back-projection recovered the removed original components with
residual errors near 1e-5 microvolts.

| Participant | Legacy components | Eye=.80 rebuilt | Status |
|---|---|---|---|
| S13 | IC2 | IC2 | match |
| S16 | IC2, IC8 | IC2, IC8 | match |
| S21 | IC4, IC15 | IC4, IC15 | match |
| S22 | IC1, IC9 | IC1 | mismatch: current IC9 Eye probability is just below .80; legacy used .75 |
| S35 | IC2, IC12 | IC12 | mismatch: IC2 reflects changed ICLabel classification or manual flag |
| S36 | IC1 | IC1 | match |

Thus Eye=.80 resolves four of the six previously identified ICA-removal
differences. S22 and S35 remain provenance differences and should not be
silently forced to match.

S19 and S31 continue to match legacy exactly after component removal but
diverge after filtering. Their nominal filter settings are identical
(0.1--50 Hz); the legacy FIR/plugin coefficients were not persisted.

## ERP and N300 comparison

Across legacy and Eye=.80 ERPsets:

- median common valid bins: 716;
- mean accepted-bin agreement: 0.998489;
- median waveform correlation: 0.983130;
- median RMSE: 1.854279 microvolts;
- maximum absolute waveform error: 79.0113 microvolts.

The LMFr/RMFr, 250--400 ms N300 results remain stable:

| Contrast | Legacy mean (uV) | Eye=.80 mean (uV) | Paired change p |
|---|---:|---:|---:|
| Good-minus-bad attended | .648372 | .643491 | .8254 |
| Good-minus-bad distracted | .568787 | .568401 | .9741 |
| Attention interaction | .079585 | .075090 | .8716 |

## ResNet50--Places365 RSA sensitivity

The full 34 x 49 x 4 x 175 RSA cache was rebuilt with the canonical stimulus
mapping, channels 4:29, electrode-wise z-scoring, Spearman RDMs, and canonical
CNN RDMs.

| Metric | Legacy | Eye=.80 rebuilt |
|---|---:|---:|
| Peak group RSA | .0154364 | .0150609 |
| BY-significant entries / 34,300 | 299 | 287 |
| Significant-cluster coverage | .119767 | .113586 |

Mean absolute entry-wise RSA change is .00244406 and the maximum is .0461508.
Both are smaller than the Eye=.90 rerun (.00273467 and .0629505). The largest
participant-level difference is now S19, consistent with its unresolved
legacy filter discrepancy.

No attention, representativeness, interaction, or BA-BD ROI contrast is
BY-significant in either legacy or Eye=.80 results. The 80--200 ms BA-BD
paired change has uncorrected p=.02270 but BY q=.49351.

Matched 10,000-sign max-cluster-mass permutations yield 1,074 changed
layer-condition-time mask entries. Coverage by condition is:

| Condition | Legacy | Eye=.80 rebuilt | Jaccard |
|---|---:|---:|---:|
| Good-attended | .168746 | .162915 | .8600 |
| Bad-attended | .037668 | .045131 | .6284 |
| Good-distracted | .183673 | .146356 | .7100 |
| Bad-distracted | .088980 | .099942 | .7628 |

## Decision

Uniform Eye=.80 is substantially closer to the legacy ICA decisions and RSA
inference than Eye=.90, and it preserves the N300 and pre-specified ROI-level
conclusions. It still does not exactly reproduce S22/S35 component removal or
S19/S31 legacy filtering, and cluster masks remain non-identical. Therefore:

- automated Eye=.80 pipeline validity: **PASS**;
- exact legacy reproduction: **PARTIAL**;
- N300 and ROI conclusion stability: **PASS**;
- exact pointwise/cluster reproducibility: **PARTIAL**.

The Eye=.80 branch should remain a documented sensitivity reconstruction,
not silently replace canonical legacy results, until the remaining ICLabel
and filter provenance is resolved or the complete six-model analysis is
formally regenerated and adopted.
