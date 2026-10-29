# Corrected EEG-to-ERP reconstruction audit

## Scope and preservation

The corrected reconstruction used S6--S39 (N=34, including S19) and wrote only below
`EEG_Reprocessed_PaperMethod_2026`. The legacy `ERP_real_world(8)_raw`, raw/legacy EEG,
canonical RSA caches, figures, and manuscript were not modified. Raw 1000-Hz acquisition
files were not locally available, so the raw-to-ICA Step 0 remains **UNVERIFIED**; the
executed reconstruction begins from the existing 250-Hz datasets carrying ICA weights.

## Root cause and correction

The original automated Step 3 used the wrong trigger map `{5,10,1,2}` and was explicitly
limited to “global only.” Step-2 data actually contain four real-world triggers:

- `S 2` = good-attended
- `S 3` = bad-attended
- `S 10` = good-distracted
- `S 11` = bad-distracted

Each normally occurs 180 times (720 stimulus events total). This mapping was independently
verified by matching Step-2 event latencies to the backed-up legacy relabeled datasets for
S6, S19, and S39. The previous code retained only `S 2` and `S 10`, yielding 360 events and
causing empty good/bad condition blocks and NaN N300 contrasts.

`EEG_Preprocess_Step3_Core.m` now conserves source events, implements the verified
`bin_descriptor.txt` ranges (GA 1:360, GD 361:720, BA 721:1080, BD 1081:1440), requires
unique stimulus identities, and writes `step3_event_conservation.csv`. It never duplicates
missing events. S21 genuinely contains `[178,178,180,180]` source triggers (716 total);
all other participants contain 720. Corrected versus legacy event-code sequences match
exactly for 34/34 participants; the maximum latency difference is 0.5 sample.

## ERP comparison

- Channel labels/order: 34/34 match.
- Time axis: 34/34 match, `-100:4:596 ms`.
- Bin descriptions: 34/34 match.
- Median common valid bins: 713.
- Mean accepted-bin agreement: 0.9941 (range 0.8903--1.0000).
- Median waveform correlation: 0.98275 (mean 0.97127; range 0.89396--0.99247).
- Median RMSE: 1.9036 microvolts (mean 2.2630; maximum participant RMSE 5.3527).
- Largest isolated pointwise error: 91.33 microvolts; mean systematic offset across
  participants is approximately -0.0091 microvolts.

Median valid bins by condition (legacy / rebuilt) are GA 179/179, GD 179.5/179,
BA 180/179, and BD 179/179.

## N300 (LMFr/RMFr, 250--400 ms)

| Contrast | Legacy | Rebuilt | Published Center et al. (2024) |
|---|---:|---:|---:|
| Good-bad attended | M=0.6484, t(33)=4.336, one-sided p=.000064, dz=.744 | M=0.6187, t(33)=4.115, p=.000121, dz=.706 | t(33)=4.71, dz=.81 |
| Good-bad distracted | M=0.5688, t(33)=2.262, one-sided p=.01519, dz=.388 | M=0.5592, t(33)=2.283, p=.01450, dz=.392 | t(33)=2.20, dz=.38 |
| Attention interaction | M=0.0796, t(33)=0.271, two-sided p=.788, dz=.046 | M=0.0596, t(33)=0.206, p=.838, dz=.035 | t(33)=1.10, dz=.19 |

Rebuilt-minus-legacy changes are not statistically distinguishable for attended
good-bad (p=.425), distracted good-bad (p=.635), or the attention interaction (p=.651).
The published attention statistic is not exactly reproduced by either local ERPset version,
consistent with the previously documented difference between current ERP provenance and
the original OSF participant-amplitude analysis.

## Earliest remaining numerical divergence

Continuous-stage comparison shows 26/34 participants matching legacy manual outputs at
both ICA-removal and filtering stages. Six first diverge at ICA/component removal
(S13, S16, S21, S22, S35, S36), and two first diverge at band-pass filtering (S19, S31).
This participant-specific pattern demonstrates that the legacy manual processing was not
numerically uniform with the current automated ICLabel/filter execution. It is not caused
by the corrected event mapping.

Linear ICA back-projection recovered the exact removed components. Legacy versus rebuilt
removals were S13: IC2 vs none; S16: IC2+IC8 vs IC8; S21: IC4+IC15 vs IC4;
S22: IC1+IC9 vs none; S35: IC2+IC12 vs none; and S36: IC1 vs none. Legacy histories
show participant-specific Eye thresholds (.80 for S13/S16/S21, .75 for S22/S35, and
.90 for S36), whereas the automated branch uses a uniform .90 threshold. Current ICLabel
probabilities explain the first four differences; S35/S36 additionally indicate an
ICLabel version/classification or manual-flag difference.

For S19 and S31 the component-removed samples match legacy exactly, proving that their
earliest mismatch is filtering. Both histories nominally call 0.1-Hz high-pass followed by
50-Hz low-pass, but the legacy files were produced in an older EEGLAB/FIR execution
environment and exact filter coefficients/plugin versions were not persisted. These two
lower-level filter differences therefore remain unverified rather than being attributed
to a changed scientific filter specification.

## Verdict and RSA decision

- Event mapping: **PASS**.
- Epoch/bin/channel/time definitions and N300 conclusions: **PASS**.
- Exact legacy preprocessing reproduction: **PARTIAL** (8/34 continuous datasets diverge;
  raw Step 0 is unavailable for independent verification).
- Overall: **PARTIAL**.

The corrected ERPsets are valid as a separately documented automated sensitivity pipeline,
but they are not interchangeable with the legacy canonical ERPsets. Existing canonical RSA
does **not** need recomputation if it continues to use the preserved legacy ERPsets. If the
study elects to replace them with the corrected automated ERPsets, all affected EEG RDMs,
RSA caches, FDR, cluster permutation, delta-RSA, ROI, peak, and coverage results must be
recomputed. No rebuilt ERPset should be promoted to canonical before resolving or explicitly
accepting the eight participant-specific preprocessing divergences and the unavailable raw
Step-0 provenance.

## Machine-readable deliverables

See `EEG_Reprocessed_PaperMethod_2026/Validation_vs_legacy_raw/`:

- `participant_level_erp_comparison.csv`
- `event_identity_legacy_vs_rebuilt.csv`
- `continuous_stage_legacy_vs_rebuilt.csv`
- `n300_participant_amplitudes_250_400ms.csv`
- `n300_legacy_vs_rebuilt_statistics.csv`
- ERP/N300 comparison PDF and PNG figures

