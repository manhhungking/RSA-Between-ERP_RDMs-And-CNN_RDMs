# Full six-model EEG–CNN RSA integrity audit

**Scope.** AlexNet, ResNet18, and ResNet50 × Places365 and ImageNet; S6–S39
(including S19); four conditions; all 175 samples from −100 to 596 ms in
4-ms steps. All computations below read the canonical inputs and write to
this `Full_Rebuild` folder. No canonical cache, statistic, figure, or
manuscript file was overwritten. The reproducible run order is in
[FULL_REBUILD_README.md](../../../RSA_scripts/Integrity_Audit/FULL_REBUILD_README.md).

## Integrity verdict

The status is deliberately conservative. A matching checkpoint probe at two
image pairs in every layer does **not** prove every entry of a 720 × 720 RDM.

| Model–pretraining | Overall | Original RSA cache vs exact rebuild from stored RDMs | CNN RDM provenance |
|---|---|---|---|
| AlexNet–Places365 | **UNVERIFIED** end to end | **PASS**; max error 4.16e−17 | 10/10 layer–pair probes match; full RDMs not independently re-extracted |
| AlexNet–ImageNet | **FAIL** provenance | **PASS** relative to stored RDMs; max error 5.55e−17 | 8/10 deep-layer probes disagree; four deep RDMs independently rebuilt |
| ResNet18–Places365 | **FAIL** original cache | 34 discrepant cells at layer 4, good-attended, −100 ms; max error 0.0277101 | 34/34 layer–pair probes match |
| ResNet18–ImageNet | **UNVERIFIED** end to end | **PASS**; max error 4.16e−17 | 34/34 layer–pair probes match; full RDMs not re-extracted |
| ResNet50–Places365 | **FAIL** original cache | 1,112,179 discrepant cells; max error 4.31e−5 | 98/98 layer–pair probes match |
| ResNet50–ImageNet | **UNVERIFIED** end to end | **PASS**; max error 4.16e−17 | 98/98 layer–pair probes match; full RDMs not re-extracted |

The full original-versus-rebuilt difference is saved per participant in each
`comparison_*.mat`. Each `comparison_*_by_layer_condition_time.csv` gives
the maximum participant error at every layer, condition, and time point.
The [six-model summary](six_model_cache_and_normalization_summary.csv) gives
model-level maxima and cell counts. All 12 rebuilt standard caches
(z-scored and raw EEG) are `cache_rebuilt_*.mat` in this folder.

## Provenance and numerical controls

The source `N300 1/bin_descriptor.txt` defines
1:360 as **good-attended**, 361:720 as **good-distracted**, 721:1080 as
**bad-attended**, and 1081:1440 as **bad-distracted**. The assumption that
1:720 are all attended conflicts with this descriptor and the RSA scripts.
The EEG bins map to the 720 CNN image order `1a.jpg…360a.jpg,
1b.jpg…360b.jpg`; each participant/condition uses only observed bins and
the corresponding CNN stimulus IDs. The earlier
[stimulus-mapping audit](../RSA_Integrity_Audit_Report.md) checked ERP
`EVENTLIST` entries and the participant behavioral image lists for all 34
participants and found zero mapping failures. The new audit again verifies
each ERP has 30 channels, the 26 expected scalp labels at 4:29, 1,440 bins,
and the exact 175-sample axis. The ERP histories for all 34 include the same
event-list, −100:600-ms epoch with prestimulus baseline, and scalp-channel
artifact procedure; all report 250 Hz. These histories do not establish the
complete upstream raw-EEG preprocessing provenance.

All 34 ERPsets have zero disagreement between bins with accepted trials and
bins with nonzero waveforms. Every accepted bin has **one** trial at most;
S19 has 545 accepted bins and is included in every primary analysis. Thus
zero-filled missing bins were excluded **before** pair vectorization; a
legitimate zero dissimilarity between two valid stimuli remains eligible.
The [trial audit](erp_accepted_trials_per_bin_audit.csv) and
[ERP-history audit](erp_history_provenance_audit.csv) document this.

The six extraction notebooks specify 256 × 256 resize, 224 center crop,
stimulus-set mean `[0.4548, 0.4673, 0.4480]`, standard deviation
`[0.2186, 0.2170, 0.2328]`, CUDA batches of 32, direct `Conv2d` output
hooks, flattening, and Spearman RDMs. The audit used the local saved
checkpoints, PyTorch 1.12.1, torchvision 0.13.1, SciPy 1.11.2, and an RTX
3060 Laptop GPU. All 142 stored CNN RDMs are finite, symmetric 720 × 720
matrices, equal to `1 − RSM` to machine precision. An independent
checkpoint-based probe of **284 layer–image-pair values** reproduced 276 to
≤1.11e−16. The eight failures were the two image pairs at AlexNet–ImageNet
`features_3`, `_6`, `_8`, and `_10`; the other five model combinations matched
at every probed convolutional layer. A CPU batch-32 control differed much
more at its AlexNet final-layer pair, so CPU substitution does not resolve
the stored-RDM discrepancy. The exact historical extraction version or
checkpoint that produced those four archived RDMs remains unverified.

Re-extraction of **all 720 images** for the four disputed AlexNet–ImageNet
layers found maximum RDM differences of 2.20e−5 (`features_3`), 9.64e−5
(`features_6`), 1.26e−4 (`features_8`), and 2.08e−4 (`features_10`).
Nearly every off-diagonal image pair differs. The
`cache_alternate_cnn_*.mat` files use these four new RDMs as a **sensitivity
alternative**, not an approved replacement. With the original EEG
normalization, their participant-level RSA changes by at most 2.08e−5
(mean absolute change 1.67e−6). BY-FDR remains 103 significant cells,
Peak RSA changes from 0.012554 to 0.012555, and neither model nor ΔRSA
significant cluster mask changes. The [alternative statistics](alexnet_imagenet_all_conv_alternate_summary.csv),
[alternative cluster summary](alexnet_alternate_cnn_cluster_summary.csv),
and full alternate caches preserve this comparison.

The standard rebuild uses exact MATLAB `1 − corr(...,'Type','Spearman')`
for the 26-electrode EEG RDM, strict lower triangles of matching valid
stimuli, and Spearman RSA. A direct selected-cell computation using MATLAB
`corr` matched the optimized rank-dot-product implementation within
3.5e−18. The prior 576-case participant/layer/condition/time control and
self-RDM/shuffled-ID controls are documented in the earlier audit. For group
reliability, a separate matrix-with-NaNs implementation reproduced the
same 100-ms matched-pair counts and split correlations in four conditions
to at most 1.26e−6. This small numerical difference arises from distinct
floating-point accumulation orders before ranking nearly tied group
distances; it is far below the observed split variation.

The [provenance manifest](full_rebuild_provenance_manifest.json) hashes the
34 ERPsets, 68 participant behavioral files, 720 JPEGs, 142 CNN RDMs, six
checkpoints, six original caches, notebooks, bin metadata, preprocessing
files, and audit scripts (994 input files total). It records model/layer,
image-order, participant, condition, time, normalization, software, and
hardware settings.

## Cache discrepancy and affected inference

The ResNet18–Places365 issue affects exactly one baseline sample
(layer 4, good-attended, −100 ms) in all 34 participants. It entered the
`*_rdm.mat` cache by promotion of an older cache without recomputing its
contents. All other participant/layer/condition/time cells match the
rebuild to floating-point precision. The ResNet50–Places365 cache inherited
legacy values at its first 174 time points, while the 596-ms point was
recalculated: the latter matches the full rebuild to machine precision;
the legacy portion differs up to 4.31e−5. The exact upstream reason for
the legacy differences is not recoverable from the current files.

For both affected models, one-sided tests and the model-wide
Benjamini–Yekutieli FDR procedure yielded **no changed significance
decisions**. A deterministic 10,000-sign-flip cluster rerun applied the
same permutation schedule to original and rebuilt caches. The
[cluster-mask comparison](original_vs_rebuilt_cluster_mask_comparison.csv)
found **zero changed significant layer–time cells** in all four conditions
and in matched-architecture ΔRSA for both ResNet18 and ResNet50. Some
observed nonsignificant cluster intervals and p-values changed. Peak RSA
and poststimulus coverage were recalculated using the manuscript
definitions in the [peak/coverage table](peak_and_coverage_sensitivity_summary.csv):
ResNet18–Places365 is unchanged (0.012725; coverage 0.13833);
ResNet50–Places365 Peak RSA changes from approximately 0.013303 to
0.013302, while coverage remains 0.14102. The complete condition-ROI
procedure was rerun for both normalization arms with all 34 participants.
Against the canonical workbook, ResNet50–Places365 model ROI contrasts
changed at most 4.51e−7 in the mean and 0.0005 in permutation p;
**no BY decision changed**. The other five model-level ROI results match
to numerical precision. Separate ΔRSA cluster and 80–200/250–350-ms
summaries are in [delta ROI sensitivity](delta_roi_cluster_sensitivity_summary.csv).

## EEG normalization sensitivity

At each participant and time sample the original
`zscore(all_26_scalp_channels × all_nonempty_bins,0,2)` standardizes each
electrode **across all accepted images**, before the four conditions are
split. It therefore uses a different stimulus population when a
participant has rejected bins (545–720 accepted per participant). This is
not a simple scale change for 26-electrode Spearman RDMs: each electrode
receives its own offset and scale, so the rank ordering *across electrodes*
within an image can change.

The full raw-versus-z-scored rebuild covers all 34 × 4 × 175 cells for each
of the six layer inventories. Across all time points, the median Spearman
similarity of corresponding raw and z-scored EEG RDMs is 0.85–0.87 by
condition. In the two analysis ROIs it falls to roughly 0.78–0.80
(80–200 ms) and 0.69–0.71 (250–350 ms); median absolute dissimilarity
changes are about 0.23 and 0.30, respectively. Model-wide mean RSA is
0.00139–0.00214 with z-scoring but −0.00389 to −0.00093 without it;
mean absolute participant/layer/condition/time differences are
0.0129–0.0165. The mean temporal profiles have low or negative Spearman
correlations (−0.43 to +0.10). The [FDR comparison](normalization_and_by_fdr_summary.csv)
shows 34–299 BY-significant cells per model with the original z-score
and **zero** in every raw-ERP arm. Cluster coverage also falls sharply,
although a few raw-ERP clusters remain. Raw-ERP Peak RSA can be larger
because it is a maximum, despite the lack of BY-significant cells. Model
ROI contrasts have no BY-significant decision in either arm. The
[normalization figure](normalization_sensitivity_timecourses.pdf) and
[RDM-geometry summary](reliability_and_normalization_roi_summary.csv)
make these effects inspectable. This is a **sensitivity analysis**; the
audit does not select the normalization that increases RSA or significance.

## EEG reliability and noise ceiling

For every condition and time sample, 20 seeded 17/17 participant splits
formed independent **group-average EEG RDMs**. Only exactly matched image
pairs observed by at least two participants in *each* half entered each
correlation. Every split had at least 56,000 such pairs per condition.
The median participant-half Spearman reliability across the 80–200-ms
ROI is −0.00065 to 0.00291 across conditions; across 250–350 ms it is
−0.00107 to 0.00185. Every condition/ROI 5th–95th percentile range over
repeated splits and sampled time points spans zero (approximately −0.0076
to +0.0102 overall). These are descriptive split-stability ranges, **not**
independent-split confidence intervals. The complete time courses and
split assignments are in `group_eeg_rdm_participant_half_reliability.mat`.

This near-zero **group RDM** reliability is evidence that stimulus-pair
geometry is not stable under participant splitting with this estimator and
stimulus overlap. It cannot serve as a quantitative noise ceiling for
**individual-participant** EEG–CNN RSA. No participant has two accepted
trials for the same image/condition bin, so an independent-trial
within-participant reliability estimate cannot be obtained from these
ERPsets. Adjacent 4-ms samples were never treated as independent trials.
No noise ceiling is reported.

## Scientific assessment and remaining limits

The two verified cache defects are real, but their corrections do not
materially change poststimulus FDR calls, significant cluster masks,
condition ROI decisions, ΔRSA coverage, or Peak RSA. They therefore do
not explain the generally small reported correlations. The original EEG
z-score **materially changes** the EEG RDM geometry and the inferential
pattern, so normalization is a consequential methodological choice.
Participant-half group RDM reliability is near zero, making limited
neural representational reliability a plausible contributor, but this
analysis cannot apportion the weak RSA between noise and genuinely weak
EEG–CNN correspondence. The provenance of archived AlexNet–ImageNet deep
RDMs remains unresolved; the alternative extraction changed RSA only
slightly and did not change the tested significance masks. Full-matrix
checkpoint re-extraction for the other five CNN combinations and complete
upstream raw-EEG preprocessing provenance remain unverified. A biological
interpretation should state these limits instead of attributing weak RSA
primarily to EEG noise.
