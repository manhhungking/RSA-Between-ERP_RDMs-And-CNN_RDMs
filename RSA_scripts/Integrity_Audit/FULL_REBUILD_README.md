# Full EEG–CNN RSA integrity audit

Run from the repository root with MATLAB R2023a and the project Python
environment (`py310`). Python CNN extraction requires the original local
checkpoints, 720 JPEGs, and a CUDA GPU. MATLAB reads the S6–S39 ERPsets from
`N300 1/ERP_real_world(8)` and the 142 CNN RDMs under the local stimulus tree.

The audit writes only to `RSA_Outputs/Integrity_Audit/Full_Rebuild`.
Canonical caches, figures, statistics, and manuscript files are read-only.
Large `.mat`/`.csv` outputs are ignored by the repository's `.gitignore`.

## Execution order

```powershell
python RSA_scripts/Integrity_Audit/audit_cnn_all_layer_pairs.py
python RSA_scripts/Integrity_Audit/rebuild_alexnet_imagenet_final_rdm.py
python RSA_scripts/Integrity_Audit/rebuild_alexnet_imagenet_deep_rdms.py
python RSA_scripts/Integrity_Audit/audit_erp_trials_per_bin.py
python RSA_scripts/Integrity_Audit/audit_erp_history.py
matlab -batch "run('RSA_scripts/Integrity_Audit/rebuild_all_six_rsa_caches.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/rebuild_alexnet_imagenet_alternate_cache.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/audit_alexnet_imagenet_alternate_all_conv.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/compare_normalization_and_by_fdr.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/rerun_timeonly_clusters_audit.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/rerun_alexnet_alternate_clusters.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/compare_cluster_masks_audit.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/summarize_peak_and_coverage_audit.m')"
$env:RSA_AUDIT_VARIANT='rebuilt_zscore'; matlab -batch "run('RSA_scripts/Integrity_Audit/Generate_Condition_ROI_Analysis_Audit.m')"
$env:RSA_AUDIT_VARIANT='rebuilt_raw'; matlab -batch "run('RSA_scripts/Integrity_Audit/Generate_Condition_ROI_Analysis_Audit.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/compare_condition_roi_workbooks.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/audit_eeg_normalization_structure.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/plot_normalization_sensitivity_timecourses.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/estimate_group_eeg_rdm_reliability.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/validate_group_reliability_direct.m')"
matlab -batch "run('RSA_scripts/Integrity_Audit/summarize_reliability_and_normalization.m')"
python RSA_scripts/Integrity_Audit/write_full_rebuild_manifest.py
python RSA_scripts/Integrity_Audit/verify_full_audit_outputs.py
```

The six standard rebuilt caches use the stored CNN RDMs after independent
checkpoint/RDM controls. The AlexNet–ImageNet alternative cache uses newly
extracted RDMs at its four disputed deep convolutional layers and is a
provenance sensitivity result, not a replacement cache.

The actual bin groups come from `N300 1/bin_descriptor.txt`: good-attended
1:360, good-distracted 361:720, bad-attended 721:1080, bad-distracted
1081:1440. Thus bins 1:720 are **good**, and 721:1440 are **bad**; treating
1:720 as all attended would mislabel the experiment.

FDR uses the project-wide one-sided test and Benjamini–Yekutieli family per
model (all layers × four conditions × 175 times). Temporal clustering uses
10,000 participant-wise sign flips, one-sided `t > tinv(.95,33)`, clusters of
at least two adjacent samples, summed `t` mass, and the largest mass across
layers within each condition as the permutation statistic. The audit holds
the sign flips fixed across original/rebuilt/raw comparisons (seed 20260907).
Condition ROI reruns use the existing procedure, seed 42, with all 34
participants in the primary analysis. The 33-participant row is a separately
labelled sensitivity analysis that excludes S19 by its ≥150 valid images per
condition rule. Group EEG RDM reliability uses 20 repeated, independent
17/17 participant halves (seed 20261026) and only image pairs with at least
two observed participants in each half. These splits do not estimate
within-participant trial reliability.
