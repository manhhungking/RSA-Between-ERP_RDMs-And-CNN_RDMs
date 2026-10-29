"""Read-only completion gate for the separate six-model integrity audit."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
MODELS = (
    "alexnet_places365", "alexnet_imagenet",
    "resnet18_places365", "resnet18_imagenet",
    "resnet50_places365", "resnet50_imagenet",
)
required = [
    "Full_RSA_Integrity_Report.md", "full_rebuild_provenance_manifest.json",
    "six_model_cache_and_normalization_summary.csv",
    "normalization_and_by_fdr_summary.csv",
    "timeonly_cluster_sensitivity_summary.csv",
    "delta_roi_cluster_sensitivity_summary.csv",
    "peak_and_coverage_sensitivity_summary.csv",
    "reliability_and_normalization_roi_summary.csv",
    "group_eeg_rdm_participant_half_reliability.mat",
    "group_reliability_direct_validation.mat",
    "eeg_rdm_normalization_structure.mat",
    "normalization_sensitivity_timecourses.pdf",
    "normalization_sensitivity_timecourses.png",
    "alexnet_imagenet_all_conv_alternate_summary.csv",
    "alexnet_alternate_cnn_cluster_summary.csv",
    "original_vs_rebuilt_cluster_mask_comparison.csv",
    "condition_roi_rebuilt_zscore/Condition_ROI_Attention_Representativeness_Results.xlsx",
    "condition_roi_rebuilt_raw/Condition_ROI_Attention_Representativeness_Results.xlsx",
]
for model in MODELS:
    required.extend((
        f"cache_rebuilt_zscore_{model}.mat",
        f"cache_rebuilt_raw_{model}.mat",
        f"comparison_{model}.mat",
        f"comparison_{model}_by_layer_condition_time.csv",
        f"normalization_and_by_fdr_{model}.mat",
        f"clusters_rebuilt_zscore_{model}.mat",
        f"clusters_rebuilt_raw_{model}.mat",
    ))
missing = [name for name in required if not (OUT / name).is_file()]
empty = [name for name in required if (OUT / name).is_file() and
         (OUT / name).stat().st_size == 0]
assert not missing and not empty, f"Missing: {missing}; empty: {empty}"
with (OUT / "six_model_cache_and_normalization_summary.csv").open() as stream:
    summary = list(csv.DictReader(stream))
assert len(summary) == 6
assert {row["model"].lower().replace("-", "_") for row in summary} == set(MODELS)
with (OUT / "erp_accepted_trials_per_bin_audit.csv").open() as stream:
    trials = list(csv.DictReader(stream))
assert [int(row["participant"]) for row in trials] == list(range(6, 40))
assert all(int(row["accepted_vs_nonzero_bin_mismatch"]) == 0 for row in trials)
assert all(int(row["max_accepted_trials_per_bin"]) == 1 for row in trials)
print(f"PASS: {len(required)} required audit outputs; 6 models; S6-S39 including S19")
