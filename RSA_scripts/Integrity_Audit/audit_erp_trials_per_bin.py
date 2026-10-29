"""Verify whether stimulus-specific ERPs permit within-participant split halves."""
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat


repo = Path(__file__).resolve().parents[2]
n300 = repo.parents[2]
output = repo / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
output.mkdir(parents=True, exist_ok=True)
rows = []
for subject in range(6, 40):
    source = n300 / "ERP_real_world(8)" / f"S{subject}.erp"
    erp = loadmat(source, variable_names=["ERP"], struct_as_record=False,
                  squeeze_me=True)["ERP"]
    accepted = np.asarray(erp.ntrials.accepted).ravel()
    rejected = np.asarray(erp.ntrials.rejected).ravel()
    assert accepted.size == rejected.size == 1440
    nonzero_waveform = np.any(np.asarray(erp.bindata) != 0, axis=(0, 1))
    assert nonzero_waveform.size == 1440
    validity_mismatch = int(np.count_nonzero(nonzero_waveform != (accepted > 0)))
    row = {
        "participant": subject,
        "accepted_bins": int(np.count_nonzero(accepted)),
        "max_accepted_trials_per_bin": int(np.max(accepted)),
        "bins_with_two_or_more_accepted_trials": int(np.count_nonzero(accepted >= 2)),
        "rejected_trials_total": int(np.sum(rejected)),
        "accepted_vs_nonzero_bin_mismatch": validity_mismatch,
    }
    rows.append(row)
    print(row)
with (output / "erp_accepted_trials_per_bin_audit.csv").open(
    "w", newline="", encoding="utf-8"
) as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("All participants including S19:", len(rows),
      "max accepted trials/bin:", max(r["max_accepted_trials_per_bin"] for r in rows),
      "bins with >=2 accepted trials:",
      sum(r["bins_with_two_or_more_accepted_trials"] for r in rows),
      "accepted/nonzero validity mismatches:",
      sum(r["accepted_vs_nonzero_bin_mismatch"] for r in rows))
assert all(r["accepted_vs_nonzero_bin_mismatch"] == 0 for r in rows)
