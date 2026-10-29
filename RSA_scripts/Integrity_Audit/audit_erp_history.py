"""Check participant ERP provenance recorded inside all 34 ERPLAB ERPsets."""
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]
N300 = REPO.parents[2]
OUT = REPO / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
rows = []
for subject in range(6, 40):
    source = N300 / "ERP_real_world(8)" / f"S{subject}.erp"
    erp = loadmat(source, variable_names=["ERP"], struct_as_record=False,
                  squeeze_me=True)["ERP"]
    history = str(erp.history)
    times = np.asarray(erp.times, dtype=float).ravel()
    labels = [str(item.labels) for item in np.asarray(erp.chanlocs).ravel()]
    row = {
        "participant": subject,
        "erp_name": str(erp.erpname),
        "eeglab_2024_history": "eeglabvers = '2024.0'" in history,
        "eventlist_step": "pop_creabasiceventlist" in history,
        "epoch_minus100_to_600_pre_baseline": "pop_epochbin" in history and
            "[-100.0  600.0],  'pre'" in history,
        "artifact_step": "pop_artmwppth" in history and
            "'Channel',  4:29" in history and "'Threshold',  100" in history,
        "time_axis_exact": np.allclose(times, np.arange(-100, 597, 4), atol=1e-5),
        "srate": float(erp.srate),
        "channels_4_to_29": ";".join(labels[3:29]),
    }
    rows.append(row)
with (OUT / "erp_history_provenance_audit.csv").open(
        "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for key in ("eeglab_2024_history", "eventlist_step", "epoch_minus100_to_600_pre_baseline",
            "artifact_step", "time_axis_exact"):
    print(key, sum(row[key] for row in rows), "/34")
print("ERP sampling rates", sorted(set(row["srate"] for row in rows)))
assert all(row["time_axis_exact"] for row in rows)
