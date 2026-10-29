"""Record exact local inputs and runtime for the separate six-model RSA audit.

Run after the MATLAB/PyTorch audit scripts. The manifest hashes input files,
not generated figures, and never modifies canonical results.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
N300 = REPO.parents[2]
WORK = REPO.parents[3] / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
OUT = REPO / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
MODELS = (
    "AlexNet-Places365", "AlexNet-ImageNet",
    "ResNet18-Places365", "ResNet18-ImageNet",
    "ResNet50-Places365", "ResNet50-ImageNet",
)


def digest(path: Path) -> dict:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            sha.update(chunk)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": stat.st_size,
        "sha256": sha.hexdigest(),
    }


def version(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT,
                                       timeout=30).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def main() -> None:
    inputs = []
    for subject in range(6, 40):
        inputs.append(N300 / "ERP_real_world(8)" / f"S{subject}.erp")
        for condition in ("att", "dst"):
            inputs.append(N300 / "Behavioral" / "real" /
                          f"N300_scenes_{condition}_global_{subject}_2019.csv")
    stimulus_order = [f"{number}{suffix}.jpg"
                      for suffix in ("a", "b") for number in range(1, 361)]
    images = [WORK / "scenes_all" / name for name in stimulus_order]
    assert len(images) == 720, f"Expected 720 ordered input JPEGs, found {len(images)}"
    inputs.extend(images)
    inputs.extend(sorted((REPO / "EEG_Preprocessing").glob("Code_Preprocess_EEG_data*.m")))
    inputs.append(REPO / "EEG_Preprocessing" / "channel_locations.txt")
    inputs.append(N300 / "bin_descriptor.txt")
    inputs.append(N300 / "binListerIndividualBins.txt")
    for model in MODELS:
        rdms = sorted((WORK / "RDM_files" / model).glob("*.mat"))
        if model.startswith("AlexNet"):
            rdms = [p for p in rdms if p.stem in
                    {"features_0", "features_3", "features_6", "features_8", "features_10"}]
        else:
            rdms = [p for p in rdms if p.stem != "fc"]
        assert len(rdms) == {"AlexNet": 5, "ResNet18": 17, "ResNet50": 49}[
            model.split("-")[0]], model
        inputs.extend(rdms)
        slug = model.lower().replace("-", "_")
        inputs.append(REPO / "RSA_Outputs" / "cache" /
                      f"RSA_timecourse_data_cache_{slug}_rdm.mat")
        inputs.append(WORK / f"{slug}_finetuned.pth.tar")
    inputs.extend(sorted(REPO.glob("Model_FineTuning/*.ipynb")))
    assert len({p.resolve() for p in inputs}) == len(inputs)
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing provenance inputs:\n" + "\n".join(missing))

    records = [digest(path) for path in inputs]
    script_records = [digest(path) for path in sorted(HERE.parent.glob("*.py"))]
    script_records += [digest(path) for path in sorted(HERE.parent.glob("*.m"))]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "Separate full six-model EEG-CNN RSA cache and normalization audit",
        "participant_ids": list(range(6, 40)),
        "conditions": ["good_attended", "bad_attended", "good_distracted", "bad_distracted"],
        "time_ms": {"start": -100, "step": 4, "stop": 596, "n": 175},
        "cnn_layers": {"AlexNet": 5, "ResNet18": 17, "ResNet50": 49},
        "cnn_rdm_stimulus_order": stimulus_order,
        "erp_bin_groups": {
            "good_attended": "1:360", "good_distracted": "361:720",
            "bad_attended": "721:1080", "bad_distracted": "1081:1440",
        },
        "primary_normalization": "zscore across all nonempty ERP bins, per scalp electrode and time point",
        "sensitivity_normalization": "none",
        "eeg_rdm": "1 - Spearman correlation across 26 scalp electrodes",
        "cnn_rdm": "1 - Spearman correlation across flattened Conv2d activations",
        "rsa": "Spearman correlation of strict lower triangles for matched, valid stimulus pairs",
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "matlab": version(["matlab", "-batch", "disp(version)"]),
        },
        "inputs": records,
        "scripts": script_records,
    }
    try:
        import torch
        import torchvision
        import scipy
        manifest["runtime"].update({
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "scipy": scipy.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        })
    except ImportError:
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "full_rebuild_provenance_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {destination}: {len(records)} input files, {len(script_records)} scripts")


if __name__ == "__main__":
    main()
