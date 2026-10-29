"""Re-extract two independently selected image pairs at every CNN conv layer.

Uses the saved checkpoints, notebook preprocessing, CUDA, and 32-image batches.
This is a provenance probe, not a proof that every stored RDM entry matches.
"""
from __future__ import annotations

import csv
import gc
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import spearmanr
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
WORK = REPO.parents[3] / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
OUT = REPO / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
CONFIGS = (
    ("AlexNet-Places365", "alexnet"), ("AlexNet-ImageNet", "alexnet"),
    ("ResNet18-Places365", "resnet18"), ("ResNet18-ImageNet", "resnet18"),
    ("ResNet50-Places365", "resnet50"), ("ResNet50-ImageNet", "resnet50"),
)
EXPECTED = {"alexnet": 5, "resnet18": 17, "resnet50": 49}
torch.set_num_threads(2)
assert torch.cuda.is_available(), "Reproduction requires the notebook's CUDA path"
DEVICE = torch.device("cuda")
TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.4548, 0.4673, 0.4480],
                         [0.2186, 0.2170, 0.2328]),
])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, architecture in CONFIGS:
        model = getattr(models, architecture)(pretrained=False)
        if architecture == "alexnet":
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, 6)
        else:
            model.fc = nn.Linear(model.fc.in_features, 6)
        checkpoint = WORK / f"{label.lower().replace('-', '_')}_finetuned.pth.tar"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model = model.to(DEVICE).eval()
        rdm_dir = WORK / "RDM_files" / label
        conv_modules = [(name, module) for name, module in model.named_modules()
                        if isinstance(module, nn.Conv2d) and
                        (rdm_dir / f"{name.replace('.', '_')}.mat").is_file()]
        assert len(conv_modules) == EXPECTED[architecture], label
        captured = {}
        handles = [module.register_forward_hook(
            lambda _mod, _inp, output, key=name:
            captured.__setitem__(key, output.detach().cpu()))
            for name, module in conv_modules]
        for suffix, left, right, stored_left, stored_right in (
            ("a", 2, 3, 2, 3), ("b", 1, 4, 361, 364),
        ):
            batch = torch.stack([
                TRANSFORM(Image.open(WORK / "scenes_all" /
                                     f"{number}{suffix}.jpg").convert("RGB"))
                for number in range(1, 33)
            ]).to(DEVICE)
            with torch.no_grad():
                model(batch)
            for name, _module in conv_modules:
                vectors = captured[name].flatten(start_dim=1).numpy()[[left - 1, right - 1]]
                recomputed = 1.0 - float(spearmanr(vectors, axis=1).correlation)
                key = name.replace(".", "_")
                stored = sio.loadmat(WORK / "RDM_files" / label / f"{key}.mat")[key]
                target = float(stored[stored_left - 1, stored_right - 1])
                rows.append({
                    "model": label, "layer": key, "pair": f"{left}{suffix}/{right}{suffix}",
                    "features": vectors.shape[1], "recomputed_rdm": recomputed,
                    "stored_rdm": target, "difference": recomputed - target,
                    "absolute_difference": abs(recomputed - target),
                })
                assert np.isfinite(recomputed)
            captured.clear()
            del batch
        for handle in handles:
            handle.remove()
        del model, captured
        gc.collect()
        torch.cuda.empty_cache()
        own = [r for r in rows if r["model"] == label]
        print(f"{label}: {len(own)} layer-pair probes, "
              f"max |error|={max(r['absolute_difference'] for r in own):.9g}", flush=True)
    path = OUT / "cnn_all_layer_pair_probe.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}: {len(rows)} probes")


if __name__ == "__main__":
    main()
