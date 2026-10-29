"""Independently rebuild disputed AlexNet-ImageNet CNN RDMs at layers 3/6/8.

Layer 10 was rebuilt by rebuild_alexnet_imagenet_final_rdm.py. Uses exactly
the notebook's 720-image order, stimulus-set normalization, CUDA, 32-image
batches, Conv2d output hooks, flatten, and SciPy Spearman correlation.
"""
from __future__ import annotations

import csv
import gc
from pathlib import Path

import numpy as np
from PIL import Image
import scipy.io as sio
from scipy.stats import spearmanr
import torch
from torch import nn
from torchvision import models, transforms


REPO = Path(__file__).resolve().parents[2]
WORK = REPO.parents[3] / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
OUT = REPO / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
LAYERS = (3, 6, 8)
torch.set_num_threads(2)
assert torch.cuda.is_available()
model = models.alexnet(pretrained=False)
model.classifier[6] = nn.Linear(model.classifier[6].in_features, 6)
model.load_state_dict(torch.load(WORK / "alexnet_imagenet_finetuned.pth.tar",
                                 map_location="cpu"))
model = model.cuda().eval()
transform = transforms.Compose([
    transforms.Resize((256, 256)), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.4548, 0.4673, 0.4480],
                         [0.2186, 0.2170, 0.2328]),
])
paths = [WORK / "scenes_all" / f"{number}{suffix}.jpg"
         for suffix in ("a", "b") for number in range(1, 361)]
assert all(path.is_file() for path in paths)
activations = {layer: [] for layer in LAYERS}
handles = [model.features[layer].register_forward_hook(
    lambda _mod, _inp, output, key=layer:
    activations[key].append(output.detach().cpu().flatten(start_dim=1).numpy()))
    for layer in LAYERS]
with torch.no_grad():
    for start in range(0, 720, 32):
        batch = torch.stack([transform(Image.open(path).convert("RGB"))
                             for path in paths[start:start + 32]]).cuda()
        model(batch)
        print(f"Extracted {min(start+32,720)}/720", flush=True)
for handle in handles:
    handle.remove()
del model, batch
torch.cuda.empty_cache()
rows = []
triangle = np.tril_indices(720, -1)
for layer in LAYERS:
    key = f"features_{layer}"
    features = np.concatenate(activations.pop(layer), axis=0)
    assert features.shape[0] == 720
    correlation, _ = spearmanr(features, axis=1)
    rebuilt = 1.0 - correlation
    np.fill_diagonal(rebuilt, 0.0)
    assert rebuilt.shape == (720, 720) and np.isfinite(rebuilt).all()
    stored = sio.loadmat(WORK / "RDM_files" / "AlexNet-ImageNet" /
                         f"{key}.mat")[key]
    discrepancy = np.abs(rebuilt[triangle] - stored[triangle])
    rows.append({
        "layer": key, "features": features.shape[1],
        "max_abs_rdm_delta": float(discrepancy.max()),
        "median_abs_rdm_delta": float(np.median(discrepancy)),
        "n_pairs_delta_gt_1e_10": int(np.count_nonzero(discrepancy > 1e-10)),
        "n_pairs": int(discrepancy.size),
    })
    sio.savemat(OUT / f"alexnet_imagenet_{key}_rebuilt.mat",
                {f"{key}_rebuilt": rebuilt}, do_compression=True)
    print(rows[-1], flush=True)
    del features, correlation, rebuilt, stored, discrepancy
    gc.collect()
with (OUT / "alexnet_imagenet_deep_rdm_rebuild_summary.csv").open(
        "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
