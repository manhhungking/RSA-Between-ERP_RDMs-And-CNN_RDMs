"""Re-extract the disputed AlexNet-ImageNet final-convolution RDM.

Writes only RSA_Outputs/Integrity_Audit/Full_Rebuild. The notebook's CUDA,
batch size, image ordering, normalization, hook, flattening, and SciPy
Spearman operation are reproduced. Never modifies the canonical RDM.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import scipy
import scipy.io as sio
from scipy.stats import spearmanr
import torch
from torch import nn
from torchvision import models, transforms
import torchvision


repo = Path(__file__).resolve().parents[2]
summer = repo.parents[3]
work = summer / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
images = work / "scenes_all"
checkpoint = work / "alexnet_imagenet_finetuned.pth.tar"
stored_file = work / "RDM_files" / "AlexNet-ImageNet" / "features_10.mat"
output = repo / "RSA_Outputs" / "Integrity_Audit" / "Full_Rebuild"
output.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available(), "Notebook used CUDA; exact reproduction requires CUDA"
device = torch.device("cuda")
model = models.alexnet(pretrained=False)
model.classifier[6] = nn.Linear(model.classifier[6].in_features, 6)
model.load_state_dict(torch.load(checkpoint, map_location=device))
model = model.to(device).eval()
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.4548, 0.4673, 0.4480], [0.2186, 0.2170, 0.2328]),
])
paths = [images / f"{i}{suffix}.jpg" for suffix in ("a", "b")
         for i in range(1, 361)]
assert len(paths) == 720 and all(p.is_file() for p in paths)
activations = []
hook = model.features[10].register_forward_hook(
    lambda _module, _inputs, layer_output:
    activations.append(layer_output.detach().cpu().flatten(start_dim=1).numpy())
)
with torch.no_grad():
    for start in range(0, 720, 32):
        batch = torch.stack([
            transform(Image.open(p).convert("RGB"))
            for p in paths[start:start + 32]
        ]).to(device)
        model(batch)
        print(f"Extracted {min(start + 32, 720)}/720")
hook.remove()
features = np.concatenate(activations, axis=0)
assert features.shape == (720, 43264)
correlation, _ = spearmanr(features, axis=1)
rebuilt = 1.0 - correlation
np.fill_diagonal(rebuilt, 0.0)
assert rebuilt.shape == (720, 720) and np.isfinite(rebuilt).all()
stored = sio.loadmat(stored_file)["features_10"]
delta = rebuilt - stored
triangle = np.tril_indices(720, -1)
offdiag = np.abs(delta[triangle])
print(f"Full AlexNet-ImageNet features_10: max |RDM delta|={offdiag.max():.9g}, "
      f"median={np.median(offdiag):.9g}, count >1e-10={np.count_nonzero(offdiag > 1e-10)}/{len(offdiag)}")
sio.savemat(output / "alexnet_imagenet_features_10_rebuilt.mat",
            {"features_10_rebuilt": rebuilt}, do_compression=True)
manifest = {
    "source_notebook": "Model_FineTuning/AlexNet-ImageNet.ipynb",
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    "stored_rdm": str(stored_file),
    "stored_rdm_sha256": hashlib.sha256(stored_file.read_bytes()).hexdigest(),
    "image_order": "1a.jpg..360a.jpg,1b.jpg..360b.jpg",
    "image_folder": str(images),
    "transform": "Resize((256,256)); CenterCrop(224); ToTensor(); Normalize([0.4548,0.4673,0.4480],[0.2186,0.2170,0.2328])",
    "hook": "features.10 Conv2d output before next ReLU",
    "batch_size": 32,
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "scipy": scipy.__version__,
    "rdm_formula": "1 - scipy.stats.spearmanr(flattened_activations, axis=1).correlation",
    "max_abs_offdiag_delta": float(offdiag.max()),
    "median_abs_offdiag_delta": float(np.median(offdiag)),
    "count_abs_delta_gt_1e_10": int(np.count_nonzero(offdiag > 1e-10)),
    "n_offdiag_pairs": int(len(offdiag)),
}
(output / "alexnet_imagenet_features_10_rebuild_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
