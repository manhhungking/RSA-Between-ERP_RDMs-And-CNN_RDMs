r"""Re-extract endpoint CNN activations for all six model/pretraining pairs.

Run with the project's PyTorch environment; never writes model/RDM files:
  python RSA_scripts/Integrity_Audit/audit_cnn_feature_pairs.py
"""
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import spearmanr
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


repo = Path(__file__).resolve().parents[2]
summer = repo.parents[3]
work = summer / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
images = work / "scenes_all"
torch.set_num_threads(2)
assert torch.cuda.is_available(), "Exact notebook reproduction requires CUDA"
device = torch.device("cuda")
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.4548, 0.4673, 0.4480], [0.2186, 0.2170, 0.2328]),
])
configs = [
    ("AlexNet-Places365", "alexnet", "alexnet_places365_finetuned.pth.tar",
     ("features.0", "features.10")),
    ("AlexNet-ImageNet", "alexnet", "alexnet_imagenet_finetuned.pth.tar",
     ("features.0", "features.10")),
    ("ResNet18-Places365", "resnet18", "resnet18_places365_finetuned.pth.tar",
     ("conv1", "layer4.1.conv2")),
    ("ResNet18-ImageNet", "resnet18", "resnet18_imagenet_finetuned.pth.tar",
     ("conv1", "layer4.1.conv2")),
    ("ResNet50-Places365", "resnet50", "resnet50_places365_finetuned.pth.tar",
     ("conv1", "layer4.2.conv3")),
    ("ResNet50-ImageNet", "resnet50", "resnet50_imagenet_finetuned.pth.tar",
     ("conv1", "layer4.2.conv3")),
]
failed = []

for label, architecture, checkpoint_name, layer_names in configs:
    discrepancies = []
    model = getattr(models, architecture)(pretrained=False)
    if architecture == "alexnet":
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 6)
    else:
        model.fc = nn.Linear(model.fc.in_features, 6)
    model.load_state_dict(torch.load(work / checkpoint_name, map_location="cpu"))
    model = model.to(device).eval()
    rdm_folder = work / "RDM_files" / label
    captured = {}
    handles = []
    for name, module in model.named_modules():
        if name in layer_names:
            handles.append(module.register_forward_hook(
                lambda _module, _inputs, output, n=name:
                captured.__setitem__(n, output.detach().cpu())
            ))
    assert len(handles) == 2

    for suffix, image_numbers, indices in [("a", (2, 3), (2, 3)),
                                            ("b", (1, 4), (361, 364))]:
        # Match notebook's 32-image batches, not merely the audited pair.
        batch_names = [f"{i}{suffix}.jpg" for i in range(1, 33)]
        filenames = tuple(f"{i}{suffix}.jpg" for i in image_numbers)
        batch = torch.stack([transform(Image.open(images / name).convert("RGB"))
                             for name in batch_names]).to(device)
        with torch.no_grad():
            model(batch)
        for name in layer_names:
            vectors = captured[name].flatten(start_dim=1).numpy()[
                [image_numbers[0] - 1, image_numbers[1] - 1]
            ]
            independently_computed = 1.0 - float(spearmanr(vectors, axis=1).correlation)
            rdm_name = name.replace(".", "_")
            stored = sio.loadmat(rdm_folder / f"{rdm_name}.mat")[rdm_name]
            cached = float(stored[indices[0] - 1, indices[1] - 1])
            difference = independently_computed - cached
            print(f"{label} {name} {filenames[0]}/{filenames[1]}: "
                  f"features={vectors.shape[1]}, recomputed={independently_computed:.12f}, "
                  f"stored={cached:.12f}, delta={difference:.3g}")
            assert np.isfinite(independently_computed)
            discrepancies.append(abs(difference))
    if label == "AlexNet-ImageNet":
        # Device-sensitivity control for the only non-reproducing endpoint.
        model = model.cpu()
        cpu_batch = torch.stack([
            transform(Image.open(images / f"{i}a.jpg").convert("RGB"))
            for i in range(1, 33)
        ])
        with torch.no_grad():
            model(cpu_batch)
        cpu_vectors = captured["features.10"].flatten(start_dim=1).numpy()[[1, 2]]
        cpu_distance = 1.0 - float(spearmanr(cpu_vectors, axis=1).correlation)
        stored = sio.loadmat(rdm_folder / "features_10.mat")["features_10"]
        print(f"AlexNet-ImageNet CPU batch-32 deep-layer control: "
              f"recomputed={cpu_distance:.12f}, stored={stored[1, 2]:.12f}, "
              f"delta={cpu_distance - stored[1, 2]:.3g}")
    for handle in handles:
        handle.remove()
    del model, batch, captured
    torch.cuda.empty_cache()
    print(f"{label}: maximum absolute feature-to-RDM discrepancy {max(discrepancies):.9g}")
    if max(discrepancies) > 1e-10:
        failed.append((label, max(discrepancies)))

if failed:
    raise AssertionError(f"Feature-to-RDM mismatches: {failed}")
