"""Standardize and audit preprocessing in the primary CNN notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat


NOTEBOOKS = (
    "AlexNet-ImageNet.ipynb",
    "AlexNet-Places365.ipynb",
    "ResNet18-ImageNet.ipynb",
    "ResNet18-Places365.ipynb",
    "ResNet50-ImageNet.ipynb",
    "ResNet50-Places365.ipynb",
    "VGG16-ImageNet.ipynb",
    "VGG16-Places365.ipynb",
)

STIMULUS_MEAN = "[0.4548, 0.4673, 0.4480]"
STIMULUS_STD = "[0.2186, 0.2170, 0.2328]"
IMAGENET_MEAN = "[0.485, 0.456, 0.406]"
IMAGENET_STD = "[0.229, 0.224, 0.225]"


def active_code_lines(notebook: nbformat.NotebookNode) -> list[str]:
    lines: list[str] = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        lines.extend(
            line.strip()
            for line in cell.source.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return lines


def standardize(path: Path) -> bool:
    # Targeted text replacement preserves existing outputs and avoids unrelated
    # JSON churn in these large, already-executed notebooks.
    original = path.read_text(encoding="utf-8")
    updated = original.replace("transforms.Resize(256)", "transforms.Resize((256, 256))")
    updated = updated.replace("trn.Resize(256)", "trn.Resize((256, 256))")
    updated = updated.replace(
        f"transforms.Normalize({IMAGENET_MEAN}, {IMAGENET_STD})",
        f"transforms.Normalize({STIMULUS_MEAN}, {STIMULUS_STD})",
    )
    updated = updated.replace(
        f"trn.Normalize({IMAGENET_MEAN}, {IMAGENET_STD})",
        f"trn.Normalize({STIMULUS_MEAN}, {STIMULUS_STD})",
    )
    if path.name == "ResNet18-Places365.ipynb":
        updated = updated.replace(
            '    "gpu_files = [f for f in os.listdir(folder_gpu) '
            'if f.endswith(\\".mat\\")]\\n",',
            '    "gpu_files = (\\n",\n'
            '    "    [f for f in os.listdir(folder_gpu) '
            'if f.endswith(\\".mat\\")]\\n",\n'
            '    "    if os.path.isdir(folder_gpu)\\n",\n'
            '    "    else []\\n",\n'
            '    ")\\n",',
        )
    if updated != original:
        path.write_text(updated, encoding="utf-8")
    return updated != original


def audit(path: Path) -> tuple[int, int]:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    lines = active_code_lines(notebook)

    if path.name.startswith("VGG16-"):
        source = "\n".join(lines)
        required = (
            "image_dataset_from_directory",
            "tf.image.central_crop",
            STIMULUS_MEAN,
            STIMULUS_STD,
            'include_top=True',
            'get_layer("fc2")' if "ImageNet" in path.name else 'get_layer("drop_fc2")',
        )
        missing = [token for token in required if token not in source]
        forbidden = [
            token for token in ("ImageDataGenerator", "preprocess_input")
            if token in source
        ]
        if missing or forbidden:
            raise RuntimeError(
                f"VGG pipeline audit failed for {path.name}; "
                f"missing={missing}, forbidden={forbidden}"
            )
        return 1, 1

    resize_lines = [line for line in lines if ".Resize(" in line]
    normalization_lines = [line for line in lines if ".Normalize(" in line]
    random_augmentation_lines = [
        line
        for line in lines
        if any(
            token in line
            for token in (
                "RandomResizedCrop",
                "RandomHorizontalFlip",
                "RandomRotation",
                "ColorJitter",
                "RandomCrop",
                "RandomAffine",
                "AutoAugment",
                "RandAugment",
            )
        )
    ]

    bad_resize = [line for line in resize_lines if "Resize((256, 256))" not in line]
    bad_normalization = [
        line
        for line in normalization_lines
        if STIMULUS_MEAN not in line or STIMULUS_STD not in line
    ]
    errors = bad_resize + bad_normalization + random_augmentation_lines
    if errors:
        details = "\n  ".join(errors)
        raise RuntimeError(f"Preprocessing audit failed for {path.name}:\n  {details}")

    return len(resize_lines), len(normalization_lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate without modifying notebooks.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    for name in NOTEBOOKS:
        path = root / name
        changed = False if args.check else standardize(path)
        resize_count, normalization_count = audit(path)
        status = "updated" if changed else "already consistent"
        print(
            f"{name}: {status}; "
            f"active resize definitions={resize_count}, "
            f"active normalization definitions={normalization_count}"
        )


if __name__ == "__main__":
    main()
