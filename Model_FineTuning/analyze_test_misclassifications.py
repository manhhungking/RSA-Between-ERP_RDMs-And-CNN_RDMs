"""Export image-level errors for the six primary fine-tuned CNNs.

The script evaluates the fixed 72-image test split used by the notebooks and
writes one Excel row per misclassified image and model. Stimulus filenames
follow the verified EEG convention ``<number>a.jpg`` = good exemplar and
``<number>b.jpg`` = bad exemplar.

Example
-------
python analyze_test_misclassifications.py

Use ``--checkpoint-dir`` when the fine-tuned weights are stored elsewhere.
"""

from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


SEED = 42
STIMULUS_MEAN = [0.4548, 0.4673, 0.4480]
STIMULUS_STD = [0.2186, 0.2170, 0.2328]

MODEL_SPECS = (
    ("AlexNet", "ImageNet", "alexnet_imagenet_finetuned.pth.tar"),
    ("AlexNet", "Places365", "alexnet_places365_finetuned.pth.tar"),
    ("ResNet18", "ImageNet", "resnet18_imagenet_finetuned.pth.tar"),
    ("ResNet18", "Places365", "resnet18_places365_finetuned.pth.tar"),
    ("ResNet50", "ImageNet", "resnet50_imagenet_finetuned.pth.tar"),
    ("ResNet50", "Places365", "resnet50_places365_finetuned.pth.tar"),
)


class ImageFolderWithPath(datasets.ImageFolder):
    """Return each image path alongside the transformed image and label."""

    def __getitem__(self, index: int):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return image, label, path


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Full 720-image ImageFolder used by training (scenes_all_6_categories).",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Notebook split file containing test_indices (dataset_split_indices.pkl).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory containing the six fine-tuned .pth.tar checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "Classification_Error_Analysis",
        help="Destination for the single Excel result workbook.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device; auto uses CUDA when available.",
    )
    return parser.parse_args()


def find_checkpoint_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        candidate_dirs = [explicit]
    else:
        script_dir = Path(__file__).resolve().parent
        candidate_dirs = [Path.cwd(), script_dir]
        # Expected layout in this project: .../Summer Internship/Stimulus/...
        for parent in script_dir.parents:
            candidate_dirs.append(
                parent / "Stimulus" / "scenes" / "placenet365-fine-tuned-RSA"
            )

    required = {spec[2] for spec in MODEL_SPECS}
    for candidate in candidate_dirs:
        candidate = candidate.expanduser().resolve()
        if candidate.is_dir() and required.issubset(
            {path.name for path in candidate.iterdir() if path.is_file()}
        ):
            return candidate

    checked = "\n  - ".join(str(path) for path in candidate_dirs)
    raise FileNotFoundError(
        "Could not find all six fine-tuned checkpoints. Checked:\n  - " + checked
    )


def build_model(architecture: str, n_classes: int) -> nn.Module:
    if architecture == "AlexNet":
        model = models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)
    elif architecture == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    elif architecture == "ResNet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("state_dict", "model_state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            checkpoint = checkpoint[key]
            break
    return {
        key.removeprefix("module."): value for key, value in checkpoint.items()
    }


def stimulus_metadata(path_text: str) -> tuple[str, int, str, int]:
    path = Path(path_text)
    match = re.fullmatch(r"(\d+)([ab])", path.stem, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(
            f"Unexpected stimulus filename {path.name!r}; expected <number>a/b.jpg."
        )
    number = int(match.group(1))
    suffix = match.group(2).lower()
    exemplar = "good" if suffix == "a" else "bad"
    cnn_index = number if exemplar == "good" else number + 360
    return path.name, number, exemplar, cnn_index


@torch.no_grad()
def evaluate_model(
    architecture: str,
    pretraining: str,
    checkpoint_path: Path,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
) -> list[dict]:
    model = build_model(architecture, len(class_names))
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    model.to(device).eval()

    rows: list[dict] = []
    for images, true_indices, paths in loader:
        probabilities = torch.softmax(model(images.to(device)), dim=1).cpu()
        confidences, predicted_indices = probabilities.max(dim=1)

        for true_idx, predicted_idx, confidence, probability, path_text in zip(
            true_indices.tolist(),
            predicted_indices.tolist(),
            confidences.tolist(),
            probabilities.tolist(),
            paths,
        ):
            image_id, stimulus_number, exemplar, cnn_index = stimulus_metadata(
                path_text
            )
            rows.append(
                {
                    "model": f"{architecture}-{pretraining}",
                    "architecture": architecture,
                    "pretraining": pretraining,
                    "image_id": image_id,
                    "stimulus_number": stimulus_number,
                    "cnn_stimulus_index": cnn_index,
                    "true_category": class_names[true_idx],
                    "predicted_category": class_names[predicted_idx],
                    "exemplar_label": exemplar,
                    "confidence": confidence,
                    "true_category_probability": probability[true_idx],
                    "correct": true_idx == predicted_idx,
                    "test_image_path": Path(path_text).as_posix(),
                }
            )
    return rows


def write_excel(output_path: Path, misclassified: pd.DataFrame) -> None:
    """Write the single reader-facing error table used by this analysis."""
    columns = {
        "architecture": "Model",
        "pretraining": "Pretraining",
        "image_id": "Image Name",
        "true_category": "True Category",
        "predicted_category": "Predicted Category",
        "exemplar_label": "Exemplar",
        "confidence": "Prediction Confidence",
        "true_category_probability": "True Category Probability",
        "test_image_path": "Image Path",
    }
    output = misclassified[list(columns)].rename(columns=columns)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Leave two rows for a reader-facing title and visual separation.
        output.to_excel(
            writer,
            sheet_name="Misclassified Images",
            index=False,
            startrow=2,
        )
        sheet = writer.sheets["Misclassified Images"]
        sheet.merge_cells("A1:I1")
        sheet["A1"] = "Misclassified Test Images by Model"
        sheet.freeze_panes = "A4"
        sheet.auto_filter.ref = f"A3:I{sheet.max_row}"
        sheet.sheet_view.showGridLines = False

        from openpyxl.styles import Alignment, Font, PatternFill

        header_fill = PatternFill("solid", fgColor="1F4E78")
        sheet["A1"].font = Font(name="Arial", size=14, bold=True, color="1F1F1F")
        sheet["A1"].alignment = Alignment(horizontal="center")
        for cell in sheet[3]:
            cell.fill = header_fill
            cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        for row in sheet.iter_rows(min_row=4):
            for cell in row:
                cell.font = Font(name="Arial", size=10)
        for cell in sheet["G"][3:] + sheet["H"][3:]:
            cell.number_format = "0.0000"

        widths = {
            "A": 14, "B": 14, "C": 16, "D": 18, "E": 20,
            "F": 12, "G": 22, "H": 24, "I": 95,
        }
        for column, width in widths.items():
            sheet.column_dimensions[column].width = width


def main() -> None:
    args = parse_args()
    checkpoint_dir = find_checkpoint_dir(args.checkpoint_dir)
    data_dir = (
        args.data_dir.expanduser().resolve()
        if args.data_dir is not None
        else checkpoint_dir / "scenes_all_6_categories"
    )
    split_file = (
        args.split_file.expanduser().resolve()
        if args.split_file is not None
        else checkpoint_dir / "dataset_split_indices.pkl"
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Full dataset directory does not exist: {data_dir}")
    if not split_file.is_file():
        raise FileNotFoundError(f"Saved split file does not exist: {split_file}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=STIMULUS_MEAN, std=STIMULUS_STD),
        ]
    )
    full_dataset = ImageFolderWithPath(data_dir, transform=transform)
    with split_file.open("rb") as handle:
        saved_splits = pickle.load(handle)
    if "test_indices" not in saved_splits:
        raise KeyError(f"{split_file} does not contain test_indices")
    test_indices = [int(index) for index in saved_splits["test_indices"]]
    dataset = Subset(full_dataset, test_indices)
    if len(full_dataset) != 720:
        raise ValueError(f"Expected 720 total images, found {len(full_dataset)} in {data_dir}")
    if len(dataset) != 72:
        raise ValueError(f"Expected 72 saved test indices, found {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_rows = []
    for architecture, pretraining, checkpoint_name in MODEL_SPECS:
        print(f"Evaluating {architecture}-{pretraining} ...", flush=True)
        all_rows.extend(
            evaluate_model(
                architecture,
                pretraining,
                checkpoint_dir / checkpoint_name,
                loader,
                full_dataset.classes,
                device,
            )
        )

    predictions = pd.DataFrame(all_rows)
    predictions = predictions.sort_values(
        ["model", "true_category", "stimulus_number", "exemplar_label"]
    ).reset_index(drop=True)
    misclassified = predictions.loc[~predictions["correct"]].copy()
    output_path = output_dir / "misclassified_images_by_model.xlsx"
    write_excel(output_path, misclassified)

    print(f"Saved {len(misclassified)} misclassified image-model rows to {output_path}")


if __name__ == "__main__":
    main()
