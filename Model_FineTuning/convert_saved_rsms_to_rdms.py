"""Convert saved layer-wise CNN Spearman RSMs to RDMs.

The source RSM files are retained. Existing RDM targets are replaced atomically.
Each output is ``1 - RSM`` with an explicitly zero diagonal.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


MODELS = (
    "AlexNet-ImageNet",
    "AlexNet-Places365",
    "ResNet18-ImageNet",
    "ResNet18-Places365",
    "ResNet50-ImageNet",
    "ResNet50-Places365",
)


def matrix_entry(mat_path: Path) -> tuple[str, np.ndarray]:
    entries = {
        key: np.asarray(value)
        for key, value in loadmat(mat_path).items()
        if not key.startswith("__")
    }
    square = [(key, value) for key, value in entries.items() if value.ndim == 2 and value.shape[0] == value.shape[1]]
    if len(square) != 1:
        raise ValueError(f"{mat_path}: expected one square matrix, found {len(square)}")
    return square[0]


def convert_tree(cnn_root: Path) -> None:
    source_root = cnn_root / "RSM_files"
    target_root = cnn_root / "RDM_files"
    total = 0

    for model in MODELS:
        source_dir = source_root / model
        target_dir = target_root / model
        files = sorted(source_dir.glob("*.mat"))
        if not files:
            raise FileNotFoundError(f"No layer RSM files found in {source_dir}")
        target_dir.mkdir(parents=True, exist_ok=True)

        for source_path in files:
            variable, rsm = matrix_entry(source_path)
            if not np.allclose(rsm, rsm.T, equal_nan=True, atol=1e-10):
                raise ValueError(f"{source_path}: RSM is not symmetric")

            rdm = 1.0 - rsm.astype(np.float64, copy=False)
            np.fill_diagonal(rdm, 0.0)
            target_path = target_dir / source_path.name
            temp_path = target_path.with_suffix(".tmp.mat")
            savemat(temp_path, {variable: rdm}, do_compression=True)
            os.replace(temp_path, target_path)
            total += 1

        print(f"{model}: wrote {len(files)} RDM files to {target_dir}")

    print(f"Done: converted {total} CNN layer matrices from RSM to RDM.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cnn_root",
        nargs="?",
        type=Path,
        default=Path(r"D:\Oulun\Summer Internship\Stimulus\scenes\placenet365-fine-tuned-RSA"),
        help="Folder containing RSM_files (RDM_files will be created beside it).",
    )
    args = parser.parse_args()
    convert_tree(args.cnn_root.resolve())


if __name__ == "__main__":
    main()
