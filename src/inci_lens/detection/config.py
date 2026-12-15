"""Settings shared by the dataset builder and the training script (no heavy imports)."""

from pathlib import Path

CLASS_NAMES = ["ingredients"]


def write_dataset_yaml(folder: Path, class_names: list[str] | None = None) -> Path:
    """Write the YOLO dataset file of a folder holding images/ and labels/ (train and val).

    The path is absolute so that the same folder works wherever it was unpacked.
    """
    classes = class_names or CLASS_NAMES
    names = "\n".join(f"  {number}: {name}" for number, name in enumerate(classes))
    path = folder / "dataset.yaml"
    path.write_text(
        f"path: {folder.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return path
