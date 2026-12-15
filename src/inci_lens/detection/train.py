"""Train a YOLO detector on the ingredient-list boxes.

The same script runs on a laptop (quick check) and on Colab (real run). Every run writes
`run_config.json` next to its weights: arguments, library version, seed and final scores.

    uv run --extra train python -m inci_lens.detection.train --epochs 3 --fraction 0.1 --name smoke
"""

import argparse
import json
from pathlib import Path

from inci_lens.detection.config import write_dataset_yaml

RUNS_DIR = Path("runs/detect")
# Text is not symmetric: a mirrored list is not a real photo, so no horizontal flip.
AUGMENTATION = {"fliplr": 0.0, "flipud": 0.0}


def pick_device(cuda: bool, mps: bool) -> str:
    """Prefer an NVIDIA GPU, then the Apple GPU, then the processor."""
    if cuda:
        return "0"
    return "mps" if mps else "cpu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--weights", default="yolo26n.pt", help="pretrained model to start from")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of train photos used")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="0, mps or cpu; default: best available")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="yolo-baseline")
    parser.add_argument(
        "--class-name", default=None, help="single class name (default: ingredients)"
    )
    parser.add_argument("--track", action="store_true", help="log the run in MLflow")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Heavy imports here, so that the helpers above can be tested without PyTorch.
    import torch
    import ultralytics
    from ultralytics import YOLO

    device = args.device or pick_device(
        torch.cuda.is_available(), torch.backends.mps.is_available()
    )
    data = write_dataset_yaml(args.data_dir, [args.class_name] if args.class_name else None)
    model = YOLO(args.weights)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        seed=args.seed,
        deterministic=True,
        device=device,
        workers=args.workers,
        project=str(RUNS_DIR.resolve()),
        name=args.name,
        exist_ok=True,
        **AUGMENTATION,
    )
    save_dir = Path(model.trainer.save_dir)
    metrics = YOLO(save_dir / "weights" / "best.pt").val(data=str(data), device=device)
    scores = {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    config = {
        **{key: str(value) for key, value in vars(args).items()},
        "device_used": device,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "val_scores": scores,
    }
    (save_dir / "run_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    if args.track:
        from inci_lens.tracking import log_detection

        log_detection(args.name, config, save_dir / "run_config.json")
    print(json.dumps(scores, indent=1))
    print(f"weights and config in {save_dir}")


if __name__ == "__main__":
    main()
