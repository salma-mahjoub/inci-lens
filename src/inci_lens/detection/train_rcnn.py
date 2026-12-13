"""Train a Faster R-CNN on the same photos and the same validation split as the YOLO baseline.

    uv run --extra train python -m inci_lens.detection.train_rcnn --small --no-pretrained \
        --epochs 1 --name smoke

The best epoch is chosen on the validation split by mAP@0.5, scored by the shared metrics.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inci_lens.detection.metrics import ImageResult, evaluate
from inci_lens.detection.rcnn import YoloFolderDataset, build_model, collate, detect, torch_device
from inci_lens.detection.train import RUNS_DIR, pick_device

WARMUP_STEPS = 200


def learning_rate_factor(step: int, total_steps: int) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def score_on(model: torch.nn.Module, dataset: YoloFolderDataset, device: str) -> dict:
    """Score the model on a split with the metrics shared by every detector."""
    loader = DataLoader(dataset, batch_size=8, collate_fn=collate, num_workers=2)
    results = []
    for images, targets in loader:
        found = detect(model, list(images), device)
        for image, target, (boxes, scores) in zip(images, targets, found, strict=True):
            height, width = image.shape[1:]
            truth = target["boxes"].numpy() / [width, height, width, height]
            results.append(ImageResult(truth, boxes, scores))
    return evaluate(results)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="use only N photos per split")
    parser.add_argument("--name", default="rcnn-baseline")
    parser.add_argument("--small", action="store_true", help="light backbone, for quick checks")
    parser.add_argument("--no-pretrained", action="store_true", help="do not download weights")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch_device(
        args.device or pick_device(torch.cuda.is_available(), torch.backends.mps.is_available())
    )
    save_dir = RUNS_DIR / args.name
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)

    train_set = YoloFolderDataset(args.data_dir, "train", train=True, limit=args.limit)
    val_set = YoloFolderDataset(args.data_dir, "val", limit=args.limit)
    loader = DataLoader(
        train_set,
        batch_size=args.batch,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = build_model(pretrained=not args.no_pretrained, small=args.small).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4,
    )
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, total_steps)
    )
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    use_cuda = scaler.is_enabled()

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in t.items()} for t in targets]
            with torch.autocast("cuda", enabled=use_cuda):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        scores = score_on(model, val_set, device)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **scores})
        print(f"epoch {epoch}/{args.epochs} loss {np.mean(losses):.3f} map50 {scores['map50']:.3f}")
        torch.save(model.state_dict(), save_dir / "weights" / "last.pt")
        if scores["map50"] > best:
            best = scores["map50"]
            torch.save(model.state_dict(), save_dir / "weights" / "best.pt")

    config = {key: str(value) for key, value in vars(args).items()}
    config.update(device_used=device, torch=torch.__version__, history=history)
    config["val_scores"] = max(history, key=lambda row: row["map50"])
    (save_dir / "run_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(json.dumps(config["val_scores"], indent=1))
    print(f"weights and config in {save_dir}")


if __name__ == "__main__":
    main()
