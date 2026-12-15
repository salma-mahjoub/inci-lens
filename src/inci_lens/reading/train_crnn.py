"""Train the CRNN on synthetic lines, and write the weights and a run_config.json.

    uv run --extra train python -m inci_lens.reading.train_crnn --data data/synthetic/realistic \
        --epochs 3 --limit 200 --name smoke

The last 5% of the lines are kept aside to follow the progress (CER on lines of the same kind as
the training ones). The real test is the reading of real photos, scored elsewhere.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from inci_lens.reading.crnn import CRNN, ctc_loss, read
from inci_lens.reading.dataset import LinesDataset, collate
from inci_lens.reading.lines import decode
from inci_lens.reading.metrics import error_counts, rates

RUNS_DIR = Path("runs/reading")
HOLDOUT = 0.05


def pick_device() -> str:
    """An NVIDIA GPU if there is one, else the processor.

    The Apple GPU ("mps") is left out of the default: with the CTC loss it ran out of memory on a
    Mac. It can still be asked for with --device mps.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_indices(size: int, holdout: float = HOLDOUT) -> tuple[list[int], list[int]]:
    """The first lines train, the last ones validate (the same for every level of realism)."""
    cut = size - max(1, int(size * holdout)) if size > 1 else size
    return list(range(cut)), list(range(cut, size))


def without_seen_texts(rows: list[dict], train_ids: list[int], val_ids: list[int]) -> list[int]:
    """Drop from training the lines whose text is also in validation (texts can repeat)."""
    held_out = {rows[i]["text"] for i in val_ids}
    return [i for i in train_ids if rows[i]["text"] not in held_out]


def validate(model, loader, device: str) -> dict[str, float]:
    counts = []
    for images, widths, targets, lengths in loader:
        texts, start = [], 0
        for n in lengths.tolist():
            texts.append(decode(targets[start : start + n].tolist()))
            start += n
        for truth, text in zip(texts, read(model, images.to(device), widths), strict=True):
            counts.append(error_counts(truth, text))
    return rates(counts)


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    data = LinesDataset(args.data, limit=args.limit)
    train_ids, val_ids = split_indices(len(data))
    train_ids = without_seen_texts(data.rows, train_ids, val_ids)
    train_loader = DataLoader(
        Subset(data, train_ids),
        args.batch,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.workers,
    )
    val_loader = DataLoader(Subset(data, val_ids), args.batch, collate_fn=collate)

    model = CRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps)

    output = RUNS_DIR / args.name
    output.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, started = 0.0, time.time()
        for step, (images, widths, targets, lengths) in enumerate(train_loader, start=1):
            loss = ctc_loss(model(images.to(device)), targets, widths, lengths)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if step % 50 == 0:  # a sign of life: an epoch can take several minutes
                elapsed = time.time() - started
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )
        scores = validate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": total / len(train_loader), **scores})
        print(history[-1], flush=True)
        if best is None or scores["cer"] < best["cer"]:
            best = {"epoch": epoch, **scores}
            torch.save(model.state_dict(), output / "best.pt")
    config = {**{k: str(v) for k, v in vars(args).items()}, "best": best, "history": history}
    (output / "run_config.json").write_text(json.dumps(config, indent=1))
    if args.track:
        from inci_lens.tracking import log_training

        log_training(args.name, config, output / "run_config.json")
    return best


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, help="use only the first lines (quick check)")
    parser.add_argument("--device", help="cpu, cuda or mps (default: cuda if available, else cpu)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--track", action="store_true", help="log the run in MLflow")
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(train(parse_args()))
