"""Fine-tune TrOCR on synthetic lines, and write the model and a run_config.json.

    uv run --extra trocr python -m inci_lens.reading.train_trocr --data data/synthetic/hard \
        --epochs 1 --limit 64 --batch 4 --name trocr-smoke

Same data layout, same holdout (last 5% of the lines) and same CER as the CRNN training, so that the
two readers can be compared. The lines should be packed at height 64 (`pack --height 64`).
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from inci_lens.reading.metrics import error_counts, rates
from inci_lens.reading.train_crnn import RUNS_DIR, pick_device, split_indices, without_seen_texts
from inci_lens.reading.trocr import MAX_TOKENS, TrocrReader, read_grey


class TextLines(Dataset):
    """Lines and their texts: a folder with the pictures and labels.csv."""

    def __init__(self, folder: Path, limit: int | None = None, split: str | None = None):
        import csv

        self.folder = Path(folder)
        with (self.folder / "labels.csv").open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if " ".join(row["text"].split())]
        if split:  # real lines only: the column says which products train and which validate
            rows = [row for row in rows if row["split"] == split]
        self.rows = rows[:limit]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple:
        row = self.rows[index]
        return read_grey(self.folder / row["file"]), " ".join(row["text"].split())


def make_collate(reader: TrocrReader):
    tokenizer = reader.processor.tokenizer

    def collate(batch):
        images, texts = zip(*batch, strict=True)
        labels = tokenizer(
            list(texts),
            padding="longest",
            max_length=MAX_TOKENS,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        labels[labels == tokenizer.pad_token_id] = -100  # not counted in the loss
        return reader.pixels(list(images)), labels, list(images), list(texts)

    return collate


def validate(reader: TrocrReader, loader) -> dict[str, float]:
    counts = []
    for _, _, images, texts in loader:
        for truth, text in zip(texts, reader.read(images), strict=True):
            counts.append(error_counts(truth, text))
    return rates(counts)


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    reader = TrocrReader.load(args.model, device)
    model, collate = reader.model, make_collate(reader)

    data = TextLines(args.data, limit=args.limit)
    train_ids, val_ids = split_indices(len(data))
    train_ids = without_seen_texts(data.rows, train_ids, val_ids)
    val_ids = val_ids[: args.val_lines]  # generating text is slow: follow progress on a few lines
    train_set, val_set = Subset(data, train_ids), Subset(data, val_ids)
    if args.real:
        # Real lines of the training products join the synthetic ones (repeated, they are few);
        # progress is followed on real lines of products never seen in training.
        real_train = TextLines(args.real, split="train")
        train_set = ConcatDataset([train_set] + [real_train] * args.real_repeat)
        val_set = TextLines(args.real, split="val")
        print(f"{len(real_train)} real train lines x{args.real_repeat}, {len(val_set)} real val")
    train_loader = DataLoader(
        train_set, args.batch, shuffle=True, collate_fn=collate, num_workers=args.workers
    )
    val_loader = DataLoader(val_set, args.batch, collate_fn=collate)
    if args.real:
        print("before fine-tuning, on real validation lines:", validate(reader, val_loader))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1
    )
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    output = RUNS_DIR / args.name
    output.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, started = 0.0, time.time()
        for step, (pixels, labels, _, _) in enumerate(train_loader, start=1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(pixel_values=pixels.to(device), labels=labels.to(device)).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
            if step % 50 == 0:
                elapsed = time.time() - started
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )
        scores = validate(reader, val_loader)
        history.append({"epoch": epoch, "loss": total / len(train_loader), **scores})
        print(history[-1], flush=True)
        if best is None or scores["cer"] < best["cer"]:
            best = {"epoch": epoch, **scores}
            reader.save(output / "best")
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
    parser.add_argument("--real", type=Path, help="folder of real lines (lines_export output)")
    parser.add_argument("--real-repeat", type=int, default=5, help="times real lines are repeated")
    parser.add_argument("--model", default="microsoft/trocr-small-printed")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--limit", type=int, help="use only the first lines (quick check)")
    parser.add_argument("--val-lines", type=int, default=300, help="lines used to follow progress")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available, else cpu)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--track", action="store_true", help="log the run in MLflow")
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(train(parse_args()))
