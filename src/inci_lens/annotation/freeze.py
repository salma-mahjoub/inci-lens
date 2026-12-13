"""Freeze the final hand-annotated test set.

Rule, fixed before looking at any model result: keep every annotated "test_annotated" photo,
then fill up to 80 with the annotated reserves in the order of the frozen draw. Annotated
reserves beyond that are "extra": usable to tune, never to report a final score.
"""

import csv
from pathlib import Path

from inci_lens.annotation.prepare import TARGET, read_selection
from inci_lens.annotation.store import ANNOTATIONS_PATH, AnnotationStore

FROZEN_PATH = Path("splits/test_annotated_v1.csv")
COLUMNS = ["code", "role", "origin", "rank"]


def choose(items: list[dict], annotations: dict[str, dict], target: int = TARGET) -> list[dict]:
    """Return one row per annotated photo: role "test" (the first `target`) or "extra"."""
    valid = [item for item in items if annotations.get(item["code"], {}).get("status") == "done"]
    # "test_annotated" before "reserve", each in the order of the frozen draw.
    valid.sort(key=lambda item: (item["split"] != "test_annotated", item["rank"]))
    if len(valid) < target:
        raise ValueError(f"Only {len(valid)} annotated photos, {target} needed.")
    return [
        {
            "code": item["code"],
            "role": "test" if number < target else "extra",
            "origin": item["split"],
            "rank": item["rank"],
        }
        for number, item in enumerate(valid)
    ]


def read_frozen(path: Path = FROZEN_PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    if FROZEN_PATH.exists():
        raise SystemExit(f"{FROZEN_PATH} already exists: the test set is frozen.")
    rows = choose(read_selection(), AnnotationStore(ANNOTATIONS_PATH).load())
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FROZEN_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tests = [r for r in rows if r["role"] == "test"]
    print(
        f"{len(tests)} test photos ({sum(r['origin'] == 'reserve' for r in tests)} from reserves)"
    )
    print(f"{len(rows) - len(tests)} extra photos")
    print(f"written to {FROZEN_PATH}")


if __name__ == "__main__":
    main()
