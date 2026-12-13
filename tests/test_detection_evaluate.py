import csv
import json
import sys

import numpy as np
import pytest

from inci_lens.detection import evaluate as ev


def test_load_test_keeps_only_the_frozen_test_photos(tmp_path) -> None:
    frozen = tmp_path / "frozen.csv"
    with frozen.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["code", "role", "origin", "rank"])
        writer.writerows([["111", "test", "test_annotated", 1], ["222", "extra", "reserve", 2]])
    box = {"xmin": 0.1, "ymin": 0.2, "xmax": 0.6, "ymax": 0.5}
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({c: {"status": "done", "box": box} for c in ("111", "222")}))

    samples = ev.load_test(frozen, annotations, tmp_path / "photos")

    assert [photo.name for photo, _ in samples] == ["111.jpg"]
    assert samples[0][1].tolist() == [[0.1, 0.2, 0.6, 0.5]]


def test_run_scores_any_predictor() -> None:
    truth = np.array([[0.1, 0.1, 0.5, 0.5]])
    samples = [("a.jpg", truth), ("b.jpg", truth)]

    def perfect(photo):
        return truth, np.array([0.9])

    results = ev.run(samples, perfect)

    assert ev.evaluate(results)["map50"] == pytest.approx(1.0)


def test_the_test_set_needs_the_final_flag(monkeypatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--model", "yolo", "--weights", "w.pt", "--split", "test"]
    )

    with pytest.raises(SystemExit, match="--final"):
        ev.main()
