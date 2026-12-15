import json

import pytest

from inci_lens import tracking


def test_only_single_values_become_parameters() -> None:
    params = tracking.scalars({"epochs": 5, "name": "a", "best": {"cer": 0.1}, "history": [1]})

    assert params == {"epochs": "5", "name": "a"}


def test_numbers_skip_booleans_and_text() -> None:
    values = {"cer": 0.5, "photos": 80, "permissive": True, "reader": "x"}

    assert tracking.numbers(values) == {"cer": 0.5, "photos": 80.0}
    assert tracking.numbers({"cer": 0.5}, "best_") == {"best_cer": 0.5}


def test_importing_logs_each_run_once(tmp_path, monkeypatch) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setattr(tracking, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    model = tmp_path / "models" / "crnn-x"
    model.mkdir(parents=True)
    (model / "run_config.json").write_text(
        json.dumps(
            {
                "name": "crnn-x",
                "epochs": "2",
                "best": {"epoch": 2, "cer": 0.1, "wer": 0.2},
                "history": [{"epoch": 1, "loss": 3.0, "cer": 0.9}, {"epoch": 2, "loss": 1.0}],
            }
        )
    )
    reads = tmp_path / "reads"
    reads.mkdir()
    (reads / "crnn-x_dev.json").write_text(
        json.dumps({"scores": {"cer": 0.4, "wer": 0.6, "reader": "crnn-x", "photos": 14}})
    )

    first = tracking.import_runs(tmp_path / "models", reads)
    second = tracking.import_runs(tmp_path / "models", reads)

    assert (first, second) == (2, 0)
    mlflow.set_tracking_uri(tracking.TRACKING_URI)
    run = mlflow.search_runs(experiment_names=[tracking.TRAINING], output_format="list")[0]
    assert run.data.metrics["best_cer"] == 0.1
    assert mlflow.MlflowClient().get_metric_history(run.info.run_id, "loss")[0].value == 3.0
