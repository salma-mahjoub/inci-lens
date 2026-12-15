"""Experiment tracking with MLflow: every training and every evaluation becomes a run.

The runs go to a local SQLite store (`runs/mlflow.db`, not versioned). Look at them with

    uv run --extra track mlflow ui --backend-store-uri sqlite:///runs/mlflow.db

Training on Kaggle or Colab has no MLflow: it writes a `run_config.json`, which `import_runs`
logs afterwards, so that every run, wherever it was made, ends up in the same place. Importing
twice does not duplicate anything.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

TRACKING_URI = "sqlite:///runs/mlflow.db"
TRAINING = "reading-training"
EVALUATION = "reading-evaluation"
DETECTION = "detection"
SCALAR_TYPES = (str, int, float, bool)


def scalars(values: Mapping) -> dict[str, str]:
    """Keep what MLflow takes as a parameter: short single values, as text."""
    return {key: str(value) for key, value in values.items() if isinstance(value, SCALAR_TYPES)}


def numbers(values: Mapping, prefix: str = "") -> dict[str, float]:
    """Keep the numeric values (not the booleans) as metrics."""
    return {
        f"{prefix}{key}": float(value)
        for key, value in values.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def log_run(
    experiment: str,
    name: str,
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    history: Sequence[Mapping] = (),
    artifacts: Sequence[Path] = (),
    source: str | None = None,
) -> bool:
    """Log one run. Return False when a run with the same `source` was already logged."""
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    if source is not None:
        found = mlflow.search_runs(
            experiment_names=[experiment],
            filter_string=f"tags.source = '{source}'",
            output_format="list",
        )
        if found:
            return False
    with mlflow.start_run(run_name=name, tags={"source": source} if source else None):
        mlflow.log_params(params)
        for step, row in enumerate(history, start=1):
            mlflow.log_metrics(numbers(row), step=int(row.get("epoch", step)))
        mlflow.log_metrics(dict(metrics))
        for path in artifacts:
            mlflow.log_artifact(str(path))
    return True


def log_training(name: str, config: Mapping, path: Path | None = None, source=None) -> bool:
    """A reading training: the arguments, the score of each epoch and the best one."""
    best = config.get("best", {})
    metrics = numbers(best, "best_")
    return log_run(
        TRAINING,
        name,
        scalars(config),
        metrics,
        config.get("history", ()),
        [path] if path else (),
        source,
    )


def log_evaluation(path: Path, source: str | None = None) -> bool:
    """A reading evaluation on photos, from the JSON written by the pipeline."""
    scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
    params = scalars(
        {k: v for k, v in scores.items() if k not in ("cer", "wer", "photos", "empty")}
    )
    return log_run(
        EVALUATION,
        path.stem,
        params,
        numbers(scores),
        artifacts=[path],
        source=source or f"evaluation:{path.name}",
    )


def log_detection(name: str, config: Mapping, path: Path | None = None) -> bool:
    """A detector training: its arguments and final validation scores."""
    return log_run(
        DETECTION,
        name,
        scalars(config),
        numbers(config.get("val_scores", {})),
        artifacts=[path] if path else (),
    )


def import_runs(models_dir: Path = Path("models"), runs_dir: Path = Path("runs/reading")) -> int:
    """Log every training config and evaluation file found on disk; return the new runs."""
    added = 0
    for config_path in sorted(models_dir.glob("*/run_config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        name = config_path.parent.name
        added += log_training(name, config, config_path, source=f"training:{name}")
    for result in sorted(runs_dir.glob("*.json")):
        if "scores" in json.loads(result.read_text(encoding="utf-8")):
            added += log_evaluation(result)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["import"], help="log the runs already on disk")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--runs", type=Path, default=Path("runs/reading"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    print(f"{import_runs(args.models, args.runs)} new runs logged in {TRACKING_URI}")


if __name__ == "__main__":
    main()
