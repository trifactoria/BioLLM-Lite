from __future__ import annotations

import csv
import json

from experiments.benchmark_dataset import save_metrics
from experiments.compare_learning_curves import write_curve_csv
from scripts.plot_learning_curves import load_curve_csv


def test_dataset_benchmark_metrics_save_and_load(tmp_path) -> None:
    metrics = {
        "timestamp": "20260102T030405Z",
        "dataset": "test/dataset",
        "eval_curve": [{"step": 0, "eval_loss": 1.0}],
    }

    metrics_path = save_metrics(metrics, tmp_path, "baseline")

    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_path.name == "baseline_20260102T030405Z.json"
    assert loaded["dataset"] == "test/dataset"
    assert loaded["eval_curve"][0]["eval_loss"] == 1.0


def test_write_curve_csv_and_load_roundtrip(tmp_path) -> None:
    baseline = {
        "eval_curve": [
            {"step": 0, "eval_loss": 2.0},
            {"step": 10, "eval_loss": 1.8},
        ]
    }
    biomlp = {
        "eval_curve": [
            {"step": 0, "eval_loss": 2.1},
            {"step": 10, "eval_loss": 1.7},
        ]
    }

    csv_path = write_curve_csv(
        baseline_metrics=baseline,
        biomlp_metrics=biomlp,
        output_dir=tmp_path,
        timestamp="20260102T030405Z",
    )

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    loaded_rows = load_curve_csv(csv_path)

    assert rows[0]["step"] == "0"
    assert rows[1]["baseline_eval_loss"] == "1.8"
    assert loaded_rows[1]["biomlp_eval_loss"] == 1.7
