from __future__ import annotations

import json

from scripts.plot_results import (
    ablation_rows,
    advantages_over_baseline,
    chart_labels,
    chart_values,
    eval_loss_improvements,
    find_latest_file,
    load_latest_results,
)


def test_find_latest_file_uses_sorted_latest(tmp_path) -> None:
    older = tmp_path / "ablation_summary_20260101T000000Z.json"
    newer = tmp_path / "ablation_summary_20260102T000000Z.json"
    older.write_text("{}", encoding="utf-8")
    newer.write_text("{}", encoding="utf-8")

    assert find_latest_file(tmp_path, "ablation_summary_*.json") == newer


def test_load_latest_results_reads_ablation_and_multiseed(tmp_path) -> None:
    ablation_dir = tmp_path / "ablations"
    multiseed_dir = tmp_path / "multiseed"
    ablation_dir.mkdir()
    multiseed_dir.mkdir()
    ablation_path = ablation_dir / "ablation_summary_20260101T000000Z.json"
    multiseed_path = multiseed_dir / "multiseed_summary_20260101T000000Z.json"
    ablation_path.write_text(json.dumps({"summary": []}), encoding="utf-8")
    multiseed_path.write_text(json.dumps({"runs": []}), encoding="utf-8")

    ablation, multiseed, loaded_ablation_path, loaded_multiseed_path = (
        load_latest_results(ablation_dir=ablation_dir, multiseed_dir=multiseed_dir)
    )

    assert ablation == {"summary": []}
    assert multiseed == {"runs": []}
    assert loaded_ablation_path == ablation_path
    assert loaded_multiseed_path == multiseed_path


def test_ablation_chart_helpers_extract_labels_and_values() -> None:
    ablation = {
        "summary": [
            {
                "config_name": "baseline",
                "mean_eval_delta": -0.1,
                "mean_advantage_vs_baseline": 0.0,
            },
            {
                "config_name": "pre_down_proj",
                "mean_eval_delta": -0.2,
                "mean_advantage_vs_baseline": -0.1,
            },
        ]
    }
    rows = ablation_rows(ablation)

    assert chart_labels(rows) == ["Baseline", "BioMLP Inside MLP"]
    assert chart_values(rows, "mean_eval_delta") == [-0.1, -0.2]
    assert eval_loss_improvements(rows) == [0.1, 0.2]
    assert advantages_over_baseline(rows) == [-0.0, 0.1]
