from __future__ import annotations

import json

import pytest

from experiments.run_tiny_comparison import save_comparison
from experiments.multiseed_compare import (
    aggregate_summary,
    calculate_final_loss_win_count,
    calculate_win_count,
    parse_seeds,
)
from experiments.ablation_compare import summarize_ablation
from experiments.sweep_tiny import build_summary_row, write_sweep_summary
from experiments.tiny_finetune import (
    TinyFinetuneConfig,
    build_train_sequence,
    build_metrics,
    calculate_loss_delta,
    load_eval_texts,
    load_training_texts,
    parse_layer_indexes,
    save_metrics,
)


def test_parse_layer_indexes() -> None:
    assert parse_layer_indexes("0, 2") == (0, 2)


def test_parse_seeds() -> None:
    assert parse_seeds("1, 2,3") == (1, 2, 3)


def test_load_training_texts_from_builtin_examples() -> None:
    texts = load_training_texts()
    eval_texts = load_eval_texts()

    assert len(texts) >= 20
    assert len(eval_texts) >= 8
    assert all(text.strip() for text in texts)
    assert all(text.strip() for text in eval_texts)


def test_build_train_sequence_shuffle_is_deterministic_for_same_seed() -> None:
    texts = ["a", "b", "c", "d"]

    first = build_train_sequence(
        texts,
        train_repeat=3,
        shuffle_train=True,
        seed=7,
    )
    second = build_train_sequence(
        texts,
        train_repeat=3,
        shuffle_train=True,
        seed=7,
    )

    assert first == second
    assert sorted(first) == sorted(texts * 3)


def test_build_train_sequence_different_seeds_can_change_order() -> None:
    texts = ["a", "b", "c", "d", "e", "f"]

    first = build_train_sequence(
        texts,
        train_repeat=2,
        shuffle_train=True,
        seed=1,
    )
    second = build_train_sequence(
        texts,
        train_repeat=2,
        shuffle_train=True,
        seed=2,
    )

    assert first != second


def test_save_metrics_writes_expected_json(tmp_path) -> None:
    config = TinyFinetuneConfig(
        max_steps=5,
        patch=True,
        patch_layers=(0,),
        shuffle_train=True,
        train_repeat=3,
    )
    metrics = build_metrics(
        config=config,
        initial_train_loss=2.0,
        final_train_loss=1.5,
        initial_eval_loss=3.0,
        final_eval_loss=2.4,
        timestamp="20260102T030405Z",
    )

    metrics_path = save_metrics(metrics, tmp_path, "patched")

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_path.name == "patched_20260102T030405Z_metrics.json"
    assert saved["patch"] is True
    assert saved["patch_layers"] == [0]
    assert saved["initial_train_loss"] == 2.0
    assert saved["final_train_loss"] == 1.5
    assert saved["train_loss_delta"] == -0.5
    assert saved["train_example_count"] == len(load_training_texts()) * 3
    assert saved["eval_example_count"] == len(load_eval_texts())
    assert saved["shuffle_train"] is True
    assert saved["train_repeat"] == 3
    assert saved["initial_eval_loss"] == 3.0
    assert saved["final_eval_loss"] == 2.4
    assert saved["eval_loss_delta"] == -0.6000000000000001
    assert saved["eval_loss_percent_change"] == -20.000000000000004


def test_calculate_loss_delta_returns_delta_and_percent_change() -> None:
    delta, percent_change = calculate_loss_delta(4.0, 3.0)

    assert delta == -1.0
    assert percent_change == -25.0


def test_save_comparison_writes_expected_json(tmp_path) -> None:
    comparison = {
        "baseline": {"final_loss": 1.0},
        "patched": {"final_loss": 0.9},
    }

    comparison_path = save_comparison(
        comparison,
        output_dir=tmp_path,
        timestamp="20260102T030405Z",
    )

    saved = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert comparison_path.name == "comparison_20260102T030405Z.json"
    assert saved == comparison


def test_write_sweep_summary_writes_csv_and_json(tmp_path) -> None:
    metrics = {
        "patch": True,
        "mode": "pre_down_proj",
        "patch_layers": [0, 1],
        "initial_eval_loss": 3.0,
        "final_eval_loss": 2.5,
        "eval_loss_delta": -0.5,
        "eval_loss_percent_change": -16.6666666667,
    }
    row = build_summary_row(
        config_name="pre_down_proj_layers_0_1",
        metrics=metrics,
        metrics_path=tmp_path / "metrics.json",
    )

    csv_path, json_path = write_sweep_summary(
        [row],
        output_dir=tmp_path,
        timestamp="20260102T030405Z",
    )

    csv_text = csv_path.read_text(encoding="utf-8")
    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert "config_name,patch,mode,patch_layers" in csv_text
    assert saved_json[0]["config_name"] == "pre_down_proj_layers_0_1"
    assert saved_json[0]["patch_layers"] == "0,1"


def test_multiseed_aggregation_math_and_win_count() -> None:
    seed_results = [
        {
            "baseline": {"eval_loss_delta": -0.10, "final_eval_loss": 2.0},
            "patched": {"eval_loss_delta": -0.20, "final_eval_loss": 1.9},
        },
        {
            "baseline": {"eval_loss_delta": -0.30, "final_eval_loss": 2.5},
            "patched": {"eval_loss_delta": -0.25, "final_eval_loss": 2.6},
        },
        {
            "baseline": {"eval_loss_delta": -0.20, "final_eval_loss": 2.2},
            "patched": {"eval_loss_delta": -0.40, "final_eval_loss": 2.0},
        },
    ]

    summary = aggregate_summary(seed_results)

    # Primary metric: final eval loss.
    assert calculate_final_loss_win_count(seed_results) == 2
    assert summary["baseline_mean_final_eval_loss"] == pytest.approx(2.2333333333)
    assert summary["patched_mean_final_eval_loss"] == pytest.approx(2.1666666666)
    assert summary["final_eval_loss_advantage_vs_baseline"] == pytest.approx(
        0.0666666666
    )
    assert summary["final_loss_win_count_vs_baseline"] == 2
    # Secondary metric: eval-loss delta.
    assert calculate_win_count(seed_results) == 2
    assert summary["baseline_mean_eval_loss_delta"] == pytest.approx(-0.2)
    assert summary["patched_mean_eval_loss_delta"] == pytest.approx(-0.2833333333)
    assert summary["patched_minus_baseline_mean_delta"] == pytest.approx(-0.0833333333)
    assert summary["delta_win_count"] == 2
    assert summary["total_seeds"] == 3


def test_ablation_summary_compares_against_baseline() -> None:
    row = summarize_ablation(
        config_name="pre_down_proj",
        final_losses=[2.0, 2.1, 1.8],
        baseline_final_losses=[2.1, 2.0, 2.0],
        eval_deltas=[-0.2, -0.1, -0.4],
        baseline_eval_deltas=[-0.1, -0.2, -0.3],
    )

    assert row["config_name"] == "pre_down_proj"
    # Primary metric: final eval loss (lower is better).
    assert row["mean_final_eval_loss"] == pytest.approx(1.9666666666)
    assert row["final_loss_win_count_vs_baseline"] == 2
    assert row["mean_final_eval_loss_advantage_vs_baseline"] == pytest.approx(
        0.0666666666
    )
    # Secondary metric: eval-loss delta.
    assert row["mean_eval_delta"] == pytest.approx(-0.2333333333)
    assert row["win_count_vs_baseline"] == 2
    assert row["mean_advantage_vs_baseline"] == pytest.approx(-0.0333333333)
