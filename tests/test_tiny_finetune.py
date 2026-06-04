from __future__ import annotations

import json

from experiments.run_tiny_comparison import save_comparison
from experiments.tiny_finetune import (
    TinyFinetuneConfig,
    build_metrics,
    load_training_texts,
    parse_layer_indexes,
    save_metrics,
)


def test_parse_layer_indexes() -> None:
    assert parse_layer_indexes("0, 2") == (0, 2)


def test_load_training_texts_from_builtin_examples() -> None:
    texts = load_training_texts()

    assert len(texts) > 1
    assert all(text.strip() for text in texts)


def test_save_metrics_writes_expected_json(tmp_path) -> None:
    config = TinyFinetuneConfig(max_steps=5, patch=True, patch_layers=(0,))
    metrics = build_metrics(
        config=config,
        initial_loss=2.0,
        final_loss=1.5,
        timestamp="20260102T030405Z",
    )

    metrics_path = save_metrics(metrics, tmp_path, "patched")

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_path.name == "patched_20260102T030405Z_metrics.json"
    assert saved["patch"] is True
    assert saved["patch_layers"] == [0]
    assert saved["initial_loss"] == 2.0
    assert saved["final_loss"] == 1.5
    assert saved["loss_delta"] == -0.5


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
