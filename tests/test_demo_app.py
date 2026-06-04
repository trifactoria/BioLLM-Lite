from __future__ import annotations

from demo.app import (
    GenerationResult,
    format_generation_metrics,
    parse_layer_indexes,
    tokens_per_second,
)


def test_tokens_per_second_handles_zero_time() -> None:
    assert tokens_per_second(10, 0.0) == 0.0


def test_tokens_per_second_calculates_rate() -> None:
    assert tokens_per_second(20, 4.0) == 5.0


def test_parse_layer_indexes_for_demo() -> None:
    assert parse_layer_indexes("0, 2") == (0, 2)


def test_format_generation_metrics_includes_timing_and_patch_info() -> None:
    result = GenerationResult(
        completion="hello",
        raw_output="prompt hello",
        total_seconds=2.0,
        prompt_token_count=3,
        generated_token_count=8,
        tokens_per_second=4.0,
    )

    metrics = format_generation_metrics(
        label="BioMLP patched",
        result=result,
        patch_mode="pre_down_proj",
        patch_layers="0",
    )

    assert "BioMLP patched" in metrics
    assert "total generation time: 2.000s" in metrics
    assert "prompt tokens: 3" in metrics
    assert "generated tokens: 8" in metrics
    assert "tokens/sec: 4.00" in metrics
    assert "patch mode: pre_down_proj" in metrics
    assert "patch layers: 0" in metrics
