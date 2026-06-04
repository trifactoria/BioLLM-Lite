"""Compare baseline and best BioMLP config across multiple random seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.tiny_finetune import (
    DEFAULT_MODEL,
    PATCH_MODE_CHOICES,
    TinyFinetuneConfig,
    parse_layer_indexes,
    run_tiny_finetune,
)


SUMMARY_FIELDS = [
    "seed",
    "run_type",
    "patch",
    "mode",
    "patch_layers",
    "initial_eval_loss",
    "final_eval_loss",
    "eval_loss_delta",
    "eval_loss_percent_change",
    "metrics_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument(
        "--mode",
        default="pre_down_proj",
        choices=PATCH_MODE_CHOICES,
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="outputs/multiseed")
    parser.add_argument("--text-file", default=None)
    parser.add_argument(
        "--shuffle-train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--train-repeat", type=int, default=3)
    return parser.parse_args()


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not seeds:
        raise ValueError("--seeds must include at least one integer seed")
    return seeds


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def population_std(values: list[float]) -> float:
    if len(values) == 1:
        return 0.0
    average = mean(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def calculate_final_loss_win_count(seed_results: list[dict[str, object]]) -> int:
    """Count seeds where the patched model has the lower (better) final loss.

    This is the primary quality metric: it compares the held-out eval loss the
    two models actually reach, not how far each one dropped from its own start.
    """

    return sum(
        1
        for result in seed_results
        if result["patched"]["final_eval_loss"]
        < result["baseline"]["final_eval_loss"]
    )


def calculate_win_count(seed_results: list[dict[str, object]]) -> int:
    """Count seeds where the patched model has the larger eval-loss drop.

    This delta-based win count is a secondary, diagnostic metric only. The patch
    shifts the model's starting loss, so a larger drop does not imply a lower
    final loss; prefer ``calculate_final_loss_win_count``.
    """

    return sum(
        1
        for result in seed_results
        if result["patched"]["eval_loss_delta"]
        < result["baseline"]["eval_loss_delta"]
    )


def aggregate_summary(seed_results: list[dict[str, object]]) -> dict[str, object]:
    baseline_finals = [
        float(result["baseline"]["final_eval_loss"]) for result in seed_results
    ]
    patched_finals = [
        float(result["patched"]["final_eval_loss"]) for result in seed_results
    ]
    # Advantage is positive when the patched model reaches a lower final loss.
    final_advantages = [
        baseline - patched
        for baseline, patched in zip(baseline_finals, patched_finals, strict=True)
    ]

    baseline_deltas = [
        float(result["baseline"]["eval_loss_delta"]) for result in seed_results
    ]
    patched_deltas = [
        float(result["patched"]["eval_loss_delta"]) for result in seed_results
    ]
    paired_deltas = [
        patched - baseline
        for baseline, patched in zip(baseline_deltas, patched_deltas, strict=True)
    ]

    return {
        # Primary quality metric: final held-out eval loss.
        "baseline_mean_final_eval_loss": mean(baseline_finals),
        "baseline_std_final_eval_loss": population_std(baseline_finals),
        "patched_mean_final_eval_loss": mean(patched_finals),
        "patched_std_final_eval_loss": population_std(patched_finals),
        "final_eval_loss_advantage_vs_baseline": mean(final_advantages),
        "final_loss_win_count_vs_baseline": calculate_final_loss_win_count(
            seed_results
        ),
        # Secondary diagnostic metric: eval-loss delta (improvement from start).
        "baseline_mean_eval_loss_delta": mean(baseline_deltas),
        "baseline_std_eval_loss_delta": population_std(baseline_deltas),
        "patched_mean_eval_loss_delta": mean(patched_deltas),
        "patched_std_eval_loss_delta": population_std(patched_deltas),
        "patched_minus_baseline_mean_delta": mean(paired_deltas),
        "delta_win_count": calculate_win_count(seed_results),
        "total_seeds": len(seed_results),
    }


def build_run_row(
    *,
    seed: int,
    run_type: str,
    metrics: dict[str, object],
    metrics_path: Path,
) -> dict[str, object]:
    return {
        "seed": seed,
        "run_type": run_type,
        "patch": metrics["patch"],
        "mode": metrics["mode"],
        "patch_layers": ",".join(str(index) for index in metrics["patch_layers"]),
        "initial_eval_loss": metrics["initial_eval_loss"],
        "final_eval_loss": metrics["final_eval_loss"],
        "eval_loss_delta": metrics["eval_loss_delta"],
        "eval_loss_percent_change": metrics["eval_loss_percent_change"],
        "metrics_path": str(metrics_path),
    }


def write_multiseed_outputs(
    *,
    rows: list[dict[str, object]],
    summary: dict[str, object],
    seed_results: list[dict[str, object]],
    output_dir: str | Path,
    timestamp: str,
) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"multiseed_summary_{timestamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_path / f"multiseed_summary_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        **summary,
        "runs": seed_results,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    patch_layers = parse_layer_indexes(args.patch_layers)

    rows: list[dict[str, object]] = []
    seed_results: list[dict[str, object]] = []

    for seed in seeds:
        print(f"Running seed {seed}: baseline")
        baseline_config = TinyFinetuneConfig(
            model=args.model,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            patch=False,
            patch_layers=patch_layers,
            mode=args.mode,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            output_dir=args.output_dir,
            text_file=args.text_file,
            seed=seed,
            shuffle_train=args.shuffle_train,
            train_repeat=args.train_repeat,
        )
        baseline_metrics, baseline_path = run_tiny_finetune(baseline_config)
        rows.append(
            build_run_row(
                seed=seed,
                run_type="baseline",
                metrics=baseline_metrics,
                metrics_path=baseline_path,
            )
        )

        print(f"Running seed {seed}: patched")
        patched_config = TinyFinetuneConfig(
            model=args.model,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            patch=True,
            patch_layers=patch_layers,
            mode=args.mode,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            output_dir=args.output_dir,
            text_file=args.text_file,
            seed=seed,
            shuffle_train=args.shuffle_train,
            train_repeat=args.train_repeat,
        )
        patched_metrics, patched_path = run_tiny_finetune(patched_config)
        rows.append(
            build_run_row(
                seed=seed,
                run_type="patched",
                metrics=patched_metrics,
                metrics_path=patched_path,
            )
        )

        seed_results.append(
            {
                "seed": seed,
                "baseline_metrics_path": str(baseline_path),
                "patched_metrics_path": str(patched_path),
                "baseline": baseline_metrics,
                "patched": patched_metrics,
                "final_eval_loss_advantage_vs_baseline": (
                    baseline_metrics["final_eval_loss"]
                    - patched_metrics["final_eval_loss"]
                ),
                "patched_minus_baseline_eval_delta": (
                    patched_metrics["eval_loss_delta"]
                    - baseline_metrics["eval_loss_delta"]
                ),
            }
        )

    summary = aggregate_summary(seed_results)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    csv_path, json_path = write_multiseed_outputs(
        rows=rows,
        summary=summary,
        seed_results=seed_results,
        output_dir=args.output_dir,
        timestamp=timestamp,
    )

    print(f"multiseed csv saved: {csv_path}")
    print(f"multiseed json saved: {json_path}")
    print("primary metric (final eval loss, lower is better):")
    print(
        "  baseline mean final eval loss: "
        f"{summary['baseline_mean_final_eval_loss']:.6f}"
    )
    print(
        "  patched mean final eval loss:  "
        f"{summary['patched_mean_final_eval_loss']:.6f}"
    )
    print(
        "  final-loss advantage vs baseline (positive is better): "
        f"{summary['final_eval_loss_advantage_vs_baseline']:.6f}"
    )
    print(
        "  final-loss win count: "
        f"{summary['final_loss_win_count_vs_baseline']}/{summary['total_seeds']}"
    )
    print("secondary metric (eval-loss delta from each model's own start):")
    print(
        "  patched mean eval delta: "
        f"{summary['patched_mean_eval_loss_delta']:.6f}"
    )
    print(
        "  delta win count: "
        f"{summary['delta_win_count']}/{summary['total_seeds']}"
    )


if __name__ == "__main__":
    main()
