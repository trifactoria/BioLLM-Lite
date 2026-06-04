"""Run BioMLP ablation controls across multiple seeds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiseed_compare import mean, parse_seeds, population_std
from experiments.tiny_finetune import (
    DEFAULT_MODEL,
    TinyFinetuneConfig,
    parse_layer_indexes,
    run_tiny_finetune,
)


ABLATION_CONFIGS = [
    {
        "config_name": "baseline",
        "patch": False,
        "mode": "identity",
    },
    {
        "config_name": "identity",
        "patch": True,
        "mode": "identity",
    },
    {
        "config_name": "lambda_zero_pre_down_proj",
        "patch": True,
        "mode": "lambda_zero",
    },
    {
        "config_name": "post_mlp",
        "patch": True,
        "mode": "post_mlp",
    },
    {
        "config_name": "pre_down_proj",
        "patch": True,
        "mode": "pre_down_proj",
    },
]

SUMMARY_FIELDS = [
    "config_name",
    # Primary quality metric: final held-out eval loss (lower is better).
    "mean_final_eval_loss",
    "std_final_eval_loss",
    "final_loss_win_count_vs_baseline",
    "mean_final_eval_loss_advantage_vs_baseline",
    # Secondary diagnostic metric: eval-loss delta (improvement from start).
    "mean_eval_delta",
    "std_eval_delta",
    "win_count_vs_baseline",
    "mean_advantage_vs_baseline",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="outputs/ablations")
    parser.add_argument("--text-file", default=None)
    parser.add_argument(
        "--shuffle-train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--train-repeat", type=int, default=3)
    return parser.parse_args()


def summarize_ablation(
    *,
    config_name: str,
    final_losses: list[float],
    baseline_final_losses: list[float],
    eval_deltas: list[float],
    baseline_eval_deltas: list[float],
) -> dict[str, object]:
    # Primary metric: final held-out eval loss. Advantage is positive when this
    # config reaches a lower final loss than the baseline on the same seed.
    final_advantages = [
        baseline_final - final
        for final, baseline_final in zip(
            final_losses,
            baseline_final_losses,
            strict=True,
        )
    ]
    final_loss_win_count = sum(
        1
        for final, baseline_final in zip(
            final_losses,
            baseline_final_losses,
            strict=True,
        )
        if final < baseline_final
    )

    # Secondary metric: eval-loss delta (improvement from each run's own start).
    # The patch shifts the starting loss, so a larger drop does not imply a
    # lower final loss; this is kept for diagnosis only.
    advantages = [
        delta - baseline_delta
        for delta, baseline_delta in zip(
            eval_deltas,
            baseline_eval_deltas,
            strict=True,
        )
    ]
    win_count = sum(
        1
        for delta, baseline_delta in zip(
            eval_deltas,
            baseline_eval_deltas,
            strict=True,
        )
        if delta < baseline_delta
    )
    return {
        "config_name": config_name,
        "mean_final_eval_loss": mean(final_losses),
        "std_final_eval_loss": population_std(final_losses),
        "final_loss_win_count_vs_baseline": final_loss_win_count,
        "mean_final_eval_loss_advantage_vs_baseline": mean(final_advantages),
        "mean_eval_delta": mean(eval_deltas),
        "std_eval_delta": population_std(eval_deltas),
        "win_count_vs_baseline": win_count,
        "mean_advantage_vs_baseline": mean(advantages),
    }


def write_ablation_outputs(
    *,
    summary_rows: list[dict[str, object]],
    runs: list[dict[str, object]],
    output_dir: str | Path,
    timestamp: str,
) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"ablation_summary_{timestamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = output_path / f"ablation_summary_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "summary": summary_rows,
        "runs": runs,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    patch_layers = parse_layer_indexes(args.patch_layers)

    runs: list[dict[str, object]] = []
    deltas_by_config: dict[str, list[float]] = {
        str(config["config_name"]): [] for config in ABLATION_CONFIGS
    }
    finals_by_config: dict[str, list[float]] = {
        str(config["config_name"]): [] for config in ABLATION_CONFIGS
    }

    for seed in seeds:
        for ablation_config in ABLATION_CONFIGS:
            config_name = str(ablation_config["config_name"])
            print(f"Running seed {seed}: {config_name}")
            config = TinyFinetuneConfig(
                model=args.model,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
                patch=bool(ablation_config["patch"]),
                patch_layers=patch_layers,
                mode=str(ablation_config["mode"]),
                max_steps=args.max_steps,
                learning_rate=args.learning_rate,
                output_dir=args.output_dir,
                text_file=args.text_file,
                seed=seed,
                shuffle_train=args.shuffle_train,
                train_repeat=args.train_repeat,
            )
            metrics, metrics_path = run_tiny_finetune(config)
            deltas_by_config[config_name].append(float(metrics["eval_loss_delta"]))
            finals_by_config[config_name].append(float(metrics["final_eval_loss"]))
            runs.append(
                {
                    "seed": seed,
                    "config_name": config_name,
                    "metrics_path": str(metrics_path),
                    "metrics": metrics,
                }
            )

    baseline_deltas = deltas_by_config["baseline"]
    baseline_finals = finals_by_config["baseline"]
    summary_rows = [
        summarize_ablation(
            config_name=str(config["config_name"]),
            final_losses=finals_by_config[str(config["config_name"])],
            baseline_final_losses=baseline_finals,
            eval_deltas=deltas_by_config[str(config["config_name"])],
            baseline_eval_deltas=baseline_deltas,
        )
        for config in ABLATION_CONFIGS
    ]

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    csv_path, json_path = write_ablation_outputs(
        summary_rows=summary_rows,
        runs=runs,
        output_dir=args.output_dir,
        timestamp=timestamp,
    )
    best = min(summary_rows, key=lambda row: float(row["mean_final_eval_loss"]))

    print(f"ablation csv saved: {csv_path}")
    print(f"ablation json saved: {json_path}")
    print(f"best config by mean_final_eval_loss (primary): {best['config_name']}")


if __name__ == "__main__":
    main()
