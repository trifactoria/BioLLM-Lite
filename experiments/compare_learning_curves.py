"""Run baseline and BioMLP dataset benchmarks and save learning-curve comparison."""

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

from experiments.benchmark_dataset import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    DatasetBenchmarkConfig,
    parse_layer_indexes,
    run_dataset_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument("--mode", default="pre_down_proj")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", default="outputs/learning_curves")
    return parser.parse_args()


def curve_by_step(metrics: dict[str, object]) -> dict[int, float]:
    return {
        int(point["step"]): float(point["eval_loss"])
        for point in metrics["eval_curve"]
    }


def write_curve_csv(
    *,
    baseline_metrics: dict[str, object],
    biomlp_metrics: dict[str, object],
    output_dir: str | Path,
    timestamp: str,
) -> Path:
    baseline_curve = curve_by_step(baseline_metrics)
    biomlp_curve = curve_by_step(biomlp_metrics)
    steps = sorted(set(baseline_curve) & set(biomlp_curve))

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / f"learning_curve_{timestamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step", "baseline_eval_loss", "biomlp_eval_loss"],
        )
        writer.writeheader()
        for step in steps:
            writer.writerow(
                {
                    "step": step,
                    "baseline_eval_loss": baseline_curve[step],
                    "biomlp_eval_loss": biomlp_curve[step],
                }
            )
    return csv_path


def write_comparison_json(
    *,
    baseline_metrics: dict[str, object],
    biomlp_metrics: dict[str, object],
    baseline_path: Path,
    biomlp_path: Path,
    curve_csv_path: Path,
    output_dir: str | Path,
    timestamp: str,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    comparison_path = output_path / f"learning_curve_comparison_{timestamp}.json"
    baseline_final = float(baseline_metrics["final_eval_loss"])
    biomlp_final = float(biomlp_metrics["final_eval_loss"])
    payload = {
        "timestamp": timestamp,
        "dataset": baseline_metrics["dataset"],
        "baseline_metrics_path": str(baseline_path),
        "biomlp_metrics_path": str(biomlp_path),
        "curve_csv_path": str(curve_csv_path),
        "baseline_initial_eval_loss": baseline_metrics["initial_eval_loss"],
        "biomlp_initial_eval_loss": biomlp_metrics["initial_eval_loss"],
        "baseline_final_eval_loss": baseline_final,
        "biomlp_final_eval_loss": biomlp_final,
        "baseline_eval_loss_delta": baseline_metrics["eval_loss_delta"],
        "biomlp_eval_loss_delta": biomlp_metrics["eval_loss_delta"],
        "biomlp_minus_baseline_final_eval_loss": biomlp_final - baseline_final,
        # Positive advantage means BioMLP reached the lower (better) final loss.
        "final_eval_loss_advantage_vs_baseline": baseline_final - biomlp_final,
        "final_loss_win_count_vs_baseline": int(biomlp_final < baseline_final),
        "baseline": baseline_metrics,
        "biomlp": biomlp_metrics,
    }
    comparison_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return comparison_path


def main() -> None:
    args = parse_args()
    patch_layers = parse_layer_indexes(args.patch_layers)

    base_config = DatasetBenchmarkConfig(
        model=args.model,
        dataset=args.dataset,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        patch=False,
        patch_layers=patch_layers,
        mode=args.mode,
        seed=args.seed,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        output_dir=args.output_dir,
    )
    biomlp_config = DatasetBenchmarkConfig(
        **{**base_config.__dict__, "patch": True}
    )

    print("Running baseline dataset benchmark")
    baseline_metrics, baseline_path = run_dataset_benchmark(base_config)
    print("Running BioMLP dataset benchmark")
    biomlp_metrics, biomlp_path = run_dataset_benchmark(biomlp_config)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    csv_path = write_curve_csv(
        baseline_metrics=baseline_metrics,
        biomlp_metrics=biomlp_metrics,
        output_dir=args.output_dir,
        timestamp=timestamp,
    )
    comparison_path = write_comparison_json(
        baseline_metrics=baseline_metrics,
        biomlp_metrics=biomlp_metrics,
        baseline_path=baseline_path,
        biomlp_path=biomlp_path,
        curve_csv_path=csv_path,
        output_dir=args.output_dir,
        timestamp=timestamp,
    )
    print(f"curve csv saved: {csv_path}")
    print(f"comparison json saved: {comparison_path}")
    baseline_final = float(baseline_metrics["final_eval_loss"])
    biomlp_final = float(biomlp_metrics["final_eval_loss"])
    print(f"baseline final eval loss: {baseline_final:.6f}")
    print(f"BioMLP final eval loss: {biomlp_final:.6f}")
    print(
        "final-loss advantage vs baseline (positive is better): "
        f"{baseline_final - biomlp_final:.6f}"
    )


if __name__ == "__main__":
    main()
