"""Run a small deterministic sweep of baseline and BioMLP patch configs."""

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

from experiments.tiny_finetune import (
    DEFAULT_MODEL,
    TinyFinetuneConfig,
    run_tiny_finetune,
)


SWEEP_CONFIGS = [
    {
        "config_name": "baseline",
        "patch": False,
        "mode": "pre_down_proj",
        "patch_layers": (0,),
    },
    {
        "config_name": "post_mlp_layer_0",
        "patch": True,
        "mode": "post_mlp",
        "patch_layers": (0,),
    },
    {
        "config_name": "pre_down_proj_layer_0",
        "patch": True,
        "mode": "pre_down_proj",
        "patch_layers": (0,),
    },
    {
        "config_name": "pre_down_proj_layers_0_1",
        "patch": True,
        "mode": "pre_down_proj",
        "patch_layers": (0, 1),
    },
]


SUMMARY_FIELDS = [
    "config_name",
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
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="outputs/sweeps")
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shuffle-train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--train-repeat", type=int, default=3)
    return parser.parse_args()


def build_summary_row(
    *,
    config_name: str,
    metrics: dict[str, object],
    metrics_path: Path,
) -> dict[str, object]:
    return {
        "config_name": config_name,
        "patch": metrics["patch"],
        "mode": metrics["mode"],
        "patch_layers": ",".join(str(index) for index in metrics["patch_layers"]),
        "initial_eval_loss": metrics["initial_eval_loss"],
        "final_eval_loss": metrics["final_eval_loss"],
        "eval_loss_delta": metrics["eval_loss_delta"],
        "eval_loss_percent_change": metrics["eval_loss_percent_change"],
        "metrics_path": str(metrics_path),
    }


def write_sweep_summary(
    rows: list[dict[str, object]],
    output_dir: str | Path,
    timestamp: str,
) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"sweep_summary_{timestamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_path / f"sweep_summary_{timestamp}.json"
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []

    for sweep_config in SWEEP_CONFIGS:
        print(f"Running sweep config: {sweep_config['config_name']}")
        config = TinyFinetuneConfig(
            model=args.model,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            patch=bool(sweep_config["patch"]),
            patch_layers=tuple(sweep_config["patch_layers"]),
            mode=str(sweep_config["mode"]),
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            output_dir=args.output_dir,
            text_file=args.text_file,
            seed=args.seed,
            shuffle_train=args.shuffle_train,
            train_repeat=args.train_repeat,
        )
        metrics, metrics_path = run_tiny_finetune(config)
        rows.append(
            build_summary_row(
                config_name=str(sweep_config["config_name"]),
                metrics=metrics,
                metrics_path=metrics_path,
            )
        )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    csv_path, json_path = write_sweep_summary(rows, args.output_dir, timestamp)
    best = min(rows, key=lambda row: float(row["eval_loss_delta"]))
    print(f"sweep csv saved: {csv_path}")
    print(f"sweep json saved: {json_path}")
    print(f"best config by eval_loss_delta: {best['config_name']}")


if __name__ == "__main__":
    main()
