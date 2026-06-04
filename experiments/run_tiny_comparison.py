"""Run baseline and patched tiny fine-tuning and save a comparison JSON."""

from __future__ import annotations

import argparse
import json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument(
        "--mode",
        default="pre_down_proj",
        choices=PATCH_MODE_CHOICES,
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", default="outputs/tiny_finetune")
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_comparison(
    comparison: dict[str, object],
    output_dir: str | Path,
    timestamp: str,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    comparison_path = output_path / f"comparison_{timestamp}.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2) + "\n",
        encoding="utf-8",
    )
    return comparison_path


def main() -> None:
    args = parse_args()
    patch_layers = parse_layer_indexes(args.patch_layers)

    base_config = TinyFinetuneConfig(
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
        seed=args.seed,
    )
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
        seed=args.seed,
    )

    print("Running baseline tiny fine-tune")
    baseline_metrics, baseline_path = run_tiny_finetune(base_config)

    print("Running patched tiny fine-tune")
    patched_metrics, patched_path = run_tiny_finetune(patched_config)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    comparison = {
        "timestamp": timestamp,
        "baseline_metrics_path": str(baseline_path),
        "patched_metrics_path": str(patched_path),
        "baseline": baseline_metrics,
        "patched": patched_metrics,
        "baseline_eval_loss_delta": baseline_metrics["eval_loss_delta"],
        "patched_eval_loss_delta": patched_metrics["eval_loss_delta"],
        "eval_delta_patched_minus_baseline": (
            patched_metrics["eval_loss_delta"] - baseline_metrics["eval_loss_delta"]
        ),
    }
    comparison_path = save_comparison(comparison, args.output_dir, timestamp)
    print(f"comparison saved: {comparison_path}")


if __name__ == "__main__":
    main()
