"""Save metadata for a patched BioLLM experiment without saving model weights."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from transformers import AutoModelForCausalLM

from biollm.patch_smollm import (
    PATCH_MODE_CHOICES,
    get_patched_layer_indexes,
    patch_smollm_mlp,
)


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model id to load. Defaults to {DEFAULT_MODEL!r}.",
    )
    parser.add_argument(
        "--patch-layers",
        default="0",
        help='Comma-separated layer indexes to patch. Defaults to "0".',
    )
    parser.add_argument(
        "--mode",
        default="post_mlp",
        choices=PATCH_MODE_CHOICES,
        help="BioMLP patch mode.",
    )
    parser.add_argument(
        "--lambda-value",
        type=float,
        default=-0.05,
        help="IBNN lambda value.",
    )
    parser.add_argument(
        "--p",
        type=float,
        default=10.0,
        help="IBNN tanh slope.",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=5,
        help="Number of IBNN fixed-point iterations.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory, for example models/hf.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model only from the local Hugging Face cache.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs",
        help="Root directory for metadata artifacts. Defaults to outputs.",
    )
    return parser.parse_args()


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must include at least one layer index")
    return indexes


def build_experiment_config(
    *,
    model_name: str,
    patch_layers: tuple[int, ...],
    patch_mode: str,
    lambda_value: float,
    p: float,
    num_iterations: int,
    timestamp: str,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "patch_layers": list(patch_layers),
        "patch_mode": patch_mode,
        "lambda_value": lambda_value,
        "p": p,
        "num_iterations": num_iterations,
        "timestamp": timestamp,
    }


def save_experiment_config(
    config: dict[str, object],
    output_root: str | Path = "outputs",
) -> Path:
    timestamp = str(config["timestamp"])
    output_dir = Path(output_root) / f"patched_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    config_path = output_dir / "experiment_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config_path


def main() -> None:
    args = parse_args()
    patch_layers = parse_layer_indexes(args.patch_layers)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    load_kwargs = {
        "cache_dir": args.cache_dir,
        "local_files_only": args.local_files_only,
    }
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    patch_smollm_mlp(
        model,
        layer_indexes=patch_layers,
        lambda_value=args.lambda_value,
        p=args.p,
        num_iterations=args.num_iterations,
        mode=args.mode,
    )

    config = build_experiment_config(
        model_name=args.model,
        patch_layers=tuple(get_patched_layer_indexes(model)),
        patch_mode=args.mode,
        lambda_value=args.lambda_value,
        p=args.p,
        num_iterations=args.num_iterations,
        timestamp=timestamp,
    )
    config_path = save_experiment_config(config, output_root=args.output_root)

    # Do not save the full model here. BioMLPWrapper changes runtime behavior
    # with a custom PyTorch module, so a normal HF/safetensors save would not be
    # architecture-compatible with standard runtimes such as Ollama or llama.cpp.
    print(f"metadata saved: {config_path}")
    print("full model weights not saved; BioMLP wrapper export is deferred")


if __name__ == "__main__":
    main()
