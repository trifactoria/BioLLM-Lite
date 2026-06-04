"""Checkpoint helpers for baseline and BioMLP runtime experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from biollm.patch_smollm import patch_smollm_mlp


CHECKPOINT_CONFIG = "checkpoint_config.json"
BIOMLP_STATE = "biomlp_runtime_state.pt"


def write_checkpoint_config(output_dir: str | Path, config: dict[str, Any]) -> Path:
    """Write checkpoint metadata in a stable JSON file."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config_path = output_path / CHECKPOINT_CONFIG
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config_path


def read_checkpoint_config(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Read checkpoint metadata from ``checkpoint_config.json``."""

    config_path = Path(checkpoint_dir) / CHECKPOINT_CONFIG
    return json.loads(config_path.read_text(encoding="utf-8"))


def save_baseline_checkpoint(
    *,
    model,
    tokenizer,
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> Path:
    """Save a normal Hugging Face baseline checkpoint plus metadata."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    config = {
        **metadata,
        "checkpoint_type": "baseline_hf",
    }
    write_checkpoint_config(output_path, config)
    return output_path


def save_biomlp_checkpoint(
    *,
    model,
    tokenizer,
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> Path:
    """Save a BioMLP runtime checkpoint.

    This stores a PyTorch ``state_dict`` and patch metadata. It is intentionally
    not a standard Hugging Face checkpoint because ``BioMLPWrapper`` changes the
    model's runtime module graph.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path / BIOMLP_STATE)
    tokenizer.save_pretrained(output_path)

    config = {
        **metadata,
        "checkpoint_type": "biomlp_runtime_state_dict",
        "state_dict_file": BIOMLP_STATE,
    }
    write_checkpoint_config(output_path, config)
    return output_path


def load_biomlp_runtime_checkpoint(
    checkpoint_dir: str | Path,
    *,
    cache_dir: str | None = None,
    local_files_only: bool = False,
    map_location: str | torch.device = "cpu",
):
    """Load a BioMLP runtime checkpoint as a patched PyTorch model.

    The returned model depends on project Python code and is not a portable
    Hugging Face/Ollama/GGUF artifact.
    """

    checkpoint_path = Path(checkpoint_dir)
    config = read_checkpoint_config(checkpoint_path)
    if config.get("checkpoint_type") != "biomlp_runtime_state_dict":
        raise ValueError("checkpoint is not a BioMLP runtime state_dict checkpoint")

    base_model = str(config["base_model"])
    load_kwargs = {
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    patch_smollm_mlp(
        model,
        layer_indexes=tuple(config["patch_layers"]),
        lambda_value=float(config["lambda_value"]),
        p=float(config["p"]),
        num_iterations=int(config["num_iterations"]),
        mode=str(config["patch_mode"]),
    )
    state_path = checkpoint_path / str(config["state_dict_file"])
    state_dict = torch.load(state_path, map_location=map_location)
    model.load_state_dict(state_dict)
    return model, tokenizer, config
