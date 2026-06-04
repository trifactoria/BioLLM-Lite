"""Hugging Face causal LM smoke test with optional IBNN MLP patching."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from biollm.patch_smollm import (
    PATCH_MODE_CHOICES,
    get_patched_layer_indexes,
    patch_smollm_mlp,
)


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_PROMPT = "Explain neural networks in one sentence."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Hugging Face model id to load. Defaults to "
            f"{DEFAULT_MODEL!r}; use this override if the default is unavailable."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum number of generated tokens.",
    )
    parser.add_argument(
        "--patch",
        action="store_true",
        help="Patch selected transformer MLP layers with BioMLPWrapper.",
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
        help="BioMLP patch mode to use when --patch is set.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory, for example models/hf.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model/tokenizer only from the local Hugging Face cache.",
    )
    return parser.parse_args()


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must include at least one layer index")
    return indexes


def main() -> None:
    args = parse_args()
    device = choose_device()
    patch_layers = parse_layer_indexes(args.patch_layers)

    try:
        load_kwargs = {
            "cache_dir": args.cache_dir,
            "local_files_only": args.local_files_only,
        }
        tokenizer = AutoTokenizer.from_pretrained(args.model, **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {args.model!r}. Try passing a different model id "
            "with --model."
        ) from exc

    if args.patch:
        patch_smollm_mlp(model, layer_indexes=patch_layers, mode=args.mode)
        print(f"Patched MLP layers: {get_patched_layer_indexes(model)}")
        print(f"Patch mode: {args.mode}")

    model.to(device)
    model.eval()

    inputs = tokenizer(DEFAULT_PROMPT, return_tensors="pt").to(device)

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    if tokenizer.eos_token_id is not None:
        generation_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    print(tokenizer.decode(output_ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
