"""Compare baseline and IBNN-patched causal LM perplexity on a tiny sample."""

from __future__ import annotations

import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from biollm.patch_smollm import (
    PATCH_MODE_CHOICES,
    get_patched_layer_indexes,
    patch_smollm_mlp,
)


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEXT_SAMPLE = (
    "Biological neurons inspire simple computational experiments. "
    "A small language model can be patched without training to test whether "
    "a shape-preserving transformation changes next-token likelihoods."
)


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
        help="BioMLP patch mode for the patched model.",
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


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must include at least one layer index")
    return indexes


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def causal_lm_loss(model, tokenizer, text: str, device: torch.device) -> float:
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])

    return float(outputs.loss.detach().cpu())


def main() -> None:
    args = parse_args()
    patch_layers = parse_layer_indexes(args.patch_layers)
    device = choose_device()

    load_kwargs = {
        "cache_dir": args.cache_dir,
        "local_files_only": args.local_files_only,
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_kwargs)

    baseline_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **load_kwargs,
    ).to(device)
    baseline_model.eval()

    patched_model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    patch_smollm_mlp(patched_model, layer_indexes=patch_layers, mode=args.mode)
    print(f"Patched MLP layers: {get_patched_layer_indexes(patched_model)}")
    print(f"Patch mode: {args.mode}")
    patched_model.to(device)
    patched_model.eval()

    baseline_loss = causal_lm_loss(baseline_model, tokenizer, TEXT_SAMPLE, device)
    patched_loss = causal_lm_loss(patched_model, tokenizer, TEXT_SAMPLE, device)

    baseline_perplexity = math.exp(baseline_loss)
    patched_perplexity = math.exp(patched_loss)

    print(f"baseline loss: {baseline_loss:.6f}")
    print(f"baseline perplexity: {baseline_perplexity:.6f}")
    print(f"patched loss: {patched_loss:.6f}")
    print(f"patched perplexity: {patched_perplexity:.6f}")
    print(f"delta: {patched_perplexity - baseline_perplexity:.6f}")


if __name__ == "__main__":
    main()
