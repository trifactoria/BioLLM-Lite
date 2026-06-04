"""Load a saved tiny-finetune checkpoint and generate from a prompt."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biollm.checkpointing import (  # noqa: E402
    load_biomlp_runtime_checkpoint,
    read_checkpoint_config,
)


DEFAULT_PROMPT = "Explain neural networks in one sentence."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def choose_device(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_prompt(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def load_checkpoint(
    checkpoint: str | Path,
    *,
    cache_dir: str | None,
    local_files_only: bool,
    device: torch.device,
):
    checkpoint_path = Path(checkpoint)
    config = read_checkpoint_config(checkpoint_path)
    checkpoint_type = config.get("checkpoint_type")
    if checkpoint_type == "baseline_hf":
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    elif checkpoint_type == "biomlp_runtime_state_dict":
        model, tokenizer, config = load_biomlp_runtime_checkpoint(
            checkpoint_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            map_location=device,
        )
    else:
        raise ValueError(f"unsupported checkpoint_type: {checkpoint_type}")

    model.to(device)
    model.eval()
    return model, tokenizer, config


def generate(model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device):
    formatted_prompt = format_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "repetition_penalty": 1.1,
    }
    if tokenizer.eos_token_id is not None:
        kwargs["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.eos_token_id

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **kwargs)
    elapsed = time.perf_counter() - start
    generated_ids = output_ids[0][prompt_tokens:]
    generated_tokens = int(generated_ids.shape[-1])
    completion = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    raw_output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if not completion:
        completion = "[empty completion / prompt echo]"
    tokens_per_second = generated_tokens / elapsed if elapsed > 0 else 0.0
    return completion, raw_output, prompt_tokens, generated_tokens, elapsed, tokens_per_second


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model, tokenizer, config = load_checkpoint(
        args.checkpoint,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        device=device,
    )
    completion, raw_output, prompt_tokens, generated_tokens, elapsed, rate = generate(
        model,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        device,
    )

    print(f"checkpoint: {args.checkpoint}")
    print(f"checkpoint type: {config['checkpoint_type']}")
    print(f"device: {device}")
    print(f"prompt tokens: {prompt_tokens}")
    print(f"generated tokens: {generated_tokens}")
    print(f"generation seconds: {elapsed:.3f}")
    print(f"tokens/sec: {rate:.2f}")
    print("completion:")
    print(completion)
    print("raw output:")
    print(raw_output)


if __name__ == "__main__":
    main()
