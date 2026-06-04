"""Small public-dataset benchmark for baseline or BioMLP-patched SmolLM2."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from datasets import load_dataset
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from biollm.patch_smollm import PATCH_MODE_CHOICES, patch_smollm_mlp


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_DATASET = "roneneldan/TinyStories"


@dataclass(frozen=True)
class DatasetBenchmarkConfig:
    model: str = DEFAULT_MODEL
    dataset: str = DEFAULT_DATASET
    train_samples: int = 128
    eval_samples: int = 64
    max_steps: int = 100
    eval_every: int = 10
    cache_dir: str | None = "models/hf"
    local_files_only: bool = False
    patch: bool = False
    patch_layers: tuple[int, ...] = (0,)
    mode: str = "pre_down_proj"
    seed: int = 42
    learning_rate: float = 1e-5
    max_length: int = 128
    output_dir: str = "outputs/dataset_benchmark"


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
    parser.add_argument("--patch", action="store_true")
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument("--mode", default="pre_down_proj", choices=PATCH_MODE_CHOICES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", default="outputs/dataset_benchmark")
    return parser.parse_args()


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must include at least one layer index")
    return indexes


def config_from_args(args: argparse.Namespace) -> DatasetBenchmarkConfig:
    return DatasetBenchmarkConfig(
        model=args.model,
        dataset=args.dataset,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        patch=args.patch,
        patch_layers=parse_layer_indexes(args.patch_layers),
        mode=args.mode,
        seed=args.seed,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        output_dir=args.output_dir,
    )


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_text(example: dict[str, object]) -> str:
    for key in ("text", "story", "instruction", "content"):
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for value in example.values():
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("dataset example does not contain a non-empty text field")


def load_text_samples(
    dataset_name: str,
    *,
    train_samples: int,
    eval_samples: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    total_samples = train_samples + eval_samples
    if train_samples <= 0 or eval_samples <= 0:
        raise ValueError("train_samples and eval_samples must be positive")

    dataset = load_dataset(dataset_name, split=f"train[:{total_samples}]")
    texts = [_extract_text(example) for example in dataset]
    if len(texts) < total_samples:
        raise ValueError(
            f"dataset returned {len(texts)} samples, expected {total_samples}"
        )

    rng = random.Random(seed)
    rng.shuffle(texts)
    return texts[:train_samples], texts[train_samples:total_samples]


def tokenize_texts(tokenizer, texts: list[str], max_length: int):
    tokenized = []
    for text in texts:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        tokenized.append({name: tensor for name, tensor in encoded.items()})
    return tokenized


def average_eval_loss(model, examples, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for example in examples:
            batch = {name: tensor.to(device) for name, tensor in example.items()}
            outputs = model(**batch, labels=batch["input_ids"])
            losses.append(float(outputs.loss.detach().cpu()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def save_metrics(metrics: dict[str, object], output_dir: str | Path, run_name: str) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / f"{run_name}_{metrics['timestamp']}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics_path


def run_dataset_benchmark(config: DatasetBenchmarkConfig) -> tuple[dict[str, object], Path]:
    if config.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if config.eval_every <= 0:
        raise ValueError("eval_every must be positive")

    set_seed(config.seed)
    device = choose_device()
    train_texts, eval_texts = load_text_samples(
        config.dataset,
        train_samples=config.train_samples,
        eval_samples=config.eval_samples,
        seed=config.seed,
    )

    load_kwargs = {
        "cache_dir": config.cache_dir,
        "local_files_only": config.local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(config.model, **load_kwargs)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(config.model, **load_kwargs)
    if config.patch:
        patch_smollm_mlp(
            model,
            layer_indexes=config.patch_layers,
            mode=config.mode,
        )
    model.to(device)
    model.train()

    train_examples = tokenize_texts(tokenizer, train_texts, config.max_length)
    eval_examples = tokenize_texts(tokenizer, eval_texts, config.max_length)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    eval_curve: list[dict[str, float | int]] = []
    initial_eval_loss = average_eval_loss(model, eval_examples, device)
    eval_curve.append({"step": 0, "eval_loss": initial_eval_loss})
    print(f"step 0 eval loss: {initial_eval_loss:.6f}")

    train_losses: list[float] = []
    for step in range(1, config.max_steps + 1):
        batch = train_examples[(step - 1) % len(train_examples)]
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**batch, labels=batch["input_ids"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
        train_losses.append(loss_value)
        print(f"step {step}/{config.max_steps} train loss: {loss_value:.6f}")

        if step % config.eval_every == 0 or step == config.max_steps:
            eval_loss = average_eval_loss(model, eval_examples, device)
            eval_curve.append({"step": step, "eval_loss": eval_loss})
            print(f"step {step} eval loss: {eval_loss:.6f}")

    final_eval_loss = float(eval_curve[-1]["eval_loss"])
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    metrics = {
        "timestamp": timestamp,
        "model": config.model,
        "dataset": config.dataset,
        "patch": config.patch,
        "patch_layers": list(config.patch_layers),
        "mode": config.mode,
        "seed": config.seed,
        "train_samples": config.train_samples,
        "eval_samples": config.eval_samples,
        "max_steps": config.max_steps,
        "eval_every": config.eval_every,
        "learning_rate": config.learning_rate,
        "max_length": config.max_length,
        "initial_eval_loss": initial_eval_loss,
        "final_eval_loss": final_eval_loss,
        "eval_loss_delta": final_eval_loss - initial_eval_loss,
        "train_losses": train_losses,
        "eval_curve": eval_curve,
    }
    run_name = "biomlp" if config.patch else "baseline"
    metrics_path = save_metrics(metrics, config.output_dir, run_name)
    print(f"metrics saved: {metrics_path}")
    return metrics, metrics_path


def main() -> None:
    run_dataset_benchmark(config_from_args(parse_args()))


if __name__ == "__main__":
    main()
