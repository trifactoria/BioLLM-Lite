"""Tiny local fine-tuning run for baseline or BioMLP-patched causal LMs."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from biollm.checkpointing import save_baseline_checkpoint, save_biomlp_checkpoint
from biollm.patch_smollm import PATCH_MODE_CHOICES, patch_smollm_mlp


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_TEXTS = [
    "Instruction: Define a neural network.\nAnswer: A neural network is a model that learns patterns from examples.",
    "Instruction: Explain gradient descent briefly.\nAnswer: Gradient descent updates parameters to reduce prediction error.",
    "Instruction: What is a transformer?\nAnswer: A transformer is a neural architecture that uses attention to process token sequences.",
    "Instruction: Summarize biological inspiration in AI.\nAnswer: Biological systems can inspire useful computational mechanisms.",
    "Instruction: Write a Python list comprehension.\nAnswer: squares = [x * x for x in range(5)]",
    "Instruction: Explain a Python dictionary.\nAnswer: A dictionary stores key-value pairs for fast lookup.",
    "Instruction: Give a Linux command to list files.\nAnswer: Use ls to list files in the current directory.",
    "Instruction: Give a Linux command to show the current directory.\nAnswer: Use pwd to print the working directory.",
    "Instruction: Define a dataset.\nAnswer: A dataset is a collection of examples used for analysis or training.",
    "Instruction: Explain a mean value.\nAnswer: The mean is the sum of values divided by the number of values.",
    "Instruction: Explain overfitting briefly.\nAnswer: Overfitting happens when a model memorizes training data and generalizes poorly.",
    "Instruction: What is validation data?\nAnswer: Validation data is held out to check model behavior during development.",
    "Instruction: Give a concise reason to write tests.\nAnswer: Tests catch regressions and document expected behavior.",
    "Instruction: Explain step-by-step reasoning.\nAnswer: Step-by-step reasoning breaks a problem into smaller decisions.",
    "Instruction: Rewrite concisely: The model is able to make predictions.\nAnswer: The model predicts.",
    "Instruction: Name one Python package for arrays.\nAnswer: NumPy is commonly used for numerical arrays.",
    "Instruction: What does grep do?\nAnswer: grep searches text for matching patterns.",
    "Instruction: Explain a terminal pipeline.\nAnswer: A pipeline sends one command's output into another command.",
    "Instruction: What is a feature in data science?\nAnswer: A feature is an input variable used by a model.",
    "Instruction: What is a label in supervised learning?\nAnswer: A label is the target answer used for training.",
    "Instruction: Why keep explanations short?\nAnswer: Short explanations are easier to scan and verify.",
    "Instruction: What is an embedding?\nAnswer: An embedding maps an item to a vector representation.",
    "Instruction: What is a token?\nAnswer: A token is a text unit processed by a language model.",
    "Instruction: Explain cause and effect.\nAnswer: A cause is an event that helps produce an effect.",
]
DEFAULT_EVAL_TEXTS = [
    "Instruction: Describe attention in one sentence.\nAnswer: Attention lets a model weigh relevant tokens when forming a representation.",
    "Instruction: What does fine-tuning do?\nAnswer: Fine-tuning adapts a pretrained model to a smaller task-specific dataset.",
    "Instruction: Explain loss in language modeling.\nAnswer: Loss measures how well the model predicts the next tokens in a sequence.",
    "Instruction: What is a Python function?\nAnswer: A function is a reusable block of code that can accept inputs and return a result.",
    "Instruction: Give a Linux command to copy a file.\nAnswer: Use cp source destination to copy a file.",
    "Instruction: What is a data split?\nAnswer: A data split separates examples for training, validation, or testing.",
    "Instruction: Explain concise reasoning.\nAnswer: Concise reasoning states the key steps without unnecessary detail.",
    "Instruction: What is a model parameter?\nAnswer: A parameter is a learned value that affects model predictions.",
    "Instruction: What does sorting do?\nAnswer: Sorting arranges items into a chosen order.",
]


@dataclass(frozen=True)
class TinyFinetuneConfig:
    model: str = DEFAULT_MODEL
    cache_dir: str | None = "models/hf"
    local_files_only: bool = False
    patch: bool = False
    patch_layers: tuple[int, ...] = (0,)
    mode: str = "pre_down_proj"
    max_steps: int = 20
    learning_rate: float = 1e-5
    output_dir: str = "outputs/tiny_finetune"
    text_file: str | None = None
    max_length: int = 128
    seed: int = 42
    shuffle_train: bool = False
    train_repeat: int = 1
    lambda_value: float = -0.05
    p: float = 10.0
    num_iterations: int = 5
    save_checkpoint: bool = False
    checkpoint_dir: str = "checkpoints/tiny_finetune"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--patch", action="store_true")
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
    parser.add_argument("--shuffle-train", action="store_true")
    parser.add_argument("--train-repeat", type=int, default=1)
    parser.add_argument("--lambda-value", type=float, default=-0.05)
    parser.add_argument("--p", type=float, default=10.0)
    parser.add_argument("--num-iterations", type=int, default=5)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints/tiny_finetune")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> TinyFinetuneConfig:
    return TinyFinetuneConfig(
        model=args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        patch=args.patch,
        patch_layers=parse_layer_indexes(args.patch_layers),
        mode=args.mode,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        text_file=args.text_file,
        seed=args.seed,
        shuffle_train=args.shuffle_train,
        train_repeat=args.train_repeat,
        lambda_value=args.lambda_value,
        p=args.p,
        num_iterations=args.num_iterations,
        save_checkpoint=args.save_checkpoint,
        checkpoint_dir=args.checkpoint_dir,
    )


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must include at least one layer index")
    return indexes


def load_training_texts(text_file: str | None = None) -> list[str]:
    if text_file is None:
        return list(DEFAULT_TEXTS)

    text = Path(text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"text file is empty: {text_file}")

    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    return chunks if chunks else [text]


def load_eval_texts() -> list[str]:
    return list(DEFAULT_EVAL_TEXTS)


def build_train_sequence(
    texts: list[str],
    *,
    train_repeat: int,
    shuffle_train: bool,
    seed: int,
) -> list[str]:
    if train_repeat <= 0:
        raise ValueError("train_repeat must be positive")

    sequence = list(texts) * train_repeat
    if shuffle_train:
        rng = random.Random(seed)
        rng.shuffle(sequence)
    return sequence


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tokenize_texts(tokenizer, texts: list[str], max_length: int) -> list[dict[str, torch.Tensor]]:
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


def calculate_loss_delta(initial_loss: float, final_loss: float) -> tuple[float, float]:
    delta = final_loss - initial_loss
    if initial_loss == 0.0:
        percent_change = 0.0
    else:
        percent_change = (delta / initial_loss) * 100.0
    return delta, percent_change


def average_eval_loss(
    model,
    examples: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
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


def build_metrics(
    *,
    config: TinyFinetuneConfig,
    initial_train_loss: float,
    final_train_loss: float,
    initial_eval_loss: float,
    final_eval_loss: float,
    timestamp: str,
) -> dict[str, object]:
    train_loss_delta, _ = calculate_loss_delta(initial_train_loss, final_train_loss)
    eval_loss_delta, eval_loss_percent_change = calculate_loss_delta(
        initial_eval_loss,
        final_eval_loss,
    )
    return {
        "model": config.model,
        "patch": config.patch,
        "patch_layers": list(config.patch_layers),
        "mode": config.mode,
        "max_steps": config.max_steps,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "train_example_count": config.train_repeat * len(load_training_texts(config.text_file)),
        "eval_example_count": len(load_eval_texts()),
        "shuffle_train": config.shuffle_train,
        "train_repeat": config.train_repeat,
        "lambda_value": config.lambda_value,
        "p": config.p,
        "num_iterations": config.num_iterations,
        "initial_train_loss": initial_train_loss,
        "final_train_loss": final_train_loss,
        "train_loss_delta": train_loss_delta,
        "initial_eval_loss": initial_eval_loss,
        "final_eval_loss": final_eval_loss,
        "eval_loss_delta": eval_loss_delta,
        "eval_loss_percent_change": eval_loss_percent_change,
        "timestamp": timestamp,
    }


def save_metrics(
    metrics: dict[str, object],
    output_dir: str | Path,
    run_name: str,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = str(metrics["timestamp"])
    metrics_path = output_path / f"{run_name}_{timestamp}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics_path


def build_checkpoint_metadata(
    *,
    config: TinyFinetuneConfig,
    metrics: dict[str, object],
) -> dict[str, object]:
    return {
        "base_model": config.model,
        "patch_mode": config.mode,
        "patch_layers": list(config.patch_layers),
        "lambda_value": config.lambda_value,
        "p": config.p,
        "num_iterations": config.num_iterations,
        "training_steps": config.max_steps,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "shuffle_train": config.shuffle_train,
        "train_repeat": config.train_repeat,
        "eval_metrics": {
            "initial_eval_loss": metrics["initial_eval_loss"],
            "final_eval_loss": metrics["final_eval_loss"],
            "eval_loss_delta": metrics["eval_loss_delta"],
            "eval_loss_percent_change": metrics["eval_loss_percent_change"],
        },
        "metrics": metrics,
    }


def save_optional_checkpoint(
    *,
    config: TinyFinetuneConfig,
    model,
    tokenizer,
    metrics: dict[str, object],
) -> Path | None:
    if not config.save_checkpoint:
        return None

    run_name = "biomlp" if config.patch else "baseline"
    checkpoint_path = (
        Path(config.checkpoint_dir) / f"{run_name}_{metrics['timestamp']}"
    )
    metadata = build_checkpoint_metadata(config=config, metrics=metrics)
    if config.patch:
        return save_biomlp_checkpoint(
            model=model,
            tokenizer=tokenizer,
            output_dir=checkpoint_path,
            metadata=metadata,
        )

    return save_baseline_checkpoint(
        model=model,
        tokenizer=tokenizer,
        output_dir=checkpoint_path,
        metadata=metadata,
    )


def run_tiny_finetune(config: TinyFinetuneConfig) -> tuple[dict[str, object], Path]:
    if config.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if config.train_repeat <= 0:
        raise ValueError("train_repeat must be positive")

    set_deterministic_seed(config.seed)
    device = choose_device()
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
            lambda_value=config.lambda_value,
            p=config.p,
            num_iterations=config.num_iterations,
            mode=config.mode,
        )

    model.to(device)
    model.train()

    train_texts = build_train_sequence(
        load_training_texts(config.text_file),
        train_repeat=config.train_repeat,
        shuffle_train=config.shuffle_train,
        seed=config.seed,
    )
    examples = tokenize_texts(
        tokenizer,
        train_texts,
        max_length=config.max_length,
    )
    eval_examples = tokenize_texts(
        tokenizer,
        load_eval_texts(),
        max_length=config.max_length,
    )
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    initial_eval_loss = average_eval_loss(model, eval_examples, device)
    print(f"initial eval loss: {initial_eval_loss:.6f}")

    losses: list[float] = []
    for step in range(1, config.max_steps + 1):
        batch = examples[(step - 1) % len(examples)]
        batch = {name: tensor.to(device) for name, tensor in batch.items()}

        optimizer.zero_grad(set_to_none=True)
        outputs = model(**batch, labels=batch["input_ids"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        print(f"step {step}/{config.max_steps} loss: {loss_value:.6f}")

    final_eval_loss = average_eval_loss(model, eval_examples, device)
    print(f"final eval loss: {final_eval_loss:.6f}")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    metrics = build_metrics(
        config=config,
        initial_train_loss=losses[0],
        final_train_loss=losses[-1],
        initial_eval_loss=initial_eval_loss,
        final_eval_loss=final_eval_loss,
        timestamp=timestamp,
    )
    run_name = "patched" if config.patch else "baseline"
    metrics_path = save_metrics(metrics, config.output_dir, run_name)
    print(f"metrics saved: {metrics_path}")
    checkpoint_path = save_optional_checkpoint(
        config=config,
        model=model,
        tokenizer=tokenizer,
        metrics=metrics,
    )
    if checkpoint_path is None:
        print("full model weights not saved")
    else:
        print(f"checkpoint saved: {checkpoint_path}")
    return metrics, metrics_path


def main() -> None:
    run_tiny_finetune(config_from_args(parse_args()))


if __name__ == "__main__":
    main()
