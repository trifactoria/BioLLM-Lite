"""Paper-faithful robustness benchmark for baseline vs BioMLP-patched SmolLM2.

The IBNN paper's central practical claim is reduced sensitivity to input
perturbations (smaller Jacobian / better adversarial robustness), not lower
clean loss. This benchmark tests that claim directly: it measures how much each
model's held-out eval loss degrades when the input embeddings are perturbed with
controlled Gaussian noise. Lower degradation is better.

Both models see the *same* noise (the patch does not touch the embedding table),
so the comparison is fair. The default patch is the paper-faithful insertion:
``pre_act`` placement with the ``uniform`` interaction.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biollm.patch_smollm import PATCH_MODE_CHOICES, patch_smollm_mlp  # noqa: E402
from experiments.tiny_finetune import DEFAULT_EVAL_TEXTS  # noqa: E402


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_DATASET = "roneneldan/TinyStories"


@dataclass(frozen=True)
class RobustnessConfig:
    model: str = DEFAULT_MODEL
    dataset: str = DEFAULT_DATASET
    use_builtin_eval: bool = False
    eval_samples: int = 32
    max_length: int = 64
    noise_std: float = 0.1
    cache_dir: str | None = "models/hf"
    local_files_only: bool = False
    mode: str = "pre_act"
    neighbor_mode: str = "uniform"
    patch_layers: tuple[int, ...] | str = (0,)
    lambda_value: float = -0.05
    p: float = 10.0
    num_iterations: int = 10
    seed: int = 42
    output_dir: str = "outputs/robustness"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--use-builtin-eval", action="store_true")
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--mode", default="pre_act", choices=PATCH_MODE_CHOICES)
    parser.add_argument(
        "--neighbor-mode",
        default="uniform",
        choices=("uniform", "local_roll", "local", "none"),
    )
    parser.add_argument("--patch-layers", default="0")
    parser.add_argument("--lambda-value", type=float, default=-0.05)
    parser.add_argument("--p", type=float, default=10.0)
    parser.add_argument("--num-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/robustness")
    return parser.parse_args()


def parse_patch_layers(value: str) -> tuple[int, ...] | str:
    if value.strip() == "all":
        return "all"
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("--patch-layers must be 'all' or at least one index")
    return indexes


def config_from_args(args: argparse.Namespace) -> RobustnessConfig:
    return RobustnessConfig(
        model=args.model,
        dataset=args.dataset,
        use_builtin_eval=args.use_builtin_eval,
        eval_samples=args.eval_samples,
        max_length=args.max_length,
        noise_std=args.noise_std,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        mode=args.mode,
        neighbor_mode=args.neighbor_mode,
        patch_layers=parse_patch_layers(args.patch_layers),
        lambda_value=args.lambda_value,
        p=args.p,
        num_iterations=args.num_iterations,
        seed=args.seed,
        output_dir=args.output_dir,
    )


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_eval_texts(config: RobustnessConfig) -> list[str]:
    if config.use_builtin_eval:
        return list(DEFAULT_EVAL_TEXTS)[: config.eval_samples]

    from datasets import load_dataset

    dataset = load_dataset(
        config.dataset, split=f"train[:{config.eval_samples}]"
    )
    texts: list[str] = []
    for example in dataset:
        for key in ("text", "story", "content"):
            value = example.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(value.strip())
                break
    if len(texts) < config.eval_samples:
        raise ValueError(
            f"dataset returned {len(texts)} usable samples, "
            f"expected {config.eval_samples}"
        )
    return texts[: config.eval_samples]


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


def build_noises(
    *,
    embedding: torch.nn.Module,
    examples: list[dict[str, torch.Tensor]],
    noise_std: float,
    seed: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Precompute one CPU noise tensor per example, shared across both models.

    Noise is scaled by each example's embedding standard deviation, so
    ``noise_std`` is a controlled fraction of the embedding magnitude rather than
    an arbitrary absolute size. The embedding table is identical between baseline
    and patched models, so reusing these tensors keeps the comparison fair.
    """

    generator = torch.Generator(device="cpu").manual_seed(seed)
    noises: list[torch.Tensor] = []
    with torch.no_grad():
        for example in examples:
            input_ids = example["input_ids"].to(device)
            embeds = embedding(input_ids).detach().cpu()
            scale = noise_std * float(embeds.std())
            noise = scale * torch.randn(
                embeds.shape, generator=generator, dtype=embeds.dtype
            )
            noises.append(noise)
    return noises


def evaluate_clean_and_noisy(
    *,
    model,
    examples: list[dict[str, torch.Tensor]],
    noises: list[torch.Tensor],
    device: torch.device,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    embedding = model.get_input_embeddings()

    clean_losses: list[float] = []
    noisy_losses: list[float] = []
    with torch.no_grad():
        for example, noise in zip(examples, noises, strict=True):
            input_ids = example["input_ids"].to(device)
            attention_mask = example.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            clean = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            clean_losses.append(float(clean.loss.detach().cpu()))

            noisy_embeds = embedding(input_ids) + noise.to(device)
            noisy = model(
                inputs_embeds=noisy_embeds,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            noisy_losses.append(float(noisy.loss.detach().cpu()))

    if was_training:
        model.train()
    return (
        sum(clean_losses) / len(clean_losses),
        sum(noisy_losses) / len(noisy_losses),
    )


def summarize_robustness(
    *,
    baseline_clean: float,
    baseline_noisy: float,
    patched_clean: float,
    patched_noisy: float,
) -> dict[str, float]:
    baseline_degradation = baseline_noisy - baseline_clean
    patched_degradation = patched_noisy - patched_clean
    return {
        "baseline_clean_eval_loss": baseline_clean,
        "baseline_noisy_eval_loss": baseline_noisy,
        "baseline_degradation": baseline_degradation,
        "patched_clean_eval_loss": patched_clean,
        "patched_noisy_eval_loss": patched_noisy,
        "patched_degradation": patched_degradation,
        # Positive means the patched model degraded less, i.e. is more robust.
        "degradation_advantage_vs_baseline": (
            baseline_degradation - patched_degradation
        ),
    }


def save_metrics(metrics: dict[str, object], output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / f"robustness_{metrics['timestamp']}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics_path


def build_model(config: RobustnessConfig, *, patch: bool, device: torch.device):
    load_kwargs = {
        "cache_dir": config.cache_dir,
        "local_files_only": config.local_files_only,
    }
    model = AutoModelForCausalLM.from_pretrained(config.model, **load_kwargs)
    if patch:
        patch_smollm_mlp(
            model,
            layer_indexes=config.patch_layers,
            lambda_value=config.lambda_value,
            p=config.p,
            num_iterations=config.num_iterations,
            mode=config.mode,
            neighbor_mode=config.neighbor_mode,
        )
    return model.to(device)


def run_robustness_compare(config: RobustnessConfig) -> tuple[dict[str, object], Path]:
    if config.eval_samples <= 0:
        raise ValueError("eval_samples must be positive")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = choose_device()

    load_kwargs = {
        "cache_dir": config.cache_dir,
        "local_files_only": config.local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(config.model, **load_kwargs)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = load_eval_texts(config)
    examples = tokenize_texts(tokenizer, texts, config.max_length)

    baseline_model = build_model(config, patch=False, device=device)
    # Shared noise, built from the (identical) embedding table.
    noises = build_noises(
        embedding=baseline_model.get_input_embeddings(),
        examples=examples,
        noise_std=config.noise_std,
        seed=config.seed,
        device=device,
    )

    baseline_clean, baseline_noisy = evaluate_clean_and_noisy(
        model=baseline_model, examples=examples, noises=noises, device=device
    )
    print(
        f"baseline clean {baseline_clean:.6f} noisy {baseline_noisy:.6f} "
        f"degradation {baseline_noisy - baseline_clean:.6f}"
    )

    patched_model = build_model(config, patch=True, device=device)
    patched_clean, patched_noisy = evaluate_clean_and_noisy(
        model=patched_model, examples=examples, noises=noises, device=device
    )
    print(
        f"patched  clean {patched_clean:.6f} noisy {patched_noisy:.6f} "
        f"degradation {patched_noisy - patched_clean:.6f}"
    )

    summary = summarize_robustness(
        baseline_clean=baseline_clean,
        baseline_noisy=baseline_noisy,
        patched_clean=patched_clean,
        patched_noisy=patched_noisy,
    )

    patch_layers = (
        "all"
        if config.patch_layers == "all"
        else list(config.patch_layers)
    )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    metrics: dict[str, object] = {
        "timestamp": timestamp,
        "model": config.model,
        "dataset": "builtin_eval" if config.use_builtin_eval else config.dataset,
        "eval_samples": config.eval_samples,
        "max_length": config.max_length,
        "noise_std": config.noise_std,
        "mode": config.mode,
        "neighbor_mode": config.neighbor_mode,
        "patch_layers": patch_layers,
        "lambda_value": config.lambda_value,
        "p": config.p,
        "num_iterations": config.num_iterations,
        "seed": config.seed,
        **summary,
    }
    metrics_path = save_metrics(metrics, config.output_dir)
    print(f"metrics saved: {metrics_path}")
    print(
        "degradation advantage vs baseline (positive = patched more robust): "
        f"{summary['degradation_advantage_vs_baseline']:.6f}"
    )
    return metrics, metrics_path


def main() -> None:
    run_robustness_compare(config_from_args(parse_args()))


if __name__ == "__main__":
    main()
