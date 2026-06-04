"""Local Gradio demo for comparing baseline and BioMLP-patched generation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_PROMPT = "Explain neural networks in one sentence."
PRESET_PROMPTS = [
    "Explain neural networks in one sentence.",
    "Write a Python function named add_numbers.",
    "Give three bullet points about Linux.",
    "What is overfitting in machine learning?",
    "Explain transformers in simple terms.",
]
EMPTY_COMPLETION_WARNING = "[empty completion / prompt echo]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--baseline-checkpoint", default=None)
    parser.add_argument("--biomlp-checkpoint", default=None)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Device to use for generation. Defaults to auto.",
    )
    return parser.parse_args()


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("patch layers must include at least one layer index")
    return indexes


@dataclass(frozen=True)
class GenerationResult:
    completion: str
    raw_output: str
    total_seconds: float
    prompt_token_count: int
    generated_token_count: int
    tokens_per_second: float


def tokens_per_second(generated_token_count: int, total_seconds: float) -> float:
    if total_seconds <= 0.0:
        return 0.0
    return generated_token_count / total_seconds


def format_generation_metrics(
    *,
    label: str,
    result: GenerationResult,
    patch_mode: str,
    patch_layers: str,
) -> str:
    return (
        f"{label}\n"
        f"  total generation time: {result.total_seconds:.3f}s\n"
        f"  prompt tokens: {result.prompt_token_count}\n"
        f"  generated tokens: {result.generated_token_count}\n"
        f"  tokens/sec: {result.tokens_per_second:.2f}\n"
        f"  patch mode: {patch_mode}\n"
        f"  patch layers: {patch_layers}"
    )


class DemoModels:
    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: str | None,
        local_files_only: bool,
        device: str = "auto",
        baseline_checkpoint: str | None = None,
        biomlp_checkpoint: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from biollm.checkpointing import (
            load_biomlp_runtime_checkpoint,
            read_checkpoint_config,
        )

        self.torch = torch
        self.model_name = model_name
        self.load_kwargs = {
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
        }
        self.device = self._choose_device(device)
        self.baseline_source = "raw base model"
        self.patched_source = "raw runtime patch"
        if baseline_checkpoint:
            checkpoint_config = read_checkpoint_config(baseline_checkpoint)
            if checkpoint_config.get("checkpoint_type") != "baseline_hf":
                raise ValueError("--baseline-checkpoint must point to a baseline_hf checkpoint")
            self.tokenizer = AutoTokenizer.from_pretrained(
                baseline_checkpoint,
                **self.load_kwargs,
            )
            self.baseline_model = AutoModelForCausalLM.from_pretrained(
                baseline_checkpoint,
                **self.load_kwargs,
            ).to(self.device)
            self.baseline_source = "fine-tuned baseline checkpoint"
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                **self.load_kwargs,
            )
            self.baseline_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **self.load_kwargs,
            ).to(self.device)
        self.baseline_model.eval()
        self.patched_models = {}
        self.local_files_only = local_files_only
        self.checkpoint_patched_model = None
        self.checkpoint_patch_config = None
        if biomlp_checkpoint:
            model, checkpoint_tokenizer, checkpoint_config = load_biomlp_runtime_checkpoint(
                biomlp_checkpoint,
                **self.load_kwargs,
                map_location=self.device,
            )
            self.checkpoint_patched_model = model.to(self.device)
            self.checkpoint_patched_model.eval()
            self.checkpoint_patch_config = checkpoint_config
            self.patched_source = "fine-tuned BioMLP runtime checkpoint"
            if baseline_checkpoint is None:
                self.tokenizer = checkpoint_tokenizer

    def _choose_device(self, requested_device: str):
        if requested_device == "cpu":
            return self.torch.device("cpu")
        if requested_device == "cuda":
            if not self.torch.cuda.is_available():
                raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
            return self.torch.device("cuda")
        if self.torch.cuda.is_available():
            return self.torch.device("cuda")
        if self.torch.backends.mps.is_available():
            return self.torch.device("mps")
        return self.torch.device("cpu")

    def patched_model(self, *, mode: str, layer_text: str):
        from transformers import AutoModelForCausalLM

        from biollm.patch_smollm import patch_smollm_mlp

        if self.checkpoint_patched_model is not None:
            return self.checkpoint_patched_model

        layer_indexes = parse_layer_indexes(layer_text)
        key = (mode, layer_indexes)
        if key not in self.patched_models:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **self.load_kwargs,
            )
            patch_smollm_mlp(model, layer_indexes=layer_indexes, mode=mode)
            model.to(self.device)
            model.eval()
            self.patched_models[key] = model
        return self.patched_models[key]

    def format_prompt(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def strip_prompt_from_completion(self, full_text: str, formatted_prompt: str) -> str:
        if full_text.startswith(formatted_prompt):
            completion = full_text[len(formatted_prompt) :].strip()
        else:
            completion = full_text.strip()
            for candidate in (formatted_prompt.strip(),):
                if candidate and candidate in completion:
                    completion = completion.split(candidate, 1)[-1].strip()
        return completion or EMPTY_COMPLETION_WARNING

    def generate(
        self,
        model,
        prompt: str,
        max_new_tokens: int,
        *,
        do_sample: bool,
        temperature: float,
        repetition_penalty: float,
    ) -> GenerationResult:
        formatted_prompt = self.format_prompt(prompt)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
        prompt_token_count = int(inputs["input_ids"].shape[-1])
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
        if self.tokenizer.eos_token_id is not None:
            generation_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token_id is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        elif self.tokenizer.eos_token_id is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.eos_token_id

        start = time.perf_counter()
        with self.torch.no_grad():
            output_ids = model.generate(**inputs, **generation_kwargs)
        total_seconds = time.perf_counter() - start
        generated_ids = output_ids[0][prompt_token_count:]
        generated_token_count = int(generated_ids.shape[-1])
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if not completion:
            completion = self.strip_prompt_from_completion(full_text, formatted_prompt)
        if not completion or completion == full_text.strip():
            completion = EMPTY_COMPLETION_WARNING
        return GenerationResult(
            completion=completion,
            raw_output=full_text,
            total_seconds=total_seconds,
            prompt_token_count=prompt_token_count,
            generated_token_count=generated_token_count,
            tokens_per_second=tokens_per_second(generated_token_count, total_seconds),
        )

    def compare(
        self,
        prompt: str,
        patch_mode: str,
        patch_layers: str,
        max_new_tokens: int,
        repetition_penalty: float,
        do_sample: bool,
        temperature: float,
        run_concurrently: bool,
    ) -> tuple[str, str, str, str, str]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        patched_model = self.patched_model(mode=patch_mode, layer_text=patch_layers)
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
        }
        if run_concurrently:
            with ThreadPoolExecutor(max_workers=2) as executor:
                baseline_future = executor.submit(
                    self.generate,
                    self.baseline_model,
                    prompt,
                    **generate_kwargs,
                )
                patched_future = executor.submit(
                    self.generate,
                    patched_model,
                    prompt,
                    **generate_kwargs,
                )
                baseline = baseline_future.result()
                patched = patched_future.result()
        else:
            baseline = self.generate(self.baseline_model, prompt, **generate_kwargs)
            patched = self.generate(patched_model, prompt, **generate_kwargs)

        baseline_metrics = format_generation_metrics(
            label=f"Baseline ({self.baseline_source})",
            result=baseline,
            patch_mode="none",
            patch_layers="none",
        )
        actual_patch_mode = patch_mode
        actual_patch_layers = patch_layers
        if self.checkpoint_patch_config is not None:
            actual_patch_mode = str(self.checkpoint_patch_config["patch_mode"])
            actual_patch_layers = ",".join(
                str(index) for index in self.checkpoint_patch_config["patch_layers"]
            )
        patched_metrics = format_generation_metrics(
            label=f"BioMLP patched ({self.patched_source})",
            result=patched,
            patch_mode=actual_patch_mode,
            patch_layers=actual_patch_layers,
        )
        metrics = (
            f"Model: {self.model_name}\n"
            f"Baseline source: {self.baseline_source}\n"
            f"BioMLP source: {self.patched_source}\n"
            f"Max new tokens: {max_new_tokens}\n"
            f"Repetition penalty: {repetition_penalty}\n"
            f"Sampling enabled: {do_sample}\n"
            f"Temperature: {temperature if do_sample else 'disabled'}\n"
            f"Local files only: {self.local_files_only}"
        )
        if run_concurrently:
            metrics += (
                "\nRun mode: concurrent. Timing can be distorted because both "
                "models compete for CPU/GPU resources."
            )
        else:
            metrics += "\nRun mode: sequential"
        all_metrics = f"{metrics}\n\n{baseline_metrics}\n\n{patched_metrics}"
        return (
            baseline.completion,
            patched.completion,
            baseline.raw_output,
            patched.raw_output,
            all_metrics,
        )


def build_demo(models: DemoModels, default_max_new_tokens: int):
    import gradio as gr

    explanation = (
        "BioMLP is an experimental runtime patch that inserts an IBNN "
        "transformation into selected transformer MLP layers. This demo compares "
        "the original SmolLM2 output with a patched copy. It is a research "
        "prototype, not a production LLM."
    )
    honesty_note = (
        "**Important:** This demo compares runtime patch behavior only. The "
        "benchmark improvement came from tiny fine-tuning runs; this demo does "
        "not yet load a trained BioMLP checkpoint."
    )
    quality_note = (
        "**Quality note:** Speed does not equal quality. This demo measures "
        "runtime behavior. Interactive output is qualitative only. See benchmark "
        "learning curves for evidence in `docs/results.md`."
    )
    concurrency_note = (
        "Concurrent runs can distort timing on CPU/GPU because both generations "
        "compete for the same resources. Sequential timing is the default."
    )

    with gr.Blocks(title="BioLLM Lite Demo") as demo:
        gr.Markdown("# BioLLM Lite Demo")
        gr.Markdown(explanation)
        gr.Markdown(honesty_note)
        gr.Markdown(quality_note)
        with gr.Row():
            preset_prompt = gr.Dropdown(
                choices=PRESET_PROMPTS,
                value=DEFAULT_PROMPT,
                label="Preset prompts",
            )
        prompt = gr.Textbox(
            label="Prompt",
            value=DEFAULT_PROMPT,
            lines=4,
        )
        with gr.Row():
            patch_mode = gr.Dropdown(
                choices=["pre_down_proj", "post_mlp"],
                value="pre_down_proj",
                label="Patch mode",
            )
            patch_layers = gr.Textbox(label="Patch layers", value="0")
            max_new_tokens = gr.Slider(
                minimum=8,
                maximum=128,
                step=8,
                value=default_max_new_tokens,
                label="Max new tokens",
            )
        with gr.Row():
            repetition_penalty = gr.Slider(
                minimum=1.0,
                maximum=1.5,
                step=0.05,
                value=1.1,
                label="Repetition penalty",
            )
            do_sample = gr.Checkbox(label="Enable sampling", value=False)
            temperature = gr.Slider(
                minimum=0.1,
                maximum=1.5,
                step=0.1,
                value=0.7,
                label="Temperature (only used when sampling)",
            )
            run_concurrently = gr.Checkbox(label="Run concurrently", value=False)
        gr.Markdown(concurrency_note)
        run_button = gr.Button("Generate")
        with gr.Row():
            baseline_output = gr.Textbox(label="Baseline completion", lines=10)
            patched_output = gr.Textbox(label="BioMLP patched completion", lines=10)
        with gr.Row():
            baseline_raw_output = gr.Textbox(label="Baseline raw output", lines=8)
            patched_raw_output = gr.Textbox(label="BioMLP raw output", lines=8)
        metrics_output = gr.Textbox(label="Timing and compare metrics", lines=16)

        preset_prompt.change(
            fn=lambda value: value,
            inputs=preset_prompt,
            outputs=prompt,
        )

        run_button.click(
            fn=models.compare,
            inputs=[
                prompt,
                patch_mode,
                patch_layers,
                max_new_tokens,
                repetition_penalty,
                do_sample,
                temperature,
                run_concurrently,
            ],
            outputs=[
                baseline_output,
                patched_output,
                baseline_raw_output,
                patched_raw_output,
                metrics_output,
            ],
        )
    return demo


def main() -> None:
    args = parse_args()
    models = DemoModels(
        model_name=args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        device=args.device,
        baseline_checkpoint=args.baseline_checkpoint,
        biomlp_checkpoint=args.biomlp_checkpoint,
    )
    demo = build_demo(models, default_max_new_tokens=args.max_new_tokens)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
