"""Local Gradio demo for comparing baseline and BioMLP-patched generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_PROMPT = "Explain neural networks in one sentence."
PRESET_PROMPTS = [
    "Explain neural networks in one sentence.",
    "What is 2+2? Answer briefly.",
    "Write a Python function that adds two numbers.",
    "Explain Linux in one sentence.",
    "What is overfitting?",
]
EMPTY_COMPLETION_WARNING = (
    "[No completion text after the prompt. Try increasing max new tokens or "
    "changing the prompt.]"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default="models/hf")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    return parser.parse_args()


def parse_layer_indexes(value: str) -> tuple[int, ...]:
    indexes = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indexes:
        raise ValueError("patch layers must include at least one layer index")
    return indexes


class DemoModels:
    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: str | None,
        local_files_only: bool,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.load_kwargs = {
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
        }
        self.device = self._choose_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **self.load_kwargs)
        self.baseline_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **self.load_kwargs,
        ).to(self.device)
        self.baseline_model.eval()
        self.patched_models = {}
        self.local_files_only = local_files_only

    def _choose_device(self):
        if self.torch.cuda.is_available():
            return self.torch.device("cuda")
        if self.torch.backends.mps.is_available():
            return self.torch.device("mps")
        return self.torch.device("cpu")

    def patched_model(self, *, mode: str, layer_text: str):
        from transformers import AutoModelForCausalLM

        from biollm.patch_smollm import patch_smollm_mlp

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

    def generate(self, model, prompt: str, max_new_tokens: int) -> str:
        formatted_prompt = self.format_prompt(prompt)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "repetition_penalty": 1.1,
        }
        if self.tokenizer.eos_token_id is not None:
            generation_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token_id is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        elif self.tokenizer.eos_token_id is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.eos_token_id

        with self.torch.no_grad():
            output_ids = model.generate(**inputs, **generation_kwargs)
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return self.strip_prompt_from_completion(full_text, formatted_prompt)

    def compare(
        self,
        prompt: str,
        patch_mode: str,
        patch_layers: str,
        max_new_tokens: int,
    ) -> tuple[str, str, str]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        baseline = self.generate(self.baseline_model, prompt, max_new_tokens)
        patched = self.generate(
            self.patched_model(mode=patch_mode, layer_text=patch_layers),
            prompt,
            max_new_tokens,
        )
        metrics = (
            f"Model: {self.model_name}\n"
            f"Patch mode: {patch_mode}\n"
            f"Patch layers: {patch_layers}\n"
            f"Max new tokens: {max_new_tokens}\n"
            f"Local files only: {self.local_files_only}"
        )
        return baseline, patched, metrics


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

    with gr.Blocks(title="BioLLM Lite Demo") as demo:
        gr.Markdown("# BioLLM Lite Demo")
        gr.Markdown(explanation)
        gr.Markdown(honesty_note)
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
                maximum=96,
                step=8,
                value=default_max_new_tokens,
                label="Max new tokens",
            )
        run_button = gr.Button("Generate")
        with gr.Row():
            baseline_output = gr.Textbox(label="Baseline completion", lines=10)
            patched_output = gr.Textbox(label="BioMLP patched completion", lines=10)
        metrics_output = gr.Textbox(label="Compare settings", lines=5)

        preset_prompt.change(
            fn=lambda value: value,
            inputs=preset_prompt,
            outputs=prompt,
        )

        run_button.click(
            fn=models.compare,
            inputs=[prompt, patch_mode, patch_layers, max_new_tokens],
            outputs=[baseline_output, patched_output, metrics_output],
        )
    return demo


def main() -> None:
    args = parse_args()
    models = DemoModels(
        model_name=args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    demo = build_demo(models, default_max_new_tokens=args.max_new_tokens)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
