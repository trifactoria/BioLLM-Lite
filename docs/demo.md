# BioLLM Lite Timed Demo

The local demo compares generation from the baseline SmolLM2 model against a
BioMLP-patched copy on the same prompt. It reports side-by-side completions,
raw outputs, and timing metrics.

## Run

First make sure the model is cached locally:

```bash
python experiments/download_model.py
```

Then launch the demo:

```bash
python demo/app.py --local-files-only --cache-dir models/hf
```

To compare saved fine-tuned variants, pass checkpoint paths:

```bash
python demo/app.py --local-files-only --cache-dir models/hf \
  --baseline-checkpoint checkpoints/tiny_finetune/baseline_... \
  --biomlp-checkpoint checkpoints/tiny_finetune/biomlp_...
```

Open the local Gradio URL printed by the command, usually:

```text
http://127.0.0.1:7860
```

## Screenshot

Screenshot placeholder: add a captured Gradio screenshot here after launching
the local app.

## What The Demo Shows

The app loads the baseline model and generates from the user prompt. It also
loads a second copy, patches selected MLP layers with BioMLP, and generates from
the same prompt. Generation is deterministic and short by default, and the app
shows completions rather than the full echoed prompt when possible.

By default the two generations run sequentially. This is the fairest local mode
for CPU/GPU timing because the two models do not compete for the same compute at
the same time. The optional concurrent mode uses two threads, but its timing can
be distorted because both generations compete for CPU/GPU resources.

The timing panel reports:

- total generation time in seconds
- prompt token count
- generated token count
- tokens per second
- patch mode and patch layers
- whether each side is raw or loaded from a fine-tuned checkpoint

Supported demo patch modes:

- `pre_down_proj`: BioMLP inside the MLP expansion before `down_proj`
- `post_mlp`: BioMLP after the original MLP output

## Important Caveat

This is an experimental runtime patch for local inspection. It is not a
production LLM, not an Ollama export, and not a standard architecture-compatible
model artifact. The patched behavior exists because Python code modifies the
PyTorch model at runtime.

This demo is not proof of model quality. It compares raw baseline and raw
patched runtime behavior only. The current evidence for BioMLP comes from the
fixed-eval tiny fine-tuning benchmark, not from this untrained generation demo.
For the current evidence, see `docs/results.md`.

If checkpoint paths are provided, the demo compares saved tiny fine-tuned
variants instead of raw models. Baseline checkpoints are standard Hugging Face
checkpoints. BioMLP checkpoints are PyTorch runtime checkpoints and require this
repository's Python code to reload.

BioMLP may be slower because it adds iterative IBNN computation inside or after
the transformer MLP. Speed does not equal quality. A meaningful BioMLP win would
look like one of these:

- better eval loss after adaptation
- better output quality at similar speed
- similar output quality with fewer training steps
