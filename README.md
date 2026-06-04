# BioLLM Lite

Experimental BioMLP/IBNN patches for tiny transformer language models.

BioLLM Lite patches selected SmolLM2 MLP layers at runtime and tests whether an
IBNN-style transformation helps tiny local adaptation. This is an exploratory
project: so far the patch has **not** shown a reliable improvement on the metric
that matters (final held-out eval loss), and the earlier "wins" turned out to be
an artifact of a biased delta metric. See `docs/results.md` for the honest
breakdown.

## Results

Current experiment results, interpretation, and generated charts are in
`docs/results.md`.

Plain-English takeaway: when scored on **final** held-out eval loss (the metric
that matters), the BioMLP patch does not currently beat the baseline. On the toy
ablation the `pre_down_proj` mode is actually slightly worse, and on the
TinyStories learning-curve benchmark BioMLP was worse by about +0.007. The "5/5
seed wins" reported earlier were measured on eval-loss *delta* (how far loss
dropped from each run's own start); because the patch raises the starting loss,
a bigger drop there does not mean a lower final loss. Only `post_mlp` shows a
small (~0.01), not-yet-significant edge on final loss in the toy ablation.

Regenerate result charts:

```bash
python scripts/plot_results.py
```

## Quickstart

Create and activate the local environment, then install the project:

```bash
source .venv/bin/activate
python -m pip install -e .
```

Download the tiny model into the repo-local cache:

```bash
python experiments/download_model.py
```

Run tests:

```bash
python -m pytest
```

Run a local smoke test:

```bash
python experiments/smoke_test.py --local-files-only --cache-dir models/hf
python experiments/smoke_test.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf
```

## Demo

Launch the local Gradio timed side-by-side demo:

```bash
python demo/app.py --local-files-only --cache-dir models/hf
```

The demo compares runtime behavior and reports generation time, token counts,
and tokens/sec. It can also compare saved fine-tuned baseline and BioMLP
runtime checkpoints:

```bash
python demo/app.py --local-files-only --cache-dir models/hf \
  --baseline-checkpoint checkpoints/tiny_finetune/baseline_... \
  --biomlp-checkpoint checkpoints/tiny_finetune/biomlp_...
```

See `docs/demo.md` for details.

## Fine-Tuning And Checkpoints

Run a tiny baseline adaptation and save a standard Hugging Face checkpoint:

```bash
python experiments/tiny_finetune.py --local-files-only --cache-dir models/hf --max-steps 20 --save-checkpoint
```

Run a tiny BioMLP adaptation and save a PyTorch runtime checkpoint:

```bash
python experiments/tiny_finetune.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf --max-steps 20 --save-checkpoint
```

Load a saved checkpoint and generate:

```bash
python experiments/load_checkpoint_demo.py --checkpoint checkpoints/tiny_finetune/baseline_... --prompt "Explain neural networks in one sentence."
python experiments/load_checkpoint_demo.py --checkpoint checkpoints/tiny_finetune/biomlp_... --prompt "Explain neural networks in one sentence."
```

Baseline checkpoints are normal Hugging Face checkpoints. BioMLP checkpoints are
project-specific PyTorch runtime state dicts with patch metadata; they are not
Ollama/GGUF-compatible artifacts.

## Key Experiment Commands

Fixed-eval comparison:

```bash
python experiments/run_tiny_comparison.py --local-files-only --cache-dir models/hf --max-steps 25
```

Dataset learning curves:

```bash
python experiments/compare_learning_curves.py --train-samples 64 --eval-samples 32 --max-steps 30 --eval-every 10 --local-files-only --cache-dir models/hf
python scripts/plot_learning_curves.py
```

Sweep patch modes:

```bash
python experiments/sweep_tiny.py --local-files-only --cache-dir models/hf --max-steps 25
```

Multi-seed repeatability:

```bash
python experiments/multiseed_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
```

Ablation controls:

```bash
python experiments/ablation_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
```

Paper-faithful robustness benchmark (input-noise degradation, lower is better):

```bash
python experiments/robustness_compare.py --local-files-only --cache-dir models/hf --eval-samples 32 --mode pre_act --neighbor-mode uniform --patch-layers 0
python scripts/plot_robustness.py
```

`--mode pre_act` inserts IBNN on the gate pre-activation and `--neighbor-mode
uniform` uses the paper's all-units interaction. Use `--patch-layers all` to
patch every decoder layer.

## Limitations

This is an experimental PyTorch runtime patch. The current evidence is from a
small synthetic benchmark and tiny fine-tuning runs. It does not prove general
language-model quality, and BioMLP runtime checkpoints are not directly
compatible with Ollama, GGUF, or standard Hugging Face model loading.

Model weights and generated artifacts are ignored by git:

```text
models/
outputs/
checkpoints/
runs/
*.safetensors
*.bin
*.gguf
*.pt
*.pth
```

Detailed implementation history lives in `docs/development_log.md`.
