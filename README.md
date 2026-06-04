# BioLLM Lite

Experimental project for testing implicit-bias BioNeuron / IBNN-inspired layers inside tiny transformer language models.

Reference paper should be placed at:

`docs/updating-standard-neuron-model.pdf`

## Results

Current experiment results, interpretation, and generated charts are in
`docs/results.md`.

Plain-English takeaway: in the current tiny benchmark, BioMLP Inside MLP
improved eval loss more than baseline and controls across 5/5 shuffled seeds.

Regenerate result charts from the latest experiment outputs:

```bash
python scripts/plot_results.py
```

## Demo

Launch the local Gradio timed side-by-side demo:

```bash
python demo/app.py --local-files-only --cache-dir models/hf
```

The demo compares raw runtime patch behavior only and reports generation time,
token counts, and tokens/sec. BioMLP may be slower because it adds iterative
IBNN computation. The benchmark evidence comes from fixed-eval tiny fine-tuning
runs, not from a trained checkpoint loaded by the demo. A meaningful win would
be better eval loss after adaptation, better output quality at similar speed, or
similar quality with fewer training steps. See `docs/demo.md` for details.

## Milestones

Milestone 1 implemented `IBNNLayer` in PyTorch. The layer preserves tensor
shape, supports 2D and 3D hidden-state tensors, and has tests for shape,
gradient flow, and identity behavior when `lambda_value=0`.

Milestone 2 added reversible SmolLM-style MLP patching. The first patch mode,
`post_mlp`, keeps the pretrained MLP intact and applies IBNN after the original
MLP output:

```python
output = original_mlp(hidden_states)
output = ibnn(output)
return output
```

Milestone 3 added selectable patch modes. The default remains `post_mlp`.
The new `pre_down_proj` mode supports Llama/SmolLM-style MLPs with `gate_proj`,
`up_proj`, `down_proj`, and `act_fn`, and inserts IBNN in the expanded
feed-forward channel before `down_proj`:

```python
gate = original_mlp.act_fn(original_mlp.gate_proj(hidden_states))
up = original_mlp.up_proj(hidden_states)
hidden = gate * up
hidden = ibnn(hidden)
output = original_mlp.down_proj(hidden)
return output
```

Milestone 4 added an explicit local workflow for downloading models into a repo
local cache directory, running experiments from cached files, saving patch
metadata under `outputs/`, and documenting future Ollama export options.

Milestone 5 added a tiny local fine-tuning comparison. It runs a very small
causal-LM training loop for either the baseline or patched model, prints loss at
each step, and saves metrics JSON only. It does not save full model weights.

Milestone 6 added a fixed evaluation harness. Tiny fine-tuning now reports
average held-out eval loss before and after training, using the same eval
examples for every run. Per-step training loss is still printed, but it is noisy
because the tiny loop cycles through different examples. Fixed eval loss delta
is the primary comparison metric.

Milestone 7 added multi-seed comparison for repeatability. It runs baseline and
the selected BioMLP patch config across multiple seeds, then reports mean/std
eval loss deltas and a win count for how often the patched run improves more
than baseline.

Milestone 8 made multi-seed runs genuinely seed-dependent by adding
deterministic training-set shuffling. The eval set stays fixed and unshuffled,
while `--shuffle-train` and `--train-repeat` control the repeated training
sequence used by each seed.

Milestone 9 added ablation controls. `identity` tests wrapper-only overhead,
`lambda_zero` tests the pre-`down_proj` insertion with IBNN disabled, and the
active BioMLP modes remain `post_mlp` and `pre_down_proj`.

## Model Cache

Hugging Face model weights can be downloaded by `transformers` into the default
global cache, normally under `~/.cache/huggingface`, or into a repo-local cache
with `--cache-dir models/hf`.

The repo-local cache is useful for offline checks with `--local-files-only`.
Model weights and experiment artifacts are ignored by git. Do not commit
`models/`, `outputs/`, `checkpoints/`, `runs/`, `*.safetensors`, `*.bin`,
`*.gguf`, `*.pt`, or `*.pth`.

Download the default tiny model into `models/hf`:

```bash
python experiments/download_model.py
```

Run from local cached files only:

```bash
python experiments/smoke_test.py --local-files-only --cache-dir models/hf
python experiments/smoke_test.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf
```

Save metadata for a patched experiment:

```bash
python experiments/save_patched_metadata.py --patch-layers 0 --mode pre_down_proj
```

Run tiny local fine-tuning metrics:

```bash
python experiments/tiny_finetune.py --local-files-only --cache-dir models/hf --max-steps 20
python experiments/tiny_finetune.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf --max-steps 20
python experiments/run_tiny_comparison.py --local-files-only --cache-dir models/hf --max-steps 20
```

Run the fixed-eval sweep:

```bash
python experiments/run_tiny_comparison.py --local-files-only --cache-dir models/hf --max-steps 25
python experiments/sweep_tiny.py --local-files-only --cache-dir models/hf --max-steps 25
```

Run the multi-seed repeatability check:

```bash
python experiments/multiseed_compare.py --local-files-only --cache-dir models/hf --max-steps 25 --seeds 1,2,3,4,5
python experiments/multiseed_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
```

Run the ablation comparison:

```bash
python experiments/ablation_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
```

Generate GitHub-ready result charts:

```bash
python scripts/plot_results.py
```

The metadata script does not save full model weights. The current patch uses a
custom PyTorch runtime wrapper, so direct Ollama export is deferred until there
is an adapter, bake-back, or custom-runtime strategy. See
`docs/OLLAMA_EXPORT_PLAN.md`.

## Current Commands

Always run commands inside the virtual environment:

```bash
source .venv/bin/activate
```

Run tests:

```bash
python -m pytest
```

Run the baseline smoke test:

```bash
python experiments/smoke_test.py
python experiments/smoke_test.py --local-files-only --cache-dir models/hf
```

Run patched smoke tests:

```bash
python experiments/smoke_test.py --patch --patch-layers 0 --mode post_mlp
python experiments/smoke_test.py --patch --patch-layers 0 --mode pre_down_proj
python experiments/smoke_test.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf
```

Compare tiny-sample perplexity:

```bash
python experiments/compare_perplexity.py --patch-layers 0 --mode post_mlp
python experiments/compare_perplexity.py --patch-layers 0 --mode pre_down_proj
python experiments/compare_perplexity.py --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf
```

Run tiny fine-tuning comparisons:

```bash
python experiments/tiny_finetune.py --local-files-only --cache-dir models/hf --max-steps 20
python experiments/tiny_finetune.py --patch --patch-layers 0 --mode pre_down_proj --local-files-only --cache-dir models/hf --max-steps 20
python experiments/run_tiny_comparison.py --local-files-only --cache-dir models/hf --max-steps 20
python experiments/sweep_tiny.py --local-files-only --cache-dir models/hf --max-steps 25
python experiments/multiseed_compare.py --local-files-only --cache-dir models/hf --max-steps 25 --seeds 1,2,3,4,5
python experiments/multiseed_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
python experiments/ablation_compare.py --local-files-only --cache-dir models/hf --max-steps 50 --seeds 1,2,3,4,5 --shuffle-train --train-repeat 3
python scripts/plot_results.py
```

Interpret tiny fine-tuning results with `eval_loss_delta` first. Negative
values mean the fixed held-out eval loss improved after the tiny adaptation run.
Training loss can move noisily step to step because each step may use a
different short example. For multi-seed runs, compare the mean eval deltas and
the win count rather than a single seed. Use deterministic unshuffled runs for
sanity checks, and shuffled multi-seed runs for repeatability checks. Use the
ablation comparison to separate wrapper effects from the IBNN interaction.

Current constraints: no full training, no direct Ollama export, no
quantization, and no full-model surgery. By default only layer `0` is patched.
