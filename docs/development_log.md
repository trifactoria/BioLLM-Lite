# Development Log

## Milestone 1

Implemented `IBNNLayer` in PyTorch. The layer preserves tensor shape, supports
2D and 3D hidden-state tensors, and has tests for shape, gradient flow, and
identity behavior when `lambda_value=0`.

## Milestone 2

Added reversible SmolLM-style MLP patching. The first patch mode, `post_mlp`,
keeps the pretrained MLP intact and applies IBNN after the original MLP output:

```python
output = original_mlp(hidden_states)
output = ibnn(output)
return output
```

## Milestone 3

Added selectable patch modes. The new `pre_down_proj` mode supports
Llama/SmolLM-style MLPs with `gate_proj`, `up_proj`, `down_proj`, and `act_fn`,
and inserts IBNN in the expanded feed-forward channel before `down_proj`.

## Milestone 4

Added an explicit local workflow for downloading models into a repo-local cache,
running experiments from cached files, saving patch metadata under `outputs/`,
and documenting future Ollama export options.

## Milestone 5

Added a tiny local fine-tuning comparison. It runs a very small causal-LM
training loop for either the baseline or patched model, prints loss at each
step, and saves metrics JSON only by default.

## Milestone 6

Added a fixed evaluation harness. Tiny fine-tuning reports average held-out eval
loss before and after training, using the same eval examples for every run.
Fixed eval loss delta is the primary comparison metric.

## Milestone 7

Added multi-seed comparison for repeatability. It runs baseline and the selected
BioMLP patch config across multiple seeds, then reports mean/std eval loss
deltas and a win count.

## Milestone 8

Made multi-seed runs seed-dependent by adding deterministic training-set
shuffling. The eval set stays fixed and unshuffled, while `--shuffle-train` and
`--train-repeat` control the repeated training sequence.

## Milestone 9

Added ablation controls. `identity` tests wrapper-only overhead, `lambda_zero`
tests the pre-`down_proj` insertion with IBNN disabled, and the active BioMLP
modes remain `post_mlp` and `pre_down_proj`.

## Milestone 10

Added result plotting and `docs/results.md`, with GitHub-friendly charts and a
plain-English interpretation of the ablation results.

## Milestone 11

Added a local Gradio demo for side-by-side baseline and BioMLP runtime-patched
generation.

## Milestone 12

Made the demo more honest and useful by using chat templates where available,
showing completions separately from raw output, reporting timing metrics, and
stating that raw runtime generation is not the same as the fine-tuned benchmark.

## Milestone 13

Added optional checkpoint saving/loading for tiny fine-tuned baseline and BioMLP
runs. Baseline checkpoints are standard Hugging Face checkpoints; BioMLP
checkpoints are PyTorch runtime state-dict checkpoints that require this
project's Python code to reload.
