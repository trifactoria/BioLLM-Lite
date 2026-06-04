# BioLLM Lite Results

## Hypothesis

The BioMLP patch tests whether a lightweight IBNN transformation inside a
transformer MLP can improve tiny local adaptation compared with the unmodified
model and with wrapper-only controls.

The key question is whether any gain comes from the IBNN implicit interaction,
not merely from wrapping an MLP or changing the execution path.

## What Was Tested

The current fixed-eval ablation used `HuggingFaceTB/SmolLM2-135M-Instruct` from
the local Hugging Face cache. Each run used:

- 50 tiny fine-tuning steps
- seeds `1,2,3,4,5`
- deterministic shuffled training order
- `train_repeat=3`
- fixed held-out eval examples
- eval loss delta as the primary metric

Compared configurations:

- `baseline`: unmodified model
- `identity`: wrapper calls the original MLP unchanged
- `lambda_zero_pre_down_proj`: pre-`down_proj` IBNN path with `lambda_value=0`
- `post_mlp`: IBNN after original MLP output
- `pre_down_proj`: IBNN inside the expanded MLP channel before `down_proj`

## Ablation Table

| Config | Mean Eval Delta | Eval Loss Improvement | Wins vs Baseline | Extra Improvement vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| Baseline | -0.148900 | 0.148900 | 0 | 0.000000 |
| Identity Control | -0.148900 | 0.148900 | 0 | 0.000000 |
| Lambda=0 Control | -0.148900 | 0.148900 | 0 | 0.000000 |
| BioMLP After MLP | -0.158829 | 0.158829 | 5 | 0.009928 |
| BioMLP Inside MLP | -0.175202 | 0.175202 | 5 | 0.026302 |

Loss is model surprise; lower loss is better. The raw eval delta is negative
when loss drops after training. The charts below convert that into positive
improvement, so taller bars are better.

## Charts

![Eval loss improvement](assets/eval_loss_improvement.png)

![Advantage over baseline](assets/advantage_over_baseline.png)

![Seed win rate](assets/seed_win_rate.png)

## Interpretation

`identity` and `lambda_zero_pre_down_proj` matched the baseline exactly in this
run. That suggests the measured gain is not explained by wrapper overhead or by
the pre-`down_proj` path with IBNN disabled.

Both active IBNN modes improved mean eval delta over baseline. The stronger
result was `pre_down_proj`, which also won against baseline for all five seeds.
This supports the working hypothesis that the internal MLP-channel insertion is
the more meaningful BioMLP placement for this tiny experiment.

## What This Suggests

In this tiny benchmark, the BioMLP Inside MLP patch produced the largest held-out
loss improvement. The identity and Lambda=0 controls did not improve over the
baseline, so the current result points to the active IBNN interaction as the
useful part of the patch.

The BioMLP After MLP patch also improved over baseline, but less than the
inside-MLP insertion. That suggests placement matters: applying IBNN inside the
expanded feed-forward channel appears more effective than applying it after the
MLP has projected back to hidden size.

## What This Does Not Prove Yet

These results are early and intentionally small. The dataset is synthetic and
tiny, the model is only trained for 50 steps, and no full fine-tuning or
external benchmark has been run. The effect size should be treated as a local
signal, not as a general language modeling claim.

The patched model is also a custom PyTorch runtime modification. It is not a
standard Ollama, GGUF, or adapter artifact.

This does not yet prove that BioMLP improves general language modeling, scales
to larger datasets, survives longer training, or can be exported to standard
inference runtimes. It is evidence that the current insertion is worth testing
more seriously.

## Next Steps

- Repeat the ablation with more seeds and longer but still laptop-safe runs.
- Add a small real text dataset while keeping a fixed held-out eval split.
- Track confidence intervals for eval deltas.
- Explore whether the effect survives adapter training or bake-back into normal
  architecture-compatible weights.
- Keep export work separate from runtime patch experiments.
