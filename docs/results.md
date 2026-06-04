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

| Config | Mean Eval Delta | Std Eval Delta | Wins vs Baseline | Mean Advantage vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| baseline | -0.148900 | 0.006298 | 0 | 0.000000 |
| identity | -0.148900 | 0.006298 | 0 | 0.000000 |
| lambda_zero_pre_down_proj | -0.148900 | 0.006298 | 0 | 0.000000 |
| post_mlp | -0.158829 | 0.002434 | 5 | -0.009928 |
| pre_down_proj | -0.175202 | 0.003272 | 5 | -0.026302 |

Negative eval deltas are better because they mean held-out eval loss decreased
after the tiny adaptation run.

## Charts

![Ablation mean eval delta](assets/ablation_mean_eval_delta.png)

![Advantage vs baseline](assets/ablation_advantage_vs_baseline.png)

![Win count vs baseline](assets/ablation_win_count_vs_baseline.png)

## Interpretation

`identity` and `lambda_zero_pre_down_proj` matched the baseline exactly in this
run. That suggests the measured gain is not explained by wrapper overhead or by
the pre-`down_proj` path with IBNN disabled.

Both active IBNN modes improved mean eval delta over baseline. The stronger
result was `pre_down_proj`, which also won against baseline for all five seeds.
This supports the working hypothesis that the internal MLP-channel insertion is
the more meaningful BioMLP placement for this tiny experiment.

## Limitations

These results are early and intentionally small. The dataset is synthetic and
tiny, the model is only trained for 50 steps, and no full fine-tuning or
external benchmark has been run. The effect size should be treated as a local
signal, not as a general language modeling claim.

The patched model is also a custom PyTorch runtime modification. It is not a
standard Ollama, GGUF, or adapter artifact.

## Next Steps

- Repeat the ablation with more seeds and longer but still laptop-safe runs.
- Add a small real text dataset while keeping a fixed held-out eval split.
- Track confidence intervals for eval deltas.
- Explore whether the effect survives adapter training or bake-back into normal
  architecture-compatible weights.
- Keep export work separate from runtime patch experiments.
