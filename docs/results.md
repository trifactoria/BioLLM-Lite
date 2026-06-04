# BioLLM Lite Results

## Hypothesis

The BioMLP patch tests whether a lightweight IBNN transformation inside a
transformer MLP can improve tiny local adaptation compared with the unmodified
model and with wrapper-only controls.

The key question is whether any gain comes from the IBNN implicit interaction,
not merely from wrapping an MLP or changing the execution path.

## Three Separate Benchmarks

This document reports three different experiments. They answer different
questions and must not be conflated:

1. **Toy adaptation benchmark** (`ablation_compare.py`): hand-built prompts,
   fixed held-out eval set, measures final eval loss after a few tiny
   fine-tuning steps. Useful for clean ablation controls, weak as evidence.
2. **TinyStories learning-curve benchmark** (`compare_learning_curves.py`): a
   small slice of a public dataset, tracks held-out eval loss over training.
   The stronger of the two adaptation benchmarks.
3. **Paper-faithful robustness benchmark** (`robustness_compare.py`): measures
   how much eval loss degrades under controlled input-embedding noise. This is
   the property the IBNN paper actually claims to improve.

Benchmarks 1 and 2 test *adaptation quality* (which the paper does **not** claim
for a pretrained-and-converted model). Benchmark 3 tests *robustness* (which the
paper does claim). Keep them distinct when reading the results below.

## How To Read These Numbers

There are two different metrics in this document, and they do not agree:

- **Final eval loss (primary).** The held-out loss each model actually reaches.
  Lower is better. This is the honest quality comparison.
- **Eval-loss delta (secondary).** How far loss dropped from each run's own
  starting point. The BioMLP patch perturbs the pretrained activations, which
  *raises* the starting loss, so the patched model has more to "recover" and can
  post a larger delta even when its final loss is no better — or worse. Treat
  delta as a diagnostic only, never as evidence of quality.

Earlier versions of this document reported the toy "wins" using the delta
metric. Those were improvement-delta wins, **not** final-loss wins. On final
loss the picture is different and is described below.

## Toy Benchmark

The original fixed-eval ablation is a toy benchmark. It is useful for debugging
and ablation controls, but it is not strong evidence by itself because the data
is tiny and hand-built.

### What Was Tested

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

### Ablation Table

Primary metric first (final eval loss, lower is better), then the secondary
delta metric. Final-loss wins count seeds where the config's final loss beat
the baseline's; delta wins count seeds where the loss *drop* beat the baseline's.

| Config | Mean Final Eval Loss | Final-Loss Adv. vs Baseline | Final-Loss Wins | Mean Eval Delta | Delta Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3.524531 | +0.000000 | 0/5 | -0.148900 | 0/5 |
| Identity Control | 3.524531 | +0.000000 | 0/5 | -0.148900 | 0/5 |
| Lambda=0 Control | 3.524531 | +0.000000 | 0/5 | -0.148900 | 0/5 |
| BioMLP After MLP (`post_mlp`) | **3.514821** | **+0.009709** | **5/5** | -0.158829 | 5/5 |
| BioMLP Inside MLP (`pre_down_proj`) | 3.574515 | **-0.049984** | **0/5** | -0.175202 | 5/5 |

Loss is model surprise; lower is better. A *positive* final-loss advantage means
the config reached a lower final loss than the baseline.

The key row is `pre_down_proj`: it wins **5/5 on the delta metric** yet loses
**5/5 on final loss** (3.5745 vs the baseline's 3.5245, i.e. it is ~0.05 worse).
Its large delta is the model clawing back the loss the patch itself added at
initialization, not a genuine improvement. Only `post_mlp` is actually better on
the primary metric, and only by ~0.01.

### Toy Benchmark Charts

The primary chart is final eval loss (lower is better):

![Final eval loss](assets/final_eval_loss.png)

The remaining charts show the secondary delta metric. They are kept for
diagnosis, but remember that a tall improvement bar can coexist with a worse
final loss (see `pre_down_proj`):

![Eval loss improvement](assets/eval_loss_improvement.png)

![Advantage over baseline](assets/advantage_over_baseline.png)

![Seed win rate](assets/seed_win_rate.png)

### Interpretation

`identity` and `lambda_zero_pre_down_proj` matched the baseline exactly in this
run. That confirms the controls are clean: the wrapper overhead and the
pre-`down_proj` path with IBNN disabled change nothing.

On the **secondary** delta metric, both active IBNN modes posted a larger drop
than baseline, and `pre_down_proj` "won" 5/5. But on the **primary** final-loss
metric the result flips: `pre_down_proj` is the *worst* active config (~0.05
worse than baseline), because its large drop is just recovery from the higher
starting loss the patch creates. Only `post_mlp` reaches a genuinely lower final
loss, and only by ~0.01 — well within what five tiny seeds can produce by chance.

So the earlier "BioMLP Inside MLP is best" conclusion does not survive an honest
metric. If anything, `post_mlp` (IBNN after the MLP) is the better placement
here, and the effect is too small to call.

## Dataset Benchmark

The stronger benchmark path uses a small slice of a public dataset and tracks
held-out eval loss throughout training. The default dataset is
`roneneldan/TinyStories`.

Run:

```bash
python experiments/compare_learning_curves.py --train-samples 64 --eval-samples 32 --max-steps 30 --eval-every 10 --local-files-only --cache-dir models/hf
python scripts/plot_learning_curves.py
```

Dataset benchmark charts:

![Dataset learning curve](assets/dataset_learning_curve.png)

![BioMLP advantage over baseline by step](assets/dataset_biomlp_advantage.png)

These charts are the preferred evidence path once generated. They show how eval
loss changes over time, not just the final value.

#### Latest TinyStories Result

A single-seed run (64 train / 32 eval samples, 30 steps, `pre_down_proj` on
layer 0) gave:

| Model | Initial Eval Loss | Final Eval Loss |
| --- | ---: | ---: |
| Baseline | 2.108 | **2.091419** |
| BioMLP (`pre_down_proj`) | 2.116 | 2.098244 |

On the **primary** metric BioMLP was **slightly worse** on final eval loss by
**+0.006826**. As in the toy ablation, the patch started from a higher loss and
dropped slightly more, so it can look better on the delta metric while being
worse on the loss that matters. This is a single seed at tiny scale and the gap
is within noise; the honest reading is "no improvement, slightly worse."

## Paper-Faithful Robustness Benchmark

The two benchmarks above test *adaptation quality*. The IBNN paper (Mohedano et
al., `docs/updating-standard-neuron-model.pdf`) does not claim that bolting a
fixed-weight IBNN onto a pretrained model lowers its loss; its "second mode"
(convert a trained network to IBNN without retraining) is pitched for
**robustness to input perturbations**. This benchmark tests that claim instead.

It also uses the more paper-faithful insertion added in this milestone:

- `mode=pre_act`: IBNN solves `z = y - lambda * B(z)` on the gate **pre**-activation
  `y = gate_proj(x)`, then `act_fn` is applied — matching `v = phi(z)` in the
  paper. (The older `pre_down_proj` applies IBNN *after* the activation, on the
  GLU product, which does not correspond to the paper's neuron.)
- `neighbor_mode=uniform`: `B_i = mean_k tanh(p (z_k - z_i))` over all units, the
  paper's uniform interaction, instead of the cheap 2-neighbor ring.

Run:

```bash
python experiments/robustness_compare.py --local-files-only --cache-dir models/hf \
  --eval-samples 32 --mode pre_act --neighbor-mode uniform --patch-layers 0
python scripts/plot_robustness.py
```

The metric is **degradation = noisy eval loss − clean eval loss** under Gaussian
embedding noise (default `noise_std=0.1`, i.e. 10% of the embedding standard
deviation). Both models see identical noise. Lower degradation is better.

![Clean vs noisy eval loss](assets/robustness_clean_vs_noisy.png)

![Degradation under input noise](assets/robustness_degradation.png)

### Latest Robustness Result

Single layer patched (`pre_act`, `uniform`, layer 0 of 30), 32 TinyStories eval
samples, `noise_std=0.1`:

| Model | Clean Loss | Noisy Loss | Degradation |
| --- | ---: | ---: | ---: |
| Baseline | 2.103790 | 2.105103 | 0.001313 |
| BioMLP (`pre_act` + `uniform`) | 2.114504 | 2.116345 | 0.001841 |

Degradation advantage vs baseline: **−0.000528** (negative means BioMLP degraded
slightly *more*). At this dose — one patched MLP out of 30 layers, small noise —
there is **no robustness benefit**, and the absolute degradation is tiny for both
models. This is an honest null result and is expected: the paper's robustness
bound compounds across *all* layers, so a single-layer patch is a homeopathic
dose. The benchmark and the faithful insertion now exist; scaling the patch to
more layers and larger noise is the next thing to test.

## What This Suggests

Read honestly on final eval loss, the current evidence does **not** show that the
`pre_down_proj` BioMLP patch improves tiny local adaptation. On the toy ablation
it is the worst active config, and on the TinyStories run it is slightly worse
than baseline. The previously reported "wins" were delta-metric artifacts.

The one mildly positive signal is `post_mlp` (IBNN applied after the MLP), which
reached a ~0.01 lower final loss across five toy seeds. That is small, untested
on the dataset benchmark, and not yet significant — it is a hint about placement,
not a result.

## What This Does Not Prove Yet

These results are early and intentionally small. The toy benchmark is synthetic
and tiny. The dataset benchmark uses real public text, but the default run is
still intentionally small so it can run on a laptop. The effect size should be
treated as a local signal, not as a general language modeling claim.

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
