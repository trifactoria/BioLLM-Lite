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

### Reading The Metric

- **Degradation = noisy eval loss − clean eval loss.** It is how much a model's
  held-out loss gets worse when the input embeddings are perturbed. Lower is
  better (a perfectly robust model would have degradation 0).
- **Advantage = baseline degradation − patched degradation.** A **positive**
  advantage means the patched model degraded *less* than the baseline, i.e. it
  was more robust to the same noise. Clean loss is reported too, because the
  patch raises clean loss slightly; degradation isolates the robustness effect
  from that offset.

### Latest Robustness Results

All decoder layers patched (`--patch-layers all`, `pre_act`, `uniform`), 32
TinyStories eval samples. The same noise is applied to both models.

**`noise_std = 0.3`**

| Model | Clean Loss | Noisy Loss | Degradation |
| --- | ---: | ---: | ---: |
| Baseline | 2.103790 | 2.168576 | 0.064787 |
| BioMLP (`pre_act` + `uniform`, all layers) | 2.122532 | 2.180128 | **0.057595** |

Degradation advantage vs baseline: **+0.007191** (BioMLP degraded less).

**`noise_std = 0.5`**

| Model | Clean Loss | Noisy Loss | Degradation |
| --- | ---: | ---: | ---: |
| Baseline | 2.103790 | 2.356596 | 0.252806 |
| BioMLP (`pre_act` + `uniform`, all layers) | 2.122532 | 2.365286 | **0.242754** |

Degradation advantage vs baseline: **+0.010053** (BioMLP degraded less).

When the patch is applied to **all** layers, the patched model degrades slightly
less than the baseline under noise, and the gap grows with the noise level
(+0.0072 at 0.3, +0.0101 at 0.5). This is the direction the IBNN paper predicts
for robustness, and it is the most paper-aligned positive signal in this repo.

It is also **small** and **preliminary**: single seed, one 135M model, synthetic
Gaussian embedding noise, and the patch raises clean loss by ~0.02, so it is not
a free win. For contrast, a single-layer patch at `noise_std=0.1` showed no
benefit (advantage −0.000528) — consistent with the paper's robustness bound
compounding across layers, so the all-layer dose is what matters. The effect
needs more seeds, more models, and real perturbation tests before it can be
called a result; see "Next research steps."

## What This Suggests

Read honestly on final eval loss, the current evidence does **not** show that the
`pre_down_proj` BioMLP patch improves tiny local adaptation. On the toy ablation
it is the worst active config, and on the TinyStories run it is slightly worse
than baseline. The previously reported "wins" were delta-metric artifacts.

There are two mild positive signals, both small and unconfirmed:

- On the toy ablation, `post_mlp` (IBNN after the MLP) reached a ~0.01 lower
  final loss across five seeds — a hint about placement, not a result.
- On the robustness benchmark, the all-layer paper-faithful patch degraded less
  than baseline under embedding noise, with the advantage growing as noise grew
  (+0.0072 at `noise_std=0.3`, +0.0101 at `0.5`). This is the most paper-aligned
  positive signal here, because robustness is what the paper actually claims.

Neither signal is strong enough to say BioMLP is better. The honest summary is:
adaptation quality is neutral-to-slightly-worse, and robustness shows a small,
consistent, paper-aligned edge that needs replication.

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

## What This Project Demonstrates

Independent of whether BioMLP "wins", this repo is a worked example of:

- **PyTorch model surgery**: an implicit fixed-point IBNN layer
  (`z = y − λ·B(z)`) built from scratch, differentiable, with no trainable
  parameters and a memory-bounded uniform interaction.
- **Hugging Face transformer patching**: swapping a live SmolLM2 MLP for a
  wrapper at runtime, in multiple placements, with clean patch/unpatch and
  checkpoint save/load.
- **Controlled ablations**: identity and `lambda_zero` controls that match the
  baseline bit-for-bit, isolating the IBNN interaction from wrapper overhead.
- **Dataset benchmarking**: a held-out TinyStories learning-curve harness with a
  clean train/eval split.
- **Robustness benchmarking**: a paper-faithful input-noise degradation test
  with shared noise across models.
- **Honest reporting**: catching and correcting a biased delta metric, and
  reporting neutral and negative results rather than only the flattering ones.

## Next Research Steps

- **Multi-seed robustness**: repeat the all-layer noise sweep across several
  seeds and report mean ± std / confidence intervals, to confirm the small edge
  is real and not single-seed luck.
- **Larger models**: test whether the robustness signal holds on bigger SmolLM2
  / other Llama-style checkpoints.
- **Real perturbations**: replace synthetic Gaussian embedding noise with
  token-level typo/swap perturbations and gradient-based adversarial attacks
  (the paper's PGD/Pixle-style tests).
- **From-scratch training**: train a small IBNN model from scratch with SGD (the
  paper's primary mode) instead of patching a pretrained model, and compare
  sample efficiency and memorization.
- **Hyperparameter sweep**: scan `lambda`, `p`, `num_iterations`, and placement
  to map where (if anywhere) the patch helps without hurting clean loss.
