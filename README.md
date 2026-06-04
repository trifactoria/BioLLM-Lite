# BioLLM Lite

Experimental project for testing implicit-bias BioNeuron / IBNN-inspired layers inside tiny transformer language models.

Reference paper should be placed at:

`docs/updating-standard-neuron-model.pdf`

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

## Model Cache

Hugging Face model weights are downloaded by `transformers` and cached outside
this repository, normally under `~/.cache/huggingface`. They are not committed
to this repo.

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
```

Run patched smoke tests:

```bash
python experiments/smoke_test.py --patch --patch-layers 0 --mode post_mlp
python experiments/smoke_test.py --patch --patch-layers 0 --mode pre_down_proj
```

Compare tiny-sample perplexity:

```bash
python experiments/compare_perplexity.py --patch-layers 0 --mode post_mlp
python experiments/compare_perplexity.py --patch-layers 0 --mode pre_down_proj
```

Current constraints: no fine-tuning, no Ollama, no quantization, and no
full-model surgery. By default only layer `0` is patched.
