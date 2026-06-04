# BioLLM Lite

Experimental project for testing implicit-bias BioNeuron / IBNN-inspired layers inside tiny transformer language models.

Reference paper should be placed at:

`docs/updating-standard-neuron-model.pdf`

Initial goal:

1. Implement an IBNNLayer in PyTorch.
2. Verify shape preservation and gradient flow.
3. Run baseline smoke tests on a tiny Hugging Face causal LM.
4. Only after baseline works, patch one MLP/feed-forward layer.
