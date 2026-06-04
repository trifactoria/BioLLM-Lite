# Ollama Export Plan

BioLLM currently patches a Hugging Face PyTorch model at runtime with a custom
`BioMLPWrapper`. That wrapper changes model execution, so the patched model is
not directly Ollama-compatible yet.

Tiny fine-tuning can now save BioMLP runtime checkpoints. These checkpoints are
PyTorch `state_dict` files plus `patch_config.json` metadata. They are useful
inside this repository, but they still require the BioLLM Python code to rebuild
the patched module graph. They are not Hugging Face architecture-compatible
model directories, Ollama models, GGUF files, or adapter artifacts.

Ollama generally expects supported model architectures, compatible safetensors
or GGUF artifacts, and in some cases supported adapters. The current BioMLP
runtime wrapper needs a later export strategy.

## A. Adapter Path

Fine-tune LoRA or another supported adapter type so the learned behavior is
stored in adapter weights rather than a custom runtime module.

If the base model and adapter format are compatible with Ollama, the adapter
could be referenced from an Ollama `Modelfile` with `ADAPTER`.

This path depends on future training work and adapter compatibility. The
current untrained BioMLP wrapper is not itself an adapter.

## B. Bake-Back Path

Train or distill the BioMLP-modified behavior back into a normal,
architecture-compatible model.

After the behavior is represented by ordinary model weights, export can follow
the normal Hugging Face to GGUF path for a supported architecture.

This is likely the cleanest path for broad runtime compatibility, but it
requires a training or distillation step that has not been implemented yet.

## C. Custom Runtime Path

Keep BioLLM as a PyTorch runtime while the model depends on `BioMLPWrapper`.

This path preserves the exact custom computation today, but it does not produce
a standard Ollama artifact. Direct Ollama or llama.cpp support would require
the modified architecture to be implemented and accepted by that runtime.

Current BioMLP runtime checkpoints belong to this path. They are reloadable by
`biollm.checkpointing.load_biomlp_runtime_checkpoint`, not by Ollama.
