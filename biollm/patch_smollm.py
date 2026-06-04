"""Patch SmolLM-style transformer MLP blocks with an IBNN post-transform."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from torch import nn

from biollm.ibnn import IBNNLayer


class BioMLPWrapper(nn.Module):
    """Wrap an existing transformer MLP and apply IBNN to its output."""

    def __init__(
        self,
        original_mlp: nn.Module,
        hidden_dim: int,
        lambda_value: float = -0.05,
        p: float = 10.0,
        num_iterations: int = 5,
    ) -> None:
        super().__init__()
        self.original_mlp = original_mlp
        self.ibnn = IBNNLayer(
            hidden_dim=hidden_dim,
            lambda_value=lambda_value,
            p=p,
            num_iterations=num_iterations,
        )

    def forward(self, hidden_states, *args, **kwargs):
        output = self.original_mlp(hidden_states, *args, **kwargs)
        if isinstance(output, tuple):
            return (self.ibnn(output[0]), *output[1:])
        return self.ibnn(output)


def patch_smollm_mlp(
    model: nn.Module,
    layer_indexes: Iterable[int] = (0,),
    lambda_value: float = -0.05,
    p: float = 10.0,
    num_iterations: int = 5,
) -> nn.Module:
    """Wrap selected SmolLM-style decoder layer MLPs in-place.

    SmolLM causal LMs expose decoder blocks at ``model.model.layers`` and each
    block owns an ``mlp`` module. This helper also accepts the same layer shape
    directly on ``model.layers`` so tests and small local stand-ins can use it.
    """

    layers = _find_transformer_layers(model)
    selected_indexes = tuple(layer_indexes)
    if not selected_indexes:
        return model

    hidden_dim = _infer_hidden_dim(model)
    for index in selected_indexes:
        if index < 0 or index >= len(layers):
            raise IndexError(
                f"layer index {index} is out of range for {len(layers)} layers"
            )

        layer = layers[index]
        if not hasattr(layer, "mlp"):
            raise AttributeError(f"layer {index} does not have an mlp attribute")

        original_mlp = layer.mlp
        if isinstance(original_mlp, BioMLPWrapper):
            continue

        layer.mlp = BioMLPWrapper(
            original_mlp=original_mlp,
            hidden_dim=hidden_dim,
            lambda_value=lambda_value,
            p=p,
            num_iterations=num_iterations,
        )

    return model


def unpatch_smollm_mlp(
    model: nn.Module,
    layer_indexes: Iterable[int] | None = None,
) -> nn.Module:
    """Undo ``patch_smollm_mlp`` for selected layers, or all wrapped layers."""

    layers = _find_transformer_layers(model)
    selected_indexes: Sequence[int]
    if layer_indexes is None:
        selected_indexes = tuple(range(len(layers)))
    else:
        selected_indexes = tuple(layer_indexes)

    for index in selected_indexes:
        if index < 0 or index >= len(layers):
            raise IndexError(
                f"layer index {index} is out of range for {len(layers)} layers"
            )

        layer = layers[index]
        if isinstance(getattr(layer, "mlp", None), BioMLPWrapper):
            layer.mlp = layer.mlp.original_mlp

    return model


def get_patched_layer_indexes(model: nn.Module) -> list[int]:
    """Return decoder layer indexes whose MLP is currently wrapped."""

    return [
        index
        for index, layer in enumerate(_find_transformer_layers(model))
        if isinstance(getattr(layer, "mlp", None), BioMLPWrapper)
    ]


def _find_transformer_layers(model: nn.Module) -> Sequence[nn.Module]:
    layer_containers = (
        ("model", "layers"),
        ("model", "model", "layers"),
        ("layers",),
    )

    for path in layer_containers:
        current = model
        for name in path:
            current = getattr(current, name, None)
            if current is None:
                break
        if current is not None and len(current) > 0:
            if all(hasattr(layer, "mlp") for layer in current):
                return current

    raise ValueError(
        "Could not find SmolLM-style transformer layers with an mlp attribute"
    )


def _infer_hidden_dim(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    for name in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value

    layers = _find_transformer_layers(model)
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        for attr_path in (
            ("down_proj", "out_features"),
            ("c_proj", "out_features"),
            ("fc2", "out_features"),
            ("out_proj", "out_features"),
            ("dense_4h_to_h", "out_features"),
        ):
            current = mlp
            for name in attr_path:
                current = getattr(current, name, None)
                if current is None:
                    break
            if isinstance(current, int) and current > 0:
                return current

    raise ValueError(
        "Could not infer hidden size from model.config or MLP output projection"
    )
