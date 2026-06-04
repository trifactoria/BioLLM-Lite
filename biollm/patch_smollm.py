"""Patch SmolLM-style transformer MLP blocks with IBNN transformations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from torch import nn

from biollm.ibnn import IBNNLayer


PATCH_MODE_CHOICES = (
    "identity",
    "lambda_zero",
    "post_mlp",
    "pre_down_proj",
    "pre_act",
)
VALID_PATCH_MODES = set(PATCH_MODE_CHOICES)

# Modes that operate inside the gated MLP and therefore need the intermediate
# (expanded) dimension and a Llama-style MLP with gate/up/down/act_fn.
_GATED_MLP_MODES = {"lambda_zero", "pre_down_proj", "pre_act"}


class BioMLPWrapper(nn.Module):
    """Wrap an existing transformer MLP and apply IBNN in a selected mode."""

    def __init__(
        self,
        original_mlp: nn.Module,
        hidden_dim: int,
        lambda_value: float = -0.05,
        p: float = 10.0,
        num_iterations: int = 5,
        mode: str = "post_mlp",
        neighbor_mode: str = "local_roll",
    ) -> None:
        super().__init__()
        if mode not in VALID_PATCH_MODES:
            valid = ", ".join(sorted(VALID_PATCH_MODES))
            raise ValueError(f"mode must be one of: {valid}")

        self.original_mlp = original_mlp
        self.mode = mode
        ibnn_hidden_dim = hidden_dim
        if mode in _GATED_MLP_MODES:
            self._validate_gated_mlp(original_mlp)
            ibnn_hidden_dim = self._infer_intermediate_dim(original_mlp)

        if mode == "identity":
            self.ibnn = None
        else:
            if mode == "lambda_zero":
                lambda_value = 0.0
            self.ibnn = IBNNLayer(
                hidden_dim=ibnn_hidden_dim,
                lambda_value=lambda_value,
                p=p,
                num_iterations=num_iterations,
                neighbor_mode=neighbor_mode,
            )

    def forward(self, hidden_states, *args, **kwargs):
        if self.mode == "identity":
            return self.original_mlp(hidden_states, *args, **kwargs)
        if self.mode in {"lambda_zero", "pre_down_proj"}:
            return self._forward_pre_down_proj(hidden_states)
        if self.mode == "pre_act":
            return self._forward_pre_act(hidden_states)

        output = self.original_mlp(hidden_states, *args, **kwargs)
        if isinstance(output, tuple):
            return (self.ibnn(output[0]), *output[1:])
        return self.ibnn(output)

    def _forward_pre_down_proj(self, hidden_states):
        original_mlp = self.original_mlp
        gate = original_mlp.act_fn(original_mlp.gate_proj(hidden_states))
        up = original_mlp.up_proj(hidden_states)
        if self.ibnn is None:
            raise RuntimeError("pre_down_proj mode requires an IBNN layer")
        hidden = self.ibnn(gate * up)
        return original_mlp.down_proj(hidden)

    def _forward_pre_act(self, hidden_states):
        """Paper-faithful insertion: IBNN on the gate pre-activation.

        The intermediate units are treated as the standard-model neurons whose
        pre-activation feeds the nonlinearity. IBNN solves z = y - lambda B(z)
        on that pre-activation y = gate_proj(x), then the activation phi = act_fn
        is applied to z, matching v = phi(z) in Eq. (3).
        """

        original_mlp = self.original_mlp
        if self.ibnn is None:
            raise RuntimeError("pre_act mode requires an IBNN layer")
        gate_y = original_mlp.gate_proj(hidden_states)
        gate_z = self.ibnn(gate_y)
        gate = original_mlp.act_fn(gate_z)
        up = original_mlp.up_proj(hidden_states)
        hidden = gate * up
        return original_mlp.down_proj(hidden)

    @staticmethod
    def _validate_gated_mlp(original_mlp: nn.Module) -> None:
        required_attrs = ("gate_proj", "up_proj", "down_proj", "act_fn")
        missing = [name for name in required_attrs if not hasattr(original_mlp, name)]
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(
                "gated MLP modes (lambda_zero, pre_down_proj, pre_act) require an "
                "MLP with gate_proj, up_proj, down_proj, and act_fn; "
                f"missing: {missing_text}"
            )

    @staticmethod
    def _infer_intermediate_dim(original_mlp: nn.Module) -> int:
        for attr_path in (
            ("up_proj", "out_features"),
            ("gate_proj", "out_features"),
            ("up_proj", "nf"),
            ("gate_proj", "nf"),
        ):
            current = original_mlp
            for name in attr_path:
                current = getattr(current, name, None)
                if current is None:
                    break
            if isinstance(current, int) and current > 0:
                return current

        raise ValueError(
            "pre_down_proj mode could not infer intermediate dimension from "
            "up_proj.out_features or gate_proj.out_features"
        )


def patch_smollm_mlp(
    model: nn.Module,
    layer_indexes: Iterable[int] | str = (0,),
    lambda_value: float = -0.05,
    p: float = 10.0,
    num_iterations: int = 5,
    mode: str = "post_mlp",
    neighbor_mode: str = "local_roll",
) -> nn.Module:
    """Wrap selected SmolLM-style decoder layer MLPs in-place.

    SmolLM causal LMs expose decoder blocks at ``model.model.layers`` and each
    block owns an ``mlp`` module. This helper also accepts the same layer shape
    directly on ``model.layers`` so tests and small local stand-ins can use it.

    ``layer_indexes`` may be an iterable of indexes or the string ``"all"`` to
    patch every decoder layer.
    """

    if mode not in VALID_PATCH_MODES:
        valid = ", ".join(sorted(VALID_PATCH_MODES))
        raise ValueError(f"mode must be one of: {valid}")

    layers = _find_transformer_layers(model)
    selected_indexes = _resolve_layer_indexes(layer_indexes, len(layers))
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
            mode=mode,
            neighbor_mode=neighbor_mode,
        )

    return model


def _resolve_layer_indexes(
    layer_indexes: Iterable[int] | str,
    layer_count: int,
) -> tuple[int, ...]:
    """Expand ``"all"`` to every layer, otherwise pass indexes through."""

    if isinstance(layer_indexes, str):
        if layer_indexes == "all":
            return tuple(range(layer_count))
        raise ValueError(
            f"layer_indexes string must be 'all', got {layer_indexes!r}"
        )
    return tuple(layer_indexes)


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
