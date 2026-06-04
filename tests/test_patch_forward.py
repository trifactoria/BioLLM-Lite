from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from biollm.patch_smollm import (
    BioMLPWrapper,
    get_patched_layer_indexes,
    patch_smollm_mlp,
    unpatch_smollm_mlp,
)


class CountingMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.calls = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.proj(hidden_states)


class FakeLlamaMLP(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        return self.down_proj(gate * up)


class FakeDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        mlp: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.mlp = mlp if mlp is not None else CountingMLP(hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mlp(hidden_states)


class FakeSmolLM(nn.Module):
    def __init__(
        self,
        num_layers: int = 2,
        hidden_dim: int = 8,
        llama_style: bool = False,
        intermediate_dim: int = 16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_dim)
        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            mlp = None
            if llama_style:
                mlp = FakeLlamaMLP(hidden_dim, intermediate_dim)
            layers.append(FakeDecoderLayer(hidden_dim, mlp=mlp))
        self.model.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


def test_bio_mlp_wrapper_post_mlp_preserves_shape() -> None:
    wrapper = BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8, mode="post_mlp")
    x = torch.randn(2, 3, 8)

    y = wrapper(x)

    assert y.shape == x.shape


def test_bio_mlp_wrapper_post_mlp_calls_original_mlp() -> None:
    original_mlp = CountingMLP(hidden_dim=8)
    wrapper = BioMLPWrapper(original_mlp, hidden_dim=8, mode="post_mlp")
    x = torch.randn(2, 3, 8)

    wrapper(x)

    assert original_mlp.calls == 1


def test_bio_mlp_wrapper_pre_down_proj_preserves_shape() -> None:
    wrapper = BioMLPWrapper(
        FakeLlamaMLP(hidden_dim=8, intermediate_dim=16),
        hidden_dim=8,
        mode="pre_down_proj",
    )
    x = torch.randn(2, 3, 8)

    y = wrapper(x)

    assert y.shape == x.shape
    assert wrapper.ibnn.hidden_dim == 16


def test_bio_mlp_wrapper_identity_calls_original_unchanged() -> None:
    original_mlp = CountingMLP(hidden_dim=8)
    wrapper = BioMLPWrapper(original_mlp, hidden_dim=8, mode="identity")
    x = torch.randn(2, 3, 8)

    y = wrapper(x)
    expected = original_mlp.proj(x)

    assert torch.allclose(y, expected)
    assert original_mlp.calls == 1
    assert wrapper.ibnn is None


def test_bio_mlp_wrapper_lambda_zero_uses_pre_down_proj_identity_ibnn() -> None:
    original_mlp = FakeLlamaMLP(hidden_dim=8, intermediate_dim=16)
    wrapper = BioMLPWrapper(original_mlp, hidden_dim=8, mode="lambda_zero")
    x = torch.randn(2, 3, 8)

    y = wrapper(x)
    expected = original_mlp(x)

    assert torch.allclose(y, expected)
    assert wrapper.ibnn.hidden_dim == 16
    assert wrapper.ibnn.lambda_value == 0.0


def test_bio_mlp_wrapper_invalid_mode_raises_value_error() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8, mode="unknown")


def test_bio_mlp_wrapper_pre_down_proj_requires_llama_style_mlp() -> None:
    with pytest.raises(ValueError, match="gated MLP modes"):
        BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8, mode="pre_down_proj")


def test_bio_mlp_wrapper_lambda_zero_requires_llama_style_mlp() -> None:
    with pytest.raises(ValueError, match="gated MLP modes"):
        BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8, mode="lambda_zero")


def test_bio_mlp_wrapper_pre_act_preserves_shape() -> None:
    wrapper = BioMLPWrapper(
        FakeLlamaMLP(hidden_dim=8, intermediate_dim=16),
        hidden_dim=8,
        mode="pre_act",
        neighbor_mode="uniform",
    )
    x = torch.randn(2, 3, 8)

    y = wrapper(x)

    assert y.shape == x.shape
    assert wrapper.ibnn.hidden_dim == 16
    assert wrapper.ibnn.neighbor_mode == "uniform"


def test_bio_mlp_wrapper_pre_act_requires_llama_style_mlp() -> None:
    with pytest.raises(ValueError, match="gated MLP modes"):
        BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8, mode="pre_act")


def test_patch_smollm_mlp_wraps_only_selected_layers() -> None:
    model = FakeSmolLM(num_layers=3, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    original_layer_1_mlp = model.model.layers[1].mlp

    patched = patch_smollm_mlp(model, layer_indexes=(1,), mode="post_mlp")

    assert patched is model
    assert get_patched_layer_indexes(model) == [1]
    assert model.model.layers[0].mlp is original_layer_0_mlp
    assert model.model.layers[1].mlp.original_mlp is original_layer_1_mlp


def test_patched_fake_model_forward_pass_preserves_shape_and_calls_original() -> None:
    model = FakeSmolLM(num_layers=2, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    patch_smollm_mlp(model, layer_indexes=(0,), mode="post_mlp")
    x = torch.randn(2, 3, 8)

    y = model(x)

    assert y.shape == x.shape
    assert original_layer_0_mlp.calls == 1


def test_patched_fake_llama_style_model_pre_down_proj_forward_pass() -> None:
    model = FakeSmolLM(
        num_layers=2,
        hidden_dim=8,
        llama_style=True,
        intermediate_dim=16,
    )
    patch_smollm_mlp(model, layer_indexes=(0,), mode="pre_down_proj")
    x = torch.randn(2, 3, 8)

    y = model(x)

    assert y.shape == x.shape
    assert get_patched_layer_indexes(model) == [0]
    assert model.model.layers[0].mlp.ibnn.hidden_dim == 16


def test_patch_smollm_mlp_all_patches_every_layer() -> None:
    model = FakeSmolLM(num_layers=4, hidden_dim=8)

    patch_smollm_mlp(model, layer_indexes="all", mode="post_mlp")

    assert get_patched_layer_indexes(model) == [0, 1, 2, 3]


def test_patch_smollm_mlp_invalid_mode_raises_value_error() -> None:
    model = FakeSmolLM(num_layers=2, hidden_dim=8)

    with pytest.raises(ValueError, match="mode must be one of"):
        patch_smollm_mlp(model, layer_indexes=(0,), mode="unknown")


def test_unpatch_smollm_mlp_restores_original_mlp() -> None:
    model = FakeSmolLM(num_layers=2, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    patch_smollm_mlp(model, layer_indexes=(0,))

    unpatch_smollm_mlp(model, layer_indexes=(0,))

    assert model.model.layers[0].mlp is original_layer_0_mlp
    assert get_patched_layer_indexes(model) == []
