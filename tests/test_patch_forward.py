from __future__ import annotations

from types import SimpleNamespace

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


class FakeDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = CountingMLP(hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mlp(hidden_states)


class FakeSmolLM(nn.Module):
    def __init__(self, num_layers: int = 2, hidden_dim: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_dim)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [FakeDecoderLayer(hidden_dim) for _ in range(num_layers)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


def test_bio_mlp_wrapper_preserves_shape() -> None:
    wrapper = BioMLPWrapper(CountingMLP(hidden_dim=8), hidden_dim=8)
    x = torch.randn(2, 3, 8)

    y = wrapper(x)

    assert y.shape == x.shape


def test_bio_mlp_wrapper_calls_original_mlp() -> None:
    original_mlp = CountingMLP(hidden_dim=8)
    wrapper = BioMLPWrapper(original_mlp, hidden_dim=8)
    x = torch.randn(2, 3, 8)

    wrapper(x)

    assert original_mlp.calls == 1


def test_patch_smollm_mlp_wraps_only_selected_layers() -> None:
    model = FakeSmolLM(num_layers=3, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    original_layer_1_mlp = model.model.layers[1].mlp

    patched = patch_smollm_mlp(model, layer_indexes=(1,))

    assert patched is model
    assert get_patched_layer_indexes(model) == [1]
    assert model.model.layers[0].mlp is original_layer_0_mlp
    assert model.model.layers[1].mlp.original_mlp is original_layer_1_mlp


def test_patched_fake_model_forward_pass_preserves_shape_and_calls_original() -> None:
    model = FakeSmolLM(num_layers=2, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    patch_smollm_mlp(model, layer_indexes=(0,))
    x = torch.randn(2, 3, 8)

    y = model(x)

    assert y.shape == x.shape
    assert original_layer_0_mlp.calls == 1


def test_unpatch_smollm_mlp_restores_original_mlp() -> None:
    model = FakeSmolLM(num_layers=2, hidden_dim=8)
    original_layer_0_mlp = model.model.layers[0].mlp
    patch_smollm_mlp(model, layer_indexes=(0,))

    unpatch_smollm_mlp(model, layer_indexes=(0,))

    assert model.model.layers[0].mlp is original_layer_0_mlp
    assert get_patched_layer_indexes(model) == []
