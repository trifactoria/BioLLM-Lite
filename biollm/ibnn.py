"""Implicit-bias neural network layers.

This module contains the first small, testable piece of the project: an
implicit-bias transformation that can later be inserted around transformer MLP
activations. It intentionally does not patch any model classes yet.
"""

from __future__ import annotations

import torch
from torch import nn


class IBNNLayer(nn.Module):
    """Apply a differentiable implicit-bias update over the hidden dimension.

    The layer solves the fixed-point equation

        z = y - lambda_value * B(z)

    with a small, unrolled fixed-point iteration. The bias term is a lightweight
    local-neighbor approximation of

        B_i(z) = sum_k w_ik * tanh(p * (z_k - z_i)).

    By default each hidden unit interacts only with its immediate left and right
    rolled neighbors. That keeps memory O(batch * seq_len * hidden_dim), avoids
    an O(hidden_dim^2) interaction matrix, and introduces no trainable weights.

    Args:
        hidden_dim: Size of the last tensor dimension.
        lambda_value: Strength and sign of the implicit bias term.
        p: Slope used inside tanh(p * delta).
        num_iterations: Number of fixed-point refinement steps.
        neighbor_mode: Interaction pattern. Supported values are:
            ``"local_roll"`` for immediate rolled neighbors, ``"local"`` as an
            alias, and ``"none"`` for an identity transformation.
    """

    def __init__(
        self,
        hidden_dim: int,
        lambda_value: float = -0.05,
        p: float = 10.0,
        num_iterations: int = 5,
        neighbor_mode: str = "local_roll",
    ) -> None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_iterations < 0:
            raise ValueError("num_iterations must be non-negative")

        valid_neighbor_modes = {"local_roll", "local", "none"}
        if neighbor_mode not in valid_neighbor_modes:
            valid = ", ".join(sorted(valid_neighbor_modes))
            raise ValueError(f"neighbor_mode must be one of: {valid}")

        self.hidden_dim = hidden_dim
        self.lambda_value = float(lambda_value)
        self.p = float(p)
        self.num_iterations = int(num_iterations)
        self.neighbor_mode = neighbor_mode

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Return the implicit-bias transform of ``y`` with the same shape."""

        if y.ndim not in (2, 3):
            raise ValueError(
                "IBNNLayer expects input shaped [batch, hidden_dim] or "
                "[batch, seq_len, hidden_dim]"
            )
        if y.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"expected hidden_dim={self.hidden_dim}, got {y.shape[-1]}"
            )

        # With lambda=0 the implicit equation is exactly z=y. Returning early
        # avoids tiny numerical differences and makes the identity behavior
        # explicit for tests and future MLP patching.
        if self.lambda_value == 0.0 or self.num_iterations == 0:
            return y

        z = y
        for _ in range(self.num_iterations):
            z = y - self.lambda_value * self._bias_term(z)
        return z

    def _bias_term(self, z: torch.Tensor) -> torch.Tensor:
        """Compute B(z) using the configured lightweight neighbor pattern."""

        if self.neighbor_mode == "none" or self.hidden_dim == 1:
            return torch.zeros_like(z)

        # Immediate rolled neighbors approximate sum_k w_ik terms with two
        # fixed, normalized weights. torch.roll is differentiable with respect
        # to the values, so gradients pass through every fixed-point iteration.
        left_delta = torch.roll(z, shifts=1, dims=-1) - z
        right_delta = torch.roll(z, shifts=-1, dims=-1) - z

        left_bias = torch.tanh(self.p * left_delta)
        right_bias = torch.tanh(self.p * right_delta)

        return 0.5 * (left_bias + right_bias)
