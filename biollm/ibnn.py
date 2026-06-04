"""Implicit-bias neural network layers.

This module contains the first small, testable piece of the project: an
implicit-bias transformation that can later be inserted around transformer MLP
activations. It intentionally does not patch any model classes yet.
"""

from __future__ import annotations

import torch
from torch import nn


# Block size for the chunked uniform interaction. The uniform bias is
# O(hidden_dim^2); processing the query index in blocks of this size bounds peak
# memory to about batch * seq_len * UNIFORM_CHUNK * hidden_dim elements.
UNIFORM_CHUNK = 256


class IBNNLayer(nn.Module):
    """Apply a differentiable implicit-bias update over the hidden dimension.

    The layer solves the fixed-point equation

        z = y - lambda_value * B(z)

    with a small, unrolled fixed-point iteration. The bias term implements

        B_i(z) = sum_k w_ik * tanh(p * (z_k - z_i)),

    which matches Eq. (4) of Mohedano et al., "Updating the standard neuron
    model in artificial neural networks", with sigma = tanh(p * .).

    The interaction weights ``w_ik`` are fixed and predefined (no trainable
    parameters). Two patterns are provided:

    - ``"uniform"`` uses ``w_ik = 1 / hidden_dim`` over *all* units, i.e.
        ``B_i(z) = mean_k tanh(p * (z_k - z_i))``. This is the paper-faithful
        choice (the paper's convolutional experiments use uniform weights). It
        is O(hidden_dim^2); the computation is chunked over the query index to
        keep peak memory bounded.
    - ``"local_roll"`` (alias ``"local"``) couples each unit only to its
        immediate left/right rolled neighbors with weights ``0.5, 0.5``. This is
        a cheap O(hidden_dim) approximation, kept as the default for backward
        compatibility with existing runs and checkpoints. Note it imposes an
        arbitrary 1-D ordering on otherwise permutation-invariant channels.

    Both patterns satisfy the paper's structural constraints on ``w`` (symmetric,
    non-negative, normalized to sum 1).

    Args:
        hidden_dim: Size of the last tensor dimension.
        lambda_value: Strength and sign of the implicit bias term.
        p: Slope used inside tanh(p * delta).
        num_iterations: Number of fixed-point refinement steps.
        neighbor_mode: Interaction pattern. Supported values are ``"uniform"``
            (paper-faithful), ``"local_roll"`` / ``"local"`` (cheap default),
            and ``"none"`` for an identity transformation.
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

        valid_neighbor_modes = {"uniform", "local_roll", "local", "none"}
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

    def fixed_point_residual(self, y: torch.Tensor) -> torch.Tensor:
        """Return the max-abs residual of the fixed-point equation at the output.

        Solves for ``z`` exactly as :meth:`forward`, then measures how well it
        satisfies ``z = y - lambda * B(z)``. A small value means the unrolled
        iteration has effectively converged; a large value means more iterations
        (or a different solver) are needed. The returned scalar is always finite.
        """

        z = self.forward(y)
        target = y - self.lambda_value * self._bias_term(z)
        return (z - target).abs().max()

    def _bias_term(self, z: torch.Tensor) -> torch.Tensor:
        """Compute B(z) using the configured fixed interaction pattern."""

        if self.neighbor_mode == "none" or self.hidden_dim == 1:
            return torch.zeros_like(z)

        if self.neighbor_mode == "uniform":
            return self._uniform_bias_term(z)

        # Immediate rolled neighbors approximate sum_k w_ik terms with two
        # fixed, normalized weights. torch.roll is differentiable with respect
        # to the values, so gradients pass through every fixed-point iteration.
        left_delta = torch.roll(z, shifts=1, dims=-1) - z
        right_delta = torch.roll(z, shifts=-1, dims=-1) - z

        left_bias = torch.tanh(self.p * left_delta)
        right_bias = torch.tanh(self.p * right_delta)

        return 0.5 * (left_bias + right_bias)

    def _uniform_bias_term(self, z: torch.Tensor) -> torch.Tensor:
        """Compute B_i(z) = mean_k tanh(p * (z_k - z_i)) over all units k.

        This is the paper's uniform interaction (``w_ik = 1 / hidden_dim``). The
        full pairwise difference is O(hidden_dim^2); it is computed in blocks
        over the query index ``i`` and concatenated, which bounds peak memory
        while staying differentiable (``torch.cat`` passes gradients through).
        """

        neighbors = z.unsqueeze(-2)  # [..., 1, hidden_dim] indexed by k
        parts: list[torch.Tensor] = []
        for start in range(0, self.hidden_dim, UNIFORM_CHUNK):
            queries = z[..., start : start + UNIFORM_CHUNK].unsqueeze(-1)
            # delta[..., i, k] = z_k - z_i for i in this block, all k.
            delta = neighbors - queries
            parts.append(torch.tanh(self.p * delta).mean(dim=-1))
        return torch.cat(parts, dim=-1)
