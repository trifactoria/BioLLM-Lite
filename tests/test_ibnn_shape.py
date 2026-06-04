import torch

from biollm.ibnn import IBNNLayer


def test_ibnn_preserves_3d_shape() -> None:
    x = torch.randn(2, 4, 8)
    layer = IBNNLayer(hidden_dim=8)

    y = layer(x)

    assert y.shape == x.shape


def test_ibnn_preserves_2d_shape() -> None:
    x = torch.randn(2, 8)
    layer = IBNNLayer(hidden_dim=8)

    y = layer(x)

    assert y.shape == x.shape


def test_ibnn_gradients_flow_backward() -> None:
    x = torch.randn(2, 4, 8, requires_grad=True)
    layer = IBNNLayer(hidden_dim=8)

    loss = layer(x).pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_ibnn_output_changes_when_lambda_is_nonzero() -> None:
    # A monotonic input gives local neighbors non-zero differences, so the
    # implicit bias term should produce a visible change.
    x = torch.linspace(-1.0, 1.0, steps=8).reshape(1, 8)
    layer = IBNNLayer(hidden_dim=8, lambda_value=-0.05, num_iterations=5)

    y = layer(x)

    assert not torch.allclose(y, x)


def test_ibnn_lambda_zero_is_identity() -> None:
    x = torch.randn(2, 4, 8)
    layer = IBNNLayer(hidden_dim=8, lambda_value=0.0)

    y = layer(x)

    assert torch.allclose(y, x)


def test_ibnn_uniform_mode_preserves_shape_and_gradients() -> None:
    # Use a hidden_dim larger than the uniform chunk size so the chunked,
    # concatenated path is exercised.
    x = torch.randn(2, 3, 300, requires_grad=True)
    layer = IBNNLayer(hidden_dim=300, neighbor_mode="uniform", num_iterations=3)

    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert y.shape == x.shape
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_ibnn_uniform_lambda_zero_is_identity() -> None:
    x = torch.randn(2, 4, 8)
    layer = IBNNLayer(hidden_dim=8, lambda_value=0.0, neighbor_mode="uniform")

    y = layer(x)

    assert torch.allclose(y, x)


def test_ibnn_uniform_mode_changes_output_when_lambda_nonzero() -> None:
    x = torch.linspace(-1.0, 1.0, steps=8).reshape(1, 8)
    layer = IBNNLayer(hidden_dim=8, lambda_value=-0.05, neighbor_mode="uniform")

    y = layer(x)

    assert not torch.allclose(y, x)


def test_ibnn_fixed_point_residual_is_finite() -> None:
    x = torch.randn(2, 4, 8)
    uniform = IBNNLayer(hidden_dim=8, neighbor_mode="uniform", num_iterations=10)
    local = IBNNLayer(hidden_dim=8, neighbor_mode="local_roll", num_iterations=10)

    uniform_residual = uniform.fixed_point_residual(x)
    local_residual = local.fixed_point_residual(x)

    assert torch.isfinite(uniform_residual).all()
    assert torch.isfinite(local_residual).all()
    assert float(uniform_residual) >= 0.0


def test_ibnn_invalid_neighbor_mode_raises_value_error() -> None:
    import pytest

    with pytest.raises(ValueError, match="neighbor_mode must be one of"):
        IBNNLayer(hidden_dim=8, neighbor_mode="bogus")
