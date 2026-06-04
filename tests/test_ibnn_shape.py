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
