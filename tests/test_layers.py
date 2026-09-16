import torch

from model.layers import RMSNorm, SwiGLU


def test_rmsnorm_matches_definition():
    layer = RMSNorm(dim=4, eps=1e-5)
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])

    actual = layer(x)
    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + layer.eps)

    torch.testing.assert_close(actual, expected)


def test_rmsnorm_preserves_shape_and_gradients():
    layer = RMSNorm(dim=8)
    x = torch.randn(2, 3, 8, requires_grad=True)

    layer(x).sum().backward()

    assert layer(x).shape == x.shape
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_swiglu_preserves_leading_dimensions_and_backpropagates():
    layer = SwiGLU(d_model=8, d_hidden=16)
    x = torch.randn(2, 5, 8, requires_grad=True)

    output = layer(x)
    output.mean().backward()

    assert output.shape == (2, 5, 8)
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in layer.parameters())
