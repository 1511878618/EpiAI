"""DLinear output contracts including the 0.7.0 state layout."""

import pytest

from EpiAI.models import get

torch = pytest.importorskip("torch")


def test_dlinear_single_target_matches_legacy_weights():
    model = get("dlinear")(input_dim=3, lookback=12, horizon=3)
    assert set(model.state_dict()) == {"linear.weight", "linear.bias"}
    x = torch.randn(5, 12, 3)
    a, b = model.decomposition(x)
    reference = model.linear(a.flatten(1)) + model.linear(b.flatten(1))
    reference = reference.reshape(5, 3, 3).mean(dim=2, keepdim=True)
    torch.testing.assert_close(model(x), reference, rtol=0, atol=0)


@pytest.mark.parametrize("inputs,targets", [(3, 2), (1, 2), (4, 3)])
def test_dlinear_independent_output_channels(inputs, targets):
    model = get("dlinear")(input_dim=inputs, lookback=12, horizon=3, target_dim=targets)
    x = torch.randn(5, 12, inputs)
    y = model(x)
    assert y.shape == (5, 3, targets)
    assert torch.isfinite(y).all()
    assert not torch.equal(y[..., 0], y[..., 1])
    y.square().mean().backward()
    assert torch.isfinite(model.linear.weight.grad).all()
    clone = get("dlinear")(input_dim=inputs, lookback=12, horizon=3, target_dim=targets)
    clone.load_state_dict(model.state_dict())
    torch.testing.assert_close(clone(x), y)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_dlinear_invalid_target_dim(bad):
    with pytest.raises(ValueError, match="target_dim"):
        get("dlinear")(input_dim=3, lookback=12, horizon=3, target_dim=bad)
