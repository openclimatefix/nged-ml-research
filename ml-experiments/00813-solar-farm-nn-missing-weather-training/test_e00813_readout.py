"""Test that the copied 13-level read-out reproduces experiment 666's 11-level function."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import e00666_common as common  # noqa: E402
import e00666_network as network  # noqa: E402
import e00813_readout as readout  # noqa: E402


def test_readout_matches_the_666_function_at_its_own_levels() -> None:
    """A random network read out at the 11 stored levels equals `predict_quantiles`."""
    torch.manual_seed(0)
    model = network.MixtureHead(11)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    model.eval()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 11))
    mu = np.abs(rng.normal(0.3, 0.1, size=200))
    mean, std = np.zeros(11), np.ones(11)
    ours = readout.fractions_at_levels(
        model=model, x=x, mu=mu, mean=mean, std=std, levels=common.LEVELS, ceiling=1.0
    )
    theirs = network.predict_quantiles(
        model=model.to(network.DEVICE), x=x, mu=mu, mean=mean, std=std
    )
    assert np.abs(ours - np.sort(theirs, axis=1)).max() < 1e-4
