"""Tests of experiment 807's calibrator, losses, and standardisation."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import e00807_calibrator as cal  # noqa: E402
import e00807_common as paths  # noqa: E402


def make_base(*, rows: int = 5) -> torch.Tensor:
    """Return A2-like quantiles around a median of 0.4."""
    values = 0.4 + 0.2 * (np.array(paths.LEVELS) - 0.5)
    return torch.tensor(np.tile(values, (rows, 1)), dtype=torch.float64)


def test_parameter_counts() -> None:
    """21 inputs give 2,156 parameters and 24 inputs give 2,252."""
    assert cal.count_parameters(n_inputs=21) == 2156
    assert cal.count_parameters(n_inputs=24) == 2252
    assert sum(p.numel() for p in cal.Calibrator(n_inputs=21).parameters()) == 2156


def test_adjust_keeps_median_and_clips() -> None:
    """The median is unchanged, outputs are sorted, and the clip is 0 to hi."""
    base = make_base()
    hi = torch.full((5,), 1.025, dtype=torch.float64)
    z = torch.randn(5, 12, dtype=torch.float64)
    out = cal.adjust(z=z, base=base, hi=hi)
    assert torch.equal(out[:, paths.MEDIAN_INDEX], base[:, paths.MEDIAN_INDEX])
    assert bool((out[:, 1:] >= out[:, :-1]).all())
    assert float(out.min()) >= 0.0
    tight = cal.adjust(
        z=torch.full((5, 12), 5.0, dtype=torch.float64), base=base, hi=hi * 0.0 + 0.45
    )
    assert float(tight.max()) <= 0.45 + 1e-12


def test_zero_output_is_identity() -> None:
    """A network whose head is zero returns A2's quantiles."""
    base = make_base()
    out = cal.adjust(
        z=torch.zeros(5, 12, dtype=torch.float64), base=base, hi=torch.ones(5, dtype=torch.float64)
    )
    assert torch.allclose(out, base)


def test_forms() -> None:
    """The loss forms combine the pinball, share, and interval terms as defined."""
    assert cal.FORM_TRAIN["F0"] == cal.LossSpec()
    assert cal.FORM_TRAIN["F1a"].lam == 10.0
    assert cal.FORM_TRAIN["F1b"].lam == 30.0
    assert cal.FORM_TRAIN["F2"].interval == 1.0
    assert cal.FORM_TRAIN["F3"].lam == 10.0
    assert cal.FORM_TRAIN["F3"].interval == 1.0
    assert cal.FORM_TRAIN["F4"] == cal.LossSpec()
    assert cal.FORM_STOP["F4"].lam == 10.0


def test_loss_parts() -> None:
    """F0 equals the pinball loss; F1a adds lambda (s - 0.9)^2; F2 adds the interval score."""
    base = make_base(rows=50)
    hi = torch.full((50,), 1.025, dtype=torch.float64)
    y = torch.linspace(0.2, 0.6, 50, dtype=torch.float64)
    z = torch.zeros(50, 12, dtype=torch.float64)
    f0, p0 = cal.loss_value(spec=cal.FORM_TRAIN["F0"], z=z, base=base, hi=hi, y=y)
    assert float(f0) == pytest.approx(p0["p"])
    f1, p1 = cal.loss_value(spec=cal.FORM_TRAIN["F1a"], z=z, base=base, hi=hi, y=y)
    assert float(f1) == pytest.approx(p1["p"] + 10.0 * (p1["share"] - 0.9) ** 2)
    f2, p2 = cal.loss_value(spec=cal.FORM_TRAIN["F2"], z=z, base=base, hi=hi, y=y)
    assert float(f2) == pytest.approx(p2["p"] + p2["interval"])
    interval = cal.interval_score(quantiles=base, y=y)
    width = float(base[0, paths.Q95_INDEX] - base[0, paths.Q05_INDEX])
    assert float(interval) >= width


def test_interval_score_miss_weight() -> None:
    """A miss of 0.1 below the band adds 20 times 0.1 to the width."""
    base = make_base(rows=1)
    low = float(base[0, paths.Q05_INDEX])
    width = float(base[0, paths.Q95_INDEX]) - low
    y = torch.tensor([low - 0.1], dtype=torch.float64)
    assert float(cal.interval_score(quantiles=base, y=y)) == pytest.approx(width + 2.0)


def test_gradient_through_q05_on_zero_clipped_row() -> None:
    """The coverage term has a gradient through q05 where the clip zeroes it; pinball has none."""
    values = 0.10 + 0.16 * (np.array(paths.LEVELS) - 0.5)
    base = torch.tensor(values[None, :], dtype=torch.float64)
    hi = torch.tensor([1.025], dtype=torch.float64)
    y = torch.tensor([0.0], dtype=torch.float64)
    index = paths.OFFSET_POSITIONS.index(paths.Q05_INDEX)
    grads = {}
    for form in ("F0", "F1a"):
        z = torch.full((1, 12), 0.5, dtype=torch.float64, requires_grad=True)
        clipped = cal.adjust(z=z, base=base, hi=hi)
        assert float(clipped[0, paths.Q05_INDEX].detach()) == 0.0
        loss, _ = cal.loss_value(spec=cal.FORM_TRAIN[form], z=z, base=base, hi=hi, y=y)
        loss.backward()
        assert z.grad is not None
        grads[form] = float(z.grad[0, index].abs())
    assert grads["F0"] == 0.0
    assert grads["F1a"] > 0.0


def test_weights_enter_the_pinball_only() -> None:
    """Weights of mean 1 that are all 1 reproduce the unweighted pinball."""
    base = make_base(rows=8)
    y = torch.linspace(0.2, 0.6, 8, dtype=torch.float64)
    plain = cal.pinball(quantiles=base, y=y)
    weighted = cal.pinball(quantiles=base, y=y, weights=torch.ones(8, dtype=torch.float64))
    assert float(plain) == pytest.approx(float(weighted))


def test_cloud_standardisation() -> None:
    """Cloud columns standardise on present rows; absent rows become zero; the flag is untouched."""
    x = np.array(
        [
            [1.0, 10.0, 2.0, 1.0],
            [3.0, 20.0, 4.0, 1.0],
            [5.0, np.nan, np.nan, 0.0],
            [7.0, 30.0, 6.0, 1.0],
        ]
    )
    spec = cal.InputSpec(cloud=(1, 2), flag=(3,))
    mean, std = cal.input_statistics(x=x, spec=spec)
    assert mean[1] == pytest.approx(20.0)
    assert mean[3] == 0.0
    assert std[3] == 1.0
    z = cal.standardise(x=x, mean=mean, std=std, spec=spec).numpy()
    assert z[2, 1] == 0.0
    assert z[2, 2] == 0.0
    assert z[2, 3] == 0.0
    assert z[0, 3] == 1.0
    assert np.isfinite(z).all()


def test_cloud_columns_without_cloud_rows() -> None:
    """A fold with no cloud rows gets mean 0, standard deviation 1, and all-zero cloud inputs."""
    x = np.array(
        [[1.0, np.nan, np.nan, 0.0], [2.0, np.nan, np.nan, 0.0], [3.0, np.nan, np.nan, 0.0]]
    )
    spec = cal.InputSpec(cloud=(1, 2), flag=(3,))
    mean, std = cal.input_statistics(x=x, spec=spec)
    assert (std > 0.0).all()
    z = cal.standardise(x=x, mean=mean, std=std, spec=spec).numpy()
    assert (z[:, 1:] == 0.0).all()


def test_fit_runs_and_keeps_median() -> None:
    """One short fit on random rows runs, records its history, and keeps A2's median."""
    rng = np.random.default_rng(0)
    n = 600
    x = rng.standard_normal((n, 21))
    base = make_base(rows=n).numpy()
    y = np.clip(0.4 + 0.1 * rng.standard_normal(n), 0.0, 1.0)
    hi = np.full(n, 1.025)
    fitted = cal.fit(
        x_train=x[:400],
        base_train=base[:400],
        y_train=y[:400],
        hi_train=hi[:400],
        x_stop=x[400:],
        base_stop=base[400:],
        y_stop=y[400:],
        hi_stop=hi[400:],
        train_spec=cal.FORM_TRAIN["F1a"],
        stop_spec=cal.FORM_STOP["F1a"],
        seed=1,
        max_epochs=2,
    )
    out, crossing, _ = cal.predict(fitted=fitted, x=x[400:], base=base[400:], hi=hi[400:])
    assert np.allclose(out[:, paths.MEDIAN_INDEX], base[400:, paths.MEDIAN_INDEX])
    assert fitted.history["n_parameters"] == 2156
    assert 0.0 <= crossing <= 1.0
