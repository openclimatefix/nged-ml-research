# ruff: noqa: E402 - sys.path is set before the experiment imports
"""Tests of experiment 781's network, training step, forecast, leakage, and scaled sum, on the CPU.

The network tests skip where torch is missing, as in CI; they run on the synthetic world of
`test_e00781_rows.tiny_world`.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00781_paths import add_to_sys_path

add_to_sys_path()

torch = pytest.importorskip("torch")

from e00781_fit import _fit_network, _fit_scaled_sum, attribution_groups
from e00781_model import (
    SummationNetwork,
    fit_scaled_sum,
    forecast_quantiles,
    predict_scaled_sum,
    train_network,
)
from e00781_rows import (
    fit_scales,
    fold_rows,
    input_matrix,
    layout_for,
    regional_medians,
    target_vector,
)
from test_e00781_rows import COUNTRY, TEST_MONTH, tiny_fold, tiny_settings, tiny_world

DEVICE = "cpu"


def _tensors(*, arm: str) -> tuple:
    """Return the tiny fold's arm layout, scales, and train, held, and test tensors."""
    rows = tiny_fold()
    layout = layout_for(country=COUNTRY, arm=tiny_settings().arm(name=arm))
    scales = fit_scales(train=rows.train, layout=layout)

    def x(frame: pl.DataFrame) -> torch.Tensor:
        return torch.from_numpy(input_matrix(frame=frame, layout=layout, scales=scales))

    def z(frame: pl.DataFrame) -> torch.Tensor:
        return torch.from_numpy(target_vector(frame=frame, scales=scales))

    return (
        layout,
        scales,
        (x(rows.train), z(rows.train)),
        (x(rows.held), z(rows.held)),
        x(rows.test),
    )


def test_a_cpu_training_step_lowers_the_held_out_loss() -> None:
    """Four epochs on the CPU lower the held-out negative log-likelihood and keep the best epoch."""
    layout, _, train, held, _ = _tensors(arm="n")
    torch.manual_seed(0)
    model = SummationNetwork(n_inputs=len(layout.columns), hidden_width=64, hidden_layers=2)
    result = train_network(model=model, settings=tiny_settings(), train=train, held=held, seed=0)
    assert result.best_val < result.initial_val
    assert result.epochs <= tiny_settings().max_epochs
    assert len(result.log) == result.epochs
    assert 0 <= result.best_epoch < result.epochs


def test_the_forecast_has_11_sorted_quantiles_in_mw() -> None:
    """Each test row gets 11 increasing quantiles near France's demand."""
    layout, scales, train, held, test = _tensors(arm="f")
    torch.manual_seed(0)
    model = SummationNetwork(n_inputs=len(layout.columns), hidden_width=64, hidden_layers=2)
    train_network(model=model, settings=tiny_settings(), train=train, held=held, seed=0)
    quantiles = forecast_quantiles(model=model, x=test, scales=scales)
    assert quantiles.shape == (len(test), 11)
    assert (np.diff(quantiles, axis=1) >= 0).all()
    assert 30_000 < float(np.median(quantiles[:, 5])) < 70_000


def _fit_predictions(*, context: pl.DataFrame, staging: Path, arm: str = "n") -> pl.DataFrame:
    """Fit an arm on the tiny world with this context and return its test forecasts."""
    forecasts, _ = tiny_world()
    settings = tiny_settings()
    rows = fold_rows(settings=settings, forecasts=forecasts, context=context, month=TEST_MONTH)
    staging.mkdir(parents=True)
    if settings.arm(name=arm).kind == "network":
        predictions, _ = _fit_network(
            settings=settings,
            arm=settings.arm(name=arm),
            rows=rows,
            seed=0,
            device=DEVICE,
            staging=staging,
            max_epochs=None,
        )
    else:
        predictions, _ = _fit_scaled_sum(settings=settings, rows=rows, staging=staging)
    return pl.concat(predictions).filter(pl.col("row_kind") == "test")


@pytest.mark.parametrize("arm", ["n", "s"])
def test_a_forecast_does_not_change_when_the_target_months_actuals_change(
    tmp_path: Path, arm: str
) -> None:
    """Scrambling the test month's actual load leaves every test forecast unchanged."""
    _, context = tiny_world()
    in_test = pl.col("local_date").dt.strftime("%Y-%m") == TEST_MONTH
    scrambled = context.with_columns(
        actual_mw=pl.when(in_test).then(pl.col("actual_mw") * 3 + 1e5).otherwise("actual_mw")
    )
    first = _fit_predictions(context=context, staging=tmp_path / "a", arm=arm)
    second = _fit_predictions(context=scrambled, staging=tmp_path / "b", arm=arm)
    assert first.height > 0
    assert first.equals(second)


def test_a_forecast_does_change_when_a_training_months_actuals_change(tmp_path: Path) -> None:
    """The leakage test can fail: changing a training month's actual load moves the forecast."""
    _, context = tiny_world()
    in_train = pl.col("local_date").dt.strftime("%Y-%m") == "2024-02"
    changed = context.with_columns(
        actual_mw=pl.when(in_train).then(pl.col("actual_mw") + 5_000).otherwise("actual_mw")
    )
    first = _fit_predictions(context=context, staging=tmp_path / "a")
    second = _fit_predictions(context=changed, staging=tmp_path / "b")
    assert not first.equals(second)


def test_the_network_chain_writes_its_model_losses_and_attributions(tmp_path: Path) -> None:
    """`_fit_network` writes `model.pt`, `losses.json`, and attribution shares summing to 1."""
    _, context = tiny_world()
    _fit_predictions(context=context, staging=tmp_path / "chain")
    assert (tmp_path / "chain" / "model.pt").is_file()
    losses = json.loads((tmp_path / "chain" / "losses.json").read_text())
    assert losses["best_epoch"] >= 0
    shares = json.loads((tmp_path / "chain" / "attributions.json").read_text())["shares"]
    assert sum(shares.values()) == pytest.approx(1.0)
    assert set(COUNTRY.series_ids) | {"hour", "day type", "temperature"} == set(shares)


def test_the_twin_has_no_regional_attribution_group() -> None:
    """`f`'s groups hold France and the calendar and temperature, and no region."""
    settings = tiny_settings()
    layout = layout_for(country=COUNTRY, arm=settings.arm(name="f"))
    groups = attribution_groups(settings=settings, layout=layout)
    assert set(groups) == {COUNTRY.national_series_id, "hour", "day type", "temperature"}


def test_the_scaled_sum_recovers_a_line_per_hour() -> None:
    """A load that is exactly 1.02 times the regional sum plus 500 MW is fitted exactly."""
    rows = tiny_fold()
    medians = regional_medians(country=COUNTRY)
    total = pl.sum_horizontal(*[pl.col(column) for column in medians])
    exact = rows.train.with_columns(actual_mw=total * 1.02 + 500)
    coefficients = fit_scaled_sum(rows=exact, medians=medians)
    assert coefficients.height == 24
    assert np.allclose(coefficients["slope"].to_numpy(), 1.02)
    assert np.allclose(coefficients["intercept_mw"].to_numpy(), 500, atol=1e-3)
    predicted = predict_scaled_sum(rows=exact, medians=medians, coefficients=coefficients)
    assert np.allclose(predicted, exact["actual_mw"].to_numpy(), rtol=1e-5)
