# ruff: noqa: E402 - sys.path is set first
"""Tests of experiment 801's training step, held-out loss, and forecast (they need `torch`).

Each test trains or forecasts a very small network on the synthetic world of the network tests.
"""

import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

from e00799_settings import STEP_FINETUNE
from e00799_world import TargetScale
from e00801_chain import smoke_test_rows
from e00801_model import BritishMsaNet, GridWidths, per_token_nll, standardised_quantiles
from e00801_settings import GB_801, N_COLUMNS
from e00801_train import (
    SampleTensors,
    Source,
    assemble,
    forecast,
    held_out_loss,
    require_finite,
    train_step,
)
from e00801_world import Samples, history_ages, history_index
from test_e00801_network import WEATHER, arrays_of, random_world

WIDTHS = GridWidths(weather=WEATHER + 2, history=3, datetime=6, mixer=2, n_series=2)
TRAIN_DAYS = np.arange(30, 46)
VAL_DAYS = np.arange(46, 52)
SCALE = TargetScale(
    series_ids=("GB", "_A"), mean_mw=np.array([900.0, 450.0]), std_mw=np.array([120.0, 60.0])
)


def tensors_of(*, world, days: np.ndarray) -> SampleTensors:  # noqa: ANN001 - the tiny world
    """Return the samples of both series on the given days, every existing token in the loss."""
    series = np.repeat(np.array([0, 1]), len(days))
    day = np.tile(days, 2)
    ages = history_ages(settings=GB_801, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    samples = Samples(
        series=series,
        day=day,
        weight=np.ones(len(series)),
        token_mask=world.token_exists[day],
        keys=pl.DataFrame(),
    )
    return SampleTensors.of(samples=samples, index=index, scale=SCALE, device="cpu")


def setup() -> tuple[BritishMsaNet, Source, SampleTensors, SampleTensors]:
    """Return a small network, the source, and the training and held-out samples."""
    world = random_world()
    source = Source.of(
        world=world,
        arrays=arrays_of(world=world, rng=np.random.default_rng(1)),
        scale=SCALE,
        device="cpu",
    )
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches="M")
    return (
        model,
        source,
        tensors_of(world=world, days=TRAIN_DAYS),
        tensors_of(world=world, days=VAL_DAYS),
    )


STEP = replace(STEP_FINETUNE, max_epochs=4, patience=2, lr=2e-3)


def test_train_step_keeps_the_best_state_and_records_every_epoch() -> None:
    """The returned network holds the kept epoch's weights, and the log has one record per epoch."""
    model, source, train, val = setup()
    result = train_step(
        model=model, step=STEP, source=source, train=train, val=val, seed=0, batch_samples=8
    )
    assert result.epochs == len(result.log)
    assert result.stopped_by in {"patience", "epoch_limit"}
    assert result.best_val == pytest.approx(result.log[result.best_epoch]["val_nll"])
    assert held_out_loss(model=model, source=source, data=val) == pytest.approx(
        result.best_val, rel=1e-5
    )
    assert result.best_val < result.initial_val


def test_train_step_restores_the_best_epoch_after_later_epochs_get_worse() -> None:
    """With a learning rate that wrecks the network, the kept state is the best epoch's."""
    model, source, train, val = setup()
    wrecking = replace(STEP, lr=30.0, max_epochs=5, patience=3)
    result = train_step(
        model=model, step=wrecking, source=source, train=train, val=val, seed=0, batch_samples=8
    )
    losses = [record["val_nll"] for record in result.log]
    assert max(losses) > result.best_val
    assert held_out_loss(model=model, source=source, data=val) == pytest.approx(
        result.best_val, rel=1e-5
    )


def test_a_non_finite_training_loss_fails_the_step_before_any_update() -> None:
    """A NaN batch raises and leaves the weights as they were; it never stops on patience."""
    model, source, train, val = setup()
    source.top_weather[:, TRAIN_DAYS] = float("nan")
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(FloatingPointError, match="training loss"):
        train_step(
            model=model, step=STEP, source=source, train=train, val=val, seed=0, batch_samples=8
        )
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_a_non_finite_held_out_loss_fails_the_step() -> None:
    """A NaN in the held-out samples raises before training, and `require_finite` names the loss."""
    model, source, train, val = setup()
    source.top_weather[:, VAL_DAYS] = float("nan")
    with pytest.raises(FloatingPointError, match="held-out loss"):
        train_step(
            model=model, step=STEP, source=source, train=train, val=val, seed=0, batch_samples=8
        )
    with pytest.raises(FloatingPointError, match="inf"):
        require_finite(value=float("inf"), label="x")
    require_finite(value=1.5, label="x")


def test_held_out_loss_is_the_unweighted_mean_over_the_tokens_in_the_mask() -> None:
    """The loss averages the negative log-likelihood of the masked tokens, one weight each."""
    model, source, _, val = setup()
    model.eval()
    idx = torch.arange(len(val))
    with torch.no_grad():
        inputs, target, _ = assemble(source=source, samples=val, idx=idx)
        nll = per_token_nll(out=model(inputs).out, target=torch.nan_to_num(target))
    expected = float(nll[~torch.isnan(target)].mean())
    assert held_out_loss(model=model, source=source, data=val) == pytest.approx(expected, rel=1e-5)
    assert (~torch.isnan(target)).sum() == int(val.token_mask.sum())


def test_forecast_converts_to_megawatts_and_sorts_the_quantiles() -> None:
    """Each token's quantiles are the standardised ones times the series' scale plus its mean."""
    model, source, _, val = setup()
    result = forecast(model=model, source=source, data=val, scale=SCALE)
    assert result.quantiles.shape == (len(val), N_COLUMNS, 11)
    assert (np.diff(result.quantiles, axis=-1) >= 0).all()
    assert result.attention == {}
    model.eval()
    with torch.no_grad():
        inputs, _, _ = assemble(source=source, samples=val, idx=torch.arange(len(val)))
        z = standardised_quantiles(out=model(inputs).out).numpy()
    series = val.series.numpy()
    expected = np.sort(z * SCALE.std_mw[series, None, None] + SCALE.mean_mw[series, None, None], -1)
    assert np.allclose(result.quantiles, expected, rtol=1e-4)
    assert result.quantiles[val.series.numpy() == 0].mean() > result.quantiles[series == 1].mean()


def test_forecast_records_attention_without_changing_the_forecast() -> None:
    """The attention flag only records: the quantiles are the same with and without it."""
    model, source, _, val = setup()
    plain = forecast(model=model, source=source, data=val, scale=SCALE)
    recorded = forecast(model=model, source=source, data=val, scale=SCALE, attention=True)
    assert np.array_equal(plain.quantiles, recorded.quantiles)
    assert {"alpha", "base"} <= set(recorded.attention)
    assert recorded.attention["alpha"].shape == (len(val), 14, N_COLUMNS)


def test_smoke_test_rows_are_validation_rows_before_the_fold_and_never_the_test_month() -> None:
    """The stand-in test rows of a smoke run get weight 1 and refuse any row of the test month."""
    held = pl.DataFrame(
        {
            "local_date": [date(2025, 1, 5), date(2025, 1, 12)],
            "weight": pl.Series([0.3, 0.6], dtype=pl.Float32),
        }
    )
    rows = smoke_test_rows(held=held, month="2025-03")
    assert rows["weight"].to_list() == [1.0, 1.0]
    assert rows.height == held.height
    with pytest.raises(ValueError, match="not before"):
        smoke_test_rows(held=held, month="2025-01")
    with pytest.raises(ValueError, match="not before"):
        smoke_test_rows(
            held=held.with_columns(local_date=pl.lit(date(2025, 3, 2))), month="2025-03"
        )
