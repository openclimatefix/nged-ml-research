# ruff: noqa: E402 - sys.path is set first
"""Tests of experiment 801's network and batch assembly (they need `torch` and skip without it).

The assembly test holds the torch batch assembly (`e00801_train.assemble`) equal to the numpy
assembly (`e00801_world.history_inputs`) on a synthetic world. The network tests check the shapes
of a forward pass, that no hidden history demand reaches the output, and the attention record.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

from e00799_world import STANDARD_CLIP, TargetScale
from e00801_model import BritishMsaNet, GridInputs, GridWidths, day_type_prior, parameter_count
from e00801_settings import GB_801, N_COLUMNS, N_HISTORY
from e00801_train import SampleTensors, Source, assemble
from e00801_world import (
    Samples,
    StandardArrays,
    World,
    history_ages,
    history_index,
    history_inputs,
)
from test_e00801_world import tiny_world

N_DAYS = 60
TARGET_DAY = 40
N_DAY_TYPES = 10
WEATHER = 2
PRODUCT_MEAN = np.array([0.3, -0.2])
PRODUCT_STD = np.array([1.5, 2.0])


def arrays_of(*, world: World, rng: np.random.Generator) -> StandardArrays:
    """Return standardised arrays whose history weather is the world's own (identity)."""
    s, d = len(world.series_ids), world.axis.n_days
    return StandardArrays(
        top_weather=rng.normal(size=(s, d, N_COLUMNS, WEATHER + 2)).astype(np.float32),
        top_history=rng.normal(size=(s, d, N_COLUMNS, 3)).astype(np.float32),
        top_mixer=rng.normal(size=(s, d, N_COLUMNS, 2)).astype(np.float32),
        datetime=rng.normal(size=(s, d, N_COLUMNS, 4)).astype(np.float32),
        capacity_z=rng.normal(size=(s, d, 2)).astype(np.float32),
        capacity_raw=world.capacity_raw.astype(np.float32),
        own_weather=world.own_weather.astype(np.float32),
        row1_weather=world.row1_weather.astype(np.float32),
        own_pair=world.own_pair.astype(np.float32),
        row1_pair=world.row1_pair.astype(np.float32),
        product_stats=np.stack([PRODUCT_MEAN, PRODUCT_STD], axis=1).astype(np.float32),
        target_z=rng.normal(size=(s, d, N_COLUMNS)).astype(np.float32),
        imputed_tokens=0,
    )


def random_world() -> World:
    """Return the tiny world with random weather, pairs, and capacity levels."""
    rng = np.random.default_rng(3)
    world = tiny_world(n_days=N_DAYS)
    shape = world.own_weather.shape
    pair_shape = world.own_pair.shape
    return replace(
        world,
        own_weather=rng.normal(size=shape).astype(np.float32),
        row1_weather=rng.normal(size=shape).astype(np.float32),
        own_pair=rng.normal(size=pair_shape).astype(np.float32),
        row1_pair=rng.normal(size=pair_shape).astype(np.float32),
        capacity_raw=rng.uniform(1.0, 5.0, size=world.capacity_raw.shape).astype(np.float32),
    )


def test_torch_assembly_equals_the_numpy_assembly() -> None:
    """Weather, products, demand, visibility, and row existence agree between the two paths."""
    world = random_world()
    rng = np.random.default_rng(5)
    arrays = arrays_of(world=world, rng=rng)
    scale = TargetScale(
        series_ids=world.series_ids,
        mean_mw=np.array([900.0, 450.0]),
        std_mw=np.array([120.0, 60.0]),
    )
    series = np.array([0, 1, 1, 0])
    day = np.array([TARGET_DAY, TARGET_DAY, TARGET_DAY + 3, TARGET_DAY + 5])
    ages = history_ages(settings=GB_801, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    samples = Samples(
        series=series,
        day=day,
        weight=np.ones(4),
        token_mask=np.ones((4, N_COLUMNS), dtype=bool),
        keys=pl.DataFrame(),
    )
    source = Source.of(world=world, arrays=arrays, scale=scale, device="cpu")
    tensors = SampleTensors.of(samples=samples, index=index, scale=scale, device="cpu")
    inputs, _, _ = assemble(source=source, samples=tensors, idx=torch.arange(4))
    weather, pair, demand = history_inputs(world=world, series=series, day=day, index=index)
    capacity = world.capacity_raw[series, day][:, None, None, :]
    products = np.clip(
        (pair * capacity - PRODUCT_MEAN) / PRODUCT_STD, -STANDARD_CLIP, STANDARD_CLIP
    )
    expected = np.concatenate([weather, products], axis=-1)
    expected = np.where(index.row_exists[:, :, None, None], expected, 0.0)
    got = inputs.hist_weather.numpy()
    assert got.shape == expected.shape
    assert np.allclose(got, expected, atol=2e-2, rtol=1e-2)
    visible = inputs.hist_visible.numpy()
    assert (visible == index.visible).all()
    mean = scale.mean_mw[series][:, None, None]
    std = scale.std_mw[series][:, None, None]
    recovered = inputs.hist_power.numpy() * std + mean
    assert np.allclose(np.where(visible, recovered, 0.0), demand, atol=1e-2)
    assert (inputs.row_exists.numpy() == index.row_exists).all()
    # A GSP group's rows 1 to 6 have no visible demand, and their weather stays in the grid.
    assert inputs.row_exists.numpy()[1].all()
    assert not visible[1, :6].any()
    assert np.abs(got[1, :6]).sum() > 0


def tiny_inputs(*, batch: int = 3, widths: GridWidths) -> GridInputs:
    """Return random inputs of a small batch, with some history tokens hidden."""
    g = torch.Generator().manual_seed(0)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    visible = torch.rand(batch, N_HISTORY, N_COLUMNS, generator=g) > 0.3
    exists = torch.ones(batch, N_HISTORY, N_COLUMNS, dtype=torch.bool)
    return GridInputs(
        series=torch.tensor([0, 1, 1])[:batch],
        top_weather=normal(batch, N_COLUMNS, widths.weather),
        top_history=normal(batch, N_COLUMNS, widths.history),
        top_datetime=normal(batch, N_COLUMNS, widths.datetime),
        top_mixer=normal(batch, N_COLUMNS, widths.mixer),
        top_exists=torch.ones(batch, N_COLUMNS, dtype=torch.bool),
        hist_weather=normal(batch, N_HISTORY, N_COLUMNS, widths.weather),
        hist_datetime=normal(batch, N_HISTORY, N_COLUMNS, widths.datetime),
        hist_power=normal(batch, N_HISTORY, N_COLUMNS) * visible,
        hist_visible=visible,
        hist_exists=exists,
        row_exists=torch.ones(batch, N_HISTORY, dtype=torch.bool),
        day_type_top=torch.tensor([0, 7, 9])[:batch],
        day_type_hist=torch.randint(0, N_DAY_TYPES, (batch, N_HISTORY), generator=g),
    )


WIDTHS = GridWidths(weather=6, history=3, datetime=8, mixer=2, n_series=2)


def test_forward_shapes_and_finite_outputs() -> None:
    """A forward pass returns 25 tokens of 9 mixture parameters per sample, all finite."""
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches="M").eval()
    out = model(tiny_inputs(widths=WIDTHS))
    assert out.out.shape == (3, N_COLUMNS, 9)
    assert out.alpha.shape == (3, N_HISTORY, N_COLUMNS)
    assert torch.isfinite(out.out).all()
    assert parameter_count(model=model) > 0


def test_hidden_history_demand_does_not_reach_the_output() -> None:
    """Changing the demand of tokens that are not visible leaves every output unchanged."""
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches="M").eval()
    inputs = tiny_inputs(widths=WIDTHS)
    poisoned = inputs.with_power(
        power=torch.where(
            inputs.hist_visible, inputs.hist_power, torch.full_like(inputs.hist_power, 1e6)
        ),
        visible=inputs.hist_visible,
    )
    with torch.no_grad():
        first, second = model(inputs), model(poisoned)
    assert torch.allclose(first.out, second.out, atol=1e-5)
    assert (first.alpha[~inputs.hist_visible] == 0).all()


def test_visible_history_demand_changes_the_output() -> None:
    """The control of the poison test: changing visible demand does change the output."""
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches="M").eval()
    inputs = tiny_inputs(widths=WIDTHS)
    shifted = inputs.with_power(
        power=torch.where(inputs.hist_visible, inputs.hist_power + 3.0, inputs.hist_power),
        visible=inputs.hist_visible,
    )
    with torch.no_grad():
        assert not torch.allclose(model(inputs).out, model(shifted).out, atol=1e-4)


def test_attention_is_recorded_for_m_and_absent_for_k() -> None:
    """Arm M records across-day attention that sums to one over the 15 rows; arm K has none."""
    torch.manual_seed(0)
    inputs = tiny_inputs(widths=WIDTHS)
    with torch.no_grad():
        recorded = BritishMsaNet(widths=WIDTHS, switches="M").eval()(inputs, return_attention=True)
        none = BritishMsaNet(widths=WIDTHS, switches="K").eval()(inputs, return_attention=True)
    assert recorded.attention
    for weights in recorded.attention.values():
        assert weights.shape[0] == 3
        assert weights.shape[-1] == N_HISTORY + 1
        assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-4)
    assert not none.attention


def test_day_type_prior_is_ten_by_ten_and_symmetric() -> None:
    """The read-out's day-type prior covers the 10 day types and keeps same-type pairs highest."""
    table = day_type_prior()
    assert table.shape == (N_DAY_TYPES, N_DAY_TYPES)
    assert torch.allclose(table, table.T)
    assert table[9, 9] > table[9, 0]
    assert table[8, 8] > table[8, 0]


def test_unknown_switches_are_refused() -> None:
    """An arm that needs a part 801 does not build raises."""
    with pytest.raises((ValueError, KeyError)):
        BritishMsaNet(widths=WIDTHS, switches="not-an-arm")


def random_weights_model(*, switches: str = "M") -> BritishMsaNet:
    """Return a network whose zero-initialised weights are replaced by random ones.

    The head, the output projections of the blocks, and the read-out key start at zero, so a fresh
    network's output ignores most tokens. A test that wants a changed token to move the output
    needs weights that read the tokens.
    """
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches=switches).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.abs().sum():
                parameter.normal_(std=0.3)
    return model


def test_absent_rows_and_absent_columns_do_not_reach_the_outputs() -> None:
    """Rows that do not exist and the 25th column of an ordinary day are masked out of attention."""
    model = random_weights_model()
    inputs = tiny_inputs(widths=WIDTHS)
    absent = torch.zeros(3, N_HISTORY, dtype=torch.bool)
    absent[:, 2:6] = True
    no_column = torch.ones(3, N_COLUMNS, dtype=torch.bool)
    no_column[:, 24] = False
    masked = replace(
        inputs,
        row_exists=~absent,
        top_exists=no_column,
        hist_exists=no_column[:, None, :].expand(3, N_HISTORY, N_COLUMNS).clone(),
        hist_visible=inputs.hist_visible & ~absent[:, :, None],
    )
    changed = replace(
        masked,
        hist_weather=torch.where(
            absent[:, :, None, None], torch.full_like(masked.hist_weather, 7.0), masked.hist_weather
        ),
        hist_datetime=torch.where(
            absent[:, :, None, None],
            torch.full_like(masked.hist_datetime, -5.0),
            masked.hist_datetime,
        ),
    )
    with torch.no_grad():
        first, second = model(masked), model(changed)
    assert torch.allclose(first.out[:, :24], second.out[:, :24], atol=1e-5)
    assert torch.isfinite(first.out[:, :24]).all()
    assert (first.alpha[absent] == 0).all()
    # Poison the absent column's own tokens too: the 24 ordinary columns stay unchanged.
    column = replace(
        masked,
        hist_weather=masked.hist_weather.clone(),
        top_weather=masked.top_weather.clone(),
    )
    column.hist_weather[:, :, 24] = 9.0
    column.top_weather[:, 24] = 9.0
    with torch.no_grad():
        third = model(column)
    assert torch.allclose(first.out[:, :24], third.out[:, :24], atol=1e-5)


def test_a_row_with_weather_and_no_visible_demand_reaches_the_output_through_its_weather() -> None:
    """A row with all its demand hidden still exists: its weather counts and its demand does not."""
    model = random_weights_model()
    inputs = tiny_inputs(widths=WIDTHS)
    hidden_row = inputs.hist_visible.clone()
    hidden_row[:, 0] = False
    base = replace(inputs, hist_visible=hidden_row, hist_power=inputs.hist_power * hidden_row)
    weather = base.hist_weather.clone()
    weather[:, 0] += 3.0
    with torch.no_grad():
        first, second = model(base), model(replace(base, hist_weather=weather))
    assert (first.alpha[:, 0] == 0).all()
    assert torch.isfinite(first.out).all()
    assert not torch.allclose(first.out, second.out, atol=1e-5)


def test_nan_in_a_hidden_demand_token_does_not_reach_the_output() -> None:
    """The read-out multiplies hidden tokens by zero weights, and a NaN there must not leak."""
    torch.manual_seed(0)
    model = BritishMsaNet(widths=WIDTHS, switches="M").eval()
    inputs = tiny_inputs(widths=WIDTHS)
    poisoned = inputs.with_power(
        power=torch.where(
            inputs.hist_visible, inputs.hist_power, torch.full_like(inputs.hist_power, torch.nan)
        ),
        visible=inputs.hist_visible,
    )
    with torch.no_grad():
        first, second = model(inputs), model(poisoned)
    assert torch.isfinite(second.out).all()
    assert torch.allclose(first.out, second.out, atol=1e-5)
