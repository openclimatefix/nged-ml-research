# ruff: noqa: DTZ001, E402 - experiment 778's tables hold naive UTC times; sys.path is set first
"""Tests of experiment 779's row builder on synthetic rows, its imports, and K1's forward pass.

The builder tests need no file and no torch. The forward and backward pass of every arm skips
where torch is missing, as in CI.
"""

import ast
import importlib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00779_paths import add_to_sys_path

add_to_sys_path()

from e00778_settings import FRANCE
from e00778_tables import history_column_names
from e00779_settings import (
    FRANCE_779,
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    STEP_ENS,
    STEP_FINETUNE,
    plan_jobs,
)
from e00779_world import (
    LAG_BLOCK,
    Layout,
    OriginError,
    add_day_lag,
    add_day_mean_temperature,
    assert_known_at_origin,
    held_week,
    knot_count,
    knot_position,
    layout_for,
    select_rows,
)

CODE_DIR = Path(__file__).resolve().parent
ORIGIN = FRANCE.origin(name="08utc")
TARGET_DAY = date(2025, 1, 10)


def test_day_lag_is_the_newest_same_hour_value_ending_by_the_cutoff() -> None:
    """Each target hour's lag ends at or before the cutoff, and no later same-hour value does."""
    times = [datetime(2025, 1, 9, 23) + timedelta(hours=h) for h in range(24)]
    cutoff = datetime(2025, 1, 9, 6)
    frame = pl.DataFrame(
        {
            "series_id": ["FR"] * 24,
            "time": times,
            "measured_cutoff": [cutoff] * 24,
            "rescale_factor": [2.0] * 24,
        }
    )
    history = [datetime(2025, 1, 1) + timedelta(hours=h) for h in range(24 * 12)]
    values = pl.DataFrame(
        {"series_id": ["FR"] * len(history), "time": history, "value_mw": range(len(history))},
        schema_overrides={"value_mw": pl.Float64},
    )
    out = add_day_lag(frame=frame, values=values)
    assert out["day_lag_end"].null_count() == 0
    assert (out["day_lag_end"] <= cutoff).all()
    assert (out["day_lag_end"] + timedelta(days=1) > cutoff).all()
    lag_hours = (out["time"] - out["day_lag_time"]).dt.total_hours()
    assert (lag_hours % 24 == 0).all()
    assert out["day_lag_time"].n_unique() == 24
    np.testing.assert_allclose(out["day_lag_mw"].to_numpy(), 2 * out["day_lag_raw_mw"].to_numpy())


def test_day_mean_temperature_is_null_on_a_partial_or_gappy_day() -> None:
    """A full day gets its mean; a day with a missing hour or a null value gets null."""
    temperature = f"{FRANCE.history_variable}_mean"
    rows = []
    for day, hours in ((date(2025, 1, 1), 24), (date(2025, 1, 2), 23)):
        rows += [
            {"series_id": "FR", "local_date": day, "hours_in_day": 24, temperature: float(h)}
            for h in range(hours)
        ]
    rows += [
        {
            "series_id": "FR",
            "local_date": date(2025, 1, 3),
            "hours_in_day": 24,
            temperature: None if h == 5 else 1.0,
        }
        for h in range(24)
    ]
    out = add_day_mean_temperature(frame=pl.DataFrame(rows), country=FRANCE)
    by_day = (
        out.group_by("local_date").agg(pl.col("day_mean_temperature").first()).sort("local_date")
    )
    assert by_day["day_mean_temperature"].to_list() == [11.5, None, None]


def _rows(*, first: date, days: int) -> pl.DataFrame:
    """Return one national row per day, with a target and one feature column `f`."""
    dates = [first + timedelta(days=d) for d in range(days)]
    return pl.DataFrame(
        {
            "series_id": ["FR"] * days,
            "local_date": dates,
            "target_mw": [1.0] * days,
            "actual_filled": [False] * days,
            "f": [0.5] * days,
        }
    )


LAYOUT = Layout(weather=("f",), history=(), datetime=(), mixer=())


def test_fine_tune_rows_follow_the_window_embargo_half_life_and_half_weight() -> None:
    """The fine-tune keeps ages 7 to 730 days, halves ages 7 to 13, and decays by 90 days."""
    frame = _rows(first=date(2022, 1, 1), days=1277)
    train, held = select_rows(
        settings=FRANCE_779, frame=frame, step=STEP_FINETUNE, month="2025-07", layout=LAYOUT
    )
    rows = pl.concat([train, held])
    assert rows["age_days"].min() == 7
    assert rows["age_days"].max() == 730
    expected = 0.5 ** (rows["age_days"].to_numpy() / 90.0) * np.where(
        rows["age_days"].to_numpy() < 14, 0.5, 1.0
    )
    np.testing.assert_allclose(rows["weight"].to_numpy(), expected, rtol=1e-6)
    assert held["held"].all()
    assert not train["held"].any()


def test_ens_step_rows_have_flat_weights_and_a_3_day_embargo() -> None:
    """Step 1 keeps every day from the first ENS day to 3 days before the fold, weight 1."""
    frame = _rows(first=date(2020, 10, 1), days=1800)
    train, held = select_rows(
        settings=FRANCE_779, frame=frame, step=STEP_ENS, month="2025-07", layout=LAYOUT
    )
    rows = pl.concat([train, held])
    assert rows["local_date"].min() == FRANCE_779.ens_first_day
    assert rows["age_days"].min() == 3
    assert (rows["weight"] == 1.0).all()


def test_one_week_in_twelve_is_held_and_weeks_start_on_the_anchor_weekday() -> None:
    """Held days come in whole weeks, one week in `HELD_WEEK_PERIOD`."""
    dates = pl.DataFrame(
        {"d": [HELD_WEEK_ANCHOR + timedelta(days=d) for d in range(7 * HELD_WEEK_PERIOD * 4)]}
    )
    out = dates.with_columns(held=held_week(dates=pl.col("d")))
    assert out["held"].sum() == 7 * 4
    starts = out.filter(pl.col("held") & ~pl.col("held").shift(1).fill_null(value=False))
    assert (starts["d"].dt.weekday() == HELD_WEEK_ANCHOR.isoweekday()).all()


def test_knots_are_monthly_from_the_knot_start() -> None:
    """The fold's last knot sits on its first day; positions are fractional months."""
    assert knot_count(settings=FRANCE_779, month="2020-10") == 1
    assert knot_count(settings=FRANCE_779, month="2025-07") == 58
    times = pl.DataFrame({"t": [datetime(2020, 10, 1), datetime(2020, 11, 16)]})
    position = times.select(knot_position(settings=FRANCE_779, times=pl.col("t")))["t"].to_list()
    assert position == pytest.approx([0.0, 1.5])


def test_each_arm_changes_only_its_own_columns() -> None:
    """Every arm's layout differs from K1's in the columns the plan names, and nowhere else."""
    k1 = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="k1"), step=STEP_ENS)
    assert "day_min_temperature" in k1.history
    assert "day_max_temperature" in k1.history
    assert "doy_sin" in k1.datetime
    calendar = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="calendar"), step=STEP_ENS)
    assert set(k1.features) - set(calendar.features) == {"doy_sin", "doy_cos"}
    upper = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="no-925hpa"), step=STEP_ENS)
    assert set(k1.features) - set(upper.features) == set(FRANCE_779.upper_air_columns)
    no_history = layout_for(
        settings=FRANCE_779, arm=FRANCE_779.arm(name="no-history"), step=STEP_ENS
    )
    assert no_history.history == ()
    assert set(k1.features) - set(no_history.features) == set(k1.history)
    t_max = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="t-max"), step=STEP_ENS)
    assert set(k1.features) - set(t_max.features) == {"day_min_temperature"}
    t_mean = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="t-mean"), step=STEP_ENS)
    assert set(t_mean.features) ^ set(k1.features) == {
        "day_min_temperature",
        "day_max_temperature",
        "day_mean_temperature",
    }
    station = FRANCE_779.arm(name="station")
    layouts = [layout_for(settings=FRANCE_779, arm=station, step=step) for step in station.steps]
    assert layouts[0].weather == ("station_temperature_c", "station_dew_point_c")
    assert len({len(layout.weather) for layout in layouts}) == 1
    assert layouts[0].datetime == layouts[1].datetime == k1.datetime
    assert set(layouts[1].features) == set(k1.features)


def test_the_phases_plan_the_planned_chain_counts() -> None:
    """The screen, main, ablation, and extension phases hold 40, 120, 54, and 36 chains."""
    counts = {
        phase: len(plan_jobs(settings=FRANCE_779, phase=phase))
        for phase in ("screen", "main", "ablation", "extension")
    }
    assert counts == {"screen": 40, "main": 120, "ablation": 54, "extension": 36}


def _origin_row() -> dict[str, object]:
    """Return one ENS row at the 08:00 UTC origin that passes every origin rule."""
    run = datetime(2025, 1, 8)
    time = datetime(2025, 1, 10, 12)
    row: dict[str, object] = {
        "series_id": "FR",
        "time": time,
        "local_date": TARGET_DAY,
        "measured_cutoff": datetime(2025, 1, 9, 6),
        "day_lag_raw_mw": 1.0,
        "day_lag_end": datetime(2025, 1, 9, 6),
        "week_lag_raw_mw": 1.0,
        "week_lag_end": datetime(2025, 1, 3, 13),
        "rescale_factor": 1.0,
        "rescale_window_end": None,
        "tariff_colour_previous_day": 1,
        "tariff_known_at": datetime(2025, 1, 8, 10),
        "ens_init_time": run,
        "temperature_2m_mean": 3.0,
        "ens_lead_hours": int((time - run).total_seconds() // 3600),
        "history_newest_init": run,
        "day_lag_weather_init": datetime(2025, 1, 7),
        "week_lag_weather_init": datetime(2025, 1, 1),
    }
    row |= dict.fromkeys(history_column_names(settings=FRANCE), 1.0)
    return row


def _frame(row: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([row], schema_overrides={"rescale_window_end": pl.Datetime("us")})


def test_a_row_known_at_the_origin_passes() -> None:
    """The valid row raises nothing."""
    assert_known_at_origin(
        settings=FRANCE_779, origin=ORIGIN, frame=_frame(_origin_row()), ens=True
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("ens_init_time", datetime(2025, 1, 9)),
        ("day_lag_end", datetime(2025, 1, 9, 7)),
        ("week_lag_end", None),
        ("history_newest_init", None),
        ("day_lag_weather_init", datetime(2025, 1, 9)),
        ("measured_cutoff", datetime(2025, 1, 9, 7)),
        ("tariff_known_at", datetime(2025, 1, 9, 9)),
        ("time", datetime(2025, 1, 9, 8)),
    ],
)
def test_a_row_read_after_the_origin_or_with_a_null_provenance_fails(
    column: str, value: datetime | None
) -> None:
    """Each corruption of the valid row raises `OriginError`."""
    row = _origin_row() | {column: value}
    if column == "time":
        row["ens_lead_hours"] = 24
    with pytest.raises(OriginError):
        assert_known_at_origin(settings=FRANCE_779, origin=ORIGIN, frame=_frame(row), ens=True)


def _imported_names(path: Path) -> list[tuple[str, str]]:
    """Return every (module, attribute) a script takes from another module, by `from` or alias."""
    tree = ast.parse(path.read_text())
    pairs: list[tuple[str, str]] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            pairs += [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and aliases[node.value.id].startswith("e00")
        ):
            pairs.append((aliases[node.value.id], node.attr))
    return pairs


def test_every_attribute_taken_from_an_imported_module_exists() -> None:
    """Every `from module import name` and every `alias.name` of an experiment module resolves."""
    try:
        importlib.import_module("torch")
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False
    checked = 0
    for path in sorted(CODE_DIR.glob("e00779_*.py")):
        for module_name, attribute in _imported_names(path):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if not has_torch and error.name == "torch":
                    continue
                raise
            assert hasattr(module, attribute), f"{path.name}: {module_name}.{attribute} is missing"
            checked += 1
    assert checked > 50


def _tiny_batch(
    *, layout: Layout, n_hours: int, n_knots: int, rows: int = 64
) -> tuple[Any, Any, Any]:
    """Return random inputs, targets, and series indices for one layout."""
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, layout.n_features + len(LAG_BLOCK), generator=generator)
    lag = {name: layout.n_features + LAG_BLOCK.index(name) for name in LAG_BLOCK}
    x[:, lag["day_lag_index"]] = torch.randint(-1, n_hours, (rows,), generator=generator).float()
    x[:, lag["week_lag_index"]] = torch.randint(0, n_hours, (rows,), generator=generator).float()
    x[:, lag["knot_position"]] = torch.rand(rows, generator=generator) * (n_knots - 1)
    series = torch.randint(0, len(FRANCE.series_ids), (rows,), generator=generator)
    return x, torch.randn(rows, generator=generator), series


@pytest.mark.parametrize("arm_name", [arm.name for arm in FRANCE_779.arms])
def test_one_batch_forward_and_backward_per_arm(arm_name: str) -> None:
    """Every step of every arm runs one batch forward and backward with finite gradients."""
    torch = pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths, mixture_nll

    arm = FRANCE_779.arm(name=arm_name)
    n_hours, n_knots = 48, 5
    last = layout_for(settings=FRANCE_779, arm=arm, step=arm.steps[-1])
    model = FranceK1(
        n_series=len(FRANCE.series_ids), n_knots=n_knots, widths=Widths.of(layout=last)
    )
    for index, step in enumerate(arm.steps):
        layout = layout_for(settings=FRANCE_779, arm=arm, step=step)
        model.table = torch.randn(len(FRANCE.series_ids), n_hours, len(layout.expected)).half()
        model.pretraining = step.rows == "station"
        model.use_widths(widths=Widths.of(layout=layout))
        x, z, series = _tiny_batch(layout=layout, n_hours=n_hours, n_knots=n_knots)
        model.zero_grad()
        loss = mixture_nll(out=model(x, series), z=z).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        if index == 0:
            model.freeze_old_knots()


def test_one_training_step_runs_on_cpu() -> None:
    """`train_step` runs one epoch of K1's first step and keeps a finite held-out loss."""
    torch = pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths
    from e00779_train import Tensors, train_step

    arm = FRANCE_779.arm(name="k1")
    layout = layout_for(settings=FRANCE_779, arm=arm, step=STEP_ENS)
    model = FranceK1(n_series=len(FRANCE.series_ids), n_knots=5, widths=Widths.of(layout=layout))
    model.table = torch.randn(len(FRANCE.series_ids), 48, len(layout.expected)).half()
    data = {}
    for name in ("train", "val"):
        x, z, series = _tiny_batch(layout=layout, n_hours=48, n_knots=5)
        data[name] = Tensors(x=x, z=z, series=series, weight=torch.ones(len(x)))
    result = train_step(
        model=model, step=STEP_ENS, train=data["train"], val=data["val"], seed=0, max_epochs=1
    )
    assert result.epochs == 1
    assert np.isfinite(result.best_val)
