# ruff: noqa: E402 - sys.path is set before the experiment imports
"""Tests of experiment 781's imports, settings, rows, and look-ahead test.

None of these tests needs torch or the real data: they build a small synthetic world of stored
forecasts and national hours (`tiny_world`), which `test_e00781_network` reuses.
"""

import ast
import dataclasses
import importlib
import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00781_paths import add_to_sys_path

add_to_sys_path()

from e00779_score import QUANTILE_COLUMNS
from e00779_world import month_start
from e00781_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
)
from e00781_lookahead import LookAheadError, assert_fold_rows
from e00781_rows import (
    DAY_TYPE_COLUMNS,
    TEMPERATURE,
    FoldRows,
    fit_scales,
    fold_rows,
    forecast_column,
    input_matrix,
    join_context,
    layout_for,
    stored_month,
    with_calendar_features,
)
from e00781_settings import FRANCE_781, SumSettings, plan_jobs

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
COUNTRY = FRANCE_781.base.country
OFFSETS = np.linspace(-2000.0, 2000.0, len(QUANTILE_COLUMNS))
"""Each stored quantile's offset from its series' median, in MW (sorted, so a valid forecast)."""
TEST_MONTH = "2024-04"


def tiny_settings() -> SumSettings:
    """Return 781's settings with a three-month source window and a short fit."""
    return dataclasses.replace(
        FRANCE_781,
        source_first_month="2024-01",
        min_training_months=3,
        max_epochs=4,
        patience=2,
        batch_rows=256,
    )


def _hours(*, first: date, last: date) -> pl.DataFrame:
    """Return the hours of the local days `first` to `last`, with France in UTC+1 throughout."""
    start = datetime.combine(first, datetime.min.time()) - timedelta(hours=1)
    end = datetime.combine(last + timedelta(days=1), datetime.min.time()) - timedelta(hours=2)
    times = pl.datetime_range(start, end, interval="1h", eager=True, time_unit="us")
    local = times + timedelta(hours=1)
    return pl.DataFrame(
        {"time": times, "local_date": local.dt.date(), "local_hour": local.dt.hour().cast(pl.Int8)}
    )


def tiny_world(
    *, months: tuple[str, ...] = ("2024-01", "2024-02", "2024-03", "2024-04"), seed: int = 0
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return synthetic stored forecasts and national hours for `months`.

    The actual load follows a daily cycle; each region's stored median is a fixed share of the
    actual load plus noise, and France's stored median is the actual load plus noise and a bias.

    Args:
        months: The months, each of which gets a stored chain.
        seed: The noise seed.

    Returns:
        The stored forecasts (`e00781_rows.stored_forecasts`' columns) and the context
        (`e00781_rows.context_rows`' columns).
    """
    rng = np.random.default_rng(seed)
    first = month_start(month=months[0])
    last = month_start(month=months[-1]).replace(day=28)
    hours = _hours(first=first, last=last)
    n = hours.height
    hour = hours["local_hour"].to_numpy()
    actual = 50_000 + 8_000 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 800, n)
    ens_init = (hours["local_date"] - timedelta(days=2)).cast(pl.Datetime("us"))
    origin = (hours["local_date"] - timedelta(days=1)).cast(pl.Datetime("us")) + timedelta(hours=8)
    context = hours.with_columns(
        actual_mw=pl.Series(values=actual),
        actual_filled=pl.lit(value=False),
        lockdown=pl.lit(value=False),
        public_holiday=pl.col("local_date") == date(2024, 4, 1),
        bridge_day=pl.lit(value=False),
        ens_init_time=ens_init,
        origin_time=origin,
        **{TEMPERATURE: pl.Series(values=10 + 5 * np.cos(2 * np.pi * hour / 24))},
    )
    regions = list(COUNTRY.regional_series)
    shares = rng.dirichlet(np.ones(len(regions)))
    columns: dict[str, np.ndarray] = {}
    medians = {COUNTRY.national_series_id: actual + 300 + rng.normal(0, 900, n)}
    for share, region in zip(shares, regions, strict=True):
        medians[region] = share * actual + rng.normal(0, 150, n)
    for series, median in medians.items():
        for offset, quantile in zip(OFFSETS, QUANTILE_COLUMNS, strict=True):
            columns[forecast_column(series=series, quantile=quantile)] = median + offset * (
                0.1 if series != COUNTRY.national_series_id else 1.0
            )
    month = hours["local_date"].dt.strftime("%Y-%m")
    forecasts = (
        hours.select("time")
        .with_columns(
            source_month=month,
            source_seed=pl.lit(seed),
            source_train_last_day=(month.str.to_date("%Y-%m") - pl.duration(days=10)),
            **{name: pl.Series(values=values) for name, values in columns.items()},
        )
        .filter(pl.col("source_month").is_in(list(months)))
    )
    return forecasts, context


def tiny_fold(*, month: str = TEST_MONTH) -> FoldRows:
    """Return the fold rows of the tiny world for `month`."""
    forecasts, context = tiny_world()
    return fold_rows(settings=tiny_settings(), forecasts=forecasts, context=context, month=month)


# ---------------------------------------------------------------------------------------------
# Imports, exit codes, settings
# ---------------------------------------------------------------------------------------------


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
    has_torch = importlib.util.find_spec("torch") is not None
    checked = 0
    for path in sorted(CODE_DIR.glob("*.py")):
        for module_name, attribute in _imported_names(path):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if not has_torch and error.name == "torch":
                    continue
                raise
            assert hasattr(module, attribute), f"{path.name}: {module_name}.{attribute} is missing"
            checked += 1
    assert checked > (150 if has_torch else 80)


def test_the_exit_codes_differ_and_match_experiment_779() -> None:
    """The gate, a failed chain, a busy GPU, the stop line, and a refusal exit 5, 6, 7, 8, 9."""
    assert (EXIT_GATE, EXIT_CHAIN_FAILED, EXIT_GPU_BUSY, EXIT_STOP_LINE, EXIT_PHASE_REFUSED) == (
        5,
        6,
        7,
        8,
        9,
    )


def test_the_plan_holds_216_chains() -> None:
    """24 folds, 3 seeds, and 3 arms; the screen holds the 4 screen months."""
    screen = plan_jobs(settings=FRANCE_781, phase="screen")
    main = plan_jobs(settings=FRANCE_781, phase="main")
    assert len(screen) == 4 * 3 * 3
    assert len(screen) + len(main) == 216
    assert {job.month for job in screen} == set(COUNTRY.screen_months)
    assert not {job.month for job in main} & set(COUNTRY.screen_months)


def test_the_source_months_run_from_july_2023_to_the_month_before() -> None:
    """The first fold trains on exactly 12 stored months, the last on 35."""
    first = FRANCE_781.source_months(month="2024-07")
    assert first[0] == "2023-07"
    assert first[-1] == "2024-06"
    assert len(first) == 12
    assert len(FRANCE_781.source_months(month="2026-06")) == 35


# ---------------------------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------------------------


def test_training_rows_end_three_days_before_the_fold() -> None:
    """No training or held-out target day is within 3 days of the fold's first day."""
    rows = tiny_fold()
    newest = pl.concat([rows.train["local_date"], rows.held["local_date"]]).max()
    assert newest == date(2024, 3, 29)
    assert rows.train.height > 0
    assert rows.held.height > 0


def test_the_test_rows_carry_no_actual_load_and_cover_the_test_month() -> None:
    """The test rows are the test month's stored forecasts, without `actual_mw`."""
    rows = tiny_fold()
    assert "actual_mw" not in rows.test.columns
    assert set(rows.test["source_month"].unique().to_list()) == {TEST_MONTH}
    assert rows.test["local_date"].dt.strftime("%Y-%m").unique().to_list() == [TEST_MONTH]


def test_held_weeks_are_whole_weeks_and_disjoint_from_training() -> None:
    """A held-out day never also appears in the training rows."""
    rows = tiny_fold()
    assert not set(rows.held["local_date"].to_list()) & set(rows.train["local_date"].to_list())


def test_a_fold_refuses_too_few_stored_months() -> None:
    """A fold with fewer stored months than `min_training_months` raises."""
    forecasts, context = tiny_world()
    settings = dataclasses.replace(tiny_settings(), min_training_months=4)
    with pytest.raises(ValueError, match="fewer than 4"):
        fold_rows(settings=settings, forecasts=forecasts, context=context, month=TEST_MONTH)


def test_the_context_join_refuses_a_repeated_hour() -> None:
    """A repeated national hour, or a weather table repeating an hour, stops the join."""
    times = [datetime(2024, 1, 1, hour, tzinfo=UTC).replace(tzinfo=None) for hour in range(3)]
    national = pl.DataFrame({"time": times, "local_date": [date(2024, 1, 1)] * 3})
    calendar = pl.DataFrame({"local_date": [date(2024, 1, 1)], "public_holiday": [False]})
    weather = pl.DataFrame({"time": times, TEMPERATURE: [1.0, 2.0, 3.0]})
    assert join_context(national=national, calendar=calendar, weather=weather).height == 3
    with pytest.raises(ValueError, match="repeat a time"):
        join_context(national=pl.concat([national, national]), calendar=calendar, weather=weather)
    with pytest.raises(pl.exceptions.ComputeError):
        join_context(national=national, calendar=calendar, weather=pl.concat([weather, weather]))


def test_the_day_types_are_one_hot_and_a_holiday_overrides_the_weekday() -> None:
    """Each row has exactly one day type, and Monday 1 April 2024 is a public holiday."""
    _, context = tiny_world()
    frame = with_calendar_features(frame=context)
    assert frame.select(total=pl.sum_horizontal(*DAY_TYPE_COLUMNS))["total"].unique().to_list() == [
        1.0
    ]
    holiday = frame.filter(pl.col("local_date") == date(2024, 4, 1))
    assert holiday["day_public_holiday"].unique().to_list() == [1.0]
    assert holiday["day_weekday"].unique().to_list() == [0.0]


def test_the_layouts_differ_only_by_the_regions() -> None:
    """`n` reads 13 series' quantiles, `f` reads France's alone, and both read the same calendar."""
    n = layout_for(country=COUNTRY, arm=FRANCE_781.arm(name="n"))
    f = layout_for(country=COUNTRY, arm=FRANCE_781.arm(name="f"))
    assert len(n.forecasts) == 13 * 11
    assert len(f.forecasts) == 11
    assert n.one_hot == f.one_hot
    assert set(f.columns) < set(n.columns)


def test_the_inputs_are_standardised_on_the_training_rows() -> None:
    """Each scaled training column has mean 0 and standard deviation 1."""
    rows = tiny_fold()
    layout = layout_for(country=COUNTRY, arm=FRANCE_781.arm(name="f"))
    scales = fit_scales(train=rows.train, layout=layout)
    matrix = input_matrix(frame=rows.train, layout=layout, scales=scales)
    scaled = matrix[:, : len(layout.scaled)]
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(scaled.std(axis=0, ddof=1), 1.0, atol=1e-3)


def _write_chain(*, folder: Path, month: str, smoke: bool = False) -> None:
    """Write a fake experiment 779 chain of the tiny world's `month`."""
    forecasts, context = tiny_world(months=(month,))
    joined = forecasts.join(context.select("time", "local_date"), on="time")
    long = [
        joined.select(
            series_id=pl.lit(series),
            time="time",
            local_date="local_date",
            row_kind=pl.lit("test"),
            **{q: pl.col(forecast_column(series=series, quantile=q)) for q in QUANTILE_COLUMNS},
        )
        for series in COUNTRY.series_ids
    ]
    val = (
        long[0]
        .head(5)
        .with_columns(
            row_kind=pl.lit("val"), local_date=pl.lit(month_start(month=month) - timedelta(days=9))
        )
    )
    folder.mkdir(parents=True)
    pl.concat([*long, val]).write_parquet(folder / "predictions.parquet")
    summary = {"arm": "k1", "month": month, "seed": 0, "smoke": smoke, "max_epochs": None}
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "done.json").write_text("{}")


def test_a_stored_chain_is_read_as_one_row_per_hour(tmp_path: Path) -> None:
    """The reader pivots the 13 series side by side and records the chain's held-out days."""
    folder = tmp_path / "chain"
    _write_chain(folder=folder, month="2024-02")
    wide = stored_month(country=COUNTRY, folder=folder, arm="k1", month="2024-02", seed=0)
    assert wide["time"].n_unique() == wide.height
    assert forecast_column(series="93", quantile="q99") in wide.columns
    assert wide["source_train_last_day"].unique().to_list() == [date(2024, 1, 23)]


def test_a_smoke_or_unfinished_chain_is_refused(tmp_path: Path) -> None:
    """A chain from a smoke run, or without `done.json`, is never read."""
    folder = tmp_path / "smoke"
    _write_chain(folder=folder, month="2024-02", smoke=True)
    with pytest.raises(ValueError, match="not"):
        stored_month(country=COUNTRY, folder=folder, arm="k1", month="2024-02", seed=0)
    (folder / "done.json").unlink()
    with pytest.raises(FileNotFoundError):
        stored_month(country=COUNTRY, folder=folder, arm="k1", month="2024-02", seed=0)


# ---------------------------------------------------------------------------------------------
# The look-ahead test
# ---------------------------------------------------------------------------------------------


def test_the_look_ahead_test_passes_the_tiny_fold() -> None:
    """Every row of a correctly built fold passes, and the counts match the frames."""
    rows = tiny_fold()
    counts = assert_fold_rows(settings=tiny_settings(), rows=rows)
    assert counts == {
        "train": rows.train.height,
        "held": rows.held.height,
        "test": rows.test.height,
    }


def test_a_training_forecast_from_the_test_month_is_refused() -> None:
    """A training row read from the test month's chain fails."""
    rows = tiny_fold()
    bad = dataclasses.replace(rows, train=rows.train.with_columns(source_month=pl.lit(TEST_MONTH)))
    with pytest.raises(LookAheadError, match="test month or later"):
        assert_fold_rows(settings=tiny_settings(), rows=bad)


def test_a_training_target_inside_the_embargo_is_refused() -> None:
    """A training row two days before the fold fails."""
    rows = tiny_fold()
    late = rows.train.head(1).with_columns(local_date=pl.lit(date(2024, 3, 30)))
    bad = dataclasses.replace(rows, train=pl.concat([rows.train, late]))
    with pytest.raises(LookAheadError, match="embargo"):
        assert_fold_rows(settings=tiny_settings(), rows=bad)


def test_an_ens_run_newer_than_two_days_is_refused() -> None:
    """A temperature read from the run of the day before the target day fails at 08:00 UTC."""
    rows = tiny_fold()
    newer = rows.test.with_columns(ens_init_time=pl.col("ens_init_time") + pl.duration(days=1))
    with pytest.raises(LookAheadError, match="ENS run"):
        assert_fold_rows(settings=tiny_settings(), rows=dataclasses.replace(rows, test=newer))


def test_a_source_chain_that_held_out_its_own_month_is_refused() -> None:
    """A stored forecast whose chain held out a day of its own month fails."""
    rows = tiny_fold()
    saw = rows.train.with_columns(source_train_last_day=pl.col("local_date"))
    with pytest.raises(LookAheadError, match="held out a day of its own month"):
        assert_fold_rows(settings=tiny_settings(), rows=dataclasses.replace(rows, train=saw))


def test_a_test_row_carrying_the_actual_load_is_refused() -> None:
    """The test rows must not carry `actual_mw`."""
    rows = tiny_fold()
    leaky = rows.test.with_columns(actual_mw=pl.lit(1.0))
    with pytest.raises(LookAheadError, match="actual load"):
        assert_fold_rows(settings=tiny_settings(), rows=dataclasses.replace(rows, test=leaky))
