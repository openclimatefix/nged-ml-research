# ruff: noqa: E402 - sys.path is set before the experiment imports
"""Tests of experiment 781's rows, look-ahead test, gate, launcher, and verdict.

None of these tests needs torch or the real data: they build a small synthetic world of stored
forecasts and national hours (`tiny_world`), which `test_e00781_network` reuses.
"""

import ast
import dataclasses
import importlib
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00781_paths import add_to_sys_path

add_to_sys_path()

import e00781_gate
from e00779_score import QUANTILE_COLUMNS
from e00779_world import month_start
from e00781_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    MARKERS,
    fingerprint,
    gate_or_smoke,
    output_root,
    script_hashes,
)
from e00781_launch import (
    logged_process_hours,
    projection,
    refuse_phase,
    unexpected_gpu_processes,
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
    layout_for,
    stored_month,
    with_calendar_features,
)
from e00781_score import verdict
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
        actual_mw=pl.Series(actual),
        actual_filled=pl.lit(value=False),
        lockdown=pl.lit(value=False),
        public_holiday=pl.col("local_date") == date(2024, 4, 1),
        bridge_day=pl.lit(value=False),
        ens_init_time=ens_init,
        origin_time=origin,
        **{TEMPERATURE: pl.Series(10 + 5 * np.cos(2 * np.pi * hour / 24))},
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
            **{name: pl.Series(values) for name, values in columns.items()},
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


# ---------------------------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------------------------


def test_the_gate_hashes_match_gate_record() -> None:
    """The gate's hashes and fingerprint are the ones `ml-experiments/gate_record.py` writes."""
    sys.path.insert(0, str(REPO_ROOT / "ml-experiments"))
    gate_record = importlib.import_module("gate_record")
    ours = script_hashes()
    assert ours == gate_record.script_hashes(code_dir=CODE_DIR)
    assert fingerprint(hashes=ours) == gate_record.fingerprint(hashes=ours)
    assert "e00781_fit.py" in ours
    assert "test_e00781_rows.py" in ours


def _markers(*, folder: Path, hashes: dict[str, str]) -> None:
    """Write every review marker with the given hashes."""
    review = folder / "review"
    review.mkdir(parents=True, exist_ok=True)
    for marker in MARKERS:
        (review / f"{marker}.json").write_text(json.dumps({"scripts": hashes}))


def test_a_real_run_without_markers_exits_with_the_gate_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No marker: `gate_or_smoke` exits 5."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    with pytest.raises(SystemExit) as raised:
        gate_or_smoke(settings=FRANCE_781, smoke=False)
    assert raised.value.code == EXIT_GATE


def test_a_real_run_after_a_script_changed_exits_with_the_gate_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers recording one changed hash: `gate_or_smoke` exits 5."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    hashes = script_hashes() | {"e00781_fit.py": "0" * 64}
    _markers(folder=tmp_path / FRANCE_781.experiment_slug, hashes=hashes)
    with pytest.raises(SystemExit) as raised:
        gate_or_smoke(settings=FRANCE_781, smoke=False)
    assert raised.value.code == EXIT_GATE


def test_a_real_run_with_every_marker_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers recording every script as it is: the gate returns the data folder."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    folder = tmp_path / FRANCE_781.experiment_slug
    _markers(folder=folder, hashes=script_hashes())
    assert gate_or_smoke(settings=FRANCE_781, smoke=False) == folder


def test_a_smoke_folder_outside_the_scratch_folder_is_refused(tmp_path: Path) -> None:
    """A smoke run may write only under `.claude/scratch/`."""
    with pytest.raises(ValueError, match="not under"):
        output_root(settings=FRANCE_781, smoke=True, smoke_dir=tmp_path)


# ---------------------------------------------------------------------------------------------
# The launcher and the verdict
# ---------------------------------------------------------------------------------------------


def test_only_allowed_gpu_processes_may_share() -> None:
    """A process not named with `--allow-gpu-pid`, or an unreadable line, blocks the launcher."""
    busy = ["123, python, 500 MiB", "456, python, 300 MiB", "bad line"]
    assert unexpected_gpu_processes(busy=busy, allowed=frozenset({123})) == busy[1:]
    assert unexpected_gpu_processes(busy=busy[:2], allowed=frozenset({123, 456})) == []


def test_the_main_phase_waits_for_an_advancing_screen(tmp_path: Path) -> None:
    """`main` is refused without `scores/screen.json`, or when it says N does not advance."""
    assert refuse_phase(root=tmp_path, phase="screen") is None
    assert "missing" in str(refuse_phase(root=tmp_path, phase="main"))
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": False}))
    assert "does not advance" in str(refuse_phase(root=tmp_path, phase="main"))
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": True}))
    assert refuse_phase(root=tmp_path, phase="main") is None


def test_the_process_hours_count_every_device(tmp_path: Path) -> None:
    """The stop line counts CPU and CUDA chains alike."""
    log = tmp_path / "time_log.jsonl"
    log.write_text(
        json.dumps({"device": "cpu", "seconds": 1800})
        + "\n"
        + json.dumps({"device": "cuda", "seconds": 1800})
        + "\n"
    )
    assert logged_process_hours(log_path=log) == pytest.approx(1.0)
    assert logged_process_hours(log_path=tmp_path / "missing.jsonl") == 0.0


def test_the_projection_counts_144_network_chains_and_72_closed_forms() -> None:
    """A 36-second chain with 30 seconds of fit over 60 epochs projects as the arithmetic says."""
    summary = {"device": "cpu", "seconds": 36.0, "fit": {"seconds": 30.0, "epochs": 60}}
    result = projection(settings=FRANCE_781, summary=summary)
    assert result["chains"] == 216
    assert result["network_chains"] == 144
    assert result["projected_process_hours"] == pytest.approx((144 * 36 + 72 * 6) / 3600)
    assert result["projected_process_hours_at_epoch_cap"] == pytest.approx(
        (144 * (6 + 0.5 * 200) + 72 * 6) / 3600
    )


def _contrast(lower: float, upper: float) -> dict[str, float]:
    """Return a contrast whose bootstrap and t intervals are both `lower` to `upper`."""
    return {"bootstrap_lower": lower, "bootstrap_upper": upper, "t_lower": lower, "t_upper": upper}


@pytest.mark.parametrize(
    ("c1", "c2", "plain", "expected"),
    [
        ((-30, -5), (-20, -1), (-40, -15), "supported"),
        ((-30, 5), (-20, -1), (-40, -15), "small gain"),
        ((-30, -5), (-20, 10), (-40, -15), "partly supported"),
        ((-30, 5), (-20, 10), (-40, -15), "partly supported"),
        ((10, 40), (-20, 10), (5, 30), "refuted"),
        ((-30, 5), (-20, 10), (-40, 10), "inconclusive"),
        ((-30, -5), (5, 20), (-40, -15), "inconclusive"),
    ],
)
def test_the_verdict_mapping(
    c1: tuple[float, float], c2: tuple[float, float], plain: tuple[float, float], expected: str
) -> None:
    """The verdict follows the plan's mapping, with C2 above zero falling to inconclusive."""
    result = verdict(c1=_contrast(*c1), c2=_contrast(*c2), plain=_contrast(*plain))
    assert result == expected


def test_a_t_interval_that_disagrees_keeps_a_contrast_containing_zero() -> None:
    """A bootstrap bound below zero with a t bound above it does not count as below zero."""
    c1 = {"bootstrap_lower": -30, "bootstrap_upper": -5, "t_lower": -35, "t_upper": 2}
    plain = _contrast(-40, -15)
    assert verdict(c1=c1, c2=_contrast(-20, -1), plain=plain) == "small gain"
