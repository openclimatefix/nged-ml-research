# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 799's weather-ceiling (cheat) arms that need neither `torch` nor data."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

import e00799_d1_cheat as cheat
from e00799_d1_weather import ENS_COLUMN_MAP
from e00799_score import QUANTILE_COLUMNS

SHORT_WAVE = cheat.SHORT_WAVE
HERE = Path(__file__).resolve().parent


def test_the_waiver_is_off_by_default() -> None:
    """Building cheat rows without the named waiver raises."""
    with pytest.raises(PermissionError):
        cheat.require_waiver(allow_post_origin_weather=False)
    cheat.require_waiver(allow_post_origin_weather=True)


def test_the_normal_paths_never_import_or_name_the_cheat_code() -> None:
    """The chain, scorer, launcher, and settings modules do not mention the waiver or the module."""
    for name in (
        "e00799_d1_chain.py",
        "e00799_d1_score.py",
        "e00799_launch.py",
        "e00799_d1_settings.py",
        "e00799_d1_step0.py",
        "e00799_train.py",
    ):
        text = (HERE / name).read_text()
        assert "allow_post_origin_weather" not in text, name
        assert "e00799_d1_cheat" not in text, name


def test_the_cheat_folders_sit_outside_chains_and_the_root_round_trips(tmp_path: Path) -> None:
    """Option B's destination is under `cheat/`, never `chains/`, and resolves to the data root."""
    destination = cheat.cheat_destination(
        root=tmp_path, option="b", arm="k1-cheat-b", month="2025-02", seed=2
    )
    assert destination == tmp_path / "cheat" / "b" / "k1-cheat-b" / "2025-02" / "s2"
    assert "chains" not in destination.parts
    assert cheat.data_root_of_destination(destination=destination) == tmp_path
    with pytest.raises(ValueError, match="option"):
        cheat.cheat_destination(root=tmp_path, option="c", arm="x", month="2025-02", seed=1)


def test_only_cheat_score_files_can_be_written(tmp_path: Path) -> None:
    """A cheat score is exploratory, never a production candidate, and never `verdict.json`."""
    for bad in ("verdict", "d1_final", "scores/cheat_a", "production_candidate"):
        with pytest.raises(ValueError, match="not a cheat score"):
            cheat.score_path(root=tmp_path, name=bad)
    path = cheat.write_cheat_scores(root=tmp_path, name="cheat_a", payload={"contrasts": {}})
    assert path == tmp_path / "scores" / "cheat_a.json"
    body = json.loads(path.read_text())
    assert body["exploratory"] is True
    assert body["in_bonferroni_family"] is False
    assert "production_candidate" not in body
    assert not (tmp_path / "scores" / "verdict.json").exists()


def test_a_changed_stored_chain_file_is_caught(tmp_path: Path) -> None:
    """The byte-identity check covers the three named files and every `model_*.pt`."""
    for name in (*cheat.STORED_FILES, "model_pretrain.pt", "model_finetune.pt"):
        (tmp_path / name).write_bytes(name.encode())
    before = cheat.file_hashes(folder=tmp_path)
    assert set(before) == {*cheat.STORED_FILES, "model_pretrain.pt", "model_finetune.pt"}
    cheat.assert_unchanged(folder=tmp_path, before=before)
    (tmp_path / "model_finetune.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match=r"model_finetune\.pt"):
        cheat.assert_unchanged(folder=tmp_path, before=before)
    (tmp_path / "model_finetune.pt").write_bytes(b"model_finetune.pt")
    (tmp_path / "model_extra.pt").write_bytes(b"new")
    with pytest.raises(RuntimeError, match=r"model_extra\.pt"):
        cheat.assert_unchanged(folder=tmp_path, before=before)


def forecasts(offset: float) -> pl.DataFrame:
    """Return 4 rows of 11 quantile columns, each shifted by `offset` MW."""
    times = pl.datetime_range(datetime(2025, 2, 1), datetime(2025, 2, 1, 1, 30), "30m", eager=True)
    data = {
        name: np.full(times.len(), 100.0 + index + offset)
        for index, name in enumerate(QUANTILE_COLUMNS)
    }
    return pl.DataFrame({"series_id": "gb", "time": times, **data})


def test_the_reproduction_tolerance_is_one_megawatt() -> None:
    """A difference of 0.9 MW passes, 1.1 MW fails, and mismatched rows raise."""
    stored = forecasts(0.0)
    assert cheat.reproduction_report(
        stored=stored, new=forecasts(0.9), quantile_columns=QUANTILE_COLUMNS
    )["passed"]
    report = cheat.reproduction_report(
        stored=stored, new=forecasts(1.1), quantile_columns=QUANTILE_COLUMNS
    )
    assert not report["passed"]
    assert report["max_abs_difference_mw"] == pytest.approx(1.1)
    with pytest.raises(ValueError, match="do not match"):
        cheat.reproduction_report(
            stored=stored, new=forecasts(0.0).head(2), quantile_columns=QUANTILE_COLUMNS
        )


def paired_table(*, scale: float, shift: float) -> pl.DataFrame:
    """Return two months of hourly pairs where ENS = table * scale (+ shift for temperature)."""
    times = pl.datetime_range(datetime(2025, 1, 1), datetime(2025, 2, 28, 23), "1h", eager=True)
    hours = times.dt.hour().to_numpy()
    sun = np.clip(500 * np.sin((hours - 6) / 12 * np.pi), 0, None)
    columns: dict[str, np.ndarray] = {}
    for name in ENS_COLUMN_MAP:
        table = sun.copy() if name == SHORT_WAVE else np.full(len(hours), 3.0)
        if name == cheat.PRECIPITATION:
            table = np.full(len(hours), 0.2)
        ens = table * scale if name in cheat.RATIO_COLUMNS else table + shift
        columns[name] = ens
        columns[f"{name}__table"] = table
    return pl.DataFrame({"time": times, **columns})


def test_the_correction_reproduces_the_paired_mean() -> None:
    """After the correction the table's monthly mean equals the ENS monthly mean."""
    paired = paired_table(scale=1.5, shift=0.7)
    correction = cheat.fit_shift_correction(paired=paired)
    table = paired.select(
        "time", **{name: pl.col(f"{name}__table") for name in ENS_COLUMN_MAP}
    ).with_columns(series_id=pl.lit("a"))
    corrected = cheat.apply_shift_correction(weather=table, correction=correction)
    for name in cheat.ADDITIVE_COLUMNS:
        assert corrected[name].mean() == pytest.approx(paired[name].mean())
    assert corrected[SHORT_WAVE].sum() == pytest.approx(paired[SHORT_WAVE].sum())
    assert corrected[cheat.PRECIPITATION].sum() == pytest.approx(paired[cheat.PRECIPITATION].sum())


def test_the_ratio_keeps_night_at_zero_and_stays_finite_and_capped() -> None:
    """Night irradiance stays 0; every ratio is finite and within 0 to 3; empty cells get 1."""
    correction = cheat.fit_shift_correction(paired=paired_table(scale=5.0, shift=0.0))
    ratio = correction.ratio
    assert ratio["ratio"].is_finite().all()
    assert ratio["ratio"].to_numpy().min() >= 0.0
    assert ratio["ratio"].to_numpy().max() <= cheat.RATIO_CAP
    night = ratio.filter((pl.col("column") == SHORT_WAVE) & (pl.col("hour") == 0))
    assert (night["ratio"] == 1.0).all()
    table = (
        paired_table(scale=5.0, shift=0.0)
        .select("time", **{name: pl.col(f"{name}__table") for name in ENS_COLUMN_MAP})
        .with_columns(series_id=pl.lit("a"))
    )
    corrected = cheat.apply_shift_correction(weather=table, correction=correction)
    assert corrected.filter(pl.col("time").dt.hour() == 0)[SHORT_WAVE].max() == 0.0
    assert corrected[SHORT_WAVE].max() == pytest.approx(3.0 * table[SHORT_WAVE].to_numpy().max())


def test_the_derived_difference_is_rebuilt_after_the_correction() -> None:
    """`t925_minus_t2m_mean` follows the corrected temperatures."""
    paired = paired_table(scale=1.0, shift=1.0)
    correction = cheat.fit_shift_correction(paired=paired)
    table = paired.select(
        "time", **{name: pl.col(f"{name}__table") for name in ENS_COLUMN_MAP}
    ).with_columns(series_id=pl.lit("a"))
    corrected = cheat.apply_shift_correction(weather=table, correction=correction)
    expected = corrected["temperature_925hpa_mean"] - corrected["temperature_2m_mean"]
    assert np.allclose(corrected["t925_minus_t2m_mean"].to_numpy(), expected.to_numpy())


def test_the_derived_columns_equal_their_formulas() -> None:
    """`recompute_derived` rebuilds the difference, the speed, and the two capacity products."""
    frame = pl.DataFrame(
        {
            "temperature_925hpa_mean": [5.0],
            "temperature_2m_mean": [8.0],
            "t925_minus_t2m_mean": [0.0],
            SHORT_WAVE: [200.0],
            "wind_u_100m_mean": [3.0],
            "wind_v_100m_mean": [4.0],
            "wind_speed_100m_mean": [0.0],
            "solar_capacity_gw": [10.0],
            "wind_capacity_gw": [2.0],
            "solar_times_capacity": [0.0],
            "wind_times_capacity": [0.0],
        }
    )
    row = cheat.recompute_derived(frame=frame).row(0, named=True)
    assert row["t925_minus_t2m_mean"] == -3.0
    assert row["wind_speed_100m_mean"] == pytest.approx(5.0)
    assert row["solar_times_capacity"] == pytest.approx(2000.0)
    assert row["wind_times_capacity"] == pytest.approx(10.0)


def test_the_coverage_check_flags_weather_that_ends_early() -> None:
    """The weather must reach the end of the test month."""
    times = pl.datetime_range(datetime(2025, 2, 1), datetime(2025, 2, 20), "1h", eager=True)
    weather = pl.DataFrame({"time": times, **dict.fromkeys(ENS_COLUMN_MAP, 1.0)})
    assert "before the end of 2025-02" in str(
        cheat.coverage_problem(weather=weather, month="2025-02")
    )
    times = pl.datetime_range(datetime(2025, 2, 1), datetime(2025, 3, 1, 1), "1h", eager=True)
    weather = pl.DataFrame({"time": times, **dict.fromkeys(ENS_COLUMN_MAP, 1.0)})
    assert cheat.coverage_problem(weather=weather, month="2025-02") is None


def test_option_b_trains_k1p_only_if_k1_cheat_gains_over_15_mw(tmp_path: Path) -> None:
    """The K1-P trigger reads `cheat_b.json`'s K1-cheat minus K1 point estimate."""
    assert not cheat.option_b_k1p_allowed(root=tmp_path)
    for estimate, allowed in ((-14.9, False), (-15.1, True)):
        cheat.write_cheat_scores(
            root=tmp_path,
            name="cheat_b",
            payload={"contrasts": {"k1-cheat minus k1": {"estimate": estimate}}},
        )
        assert cheat.option_b_k1p_allowed(root=tmp_path) is allowed


def test_the_stop_lines_are_the_amendments() -> None:
    """Option A stops at 1.6, option B K1 at 1.5, option B K1-P at 3.5 GPU-process-hours."""
    assert cheat.STOP_LINES == {"a": 1.6, "b-k1": 1.5, "b-k1p": 3.5}


def test_the_share_of_the_gap_and_the_option_wording() -> None:
    """A gain of the whole gap is 100%; the wordings differ by option and carry the label."""
    months = [f"2025-{number:02d}" for number in range(1, 7)]
    gap = dict.fromkeys(months, cheat.GAP_MW)
    point, low, high = cheat.gap_share_interval(
        gain_by_month=dict.fromkeys(months, cheat.GAP_MW / 2), gap_by_month=gap
    )
    assert point == pytest.approx(50.0)
    assert low == pytest.approx(50.0)
    assert high == pytest.approx(50.0)
    share = (point, low, high)
    a_text = cheat.cheat_wording(option="a", estimate=-20.0, lower=-30.0, upper=-10.0, share=share)
    assert "in place of the ENS mean" in a_text
    assert cheat.POST_ORIGIN_LABEL in a_text
    worse = cheat.cheat_wording(option="a", estimate=5.0, lower=1.0, upper=9.0, share=share)
    assert "does not use the actual weather better" in worse
    b_text = cheat.cheat_wording(option="b", estimate=-51.0, lower=-60.0, upper=-40.0, share=share)
    assert "50% of the measured gap" in b_text
    assert "approximate ceiling" in b_text
    assert "ERA5 is itself an estimate" in b_text
    beyond = cheat.cheat_wording(
        option="b", estimate=-120.0, lower=-130.0, upper=-110.0, share=share
    )
    assert "more than the measured gap to NESO" in beyond
    for text in (a_text, worse, b_text, beyond):
        assert "production candidate" not in text


# --- The cheat rows and the expected-input table ------------------------------------------------

from e00778_tables import history_column_names
from e00799_d1_settings import STEPS_PRETRAINED
from e00799_d1_step0 import step0_layout
from e00799_world import expected_table, lag_index
from test_e00799_d1_step0 import (
    COUNTRY,
    SERIES,
    SETTINGS,
    P,
    hourly_weather,
    synthetic_ens,
)

MONTH = "2021-03"
MISSING_HOUR = datetime(2021, 3, 10, 5)


def cheat_inputs() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[str]]:
    """Return ENS rows (one hour with no ENS weather), hourly weather, history, and the columns."""
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    columns = [*layout.features]
    names = history_column_names(settings=COUNTRY)
    extra = [
        name
        for name in (*cheat.WEATHER_COLUMNS, *names, "solar_capacity_gw", "wind_capacity_gw")
        if name not in columns
    ]
    ens = synthetic_ens(layout_columns=[*columns, *extra])
    ens = ens.with_columns(
        pl.when(pl.col("time") == MISSING_HOUR).then(None).otherwise(pl.col(c)).alias(c)
        for c in cheat.WEATHER_COLUMNS
    ).with_columns(
        solar_capacity_gw=pl.lit(10.0),
        wind_capacity_gw=pl.lit(5.0),
        wind_speed_100m_mean=pl.lit(1.0),
    )
    weather = hourly_weather(
        first=datetime(2020, 9, 1), last=datetime(2021, 4, 1, 6), series=SERIES
    ).with_columns((pl.col(c) + 1.5).alias(c) for c in cheat.WEATHER_COLUMNS if c != SHORT_WAVE)
    history = cheat.cheat_history(settings=SETTINGS, weather=weather, frame=ens)
    return ens, weather, history, columns


def test_the_cheat_rows_change_only_the_weather_history_and_derived_columns() -> None:
    """Mixer, lag, calendar, target, and capacity columns are identical; the others change."""
    ens, weather, history, _ = cheat_inputs()
    rows, report = cheat.cheat_frame(
        settings=SETTINGS,
        frame=ens,
        weather=weather,
        history=history,
        month=MONTH,
        allow_post_origin_weather=True,
    )
    assert rows.columns == ens.columns
    assert rows.height == ens.height
    allowed = {
        *cheat.WEATHER_COLUMNS,
        *history_column_names(settings=COUNTRY),
        *cheat.RECOMPUTED_COLUMNS,
        "wind_speed_100m_mean",
    }
    unchanged = [name for name in ens.columns if name not in allowed]
    assert unchanged
    for name in unchanged:
        assert rows[name].equals(ens[name]), name  # N7': byte-identical, not just close
    changed = {name for name in allowed if name in ens.columns and not rows[name].equals(ens[name])}
    assert (
        set(cheat.WEATHER_COLUMNS) - {"downward_long_wave_radiation_flux_surface_mean"} <= changed
    )
    assert report["rows"] == ens.height
    missing = rows.filter(pl.col("time") == MISSING_HOUR)
    assert missing.select(cheat.WEATHER_COLUMNS).null_count().row(0) == (missing.height,) * len(
        cheat.WEATHER_COLUMNS
    )  # the ENS-missing hour stays missing
    derived = cheat.recompute_derived(frame=rows)
    assert derived.select(*cheat.RECOMPUTED_COLUMNS).equals(rows.select(*cheat.RECOMPUTED_COLUMNS))


def test_the_cheat_table_differs_only_in_weather_and_keeps_its_grid_and_lag_indices() -> None:
    """The expected-input table has the same NaN grid, and the two lag indices are unchanged."""
    ens, weather, history, _ = cheat_inputs()
    rows, _ = cheat.cheat_frame(
        settings=SETTINGS,
        frame=ens,
        weather=weather,
        history=history,
        month=MONTH,
        allow_post_origin_weather=True,
    )
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    standardiser = {
        name: (
            float(ens.select(pl.col(name).mean()).item()),
            float(ens.select(pl.col(name).std()).item()) or 1.0,
        )
        for name in layout.expected
    }
    normal, start = expected_table(
        rows=ens, layout=layout, standardiser=standardiser, settings=SETTINGS
    )
    cheated, cheat_start = expected_table(
        rows=rows, layout=layout, standardiser=standardiser, settings=SETTINGS
    )
    assert start == cheat_start
    assert np.array_equal(np.isnan(normal[:, :, 0]), np.isnan(cheated[:, :, 0]))
    assert np.isnan(normal[:, :, 0]).any()  # the ENS-missing hour is a hole in both
    weather_positions = [
        i
        for i, name in enumerate(layout.expected)
        if name in rows.columns and not rows[name].equals(ens[name])
    ]
    other = [i for i in range(len(layout.expected)) if i not in weather_positions]
    assert weather_positions
    assert np.array_equal(normal[:, :, other], cheated[:, :, other], equal_nan=True)
    for lag in ("day", "week"):
        normal_index = lag_index(
            frame=ens, lag=lag, table=normal, table_start=start, settings=SETTINGS
        )
        cheat_index = lag_index(
            frame=rows, lag=lag, table=cheated, table_start=start, settings=SETTINGS
        )
        assert np.array_equal(normal_index, cheat_index)
        assert (normal_index == -1).any()


def test_a_substituted_gap_or_a_partly_null_ens_row_raises() -> None:
    """A weather gap where ENS exists, or some ENS columns null, would move the lag indices."""
    ens, weather, history, _ = cheat_inputs()
    kwargs = {"settings": SETTINGS, "month": MONTH, "allow_post_origin_weather": True}
    gap = weather.filter(pl.col("time") != datetime(2021, 3, 12, 7))
    with pytest.raises(ValueError, match="no ERA5 or CAMS value"):
        cheat.cheat_frame(frame=ens, weather=gap, history=history, **kwargs)
    partly = ens.with_columns(
        pl.when(pl.col("time") == datetime(2021, 3, 12, 8))
        .then(None)
        .otherwise(pl.col(cheat.SHORT_WAVE))
        .alias(cheat.SHORT_WAVE)
    )
    with pytest.raises(ValueError, match="some but not all"):
        cheat.cheat_frame(frame=partly, weather=weather, history=history, **kwargs)
    with pytest.raises(PermissionError):
        cheat.cheat_frame(
            settings=SETTINGS, frame=ens, weather=weather, history=history, month=MONTH
        )


def test_the_cheat_history_is_the_step_0_history_of_the_days_in_the_rows() -> None:
    """`cheat_history` returns the 11 history columns for every hour of every day in the rows."""
    ens, _weather, history, _ = cheat_inputs()
    names = history_column_names(settings=COUNTRY)
    assert len(names) == 11
    assert set(names) <= set(history.columns)
    days = ens["local_date"].n_unique()
    assert history.height >= (days - 1) * 24 * len(SERIES)


# --- The time log and the stop lines -------------------------------------------------------------


def test_cheat_chains_are_logged_and_the_stop_lines_count_across_restarts(tmp_path: Path) -> None:
    """The stage's logged hours persist across restarts, and every phase counts toward 42."""
    assert cheat.cheat_stop_reason(root=tmp_path, key="a") is None
    start = datetime(2026, 12, 20)
    for index in range(2):
        cheat.log_cheat_chain(
            root=tmp_path,
            key="a",
            arm="k1-cheat",
            month="2025-02",
            seed=index,
            device="cuda",
            start=start,
            end=start.replace(hour=1),
            exit_code=0,
        )
    reason = cheat.cheat_stop_reason(root=tmp_path, key="a")
    assert reason is not None
    assert "stop line 1.6" in reason
    assert cheat.cheat_stop_reason(root=tmp_path, key="b-k1") is None  # another phase
    entries = [
        json.loads(line) for line in (tmp_path / "logs" / "time_log.jsonl").read_text().splitlines()
    ]
    assert {entry["phase"] for entry in entries} == {"cheat-a"}
    other = tmp_path / "other"
    cheat.log_cheat_chain(
        root=other,
        key="b-k1p",
        arm="k1-p-cheat-b",
        month="2025-02",
        seed=0,
        device="cuda",
        start=start,
        end=start.replace(hour=0, minute=30),
        exit_code=1,
    )
    # a chain on the CPU does not count, as in the launcher
    cheat.log_cheat_chain(
        root=other,
        key="b-k1p",
        arm="x",
        month="2025-02",
        seed=1,
        device="cpu",
        start=start,
        end=start.replace(hour=23),
        exit_code=0,
    )
    assert cheat.cheat_stop_reason(root=other, key="b-k1p") is None


def test_the_part_line_counts_the_cheat_hours_with_every_other_phase(tmp_path: Path) -> None:
    """Forty-two logged hours in other phases stop a cheat stage, and the launcher counts cheat."""
    import e00799_launch

    log = tmp_path / "logs"
    log.mkdir()
    line = {
        "phase": "D1b",
        "arm": "k1",
        "month": "2025-02",
        "seed": 0,
        "device": "cuda",
        "start": "2026-12-20T00:00:00",
        "end": "2026-12-22T18:00:00",
        "seconds": 42 * 3600.0,
        "exit_code": 0,
    }
    (log / "time_log.jsonl").write_text(json.dumps(line) + "\n")
    assert "part's stop line" in str(cheat.cheat_stop_reason(root=tmp_path, key="b-k1"))
    clean = tmp_path / "clean"
    cheat.log_cheat_chain(
        root=clean,
        key="a",
        arm="k1-cheat",
        month="2025-02",
        seed=0,
        device="cuda",
        start=datetime(2026, 12, 20),
        end=datetime(2026, 12, 20, 1),
        exit_code=0,
    )
    assert e00799_launch.logged_gpu_hours(log_path=clean / "logs" / "time_log.jsonl") == 1.0
