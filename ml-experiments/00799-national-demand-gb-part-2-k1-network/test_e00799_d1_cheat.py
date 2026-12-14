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
    """Option A stops at 2.0, option B K1 at 1.5, option B K1-P at 3.5 GPU-process-hours."""
    assert cheat.STOP_LINES == {"a": 2.0, "b-k1": 1.5, "b-k1p": 3.5}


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
