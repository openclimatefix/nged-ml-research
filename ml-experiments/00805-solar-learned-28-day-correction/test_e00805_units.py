# ruff: noqa: D103, E402
"""Unit checks of experiment 805 that read no stored file."""

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
os.environ.setdefault("NGED_S3_BUCKET_URL", "https://example.com")
os.environ.setdefault("NGED_S3_BUCKET_ACCESS_KEY", "dummy")
os.environ.setdefault("NGED_S3_BUCKET_SECRET", "dummy")
EXPERIMENTS = Path(__file__).parents[1]
sys.path[:0] = [
    str(Path(__file__).parent),
    *(
        str(p)
        for p in EXPERIMENTS.glob("00*")
        if p.name.split("-")[0]
        in {"00666", "00742", "00743", "00744", "00745", "00775", "00782", "00788", "00791"}
        or p.name.startswith(("00792", "00795", "00796"))
    ),
]

from datetime import UTC, datetime, timedelta

import e00805_checks as checks
import e00805_common as paths
import e00805_features as features
import numpy as np
import polars as pl


def test_signs_and_every_verdict_branch() -> None:
    result = checks.check_signs()
    assert result["passed"], result["cases"]


def test_all_zero_weights_give_e0() -> None:
    result = checks.check_all_zero()
    assert result["passed"], result


def test_windows_match_a_brute_force_sum() -> None:
    result = checks.check_windows()
    assert result["passed"], result


def test_mid_month_fold_trains_on_no_later_row() -> None:
    result = checks.check_train_mask()
    assert result["passed"], result


def test_numpy_booleans_are_written_as_json_booleans() -> None:
    assert checks.json_default(np.bool_(False)) is False
    assert checks.json_default(np.float64(1.5)) == 1.5


def _synthetic_stored() -> pl.DataFrame:
    """Return stored-forecast rows of one farm: 70 daily runs, valid times 12 to 60 hours ahead."""
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    rows = []
    for day in range(70):
        init = start + timedelta(days=day)
        for half_hour in range(24, 120):
            time = init + timedelta(minutes=30 * half_hour)
            if 8 <= time.hour < 16:
                rows.append((init, time, (time - init).total_seconds() / 3600.0))
    frame = pl.DataFrame(rows, schema=["init_time", "time", "lead_hours"], orient="row")
    n = frame.height
    q50 = rng.uniform(0.2, 3.0, n)
    obs = np.clip(q50 * rng.uniform(0.6, 1.4, n), 0, None)
    cap = 5.0
    cells = features.cell_of(
        lead_hours=frame["lead_hours"].to_numpy(), hour=frame["time"].dt.hour().to_numpy()
    )
    return frame.with_columns(
        time_series_id=pl.lit(0, dtype=pl.Int8),
        cap_mw=pl.lit(cap),
        q50=pl.Series(q50),
        q05=pl.Series(q50 * 0.5),
        q95=pl.Series(q50 * 1.5),
        obs_mw=pl.Series(obs),
        cell=pl.Series(cells, dtype=pl.Int64),
    ).with_columns(
        err=(pl.col("obs_mw") - pl.col("q50")) / cap,
        width=(pl.col("q95") - pl.col("q05")) / cap,
        above=(pl.col("obs_mw") > pl.col("q95")).cast(pl.Float64),
        below=(pl.col("obs_mw") < pl.col("q05")).cast(pl.Float64),
    )


def test_brute_force_rebuild_equals_the_cumulative_sum_features() -> None:
    stored = _synthetic_stored()
    sums = features.per_time_sums(stored=stored)
    runs = stored["init_time"].unique().sort()
    got = features.farm_features(
        windows=features.Windows(series=sums), init=runs.dt.epoch("us").to_numpy(), cap_mw=5.0
    )
    compared = 0
    for index in (35, 50, 69):
        origin = runs[index] + timedelta(hours=paths.RUN_TO_ORIGIN_HOURS)
        rebuilt = checks.brute_window_features(farm=stored, origin=origin, cap_mw=5.0)
        for name in checks.BRUTE_FEATURES:
            assert abs(rebuilt[name] - got[name][index]) < checks.BRUTE_TOLERANCE, name
            compared += 1
        assert rebuilt["valid28"] == bool(got["valid28"][index])
    assert compared > 0
    assert bool(got["valid28"][50])
    assert (got["window_latest_run"] < runs.dt.epoch("us").to_numpy()).all()


def test_brute_force_and_builder_agree_on_an_empty_28_day_window() -> None:
    """A farm with a 49-day gap (as farm 23 has) leaves some runs with an empty 28-day window."""
    stored = _synthetic_stored()
    gap_start = datetime(2025, 1, 25, tzinfo=UTC)
    gap_end = gap_start + timedelta(days=49)
    gapped = stored.filter((pl.col("time") < gap_start) | (pl.col("time") >= gap_end))
    sums = features.per_time_sums(stored=gapped)
    runs = stored["init_time"].unique().sort()
    got = features.farm_features(
        windows=features.Windows(series=sums), init=runs.dt.epoch("us").to_numpy(), cap_mw=5.0
    )
    empty = [
        i
        for i, run in enumerate(runs)
        if gapped.filter(
            (pl.col("time") >= run + timedelta(hours=paths.RUN_TO_ORIGIN_HOURS - 28 * 24))
            & (pl.col("time") <= run + timedelta(hours=paths.RUN_TO_ORIGIN_HOURS - 24))
        ).height
        == 0
    ]
    assert empty, "the synthetic gap must leave at least one run with an empty window"
    for index in (empty[0], empty[-1], len(runs) - 1):
        origin = runs[index] + timedelta(hours=paths.RUN_TO_ORIGIN_HOURS)
        rebuilt = checks.brute_window_features(farm=gapped, origin=origin, cap_mw=5.0)
        assert rebuilt["valid28"] == bool(got["valid28"][index])
        for name in checks.BRUTE_FEATURES:
            assert abs(rebuilt[name] - got[name][index]) < checks.BRUTE_TOLERANCE, (index, name)
    assert not bool(got["valid28"][empty[0]])
