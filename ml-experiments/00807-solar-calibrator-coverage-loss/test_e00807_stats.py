"""Tests of experiment 807's statistics, contrasts, trailing rescaling, and tables."""

from datetime import UTC, datetime, timedelta

import e00807_common as paths
import e00807_stats as stats
import numpy as np
import polars as pl
import pytest


def table(*, levels: tuple[float, ...], value: float, rows: int = 4) -> pl.DataFrame:
    """Return a served table whose quantiles are `value` plus 1 MW per 0.1 of level."""
    t0 = datetime(2025, 9, 1, tzinfo=UTC)
    data = {
        "time_series_id": pl.Series([1] * rows, dtype=pl.Int8),
        "init_time": [t0] * rows,
        "time": [t0 + timedelta(hours=12 + i) for i in range(rows)],
        "new_mw": [10.0] * rows,
        "mean_mw": [value] * rows,
    }
    for level in levels:
        data[paths.level_name(level=level)] = [value + 10.0 * (level - 0.5)] * rows
    return pl.DataFrame(data)


def rows_for(*, actual: float) -> pl.DataFrame:
    """Return scored rows with the observed power as a fraction of a 12 MW capacity."""
    t = table(levels=(0.5,), value=5.0)
    return t.select(*paths.KEYS).with_columns(cap_mw=12.0, actual=actual)


def test_levels_of() -> None:
    """Quantile columns are found and the other columns are ignored."""
    assert stats.levels_of(columns=["new_mw", "q01", "q50", "mean_mw"]) == {"q01": 0.01, "q50": 0.5}


def test_statistics_on_three_level_sets() -> None:
    """CRPS is twice the mean pinball loss over the table's levels; crps7 uses 7 shared levels."""
    rows = rows_for(actual=5.0 / 12.0)
    for levels in (paths.LEVELS, paths.STORED_LEVELS):
        out = stats.arm_statistics(rows=rows, served=table(levels=levels, value=5.0))
        assert set(stats.STATS) <= set(out.columns)
        assert out["err"][0] == pytest.approx(0.0)
        assert out["inside90"][0] == 100.0
        assert out["crps7"][0] > 0.0
    wide = stats.arm_statistics(rows=rows, served=table(levels=paths.LEVELS, value=5.0))
    narrow = stats.arm_statistics(rows=rows, served=table(levels=paths.STORED_LEVELS, value=5.0))
    assert wide["crps7"][0] == pytest.approx(narrow["crps7"][0])
    own = np.mean(
        [
            max(v * (100 * 5.0 / 12 - 100 * (5.0 + 10 * (v - 0.5)) / 12), 0)
            + max((v - 1) * (100 * 5.0 / 12 - 100 * (5.0 + 10 * (v - 0.5)) / 12), 0)
            for v in paths.LEVELS
        ]
    )
    assert wide["crps"][0] == pytest.approx(2.0 * own)


def test_clips() -> None:
    """The three clips cap the band at 1.025 new_mw, new_mw, and the stored capacity."""
    t0 = datetime(2025, 9, 1, tzinfo=UTC)
    base = {
        "time_series_id": pl.Series([1], dtype=pl.Int8),
        "init_time": [t0],
        "time": [t0 + timedelta(hours=12)],
        "new_mw": [10.0],
        "mean_mw": [9.0],
    }
    served = pl.DataFrame({**base, **{q: [10.2] for q in paths.QUANTILES}})
    rows = pl.DataFrame({**{k: base[k] for k in paths.KEYS}, "cap_mw": [8.0], "actual": [1.0]})
    out = stats.arm_statistics(rows=rows, served=served)
    # The observation is 8 MW (100 points); q95 is capped at 10.2, 10.0, or 8.0 MW.
    assert out["inside90"][0] == 0.0
    assert out["inside90_nm"][0] == 0.0
    assert out["inside90_cap"][0] == 100.0


def test_inside90_under_the_clips() -> None:
    """A band holding the observation below every cap scores the same under every clip."""
    t = table(levels=paths.LEVELS, value=5.0)
    rows = rows_for(actual=5.0 / 12.0)
    out = stats.arm_statistics(rows=rows, served=t)
    assert out["inside90"][0] == out["inside90_nm"][0] == out["inside90_cap"][0] == 100.0
    above = stats.arm_statistics(rows=rows_for(actual=1.0), served=t)
    assert above["above99"][0] == 100.0
    assert above["inside90"][0] == 0.0


def test_split_names() -> None:
    """Low names are below the median and high names above it."""
    low, high = stats.split_names(names=paths.QUANTILES)
    assert low == ("q01", "q02", "q05", "q10", "q20", "q35")
    assert high == ("q65", "q80", "q90", "q95", "q98", "q99")


def test_trail_rescale_identity_and_median() -> None:
    """Factors of 1 return the table; any factors keep the median and the order."""
    t = table(levels=paths.LEVELS, value=5.0)
    init_day = t.select((pl.col("init_time").dt.epoch("s") // 86_400).cast(pl.Int64).alias("d"))[
        "d"
    ][0]
    for s_lo, s_hi in ((1.0, 1.0), (2.0, 0.5)):
        scales = pl.DataFrame(
            {
                "init_day": [init_day] * 14,
                "band": list(range(14)),
                "s_lo": [s_lo] * 14,
                "s_hi": [s_hi] * 14,
            },
            schema_overrides={"init_day": pl.Int64, "band": pl.Int64},
        )
        out = stats.trail_rescale(
            table=t, scales=scales, names=paths.QUANTILES, clip_factor=paths.CLIP_FACTOR
        )
        assert out["q50"].to_list() == t["q50"].to_list()
        values = out.select(list(paths.QUANTILES)).to_numpy()
        assert (np.diff(values, axis=1) >= 0.0).all()
        if s_lo == 1.0:
            assert np.allclose(values, t.select(list(paths.QUANTILES)).to_numpy())


def test_band_table() -> None:
    """The band table counts rows and scores each arm by sun-elevation band."""
    n = 8
    frame = pl.DataFrame(
        {
            "elevation_deg": [0.5, 4.0, 6.0, 10.0, 20.0, 25.0, 40.0, 60.0],
            "actual": [0.0, 0.1, 0.0, 0.2, 0.3, 0.3, 0.3, 0.3],
            "crps_A": [1.0] * n,
            "inside90_A": [100.0] * 4 + [0.0] * 4,
            "above99_A": [0.0] * n,
            "err_A": [0.5] * n,
        }
    )
    out = stats.band_table(rows=frame, arms=("A",))["A"]
    assert out["0-5"]["rows"] == 2.0
    assert out["0-5"]["share_zero"] == 50.0
    assert out["5-15"]["rows"] == 2.0
    assert out["5-15"]["inside90"] == 100.0
    assert out["15-30"]["inside90"] == 0.0
    assert out[">30"]["rows"] == 2.0
    assert out[">30"]["bias"] == 0.5


def test_missing_share() -> None:
    """The share of rows whose keys a stored table lacks."""
    rows = table(levels=(0.5,), value=5.0, rows=4)
    assert stats.missing_share(rows=rows, table=rows.head(3)) == 0.25
    assert stats.missing_share(rows=rows, table=rows) == 0.0


def test_clip_binding() -> None:
    """Rows at the 1.025 clip and rows above new_mw are counted."""
    frame = pl.DataFrame({"q50": [10.25, 10.1, 9.0], "new_mw": [10.0, 10.0, 10.0]})
    out = stats.clip_binding(table=frame)
    assert out == {"at_clip": 1, "above_new_mw": 2, "rows": 3}


def test_contrasts_on_constructed_months() -> None:
    """The contrast machinery runs on two constructed months with seed 807."""
    months = paths.Y_MONTHS[:2]
    rng = np.random.default_rng(1)
    pieces = []
    for m in months:
        n = 80
        piece = {"month_start": [m] * n, "block": list(np.arange(n) % 4)}
        for arm, shift in (("A", 0.0), ("B", 1.0)):
            for s in stats.STATS:
                piece[f"{s}_{arm}"] = list(shift + rng.standard_normal(n) * 0.1)
        pieces.append(pl.DataFrame(piece))
    rows = pl.concat(pieces)
    contrasts = stats.Contrasts807(rows=rows, arms=("A", "B"))
    out = stats.contrast(stats=contrasts, x="B", ref="A", months=months, level=99.4, stat="crps")
    assert out["point"] == pytest.approx(1.0, abs=0.1)
    low, high = out["interval"]
    assert low < out["point"] < high
    assert (
        stats.contrast(
            stats=contrasts, x="B", ref="A", months=paths.K_MONTHS, level=95.0, stat="crps"
        )
        == {}
    )
