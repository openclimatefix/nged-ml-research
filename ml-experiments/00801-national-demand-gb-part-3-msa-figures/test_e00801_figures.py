# ruff: noqa: D103, DTZ001, E402 - a test's name documents it; the frames hold naive UTC times;
# sys.path is set before the first import of an experiment's script
"""Tests of the pure helpers of experiment 801's figure script, on tiny synthetic frames.

The tests read no data file, need no `torch`, and draw no chart except the key, which they build
but do not render.
"""

import importlib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

NETWORK_DIR = next(Path(__file__).resolve().parents[1].glob("00801-*-network"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(NETWORK_DIR))
importlib.import_module("e00801_paths").add_to_sys_path()

import e00801_figures as figures


def daily_frame(*, first: date, days: int, temperature: float = 10.0) -> pl.DataFrame:
    """Return a daily table of `days` days, with a temperature that rises by 1 each day."""
    return pl.DataFrame(
        {
            "local_date": [first + timedelta(days=i) for i in range(days)],
            "temperature_c": [temperature + i for i in range(days)],
            "ssrd_w_m2": [100.0 * i for i in range(days)],
            "public_holiday": [False] * days,
            "mae_mw": [float(i) for i in range(days)],
            "hours": [24] * days,
        }
    )


def test_with_local_time_moves_a_summer_hour_forward() -> None:
    frame = pl.DataFrame(
        {"time": [datetime(2025, 7, 1, 23)], "local_date": [date(2025, 7, 2)]}
    ).with_columns(pl.col("time").cast(pl.Datetime("us")))
    out = figures.with_local_time(frame=frame)
    assert out["local_time"][0] == datetime(2025, 7, 2, 0)
    assert out["day_hour"][0] == 0.0


def test_with_forecast_is_actual_minus_error() -> None:
    frame = pl.DataFrame({"actual_mw": [100.0], "error": [-5.0]})
    assert figures.with_forecast(frame=frame)["forecast_mw"][0] == 105.0


def test_pick_week_takes_the_coldest_full_week_in_the_months() -> None:
    # 2025-01-06 is a Monday. Temperatures rise over time, so the first full week is coldest.
    daily = daily_frame(first=date(2025, 1, 1), days=28)
    assert figures.pick_week(daily=daily, months=(1,), column="temperature_c", largest=False) == (
        date(2025, 1, 6)
    )
    assert figures.pick_week(daily=daily, months=(1,), column="temperature_c", largest=True) == (
        date(2025, 1, 20)
    )


def test_pick_week_skips_the_christmas_period_and_other_months() -> None:
    daily = daily_frame(first=date(2024, 12, 16), days=21)
    # Weeks from 16 Dec, 23 Dec (holds 24 December), and 30 Dec (holds 1 January and 31 December).
    assert figures.pick_week(
        daily=daily, months=(12, 1), column="temperature_c", largest=False
    ) == date(2024, 12, 16)
    assert (
        figures.pick_week(daily=daily, months=(7,), column="temperature_c", largest=False) is None
    )


def test_pick_week_needs_seven_days() -> None:
    daily = daily_frame(first=date(2025, 1, 6), days=6)
    assert figures.pick_week(daily=daily, months=(1,), column="temperature_c", largest=True) is None


def test_closest_to_median_takes_the_middle_day_and_the_earlier_of_a_tie() -> None:
    frame = daily_frame(first=date(2025, 1, 1), days=5)
    assert figures.closest_to_median(candidates=frame, column="temperature_c") == date(2025, 1, 3)
    pair = daily_frame(first=date(2025, 1, 1), days=2)
    assert figures.closest_to_median(candidates=pair, column="temperature_c") == date(2025, 1, 1)
    assert figures.closest_to_median(candidates=frame.head(0), column="temperature_c") is None


def test_pick_days_finds_each_kind_of_day() -> None:
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(400)]
    daily = pl.DataFrame(
        {
            "local_date": days,
            "temperature_c": [float((i * 7) % 23) - 5.0 for i in range(400)],
            "ssrd_w_m2": [float((i * 13) % 300) for i in range(400)],
            "public_holiday": [False] * 400,
            "mae_mw": [float((i * 11) % 97) for i in range(400)],
            "hours": [24] * 400,
        }
    )
    types = [
        figures.DAY_TYPE_CHRISTMAS
        if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 1)
        else (figures.DAY_TYPE_BANK_HOLIDAY if d == date(2025, 5, 5) else d.weekday())
        for d in days
    ]
    day_types = pl.DataFrame({"local_date": days, "day_type": types})
    picks = figures.pick_days(daily=daily, day_types=day_types)
    assert list(picks) == [
        "Winter weekday",
        "Bank holiday",
        "Christmas-period day",
        "Summer Sunday",
        "Coldest day of the window",
        "Day with M's largest error",
    ]
    assert picks["Bank holiday"] == date(2025, 5, 5)
    assert picks["Christmas-period day"].month == 12
    assert picks["Summer Sunday"].weekday() == 6
    assert picks["Summer Sunday"].month in {6, 7, 8}
    assert picks["Winter weekday"].weekday() in {1, 2, 3}
    coldest = daily.sort("temperature_c", "local_date")["local_date"][0]
    assert picks["Coldest day of the window"] == coldest


def test_complete_months_needs_every_seed_of_every_system() -> None:
    rows = []
    for system, month, seed in [
        ("m", "2025-01", 0),
        ("m", "2025-01", 1),
        ("q", "2025-01", 0),
        ("q", "2025-01", 1),
        ("m", "2025-02", 0),
        ("m", "2025-02", 1),
        ("q", "2025-02", 0),
    ]:
        rows.append({"system": system, "month": month, "seed": seed})
    losses = pl.DataFrame(rows)
    assert figures.complete_months(losses=losses, systems=["m", "q"], n_seeds=2) == ["2025-01"]


def test_monthly_difference_pairs_seeds_and_applies_the_factor() -> None:
    times = [datetime(2025, 1, 1, h) for h in range(3)]
    records = []
    for seed in (0, 1):
        for t in times:
            records.append(
                {"system": "m", "seed": seed, "time": t, "month": "2025-01", "ae": 110.0 + seed}
            )
            records.append(
                {"system": "k1", "seed": seed, "time": t, "month": "2025-01", "ae": 100.0 + seed}
            )
    losses = pl.DataFrame(records).with_columns(pl.col("time").cast(pl.Datetime("us")))
    plain = figures.monthly_difference(
        losses=losses, treatment="m", reference="k1", factor=1.0, n_seeds=2
    )
    assert plain["difference_mw"].to_list() == [10.0]
    c1 = figures.monthly_difference(
        losses=losses, treatment="m", reference="k1", factor=0.98, n_seeds=2
    )
    expected = 0.5 * ((110.0 - 98.0) + (111.0 - 0.98 * 101.0))
    assert c1["difference_mw"][0] == pytest.approx(expected)
    missing = figures.monthly_difference(
        losses=losses, treatment="m", reference="q", factor=1.0, n_seeds=2
    )
    assert missing.is_empty()


def test_coverage_table_counts_actuals_at_or_below_each_quantile() -> None:
    columns = {name: [float(i)] * 4 for i, name in enumerate(figures.QUANTILE_COLUMNS)}
    frame = pl.DataFrame(
        {"system": ["m"] * 4, "seed": [0] * 4, "actual_mw": [0.0, 5.0, 5.0, 20.0], **columns}
    )
    table = figures.coverage_table(rows=frame, systems=["m"])
    by_level = dict(zip(table["level"].to_list(), table["coverage"].to_list(), strict=True))
    assert by_level[0.01] == 0.25
    assert by_level[0.5] == 0.75
    assert by_level[0.99] == 0.75
    deviation = table.filter(pl.col("level") == 0.5)["deviation_pp"][0]
    assert deviation == pytest.approx(25.0)


def test_readout_by_group_weights_sum_to_one_over_the_rows() -> None:
    rng = np.random.default_rng(0)
    alpha = rng.random((6, 14, 25)).astype(np.float32)
    alpha /= alpha.sum(axis=1, keepdims=True)
    exists = np.ones((6, 25), dtype=bool)
    exists[:, 24] = False
    day_type = np.array([1, 2, 3, 6, 7, 9])
    out = figures.readout_by_group(alpha=alpha, exists=exists, day_type=day_type)
    groups = out["group"].unique().to_list()
    assert "Monday" not in groups
    for group in groups:
        own = out.filter(pl.col("group") == group)
        assert own.height == 14
        assert own["weight"].sum() == pytest.approx(1.0, abs=1e-5)
    assert out.filter(pl.col("group") == "Tuesday to Friday")["days"][0] == 3


def test_attention_records_skip_missing_hours_and_label_rows() -> None:
    block = np.arange(25 * 15, dtype=np.float32).reshape(25, 15)
    exists = np.ones(25, dtype=bool)
    exists[24] = False
    ages = np.array([1, 2, -1, *range(4, 15)])
    types = np.array([0] * 14)
    out = figures.attention_records(
        block=block, ages=ages, hist_types=types, exists=exists, top="target day"
    )
    assert out.height == 24 * 15
    labels = out.sort("order").unique("order", maintain_order=True)["row"].to_list()
    assert labels[0] == "target day"
    assert labels[1] == "1 d before (Mon)"
    assert labels[3] == "row 3: absent"
    assert out.filter((pl.col("hour") == 2) & (pl.col("order") == 3))["weight"][0] == 2 * 15 + 3


def test_visibility_table_gives_shares_that_sum_to_100() -> None:
    report = {
        "first_fully_visible_row": {"recent": {"gb": {"2": 9, "0": 1}, "gsp": {"6": 3, "8": 1}}}
    }
    table = figures.visibility_table(report=report)
    for group in table["group"].unique().to_list():
        assert table.filter(pl.col("group") == group)["share_pct"].sum() == pytest.approx(100.0)
    national = table.filter(pl.col("group").str.starts_with("Great Britain"))
    assert national.filter(pl.col("first_row") == 2)["share_pct"][0] == pytest.approx(90.0)


def test_mae_by_is_the_mean_of_the_seeds_maes() -> None:
    rows = pl.DataFrame(
        {
            "system": ["m"] * 4,
            "seed": [0, 0, 1, 1],
            "local_hour": [0, 0, 0, 0],
            "ae": [1.0, 3.0, 5.0, 7.0],
        }
    )
    out = figures.mae_by(rows=rows, systems=["m"], key="local_hour")
    assert out["mae_mw"].to_list() == [4.0]


def test_loss_records_flag_the_stored_epoch() -> None:
    losses = {
        "ens": {
            "best_epoch": 1,
            "log": [
                {"epoch": 0, "train_loss": 1.0, "val_nll": 0.9},
                {"epoch": 1, "train_loss": 0.8, "val_nll": 0.7},
            ],
        }
    }
    out = figures.loss_records(losses=losses, arm="m")
    assert out.height == 4
    kept = out.filter(pl.col("kept"))
    assert kept["epoch"].unique().to_list() == [1]
    assert sorted(kept["kind"].to_list()) == ["held-out", "training"]


def test_in_christmas_period_covers_both_ends() -> None:
    frame = pl.DataFrame(
        {"d": [date(2024, 12, 23), date(2024, 12, 24), date(2025, 1, 1), date(2025, 1, 2)]}
    )
    flags = frame.select(figures.in_christmas_period(day=pl.col("d")))["d"].to_list()
    assert flags == [False, True, True, False]


def test_key_chart_builds_one_layer_per_mark_and_label() -> None:
    key = figures.key_chart(
        rows=[
            [
                figures.Glyph(kind="line", label="a", with_point=True),
                figures.Glyph(kind="swatch", label="b", opacity=0.4),
                figures.Glyph(kind="dot", label="c", shape="diamond"),
            ]
        ]
    )
    # A line with a point has two marks, a swatch one, a dot one, and each entry has a label.
    assert len(key.layer) == 2 + 1 + 1 + 3


def test_numbers_keep_the_lines_that_are_printed(tmp_path: Path) -> None:
    numbers = figures.Numbers()
    numbers.say("one")
    numbers.say("two")
    numbers.save(path=tmp_path / "out" / "numbers.txt")
    assert (tmp_path / "out" / "numbers.txt").read_text() == "one\ntwo\n"
