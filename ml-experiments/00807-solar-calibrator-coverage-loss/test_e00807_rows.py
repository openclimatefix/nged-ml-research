"""Tests of experiment 807's row building helpers on constructed rows."""

from datetime import UTC, date, datetime, timedelta

import e00807_common as paths
import e00807_rows as rows_module
import numpy as np
import polars as pl
import pytest


def make_rows(
    *, days: int = 150, first_month: date = date(2025, 5, 1), cloud_from: int = 40
) -> pl.DataFrame:
    """Return constructed rows: one farm, one 00 UTC run a day, three half-hours per run."""
    start = datetime(first_month.year, first_month.month, 1, tzinfo=UTC)
    records = []
    for d in range(days):
        run = start + timedelta(days=d)
        has = d >= cloud_from
        for lead in (12.0, 12.5, 13.0):
            time = run + timedelta(hours=lead)
            records.append(
                {
                    "time_series_id": 1,
                    "init_time": run,
                    "time": time,
                    "lead_hours": lead,
                    "month_start": date(run.year, run.month, 1),
                    "actual": 0.0 if d % 10 == 0 else 0.3,
                    "elevation_deg": 20.0,
                    "has_tcc": 1.0 if has else 0.0,
                    "tcc_mean": 50.0 + d if has else None,
                    "tcc_sd": 5.0 if has else None,
                }
            )
    return pl.DataFrame(records, infer_schema_length=None).with_columns(
        pl.col("time_series_id").cast(pl.Int8),
        pl.col("tcc_mean").cast(pl.Float64),
        pl.col("tcc_sd").cast(pl.Float64),
    )


def test_column_counts() -> None:
    """21 inputs, 24 with cloud, 19 without the month inputs."""
    assert len(rows_module.columns_for(use_month=True, cloud=False)) == 21
    assert len(rows_module.columns_for(use_month=True, cloud=True)) == 24
    assert len(rows_module.columns_for(use_month=False, cloud=False)) == 19
    assert rows_module.columns_for(use_month=True, cloud=True)[-3:] == [
        "tcc_mean",
        "tcc_sd",
        "has_tcc",
    ]


def test_split_fold_has_no_look_ahead() -> None:
    """Training and stopping rows end a day before the refit; test rows are the month's runs."""
    rows = make_rows()
    fold = date(2025, 9, 1)
    train, stop, test = rows_module.split_fold(rows=rows, fold_month=fold)
    refit = paths.month_start(month=fold)
    last_valid = refit - timedelta(days=1)
    stop_start = last_valid - timedelta(days=61)
    assert train.select(pl.col("time").max()).item() < stop_start
    assert stop.select(pl.col("time").min()).item() >= stop_start
    assert stop.select(pl.col("time").max()).item() < last_valid
    assert train.select(pl.col("init_time").max()).item() < refit
    assert (test["month_start"] == fold).all()
    assert test.height > 0


def test_recent_weights() -> None:
    """Weights have mean 1 and fall with age; the effective size is below the row count."""
    rows = make_rows()
    train, _, _ = rows_module.split_fold(rows=rows, fold_month=date(2025, 9, 1))
    weights, ess = rows_module.recent_weights(train=train, fold_month=date(2025, 9, 1))
    assert weights.mean() == pytest.approx(1.0)
    order = np.argsort(train["time"].to_numpy())
    assert weights[order[-1]] > weights[order[0]]
    assert 0.0 < ess < train.height
    assert weights[order[0]] < weights[order[-1]]


def test_drop_zero_rows() -> None:
    """Exact-zero rows are removed and counted."""
    rows = make_rows()
    kept, removed = rows_module.drop_zero_rows(frame=rows)
    assert removed == int((rows["actual"] == 0.0).sum())
    assert (kept["actual"] != 0.0).all()
    assert kept.height + removed == rows.height


def test_cloud_run_days_and_tc() -> None:
    """The cloud run-day count of a fold's fitting rows decides Tc at 100 run-days."""
    rows = make_rows(days=150)
    train, _, _ = rows_module.split_fold(rows=rows, fold_month=date(2025, 9, 1))
    days = rows_module.cloud_run_days(fitting_rows=train)
    assert days == train.filter(pl.col("has_tcc") == 1.0)["init_time"].n_unique()
    table = rows_module.tc_months(rows=rows, folds=(date(2025, 9, 1),))
    assert table["2025-09"]["in_tc"] == (days >= 100)


def test_permute_cloud() -> None:
    """Each cloud-present run-day reads another run-day's cloud; farm, lead, and flag are kept."""
    rows = make_rows(days=30, cloud_from=10)
    out, info = rows_module.permute_cloud(frame=rows, seed=3)
    present = rows.filter(pl.col("has_tcc") == 1.0)
    moved = out.filter(pl.col("has_tcc") == 1.0)
    assert info["permuted"] == 1.0
    assert (moved["tcc_mean"] != present["tcc_mean"]).all()
    assert set(moved["tcc_mean"].to_list()) <= set(present["tcc_mean"].to_list())
    assert (out["has_tcc"] == rows["has_tcc"]).all()
    assert (
        out.filter(pl.col("has_tcc") == 0.0)["tcc_mean"].null_count()
        == rows.filter(pl.col("has_tcc") == 0.0).height
    )
    again, _ = rows_module.permute_cloud(frame=rows, seed=3)
    assert again["tcc_mean"].to_list() == out["tcc_mean"].to_list()


def report_dict(report: dict[str, object], key: str) -> dict[str, float]:
    """Return one dictionary entry of the zero report."""
    value = report[key]
    assert isinstance(value, dict)
    return value


def report_list(report: dict[str, object], key: str) -> list[object]:
    """Return one list entry of the zero report."""
    value = report[key]
    assert isinstance(value, list)
    return value


def test_zero_report() -> None:
    """Counts of zero rows by month, by farm rank, and by farm-day share."""
    rows = make_rows()
    report = rows_module.zero_report(rows=rows)
    assert report_dict(report, "by_farm_rank")["rank_1"] == pytest.approx(
        float(
            rows.unique(subset=["time_series_id", "time"])
            .select((pl.col("actual") == 0.0).mean())
            .item()
        )
    )
    assert len(report_list(report, "by_month")) >= 4
    assert report_dict(report, "by_farm_day")["farm_days_with_80_percent_zeros"] > 0


def test_night_rule_serves_zero_quantiles() -> None:
    """Rows with the sun at or below the horizon get zero quantiles; day rows keep theirs."""
    table = pl.DataFrame(
        {"mean_mw": [3.0, 3.0, 3.0], **{q: [2.0, 2.0, 2.0] for q in paths.QUANTILES}}
    )
    out = rows_module.zero_at_night(table=table, elevation=pl.Series([-5.0, 0.0, 0.01]))
    for q in (*paths.QUANTILES, "mean_mw"):
        assert out[q].to_list()[:2] == [0.0, 0.0]
    assert out["q50"].to_list()[2] == 2.0
    assert out["mean_mw"].to_list()[2] == 3.0


def test_v_clean_keeps_low_sun_zeros() -> None:
    """V-clean drops exact-zero rows only where the sun is at least 5 degrees up."""
    frame = pl.DataFrame({"actual": [0.0, 0.0, 0.0, 0.2], "elevation_deg": [2.0, 4.9, 5.0, 30.0]})
    kept, removed = rows_module.drop_zero_rows(frame=frame)
    assert removed == 1
    assert kept["elevation_deg"].to_list() == [2.0, 4.9, 30.0]
    assert rows_module.zero_mask(rows=frame).tolist() == [False, False, True, False]


def test_r0_constants() -> None:
    """R0 is every row with the sun above the horizon; R5 is 806's 5-degree set."""
    assert paths.MIN_ELEVATION_DEG == 0.0
    assert paths.R5_ELEVATION_DEG == 5.0
    assert paths.V_CLEAN_MIN_ELEVATION_DEG == 5.0
