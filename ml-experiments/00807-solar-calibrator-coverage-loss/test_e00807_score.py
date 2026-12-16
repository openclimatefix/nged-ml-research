"""Tests of experiment 807's verdict code, selection rule, and CPU projection."""

from datetime import UTC, date, datetime, timedelta

import e00807_common as paths
import e00807_score as score
import polars as pl
import pytest

pytest.importorskip("torch")  # e00807_checks imports torch; CI has none

import e00807_checks as checks


@pytest.mark.parametrize(("name", "inputs", "expected"), checks.verdict_cases())
def test_candidate_rows(name: str, inputs: dict, expected: str) -> None:
    """Each constructed case reaches the row the plan registers."""
    assert score.candidate_row(inp=inputs)["row"] == expected, name


def test_decide_invalid_and_control_failure() -> None:
    """Rows a and b take priority over any candidate's row."""
    inputs = {"Vcov": checks.verdict_input()}
    assert score.decide(inputs=inputs, controls_ok=True, invalid=True)["row"] == "a"
    assert score.decide(inputs=inputs, controls_ok=False, invalid=False)["row"] == "b"
    assert score.decide(inputs=inputs, controls_ok=True, invalid=False)["row"] == "d"


def test_decide_picks_best_row_and_claim() -> None:
    """The best candidate has the best row, and a failed Vcov beside a passing arm gives a claim."""
    inputs = {
        "Vcov": checks.verdict_input(inside90=96.0, inside90_nm=96.0),
        "Vrecent": checks.verdict_input(inside90=91.0, crps_point=7.2),
    }
    out = score.decide(inputs=inputs, controls_ok=True, invalid=False)
    assert out["best_candidate"] == "Vrecent"
    assert "Vrecent" in out["cause_claim"]


def test_cloud_verdict() -> None:
    """Supported, small gain, refuted, and inconclusive follow the 99.4% interval and the margin."""
    placebo = 7.0
    margin = paths.MARGIN_SHARE * placebo
    supported = score.cloud_verdict(
        contrast={"point": -0.2, "interval": [-0.3, -0.1]}, crps_placebo=placebo, months_scored=3
    )
    assert supported["verdict"] == "supported"
    small = score.cloud_verdict(
        contrast={"point": -margin / 2, "interval": [-margin, -0.001]},
        crps_placebo=placebo,
        months_scored=3,
    )
    assert small["verdict"] == "small gain"
    refuted = score.cloud_verdict(
        contrast={"point": 0.2, "interval": [margin + 0.01, 0.3]},
        crps_placebo=placebo,
        months_scored=3,
    )
    assert refuted["verdict"] == "refuted"
    unclear = score.cloud_verdict(
        contrast={"point": 0.0, "interval": [-0.1, 0.1]}, crps_placebo=placebo, months_scored=3
    )
    assert unclear["verdict"] == "inconclusive"
    assert (
        score.cloud_verdict(contrast={}, crps_placebo=placebo, months_scored=0)["verdict"]
        == "inconclusive"
    )


def test_select_rule() -> None:
    """The form nearest 90% among eligible forms wins; with none eligible the lowest CRPS wins."""
    table = {
        "F1a": {"crps_minus_cmed": 0.01, "inside90_mean_clamps": 88.0, "crps": 7.1},
        "F2": {"crps_minus_cmed": 0.04, "inside90_mean_clamps": 90.5, "crps": 7.2},
        "F3": {"crps_minus_cmed": 0.20, "inside90_mean_clamps": 90.0, "crps": 7.4},
    }
    out = score.select_rule(table=table)
    assert out["form"] == "F2"
    assert out["eligible"] == ["F1a", "F2"]
    none = score.select_rule(table={f: {**v, "crps_minus_cmed": 1.0} for f, v in table.items()})
    assert none["no_form_eligible"]
    assert none["form"] == "F1a"


def test_project_cpu_hours() -> None:
    """Projection scales the logged seconds per fit to the planned fit count."""
    out = checks.project_cpu_hours(
        jobs=[("fit Cmed 2025-09", 3600.0)], other_seconds=0.0, fits_total=10
    )
    done = paths.ARMS["Cmed"].seeds
    assert out["fits_done"] == float(done)
    assert out["seconds_per_fit"] == pytest.approx(3600.0 / done)
    assert out["projected_cpu_process_hours"] == pytest.approx(10 * 3600.0 / done / 3600.0)


def reference_rows(*, n: int) -> tuple[pl.DataFrame, datetime]:
    """Return n constructed R0 rows of one month and the month's refit."""
    refit = datetime(2025, 9, 1, tzinfo=UTC)
    rows = pl.DataFrame(
        {
            "time_series_id": pl.Series([1] * n, dtype=pl.Int8),
            "init_time": [refit] * n,
            "time": [refit + timedelta(minutes=30 * i) for i in range(n)],
            "month_start": [date(2025, 9, 1)] * n,
            "elevation_deg": [2.0 if i % 2 else 20.0 for i in range(n)],
        }
    )
    return rows, refit


def test_reference_missing_and_completion() -> None:
    """A reference lacking at most 0.1% of R0 loses those rows; one lacking more raises."""
    rows, refit = reference_rows(n=3000)
    month = date(2025, 9, 1)
    keys = rows.select(*paths.KEYS)
    full = {"E0": {refit: keys}, "A2": {refit: keys}}
    assert (
        score.reference_missing(rows=rows, tables=full, months=[month])["E0"]["2025-09"][
            "r0_share_lacking"
        ]
        == 0.0
    )
    kept, report = score.complete_references(rows=rows, tables=dict(full), months=[month])
    assert kept.height == rows.height
    assert report["dropped_rows"] == 0
    one_short = {"E0": {refit: keys.head(2999)}, "A2": {refit: keys}}
    kept, report = score.complete_references(rows=rows, tables=one_short, months=[month])
    assert kept.height == 2999
    assert report["dropped_rows"] == 1
    many_short = {"E0": {refit: keys.head(2900)}}
    with pytest.raises(ValueError, match="lacks"):
        score.complete_references(rows=rows, tables=many_short, months=[month])


def test_reference_count_check() -> None:
    """The Step 1 count check fails a reference that lacks more than 0.1% of R0 in a month."""
    rows, refit = reference_rows(n=3000)
    keys = rows.select(*paths.KEYS)
    tables = {"E0": {refit: keys}, "A2": {refit: keys.head(2000)}, "A2S": {refit: keys}}
    check = score.reference_count_check(rows=rows, tables=tables)
    assert check["e0_passed"]
    assert not check["passed"]
    assert check["months_over_limit"]["A2"] == ["2025-09"]
    low = check["counts"]["E0"]["2025-09"]
    assert low["r0_rows_below_5_degrees"] == 1500.0
    assert low["rows_below_5_degrees_present"] == 1500.0


def test_smoke_loads_only_the_validation_month() -> None:
    """The step check reads only the Y months that were loaded, as in a one-month smoke run."""
    months = [date(2026, 2, 1)]
    assert score.loaded_y_months(months=months) == (date(2026, 2, 1),)
    refit = datetime(2026, 2, 1, tzinfo=UTC)
    n = 8
    rows = pl.DataFrame(
        {
            "time_series_id": pl.Series([1] * n, dtype=pl.Int8),
            "init_time": [refit] * n,
            "time": [refit + timedelta(hours=34.5 + 0.5 * i) for i in range(n)],
            "month_start": [date(2026, 2, 1)] * n,
            "cap_mw": [10.0] * n,
            "lead_hours": [34.5 + 0.5 * i for i in range(n)],
        }
    )
    table = rows.select(*paths.KEYS).with_columns(
        q05=pl.Series([1.0, 1.1, 1.0, 1.2, 1.0, 1.1, 1.0, 1.2]),
        q95=pl.Series([3.0, 3.2, 3.1, 3.0, 3.3, 3.0, 3.1, 3.2]),
    )
    tables = {arm: {refit: table} for arm in ("A2", "A2S", "E0", "Cmed")}
    out = score.step_checks(
        rows=rows,
        tables=tables,
        months=score.loaded_y_months(months=months),
        arms=("Cmed",),
    )
    assert out["Cmed"]["p99_ratio_to_A2"] == pytest.approx(1.0)
