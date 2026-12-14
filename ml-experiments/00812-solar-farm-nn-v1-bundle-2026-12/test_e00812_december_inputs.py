# ruff: noqa: E402
"""Tests of experiment 812's December input builder, on synthetic frames only (no data, no build).

The folders of the experiments the builder imports are put on `sys.path` here, and the output
folder is a scratch folder unless `E00812_DATA_DIR` is set.
"""

import atexit
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
FOLDERS = (
    "00666-one-year-backtest-of-simple-wind-and-solar-networks",
    "00742-solar-backtest-with-interpolated-cloudiness",
    "00743-solar-backtest-with-mean-preserving-spline-cloudiness",
    "00745-ens-interpolation-fast-path-for-shipping-models",
    "00792-solar-network-extra-ens-weather-inputs",
    "00808-solar-input-refresh-2026-12",
)
if "E00812_DATA_DIR" not in os.environ:
    _scratch = tempfile.mkdtemp(prefix="e00812-test-")
    os.environ["E00812_DATA_DIR"] = _scratch
    atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
for _folder in (*(EXPERIMENTS / f for f in FOLDERS), HERE):
    if str(_folder) not in sys.path and _folder.exists():
        sys.path.insert(0, str(_folder))
for _name, _value in (
    ("NGED_S3_BUCKET_URL", "https://example.com"),
    ("NGED_S3_BUCKET_ACCESS_KEY", "dummy"),
    ("NGED_S3_BUCKET_SECRET", "dummy"),
):
    os.environ.setdefault(_name, _value)

import e00812_common as paths
import e00812_december_inputs as dec
import polars as pl


def fail(*, message: str) -> None:
    """Raise a `ValueError` with `message`."""
    raise ValueError(message)


def day(year: int, month: int, number: int, hour: int = 0) -> datetime:
    """Return a UTC datetime."""
    return datetime(year, month, number, hour, tzinfo=UTC)


def overlap_table(*, actual: float | None = 0.5) -> pl.DataFrame:
    """Return a tiny table with every input column, two runs, and `actual`."""
    rows = []
    for init in (day(2026, 11, 28), day(2026, 11, 29)):
        for k in range(3):
            row: dict[str, object] = {
                "init_time": init,
                "time": init + timedelta(hours=12, minutes=30 * k),
                "actual": actual,
            }
            row |= {c: float(k) + 0.25 for c in dec.INPUT_COLUMNS}
            rows.append(row)
    return pl.DataFrame(rows).with_columns(pl.col("actual").cast(pl.Float64))


@pytest.mark.parametrize("module", list(dec.REQUIRED), ids=lambda m: m.__name__)
def test_imported_module_has_every_attribute_the_builder_takes(module: ModuleType) -> None:
    """Imported module has every attribute the builder takes."""
    for name in dec.REQUIRED[module]:
        assert hasattr(module, name), f"{module.__name__} lacks {name}"


def test_safe_output_refuses_another_experiments_folder() -> None:
    """Safe output refuses another experiments folder."""
    with pytest.raises(ValueError, match="refusing to write outside"):
        paths.safe_output(path=paths.EXPERIMENT_DIRS[808] / "ens_extended" / "A.parquet")
    with pytest.raises(ValueError, match="refusing to write outside"):
        dec.write_json(payload={}, path=paths.EXPERIMENT_DIRS[808] / "x.json")
    assert paths.safe_output(path=dec.OVERLAP_DIR)
    assert dec.ENS_EXTENDED_DIR.is_relative_to(paths.EXPERIMENT_DIRS[808])


def test_last_run_is_the_last_one_whose_first_half_hour_is_observed() -> None:
    """Last run is the last one whose first half hour is observed."""
    # Observed to 2026-12-13 23:30: the run of 12-13 starts observing at 12:00, which is observed.
    assert dec.last_run_with_observed_first_day(last_observed=day(2026, 12, 13, 23)) == day(
        2026, 12, 13
    )
    # Observed only to 11:30: the run of 12-13 has not reached its first valid half-hour.
    assert dec.last_run_with_observed_first_day(last_observed=day(2026, 12, 13, 11)) == day(
        2026, 12, 12
    )
    assert dec.last_run_with_observed_first_day(last_observed=day(2026, 12, 13, 12)) == day(
        2026, 12, 13
    )


def test_extend_sun_grid_moves_the_grid_the_builder_reads() -> None:
    """Extend sun grid moves the grid the builder reads."""
    original = dec.p792.GRID_END
    try:
        end = datetime(2026, 12, 30, tzinfo=UTC)
        dec.extend_sun_grid(end=end)
        grid = dec.builder.sun_grid(latitude=51.5, longitude=-1.0)
        assert grid["time"].max() == end - timedelta(minutes=30)
    finally:
        vars(dec.p792)["GRID_END"] = original


def test_overlap_gate_passes_on_equal_tables_with_equal_nans() -> None:
    """Overlap gate passes on equal tables with equal nans."""
    stored = overlap_table().with_columns(
        pl.when(pl.col("time").dt.minute() == 30)
        .then(float("nan"))
        .otherwise(pl.col("ghi_mean"))
        .alias("ghi_mean")
    )
    record = dec.compare_overlap(rebuilt=stored.clone(), stored=stored)
    assert record["passed"]
    assert record["max_abs_difference"] == 0.0
    assert record["matched_rows"] == record["stored_rows"] == 6


def test_overlap_gate_fails_on_a_difference_and_names_the_column() -> None:
    """Overlap gate fails on a difference and names the column."""
    stored = overlap_table()
    rebuilt = stored.with_columns(
        pl.when(pl.col("time") == day(2026, 11, 29, 12))
        .then(pl.col("temp_mean") + 1e-6)
        .otherwise(pl.col("temp_mean"))
        .alias("temp_mean")
    )
    record = dec.compare_overlap(rebuilt=rebuilt, stored=stored)
    assert not record["passed"]
    assert record["worst_column"] == "temp_mean"
    assert record["max_abs_difference"] == pytest.approx(1e-6)


def test_overlap_gate_fails_on_a_missing_row_and_on_a_nan_against_a_number() -> None:
    """Overlap gate fails on a missing row and on a nan against a number."""
    stored = overlap_table()
    assert not dec.compare_overlap(rebuilt=stored.head(5), stored=stored)["passed"]
    rebuilt = stored.with_columns(
        ghi_mean=pl.when(pl.col("time") == day(2026, 11, 28, 12))
        .then(float("nan"))
        .otherwise(pl.col("ghi_mean"))
    )
    record = dec.compare_overlap(rebuilt=rebuilt, stored=stored)
    assert not record["passed"]
    assert record["max_abs_difference"] == float("inf")


def test_overlap_gate_leaves_actual_out_of_the_gate_but_reports_it() -> None:
    """Overlap gate leaves actual out of the gate but reports it."""
    stored = overlap_table(actual=None)
    rebuilt = overlap_table(actual=0.7)
    record = dec.compare_overlap(rebuilt=rebuilt, stored=stored)
    assert record["passed"]
    assert record["actual_newly_observed_rows"] == 6
    both = dec.compare_overlap(rebuilt=overlap_table(actual=0.7), stored=overlap_table(actual=0.5))
    assert both["passed"]
    assert both["actual_max_abs_difference"] == pytest.approx(0.2)
    assert both["actual_rows_compared"] == 6


def december_table(*, last_run: int, bands: int = dec.DAY_BANDS) -> pl.DataFrame:
    """Return a tiny December table: one row per run and day band."""
    rows = [
        {
            "init_time": day(2026, 12, d),
            "time": day(2026, 12, d) + timedelta(hours=12 + 24 * (b - 1)),
            "day": b,
        }
        for d in range(1, last_run + 1)
        for b in range(1, bands + 1)
    ]
    return pl.DataFrame(rows)


def test_validate_december_accepts_a_full_set_of_runs() -> None:
    """Validate december accepts a full set of runs."""
    summary = dec.validate_december(
        table=december_table(last_run=5), last_init=day(2026, 12, 5), site="A"
    )
    assert summary["runs"] == 5
    assert summary["rows"] == 5 * dec.DAY_BANDS


def test_validate_december_raises_on_a_missing_run_short_bands_and_repeated_keys() -> None:
    """Validate december raises on a missing run short bands and repeated keys."""
    gap = december_table(last_run=5).filter(pl.col("init_time") != day(2026, 12, 3))
    with pytest.raises(ValueError, match="runs"):
        dec.validate_december(table=gap, last_init=day(2026, 12, 5), site="A")
    with pytest.raises(ValueError, match="runs"):
        dec.validate_december(
            table=december_table(last_run=4), last_init=day(2026, 12, 5), site="A"
        )
    with pytest.raises(ValueError, match="day bands"):
        dec.validate_december(
            table=december_table(last_run=5, bands=dec.DAY_BANDS - 1),
            last_init=day(2026, 12, 5),
            site="A",
        )
    repeated = pl.concat([december_table(last_run=5), december_table(last_run=5).head(1)])
    with pytest.raises(ValueError, match="repeats"):
        dec.validate_december(table=repeated, last_init=day(2026, 12, 5), site="A")


def test_time_log_and_failure_record_are_written_inside_the_data_folder() -> None:
    """Time log and failure record are written inside the data folder."""
    path = paths.DATA_DIR / "tests_dec" / "time_log.csv"
    path.unlink(missing_ok=True)
    dec.log_time(job="december inputs A", start=0.0, end=12.0, path=path)
    dec.log_time(job="december inputs B", start=20.0, end=21.0, status="failed", path=path)
    lines = path.read_text().splitlines()
    assert lines[0] == "job,device,start_utc,end_utc,seconds,status"
    assert lines[1].split(",")[1:] == [
        "CPU",
        "1970-01-01T00:00:00Z",
        "1970-01-01T00:00:12Z",
        "12.0",
        "ok",
    ]
    assert lines[2].endswith(",failed")
    try:
        fail(message="no weather for a half-hour")
    except ValueError as error:
        record_path = dec.write_failure_record(
            error=error,
            script="e00812_december_inputs.py",
            folder=paths.DATA_DIR / "tests_dec" / "f",
        )
    record = json.loads(record_path.read_text())
    assert "no weather for a half-hour" in record["message"]
    assert "Traceback" in record["traceback"]


def test_guarded_main_exits_with_3_and_lets_other_exit_codes_through() -> None:
    """Guarded main exits with 3 and lets other exit codes through."""

    def failing() -> None:
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(SystemExit) as failed:
        dec.guarded_main(main=failing)
    assert failed.value.code == paths.FAILURE_EXIT_CODE
    assert list(paths.FAILURE_DIR.glob("*.json"))

    def guard() -> None:
        raise SystemExit(paths.GPU_BUSY_EXIT_CODE)

    with pytest.raises(SystemExit) as busy:
        dec.guarded_main(main=guard)
    assert busy.value.code == 75


def test_parse_args() -> None:
    """Parse args."""
    args = dec.parse_args(argv=["--sites", "A", "--init-to", "2026-12-05", "--overlap-only"])
    assert args.sites == ["A"]
    assert args.init_to == "2026-12-05"
    assert args.overlap_only
