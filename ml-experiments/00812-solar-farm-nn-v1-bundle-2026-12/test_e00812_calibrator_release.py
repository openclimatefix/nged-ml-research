# ruff: noqa: E402, D103
"""Tests of experiment 812's calibrator wrapper, on synthetic frames only (no data, no fit).

Tests that import experiment 807's `torch` modules skip where `torch` is missing. The output folder
is a scratch folder unless `E00812_DATA_DIR` is set.
"""

import atexit
import importlib
import os
import shutil
import sys
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if "E00812_DATA_DIR" not in os.environ:
    _scratch = tempfile.mkdtemp(prefix="e00812-test-")
    os.environ["E00812_DATA_DIR"] = _scratch
    atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
for _name, _value in (
    ("NGED_S3_BUCKET_URL", "https://example.com"),
    ("NGED_S3_BUCKET_ACCESS_KEY", "dummy"),
    ("NGED_S3_BUCKET_SECRET", "dummy"),
):
    os.environ.setdefault(_name, _value)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e00812_calibrator_release as release
import e00812_common as common
import numpy as np
import polars as pl

needs_807 = pytest.mark.skipif(
    not release.PINNED_807_DIR.exists(), reason="experiment 807's pinned checkout is missing"
)
TORCH_MODULES = ("e00807_fit", "e00807_calibrator", "e00807_a2_predict")


def frame(*, rows: list[tuple[str, datetime, datetime]]) -> pl.DataFrame:
    """Return calibration-like rows from (origin month, valid time, run) triples."""
    return pl.DataFrame(
        {
            "month_start": [date.fromisoformat(f"{m}-01") for m, _, _ in rows],
            "time": [t for _, t, _ in rows],
            "init_time": [i for _, _, i in rows],
        },
        schema_overrides={
            "time": pl.Datetime("us", "UTC"),
            "init_time": pl.Datetime("us", "UTC"),
        },
    )


def test_safe_output_refuses_another_experiments_folder() -> None:
    other = common.EXPERIMENT_DIRS[807] / "seed_tables" / "x.parquet"
    with pytest.raises(ValueError, match="refusing to write outside"):
        common.safe_output(path=other)
    with pytest.raises(ValueError, match="refusing to write outside"):
        release.write_json(payload={"a": 1}, path=other.with_suffix(".json"))
    inside = common.safe_output(path=common.CALIBRATOR_DIR / "x.json")
    assert inside.is_relative_to(common.DATA_DIR.resolve())


def test_write_json_writes_inside_the_experiment_folder() -> None:
    target = common.CALIBRATOR_DIR / "test_write.json"
    release.write_json(payload={"a": 1}, path=target)
    assert target.read_text().startswith("{")


def test_assert_no_december_accepts_november_rows_and_empty_splits() -> None:
    nov = datetime(2026, 11, 29, 23, 30, tzinfo=UTC)
    rows = frame(rows=[("2026-11", nov, datetime(2026, 11, 27, tzinfo=UTC))])
    last = release.assert_no_december(frames={"train": rows, "stop": rows.head(0)})
    assert last["train_last_valid_time"].startswith("2026-11-29")
    assert last["stop_last_valid_time"] == "none"


@pytest.mark.parametrize(
    ("valid", "run"),
    [
        (datetime(2026, 11, 30, tzinfo=UTC), datetime(2026, 11, 27, tzinfo=UTC)),
        (datetime(2026, 12, 2, 12, tzinfo=UTC), datetime(2026, 11, 27, tzinfo=UTC)),
        (datetime(2026, 11, 29, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)),
    ],
)
def test_assert_no_december_refuses_a_december_row(valid: datetime, run: datetime) -> None:
    rows = frame(rows=[("2026-11", valid, run)])
    with pytest.raises(ValueError, match="at or after"):
        release.assert_no_december(frames={"stop": rows})


@needs_807
def test_807_split_fold_of_the_release_has_no_december_row() -> None:
    modules = release.load_807(need_torch=False)
    base = datetime(2026, 9, 1, tzinfo=UTC)
    triples = [
        (
            f"{base + timedelta(days=day):%Y-%m}",
            base + timedelta(days=day, hours=hour),
            base + timedelta(days=day),
        )
        for day in range(90)
        for hour in (0, 12, 36, 300)
    ]
    rows = frame(rows=triples).filter(pl.col("init_time") < datetime(2026, 11, 28, tzinfo=UTC))
    assert rows.filter(pl.col("time") >= common.REFIT).height > 0
    split = release.split_release(modules=modules, rows=rows, fold=release.RELEASE_FOLD)
    assert split.test.height == 0
    assert split.train.height > 0
    assert split.stop.height > 0
    for part in (split.train, split.stop):
        assert part.select(pl.col("time").max() < common.CUTOFF).item()
        assert part.select(pl.col("init_time").max() < common.REFIT).item()
    stop_start = common.CUTOFF - timedelta(days=release.STOP_WINDOW_DAYS)
    assert split.stop.select(pl.col("time").min() >= stop_start).item()
    assert split.train.select(pl.col("time").max() < stop_start).item()


@needs_807
def test_807_drop_zero_rows_removes_only_daylight_zeros() -> None:
    modules = release.load_807(need_torch=False)
    rows = pl.DataFrame(
        {
            "actual": [0.0, 0.0, 0.2, 0.0],
            "elevation_deg": [10.0, 3.0, 10.0, 5.0],
        }
    )
    kept, removed = modules.rows.drop_zero_rows(frame=rows)
    assert removed == 2
    assert kept["elevation_deg"].to_list() == [3.0, 10.0]


@needs_807
@pytest.mark.parametrize("module_name", list(release.IMPORTED_ATTRIBUTES))
def test_every_attribute_taken_from_an_807_module_exists(module_name: str) -> None:
    if module_name in TORCH_MODULES:
        pytest.importorskip("torch")
    release.ensure_import_paths()
    module = importlib.import_module(module_name)
    missing = [a for a in release.IMPORTED_ATTRIBUTES[module_name] if not hasattr(module, a)]
    assert not missing, f"{module_name} lacks {missing}"


@needs_807
def test_the_pinned_checkout_is_at_the_pinned_commit() -> None:
    commit = release.pinned_commit()
    if not commit:
        pytest.skip("the pinned checkout is not a git checkout")
    assert commit == release.PINNED_807_COMMIT


def test_row_gaps_flags_missing_rows_and_measures_the_largest_gap() -> None:
    keys = {
        "time_series_id": [1, 1, 2],
        "init_time": [datetime(2026, 11, 1, tzinfo=UTC)] * 3,
        "time": [datetime(2026, 11, 1, 12 + i, tzinfo=UTC) for i in range(3)],
        "new_mw": [10.0, 10.0, 10.0],
    }
    stored = pl.DataFrame({**keys, "q05": [1.0, 2.0, 3.0], "q95": [5.0, 6.0, 7.0]})
    new = pl.DataFrame(
        {
            "time_series_id": [1, 1],
            "init_time": keys["init_time"][:2],
            "time": keys["time"][:2],
            "new_mw": [10.0, 10.0],
            "q05": [1.0, 2.0],
            "q95": [5.0, 6.5],
        }
    )
    gaps = release.row_gaps(new=new, stored=stored, quantiles=("q05", "q95")).sort("time_series_id")
    assert gaps["missing"].to_list() == [False, False, True]
    assert gaps["gap"][0] == pytest.approx(0.0)
    assert gaps["gap"][1] == pytest.approx(0.05)


def test_release_seeds_are_8070_to_8074() -> None:
    assert release.RELEASE_SEEDS == (8070, 8071, 8072, 8073, 8074)
    assert np.all(np.diff(release.RELEASE_SEEDS) == 1)


def test_zero_rows_removed_is_read_from_the_stored_loss_files() -> None:
    seeds = [9980, 9981, 9982]
    assert release.stored_zero_rows_removed(seeds=seeds) is None
    release.write_json(
        payload={"zero_rows_removed": {"train": 41, "stop": 3}, "seed": 9980},
        path=release.loss_path(seed=9980),
    )
    release.write_json(
        payload={"zero_rows_removed": {"train": 41, "stop": 3}, "seed": 9981},
        path=release.loss_path(seed=9981),
    )
    assert release.stored_zero_rows_removed(seeds=seeds) == {"train": 41, "stop": 3}
    release.write_json(
        payload={"zero_rows_removed": {"train": 7, "stop": 3}, "seed": 9982},
        path=release.loss_path(seed=9982),
    )
    with pytest.raises(ValueError, match="disagree"):
        release.stored_zero_rows_removed(seeds=seeds)
    for seed in seeds:
        release.loss_path(seed=seed).unlink()
