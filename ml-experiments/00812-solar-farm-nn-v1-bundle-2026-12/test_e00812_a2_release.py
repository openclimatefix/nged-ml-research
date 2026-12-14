# ruff: noqa: E402
"""Tests of experiment 812's A2 fit driver, on synthetic frames only (no data, no fit).

The tests need `torch` (the driver imports experiment 795's training function), so they skip in
CI. The folders of the experiments the driver imports are put on `sys.path` here, and the output
folder is a scratch folder unless `E00812_DATA_DIR` is set.
"""

import atexit
import importlib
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
REPO = HERE.parents[1]
FOLDERS = (
    "00666-one-year-backtest-of-simple-wind-and-solar-networks",
    "00742-solar-backtest-with-interpolated-cloudiness",
    "00743-solar-backtest-with-mean-preserving-spline-cloudiness",
    "00744-ens-half-hourly-interpolation-against-observed-weather",
    "00745-ens-interpolation-fast-path-for-shipping-models",
    "00775-solar-effective-capacity-part-1",
    "00782-solar-seasonal-bias-calendar-input-and-monthly-refits",
    "00788-solar-autumn-bias-decomposition",
    "00791-solar-network-trained-on-cams-and-era5-autumn-bias",
    "00792-solar-network-extra-ens-weather-inputs",
    "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens",
    "00796-solar-a2-band-recalibration",
    "00808-solar-input-refresh-2026-12",
)
PINNED_807 = (
    Path(os.environ.get("E00812_807_DIR", REPO / ".claude" / "scratch" / "wt807"))
    / "ml-experiments"
    / "00807-solar-calibrator-coverage-loss"
)
if "E00812_DATA_DIR" not in os.environ:
    _scratch = tempfile.mkdtemp(prefix="e00812-test-")
    os.environ["E00812_DATA_DIR"] = _scratch
    atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
for _folder in (*(EXPERIMENTS / f for f in FOLDERS), PINNED_807, HERE):
    if str(_folder) not in sys.path and _folder.exists():
        sys.path.insert(0, str(_folder))
for _name, _value in (
    ("NGED_S3_BUCKET_URL", "https://example.com"),
    ("NGED_S3_BUCKET_ACCESS_KEY", "dummy"),
    ("NGED_S3_BUCKET_SECRET", "dummy"),
):
    os.environ.setdefault(_name, _value)

pytest.importorskip("torch")
import e00666_common as common
import e00666_network as network
import e00812_a2_release as drv
import e00812_common as paths
import numpy as np
import polars as pl

COLUMNS = drv.p795.COLUMNS


def synthetic_frame(*, runs: list[datetime], with_analysis: bool = True) -> pl.DataFrame:
    """Return a tiny one-farm frame: two daylight half-hours per run, valid before and after."""
    rows = []
    for init in runs:
        for hours in (12.0, 13.0, 14.0 * 24.0 + 12.0):
            time = init + timedelta(hours=hours)
            row = {
                "series": "A",
                "time_series_id": 1,
                "init_time": init,
                "time": time,
                "lead_hours": hours,
                "daylight": True,
                "actual": 0.5,
            }
            row |= dict.fromkeys(COLUMNS, 1.0)
            if with_analysis:
                row |= {f"{drv.sf791.PREFIX}{c}": 2.0 for c in COLUMNS}
            rows.append(row)
    frame = pl.DataFrame(rows).with_columns(
        pl.col("init_time").dt.replace_time_zone("UTC"), pl.col("time").dt.replace_time_zone("UTC")
    )
    return frame.with_columns(time_series_id=pl.col("time_series_id").cast(pl.Int32))


def sites_frame() -> pl.DataFrame:
    """Return the one-row metadata table of the synthetic farm."""
    return pl.DataFrame(
        {"site": ["A"], "time_series_id": [1], "effective_capacity_mw": [10.0]}
    ).with_columns(time_series_id=pl.col("time_series_id").cast(pl.Int32))


def fail(*, message: str) -> None:
    """Raise a `ValueError` with `message`."""
    raise ValueError(message)


def day(year: int, month: int, number: int) -> datetime:
    """Return a UTC midnight."""
    return datetime(year, month, number, tzinfo=UTC)


def write_site_tables(*, tmp_path: Path, frame: pl.DataFrame) -> tuple[Path, Path]:
    """Write the ENS and analysis tables of farm A that `load_frame` reads."""
    ens_dir, analysis_dir = tmp_path / "ens", tmp_path / "analysis"
    ens_dir.mkdir()
    analysis_dir.mkdir()
    frame.select(
        "series",
        "time_series_id",
        "init_time",
        "time",
        "lead_hours",
        "daylight",
        "actual",
        *COLUMNS,
    ).write_parquet(ens_dir / "A.parquet")
    frame.unique("time").select(
        "time", *[c for c in frame.columns if c.startswith(drv.sf791.PREFIX)]
    ).rename({f"{drv.sf791.PREFIX}{c}": c for c in COLUMNS}).write_parquet(
        analysis_dir / "A.parquet"
    )
    return ens_dir, analysis_dir


@pytest.fixture
def fake_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the capacity lookup, which reads the private power data, by a constant."""

    def capacity_before(*, time_series_id: int, refit: datetime, old_mw: float) -> dict[str, float]:
        del time_series_id, refit
        return {"old_mw": old_mw, "new_mw": 2.0 * old_mw, "ratio": 2.0}

    monkeypatch.setattr(common, "capacity_before", capacity_before)


@pytest.mark.parametrize("module", list(drv.REQUIRED), ids=lambda m: m.__name__)
def test_imported_module_has_every_attribute_the_driver_takes(module: ModuleType) -> None:
    """Imported module has every attribute the driver takes."""
    for name in drv.REQUIRED[module]:
        assert hasattr(module, name), f"{module.__name__} lacks {name}"


def test_experiment_807_module_has_every_attribute_the_driver_takes() -> None:
    """Experiment 807 module has every attribute the driver takes."""
    pytest.importorskip("e00807_a2_predict", reason="the pinned checkout of experiment 807")
    module = drv.a2_predict()
    for name in drv.REQUIRED_807:
        assert hasattr(module, name)


def test_safe_output_refuses_another_experiments_folder() -> None:
    """Safe output refuses another experiments folder."""
    with pytest.raises(ValueError, match="refusing to write outside"):
        paths.safe_output(path=paths.EXPERIMENT_DIRS[795] / "fits" / "A2" / "x.parquet")
    with pytest.raises(ValueError, match="refusing to write outside"):
        drv.log_time(job="x", start=0.0, end=1.0, path=paths.EXPERIMENT_DIRS[808] / "time_log.csv")
    assert paths.safe_output(path=drv.fit_table_path(refit=paths.REFIT, seed=310))


def test_driver_never_builds_a_path_in_another_experiments_folder() -> None:
    """Driver never builds a path in another experiments folder."""
    for path in (
        drv.fit_table_path(refit=paths.REFIT, seed=310),
        drv.state_path(refit=paths.REFIT, seed=310),
        drv.levels_path(refit=paths.REFIT, part=drv.PART_DECEMBER),
        drv.GATE_DIR / "x.json",
    ):
        assert paths.safe_output(path=path)
    assert drv.stored_table_path(refit=drv.GATE_REFIT, seed=310).is_relative_to(
        paths.EXPERIMENT_DIRS[795]
    )


def test_training_window_passes_when_rows_precede_cutoff_and_refit() -> None:
    """Training window passes when rows precede cutoff and refit."""
    train = synthetic_frame(runs=[day(2026, 11, 1)]).filter(pl.col("lead_hours") < 14)
    drv.assert_training_window(train=train, refit=paths.REFIT)


def test_training_window_fires_on_a_half_hour_at_or_after_the_cutoff() -> None:
    """Training window fires on a half hour at or after the cutoff."""
    train = synthetic_frame(runs=[day(2026, 11, 29)]).filter(pl.col("lead_hours") < 14)
    # 2026-11-29 12:00 is before the cut-off 2026-11-30 00:00 ...
    drv.assert_training_window(train=train, refit=paths.REFIT)
    late = train.with_columns(time=pl.lit(paths.CUTOFF + timedelta(minutes=30)))
    with pytest.raises(AssertionError, match="half-hour"):
        drv.assert_training_window(train=late, refit=paths.REFIT)
    on_cutoff = train.with_columns(time=pl.lit(paths.CUTOFF))
    with pytest.raises(AssertionError, match="half-hour"):
        drv.assert_training_window(train=on_cutoff, refit=paths.REFIT)


def test_training_window_fires_on_a_run_at_or_after_the_refit() -> None:
    """Training window fires on a run at or after the refit."""
    train = synthetic_frame(runs=[day(2026, 11, 20)]).filter(pl.col("lead_hours") < 14)
    late = train.with_columns(init_time=pl.lit(paths.REFIT))
    with pytest.raises(AssertionError, match="run"):
        drv.assert_training_window(train=late, refit=paths.REFIT)


def test_training_window_of_an_earlier_refit_is_stricter() -> None:
    """Training window of an earlier refit is stricter."""
    train = synthetic_frame(runs=[day(2026, 11, 5)]).filter(pl.col("lead_hours") < 14)
    with pytest.raises(AssertionError):
        drv.assert_training_window(train=train, refit=drv.GATE_REFIT)
    with pytest.raises(ValueError, match="after the release refit"):
        drv.assert_training_window(train=train, refit=paths.REFIT + timedelta(days=31))
    with pytest.raises(ValueError, match="no training rows"):
        drv.assert_training_window(train=train.head(0), refit=paths.REFIT)


def test_load_frame_filters_joins_and_checks(tmp_path: Path) -> None:
    """Load frame filters joins and checks."""
    frame = synthetic_frame(runs=[day(2026, 11, 1), day(2026, 11, 2)])
    ens_dir, analysis_dir = write_site_tables(tmp_path=tmp_path, frame=frame)
    loaded = drv.load_frame(sites=["A"], ens_dirs=(ens_dir,), analysis_dir=analysis_dir)
    # The 14-day-band row has lead 348 h, which the filter excludes; the other four remain.
    assert loaded.height == 4
    assert loaded.select(pl.col("lead_hours").max()).item() < 348.0
    assert loaded.select(pl.col(f"{drv.sf791.PREFIX}ghi_mean").null_count()).item() == 0
    assert loaded["init_time"].is_sorted()


def test_load_frame_raises_on_a_missing_ens_input_and_a_repeated_key(tmp_path: Path) -> None:
    """Load frame raises on a missing ens input and a repeated key."""
    frame = synthetic_frame(runs=[day(2026, 11, 1)])
    ens_dir, analysis_dir = write_site_tables(tmp_path=tmp_path, frame=frame)
    broken = pl.read_parquet(ens_dir / "A.parquet").with_columns(
        ghi_mean=pl.when(pl.col("lead_hours") == 12.0).then(None).otherwise(pl.col("ghi_mean"))
    )
    broken.write_parquet(ens_dir / "A.parquet")
    with pytest.raises(ValueError, match="missing ENS inputs"):
        drv.load_frame(sites=["A"], ens_dirs=(ens_dir,), analysis_dir=analysis_dir)
    frame.write_parquet(ens_dir / "A.parquet")
    with pytest.raises(ValueError, match="key repeats"):
        drv.load_frame(sites=["A"], ens_dirs=(ens_dir, ens_dir), analysis_dir=analysis_dir)


def test_release_split_trains_before_the_cutoff_and_discards_the_probe(
    fake_capacity: None,
) -> None:
    """Release split trains before the cutoff and discards the probe."""
    del fake_capacity
    runs = [day(2026, 11, d) for d in (10, 27, 28, 29, 30)]
    frame = synthetic_frame(runs=runs).filter(pl.col("lead_hours") < 14)
    train, cap, last_train = drv.release_split(frame=frame, sites=sites_frame())
    assert train.select(pl.col("time").max()).item() < paths.CUTOFF
    assert train.select(pl.col("init_time").max()).item() < paths.REFIT
    assert last_train < paths.CUTOFF
    assert cap["A"]["new_mw"] == 20.0
    drv.assert_training_window(train=train, refit=paths.REFIT)
    # The runs of 2026-11-30 start at 12:00, so none of their half-hours trains.
    assert day(2026, 11, 30) not in train["init_time"].to_list()
    assert train.height == 8


def test_release_split_refuses_a_december_row(fake_capacity: None) -> None:
    """Release split refuses a december row."""
    del fake_capacity
    frame = synthetic_frame(runs=[day(2026, 11, 10), day(2026, 12, 1)])
    with pytest.raises(AssertionError, match="on or after the refit"):
        drv.release_split(frame=frame, sites=sites_frame())


def test_release_target_holds_the_last_four_november_runs() -> None:
    """Release target holds the four runs of 2026-11-27 to 2026-11-30."""
    frame = synthetic_frame(runs=[day(2026, 11, d) for d in (26, 27, 28, 29, 30)])
    target = drv.release_target(frame=frame)
    assert sorted(target["init_time"].unique().to_list()) == [
        day(2026, 11, d) for d in (27, 28, 29, 30)
    ]
    with pytest.raises(ValueError, match="no rows"):
        drv.release_target(frame=frame.filter(pl.col("init_time") < day(2026, 11, 27)))


def table(*, shift: float = 0.0, rows: int = 5) -> pl.DataFrame:
    """Return a tiny 11-level table of farm 1 whose quantiles are shifted by `shift` MW."""
    init = [day(2026, 11, 1)] * rows
    time = [day(2026, 11, 1) + timedelta(hours=12, minutes=30 * i) for i in range(rows)]
    columns = {q: [1.0 + 0.1 * i + shift] * rows for i, q in enumerate(drv.STORED_QUANTILES)}
    return pl.DataFrame(
        {
            "time_series_id": [1] * rows,
            "init_time": init,
            "time": time,
            "new_mw": [2.0] * rows,
            "mean_mw": [1.0 + shift] * rows,
            **columns,
        }
    )


def test_refit_gate_passes_on_equal_tables_and_fails_on_a_gap_or_a_missing_key() -> None:
    """Refit gate passes on equal tables and fails on a gap or a missing key."""
    gaps = drv.table_gaps(mine=table(), stored=table(), names=drv.STORED_QUANTILES)
    assert drv.refit_gate_record(gaps=gaps)["passed"]
    off = drv.table_gaps(mine=table(shift=1e-3), stored=table(), names=drv.STORED_QUANTILES)
    record = drv.refit_gate_record(gaps=off)
    assert not record["passed"]
    assert record["max_gap_share_of_new_mw"] == pytest.approx(5e-4)
    lacking = drv.table_gaps(mine=table(rows=3), stored=table(rows=5), names=drv.STORED_QUANTILES)
    assert lacking.stored_missing == 2
    assert not drv.refit_gate_record(gaps=lacking)["passed"]
    below_limit = drv.table_gaps(mine=table(shift=1e-5), stored=table(), names=drv.STORED_QUANTILES)
    assert drv.refit_gate_record(gaps=below_limit)["passed"]


def test_time_log_has_a_header_once_and_one_line_per_job() -> None:
    """Time log has a header once and one line per job."""
    path = paths.DATA_DIR / "tests" / "time_log.csv"
    path.unlink(missing_ok=True)
    drv.log_time(job="fit A2 seed 310", start=0.0, end=35.0, path=path)
    drv.log_time(job="fit A2 seed 311", start=40.0, end=41.0, status="failed", path=path)
    lines = path.read_text().splitlines()
    assert lines[0] == "job,device,start_utc,end_utc,seconds,status"
    assert len(lines) == 3
    assert lines[1].split(",")[1] in {"GPU", "CPU"}
    assert lines[1].split(",")[4] == "35.0"
    assert lines[2].endswith(",failed")


def test_gpu_stop_line_stops_before_a_seed_that_would_start_past_one_hour() -> None:
    """The per-seed check sums the GPU rows of a synthetic time log and exits with code 8."""
    path = paths.DATA_DIR / "tests" / "gpu_stop_time_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "job,device,start_utc,end_utc,seconds,status\n"
    rows = [
        "fit A2 seed 310,GPU,x,x,1500.0,ok",
        "fit A2 seed 311,GPU,x,x,1000.0,failed",
        "levels,CPU,x,x,99999.0,ok",
    ]
    path.write_text(header + "\n".join(rows) + "\n")
    assert drv.gpu_seconds_logged(path=path) == pytest.approx(2500.0)
    drv.stop_at_gpu_line(job="fit A2 seed 312", path=path)  # under 3600 s: no exit
    path.write_text(header + "\n".join([*rows, "fit A2 seed 312,GPU,x,x,1100.0,ok"]) + "\n")
    assert drv.gpu_seconds_logged(path=path) == pytest.approx(3600.0)
    with pytest.raises(SystemExit) as stop:
        drv.stop_at_gpu_line(job="fit A2 seed 313", path=path)
    assert stop.value.code == paths.CPU_STOP_EXIT_CODE == 8
    assert drv.gpu_seconds_logged(path=path.with_name("no_such_log.csv")) == 0.0


def test_failure_record_holds_the_message_and_traceback() -> None:
    """Failure record holds the message and traceback."""
    folder = paths.DATA_DIR / "tests" / "failures"
    try:
        fail(message="a distinctive failure")
    except ValueError as error:
        path = drv.write_failure_record(error=error, script="e00812_a2_release.py", folder=folder)
    record = json.loads(path.read_text())
    assert "a distinctive failure" in record["message"]
    assert "ValueError" in record["traceback"]
    assert "test_failure_record_holds_the_message_and_traceback" in record["traceback"]
    with pytest.raises(ValueError, match="refusing to write outside"):
        drv.write_failure_record(
            error=ValueError("x"), script="s.py", folder=paths.EXPERIMENT_DIRS[795] / "failures"
        )


def test_guarded_main_exits_with_3_on_failure_and_passes_other_exit_codes_through() -> None:
    """Guarded main exits with 3 on failure and passes other exit codes through."""

    def failing() -> None:
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(SystemExit) as failed:
        drv.guarded_main(main=failing)
    assert failed.value.code == paths.FAILURE_EXIT_CODE == 3
    assert list(paths.FAILURE_DIR.glob("*.json"))

    def busy() -> None:
        raise SystemExit(paths.GPU_BUSY_EXIT_CODE)

    with pytest.raises(SystemExit) as guard:
        drv.guarded_main(main=busy)
    assert guard.value.code == paths.GPU_BUSY_EXIT_CODE == 75


def test_parse_args_requires_one_mode() -> None:
    """Parse args requires one mode."""
    assert drv.parse_args(argv=["--gate"]).gate
    args = drv.parse_args(argv=["--release", "--seeds", "310", "--sites", "A", "--epochs", "1"])
    assert args.release
    assert args.seeds == [310]
    assert args.epochs == 1
    with pytest.raises(SystemExit):
        drv.parse_args(argv=[])
    with pytest.raises(SystemExit):
        drv.parse_args(argv=["--gate", "--release"])


def test_read_out_13_is_sorted_capped_and_matches_the_stored_level_function(
    tmp_path: Path,
) -> None:
    """Read out 13 is sorted capped and matches the stored level function."""
    pytest.importorskip("e00807_a2_predict", reason="the pinned checkout of experiment 807")
    import torch

    torch.manual_seed(0)
    n_inputs = len(COLUMNS)
    rng = np.random.default_rng(0)
    state_paths = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        model = network.MixtureHead(n_inputs)
        path = tmp_path / f"net{seed}.pt"
        torch.save(
            {
                "state": model.state_dict(),
                "mean": np.zeros(n_inputs).tolist(),
                "std": np.ones(n_inputs).tolist(),
            },
            path,
        )
        state_paths.append(path)
    rows = 20
    x = rng.uniform(0.0, 1.0, size=(rows, n_inputs))
    frame = pl.DataFrame({c: x[:, i] for i, c in enumerate(COLUMNS)})
    new_mw = 7.0
    wide, centre = drv.read_out_13(frame=frame, new_mw=new_mw, state_paths=state_paths)
    assert wide.shape == (rows, 13)
    assert centre.shape == (rows,)
    assert (np.diff(wide, axis=1) >= 0).all()
    assert wide.min() >= 0.0
    assert wide.max() <= paths.QUANTILE_CAP * new_mw + 1e-12
    # At the stored levels, one seed equals experiment 666's own prediction on the CPU.
    narrow, _ = drv.read_out(
        frame=frame,
        new_mw=new_mw,
        state_paths=state_paths[:1],
        levels=drv.STORED_LEVELS,
        ceiling=1.0,
    )
    model, mean, std = drv.load_network(path=state_paths[0])
    x_design, mu = drv.sf791.design(frame=frame, source="ens")
    expected = network.predict_quantiles(model=model, x=x_design, mu=mu, mean=mean, std=std)
    assert np.abs(narrow / new_mw - expected).max() < 1e-4


def test_modules_are_importable_by_name() -> None:
    """Modules are importable by name."""
    assert importlib.import_module("e00812_a2_release") is drv


def test_delivery_levels_equal_the_contracts() -> None:
    """Check the hard-coded delivery levels against the contract's."""
    from contracts.common import DELIVERY_QUANTILES

    assert tuple(DELIVERY_QUANTILES) == drv.DELIVERY_LEVELS


def test_launcher_guards_the_gpu_before_the_two_fit_phases() -> None:
    """Check the launcher's GPU guard, GPU stop line, and `gates` phase line."""
    import subprocess

    script = Path(__file__).resolve().parent / "e00812_phases.sh"
    text = script.read_text()
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    assert 'case "$name" in refit_gate | a2_release) gpu_guard_or_exit ;; esac' in text
    assert '$2=="GPU" {s+=$5}' in text
    assert '$2=="CPU" {s+=$5}' in text
    assert "want gates && run_phase gates" in text
    assert "exit 8" in text
    assert "exit 75" in text
    assert "exit 76" in text


def test_smoke_script_fits_the_gate_first_guards_memory_and_has_the_optional_golden_step() -> None:
    """Check the smoke script's step order, its exit-76 guard, and the optional production step."""
    text = (HERE / "e00812_smoke.sh").read_text()
    assert text.index("step a2_gate ") < text.index("step a2_fit ") < text.index("step a2_levels ")
    assert "--gate --epochs 2" in text
    assert "exit 76" in text
    assert 'if [[ -n "${E00812_PROD_CHECKOUT:-}" ]]' in text
    assert "skipped: E00812_PROD_CHECKOUT not set" in text
    assert 'SOLAR_BUNDLE_PATH="$SMOKE_DIR/bundle"' in text


def test_smoke_script_golden_step_uses_the_checkout_root_path_and_fails_on_a_skip() -> None:
    """Check the golden test's path, the realpath of the smoke folder, and the skip guard."""
    text = (HERE / "e00812_smoke.sh").read_text()
    assert 'GOLDEN="tests/test_solar_forecaster_golden.py"' in text
    assert "packages/solar_forecaster/tests" not in text
    assert 'SMOKE_DIR="$(realpath -m ' in text
    assert "env -u PYTHONPATH" in text
    assert "-rs" in text
    assert "skipped" in text
    assert "exit 1" in text
