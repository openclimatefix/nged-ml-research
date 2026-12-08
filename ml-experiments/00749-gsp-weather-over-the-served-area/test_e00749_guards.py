"""Tests of experiment 749: weights, known answers, origin-time weather, gates, and the verdict map.

Tests that read the private data skip without `DATA_PATH_INTERNAL`; the ones that read the built
tables skip until `e00749_area.py` has written them; the initial-weights test also needs `torch`.
"""

import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FOLDERS = (
    HERE,
    REPO / "ml-experiments" / "00740-gsp-retrain-after-series-28-sign-repair",
    REPO / "ml-experiments" / "00748-gsp-series-28-median-bias-diagnosis-and-recentring",
    REPO / "studies" / "stage1_pilot",
)


def load(*, name: str) -> ModuleType:
    """Import one of this folder's scripts by path, with the folders it imports on `sys.path`."""
    for folder in FOLDERS:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def needs_data() -> None:
    """Skip unless the private data folder holds the inputs this experiment reads."""
    data = os.environ.get("DATA_PATH_INTERNAL")
    if not data or not (Path(data) / "NGED" / "metadata.parquet").exists():
        pytest.skip("needs the private data folder (DATA_PATH_INTERNAL)")


def built_inputs() -> Path:
    """Return the built tables' folder, or skip if `e00749_area.py` has not written them."""
    needs_data()
    root = load(name="e00749_common").DATA_DIR / "inputs"
    if (
        not (root / "ens" / "home" / "D1.parquet").exists()
        or not (root / "era5" / "home" / "D1.parquet").exists()
    ):
        pytest.skip("the weather tables are not built yet")
    return root


def write_synthetic_tables(*, root: Path, init_after_origin: bool = False) -> dict[str, float]:
    """Write tiny ENS and ERA5 tables for both sites and one kind under `root`."""
    start, step = 1_700_000_000_000_000, 1_800_000_000
    origin = start + 18 * step
    init = origin + (step if init_after_origin else -18 * step)
    for site, base in (("D1", 1.0), ("D6", 2.0)):
        valid = origin + np.arange(1, 5) * step
        ens = pl.DataFrame(
            {
                "nwp_init_us": [init] * 4,
                "origin_us": [origin] * 4,
                "valid_us": valid,
                "shortwave": base * np.arange(4.0),
                "temperature_2m": base + np.zeros(4),
                "wind_speed_10m": base * 10 + np.zeros(4),
            }
        ).cast(dict.fromkeys(("shortwave", "temperature_2m", "wind_speed_10m"), pl.Float32))
        era5 = ens.select("valid_us", "shortwave", "temperature_2m", "wind_speed_10m")
        for kind_dir, frame in (("ens", ens), ("era5", era5)):
            target = root / kind_dir / "area" / f"{site}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.write_parquet(target)
    return {"start": start, "step": step, "origin": origin}


def test_lookup_returns_each_rows_values(tmp_path: Path) -> None:
    """The lookup returns each row's own (origin, valid) values per series, in column order."""
    mine = load(name="e00749_lookup")
    grid = write_synthetic_tables(root=tmp_path)
    table = mine.WeatherLookup(
        kind="area", grid_start_us=grid["start"], step_us=grid["step"], root=tmp_path
    )
    series = np.array([28, 27, 28])
    origin_idx = np.array([18, 18, 18])
    target_idx = np.array([20, 19, 22])
    got = table.ens(series=series, origin_idx=origin_idx, target_idx=target_idx)
    assert got.tolist() == [[1.0, 1.0, 10.0], [0.0, 2.0, 20.0], [3.0, 1.0, 10.0]]
    assert table.era5(series=series, target_idx=target_idx).tolist() == got.tolist()
    with pytest.raises(mine.MissingWeatherError, match="no ENS table row"):
        table.ens(series=np.array([28]), origin_idx=np.array([17]), target_idx=np.array([20]))


def test_lookup_refuses_a_run_issued_after_the_origin(tmp_path: Path) -> None:
    """A row whose ENS run was issued after its origin raises."""
    mine = load(name="e00749_lookup")
    grid = write_synthetic_tables(root=tmp_path, init_after_origin=True)
    table = mine.WeatherLookup(
        kind="area", grid_start_us=grid["start"], step_us=grid["step"], root=tmp_path
    )
    with pytest.raises(mine.MissingWeatherError, match="issued after"):
        table.ens(series=np.array([28]), origin_idx=np.array([18]), target_idx=np.array([19]))


def test_verdict_map() -> None:
    """The verdict map gives each of the plan's outcomes on known contrasts."""
    score = load(name="e00749_score")

    def c(point: float, lower: float, upper: float) -> dict[str, float]:
        return {"difference": point, "lower": lower, "upper": upper}

    flat = c(0.0, -0.05, 0.05)
    assert score.verdict(c0=c(-0.2, -0.3, -0.1), c1=flat, c2=flat, seed_rule=True) == "supported"
    worse = c(0.1, 0.02, 0.2)
    assert score.verdict(c0=c(-0.2, -0.3, -0.1), c1=worse, c2=flat, seed_rule=True).startswith(
        "partly"
    )
    assert (
        score.verdict(c0=c(-0.05, -0.08, -0.01), c1=flat, c2=flat, seed_rule=True) == "small gain"
    )
    assert (
        score.verdict(c0=c(-0.05, -0.08, -0.01), c1=flat, c2=flat, seed_rule=False)
        == "not supported"
    )
    assert score.verdict(c0=c(0.2, 0.15, 0.3), c1=flat, c2=flat, seed_rule=False) == "refuted"
    assert score.verdict(c0=c(-0.1, -0.3, 0.1), c1=flat, c2=flat, seed_rule=True) == "inconclusive"


def test_pooled_contrast_weights_the_series_equally() -> None:
    """C0's point is the plain average of the two series' mean differences, whatever their rows."""
    score = load(name="e00749_score")
    rows = []
    for month in ("2026-01", "2026-02"):
        for arm, shift in (("A", 0.0), ("P", 0.001)):
            for series, n, value in ((28, 100, 0.01), (27, 300, 0.02)):
                extra = shift if series == 28 else 0.0
                rows.append(
                    {
                        "arm": arm,
                        "seed": 0,
                        "time_series_id": series,
                        "month": month,
                        "crps13": (value + extra) * n,
                        "n": n,
                    }
                )
    table = pl.DataFrame(rows)
    got = score.contrast(
        table=table,
        treatment="A",
        reference="P",
        seeds=[0],
        series=None,
        months=["2026-01", "2026-02"],
        level=95.0,
    )
    assert got["difference"] == pytest.approx(0.5 * (-0.1 + 0.0))


def test_marker_refuses_missing_changed_and_unrecorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker passes only for recorded scripts whose hashes still match."""
    mine = load(name="e00749_common")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    with pytest.raises(mine.GateError, match="missing"):
        mine.require_marker(marker="code_review", script="e00749_fit.py")
    hashes = mine.script_hashes()
    assert "e00740/e00740_fit.py" in hashes
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="code_review", script="e00749_fit.py")
    with pytest.raises(mine.GateError, match="not among"):
        mine.require_marker(marker="code_review", script="e00749_absent.py")
    stale = dict(hashes, **{"e00749_fit.py": "0" * 64})
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(mine.GateError, match="changed"):
        mine.require_marker(marker="code_review", script="e00749_fit.py")


def test_fit_gate_refuses_without_marker_and_scratch_checks_in_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fit phase needs its marker; a scratch-only check refuses to write into the data folder."""
    mine = load(name="e00749_common")
    fit = load(name="e00749_fit")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    monkeypatch.delenv("E00749_ROOT", raising=False)
    args = type("Args", (), {"command": "fit", "smoke": False})()
    with pytest.raises(mine.GateError, match="missing"):
        fit.gate(args=args)
    args = type("Args", (), {"command": "init-check", "smoke": False})()
    with pytest.raises(mine.GateError, match="scratch"):
        fit.gate(args=args)


def test_imported_attributes_exist() -> None:
    """Every attribute the scripts take from another module exists under the name they use."""
    needs_data()
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00740_fit as f740  # ty: ignore[unresolved-import]
    import e00748_common as c748  # ty: ignore[unresolved-import]
    import stage1_inputs as pilot  # ty: ignore[unresolved-import]
    from geo import h3 as geo_h3
    from ml_core.features import _nwp

    from studies import bootstrap

    load(name="e00749_common")
    wanted = {
        k740: (
            "experiment_root",
            "arm_root",
            "observed_path",
            "DATA_DIR",
            "REVIEWS_DIR",
            "script_hashes",
            "require_marker",
            "GateError",
            "install_arm",
            "shared_listing",
            "assert_shared_unchanged",
            "run_guarded",
            "IsolationError",
            "ProcessExitError",
            "write_failure_record",
            "CLOSURE_MODULES",
            "GROUP",
            "TAG",
        ),
        f740: (
            "STATE",
            "CHECKS",
            "run_testrows",
            "load_closure",
            "recording_train",
            "hide_from_cap",
            "install_build_month_recorder",
            "check_isolation",
            "readout",
            "READOUT_MATCH",
            "hidden_compare",
            "origin_test",
            "record_b1_scales",
            "write_checks",
        ),
        c748: (
            "WINDOW_START",
            "WINDOW_LENGTH",
            "COLUMNS",
            "LOSSES",
            "PREDS",
            "load_truth",
            "load_forecasts",
            "score",
        ),
        pilot: ("half_hourly",),
        geo_h3: ("compute_h3_grid_weights",),
        _nwp: ("_upsample_nwp_to_half_hourly",),
        bootstrap: ("bootstrap_month_totals",),
    }
    missing = [
        f"{m.__name__}.{a}" for m, names in wanted.items() for a in names if not hasattr(m, a)
    ]
    assert not missing


def test_weights_sum_to_one_and_the_regions_hold_the_primaries() -> None:
    """Each weight set sums to 1, and each NESO region holds at least 99% of its Primary union."""
    needs_data()
    area = load(name="e00749_area")
    tables = area.weights()
    for name in ("ens", "era5"):
        sums = tables[name].group_by("time_series_id", "kind").agg(pl.col("weight").sum())
        assert sums.height == 4
        assert np.allclose(sums["weight"].to_numpy(), 1.0)
    union = tables["area"].filter(pl.col("area") == "primary_union")
    assert (union["share_inside_neso"] >= 0.99).all()


def test_home_cell_reproduces_the_ens_summaries() -> None:
    """Weight 1 on the home cell reproduces experiment 633's `mean_*` columns to within 1e-5."""
    needs_data()
    area = load(name="e00749_area")
    weights = area.weights()["ens"]
    for day in ("2024-06-15", "2026-08-10"):
        run = datetime.fromisoformat(day).replace(tzinfo=UTC)
        frame = area.ens_run(run=run, ens_w=weights)
        assert area.known_answer_ens(run=run, frame=frame) <= 1e-5


def test_built_tables_are_finite_complete_and_known_at_the_origin() -> None:
    """Every built value is finite, every run's init time is 9 hours before its origin."""
    root = built_inputs()
    for kind in ("area", "home"):
        for site in ("D1", "D6"):
            ens = pl.read_parquet(root / "ens" / kind / f"{site}.parquet")
            assert ((ens["origin_us"] - ens["nwp_init_us"]) == 9 * 3_600_000_000).all()
            assert np.isfinite(
                ens.select("shortwave", "temperature_2m", "wind_speed_10m").to_numpy()
            ).all()
            assert ens.height == 944 * 702
            era5 = pl.read_parquet(root / "era5" / kind / f"{site}.parquet")
            assert np.isfinite(
                era5.select("shortwave", "temperature_2m", "wind_speed_10m").to_numpy()
            ).all()


def test_era5_home_point_reproduces_era5_features() -> None:
    """The ERA5 home point reproduces experiment 607's half-hourly temperature and wind speed.

    Shortwave reproduces too, because the pilot's table is ERA5's; arm R's pre-training shortwave is
    CAMS, which `e00749_describe.py` compares with this column.
    """
    root = built_inputs()
    mine = load(name="e00749_common")
    features = pl.read_parquet(mine.ERA5_FEATURES)
    for series, site in mine.SITE_OF_SERIES.items():
        home = pl.read_parquet(root / "era5" / "home" / f"{site}.parquet").with_columns(
            valid_time=pl.from_epoch("valid_us", time_unit="us").dt.replace_time_zone("UTC")
        )
        stored = features.filter(pl.col("time_series_id") == series)
        joined = stored.join(home, on="valid_time", how="inner", suffix="_mine")
        assert joined.height == stored.height
        for column in ("temperature_2m", "wind_speed_10m", "shortwave"):
            # The built table stores float32, so allow float32 rounding on top of 1e-5.
            stored_values = joined[column].cast(pl.Float64).to_numpy()
            built_values = joined[f"{column}_mine"].cast(pl.Float64).to_numpy()
            assert np.allclose(built_values, stored_values, rtol=2e-7, atol=1e-5), column


def test_identical_initial_weights_and_batch_order_in_both_arms(tmp_path: Path) -> None:
    """Seed s gives arms A and P the same initial weights and batch order.

    Runs `e00749_fit.py init-check` once per arm in a subprocess (the closure is configured at
    import, once per process) under a scratch root. Needs the private data, `torch`, and the built
    tables.
    """
    pytest.importorskip("torch")
    built_inputs()
    scratch = REPO / ".claude" / "scratch" / f"e749_init_check_{os.getpid()}"
    folders = ":".join(
        [str(f) for f in FOLDERS]
        + [str(p) for p in sorted((REPO / "ml-experiments").glob("*/")) if p.is_dir()]
    )
    env = dict(
        os.environ,
        PYTHONPATH=folders,
        CUDA_VISIBLE_DEVICES="",
        E00669_HIDE="0",
        E00749_ROOT=str(scratch),
    )
    env.pop("E00669_ROOT", None)
    hashes = {}
    for arm in ("A", "P"):
        done = subprocess.run(
            [
                sys.executable,
                str(HERE / "e00749_fit.py"),
                "init-check",
                "--arm",
                arm,
                "--seeds",
                "0",
                "1",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=3600,
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        checks = sorted((scratch / f"arm_{arm}" / "checks").glob("init-check_*.json"))
        hashes[arm] = json.loads(checks[-1].read_text())["init_check"]
    assert hashes["A"] == hashes["P"]
    assert hashes["A"]["0"]["n_b1"] == 17
    assert hashes["A"]["0"]["weights_sha256"] != hashes["A"]["1"]["weights_sha256"]
    _ = tmp_path
