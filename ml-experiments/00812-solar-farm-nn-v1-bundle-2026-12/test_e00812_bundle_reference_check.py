"""Tests of experiment 812's `reference_check.py` on a synthetic bundle (no real data)."""

import hashlib
import importlib
import json
import math
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import numpy as np
import polars as pl
import pytest

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
SCRIPT: Final[Path] = CODE_DIR / "e00812_bundle_reference_check.py"
COMPONENT: Final[str] = "solar_farm_nn_v1"
LEVELS: Final[list[float]] = [
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.35,
    0.5,
    0.65,
    0.8,
    0.9,
    0.95,
    0.98,
    0.99,
]
NAMES: Final[list[str]] = [f"q{round(v * 100):02d}" for v in LEVELS]
LABELS: Final[list[str]] = [f"p{round(v * 100)}" for v in LEVELS]
CONTRACT_NAMES: Final[list[str]] = [f"power_fcst_{label}" for label in LABELS]
A2_LAYERS: Final[tuple[str, ...]] = (
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
    "net.4.weight",
    "net.4.bias",
)
CAL_LAYERS: Final[tuple[str, ...]] = (
    "body.0.weight",
    "body.0.bias",
    "body.2.weight",
    "body.2.bias",
    "head.weight",
    "head.bias",
)
SHORT: Final[tuple[str, ...]] = ("w0", "b0", "w1", "b1", "w2", "b2")
OFFSET_POSITIONS: Final[list[int]] = [i for i in range(13) if i != 6]
OFFSET_COLUMNS: Final[list[str]] = [f"off_{NAMES[i]}" for i in OFFSET_POSITIONS]
A2_COLUMNS: Final[list[str]] = [
    "ghi_mean",
    "temp_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "cell_mean",
    "elevation_deg",
    "azimuth_sin",
    "azimuth_cos",
]
CAL_COLUMNS: Final[list[str]] = [
    "q50_frac",
    *OFFSET_COLUMNS,
    "ghi_sd",
    "temp_sd",
    "wind_sd",
    "pl_sd",
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
]
A2_OUTPUT_SCALE: Final[float] = 0.02
"""Small output weights keep the synthetic A2 mixtures broad and the quantiles stable."""
N_MEMBERS: Final[int] = 5
SYNTHETIC_ROWS_PER_FARM: Final[int] = 74
"""The half-hours after the origin in the synthetic bundle's single farm."""
RUN: Final[datetime] = datetime(2026, 6, 24, tzinfo=UTC)
ORIGIN: Final[datetime] = RUN + timedelta(hours=12)
SCALE_MW: Final[float] = 6.0
CAP: Final[float] = 1.025


def load_module(*, name: str) -> ModuleType:
    """Import a module of this folder by name."""
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    return importlib.import_module(name)


def write_json(*, path: Path, content: dict | list) -> None:
    """Write JSON, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def random_weights(
    *, rng: np.random.Generator, shape: tuple[int, int, int], output_scale: float = 0.2
) -> dict:
    """Return random layer arrays for a three-layer network of the given widths."""
    n_in, hidden, n_out = shape
    return {
        "w0": rng.normal(0, 0.3, (hidden, n_in)).astype(np.float32),
        "b0": rng.normal(0, 0.1, hidden).astype(np.float32),
        "w1": rng.normal(0, 0.3, (hidden, hidden)).astype(np.float32),
        "b1": rng.normal(0, 0.1, hidden).astype(np.float32),
        "w2": rng.normal(0, output_scale, (n_out, hidden)).astype(np.float32),
        "b2": rng.normal(0, 0.1, n_out).astype(np.float32),
    }


def members_frame(*, rng: np.random.Generator) -> pl.DataFrame:
    """Return two days of half-hourly member rows of one farm."""
    times = [RUN + timedelta(minutes=30 * (i + 1)) for i in range(96)]
    rows = []
    for t in times:
        sun = max(0.0, np.sin((t.hour + t.minute / 60 - 6) / 12 * np.pi))
        for m in range(N_MEMBERS):
            temp = 14.0 + 3 * rng.normal()
            rows.append(
                {
                    "time_series_id": 1,
                    "nwp_init_time": RUN,
                    "valid_time": t,
                    "ensemble_member": m,
                    "ghi": 700.0 * sun * rng.uniform(0.6, 1.0),
                    "temp": temp,
                    "dew_point": temp - 3.0,
                    "pressure_surface": 100_000.0 + 50 * rng.normal(),
                    "precipitation": 1e-5 * rng.uniform(),
                    "u10": 3 * rng.normal(),
                    "v10": 3 * rng.normal(),
                    "longwave": 300.0,
                }
            )
    return pl.DataFrame(rows).with_columns(
        pl.col("time_series_id").cast(pl.Int32),
        pl.col("nwp_init_time").dt.replace_time_zone("UTC"),
        pl.col("valid_time").dt.replace_time_zone("UTC"),
        pl.col("ensemble_member").cast(pl.Int8),
    )


def make_config() -> dict:
    """Return a minimal `config.json` with the fields the check reads."""
    return {
        "shared": {
            "ens_members": N_MEMBERS,
            "physics_lite": {
                "faiman_u0": 25.0,
                "faiman_u1": 6.84,
                "temperature_coefficient_per_c": -0.004,
                "reference_irradiance_w_m2": 1000.0,
                "reference_cell_temperature_c": 25.0,
                "clip": [0.0, 1.0],
            },
            "magnus": {"a": 17.625, "b_c": 243.04, "clip": [0.0, 100.0]},
            "sun_position": {"spa": {"temperature_c": 12.0}},
            "daylight": {"max_apparent_zenith_deg": 90.0},
            "lead_hours": {"min_exclusive": 12.0, "max_inclusive": 347.5},
        },
        "components": {
            COMPONENT: {
                "weather_to_power": {
                    "activation": "gelu",
                    "quantile_levels": LEVELS,
                    "quantile_columns": NAMES,
                    "quantile_labels": LABELS,
                    "contract_columns": CONTRACT_NAMES,
                    "quantile_cap": CAP,
                    "log_std_clamp": [-6.0, 1.0],
                    "bisection_steps": 40,
                    "bisection_range": 2.0,
                },
                "calibrator": {
                    "activation": "silu",
                    "input_columns": CAL_COLUMNS,
                    "offset_columns": OFFSET_COLUMNS,
                    "offset_positions": OFFSET_POSITIONS,
                    "median_index": 6,
                    "n_outputs": 12,
                    "scale_range_log2": 3.0,
                    "quantile_cap": CAP,
                    "lead_divisor_hours": 348.0,
                    "day_of_year_divisor": 366.0,
                    "climatology_fallback": {"columns": [f"p{round(v * 100)}" for v in LEVELS]},
                },
            }
        },
    }


def climatology_table() -> pl.DataFrame:
    """Return a 12 x 48 climatology table whose levels increase with the level."""
    rows = [(m, h) for m in range(1, 13) for h in range(48)]
    return pl.DataFrame(
        {
            "month": pl.Series([r[0] for r in rows], dtype=pl.Int8),
            "half_hour": pl.Series([r[1] for r in rows], dtype=pl.Int8),
            "n": pl.Series([10] * len(rows), dtype=pl.UInt32),
            **{
                f"p{round(v * 100)}": pl.Series([6.0 * v * (1 + 0.1 * r[1] / 48) for r in rows])
                for v in LEVELS
            },
        }
    )


def write_stages(*, folder: Path, stages: tuple) -> None:
    """Write each stage's weights (under production's layer names), columns, and standardiser."""
    for stage, weights, mean, std, names in stages:
        stage_dir = folder / "components" / COMPONENT / stage
        (stage_dir / "weights").mkdir(parents=True)
        layers = A2_LAYERS if stage == "weather_to_power" else CAL_LAYERS
        for seed, arrays in weights.items():
            long = {layer: arrays[short] for short, layer in zip(SHORT, layers, strict=True)}
            np.savez(stage_dir / "weights" / f"seed{seed}.npz", **long)
        write_json(path=stage_dir / "columns.json", content=[{"name": n} for n in names])
        write_json(
            path=stage_dir / "standardisers.json",
            content={"mean": mean.tolist(), "std": std.tolist()},
        )


def quantile_rows(
    *, keys: pl.DataFrame, per_seed: dict[int, tuple[np.ndarray, np.ndarray]], mean: np.ndarray,
    prefix: str,
) -> pl.DataFrame:  # fmt: skip
    """Return a `*_quantiles` fixture: each seed's raw outputs and quantiles, and the mean."""
    columns = {}
    for seed, (raw_out, quantiles) in per_seed.items():
        for i in range(raw_out.shape[1]):
            columns[f"seed{seed}__{prefix}{i}"] = pl.Series(raw_out[:, i], dtype=pl.Float32)
        for k, label in enumerate(LABELS):
            columns[f"seed{seed}__{label}"] = pl.Series(quantiles[:, k])
    for k, label in enumerate(LABELS):
        columns[f"mean__{label}"] = pl.Series(mean[:, k])
    return keys.with_columns(**columns)


def make_bundle(*, folder: Path, check: ModuleType) -> None:
    """Write a tiny bundle, filling the fixtures with the check's own functions."""
    rng = np.random.default_rng(0)
    config = make_config()
    farm = {
        "time_series_id": 1,
        "latitude": 52.0,
        "longitude": -1.0,
        "altitude_m": 100.0,
        "pressure_pa": 100_000.0,
        "power_scale_mw": SCALE_MW,
    }
    write_json(path=folder / "config.json", content=config)
    write_json(path=folder / "farms.json", content={"farms": [farm]})
    members = members_frame(rng=rng)
    origin_dir = folder / "fixtures" / COMPONENT / f"origin={ORIGIN:%Y-%m-%d}"
    origin_dir.mkdir(parents=True)
    members.write_parquet(origin_dir / "ens_halfhourly.parquet")
    both = check.recompute_inputs(members=members, farm=farm, config=config, max_lead_hours=348.0)
    mine = both.filter(pl.col("valid_time") > ORIGIN)  # the fixtures start after the origin
    day = mine.filter(pl.col("daylight"))
    a2_w = {
        s: random_weights(rng=rng, shape=(11, 64, 9), output_scale=A2_OUTPUT_SCALE)
        for s in (310, 311)
    }
    cal_w = {s: random_weights(rng=rng, shape=(21, 32, 12)) for s in (8070, 8071)}
    raw = day.select(A2_COLUMNS).to_numpy()
    a2_mean, a2_std = raw.mean(axis=0), raw.std(axis=0) + 1e-3
    x_std = (raw - a2_mean) / a2_std
    a2_section = config["components"][COMPONENT]["weather_to_power"]
    cal_section = config["components"][COMPONENT]["calibrator"]
    keys = day.select("time_series_id", "valid_time")
    all_keys = mine.select("time_series_id", "valid_time")
    inputs = mine.select(
        "time_series_id",
        "valid_time",
        "lead_hours",
        "daylight",
        **{
            f"raw__{c}": pl.when(pl.col("daylight")).then(pl.col(c)).otherwise(None)
            for c in A2_COLUMNS
        },
    ).with_columns(
        **{
            f"std__{c}": (pl.col(f"raw__{c}") - float(a2_mean[i])) / float(a2_std[i])
            for i, c in enumerate(A2_COLUMNS)
        }
    )
    inputs.write_parquet(origin_dir / "weather_to_power_inputs.parquet")
    a2_seeds = {}
    for seed, weights in a2_w.items():
        raw_out, _, after = check.a2_quantiles(
            x_std=x_std, mu=day["pl_mean"].to_numpy(), weights=weights, section=a2_section
        )
        a2_seeds[seed] = (raw_out, after)
    base = check.a2_seed_mean(per_seed=[a for _, a in a2_seeds.values()], cap=CAP)
    stored = quantile_rows(keys=keys, per_seed=a2_seeds, mean=base, prefix="raw")
    all_keys.join(stored, on=["time_series_id", "valid_time"], how="left").write_parquet(
        origin_dir / "weather_to_power_quantiles.parquet"
    )
    x = check.calibrator_features(
        base=base,
        spreads={n: day[n].to_numpy() for n in ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")},
        lead_scaled=day["lead_scaled"].to_numpy(),
        elevation_deg=day["elevation_deg"].to_numpy(),
        doy=day["doy"].to_numpy(),
        section=cal_section,
    )
    cal_mean, cal_std = x.mean(axis=0), x.std(axis=0) + 1e-3
    standard = {"mean": cal_mean.tolist(), "std": cal_std.tolist()}
    cal_inputs = keys.with_columns(
        **{f"raw__{c}": pl.Series(x[:, i]) for i, c in enumerate(CAL_COLUMNS)},
        **{
            f"std__{c}": pl.Series((x[:, i] - cal_mean[i]) / cal_std[i])
            for i, c in enumerate(CAL_COLUMNS)
        },
    )
    all_keys.join(cal_inputs, on=["time_series_id", "valid_time"], how="left").write_parquet(
        origin_dir / "calibrator_inputs.parquet"
    )
    cal_seeds = {}
    for seed, weights in cal_w.items():
        cal_seeds[seed] = check.calibrator_quantiles(
            x=x, base=base, weights=weights, standardiser=standard, section=cal_section
        )
    served = np.sort(np.clip(np.mean([a for _, a in cal_seeds.values()], axis=0), 0.0, CAP), axis=1)
    stored = quantile_rows(keys=keys, per_seed=cal_seeds, mean=served, prefix="z")
    all_keys.join(stored, on=["time_series_id", "valid_time"], how="left").write_parquet(
        origin_dir / "calibrator_quantiles.parquet"
    )
    served_frame = keys.with_columns(
        **{n: pl.Series(served[:, k] * SCALE_MW) for k, n in enumerate(CONTRACT_NAMES)}
    )
    contract = (
        mine.select("time_series_id", "valid_time", "lead_hours", "daylight")
        .with_columns(source=pl.lit("model"))
        .join(served_frame, on=["time_series_id", "valid_time"], how="left")
        .with_columns(pl.col(n).fill_null(0.0) for n in CONTRACT_NAMES)
    )
    table = climatology_table()
    write_climatology_rows(folder=folder, contract=contract, table=table, check=check)
    write_stages(
        folder=folder,
        stages=(
            ("weather_to_power", a2_w, a2_mean, a2_std, A2_COLUMNS),
            ("calibrator", cal_w, cal_mean, cal_std, CAL_COLUMNS),
        ),
    )
    names = [origin_dir.name]
    for extra_day in range(1, 4):  # the check recomputes from the members, so copies are valid
        copy = origin_dir.with_name(f"origin={(ORIGIN + timedelta(days=extra_day)):%Y-%m-%d}")
        shutil.copytree(origin_dir, copy)
        names.append(copy.name)
    write_manifest(folder=folder, origin_names=names)


def write_climatology_rows(
    *, folder: Path, contract: pl.DataFrame, table: pl.DataFrame, check: ModuleType
) -> None:
    """Append two climatology rows (one at night) to the contract and the stage files."""
    clim_dir = folder / "components" / COMPONENT / "climatology"
    clim_dir.mkdir(parents=True)
    table.write_parquet(clim_dir / "1.parquet")
    times = [datetime(2026, 6, 26, 12, 30, tzinfo=UTC), datetime(2026, 6, 26, 23, 30, tzinfo=UTC)]
    rows = pl.DataFrame(
        {
            "time_series_id": pl.Series([1, 1], dtype=pl.Int32),
            "valid_time": pl.Series(times).dt.replace_time_zone("UTC"),
            "lead_hours": [36.5, 47.5],
            "daylight": [True, False],
            "source": ["climatology", "climatology"],
        }
    )
    config = json.loads((folder / "config.json").read_text())
    values = check.climatology_megawatts(table=table, rows=rows, scale=SCALE_MW, config=config)
    rows = rows.with_columns(**{n: pl.Series(values[:, k]) for k, n in enumerate(CONTRACT_NAMES)})
    origin_dir = next((folder / "fixtures" / COMPONENT).glob("origin=*"))
    pl.concat([contract.select(rows.columns), rows]).write_parquet(
        origin_dir / "outputs_contract.parquet"
    )
    for name in (
        "weather_to_power_inputs.parquet",
        "weather_to_power_quantiles.parquet",
        "calibrator_inputs.parquet",
        "calibrator_quantiles.parquet",
    ):  # every stage file holds every key of the contract file, null where the model did not run
        stage = pl.read_parquet(origin_dir / name)
        extra = rows.select(c for c in stage.columns if c in rows.columns)
        pl.concat([stage, extra], how="diagonal_relaxed").write_parquet(origin_dir / name)


def write_manifest(*, folder: Path, origin_names: list[str]) -> None:
    """Write a manifest that lists the SHA-256 of every file and the fixture origins."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    listed = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    origins = [{"contract_origin_utc": f"{n.removeprefix('origin=')}T12:00Z"} for n in origin_names]
    write_json(
        path=folder / "manifest.json", content={"sha256": listed, "fixture_origins": origins}
    )


@pytest.fixture(scope="module")
def check() -> ModuleType:
    """Return the reference-check module."""
    return load_module(name="e00812_bundle_reference_check")


@pytest.fixture
def bundle(tmp_path: Path, check: ModuleType) -> Path:
    """Return a freshly written synthetic bundle."""
    folder = tmp_path / "bundle"
    make_bundle(folder=folder, check=check)
    return folder


def run_check(*, check: ModuleType, folder: Path) -> dict:
    """Run the check on every origin of a bundle and return the largest differences."""
    config = json.loads((folder / "config.json").read_text())
    farms = {
        f["time_series_id"]: f for f in json.loads((folder / "farms.json").read_text())["farms"]
    }
    base = folder / "components" / COMPONENT
    weights = {
        "weather_to_power": check.load_weights(folder=base / "weather_to_power"),
        "calibrator": check.load_weights(folder=base / "calibrator"),
    }
    origin = next((folder / "fixtures" / COMPONENT).glob("origin=*"))
    worst, _ = check.check_origin(
        bundle=folder,
        origin=origin,
        config=config,
        farms=farms,
        weights=weights,
        rows_per_farm=SYNTHETIC_ROWS_PER_FARM,
    )
    return worst


def test_check_passes_on_a_synthetic_bundle(bundle: Path, check: ModuleType) -> None:
    """Check that check passes on a synthetic bundle."""
    worst = run_check(check=check, folder=bundle)
    assert worst["contract_fraction_of_power_scale"] <= 1e-5
    assert worst["calibrator_after"] <= 1e-5


@pytest.mark.parametrize(
    ("file", "column", "step", "message"),
    [
        ("calibrator_quantiles.parquet", "seed8070__p50", 1e-3, "hard bound"),
        ("calibrator_quantiles.parquet", "mean__p50", 1e-3, "hard bound"),
        ("weather_to_power_quantiles.parquet", "seed310__p90", 1e-3, "hard bound"),
        ("weather_to_power_quantiles.parquet", "mean__p90", 1e-3, "hard bound"),
        ("weather_to_power_quantiles.parquet", "seed310__raw0", 1e-2, "exceeds"),
        ("outputs_contract.parquet", "power_fcst_p50", 1e-2, "hard bound"),
        ("calibrator_inputs.parquet", "raw__ghi_sd", 1.0, "exceeds"),
        ("calibrator_inputs.parquet", "raw__q50_frac", 6e-4, "hard bound"),
        ("calibrator_inputs.parquet", "raw__off_q01", 6e-4, "hard bound"),
    ],
)
def test_check_fails_when_one_fixture_value_is_perturbed(
    bundle: Path, check: ModuleType, file: str, column: str, step: float, message: str
) -> None:
    """Check that check fails when one fixture value is perturbed."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / file
    frame = pl.read_parquet(path)
    candidates = np.flatnonzero(frame[column].is_not_null().to_numpy())
    assert candidates.size > 0
    index = int(candidates[candidates.size // 2])
    perturbed = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == index)
        .then(pl.col(column) + step)
        .otherwise(pl.col(column))
        .alias(column)
    )
    if (
        column.startswith("raw__")
        and file == "calibrator_inputs.parquet"
        and message == "hard bound"
    ):
        # Move the matching `std__` column by the same amount in standardised units, so that only
        # the quantile bound can fail and not the consistency check of the standardised inputs.
        stage = bundle / "components" / COMPONENT / "calibrator"
        names = [c["name"] for c in json.loads((stage / "columns.json").read_text())]
        spread = json.loads((stage / "standardisers.json").read_text())["std"][
            names.index(column.removeprefix("raw__"))
        ]
        std_column = column.replace("raw__", "std__", 1)
        perturbed = perturbed.with_columns(
            pl.when(pl.int_range(pl.len()) == index)
            .then(pl.col(std_column) + step / spread)
            .otherwise(pl.col(std_column))
            .alias(std_column)
        )
    perturbed.write_parquet(path)
    with pytest.raises(AssertionError, match=message):
        run_check(check=check, folder=bundle)


def test_check_fails_when_a_raw_member_value_changes(bundle: Path, check: ModuleType) -> None:
    """Check that check fails when a raw member value changes."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / "ens_halfhourly.parquet"
    frame = pl.read_parquet(path)
    frame = frame.with_columns(
        pl.when(pl.col("ensemble_member") == 0)
        .then(pl.col("dew_point") - 6.0)
        .otherwise(pl.col("dew_point"))
        .alias("dew_point")
    )
    frame.write_parquet(path)
    with pytest.raises(AssertionError, match=r"inputs.*exceeds"):
        run_check(check=check, folder=bundle)


def test_hash_check_detects_an_edited_file(bundle: Path, check: ModuleType) -> None:
    """Check that hash check detects an edited file."""
    assert check.check_hashes(bundle=bundle) > 0
    (bundle / "farms.json").write_text("{}")
    with pytest.raises(AssertionError, match="SHA-256 differs"):
        check.check_hashes(bundle=bundle)


def test_script_runs_isolated_and_passes(bundle: Path) -> None:
    """Check that script runs isolated and passes."""
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(bundle), str(SYNTHETIC_ROWS_PER_FARM)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "reference check passed"


def test_script_fails_isolated_when_a_fixture_is_perturbed(bundle: Path) -> None:
    """Check that script fails isolated when a fixture is perturbed."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / "outputs_contract.parquet"
    frame = pl.read_parquet(path)
    frame = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 20)
        .then(pl.col("power_fcst_p50") + 0.5)
        .otherwise(pl.col("power_fcst_p50"))
        .alias("power_fcst_p50")
    )
    frame.write_parquet(path)
    (bundle / "manifest.json").unlink()
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(bundle), str(SYNTHETIC_ROWS_PER_FARM)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_check_fails_when_a_night_row_holds_a_value(bundle: Path, check: ModuleType) -> None:
    """Check that a value on a row where the model did not run fails the null-mask check."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / "calibrator_inputs.parquet"
    frame = pl.read_parquet(path)
    night = frame.filter(pl.col("raw__ghi_sd").is_null())
    assert night.height > 0
    first_night = night["valid_time"][0]
    frame.with_columns(
        pl.when(pl.col("valid_time") == first_night)
        .then(0.5)
        .otherwise(pl.col("raw__ghi_sd"))
        .alias("raw__ghi_sd")
    ).write_parquet(path)
    with pytest.raises(AssertionError, match="values on rows where it did not"):
        run_check(check=check, folder=bundle)


def test_check_fails_when_a_day_row_is_null(bundle: Path, check: ModuleType) -> None:
    """Check that a null on a row where the model ran fails the check."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / "weather_to_power_quantiles.parquet"
    frame = pl.read_parquet(path)
    day = frame.filter(pl.col("mean__p50").is_not_null())
    first_day = day["valid_time"][0]
    frame.with_columns(
        pl.when(pl.col("valid_time") == first_day)
        .then(None)
        .otherwise(pl.col("mean__p50"))
        .alias("mean__p50")
    ).write_parquet(path)
    with pytest.raises(AssertionError, match="nulls on rows where the model ran"):
        run_check(check=check, folder=bundle)


def test_check_fails_when_the_bundle_has_no_fixture_origin(bundle: Path, check: ModuleType) -> None:
    """Check that a bundle with no fixture origin, or too few, fails."""
    origins = sorted((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    assert len(check.fixture_origins(bundle=bundle)) == 4
    for folder in origins[1:]:
        shutil.rmtree(folder)
    with pytest.raises(AssertionError, match="fixture origins"):
        check.fixture_origins(bundle=bundle)
    shutil.rmtree(origins[0])
    with pytest.raises(AssertionError, match="0 fixture origins"):
        check.fixture_origins(bundle=bundle)


def test_script_fails_isolated_when_no_fixture_origin_exists(bundle: Path) -> None:
    """Check that the script run on a bundle without fixtures exits non-zero."""
    shutil.rmtree(bundle / "fixtures")
    (bundle / "manifest.json").unlink()
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(bundle)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_gelu_and_silu_match_their_definitions(check: ModuleType) -> None:
    """Check that gelu and silu match their definitions."""
    x = np.linspace(-4, 4, 41).astype(np.float32)
    assert np.allclose(check.silu(x=x), x / (1 + np.exp(-x)), atol=1e-6)
    erf = np.array([math.erf(float(v) / math.sqrt(2)) for v in x])
    assert np.allclose(check.gelu(x=x), 0.5 * x * (1 + erf), atol=1e-6)


def test_forward_rejects_an_unknown_activation(check: ModuleType) -> None:
    """Check that forward rejects an unknown activation."""
    weights = random_weights(rng=np.random.default_rng(1), shape=(3, 4, 2))
    with pytest.raises(ValueError, match="unknown activation"):
        check.forward(x=np.zeros((2, 3)), weights=weights, activation="relu")


def test_climatology_is_clipped_sorted_and_zero_at_night(check: ModuleType) -> None:
    """Check that climatology is clipped sorted and zero at night."""
    config = make_config()
    table = climatology_table().with_columns(p99=pl.lit(100.0), p1=pl.lit(5.0))
    rows = pl.DataFrame(
        {
            "valid_time": pl.Series(
                [
                    datetime(2026, 6, 25, 12, 30, tzinfo=UTC),
                    datetime(2026, 6, 25, 23, 30, tzinfo=UTC),
                ]
            ).dt.replace_time_zone("UTC"),
            "daylight": [True, False],
        }
    )
    values = check.climatology_megawatts(table=table, rows=rows, scale=SCALE_MW, config=config)
    assert values[0].max() == pytest.approx(CAP * SCALE_MW)
    assert (np.diff(values[0]) >= 0).all()
    assert (values[1] == 0.0).all()


def test_tolerances_equal_productions_value_of_2e_5(check: ModuleType) -> None:
    """Check the quantile and contract tolerances, fixed before any real run."""
    assert check.QUANTILE_TOLERANCE == 2e-5
    assert check.HARD_BOUND == 5e-4
    assert check.SHARE_WITHIN_TOLERANCE_MIN == 0.95


def test_load_weights_maps_state_dict_names_to_short_names(
    tmp_path: Path, check: ModuleType
) -> None:
    """Check that `net.*`, `body.*`, and `head.*` layers load as `w0` to `b2`."""
    rng = np.random.default_rng(2)
    for stage, layers in (("weather_to_power", A2_LAYERS), ("calibrator", CAL_LAYERS)):
        arrays = random_weights(rng=rng, shape=(3, 4, 2))
        folder = tmp_path / stage
        (folder / "weights").mkdir(parents=True)
        np.savez(
            folder / "weights" / "seed7.npz",
            **{layer: arrays[short] for short, layer in zip(SHORT, layers, strict=True)},
        )
        loaded = check.load_weights(folder=folder)
        assert list(loaded) == [7]
        assert all(np.array_equal(loaded[7][k], arrays[k]) for k in SHORT)


def test_the_mixture_centre_is_passed_through_float32(check: ModuleType) -> None:
    """Check that `pl_mean` is cast to float32 before it centres the mixture."""
    rng = np.random.default_rng(3)
    weights = random_weights(rng=rng, shape=(11, 64, 9))
    section = make_config()["components"][COMPONENT]["weather_to_power"]
    x = rng.normal(size=(5, 11))
    mu = np.full(5, 0.123456789012345)
    _, before, _ = check.a2_quantiles(x_std=x, mu=mu, weights=weights, section=section)
    _, before32, _ = check.a2_quantiles(
        x_std=x, mu=mu.astype(np.float32).astype(np.float64), weights=weights, section=section
    )
    assert np.array_equal(before, before32)
    _, wide, _ = check.a2_quantiles(x_std=x, mu=mu + 1e-9, weights=weights, section=section)
    assert np.array_equal(before, wide)


def first_origin(*, bundle: Path) -> Path:
    """Return the folder of one fixture origin of a synthetic bundle."""
    return next((bundle / "fixtures" / COMPONENT).glob("origin=*"))


def test_stage_keys_pass_on_a_synthetic_bundle(bundle: Path, check: ModuleType) -> None:
    """Check that every file has the contract file's keys and the stated rows per farm."""
    origin = first_origin(bundle=bundle)
    rows = check.check_stage_keys(origin=origin, rows_per_farm=SYNTHETIC_ROWS_PER_FARM)
    assert rows == SYNTHETIC_ROWS_PER_FARM


def test_stage_keys_fail_when_the_rows_per_farm_is_not_671(bundle: Path, check: ModuleType) -> None:
    """Check that the production row count of 671 per farm is the default."""
    assert check.ROWS_PER_FARM == 671
    with pytest.raises(AssertionError, match="exactly 671 rows"):
        check.check_stage_keys(origin=first_origin(bundle=bundle))


@pytest.mark.parametrize(
    "name", ["weather_to_power_quantiles.parquet", "calibrator_inputs.parquet"]
)
def test_stage_keys_fail_when_a_stage_file_lacks_a_row(
    bundle: Path, check: ModuleType, name: str
) -> None:
    """Check that a stage file with one row fewer fails."""
    path = first_origin(bundle=bundle) / name
    pl.read_parquet(path).slice(1).write_parquet(path)
    with pytest.raises(AssertionError, match=f"{name}: farms without exactly"):
        check.check_stage_keys(
            origin=first_origin(bundle=bundle), rows_per_farm=SYNTHETIC_ROWS_PER_FARM
        )


def test_stage_keys_fail_when_a_stage_file_has_other_keys(bundle: Path, check: ModuleType) -> None:
    """Check that a stage file with the right count but a shifted key fails."""
    origin = first_origin(bundle=bundle)
    path = origin / "calibrator_quantiles.parquet"
    frame = pl.read_parquet(path)
    shifted = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("valid_time") + timedelta(days=30))
        .otherwise(pl.col("valid_time"))
        .alias("valid_time")
    )
    shifted.write_parquet(path)
    with pytest.raises(AssertionError, match="keys differ from outputs_contract"):
        check.check_stage_keys(origin=origin, rows_per_farm=SYNTHETIC_ROWS_PER_FARM)


def day_frame(*, rows: int) -> pl.DataFrame:
    """Return `rows` daylight rows of one farm."""
    start = datetime(2026, 6, 24, tzinfo=UTC)
    return pl.DataFrame(
        {
            "time_series_id": [1] * rows,
            "valid_time": [start + timedelta(minutes=30 * i) for i in range(rows)],
        }
    )


def add_gaps(
    *, check: ModuleType, rows: int, gaps: dict[int, float], columns: int = 1
) -> tuple[Any, pl.DataFrame]:
    """Add a column set whose stored values are 0.5 and whose rows in `gaps` differ by the gap."""
    tally = check.GapTally()
    keys = day_frame(rows=rows)
    mine = np.full((rows, columns), 0.5)
    for row, gap in gaps.items():
        mine[row, 0] += gap
    tally.add(
        columns=[f"col{j}" for j in range(columns)],
        mine=mine,
        stored=np.full((rows, columns), 0.5),
        keys=keys,
    )
    return tally, keys


def test_one_row_at_3e_4_among_many_passes_both_parts_of_the_rule(check: ModuleType) -> None:
    """Check that one row 3e-4 away passes the hard bound and the 95% share."""
    tally, keys = add_gaps(check=check, rows=1000, gaps={7: 3e-4})
    summary = tally.finish(daylight_rows=keys.height)
    assert summary["rows_above_by_column"] == {"col0": 1}
    assert summary["entries"][0]["gap"] == pytest.approx(3e-4)


def test_more_than_5_percent_of_rows_above_2e_5_fails_the_share(check: ModuleType) -> None:
    """Check that 51 of 1000 rows above 2e-5 fail the 95% share, and 50 pass."""
    tally, keys = add_gaps(check=check, rows=1000, gaps=dict.fromkeys(range(50), 3e-5))
    assert tally.finish(daylight_rows=keys.height)["rows_above_total"] == 50
    tally, keys = add_gaps(check=check, rows=1000, gaps=dict.fromkeys(range(51), 3e-5))
    with pytest.raises(AssertionError, match=r"col0: 51 of 1000 rows \(5.10%\).*fewer than 95%"):
        tally.finish(daylight_rows=keys.height)


def test_a_gap_of_6e_4_on_one_row_fails_the_hard_bound(check: ModuleType) -> None:
    """Check that one row 6e-4 away fails, and the message names the row and the column."""
    tally, keys = add_gaps(check=check, rows=1000, gaps={7: 6e-4})
    with pytest.raises(
        AssertionError, match=r"col0: row of series 1 at 2026-06-24 03:30.*hard bound"
    ):
        tally.finish(daylight_rows=keys.height)


def test_a_nan_value_fails_the_hard_bound(check: ModuleType) -> None:
    """Check that a missing recomputed value cannot slip through as a small gap."""
    tally, keys = add_gaps(check=check, rows=100, gaps={3: float("nan")})
    with pytest.raises(AssertionError, match="hard bound"):
        tally.finish(daylight_rows=keys.height)


def test_the_printed_list_is_capped_at_20_but_the_counts_are_full(
    check: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that 30 rows above 2e-5 print 20 entries, count 30, and record all 30."""
    gaps = {i: 3e-5 + i * 1e-7 for i in range(30)}
    tally, keys = add_gaps(check=check, rows=10_000, gaps=gaps)
    capsys.readouterr()
    summary = tally.finish(daylight_rows=keys.height)
    printed = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("    1 2026-")
    ]
    assert len(printed) == check.PRINTED_ROWS == 20
    assert summary["rows_above_by_column"]["col0"] == 30
    assert summary["rows_above_total"] == 30
    assert len(summary["entries"]) == 30
    assert summary["entries"][0]["gap"] > summary["entries"][-1]["gap"]


def test_the_summary_holds_at_most_100_entries_with_four_fields(check: ModuleType) -> None:
    """Check the four fields of an entry and the cap of 100 entries."""
    tally, keys = add_gaps(check=check, rows=10_000, gaps=dict.fromkeys(range(300), 3e-5))
    entries = tally.finish(daylight_rows=keys.height)["entries"]
    assert len(entries) == 100
    assert set(entries[0]) == {"time_series_id", "valid_time", "column", "gap"}


def test_the_rule_applies_to_each_column_separately(check: ModuleType) -> None:
    """Check that the share is counted per column: 3% in each of two columns passes."""
    tally = check.GapTally()
    keys = day_frame(rows=1000)
    mine = np.full((1000, 2), 0.5)
    mine[:30, 0] += 3e-5
    mine[500:530, 1] += 3e-5
    tally.add(columns=["a", "b"], mine=mine, stored=np.full((1000, 2), 0.5), keys=keys)
    summary = tally.finish(daylight_rows=1000)
    assert summary["rows_above_by_column"] == {"a": 30, "b": 30}
    assert summary["rows_above_total"] == 60


def test_check_origin_returns_the_summary_and_a_clean_bundle_has_no_rows_above(
    bundle: Path, check: ModuleType
) -> None:
    """Check that the synthetic bundle's summary has the counts for every compared column."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    config = json.loads((bundle / "config.json").read_text())
    farms = {1: json.loads((bundle / "farms.json").read_text())["farms"][0]}
    base = bundle / "components" / COMPONENT
    weights = {
        "weather_to_power": check.load_weights(folder=base / "weather_to_power"),
        "calibrator": check.load_weights(folder=base / "calibrator"),
    }
    _, summary = check.check_origin(
        bundle=bundle,
        origin=origin,
        config=config,
        farms=farms,
        weights=weights,
        rows_per_farm=SYNTHETIC_ROWS_PER_FARM,
    )
    counts = summary["rows_above_by_column"]
    assert summary["rows_above_total"] == 0
    assert "weather_to_power mean__p50" in counts
    assert "calibrator seed8070__p50" in counts
    assert "calibrator input raw__q50_frac" in counts
    assert f"calibrator input raw__{OFFSET_COLUMNS[0]}" in counts
    assert "contract power_fcst_p50" in counts
    assert summary["entries"] == []


def test_a_single_perturbed_row_of_3e_4_passes_and_of_6e_4_fails_end_to_end(
    bundle: Path, check: ModuleType
) -> None:
    """Check the rule through the whole check: a 3e-4 shift passes, a 6e-4 shift fails."""
    origin = next((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    path = origin / "calibrator_quantiles.parquet"
    frame = pl.read_parquet(path).filter(pl.col("mean__p50").is_not_null())
    key = {"valid_time": frame["valid_time"][frame.height // 2].isoformat()}
    original = pl.read_parquet(path)
    perturb_row(path=path, column="mean__p50", key=key, step=3e-4)
    run_check(check=check, folder=bundle)
    original.write_parquet(path)
    perturb_row(path=path, column="mean__p50", key=key, step=6e-4)
    with pytest.raises(AssertionError, match="hard bound"):
        run_check(check=check, folder=bundle)


def perturb_row(*, path: Path, column: str, key: dict, step: float) -> None:
    """Add `step` to `column` of the row of `path` whose valid time is the key's."""
    frame = pl.read_parquet(path)
    frame.with_columns(
        pl.when(pl.col("valid_time") == datetime.fromisoformat(key["valid_time"]))
        .then(pl.col(column) + step)
        .otherwise(pl.col(column))
        .alias(column)
    ).write_parquet(path)
