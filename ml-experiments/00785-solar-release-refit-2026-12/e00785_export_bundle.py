# ruff: noqa: E402
"""Export experiment 785's 2026-12 solar release as a bundle for production's solar forecaster.

The layout is the one agreed with production on 2026-12-11 (format 2, forecast type `solar`). The
script reads the 20 network states of the release refit (seeds 100 to 119, trained under torch
2.14.1), the climatology tables and capacity scales stored beside them, and the merged arm PM
inputs, and writes `bundle/2026-12/` in experiment 785's data folder. Another torch version, chosen
with `E00785_TORCH`, writes `bundle/2026-12-torch-VERSION/`:

- `manifest.json`, `config.json`, `farms.json`, and `reference_check.py`;
- `components/solar_plp/`: `columns.json`, `standardisers.json`, `weights/seed<N>.npz` with
  `weights_index.json`, and `climatology/<time_series_id>.parquet`;
- `fixtures/solar_plp/origin=<date>/`: for four origins, the raw ensemble rows of the run, the
  half-hourly values of every member, the input matrix, each seed's outputs, and the contract's
  megawatts.

**The fixtures come from the exported arrays.** Every network output is computed from the arrays
that are then written to `weights/seed<N>.npz`, and from the standardiser of `standardisers.json`
and the order of `columns.json`, through experiment 666's
`MixtureHead` and a numpy bisection on the mixture's cumulative distribution that uses
`scipy.special.ndtr`, as experiment 666's read-out does. Production's own read-out is not used.
The half-hourly values and the inputs come from experiment 745's functions, which call production's
`_upsample_nwp_to_half_hourly` on each of the 51 members.

**Checks recorded in the manifest.** The script compares its read-out with experiment 666's
`mixture_quantiles`, compares the exported networks at cap 1.0 with the stored fit tables of all 20
seeds on every release row, compares each fixture's inputs with the stored merged inputs, and runs
the bundle's `reference_check.py` with Python's isolated mode (`-I`). It refuses to run when the
research checkout has uncommitted changes under `ml-experiments/` or `docs/`, so the recorded
commit names this code. The bundle is written to `bundle/2026-12.partial` and renamed on
success; a rerun refuses when `bundle/2026-12` is not empty.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug>:\
ml-experiments/00745-<slug>:ml-experiments/00775-<slug>:ml-experiments/00785-<slug> \
        OMP_NUM_THREADS=1 .venv-torch-2.14.1/bin/python e00785_export_bundle.py
"""

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as fit
import e00666_solar_inputs as old
import e00745_solar_inputs as base  # ty: ignore[import-not-found]
import e00775_common as labels  # ty: ignore[import-not-found]
import e00785_climatology as clim  # ty: ignore[import-not-found]
import e00785_extend_inputs as ext  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
import pvlib
import scipy
import torch  # ty: ignore[import-not-found]
from contracts.common import DELIVERY_QUANTILES
from scipy.special import ndtr
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12"
TORCH_VERSION: Final[str] = os.environ.get("E00785_TORCH", "2.14.1")
"""The torch version of the fits to export; the interpreter must run this version."""
RUN_DIR: Final[Path] = EXPERIMENT_DIR / "runs" / f"torch-{TORCH_VERSION}" / "release"
INPUT_DIR: Final[Path] = EXPERIMENT_DIR / "shared" / "solar_inputs_release" / "PM"
BUNDLE_NAME: Final[str] = (
    "2026-12" if TORCH_VERSION == "2.14.1" else f"2026-12-torch-{TORCH_VERSION}"
)
BUNDLE_DIR: Final[Path] = EXPERIMENT_DIR / "bundle" / BUNDLE_NAME
PARTIAL_DIR: Final[Path] = EXPERIMENT_DIR / "bundle" / f"{BUNDLE_NAME}.partial"
REPO_DIR: Final[Path] = Path(__file__).resolve().parents[2]
REFERENCE_SCRIPT: Final[Path] = Path(__file__).with_name("e00785_bundle_reference_check.py")
REFIT: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
CUTOFF: Final[datetime] = REFIT - timedelta(days=1)
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
QUANTILE_CAP: Final[float] = 1.025
BISECTION_STEPS: Final[int] = 40
BISECTION_HALF_WIDTH: Final[float] = 2.0
LOG_STD_CLAMP: Final[tuple[float, float]] = (-6.0, 1.0)
STD_FLOOR: Final[float] = 1e-6
LEVELS: Final[list[float]] = list(DELIVERY_QUANTILES)
LEVEL_COLUMNS: Final[list[str]] = list(clim.LEVEL_COLUMNS)
RUN_ROWS: Final[int] = 672
MODEL_LAST_LEAD_HOURS: Final[float] = 347.5
CONTRACT_LAST_LEAD_HOURS: Final[float] = 371.5
STORED_TOLERANCE: Final[float] = 1e-5
INPUT_TOLERANCE: Final[float] = 1e-5
SUMMER_RUNS: Final[tuple[datetime, datetime]] = (
    datetime(2026, 6, 1, tzinfo=UTC),
    datetime(2026, 7, 31, tzinfo=UTC),
)
WINTER_RUNS: Final[tuple[datetime, datetime]] = (
    datetime(2025, 12, 1, tzinfo=UTC),
    datetime(2026, 2, 28, tzinfo=UTC),
)
CLOCK_CHANGE_RUN: Final[datetime] = datetime(2026, 10, 25, tzinfo=UTC)
STALE_RUN: Final[datetime] = datetime(2026, 12, 5, tzinfo=UTC)
"""The four fixture runs: the brightest summer run and the dullest winter run by `pick_runs`'s
rule, the run of the day the clocks went back, and a run used a day after it was made."""


def sha256(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(*, path: Path, content: dict) -> None:
    """Write `content` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def git_state() -> dict[str, str]:
    """Return the research checkout's commit, and raise when the code under it has changed."""
    run = ["git", "-C", str(REPO_DIR)]
    dirty = subprocess.run(
        [*run, "status", "--porcelain", "--", "ml-experiments", "docs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        msg = f"uncommitted changes under ml-experiments or docs:\n{dirty}"
        raise RuntimeError(msg)
    commit = subprocess.run(
        [*run, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"research_git": commit}


def pinned_production_commit() -> str:
    """Return the commit of `ml_core` that `uv.lock` pins."""
    lock = (REPO_DIR / "uv.lock").read_text()
    match = re.search(
        r'name = "ml-core"\n.*?source = \{ git = "[^"]*#([0-9a-f]{40})"', lock, re.DOTALL
    )
    if match is None:
        msg = "uv.lock has no git pin for ml-core"
        raise ValueError(msg)
    return match.group(1)


def library_versions() -> dict[str, str]:
    """Return the live library versions, and raise unless they match the run's environment file."""
    live = {
        "python": sys.version.split()[0],
        "torch": torch.__version__.split("+")[0],
        "numpy": np.__version__,
        "polars": pl.__version__,
        "pvlib": pvlib.__version__,
        "scipy": scipy.__version__,
        "uv_lock_sha256": sha256(path=REPO_DIR / "uv.lock"),
    }
    recorded = json.loads((RUN_DIR / "environment.json").read_text())
    for name, value in live.items():
        if recorded[name] != value:
            msg = f"{name}: the run was made with {recorded[name]} and this is {value}"
            raise RuntimeError(msg)
    return live


def altitude_of(*, farm: dict) -> float:
    """Return the altitude in metres that pvlib's `Location` looks up for a farm."""
    return float(pvlib.location.Location(farm["latitude"], farm["longitude"]).altitude)


def spa_constants() -> dict:
    """Return the defaults of pvlib's solar-position call, which fix the apparent zenith."""
    parameters = inspect.signature(pvlib.solarposition.get_solarposition).parameters
    spa = inspect.signature(pvlib.solarposition.spa_python)
    return {
        "function": "pvlib.solarposition.get_solarposition via pvlib.location.Location",
        "defaults": {
            name: parameters[name].default
            for name in ("temperature", "method")
            if name in parameters
        },
        "delta_t_seconds": spa.parameters["delta_t"].default,
        "atmos_refract_degrees": spa.parameters["atmos_refract"].default,
        "delta_t_note": (
            "get_solarposition passes no delta_t, so spa_python's default applies; "
            "an atmos_refract of None means pvlib's built-in 0.5667 degrees"
        ),
        "pressure": (
            "a pressure of None is replaced by pvlib's alt2pres of the farm's altitude, which "
            "Location looks up from pvlib's bundled map; farms.json records both per farm"
        ),
        "evaluated_at": "the half-hour's end label minus 15 minutes, UTC",
        "daylight_when": "apparent_zenith below 90 degrees",
    }


def load_states() -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Return every seed's layer arrays, and the standardiser, which every seed must share."""
    states: dict[int, dict[str, np.ndarray]] = {}
    mean = std = None
    for seed in SEEDS:
        path = RUN_DIR / "models" / "PM30" / f"solar_PLP_PM30_{REFIT:%Y-%m-%d}_seed{seed}.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        arrays = {k: v.numpy().astype(np.float32) for k, v in saved["state"].items()}
        states[seed] = {
            "w0": arrays["net.0.weight"],
            "b0": arrays["net.0.bias"],
            "w1": arrays["net.2.weight"],
            "b1": arrays["net.2.bias"],
            "w2": arrays["net.4.weight"],
            "b2": arrays["net.4.bias"],
        }
        this_mean, this_std = np.array(saved["mean"]), np.array(saved["std"])
        if mean is None or std is None:
            mean, std = this_mean, this_std
        elif not (np.array_equal(mean, this_mean) and np.array_equal(std, this_std)):
            msg = f"seed {seed} has a different standardiser from seed {SEEDS[0]}"
            raise AssertionError(msg)
    assert mean is not None
    assert std is not None
    if (std < STD_FLOOR).any():
        msg = "a standard deviation is below the floor"
        raise AssertionError(msg)
    return states, mean, std


def model_of(*, arrays: dict[str, np.ndarray]) -> network.MixtureHead:
    """Return experiment 666's network with the arrays of one exported seed loaded, on the CPU."""
    model = network.MixtureHead(len(fit.COLUMNS))
    names = {
        "w0": "net.0.weight",
        "b0": "net.0.bias",
        "w1": "net.2.weight",
        "b1": "net.2.bias",
        "w2": "net.4.weight",
        "b2": "net.4.bias",
    }
    model.load_state_dict({names[k]: torch.from_numpy(v.copy()) for k, v in arrays.items()})
    return model.eval()


def read_out(
    *, model: network.MixtureHead, x_std: np.ndarray, levels: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 9 raw outputs and the quantile offsets (raw outputs in float32, offsets float64).

    Args:
        model: One seed's network.
        x_std: The standardised inputs, shape (rows, 18), in float64.
        levels: The quantile levels.

    Returns:
        The raw outputs, shape (rows, 9), and the offsets of the mixture's quantiles from its
        centre, shape (rows, levels), found by `BISECTION_STEPS` of bisection over
        `BISECTION_HALF_WIDTH`.
    """
    x_t = torch.tensor(x_std, dtype=torch.float32)
    with torch.no_grad():
        raw = model.net(x_t).numpy()
        log_w, mean, std = model.parameters_of(x_t)
    w, mean, std = (t.numpy().astype(np.float64) for t in (log_w.exp(), mean, std))
    out = np.empty((len(w), len(levels)))
    for k, level in enumerate(levels):
        lo, hi = np.full(len(w), -BISECTION_HALF_WIDTH), np.full(len(w), BISECTION_HALF_WIDTH)
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            below = (w * ndtr((mid[:, None] - mean) / std)).sum(axis=1) < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, k] = 0.5 * (lo + hi)
    return raw, out


def clamp_and_sort(*, quantiles: np.ndarray, cap: float) -> np.ndarray:
    """Return each row's quantiles clamped to 0 to `cap` and sorted."""
    return np.sort(np.clip(quantiles, 0.0, cap), axis=1)


@contextmanager
def pinned_window(*, run: datetime) -> Generator[None]:
    """Pin experiment 666's window constants to one run, and restore them afterwards."""
    saved = (common.ENS_START, common.SOLAR_INIT_END, common.SOLAR_GRID_END)
    common.ENS_START = run  # ty: ignore[invalid-assignment]
    common.SOLAR_INIT_END = run + timedelta(days=1)  # ty: ignore[invalid-assignment]
    common.SOLAR_GRID_END = run + timedelta(days=16)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        common.ENS_START, common.SOLAR_INIT_END, common.SOLAR_GRID_END = saved  # ty: ignore[invalid-assignment]


def store_cell(*, row: dict, cells: list[int]) -> int:
    """Return the ensemble store's H3 cell nearest a farm."""
    return old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=cells)


def build_run(*, row: dict, cell: int, run: datetime) -> dict:
    """Return one farm's native rows, half-hourly member values, and inputs for one 00 UTC run.

    Args:
        row: The farm's row of `pv_sites()`.
        cell: The farm's store cell.
        run: The 00 UTC run.

    Returns:
        A dict with `native` (the run's rows at the cell), `keys` and `values` (production's
        half-hourly members), `table` (672 half-hours with the 18 inputs, set only where the sun is
        up), and `sun` (zenith by end label to run + 16 days).
    """
    native = ext.read_native_window(cell=cell, first=run, last=run)
    if ext.complete_runs(native=native, first=run, last=run) != [run]:
        msg = f"the run {run:%Y-%m-%d} lacks a stamp with 51 members at cell {cell}"
        raise ValueError(msg)
    keys, values = base.upsample(
        native=native,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    with pinned_window(run=run):
        grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"])
        stamp_keys = (
            native.select("init_time", period_end="valid_time")
            .unique(maintain_order=True)
            .with_row_index("idx")
        )
        rows = pl.concat(base.day_tables(grid=grid, stamp_keys=stamp_keys)).filter(
            pl.col("init_time") == run
        )
    computed = base.production_inputs(rows=rows, keys=keys, values=values, spline=None)
    table = (
        rows.join(computed, on=["init_time", "time"], how="left", validate="1:1")
        .with_columns(lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0)
        .sort("time")
    )
    if table.height != RUN_ROWS or keys.height != RUN_ROWS:
        msg = f"run {run:%Y-%m-%d}: {table.height} half-hours and {keys.height} member rows"
        raise AssertionError(msg)
    return {
        "native": native,
        "keys": keys,
        "values": values,
        "table": table,
        "sun": grid.select("time", "zenith_deg"),
    }


def pick_runs() -> dict[str, datetime]:
    """Return the four fixture runs; the first two follow a brightness rule fixed in advance.

    The rule: for each run, take every farm's daylight half-hours 12 to 36 hours after the run,
    average the ensemble-mean shortwave of each farm, and average over the farms. The clear summer
    run has the largest value from 2026-06-01 to 2026-07-31, and the cloudy winter run has the
    smallest value from 2025-12-01 to 2026-02-28.
    """
    frames = [
        pl.read_parquet(INPUT_DIR / f"{s}.parquet")
        .filter(pl.col("daylight") & (pl.col("lead_hours") < 36.0))
        .group_by("init_time")
        .agg(pl.col("ghi_mean").mean().alias(s))
        for s in pv_sites()["site"].to_list()
    ]
    bright = frames[0]
    for frame in frames[1:]:
        bright = bright.join(frame, on="init_time", how="inner")
    sites = pv_sites()["site"].to_list()
    bright = bright.with_columns(mean=pl.mean_horizontal(sites)).sort("init_time")

    def extreme(*, window: tuple[datetime, datetime], largest: bool) -> datetime:
        inside = bright.filter(pl.col("init_time").is_between(*window))
        chosen = inside.sort("mean", descending=largest).row(0, named=True)
        return chosen["init_time"]

    return {
        "clear_summer": extreme(window=SUMMER_RUNS, largest=True),
        "cloudy_winter": extreme(window=WINTER_RUNS, largest=False),
        "clock_change": CLOCK_CHANGE_RUN,
        "stale_run": STALE_RUN,
    }


def climatology_rows(
    *, table: pl.DataFrame, sun: pl.DataFrame, run: datetime, origin: datetime
) -> pl.DataFrame:
    """Return the contract rows after the run's last lead, from the climatology table.

    Args:
        table: The farm's climatology table (`month`, `half_hour`, 13 level columns in MW).
        sun: The farm's `zenith_deg` by end label.
        run: The 00 UTC run the forecast is made from.
        origin: The contract's origin, 12:00 UTC.

    Returns:
        One row per end label from `run + 348 h` to the origin's last label, with the table's
        values clipped at 0 and set to 0 at night.
    """
    first = run + timedelta(hours=MODEL_LAST_LEAD_HOURS + 0.5)
    last = origin + timedelta(hours=RUN_ROWS * 0.5 - 0.5)
    labels_ = pl.DataFrame(
        {"valid_time": pl.datetime_range(first, last, interval="30m", time_zone="UTC", eager=True)}
    )
    return (
        labels_.join(
            sun.rename({"time": "valid_time"}), on="valid_time", how="left", validate="1:1"
        )
        .with_columns(
            month=pl.col("valid_time").dt.month().cast(pl.Int8),
            half_hour=(
                (pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30 - 1)
                % 48
            ).cast(pl.Int8),
            daylight=pl.col("zenith_deg") < 90.0,
        )
        .join(table, on=["month", "half_hour"], how="left", validate="m:1")
        .with_columns(
            pl.when(pl.col("daylight"))
            .then(pl.col(name).cast(pl.Float64).clip(lower_bound=0.0))
            .otherwise(0.0)
            .alias(name)
            for name in LEVEL_COLUMNS
        )
        .with_columns(
            source=pl.lit("climatology"),
            lead_hours=(pl.col("valid_time") - run).dt.total_minutes() / 60.0,
        )
        .select("valid_time", "lead_hours", "source", "daylight", *LEVEL_COLUMNS)
    )


def halfhourly_members(*, built: dict, time_series_id: int) -> pl.DataFrame:
    """Return every member's upsampled values, wind speed, physics-lite power, and cell temperature.

    Args:
        built: `build_run`'s result.
        time_series_id: The farm's series id.

    Returns:
        One row per half-hour and member (672 times 51), half-hour major.
    """
    keys, values = built["keys"], built["values"]
    n_members = common.MEMBERS
    wind = np.hypot(values["u10"], values["v10"])
    power, cell = old.physics_lite(ghi=values["ghi"], temp=values["temp"], wind=wind)
    times = np.repeat(keys["time"].to_numpy(), n_members)
    return pl.DataFrame(
        {
            "time_series_id": pl.Series(np.full(len(times), time_series_id), dtype=pl.Int32),
            "nwp_init_time": pl.Series(
                np.repeat(keys["init_time"].to_numpy(), n_members)
            ).dt.replace_time_zone("UTC"),
            "valid_time": pl.Series(times).dt.replace_time_zone("UTC"),
            "ensemble_member": pl.Series(np.tile(np.arange(n_members), keys.height), dtype=pl.Int8),
            **{name: array.reshape(-1) for name, array in values.items()},
            "wind_speed": wind.reshape(-1),
            "physics_lite_power": power.reshape(-1),
            "cell_temperature": cell.reshape(-1),
        }
    )


def input_matrix(
    *, table: pl.DataFrame, time_series_id: int, mean: np.ndarray, std: np.ndarray
) -> pl.DataFrame:
    """Return one farm's 672 half-hours with the raw and standardised inputs, null at night."""
    day = pl.col("daylight")
    raw = {
        f"raw__{c}": pl.when(day).then(pl.col(c).cast(pl.Float64)).otherwise(None)
        for c in fit.COLUMNS
    }
    return table.select(
        time_series_id=pl.lit(time_series_id).cast(pl.Int32),
        valid_time="time",
        lead_hours="lead_hours",
        daylight="daylight",
        **raw,
    ).with_columns(
        **{
            f"std__{c}": (pl.col(f"raw__{c}") - float(mean[i])) / float(std[i])
            for i, c in enumerate(fit.COLUMNS)
        }
    )


def check_inputs_against_stored(*, matrix: pl.DataFrame, site: str, run: datetime) -> float:
    """Return the largest relative difference of a fixture's inputs from the stored merged rows."""
    stored = pl.read_parquet(INPUT_DIR / f"{site}.parquet").filter(
        (pl.col("init_time") == run) & pl.col("daylight")
    )
    joined = matrix.filter(pl.col("daylight")).join(
        stored, left_on="valid_time", right_on="time", how="left", validate="1:1"
    )
    if joined.height != stored.height or joined["pl_mean"].null_count():
        msg = f"{site} {run:%Y-%m-%d}: {joined.height} fixture rows against {stored.height} stored"
        raise AssertionError(msg)
    worst = 0.0
    for c in fit.COLUMNS:
        a = joined[f"raw__{c}"].to_numpy()
        b = joined[c].cast(pl.Float64).to_numpy()
        difference = np.abs(a - b) / np.maximum(1.0, np.abs(b))
        if not np.isfinite(difference).all():
            msg = f"{site} {run:%Y-%m-%d}: column {c} has a non-finite difference"
            raise AssertionError(msg)
        worst = max(worst, float(difference.max()))
    if worst > INPUT_TOLERANCE:
        msg = f"{site} {run:%Y-%m-%d}: inputs differ from the stored rows by {worst:.2e}"
        raise AssertionError(msg)
    return worst


def write_origin(
    *,
    name: str,
    run: datetime,
    stale: bool,
    context: dict,
) -> dict:
    """Write one fixture origin's five files and return its summary for the manifest.

    Args:
        name: The origin's kind, such as `clear_summer`.
        run: The 00 UTC run the forecast is made from.
        stale: True when the contract origin is the day after the run, so the half-hours beyond
            the run's last lead come from the climatology table.
        context: Shared inputs: `farms`, `cells`, `states`, `mean`, `std`, `scales`, `tables`.

    Returns:
        The origin's name, run, origin time, and the largest input difference from the stored rows.
    """
    origin = run + timedelta(hours=36 if stale else 12)
    folder = PARTIAL_DIR / "fixtures" / "solar_plp" / f"origin={origin:%Y-%m-%d}"
    folder.mkdir(parents=True)
    natives, halves, matrices, builts = [], [], [], {}
    worst_input = 0.0
    for farm in context["farms"]:
        tsid, site = farm["time_series_id"], farm["site"]
        built = build_run(row=farm, cell=context["cells"][site], run=run)
        builts[site] = built
        natives.append(
            built["native"]
            .rename({"init_time": "nwp_init_time"})
            .with_columns(time_series_id=pl.lit(tsid).cast(pl.Int32))
            .select("time_series_id", pl.all().exclude("time_series_id"))
        )
        halves.append(halfhourly_members(built=built, time_series_id=tsid))
        matrix = input_matrix(
            table=built["table"], time_series_id=tsid, mean=context["mean"], std=context["std"]
        )
        matrices.append(matrix)
        worst_input = max(
            worst_input, check_inputs_against_stored(matrix=matrix, site=site, run=run)
        )
    pl.concat(natives).write_parquet(folder / "ens_native.parquet")
    pl.concat(halves).write_parquet(folder / "ens_halfhourly.parquet")
    matrix = pl.concat(matrices)
    matrix.write_parquet(folder / "input_matrix.parquet")
    daylight = matrix.filter(pl.col("daylight"))
    raw = daylight.select([f"raw__{c}" for c in fit.COLUMNS]).to_numpy().astype(np.float64)
    x_std = (raw - context["mean"]) / context["std"]
    mu = daylight["raw__pl_mean"].to_numpy()
    keys = daylight.select("time_series_id", "valid_time")
    native_frames, after_per_seed = [], []
    above_cap = 0
    for seed, arrays in context["states"].items():
        raw_out, offsets = read_out(model=model_of(arrays=arrays), x_std=x_std, levels=LEVELS)
        before = mu[:, None] + offsets
        after = clamp_and_sort(quantiles=before, cap=QUANTILE_CAP)
        after_per_seed.append(after)
        above_cap += int((before > QUANTILE_CAP).sum())
        native_frames.append(
            keys.with_columns(seed=pl.lit(seed).cast(pl.Int16))
            .with_columns(
                **{f"out{i}": pl.Series(raw_out[:, i], dtype=pl.Float32) for i in range(9)},
                **{f"before_{n}": pl.Series(before[:, k]) for k, n in enumerate(LEVEL_COLUMNS)},
                **{f"after_{n}": pl.Series(after[:, k]) for k, n in enumerate(LEVEL_COLUMNS)},
            )
            .select("seed", pl.all().exclude("seed"))
        )
    pl.concat(native_frames).write_parquet(folder / "outputs_native.parquet")
    served = np.sort(np.mean(after_per_seed, axis=0), axis=1)
    scale = np.array([context["scales"][i] for i in keys["time_series_id"].to_list()])
    served_frame = keys.with_columns(
        **{n: pl.Series(served[:, k] * scale) for k, n in enumerate(LEVEL_COLUMNS)}
    )
    contract = []
    for farm in context["farms"]:
        tsid, site = farm["time_series_id"], farm["site"]
        part = (
            builts[site]["table"]
            .filter(pl.col("time") >= origin)
            .select(
                time_series_id=pl.lit(tsid).cast(pl.Int32),
                valid_time="time",
                lead_hours="lead_hours",
                source=pl.lit("model"),
                daylight="daylight",
            )
            .join(served_frame, on=["time_series_id", "valid_time"], how="left", validate="1:1")
        )
        if part.filter(pl.col("daylight"))["p50"].null_count():
            msg = f"{site}: a daylight half-hour has no network output"
            raise AssertionError(msg)
        part = part.with_columns(pl.col(n).fill_null(0.0) for n in LEVEL_COLUMNS)
        if stale:
            extra = climatology_rows(
                table=context["tables"][tsid], sun=builts[site]["sun"], run=run, origin=origin
            ).with_columns(time_series_id=pl.lit(tsid).cast(pl.Int32))
            part = pl.concat([part, extra.select(part.columns)])
        if part.height != RUN_ROWS:
            msg = f"{site}: the contract file has {part.height} rows, not {RUN_ROWS}"
            raise AssertionError(msg)
        contract.append(part.sort("valid_time"))
    pl.concat(contract).write_parquet(folder / "outputs_contract.parquet")
    return {
        "name": name,
        "run_utc": f"{run:%Y-%m-%dT%H:%MZ}",
        "contract_origin_utc": f"{origin:%Y-%m-%dT%H:%MZ}",
        "from_previous_days_run": stale,
        "largest_relative_input_difference_from_stored": worst_input,
        "quantiles_above_cap_before_clamp_all_seeds": above_cap,
    }


def check_readout(*, arrays: dict[str, np.ndarray], x_std: np.ndarray, mu: np.ndarray) -> float:
    """Return the largest difference between this script's read-out and experiment 666's.

    Experiment 666's `mixture_quantiles` reads the 11 stored levels and floors at 0, so the
    comparison floors this script's offsets the same way and uses an infinite ceiling.
    """
    model = model_of(arrays=arrays)
    _, offsets = read_out(model=model, x_std=x_std, levels=list(common.LEVELS))
    batch = {
        "x": torch.tensor(x_std, dtype=torch.float32),
        "mu": torch.tensor(mu, dtype=torch.float32),
    }
    theirs = network.mixture_quantiles(model=model, batch=batch, ceiling=float("inf"))
    mu32 = mu.astype(np.float32).astype(np.float64)
    worst = float(np.max(np.abs(np.maximum(mu32[:, None] + offsets, 0.0) - theirs)))
    if worst > 1e-9:
        msg = f"the read-out differs from experiment 666's by {worst:.2e}"
        raise AssertionError(msg)
    return worst


def check_against_stored_fits(
    *, states: dict[int, dict[str, np.ndarray]], mean: np.ndarray, std: np.ndarray
) -> dict:
    """Compare the exported networks at cap 1.0 with the stored fit tables of every seed.

    Every daylight row of the runs from the refit on, for every farm and seed, is read out from the
    exported arrays and compared with the stored table's quantiles divided by the farm's scale.
    """
    frame = pl.concat(
        [
            pl.read_parquet(INPUT_DIR / f"{s}.parquet").filter(
                pl.col("daylight")
                & (pl.col("lead_hours") < fit.MAX_LEAD_HOURS)
                & (pl.col("init_time") >= REFIT)
            )
            for s in pv_sites()["site"].to_list()
        ]
    ).sort("time_series_id", "init_time", "time")
    x = frame.select(list(fit.COLUMNS)).to_numpy().astype(np.float64)
    x_std = (x - mean) / std
    mu = frame["pl_mean"].to_numpy().astype(np.float64)
    keys = frame.select("time_series_id", "init_time", "time")
    worst = 0.0
    for seed, arrays in states.items():
        _, offsets = read_out(
            model=model_of(arrays=arrays), x_std=x_std, levels=list(common.LEVELS)
        )
        mine = np.sort(
            np.minimum(np.maximum(mu[:, None] + offsets, 0.0), 1.0).astype(np.float32), axis=1
        )
        stored = keys.join(
            pl.read_parquet(
                RUN_DIR / "fits" / "PM30" / f"refit={REFIT:%Y-%m-%d}_seed={seed}.parquet"
            ),
            on=["time_series_id", "init_time", "time"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if stored["new_mw"].null_count():
            msg = f"seed {seed}: a release row has no stored fit row"
            raise AssertionError(msg)
        fraction = stored.select(common.QUANTILES).to_numpy() / stored["new_mw"].to_numpy()[:, None]
        worst = max(worst, float(np.max(np.abs(mine - fraction))))
    if worst > STORED_TOLERANCE:
        msg = f"the exported networks differ from the stored fit tables by {worst:.2e}"
        raise AssertionError(msg)
    return {"rows_per_seed": frame.height, "seeds": len(states), "largest_difference": worst}


def write_static_files(*, context: dict) -> dict:
    """Write the weights, standardisers, columns, climatology, and farms; return the checks."""
    component = PARTIAL_DIR / "components" / "solar_plp"
    (component / "weights").mkdir(parents=True)
    index = {}
    for seed, arrays in context["states"].items():
        file = f"seed{seed}.npz"
        np.savez(component / "weights" / file, **arrays)
        index[str(seed)] = {"file": file}
    write_json(
        path=component / "weights_index.json",
        content={
            "layers": "y = x @ w.T + b; w0 (64, 18), w1 (64, 64), w2 (9, 64); float32; GELU",
            "seeds": index,
        },
    )
    write_json(
        path=component / "columns.json",
        content={"columns": list(fit.COLUMNS), "source": "e00666_solar_fit.COLUMNS"},
    )
    write_json(
        path=component / "standardisers.json",
        content={
            "columns": list(fit.COLUMNS),
            "mean": context["mean"].tolist(),
            "std": context["std"].tolist(),
            "std_floor": STD_FLOOR,
            "rows": "the fit rows only, which exclude the 61-day stopping window",
        },
    )
    (component / "climatology").mkdir()
    for farm in context["farms"]:
        source = RUN_DIR / "climatology" / f"refit={REFIT:%Y-%m-%d}" / f"{farm['site']}.parquet"
        table = pl.read_parquet(source)
        expected = {"month": pl.Int8, "half_hour": pl.Int8, "n": pl.UInt32}
        if table.height != 576 or any(table.schema[k] != v for k, v in expected.items()):
            msg = f"{source}: {table.height} rows and schema {table.schema}"
            raise AssertionError(msg)
        if any(table.schema[n] != pl.Float32 for n in LEVEL_COLUMNS):
            msg = f"{source}: a level column is not Float32"
            raise AssertionError(msg)
        shutil.copyfile(source, component / "climatology" / f"{farm['time_series_id']}.parquet")
    farms = [
        {
            "time_series_id": farm["time_series_id"],
            "label": context["labels"][farm["time_series_id"]],
            "unit": "MW",
            "latitude": float(np.float32(farm["latitude"])),
            "longitude": float(np.float32(farm["longitude"])),
            "h3_cell": context["cells"][farm["site"]],
            "capacity_scale_mw": context["scales"][farm["time_series_id"]],
            "effective_capacity_mw": float(np.float32(farm["effective_capacity_mw"])),
            "altitude_m": altitude_of(farm=farm),
            "pressure_pa": float(pvlib.atmosphere.alt2pres(altitude_of(farm=farm))),
        }
        for farm in context["farms"]
    ]
    write_json(path=PARTIAL_DIR / "farms.json", content={"farms": farms})
    return {"climatology_cells_per_farm": 576}


def config_content() -> dict:
    """Return `config.json`'s content: the settings that production's solar forecaster reads."""
    return {
        "bundle_format_version": "2",
        "shared": {
            "native_origin_utc": "09:00",
            "contract_origin_utc": "12:00",
            "run_hour_utc": 0,
            "lead_hours": "the half-hour's end label minus the 00Z run, in hours",
            "end_label_lead_hours": {
                "first": 12.0,
                "last": MODEL_LAST_LEAD_HOURS,
                "rows": RUN_ROWS,
            },
            "contract_rows_per_farm_in_fixtures": RUN_ROWS,
            "origin_row": (
                "the half-hour whose end label equals the contract origin is in the fixtures "
                "(672 rows per farm) but production drops it, because the PowerForecast "
                "contract needs a valid time strictly after the origin, and writes 671 rows"
            ),
            "ens_members": common.MEMBERS,
            "ens_stamps_hours": [
                *range(0, common.THREE_HOURLY_UNTIL_HOURS + 1, 3),
                *range(150, 361, 6),
            ],
            "ens_variables": list(base.NATIVE),
            "derived_per_member": {
                "wind_speed": "hypot(u10, v10) after interpolation",
                "physics_lite_power": "clip(ghi / 1000 * (1 + gamma * (cell - 25)), 0, 1)",
                "cell_temperature": "temp + ghi / (u0 + u1 * wind)",
                "constants": {"u0": common.U0, "u1": common.U1, "gamma": common.GAMMA},
                "summaries": "mean and population standard deviation (ddof=0) over the members",
                "ensemble_means_only": ["longwave", "precipitation", "pressure_surface"],
            },
            "relative_humidity": {
                "formula": "Magnus, on the ensemble-mean temperature and dew point",
                "constants": [17.625, 243.04],
                "clip": [0.0, 100.0],
            },
            "daylight_rule": spa_constants(),
            "night": "every quantile is zero and the network is not run",
        },
        "components": {
            "solar_plp": {
                "quantile_levels": LEVELS,
                "quantile_columns": LEVEL_COLUMNS,
                "mixture_readout": {
                    "components": 3,
                    "centre": "pl_mean",
                    "log_std_clamp": list(LOG_STD_CLAMP),
                    "bisection_steps": BISECTION_STEPS,
                    "bisection_half_width": BISECTION_HALF_WIDTH,
                },
                "quantile_cap": QUANTILE_CAP,
                "post_processing": (
                    "each seed: clamp to 0 to quantile_cap and sort; average the seeds level by "
                    "level; sort again; multiply by capacity_scale_mw"
                ),
                "fixture_input_precision": (
                    "relative_humidity, longwave, precipitation, and pressure_surface are "
                    "float64 in the fixtures; the training store held them as float32"
                ),
                "arithmetic": (
                    "inputs standardised in float64 with a standard-deviation floor of "
                    f"{STD_FLOOR:g}; the forward pass in float32; the read-out in float64"
                ),
                "climatology": (
                    "used only beyond the run's last lead (347.5 h) when the run is a day old; "
                    "clip at 0 and zero at night"
                ),
                "training_provenance": {
                    "pooled_network_over_all_farms": True,
                    "farm_input": False,
                    "rows": "daylight half-hours with lead below 348 hours",
                    "target": "cleaned power over the per-refit capacity scale",
                    "epochs": fit.EPOCHS,
                    "batch": network.BATCH,
                    "learning_rate": network.LEARNING_RATE,
                    "weight_decay": network.WEIGHT_DECAY,
                    "stopping_window_days": fit.VALIDATION_DAYS,
                },
            }
        },
    }


def run_reference_check() -> dict:
    """Run the bundle's `reference_check.py` with an isolated interpreter and return its result."""
    result = subprocess.run(
        [sys.executable, "-I", str(PARTIAL_DIR / "reference_check.py"), str(PARTIAL_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout[-1500:], flush=True)
    if result.returncode != 0:
        msg = f"reference_check.py failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
        raise AssertionError(msg)
    lines = result.stdout.strip().splitlines()
    return {"passed": True, "largest_differences_by_origin": json.loads(lines[-2])}


def main() -> None:
    """Write the bundle, run every check, write the manifest, and rename the folder."""
    if BUNDLE_DIR.exists() and any(BUNDLE_DIR.iterdir()):
        msg = f"{BUNDLE_DIR} is not empty; the export refuses to overwrite it"
        raise FileExistsError(msg)
    if PARTIAL_DIR.exists():
        shutil.rmtree(PARTIAL_DIR)
    git = git_state()
    versions = library_versions()
    states, mean, std = load_states()
    sites = pv_sites()
    farms = sites.to_dicts()
    cells_all = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    ids = sites["time_series_id"].to_list()
    scales_by_site = json.loads(
        (RUN_DIR / f"capacity_scales_refit={REFIT:%Y-%m-%d}.json").read_text()
    )
    context = {
        "farms": farms,
        "cells": {f["site"]: store_cell(row=f, cells=cells_all) for f in farms},
        "states": states,
        "mean": mean,
        "std": std,
        "scales": {f["time_series_id"]: scales_by_site[f["site"]]["new_mw"] for f in farms},
        "labels": labels.farm_labels(time_series_ids=ids),
        "tables": {
            f["time_series_id"]: pl.read_parquet(
                RUN_DIR / "climatology" / f"refit={REFIT:%Y-%m-%d}" / f"{f['site']}.parquet"
            )
            for f in farms
        },
    }
    checks: dict = {"static": write_static_files(context=context)}
    sample = pl.read_parquet(INPUT_DIR / f"{farms[0]['site']}.parquet").filter(
        pl.col("daylight") & (pl.col("init_time") >= REFIT)
    )
    sample_x = sample.select(list(fit.COLUMNS)).to_numpy().astype(np.float64)[:2000]
    checks["readout_against_experiment_666"] = check_readout(
        arrays=states[SEEDS[0]],
        x_std=(sample_x - mean) / std,
        mu=sample["pl_mean"].to_numpy().astype(np.float64)[:2000],
    )
    checks["exported_networks_against_stored_fits_at_cap_1.0"] = check_against_stored_fits(
        states=states, mean=mean, std=std
    )
    picked = pick_runs()
    print("fixture runs:", {k: f"{v:%Y-%m-%d}" for k, v in picked.items()}, flush=True)
    origins = [
        write_origin(name=name, run=run, stale=name == "stale_run", context=context)
        for name, run in picked.items()
    ]
    write_json(path=PARTIAL_DIR / "config.json", content=config_content())
    shutil.copyfile(REFERENCE_SCRIPT, PARTIAL_DIR / "reference_check.py")
    checks["reference_check"] = run_reference_check()
    manifest = {
        "bundle_format_version": "2",
        "forecast_type": "solar",
        "model_release": 0,
        "network": "PLP",
        "arm": "PM",
        "experiment": 785,
        "refit_month": f"{REFIT:%Y-%m}",
        "refit_time_utc": REFIT.isoformat(),
        "training_cutoff_utc": CUTOFF.isoformat(),
        "training_cutoff_rule": (
            "training rows have a valid time before the cut-off and a run before the refit"
        ),
        **git,
        "pinned_production_package_commit": pinned_production_commit(),
        "library_versions": versions,
        "seeds": list(SEEDS),
        "quantile_cap": QUANTILE_CAP,
        "fixture_origins": origins,
        "export_checks": checks,
        "exported_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    files = sorted(p for p in PARTIAL_DIR.rglob("*") if p.is_file())
    manifest["sha256"] = {str(p.relative_to(PARTIAL_DIR)): sha256(path=p) for p in files}
    write_json(path=PARTIAL_DIR / "manifest.json", content=manifest)
    BUNDLE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if BUNDLE_DIR.exists():
        BUNDLE_DIR.rmdir()
    PARTIAL_DIR.rename(BUNDLE_DIR)
    print(f"wrote {BUNDLE_DIR}: {len(files)} files", flush=True)


if __name__ == "__main__":
    main()
