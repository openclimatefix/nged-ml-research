"""Export experiment 812's release as the format 2 bundle "Solar farm neural net v1".

The bundle is the layout agreed with production's solar serving session (format 2, forecast type
`solar`, component kind `solar_farm_nn_v1`). It has two stages: `weather_to_power` (research's arm
A2, 10 seeds) and `calibrator` (research's V-clean, 5 seeds). The script reads the networks that
`e00812_a2_release.py` and `e00812_calibrator_release.py` write, the climatology tables of
`--climatology`, and the local ensemble weather, and writes `bundle/` under experiment 812's data
folder only (`e00812_common.safe_output`):

- `manifest.json`, `config.json`, `farms.json`, `README.md`, and `reference_check.py`;
- `components/solar_farm_nn_v1/weather_to_power/` and `.../calibrator/`: `columns.json` (a list of
  `{"name": ...}`), `standardisers.json`, and `weights/seed<N>.npz` (N is 310 to 319 for A2 and
  8070 to 8074 for the calibrator, the seeds in the manifest), whose arrays carry the `state_dict`
  names (`net.0.weight` to `net.4.bias`, `body.0.weight` to `head.bias`);
- `components/solar_farm_nn_v1/climatology/<time_series_id>.parquet`;
- `fixtures/solar_farm_nn_v1/origin=<date>/` for four origins (summer, winter, clock change, stale
  run): `ens_halfhourly.parquet` (the 51 members, which `reference_check.py` reads),
  `weather_to_power_inputs.parquet`, `weather_to_power_quantiles.parquet`,
  `calibrator_inputs.parquet`, `calibrator_quantiles.parquet`, and `outputs_contract.parquet`.
  Every file but the members is keyed by `time_series_id` and `valid_time`, for the half-hours
  strictly after the origin. The quantile files hold `seed<N>__p1` to `seed<N>__p99`, each seed's
  raw outputs, and `mean__p1` to `mean__p99` (the sorted seed mean). In the four stage files every
  input and quantile column is null exactly on the rows where the model did not run (night rows,
  lead above 347.5 hours, or a non-finite input), and non-null on every row where it ran
  (`config.json`, `shared.fixtures.null_mask`).

**Expected files of the other scripts** (the constants below name them):

- `A2_DIR/models/A2/solar_PLP_A2_2026-12-01_seed<310..319>.pt`: experiment 795's payload, a dict
  with `state` (the state dictionary of experiment 666's `MixtureHead` with 11 inputs), `mean`,
  `std`;
- the A2 levels table of `e00812_a2_release.py --levels`, from which `power_scale_mw` is read;
- `CALIBRATOR_DIR/models/seed=<8070..8074>.pt`: a bare `state_dict` of experiment 807's
  `Calibrator` (21 inputs) with a sibling `seed=<N>.standardiser.json` holding `mean` and `std`.

**Checks.** The export compares the exported networks' read-out with experiment 785's, cross-checks
each farm's `power_scale_mw` and climatology table against experiment 785's stored files, compares
production's sun-position call (`pvlib.spa.solar_position` with production's constants) with
research's `Location.get_solarposition` at every fixture half-hour, and runs the
bundle's `reference_check.py` with Python's isolated mode (`-I`). It refuses to run when the
research checkout has uncommitted changes under `ml-experiments/` or `docs/` (except in a smoke
test), when the pinned checkout of experiment 807 is not at `PINNED_807_COMMIT`, and when the
target folder is not empty. The bundle is written to `bundle.partial` and renamed on success.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    export E00812_807_DIR=<read-only checkout of experiment 807's branch at PINNED_807_COMMIT>
    .venv/bin/python e00812_export_bundle.py --climatology   # the climatology tables and gate
    .venv/bin/python e00812_export_bundle.py                 # the bundle
"""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import numpy as np
import polars as pl
from contracts.common import DELIVERY_QUANTILES, quantile_label

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
EXCLUSION_PREFIX: Final[str] = "excluded ill-conditioned quantiles by origin: "
"""The start of the line of `reference_check.py`'s output that holds the exclusion summary."""
PINNED_807_COMMIT: Final[str] = "cb90043ba8ba93d3efc36e5187969a513562ba9e"
MAIN_807_MERGE_COMMIT: Final[str] = "ffa3ab014"
EXPERIMENT_807_STATEMENT: Final[str] = (
    "Experiment 807's code was run from its reviewed pull-request commit "
    f"{PINNED_807_COMMIT[:9]}. The pull request was later squash-merged into main as "
    f"{MAIN_807_MERGE_COMMIT}. Experiment 807's top-level Python files in main differ from "
    f"{PINNED_807_COMMIT[:9]} only in docstrings and one test string, and the code is "
    "AST-identical."
)
FOLDER_807: Final[str] = "00807-solar-calibrator-coverage-loss"
EXPERIMENT_PREFIXES: Final[tuple[str, ...]] = (
    "00666",
    "00742",
    "00743",
    "00744",
    "00745",
    "00775",
    "00782",
    "00785",
    "00788",
    "00791",
    "00792",
    "00795",
    "00796",
    "00808",
)
STUDY_FOLDERS: Final[tuple[str, ...]] = ("weather_downloads", "stage1_pilot")
REQUIRED_ATTRIBUTES: Final[dict[str, tuple[str, ...]]] = {
    "e00812_common": (
        "A2_DIR",
        "A2_SEEDS",
        "BUNDLE_DIR",
        "BUNDLE_NAME",
        "CALIBRATOR_DIR",
        "CALIBRATOR_SEED_BASE",
        "CALIBRATOR_SEEDS",
        "CLIMATOLOGY_DIR",
        "COMPONENT_KIND",
        "CONTRACT_LAST_LEAD_HOURS",
        "CUTOFF",
        "DATA_DIR",
        "EXPERIMENT_DIRS",
        "MAX_LEAD_HOURS",
        "MODEL_LAST_LEAD_HOURS",
        "QUANTILE_CAP",
        "REFIT",
        "REFIT_MONTH",
        "SMOKE",
        "safe_output",
    ),
    "e00785_export_bundle": (
        "RUN_ROWS",
        "altitude_of",
        "build_run",
        "climatology_rows",
        "halfhourly_members",
        "pick_runs",
        "read_out",
        "spa_constants",
        "store_cell",
    ),
    "e00785_climatology": ("LEVEL_COLUMNS", "climatology"),
    "e00666_common": (
        "ENS_START",
        "GAMMA",
        "LEVELS",
        "MEMBERS",
        "THREE_HOURLY_UNTIL_HOURS",
        "U0",
        "U1",
    ),
    "e00666_network": ("MixtureHead", "mixture_quantiles"),
    "e00666_solar_inputs": ("NWP_URI",),
    "e00745_solar_inputs": ("NATIVE",),
    "e00791_common": ("COLUMNS",),
    "e00807_common": ("LEVELS", "MAX_LEAD_HOURS", "MEDIAN_INDEX", "OFFSET_POSITIONS", "QUANTILES"),
    "e00807_calibrator": (
        "Calibrator",
        "Fitted",
        "HIDDEN",
        "InputSpec",
        "SCALE_RANGE_LOG2",
        "predict",
        "standardise",
    ),
    "e00807_rows": ("feature_frame",),
}
"""Every attribute this script takes from another module, which a test and `main` both check."""


def pinned_807_folder() -> Path | None:
    """Return the code folder of the pinned experiment 807 checkout, or None when it is absent."""
    root = os.environ.get("E00812_807_DIR")
    candidate = Path(root) if root else REPO_DIR / ".claude" / "scratch" / "wt807"
    folder = candidate / "ml-experiments" / FOLDER_807
    return folder if folder.exists() else None


def add_search_paths() -> None:
    """Put this experiment's folder, the folders it imports, and the pinned 807 code on sys.path."""
    wanted = [CODE_DIR]
    for prefix in EXPERIMENT_PREFIXES:
        wanted.extend(sorted((REPO_DIR / "ml-experiments").glob(f"{prefix}-*")))
    wanted.extend(REPO_DIR / "studies" / name for name in STUDY_FOLDERS)
    pinned = pinned_807_folder()
    if pinned is not None:
        wanted.append(pinned)
    for folder in wanted:
        if str(folder) not in sys.path:
            sys.path.append(str(folder))


def load_module(*, name: str) -> ModuleType:
    """Import a module of another experiment by name, after putting its folder on sys.path."""
    add_search_paths()
    return importlib.import_module(name)


def check_required_attributes() -> None:
    """Raise when an imported module lacks an attribute this script takes from it."""
    missing = [
        f"{module}.{attribute}"
        for module, attributes in REQUIRED_ATTRIBUTES.items()
        for attribute in attributes
        if not hasattr(load_module(name=module), attribute)
    ]
    if missing:
        msg = f"attributes this script needs are missing: {missing}"
        raise AttributeError(msg)


COMMON: Final[ModuleType] = load_module(name="e00812_common")

LEVELS: Final[list[float]] = list(DELIVERY_QUANTILES)
QUANTILE_COLUMNS: Final[list[str]] = [f"q{round(q * 100):02d}" for q in DELIVERY_QUANTILES]
QUANTILE_LABELS: Final[list[str]] = [quantile_label(q) for q in DELIVERY_QUANTILES]
"""Production's labels `p1` to `p99`, the suffix of every quantile column in the fixtures."""
CONTRACT_COLUMNS: Final[list[str]] = [f"power_fcst_{label}" for label in QUANTILE_LABELS]
"""The `PowerForecast` quantile columns of `outputs_contract.parquet`."""
MEDIAN_INDEX: Final[int] = LEVELS.index(0.5)
OFFSET_POSITIONS: Final[list[int]] = [i for i in range(len(LEVELS)) if i != MEDIAN_INDEX]
OFFSET_COLUMNS: Final[list[str]] = [f"off_{QUANTILE_COLUMNS[i]}" for i in OFFSET_POSITIONS]
SPREAD_COLUMNS: Final[list[str]] = ["ghi_sd", "temp_sd", "wind_sd", "pl_sd"]
CALIBRATOR_COLUMNS: Final[list[str]] = [
    "q50_frac",
    *OFFSET_COLUMNS,
    *SPREAD_COLUMNS,
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
]
"""The calibrator's 21 inputs, in the order the plan fixes."""
A2_LAYERS: Final[tuple[str, ...]] = (
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
    "net.4.weight",
    "net.4.bias",
)
CALIBRATOR_LAYERS: Final[tuple[str, ...]] = (
    "body.0.weight",
    "body.0.bias",
    "body.2.weight",
    "body.2.bias",
    "head.weight",
    "head.bias",
)
ARRAY_NAMES: Final[tuple[str, ...]] = ("w0", "b0", "w1", "b1", "w2", "b2")
BISECTION_STEPS: Final[int] = 40
BISECTION_HALF_WIDTH: Final[float] = 2.0
LOG_STD_CLAMP: Final[tuple[float, float]] = (-6.0, 1.0)
STD_FLOOR: Final[float] = 1e-6
N_RAW_A2: Final[int] = 9
N_CALIBRATOR_OUTPUTS: Final[int] = 12
REFRACTION_TEMPERATURE_C: Final[float] = 12.0
PRODUCTION_DELTA_T_S: Final[float] = 67.0
PRODUCTION_REFRACTION_DEG: Final[float] = 0.5667
"""The constants of production's `forecaster_common.sun_position` (SPA call)."""
SUN_TOLERANCE_DEG: Final[float] = 0.01
SCALE_TOLERANCE: Final[float] = 1e-6
"""Largest relative difference between this experiment's `power_scale_mw` and experiment 785's."""
READOUT_TOLERANCE: Final[float] = 1e-9
FIXTURE_ORIGIN_NAMES: Final[tuple[str, ...]] = (
    "clear_summer",
    "cloudy_winter",
    "clock_change",
    "stale_run",
)

A2_MODEL_DIR: Final[Path] = COMMON.A2_DIR / "models" / "A2"
A2_LEVELS_PATH: Final[Path] = (
    COMMON.A2_DIR / "levels" / f"refit={COMMON.REFIT:%Y-%m-%d}_pre_december.parquet"
)
"""The release A2 table, whose `new_mw` column is each farm's `power_scale_mw`."""
CALIBRATOR_MODEL_DIR: Final[Path] = COMMON.CALIBRATOR_DIR / "models"
STORED_785_DIR: Final[Path] = COMMON.EXPERIMENT_DIRS[785] / "runs" / "torch-2.15.0" / "release"
"""Experiment 785's stored release files, against which the climatology and scales are checked."""


def a2_model_path(*, seed: int) -> Path:
    """Return the file that holds one A2 seed's payload."""
    return A2_MODEL_DIR / f"solar_PLP_A2_{COMMON.REFIT:%Y-%m-%d}_seed{seed}.pt"


def calibrator_model_path(*, index: int) -> Path:
    """Return the file that holds one calibrator seed's payload (index 0 to 4)."""
    return CALIBRATOR_MODEL_DIR / f"seed={COMMON.CALIBRATOR_SEED_BASE + index}.pt"


def sha256(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(*, path: Path, content: dict | list) -> None:
    """Write `content` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def utc_label(*, moment: datetime) -> str:
    """Return a UTC moment as `2026-11-30T00:00:00Z`."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finish_climatology(
    *, values_mw: np.ndarray, scale: float, cap: float, daylight: np.ndarray
) -> np.ndarray:
    """Return climatology quantiles clipped to [0, `cap` x `scale`], sorted, and zero at night.

    Args:
        values_mw: The table's 13 levels in MW, shape (rows, 13).
        scale: The farm's `power_scale_mw`.
        cap: The quantile cap as a multiple of `scale`.
        daylight: True where the sun is above the horizon, shape (rows,).

    Returns:
        The served climatology values in MW, shape (rows, 13).
    """
    clipped = np.sort(np.clip(values_mw, 0.0, cap * scale), axis=1)
    return np.where(daylight[:, None], clipped, 0.0)


def cap_and_sort(*, quantiles: np.ndarray, cap: float) -> np.ndarray:
    """Return each row's quantiles clipped to [0, `cap`] and then sorted."""
    return np.sort(np.clip(quantiles, 0.0, cap), axis=1)


def serve_calibrated(*, per_seed: list[np.ndarray], cap: float) -> np.ndarray:
    """Return the calibrator's seed mean, clipped to [0, `cap`] again and sorted."""
    return cap_and_sort(quantiles=np.mean(per_seed, axis=0), cap=cap)


def layer_arrays(*, state: dict, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return a state dictionary's six layer arrays as float32 numpy arrays named `w0` to `b2`."""
    return {
        short: np.asarray(state[long].detach().cpu().numpy(), dtype=np.float32)
        for short, long in zip(ARRAY_NAMES, names, strict=True)
    }


def calibrator_paths() -> dict[int, Path]:
    """Return each calibrator seed's payload file, keyed by the seed (8070 to 8074)."""
    return {
        COMMON.CALIBRATOR_SEED_BASE + i: calibrator_model_path(index=i)
        for i in range(COMMON.CALIBRATOR_SEEDS)
    }


def load_stage(
    *, paths: dict[int, Path], names: tuple[str, ...], weights_only: bool
) -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Return every seed's arrays and the standardiser, which every seed must share.

    Args:
        paths: The payload file of each seed.
        names: The state-dictionary keys of the six layer arrays.
        weights_only: True for a payload that holds tensors and lists only. Experiment 807's payload
            holds numpy arrays, so it needs False; the file is this experiment's own output.

    Returns:
        The arrays by seed, the standardiser's mean, and its standard deviation.

    Raises:
        AssertionError: If two seeds have different standardisers.
    """
    torch = importlib.import_module("torch")
    states: dict[int, dict[str, np.ndarray]] = {}
    mean = std = None
    for seed, path in paths.items():
        saved = torch.load(path, weights_only=weights_only, map_location="cpu")
        if (
            "state" not in saved
        ):  # the calibrator wrapper stores the state and the standardiser apart
            standardiser = json.loads(path.with_suffix(".standardiser.json").read_text())
            saved = {
                "state": saved,
                "mean": standardiser["mean"],
                "std": standardiser["std"],
            }
        states[seed] = layer_arrays(state=saved["state"], names=names)
        this_mean, this_std = np.asarray(saved["mean"]), np.asarray(saved["std"])
        if mean is None or std is None:
            mean, std = this_mean, this_std
        elif not (np.array_equal(mean, this_mean) and np.array_equal(std, this_std)):
            msg = f"seed {seed} has a different standardiser from the first seed"
            raise AssertionError(msg)
    if mean is None or std is None:
        msg = "no seeds to load"
        raise ValueError(msg)
    return states, mean, std


def a2_model(*, arrays: dict[str, np.ndarray]) -> Any:
    """Return experiment 666's mixture network with one A2 seed's arrays loaded, on the CPU."""
    torch = importlib.import_module("torch")
    network = load_module(name="e00666_network")
    columns = load_module(name="e00791_common").COLUMNS
    model = network.MixtureHead(len(columns))
    model.load_state_dict(
        {
            long: torch.from_numpy(arrays[s].copy())
            for s, long in zip(ARRAY_NAMES, A2_LAYERS, strict=True)
        }
    )
    return model.eval()


def calibrator_model(*, arrays: dict[str, np.ndarray]) -> Any:
    """Return experiment 807's calibrator with one seed's arrays loaded, on the CPU."""
    torch = importlib.import_module("torch")
    module = load_module(name="e00807_calibrator")
    model = module.Calibrator(n_inputs=len(CALIBRATOR_COLUMNS))
    model.load_state_dict(
        {
            long: torch.from_numpy(arrays[s].copy())
            for s, long in zip(ARRAY_NAMES, CALIBRATOR_LAYERS, strict=True)
        }
    )
    return model.eval()


def git_output(*, folder: Path, args: list[str]) -> str:
    """Return the output of a git command run in `folder`."""
    return subprocess.run(
        ["git", "-C", str(folder), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def research_commit() -> dict[str, object]:
    """Return the manifest's `research_git` entry; raise on a bad state.

    Returns:
        A dictionary with this repository's HEAD `commit`, the pinned experiment 807 commit
        `experiment_807_checkout_commit`, and whether the research code is clean.

    Raises:
        RuntimeError: If the research code is uncommitted (outside a smoke test), or the pinned
            checkout of experiment 807 is missing, dirty, or at another commit.
    """
    dirty = git_output(
        folder=REPO_DIR, args=["status", "--porcelain", "--", "ml-experiments", "docs"]
    )
    if dirty and not COMMON.SMOKE:
        msg = f"uncommitted changes under ml-experiments or docs:\n{dirty}"
        raise RuntimeError(msg)
    pinned = pinned_807_folder()
    if pinned is None:
        msg = "set E00812_807_DIR to the pinned checkout of experiment 807"
        raise RuntimeError(msg)
    checkout = pinned.parents[1]
    head_807 = git_output(folder=checkout, args=["rev-parse", "HEAD"])
    if head_807 != PINNED_807_COMMIT:
        msg = f"the experiment 807 checkout is at {head_807}, not {PINNED_807_COMMIT}"
        raise RuntimeError(msg)
    if git_output(folder=checkout, args=["status", "--porcelain"]):
        msg = "the experiment 807 checkout has uncommitted changes"
        raise RuntimeError(msg)
    return {
        "commit": git_output(folder=REPO_DIR, args=["rev-parse", "HEAD"]),
        "experiment_807_checkout_commit": head_807,
        "experiment_807_main_merge_commit": MAIN_807_MERGE_COMMIT,
        "experiment_807_note": EXPERIMENT_807_STATEMENT,
        "clean_under_ml_experiments_and_docs": not dirty,
    }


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
    """Return the live library versions and the SHA-256 of `uv.lock`."""
    torch = importlib.import_module("torch")
    scipy = importlib.import_module("scipy")
    pvlib = importlib.import_module("pvlib")
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__.split("+")[0],
        "numpy": np.__version__,
        "polars": pl.__version__,
        "pvlib": pvlib.__version__,
        "scipy": scipy.__version__,
        "uv_lock_sha256": sha256(path=REPO_DIR / "uv.lock"),
    }


def power_scales(*, farms: list[dict]) -> tuple[dict[int, float], float]:
    """Return each farm's `power_scale_mw` and the largest relative difference from experiment 785.

    Args:
        farms: The rows of `pv_sites()` as dicts.

    Returns:
        The scale by series id, and the largest relative difference from experiment 785's stored
        capacity-scale file for the refit of 2026-12-01.

    Raises:
        AssertionError: If a scale differs from experiment 785's by more than `SCALE_TOLERANCE`.
    """
    levels = pl.read_parquet(A2_LEVELS_PATH, columns=["time_series_id", "new_mw"]).unique()
    if levels.height != levels["time_series_id"].n_unique():
        msg = "a farm has more than one new_mw in the release A2 table"
        raise AssertionError(msg)
    by_id = dict(zip(levels["time_series_id"].to_list(), levels["new_mw"].to_list(), strict=True))
    mine = {farm["site"]: {"new_mw": by_id[farm["time_series_id"]]} for farm in farms}
    stored = json.loads(
        (STORED_785_DIR / f"capacity_scales_refit={COMMON.REFIT:%Y-%m-%d}.json").read_text()
    )
    worst = 0.0
    scales: dict[int, float] = {}
    for farm in farms:
        value = float(mine[farm["site"]]["new_mw"])
        worst = max(worst, abs(value - stored[farm["site"]]["new_mw"]) / value)
        scales[farm["time_series_id"]] = value
    if worst > SCALE_TOLERANCE:
        msg = f"power_scale_mw differs from experiment 785's capacity scales by {worst:.2e}"
        raise AssertionError(msg)
    return scales, worst


def climatology_path(*, time_series_id: int) -> Path:
    """Return the file that holds one farm's climatology table."""
    return COMMON.CLIMATOLOGY_DIR / f"{time_series_id}.parquet"


def build_climatology(*, farms: list[dict]) -> dict[str, object]:
    """Write each farm's climatology table and check it equals experiment 785's stored table.

    The tables come from experiment 785's `climatology()`, a pure function, on each farm's cleaned
    power from experiment 666's first valid time to the cut-off. Nothing is written into
    experiment 785's folder.

    Args:
        farms: The rows of `pv_sites()` as dicts.

    Returns:
        The number of farms checked.

    Raises:
        FileExistsError: If a table exists already.
        AssertionError: If a table differs from experiment 785's.
    """
    from studies.power import scan_power

    clim = load_module(name="e00785_climatology")
    common666 = load_module(name="e00666_common")
    for farm in farms:
        target = COMMON.safe_output(path=climatology_path(time_series_id=farm["time_series_id"]))
        if target.exists():
            msg = f"{target} exists; a climatology table is never overwritten"
            raise FileExistsError(msg)
    for farm in farms:
        power = (
            scan_power()
            .filter(
                (pl.col("time_series_id") == farm["time_series_id"])
                & (pl.col("time") >= common666.ENS_START)
                & (pl.col("time") < COMMON.CUTOFF)
                & pl.col("power").is_not_null()
            )
            .select("time", "power")
            .collect()
        )
        table = clim.climatology(power=power)
        stored = pl.read_parquet(
            STORED_785_DIR
            / "climatology"
            / f"refit={COMMON.REFIT:%Y-%m-%d}"
            / f"{farm['site']}.parquet"
        )
        if (
            table.height != 12 * 48
            or not np.isfinite(table.select(list(clim.LEVEL_COLUMNS)).to_numpy()).all()
        ):
            msg = (
                f"{table.height} cells, or a non-finite level, for series {farm['time_series_id']}"
            )
            raise AssertionError(msg)
        if not table.equals(stored):
            msg = f"series {farm['time_series_id']}: the table differs from experiment 785's"
            raise AssertionError(msg)
        target = COMMON.safe_output(path=climatology_path(time_series_id=farm["time_series_id"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        table.write_parquet(tmp)
        tmp.rename(target)
    return {"farms": len(farms), "equal_to_experiment_785": True}


def check_climatology_against_785(*, farms: list[dict]) -> bool:
    """Return True when every written table equals experiment 785's table; raise otherwise."""
    for farm in farms:
        stored = pl.read_parquet(
            STORED_785_DIR
            / "climatology"
            / f"refit={COMMON.REFIT:%Y-%m-%d}"
            / f"{farm['site']}.parquet"
        )
        mine = pl.read_parquet(climatology_path(time_series_id=farm["time_series_id"]))
        if not mine.equals(stored):
            msg = f"series {farm['time_series_id']}: the climatology table differs from 785's"
            raise AssertionError(msg)
    return True


def production_apparent_elevation(*, farm: dict, instants: np.ndarray) -> np.ndarray:
    """Return the apparent elevation in degrees as production computes it.

    Production's `forecaster_common.sun_position.solar_position` calls `pvlib.spa.solar_position`
    with the pressure in hectopascals, a temperature of 12 C, `delta_t` 67 s, and an atmospheric
    refraction of 0.5667 degrees, and returns the apparent zenith. This function makes the same
    call.

    Args:
        farm: A `farms.json` entry (latitude, longitude, `altitude_m`, `pressure_pa`).
        instants: The UTC instants as seconds since the epoch, shape (n,).

    Returns:
        90 minus the apparent zenith, in degrees.
    """
    spa = importlib.import_module("pvlib.spa")
    result = spa.solar_position(
        instants.astype(np.float64),
        farm["latitude"],
        farm["longitude"],
        farm["altitude_m"],
        farm["pressure_pa"] / 100.0,
        REFRACTION_TEMPERATURE_C,
        PRODUCTION_DELTA_T_S,
        PRODUCTION_REFRACTION_DEG,
    )
    return 90.0 - np.asarray(result[0], dtype=np.float64)


def research_apparent_elevation(*, farm: dict, instants: np.ndarray) -> np.ndarray:
    """Return the apparent elevation that research uses: pvlib's `Location.get_solarposition`.

    Args:
        farm: A `farms.json` entry (latitude, longitude, `altitude_m`).
        instants: The UTC instants as seconds since the epoch, shape (n,).

    Returns:
        The apparent elevation in degrees.
    """
    pandas = importlib.import_module("pandas")
    location = importlib.import_module("pvlib.location")
    index = pandas.DatetimeIndex(pandas.to_datetime(instants, unit="s", utc=True))
    position = location.Location(
        farm["latitude"], farm["longitude"], altitude=farm["altitude_m"]
    ).get_solarposition(index, temperature=REFRACTION_TEMPERATURE_C)
    return position["apparent_elevation"].to_numpy(dtype=np.float64)


def compare_solar_position(*, farms: list[dict], valid_times: list[datetime]) -> dict[str, object]:
    """Compare production's sun-position call with research's, at every fixture half-hour.

    The sun is taken at each half-hour's end label minus 15 minutes. pvlib must run: an import
    failure or an exception propagates, and nothing is skipped.

    Args:
        farms: The `farms.json` entries.
        valid_times: The fixtures' distinct end labels (UTC).

    Returns:
        The status, the number of instants, and the largest difference in degrees.

    Raises:
        RuntimeError: If there are no times or the largest difference is above `SUN_TOLERANCE_DEG`.
    """
    if not valid_times:
        msg = "no fixture half-hours to compare the sun position at"
        raise RuntimeError(msg)
    instants = np.array([(t - timedelta(minutes=15)).timestamp() for t in valid_times])
    worst = 0.0
    for farm in farms:
        theirs = production_apparent_elevation(farm=farm, instants=instants)
        ours = research_apparent_elevation(farm=farm, instants=instants)
        worst = max(worst, float(np.max(np.abs(theirs - ours))))
    if worst > SUN_TOLERANCE_DEG:
        msg = f"production's sun position differs from research's by {worst:.4f} degrees"
        raise RuntimeError(msg)
    return {"status": "compared", "instants": len(instants), "largest_deg": worst}


@dataclass(frozen=True)
class ExportContext:
    """The shared inputs of the fixture builder.

    Attributes:
        partial: The folder the bundle is written to.
        farms: The rows of `pv_sites()` as dicts.
        cells: The ensemble store's H3 cell of each farm, by site.
        a2: Each A2 seed's loaded network, by seed.
        a2_mean: The A2 standardiser's mean.
        a2_std: The A2 standardiser's standard deviation.
        calibrators: Each calibrator seed's loaded network, by seed (8070 to 8074).
        cal_mean: The calibrator standardiser's mean.
        cal_std: The calibrator standardiser's standard deviation.
        scales: Each farm's `power_scale_mw`, by series id.
        tables: Each farm's climatology table, by series id.
    """

    partial: Path
    farms: list[dict]
    cells: dict[str, int]
    a2: dict[int, Any]
    a2_mean: np.ndarray
    a2_std: np.ndarray
    calibrators: dict[int, Any]
    cal_mean: np.ndarray
    cal_std: np.ndarray
    scales: dict[int, float]
    tables: dict[int, pl.DataFrame]


def farm_frame(*, table: pl.DataFrame, time_series_id: int, columns: list[str]) -> pl.DataFrame:
    """Return one farm's half-hours with the inputs set only where the models ran.

    The models run on a row when the sun is up (apparent zenith below 90 degrees at the end label
    minus 15 minutes), the lead is at most `MODEL_LAST_LEAD_HOURS`, and every input is finite. The
    `model_ran` column holds that flag, and every input column is null where it is false.
    """
    wanted = [*columns, *(c for c in SPREAD_COLUMNS if c not in columns)]
    ran = (
        pl.col("daylight")
        & (pl.col("lead_hours") <= COMMON.MODEL_LAST_LEAD_HOURS)
        & pl.all_horizontal(pl.col(c).cast(pl.Float64).is_finite() for c in wanted)
    ).fill_null(False)
    return table.select(
        time_series_id=pl.lit(time_series_id).cast(pl.Int32),
        valid_time="time",
        lead_hours="lead_hours",
        daylight="daylight",
        model_ran=ran,
        **{c: pl.col(c).cast(pl.Float64) for c in wanted},
    ).with_columns(
        **{c: pl.when(pl.col("model_ran")).then(pl.col(c)).otherwise(None) for c in wanted}
    )


def a2_input_frame(
    *, frame: pl.DataFrame, columns: list[str], mean: np.ndarray, std: np.ndarray
) -> pl.DataFrame:
    """Return the `weather_to_power_inputs` fixture: raw and standardised inputs, null at night."""
    return frame.select(
        "time_series_id",
        "valid_time",
        "lead_hours",
        "daylight",
        **{f"raw__{c}": pl.col(c) for c in columns},
    ).with_columns(
        **{
            f"std__{c}": (pl.col(f"raw__{c}") - float(mean[i])) / float(std[i])
            for i, c in enumerate(columns)
        }
    )


def calibrator_feature_frame(*, day: pl.DataFrame, base: np.ndarray) -> pl.DataFrame:
    """Return the calibrator's 21 inputs from experiment 807's `feature_frame`.

    Args:
        day: The daylight rows with the four spreads, `lead_hours`, `elevation_deg`, `valid_time`.
        base: The A2 seed mean, shape (rows, 13), in units of `power_scale_mw`.

    Returns:
        The 21 columns of `CALIBRATOR_COLUMNS`, float64.
    """
    rows = load_module(name="e00807_rows")
    quantiles = load_module(name="e00807_common").QUANTILES
    rows_in = day.select(
        "lead_hours",
        "elevation_deg",
        *SPREAD_COLUMNS,
        time="valid_time",
        new_mw=pl.lit(1.0),
        tcc_mean=pl.lit(0.0),
        tcc_sd=pl.lit(0.0),
        has_tcc=pl.lit(0.0),
    ).with_columns(
        **{name: pl.Series(base[:, i]) for i, name in enumerate(quantiles)},
    )
    return rows.feature_frame(rows=rows_in).select(CALIBRATOR_COLUMNS)


def quantile_fixture(
    *,
    keys: pl.DataFrame,
    per_seed: dict[int, tuple[np.ndarray, np.ndarray]],
    mean: np.ndarray,
    raw_prefix: str,
) -> pl.DataFrame:
    """Return a stage's `*_quantiles` rows: each seed's quantiles and raw outputs, and the mean.

    Args:
        keys: The `time_series_id` and `valid_time` of the rows the stage ran on.
        per_seed: For each seed, its raw outputs and its quantiles (rows by 13).
        mean: The sorted seed mean (rows by 13).
        raw_prefix: `raw` for stage `weather_to_power` and `z` for stage `calibrator`.

    Returns:
        One row per key with the columns `seed<N>__p1` to `seed<N>__p99`,
        `seed<N>__<raw_prefix><i>`, and `mean__p1` to `mean__p99`.
    """
    columns: dict[str, pl.Series] = {}
    for seed, (raw_out, quantiles) in per_seed.items():
        for i in range(raw_out.shape[1]):
            columns[f"seed{seed}__{raw_prefix}{i}"] = pl.Series(raw_out[:, i], dtype=pl.Float32)
        for k, label in enumerate(QUANTILE_LABELS):
            columns[f"seed{seed}__{label}"] = pl.Series(quantiles[:, k])
    for k, label in enumerate(QUANTILE_LABELS):
        columns[f"mean__{label}"] = pl.Series(mean[:, k])
    return keys.with_columns(**columns)


def a2_stage(*, context: ExportContext, day: pl.DataFrame, columns: list[str]) -> dict:
    """Run every A2 seed on the daylight rows and return the tables the fixtures hold.

    Args:
        context: The shared inputs.
        day: The daylight rows with the raw A2 inputs.
        columns: The 11 input names.

    Returns:
        A dict with `quantiles` (the `weather_to_power_quantiles` rows of the daylight half-hours),
        `mean` (the capped seed mean, rows by 13), and `above_cap` (the number of quantiles above
        the cap before the cap, over all seeds).
    """
    e785 = load_module(name="e00785_export_bundle")
    cap = COMMON.QUANTILE_CAP
    raw = day.select(columns).to_numpy().astype(np.float64)
    x_std = (raw - context.a2_mean) / context.a2_std
    mu = day["pl_mean"].to_numpy().astype(np.float32).astype(np.float64)  # pl_mean_dtype: float32
    keys = day.select("time_series_id", "valid_time")
    per_seed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    above = 0
    for seed, model in context.a2.items():
        raw_out, offsets = e785.read_out(model=model, x_std=x_std, levels=LEVELS)
        before = mu[:, None] + offsets
        per_seed[seed] = (np.asarray(raw_out), cap_and_sort(quantiles=before, cap=cap))
        above += int((before > cap).sum())
    mean = cap_and_sort(quantiles=np.mean([a for _, a in per_seed.values()], axis=0), cap=cap)
    return {
        "quantiles": quantile_fixture(keys=keys, per_seed=per_seed, mean=mean, raw_prefix="raw"),
        "mean": mean,
        "above_cap": above,
    }


def calibrator_stage(*, context: ExportContext, day: pl.DataFrame, base: np.ndarray) -> dict:
    """Run every calibrator seed and return the tables the fixtures hold.

    Args:
        context: The shared inputs.
        day: The daylight rows with the four spreads.
        base: The A2 seed mean, shape (rows, 13).

    Returns:
        A dict with `inputs` (the 21 inputs, raw and standardised), `quantiles` (the
        `calibrator_quantiles` rows of the daylight half-hours), `served` (the clipped seed mean,
        rows by 13, in units of `power_scale_mw`), and `at_cap` (the number of served quantiles at
        the cap).
    """
    module = load_module(name="e00807_calibrator")
    cap = COMMON.QUANTILE_CAP
    features = calibrator_feature_frame(day=day, base=base)
    x = features.to_numpy()
    keys = day.select("time_series_id", "valid_time")
    inputs = keys.with_columns(
        **{f"raw__{n}": features[n] for n in CALIBRATOR_COLUMNS},
        **{
            f"std__{n}": (features[n] - float(context.cal_mean[i])) / float(context.cal_std[i])
            for i, n in enumerate(CALIBRATOR_COLUMNS)
        },
    )
    torch = importlib.import_module("torch")
    per_seed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    standardised = module.standardise(
        x=x, mean=context.cal_mean, std=context.cal_std, spec=module.InputSpec()
    )
    for seed, model in context.calibrators.items():
        fitted = module.Fitted(model=model, mean=context.cal_mean, std=context.cal_std)
        after, _, _ = module.predict(
            fitted=fitted, x=x, base=base, hi=np.full(len(x), cap, dtype=np.float64)
        )
        with torch.no_grad():
            z = model(standardised).numpy()
        per_seed[seed] = (np.asarray(z), np.asarray(after))
    served = serve_calibrated(per_seed=[a for _, a in per_seed.values()], cap=cap)
    return {
        "inputs": inputs,
        "quantiles": quantile_fixture(keys=keys, per_seed=per_seed, mean=served, raw_prefix="z"),
        "served": served,
        "at_cap": int((served >= cap).sum()),
    }


def contract_frame(
    *,
    context: ExportContext,
    builts: dict,
    day: pl.DataFrame,
    served: np.ndarray,
    run: datetime,
    origin: datetime,
    stale: bool,
) -> pl.DataFrame:
    """Return the contract's 672 rows per farm in MW: calibrated, zero at night, or climatology.

    Args:
        context: The shared inputs.
        builts: `build_run`'s result of each farm, by site.
        day: The daylight rows, in the order of `served`.
        served: The calibrated seed mean (rows, 13), in units of `power_scale_mw`.
        run: The 00 UTC run.
        origin: The contract origin.
        stale: True when the origin is a day after the run, so the half-hours beyond the run's
            last lead come from the climatology table.

    Returns:
        One row per farm and end label from `origin`, with `source`, `daylight`, and 13 MW columns.

    Raises:
        AssertionError: If a daylight half-hour has no calibrated value or a height is wrong.
    """
    e785 = load_module(name="e00785_export_bundle")
    clim = load_module(name="e00785_climatology")
    scale = np.array([context.scales[i] for i in day["time_series_id"].to_list()])
    served_frame = day.select("time_series_id", "valid_time").with_columns(
        **{n: pl.Series(served[:, k] * scale) for k, n in enumerate(CONTRACT_COLUMNS)}
    )
    parts = []
    for farm in context.farms:
        series_id, site = farm["time_series_id"], farm["site"]
        part = (
            builts[site]["table"]
            .filter(pl.col("time") >= origin)
            .select(
                time_series_id=pl.lit(series_id).cast(pl.Int32),
                valid_time="time",
                lead_hours="lead_hours",
                source=pl.lit("model"),
                daylight="daylight",
            )
            .join(served_frame, on=["time_series_id", "valid_time"], how="left", validate="1:1")
        )
        if part.filter(pl.col("daylight"))[CONTRACT_COLUMNS[0]].null_count():
            msg = f"series {series_id}: a daylight half-hour has no calibrated value"
            raise AssertionError(msg)
        part = part.with_columns(pl.col(n).fill_null(0.0) for n in CONTRACT_COLUMNS)
        if stale:
            extra = e785.climatology_rows(
                table=context.tables[series_id], sun=builts[site]["sun"], run=run, origin=origin
            )
            values = finish_climatology(
                values_mw=extra.select(list(clim.LEVEL_COLUMNS)).to_numpy().astype(np.float64),
                scale=context.scales[series_id],
                cap=COMMON.QUANTILE_CAP,
                daylight=extra["daylight"].to_numpy(),
            )
            extra = extra.select(
                time_series_id=pl.lit(series_id).cast(pl.Int32),
                valid_time="valid_time",
                lead_hours="lead_hours",
                source="source",
                daylight="daylight",
            ).with_columns(**{n: pl.Series(values[:, k]) for k, n in enumerate(CONTRACT_COLUMNS)})
            part = pl.concat([part, extra.select(part.columns)])
        if part.height != e785.RUN_ROWS:
            msg = (
                f"series {series_id}: the contract file has {part.height} rows, not {e785.RUN_ROWS}"
            )
            raise AssertionError(msg)
        parts.append(part.sort("valid_time"))
    return pl.concat(parts)


def write_origin(*, name: str, run: datetime, stale: bool, context: ExportContext) -> dict:
    """Write one fixture origin's files and return its summary for the manifest.

    Args:
        name: The origin's kind, such as `clear_summer`.
        run: The 00 UTC run the forecast is made from.
        stale: True when the contract origin is the day after the run.
        context: The shared inputs.

    Returns:
        The origin's name, run, origin time, and cap counts.
    """
    e785 = load_module(name="e00785_export_bundle")
    columns = list(load_module(name="e00791_common").COLUMNS)
    origin = run + timedelta(hours=36 if stale else 12)
    folder = context.partial / "fixtures" / COMMON.COMPONENT_KIND / f"origin={origin:%Y-%m-%d}"
    folder.mkdir(parents=True)
    members, frames, builts = [], [], {}
    for farm in context.farms:
        series_id, site = farm["time_series_id"], farm["site"]
        built = e785.build_run(row=farm, cell=context.cells[site], run=run)
        builts[site] = built
        members.append(
            e785.halfhourly_members(built=built, time_series_id=series_id).drop(
                "wind_speed", "physics_lite_power", "cell_temperature"
            )
        )
        frames.append(farm_frame(table=built["table"], time_series_id=series_id, columns=columns))
    pl.concat(members).write_parquet(folder / "ens_halfhourly.parquet")
    frame = pl.concat(frames)
    day = frame.filter(pl.col("model_ran"))
    a2 = a2_stage(context=context, day=day, columns=columns)
    cal = calibrator_stage(context=context, day=day, base=a2["mean"])
    # Production's fixtures hold the forecast's half-hours only: those strictly after the origin.
    contract = contract_frame(
        context=context,
        builts=builts,
        day=day,
        served=cal["served"],
        run=run,
        origin=origin,
        stale=stale,
    ).filter(pl.col("valid_time") > origin)
    keys = contract.select("time_series_id", "valid_time")

    def onto_keys(table: pl.DataFrame) -> pl.DataFrame:
        return keys.join(
            table, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
        )

    onto_keys(
        a2_input_frame(frame=frame, columns=columns, mean=context.a2_mean, std=context.a2_std)
    ).write_parquet(folder / "weather_to_power_inputs.parquet")
    onto_keys(a2["quantiles"]).write_parquet(folder / "weather_to_power_quantiles.parquet")
    onto_keys(cal["inputs"]).write_parquet(folder / "calibrator_inputs.parquet")
    onto_keys(cal["quantiles"]).write_parquet(folder / "calibrator_quantiles.parquet")
    contract.with_columns(
        nwp_init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")),
        power_fcst_init_time=pl.lit(origin).cast(pl.Datetime("us", "UTC")),
    ).write_parquet(folder / "outputs_contract.parquet")
    return {
        "name": name,
        "run_utc": f"{run:%Y-%m-%dT%H:%MZ}",
        "contract_origin_utc": f"{origin:%Y-%m-%dT%H:%MZ}",
        "from_previous_days_run": stale,
        "calibrated_half_hours": day.height,
        "fixture_rows_per_farm": contract.height // len(context.farms),
        "a2_quantiles_above_cap_before_cap_all_seeds": a2["above_cap"],
        "calibrated_quantiles_at_cap": cal["at_cap"],
    }


def check_readout(*, arrays: dict[str, np.ndarray], x_std: np.ndarray, mu: np.ndarray) -> float:
    """Return the largest difference between experiment 785's read-out and experiment 666's.

    Experiment 666's `mixture_quantiles` reads the 11 stored levels and floors at 0, so the
    comparison floors this script's offsets the same way and uses an infinite ceiling.

    Args:
        arrays: The bundle's stored arrays, by name.
        x_std: The standardised input features.
        mu: The standardised-space location of the mixture components.

    Returns:
        The largest absolute difference between the two read-outs.

    Raises:
        AssertionError: If the difference is above `READOUT_TOLERANCE`.
    """
    torch = importlib.import_module("torch")
    e785 = load_module(name="e00785_export_bundle")
    network = load_module(name="e00666_network")
    common666 = load_module(name="e00666_common")
    model = a2_model(arrays=arrays)
    _, offsets = e785.read_out(model=model, x_std=x_std, levels=list(common666.LEVELS))
    batch = {
        "x": torch.tensor(x_std, dtype=torch.float32),
        "mu": torch.tensor(mu, dtype=torch.float32),
    }
    theirs = network.mixture_quantiles(model=model, batch=batch, ceiling=float("inf"))
    mu32 = mu.astype(np.float32).astype(np.float64)
    worst = float(np.max(np.abs(np.maximum(mu32[:, None] + offsets, 0.0) - theirs)))
    if worst > READOUT_TOLERANCE:
        msg = f"the read-out differs from experiment 666's by {worst:.2e}"
        raise AssertionError(msg)
    return worst


def stage_config_a2() -> dict:
    """Return the `weather_to_power` section of `config.json`."""
    columns = list(load_module(name="e00791_common").COLUMNS)
    return {
        "arm": "A2",
        "inputs": columns,
        "input_source": (
            "ensemble-mean weather at serving (the 51 members after the half-hourly upsampler); "
            "analysis weather (CAMS and ERA5) at training"
        ),
        "inputs_divided_by_power_scale": False,
        "activation": "gelu",
        "layers": "y = x @ w.T + b; w0 (64, 11), w1 (64, 64), w2 (9, 64); float32; exact GELU",
        "quantile_levels": LEVELS,
        "quantile_columns": QUANTILE_COLUMNS,
        "quantile_labels": QUANTILE_LABELS,
        "contract_columns": CONTRACT_COLUMNS,
        "mixture_components": 3,
        "mixture_centre": "pl_mean",
        "pl_mean_dtype": "float32",
        "log_std_clamp": list(LOG_STD_CLAMP),
        "bisection_range": BISECTION_HALF_WIDTH,
        "bisection_steps": BISECTION_STEPS,
        "input_std_floor": STD_FLOOR,
        "quantile_cap": COMMON.QUANTILE_CAP,
        "quantile_cap_unit": "multiple of power_scale_mw",
        "post_processing": (
            "each seed: centre plus offset, clip to [0, quantile_cap], sort; average the seeds "
            "level by level; clip to [0, quantile_cap] again and sort; the result is in units of "
            "power_scale_mw"
        ),
        "arithmetic": (
            "inputs standardised in float64; the forward pass in float32; the read-out in float64"
        ),
        "fixture_input_precision": "all inputs are float64 in the fixtures, as in training",
        "seeds": list(COMMON.A2_SEEDS),
    }


def stage_config_calibrator() -> dict:
    """Return the `calibrator` section of `config.json`."""
    clim = load_module(name="e00785_climatology")
    module = load_module(name="e00807_calibrator")
    return {
        "arm": "V-clean",
        "input_columns": CALIBRATOR_COLUMNS,
        "offset_columns": OFFSET_COLUMNS,
        "offset_positions": OFFSET_POSITIONS,
        "median_index": MEDIAN_INDEX,
        "n_outputs": N_CALIBRATOR_OUTPUTS,
        "hidden_layers": [module.HIDDEN, module.HIDDEN],
        "activation": "silu",
        "layers": "y = x @ w.T + b; w0 (32, 21), w1 (32, 32), w2 (12, 32); float32",
        "last_layer_initialisation": "zero (training only)",
        "scale_range_log2": module.SCALE_RANGE_LOG2,
        "shift": False,
        "lead_divisor_hours": COMMON.MAX_LEAD_HOURS,
        "day_of_year_divisor": 366.0,
        "quantile_levels": LEVELS,
        "scale_factor": "2 ** (scale_range_log2 * tanh(z)) applied to each of the 12 offsets",
        "median_copied": True,
        "post_processing": (
            "quantile k = median + factor_k * (A2 quantile k - median); the median is copied; sort "
            "the 13 levels, then clip to [0, quantile_cap]; average the seeds; clip again; "
            "multiply by power_scale_mw"
        ),
        "order": "sort then clip",
        "quantile_cap": COMMON.QUANTILE_CAP,
        "standardiser": (
            "(x - mean) / std with the mean and the population (ddof 0) standard deviation of the "
            "training rows; a zero standard deviation is replaced by 1"
        ),
        "input_dtype": "float32",
        "input_unit": "q50_frac and the offsets are in units of power_scale_mw",
        "base": "the capped, sorted seed mean of stage weather_to_power",
        "input_formulas": {
            "q50_frac": "the A2 median divided by power_scale_mw",
            "off_qNN": "the A2 quantile at that level minus the A2 median, over power_scale_mw",
            "ghi_sd": "population standard deviation over the 51 members of shortwave, W m-2",
            "temp_sd": "population standard deviation over the 51 members of 2 m temperature, C",
            "wind_sd": "population standard deviation over the 51 members of hypot(u10, v10), m/s",
            "pl_sd": "population standard deviation over the 51 members of physics-lite power",
            "lead_scaled": "(end label - init_time of the run) in hours / lead_divisor_hours",
            "elevation_deg": "90 - apparent zenith at the end label minus 15 minutes",
            "doy_sin": "sin(ordinal day of the UTC end label * 2 pi / day_of_year_divisor)",
            "doy_cos": "cos(ordinal day of the UTC end label * 2 pi / day_of_year_divisor)",
        },
        "spreads_note": (
            "each member is first turned into half-hours by production's "
            "_upsample_nwp_to_half_hourly; wind speed and physics-lite power are derived per "
            "member before the deviation"
        ),
        "applied_when": (
            "the apparent elevation at the end label minus 15 minutes is above 0 degrees; other "
            "half-hours get zero quantiles"
        ),
        "seeds": [COMMON.CALIBRATOR_SEED_BASE + i for i in range(COMMON.CALIBRATOR_SEEDS)],
        "climatology_fallback": {
            "used_when": (
                "a run is served on a later day, for end labels from 347.5 to 371.5 hours after "
                "the run's own init_time; the calibrator is not applied to those rows"
            ),
            "lead_hours_from": COMMON.MODEL_LAST_LEAD_HOURS,
            "lead_hours_to": COMMON.CONTRACT_LAST_LEAD_HOURS,
            "folder": f"components/{COMMON.COMPONENT_KIND}/climatology/<time_series_id>.parquet",
            "columns": list(clim.LEVEL_COLUMNS),
            "column_convention": (
                "p1, p5, ... are the table's level names; the calibrator's names are q01, q05, ..."
            ),
            "key": "month (1 to 12) and half_hour (0 = the period ending 00:30 UTC), UTC end label",
            "unit": "MW",
            "post_processing": "clip to [0, quantile_cap * power_scale_mw], sort, zero at night",
        },
    }


def config_content() -> dict:
    """Return `config.json`'s content: the settings that production's solar forecaster reads."""
    common666 = load_module(name="e00666_common")
    base = load_module(name="e00745_solar_inputs")
    e785 = load_module(name="e00785_export_bundle")
    sun = dict(e785.spa_constants())
    sun["offset_minutes"] = -15.0
    sun["spa"] = {
        "temperature_c": REFRACTION_TEMPERATURE_C,
        "delta_t_s": PRODUCTION_DELTA_T_S,
        "atmospheric_refraction_deg": PRODUCTION_REFRACTION_DEG,
    }
    if sun["defaults"]["temperature"] != REFRACTION_TEMPERATURE_C:
        msg = "pvlib's default refraction temperature is not 12 degrees C"
        raise AssertionError(msg)
    return {
        "bundle_format_version": "2",
        "shared": {
            "native_origin_utc": "09:00",
            "contract_origin_utc": "12:00",
            "run_hour_utc": 0,
            "lead_hours": {
                "definition": "the half-hour's end label minus the 00Z run's init_time, in hours",
                "min_exclusive": 12.0,
                "max_inclusive": COMMON.MODEL_LAST_LEAD_HOURS,
            },
            "end_label_lead_hours": {
                "first": 12.0,
                "last": COMMON.MODEL_LAST_LEAD_HOURS,
                "rows": e785.RUN_ROWS,
            },
            "contract_rows_per_farm_in_fixtures": e785.RUN_ROWS - 1,
            "origin_row": (
                "the half-hour whose end label equals the contract origin is not in the "
                "fixtures, because the PowerForecast contract needs a valid time strictly after "
                "the origin: each farm has 671 rows"
            ),
            "ens_members": common666.MEMBERS,
            "ens_stamps_hours": [
                *range(0, common666.THREE_HOURLY_UNTIL_HOURS + 1, 3),
                *range(150, 361, 6),
            ],
            "ens_variables": list(base.NATIVE),
            "derived_per_member": {
                "wind_speed": "hypot(u10, v10) after interpolation",
                "physics_lite_power": "clip(ghi / 1000 * (1 + gamma * (cell - 25)), 0, 1)",
                "cell_temperature": "temp + ghi / (u0 + u1 * wind)",
                "summaries": "mean and population standard deviation (ddof=0) over the members",
            },
            "relative_humidity": "Magnus, on the ensemble-mean temperature and dew point (percent)",
            "physics_lite": {
                "faiman_u0": common666.U0,
                "faiman_u1": common666.U1,
                "temperature_coefficient_per_c": common666.GAMMA,
                "reference_irradiance_w_m2": 1000.0,
                "reference_cell_temperature_c": 25.0,
                "clip": [0.0, 1.0],
            },
            "magnus": {"a": 17.625, "b_c": 243.04, "clip": [0.0, 100.0]},
            "daylight": {
                "max_apparent_zenith_deg": 90.0,
                "rule": "apparent zenith below 90 degrees, at the end label minus 15 minutes",
            },
            "sun_position": sun,
            "night": "every quantile is zero and neither network is run",
            "fixtures": {
                "inputs_unmasked": False,
                "null_mask": (
                    "in the four stage files (weather_to_power_inputs, weather_to_power_quantiles, "
                    "calibrator_inputs, calibrator_quantiles) every (time_series_id, valid_time) "
                    "of the forecast is present, and every input column (raw__ and std__) and "
                    "quantile column (seed<N>__ and mean__) is null exactly on the rows where the "
                    "model did not run (night rows, rows beyond lead 347.5 hours, and rows with "
                    "a non-finite input) and non-null on every row where it ran"
                ),
            },
            "power_scale": "power_scale_mw in farms.json; final MW = quantiles x power_scale_mw",
        },
        "components": {
            COMMON.COMPONENT_KIND: {
                "weather_to_power": stage_config_a2(),
                "calibrator": stage_config_calibrator(),
            }
        },
    }


def readme_text(*, built_utc: str) -> str:
    """Return the bundle's `README.md`."""
    return f"""# {COMMON.BUNDLE_NAME}

**This folder is a format 2 bundle of the solar forecast: a weather-to-power neural network
followed by a calibrator neural network.** Stage `weather_to_power` (research's arm A2) turns the
ensemble-mean weather into 13 quantiles of a farm's power. Stage `calibrator` (research's V-clean)
rescales the 12 offsets of those quantiles from the median so that the 5% to 95% band is not
overconfident. Research built the bundle on {built_utc}. `manifest.json` records the build time
separately from the training cut-off.

## How to check the bundle

**Run `python -I reference_check.py` in this folder.** The script needs numpy, polars, pvlib, and
the standard library. It recomputes every fixture from the raw member file
`ens_halfhourly.parquet` and compares the result with the fixtures to 2e-5 of each farm's
`power_scale_mw`. Only the research export runs the check today. Whether production's
continuous integration also runs it is the serving session's decision, because it would need
`pvlib` in production's environment. The export also compares production's sun-position call with
research's at every fixture half-hour, and stops above 0.01 degrees.

## Comparison rule for ill-conditioned quantiles

**The check skips a quantile that a tiny change of the mixture weights moves by more than the
tolerance.** A quantile is ill-conditioned where a mixture component's weight is almost exactly the
quantile's level, so a change of 1e-7 in the weight moves the quantile by 3e-5. The rule was fixed
before the check ran on the real fit. For each A2 seed, row, and quantile level, the check
multiplies one of the 3 mixture weights by 1 + 1e-5, renormalises the 3 weights to sum to 1, and
repeats the bisection. It does the same with 1 - 1e-5, for each of the 3 weights, which makes 6
perturbed mixtures. The quantile is ill-conditioned when the largest shift of its offset from the
unperturbed offset, as a fraction of `power_scale_mw`, is at least 2e-5. The tolerance of 2e-5 does
not change.

**An ill-conditioned cell removes its whole row from every comparison built on the A2 seed mean.**
The check compares a seed's quantile at a level only where that seed is well-conditioned, and
compares the seed mean only where every seed is well-conditioned at that level. A row with any
excluded level is left out of the calibrator's recomputed inputs, of the calibrator's raw outputs
and quantiles (each seed and the mean), and of the contract's megawatts. The check still compares
every row in the A2 raw outputs, the A2 standardised inputs, the calibrator's standardised inputs
(recomputed from the stored raw inputs), the climatology rows, the null mask, the keys, and the
hashes. The raw-output tolerance of 1e-4 and the other tolerances are unchanged.

**The check fails when more than 0.5% of an origin's daylight rows are excluded.** It prints, for
each origin, the number of excluded cells at each level, the number and share of excluded rows,
and the first 20 excluded cells. `manifest.json` records the same counts under `export_checks`
(`reference_check`, `ill_conditioned_quantiles_by_origin`).

## Fixture null convention

**In the four stage fixture files, every input and quantile column is null exactly on the rows
where the model did not run.** Every `(time_series_id, valid_time)` of the forecast is present, 671
rows per farm. The model did not run on night rows (apparent zenith at the end label minus 15
minutes at or above 90 degrees), on rows beyond lead 347.5 hours, or on rows with a non-finite
input. On every other row, all columns are non-null. `config.json` records the rule under
`shared.fixtures.null_mask`.

## Experiment 807's code

**{EXPERIMENT_807_STATEMENT}** `manifest.json` records both commits under
`research_git`.

## Training rows

**The calibrator's training rows follow research's horizon filter, which a production refit cannot
apply.** Research keeps a row only when the run's whole 348-hour horizon is observed. A production
refit cannot know that at refit time. A refit that filters on a valid time before the cut-off alone
adds the rows of the runs of 2026-11-28 and 2026-11-29 whose valid times are before the cut-off,
about 3 run-days. The release follows research's rule.

**A2's own training keeps the exact-zero readings.** V-clean removes exact-zero readings taken with
the sun at least 5 degrees above the horizon at the calibrator only, so stage `weather_to_power` is
trained on them.

**A production refit of the calibrator needs an archive of each past month's 13-level A2
forecasts.** The calibrator trains on the forecasts of the 26 earlier monthly A2 refits for their
own months, never on the shipped A2's forecasts of its own training period, because those residuals
are narrower than real forecast errors. The shipped weights cannot regenerate that archive.
`power_scale_mw` reads power up to the refit time, after the cut-off, so a production refit also
needs power to the refit time.

## Analysis weather

**The ERA5 used for training could not be identified as final or preliminary.** The analysis
weather comes from Open-Meteo's `era5` product, and the stored files do not show whether a value is
final ERA5 or the preliminary ERA5T. Experiment 808 downloaded the analysis weather to 2026-11-30;
its stored files are dated 2026-12-14.

**Publication delays set the earliest build date.** CAMS arrives 1 to 2 days late and final ERA5
about 5 days late, so research uses a one-day gap between the end of the analysis weather and the
refit. Analysis weather to 2026-11-30 was available when research built the 2026-12 release. A
monthly build needs about 6 days after the month's end under final ERA5.

## Climatology

**A run served on a later day uses a climatology table beyond the run's last lead.** The tables
sit in `components/{COMMON.COMPONENT_KIND}/climatology/`. Their level columns are named `p1`,
`p5`, and so on, while the calibrator's columns are named `q01`, `q05`, and so on.
"""


def farm_label_map(*, farms: list[dict], path: Path | None = None) -> dict[int, str]:
    """Return the anonymous label "Farm 1" to "Farm N" of each farm, from a private random order.

    The order is the one `e00812_scores.py` stores under `SCORE_DIR` (`farm_label_order.json`).
    When no order is stored yet, it is drawn from the operating system's entropy
    (`secrets.SystemRandom`) and stored there. The label is never derived from a name or an
    identifier.

    Args:
        farms: The farms (`time_series_id` is read).
        path: The file of the private order; defaults to the scorer's file.

    Returns:
        The label of each `time_series_id`.
    """
    order = COMMON.farm_label_order(
        time_series_ids=[f["time_series_id"] for f in farms],
        **({} if path is None else {"path": path}),
    )
    return {series_id: f"Farm {rank + 1}" for rank, series_id in enumerate(order)}


def stage_seeds() -> dict[str, list[int]]:
    """Return the seeds each stage's manifest entry lists, which name the weight files."""
    return {
        "weather_to_power": list(COMMON.A2_SEEDS),
        "calibrator": [COMMON.CALIBRATOR_SEED_BASE + i for i in range(COMMON.CALIBRATOR_SEEDS)],
    }


def write_weights(
    *, folder: Path, arrays_by_seed: dict[int, dict], layer_names: tuple[str, ...]
) -> None:
    """Write `weights/seed<N>.npz` for each seed of one stage, under the `state_dict` names."""
    (folder / "weights").mkdir(parents=True)
    for seed, arrays in arrays_by_seed.items():
        long = {layer: arrays[short] for short, layer in zip(ARRAY_NAMES, layer_names, strict=True)}
        np.savez(folder / "weights" / f"seed{seed}.npz", **long)


def write_static_files(*, context: ExportContext, states: dict) -> dict:
    """Write the weights, standardisers, columns, climatology, and farms; return the checks."""
    root = context.partial / "components" / COMMON.COMPONENT_KIND
    columns = list(load_module(name="e00791_common").COLUMNS)
    stages = {
        "weather_to_power": (states["a2"], context.a2_mean, context.a2_std, columns, "gelu"),
        "calibrator": (
            states["calibrator"],
            context.cal_mean,
            context.cal_std,
            CALIBRATOR_COLUMNS,
            "silu",
        ),
    }
    layer_names = {"weather_to_power": A2_LAYERS, "calibrator": CALIBRATOR_LAYERS}
    for stage, (arrays_by_seed, mean, std, names, _) in stages.items():
        folder = root / stage
        write_weights(folder=folder, arrays_by_seed=arrays_by_seed, layer_names=layer_names[stage])
        write_json(path=folder / "columns.json", content=[{"name": n} for n in names])
        write_json(
            path=folder / "standardisers.json",
            content={
                "columns": names,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "std_floor": STD_FLOOR if stage == "weather_to_power" else None,
                "zero_std_replaced_by": None if stage == "weather_to_power" else 1.0,
            },
        )
    (root / "climatology").mkdir()
    for farm in context.farms:
        series_id = farm["time_series_id"]
        table = context.tables[series_id]
        expected = {"month": pl.Int8, "half_hour": pl.Int8, "n": pl.UInt32}
        if table.height != 576 or any(table.schema[k] != v for k, v in expected.items()):
            msg = f"series {series_id}: {table.height} rows and schema {table.schema}"
            raise AssertionError(msg)
        shutil.copyfile(
            climatology_path(time_series_id=series_id),
            root / "climatology" / f"{series_id}.parquet",
        )
    e785 = load_module(name="e00785_export_bundle")
    labels = farm_label_map(farms=context.farms)
    farms = []
    for farm in context.farms:
        altitude = e785.altitude_of(farm=farm)
        pvlib = importlib.import_module("pvlib")
        farms.append(
            {
                "time_series_id": farm["time_series_id"],
                "label": labels[farm["time_series_id"]],
                "unit": "MW",
                "latitude": float(np.float32(farm["latitude"])),
                "longitude": float(np.float32(farm["longitude"])),
                "h3_cell": context.cells[farm["site"]],
                "power_scale_mw": context.scales[farm["time_series_id"]],
                "altitude_m": altitude,
                "pressure_pa": float(pvlib.atmosphere.alt2pres(altitude)),
            }
        )
    write_json(path=context.partial / "farms.json", content={"farms": farms})
    return {"climatology_cells_per_farm": 576, "farms": farms}


def run_reference_check(*, partial: Path) -> dict:
    """Run the bundle's `reference_check.py` with an isolated interpreter and return its result."""
    result = subprocess.run(
        [sys.executable, "-I", str(partial / "reference_check.py"), str(partial)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout[-1500:], flush=True)
    if result.returncode != 0:
        msg = f"reference_check.py failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
        raise AssertionError(msg)
    lines = result.stdout.strip().splitlines()
    prefix = EXCLUSION_PREFIX
    summary = next(line for line in lines if line.startswith(prefix))
    return {
        "passed": True,
        "largest_differences_by_origin": json.loads(lines[-2]),
        "ill_conditioned_quantiles_by_origin": json.loads(summary.removeprefix(prefix)),
    }


def last_observed(*, farms: list[dict]) -> str:
    """Return the end of the stored power of the farms, which sets the calibrator's runs."""
    from studies.power import scan_power

    ids = [f["time_series_id"] for f in farms]
    latest = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(ids) & pl.col("power").is_not_null())
        .select(pl.col("time").max())
        .collect()
        .item()
    )
    return utc_label(moment=latest)


TRAINING_CUTOFF_RULE: Final[str] = (
    "Training half-hours have a valid time before 2026-11-30T00:00:00Z (the refit minus one day) "
    "and training runs an init_time before 2026-12-01T00:00:00Z, for both stages; "
    "power_scale_mw reads power to 2026-11-30T23:30:00Z, after the cut-off, which the production "
    "guard on refit_time_utc does not cover; the calibrator is trained on the forecasts of the 26 "
    "earlier monthly A2 refits, so a production refit needs the archive of each month's 13-level "
    "A2 forecasts."
)


CALIBRATOR_FIRST_MONTH: Final[tuple[int, int]] = (2024, 10)
CALIBRATOR_LAST_MONTH: Final[tuple[int, int]] = (2026, 11)


def calibrator_training_months() -> list[str]:
    """Return the A2 forecast months the calibrator trained on, `2024-10` to `2026-11`."""
    year, month = CALIBRATOR_FIRST_MONTH
    months = []
    while (year, month) <= CALIBRATOR_LAST_MONTH:
        months.append(f"{year}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def build_manifest(
    *,
    origins: list[dict],
    checks: dict,
    git: dict,
    versions: dict,
    last: str,
    built: datetime,
    partial: Path,
) -> dict:
    """Return the manifest: fields, per-stage seeds, checks, and the SHA-256 of every file.

    Args:
        origins: The fixture origins' summaries.
        checks: The export's checks.
        git: The research commits.
        versions: The library versions.
        last: The end of the stored power.
        built: The build time.
        partial: The folder holding every file except the manifest.

    Returns:
        The manifest as a dict.
    """
    a2_seeds = stage_seeds()["weather_to_power"]
    calibrator_seeds = stage_seeds()["calibrator"]
    cutoffs = {
        "weather_to_power": utc_label(moment=COMMON.CUTOFF),
        "calibrator": utc_label(moment=COMMON.CUTOFF),
    }
    manifest: dict = {
        "bundle_format_version": "2",
        "bundle_name": COMMON.BUNDLE_NAME,
        "forecast_type": "solar",
        "component_kind": COMMON.COMPONENT_KIND,
        "stages": ["weather_to_power", "calibrator"],
        "components": {
            COMMON.COMPONENT_KIND: {
                "kind": COMMON.COMPONENT_KIND,
                "stages": {
                    "weather_to_power": {
                        "seeds": a2_seeds,
                        "training_cutoff_utc": cutoffs["weather_to_power"],
                    },
                    "calibrator": {
                        "seeds": calibrator_seeds,
                        "training_cutoff_utc": cutoffs["calibrator"],
                    },
                },
            }
        },
        "shared_files": {"config": "config.json", "farms": "farms.json"},
        "model_release": 0,
        "experiment": 812,
        "refit_month": COMMON.REFIT_MONTH,
        "refit_time_utc": utc_label(moment=COMMON.CUTOFF),
        "training_cutoff_utc": max(cutoffs.values()),
        "stage_training_cutoff_utc": cutoffs,
        "calibrator_training_months": calibrator_training_months(),
        "training_cutoff_rule": TRAINING_CUTOFF_RULE,
        "built_utc": utc_label(moment=built),
        "research_git": git,
        "pinned_production_package_commit": pinned_production_commit(),
        "library_versions": versions,
        "seeds": {"weather_to_power": a2_seeds, "calibrator": calibrator_seeds},
        "quantile_cap": COMMON.QUANTILE_CAP,
        "last_observed": last,
        "fixture_origins": origins,
        "export_checks": checks,
    }
    files = sorted(p for p in partial.rglob("*") if p.is_file())
    manifest["sha256"] = {p.relative_to(partial).as_posix(): sha256(path=p) for p in files}
    return manifest


def prepare_target() -> tuple[Path, Path]:
    """Return the bundle folder and its partial folder, after the guards.

    Returns:
        The bundle folder and its partial folder.

    Raises:
        FileExistsError: If the bundle folder is not empty.
        ValueError: If either path is outside experiment 812's data folder.
    """
    target = COMMON.safe_output(path=COMMON.BUNDLE_DIR)
    partial = COMMON.safe_output(path=target.with_name(f"{target.name}.partial"))
    if target.exists() and any(target.iterdir()):
        msg = f"{target} is not empty; the export refuses to overwrite it"
        raise FileExistsError(msg)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    return target, partial


def build_context(*, partial: Path, farms: list[dict]) -> tuple[ExportContext, dict]:
    """Load both stages' networks, the scales, the climatology tables, and the store's cells."""
    old = load_module(name="e00666_solar_inputs")
    common666 = load_module(name="e00666_common")
    e785 = load_module(name="e00785_export_bundle")
    a2_states, a2_mean, a2_std = load_stage(
        paths={seed: a2_model_path(seed=seed) for seed in COMMON.A2_SEEDS},
        names=A2_LAYERS,
        weights_only=True,
    )
    if (a2_std < STD_FLOOR).any():
        msg = "an A2 standard deviation is below the floor"
        raise AssertionError(msg)
    cal_states, cal_mean, cal_std = load_stage(
        paths=calibrator_paths(),
        names=CALIBRATOR_LAYERS,
        weights_only=False,
    )
    cells_all = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common666.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    scales, scale_difference = power_scales(farms=farms)
    check_climatology_against_785(farms=farms)
    context = ExportContext(
        partial=partial,
        farms=farms,
        cells={f["site"]: e785.store_cell(row=f, cells=cells_all) for f in farms},
        a2={seed: a2_model(arrays=a) for seed, a in a2_states.items()},
        a2_mean=a2_mean,
        a2_std=a2_std,
        calibrators={i: calibrator_model(arrays=a) for i, a in cal_states.items()},
        cal_mean=cal_mean,
        cal_std=cal_std,
        scales=scales,
        tables={
            f["time_series_id"]: pl.read_parquet(
                climatology_path(time_series_id=f["time_series_id"])
            )
            for f in farms
        },
    )
    states = {"a2": a2_states, "calibrator": cal_states}
    return context, {
        "states": states,
        "power_scale_largest_relative_difference_from_785": scale_difference,
    }


def fixture_valid_times(*, partial: Path) -> list[datetime]:
    """Return the distinct end labels of every fixture origin's contract file."""
    times: set[datetime] = set()
    for file in sorted((partial / "fixtures").glob("*/origin=*/outputs_contract.parquet")):
        times.update(pl.read_parquet(file, columns=["valid_time"])["valid_time"].to_list())
    return sorted(times)


def export_bundle() -> Path:
    """Write the bundle, run every check, write the manifest, and rename the folder.

    Returns:
        The bundle folder.
    """
    check_required_attributes()
    from studies.pv_dataset import pv_sites

    target, partial = prepare_target()
    git = research_commit()
    versions = library_versions()
    farms = pv_sites().to_dicts()
    context, loaded = build_context(partial=partial, farms=farms)
    checks: dict = {
        "power_scale_largest_relative_difference_from_785": loaded[
            "power_scale_largest_relative_difference_from_785"
        ],
        "climatology_equal_to_785": True,
    }
    static = write_static_files(context=context, states=loaded["states"])
    farms_json = static.pop("farms")
    checks["static"] = static
    sample_x = np.random.default_rng(0).normal(size=(500, len(context.a2_mean)))
    sample_mu = np.random.default_rng(1).uniform(0.0, 1.0, size=500)
    checks["readout_against_experiment_666"] = check_readout(
        arrays=loaded["states"]["a2"][COMMON.A2_SEEDS[0]], x_std=sample_x, mu=sample_mu
    )
    e785 = load_module(name="e00785_export_bundle")
    picked = e785.pick_runs()
    print("fixture runs:", {k: f"{v:%Y-%m-%d}" for k, v in picked.items()}, flush=True)
    origins = [
        write_origin(name=name, run=run, stale=name == "stale_run", context=context)
        for name, run in picked.items()
    ]
    checks["solar_position_against_pvlib"] = compare_solar_position(
        farms=farms_json, valid_times=fixture_valid_times(partial=partial)
    )
    built = datetime.now(UTC)
    write_json(path=partial / "config.json", content=config_content())
    (partial / "README.md").write_text(readme_text(built_utc=utc_label(moment=built)))
    shutil.copyfile(CODE_DIR / "e00812_bundle_reference_check.py", partial / "reference_check.py")
    checks["reference_check"] = run_reference_check(partial=partial)
    manifest = build_manifest(
        origins=origins,
        checks=checks,
        git=git,
        versions=versions,
        last=last_observed(farms=farms),
        built=built,
        partial=partial,
    )
    write_json(path=partial / "manifest.json", content=manifest)
    if target.exists():
        target.rmdir()
    partial.rename(target)
    print(f"wrote {target}: {len(manifest['sha256']) + 1} files", flush=True)
    return target


def main() -> None:
    """Write the climatology tables (`--climatology`) or the bundle."""
    parser = argparse.ArgumentParser(description=inspect.getdoc(sys.modules[__name__]))
    parser.add_argument(
        "--climatology",
        action="store_true",
        help="Write each farm's climatology table and check it equals experiment 785's.",
    )
    args = parser.parse_args()
    check_required_attributes()
    if args.climatology:
        from studies.pv_dataset import pv_sites

        print(build_climatology(farms=pv_sites().to_dicts()), flush=True)
    else:
        export_bundle()


if __name__ == "__main__":
    main()
