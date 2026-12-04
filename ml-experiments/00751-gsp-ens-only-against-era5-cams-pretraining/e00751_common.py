"""Experiment 751: constants, paths, review gates, and the pure helpers of the two new arms.

Experiment 751 compares two recipes with arm R3 (experiment 750's ten seeds of experiment 740's arm
R: ERA5 and CAMS pre-training, step 2 on 730 days of ENS rows, a 90-day fine-tune):

- arm O trains on ENS forecasts alone: stage A trains the whole network from random weights on the
  ENS rows from 2021-10-01, with every offset knot trainable, and stage B is arm R3's fine-tune;
- arm R3L is arm R3 with step 2 on the same long ENS history as arm O's stage A.

This module imports nothing from experiment 669's closure at import time and no `torch` at import
time, so the tests can import it without either.

Usage: `python e00751_common.py hashes` prints the review-marker body (the scripts' SHA-256);
`python e00751_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale;
`python e00751_common.py exit-record PHASE ARM CODE` writes a failure record for a signal exit.
"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import e00740_common as k740  # ty: ignore[unresolved-import]
import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["O", "R3L", "R3"]
MarkerType = Literal["code_review", "smoke_review", "results_review"]

NAME: Final[str] = "00751-gsp-ens-only-against-era5-cams-pretraining"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; every real run writes under it."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
"""Where the review markers live; a smoke run under a scratch root still reads the real markers."""
INPUTS: Final[Path] = DATA_DIR / "inputs"
SUMMARY_DIR: Final[Path] = INPUTS / "ens_summary_nodes"
RAW_DIR: Final[Path] = INPUTS / "raw"
TRAILING_DIR: Final[Path] = INPUTS / "trailing437_nodes"
FLAGGED_KEYS: Final[Path] = INPUTS / "flagged_keys.parquet"
K633_TRAILING_DIR: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00633-*"), ML_EXPERIMENTS_DATA_DIR / "00633-missing")
    / "inputs"
    / "trailing437_nodes"
)
"""Experiment 633's B1 tables, which arm R3's fine-tunes and forecasts read; read only."""
E740_OBSERVED: Final[Path] = k740.DATA_DIR / "arm_R" / "inputs" / "observed.parquet"
"""Experiment 740's arm R power grid (series 28 negated), read only."""
E750_NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
E750_ARM_R: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E750_NAME / "arm_R"
E750_WORK: Final[Path] = E750_ARM_R / "work" / k740.GROUP
"""Experiment 750's work folder: arm R3's networks, B1 scales, and forecasts."""
E750_PRETRAINED: Final[Path] = E750_WORK / f"pretrained_{k740.TAG}"
E750_STATS: Final[Path] = E750_WORK / "stats" / "B1"
E750_MODELS: Final[Path] = E750_WORK / "models" / k740.TAG
E750_CHECKS: Final[Path] = E750_ARM_R / "checks"
E750_W560: Final[Path] = E750_ARM_R / "inputs" / "w560"
"""Experiment 750's expected-weather cache, built from experiment 633's matrices; read only."""

ARMS: Final[tuple[ArmType, ...]] = ("O", "R3L", "R3")
FIT_ARMS: Final[tuple[ArmType, ...]] = ("O", "R3L")
ROOT_ARM: Final[dict[str, str]] = {"O": "O", "R3L": "R3L", "R3": "R3L"}
"""The arm whose root a process installs; arm R3 is read out under arm R3L's root."""
MONTHS: Final[tuple[str, ...]] = k740.MONTHS
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
SMOKE_SEEDS: Final[tuple[int, ...]] = (0, 9)
SMOKE_MONTH: Final[str] = k740.SMOKE_MONTH
LONG_WINDOW_START: Final[str] = "2021-10-01"
"""The first valid time of arm O's stage A and arm R3L's step 2."""
FINE_TUNE_WINDOW_DAYS: Final[int] = 730
LONG_WINDOW_SLACK_DAYS: Final[float] = 1e-3
"""The long window reaches 86 s before its first valid time, so a 2021-10-01 00:00 row is kept."""
FIRST_KNOT_MONTH: Final[str] = "2021-10"
KNOT_ORIGIN_MONTH: Final[str] = "2019-09"
"""The monthly offset knots start here (`e00559_extra.DriftColumns`)."""
CLIM_MIN_LEAD_HOURS: Final[float] = 147.0
"""Days 6 to 13: 144 h from the 12:00 contract origin is 147 h from the network's 09:00 origin."""
N_ENS_COLUMNS: Final[int] = 14
N_NON_LAG_COLUMNS: Final[int] = 37

FAILED_EXIT: Final[int] = k740.FAILED_CHAIN_EXIT
GATE_FAILED_EXIT: Final[int] = 4
MISSING_MARKER_EXIT: Final[int] = k740.MISSING_MARKER_EXIT
CONTROL_MISSING_EXIT: Final[int] = 6
"""Experiment 750's pre-trained networks, B1 scales, or fine-tuned networks are not there yet."""
GPU_BUSY_EXIT: Final[int] = 75
GPU_FREE_MIB: Final[int] = 13_000
"""The launcher refuses to start a GPU phase with less free memory than this (exit 76)."""
NOT_HASHED: Final[frozenset[str]] = frozenset(
    {"e00751_fetch_cams15.py", "e00751_validate_cams15.py", "e00751_inputs.py"}
)
"""Scripts of this folder that the fit chain does not run, so an edit does not stale a marker.

`e00751_inputs.py` is in the set because its output is gated by its own known-answer checks."""

# Attributes taken from experiment 740's scripts and from experiment 669's import closure, in
# addition to `e00740_common.IMPORTED_ATTRIBUTES`. The static test checks the first dictionary; the
# `import-check` command checks the second under the installed arm.
FROM_740: Final[dict[str, tuple[str, ...]]] = {
    "e00740_common": (
        "install_arm", "assert_installed", "assert_d1_sign", "observed_path", "run_guarded",
        "experiment_root", "DATA_DIR", "GROUP", "TAG", "MONTHS", "SERIES_27", "SERIES_28",
        "DELIVERY_COLUMNS", "RESEARCH_COLUMNS", "IsolationError", "GateError", "LAG_CLIP_SD",
        "write_failure_record", "record_peak", "script_hashes", "shared_listing",
        "assert_shared_unchanged", "FAILED_CHAIN_EXIT", "MISSING_MARKER_EXIT", "ProcessExitError",
        "IMPORTED_ATTRIBUTES", "missing_attributes", "GATE_TOLERANCE", "HIDDEN_GATE_SEED",
        "SITE_OF_SERIES", "INSTALLED", "E398_FLAGS", "SIGNAL_EXIT", "SMOKE_MONTH",
    ),
    "e00740_fit": (
        "recording_train", "save_history", "standardiser_sha256", "install_build_month_recorder",
        "record_b1_scales", "readout", "read_out", "keys_frame", "write_frame", "origin_test",
        "run_testrows", "hide_from_cap", "write_checks", "stored_difference", "STATE", "CHECKS",
        "READOUT_CHUNK", "READOUT_MATCH", "mixture_quantiles_at", "load_closure",
    ),
}  # fmt: skip
FROM_CLOSURE: Final[dict[str, tuple[str, ...]]] = {
    "e00397_prep": ("Standardiser", "WINDOW_DAYS", "RAW_DIR", "SUMMARY_DIR", "FIRST_RUN"),
    "e00410_stale_predict": ("FLAGGED_KEYS",),
    "e00428_data": ("build_fold", "non_lag_layout"),
    "e00437_features": ("TRAILING_DIR",),
    "e00510_common": (
        "select_rows", "WINDOW_DAYS", "PRETRAIN_LR", "MAX_EPOCHS", "DAY_US", "CUTOFF_AGE_US",
        "Refit", "clean_stack", "month_start", "us", "serving_quantiles",
    ),
    "e00511_common": ("build_month", "GpuMonth"),
    "e00572_lags": ("lag_stats",),
    "e00560_data": ("raw_table",),
    "e00574_fit": (
        "embargoed", "step2_file", "fine_tune", "UNIFORM_HALF_LIFE", "load_pretrained_fresh",
        "pretrained_dir", "pretrained_file", "stats_file", "model_file", "new_model", "KNOTS",
        "CTX", "SPEC", "W", "WORK", "W560", "step2", "fit_arm", "train",
    ),
    "e00669_fit": ("e", "W", "assemble"),
}  # fmt: skip


class ControlMissingError(RuntimeError):
    """Experiment 750's stored networks or B1 scales, which arm R3 and arm R3L read, are missing."""


class GateFailedError(RuntimeError):
    """A gate of the plan failed: the scalers are not arm R3's, or the hidden-power gate failed."""


def experiment_root() -> Path:
    """Return the folder every output goes under: `E751_ROOT`, or the experiment's data folder."""
    override = os.environ.get("E751_ROOT")
    return Path(override).resolve() if override else DATA_DIR


def arm_root(*, arm: str) -> Path:
    """Return an arm's root, which becomes experiment 669's `E00669_ROOT` for that arm."""
    return experiment_root() / f"arm_{ROOT_ARM.get(arm, arm)}"


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(DATA_DIR.resolve())


def missing_attributes(*, modules: dict[str, Any], wanted: dict[str, tuple[str, ...]]) -> list[str]:
    """Return every `module.attribute` of `wanted` that an imported module lacks."""
    missing = []
    for name, attributes in wanted.items():
        module = modules.get(name)
        missing += [f"{name}.{a}" for a in attributes if module is None or not hasattr(module, a)]
    return missing


# --- review gates -------------------------------------------------------------------------------


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's fit scripts and of what experiment 740's markers hash.

    This folder's files are keyed as `e751/<name>`. Experiment 740's keys (its scripts, the 61
    closure modules as `closure/<file>`, and `src/studies`) are kept as they are.
    """
    files = {
        f"e751/{p.name}": p
        for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]
        if p.name not in NOT_HASHED
    }
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def require_marker(*, marker: MarkerType, script: str) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The marker's name (`code_review`, `smoke_review`, or `results_review`).
        script: The script's key, such as `e751/e00751_fit.py`.

    Raises:
        k740.GateError: If the marker is missing, a recorded hash differs from the hash now, or
            `script` (keyed as `e751/<name>`) is not among the recorded scripts.
    """
    path = REVIEWS_DIR / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise k740.GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise k740.GateError(msg)
    if script not in recorded:
        msg = f"{script} is not among the scripts the review in {path} recorded"
        raise k740.GateError(msg)
    print(f"review marker {marker} found; {len(recorded)} script hashes match", flush=True)


def run_guarded(*, phase: str, arm: str, main: Any) -> int:
    """Run `main` under experiment 740's guard; exit 4 is a failed gate, 6 a missing control.

    Both write a failure record with the message and the traceback, as any other failure does.
    """
    outcome = {"code": None}

    def wrapped() -> None:
        try:
            main()
        except (ControlMissingError, GateFailedError) as error:
            missing = isinstance(error, ControlMissingError)
            path = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=arm, error=error
            )
            label = "CONTROL MISSING" if missing else "GATE FAILED"
            print(f"{label}: {error}; record {path}", file=sys.stderr, flush=True)
            outcome["code"] = CONTROL_MISSING_EXIT if missing else GATE_FAILED_EXIT

    code = k740.run_guarded(phase=phase, arm=arm, main=wrapped)
    return code if outcome["code"] is None else int(outcome["code"])  # ty: ignore[invalid-argument-type]


# --- scalers (arm R3's, applied to every row set of the two new arms) ---------------------------


@dataclass
class Scalers:
    """Arm R3's per-fold scalers: standardiser, target statistics, and pooled lag statistics."""

    mean: np.ndarray
    std: np.ndarray
    mask: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    lag_stats: np.ndarray

    def digests(self) -> dict[str, str]:
        """Return one SHA-256 per scaler, of the array's bytes in float64."""
        out = {}
        for name in ("mean", "std", "target_mean", "target_std", "lag_stats"):
            data = np.ascontiguousarray(np.asarray(getattr(self, name), dtype=np.float64))
            out[name] = hashlib.sha256(data.tobytes()).hexdigest()
        out["mask"] = hashlib.sha256(np.ascontiguousarray(self.mask).tobytes()).hexdigest()
        return out


def scaler_differences(*, a: Scalers, b: Scalers) -> list[str]:
    """Return the names of the scalers whose bytes differ between `a` and `b`."""
    da, db = a.digests(), b.digests()
    return [name for name in da if da[name] != db[name]]


def assert_scalers_equal(*, a: Scalers, b: Scalers, what: str) -> None:
    """Raise `GateFailedError` unless every scaler of `a` is byte-equal to `b`'s."""
    differing = scaler_differences(a=a, b=b)
    if differing:
        msg = f"{what}: scalers differ from arm R3's: {differing}"
        raise GateFailedError(msg)


def long_window_days(*, month: str) -> float:
    """Return the window (days) from `LONG_WINDOW_START` to the fold's cut-off, plus the slack."""
    from datetime import UTC, datetime

    cut = datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
    start = datetime.fromisoformat(LONG_WINDOW_START).replace(tzinfo=UTC)
    return (cut - start).total_seconds() / 86_400 + LONG_WINDOW_SLACK_DAYS


# --- knots --------------------------------------------------------------------------------------


def make_knots_trainable(*, model: Any) -> None:
    """Turn an `ft`-stage network's frozen old knots and newest knot into one trainable parameter.

    An `ft`-stage `LagOffsetMdn` holds `knots_old` (a buffer) and `knot_new` (a parameter). This
    replaces both by `knots`, a parameter of shape (series, knots, 1), and makes `all_knots()`
    return
    it, as experiment 572's `OffsetFtOnly` does for its own network. Call it before `.to(device)`.
    """
    import torch

    n_series, n_old = model.knots_old.shape[:2]
    del model.knots_old, model.knot_new
    model.knots = torch.nn.Parameter(torch.zeros(n_series, n_old + 1, 1))
    model.all_knots = lambda: model.knots


def stage_b_state(*, state: dict[str, Any]) -> dict[str, Any]:
    """Return a stage-A state dict with `knots` split into the stage-B network's two knot tensors.

    The stage-B network (an `ft`-stage network) keeps the older knots as the buffer `knots_old` and
    the newest as the parameter `knot_new`. Every other tensor is copied unchanged.
    """
    knots = state["knots"]
    out = {a: v for a, v in state.items() if a != "knots"}
    out["knots_old"] = knots[:, :-1].clone()
    out["knot_new"] = knots[:, -1].clone()
    return out


def knot_index(*, month: str) -> int:
    """Return the index of a month's knot (one knot at the first of each month from 2019-09)."""
    year, mon = (int(part) for part in month.split("-"))
    y0, m0 = (int(part) for part in KNOT_ORIGIN_MONTH.split("-"))
    return (year - y0) * 12 + (mon - m0)


def knot_summary(*, knots: np.ndarray, last_month: str) -> dict[str, float | int]:
    """Summarise the knots from `FIRST_KNOT_MONTH` to the fold's last knot.

    Args:
        knots: All knots, shape (series, knots, 1) or (series, knots).
        last_month: The fold's month, whose knot is the last.

    Returns:
        The count of knots from `FIRST_KNOT_MONTH`, how many are non-zero, whether all are zero, and
        their largest and mean absolute values.
    """
    first = knot_index(month=FIRST_KNOT_MONTH)
    used = np.asarray(knots)[:, first : knot_index(month=last_month) + 1].reshape(len(knots), -1)
    return {
        "knots_from_2021_10": int(used.shape[1]),
        "nonzero": int(np.count_nonzero(used)),
        "all_zero": bool(not np.any(used)),
        "max_abs": float(np.abs(used).max()) if used.size else 0.0,
        "mean_abs": float(np.abs(used).mean()) if used.size else 0.0,
    }


# --- climatological weather ---------------------------------------------------------------------

HALF_HOUR_US: Final[int] = 1_800_000_000


def clim_keys(*, valid_us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each valid time's UTC calendar month (0 to 11) and half-hour of the day (0 to 47)."""
    months = valid_us.astype("datetime64[us]").astype("datetime64[M]").astype(np.int64) % 12
    return months, (valid_us // HALF_HOUR_US) % 48


def climatology_table(
    *, primary: np.ndarray, valid_us: np.ndarray, x: np.ndarray, columns: np.ndarray, n_primary: int
) -> np.ndarray:
    """Return the mean of `x[:, columns]` by series, UTC month, and half-hour of the day.

    Args:
        primary: The series index of each row.
        valid_us: Each row's valid time in microseconds since the epoch, UTC.
        x: The input matrix, one row per forecast row.
        columns: The columns of `x` to average.
        n_primary: The number of series.

    Returns:
        An array of shape (series, 12, 48, len(columns)) of means.

    Raises:
        ValueError: If a series, month, and half-hour cell has no row.
    """
    month, half_hour = clim_keys(valid_us=valid_us)
    cell = (primary * 12 + month) * 48 + half_hour
    n_cells = n_primary * 12 * 48
    count = np.bincount(cell, minlength=n_cells)
    if (count == 0).any():
        msg = f"{int((count == 0).sum())} climatology cells have no fine-tune row"
        raise ValueError(msg)
    table = np.empty((n_cells, len(columns)), dtype=np.float64)
    for j, column in enumerate(columns):
        table[:, j] = np.bincount(cell, weights=x[:, column].astype(np.float64), minlength=n_cells)
    return (table / count[:, None]).reshape(n_primary, 12, 48, len(columns)).astype(np.float32)


def apply_climatology(
    *, x: np.ndarray, primary: np.ndarray, valid_us: np.ndarray, table: np.ndarray,
    columns: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """Return a copy of `x` whose `columns` hold the climatology of each row's cell."""
    month, half_hour = clim_keys(valid_us=valid_us)
    out = x.copy()
    out[:, columns] = table[primary, month, half_hour]
    return out


# --- command line -------------------------------------------------------------------------------


def main() -> None:
    """Print the review-marker body, check a marker (exit 5), or record a signal exit."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except k740.GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    elif command == "exit-record" and len(sys.argv) == 5:
        code = int(sys.argv[4])
        cause = (
            f"killed by signal {code - 128}" if code >= k740.SIGNAL_EXIT else "ended outside Python"
        )
        error = k740.ProcessExitError(f"the process exited with code {code} ({cause})")
        path = k740.write_failure_record(
            folder=experiment_root() / "logs", phase=sys.argv[2], arm=sys.argv[3], error=error
        )
        print(f"FAILED: {sys.argv[2]} exited with code {code}; record {path}", file=sys.stderr)
    else:
        print(
            "usage: e00751_common.py hashes | require MARKER SCRIPT | exit-record PHASE ARM CODE",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
