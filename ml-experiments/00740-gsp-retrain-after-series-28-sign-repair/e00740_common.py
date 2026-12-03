"""Experiment 740: the arms, their roots, the power patch, the review gates, and failure records.

Two arms retrain experiment 669's lag-enabled demand network at the two grid supply points (series
27, D6, and series 28, D1). They differ only in the sign of series 28's power:

- arm W reads experiment 607's observed-power grid as stored, which holds series 28 with the wrong
  sign, so arm W reproduces experiment 669;
- arm R reads a copy of that grid with every power column of series 28 negated
  (`e00740_inputs.py build`).

Power reaches experiment 669's code only through `e00087_common.OBSERVED_PATH`, which
`e00633_common.redirect()` resets to experiment 607's file on every call. `install_arm` therefore
wraps `redirect` so that every call points `OBSERVED_PATH` at the arm's file, and it must run before
any module loads the arrays (`e00087_fit_demand._series_and_arrays` caches them per process). It
also exports `E00669_ROOT`, which `e00669_common` reads at import, so that every work file of
experiment 669's code (pre-trained, step-2, and fine-tuned weights, B1 statistics, test matrices,
forecasts) lands under the arm's own root.

This module imports nothing from experiment 669's closure at import time, so a script can import it
first, install the arm, and only then import the closure.

Usage: `python e00740_common.py hashes` prints the review-marker body (the scripts' SHA-256);
`python e00740_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale.
"""

import hashlib
import json
import os
import resource
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["R", "W"]
MarkerType = Literal["code_review", "smoke_review", "results_review"]
RowSetType = Literal["test", "validation"]

ARMS: Final[tuple[ArmType, ...]] = ("R", "W")
NAME: Final[str] = "00740-gsp-retrain-after-series-28-sign-repair"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; every real run writes under it."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
"""Where the review markers live; a smoke run under a scratch root still reads the real markers."""
E669_NAME: Final[str] = "00669-one-year-backtest-of-the-lag-network-at-bulk-and-grid-supply-points"
E669_SEED_PREDS: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / E669_NAME / "work" / "gsp" / "seed_preds" / "K_LG35_B1"
)
"""Experiment 669's stored GSP forecasts (11 levels, share of capacity, native 09:00 origin)."""
E669_SHARED: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "backtest_year_2025-11_to_2026-10"
"""Experiment 669's `k.SHARED`, which ignores `E00669_ROOT`; nothing here may write to it."""
E398_FLAGS: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00398-load-shift-event-rescore-without-flagged-zero-actuals"
    / "flagged_keys.parquet"
)
SERIES_28: Final[int] = 28
"""Bicker Fen 132kV S STN, label D1: the series whose sign differs between the arms."""
SERIES_27: Final[int] = 27
"""Walpole 132kV S STN, label D6: identical in both arms."""
SITE_OF_SERIES: Final[dict[int, str]] = {SERIES_28: "D1", SERIES_27: "D6"}
GROUP: Final[str] = "gsp"
TAG: Final[str] = "K_LG35_B1"
MONTHS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
    "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10",
)  # fmt: skip
"""Experiment 669's 12 monthly folds; asserted equal to `e00669_common.MONTHS` after import."""
SEEDS: Final[tuple[int, ...]] = (0, 1)
SMOKE_MONTH: Final[str] = "2026-03"
"""The fold of the smoke test and of the hidden-power gate (experiment 669's audit fold)."""
HIDDEN_GATE_SEED: Final[int] = 0
RESEARCH_LEVELS: Final[tuple[float, ...]] = (
    0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99,
)  # fmt: skip
"""Experiment 669's 11 levels (`e00087_common.LEVELS`), read out for the reproduction gate only."""
RESEARCH_COLUMNS: Final[tuple[str, ...]] = (
    "q01", "q05", "q10", "q25", "q40", "q50", "q60", "q75", "q90", "q95", "q99",
)  # fmt: skip
DELIVERY_COLUMNS: Final[tuple[str, ...]] = (
    "q01", "q02", "q05", "q10", "q20", "q35", "q50", "q65", "q80", "q90", "q95", "q98", "q99",
)  # fmt: skip
"""Column names of NGED's 13 delivery levels, ordered as `contracts.common.DELIVERY_QUANTILES`."""
GATE_TOLERANCE: Final[float] = 1e-3
"""Arm W's largest allowed absolute quantile difference from experiment 669, share of capacity."""
LAG_CLIP_SD: Final[float] = 5.0
"""`e00397_prep.INPUT_CLIP_SD`, the clip of the lag z-scores; asserted equal after import."""
FAILED_CHAIN_EXIT: Final[int] = 3
"""Exit code of a script or chain that raised; differs from the launcher's refusal codes."""
MISSING_MARKER_EXIT: Final[int] = 5
GPU_BUSY_EXIT: Final[int] = 75
"""Exit code of the launcher when another process holds the GPU (set in `gpu.sh`)."""

IMPORTED_ATTRIBUTES: Final[dict[str, tuple[str, ...]]] = {
    "e00087_common": (
        "OBSERVED_PATH", "ERA5_PATH", "GRID_END", "PUBLICATION_DELAY", "grid_index", "take",
        "series_table", "demand_frame_path",
    ),
    "e00087_fit_demand": ("_CACHE", "_series_and_arrays"),
    "e00397_models": ("mixture_parts", "mixture_quantiles", "Z_LIMIT", "BISECTION_STEPS", "LEVELS"),
    "e00397_prep": ("INPUT_CLIP_SD", "SUMMARY_DIR", "RAW_DIR", "primaries", "feature_names"),
    "e00410_stale_predict": ("cleaned_power", "FLAGGED_KEYS"),
    "e00418_prep": ("RAW_DIR",),
    "e00422_prep": ("GRID_START_US", "STEP_US", "cleaned_arrays"),
    "e00510_common": (
        "clean_stack", "COMPONENTS", "MAX_EPOCHS", "VALIDATION_ROWS", "WEIGHT_DECAY",
        "ROW_FRACTION", "BATCH", "GRAD_CLIP", "PATIENCE", "month_start", "month_stop", "us",
    ),
    "e00511_common": ("build_month", "window_of", "GpuMonth"),
    "e00560_data": ("raw_table",),
    "e00569_columns": ("COLUMNS",),
    "e00572_lags": ("lag_indices", "CAP_3_5H"),
    "e00574_fit": (
        "train", "pretrain_wt", "step2", "fit_arm", "new_model", "row_nll", "stats_file",
        "pretrained_dir", "step2_file", "model_file", "CTX", "SPEC", "W", "WORK", "W560", "EX",
        "N_B1", "N_B1_COLUMNS", "CADENCE", "CHECK", "common", "c", "k", "data", "base", "prep",
        "lg", "d560", "cols569", "mod",
    ),
    "e00669_fold": ("HIDE",),
    "e00574_model": ("b1_cols",),
    "e00611_pool": ("WORK", "group_table", "install", "prep422"),
    "e00633_common": ("ROOT", "E607", "redirect"),
    "e00669_common": ("ROOT", "SHARED", "MONTHS", "TAG", "NODE_SITES", "N_ORIGINS", "HALF_HOURS"),
    "e00669_fit": ("e", "W", "assemble", "ROOT"),
    "e00669_testrows": ("main",),
}  # fmt: skip
"""Every attribute that experiment 740's scripts take from experiment 669's import closure."""

INSTALLED: dict[str, str] = {}
"""The arm installed in this process (`arm`) and the observed-power file it reads (`observed`)."""


class IsolationError(RuntimeError):
    """An arm's inputs or outputs are not where the isolation rules put them."""


class ProcessExitError(RuntimeError):
    """A phase's process ended with an exit code that Python did not set (a signal or a crash)."""


SIGNAL_EXIT: Final[int] = 128
"""Exit codes from 128 up mean the process was ended by signal `code - 128` (9 is an OOM kill)."""


class GateError(RuntimeError):
    """A review marker is missing or records scripts that have changed since the review."""


def experiment_root() -> Path:
    """Return the folder that every output goes under: `E00740_ROOT`, or the data folder."""
    override = os.environ.get("E00740_ROOT")
    return Path(override).resolve() if override else DATA_DIR


def arm_root(*, arm: ArmType) -> Path:
    """Return the arm's root, which becomes experiment 669's `E00669_ROOT` for that arm."""
    return experiment_root() / f"arm_{arm}"


def e607_observed() -> Path:
    """Return experiment 607's observed-power grid (`e00633_common.E607 / "observed.parquet"`)."""
    return next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work" / "observed.parquet"


def observed_path(*, arm: ArmType) -> Path:
    """Return the observed-power file an arm reads: experiment 607's as stored, or its negation."""
    if arm == "W":
        return e607_observed()
    return arm_root(arm="R") / "inputs" / "observed.parquet"


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(DATA_DIR.resolve())


def install_arm(*, arm: ArmType, e00669_root: Path | None = None) -> None:
    """Point experiment 669's code at the arm's root and the arm's observed power.

    Must run before `e00669_common` is imported and before any array is loaded. `e00669_root`
    replaces the arm's root as `E00669_ROOT` (the hidden-power gate runs under a folder of its own).

    Args:
        arm: The arm to install, "R" (series 28 right-signed) or "W" (wrong-signed).
        e00669_root: The folder to use instead of the arm's root, or None for the arm's root.

    Raises:
        IsolationError: If `e00669_common` is already imported, an arm is already installed, the
            arrays are already loaded, or arm R's power file does not exist.
    """
    if "e00669_common" in sys.modules:
        msg = "e00669_common was imported before the arm was installed, so its ROOT is wrong"
        raise IsolationError(msg)
    if INSTALLED:
        msg = f"arm {INSTALLED['arm']} is already installed in this process"
        raise IsolationError(msg)
    target = observed_path(arm=arm)
    if not target.exists():
        msg = f"arm {arm}'s power file {target} does not exist; run e00740_inputs.py build"
        raise IsolationError(msg)
    os.environ["E00669_ROOT"] = str(e00669_root or arm_root(arm=arm))
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]

    if fd._CACHE:
        msg = "experiment 87's arrays are already loaded, so they hold the wrong arm's power"
        raise IsolationError(msg)
    original = k633.redirect

    def redirect() -> None:
        """Run experiment 633's redirect, then point the observed power at the arm's file."""
        original()
        common.OBSERVED_PATH = target

    k633.redirect = redirect
    redirect()
    INSTALLED.update(arm=arm, observed=str(target))


def assert_installed(*, arm: ArmType) -> None:
    """Assert that the arm is installed and that experiment 87 reads the arm's power file."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]

    if INSTALLED.get("arm") != arm:
        msg = f"arm {arm} is not the installed arm ({INSTALLED})"
        raise IsolationError(msg)
    k633.redirect()
    if Path(common.OBSERVED_PATH) != observed_path(arm=arm):
        msg = f"OBSERVED_PATH is {common.OBSERVED_PATH}, not arm {arm}'s file"
        raise IsolationError(msg)


def assert_d1_sign(*, arm: ArmType, d1_mean: float, what: str) -> None:
    """Assert that D1's mean power is positive in arm R and negative in arm W."""
    right = d1_mean > 0 if arm == "R" else d1_mean < 0
    if not right:
        msg = f"arm {arm}: D1's {what} has mean {d1_mean:.4f}, which has the other arm's sign"
        raise IsolationError(msg)
    print(f"arm {arm}: D1 {what} mean {d1_mean:+.4f} (sign as expected)", flush=True)


def cleaned_truth() -> tuple[dict[str, np.ndarray], dict[int, float], dict[int, str]]:
    """Return the installed arm's cleaned power over capacity per site, the capacities, and sites.

    The cleaning is experiment 669's: experiment 398's flagged half-hours are NaN
    (`e00410_stale_predict.cleaned_power`). The truth is in the installed arm's sign convention.

    Returns:
        Each GSP site's cleaned power (share of effective capacity) on experiment 87's grid, each
        series' effective capacity in MW, and each series' site label.
    """
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import polars as pl

    if not INSTALLED:
        msg = "install an arm before reading the truth"
        raise IsolationError(msg)
    series, arrays = fd._series_and_arrays()
    table = series.filter(pl.col("time_series_id").is_in(list(SITE_OF_SERIES)))
    clean = stale.cleaned_power(arrays=arrays, series=table)
    capacity = {
        int(r["time_series_id"]): float(r["effective_capacity_mw"])
        for r in table.iter_rows(named=True)
    }
    sites = {int(r["time_series_id"]): str(r["site"]) for r in table.iter_rows(named=True)}
    if sites != SITE_OF_SERIES:
        msg = f"the series table maps the GSP series to {sites}"
        raise IsolationError(msg)
    assert_d1_sign(
        arm=INSTALLED["arm"],  # ty: ignore[invalid-argument-type]
        d1_mean=float(np.nanmean(clean["D1"])),
        what="cleaned truth",
    )
    return clean, capacity, sites


def missing_attributes(*, modules: dict[str, object]) -> list[str]:
    """Return every `module.attribute` of `IMPORTED_ATTRIBUTES` that an imported module lacks.

    Args:
        modules: The imported modules by name; a name absent here is reported as missing.

    Returns:
        The missing names, empty when every attribute exists.
    """
    missing = []
    for name, attributes in IMPORTED_ATTRIBUTES.items():
        module = modules.get(name)
        missing += [f"{name}.{a}" for a in attributes if module is None or not hasattr(module, a)]
    return missing


CLOSURE_MODULES: Final[tuple[str, ...]] = (
    "e00011_term_dates",
    "e00087_common",
    "e00087_fit_demand",
    "e00087_offset",
    "e00087_regimes",
    "e00377_adapter",
    "e00377_score",
    "e00381_score",
    "e00391_stage1",
    "e00397_fit",
    "e00397_models",
    "e00397_prep",
    "e00400_blend",
    "e00400_mixture",
    "e00402_counterfactual",
    "e00402_inject",
    "e00402_mixture",
    "e00402_worlds",
    "e00410_stale_predict",
    "e00418_prep",
    "e00422_prep",
    "e00428_data",
    "e00428_fit",
    "e00428_history",
    "e00428_models",
    "e00428_predict",
    "e00428_windows",
    "e00437_features",
    "e00448_run",
    "e00510_common",
    "e00510_fit",
    "e00511_common",
    "e00511_fit",
    "e00513_data",
    "e00513_shape",
    "e00515_features",
    "e00515_fit",
    "e00515_placebo",
    "e00545_model",
    "e00558_lags",
    "e00559_extra",
    "e00559_model",
    "e00559_model_drift",
    "e00559_wt",
    "e00560_data",
    "e00560_model",
    "e00562_columns",
    "e00565_model_variants",
    "e00568_spread",
    "e00569_columns",
    "e00572_lags",
    "e00572_model",
    "e00574_fit",
    "e00574_model",
    "e00591_model",
    "e00611_pool",
    "e00633_common",
    "e00669_common",
    "e00669_fit",
    "e00669_fold",
    "e00669_testrows",
)
"""The 61 modules of earlier experiments that experiment 740's scripts import."""


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts, the import closure, and `src/studies`.

    This folder's scripts are keyed by file name, the closure's modules as `closure/<file>`, and
    `src/studies`' files as `studies/<path>`, so an edit to any code a phase runs makes a marker
    stale.
    """
    files = {p.name: p for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]}
    experiments = CODE_DIR.parent
    for name in CLOSURE_MODULES:
        found = sorted(experiments.glob(f"*/{name}.py"))
        if len(found) != 1:
            msg = f"the closure module {name} is in {len(found)} experiment folders, not 1"
            raise IsolationError(msg)
        files[f"closure/{name}.py"] = found[0]
    studies = experiments.parent / "src" / "studies"
    for path in studies.rglob("*.py"):
        files[f"studies/{path.relative_to(studies)}"] = path
    return {key: hashlib.sha256(files[key].read_bytes()).hexdigest() for key in sorted(files)}


def require_marker(*, marker: MarkerType, script: str | None = None) -> None:
    """Refuse to continue unless the review marker exists and records the scripts as they are now.

    A marker is `REVIEWS_DIR/<marker>.json` holding `{"scripts": {name: sha256}}`, written from
    `python e00740_common.py hashes` when the review passes. A reviewed script edited after the
    review has a different hash, so it needs a re-check limited to the diff and a new marker before
    it runs. A script added after the review (such as the later report script) does not block the
    reviewed scripts, but the script that asks for the gate must itself be in the marker.

    Args:
        marker: The review whose marker is required.
        script: The script asking for the gate; defaults to the running script's file name.

    Raises:
        GateError: If the marker is missing, a recorded script's hash differs from its hash now,
            or the asking script is not in the marker.
    """
    path = REVIEWS_DIR / f"{marker}.json"
    if not path.exists():
        msg = f"review marker {path} is missing; this phase waits for its review"
        raise GateError(msg)
    recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
    now = script_hashes()
    changed = sorted(n for n in recorded if recorded[n] != now.get(n))
    if changed:
        msg = f"scripts changed since the review in {path}: {changed}; re-check the diff first"
        raise GateError(msg)
    asking = script or Path(sys.argv[0]).name
    if asking not in recorded:
        msg = f"{asking} is not among the scripts the review in {path} recorded"
        raise GateError(msg)
    print(f"review marker {marker} found; {len(recorded)} script hashes match", flush=True)


def gate_phase(*, marker: MarkerType, smoke: bool, writes: Path) -> None:
    """Apply the review gate of a phase.

    A smoke run needs the code review. A run that writes into the experiment's data folder needs
    `marker`. A CPU check that writes only under a scratch root needs no marker.

    Args:
        marker: The review marker a full run of the phase needs.
        smoke: Whether the phase runs in smoke mode.
        writes: The folder the phase writes into.

    Raises:
        GateError: If the marker the phase needs is missing or stale.
    """
    if smoke:
        require_marker(marker="code_review")
    elif under_data_dir(path=writes):
        require_marker(marker=marker)
    else:
        print(f"no review gate: every output goes under the scratch root {writes}", flush=True)


def shared_listing() -> dict[str, tuple[int, int]]:
    """Return the size and modification time of every file under experiment 669's shared folders.

    Covers `k.SHARED` and experiment 669's stored GSP forecasts, which arm W is compared with and
    which nothing here may change.
    """
    out: dict[str, tuple[int, int]] = {}
    for folder in (E669_SHARED, E669_SEED_PREDS):
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                stat = path.stat()
                out[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return out


def assert_shared_unchanged(*, before: dict[str, tuple[int, int]]) -> None:
    """Raise if any file under experiment 669's shared folders appeared, vanished, or changed."""
    after = shared_listing()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    if changed:
        msg = f"files under experiment 669's shared folders changed: {changed[:10]}"
        raise IsolationError(msg)


def write_failure_record(*, folder: Path, phase: str, arm: str, error: BaseException) -> Path:
    """Write a JSON record of a failed phase, with the exception message and its traceback.

    Args:
        folder: The folder the record goes in (created if absent).
        phase: The phase that failed, such as `fit 2026-03`.
        arm: The arm, or `-` for a phase that covers both arms.
        error: The exception that ended the phase.

    Returns:
        The record's path.
    """
    stamp = datetime.now(tz=UTC)
    record = {
        "phase": phase,
        "arm": arm,
        "time_utc": stamp.isoformat(),
        "exception_type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in phase)
    path = folder / f"failure_{safe}_{arm}_{stamp:%Y%m%dT%H%M%S%f}.json"
    path.write_text(json.dumps(record, indent=1))
    return path


def record_peak(*, folder: Path, phase: str, arm: str) -> None:
    """Append the process's peak resident memory and the GPU's peak allocation to `peaks.jsonl`."""
    peak = {
        "phase": phase,
        "arm": arm,
        "time_utc": datetime.now(tz=UTC).isoformat(),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        peak["gpu_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "peaks.jsonl").open("a") as handle:
        handle.write(json.dumps(peak) + "\n")


def run_guarded(*, phase: str, arm: str, main: Callable[[], None]) -> int:
    """Run `main`; on an exception write a failure record and return `FAILED_CHAIN_EXIT`.

    Args:
        phase: The phase name for the record and the peak log.
        arm: The arm, or `-`.
        main: The phase's work.

    Returns:
        0 on success, `MISSING_MARKER_EXIT` when a review gate refused, and `FAILED_CHAIN_EXIT`
        otherwise.
    """
    logs = experiment_root() / "logs"
    try:
        main()
    except GateError as error:
        print(f"REFUSED: {error}", file=sys.stderr, flush=True)
        return MISSING_MARKER_EXIT
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code says so
        path = write_failure_record(folder=logs, phase=phase, arm=arm, error=error)
        record_peak(folder=logs, phase=f"{phase} (failed)", arm=arm)
        traceback.print_exception(error)
        print(f"FAILED: {phase} (arm {arm}); record {path}", file=sys.stderr, flush=True)
        return FAILED_CHAIN_EXIT
    record_peak(folder=logs, phase=phase, arm=arm)
    return 0


def main() -> None:
    """Print the review-marker body, or check a marker (exit 5 when it is missing or stale)."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hashes":
        print(json.dumps({"scripts": script_hashes()}, indent=1))
    elif command == "require" and len(sys.argv) == 4:
        try:
            require_marker(marker=sys.argv[2], script=sys.argv[3])  # ty: ignore[invalid-argument-type]
        except GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            sys.exit(MISSING_MARKER_EXIT)
    elif command == "exit-record" and len(sys.argv) == 5:
        code = int(sys.argv[4])
        cause = f"killed by signal {code - 128}" if code >= SIGNAL_EXIT else "ended outside Python"
        error = ProcessExitError(f"the process exited with code {code} ({cause})")
        path = write_failure_record(
            folder=experiment_root() / "logs", phase=sys.argv[2], arm=sys.argv[3], error=error
        )
        print(f"FAILED: {sys.argv[2]} exited with code {code}; record {path}", file=sys.stderr)
    else:
        print(
            "usage: e00740_common.py hashes | require MARKER SCRIPT | exit-record PHASE ARM CODE",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
