"""Experiment 760: constants, paths, review gates, and the exit codes of the arm R family.

Experiment 760 refits experiment 740's lag-enabled network (arm R) on 25 monthly folds from 2024-11
to 2026-11, plus a ship fold at 2026-12, and compares three variants with it: arm RL (the second
training stage reads every ENS row from 2021-10-01), arm RG (one network per grid supply point), and
arm RZ (the two previous-day CAMS columns are zero in every training stage).

This module imports nothing from experiment 669's closure at import time and no `torch`, so the
tests can import it without either.

Usage: `python e00760_common.py hashes` prints the review-marker body (the scripts' SHA-256);
`python e00760_common.py require MARKER SCRIPT` exits 5 if the marker is missing or stale;
`python e00760_common.py exit-record PHASE ARM CODE` writes a failure record for a signal exit.

Exit codes of every script and of the launcher:

- 0 done;
- 3 the phase failed (a failure record with the message and the traceback is under `logs/`);
- 4 a gate failed (reproduction, hidden-power, scalers, data checks, climatology rule, GPU budget);
- 5 a review marker is missing or stale, or the sealed marker does not hold;
- 6 the inputs, or arm R's stored networks that arms RL and RZ read, are missing;
- 75 the launcher found no GPU reading (`nvidia-smi` gave nothing);
- 76 the launcher found less than `GPU_FREE_MIB` of free GPU memory.
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import e00740_common as k740  # ty: ignore[import-not-found]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ArmType = Literal["R", "RL", "RG", "RZ"]
MarkerType = Literal[
    "data_review", "code_review", "smoke_review", "fixed_code_review", "results_review"
]

NAME: Final[str] = "00760-gsp-extended-folds-arm-r-family"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder; every real run writes under it."""
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_DIR: Final[Path] = CODE_DIR.parents[1]
REVIEWS_DIR: Final[Path] = DATA_DIR / "reviews"
"""Where the review markers live; a smoke run under a scratch root still reads the real markers."""
INPUTS: Final[Path] = DATA_DIR / "inputs"
SEALED_MARKER: Final[Path] = REVIEWS_DIR / "sealed_marker.json"
RESULT_MD: Final[str] = f"docs/ml-experiments/{NAME}/result.md"
"""The write-up's path in the repository; the sealed marker's commit must hold the verdict in it."""

E740_NAME: Final[str] = "00740-gsp-retrain-after-series-28-sign-repair"
E750_NAME: Final[str] = "00750-gsp-lag-network-ten-seeds"
E751_NAME: Final[str] = "00751-gsp-ens-only-against-era5-cams-pretraining"
E740_OBSERVED: Final[Path] = k740.DATA_DIR / "arm_R" / "inputs" / "observed.parquet"
"""Experiment 740's arm R power grid (series 28 negated, to 2026-11-06 14:00); read only."""
E750_ARM_R: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E750_NAME / "arm_R"
E750_WORK: Final[Path] = E750_ARM_R / "work" / k740.GROUP
E751_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / E751_NAME
E751_WORK_R3L: Final[Path] = E751_ROOT / "arm_R3L" / "work" / k740.GROUP

# --- folds --------------------------------------------------------------------------------------


def _months(*, first: str, count: int) -> tuple[str, ...]:
    year, month = (int(part) for part in first.split("-"))
    out = []
    for i in range(count):
        index = (month - 1) + i
        out.append(f"{year + index // 12}-{index % 12 + 1:02d}")
    return tuple(out)


FOLDS: Final[tuple[str, ...]] = _months(first="2024-11", count=25)
"""The 25 scored folds, 2024-11 to 2026-11, named by the month of their cut-off."""
DEV_FOLDS: Final[tuple[str, ...]] = FOLDS[:20]
"""Development folds 2024-11 to 2026-06; only these decide anything."""
SEALED_FOLDS: Final[tuple[str, ...]] = FOLDS[20:]
"""Sealed folds 2026-07 to 2026-11, scored once by `e00760_sealed.py`."""
SHIP_FOLD: Final[str] = "2026-12"
ALL_FIT_MONTHS: Final[tuple[str, ...]] = (*FOLDS, SHIP_FOLD)
GATE_FOLDS: Final[tuple[str, ...]] = (
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
)
"""Folds on which arm R must reproduce experiment 750's stored forecasts."""
MONTH_SETS: Final[dict[str, tuple[str, ...]]] = {
    "gate": GATE_FOLDS,
    "rest": tuple(m for m in FOLDS if m not in GATE_FOLDS),
    "folds": FOLDS,
    "ship": (SHIP_FOLD,),
    "all": ALL_FIT_MONTHS,
    "dev": DEV_FOLDS,
    "sealed": SEALED_FOLDS,
}
"""Named month sets that `run_fits.sh` reads through `e00760_common.py months NAME`."""
AUDIT_FOLD: Final[str] = "2026-04"
"""Experiment 750's fold whose early-stopping rows differ here; reported, never gated."""
DEV_VALID_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""Development rows have a valid time before this instant."""
SEALED_VALID_END: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
"""Sealed rows have a valid time before this instant (exclusive)."""
GRID_END: Final[datetime] = datetime(2026, 12, 19, 23, 30, tzinfo=UTC)
"""The grid ends at the last valid time of the ship fold (2026-12-04 09:00 + 351 h)."""
TRUTH_END: Final[datetime] = datetime(2026, 12, 5, 2, 0, tzinfo=UTC)
FIRST_ORIGIN_DAY: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
N_ORIGINS: Final[int] = 760
"""Origin days 2024-11-01 to 2026-11-30."""
SHIP_FIRST_ORIGIN_DAY: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
N_SHIP_ORIGINS: Final[int] = 4
"""Origin days 2026-12-01 to 2026-12-04, the ship fold's forecasts."""
OBSERVED_MERGE_AT: Final[datetime] = datetime(2026, 11, 6, 14, 0, tzinfo=UTC)
"""Experiment 740's grid ends here; later readings come from the cleaned power table, unnegated."""

ARMS: Final[tuple[ArmType, ...]] = ("R", "RL", "RG", "RZ")
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
SMOKE_SEEDS: Final[tuple[int, ...]] = (0, 9)
SMOKE_MONTH: Final[str] = "2025-03"
"""A never-scored fold whose window holds the `substation_zero` flags of 2025-01."""
HIDDEN_FOLD: Final[str] = "2024-11"
HIDDEN_SEED: Final[int] = 0
RG_GROUPS: Final[dict[str, tuple[str, ...]]] = {"gsp_d1": ("D1",), "gsp_d6": ("D6",)}
"""Arm RG's two single-series groups; D1 is series 28 and D6 is series 27."""
GROUP_SERIES: Final[dict[str, int]] = {"gsp_d1": k740.SERIES_28, "gsp_d6": k740.SERIES_27}
SITES: Final[tuple[str, str]] = ("D1", "D6")
LONG_WINDOW_START: Final[str] = "2021-10-01"
FINE_TUNE_WINDOW_DAYS: Final[int] = 730
TAG: Final[str] = k740.TAG
N_NON_LAG_COLUMNS: Final[int] = 37
CAMS_COLUMNS: Final[tuple[str, str]] = ("cams_prev_day_mean", "cams_prev_day_csi")
CAMS_LAST_DAY: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)
"""The last UTC day with 24 hours of CAMS on disk (the 15-minute file ends 2026-12-01 00:00)."""
CAMS_MISSING_ORIGIN_DAYS: Final[tuple[datetime, ...]] = tuple(
    datetime(2026, 12, d, tzinfo=UTC) for d in (2, 3, 4)
)
"""Ship-fold origin days with no CAMS for the previous day; their CAMS columns are NaN."""
PRETRAIN_MATRICES_END: Final[datetime] = datetime(2026, 7, 31, 23, 30, tzinfo=UTC)
"""Stage 1's pre-training matrices end here for every fold from 2026-08 (disclosed)."""

REPRO_TOL: Final[float] = 1e-3
HIDDEN_TOL: Final[float] = 1e-5
HIDDEN_LOOSE_TOL: Final[float] = 1e-3
GPU_STOP_H: Final[float] = 10.6
Z_COUNTED: Final[float] = 2.4977054744
"""The two-sided 98.75% normal quantile (a Bonferroni level over 4 contrasts)."""
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261205
DISK_STOP_GB: Final[float] = 10.0

FAILED_EXIT: Final[int] = k740.FAILED_CHAIN_EXIT
GATE_FAILED_EXIT: Final[int] = 4
MISSING_MARKER_EXIT: Final[int] = k740.MISSING_MARKER_EXIT
CONTROL_MISSING_EXIT: Final[int] = 6
GPU_BUSY_EXIT: Final[int] = k740.GPU_BUSY_EXIT
GPU_FREE_MIB: Final[int] = 4_000
"""The launcher refuses to start a GPU phase with less free memory than this (exit 76)."""
GPU_LOW_MEMORY_EXIT: Final[int] = 76
CHAIN_EXITS: Final[tuple[int, ...]] = (
    FAILED_EXIT, GATE_FAILED_EXIT, MISSING_MARKER_EXIT, CONTROL_MISSING_EXIT,
)  # fmt: skip
"""The exit codes a script or the chain can set, none equal to a launcher code (75, 76)."""
NOT_HASHED: Final[frozenset[str]] = frozenset()
"""Every script of this folder is hashed, `e00760_data.py` included (it has its own marker)."""
E751_HASHED: Final[tuple[str, ...]] = (
    "e00751_common.py", "e00751_inputs.py", "e00751_stats.py", "e00751_score.py",
)  # fmt: skip
"""Experiment 751's files that this folder imports; they are hashed beside this folder's own."""

# Attributes taken from experiments 740 and 751 and from experiment 669's import closure. The
# static test checks `FROM_740` and `FROM_751`; `e00760_fit.py import-check` checks `FROM_CLOSURE`.
FROM_740: Final[dict[str, tuple[str, ...]]] = {
    "e00740_common": (
        "install_arm", "assert_installed", "assert_d1_sign", "observed_path", "experiment_root",
        "DATA_DIR", "GROUP", "TAG", "SERIES_27", "SERIES_28", "DELIVERY_COLUMNS",
        "RESEARCH_COLUMNS", "IsolationError", "GateError", "LAG_CLIP_SD", "write_failure_record",
        "record_peak", "script_hashes", "shared_listing", "assert_shared_unchanged",
        "FAILED_CHAIN_EXIT", "MISSING_MARKER_EXIT", "GPU_BUSY_EXIT", "ProcessExitError",
        "IMPORTED_ATTRIBUTES", "run_guarded", "SITE_OF_SERIES", "INSTALLED", "SIGNAL_EXIT",
        "cleaned_truth",
    ),
    "e00740_fit": (
        "recording_train", "save_history", "standardiser_sha256", "install_build_month_recorder",
        "record_b1_scales", "readout", "read_out", "keys_frame", "write_frame", "origin_test",
        "hide_from_cap", "write_checks", "STATE", "CHECKS", "READOUT_CHUNK", "READOUT_MATCH",
        "mixture_quantiles_at", "load_closure", "cams_zero", "stored_difference",
    ),
    "e00740_score": ("scored_window", "WINDOW_START", "WINDOW_LENGTH"),
    "e00740_baselines": ("climatology", "manual_heuristic", "quantiles_of", "KEYS"),
}  # fmt: skip
FROM_751: Final[dict[str, tuple[str, ...]]] = {
    "e00751_common": (
        "Scalers", "assert_scalers_equal", "GateFailedError", "scaler_differences",
        "long_window_days",
        "knot_summary", "knot_index", "LONG_WINDOW_SLACK_DAYS",
    ),
    "e00751_stats": ("ArmBlocks", "jackknife_variance"),
    "e00751_score": (
        "row_metrics", "crps_and_error", "trapezoid_mean", "connected_rows", "second_difference",
        "edge_rows", "row_flags", "group_sums", "arm_sums", "sorted_mean", "assert_same_rows",
        "LEVELS", "MEDIAN_INDEX", "DELIVERY_COLUMNS", "ARMS", "Fold", "read_arm", "score_series",
    ),
    "e00751_inputs": (
        "build_run", "build_runs", "runs_in_table", "compare_summaries", "install_rows_patches",
        "install_trailing_patches", "overlap_report", "column_differences", "SUMMARY_COLUMNS",
        "KEY_COLUMNS", "SUMMARY_TOLERANCE", "ROWS_RTOL", "TRAILING_RTOL", "monthly_step_table",
        "atomic_write_parquet", "run_path", "STORED_FROM", "SEAM", "SEAM_ROWS", "FLAGGED_KEYS",
        "K633_SUMMARY_DIR", "MISSING_RUN", "RAW_DIR", "SUMMARY_DIR", "TRAILING_DIR",
        "cmd_step_check",
    ),
}  # fmt: skip
FROM_CLOSURE: Final[dict[str, tuple[str, ...]]] = {
    "e00397_prep": ("Standardiser", "WINDOW_DAYS", "RAW_DIR", "SUMMARY_DIR", "FIRST_RUN"),
    "e00410_stale_predict": ("FLAGGED_KEYS", "cleaned_power"),
    "e00428_data": ("build_fold", "non_lag_layout", "build_test"),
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
        "CTX", "SPEC", "W", "WORK", "W560", "step2", "fit_arm", "train", "EX",
        "pretrain_wt", "cols569",
    ),
    "e00611_pool": ("GROUPS", "GROUP", "group_table", "install", "WORK"),
    "e00633_common": ("GRID_END", "ROOT", "redirect"),
    "e00669_common": (
        "ROOT", "MONTHS", "FIRST_ORIGIN_DAY", "N_ORIGINS", "GROUP_DIR", "GROUP_SITES", "TAG",
        "NODE_SITES", "origin_days",
    ),
    "e00669_testrows": ("build_site",),
}  # fmt: skip


class ControlMissingError(RuntimeError):
    """The inputs, or arm R's stored networks and scales that arms RL and RZ read, are missing."""


class GateFailedError(RuntimeError):
    """A gate of the plan failed: reproduction, hidden-power, scalers, data, or the GPU budget."""


class SealedRefusedError(k740.GateError):
    """The sealed marker is missing, or does not match the committed development verdict."""


def experiment_root() -> Path:
    """Return the folder every output goes under: `E760_ROOT`, or the experiment's data folder."""
    override = os.environ.get("E760_ROOT")
    return Path(override).resolve() if override else DATA_DIR


def arm_root(*, arm: str, group: str | None = None) -> Path:
    """Return an arm's root, which becomes experiment 669's `E00669_ROOT` for that arm.

    Arm RG has one root per group (`arm_RG/gsp_d1` and `arm_RG/gsp_d6`).
    """
    base = experiment_root() / f"arm_{arm}"
    return base / group if group else base


def under_data_dir(*, path: Path) -> bool:
    """Return True when `path` lies in the experiment's real data folder."""
    return path.resolve().is_relative_to(DATA_DIR.resolve())


def smoke_root() -> Path:
    """Return the scratch root of every smoke run."""
    return REPO_DIR / ".claude" / "scratch" / "e760_smoke"


def missing_attributes(*, modules: dict[str, Any], wanted: dict[str, tuple[str, ...]]) -> list[str]:
    """Return every `module.attribute` of `wanted` that an imported module lacks."""
    missing = []
    for name, attributes in wanted.items():
        module = modules.get(name)
        missing += [f"{name}.{a}" for a in attributes if module is None or not hasattr(module, a)]
    return missing


def fold_origin_count(*, month: str) -> int:
    """Return the number of daily origins of a fold (the days of its month)."""
    year, mon = (int(part) for part in month.split("-"))
    first = datetime(year, mon, 1, tzinfo=UTC)
    nxt = datetime(year + mon // 12, mon % 12 + 1, 1, tzinfo=UTC)
    return (nxt - first).days


# --- review gates -------------------------------------------------------------------------------


def script_hashes() -> dict[str, str]:
    """Return the SHA-256 of this folder's scripts, experiment 751's imported files, and 740's keys.

    This folder's files are keyed as `e760/<name>`, experiment 751's as `e751/<name>`. Experiment
    740's keys (its scripts, the closure's modules as `closure/<file>`, and `src/studies`) stay as
    they are.
    """
    files = {
        f"e760/{p.name}": p
        for p in [*CODE_DIR.glob("*.py"), *CODE_DIR.glob("*.sh")]
        if p.name not in NOT_HASHED
    }
    folder = next((REPO_DIR / "ml-experiments").glob(f"{E751_NAME[:5]}-*"), None)
    if folder is not None:
        files.update({f"e751/{n}": folder / n for n in E751_HASHED if (folder / n).exists()})
    out = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    out.update(k740.script_hashes())
    return dict(sorted(out.items()))


def require_marker(*, marker: MarkerType, script: str, reviews: Path | None = None) -> None:
    """Refuse to continue unless the marker exists and records every script as it is now.

    Args:
        marker: The marker's name.
        script: The script's key, such as `e760/e00760_fit.py`.
        reviews: The folder of the markers; defaults to `REVIEWS_DIR`.

    Raises:
        k740.GateError: If the marker is missing, a recorded hash differs from the hash now, or
            `script` is not among the recorded scripts.
    """
    path = (reviews or REVIEWS_DIR) / f"{marker}.json"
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

    Both write a failure record with the message and the traceback, as any other failure does. A
    gate refusal (`k740.GateError`) exits 5 through experiment 740's guard.
    """
    outcome: dict[str, int | None] = {"code": None}

    def wrapped() -> None:
        try:
            main()
        except (ControlMissingError, GateFailedError) as error:
            missing = isinstance(error, ControlMissingError)
            path = k740.write_failure_record(
                folder=experiment_root() / "logs", phase=phase, arm=arm, error=error
            )
            label = "CONTROL MISSING" if missing else "GATE FAILED"
            print(f"{label}: {error}; record {path}", file=sys.stderr, flush=True)
            outcome["code"] = CONTROL_MISSING_EXIT if missing else GATE_FAILED_EXIT

    code = k740.run_guarded(phase=phase, arm=arm, main=wrapped)
    return code if outcome["code"] is None else int(outcome["code"])


def gpu_hours(*, log: Path) -> float:
    """Return the GPU-process hours in a phase log (lines of phase, device, start, end, code)."""
    total = 0.0
    if not log.exists():
        return total
    for line in log.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 5 and parts[1] == "gpu":
            start = datetime.fromisoformat(parts[2])
            end = datetime.fromisoformat(parts[3])
            total += (end - start).total_seconds() / 3600  # ty: ignore[unsupported-operator]
    return total


# --- sealed marker ------------------------------------------------------------------------------


def sealed_marker_problems(*, marker_path: Path, verdict_path: Path, git: Any) -> list[str]:
    """Return why the sealed block may not be scored (an empty list when it may).

    The marker holds `{"commit": <sha>, "verdict_sha256": <sha256 of scores/verdict.json>}`.

    Args:
        marker_path: The marker file.
        verdict_path: `scores/verdict.json` as it is now.
        git: A function taking git arguments and returning `(exit code, stdout)`.

    Returns:
        One sentence per failed condition.
    """
    if not marker_path.exists():
        return [f"the sealed marker {marker_path} is missing"]
    try:
        body = json.loads(marker_path.read_text())
        commit, recorded = str(body["commit"]), str(body["verdict_sha256"])
    except ValueError, KeyError:
        return ["the sealed marker is not a JSON object with `commit` and `verdict_sha256`"]
    problems = []
    if git(["cat-file", "-e", f"{commit}^{{commit}}"])[0] != 0:
        problems.append(f"commit {commit} does not exist")
    elif git(["merge-base", "--is-ancestor", commit, "HEAD"])[0] != 0:
        problems.append(f"commit {commit} is not an ancestor of HEAD")
    else:
        code, text = git(["show", f"{commit}:{RESULT_MD}"])
        if code != 0 or not any(
            line.strip()
            .lstrip("#* ")
            .lower()
            .startswith(("development_verdict:", "development verdict"))
            for line in text.splitlines()
        ):
            problems.append(f"{RESULT_MD} at {commit} holds no development verdict")
    if not verdict_path.exists():
        problems.append(f"{verdict_path} is missing")
    elif hashlib.sha256(verdict_path.read_bytes()).hexdigest() != recorded:
        problems.append("verdict.json changed since the sealed marker was written")
    return problems


# --- leakage ------------------------------------------------------------------------------------

NATIVE_ORIGIN_HOUR: Final[int] = 9
"""Each 00:00 UTC ENS run is used from the network's native origin at 09:00 UTC the same day."""


def weather_leaks(*, run_init: datetime, origin: datetime) -> bool:
    """Return True if a weather run issued at `run_init` would be unknown at the native `origin`."""
    return run_init > origin


def summary_origin_problems(*, run_date: datetime, origins: list[datetime]) -> list[str]:
    """Return why an ENS summary file may not feed forecasts: its origins must be 09:00 that day.

    Every weather input of a forecast comes from the run of its origin's own day, issued at 00:00
    UTC, so a row whose origin is not that day at 09:00 UTC (or whose run was issued after its
    origin) reads a weather forecast that did not exist yet.
    """
    expected = run_date.replace(hour=NATIVE_ORIGIN_HOUR, minute=0, second=0, microsecond=0)
    problems = []
    for origin in sorted(set(origins)):
        if origin != expected:
            problems.append(f"origin {origin} is not {expected}")
        if weather_leaks(run_init=run_date, origin=origin):
            problems.append(f"run {run_date} is issued after origin {origin}")
    return problems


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
    elif command == "gpu-hours" and len(sys.argv) == 3:
        print(f"{gpu_hours(log=Path(sys.argv[2])):.3f}")
    elif command == "months" and len(sys.argv) == 3 and sys.argv[2] in MONTH_SETS:
        print(" ".join(MONTH_SETS[sys.argv[2]]))
    else:
        print(
            "usage: e00760_common.py hashes | require MARKER SCRIPT | exit-record PHASE ARM CODE"
            " | gpu-hours LOG | months {gate|rest|folds|ship|all|dev|sealed}",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
