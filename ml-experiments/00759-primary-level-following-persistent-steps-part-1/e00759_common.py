# ruff: noqa: E501, PLR0911
"""Arms, refits, seeds, paths, gates, and constants shared by the scripts of experiment 759.

Experiment 759 retrains Primary substation neural net v1 (experiment 677's step-5 network with the
two CAMS columns at zero, as experiment 704's arm B serves it, trained as experiment 754's arm C)
with persistent level steps injected into its training rows, and compares the forecasts with the
unchanged network. Stage 1 of every arm is experiment 754's arm C (constant rate 5e-4, best epoch of
at most 60). The arms differ in stages 2 and 3 only:

- `P0`, the default: no steps.
- `P1`: with probability `STEP_PROB` per forecast run (one Primary and one origin), a step of
  `STEP_DEPTH` of effective capacity starts at a random visible lag time and is added to every
  visible lag value from then on and to every target of the run (`linked`).
- `P1P`, the placebo: the same lag steps, and an independent step in each run's targets.
- `P1L`: the same lag steps and no target step (reported, never counted).
- `P2`, conditional: P0 plus experiment 756's M2 input. Its code is not written here.

`E00759_DATA_DIR` redirects every output to another folder, which the smoke run uses. Nothing here
may be written under the data folder of experiment 667, 677, 704, or 754. This file is imported by
every other script of the experiment, and it is also one of the files whose source enters the gate's
fingerprint.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmName = Literal["P0", "P1", "P1P", "P1L", "P2"]
type StepKind = Literal["none", "linked", "placebo", "lag_only"]
type StageName = Literal["pre", "step2", "ft"]
type GroupName = Literal["six", "eight", "all"]

HERE: Final[Path] = Path(__file__).resolve().parent
SLUG: Final[str] = "00759-primary-level-following-persistent-steps-part-1"


@dataclass(frozen=True)
class ArmSettings:
    """The settings of one arm (stage 1 is experiment 754's arm C for every arm)."""

    name: ArmName
    role: str
    steps: StepKind
    """Which persistent steps stages 2 and 3 inject."""
    m2: bool
    """Whether the stage-2 and stage-3 mixer gets experiment 756's M2 input (arm P2 only)."""


ARMS: Final[dict[ArmName, ArmSettings]] = {
    "P0": ArmSettings("P0", "default", "none", False),
    "P1": ArmSettings("P1", "candidate", "linked", False),
    "P1P": ArmSettings("P1P", "placebo", "placebo", False),
    "P1L": ArmSettings("P1L", "reported, not counted", "lag_only", False),
    "P2": ArmSettings("P2", "conditional", "none", True),
}
COUNTED_ARMS: Final[tuple[ArmName, ...]] = ("P0", "P1", "P1P")
REUSED_REFITS: Final[tuple[str, ...]] = ("2025-11", "2026-02", "2026-04", "2026-06")
NEW_REFITS: Final[tuple[str, ...]] = ("2024-11", "2024-12", "2025-01", "2025-03")
DEV_REFITS: Final[tuple[str, ...]] = (*NEW_REFITS, *REUSED_REFITS)
SEALED_REFITS: Final[tuple[str, ...]] = ("2026-07", "2026-08", "2026-09", "2026-10")
HELD_OUT_754: Final[str] = "2026-08"
"""Experiment 754's held-out refit, whose arm C forecasts of seeds 0 to 9 are P0 at 2026-08."""
FIRST_TWO: Final[tuple[str, ...]] = ("2025-11", "2026-02")
DEV_SEEDS: Final[tuple[int, ...]] = tuple(range(10))
SEALED_SEEDS: Final[tuple[int, ...]] = tuple(range(5))
GATE_REFIT: Final[str] = "2026-04"
GATE_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
BANK_REFITS: Final[tuple[str, ...]] = REUSED_REFITS
BANK_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
BANK_ARMS: Final[tuple[ArmName, ...]] = ("P0", "P1", "P1P")
BANK_PASSES: Final[int] = 6
BANK_DEPTHS: Final[tuple[float, ...]] = (0.05, 0.15, 0.30)
BANK_ONSET_DAY: Final[int] = 7
"""The persistent-step bank starts on this day of the refit month at 13:30 UTC."""
BANK_ONSET_MINUTE: Final[int] = 13 * 60 + 30

STEP_PROB: Final[float] = 0.3
"""The probability that a forecast run carries a step in an epoch."""
STEP_DEPTH: Final[tuple[float, float]] = (0.03, 0.30)
"""The depth of a step, as a share of effective capacity."""
STEP_SEED_TAG: Final[int] = 759
PLACEBO_SEED_TAG: Final[int] = 7591
CAP_STEPS: Final[int] = 48
"""Half-hours between a lag and the origin: 24 hours (experiment 572's `CAP_24H`)."""
RUN_KEY_SHIFT: Final[int] = 32
"""A run is keyed by `primary << 32 | origin_idx`."""
TIME_KEY_SHIFT: Final[int] = 24
"""A (run, lag time) pair is keyed by `run << 24 | grid_index`."""
INPUT_CLIP_SD: Final[float] = 5.0
"""Experiment 397's clip of a standardised input (`e00397_prep.INPUT_CLIP_SD`)."""
DAY_LAG_COLUMN: Final[int] = 37
WEEK_LAG_COLUMN: Final[int] = 40
DAY_MISSING_COLUMN: Final[int] = 38
WEEK_MISSING_COLUMN: Final[int] = 41
LAG_INDEX_COLUMNS: Final[tuple[int, int]] = (43, 44)

GATE_QUANTILE_TOL: Final[float] = 1e-3
GATE_FALLBACK_TOL: Final[float] = 5e-3
GATE_CRPS_TOL: Final[float] = 1e-4
HOLDOUT: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
Z_COUNTED: Final[float] = 2.3940
"""The two-sided 98.33% normal quantile (a Bonferroni correction over 3 contrasts)."""
Z_HOLM_BASE: Final[float] = 0.05
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 759
G_PORT: Final[float] = 0.03
FUTILITY: Final[float] = 0.05
PRIMARY_HARM: Final[float] = 0.15
PROTOCOL_PRIMARY_HARM: Final[float] = 0.05
NOT_SUPPORTED_BAND: Final[float] = 0.05
GPU_BUDGET_HOURS: Final[float] = 9.0
NOISE_WIDTH_LIMIT: Final[float] = 0.5
"""Points of capacity: the pre-registered limit on P1P's mean q05-to-q95 width minus P1's."""
MONTH_INFLATION: Final[float] = 8 / 7
DRAW_SECONDS_LIMIT: Final[float] = 1.0
LAG_OVERLAP_MIN_SHARE: Final[float] = 0.01
BLOCK_DAYS: Final[int] = 7
FULL_FIT_HOURS: Final[float] = 0.045
"""GPU-process-hours of one full three-stage fit (experiment 754's time log)."""
STAGE23_FIT_HOURS: Final[float] = 0.018
"""GPU-process-hours of stages 2 and 3 with the per-epoch step draws."""

EXIT_FAILED: Final[int] = 9
EXIT_BUDGET: Final[int] = 8
EXIT_GATE: Final[int] = 10
EXIT_NO_GATE: Final[int] = 11
EXIT_NO_MARKER: Final[int] = 5
EXIT_PHASE_FAILED: Final[int] = 3
EXIT_FUTILITY: Final[int] = 4
EXIT_SEALED: Final[int] = 12
EXIT_TIMING: Final[int] = 13

SIGNED_MW: Final[tuple[str, ...]] = ("D5", "D9", "D10", "D11", "D14", "D16")
"""The six Primaries metered in signed MW; the other eight scored Primaries are MVA-only."""
SHORT_HISTORY: Final[tuple[str, ...]] = ("D15", "D18")
GROUPS: Final[tuple[GroupName, ...]] = ("six", "eight", "all")
GROUP_TITLES: Final[dict[str, str]] = {
    "six": "six signed-MW Primaries",
    "eight": "eight MVA-only Primaries",
    "all": "all 14 scored Primaries",
}

DATA_DIR: Final[Path] = (
    Path(os.environ["E00759_DATA_DIR"])
    if "E00759_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
D754: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00754-primary-demand-seed-spread-training-settings" / "arms" / "C"
)
"""Experiment 754's arm C: stored stage-1, stage-2, and stage-3 states and forecasts (read only)."""
FORBIDDEN_FOLDERS: Final[tuple[str, ...]] = ("00667", "00677", "00704", "00754")
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
SEALED_DIR: Final[Path] = SCORE_DIR / "sealed"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `run_e00759.sh` checks them."""
SEALED_MARKER: Final[Path] = MARKER_DIR / "sealed_commit.txt"
TIME_LOG: Final[Path] = DATA_DIR / "time_log.csv"
TIME_LOG_HEADER: Final[str] = "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status"
FAILURE_DIR: Final[Path] = DATA_DIR / "failures"
GATE_START_PATH: Final[Path] = DATA_DIR / "gate_started_at"
"""The Unix time at which the gate phase started its fits; every fit file the gate compares is newer."""
GATE_PATH: Final[Path] = DATA_DIR / "gate.json"
DEV_VERDICT: Final[Path] = SCORE_DIR / "verdict_dev.json"
DEV_REPORT: Final[Path] = SCORE_DIR / "report_dev.txt"
COMMITTED_VERDICT_DIR: Final[Path] = HERE / "dev_verdict"
SUMMARY_DIR: Final[Path] = SCORE_DIR / "summaries"
MANIFEST: Final[Path] = DATA_DIR / "inputs_manifest.csv"

FINGERPRINT_FILES: Final[tuple[str, ...]] = (
    "e00759_train.py",
    "e00759_k1.py",
    "e00759_run.py",
    "e00759_chain.sh",
    "e00759_common.py",
    "e00759_level.py",
    "e00759_gate.py",
)
"""The files whose source enters the gate's fingerprint; a change to any voids the gate."""

ATTRIBUTES_FROM_EARLIER_EXPERIMENTS: Final[tuple[tuple[str, str], ...]] = (
    ("e00667_export", "contract_rows"),
    ("e00667_export", "seed_mean"),
    ("e00667_export", "QCOLS"),
    ("e00667_export", "KEYS"),
    ("e00668_score_lib", "TAUS"),
    ("e00704_score", "build_rows"),
    ("e00704_score", "read_native"),
    ("e00704_score", "row_metrics"),
    ("e00704_score", "baseline_q"),
    ("e00704_score", "site_map"),
    ("e00704_score", "cold_night_mask"),
    ("e00704_score", "curtailment_costs"),
    ("e00704_score", "events_all"),
    ("e00704_score", "scenario_masks"),
    ("e00704_score", "SHORT_HISTORY"),
    ("e00572_lags", "lag_block"),
    ("e00572_lags", "lag_indices"),
    ("e00572_lags", "lag_stats"),
    ("e00572_lags", "CAP_24H"),
    ("e00397_prep", "INPUT_CLIP_SD"),
    ("e00578_common", "sites"),
    ("e00668_slices_primaries", "idx_of"),
)
"""The `(module, attribute)` pairs that the CPU scripts take from earlier experiments."""
TORCH_ATTRIBUTES_FROM_EARLIER_EXPERIMENTS: Final[tuple[tuple[str, str], ...]] = (
    ("e00574_fit", "block_of"),
    ("e00574_fit", "window_frame"),
    ("e00574_fit", "train"),
    ("e00574_fit", "step2"),
    ("e00574_fit", "fine_tune"),
    ("e00574_fit", "pretrain_wt"),
    ("e00574_fit", "row_nll"),
    ("e00574_fit", "LagGpuMonth"),
    ("e00574_fit", "apply_dropout"),
    ("e00574_fit", "build_month"),
    ("e00574_fit", "build_test"),
    ("e00591_arm", "AuxGpuMonth"),
    ("e00591_arm", "build_month_syn"),
    ("e00677_fold", "install"),
    ("e00677_fold", "FINAL_MONTH"),
    ("e00704_arm", "ARM"),
    ("e00704_arm", "TABLES"),
)
"""The pairs whose modules import `torch` (or parse the command line at import)."""


def code_sha256() -> str:
    """Return the SHA-256 of the source of the files in `FINGERPRINT_FILES`, in that order."""
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update(name.encode())
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def assert_safe_data_dir(*, data_dir: Path | None = None) -> None:
    """Raise unless the data folder is this experiment's (or a smoke folder)."""
    folder = DATA_DIR if data_dir is None else data_dir
    text = str(folder.resolve())
    if "759" not in folder.name:
        msg = f"the data folder {text} is not this experiment's: its name must contain 759"
        raise AssertionError(msg)
    for forbidden in FORBIDDEN_FOLDERS:
        if f"/{forbidden}-" in text:
            msg = f"the data folder {text} is under experiment {forbidden}"
            raise AssertionError(msg)


assert_safe_data_dir()


def arm_dir(*, arm: str) -> Path:
    """Return the arm's output root, the `E00677_ROOT` of its chains."""
    return DATA_DIR / "arms" / arm


def chain_work(*, arm: str, refit: str) -> Path:
    """Return the arm's chain folder at a refit (stage-1 and stage-2 weights, standardiser)."""
    return arm_dir(arm=arm) / "chains" / "5" / refit / "work"


def fit_path(*, arm: str, refit: str, seed: int) -> Path:
    """Return the native forecast file that one chain of this experiment writes."""
    return (
        arm_dir(arm=arm)
        / "arms"
        / "k1_5w_sp1"
        / "work"
        / "fits"
        / "P5"
        / f"{refit}_d0_s{seed}.parquet"
    )


def stale_gate_files(*, refit: str = "2026-04", seeds: tuple[int, ...] = (0, 1, 2)) -> list[Path]:
    """Return the gate refit's stage-2 weights, saved models, and forecasts of P0 at the gate's seeds.

    Experiment 574's `step2` and `fit_arm` skip a seed whose files exist, so a gate re-run must delete
    these first. Every path lies under this experiment's own data folder; the stage-1 states stay.
    """
    work = chain_work(arm="P0", refit=refit)
    fits = fit_path(arm="P0", refit=refit, seed=0).parent
    models = fits.parent.parent / "models"
    found: list[Path] = []
    for seed in seeds:
        found += list(work.glob(f"step2/*/{refit}_s{seed}.*"))
        found += list(fits.glob(f"{refit}_d*_s{seed}.*"))
        found += list(models.glob(f"*/{refit}_d*_s{seed}.*"))
    for path in found:
        path.resolve().relative_to(DATA_DIR.resolve())  # raises if a path leaves the data folder
    return found


def stored_754_fit_path(*, refit: str, seed: int) -> Path:
    """Return experiment 754's arm C native forecast file (read only)."""
    return D754 / "arms" / "k1_5w_sp1" / "work" / "fits" / "P5" / f"{refit}_d0_s{seed}.parquet"


def stored_754_model_path(*, tag: str, refit: str, day: int, seed: int) -> Path:
    """Return experiment 754's arm C saved stage-3 model of a refit, cut-off day, and seed (read only)."""
    return D754 / "arms" / "k1_5w_sp1" / "work" / "models" / tag / f"{refit}_d{day}_s{seed}.pt"


def reads_stored_models(*, arm: str, refit: str) -> bool:
    """Return whether an arm's saved models at a refit are experiment 754's (P0, reused refit, gate used them)."""
    return arm == "P0" and refit in REUSED_REFITS and use_stored_p0()


def stored_754_stage1_dir(*, refit: str) -> Path:
    """Return experiment 754's arm C chain folder at a refit (read only)."""
    return D754 / "chains" / "5" / refit / "work"


def stage1_source_dir(*, refit: str) -> Path:
    """Return the chain folder that holds the stage-1 states and B1 statistics of a refit.

    Experiment 754's arm C holds them for its own refits (the reused refits and 2026-08), and this
    experiment's P0 for every other refit.
    """
    if refit in {*REUSED_REFITS, HELD_OUT_754}:
        return stored_754_stage1_dir(refit=refit)
    return chain_work(arm="P0", refit=refit)


def history_path(*, arm: str, stage: str, refit: str, seed: int) -> Path:
    """Return the per-epoch history file of one training run."""
    return arm_dir(arm=arm) / "history" / stage / f"{refit}_s{seed}.json"


def read_pattern_record() -> dict | None:
    """Return P1's stage-3 history record at 2025-11, seed 0, which holds the lag-pattern record.

    The record has `lag_patterns_persistent`, `lag_patterns_temporary`, and `pattern_overlap`. It is
    None when the file does not exist yet or holds no pattern record.
    """
    path = history_path(arm="P1", stage="ft", refit="2025-11", seed=0)
    if not path.exists():
        return None
    body = json.loads(path.read_text())
    return body if "lag_patterns_temporary" in body else None


def persistent_bank_path(*, arm: str, refit: str, pass_index: int, seed: int) -> Path:
    """Return the persistent-step bank file of one arm, refit, pass, and seed."""
    return DATA_DIR / "banks" / "persistent" / arm / f"{refit}_r{pass_index}_s{seed}.parquet"


def temporary_bank_dir(*, arm: str, refit: str) -> Path:
    """Return the folder of experiment 677's held-out (temporary) bank files for an arm and refit."""
    root = DATA_DIR / "banks" / "temporary" / arm
    return root / f"P0_D50_{refit}_{arm}_sp1" / "work" / "bank"


def seeds_of(*, refit: str) -> tuple[int, ...]:
    """Return the seeds that the arms are fitted with at a refit."""
    return SEALED_SEEDS if refit in SEALED_REFITS else DEV_SEEDS


def read_gate() -> dict | None:
    """Return `gate.json`, or None if it does not exist."""
    return json.loads(GATE_PATH.read_text()) if GATE_PATH.exists() else None


def use_stored_p0() -> bool:
    """Return whether the gate passed with `use_stored`, so that P0 reads experiment 754's files."""
    if os.environ.get("E00759_P0_STORED") == "1":
        return True  # the gallery runs before the gate and reads experiment 754's arm C
    gate = read_gate()
    return bool(gate and gate.get("passed") and gate.get("use_stored"))


def forecast_path(*, arm: str, refit: str, seed: int) -> Path:
    """Return where the scorer reads an arm's native forecast from.

    P0 at the reused refits is experiment 754's stored arm C when the gate says `use_stored`, and
    this experiment's own file otherwise. P0 at experiment 754's held-out refit (2026-08) is always
    experiment 754's stored file, because the plan fits P0 there only as experiment 754 did.
    """
    if arm == "P0" and (refit == HELD_OUT_754 or (refit in REUSED_REFITS and use_stored_p0())):
        return stored_754_fit_path(refit=refit, seed=seed)
    return fit_path(arm=arm, refit=refit, seed=seed)


def stamp(moment: float) -> str:
    """Return a Unix time as an ISO 8601 UTC stamp to the second."""
    return datetime.fromtimestamp(moment, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def record_failure(*, label: str, error: BaseException) -> None:
    """Write the exception message and traceback of a failed script run to `failures/`."""
    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "script": Path(sys.argv[0]).name,
        "label": label,
        "time_utc": stamp(time.time()),
        "argv": sys.argv,
        "exception": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exception(error),
    }
    path = FAILURE_DIR / f"{label}_{os.getpid()}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"failure recorded in {path}", file=sys.stderr, flush=True)


def require_gate() -> dict:
    """Return a passing `gate.json` made with the current code, or exit with `EXIT_NO_GATE`."""
    gate = read_gate()
    if gate is None or not gate.get("passed") or gate.get("code_sha256") != code_sha256():
        print(
            f"{GATE_PATH} is missing, failed, or made with other code", file=sys.stderr, flush=True
        )
        sys.exit(EXIT_NO_GATE)
    problem = gate_shape_problem(gate=gate) or gate_files_problem(gate=gate)
    if problem is not None:
        print(f"{GATE_PATH} is stale: {problem}", file=sys.stderr, flush=True)
        sys.exit(EXIT_NO_GATE)
    return gate


def gate_shape_problem(*, gate: dict) -> str | None:
    """Return why a `gate.json` is not the full reproduction gate (a smoke file, other refit or seeds)."""
    if gate.get("smoke") is not False:
        return "it is a smoke gate"
    if gate.get("refit") != GATE_REFIT:
        return f"its refit is {gate.get('refit')}, not {GATE_REFIT}"
    if [r.get("seed") for r in gate.get("seeds", [])] != list(GATE_SEEDS):
        return "its seeds are not the gate's seeds"
    if gate.get("started_at") is None:
        return "it records no start time"
    if len(gate.get("fit_files", {})) != len(GATE_SEEDS):
        return "it records the wrong number of fit files"
    return None


def gate_files_problem(*, gate: dict) -> str | None:
    """Return why the fit files that `gate.json` recorded are not the ones it was made from, or None.

    `gate.json` holds each compared fit file's modification time and SHA-256 (`fit_files`) and the
    time the gate phase started (`started_at`). Each file must still have the recorded time and
    hash, and must be newer than the gate's start.
    """
    started = gate.get("started_at")
    if started is None:
        return "it records no start time"
    if not gate.get("fit_files"):
        return "it records no fit files"
    for name, recorded in gate["fit_files"].items():
        path = Path(name)
        if not path.exists():
            return f"{path} no longer exists"
        if path.stat().st_mtime != recorded["mtime"]:
            return f"{path} changed after the gate was made"
        if recorded["mtime"] <= started:
            return f"{path} is older than the gate's start"
        if hashlib.sha256(path.read_bytes()).hexdigest() != recorded["sha256"]:
            return f"{path} has another hash than the gate recorded"
    return None


def _git(*, repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run `git` in `repo` and return the finished process without raising on a nonzero code."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def sealed_marker_problem(
    *,
    repo: Path = HERE,
    marker: Path | None = None,
    verdict: Path | None = None,
    committed_verdict_relative: str | None = None,
) -> str | None:
    """Return why the sealed marker is not acceptable, or None when it is.

    The marker holds a commit hash. It is acceptable when the commit exists, is an ancestor of
    `HEAD`, and holds a copy of the development verdict whose SHA-256 equals the data folder's.

    Args:
        repo: A folder inside the git repository.
        marker: The marker file; `SEALED_MARKER` by default.
        verdict: The data folder's development verdict; `DEV_VERDICT` by default.
        committed_verdict_relative: The verdict's path inside the commit, relative to the
            repository root; the code folder's `dev_verdict/verdict_dev.json` by default.

    Returns:
        The reason the marker is not acceptable, or None when it is acceptable.
    """
    marker = SEALED_MARKER if marker is None else marker
    verdict = DEV_VERDICT if verdict is None else verdict
    if not marker.exists():
        return f"{marker} does not exist"
    commit = marker.read_text().strip()
    if not commit:
        return f"{marker} is empty"
    if _git(repo=repo, args=["cat-file", "-e", f"{commit}^{{commit}}"]).returncode != 0:
        return f"commit {commit} does not exist"
    if _git(repo=repo, args=["merge-base", "--is-ancestor", commit, "HEAD"]).returncode != 0:
        return f"commit {commit} is not an ancestor of HEAD"
    if committed_verdict_relative is None:
        top = _git(repo=repo, args=["rev-parse", "--show-toplevel"]).stdout.strip()
        relative = (COMMITTED_VERDICT_DIR / "verdict_dev.json").resolve().relative_to(top)
        committed_verdict_relative = str(relative)
    shown = _git(repo=repo, args=["show", f"{commit}:{committed_verdict_relative}"])
    if shown.returncode != 0:
        return f"commit {commit} holds no {committed_verdict_relative}"
    if not verdict.exists():
        return f"{verdict} does not exist"
    committed = hashlib.sha256(shown.stdout.encode()).hexdigest()
    if committed != hashlib.sha256(verdict.read_bytes()).hexdigest():
        return "the committed development verdict differs from the data folder's"
    return None


def require_sealed_marker() -> None:
    """Exit with `EXIT_SEALED` unless the sealed marker is acceptable (see `sealed_marker_problem`)."""
    problem = sealed_marker_problem()
    if problem is not None:
        print(f"sealed block refused: {problem}", file=sys.stderr, flush=True)
        sys.exit(EXIT_SEALED)


def check_imports(*, attributes: tuple[tuple[str, str], ...]) -> None:
    """Raise unless every `(module, attribute)` pair exists."""
    import importlib

    missing = []
    for module_name, attribute in attributes:
        module = importlib.import_module(module_name)
        if not hasattr(module, attribute):
            missing.append(f"{module_name}.{attribute}")
    if missing:
        msg = f"imported attributes missing: {missing}"
        raise AssertionError(msg)
    print(f"all {len(attributes)} imported attributes exist", flush=True)
