"""Runs, arms, paths, and constants shared by the scripts of experiment 746 (solar seed spread).

Every run trains experiment 666's network PLP on experiment 742's arm IX inputs (read only), with
the rows, standardisation, 61-day stopping window, and capacity rule of experiment 742's
`e00742_solar_fit.py`, at the refits 2025-11-01, 2026-02-01, and 2026-05-01. A run differs from
arm B's recipe only in its learning rate, its schedule, its batch, its epochs, and whether it tracks
an exponential moving average of the weights. Each run stores one or more arms, each a choice of
weights from the same training trajectory:

- `constant`: rate 2e-3, constant; batch 2,048; 20 epochs; seeds 0 to 39; arms B (raw weights,
  best epoch), L (raw, last), E (average, best), and EL (average, last).
- `cosine`: cosine decay per step from 2e-3 to 2e-5; batch 2,048; 20 epochs; seeds 0 to 39; arms
  C (raw, best), CL (raw, last), and K (average, last).
- `short`: the same cosine decay over 8 epochs; batch 2,048; seeds 0 to 19; arm S8 (raw, last).
- `low`: rate 5e-4, constant; batch 2,048; 20 epochs; seeds 0 to 19; arm LR5 (raw, best).
- `large`: rate 4e-3, constant; batch 8,192; 80 epochs; seeds 0 to 19; arm G (raw, best).

"Best" is the epoch with the lowest stopping-window loss (the first such epoch), "last" the final
epoch. The moving average has a decay of 0.9995 per optimiser step and starts as a copy of the raw
weights at the end of epoch 1, so the initial weights never enter it; its stopping-window loss at
epoch 1 therefore equals the raw weights' loss.

`E00746_DATA_DIR` redirects every output to another folder, which the smoke test uses. Nothing here
writes to experiment 742's or experiment 666's folder.
"""

import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import e00742_common as e742_paths  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type RunName = Literal["constant", "cosine", "short", "low", "large"]
type ArmName = Literal["B", "L", "E", "EL", "C", "CL", "K", "S8", "LR5", "G"]
type WeightsKind = Literal["raw_best", "raw_last", "ema_best", "ema_last"]
type ScheduleKind = Literal["constant", "cosine"]


@dataclass(frozen=True)
class RunSettings:
    """The training settings of one run, and the arms it stores."""

    name: RunName
    learning_rate: float
    schedule: ScheduleKind
    batch: int
    epochs: int
    seeds: tuple[int, ...]
    ema: bool
    arms: dict[ArmName, WeightsKind]

    def options(self) -> str:
        """Return the settings as text, for the fit's fingerprint."""
        return (
            f"run={self.name} lr={self.learning_rate!r} schedule={self.schedule} "
            f"final_lr={FINAL_LEARNING_RATE!r} batch={self.batch} epochs={self.epochs} "
            f"ema={self.ema} ema_decay={EMA_DECAY!r} ema_start_epoch={EMA_START_EPOCH} "
            f"arms={sorted(self.arms.items())}"
        )


SLUG: Final[str] = "00746-solar-seed-spread-training-settings"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00746_DATA_DIR"])
    if "E00746_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
"""PNG renders of the charts, for checking; the SVGs go to the docs folder (or here in a smoke)."""
DOCS_CHART_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / SLUG
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `run_e00746.sh` checks them."""
TIME_LOG: Final[Path] = DATA_DIR / "time_log.csv"
"""Phase lines from `run_e00746.sh`, and one `GPU` line per fit from `e00746_fit.py`."""
TIME_LOG_HEADER: Final[str] = "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status"
FAILURE_DIR: Final[Path] = DATA_DIR / "failures"
"""One JSON per failed script run: the exception message and its traceback."""
GATE_PATH: Final[Path] = DATA_DIR / "gate.json"
INPUTS_ARM: Final[e742_paths.ArmType] = "IX"
"""Experiment 742's arm whose inputs every run reads."""

REFITS: Final[tuple[datetime, ...]] = (
    datetime(2025, 11, 1, tzinfo=UTC),
    datetime(2026, 2, 1, tzinfo=UTC),
    datetime(2026, 5, 1, tzinfo=UTC),
)
EMA_DECAY: Final[float] = 0.9995
"""The moving average's decay per optimiser step."""
EMA_START_EPOCH: Final[int] = 1
"""The average starts as a copy of the raw weights at the end of this (1-based) epoch."""
FINAL_LEARNING_RATE: Final[float] = 2e-5
"""The cosine schedule's learning rate at the last optimiser step."""
GPU_BUDGET_HOURS: Final[float] = 7.5
"""A fit script stops before its next fit once the time log's `GPU` lines sum to this."""
GPU_MEMORY_CAP_GB: Final[float] = 12.0
"""Each fit process caps its own GPU memory here (the slot allows two processes of 12 GB)."""
GATE_TOLERANCE: Final[float] = 1e-5
"""The largest difference from experiment 742's stored arm IX quantiles, as a share of capacity."""
GATE_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)

EXIT_FAILED: Final[int] = 9
"""A script's exit code after an exception (the launcher's own codes are 3, 5, and 8)."""
EXIT_BUDGET: Final[int] = 8
"""A fit script's exit code when it stops at the GPU budget."""
EXIT_GATE: Final[int] = 10
"""The gate's exit code when arm B does not reproduce experiment 742's stored fits."""
EXIT_NO_GATE: Final[int] = 11
"""A fit script's exit code when `gate.json` is missing, failed, or holds another fingerprint."""

PRIMARY_SEEDS: Final[tuple[int, ...]] = tuple(range(40))
OTHER_SEEDS: Final[tuple[int, ...]] = tuple(range(20))

RUNS: Final[dict[RunName, RunSettings]] = {
    "constant": RunSettings(
        name="constant",
        learning_rate=2e-3,
        schedule="constant",
        batch=2048,
        epochs=20,
        seeds=PRIMARY_SEEDS,
        ema=True,
        arms={"B": "raw_best", "L": "raw_last", "E": "ema_best", "EL": "ema_last"},
    ),
    "cosine": RunSettings(
        name="cosine",
        learning_rate=2e-3,
        schedule="cosine",
        batch=2048,
        epochs=20,
        seeds=PRIMARY_SEEDS,
        ema=True,
        arms={"C": "raw_best", "CL": "raw_last", "K": "ema_last"},
    ),
    "short": RunSettings(
        name="short",
        learning_rate=2e-3,
        schedule="cosine",
        batch=2048,
        epochs=8,
        seeds=OTHER_SEEDS,
        ema=False,
        arms={"S8": "raw_last"},
    ),
    "low": RunSettings(
        name="low",
        learning_rate=5e-4,
        schedule="constant",
        batch=2048,
        epochs=20,
        seeds=OTHER_SEEDS,
        ema=False,
        arms={"LR5": "raw_best"},
    ),
    "large": RunSettings(
        name="large",
        learning_rate=4e-3,
        schedule="constant",
        batch=8192,
        epochs=80,
        seeds=OTHER_SEEDS,
        ema=False,
        arms={"G": "raw_best"},
    ),
}
ARM_RUN: Final[dict[ArmName, RunName]] = {
    arm: run for run, settings in RUNS.items() for arm in settings.arms
}
ARMS: Final[tuple[ArmName, ...]] = ("B", "L", "E", "EL", "C", "CL", "K", "S8", "LR5", "G")
BENCHMARK_ARM: Final[ArmName] = "B"
PRIMARY_ARMS: Final[tuple[ArmName, ...]] = ("E", "CL", "K")
ARM_TITLES: Final[dict[ArmName, str]] = {
    "B": "B: constant rate, raw weights, best epoch (the current recipe)",
    "L": "L: constant rate, raw weights, last epoch",
    "E": "E: constant rate, moving average, best epoch",
    "EL": "EL: constant rate, moving average, last epoch",
    "C": "C: cosine decay, raw weights, best epoch",
    "CL": "CL: cosine decay, raw weights, last epoch",
    "K": "K: cosine decay, moving average, last epoch",
    "S8": "S8: 8-epoch cosine decay, raw weights, last epoch",
    "LR5": "LR5: constant rate 5e-4, raw weights, best epoch",
    "G": "G: batch 8,192, rate 4e-3, 80 epochs, raw weights, best epoch",
}

SERVED_SEEDS: Final[tuple[int, ...]] = tuple(range(20))
"""The seeds of the twenty-seed served forecast whose CRPS gives D."""
THREE_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
"""The seeds of the three-seed served forecast, the count the solar backtest ships."""
FIVE_SEED_SETS: Final[tuple[tuple[int, ...], ...]] = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
)

INTERVAL_LEVEL: Final[float] = 1.0 - 0.05 / 3
"""Two-sided coverage of every interval of a primary arm: Bonferroni over the three arms."""
MARGIN_POINTS: Final[float] = 0.03
"""M: an arm is not worse when the upper ends of D's and d's intervals are below this."""
REFUTE_FLOOR: Final[float] = 0.8
"""The verdict is `refuted` when every primary arm's R and Q intervals start at or above this."""
RESAMPLES: Final[int] = 20_000
SEED_DRAWS: Final[int] = 2_000
"""Pre-drawn resampled sets of the served seeds, each paired at random with block resamples."""
BOOTSTRAP_SEED: Final[int] = 746


CODE_MODULES: Final[tuple[str, ...]] = (
    "e00746_fit",
    "e00742_solar_fit",
    "e00666_network",
    "e00666_solar_fit",
)
"""The modules whose source enters each fit's fingerprint, so a change to any invalidates a fit.

This module is left out: every training setting it holds (the rate, the schedule, the final rate,
the batch, the epochs, the moving average's use, decay, and start epoch, and the arms) enters the
fingerprint through `RunSettings.options`, so an edit to an unrelated constant here refits nothing.
"""


def code_sha256() -> str:
    """Return the SHA-256 of the source files of the modules in `CODE_MODULES`, in that order."""
    digest = hashlib.sha256()
    for name in CODE_MODULES:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            msg = f"module {name} is not on the path; add its folder to PYTHONPATH"
            raise ModuleNotFoundError(msg)
        digest.update(name.encode())
        digest.update(Path(spec.origin).read_bytes())
    return digest.hexdigest()


def fit_dir(*, arm: ArmName) -> Path:
    """Return the folder of the arm's per-refit, per-seed quantile tables and histories."""
    return DATA_DIR / "fits" / arm


def model_dir(*, arm: ArmName) -> Path:
    """Return the folder of the arm's network state files, one `.pt` per refit and seed."""
    return DATA_DIR / "models" / arm


def fit_path(*, arm: ArmName, refit: datetime, seed: int) -> Path:
    """Return one fit's quantile table, laid out as experiment 742's fit files."""
    return fit_dir(arm=arm) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def inputs_dir() -> Path:
    """Return experiment 742's arm IX input folder (read only)."""
    return e742_paths.inputs_dir(arm=INPUTS_ARM)


def farm_labels() -> dict[int, str]:
    """Return experiment 742's private chart label of each solar farm, read only.

    Experiment 746 reuses experiment 742's labels, so "Solar A" names the same farm on every page
    of the solar series, and never draws labels of its own.

    Returns:
        A map from each series id to its letter.
    """
    if not e742_paths.LABELS_PATH.exists():
        msg = f"{e742_paths.LABELS_PATH} does not exist; experiment 742's charts draw the labels"
        raise FileNotFoundError(msg)
    return {int(k): v for k, v in json.loads(e742_paths.LABELS_PATH.read_text()).items()}
