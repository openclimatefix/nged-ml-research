"""Paths and arms shared by the scripts of experiment 742 (solar backtest, interpolated cloudiness).

Everything else (constants, the network, the capacity rule) comes from experiment 666's folder.
`E00742_DATA_DIR` redirects every output to another folder, which the smoke tests use.

The experiment has three arms, each with its own input, fit, model, and export folder:

- `I` (interpolated shortwave, the headline arm): shortwave from production's upsampler.
- `IX` (interpolated extras, the secondary arm): arm `I` plus relative humidity, longwave,
  precipitation, and surface pressure interpolated linearly in time inside each run.
- `P` (placebo): experiment 666's own stored inputs, refitted with the same seeds and refits, so
  that the difference from experiment 666's stored forecast measures retraining noise alone.
"""

import json
import os
import secrets
from pathlib import Path
from typing import Final, Literal

import e00666_common as common
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmType = Literal["I", "IX", "P"]
ARMS: Final[tuple[ArmType, ...]] = ("I", "IX", "P")
BUILT_ARMS: Final[tuple[ArmType, ...]] = ("I", "IX")
"""The arms whose inputs this experiment builds; arm `P` reads experiment 666's inputs."""

SLUG: Final[str] = "00742-solar-backtest-with-interpolated-cloudiness"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00742_DATA_DIR"])
    if "E00742_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `run_e00742.sh` checks them."""
LABELS_PATH: Final[Path] = DATA_DIR / "private" / "labels.json"
"""The private map from `time_series_id` to the chart label ("A" to "F"); never committed."""
FARM_LETTERS: Final[tuple[str, ...]] = ("A", "B", "C", "D", "E", "F")


def inputs_dir(*, arm: ArmType) -> Path:
    """Return the folder of one parquet per solar farm holding the arm's 18 inputs."""
    return common.SOLAR_DIR if arm == "P" else DATA_DIR / "solar_inputs" / arm


def fit_dir(*, arm: ArmType) -> Path:
    """Return the folder of the arm's per-refit, per-seed quantile tables and loss histories."""
    return DATA_DIR / "fits" / arm


def model_dir(*, arm: ArmType) -> Path:
    """Return the folder of the arm's network state files, one `.pt` per refit and seed."""
    return DATA_DIR / "models" / arm


def export_path(*, arm: ArmType) -> Path:
    """Return the arm's `solar.parquet`, laid out as experiment 666's."""
    return DATA_DIR / "export" / arm / "solar.parquet"


def farm_labels(*, time_series_ids: list[int]) -> dict[int, str]:
    """Return the private chart label of each solar farm, drawing the labels on first use.

    The labels are a shuffle of "A" to "F" drawn once from the operating system's entropy, so no
    committed seed can recover them, and stored only under the private data folder.

    Args:
        time_series_ids: The six solar farms' series ids.

    Returns:
        A map from each series id to its letter.
    """
    if LABELS_PATH.exists():
        stored = {int(k): v for k, v in json.loads(LABELS_PATH.read_text()).items()}
        missing = set(time_series_ids) - set(stored)
        if missing:
            msg = f"{LABELS_PATH} has no label for {len(missing)} farms"
            raise ValueError(msg)
        return stored
    letters = list(FARM_LETTERS[: len(time_series_ids)])
    secrets.SystemRandom().shuffle(letters)
    labels = dict(zip(sorted(time_series_ids), letters, strict=True))
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({str(k): v for k, v in labels.items()}))
    tmp.rename(LABELS_PATH)
    return labels
