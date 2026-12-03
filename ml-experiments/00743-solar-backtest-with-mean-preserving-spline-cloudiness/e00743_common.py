"""Paths shared by the scripts of experiment 743 (solar backtest, mean-preserving spline).

Experiment 743 has one new arm, `S`, whose half-hour shortwave comes from the mean-preserving
spline of `e00743_spline.py`; everything else is experiment 742's arm I. The benchmark is
experiment 742's arm I, read from experiment 742's data folder and never refitted; experiment
742's arm P (placebo) and experiment 666's stored file are read as references. `E00743_DATA_DIR`
redirects every output of experiment 743 to another folder, and `E00742_DATA_DIR` redirects where
experiment 742's files are read from (a smoke test points it at experiment 742's smoke folder).
Nothing here writes to experiment 742's folder.
"""

import json
import os
from pathlib import Path
from typing import Final

import e00742_common as e742  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00743-solar-backtest-with-mean-preserving-spline-cloudiness"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00743_DATA_DIR"])
    if "E00743_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
INPUTS_DIR: Final[Path] = DATA_DIR / "solar_inputs" / "S"
"""One parquet per solar farm holding arm S's 18 inputs, laid out as experiment 742's."""
FIT_DIR: Final[Path] = DATA_DIR / "fits" / "S"
"""Arm S's per-refit, per-seed quantile tables and loss histories."""
MODEL_DIR: Final[Path] = DATA_DIR / "models" / "S"
"""Arm S's network state files, one `.pt` per refit and seed."""
EXPORT_PATH: Final[Path] = DATA_DIR / "export" / "S" / "solar.parquet"
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
MARKER_DIR: Final[Path] = DATA_DIR / "review_markers"
"""One `<phase>.ok` file per phase that has passed its review; `run_e00743.sh` checks them."""


def farm_labels() -> dict[int, str]:
    """Return experiment 742's private chart label of each solar farm, read-only.

    Experiment 743 reuses experiment 742's labels so that "Solar farm A" names the same farm on
    both pages, and never draws labels of its own.

    Returns:
        A map from each series id to its letter.
    """
    if not e742.LABELS_PATH.exists():
        msg = f"{e742.LABELS_PATH} does not exist; run experiment 742's charts first"
        raise FileNotFoundError(msg)
    return {int(k): v for k, v in json.loads(e742.LABELS_PATH.read_text()).items()}
