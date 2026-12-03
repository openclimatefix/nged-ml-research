"""Paths shared by the scripts of experiment 742 (solar backtest with interpolated cloudiness).

Everything else (constants, the network, the capacity rule) comes from experiment 666's folder.
`E00742_DATA_DIR` redirects every output to another folder, which the smoke tests use.
"""

import os
from pathlib import Path
from typing import Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00742-solar-backtest-with-interpolated-cloudiness"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00742_DATA_DIR"])
    if "E00742_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
SOLAR_DIR: Final[Path] = DATA_DIR / "solar_inputs"
"""One parquet per solar farm: the network inputs and the observed output."""
MODEL_DIR: Final[Path] = DATA_DIR / "models"
"""Network state files, one `.pt` per refit and seed."""
FIT_DIR: Final[Path] = DATA_DIR / "fits"
"""Per-refit, per-seed quantile tables in MW, and the per-epoch loss histories."""
EXPORT_DIR: Final[Path] = DATA_DIR / "export"
"""The `solar.parquet` of this experiment, laid out as experiment 666's."""
SCORE_DIR: Final[Path] = DATA_DIR / "scores"
CHART_DIR: Final[Path] = DATA_DIR / "charts"
