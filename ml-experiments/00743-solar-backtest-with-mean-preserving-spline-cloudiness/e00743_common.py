"""Paths shared by the scripts of experiment 743 (solar backtest, mean-preserving spline).

Experiment 743 has one new arm, `S`, whose half-hour shortwave comes from the mean-preserving
spline of `e00743_spline.py`; everything else is experiment 742's arm I. Both arms have ten seeds.
The benchmark is arm I with ten seeds: experiment 742's stored seeds 0 to 2, read from experiment
742's data folder, and seeds 3 to 9, refitted here on experiment 742's arm I inputs into this
experiment's own folder (`fits/I_extra`). Experiment 742's three-seed arm I export, its arm P, and
experiment 666's stored file are read as references. `E00743_DATA_DIR`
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

SEEDS: Final[tuple[int, ...]] = tuple(range(10))
"""The seeds of each arm in the full run."""
SEED_AGREEMENT_SHARE: Final[float] = 0.8
"""The seed check needs at least this share of the seeds (8 of 10) to share the overall sign."""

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
I_EXTRA_FIT_DIR: Final[Path] = DATA_DIR / "fits" / "I_extra"
"""Arm I's seeds beyond experiment 742's, fitted here on experiment 742's arm I inputs."""
I_EXTRA_MODEL_DIR: Final[Path] = DATA_DIR / "models" / "I_extra"
I_REPRO_FIT_DIR: Final[Path] = DATA_DIR / "fits" / "I_repro"
"""The reproducibility check's refit of arm I seed 0 at one refit; never scored."""
I_REPRO_MODEL_DIR: Final[Path] = DATA_DIR / "models" / "I_repro"
REPRO_PATH: Final[Path] = DATA_DIR / "reproducibility_I.json"
EXPORT_PATH: Final[Path] = DATA_DIR / "export" / "S" / "solar.parquet"
I10_EXPORT_PATH: Final[Path] = DATA_DIR / "export" / "I10" / "solar.parquet"
"""Arm I averaged over ten seeds, built as arm S's export is; the benchmark of every contrast."""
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


def e742_arm_i_seeds() -> set[int]:
    """Return the seeds of arm I whose fit files experiment 742 stored (0 to 2 in its full run).

    This experiment reads those seeds and never refits them; the other seeds of arm I are fitted
    here into `fits/I_extra`.
    """
    files = e742.fit_dir(arm="I").glob("refit=*_seed=*.parquet")
    return {int(p.stem.split("seed=")[1]) for p in files}


def arm_i_fit_files(*, seeds: list[int]) -> list[Path]:
    """Return arm I's fit files of `seeds`, each from experiment 742's folder or this one.

    Args:
        seeds: The seeds wanted.

    Returns:
        Every refit's file of each seed, sorted.
    """
    stored = e742_arm_i_seeds()
    files: list[Path] = []
    for seed in seeds:
        folder = e742.fit_dir(arm="I") if seed in stored else I_EXTRA_FIT_DIR
        files.extend(sorted(folder.glob(f"refit=*_seed={seed}.parquet")))
    return files
