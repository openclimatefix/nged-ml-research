"""Experiment 771: constants and paths of the pooled GSP network experiment."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00771-gsp-network-pooled-across-many-gsps"
ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder."""
INPUTS: Final[Path] = ROOT / "inputs"
E768: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
GSP_POWER: Final[Path] = E768 / "gsp_power.parquet"
"""Half-hourly settled power (MW) of 77 public Elexon GSP identifiers, one row per half-hour."""
GSP_REGIONS: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00749-gsp-weather-over-the-served-area"
    / "neso"
    / "unzipped"
    / "Proj_4326"
    / "GSP_regions_4326_20260209.geojson"
)
"""NESO's GSP region polygons; the property `GSPs` holds the Elexon identifier."""
ADMISSION_TABLE: Final[Path] = INPUTS / "admission.parquet"

NGED_SERIES: Final[tuple[int, ...]] = (27, 28)
"""Walpole and Bicker Fen, scored against NGED's telemetry."""
REPLACED_BY_TELEMETRY: Final[tuple[str, ...]] = ("WALP_1", "WALP_B", "BICF_1")
"""Elexon identifiers of the two NGED GSPs; NGED's telemetry replaces them."""

ADMISSION_START: Final[datetime] = datetime(2022, 11, 1, tzinfo=UTC)
ADMISSION_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""The development window that the admission rule reads: no sealed month (2026-07 onwards)."""
PRETRAIN_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
MIN_COVERAGE: Final[float] = 0.99
MAX_FLAT_RUN: Final[int] = 48
"""The longest allowed run of identical half-hours."""
MAX_NEGATIVE_SHARE: Final[float] = 0.02
MIN_MEAN_OVER_P99: Final[float] = 0.10
N_NEIGHBOURS_EACH: Final[int] = 5
"""Arm PN adds this many nearest admitted GSPs to each NGED GSP."""
SCORING_CAPACITY_QUANTILE: Final[float] = 0.995

GSP_ID_BASE: Final[int] = 1000
"""A public GSP's `time_series_id` is this plus its 1-based rank in the sorted admitted list."""
SUMMARIES: Final[Path] = INPUTS / "ens_summary_gsps"
"""One file per 00:00 UTC run: mean and standard deviation over members, per admitted GSP."""
FIRST_RUN: Final[datetime] = datetime(2020, 10, 15, tzinfo=UTC)
LAST_RUN: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)

E760_INPUTS: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00760-gsp-extended-folds-arm-r-family" / "inputs"
)
"""Experiment 760's inputs, which this experiment reads for series 27 and 28."""
FLAGGED_KEYS: Final[Path] = E760_INPUTS / "flagged_keys.parquet"
"""NGED's flagged half-hours of the two NGED GSPs; a public GSP has none."""

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
CODE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "inputs": (
        "e00771_common.py", "e00771_sites.py", "e00771_rows.py", "e00771_testrows.py",
        "e00771_trailing.py",
    ),
    "fit": ("e00771_common.py", "e00771_sites.py", "e00771_control.py", "e00771_fit.py"),
    "score": ("e00771_common.py", "e00771_sites.py", "e00771_control.py", "e00771_score.py"),
}  # fmt: skip
"""The scripts whose bytes decide whether a stored output is still current, by kind of output."""


def code_hash(*, group: str) -> str:
    """Return the SHA-256 of the scripts of a code group (see `CODE_GROUPS`)."""
    digest = hashlib.sha256()
    for name in CODE_GROUPS[group]:
        digest.update(name.encode())
        digest.update((CODE_DIR / name).read_bytes())
    return digest.hexdigest()


def stamp_path(*, path: Path) -> Path:
    """Return the sidecar file that holds the code hash an output was written under."""
    return path.with_name(path.name + ".code")


def write_stamp(*, path: Path, group: str) -> None:
    """Record the current code hash of `group` beside the output `path`."""
    stamp_path(path=path).write_text(code_hash(group=group))


def stamp_matches(*, path: Path, group: str) -> bool:
    """Return True when `path` exists and was written under the current code of `group`."""
    stamp = stamp_path(path=path)
    return path.exists() and stamp.exists() and stamp.read_text() == code_hash(group=group)
