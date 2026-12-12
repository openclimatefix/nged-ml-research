"""Paths, constants, and the failure record of experiment 783.

Experiment 783 runs experiment 745's stored solar networks (arm PM30) at two caps on the rows from
2026-07-01. Every output goes to this experiment's data folder (`DATA_DIR`), which `E00783_DATA_DIR`
redirects for a smoke test. The files of experiments 745 and 775 are read only.
"""

import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00783-solar-cap-1025-confirmation-from-july-2026"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00783_DATA_DIR"])
    if "E00783_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
"""This experiment's data folder; `E00783_DATA_DIR` points it at a scratch folder."""
IS_SMOKE: Final[bool] = "E00783_DATA_DIR" in os.environ

REFITS: Final[tuple[datetime, ...]] = (
    datetime(2026, 5, 1, tzinfo=UTC),
    datetime(2026, 8, 1, tzinfo=UTC),
)
"""The refits whose stored networks serve the block: each serves the origins up to the next."""
BLOCK_START: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""The first 00 UTC run of the block."""
RUNS_END: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
"""The exclusive end of the block's 00 UTC runs."""
VALID_END: Final[datetime] = datetime(2026, 11, 9, tzinfo=UTC)
"""The exclusive end of the scored valid times (the day after 2026-11-08)."""
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 130))
CAPS: Final[dict[str, float]] = {"R0": 1.0, "PB": 1.025}
"""The two arms: the cap, as a multiple of `capacity_before`, of each."""
REPRODUCTION_TOLERANCE: Final[float] = 1e-4
"""R0 must match experiment 745's stored table to this share of `capacity_before`."""
FAILURE_EXIT_CODE: Final[int] = 3


def origin_window(*, refit: datetime) -> tuple[datetime, datetime]:
    """Return the [first, last) runs that `refit`'s networks serve in the block."""
    index = REFITS.index(refit)
    last = REFITS[index + 1] if index + 1 < len(REFITS) else RUNS_END
    return max(refit, BLOCK_START), last


def table_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the path of one arm's per-seed table (quantiles in MW)."""
    return DATA_DIR / "fits" / arm / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def write_parquet(*, path: Path, frame: pl.DataFrame) -> None:
    """Write `frame` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.rename(path)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on failure write the message and traceback to `failures/` and exit with 3."""
    try:
        main()
    except Exception as error:  # noqa: BLE001 - the failure record must catch every error
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S")
        text = f"{error!r}\n{' '.join(sys.argv)}\n\n{traceback.format_exc()}"
        (folder / f"{stamp}.txt").write_text(text)
        print(text, file=sys.stderr)
        sys.exit(FAILURE_EXIT_CODE)
