"""Experiment 749: look up the three new B1 columns for any rows of experiment 669's grid.

`WeatherLookup` reads the tables `e00749_area.py` writes for one kind ("area" for arm A, "home" for
arm P) and returns, per row, the shortwave (W m-2), 2-metre temperature (degrees C), and 10-metre
wind speed (m s-1) in `NEW_COLUMNS` order:

- `ens`: fine-tuning and test rows, keyed by the row's native origin and valid time, exactly as
  experiment 562's `TableLookup` keys the B1 tables; every row's ENS run must have been issued at
  or before the row's origin;
- `era5`: pre-training rows, keyed by the row's valid time (the pre-training rows read the
  analysis at the valid time, as their single-cell columns do).

Both raise on a row with no value or a value that is not finite. Rows are given as grid indexes of
experiment 422's half-hourly grid (`GRID_START_US`, `STEP_US`), and series as each row's
time-series ID. This module imports nothing from experiment 669's closure, so tests can use it.
"""

from pathlib import Path
from typing import Final

import e00749_common as k
import numpy as np
import polars as pl

VARIABLES: Final[tuple[str, ...]] = tuple(k.SOURCE_OF_COLUMN[c] for c in k.NEW_COLUMNS)
KEY_SHIFT: Final[int] = 22
"""Bits of the valid index in the combined key, as in `e00562_columns.KEY_SHIFT`."""


class MissingWeatherError(RuntimeError):
    """A row has no value in the weather tables, or its ENS run was issued after its origin."""


class WeatherLookup:
    """The three new columns of one kind for both GSPs, searchable by grid index."""

    def __init__(self, *, kind: k.KindType, grid_start_us: int, step_us: int, root: Path) -> None:
        """Load the kind's ENS and ERA5 tables of both sites.

        Args:
            kind: "area" (arm A) or "home" (arm P).
            grid_start_us: The first half-hour of experiment 422's grid, in microseconds.
            step_us: The grid's step in microseconds.
            root: The `inputs` folder `e00749_area.py` wrote.
        """
        self.kind = kind
        self.grid_start_us, self.step_us = int(grid_start_us), int(step_us)
        self.ens_keys: dict[int, np.ndarray] = {}
        self.ens_values: dict[int, np.ndarray] = {}
        self.ens_init: dict[int, np.ndarray] = {}
        self.era5_keys: dict[int, np.ndarray] = {}
        self.era5_values: dict[int, np.ndarray] = {}
        for series, site in k.SITE_OF_SERIES.items():
            ens = pl.read_parquet(root / "ens" / kind / f"{site}.parquet")
            key = self._key(
                origin_us=ens["origin_us"].to_numpy(), valid_us=ens["valid_us"].to_numpy()
            )
            order = np.argsort(key)
            self.ens_keys[series] = key[order]
            self.ens_values[series] = ens.select(VARIABLES).to_numpy()[order].astype(np.float32)
            self.ens_init[series] = ens["nwp_init_us"].to_numpy()[order]
            era5 = pl.read_parquet(root / "era5" / kind / f"{site}.parquet").sort("valid_us")
            self.era5_keys[series] = era5["valid_us"].to_numpy()
            self.era5_values[series] = era5.select(VARIABLES).to_numpy().astype(np.float32)

    def _index(self, *, us: np.ndarray) -> np.ndarray:
        """Return the grid index of microsecond times; raise if one is off the grid."""
        offset = np.asarray(us, dtype=np.int64) - self.grid_start_us
        if (offset % self.step_us != 0).any():
            msg = "a time is not on experiment 422's half-hourly grid"
            raise MissingWeatherError(msg)
        return offset // self.step_us

    def _key(self, *, origin_us: np.ndarray, valid_us: np.ndarray) -> np.ndarray:
        """Return the combined (origin, valid) key of microsecond times."""
        return self._index(us=origin_us) * (1 << KEY_SHIFT) + self._index(us=valid_us)

    def ens(
        self, *, series: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
    ) -> np.ndarray:
        """Return the ENS columns of fine-tuning or test rows, shape (rows, 3), float32.

        Args:
            series: Each row's time series ID.
            origin_idx: Each row's origin, as a half-hour index from the grid start.
            target_idx: Each row's valid time, as a half-hour index from the grid start.

        Returns:
            Shortwave, temperature, and wind speed of each row's (origin, valid time), in row order.

        Raises:
            MissingWeatherError: If a row has no table row, a value is not finite, or the row's
                ENS run was issued after the row's origin.
        """
        out = np.full((len(series), len(VARIABLES)), np.nan, dtype=np.float32)
        want = np.asarray(origin_idx, dtype=np.int64) * (1 << KEY_SHIFT) + np.asarray(
            target_idx, dtype=np.int64
        )
        origin_us = self.grid_start_us + np.asarray(origin_idx, dtype=np.int64) * self.step_us
        for s in np.unique(series):
            if int(s) not in self.ens_keys:
                msg = f"series {s} is not a GSP of this experiment"
                raise MissingWeatherError(msg)
            sel = np.nonzero(series == s)[0]
            keys = self.ens_keys[int(s)]
            pos = np.clip(np.searchsorted(keys, want[sel]), 0, len(keys) - 1)
            hit = keys[pos] == want[sel]
            if not hit.all():
                msg = f"series {s}: {int((~hit).sum())} rows have no ENS table row ({self.kind})"
                raise MissingWeatherError(msg)
            if (self.ens_init[int(s)][pos] > origin_us[sel]).any():
                msg = f"series {s}: an ENS run was issued after its row's origin"
                raise MissingWeatherError(msg)
            out[sel] = self.ens_values[int(s)][pos]
        if not np.isfinite(out).all():
            msg = f"an ENS value of kind {self.kind} is not finite"
            raise MissingWeatherError(msg)
        return out

    def era5(self, *, series: np.ndarray, target_idx: np.ndarray) -> np.ndarray:
        """Return the ERA5 columns of pre-training rows at their valid times, shape (rows, 3).

        Args:
            series: Each row's time series ID.
            target_idx: Each row's valid time, as a half-hour index from the grid start.

        Returns:
            Shortwave, temperature, and wind speed at each row's valid time, in row order.

        Raises:
            MissingWeatherError: If a row's valid time is not in the table or a value is not finite.
        """
        out = np.full((len(series), len(VARIABLES)), np.nan, dtype=np.float32)
        valid_us = self.grid_start_us + np.asarray(target_idx, dtype=np.int64) * self.step_us
        for s in np.unique(series):
            sel = np.nonzero(series == s)[0]
            keys = self.era5_keys[int(s)]
            pos = np.clip(np.searchsorted(keys, valid_us[sel]), 0, len(keys) - 1)
            hit = keys[pos] == valid_us[sel]
            if not hit.all():
                msg = f"series {s}: {int((~hit).sum())} pre-training rows have no ERA5 value"
                raise MissingWeatherError(msg)
            out[sel] = self.era5_values[int(s)][pos]
        if not np.isfinite(out).all():
            msg = f"an ERA5 value of kind {self.kind} is not finite"
            raise MissingWeatherError(msg)
        return out


def standardise(*, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-column mean and standard deviation (floored at 1e-6) of raw columns."""
    mean = raw.astype(np.float64).mean(axis=0)
    std = np.maximum(raw.astype(np.float64).std(axis=0), 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)
