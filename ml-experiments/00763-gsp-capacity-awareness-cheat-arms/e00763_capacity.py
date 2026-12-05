"""Experiment 763: the capacity tables of arms Ca and Ta (CPU only; no `torch`, no closure).

PV_Live's `capacity_mwp` (megawatts peak, DC) of the grid supply points behind series 28 (Bicker
Fen, GSP 24) and series 27 (Walpole, GSP 298) enters the network as one standardised number `z`
per row. Everything the network reads is built here, from the Parquet file of PV_Live's latest
revisions, so every function can be tested without a GPU.

- **The lookup** (`CapacityLookup`): the capacity of a series at an origin is the value of the
  latest half-hour whose end (`time` plus 30 minutes) is at or before the origin. `time` labels the
  start of the half-hour. The value is held for the whole 14-day horizon, so it depends on the
  origin and never on the valid time. An origin after PV_Live's last half-hour holds the last
  value and is flagged.
- **The standardiser** (`FoldStandardiser`): per fold and per series, the mean and standard
  deviation of the capacity (arm Ca) or of the time line (arm Ta) over the daily 09:00 UTC origins
  from the start of RL's stage 2 window to the fold's cut-off minus 3.5 hours. Only origins before
  the cut-off enter, so the statistics cannot see a later capacity step. Each is written with a
  SHA-256.
- **The Ta line** (`line_values`): a straight line in time from the capacity at the start of the
  stage 2 window to the capacity at the cut-off, held at the cut-off value afterwards. Ta has Ca's
  start and end capacity, so the contrast Ca minus Ta tests the timing and shape of the steps and
  not the level.
- **The readout variants** (`z_for_rows` with `variant`): Ca-cut holds the capacity at its
  cut-off value on the test rows, and Ca+20 multiplies the capacity by 1.2.

**Look-ahead.** PV_Live stores only the latest revision of each half-hour (revised between
2026-05-07 and 2026-10-15), so every capacity value here is an optimistic bound.

Commands: `python e00763_capacity.py tables` writes the tables under `<763 root>/inputs/capacity/`
and prints the validation report; `python e00763_capacity.py validate` prints the report only.
"""

import argparse
import bisect
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00763_common as common
import numpy as np
import polars as pl

KNOWN_STEPS: Final[dict[int, tuple[tuple[str, float], ...]]] = {
    28: (("2022-08-14", 20.1), ("2023-03-31", 49.1), ("2023-11-30", 26.4), ("2025-01-30", 70.2)),
    27: (("2024-06-19", 70.1), ("2024-12-19", 10.0)),
}
"""Capacity steps in MWp that PV_Live shows, per series, by date (read off the file in experiment
755)."""
STEP_CHECK_DAYS: Final[int] = 7
STEP_CHECK_TOLERANCE_MW: Final[float] = 2.0
FLAT_UNTIL: Final[datetime] = datetime(2022, 8, 1, tzinfo=UTC)
FLAT_TOLERANCE_MW: Final[float] = 2.0
NEGATIVE_CONTROL_FOLD: Final[str] = "2025-01"
"""The test month that holds the step of 2025-01-30, used for the negative control of the lookup."""
DAY_US: Final[int] = 86_400_000_000


def us_of(*, moment: datetime) -> int:
    """Return a UTC instant in microseconds since the epoch."""
    return int(moment.astimezone(UTC).timestamp()) * 1_000_000


def month_start(*, month: str) -> datetime:
    """Return the first instant of a `YYYY-MM` month, UTC."""
    return datetime.fromisoformat(f"{month}-01T00:00:00+00:00")


def cutoff_us_of(*, month: str) -> int:
    """Return the fold's cut-off (its refit time, the start of the month) in microseconds."""
    return us_of(moment=month_start(month=month))


def origin_us_of(*, origin_idx: np.ndarray) -> np.ndarray:
    """Return origin times in microseconds from grid indices of experiment 607's half-hour grid."""
    return common.GRID_START_US + np.asarray(origin_idx, dtype=np.int64) * common.STEP_US


@dataclass(frozen=True)
class SeriesTable:
    """One series' PV_Live capacity by the end of each half-hour.

    Attributes:
        end_us: The end of each half-hour (start plus 30 minutes), microseconds, sorted, unique.
        value: The `capacity_mwp` of the half-hour, MW, finite.
    """

    end_us: np.ndarray
    value: np.ndarray


def load_pvlive(*, path: Path | None = None) -> dict[int, SeriesTable]:
    """Read PV_Live's capacity of the two series, one table per series.

    Args:
        path: The Parquet file (default `common.PVLIVE_PATH`).

    Returns:
        A table per series (28 and 27), half-hours with a finite capacity only.

    Raises:
        ValueError: If a series has no rows or repeats a half-hour.
    """
    frame = pl.read_parquet(path or common.PVLIVE_PATH).filter(
        pl.col("gsp_id").is_in(list(common.PVLIVE_GSP_OF_SERIES.values()))
    )
    out: dict[int, SeriesTable] = {}
    for series, gsp in common.PVLIVE_GSP_OF_SERIES.items():
        part = (
            frame.filter(pl.col("gsp_id") == gsp)
            .filter(pl.col(common.PVLIVE_CAPACITY_COLUMN).is_finite())
            .sort("time")
        )
        if part.is_empty():
            msg = f"PV_Live has no capacity rows for GSP {gsp} (series {series})"
            raise ValueError(msg)
        start = part["time"].dt.epoch("us").to_numpy().astype(np.int64)
        if len(np.unique(start)) != len(start):
            msg = f"PV_Live repeats a half-hour for GSP {gsp}"
            raise ValueError(msg)
        out[series] = SeriesTable(
            end_us=start + int(common.HALF_HOUR.total_seconds()) * 1_000_000,
            value=part[common.PVLIVE_CAPACITY_COLUMN].to_numpy().astype(np.float64),
        )
    return out


def lookup_at(*, table: SeriesTable, at_us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the capacity at the latest half-hour whose end is at or before each time.

    Args:
        table: The series' table.
        at_us: The times, microseconds (origins).

    Returns:
        The capacity per time, and a flag that is True where the time is after the end of the
        last half-hour, so the value is held.

    Raises:
        ValueError: If a time is before the end of the first half-hour.
    """
    at_us = np.asarray(at_us, dtype=np.int64)
    index = np.searchsorted(table.end_us, at_us, side="right") - 1
    if (index < 0).any():
        msg = "an origin is before the first PV_Live half-hour"
        raise ValueError(msg)
    return table.value[index], at_us > table.end_us[-1]


_LISTS: dict[int, tuple[list[int], list[float]]] = {}
"""Python lists of each table, cached by the table's identity, for `lookup_loop`."""


def lookup_loop(*, table: SeriesTable, at_us: int) -> float:
    """Return the same value as `lookup_at` for one time, by `bisect` on Python lists.

    The function shares no code with `lookup_at` (no NumPy search), so a test can compare them.
    """
    key = id(table)
    if key not in _LISTS:
        _LISTS[key] = (table.end_us.tolist(), table.value.tolist())
    ends, values = _LISTS[key]
    position = bisect.bisect_right(ends, int(at_us)) - 1
    if position < 0:
        msg = "the time is before the first PV_Live half-hour"
        raise ValueError(msg)
    return float(values[position])


@dataclass(frozen=True)
class CapacityLookup:
    """The capacity of both series, read per network primary at an origin.

    Attributes:
        tables: The table of each series.
    """

    tables: dict[int, SeriesTable]

    def at_us(self, *, series: int, at_us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the capacity of a series at origin times, and the held flag."""
        return lookup_at(table=self.tables[series], at_us=at_us)

    def for_rows(
        self, *, primary: np.ndarray, origin_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return each row's capacity at its own origin on its own primary's series.

        Args:
            primary: Each row's network primary (0 for series 28, 1 for series 27).
            origin_idx: Each row's origin as a grid index.

        Returns:
            The capacity per row in MW, and the held flag per row.

        Raises:
            ValueError: If a primary is not 0 or 1.
        """
        primary = np.asarray(primary)
        if not set(np.unique(primary).tolist()) <= {0, 1}:
            msg = "a row's primary is not 0 or 1"
            raise ValueError(msg)
        origin_us = origin_us_of(origin_idx=origin_idx)
        value = np.empty(len(origin_us), dtype=np.float64)
        held = np.zeros(len(origin_us), dtype=bool)
        for index, series in enumerate(common.PRIMARY_SERIES):
            rows = primary == index
            value[rows], held[rows] = self.at_us(series=series, at_us=origin_us[rows])
        return value, held


def window_origins_us(*, month: str) -> np.ndarray:
    """Return the daily 09:00 UTC origins of a fold's stage 2 window, before the cut-off.

    The window starts at `common.WINDOW_START`. An origin is kept only if it is at or before the
    fold's cut-off minus 3.5 hours, so no origin at or after the cut-off enters a statistic.
    """
    first = us_of(moment=common.WINDOW_START) + common.ORIGIN_HOUR_UTC * 3_600_000_000
    last = cutoff_us_of(month=month) - int(common.CUTOFF_AGE.total_seconds()) * 1_000_000
    return np.arange(first, last + 1, DAY_US, dtype=np.int64)


def line_values(
    *, lookup: CapacityLookup, series: int, month: str, origin_us: np.ndarray
) -> np.ndarray:
    """Return the Ta line at origins: from the capacity at the window start to the cut-off value.

    The line is straight in time between the start of the stage 2 window `W0` and the cut-off, and
    held at the cut-off value afterwards (and at the start value before `W0`). Both endpoints are
    Ca's capacity at those instants.

    Args:
        lookup: The capacity tables.
        series: The series.
        month: The fold.
        origin_us: The origins, microseconds.

    Returns:
        The line's capacity in MW per origin.
    """
    start = us_of(moment=common.WINDOW_START)
    stop = cutoff_us_of(month=month)
    c0 = float(lookup.at_us(series=series, at_us=np.array([start]))[0][0])
    c1 = float(lookup.at_us(series=series, at_us=np.array([stop]))[0][0])
    fraction = np.clip((np.asarray(origin_us, dtype=np.float64) - start) / (stop - start), 0.0, 1.0)
    return c0 + (c1 - c0) * fraction


def ratio_values(
    *, lookup: CapacityLookup, series: int, month: str, origin_us: np.ndarray
) -> np.ndarray:
    """Return arm Cb's raw ratio `r(o) = c_s(o) / c_s(cut-off)` at origins (not standardised).

    Args:
        lookup: The capacity tables.
        series: The series.
        month: The fold, whose cut-off is the denominator's instant.
        origin_us: The origins, microseconds.

    Returns:
        The ratio per origin, dimensionless; it is 1 at the cut-off and may exceed 1 for a test
        origin after a capacity step that follows the cut-off.
    """
    at_cut = float(lookup.at_us(series=series, at_us=np.array([cutoff_us_of(month=month)]))[0][0])
    return np.asarray(lookup.at_us(series=series, at_us=origin_us)[0], dtype=np.float64) / at_cut


def ratio_line_values(
    *, lookup: CapacityLookup, series: int, month: str, origin_us: np.ndarray
) -> np.ndarray:
    """Return arm Tb's placebo ratio: a straight line from `r(W0)` to 1 at the cut-off.

    `W0` is the start of the stage 2 window. The line is held at `r(W0)` before `W0` and at 1 after
    the cut-off, so it has the same two endpoints as arm Cb's ratio and no step in between.

    Args:
        lookup: The capacity tables.
        series: The series.
        month: The fold.
        origin_us: The origins, microseconds.

    Returns:
        The placebo ratio per origin, dimensionless.
    """
    start = us_of(moment=common.WINDOW_START)
    stop = cutoff_us_of(month=month)
    r0 = float(
        ratio_values(lookup=lookup, series=series, month=month, origin_us=np.array([start]))[0]
    )
    fraction = np.clip((np.asarray(origin_us, dtype=np.float64) - start) / (stop - start), 0.0, 1.0)
    return r0 + (1.0 - r0) * fraction


def ratio_for_rows(
    *,
    lookup: CapacityLookup,
    month: str,
    kind: str,
    primary: np.ndarray,
    origin_idx: np.ndarray,
) -> np.ndarray:
    """Return the raw ratio column of rows for the dedicated `z` slot of arms Cb and Tb.

    Args:
        lookup: The capacity tables.
        month: The fold.
        kind: `capacity` (arm Cb) or `line` (arm Tb).
        primary: Each row's network primary.
        origin_idx: Each row's origin as a grid index.

    Returns:
        The ratio per row as float32, not standardised.

    Raises:
        ValueError: If the kind is unknown.
    """
    if kind not in {"capacity", "line"}:
        msg = f"unknown kind {kind!r}"
        raise ValueError(msg)
    primary = np.asarray(primary)
    origin_us = origin_us_of(origin_idx=origin_idx)
    function = ratio_values if kind == "capacity" else ratio_line_values
    value = np.empty(len(origin_us), dtype=np.float64)
    for index, series in enumerate(common.PRIMARY_SERIES):
        rows = primary == index
        value[rows] = function(lookup=lookup, series=series, month=month, origin_us=origin_us[rows])
    return value.astype(np.float32)


@dataclass(frozen=True)
class FoldStandardiser:
    """One fold's mean and standard deviation of `z`'s source, per series, with a SHA-256.

    Attributes:
        month: The fold.
        kind: `capacity` (arm Ca) or `line` (arm Ta).
        mean: The mean per primary (series 28 then 27), MW.
        std: The standard deviation per primary, MW.
        n_origins: The daily origins that entered.
        first_origin_us: The first origin, microseconds.
        last_origin_us: The last origin, microseconds.
        sha256: The SHA-256 of the canonical JSON of the other fields.
    """

    month: str
    kind: str
    mean: tuple[float, float]
    std: tuple[float, float]
    n_origins: int
    first_origin_us: int
    last_origin_us: int
    sha256: str


def _digest(*, body: dict[str, Any]) -> str:
    """Return the SHA-256 of a canonical JSON body."""
    import hashlib

    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def fold_standardiser(*, lookup: CapacityLookup, month: str, kind: str) -> FoldStandardiser:
    """Return a fold's standardiser, computed from origins before the cut-off only.

    Args:
        lookup: The capacity tables.
        month: The fold.
        kind: `capacity` or `line`.

    Returns:
        The per-series mean and standard deviation, with their SHA-256.

    Raises:
        ValueError: If the kind is unknown or a series' source is constant over the window.
    """
    if kind not in {"capacity", "line"}:
        msg = f"unknown standardiser kind {kind!r}"
        raise ValueError(msg)
    origins = window_origins_us(month=month)
    means: list[float] = []
    stds: list[float] = []
    for series in common.PRIMARY_SERIES:
        if kind == "capacity":
            values = lookup.at_us(series=series, at_us=origins)[0]
        else:
            values = line_values(lookup=lookup, series=series, month=month, origin_us=origins)
        std = float(values.std())
        if not std > 0:
            msg = f"{kind} of series {series} is constant over the window of fold {month}"
            raise ValueError(msg)
        means.append(float(values.mean()))
        stds.append(std)
    body = {
        "month": month, "kind": kind, "mean": [repr(m) for m in means],
        "std": [repr(s) for s in stds], "n_origins": len(origins),
        "first_origin_us": int(origins[0]), "last_origin_us": int(origins[-1]),
    }  # fmt: skip
    return FoldStandardiser(
        month=month, kind=kind, mean=(means[0], means[1]), std=(stds[0], stds[1]),
        n_origins=len(origins), first_origin_us=int(origins[0]), last_origin_us=int(origins[-1]),
        sha256=_digest(body=body),
    )  # fmt: skip


def z_for_rows(
    *,
    lookup: CapacityLookup,
    month: str,
    kind: str,
    primary: np.ndarray,
    origin_idx: np.ndarray,
    variant: str = "base",
) -> np.ndarray:
    """Return the standardised capacity `z` of rows, as the network receives it.

    Args:
        lookup: The capacity tables.
        month: The fold, whose standardiser and cut-off apply.
        kind: `capacity` (arms Ca0 and Ca) or `line` (arm Ta).
        primary: Each row's network primary.
        origin_idx: Each row's origin as a grid index.
        variant: `base`; `cut` (capacity held at its cut-off value, a readout of Ca); or `plus20`
            (capacity times 1.2, a readout of Ca). The two readout variants apply to `capacity`.

    Returns:
        `z` per row as float32.

    Raises:
        ValueError: If a readout variant is asked of the line kind, or the variant is unknown.
    """
    if variant not in {"base", "cut", "plus20"}:
        msg = f"unknown variant {variant!r}"
        raise ValueError(msg)
    if variant != "base" and kind != "capacity":
        msg = "the readout variants change the capacity of arm Ca only"
        raise ValueError(msg)
    standard = fold_standardiser(lookup=lookup, month=month, kind=kind)
    primary = np.asarray(primary)
    origin_us = origin_us_of(origin_idx=origin_idx)
    value = np.empty(len(origin_us), dtype=np.float64)
    for index, series in enumerate(common.PRIMARY_SERIES):
        rows = primary == index
        if kind == "line":
            value[rows] = line_values(
                lookup=lookup, series=series, month=month, origin_us=origin_us[rows]
            )
        elif variant == "cut":
            at_cut = lookup.at_us(series=series, at_us=np.array([cutoff_us_of(month=month)]))[0]
            value[rows] = float(at_cut[0])
        else:
            value[rows] = lookup.at_us(series=series, at_us=origin_us[rows])[0]
            if variant == "plus20":
                value[rows] *= common.PLUS20_FACTOR
    mean = np.array(standard.mean)[primary]
    std = np.array(standard.std)[primary]
    return ((value - mean) / std).astype(np.float32)


# --- tables and checks ---------------------------------------------------------------------------


def collinearity_table(*, lookup: CapacityLookup, months: tuple[str, ...]) -> pl.DataFrame:
    """Return, per fold and series, the correlation of `z` between arms Ca and Ta over the window.

    Ta is a straight line from Ca's start to Ca's end capacity, so a correlation near 1 means Ca's
    `z` carries little beyond a time trend in that fold.

    Args:
        lookup: The capacity tables.
        months: The folds.

    Returns:
        One row per fold and series: the correlation, the start and end capacity, and the share of
        the window's capacity range that lies in steps after the window's midpoint.
    """
    rows: list[dict[str, Any]] = []
    for month in months:
        origins = window_origins_us(month=month)
        for index, series in enumerate(common.PRIMARY_SERIES):
            ca = lookup.at_us(series=series, at_us=origins)[0]
            ta = line_values(lookup=lookup, series=series, month=month, origin_us=origins)
            corr = float(np.corrcoef(ca, ta)[0, 1]) if ca.std() > 0 and ta.std() > 0 else None
            half = len(origins) // 2
            span = float(ca[-1] - ca[0])
            rows.append(
                {
                    "month": month, "series": series, "primary": index, "corr_ca_ta": corr,
                    "capacity_start_mw": float(ca[0]), "capacity_end_mw": float(ca[-1]),
                    "share_of_rise_in_second_half": (
                        float((ca[-1] - ca[half]) / span) if abs(span) > 1e-9 else None
                    ),
                }
            )  # fmt: skip
    return pl.DataFrame(rows)


def standardiser_table(*, lookup: CapacityLookup, months: tuple[str, ...]) -> pl.DataFrame:
    """Return the per-fold, per-kind, per-series standardisers with their SHA-256."""
    rows: list[dict[str, Any]] = []
    for month in months:
        for kind in ("capacity", "line"):
            standard = fold_standardiser(lookup=lookup, month=month, kind=kind)
            for index, series in enumerate(common.PRIMARY_SERIES):
                rows.append(
                    {
                        "month": month, "kind": kind, "series": series,
                        "mean_mw": standard.mean[index], "std_mw": standard.std[index],
                        "n_origins": standard.n_origins,
                        "first_origin": datetime.fromtimestamp(standard.first_origin_us / 1e6, UTC),
                        "last_origin": datetime.fromtimestamp(standard.last_origin_us / 1e6, UTC),
                        "sha256": standard.sha256,
                    }
                )  # fmt: skip
    return pl.DataFrame(rows)


def lines_table(*, lookup: CapacityLookup, months: tuple[str, ...]) -> pl.DataFrame:
    """Return the daily window origins' capacity and Ta line per fold and series."""
    frames: list[pl.DataFrame] = []
    for month in months:
        origins = window_origins_us(month=month)
        for series in common.PRIMARY_SERIES:
            frames.append(  # noqa: PERF401 - one frame per fold and series, easier to read
                pl.DataFrame(
                    {
                        "month": month, "series": series,
                        "origin": pl.Series(origins).cast(pl.Datetime("us", "UTC")),
                        "capacity_mw": lookup.at_us(series=series, at_us=origins)[0],
                        "line_mw": line_values(
                            lookup=lookup, series=series, month=month, origin_us=origins
                        ),
                    }
                )
            )  # fmt: skip
    return pl.concat(frames)


def step_report(*, lookup: CapacityLookup) -> dict[str, Any]:
    """Compare the capacity steps in the file with `KNOWN_STEPS` and check the flat start.

    A step is checked by the difference between the median capacity in the 7 days after the
    date and the median in the 7 days before it.

    Args:
        lookup: The capacity tables.

    Returns:
        Per series, the measured and expected step sizes and whether each is within tolerance, and
        whether the capacity is flat before 2022-08.
    """
    out: dict[str, Any] = {}
    for series, steps in KNOWN_STEPS.items():
        table = lookup.tables[series]
        checks = []
        for date, expected in steps:
            day = us_of(moment=datetime.fromisoformat(f"{date}T00:00:00+00:00"))
            before = table.value[
                (table.end_us > day - STEP_CHECK_DAYS * DAY_US) & (table.end_us <= day)
            ]
            after = table.value[
                (table.end_us > day) & (table.end_us <= day + STEP_CHECK_DAYS * DAY_US)
            ]
            if not len(before) or not len(after):
                checks.append({"date": date, "expected_mw": expected, "ok": False})
                continue
            measured = float(np.median(after) - np.median(before))
            checks.append(
                {
                    "date": date, "expected_mw": expected, "measured_mw": measured,
                    "ok": abs(measured - expected) <= STEP_CHECK_TOLERANCE_MW,
                }
            )  # fmt: skip
        flat = table.value[table.end_us < us_of(moment=FLAT_UNTIL)]
        out[str(series)] = {
            "steps": checks,
            "flat_before_2022_08": bool(
                len(flat) > 0 and float(flat.max() - flat.min()) <= FLAT_TOLERANCE_MW
            ),
            "first_end": datetime.fromtimestamp(table.end_us[0] / 1e6, UTC).isoformat(),
            "last_end": datetime.fromtimestamp(table.end_us[-1] / 1e6, UTC).isoformat(),
            "half_hours": len(table.end_us),
        }
    return out


def negative_control(*, lookup: CapacityLookup) -> dict[str, int]:
    """Return how many rows of fold 2025-01 read a different capacity at the valid time.

    The fold holds the step of 2025-01-30 at series 28. For daily origins before the step whose 14
    day horizon reaches past it, a lookup at the valid time would read the new capacity, and the
    lookup at the origin reads the old one. The count is the number of such (origin, valid time)
    rows on a half-hourly horizon grid, and must be positive for the origin-time test to have
    power.

    Args:
        lookup: The capacity tables.

    Returns:
        The rows where the two lookups differ, and the rows checked.
    """
    first = us_of(moment=month_start(month=NEGATIVE_CONTROL_FOLD)) + 9 * 3_600_000_000
    origins = first + np.arange(31) * DAY_US
    differ = checked = 0
    for origin in origins:
        valid = origin + np.arange(1, 14 * 48 + 1, dtype=np.int64) * common.STEP_US
        at_origin = lookup.at_us(series=28, at_us=np.array([origin]))[0][0]
        at_valid = lookup.at_us(series=28, at_us=valid)[0]
        differ += int((at_valid != at_origin).sum())
        checked += len(valid)
    return {"rows_that_differ": differ, "rows_checked": checked}


def validation_report(*, lookup: CapacityLookup) -> dict[str, Any]:
    """Return the data-validation checks of the PV_Live capacity tables."""
    steps = step_report(lookup=lookup)
    control = negative_control(lookup=lookup)
    ok = all(c["ok"] for s in steps.values() for c in s["steps"]) and all(
        s["flat_before_2022_08"] for s in steps.values()
    )
    return {
        "steps": steps,
        "negative_control": control,
        "passed": bool(ok and control["rows_that_differ"] > 0),
    }


def write_tables(*, lookup: CapacityLookup, months: tuple[str, ...] = common.MONTHS) -> Path:
    """Write the standardisers, lines, collinearity, and validation tables; return the folder.

    Args:
        lookup: The capacity tables.
        months: The folds.

    Returns:
        The folder `<763 root>/inputs/capacity/`.
    """
    folder = common.capacity_dir()
    folder.mkdir(parents=True, exist_ok=True)
    tables = {
        "standardisers": standardiser_table(lookup=lookup, months=months),
        "lines": lines_table(lookup=lookup, months=months),
        "collinearity": collinearity_table(lookup=lookup, months=months),
    }
    for name, frame in tables.items():
        target = folder / f"{name}.parquet"
        frame.write_parquet(target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
    report = validation_report(lookup=lookup)
    report["pvlive_sha256"] = common.sha256_of(path=common.PVLIVE_PATH)
    report["written_utc"] = datetime.now(tz=UTC).isoformat()
    report["held_after"] = (common.PVLIVE_LAST_TIME + timedelta(minutes=30)).isoformat()
    common.write_text_atomic(
        target=folder / "validation.json", text=json.dumps(report, indent=1, default=str)
    )
    return folder


def main() -> None:
    """Write the capacity tables, or print the validation report only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tables", "validate"))
    args = parser.parse_args()
    lookup = CapacityLookup(tables=load_pvlive())
    if args.command == "tables":
        folder = write_tables(lookup=lookup)
        print(f"wrote the capacity tables under {folder}", flush=True)
    print(json.dumps(validation_report(lookup=lookup), indent=1, default=str))


if __name__ == "__main__":
    main()
