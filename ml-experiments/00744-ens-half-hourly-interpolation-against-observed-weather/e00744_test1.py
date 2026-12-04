# ruff: noqa: PLR0912, PLR0915
"""Test 1 of experiment 744: rebuild known weather from its own ENS-shaped windows.

For each truth series (one point, one group), each step regime (3-hourly windows ending at 00,
03, ..., 21 UTC, as ENS's steps to 144 h fall for a 00Z run; or 6-hourly windows ending at 00, 06,
12, and 18 UTC, as its steps after 144 h fall), the truth is averaged (a period mean) or sampled (an
instantaneous variable) into windows, every method rebuilds the series, and the rebuilt series is
scored against the truth at the truth's own resolution. Nothing here is a forecast: the windows
come from the truth itself, so the scores measure the interpolation alone.

The series is processed in chunks of `CHUNK_DAYS` scored days with `MARGIN_DAYS` of windows each
side. Every method except the two global splines, the longwave spline (LW-S) and the cubic spline
through the stamps (IN-C), is local to a few windows (and the shortwave methods and PR-M to one
day or one wet stretch), so a chunk gives the same values on its scored days as one long series
would. Running with `--margin-days 5` writes under `margin_5/` and measures what the margin
changes for LW-S, IN-C, and PR-M.

Each series is summed and written to its own part files under
`<out>/test1/<truth>/<group>/parts/<first>_<last>/<site>/`, with a `code_stamp` file written last;
a rerun skips a series whose stamp matches the current code (`e00744_common.code_stamp`), so a
crash costs one series and older code's parts are never reused. A failed series writes a failure
record (message and traceback) under `failures/`, and the run then exits with `FAILED_EXIT`
without writing the final tables. Once every series is done, the parts are combined into five
Parquet tables of sums under `<out>/test1/<truth>/<group>/`, each with a `code_stamp` column and
`errors` written last. A folder whose tables carry another stamp is not replaced without
`--replace`.

Every table has a `variant` column: "all", and for CAMS also "reliable", which drops each window
holding an hour of reliability below 0.9 and each knot touching such a window. Every row counts
only where the truth and every method are finite.

- `errors`: per site, UTC day, regime, method, and variant: `sum_abs`, `sum_sq`, `n`.
- `knots`: per site, month, regime, knot kind ("edge" or "midpoint"), knot clock time (minutes
  after 00 UTC), method (`truth` for the truth itself), variant, and `space`: `change`,
  `neighbour_change`, `corner`, `neighbour_corner`, `n`. `space` is "unit" (the variable's own
  unit; for shortwave, knots touching two daylight windows), and for shortwave also
  "clear_sky_index" (the series over its clear sky, at knots whose every stencil sample has the
  sun at least 10 degrees high at its start and its end).
- `windows`: per site, month, regime, method, and variant: `sum_sq` of the rebuilt window mean
  minus the native mean, `sum_native`, `n` (daylight windows for shortwave, windows of at least
  1e-4 mm/h for precipitation, all otherwise).
- `bounds`: per site, month, regime, method, and variant: `negative`, `n_values`, `csi_high` and
  `n_daylight` (shortwave), `depression_negative` (dew point), `dry_rain` and `n_dry`
  (precipitation), `sum_abs_d2` and `n_d2` (for the roughness ratio R, the truth included).
- `timing`: per site, month, regime, method, variant, and `shift_minutes`, the shift applied to the
  rebuilt series (positive moves it later, so a late series is best at a negative shift):
  `sum_abs`, `n`.

`--first` and `--last` default to the truth's span on disk (`e00744_truth.TRUTH_SPANS`).

Run it through this folder's `e00744_run.sh`:

```bash
ml-experiments/00744-*/e00744_run.sh 8G e00744_test1.py --truth era5 --group longwave \
    [--first 2024-04-01 --last 2026-06-30] [--sites ...] [--smoke] [--margin-days 5]
```
"""

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import e00744_common as common
import e00744_interp as interp
import e00744_truth as truths
import numpy as np
import polars as pl

REGIMES: Final[dict[str, float]] = {"3-hourly": 3.0, "6-hourly": 6.0}
CHUNK_DAYS: Final[int] = 10
MARGIN_DAYS: Final[int] = 2
WET_MM_PER_HOUR: Final[float] = 0.05
"""A precipitation knot counts for G1 only inside a stretch of windows each at least this wet."""
RELIABLE: Final[float] = 0.9
CSI_HIGH: Final[float] = 1.5
NEGATIVE_TOLERANCE: Final[float] = -1e-6
MAX_SHIFT_HOURS: Final[dict[str, float]] = {"precipitation": 6.0}
DEFAULT_SHIFT_HOURS: Final[float] = 3.0
METHODS_OF: Final[dict[str, tuple[str, ...]]] = {
    "shortwave": interp.SHORTWAVE_METHODS,
    "longwave": interp.LONGWAVE_METHODS,
    "precipitation": interp.PRECIPITATION_METHODS,
}


TABLE_KEYS: Final[dict[str, list[str]]] = {
    "errors": ["truth", "group", "site", "regime", "method", "variant", "day"],
    "knots": [
        "truth",
        "group",
        "site",
        "regime",
        "method",
        "variant",
        "month",
        "knot_kind",
        "clock",
        "space",
    ],
    "windows": ["truth", "group", "site", "regime", "method", "variant", "month"],
    "bounds": ["truth", "group", "site", "regime", "method", "variant", "month"],
    "timing": ["truth", "group", "site", "regime", "method", "variant", "month", "shift_minutes"],
}
"""Each table's key columns; every other column is a sum."""
STAMP_FILE: Final[str] = "code_stamp"
FAILED_EXIT: Final[int] = 3
"""The exit code when a series failed; distinct from a launcher's refusal and from Python's 1."""


@dataclass
class Tables:
    """One series' frames of each output table, summed and written once the series is done."""

    parts: dict[str, list[pl.DataFrame]]

    def append(self, name: str, frame: pl.DataFrame) -> None:
        """Add a frame to one table."""
        self.parts[name].append(frame)


def methods_of(group: str) -> tuple[str, ...]:
    """Return the methods scored for a group."""
    return METHODS_OF.get(group, interp.INSTANT_METHODS)


def _native_period(
    *, series: truths.TruthSeries, grid: interp.Grid, values: np.ndarray
) -> np.ndarray:
    """Return each window's mean of a period truth; NaN unless every sample in it is present."""
    start = np.searchsorted(series.times, grid.window_start + series.resolution_hours - 1e-6)
    stop = np.searchsorted(series.times, grid.window_end + 1e-6)
    expected = np.round((grid.window_end - grid.window_start) / series.resolution_hours).astype(int)
    out = np.full(len(start), np.nan)
    for j, (a, b) in enumerate(zip(start, stop, strict=True)):
        chunk = values[a:b]
        if b - a == expected[j] and not np.isnan(chunk).any():
            out[j] = chunk.mean()
    return out


def _to_truth_resolution(
    *, series: truths.TruthSeries, grid: interp.Grid, half_hours: np.ndarray
) -> np.ndarray:
    """Return a period method's half-hour means at the truth's samples (NaN where absent)."""
    if series.resolution_hours == 1.0:
        ends, values = interp.hourly_from_half_hours(half_hours=half_hours, ends=grid.ends)
    else:
        ends, values = grid.ends, half_hours
    index = np.searchsorted(series.times, ends - 1e-6)
    out = np.full((len(series.times), half_hours.shape[1]), np.nan)
    inside = (index < len(series.times)) & (
        np.abs(series.times[np.minimum(index, len(series.times) - 1)] - ends) < 1e-6
    )
    out[index[inside]] = values[inside]
    return out


def _period_methods(
    *, group: str, grid: interp.Grid, native: np.ndarray, clear_sky: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Return each period method's half-hour values for one chunk, shape (H, 1) each."""
    column = native[:, None]
    out: dict[str, np.ndarray] = {}
    if group == "shortwave":
        if clear_sky is None:
            msg = "shortwave needs the clear sky"
            raise ValueError(msg)
        frame = interp.shortwave_frame(grid=grid, clear_sky=clear_sky)
        for method in interp.SHORTWAVE_METHODS:
            out[method] = interp.shortwave(method=method, grid=grid, frame=frame, native=column)
    elif group == "longwave":
        for method in interp.LONGWAVE_METHODS:
            out[method] = interp.longwave(method=method, grid=grid, native=column)
    else:
        # PR-P reads a value at the chunk's first stamp, and no window of the chunk ends there,
        # so the value is NaN; the first window lies inside the margin and is never scored.
        first = np.array([np.nan])
        for method in interp.PRECIPITATION_METHODS:
            out[method] = interp.precipitation(
                method=method, grid=grid, native=column, first_stamp_value=first
            )
    return out


def _instant_methods(
    *, stamps: np.ndarray, stamp_values: dict[str, np.ndarray], query: np.ndarray, group: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return each instantaneous method's value at the query times, and its auxiliary values.

    Runs of contiguous present stamps are interpolated separately; a query outside every run
    is NaN. Dew point is the interpolated temperature minus the interpolated dew-point depression
    (floored at zero at the stamps); wind is the speed of the interpolated components.

    Args:
        stamps: The stamp times in hours since 1970, shape (S,).
        stamp_values: Each component's value at the stamps, shape (S,).
        query: The times to evaluate at, in hours since 1970, shape (Q,).
        group: The variable group.

    Returns:
        The scored value of each method, shape (Q,); and, for dew point, the interpolated
        depression of each method (for the bound count).
    """
    present = np.ones(len(stamps), dtype=bool)
    for values in stamp_values.values():
        present &= ~np.isnan(values)
    out: dict[str, np.ndarray] = {m: np.full(len(query), np.nan) for m in interp.INSTANT_METHODS}
    aux: dict[str, np.ndarray] = {m: np.full(len(query), np.nan) for m in interp.INSTANT_METHODS}
    edges = np.flatnonzero(np.diff(np.concatenate([[0], present.astype(int), [0]]))).tolist()
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a < 4:
            continue
        s = stamps[a:b]
        inside = (query >= s[0] - 1e-6) & (query <= s[-1] + 1e-6)
        q = query[inside]
        for method in interp.INSTANT_METHODS:

            def run(
                values: np.ndarray,
                method: interp.InstantMethod = method,
                s: np.ndarray = s,
                a: int = a,
                b: int = b,
                q: np.ndarray = q,
            ) -> np.ndarray:
                return interp.instant(
                    method=method, stamps=s, values=values[a:b, None], query_hours=q
                )[:, 0]

            if group == "dew_point":
                temperature = run(stamp_values["temperature"])
                depression = run(
                    np.maximum(stamp_values["temperature"] - stamp_values["dew_point"], 0.0)
                )
                out[method][inside] = temperature - depression
                aux[method][inside] = depression
            elif group in ("wind_10m", "wind_100m"):
                out[method][inside] = np.hypot(run(stamp_values["u"]), run(stamp_values["v"]))
            else:
                out[method][inside] = run(stamp_values["value"])
    return out, aux


def _knots(
    *, grid: interp.Grid, first: float, last: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the knot times in (first, last], each knot's kind, and the windows either side.

    Args:
        grid: The chunk's window grid.
        first: The start of the scored span, exclusive, in hours since 1970.
        last: The end of the scored span, inclusive, in hours since 1970.

    Returns:
        Knot times; kind 0 for an edge (a stamp) and 1 for a window midpoint; and for each knot
        the windows that touch it (an edge: the windows ending and starting there; a midpoint:
        its own window twice).
    """
    edges = grid.stamps[1:-1]
    edge_left = np.arange(len(edges))
    middles = (grid.window_start + grid.window_end) / 2
    times = np.concatenate([edges, middles])
    kind = np.concatenate([np.zeros(len(edges), dtype=int), np.ones(len(middles), dtype=int)])
    left = np.concatenate([edge_left, np.arange(len(middles))])
    right = np.concatenate([edge_left + 1, np.arange(len(middles))])
    keep = (times > first + 1e-6) & (times <= last + 1e-6)
    return times[keep], kind[keep], np.stack([left[keep], right[keep]])


def _frame_by(
    *, keys: dict[str, np.ndarray], values: dict[str, np.ndarray], by: list[str]
) -> pl.DataFrame:
    """Aggregate value columns by key columns, summing, ignoring NaN."""
    frame = pl.DataFrame({**keys, **values})
    sums = [pl.col(c).fill_nan(None).sum().alias(c) for c in values]
    return frame.group_by(by).agg(*sums)


def _months(hours: np.ndarray) -> np.ndarray:
    """Return the UTC month label ("YYYY-MM") of the day holding each end label."""
    day = np.floor((hours - 1e-6) / 24.0).astype(np.int64)
    dates = pl.Series(day * 86400 * 1_000_000).cast(pl.Datetime("us", "UTC")).dt.date().to_list()
    return np.array([f"{d.year:04d}-{d.month:02d}" for d in dates])


def _finite(arrays: list[np.ndarray]) -> np.ndarray:
    """Return where every array is finite: the common mask that every method is scored on."""
    mask = np.ones(len(arrays[0]), dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def score_chunk(
    *,
    series: truths.TruthSeries,
    group: str,
    regime: str,
    first: float,
    last: float,
    clear_sky_all: np.ndarray | None,
    clear_sky_hours: np.ndarray | None,
    margin_days: int,
    tables: Tables,
) -> None:
    """Score every method on the scored days (first, last] of one chunk, appending to `tables`.

    Every table is scored on a common mask: a sample, knot, window, or half-hour counts only where
    the truth and every method are finite, so every method is scored on the same rows. A CAMS
    series adds the "reliable" variant of every table, which drops each window holding an hour of
    reliability below `RELIABLE` (and each knot touching such a window).
    """
    step = REGIMES[regime]
    margin = margin_days * 24.0
    stamps = np.arange(first - margin, last + margin + 1e-6, step)
    grid = interp.grid_of(stamps=stamps)
    methods = methods_of(group)
    sample_positions = series.times - (
        series.resolution_hours / 2 if series.kind == "period" else 0.0
    )
    sample_in = (series.times > stamps[0] + 1e-6) & (series.times <= stamps[-1] + 1e-6)
    times = series.times[sample_in]
    positions = sample_positions[sample_in]
    scored = (times > first + 1e-6) & (times <= last + 1e-6)
    extra: dict[str, np.ndarray] = {}
    native = None
    clear = None
    daylight_windows = None
    if series.kind == "period":
        truth = series.values["value"]
        native = _native_period(series=series, grid=grid, values=truth)
        if np.isnan(native).all():
            return
        if group == "shortwave":
            if clear_sky_all is None or clear_sky_hours is None:
                msg = "shortwave needs the clear sky"
                raise ValueError(msg)
            index = np.searchsorted(clear_sky_hours, grid.ends - 1e-6)
            clear = clear_sky_all[index]
            frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
            daylight_windows = frame.window_clear_sky >= interp.DAYLIGHT_FLOOR_W_M2
        half_hours = _period_methods(group=group, grid=grid, native=native, clear_sky=clear)
        rebuilt = {
            m: _to_truth_resolution(series=series, grid=grid, half_hours=half_hours[m])[
                sample_in, 0
            ]
            for m in methods
        }
        truth_values = truth[sample_in]
    else:
        stamp_index = np.searchsorted(series.times, stamps - 1e-6)
        valid = (stamp_index < len(series.times)) & (
            np.abs(series.times[np.minimum(stamp_index, len(series.times) - 1)] - stamps) < 1e-6
        )
        stamp_values = {}
        for name, values in series.values.items():
            column = np.full(len(stamps), np.nan)
            column[valid] = values[stamp_index[valid]]
            stamp_values[name] = column
        rebuilt, extra = _instant_methods(
            stamps=stamps, stamp_values=stamp_values, query=times, group=group
        )
        if group == "dew_point":
            truth_values = series.values["dew_point"][sample_in]
        elif group in ("wind_10m", "wind_100m"):
            truth_values = np.hypot(series.values["u"][sample_in], series.values["v"][sample_in])
        else:
            truth_values = series.values["value"][sample_in]
        half_hours = {}
    day = np.floor((times - 1e-6) / 24.0).astype(np.int64)
    month = _months(times)
    base = {"truth": series.truth, "group": group, "site": series.site, "regime": regime}
    sample_finite = _finite([truth_values, *[rebuilt[m] for m in methods]])

    # The variants, at sample, window, knot, and half-hour level.
    knot_times, knot_kind, touching = _knots(grid=grid, first=first, last=last)
    window_of_sample = np.clip(
        np.searchsorted(grid.stamps, times - 1e-6) - 1, 0, len(grid.window_start) - 1
    )
    n_windows = len(grid.window_start)
    variants: dict[str, dict[str, np.ndarray]] = {
        "all": {
            "sample": np.ones(len(times), dtype=bool),
            "window": np.ones(n_windows, dtype=bool),
            "knot": np.ones(len(knot_times), dtype=bool),
            "half": np.ones(len(grid.ends), dtype=bool),
        }
    }
    if series.reliability is not None:
        reliability = series.reliability[sample_in]
        low = np.zeros(n_windows, dtype=bool)
        np.logical_or.at(low, window_of_sample, ~(reliability >= RELIABLE))
        variants["reliable"] = {
            "sample": ~low[window_of_sample],
            "window": ~low,
            "knot": ~low[touching[0]] & ~low[touching[1]],
            "half": ~low[grid.window_of],
        }

    def add(name: str, frame: pl.DataFrame, variant: str, method: str) -> None:
        tables.append(
            name,
            frame.with_columns(
                **{k: pl.lit(v) for k, v in base.items()},
                method=pl.lit(method),
                variant=pl.lit(variant),
            ),
        )

    # Knot terms, with the masks every variant shares.
    matrix = np.column_stack([truth_values, *[rebuilt[m] for m in methods]])
    terms = interp.knot_terms(values=matrix, positions=positions, knots=knot_times)
    knot_finite = np.ones(len(knot_times), dtype=bool)
    for term in (terms.change, terms.neighbour_change, terms.corner, terms.neighbour_corner):
        knot_finite &= np.isfinite(term).all(axis=1)
    knot_mask = knot_finite.copy()
    if daylight_windows is not None:
        knot_mask &= daylight_windows[touching[0]] & daylight_windows[touching[1]]
    if group == "precipitation" and native is not None:
        wet = np.nan_to_num(native, nan=0.0) >= WET_MM_PER_HOUR
        knot_mask &= wet[touching[0]] & wet[touching[1]]
    # The knot sets per space: "unit" (the variable's own unit; gated for every group but
    # shortwave), and for shortwave "clear_sky_index" (gated), on knots whose every stencil
    # sample has the sun at least `SUN_ELEVATION_FLOOR_DEG` high at its start and end.
    spaces: dict[str, tuple[interp.KnotTerms, np.ndarray]] = {"unit": (terms, knot_mask)}
    if group == "shortwave" and clear is not None:
        clear_res = _to_truth_resolution(series=series, grid=grid, half_hours=clear[:, None])[
            sample_in, 0
        ]
        half_width = series.resolution_hours / 2
        elevation = np.minimum(
            common.solar_elevation(
                hours=positions - half_width,
                latitude=series.latitude,
                longitude=series.longitude,
            ),
            common.solar_elevation(
                hours=positions + half_width,
                latitude=series.latitude,
                longitude=series.longitude,
            ),
        )
        sun_ok = (elevation >= interp.SUN_ELEVATION_FLOOR_DEG) & (clear_res > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            index_matrix = np.where(sun_ok[:, None], matrix / clear_res[:, None], np.nan)
        index_terms = interp.knot_terms(values=index_matrix, positions=positions, knots=knot_times)
        index_mask = interp.knot_stencil_all(ok=sun_ok, positions=positions, knots=knot_times)
        for term in (
            index_terms.change,
            index_terms.neighbour_change,
            index_terms.corner,
            index_terms.neighbour_corner,
        ):
            index_mask &= np.isfinite(term).all(axis=1)
        spaces["clear_sky_index"] = (index_terms, index_mask)
    knot_month = _months(knot_times)
    clock = np.round((knot_times % 24.0) * 60).astype(np.int64)
    d2 = np.full(matrix.shape, np.nan)
    d2[1:-1] = np.abs(matrix[2:] - 2 * matrix[1:-1] + matrix[:-2])
    d2_finite = np.isfinite(d2).all(axis=1)

    scored_windows = None
    window_month = None
    half_scored = (grid.ends > first + 1e-6) & (grid.ends <= last + 1e-6)
    half_month = _months(grid.ends)
    means: dict[str, np.ndarray] = {}
    if series.kind == "period" and native is not None:
        scored_windows = (
            (grid.window_end > first + 1e-6) & (grid.window_end <= last + 1e-6) & ~np.isnan(native)
        )
        if daylight_windows is not None:
            scored_windows &= daylight_windows
        if group == "precipitation":
            scored_windows &= native >= interp.DRY_MM_PER_HOUR
        window_month = _months(grid.window_end)
        # A window is scored only where every method gives every one of its half-hours: a NaN
        # half-hour from any method drops the window for all, so no mean is taken over a gap.
        any_gap = np.zeros(len(grid.window_end), dtype=bool)
        for method in methods:
            values = half_hours[method]
            means[method] = interp.window_means(
                grid=grid, half_hours=np.nan_to_num(values, nan=0.0)
            )[:, 0]
            gaps = interp.window_means(grid=grid, half_hours=np.isnan(values).astype(float))
            any_gap |= gaps[:, 0] > 0
        scored_windows &= ~any_gap & _finite([means[m] for m in methods])
        half_finite = _finite([half_hours[m][:, 0] for m in methods])
        in_window = ~np.isnan(native)[grid.window_of]

    limit = MAX_SHIFT_HOURS.get(group, DEFAULT_SHIFT_HOURS)
    steps = round(limit / series.resolution_hours)

    for variant, level in variants.items():
        # Errors per day.
        keep = scored & level["sample"] & sample_finite
        if keep.any():
            for method in methods:
                error = rebuilt[method] - truth_values
                add(
                    "errors",
                    _frame_by(
                        keys={"day": day[keep]},
                        values={
                            "sum_abs": np.abs(error[keep]),
                            "sum_sq": error[keep] ** 2,
                            "n": np.ones(int(keep.sum())),
                        },
                        by=["day"],
                    ),
                    variant,
                    method,
                )

        # Steps and corners at the knots, at the truth's resolution, in each space.
        for space, (space_terms, space_mask) in spaces.items():
            keep = space_mask & level["knot"]
            if not keep.any():
                continue
            for column, method in enumerate(["truth", *methods]):
                add(
                    "knots",
                    _frame_by(
                        keys={
                            "month": knot_month[keep],
                            "knot_kind": np.where(knot_kind[keep] == 0, "edge", "midpoint"),
                            "clock": clock[keep],
                        },
                        values={
                            "change": space_terms.change[keep, column],
                            "neighbour_change": space_terms.neighbour_change[keep, column],
                            "corner": space_terms.corner[keep, column],
                            "neighbour_corner": space_terms.neighbour_corner[keep, column],
                            "n": np.ones(int(keep.sum())),
                        },
                        by=["month", "knot_kind", "clock"],
                    ).with_columns(space=pl.lit(space)),
                    variant,
                    method,
                )

        # Window means.
        if scored_windows is not None and window_month is not None and native is not None:
            keep = scored_windows & level["window"]
            if keep.any():
                for method in methods:
                    difference = means[method] - native
                    add(
                        "windows",
                        _frame_by(
                            keys={"month": window_month[keep]},
                            values={
                                "sum_sq": difference[keep] ** 2,
                                "sum_native": native[keep],
                                "n": np.ones(int(keep.sum())),
                            },
                            by=["month"],
                        ),
                        variant,
                        method,
                    )

        # Roughness (the truth included), bounds, and leakage.
        keep_d2 = scored & d2_finite & level["sample"]
        for column, method in enumerate(["truth", *methods]):
            frame_d2 = _frame_by(
                keys={"month": month[keep_d2]},
                values={"sum_abs_d2": d2[keep_d2, column], "n_d2": np.ones(int(keep_d2.sum()))},
                by=["month"],
            )
            if method == "truth":
                add("bounds", frame_d2, variant, method)
                continue
            extras: dict[str, np.ndarray] = {}
            if series.kind == "period" and native is not None:
                values = half_hours[method][:, 0]
                mask = half_scored & in_window & half_finite & level["half"]
                extras["negative"] = (values < NEGATIVE_TOLERANCE).astype(float)
                extras["n_values"] = np.ones(len(values))
                if clear is not None and daylight_windows is not None:
                    day_half = (clear > 0) & daylight_windows[grid.window_of]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        extras["csi_high"] = (
                            day_half & (values / np.where(clear > 0, clear, 1.0) > CSI_HIGH)
                        ).astype(float)
                    extras["n_daylight"] = day_half.astype(float)
                if group == "precipitation":
                    dry = (native < interp.DRY_MM_PER_HOUR)[grid.window_of]
                    extras["n_dry"] = dry.astype(float)
                    extras["dry_rain"] = (dry & (values > interp.DRY_MM_PER_HOUR)).astype(float)
                bound_frame = _frame_by(
                    keys={"month": half_month[mask]},
                    values={k: v[mask] for k, v in extras.items()},
                    by=["month"],
                )
            else:
                values = rebuilt[method]
                mask = scored & sample_finite & level["sample"]
                extras["n_values"] = np.ones(len(values))
                if group == "dew_point":
                    extras["depression_negative"] = (extra[method] < NEGATIVE_TOLERANCE).astype(
                        float
                    )
                bound_frame = _frame_by(
                    keys={"month": month[mask]},
                    values={k: v[mask] for k, v in extras.items()},
                    by=["month"],
                )
            add(
                "bounds",
                bound_frame.join(frame_d2, on="month", how="full", coalesce=True),
                variant,
                method,
            )

        # Timing shift: `shift_minutes` is the shift applied to the rebuilt series (positive
        # moves it later), so a rebuilt series that runs late is best at a negative shift.
        for shift in range(-steps, steps + 1):
            moved: dict[str, np.ndarray] = {}
            for method in methods:
                values = rebuilt[method]
                moved[method] = np.full(len(values), np.nan)
                if shift >= 0:
                    moved[method][shift:] = values[: len(values) - shift]
                else:
                    moved[method][:shift] = values[-shift:]
            keep = scored & level["sample"] & _finite([truth_values, *moved.values()])
            if not keep.any():
                continue
            for method in methods:
                add(
                    "timing",
                    _frame_by(
                        keys={"month": month[keep]},
                        values={
                            "sum_abs": np.abs(moved[method][keep] - truth_values[keep]),
                            "n": np.ones(int(keep.sum())),
                        },
                        by=["month"],
                    ).with_columns(
                        shift_minutes=pl.lit(round(shift * series.resolution_hours * 60))
                    ),
                    variant,
                    method,
                )


def score_series(
    *,
    series: truths.TruthSeries,
    group: str,
    first_day: date,
    last_day: date,
    margin_days: int,
    tables: Tables,
) -> None:
    """Score one truth series in both regimes, chunk by chunk."""
    clear_all = clear_hours = None
    if group == "shortwave":
        start = (
            common.hours_at(common.EPOCH)
            + (first_day - date(1970, 1, 1)).days * 24.0
            - margin_days * 24.0
        )
        stop = (last_day - date(1970, 1, 1)).days * 24.0 + 24.0 + margin_days * 24.0 + 12.0
        clear_hours = np.arange(start + 0.5, stop + 1e-6, 0.5)
        clear_all = common.clear_sky(
            ends_hours=clear_hours, latitude=series.latitude, longitude=series.longitude
        )
    for regime in REGIMES:
        day = first_day + timedelta(days=1)
        # The first and last day of the span serve only as margin.
        end_day = last_day - timedelta(days=1)
        while day <= end_day:
            chunk_last = min(day + timedelta(days=CHUNK_DAYS - 1), end_day)
            first = (day - date(1970, 1, 1)).days * 24.0
            last = ((chunk_last - date(1970, 1, 1)).days + 1) * 24.0
            score_chunk(
                series=series,
                group=group,
                regime=regime,
                first=first,
                last=last,
                clear_sky_all=clear_all,
                clear_sky_hours=clear_hours,
                margin_days=margin_days,
                tables=tables,
            )
            day = chunk_last + timedelta(days=1)


def write_part(*, tables: Tables, folder: Path, site: str, stamp: str) -> None:
    """Write one series' summed tables to `folder/<site>/`, then its stamp file last."""
    target = folder / site
    target.mkdir(parents=True, exist_ok=True)
    (target / STAMP_FILE).unlink(missing_ok=True)
    for name, parts in tables.parts.items():
        if not parts:
            continue
        frame = pl.concat(parts, how="diagonal_relaxed")
        sums = [c for c in frame.columns if c not in TABLE_KEYS[name]]
        summed = frame.group_by(TABLE_KEYS[name]).agg(pl.col(sums).sum())
        summed.write_parquet(target / f"{name}.parquet")
    (target / STAMP_FILE).write_text(stamp)


def part_is_current(*, folder: Path, site: str, stamp: str) -> bool:
    """Return whether a series' part files exist and were written by the current code."""
    path = folder / site / STAMP_FILE
    return path.exists() and path.read_text() == stamp


def combine_parts(*, parts: Path, folder: Path, sites: list[str], stamp: str) -> None:
    """Combine the series' part files into the five tables, writing `errors` last."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("knots", "windows", "bounds", "timing", "errors"):
        paths = [
            parts / s / f"{name}.parquet" for s in sites if (parts / s / f"{name}.parquet").exists()
        ]
        if not paths:
            continue
        frame = pl.concat([pl.read_parquet(p) for p in paths], how="diagonal_relaxed")
        target = folder / f"{name}.parquet"
        frame.with_columns(code_stamp=pl.lit(stamp)).write_parquet(target.with_suffix(".tmp"))
        target.with_suffix(".tmp").rename(target)


def main() -> None:
    """Run Test 1 for one truth and one group; exit 3 if any series failed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", required=True, choices=list(truths.TRUTH_SPANS))
    parser.add_argument("--group", required=True, choices=truths.GROUPS)
    parser.add_argument("--first", type=date.fromisoformat)
    parser.add_argument("--last", type=date.fromisoformat)
    parser.add_argument("--sites", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--margin-days", type=int, default=MARGIN_DAYS)
    parser.add_argument(
        "--replace", action="store_true", help="replace final tables written by other code"
    )
    args = parser.parse_args()
    span_first, span_last = truths.TRUTH_SPANS[args.truth]
    first_day = args.first or span_first
    last_day = args.last or span_last
    out = common.scratch_or_data(smoke=args.smoke)
    if args.margin_days != MARGIN_DAYS:
        out = out / f"margin_{args.margin_days}"
    folder = out / "test1" / args.truth / args.group
    stamp = common.code_stamp()
    final = folder / "errors.parquet"
    if final.exists() and not args.replace:
        written = pl.read_parquet(final, columns=["code_stamp"])["code_stamp"].unique().to_list()
        if written != [stamp]:
            msg = (
                f"{final} was written by code stamp {written}, not {stamp}; pass --replace to "
                "rebuild it"
            )
            raise SystemExit(msg)
    parts = folder / "parts" / f"{first_day}_{last_day}"

    started = time.process_time()
    sarah_cache = (
        out / "truth" / f"sarah_{first_day}_{last_day}{'_smoke' if args.sites else ''}.parquet"
    )
    series_list = truths.truth_series(
        truth=args.truth,
        group=args.group,
        first_day=first_day,
        last_day=last_day,
        sites=args.sites,
        sarah_cache=sarah_cache,
    )
    failed = []
    skipped = 0
    for series in series_list:
        if part_is_current(folder=parts, site=series.site, stamp=stamp):
            skipped += 1
            continue
        tables = Tables(parts={name: [] for name in TABLE_KEYS})
        try:
            score_series(
                series=series,
                group=args.group,
                first_day=first_day,
                last_day=last_day,
                margin_days=args.margin_days,
                tables=tables,
            )
            write_part(tables=tables, folder=parts, site=series.site, stamp=stamp)
        except Exception as error:  # noqa: BLE001 - recorded, and the run exits non-zero below
            path = common.write_failure(folder=folder / "failures", name=series.site, error=error)
            print(f"series {series.site} failed: {error} (record {path})", flush=True)
            failed.append(series.site)
    print(
        f"test1 {args.truth} {args.group}: {len(series_list)} series ({skipped} already current, "
        f"{len(failed)} failed), {first_day} to {last_day}, "
        f"{time.process_time() - started:.1f} CPU s",
        flush=True,
    )
    if failed:
        sys.exit(FAILED_EXIT)
    combine_parts(parts=parts, folder=folder, sites=[s.site for s in series_list], stamp=stamp)


if __name__ == "__main__":
    main()
