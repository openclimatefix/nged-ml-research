# ruff: noqa: E501, PLR0915
"""Experiment 752: the 16 temperature-history columns (TH), built from one half-hourly series.

README. Every stage computes the 16 columns with `columns_from_series`, a pure function of a
half-hourly temperature series `h`, the climatology on the same half-hours, and the positions to
evaluate. Only the source of `h` differs between stages:

- **ERA5 rows (stage 1)**: `h` is ERA5 at every half-hour (`era5_grid_table`), before and after the
  pseudo-origin, as experiment 574's B1 columns are built in pre-training.
- **ENS rows (stages 2 and 3, scoring)**: for the run with origin `o` (00Z run plus 9 hours), `h` is
  the analysis proxy up to and including `o` and the run's own ensemble mean after `o`
  (`run_table`). The proxy at a half-hour `g` is the value, at lead `g - O_r`, of the freshest run
  whose origin `O_r` lies strictly before `g` (`proxy_history`). That is the previous run's first
  day (leads of about 9.5 to 33.5 hours) when the previous run exists. When a run is missing, the
  half-hours it would have supplied fall back to the next older run at its leads 49 to 96, so no
  day is skipped.

The 16 columns, in `TH_COLUMNS` order, with `h` in degrees C and `C` the frozen climatology:

1. `t_anom`: `h - C` at the valid time.
2. `t_anom_mean_24h`: the mean of `h - C` over the last 48 half-hours.
3. `t_mean_3d`: the mean over the last 144 half-hours.
4. `t_mean_7d`: the mean over the last 336 half-hours.
5. `hdd_3d`: the sum of `max(15.5 - h, 0)` over the last 144 half-hours, in degree-days (each
   half-hour is 1/48 of a day).
6. `hdd_7d`: the same sum over the last 336 half-hours.
7. `ewma_6h`: an exponentially weighted mean with a half-life of 6 hours, over the last 28 days
   (1,344 half-hours; weights `0.5 ** (age / half-life)`).
8. `ewma_1d`: the same mean with a half-life of 24 hours.
9. `ewma_3d`: the same mean with a half-life of 72 hours.
10. `ewma_7d`: the same mean with a half-life of 168 hours.
11. `t_min_72h`: the minimum over the last 144 half-hours.
12. `t_change_24h`: `h` minus `h` 48 half-hours earlier.
13. `t_mean_24h_change`: the 24-hour mean minus the 24-hour mean one day earlier.
14. `season_anom`: the mean of `h - C` from 00:00 local time on 1 September of the current heating
    season to the valid time.
15. `season_cold_days`: the number of completed local days since 1 September with a daily mean at or
    below 3 degrees C, capped at 30 (the valid time's own day is not complete, so the first cold day
    of a season reads 0).
16. `days_since_cold`: local days since the last such completed day, capped at 60.

A window that reaches before the start of the series uses the half-hours that exist. A missing
half-hour is skipped in a mean, a sum is taken over the half-hours that exist and scaled to the
window (`hdd` sums use the window's mean times its length), and a column with no data is NaN, which
the standardiser turns into 0.

The climatology `C` is the mean ERA5 2 m temperature by Primary, UTC calendar month, and UTC
half-hour of the day over 2019-09-01 to 2024-03-31. `build_climatology` writes it once to
`climatology.npz` with its sha256 and refuses to rebuild a different table.

PYTHONPATH: this module imports nothing from an earlier experiment.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR, study_dir_for

SLUG: Final = "00752-temperature-history-features-for-primary-demand-in-cold-snaps"
WORK_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
"""This experiment's private data folder."""

GRID_START: Final = datetime(2019, 9, 1, tzinfo=UTC)
GRID_END: Final = datetime(2026, 11, 20, 23, 30, tzinfo=UTC)
"""The experiment 677 grid: the last half-hour that any row can read."""
STEP_US: Final = 1_800_000_000
GRID_US: Final = int(GRID_START.timestamp() * 1_000_000)
N_GRID: Final = int((GRID_END - GRID_START) / timedelta(minutes=30)) + 1
STEPS_PER_DAY: Final = 48
RUN_STEPS: Final = 702
"""Half-hours of one run's summary after its origin (351 hours)."""
INIT_TO_ORIGIN_STEPS: Final = 18
"""A run starts at 00 UTC and its origin is 09:00 UTC, 18 half-hours later."""

CLIM_FIRST: Final = datetime(2019, 9, 1, tzinfo=UTC)
CLIM_LAST: Final = datetime(2024, 3, 31, 23, 30, tzinfo=UTC)
"""The climatology window: its last half-hour is on 2024-03-31."""

HEATING_BASE_C: Final = 15.5
COLD_DAY_C: Final = 3.0
SEASON_COLD_CAP: Final = 30
DAYS_SINCE_COLD_CAP: Final = 60
EWMA_WINDOW: Final = 28 * STEPS_PER_DAY
EWMA_HALF_LIVES_STEPS: Final = {"6h": 12, "1d": 48, "3d": 144, "7d": 336}
W_3D: Final = 3 * STEPS_PER_DAY
W_7D: Final = 7 * STEPS_PER_DAY
W_72H: Final = 3 * STEPS_PER_DAY
LOOKBACK_DAYS_MIN: Final = 62
"""Lookback needed beyond the season start: 28 days of windows and 60 days since a cold day, plus 2."""

TH_COLUMNS: Final[tuple[str, ...]] = (
    "t_anom",
    "t_anom_mean_24h",
    "t_mean_3d",
    "t_mean_7d",
    "hdd_3d",
    "hdd_7d",
    "ewma_6h",
    "ewma_1d",
    "ewma_3d",
    "ewma_7d",
    "t_min_72h",
    "t_change_24h",
    "t_mean_24h_change",
    "season_anom",
    "season_cold_days",
    "days_since_cold",
)
N_TH: Final = len(TH_COLUMNS)

ERA5_PATH: Final[Path] = (
    study_dir_for(study="stage1_pilot") / "demand" / "inputs" / "era5_features.parquet"
)
PRIMARIES_JSON: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00705-production-export-bundle-for-the-primaries-step-5-network"
    / "bundles"
    / "drop"
    / "2026-10"
    / "primaries.json"
)
BACKFILL_SUMMARY_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00707-ens-backfill-pretraining-gain-against-ens-history-length"
    / "work"
    / "backfill"
    / "ens_summary"
)
"""Experiment 707's back-filled run summaries, 2020-10-15 to 2024-03-31 (read only)."""
SIX_SIGNED: Final = ("D5", "D9", "D10", "D11", "D14", "D16")
EIGHT_MVA: Final = ("D2", "D3", "D4", "D8", "D12", "D19", "D21", "D22")


def main_summary_dir() -> Path:
    """Return experiment 607's `ens_summary` folder (matched by its id, as experiment 677's extension does)."""
    return next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work" / "ens_summary"


def primaries() -> pl.DataFrame:
    """Return the 16 Primaries of experiment 705's bundle: index, time series id, D label, group."""
    payload = json.loads(PRIMARIES_JSON.read_text())
    frame = pl.DataFrame(payload["primaries"]).select(
        "primary_index", "time_series_id", "d_label", "group"
    )
    return frame.sort("primary_index")


# --- the grid ---------------------------------------------------------------------------------


def grid_times() -> pl.Series:
    """Return the grid's UTC stamps."""
    return pl.datetime_range(
        GRID_START, GRID_END, interval="30m", time_zone="UTC", eager=True, time_unit="us"
    )


def grid_index_of(*, us: np.ndarray) -> np.ndarray:
    """Return the grid index of microsecond UTC stamps."""
    return ((np.asarray(us, dtype=np.int64) - GRID_US) // STEP_US).astype(np.int64)


class Calendar:
    """Per-grid-half-hour calendar arrays, built once: UTC month and half-hour, local date, season start."""

    def __init__(self) -> None:
        """Build the arrays for the whole grid."""
        t = grid_times()
        self.month: np.ndarray = t.dt.month().to_numpy().astype(np.int16)
        self.half_hour: np.ndarray = (
            (t.dt.hour() * 2 + t.dt.minute() // 30).to_numpy().astype(np.int16)
        )
        local = t.dt.convert_time_zone("Europe/London")
        self.day_code: np.ndarray = local.dt.date().cast(pl.Int32).to_numpy().astype(np.int64)
        """Days since 1970-01-01 of the Europe/London date of each stamp."""
        year, month = local.dt.year().to_numpy(), local.dt.month().to_numpy()
        season_year = np.where(month >= 9, year, year - 1)
        self.season_start_code: np.ndarray = np.array(
            [(date(int(y), 9, 1) - date(1970, 1, 1)).days for y in range(2018, 2030)],
            dtype=np.int64,
        )[season_year - 2018]
        """Days since the epoch of 1 September of each stamp's heating season."""
        first_of_day = np.r_[True, self.day_code[1:] != self.day_code[:-1]]
        starts = np.flatnonzero(first_of_day)
        self.first_idx_of_code: dict[int, int] = dict(
            zip(self.day_code[starts].tolist(), starts.tolist(), strict=True)
        )

    def season_start_idx(self, *, idx: np.ndarray) -> np.ndarray:
        """Return the grid index of local midnight on 1 September of each index's season (clipped to 0)."""
        codes = self.season_start_code[idx]
        lookup = np.array(
            [self.first_idx_of_code.get(int(c), 0) for c in np.unique(codes)], dtype=np.int64
        )
        return lookup[np.searchsorted(np.unique(codes), codes)]


_CALENDAR: Calendar | None = None


def calendar() -> Calendar:
    """Return the shared `Calendar`, built on first use."""
    global _CALENDAR  # noqa: PLW0603
    if _CALENDAR is None:
        _CALENDAR = Calendar()
    return _CALENDAR


# --- ERA5 and the climatology -----------------------------------------------------------------


def load_era5(*, ids: Sequence[int] | None = None) -> np.ndarray:
    """Return ERA5 2 m temperature on the grid, shape (16, grid), NaN where missing.

    Args:
        ids: Time series ids in Primary-index order; defaults to the 16 Primaries.

    Returns:
        A float64 array of shape (Primaries, `N_GRID`).
    """
    ids = list(ids) if ids is not None else primaries()["time_series_id"].to_list()
    frame = (
        pl.scan_parquet(ERA5_PATH)
        .filter(pl.col("time_series_id").is_in(ids))
        .select("time_series_id", "valid_time", "temperature_2m")
        .collect()
    )
    out = np.full((len(ids), N_GRID), np.nan)
    index = grid_index_of(us=frame["valid_time"].dt.epoch("us").to_numpy())
    position = {t: i for i, t in enumerate(ids)}
    row = np.array([position[t] for t in frame["time_series_id"].to_list()])
    inside = (index >= 0) & (index < N_GRID)
    out[row[inside], index[inside]] = frame["temperature_2m"].to_numpy()[inside]
    return out


def climatology_path() -> Path:
    """Return where the frozen climatology table is stored."""
    return WORK_DIR / "work" / "climatology.npz"


def build_climatology(*, era5: np.ndarray) -> tuple[np.ndarray, str]:
    """Return the climatology (Primaries, 12, 48) and its sha256, writing it once and refusing a change.

    Args:
        era5: ERA5 temperature on the grid, shape (Primaries, `N_GRID`).

    Returns:
        The table and its hex digest.

    Raises:
        ValueError: If a stored table exists and differs from the one this call would build.
    """
    cal = calendar()
    first = int((CLIM_FIRST - GRID_START) / timedelta(minutes=30))
    last = int((CLIM_LAST - GRID_START) / timedelta(minutes=30))
    assert last - first + 1 == (CLIM_LAST - CLIM_FIRST) // timedelta(minutes=30) + 1
    month, half = cal.month[first : last + 1] - 1, cal.half_hour[first : last + 1]
    cell = month.astype(np.int64) * STEPS_PER_DAY + half
    table = np.full((era5.shape[0], 12 * STEPS_PER_DAY), np.nan)
    for p in range(era5.shape[0]):
        h = era5[p, first : last + 1]
        ok = np.isfinite(h)
        total = np.bincount(cell[ok], weights=h[ok], minlength=12 * STEPS_PER_DAY)
        count = np.bincount(cell[ok], minlength=12 * STEPS_PER_DAY)
        table[p] = total / np.maximum(count, 1)
        table[p, count == 0] = np.nan
    table = table.reshape(era5.shape[0], 12, STEPS_PER_DAY)
    assert np.isfinite(table).all(), "a climatology cell has no ERA5 value"
    digest = hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest()
    path = climatology_path()
    if path.exists():
        stored = np.load(path)
        if str(stored["sha256"]) != digest:
            msg = f"the stored climatology differs from the rebuilt one: {path}"
            raise ValueError(msg)
        return stored["table"], digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, table=table, sha256=np.array(digest), window_last=np.array(str(CLIM_LAST)))
    tmp.rename(path)
    return table, digest


def load_climatology() -> np.ndarray:
    """Return the stored climatology table, shape (Primaries, 12, 48); raise if it has not been built."""
    stored = np.load(climatology_path())
    table = stored["table"]
    assert str(stored["window_last"]) == str(CLIM_LAST)
    assert hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest() == str(
        stored["sha256"]
    )
    return table


def climatology_on_grid(*, table: np.ndarray) -> np.ndarray:
    """Return `C` at every grid half-hour, shape (Primaries, `N_GRID`)."""
    cal = calendar()
    return table[:, cal.month - 1, cal.half_hour]


# --- the columns ------------------------------------------------------------------------------


def _prefix(*, a: np.ndarray) -> np.ndarray:
    """Return the zero-led cumulative sum."""
    return np.concatenate([[0.0], np.cumsum(a)])


def _windows(*, a: np.ndarray, n: int, p: np.ndarray) -> np.ndarray:
    """Return the n-step windows ending at each position, shape (len(p), n), padded with NaN in front."""
    padded = np.concatenate([np.full(n - 1, np.nan), a])
    view = np.lib.stride_tricks.sliding_window_view(padded, n)
    return view[p]


def columns_from_series(
    *,
    h: np.ndarray,
    c: np.ndarray,
    day_code: np.ndarray,
    season_start: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    """Return the 16 TH columns at positions `p` of a half-hourly series.

    Args:
        h: Temperature in degrees C on a contiguous run of half-hours; NaN where missing.
        c: The climatology on the same half-hours.
        day_code: The local date code (days since the epoch) of each half-hour.
        season_start: The position, in this series, of local midnight on 1 September of the
            season of each half-hour (negative or zero when it lies before the series).
        p: Positions to evaluate; each is a position in `h`.

    Returns:
        A float64 array of shape (len(p), 16) in `TH_COLUMNS` order, NaN where a column has no data.
    """
    p = np.asarray(p, dtype=np.int64)
    fin = np.isfinite(h)
    h0 = np.where(fin, h, 0.0)
    anom = h - c
    afin = np.isfinite(anom)
    a0 = np.where(afin, anom, 0.0)
    hdd = np.where(fin, np.maximum(HEATING_BASE_C - h, 0.0), 0.0)
    cs_h, cs_n = _prefix(a=h0), _prefix(a=fin.astype(np.float64))
    cs_a, cs_an = _prefix(a=a0), _prefix(a=afin.astype(np.float64))
    cs_d = _prefix(a=hdd)

    def tail(*, cs: np.ndarray, cn: np.ndarray, n: int, at: np.ndarray) -> np.ndarray:
        start = np.maximum(at + 1 - n, 0)
        total, count = cs[at + 1] - cs[start], cn[at + 1] - cn[start]
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    out = np.full((len(p), N_TH), np.nan)
    out[:, 0] = anom[p]
    out[:, 1] = tail(cs=cs_a, cn=cs_an, n=STEPS_PER_DAY, at=p)
    out[:, 2] = tail(cs=cs_h, cn=cs_n, n=W_3D, at=p)
    out[:, 3] = tail(cs=cs_h, cn=cs_n, n=W_7D, at=p)
    for col, n in ((4, W_3D), (5, W_7D)):
        start = np.maximum(p + 1 - n, 0)
        count = cs_n[p + 1] - cs_n[start]
        out[:, col] = np.where(
            count > 0,
            (cs_d[p + 1] - cs_d[start]) / np.maximum(count, 1) * n / STEPS_PER_DAY,
            np.nan,
        )
    weights = {
        k: 0.5 ** (np.arange(EWMA_WINDOW - 1, -1, -1) / hl)
        for k, hl in EWMA_HALF_LIVES_STEPS.items()
    }
    chunk = 2048
    for a in range(0, len(p), chunk):
        sel = p[a : a + chunk]
        win = _windows(a=h, n=EWMA_WINDOW, p=sel)
        ok = np.isfinite(win)
        win0 = np.where(ok, win, 0.0)
        for j, k in enumerate(("6h", "1d", "3d", "7d")):
            num = (win0 * weights[k]).sum(axis=1)
            den = (ok * weights[k]).sum(axis=1)
            out[a : a + chunk, 6 + j] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        win72 = win[:, EWMA_WINDOW - W_72H :]
        ok72 = np.isfinite(win72)
        low = np.where(ok72, win72, np.inf).min(axis=1)
        out[a : a + chunk, 10] = np.where(ok72.any(axis=1), low, np.nan)
    prev = p - STEPS_PER_DAY
    inside = prev >= 0
    safe = np.where(inside, prev, 0)
    out[:, 11] = np.where(inside, h[p] - h[safe], np.nan)
    mean24 = tail(cs=cs_h, cn=cs_n, n=STEPS_PER_DAY, at=p)
    mean24_prev = tail(cs=cs_h, cn=cs_n, n=STEPS_PER_DAY, at=safe)
    out[:, 12] = np.where(inside, mean24 - mean24_prev, np.nan)
    ss = np.maximum(season_start[p], 0)
    count = cs_an[p + 1] - cs_an[ss]
    out[:, 13] = np.where(count > 0, (cs_a[p + 1] - cs_a[ss]) / np.maximum(count, 1), np.nan)
    # daily means over the local days of the series, for the two cold-day columns
    uniq, inv = np.unique(day_code, return_inverse=True)
    day_sum = np.bincount(inv, weights=h0, minlength=len(uniq))
    day_n = np.bincount(inv, weights=fin.astype(np.float64), minlength=len(uniq))
    cold = (day_n > 0) & (day_sum / np.maximum(day_n, 1) <= COLD_DAY_C)
    cum_cold = np.concatenate([[0], np.cumsum(cold)])
    last_cold = np.maximum.accumulate(np.where(cold, np.arange(len(uniq)), -1))
    dp = inv[p]
    season_code = day_code[np.minimum(np.maximum(ss, 0), len(day_code) - 1)]
    first_day = np.searchsorted(uniq, season_code)
    first_day = np.minimum(first_day, dp)
    out[:, 14] = np.minimum(cum_cold[dp] - cum_cold[first_day], SEASON_COLD_CAP)
    j = np.where(dp >= 1, last_cold[np.maximum(dp - 1, 0)], -1)
    since = np.where(j >= 0, day_code[p] - uniq[np.maximum(j, 0)], DAYS_SINCE_COLD_CAP)
    out[:, 15] = np.minimum(since, DAYS_SINCE_COLD_CAP)
    return out


def era5_grid_table(*, era5: np.ndarray, clim: np.ndarray) -> np.ndarray:
    """Return the stage-1 columns at every grid half-hour, shape (Primaries, `N_GRID`, 16) float32.

    Args:
        era5: ERA5 temperature on the grid, shape (Primaries, `N_GRID`).
        clim: The climatology on the grid, shape (Primaries, `N_GRID`).

    Returns:
        The columns, from `columns_from_series` applied to the whole grid for each Primary.
    """
    cal = calendar()
    idx = np.arange(N_GRID)
    ss = cal.season_start_idx(idx=idx)
    out = np.empty((era5.shape[0], N_GRID, N_TH), dtype=np.float32)
    for k in range(era5.shape[0]):
        out[k] = columns_from_series(
            h=era5[k], c=clim[k], day_code=cal.day_code, season_start=ss, p=idx
        ).astype(np.float32)
    return out


# --- ENS runs ---------------------------------------------------------------------------------


def run_files() -> list[tuple[datetime, Path]]:
    """Return every run summary file, oldest first: (00Z initialisation time, path)."""
    files: dict[datetime, Path] = {}
    for folder in (BACKFILL_SUMMARY_DIR, main_summary_dir()):
        for path in sorted(folder.glob("init=*.parquet")):
            day = datetime.strptime(path.stem.removeprefix("init="), "%Y-%m-%d").replace(tzinfo=UTC)
            files[day] = path
    return sorted(files.items())


def read_runs(
    *, ids: Sequence[int], files: list[tuple[datetime, Path]] | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return the runs' origin indices and ensemble-mean temperature.

    Args:
        ids: Time series ids in Primary-index order.
        files: The run files to read; defaults to every file.

    Returns:
        The origin grid index of each run, the temperature array of shape (runs, Primaries,
        `RUN_STEPS`) where step `s` is the half-hour `s + 1` after the origin, and counts of
        problems (rows outside the grid, runs with a missing Primary).
    """
    files = files if files is not None else run_files()
    origins = np.array(
        [
            grid_index_of(us=np.array([int(day.timestamp() * 1e6)]))[0] + INIT_TO_ORIGIN_STEPS
            for day, _ in files
        ],
        dtype=np.int64,
    )
    temp = np.full((len(files), len(ids), RUN_STEPS), np.nan, dtype=np.float32)
    position = {t: i for i, t in enumerate(ids)}
    problems = {"rows_outside": 0, "runs_missing_a_primary": 0}
    for r, (_, path) in enumerate(files):
        frame = pl.read_parquet(
            path, columns=["time_series_id", "valid_time", "mean_temperature_2m"]
        )
        step = grid_index_of(us=frame["valid_time"].dt.epoch("us").to_numpy()) - origins[r] - 1
        row = np.array([position.get(t, -1) for t in frame["time_series_id"].to_list()])
        ok = (step >= 0) & (step < RUN_STEPS) & (row >= 0)
        problems["rows_outside"] += int((~ok).sum())
        temp[r, row[ok], step[ok]] = frame["mean_temperature_2m"].to_numpy()[ok]
        if not np.isfinite(temp[r]).any(axis=1).all():
            problems["runs_missing_a_primary"] += 1
    return origins, temp, problems


def proxy_history(*, origins: np.ndarray, temp: np.ndarray, until: int | None = None) -> np.ndarray:
    """Return the analysis proxy on the grid, shape (Primaries, `N_GRID`), NaN where no run covers.

    The proxy at half-hour `g` is the value, at lead `g - origin`, of the run with the greatest
    origin strictly before `g`. A run whose origin is after `until` is ignored.

    Args:
        origins: Each run's origin grid index, ascending.
        temp: The runs' temperature, shape (runs, Primaries, `RUN_STEPS`).
        until: If given, only runs with an origin at or before this grid index are used.

    Returns:
        The proxy series for every Primary.
    """
    if until is not None:
        keep = origins <= until
        origins, temp = origins[keep], temp[keep]
    out = np.full((temp.shape[1], N_GRID), np.nan)
    if not len(origins):
        return out
    g = np.arange(N_GRID)
    r = np.searchsorted(origins, g, side="left") - 1  # greatest origin strictly before g
    step = g - np.where(r >= 0, origins[np.maximum(r, 0)], 0) - 1
    ok = (r >= 0) & (step < RUN_STEPS)
    out[:, g[ok]] = temp[r[ok], :, step[ok]].T
    return out


def run_columns(
    *, run: int, origins: np.ndarray, temp: np.ndarray, proxy: np.ndarray, clim: np.ndarray, k: int
) -> np.ndarray:
    """Return the 16 columns of one run for Primary `k`, shape (`RUN_STEPS`, 16) float64.

    The series is `proxy` up to and including the origin and the run's own forecast after it.

    Args:
        run: The run's index in `origins`.
        origins: Each run's origin grid index.
        temp: The runs' temperature, shape (runs, Primaries, `RUN_STEPS`).
        proxy: The analysis proxy on the grid, from `proxy_history`.
        clim: The climatology on the grid.
        k: The Primary's index.

    Returns:
        The columns at each of the run's `RUN_STEPS` valid times.
    """
    cal = calendar()
    o = int(origins[run])
    season = int(cal.season_start_idx(idx=np.array([o]))[0])
    lo = max(min(season, o - LOOKBACK_DAYS_MIN * STEPS_PER_DAY), 0)
    hi = o + RUN_STEPS + 1
    h = np.full(hi - lo, np.nan)
    h[: o + 1 - lo] = proxy[k, lo : o + 1]
    h[o + 1 - lo :] = temp[run, k]
    idx = np.arange(lo, hi)
    ss = cal.season_start_idx(idx=idx) - lo
    p = np.arange(o + 1 - lo, hi - lo)
    return columns_from_series(
        h=h, c=clim[k, lo:hi], day_code=cal.day_code[lo:hi], season_start=ss, p=p
    )


def run_table(
    *, origins: np.ndarray, temp: np.ndarray, clim: np.ndarray, only: Sequence[int] | None = None
) -> np.ndarray:
    """Return the columns of every run and Primary, shape (runs, Primaries, `RUN_STEPS`, 16) float32.

    Args:
        origins: Each run's origin grid index.
        temp: The runs' temperature, shape (runs, Primaries, `RUN_STEPS`).
        clim: The climatology on the grid, shape (Primaries, `N_GRID`).
        only: Run indices to build; the other runs stay NaN.

    Returns:
        The table (about 1.5 GB for all 2,200 runs).
    """
    proxy = proxy_history(origins=origins, temp=temp)
    out = np.full((len(origins), temp.shape[1], RUN_STEPS, N_TH), np.nan, dtype=np.float32)
    for r in only if only is not None else range(len(origins)):
        for k in range(temp.shape[1]):
            out[r, k] = run_columns(
                run=r, origins=origins, temp=temp, proxy=proxy, clim=clim, k=k
            ).astype(np.float32)
    return out


def table_dir() -> Path:
    """Return the folder of the stored feature tables."""
    return WORK_DIR / "work" / "features"


# --- the placebo's donor days -----------------------------------------------------------------


PLACEBO_SEED: Final = 752
PLACEBO_MIN_GAP_DAYS: Final = 14


def season_year_of(*, code: np.ndarray) -> np.ndarray:
    """Return the heating-season year (September to August) of local date codes."""
    days = np.asarray(code, dtype=np.int64).astype("datetime64[D]")
    year = days.astype("datetime64[Y]").astype(int) + 1970
    month = days.astype("datetime64[M]").astype(int) % 12 + 1
    return np.where(month >= 9, year, year - 1)


def month_of(*, code: np.ndarray) -> np.ndarray:
    """Return the calendar month (1 to 12) of local date codes."""
    return (
        np.asarray(code, dtype=np.int64).astype("datetime64[D]").astype("datetime64[M]").astype(int)
        % 12
        + 1
    )


def donor_shifts(*, codes: np.ndarray, allowed: np.ndarray, attempt: int = 0) -> np.ndarray:
    """Return, for each local day code, the whole-day shift to its donor day (NaN where none exists).

    Each day takes a donor from the same calendar month in a different heating season, or, where
    no such day is allowed, from the same calendar month at least 14 days away. The draw is seeded
    by `PLACEBO_SEED`, the attempt, and the day, so it does not depend on the order of the days.

    Args:
        codes: Local date codes to assign donors for.
        allowed: Local date codes that may serve as donors (for example, days before the refit
            that have data).
        attempt: A retry counter; a larger value draws a different donor.

    Returns:
        A float array of shifts in days (donor code minus own code).
    """
    allowed = np.unique(np.asarray(allowed, dtype=np.int64))
    a_month, a_season = month_of(code=allowed), season_year_of(code=allowed)
    out = np.full(len(codes), np.nan)
    for i, code in enumerate(np.asarray(codes, dtype=np.int64)):
        month, season = (
            int(month_of(code=np.array([code]))[0]),
            int(season_year_of(code=np.array([code]))[0]),
        )
        same = a_month == month
        pool = allowed[same & (a_season != season)]
        if not len(pool):
            pool = allowed[same & (np.abs(allowed - code) >= PLACEBO_MIN_GAP_DAYS)]
        if not len(pool):
            continue
        rng = np.random.default_rng([PLACEBO_SEED, attempt, int(code)])
        out[i] = int(pool[rng.integers(len(pool))]) - int(code)
    return out
