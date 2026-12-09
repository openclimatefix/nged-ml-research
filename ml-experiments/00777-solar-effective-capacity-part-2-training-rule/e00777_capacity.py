# ruff: noqa: E402
"""Arm F's capacity estimator: saturation thresholds, update days, causal levels, and its gates.

The estimator reads each farm's cleaned power (`studies.power.scan_power`) and experiment 744's
15-minute CAMS irradiance, averaged to the half-hours that end at each power stamp. Days are UTC
calendar days of each half-hour's midpoint, and the sun's elevation is taken at the midpoint.

- **Clear-day test (one test for the whole history).** Day d is clear when its CAMS clear-sky index,
  CAMS global over CAMS clear-sky irradiance summed over the half-hours with the sun at least 10
  degrees up, is at least 0.75.
- **Saturation threshold.** For a window of 730 days ending at an exclusive end, the half-hours
  with power present, a half-hourly CAMS clear-sky index of at least 0.9, and the sun at least 20
  degrees up are binned by CAMS global irradiance G (25 W/m2 wide from 100 W/m2, bins of at least
  30 half-hours kept). The 0.9 quantile of power over a divisor is taken in each bin, and the
  hinge p = min(a G, P) is fitted by least squares with the knee on a 5 W/m2 grid; G_sat = P / a.
  The farm saturates when at least 3 kept bins lie at or above 1.15 G_sat and a straight line
  through those bins has a slope below 10% of a. A refit r's window ends at r minus 3 days and its
  divisor is `capacity_before`; the known-answer threshold's window ends at 2023-01-01 and its
  divisor is the window's own 99.9th percentile (G_sat and the saturation test do not depend on
  the divisor).
- **Update days.** A clear day with at least 4 half-hours that have power above 0 and CAMS G at or
  above 1.15 G_sat. Its observation z_d is the log of the median power in MW over those
  half-hours.
- **Causal level.** `e00618_common.fit_levels` on the update days with date at most the origin's
  date minus 3 days; m(O) is the last segment's mean, n its update-day count, sigma the noise of
  `fit_levels`. With fewer than 10 update days the origin takes the fallback.
- **Intervals.** Level: exp(m +- 1.645 sqrt((k sigma)^2 / n + drift^2)); predictive:
  exp(m +- 1.645 s(O)), s(O)^2 = (k sigma)^2 / n + sigma^2 + drift^2; drift = 0.033 times the
  years from the last update day to the origin's date.
- **Anchor.** m_ref(r) comes from the fit that serves refit r's first origin (update days up to
  r minus 3 days, refit r's threshold): the last segment's level if one segment spans every update
  day in the 730 days before r, else the level of the segment whose date range holds the most of
  the cleaned half-hours in [r - 730 d, r - 3 d) at or above `capacity_before` (a day between two
  segments belongs to the earlier segment, a tie goes to the later segment). The location of a row
  with origin O served by refit r is mu = m(O) - m_ref(r).
- **Fallback.** mu = 0 and a spread of `FALLBACK_SPREAD` at an inactive farm, at a refit whose
  730-day window holds fewer than 10 update days, and at an origin with fewer than 10 update days.

Stages, each behind its review marker:

- `saturation` (phase `saturation`): the thresholds of every refit and the known-answer threshold
  to `capacity/saturation.parquet`, the update days to `capacity/update_days.parquet`, and the
  update-day counts per farm, month, and threshold printed. The outputs' stamp hashes the CAMS
  file and the PV site list; the cleaned power store's Delta version is recorded in the stamp's
  sidecar for information only.
- `gates` (phase `known_answer`, after `e00777_capacity_known_answer.py`): bar 5 (out-of-sample
  predictive coverage at the active farms), the anchor gate, and the activity gate, written with
  bars 1 to 4 to `capacity/gates.json`, which decides whether arm F fits.
- `estimates` (phase `estimates`): every refit's location and spread at every origin date from
  the first ENS run to the end of the refit's quarter, to `capacity/rows/refit=<date>.parquet`,
  with the origin rule asserted row by row and the threshold and anchor's reads asserted per refit.
- `deliverable` (phase `deliverable`, after scoring): `capacity/estimates.parquet` and
  `capacity/now.parquet`, the daily capacity distribution of each farm for NGED from 2019-09-01 to
  the end of the update days (the CAMS file plus the origin rule's 3 days). Every saturating farm
  is estimated, active or not; days before 2025-11-01 take refit 1's threshold and anchor.
- `selftest`: synthetic known answers of the hinge fit, the update-day rule, the anchor, and the
  origin assert, on the CPU, reading no real data.

```bash
export DATA_PATH_INTERNAL="<the internal data folder>"
export PYTHONPATH="<the 618, 666, 742, 745, and 777 folders>"
OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_capacity.py \
        --stage saturation|gates|estimates|deliverable|selftest [--smoke]
```
"""

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import deltalake
import e00618_common as e618
import e00745_common as e745_paths
import e00777_common as paths
import numpy as np
import polars as pl
from studies.power import CLEANED_POWER_DELTA_URI, scan_power
from studies.pv_dataset import pv_sites
from studies.solar import zenith

e745_paths.require_attributes(
    required={e618: ("fit_levels", "sigma_from_differences", "segment_halfwidth", "Z90")}
)

type StageType = Literal["saturation", "gates", "estimates", "deliverable", "selftest"]

CLEAR_DAY_INDEX: Final[float] = 0.75
CLEAR_DAY_ELEVATION_DEG: Final[float] = 10.0
SATURATION_INDEX: Final[float] = 0.9
SATURATION_ELEVATION_DEG: Final[float] = 20.0
BIN_START_W_M2: Final[float] = 100.0
BIN_WIDTH_W_M2: Final[float] = 25.0
MIN_BIN_HALF_HOURS: Final[int] = 30
BIN_QUANTILE: Final[float] = 0.9
KNEE_STEP_W_M2: Final[float] = 5.0
COMFORT_FACTOR: Final[float] = 1.15
"""An update day needs irradiance at or above this many times G_sat."""
MIN_PLATEAU_BINS: Final[int] = 3
MAX_PLATEAU_SLOPE_SHARE: Final[float] = 0.1
MIN_UPDATE_HALF_HOURS: Final[int] = 4
MIN_UPDATE_DAYS: Final[int] = 10
"""Fewer update days than this (in the farm's history, or in a refit's 730-day window) give the
fallback."""
WINDOW_DAYS: Final[int] = 730
ORIGIN_GAP_DAYS: Final[int] = 3
"""Arm F at origin O reads update days at most O's date minus this many days."""
DRIFT_PER_YEAR: Final[float] = 0.033
ANCHOR_Z: Final[float] = 2.33
ANCHOR_POOLED_MAX: Final[float] = 0.01
ANCHOR_FARM_MAX: Final[float] = 0.05
ACTIVE_FARMS_MIN: Final[int] = 3
ACTIVE_ROW_SHARE_MIN: Final[float] = 0.20
BAR5_RANGE: Final[tuple[float, float]] = (0.80, 0.97)
KNOWN_ANSWER_WINDOW_END: Final[datetime] = datetime(2023, 1, 1, tzinfo=UTC)
"""The known-answer threshold reads the 730 days ending at 2022-12-31, wholly in the tuning part."""
ENS_START: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
CAMS_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
"""The exclusive end of experiment 744's CAMS file; no scored row reads past it."""
KNOWN_ANSWER_VERSION: Final[str] = "known_answer"
SUMMARY_PATH: Final[Path] = paths.CAPACITY_DIR / "known_answer_summary.json"
"""Written by `e00777_capacity_known_answer.py`: the penalty, k, bars 1 to 4, and active farms."""
GATES_PATH: Final[Path] = paths.CAPACITY_DIR / "gates.json"
SATURATION_PATH: Final[Path] = paths.CAPACITY_DIR / "saturation.parquet"
UPDATE_DAYS_PATH: Final[Path] = paths.CAPACITY_DIR / "update_days.parquet"
ROWS_DIR: Final[Path] = paths.CAPACITY_DIR / "rows"
ESTIMATES_PATH: Final[Path] = paths.CAPACITY_DIR / "estimates.parquet"
DELIVERABLE_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
"""The first day of the deliverable's daily capacity distribution."""
NOW_PATH: Final[Path] = paths.CAPACITY_DIR / "now.parquet"
STAGE_SCRIPTS: Final[tuple[Path, ...]] = (
    paths.CODE_DIR / "e00777_capacity.py",
    paths.CODE_DIR / "e00777_capacity_known_answer.py",
    paths.CODE_DIR / "e00777_common.py",
    Path(e618.__file__),
)


def rows_path(*, refit: datetime) -> Path:
    """Return arm F's per-origin location and spread table of one refit."""
    return ROWS_DIR / f"refit={refit:%Y-%m-%d}.parquet"


def stage_stamp(*, stage: str, smoke: bool, inputs: list[Path], extra: str = "") -> str:
    """Return the stamp of one stage's outputs: this folder's code, the options, and the inputs."""
    digest = paths.inputs_digest(files=inputs)
    return e745_paths.code_stamp(
        scripts=STAGE_SCRIPTS, options=f"stage={stage} smoke={smoke} inputs={digest} {extra}"
    )


def sites_token() -> str:
    """Return the SHA-256 of the PV site list, a fixed file, for the saturation stamp."""
    return f"sites={hashlib.sha256(pv_sites().write_csv().encode()).hexdigest()}"


def power_version() -> int:
    """Return the cleaned power store's Delta version, recorded beside the stamp, not in it.

    The store gets a commit every 6 to 12 hours, so a version in the stamp would refuse a rerun.
    """
    return deltalake.DeltaTable(str(CLEANED_POWER_DELTA_URI)).version()


def claimed(*, outputs: list[Path], stamp: str) -> bool:
    """Return True when a stage must write its outputs; print a line when they exist already."""
    if paths.claim_outputs(outputs=outputs, stamp=stamp):
        return True
    print(f"{[p.name for p in outputs]} exist with this stamp; the stage is skipped", flush=True)
    return False


def refit_version(refit: datetime) -> str:
    """Return the threshold version name of a refit."""
    return f"{refit:%Y-%m-%d}"


def run_refits(*, smoke: bool) -> list[datetime]:
    """Return the refits of the run: the smoke refit alone, or refits 1 to 3."""
    return [paths.SMOKE_REFIT] if smoke else list(paths.REFITS)


def half_hourly_cams(*, sites: Sequence[str], end: datetime) -> pl.DataFrame:
    """Return each farm's CAMS irradiance averaged to half-hours ending at `time`.

    The 15-minute rows end at `time`; the half-hour ending at T is the mean of the rows ending at
    T - 15 min and T, kept only when both are present.

    Args:
        sites: The farms' site names.
        end: The last time to include.

    Returns:
        `site`, `time`, `ghi`, and `clear_sky` in W/m2.
    """
    return (
        pl.scan_parquet(paths.CAMS_PATH)
        .filter(pl.col("site").is_in(list(sites)) & (pl.col("time") <= end))
        .with_columns(
            half_hour=(pl.col("time") - pl.duration(microseconds=1)).dt.truncate("30m")
            + pl.duration(minutes=30)
        )
        .group_by("site", "half_hour")
        .agg(
            n=pl.len(),
            ghi=pl.col("ghi_w_m2").mean(),
            clear_sky=pl.col("clear_sky_ghi_w_m2").mean(),
        )
        .filter((pl.col("n") == 2) & (pl.col("half_hour") <= end))
        .select("site", time="half_hour", ghi="ghi", clear_sky="clear_sky")
        .sort("site", "time")
        .collect()
    )


def farm_frame(*, sites: pl.DataFrame, end: datetime) -> pl.DataFrame:
    """Return every farm's half-hours: CAMS, sun elevation at the midpoint, and power in MW.

    Args:
        sites: `pv_sites()` rows.
        end: The inclusive end of the half-hour stamps read.

    Returns:
        `site`, `time`, `day` (the UTC date of the midpoint), `ghi`, `clear_sky`, `elevation`, and
        `power` (MW, null where the cleaned record has none).
    """
    cams = half_hourly_cams(sites=sites["site"].to_list(), end=end)
    power = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(sites["time_series_id"].to_list())
            & (pl.col("time") <= end)
        )
        .select("time_series_id", "time", "power")
        .collect()
        .join(sites.select("time_series_id", "site"), on="time_series_id")
        .drop("time_series_id")
    )
    pieces = []
    for row in sites.iter_rows(named=True):
        farm = cams.filter(pl.col("site") == row["site"])
        middle = farm["time"].dt.offset_by("-15m")
        angle = zenith(stamps=middle, latitude=row["latitude"], longitude=row["longitude"])
        pieces.append(
            farm.with_columns(elevation=pl.Series(90.0 - np.asarray(angle)), day=middle.dt.date())
        )
    return (
        pl.concat(pieces)
        .join(power, on=["site", "time"], how="left")
        .with_columns(pl.col("power").cast(pl.Float64))
        .sort("site", "time")
    )


def daily_clear(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return each farm-day's CAMS clear-sky index and whether the day is clear."""
    return (
        frame.filter(pl.col("elevation") >= CLEAR_DAY_ELEVATION_DEG)
        .group_by("site", "day")
        .agg(ghi=pl.col("ghi").sum(), clear=pl.col("clear_sky").sum())
        .with_columns(
            k_index=pl.when(pl.col("clear") > 0).then(pl.col("ghi") / pl.col("clear")),
        )
        .with_columns(clear_day=pl.col("k_index").fill_null(0.0) >= CLEAR_DAY_INDEX)
        .select("site", "day", "k_index", "clear_day")
        .sort("site", "day")
    )


@dataclass(frozen=True)
class Threshold:
    """One farm's saturation fit for one window."""

    site: str
    version: str
    window_start: datetime
    window_end: datetime
    divisor_mw: float
    g_sat: float
    height: float
    slope: float
    saturates: bool
    plateau_bins: int
    plateau_slope: float
    bins: list[tuple[float, float, int]]
    latest_read: datetime | None


def hinge_fit(*, g: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
    """Return the knee G_sat, the slope a, and the height P of p = min(a G, P) by least squares.

    The knee is searched on a 5 W/m2 grid from the lowest to the highest bin centre; for a knee K
    the model is a min(G, K), linear in a.
    """
    knees = np.arange(g.min(), g.max() + KNEE_STEP_W_M2 / 2, KNEE_STEP_W_M2)
    best = (np.inf, float(knees[-1]), 0.0)
    for knee in knees:
        m = np.minimum(g, knee)
        a = float((q * m).sum() / (m * m).sum())
        sse = float(((q - a * m) ** 2).sum())
        if sse < best[0]:
            best = (sse, float(knee), a)
    _, knee, a = best
    return knee, a, a * knee


def saturation_fit(
    *,
    farm: pl.DataFrame,
    site: str,
    version: str,
    window_start: datetime,
    window_end: datetime,
    divisor_mw: float,
) -> Threshold:
    """Return one farm's saturation threshold from the half-hours in [window_start, window_end).

    Args:
        farm: One farm's rows of `farm_frame`.
        site: The farm's private label.
        version: The threshold's name (a refit date or `known_answer`).
        window_start: The window's first instant.
        window_end: The window's exclusive end.
        divisor_mw: The divisor of power in each bin (it changes neither G_sat nor the test).

    Returns:
        The threshold, with the kept bins.
    """
    rows = farm.filter(
        (pl.col("time") >= window_start)
        & (pl.col("time") < window_end)
        & pl.col("power").is_not_null()
        & (pl.col("clear_sky") > 0)
        & (pl.col("ghi") / pl.col("clear_sky") >= SATURATION_INDEX)
        & (pl.col("elevation") >= SATURATION_ELEVATION_DEG)
        & (pl.col("ghi") >= BIN_START_W_M2)
    )
    latest: datetime | None = rows.select(pl.col("time").max()).item()
    binned = (
        rows.with_columns(
            bin=((pl.col("ghi") - BIN_START_W_M2) // BIN_WIDTH_W_M2).cast(pl.Int32),
            ratio=pl.col("power") / divisor_mw,
        )
        .group_by("bin")
        .agg(n=pl.len(), q=pl.col("ratio").quantile(BIN_QUANTILE, interpolation="linear"))
        .filter(pl.col("n") >= MIN_BIN_HALF_HOURS)
        .sort("bin")
    )
    g = BIN_START_W_M2 + BIN_WIDTH_W_M2 * (binned["bin"].to_numpy() + 0.5)
    q = binned["q"].to_numpy().astype(np.float64)
    n = binned["n"].to_numpy()
    bins = [(float(a), float(b), int(c)) for a, b, c in zip(g, q, n, strict=True)]
    if len(g) < 2:
        return Threshold(
            site=site,
            version=version,
            window_start=window_start,
            window_end=window_end,
            divisor_mw=divisor_mw,
            g_sat=float("nan"),
            height=float("nan"),
            slope=float("nan"),
            saturates=False,
            plateau_bins=0,
            plateau_slope=float("nan"),
            bins=bins,
            latest_read=latest,
        )
    knee, a, height = hinge_fit(g=g, q=q)
    above = g >= COMFORT_FACTOR * knee
    plateau_slope = float("nan")
    saturates = False
    if above.sum() >= MIN_PLATEAU_BINS:
        plateau_slope = float(np.polyfit(g[above], q[above], deg=1)[0])
        saturates = plateau_slope < MAX_PLATEAU_SLOPE_SHARE * a
    return Threshold(
        site=site,
        version=version,
        window_start=window_start,
        window_end=window_end,
        divisor_mw=divisor_mw,
        g_sat=knee,
        height=height,
        slope=a,
        saturates=bool(saturates),
        plateau_bins=int(above.sum()),
        plateau_slope=plateau_slope,
        bins=bins,
        latest_read=latest,
    )


def update_days(
    *, farm: pl.DataFrame, clear: pl.DataFrame, g_sat: float, last_day: date | None = None
) -> pl.DataFrame:
    """Return one farm's days with the clear-day test, the count above 1.15 G_sat, and z_d.

    Args:
        farm: One farm's rows of `farm_frame`.
        clear: The same farm's rows of `daily_clear`.
        g_sat: The saturating irradiance of the threshold in use.
        last_day: The last day read (inclusive), or None for every day.

    Returns:
        `day`, `k_index`, `clear_day`, `n_above`, `update`, and `z` (null on a day that is not an
        update day), sorted by day.
    """
    above = farm.filter(
        (pl.col("ghi") >= COMFORT_FACTOR * g_sat)
        & pl.col("power").is_not_null()
        & (pl.col("power") > 0)
    )
    per_day = above.group_by("day").agg(n_above=pl.len(), median_mw=pl.col("power").median())
    out = (
        clear.select("day", "k_index", "clear_day")
        .join(per_day, on="day", how="left")
        .with_columns(pl.col("n_above").fill_null(0))
        .with_columns(
            update=pl.col("clear_day") & (pl.col("n_above") >= MIN_UPDATE_HALF_HOURS),
        )
        .with_columns(z=pl.when(pl.col("update")).then(pl.col("median_mw").log()))
        .drop("median_mw")
        .sort("day")
    )
    if last_day is not None:
        out = out.filter(pl.col("day") <= last_day)
    return out


@dataclass
class AsOfFits:
    """The causal change-point fits of one update-day series, one per prefix length.

    `level[k]`, `n_last[k]`, `sigma[k]`, and `steps[k]` describe the fit to the first k update
    days, for k from `MIN_UPDATE_DAYS` to the series length; shorter prefixes hold NaN and no
    steps.
    """

    days: np.ndarray
    z: np.ndarray
    level: np.ndarray
    n_last: np.ndarray
    sigma: np.ndarray
    steps: list[list[int]] = field(default_factory=list)
    levels: list[np.ndarray] = field(default_factory=list)


def as_of_fits(*, days: np.ndarray, z: np.ndarray, penalty: float) -> AsOfFits:
    """Fit `e00618_common.fit_levels` to every prefix of the update-day series.

    Args:
        days: The update days as `datetime64[D]`, ascending.
        z: The observation of each update day.
        penalty: The penalty per step in units of the series' noise variance.

    Returns:
        The fits, one per prefix length.
    """
    n = len(z)
    level = np.full(n + 1, np.nan)
    n_last = np.zeros(n + 1, dtype=int)
    sigma = np.full(n + 1, np.nan)
    steps: list[list[int]] = [[] for _ in range(n + 1)]
    levels: list[np.ndarray] = [np.empty(0) for _ in range(n + 1)]
    for k in range(MIN_UPDATE_DAYS, n + 1):
        found, fitted, noise = e618.fit_levels(values=z[:k], penalty=penalty)
        level[k] = fitted[-1]
        n_last[k] = k - (found[-1] if found else 0)
        sigma[k] = noise
        steps[k] = list(found)
        levels[k] = fitted
    return AsOfFits(
        days=days, z=z, level=level, n_last=n_last, sigma=sigma, steps=steps, levels=levels
    )


@dataclass(frozen=True)
class Estimate:
    """Arm F's estimate at a set of origin dates (arrays of one value per origin)."""

    k: np.ndarray
    level: np.ndarray
    n_last: np.ndarray
    sigma: np.ndarray
    last_day: np.ndarray
    drift: np.ndarray
    level_half: np.ndarray
    spread: np.ndarray
    known: np.ndarray


def estimate_at(*, fits: AsOfFits, origins: np.ndarray, widen: float) -> Estimate:
    """Return the causal estimate at each origin date, from update days at most 3 days before.

    Args:
        fits: The as-of fits of one farm and threshold.
        origins: The origin dates as `datetime64[D]`.
        widen: The widening factor k of the level interval.

    Returns:
        The estimate per origin; `known` is False where fewer than 10 update days are known.
    """
    cutoff = origins - np.timedelta64(ORIGIN_GAP_DAYS, "D")
    k = np.searchsorted(fits.days, cutoff, side="right")
    known = k >= MIN_UPDATE_DAYS
    safe = np.where(known, k, 0)
    level = np.where(known, fits.level[safe], np.nan)
    n_last = np.where(known, fits.n_last[safe], 0)
    sigma = np.where(known, fits.sigma[safe], np.nan)
    last_index = np.maximum(safe - 1, 0)
    last_day = np.where(
        known,
        fits.days[last_index] if len(fits.days) else origins,
        np.datetime64("NaT", "D"),
    ).astype("datetime64[D]")
    years = (origins - last_day).astype("timedelta64[D]").astype(float) / 365.25
    drift = np.where(known, DRIFT_PER_YEAR * years, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        level_var = (widen * sigma) ** 2 / np.maximum(n_last, 1)
        level_half = e618.Z90 * np.sqrt(level_var + drift**2)
        spread = np.sqrt(level_var + sigma**2 + drift**2)
    return Estimate(
        k=k,
        level=level,
        n_last=n_last,
        sigma=sigma,
        last_day=last_day,
        drift=drift,
        level_half=level_half,
        spread=spread,
        known=known,
    )


def assert_origin_rule(*, origins: np.ndarray, last_day: np.ndarray, known: np.ndarray) -> None:
    """Assert row by row that each known estimate's latest update day is 3 or more days before.

    Args:
        origins: The origin dates, one per row.
        last_day: The latest update day that each estimate read, one per row.
        known: Whether each row has a known estimate.

    Raises:
        AssertionError: If an estimate read an update day later than its origin's date minus 3.
    """
    late = known & (last_day > origins - np.timedelta64(ORIGIN_GAP_DAYS, "D"))
    if late.any():
        msg = f"{int(late.sum())} estimates read an update day after their origin minus 3 days"
        raise AssertionError(msg)


def segment_bounds(*, steps: list[int], n: int) -> list[tuple[int, int]]:
    """Return each segment's [first, end) update-day index range."""
    edges = [0, *steps, n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def reference_plateau(
    *,
    fits: AsOfFits,
    refit: datetime,
    high_days: Sequence[date],
) -> tuple[float, dict[str, object]]:
    """Return m_ref(r) and how it was chosen.

    Args:
        fits: The as-of fits of the farm at refit r's threshold.
        refit: The refit r.
        high_days: The day of each cleaned half-hour in [r - 730 d, r - 3 d) at or above
            `capacity_before`, one entry per half-hour.

    Returns:
        m_ref and a record of the fit used (k, the segments, the votes, the chosen segment).

    Raises:
        ValueError: If fewer than 10 update days are known at refit r's first origin.
    """
    origin = np.datetime64(refit.date(), "D")
    k = int(np.searchsorted(fits.days, origin - np.timedelta64(ORIGIN_GAP_DAYS, "D"), "right"))
    if k < MIN_UPDATE_DAYS:
        msg = f"refit {refit:%Y-%m-%d}: {k} update days known, fewer than {MIN_UPDATE_DAYS}"
        raise ValueError(msg)
    steps = fits.steps[k]
    fitted = fits.levels[k]
    window_start = origin - np.timedelta64(WINDOW_DAYS, "D")
    days = fits.days[:k]
    in_window = np.flatnonzero(days >= window_start)
    segments = segment_bounds(steps=steps, n=k)
    first_in_window = int(in_window[0]) if len(in_window) else k
    last_first = segments[-1][0]
    record: dict[str, object] = {"k": k, "steps": steps, "segments": segments}
    if last_first <= first_in_window:
        record["rule"] = "one segment spans the window"
        record["segment"] = len(segments) - 1
        return float(fitted[-1]), record
    starts = np.array([days[a] for a, _ in segments])
    votes = np.zeros(len(segments), dtype=int)
    for day in high_days:
        position = int(np.searchsorted(starts, np.datetime64(day, "D"), side="right")) - 1
        votes[max(position, 0)] += 1
    best = int(np.flatnonzero(votes == votes.max())[-1])
    record["rule"] = "segment holding the most half-hours at or above capacity_before"
    record["votes"] = votes.tolist()
    record["segment"] = best
    a, _ = segments[best]
    return float(fitted[a]), record


def write_saturation(*, smoke: bool) -> None:
    """Fit every threshold, write the thresholds and update days, and print the counts."""
    outputs = [SATURATION_PATH, UPDATE_DAYS_PATH]
    stamp = stage_stamp(
        stage="saturation", smoke=smoke, inputs=[paths.CAMS_PATH], extra=sites_token()
    )
    if not claimed(outputs=outputs, stamp=stamp):
        return
    version = power_version()
    sites = pv_sites()
    labels = chart_labels(sites=sites)
    frame = farm_frame(sites=sites, end=CAMS_END)
    clear = daily_clear(frame=frame)
    records: list[dict[str, object]] = []
    days_out: list[pl.DataFrame] = []
    versions: list[tuple[str, datetime, datetime, dict[str, float]]] = []
    for refit in run_refits(smoke=smoke):
        capacity = paths.capacity_table(refit=refit, sites=sites)
        end = refit - timedelta(days=ORIGIN_GAP_DAYS)
        versions.append(
            (
                refit_version(refit),
                end - timedelta(days=WINDOW_DAYS),
                end,
                {s: c.new_mw for s, c in capacity.items()},
            )
        )
    ka_start = KNOWN_ANSWER_WINDOW_END - timedelta(days=WINDOW_DAYS)
    for version, start, end, divisors in [
        *versions,
        (KNOWN_ANSWER_VERSION, ka_start, KNOWN_ANSWER_WINDOW_END, {}),
    ]:
        for site in sites["site"].to_list():
            farm = frame.filter(pl.col("site") == site)
            divisor = divisors.get(site)
            if divisor is None:
                window = farm.filter((pl.col("time") >= start) & (pl.col("time") < end)).drop_nulls(
                    "power"
                )
                divisor = (
                    float(np.quantile(window["power"].to_numpy(), 0.999))
                    if window.height
                    else float("nan")
                )
            threshold = saturation_fit(
                farm=farm,
                site=site,
                version=version,
                window_start=start,
                window_end=end,
                divisor_mw=divisor,
            )
            if threshold.latest_read is not None and threshold.latest_read >= end:
                msg = f"{version} threshold read {threshold.latest_read}, at or after {end}"
                raise AssertionError(msg)
            records.append(threshold.__dict__ | {"bins": json.dumps(threshold.bins)})
            if threshold.saturates:
                days = update_days(
                    farm=farm, clear=clear.filter(pl.col("site") == site), g_sat=threshold.g_sat
                )
                days_out.append(days.with_columns(site=pl.lit(site), version=pl.lit(version)))
    table = pl.DataFrame(records)
    paths.write_parquet(path=SATURATION_PATH, frame=table)
    every = pl.concat(days_out) if days_out else pl.DataFrame()
    paths.write_parquet(path=UPDATE_DAYS_PATH, frame=every)
    paths.stamp_outputs(outputs=outputs, stamp=stamp, extra={"power_version": version})
    shown = table.with_columns(
        farm=pl.col("site").replace_strict(labels, return_dtype=pl.String)
    ).select(
        "farm", "version", "g_sat", "height", "slope", "saturates", "plateau_bins", "plateau_slope"
    )
    print("## Saturation thresholds per farm and threshold (G_sat W/m2, P over divisor, a)")
    with pl.Config(tbl_rows=60, tbl_cols=20):
        print(shown.sort("version", "farm"))
    if every.height:
        counts = (
            every.filter(pl.col("update"))
            .with_columns(
                farm=pl.col("site").replace_strict(labels, return_dtype=pl.String),
                month=pl.col("day").dt.month(),
            )
            .group_by("version", "farm", "month")
            .agg(update_days=pl.len())
            .sort("version", "farm", "month")
        )
        print("## Update days per threshold, farm, and calendar month (whole history)")
        with pl.Config(tbl_rows=500):
            print(counts)


def chart_labels(*, sites: pl.DataFrame) -> dict[str, str]:
    """Return part 1's private chart label of each farm, keyed by the private site label."""
    stored = {int(k): v for k, v in json.loads(paths.E775_LABELS_PATH.read_text()).items()}
    return {r["site"]: stored[int(r["time_series_id"])] for r in sites.iter_rows(named=True)}


@dataclass(frozen=True)
class KnownAnswerSummary:
    """The frozen outcome of the known-answer test that arm F's later stages read."""

    penalty: float
    widen: float
    bar1_farms: tuple[str, ...]
    bars: dict[str, bool]


def load_summary() -> KnownAnswerSummary:
    """Return the known-answer test's summary: the penalty, k, the bars, and bar 1's farms."""
    raw = json.loads(SUMMARY_PATH.read_text())
    return KnownAnswerSummary(
        penalty=float(raw["penalty"]),
        widen=float(raw["widen"]),
        bar1_farms=tuple(str(s) for s in raw["bar1_farms"]),
        bars={str(k): bool(v) for k, v in raw["bars"].items()},
    )


def load_active() -> tuple[str, ...]:
    """Return the active farms that `gates.json` names (empty when arm F does not fit).

    A smoke run keeps the active farms even when the gates fail, so arm F's code path runs.
    """
    raw = json.loads(GATES_PATH.read_text())
    keep = raw["arm_f_fits"] or paths.IS_SMOKE
    return tuple(str(s) for s in raw["active_farms"]) if keep else ()


def series_of(*, version: str, site: str) -> tuple[np.ndarray, np.ndarray]:
    """Return one farm's update days (as `datetime64[D]`) and z_d at one threshold version."""
    table = pl.read_parquet(UPDATE_DAYS_PATH).filter(
        (pl.col("site") == site) & (pl.col("version") == version) & pl.col("update")
    )
    table = table.sort("day")
    return table["day"].to_numpy().astype("datetime64[D]"), table["z"].to_numpy()


def thresholds() -> pl.DataFrame:
    """Return the stored saturation thresholds."""
    return pl.read_parquet(SATURATION_PATH)


def high_half_hour_days(*, time_series_id: int, refit: datetime, capacity_mw: float) -> list[date]:
    """Return the day of each cleaned half-hour in [r - 730 d, r - 3 d) at or above the capacity."""
    start = refit - timedelta(days=WINDOW_DAYS)
    end = refit - timedelta(days=ORIGIN_GAP_DAYS)
    rows = (
        scan_power()
        .filter(
            (pl.col("time_series_id") == time_series_id)
            & (pl.col("time") >= start)
            & (pl.col("time") < end)
            & (pl.col("power") >= capacity_mw)
        )
        .select(day=(pl.col("time") - pl.duration(minutes=15)).dt.date())
        .collect()
    )
    return rows["day"].to_list()


@dataclass(frozen=True)
class RefitFarm:
    """Arm F's state for one farm at one refit: its fits, anchor, and whether it falls back."""

    site: str
    refit: datetime
    fits: AsOfFits | None
    m_ref: float
    fallback_reason: str | None
    capacity_mw: float
    anchor_record: dict[str, object]


def refit_farm(
    *,
    site: str,
    time_series_id: int,
    refit: datetime,
    capacity_mw: float,
    active: bool,
    penalty: float,
    saturation: pl.DataFrame,
) -> RefitFarm:
    """Return one farm's fits and anchor at one refit, or the reason it takes the fallback."""
    version = refit_version(refit)
    row = saturation.filter((pl.col("site") == site) & (pl.col("version") == version))
    reason: str | None = None
    fits: AsOfFits | None = None
    m_ref = 0.0
    record: dict[str, object] = {}
    if not active:
        reason = "inactive farm"
    elif row.height != 1 or not bool(row["saturates"].item()):
        reason = "does not saturate at the refit"
    else:
        days, z = series_of(version=version, site=site)
        origin = np.datetime64(refit.date(), "D")
        window = (days >= origin - np.timedelta64(WINDOW_DAYS, "D")) & (
            days <= origin - np.timedelta64(ORIGIN_GAP_DAYS, "D")
        )
        if window.sum() < MIN_UPDATE_DAYS:
            reason = f"{int(window.sum())} update days in the refit's 730-day window"
        else:
            fits = as_of_fits(days=days, z=z, penalty=penalty)
            m_ref, record = reference_plateau(
                fits=fits,
                refit=refit,
                high_days=high_half_hour_days(
                    time_series_id=time_series_id, refit=refit, capacity_mw=capacity_mw
                ),
            )
    return RefitFarm(
        site=site,
        refit=refit,
        fits=fits,
        m_ref=m_ref,
        fallback_reason=reason,
        capacity_mw=capacity_mw,
        anchor_record=record,
    )


def rows_for(*, state: RefitFarm, origins: np.ndarray, widen: float) -> pl.DataFrame:
    """Return arm F's location and spread at each origin date for one farm and refit.

    Args:
        state: One farm's fits at one refit.
        origins: The origin dates to estimate for.
        widen: The factor that widens the spread.

    Returns:
        `site`, `refit`, `origin_date`, `mu`, `spread`, `level_half`, `m`, `m_ref`, `n_last`,
        `sigma`, `last_update_day`, `known_update_days`, and `fallback` (the reason, or null).
    """
    n = len(origins)
    if state.fits is None:
        return pl.DataFrame(
            {
                "site": [state.site] * n,
                "refit": [state.refit] * n,
                "origin_date": origins,
                "mu": np.zeros(n),
                "spread": np.full(n, paths.FALLBACK_SPREAD),
                "level_half": np.full(n, np.nan),
                "m": np.full(n, np.nan),
                "m_ref": np.full(n, np.nan),
                "n_last": np.zeros(n, dtype=np.int64),
                "sigma": np.full(n, np.nan),
                "last_update_day": np.full(n, np.datetime64("NaT"), dtype="datetime64[D]"),
                "known_update_days": np.zeros(n, dtype=np.int64),
                "fallback": [state.fallback_reason] * n,
            }
        )
    estimate = estimate_at(fits=state.fits, origins=origins, widen=widen)
    assert_origin_rule(origins=origins, last_day=estimate.last_day, known=estimate.known)
    mu = np.where(estimate.known, estimate.level - state.m_ref, 0.0)
    spread = np.where(estimate.known, estimate.spread, paths.FALLBACK_SPREAD)
    short = f"fewer than {MIN_UPDATE_DAYS} update days known"
    reason = [None if known else short for known in estimate.known.tolist()]
    return pl.DataFrame(
        {
            "site": [state.site] * n,
            "refit": [state.refit] * n,
            "origin_date": origins,
            "mu": mu,
            "spread": spread,
            "level_half": estimate.level_half,
            "m": estimate.level,
            "m_ref": np.full(n, state.m_ref),
            "n_last": estimate.n_last.astype(np.int64),
            "sigma": estimate.sigma,
            "last_update_day": estimate.last_day.astype("datetime64[D]"),
            "known_update_days": estimate.k.astype(np.int64),
            "fallback": reason,
        }
    )


def refit_states(*, smoke: bool, active: Sequence[str], penalty: float) -> list[RefitFarm]:
    """Return every farm's state at every refit of the run."""
    sites = pv_sites()
    saturation = thresholds()
    states: list[RefitFarm] = []
    for refit in run_refits(smoke=smoke):
        capacity = paths.capacity_table(refit=refit, sites=sites)
        states.extend(
            refit_farm(
                site=row["site"],
                time_series_id=int(row["time_series_id"]),
                refit=refit,
                capacity_mw=capacity[row["site"]].new_mw,
                active=row["site"] in active,
                penalty=penalty,
                saturation=saturation,
            )
            for row in sites.iter_rows(named=True)
        )
    return states


def daily_peaks(*, sites: pl.DataFrame) -> pl.DataFrame:
    """Return each farm-day's largest cleaned half-hour of power in MW."""
    return (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .with_columns(day=(pl.col("time") - pl.duration(minutes=15)).dt.date())
        .group_by("time_series_id", "day")
        .agg(peak=pl.col("power").max())
        .collect()
        .join(sites.select("time_series_id", "site"), on="time_series_id")
    )


@dataclass(frozen=True)
class AnchorFarm:
    """One farm's and one refit's reading of the anchor gate."""

    site: str
    refit: str
    days: int
    f_above: int
    r2_above: int
    exp_mu_at_refit: float


def anchor_gate(*, states: list[RefitFarm], widen: float) -> dict[str, object]:
    """Return the no-fit anchor gate: arm F's and R2's shares of update days with the peak above.

    For every farm and refit r, over the update days d in the 730 days before r (refit r's
    threshold), the share whose observed peak exceeds exp(mu(O) + 2.33 s(O)) `capacity_before`
    with O = d minus 3 days (so the estimate reads update days to d minus 6 days), and the share
    whose peak exceeds `capacity_before` (R2's cap). A farm that takes the fallback uses mu = 0
    and the fallback spread.
    """
    peaks = daily_peaks(sites=pv_sites())
    readings: list[AnchorFarm] = []
    for state in states:
        days, _ = series_of(version=refit_version(state.refit), site=state.site)
        origin = np.datetime64(state.refit.date(), "D")
        window = days[(days >= origin - np.timedelta64(WINDOW_DAYS, "D")) & (days < origin)]
        if len(window) == 0:
            continue
        frame = rows_for(
            state=state, origins=window - np.timedelta64(ORIGIN_GAP_DAYS, "D"), widen=widen
        )
        joined = frame.with_columns(day=pl.Series(window.astype("datetime64[D]"))).join(
            peaks.filter(pl.col("site") == state.site).select("day", "peak"),
            on="day",
            how="left",
            maintain_order="left",
        )
        cap = state.capacity_mw
        f_cap = np.exp(joined["mu"].to_numpy() + ANCHOR_Z * joined["spread"].to_numpy()) * cap
        peak = joined["peak"].to_numpy().astype(np.float64)
        present = np.isfinite(peak)
        at_refit = rows_for(state=state, origins=np.array([origin]), widen=widen)
        readings.append(
            AnchorFarm(
                site=state.site,
                refit=f"{state.refit:%Y-%m-%d}",
                days=int(present.sum()),
                f_above=int((peak[present] > f_cap[present]).sum()),
                r2_above=int((peak[present] > cap).sum()),
                exp_mu_at_refit=float(np.exp(at_refit["mu"][0])),
            )
        )
    total = max(sum(r.days for r in readings), 1)
    pooled_f = sum(r.f_above for r in readings) / total
    pooled_r2 = sum(r.r2_above for r in readings) / total
    farm_gaps = [(r.f_above - r.r2_above) / max(r.days, 1) for r in readings]
    passes = pooled_f - pooled_r2 <= ANCHOR_POOLED_MAX and all(
        g <= ANCHOR_FARM_MAX for g in farm_gaps
    )
    return {
        "per_farm": [r.__dict__ for r in readings],
        "pooled_f_share": pooled_f,
        "pooled_r2_share": pooled_r2,
        "largest_farm_gap": max(farm_gaps, default=0.0),
        "passes": passes,
    }


def origin_days(*, start: datetime, end: datetime) -> np.ndarray:
    """Return the dates from `start` to the day before `end` as `datetime64[D]`."""
    return np.arange(
        np.datetime64(start.date(), "D"), np.datetime64(end.date(), "D"), dtype="datetime64[D]"
    )


def bar5(*, states: list[RefitFarm], widen: float) -> dict[str, object]:
    """Return bar 5: out-of-sample predictive coverage of z_d at the farms that do not fall back.

    Each update day d from refit r to the end of refit r's quarter (to 2026-06-30 across the
    refits) is predicted at the origin O = d minus 3 days (from update days to d minus 6 days) at
    refit r's threshold; the interval is m(O) +- 1.645 s(O).
    """
    hits = 0
    total = 0
    per_farm: dict[str, list[int]] = {}
    for state in states:
        if state.fits is None:
            continue
        end = min(paths.quarter_end(refit=state.refit), paths.HEADLINE_END)
        days, z = series_of(version=refit_version(state.refit), site=state.site)
        keep = (days >= np.datetime64(state.refit.date(), "D")) & (
            days < np.datetime64(end.date(), "D")
        )
        if not keep.any():
            continue
        estimate = estimate_at(
            fits=state.fits, origins=days[keep] - np.timedelta64(ORIGIN_GAP_DAYS, "D"), widen=widen
        )
        known = estimate.known
        inside = np.abs(z[keep] - estimate.level) <= e618.Z90 * estimate.spread
        farm = per_farm.setdefault(state.site, [0, 0])
        farm[0] += int((inside & known).sum())
        farm[1] += int(known.sum())
        hits += int((inside & known).sum())
        total += int(known.sum())
    coverage = hits / total if total else float("nan")
    return {
        "coverage": coverage,
        "update_days": total,
        "per_farm": {s: v[0] / max(v[1], 1) for s, v in per_farm.items()},
        "passes": bool(total and BAR5_RANGE[0] <= coverage <= BAR5_RANGE[1]),
    }


def estimate_rows(*, states: list[RefitFarm], widen: float, smoke: bool) -> pl.DataFrame:
    """Return arm F's location and spread for every farm, refit, and origin date it serves.

    The origin dates run from the first ENS run of the training rows to the end of the refit's
    quarter, so one table serves both the fit's training rows and its forecast rows.
    """
    start = paths.SMOKE_INIT_FROM if smoke else ENS_START
    frames = []
    for state in states:
        end = (
            paths.SMOKE_INIT_TO + timedelta(days=1)
            if smoke
            else paths.quarter_end(refit=state.refit)
        )
        frames.append(rows_for(state=state, origins=origin_days(start=start, end=end), widen=widen))
    return pl.concat(frames, how="vertical_relaxed")


def headline_share_away(*, rows: pl.DataFrame) -> float:
    """Return the share of part 1's headline rows whose arm F values differ from the fallback.

    Each headline row (part 1's `base_rows`, 434,600 rows) takes the estimate of its farm at its
    NWP run's date from the refit that serves the run.
    """
    sites = pv_sites().select(pl.col("time_series_id").cast(pl.Int64), "site")
    counts = (
        pl.read_parquet(paths.E775_BASE_ROWS_PATH, columns=["time_series_id", "nwp_init_time"])
        .with_columns(
            pl.col("time_series_id").cast(pl.Int64), origin_date=pl.col("nwp_init_time").dt.date()
        )
        .group_by("time_series_id", "origin_date")
        .agg(rows=pl.len())
        .join(sites, on="time_series_id")
    )
    served = rows.filter(
        (pl.col("origin_date") >= pl.col("refit").dt.date())
        & (pl.col("origin_date") < paths.HEADLINE_END.date())
    ).select("site", "origin_date", away=pl.col("fallback").is_null())
    joined = counts.join(served, on=["site", "origin_date"], how="left")
    if joined["away"].null_count():
        msg = f"{joined['away'].null_count()} headline farm-days have no arm F estimate"
        raise AssertionError(msg)
    total = int(joined["rows"].sum())
    return float(joined.filter(pl.col("away"))["rows"].sum()) / max(total, 1)


def write_gates(*, smoke: bool) -> None:
    """Write bars 1 to 5, the anchor gate, the activity gate, and the active farms."""
    stamp = stage_stamp(
        stage="gates", smoke=smoke, inputs=[SUMMARY_PATH, SATURATION_PATH, UPDATE_DAYS_PATH]
    )
    if not claimed(outputs=[GATES_PATH], stamp=stamp):
        return
    summary = load_summary()
    saturation = thresholds()
    saturating = {
        site
        for site in saturation["site"].unique().to_list()
        if all(
            bool(
                saturation.filter(
                    (pl.col("site") == site) & (pl.col("version") == refit_version(r))
                )["saturates"].any()
            )
            for r in run_refits(smoke=smoke)
        )
    }
    active = sorted(saturating & set(summary.bar1_farms))
    states = refit_states(smoke=smoke, active=active, penalty=summary.penalty)
    anchor = anchor_gate(states=states, widen=summary.widen)
    bar_five = bar5(states=states, widen=summary.widen)
    rows = estimate_rows(states=states, widen=summary.widen, smoke=smoke)
    away = headline_share_away(rows=rows) if not smoke else float("nan")
    activity = len(active) >= ACTIVE_FARMS_MIN and away >= ACTIVE_ROW_SHARE_MIN
    bars = summary.bars | {"bar5": bool(bar_five["passes"])}
    if smoke:
        bars = summary.bars
    fits = all(bars.values()) and bool(anchor["passes"]) and (activity or smoke)
    payload = {
        "penalty": summary.penalty,
        "widen": summary.widen,
        "bars": bars,
        "bar5": bar_five,
        "anchor_gate": anchor,
        "active_farms": active,
        "headline_share_away_from_fallback": away,
        "activity_gate": activity,
        "arm_f_fits": fits,
        "smoke_skips": ["bar4", "bar5", "activity_gate"] if smoke else [],
        "fallbacks": {
            f"{s.site} {s.refit:%Y-%m-%d}": s.fallback_reason for s in states if s.fallback_reason
        },
        "anchor_records": {
            f"{s.site} {s.refit:%Y-%m-%d}": s.anchor_record for s in states if s.anchor_record
        },
    }
    paths.write_json(path=GATES_PATH, payload=payload)
    paths.stamp_outputs(outputs=[GATES_PATH], stamp=stamp)
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k != "anchor_records"}, indent=2, default=str
        )
    )


def write_estimates(*, smoke: bool) -> None:
    """Write each refit's per-origin location and spread, asserting the reads per refit."""
    outputs = [rows_path(refit=r) for r in run_refits(smoke=smoke)]
    stamp = stage_stamp(
        stage="estimates",
        smoke=smoke,
        inputs=[GATES_PATH, SUMMARY_PATH, SATURATION_PATH, UPDATE_DAYS_PATH],
    )
    if not claimed(outputs=outputs, stamp=stamp):
        return
    summary = load_summary()
    active = load_active()
    saturation = thresholds()
    for refit in run_refits(smoke=smoke):
        version = saturation.filter(pl.col("version") == refit_version(refit))
        late = version.filter(pl.col("latest_read") >= refit - timedelta(days=ORIGIN_GAP_DAYS))
        if late.height:
            msg = f"refit {refit:%Y-%m-%d}: a threshold read past the refit minus 3 days"
            raise AssertionError(msg)
    states = refit_states(smoke=smoke, active=active, penalty=summary.penalty)
    for state in states:
        assert_anchor_reads(state=state)
    rows = estimate_rows(states=states, widen=summary.widen, smoke=smoke)
    late = rows.filter(
        pl.col("last_update_day").is_not_null()
        & (pl.col("last_update_day") > pl.col("origin_date") - pl.duration(days=ORIGIN_GAP_DAYS))
    )
    if late.height:
        msg = f"{late.height} estimate rows read an update day after their origin minus 3 days"
        raise AssertionError(msg)
    for refit in run_refits(smoke=smoke):
        paths.write_parquet(
            path=rows_path(refit=refit), frame=rows.filter(pl.col("refit") == refit)
        )
    paths.stamp_outputs(outputs=outputs, stamp=stamp)
    summary_table = (
        rows.group_by("refit", "site")
        .agg(
            origins=pl.len(),
            fallback_share=pl.col("fallback").is_not_null().mean(),
            mu_min=pl.col("mu").min(),
            mu_max=pl.col("mu").max(),
            spread_median=pl.col("spread").median(),
        )
        .sort("refit", "site")
    )
    with pl.Config(tbl_rows=60):
        print(summary_table)


def assert_anchor_reads(*, state: RefitFarm) -> None:
    """Assert that the fit behind m_ref(r) read no update day after the refit minus 3 days.

    Args:
        state: One farm's fits at one refit.

    Raises:
        AssertionError: If the anchor's fit holds a later update day.
    """
    if state.fits is None:
        return
    k = int(str(state.anchor_record["k"]))
    limit = np.datetime64(state.refit.date(), "D") - np.timedelta64(ORIGIN_GAP_DAYS, "D")
    if k and state.fits.days[k - 1] > limit:
        msg = f"{state.site} {state.refit:%Y-%m-%d}: m_ref read update day {state.fits.days[k - 1]}"
        raise AssertionError(msg)


def read_estimates(*, refit: datetime) -> pl.DataFrame:
    """Return arm F's stored location and spread of one refit, keyed by site and origin date."""
    return pl.read_parquet(rows_path(refit=refit))


def last_step_dates(*, state: RefitFarm, known: np.ndarray) -> np.ndarray:
    """Return the first update day of the last segment of each as-of fit, NaT with no step.

    Args:
        state: One farm's fits at one refit.
        known: The count of update days each origin's fit read (`known_update_days`).

    Returns:
        The first update day of the last segment of each fit, one per origin.
    """
    out = np.full(len(known), np.datetime64("NaT"), dtype="datetime64[D]")
    if state.fits is None:
        return out
    for i, k in enumerate(known.tolist()):
        if k >= MIN_UPDATE_DAYS and state.fits.steps[k]:
            out[i] = state.fits.days[state.fits.steps[k][-1]]
    return out


def now_part(*, frame: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Return each farm's last row of `frame`, its columns prefixed with `prefix`.

    The row holds the median and the 90% level interval in MW and as a share of the stored
    effective capacity, and the days since the last update day.
    """
    return (
        frame.group_by("site", "time_series_id")
        .agg(pl.all().sort_by("origin_date").last())
        .select(
            "site",
            "time_series_id",
            *(
                pl.col(c).alias(f"{prefix}_{c}")
                for c in ("origin_date", "median_mw", "level_p05_mw", "level_p95_mw")
            ),
            *(
                (pl.col(c) / pl.col("stored_capacity_mw")).alias(
                    f"{prefix}_{c.removesuffix('_mw')}_share"
                )
                for c in ("median_mw", "level_p05_mw", "level_p95_mw")
            ),
            pl.col("days_since_last_update_day").alias(f"{prefix}_days_since_last_update_day"),
        )
        .sort("site")
    )


def deliverable_tables(*, smoke: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the deliverable's daily estimates and its capacity now, without writing them.

    Every day from 2019-09-01 (the smoke run's first origin in a smoke run) to 3 days after the last
    day of the update days takes the refit that serves it: the last refit at or before the day, and
    refit 1 for a day before refit 1, whose threshold reads data to 2025-10-29 and whose anchor
    m_ref sets mu. Every farm is estimated whether or not arm F counts it as active, and the
    `active` column says which farms arm F used. A row that takes the fallback (no saturation at
    its refit, or fewer than 10 update days known) carries the reason and no capacity in MW.

    Args:
        smoke: Whether this is the smoke run, which starts at its first origin.

    Returns:
        `estimates`, one row per farm and day, and `now`, one row per farm at the latest origin
        and at the latest refit.
    """
    summary = load_summary()
    active = {str(s) for s in json.loads(GATES_PATH.read_text())["active_farms"]}
    sites = pv_sites()
    refits = run_refits(smoke=smoke)
    states = refit_states(smoke=smoke, active=sites["site"].to_list(), penalty=summary.penalty)
    last_day = pl.read_parquet(UPDATE_DAYS_PATH, columns=["day"])["day"].max()
    if not isinstance(last_day, date):
        msg = "the update days are empty"
        raise TypeError(msg)
    end = datetime.combine(last_day, datetime.min.time(), tzinfo=UTC) + timedelta(
        days=ORIGIN_GAP_DAYS + 1
    )
    origins = origin_days(start=paths.SMOKE_INIT_FROM if smoke else DELIVERABLE_START, end=end)
    serving = np.maximum(
        np.searchsorted(
            np.asarray([r.date() for r in refits], dtype="datetime64[D]"), origins, side="right"
        )
        - 1,
        0,
    )
    first_refit = refits[0]
    pieces = []
    for state in states:
        mine = origins[serving == refits.index(state.refit)]
        if not len(mine):
            continue
        capacity = paths.capacity_table(refit=state.refit, sites=sites)[state.site]
        rows = rows_for(state=state, origins=mine, widen=summary.widen)
        steps = last_step_dates(state=state, known=rows["known_update_days"].to_numpy())
        estimated = pl.col("fallback").is_null()
        cap = pl.lit(capacity.new_mw)

        def mw(log_value: pl.Expr, cap: pl.Expr = cap, estimated: pl.Expr = estimated) -> pl.Expr:
            return pl.when(estimated).then(log_value.exp() * cap)

        pieces.append(
            rows.with_columns(
                time_series_id=pl.lit(capacity.time_series_id, dtype=pl.Int64),
                threshold_refit=pl.lit(state.refit.date()),
                threshold_note=pl.when(pl.col("origin_date") < first_refit.date()).then(
                    pl.lit(
                        f"before refit 1: refit 1's threshold and anchor (data to "
                        f"{(first_refit - timedelta(days=ORIGIN_GAP_DAYS)).date()})"
                    )
                ),
                active=pl.lit(state.site in active),
                s=pl.col("spread"),
                capacity_before_mw=cap,
                stored_capacity_mw=pl.lit(capacity.old_mw),
                median_mw=mw(pl.col("mu")),
                level_p05_mw=mw(pl.col("mu") - pl.col("level_half")),
                level_p95_mw=mw(pl.col("mu") + pl.col("level_half")),
                predictive_p05_mw=mw(pl.col("mu") - e618.Z90 * pl.col("spread")),
                predictive_p95_mw=mw(pl.col("mu") + e618.Z90 * pl.col("spread")),
                update_days_in_last_segment=pl.col("n_last"),
                days_since_last_update_day=(
                    pl.col("origin_date") - pl.col("last_update_day")
                ).dt.total_days(),
                last_step_date=pl.Series(steps),
            ).with_columns(
                median_over_capacity_before=pl.col("median_mw") / pl.col("capacity_before_mw"),
                median_over_stored=pl.col("median_mw") / pl.col("stored_capacity_mw"),
            )
        )
    estimates = (
        pl.concat(pieces)
        .select(
            "site",
            "time_series_id",
            "origin_date",
            "median_mw",
            "level_p05_mw",
            "level_p95_mw",
            "predictive_p05_mw",
            "predictive_p95_mw",
            "m",
            "mu",
            "s",
            "m_ref",
            "level_half",
            "median_over_capacity_before",
            "median_over_stored",
            "capacity_before_mw",
            "stored_capacity_mw",
            "update_days_in_last_segment",
            "known_update_days",
            "last_update_day",
            "days_since_last_update_day",
            "last_step_date",
            "active",
            "threshold_refit",
            "threshold_note",
            "fallback",
        )
        .sort("site", "origin_date")
    )
    if estimates.select(pl.struct("site", "origin_date").is_duplicated().any()).item():
        msg = "a farm has two deliverable rows on one day"
        raise AssertionError(msg)
    late = estimates.filter(
        pl.col("last_update_day") > pl.col("origin_date") - pl.duration(days=ORIGIN_GAP_DAYS)
    )
    if late.height:
        msg = f"{late.height} deliverable rows read an update day after their origin minus 3 days"
        raise AssertionError(msg)
    latest_refit = estimates.filter(pl.col("origin_date") == refits[-1].date())
    now = now_part(frame=estimates, prefix="latest_origin").join(
        now_part(frame=latest_refit, prefix="latest_refit"),
        on=["site", "time_series_id"],
        how="left",
    )
    return estimates, now


def write_deliverable(*, smoke: bool) -> None:
    """Write each farm's daily capacity distribution through time and the distribution now."""
    stamp = stage_stamp(
        stage="deliverable",
        smoke=smoke,
        inputs=[GATES_PATH, SUMMARY_PATH, SATURATION_PATH, UPDATE_DAYS_PATH],
    )
    if not claimed(outputs=[ESTIMATES_PATH, NOW_PATH], stamp=stamp):
        return
    estimates, now = deliverable_tables(smoke=smoke)
    paths.write_parquet(path=ESTIMATES_PATH, frame=estimates)
    paths.write_parquet(path=NOW_PATH, frame=now)
    paths.stamp_outputs(outputs=[ESTIMATES_PATH, NOW_PATH], stamp=stamp)
    with pl.Config(tbl_cols=20):
        print(now.drop("site", "time_series_id"))


def require(*, ok: bool, what: object) -> None:
    """Raise `AssertionError` naming `what` unless `ok`."""
    if not ok:
        raise AssertionError(what)


def selftest() -> None:
    """Check the hinge fit, update days, as-of estimate, and anchor on synthetic known answers."""
    rng = np.random.default_rng(seed=7)
    g = BIN_START_W_M2 + BIN_WIDTH_W_M2 * (np.arange(30) + 0.5)
    q = np.minimum(0.0015 * g, 0.9) + rng.normal(0.0, 0.002, g.size)
    knee, a, height = hinge_fit(g=g, q=q)
    require(ok=abs(knee - 600.0) <= 10.0, what=("knee", knee))
    require(ok=abs(a - 0.0015) < 5e-5, what=("slope", a))
    require(ok=abs(height - 0.9) < 0.01, what=("height", height))
    start = datetime(2022, 1, 1, 0, 30, tzinfo=UTC)
    stamps = pl.Series(
        [start + timedelta(minutes=30 * i) for i in range(48 * 20)],
        dtype=pl.Datetime("us", "UTC"),
    )
    farm = pl.DataFrame(
        {
            "time": stamps,
            "day": stamps.dt.offset_by("-15m").dt.date(),
            "ghi": np.where(np.arange(stamps.len()) % 48 < 6, 800.0, 100.0),
            "power": np.full(stamps.len(), 5.0),
        }
    )
    clear = pl.DataFrame({"day": farm["day"].unique().sort()}).with_columns(
        k_index=pl.lit(0.8), clear_day=pl.lit(value=True)
    )
    days = update_days(farm=farm, clear=clear, g_sat=600.0)
    require(ok=bool(days["update"].all()), what=days)
    require(ok=bool(np.allclose(days["z"].to_numpy(), np.log(5.0))), what=days)
    none = update_days(farm=farm, clear=clear, g_sat=800.0)
    require(ok=not none["update"].any(), what=none)
    n = 120
    series_days = (np.datetime64("2023-01-01") + np.arange(n) * np.timedelta64(3, "D")).astype(
        "datetime64[D]"
    )
    z = np.where(np.arange(n) < 60, 0.0, -0.12) + rng.normal(0.0, 0.01, n)
    fits = as_of_fits(days=series_days, z=z, penalty=12.0)
    require(ok=fits.steps[n] == [60], what=fits.steps[n])
    origins = series_days[[5, 30, 100]] + np.timedelta64(1, "D")
    est = estimate_at(fits=fits, origins=origins, widen=1.0)
    require(ok=est.known.tolist() == [False, True, True], what=est.known)
    require(ok=abs(est.level[2] + 0.12) < 0.01, what=est.level)
    require(ok=int(est.k[1]) == 30, what=("update days known", est.k))
    assert_origin_rule(origins=origins, last_day=est.last_day, known=est.known)
    try:
        assert_origin_rule(origins=origins, last_day=origins, known=np.ones(3, dtype=bool))
    except AssertionError:
        pass
    else:
        raise AssertionError("the origin assert accepted an update day on the origin's date")
    refit = datetime(2024, 1, 1, tzinfo=UTC)
    high = [date(2023, 1, 5)] * 10 + [date(2023, 12, 1)] * 3
    m_ref, record = reference_plateau(fits=fits, refit=refit, high_days=high)
    require(ok=record["segment"] == 0 and abs(m_ref) < 0.01, what=(m_ref, record))
    m_ref, record = reference_plateau(fits=fits, refit=refit, high_days=high[-3:] * 3)
    require(ok=record["segment"] == 1 and abs(m_ref + 0.12) < 0.01, what=(m_ref, record))
    tie = [date(2023, 1, 5)] * 3 + [date(2023, 12, 1)] * 3
    _, record = reference_plateau(fits=fits, refit=refit, high_days=tie)
    require(ok=record["segment"] == 1, what=("a tie goes to the later segment", record))
    print("selftest passed")


def main() -> None:
    """Run one stage of arm F's estimator behind its review marker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("saturation", "gates", "estimates", "deliverable", "selftest"),
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stage: StageType = args.stage
    if stage == "selftest":
        selftest()
        return
    if args.smoke != paths.IS_SMOKE:
        msg = "--smoke needs E00777_DATA_DIR set to the scratch folder, and only then"
        raise SystemExit(msg)
    phase = {
        "saturation": "saturation",
        "gates": "known_answer",
        "estimates": "estimates",
        "deliverable": "deliverable",
    }[stage]
    paths.require_marker(phase=phase)
    {
        "saturation": write_saturation,
        "gates": write_gates,
        "estimates": write_estimates,
        "deliverable": write_deliverable,
    }[stage](smoke=args.smoke)


if __name__ == "__main__":
    paths.guarded_main(main)
