"""The headline rows, the forecast clear-sky index, the farm-days, and the per-row losses.

**The rows** are experiment 745's: the daylight half-hours (the arm PM input rows whose `daylight`
column is True, the sun above the horizon at the half-hour's midpoint) of the six solar farms with
valid time before 2026-07-01 that have an observation and a climatology, scored by
`e00742_score`'s machinery (`e00742_score.climatology`, `e00742_score.lead_band`). Observed power
is the cleaned power of `studies.power.scan_power` over the farm's stored effective capacity, in
fractions; every loss is in points of that capacity (100 times a fraction).

**A farm-day** is a farm, a 00 UTC run, and a UTC valid date at day-ahead leads of 12 to 36 hours
from the origin. Its clear-sky index K_ens is the sum of the half-hourly ensemble-mean shortwave
(`ghi_mean`) over the day's half-hours with the sun at least 10 degrees above the horizon (the
inputs' `elevation_deg`), divided by the sum of the Haurwitz clear-sky irradiance over the same
half-hours, read from experiment 745's arm C inputs; the `actual` column is never read. A farm-day
is forecast-clear when K_ens is at least 0.75 and forecast-cloudy below 0.4. If fewer than 60
forecast-clear day-ahead farm-days exist, the clear threshold falls to each farm's top decile of
K_ens by calendar month, a rule that reads no observed power.

In a smoke test (`smoke=True`) observed power is read from before 2025-11-01 only, the climatology
reads earlier power only, and the headline end moves to that date.
"""

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00745_common as e745_paths  # ty: ignore[unresolved-import]
import e00745_export as e745_export  # ty: ignore[unresolved-import]
import e00775_common as paths
import numpy as np
import polars as pl
from studies.baselines import haurwitz_w_m2
from studies.power import scan_power
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        e742: ("climatology", "lead_band", "per_row_losses", "KEYS", "HEADLINE_END"),
        e745_export: ("daylight_flags",),
        common: ("QUANTILES", "LEVELS"),
    }
)

KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
FARM_DAY: Final[list[str]] = ["time_series_id", "nwp_init_time", "valid_date"]
MIN_SUN_ELEVATION_DEG: Final[float] = 10.0
MIN_HALF_HOURS_FOR_K: Final[int] = 8
MIN_PRESENT_SHARE: Final[float] = 0.9
DAY_AHEAD_HOURS: Final[tuple[float, float]] = (12.0, 36.0)
OBSERVED_CLEAR_MIN: Final[float] = 0.8
LOSS_COLUMNS: Final[tuple[str, ...]] = (
    "crps",
    "mae",
    "pin01",
    "pin05",
    "pin95",
    "pin99",
    "tail",
    "le01",
    "le05",
    "le95",
    "le99",
    "lt01",
    "gt99",
)
LEVELS: Final = np.array(common.LEVELS)


@dataclass(frozen=True)
class Window:
    """The valid-time end of the headline rows and the observed-power end of a smoke test."""

    headline_end: datetime
    observed_end: datetime | None


def window_for(*, smoke: bool) -> Window:
    """Return the headline window of the full run or of the smoke test."""
    if smoke:
        return Window(headline_end=paths.SMOKE_OBSERVED_END, observed_end=paths.SMOKE_OBSERVED_END)
    return Window(headline_end=paths.HEADLINE_END, observed_end=None)


def assert_origin_time_weather(*, init_time: pl.Series) -> None:
    """Assert row by row that each run is the origin's own day at 00 UTC, 9 or more hours before.

    Args:
        init_time: The weather run time of each row.

    Raises:
        AssertionError: If a run is not at 00 UTC or not at least 9 hours before its origin.
    """
    origin = init_time.dt.offset_by(f"{common.RUN_TO_ORIGIN_HOURS}h")
    at_midnight = (init_time.dt.hour() == 0) & (init_time.dt.minute() == 0)
    lead_ok = (origin - init_time).dt.total_hours() >= common.RUN_TO_PUBLICATION_HOURS
    if not (at_midnight.all() and lead_ok.all()):
        msg = "a weather run is not the origin's day at 00 UTC, 9 or more hours before the origin"
        raise AssertionError(msg)


def observed_power(*, ids: list[int], window: Window) -> pl.DataFrame:
    """Return `time_series_id`, `valid_time`, and observed power over the stored capacity."""
    lazy = scan_power().filter(pl.col("time_series_id").is_in(ids))
    if window.observed_end is not None:
        lazy = lazy.filter(pl.col("time") < window.observed_end)
    sites = pv_sites().select("time_series_id", "effective_capacity_mw")
    return (
        lazy.select("time_series_id", valid_time="time", power="power")
        .collect()
        .join(sites, on="time_series_id")
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "valid_time",
            actual=pl.col("power") / pl.col("effective_capacity_mw"),
        )
        .filter(pl.col("actual").is_finite())
    )


def kens_table(*, first_init: datetime, last_init: datetime) -> pl.DataFrame:
    """Return K_ens per farm, run, and valid date from experiment 745's arm C inputs.

    Args:
        first_init: The first 00 UTC run to read.
        last_init: The exclusive end of the runs to read.

    Returns:
        `time_series_id`, `nwp_init_time`, `valid_date`, and `kens` (null below 8 sun-up
        half-hours).
    """
    pieces = []
    for site in pv_sites()["site"].to_list():
        path = paths.C_INPUTS_DIR / f"{site}.parquet"
        if not path.exists():
            continue
        pieces.append(
            pl.scan_parquet(path)
            .filter((pl.col("init_time") >= first_init) & (pl.col("init_time") < last_init))
            .select("time_series_id", "init_time", "time", "ghi_mean", "elevation_deg")
            .collect()
        )
    frame = pl.concat(pieces)
    assert_origin_time_weather(init_time=frame["init_time"])
    sun_up = frame.filter(pl.col("elevation_deg") >= MIN_SUN_ELEVATION_DEG)
    clear = haurwitz_w_m2(apparent_zenith_deg=90.0 - sun_up["elevation_deg"].to_numpy())
    return (
        sun_up.with_columns(
            clear_sky=pl.Series(clear),
            valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
        )
        .group_by("time_series_id", "init_time", "valid_date")
        .agg(n=pl.len(), ghi=pl.col("ghi_mean").sum(), clear=pl.col("clear_sky").sum())
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_date="valid_date",
            kens=pl.when(pl.col("n") >= MIN_HALF_HOURS_FOR_K).then(pl.col("ghi") / pl.col("clear")),
        )
    )


def observed_clear_days(*, window: Window) -> pl.DataFrame | None:
    """Return the farm-days whose CAMS clear-sky index over the day is at least 0.8, or None.

    The index is the day's summed CAMS global irradiance over the summed CAMS clear-sky
    irradiance, from experiment 218's rows (the worker confirms that they cover the headline
    period). The slice is chosen by the outcome's weather and decides nothing.
    """
    if not paths.CAMS_PATH.exists():
        return None
    lazy = pl.scan_parquet(paths.CAMS_PATH).filter(pl.col("clear_sky") > 0)
    if window.observed_end is not None:
        lazy = lazy.filter(pl.col("time") < window.observed_end)
    frame = (
        lazy.select("site", "time", "ghi_w_m2", "clear_sky")
        .with_columns(valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date())
        .group_by("site", "valid_date")
        .agg(ghi=pl.col("ghi_w_m2").sum(), clear=pl.col("clear_sky").sum())
        .collect()
    )
    if frame.height == 0:
        return None
    ids = pv_sites().select("site", pl.col("time_series_id").cast(pl.Int8))
    return frame.join(ids, on="site").select(
        "time_series_id",
        "valid_date",
        obs_clear=pl.col("ghi") / pl.col("clear") >= OBSERVED_CLEAR_MIN,
    )


def refit_of_origin_expr(*, refits: tuple[datetime, ...] = paths.REFITS) -> pl.Expr:
    """Return the refit that serves an origin: the latest at or before it, else the first."""
    expr = pl.lit(refits[0], dtype=pl.Datetime("us", "UTC"))
    for refit in refits[1:]:
        expr = (
            pl.when(pl.col("nwp_init_time") >= pl.lit(refit, dtype=pl.Datetime("us", "UTC")))
            .then(pl.lit(refit, dtype=pl.Datetime("us", "UTC")))
            .otherwise(expr)
        )
    return expr


def block_expr() -> pl.Expr:
    """Return each row's 14-day block of origins, counted from 2025-11-01, as a string."""
    origin = pl.col("power_fcst_init_time").dt.date()
    days = (origin - pl.lit(date(2025, 11, 1))).dt.total_days()
    return (days // paths.BLOCK_DAYS).cast(pl.String)


def build_base(*, reference: pl.DataFrame, smoke: bool) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Return the headline rows, the farm-day table, and notes on how the clear rule resolved.

    Args:
        reference: The served forecast whose rows define the grid (a full PM30 forecast; in a smoke
            test the predict-only forecast).
        smoke: Read observed power from before 2025-11-01 only.

    Returns:
        The rows (keys, `actual`, `capacity_mw`, lead, band, block, day-ahead flag, K_ens, slice
        flags, and the climatology's 11 quantiles as `<q>_clim`), the farm-days, and the notes.
    """
    window = window_for(smoke=smoke)
    sites = pv_sites()
    flags = e745_export.daylight_flags(folder=paths.PM_INPUTS_DIR, column="daylight").with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )
    daylight = flags.filter(pl.col("daylight")).select(KEYS)
    forecast = reference.filter(pl.col("valid_time") < window.headline_end).join(
        daylight, on=KEYS, how="semi"
    )
    if smoke:
        e742.scan_power = lambda: scan_power().filter(pl.col("time") < window.headline_end)  # ty: ignore[invalid-assignment]
    refits = list(paths.SMOKE_REFITS) if smoke else sorted(e742.solar_fit.REFITS)
    clim = e742.climatology(sites=sites, forecast=forecast, refits=refits)
    observed = observed_power(ids=sites["time_series_id"].to_list(), window=window)
    capacity = sites.select(
        pl.col("time_series_id").cast(pl.Int8), capacity_mw="effective_capacity_mw"
    )
    base = (
        forecast.select(*KEYS, "power_fcst_init_time")
        .join(observed, on=["time_series_id", "valid_time"], how="inner")
        .join(capacity, on="time_series_id")
        .join(
            clim.select(*KEYS, **{f"{q}_clim": pl.col(q) for q in paths.QUANTILES}),
            on=KEYS,
            how="inner",
            validate="1:1",
        )
        .drop_nulls([f"{q}_clim" for q in paths.QUANTILES])
        .with_columns(
            days=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
            / 1440.0,
            month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
            valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date(),
        )
        .with_columns(
            band=e742.lead_band(days=pl.col("days")),
            block=block_expr(),
            day_ahead=(pl.col("days") >= DAY_AHEAD_HOURS[0] / 24.0)
            & (pl.col("days") < DAY_AHEAD_HOURS[1] / 24.0),
        )
        .sort(KEYS)
    )
    kens = kens_table(
        first_init=base["nwp_init_time"].min(),  # ty: ignore[invalid-argument-type]
        last_init=base["nwp_init_time"].max() + timedelta(days=1),  # ty: ignore[unsupported-operator]
    )
    base = base.join(kens, on=FARM_DAY, how="left")
    cams = observed_clear_days(window=window)
    base = (
        base.join(cams, on=["time_series_id", "valid_date"], how="left")
        if cams is not None
        else base.with_columns(obs_clear=pl.lit(None, dtype=pl.Boolean))
    )
    n_flag_days = (
        flags.filter(pl.col("daylight") & (pl.col("valid_time") < window.headline_end))
        .with_columns(
            days=(pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes() / 1440.0 - 0.5,
            valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date(),
        )
        .filter((pl.col("days") >= 0.5) & (pl.col("days") < 1.5))
        .group_by(FARM_DAY)
        .agg(n_daylight=pl.len())
    )
    days = (
        base.filter(pl.col("day_ahead"))
        .group_by(FARM_DAY)
        .agg(
            n_obs=pl.len(),
            obs_peak_mw=(pl.col("actual") * pl.col("capacity_mw")).max(),
            first_valid_time=pl.col("valid_time").min(),
            power_fcst_init_time=pl.col("power_fcst_init_time").first(),
            capacity_mw=pl.col("capacity_mw").first(),
            kens=pl.col("kens").first(),
            block=pl.col("block").first(),
        )
        .join(n_flag_days, on=FARM_DAY, how="left")
        .with_columns(
            eligible=pl.col("n_obs") >= MIN_PRESENT_SHARE * pl.col("n_daylight"),
            refit=refit_of_origin_expr(),
        )
        .sort(FARM_DAY)
    )
    notes = {}
    threshold_rule = f"K_ens at least {paths.CLEAR_K}"
    n_clear = int((days["kens"] >= paths.CLEAR_K).sum())
    if n_clear < paths.MIN_CLEAR_FARM_DAYS:
        threshold_rule = (
            "each farm's top decile of K_ens by calendar month (fewer than 60 farm-days)"
        )
        cut = (
            days.with_columns(cal=pl.col("valid_date").dt.month())
            .group_by("time_series_id", "cal")
            .agg(cut=pl.col("kens").quantile(0.9))
        )
        days = (
            days.with_columns(cal=pl.col("valid_date").dt.month())
            .join(cut, on=["time_series_id", "cal"], how="left")
            .with_columns(clear=pl.col("kens") >= pl.col("cut"))
            .drop("cal", "cut")
        )
    else:
        days = days.with_columns(clear=pl.col("kens") >= paths.CLEAR_K)
    notes["clear_rule"] = threshold_rule
    notes["clear_farm_days_at_0.75"] = n_clear
    base = (
        base.join(days.select(*FARM_DAY, "clear"), on=FARM_DAY, how="left")
        .with_columns(
            clear=pl.col("clear").fill_null(value=False) & pl.col("day_ahead"),
            cloudy=pl.col("kens") < paths.CLOUDY_K,
        )
        .sort(KEYS)
    )
    return base, days, notes


def arm_losses(*, quantiles: np.ndarray, actual: np.ndarray) -> dict[str, np.ndarray]:
    """Return the per-row losses of one arm, in points of capacity.

    Args:
        quantiles: The 11 quantiles as fractions of the stored capacity, shape (rows, 11).
        actual: The observation as a fraction of the stored capacity.

    Returns:
        The columns of `LOSS_COLUMNS`: the 11-level quantile score `crps`, the median's absolute
        error `mae`, the pinball losses at q01, q05, q95, and q99, their upper-tail mean `tail`
        (T), and the indicators of the observation at or below q01, q05, q95, q99, below q01, and
        above q99.
    """
    d = actual[:, None] - quantiles
    pinball = 100.0 * np.maximum(LEVELS * d, (LEVELS - 1.0) * d)
    return {
        "crps": pinball.mean(axis=1),
        "mae": 100.0 * np.abs(d[:, 5]),
        "pin01": pinball[:, 0],
        "pin05": pinball[:, 1],
        "pin95": pinball[:, 9],
        "pin99": pinball[:, 10],
        "tail": 0.5 * (pinball[:, 9] + pinball[:, 10]),
        "le01": (actual <= quantiles[:, 0]).astype(float),
        "le05": (actual <= quantiles[:, 1]).astype(float),
        "le95": (actual <= quantiles[:, 9]).astype(float),
        "le99": (actual <= quantiles[:, 10]).astype(float),
        "lt01": (actual < quantiles[:, 0]).astype(float),
        "gt99": (actual > quantiles[:, 10]).astype(float),
    }


def align(*, base: pl.DataFrame, served: pl.DataFrame) -> np.ndarray:
    """Return the served quantiles on the base rows as fractions of stored capacity, (rows, 11).

    Args:
        base: The headline rows, in the order the result must follow.
        served: The served forecast, one row per key.

    Returns:
        An array of shape (rows, 11).

    Raises:
        ValueError: If a base row has no served row.
    """
    joined = base.select(KEYS).join(
        served.select(*KEYS, *paths.QUANTILES), on=KEYS, how="left", validate="1:1"
    )
    if joined["q50"].null_count():
        msg = f"{joined['q50'].null_count()} headline rows have no row in the served forecast"
        raise ValueError(msg)
    values = joined.select(list(paths.QUANTILES)).to_numpy().astype(np.float64)
    return values / base["capacity_mw"].to_numpy()[:, None]


def day_peaks(*, served: pl.DataFrame) -> pl.DataFrame:
    """Return the largest q99 (MW) of each farm's day-ahead valid date, over every half-hour."""
    return (
        served.with_columns(
            days=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
            / 1440.0,
            valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date(),
        )
        .filter(
            (pl.col("days") >= DAY_AHEAD_HOURS[0] / 24.0)
            & (pl.col("days") < DAY_AHEAD_HOURS[1] / 24.0)
        )
        .group_by(FARM_DAY)
        .agg(q99_peak_mw=pl.col("q99").cast(pl.Float64).max())
    )


def read_served(*, path: Path, headline_end: datetime) -> pl.DataFrame:
    """Return a served forecast's rows with valid time before `headline_end`, in the Int8 layout."""
    return (
        pl.scan_parquet(path)
        .filter(pl.col("valid_time") < headline_end)
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "valid_time",
            "nwp_init_time",
            "power_fcst_init_time",
            *paths.QUANTILES,
        )
        .collect()
    )
