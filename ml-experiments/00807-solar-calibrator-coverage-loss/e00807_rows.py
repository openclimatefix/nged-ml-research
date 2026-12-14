"""Build experiment 807's calibration rows: A2's 13-level quantiles joined to the scored rows.

One row is one daylight half-hour of one farm on one 00 UTC run. The rows are experiment 792's
scored
rows (`e00792_score.base_rows`: sun at least 5 degrees up, observed power present, the data gap
dropped) for the 25 origin months 2024-10 to 2026-11, joined to the seed-averaged 13-level A2
quantiles of the refit of the run's own month (`e00807_a2_predict`), the four ENS standard
deviations of the run, and the ENS total cloud cover of the run (mean, standard deviation, and a
presence flag).

Every input of a row is known at the row's origin: the A2 quantiles come from the origin's ENS, the
standard deviations and the cloud cover are the ENS members of the same run, and the lead and the
sun elevation need no data. The columns that carry a value of the future are `actual` (the target)
and `cap_mw`, which only scale the target.
"""

from datetime import UTC, date, datetime, timedelta
from typing import Final

import e00788_decompose as e788
import e00792_common as p792
import e00792_score as e792
import e00807_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = paths.KEYS
ALL_MONTHS: Final[tuple[date, ...]] = tuple(r.date() for r in paths.ALL_REFITS)
INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "q50_frac",
    *(f"off_{q}" for q in paths.QUANTILES if q != "q50"),
    *paths.SPREAD_COLUMNS,
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
)
"""The 21 input columns of the calibrator, in order."""
MONTH_COLUMNS: Final[tuple[str, ...]] = ("doy_sin", "doy_cos")
CLOUD_INPUTS: Final[tuple[str, ...]] = ("tcc_mean", "tcc_sd", "has_tcc")
CLOUD_STANDARDISED: Final[tuple[str, ...]] = ("tcc_mean", "tcc_sd")
FLAG_COLUMN: Final[str] = "has_tcc"
assert len(INPUT_COLUMNS) == 21
assert paths.QUANTILES[paths.MEDIAN_INDEX] == "q50"


def columns_for(*, use_month: bool, cloud: bool) -> list[str]:
    """Return the input columns an arm reads, in the table's order."""
    base = [c for c in INPUT_COLUMNS if use_month or c not in MONTH_COLUMNS]
    return [*base, *CLOUD_INPUTS] if cloud else base


def a2_table(*, refit: datetime) -> pl.DataFrame:
    """Return the 13-level A2 table of one refit's own month of runs."""
    return pl.read_parquet(paths.a2_path(refit=refit)).with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )


def side_table(*, sites: list[str]) -> pl.DataFrame:
    """Return the four ENS standard deviations and the cloud columns of every run and half-hour."""
    return pl.concat(
        [
            pl.read_parquet(
                p792.input_path(site=site),
                columns=[*KEYS, *paths.SPREAD_COLUMNS, *paths.CLOUD_COLUMNS],
            ).with_columns(pl.col("time_series_id").cast(pl.Int8))
            for site in sites
        ]
    )


def scored_rows_between(
    *, refits: list[datetime], sites: list[str], low: float, high: float
) -> pl.DataFrame:
    """Return the rows of experiment 792's cleaning with the sun between `low` and `high` degrees.

    This is `e00792_score.base_rows` with the elevation band as arguments. Over the band 5 to 90
    degrees it returns `base_rows`' rows (a check compares the two on real files).

    Args:
        refits: The first days of the origin months.
        sites: The farms.
        low: The lowest sun elevation kept, in degrees (inclusive).
        high: The highest sun elevation kept, in degrees (exclusive).

    Returns:
        The rows with `month_start`, `cap_mw`, `actual`, `block`, and `lead_hours`.
    """
    meta = pv_sites().filter(pl.col("site").is_in(sites))
    capacity = meta.select(pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw")
    observed = e788.observed_power().rename({"valid_time": "time"})
    last_observed = observed.select(pl.col("time").max()).item()
    inputs = pl.concat(
        [
            pl.read_parquet(
                p792.input_path(site=site),
                columns=["time_series_id", "init_time", "time", "elevation_deg"],
            )
            for site in sites
        ]
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    pieces = []
    for refit in refits:
        end = datetime.combine(
            p792.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
        )
        month = inputs.filter(
            (pl.col("init_time") >= refit)
            & (pl.col("init_time") < end)
            & (pl.col("init_time") <= p792.LAST_INIT)
        )
        pieces.append(month.with_columns(month_start=pl.lit(refit.date())))
    frame = (
        pl.concat(pieces)
        .join(capacity, on="time_series_id")
        .join(observed, on=["time_series_id", "time"], how="inner")
        .filter(
            (pl.col("elevation_deg") >= low)
            & (pl.col("elevation_deg") < high)
            & ~pl.col("init_time").dt.date().is_between(e788.GAP_FIRST, e788.GAP_LAST)
            & (pl.col("init_time") + pl.duration(hours=e788.HORIZON_HOURS) <= last_observed)
        )
    )
    return frame.with_columns(
        block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=e792.N_BLOCKS - 1),
        lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0,
    )


def join_inputs(
    *, rows: pl.DataFrame, refits: list[datetime] | tuple[datetime, ...], sites: list[str]
) -> pl.DataFrame:
    """Join the 13-level A2 quantiles, the spreads, and the cloud columns onto scored rows.

    Raises:
        ValueError: If a row has no A2 forecast, or an input is null or NaN.
    """
    served = pl.concat([a2_table(refit=r) for r in refits])
    joined = (
        rows.join(served, on=KEYS, how="left", validate="1:1")
        .join(side_table(sites=sites), on=KEYS, how="left", validate="1:1")
        .sort(KEYS)
    )
    for column in ("new_mw", "q50", *paths.SPREAD_COLUMNS, "has_tcc"):
        bad = joined.select(
            (pl.col(column).is_null() | pl.col(column).is_nan()).sum().alias("n")
        ).item()
        if bad:
            msg = f"{bad} rows have a null or NaN {column}"
            raise ValueError(msg)
    present_bad = joined.filter(
        (pl.col("has_tcc") == 1.0) & (pl.col("tcc_mean").is_null() | pl.col("tcc_mean").is_nan())
    ).height
    if present_bad:
        msg = f"{present_bad} rows flagged as holding cloud cover have no cloud value"
        raise ValueError(msg)
    return joined.with_columns(
        tcc_mean=pl.when(pl.col("has_tcc") == 1.0).then(pl.col("tcc_mean")).otherwise(None),
        tcc_sd=pl.when(pl.col("has_tcc") == 1.0).then(pl.col("tcc_sd")).otherwise(None),
    )


def calibration_rows(
    *, refits: tuple[datetime, ...] | list[datetime], sites: list[str]
) -> pl.DataFrame:
    """Return the scored rows of the origin months with A2's 13 quantiles, spreads, and cloud."""
    rows = e792.base_rows(refits=list(refits), sites=sites)
    return join_inputs(rows=rows, refits=refits, sites=sites)


def low_sun_rows(*, refits: list[datetime], sites: list[str]) -> pl.DataFrame:
    """Return the rows with the sun 0 to 5 degrees up, with A2's 13-level quantiles."""
    rows = scored_rows_between(refits=refits, sites=sites, low=0.0, high=paths.MIN_ELEVATION_DEG)
    return join_inputs(rows=rows, refits=refits, sites=sites)


def feature_frame(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the 24 input columns (before standardising) of the rows, as plain floats.

    Cloud mean and spread are NaN where the run holds no cloud cover; the calibrator sets both to
    zero after standardising on the cloud-present training rows.
    """
    nm = pl.col("new_mw")
    doy = pl.col("time").dt.ordinal_day().cast(pl.Float64) * (2.0 * np.pi / 366.0)
    return rows.select(
        q50_frac=pl.col("q50") / nm,
        **{f"off_{q}": (pl.col(q) - pl.col("q50")) / nm for q in paths.QUANTILES if q != "q50"},
        **{c: pl.col(c) for c in paths.SPREAD_COLUMNS},
        lead_scaled=pl.col("lead_hours") / paths.MAX_LEAD_HOURS,
        elevation_deg=pl.col("elevation_deg"),
        doy_sin=doy.sin(),
        doy_cos=doy.cos(),
        tcc_mean=pl.col("tcc_mean") / 100.0,
        tcc_sd=pl.col("tcc_sd") / 100.0,
        has_tcc=pl.col("has_tcc"),
    ).cast(pl.Float64)


def split_fold(
    *, rows: pl.DataFrame, fold_month: date
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the training, stopping, and test rows of one fold.

    The training pool holds rows whose run is in an earlier month than the fold's and whose valid
    time is before the fold's refit minus one day. The stopping rows are the pool's last 61 days of
    valid time, and the training rows are the rest of the pool.

    Args:
        rows: The calibration rows of every month.
        fold_month: The first day of the scored origin month.

    Returns:
        The training rows, the stopping rows, and the test rows (the runs of the fold's month).
    """
    refit = paths.month_start(month=fold_month)
    last_valid = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    stop_start = last_valid - timedelta(days=paths.STOP_WINDOW_DAYS)
    pool = rows.filter((pl.col("month_start") < fold_month) & (pl.col("time") < last_valid))
    train = pool.filter(pl.col("time") < stop_start)
    stop = pool.filter(pl.col("time") >= stop_start)
    test = rows.filter(pl.col("month_start") == fold_month)
    return train, stop, test


def cloud_run_days(*, fitting_rows: pl.DataFrame) -> int:
    """Return the number of run-days (00 UTC runs) with cloud cover among the fitting rows."""
    return int(fitting_rows.filter(pl.col("has_tcc") == 1.0)["init_time"].n_unique())


def tc_months(*, rows: pl.DataFrame, folds: tuple[date, ...]) -> dict[str, dict[str, object]]:
    """Return, per fold, the cloud run-days among the fitting rows and whether the fold is in Tc.

    The fitting rows exclude the stopping rows. A fold is in Tc when it has at least
    `MIN_CLOUD_RUN_DAYS` run-days with cloud.
    """
    out: dict[str, dict[str, object]] = {}
    for fold in folds:
        train, stop, _ = split_fold(rows=rows, fold_month=fold)
        days = cloud_run_days(fitting_rows=train)
        out[f"{fold:%Y-%m}"] = {
            "cloud_run_days_fitting": days,
            "cloud_run_days_stopping": cloud_run_days(fitting_rows=stop),
            "in_tc": days >= paths.MIN_CLOUD_RUN_DAYS,
            "fitting_rows": train.height,
        }
    return out


def permute_cloud(*, frame: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, dict[str, float]]:
    """Return `frame` with the cloud of each cloud-present run-day taken from another run-day.

    The cloud-present run-days of `frame` (one split: training rows, stopping rows, or the test
    month) are put in a random order, and each run-day reads the cloud of the next run-day in that
    order (a cycle, so no run-day keeps its own cloud). A row keeps its farm, its lead (hence its
    half-hour of day), and its presence flag; a row whose donor run-day holds no row of the same
    farm and lead gets no cloud value (NaN, standardised to zero), as a row without cloud does.

    Args:
        frame: One split's rows.
        seed: The permutation seed, recorded in the fit's history.

    Returns:
        The rows with permuted `tcc_mean` and `tcc_sd`, and the share of cloud-present rows with no
        donor row.
    """
    present = frame.filter(pl.col("has_tcc") == 1.0)
    runs = present["init_time"].unique().sort().to_list()
    n = len(runs)
    if n < 2:
        return frame, {"run_days": float(n), "no_donor_share": 0.0, "permuted": 0.0}
    order = np.random.default_rng(seed).permutation(n)
    donor_of = {runs[order[i]]: runs[order[(i + 1) % n]] for i in range(n)}
    donors = present.select(
        "time_series_id",
        "lead_hours",
        donor_run=pl.col("init_time"),
        donor_mean=pl.col("tcc_mean"),
        donor_sd=pl.col("tcc_sd"),
    )
    keyed = frame.with_columns(
        donor_run=pl.col("init_time").replace_strict(
            donor_of, default=None, return_dtype=pl.Datetime("us", "UTC")
        ),
        _row=pl.int_range(pl.len()),
    )
    joined = keyed.join(
        donors, on=["time_series_id", "donor_run", "lead_hours"], how="left", validate="m:1"
    ).sort("_row")
    flagged = pl.col("has_tcc") == 1.0
    out = joined.with_columns(
        tcc_mean=pl.when(flagged).then(pl.col("donor_mean")).otherwise(pl.col("tcc_mean")),
        tcc_sd=pl.when(flagged).then(pl.col("donor_sd")).otherwise(pl.col("tcc_sd")),
    ).drop("donor_run", "donor_mean", "donor_sd", "_row")
    missing = int(joined.filter(flagged & pl.col("donor_mean").is_null()).height)
    share = missing / max(int(present.height), 1)
    return out, {"run_days": float(n), "no_donor_share": share, "permuted": 1.0}


def recent_weights(*, train: pl.DataFrame, fold_month: date) -> tuple[np.ndarray, float]:
    """Return the recency weights of the training rows (mean 1) and their effective sample size.

    The weight of a row is 0.5 to the power (age in days / 120), where age is the days between the
    row's valid time and the fold's refit.
    """
    refit = paths.month_start(month=fold_month)
    age = ((refit - train["time"]).dt.total_seconds() / 86_400.0).to_numpy()
    raw = np.power(0.5, age / paths.RECENT_HALF_LIFE_DAYS)
    weights = raw / raw.mean()
    ess = float(weights.sum() ** 2 / (weights**2).sum())
    return weights, ess


def zero_mask(*, rows: pl.DataFrame) -> np.ndarray:
    """Return True for rows whose observed power is exactly zero."""
    return (rows["actual"] == 0.0).to_numpy()


def drop_zero_rows(*, frame: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Return the rows without exact-zero observed power, and how many were removed."""
    keep = frame.filter(pl.col("actual") != 0.0)
    return keep, frame.height - keep.height


def zero_report(*, rows: pl.DataFrame) -> dict[str, object]:
    """Return the counts of exact-zero daylight rows: by month, by farm rank, and by farm-day share.

    Rows are first reduced to one per farm and valid time, so a half-hour seen by several runs
    counts
    once. Farms are ranked by their share of zero rows and carry no identifier.

    Args:
        rows: The scored rows (sun at least 5 degrees up).

    Returns:
        The counts under the keys `by_month`, `by_farm_rank`, and `by_farm_day`.
    """
    unique = rows.unique(subset=["time_series_id", "time"]).with_columns(
        zero=pl.col("actual") == 0.0,
        date=pl.col("time").dt.date(),
        month=pl.col("time").dt.strftime("%Y-%m"),
    )
    by_month = (
        unique.group_by("month")
        .agg(
            half_hours=pl.len(),
            zero_5deg=pl.col("zero").sum(),
            zero_10deg=(pl.col("zero") & (pl.col("elevation_deg") >= 10.0)).sum(),
        )
        .sort("month")
    )
    by_farm = (
        unique.group_by("time_series_id")
        .agg(share=pl.col("zero").mean(), zeros=pl.col("zero").sum())
        .sort("share", descending=True)
    )
    days = (
        unique.group_by("time_series_id", "date")
        .agg(half_hours=pl.len(), zeros=pl.col("zero").sum())
        .with_columns(share=pl.col("zeros") / pl.col("half_hours"))
    )
    heavy = days.filter(pl.col("share") >= 0.8)
    return {
        "by_month": by_month.to_dicts(),
        "by_farm_rank": {
            f"rank_{i + 1}": float(v) for i, v in enumerate(by_farm["share"].to_list())
        },
        "by_farm_day": {
            "farm_days": int(days.height),
            "farm_days_with_80_percent_zeros": int(heavy.height),
            "zero_half_hours_in_those_days": int(heavy["zeros"].sum()),
            "zero_half_hours_in_all_days": int(days["zeros"].sum()),
        },
        "rule": "sun at least 5 degrees up and observed power exactly 0 after cleaning",
    }


def all_sites() -> list[str]:
    """Return the six solar farms' site names."""
    return pv_sites()["site"].to_list()
