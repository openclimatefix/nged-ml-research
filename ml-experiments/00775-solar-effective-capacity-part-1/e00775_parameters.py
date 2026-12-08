# ruff: noqa: E402
"""Compute the capacity parameters of arms A, B, and C from cleaned power before each refit.

Every parameter is computed per farm f and refit r from cleaned power (`studies.power.scan_power`)
with time before r only, and "day" means a UTC calendar day. Each function filters `time < refit`
itself and returns the latest timestamp it read, which `main` asserts is before the refit, so a row
after the refit cannot reach a parameter even when the caller passes one.

- **`capacity_before`:** the 99.9th percentile of all non-null half-hours over the 730 days before
  r, as `e00666_common.capacity_before` computes it; the fits' divisor. `main` checks that this
  module's own percentile equals experiment 666's function.
- **Arm A's margin m_r:** for each farm with cleaned power from r - 1,095 days, cap' is the 99.9th
  percentile of all non-null half-hours over [r - 1,095 d, r - 365 d), and e(m) is the share of
  the daylight half-hours with non-null power in the held-out year [r - 365 d, r) whose power
  exceeds m times cap'. m_r is the smallest value on the grid 1.000, 1.005, ..., 1.300 at which the
  pooled share (the sum of exceedances over the sum of daylight half-hours, which weights each farm
  by its daylight half-hours) is at most 0.05%; if none qualifies, m_r is 1.300 and `m_met` is
  False. One margin per refit serves all six farms.
- **Arm B's clip c:** for each day in [r - 730 d, r) with at least 3 non-null half-hours, the day's
  third-highest half-hour of power; c is the largest of those values divided by `capacity_before`,
  and at least 1.0.
- **Arm C's spread sigma:** the sample standard deviation (one degree of freedom removed) of the log
  of the 99.9th percentile of all non-null half-hours in each non-overlapping 365-day block
  [r - 365 d, r), [r - 730 d, r - 365 d), and so on back to the start of the cleaned record,
  counting only blocks with at least 80% of their daylight half-hours present. A farm with fewer
  than 3 such blocks takes the median sigma of the other farms at that refit.

A half-hour is daylight when the sun is above the horizon at its midpoint (the apparent zenith at
the stamp minus 15 minutes is below 90 degrees), the rule of `e00742_export.night_mask`.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug> \
        .venv/bin/python ml-experiments/00775-*/e00775_parameters.py [--refits 2025-11-01]
"""

import argparse
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00775_common as paths
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites
from studies.solar import zenith

CAPACITY_QUANTILE: Final[float] = 0.999
"""The percentile of every capacity-like statistic: experiment 666's `CAPACITY_QUANTILE`."""
CAPACITY_DAYS: Final[int] = 730
MARGIN_HISTORY_DAYS: Final[int] = 1095
YEAR_DAYS: Final[int] = 365
MIN_DAY_HALF_HOURS: Final[int] = 3
MIN_BLOCK_PRESENCE: Final[float] = 0.8
MIN_BLOCKS: Final[int] = 3
FALLBACK_MARGIN: Final[float] = 1.3


@dataclass(frozen=True)
class MarginCounts:
    """One farm's exceedance counts on the held-out year, for every margin on the grid."""

    exceed: np.ndarray
    daylight_half_hours: int
    latest: datetime


def before(*, power: pl.DataFrame, refit: datetime) -> pl.DataFrame:
    """Return the non-null half-hours with time before `refit`, sorted by time."""
    return power.drop_nulls("power").filter(pl.col("time") < refit).sort("time")


def daylight_mask(*, times: pl.Series, latitude: float, longitude: float) -> np.ndarray:
    """Return True where the sun is above the horizon at the middle of each half-hour."""
    if len(times) == 0:
        return np.zeros(0, dtype=bool)
    middle = times.dt.offset_by("-15m")
    return np.asarray(zenith(stamps=middle, latitude=latitude, longitude=longitude)) < 90.0


def percentile(*, values: np.ndarray) -> float:
    """Return the 99.9th percentile that experiment 666's `capacity_before` uses."""
    return float(np.quantile(values, CAPACITY_QUANTILE))


def window_values(*, power: pl.DataFrame, start: datetime, end: datetime) -> pl.DataFrame:
    """Return the rows in [start, end)."""
    return power.filter((pl.col("time") >= start) & (pl.col("time") < end))


def capacity_before_mw(*, power: pl.DataFrame, refit: datetime) -> tuple[float, datetime]:
    """Return the 99.9th percentile over the 730 days before `refit` and the latest time read."""
    rows = window_values(
        power=before(power=power, refit=refit),
        start=refit - timedelta(days=CAPACITY_DAYS),
        end=refit,
    )
    return percentile(values=rows["power"].to_numpy()), rows["time"].max()  # ty: ignore[invalid-explicit-return]


def margin_counts(
    *, power: pl.DataFrame, refit: datetime, latitude: float, longitude: float
) -> MarginCounts | None:
    """Return a farm's exceedance counts per margin, or None if it lacks 1,095 days of history."""
    history = before(power=power, refit=refit)
    if history.height == 0 or history["time"].min() > refit - timedelta(days=MARGIN_HISTORY_DAYS):  # ty: ignore[unsupported-operator]
        return None
    earlier = window_values(
        power=history,
        start=refit - timedelta(days=MARGIN_HISTORY_DAYS),
        end=refit - timedelta(days=YEAR_DAYS),
    )
    held_out = window_values(power=history, start=refit - timedelta(days=YEAR_DAYS), end=refit)
    if earlier.height == 0 or held_out.height == 0:
        return None
    cap = percentile(values=earlier["power"].to_numpy())
    mask = daylight_mask(times=held_out["time"], latitude=latitude, longitude=longitude)
    values = np.sort(held_out["power"].to_numpy()[mask])
    exceed = np.array(
        [len(values) - np.searchsorted(values, m * cap, side="right") for m in paths.MARGIN_STEPS]
    )
    return MarginCounts(
        exceed=exceed,
        daylight_half_hours=len(values),
        latest=max(earlier["time"].max(), held_out["time"].max()),  # ty: ignore[invalid-argument-type]
    )


def pooled_margin(*, counts: list[MarginCounts]) -> tuple[float, bool, np.ndarray]:
    """Return m_r, whether the 0.05% limit was met, and the pooled share at every grid value."""
    total = sum(c.daylight_half_hours for c in counts)
    if total == 0:
        msg = "no farm has daylight half-hours in the held-out year"
        raise ValueError(msg)
    share = sum(c.exceed for c in counts) / total
    ok = np.flatnonzero(share <= paths.MARGIN_SHARE_MAX)
    if len(ok) == 0:
        return FALLBACK_MARGIN, False, share  # ty: ignore[invalid-explicit-return]
    return paths.MARGIN_STEPS[int(ok[0])], True, share  # ty: ignore[invalid-explicit-return]


def clip_ratio(
    *, power: pl.DataFrame, refit: datetime, capacity_mw: float
) -> tuple[float, datetime]:
    """Return arm B's clip c (at least 1.0) and the latest time read.

    The day's third-highest half-hour drops a spike of one or two half-hours; c is the largest of
    those values over `capacity_mw`, the 730-day 99.9th percentile.
    """
    rows = window_values(
        power=before(power=power, refit=refit),
        start=refit - timedelta(days=CAPACITY_DAYS),
        end=refit,
    )
    third = (
        rows.with_columns(day=pl.col("time").dt.date())
        .group_by("day")
        .agg(
            n=pl.len(),
            third=pl.col("power")
            .sort(descending=True)
            .get(MIN_DAY_HALF_HOURS - 1, null_on_oob=True),
        )
        .filter(pl.col("n") >= MIN_DAY_HALF_HOURS)
    )
    if third.height == 0:
        return 1.0, rows["time"].max()  # ty: ignore[invalid-explicit-return]
    return max(float(third["third"].max()) / capacity_mw, 1.0), rows["time"].max()  # ty: ignore[invalid-argument-type, invalid-explicit-return]


def spread(
    *, power: pl.DataFrame, refit: datetime, latitude: float, longitude: float
) -> tuple[float | None, int, datetime]:
    """Return arm C's sigma (None below 3 blocks), the block count, and the latest time read."""
    history = before(power=power, refit=refit)
    first = history["time"].min()
    logs: list[float] = []
    latest = history["time"].min()
    block = 0
    while refit - timedelta(days=YEAR_DAYS * block) > first:  # ty: ignore[unsupported-operator]
        end = refit - timedelta(days=YEAR_DAYS * block)
        start = end - timedelta(days=YEAR_DAYS)
        rows = window_values(power=history, start=start, end=end)
        block += 1
        if rows.height == 0:
            continue
        grid = pl.datetime_range(
            start, end - timedelta(minutes=30), interval="30m", time_zone="UTC", eager=True
        )
        expected = int(daylight_mask(times=grid, latitude=latitude, longitude=longitude).sum())
        present = int(
            daylight_mask(times=rows["time"], latitude=latitude, longitude=longitude).sum()
        )
        if expected == 0 or present < MIN_BLOCK_PRESENCE * expected:
            continue
        logs.append(float(np.log(percentile(values=rows["power"].to_numpy()))))
        latest = max(latest, rows["time"].max())  # ty: ignore[invalid-argument-type]
    if len(logs) < MIN_BLOCKS:
        return None, len(logs), latest  # ty: ignore[invalid-explicit-return]
    return float(np.std(logs, ddof=1)), len(logs), latest  # ty: ignore[invalid-explicit-return]


def parameter_table(
    *, power: pl.DataFrame, sites: pl.DataFrame, refits: list[datetime]
) -> pl.DataFrame:
    """Return the parameters of every farm and refit; assert no statistic read a row from `refit`.

    Args:
        power: The farms' cleaned power with `time_series_id`, `time`, and `power`.
        sites: The farms with `time_series_id`, `site`, `latitude`, `longitude`, and
            `effective_capacity_mw`.
        refits: The refit instants.

    Returns:
        One row per farm and refit.

    Raises:
        AssertionError: If a parameter read power at or after its refit.
    """
    rows: list[dict[str, object]] = []
    for refit in refits:
        per_farm = {}
        for site in sites.iter_rows(named=True):
            farm_power = power.filter(pl.col("time_series_id") == site["time_series_id"])
            cap, latest_cap = capacity_before_mw(power=farm_power, refit=refit)
            clip, latest_clip = clip_ratio(power=farm_power, refit=refit, capacity_mw=cap)
            sigma, n_blocks, latest_sigma = spread(
                power=farm_power,
                refit=refit,
                latitude=site["latitude"],
                longitude=site["longitude"],
            )
            counts = margin_counts(
                power=farm_power,
                refit=refit,
                latitude=site["latitude"],
                longitude=site["longitude"],
            )
            per_farm[site["time_series_id"]] = (
                site,
                cap,
                clip,
                sigma,
                n_blocks,
                counts,
                (latest_cap, latest_clip, latest_sigma),
            )
        margin, met, share = pooled_margin(
            counts=[v[5] for v in per_farm.values() if v[5] is not None]
        )
        index = paths.MARGIN_STEPS.index(margin)
        sigmas = {k: v[3] for k, v in per_farm.items() if v[3] is not None}
        for ts_id, (site, cap, clip, sigma, n_blocks, counts, latest) in per_farm.items():
            others = [s for k, s in sigmas.items() if k != ts_id]
            if sigma is None:
                if not others:
                    msg = f"refit {refit:%Y-%m-%d}: no farm has {MIN_BLOCKS} blocks for sigma"
                    raise ValueError(msg)
                sigma_value, fallback = float(np.median(others)), True
            else:
                sigma_value, fallback = sigma, False
            latest_all = [*latest, *([counts.latest] if counts is not None else [])]
            if max(latest_all) >= refit:
                msg = f"refit {refit:%Y-%m-%d}: a parameter read power at {max(latest_all)}"
                raise AssertionError(msg)
            rows.append(
                {
                    "time_series_id": ts_id,
                    "site": site["site"],
                    "refit": refit,
                    "capacity_before_mw": cap,
                    "old_mw": site["effective_capacity_mw"],
                    "m": margin,
                    "m_met": met,
                    "pooled_share_at_m": float(share[index]),
                    "farm_share_at_m": (
                        None
                        if counts is None
                        else float(counts.exceed[index] / max(counts.daylight_half_hours, 1))
                    ),
                    "clip": clip,
                    "sigma": sigma_value,
                    "sigma_blocks": n_blocks,
                    "sigma_fallback": fallback,
                    "latest_read": max(latest_all),
                }
            )
    return pl.DataFrame(rows).with_columns(
        pl.col("time_series_id").cast(pl.Int32),
        pl.col("refit").cast(pl.Datetime("us", "UTC")),
        pl.col("latest_read").cast(pl.Datetime("us", "UTC")),
    )


def read_power(*, ids: list[int], before_time: datetime) -> pl.DataFrame:
    """Return the cleaned power of `ids` strictly before `before_time`."""
    return (
        scan_power()
        .filter(pl.col("time_series_id").is_in(ids) & (pl.col("time") < before_time))
        .select("time_series_id", "time", "power")
        .collect()
    )


def read_parameters() -> pl.DataFrame:
    """Return the stored parameter table."""
    return pl.read_parquet(paths.PARAMETERS_PATH)


def main() -> None:
    """Compute the parameters, cross-check `capacity_before`, print the table, and write it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    args = parser.parse_args()
    refits = [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
    sites = pv_sites()
    power = read_power(ids=sites["time_series_id"].to_list(), before_time=max(refits))
    table = parameter_table(power=power, sites=sites, refits=refits)
    for row in table.iter_rows(named=True):
        reference = common.capacity_before(
            time_series_id=row["time_series_id"], refit=row["refit"], old_mw=row["old_mw"]
        )["new_mw"]
        if abs(reference - row["capacity_before_mw"]) > 1e-9 * reference:
            msg = "capacity_before differs from experiment 666's for a farm"
            raise AssertionError(msg)
    print(
        "## Parameters per farm and refit (interim; capacity in MW is private, so this table "
        "prints ratios, and each farm by its private chart label)"
    )
    labels = paths.farm_labels(time_series_ids=sites["time_series_id"].to_list())
    shown = table.with_columns(
        farm=pl.col("time_series_id").replace_strict(labels, return_dtype=pl.String),
        capacity_over_stored=pl.col("capacity_before_mw") / pl.col("old_mw"),
        clip_over_capacity=pl.col("clip"),
    ).select(
        "farm",
        "refit",
        "capacity_over_stored",
        "m",
        "m_met",
        "pooled_share_at_m",
        "farm_share_at_m",
        "clip_over_capacity",
        "sigma",
        "sigma_blocks",
        "sigma_fallback",
    )
    with pl.Config(tbl_rows=60, tbl_cols=20):
        print(shown.sort("refit", "farm"))
    print(f"latest power read per parameter: before each refit (max {table['latest_read'].max()})")
    paths.PARAMETERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.PARAMETERS_PATH.with_suffix(".tmp")
    table.write_parquet(tmp)
    tmp.rename(paths.PARAMETERS_PATH)
    print(f"wrote {paths.PARAMETERS_PATH}", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
