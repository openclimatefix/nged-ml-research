"""Choose experiment 745's example farm-days by the rule written before any fit.

The rule uses observed power and experiment 666's stored ENS summaries only, never a forecast of
any arm. A farm-day is a UTC day at one farm: the 48 half-hours whose end label lies after 00:00 and
at or before 24:00 UTC. A farm-day is eligible when every half-hour is observed (finite power in
the backtest's ground truth) and, for wind, none lies in experiment 210's idle mask. The ground
truth of the solar farms leaves most night half-hours from April onwards empty, so a solar farm-day
is eligible when every half-hour with the sun up at its midpoint is observed; this amends the
pre-registered rule, before any fit, because no solar day from April to October would otherwise be
eligible. Eligible days
run from 2025-11-02 (the first day with a day-ahead forecast from the 12:00 UTC origin of the day
before) to 2026-06-30, because no valid time from 2026-07-01 may be looked at before a finalist is
scored. Seasons are December to February, March to May, June to August, and September to November,
so June stands for summer and November for autumn. Ties go to the earliest day, and a farm-day
already chosen is skipped for the next candidate.

- **Solar, 12 days.** For each season: the clear day (the highest clear-sky index, observed energy
  over clear-sky energy, the clear-sky power being capacity times the Haurwitz clear-sky shortwave
  as pvlib defines it, at each half-hour's midpoint, over 1,000 W/m2), the cloudy day (the lowest
  index of at least 0.05), and the broken-cloud day (the largest mean absolute half-hourly change
  of observed power over capacity at half-hours with the sun up at the midpoint, among days with an
  index from 0.3 to 0.7).
- **Wind, 8 days.** The ramp up and the ramp down (the largest rise and fall over 6 hours of the
  6-hour rolling mean of observed power over capacity, both ends inside the day); the frontal
  passage (the largest change over 6 hours in the ensemble-mean 100 m wind direction of the 00 UTC
  run of the day before, read from experiment 666's stored summaries at leads of 24 to 48 hours,
  with an ensemble-mean 100 m speed of at least 6 m/s at both ends); the calm spell (the lowest
  daily mean of observed power over capacity); and for each season the day whose daily mean is
  closest to the median of that season's eligible farm-days.

The chosen farm-days go to the private file `example_days.parquet` in experiment 745's data
folder. The script prints only the criterion, the season, the month and year, and the farm's chart
label (solar: experiment 742's private letters A to F; wind: letters A to C drawn once with the
operating system's random source and kept in the private `wind_labels.json`), and the file's
SHA-256, so the choice can be committed without dates.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        uv run --no-sync python ml-experiments/00745-*/e00745_example_days.py
"""

import hashlib
import json
import os
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_wind_fit as wind_fit
import e00743_common as e743  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_kinks as kinks
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites, wind_sites
from studies.solar import zenith

paths.require_attributes(
    required={
        common: ("FEATURE_DIR",),
        wind_fit: ("MASK_PATH",),
        e743: ("farm_labels",),
        kinks: ("BACKTEST_DIR",),
    }
)

FIRST_DAY: Final[date] = date(2025, 11, 2)
LAST_DAY: Final[date] = date(2026, 6, 30)
SEASONS: Final[dict[int, str]] = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}
HALF_HOURS: Final[int] = 48
WINDOW: Final[int] = 12
"""Six hours of half-hours."""
FRONT_SPEED: Final[float] = 6.0
OUT_PATH: Final[Path] = paths.DATA_DIR / "example_days.parquet"
WIND_LABELS_PATH: Final[Path] = paths.DATA_DIR / "wind_labels.json"


def observed(*, truth: str, ids: list[int]) -> pl.DataFrame:
    """Return the observed power over capacity per half-hour, with its UTC day."""
    capacity = pl.read_parquet(kinks.BACKTEST_DIR / "series_capacity.parquet").select(
        pl.col("time_series_id").cast(pl.Int32), scale=pl.col("capacity").cast(pl.Float64)
    )
    return (
        pl.read_parquet(kinks.BACKTEST_DIR / truth)
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
        .filter(pl.col("time_series_id").is_in(ids))
        .join(capacity, on="time_series_id")
        .with_columns(
            day=(pl.col("valid_time") - timedelta(minutes=30)).dt.date(),
            p=pl.when(pl.col("power").is_finite()).then(pl.col("power") / pl.col("scale")),
        )
        .filter(pl.col("day").is_between(FIRST_DAY, LAST_DAY))
        .sort("time_series_id", "valid_time")
    )


def complete_days(frame: pl.DataFrame) -> pl.DataFrame:
    """Return the farm-days with all 48 half-hours observed."""
    days = frame.group_by("time_series_id", "day").agg(n=pl.col("p").is_not_null().sum())
    return frame.join(
        days.filter(pl.col("n") == HALF_HOURS), on=["time_series_id", "day"], how="semi"
    )


def pick(
    *, scores: pl.DataFrame, column: str, highest: bool, chosen: set[tuple[int, date]]
) -> dict[str, object]:
    """Return the best farm-day by `column`, earliest on ties, skipping chosen farm-days."""
    ordered = scores.sort(column, "day", "time_series_id", descending=[highest, False, False])
    for row in ordered.iter_rows(named=True):
        key = (row["time_series_id"], row["day"])
        if key not in chosen:
            chosen.add(key)
            return row
    msg = f"no candidate left for {column}"
    raise ValueError(msg)


def solar_days(chosen: set[tuple[int, date]]) -> list[dict[str, object]]:
    """Return the 12 solar example days."""
    sites = pv_sites()
    frame = observed(truth="ground_truth_solar.parquet", ids=sites["time_series_id"].to_list())
    pieces = []
    for site in sites.iter_rows(named=True):
        part = frame.filter(pl.col("time_series_id") == site["time_series_id"])
        angle = zenith(
            stamps=part["valid_time"] - timedelta(minutes=15),
            latitude=site["latitude"],
            longitude=site["longitude"],
        )
        cos = np.cos(np.radians(np.asarray(angle)))
        clear = np.where(cos > 0, 1098.0 * cos * np.exp(-0.059 / np.maximum(cos, 1e-6)), 0.0)
        pieces.append(part.with_columns(clear=pl.Series(clear / 1000.0), up=pl.Series(cos > 0)))
    frame = pl.concat(pieces)
    gaps = frame.group_by("time_series_id", "day").agg(
        n=pl.len(), missing=(pl.col("up") & pl.col("p").is_null()).sum()
    )
    frame = frame.join(
        gaps.filter((pl.col("n") == HALF_HOURS) & (pl.col("missing") == 0)),
        on=["time_series_id", "day"],
        how="semi",
    )
    change = (pl.col("p") - pl.col("p").shift(1).over("time_series_id", "day")).abs()
    scores = (
        frame.with_columns(change=pl.when(pl.col("up")).then(change))
        .group_by("time_series_id", "day")
        .agg(
            index=pl.col("p").filter(pl.col("up")).sum() / pl.col("clear").sum(),
            broken=pl.col("change").mean(),
        )
        .with_columns(season=pl.col("day").dt.month().replace_strict(SEASONS))
    )
    out = []
    for season in ("winter", "spring", "summer", "autumn"):
        part = scores.filter(pl.col("season") == season)
        rows = {
            "clear": pick(scores=part, column="index", highest=True, chosen=chosen),
            "cloudy": pick(
                scores=part.filter(pl.col("index") >= 0.05),
                column="index",
                highest=False,
                chosen=chosen,
            ),
            "broken cloud": pick(
                scores=part.filter(pl.col("index").is_between(0.3, 0.7)),
                column="broken",
                highest=True,
                chosen=chosen,
            ),
        }
        out.extend(
            {"technology": "solar", "criterion": name, "season": season} | row
            for name, row in rows.items()
        )
    return out


def wind_days(chosen: set[tuple[int, date]]) -> list[dict[str, object]]:
    """Return the 8 wind example days."""
    sites = wind_sites()
    ids = sites["time_series_id"].to_list()
    mask = pl.read_parquet(wind_fit.MASK_PATH).select(
        pl.col("time_series_id").cast(pl.Int32), "valid_time", masked=pl.lit(value=True)
    )
    frame = (
        observed(truth="ground_truth_wind.parquet", ids=ids)
        .join(mask, on=["time_series_id", "valid_time"], how="left")
        .with_columns(p=pl.when(pl.col("masked").is_null()).then(pl.col("p")))
    )
    frame = complete_days(frame)
    rolling = pl.col("p").rolling_mean(WINDOW).over("time_series_id", "day")
    frame = frame.with_columns(rolling=rolling).with_columns(
        rise=pl.col("rolling") - pl.col("rolling").shift(WINDOW).over("time_series_id", "day")
    )
    scores = (
        frame.group_by("time_series_id", "day")
        .agg(up=pl.col("rise").max(), down=-pl.col("rise").min(), mean=pl.col("p").mean())
        .with_columns(season=pl.col("day").dt.month().replace_strict(SEASONS))
    )
    fronts = []
    for site in sites.iter_rows(named=True):
        summary = pl.read_parquet(common.FEATURE_DIR / f"{site['site']}.parquet").with_columns(
            run=pl.col("power_fcst_init_time") - timedelta(hours=common.RUN_TO_PUBLICATION_HOURS)
        )
        lead = (pl.col("valid_time") - pl.col("run")).dt.total_minutes() / 60.0
        part = (
            summary.filter(lead.is_between(24.0, 48.0))
            .with_columns(
                time_series_id=pl.lit(site["time_series_id"]).cast(pl.Int32),
                day=(pl.col("valid_time") - timedelta(minutes=30)).dt.date(),
                bearing=pl.arctan2(pl.col("dir_sin_mean"), pl.col("dir_cos_mean")),
            )
            .sort("valid_time")
        )
        turn = (pl.col("bearing") - pl.col("bearing").shift(WINDOW).over("day")).abs()
        part = part.with_columns(
            turn=pl.min_horizontal(turn, 2 * np.pi - turn) * 180 / np.pi,
            windy=(pl.col("speed100_mean") >= FRONT_SPEED)
            & (pl.col("speed100_mean").shift(WINDOW).over("day") >= FRONT_SPEED),
        )
        fronts.append(
            part.filter(pl.col("windy"))
            .group_by("time_series_id", "day")
            .agg(turn=pl.col("turn").max())
        )
    front_scores = pl.concat(fronts).join(
        scores.select("time_series_id", "day", "season"), on=["time_series_id", "day"], how="inner"
    )
    out = [
        {"criterion": "ramp up", "season": None}
        | pick(scores=scores, column="up", highest=True, chosen=chosen),
        {"criterion": "ramp down", "season": None}
        | pick(scores=scores, column="down", highest=True, chosen=chosen),
        {"criterion": "frontal passage", "season": None}
        | pick(scores=front_scores, column="turn", highest=True, chosen=chosen),
        {"criterion": "calm", "season": None}
        | pick(scores=scores, column="mean", highest=False, chosen=chosen),
    ]
    for season in ("winter", "spring", "summer", "autumn"):
        part = scores.filter(pl.col("season") == season)
        median = float(part["mean"].median())  # ty: ignore[invalid-argument-type]
        part = part.with_columns(distance=(pl.col("mean") - median).abs())
        out.append(
            {"criterion": "typical", "season": season}
            | pick(scores=part, column="distance", highest=False, chosen=chosen)
        )
    return [{"technology": "wind"} | row for row in out]


def wind_labels() -> dict[int, str]:
    """Return the private wind chart labels, drawing them once from the system's random source."""
    if WIND_LABELS_PATH.exists():
        return {int(k): v for k, v in json.loads(WIND_LABELS_PATH.read_text()).items()}
    ids = wind_sites()["time_series_id"].to_list()
    letters = ["A", "B", "C"]
    random.SystemRandom().shuffle(letters)
    labels = dict(zip(ids, letters, strict=True))
    WIND_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    WIND_LABELS_PATH.write_text(json.dumps({str(k): v for k, v in labels.items()}))
    return labels


def main() -> None:
    """Choose the example days, write them privately, and print the anonymised summary."""
    if OUT_PATH.exists():
        msg = f"{OUT_PATH} exists; the example days are chosen once"
        raise paths.RefuseOverwriteError(msg)
    chosen: set[tuple[int, date]] = set()
    rows = solar_days(chosen) + wind_days(chosen)
    table = pl.DataFrame(
        [
            {
                "technology": r["technology"],
                "criterion": r["criterion"],
                "season": r["season"],
                "time_series_id": int(r["time_series_id"]),  # ty: ignore[invalid-argument-type]
                "day": r["day"],
            }
            for r in rows
        ]
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(OUT_PATH)
    digest = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    solar_labels, wind = e743.farm_labels(), wind_labels()
    print(f"chosen {datetime.now(tz=UTC):%Y-%m-%d}; {OUT_PATH.name} SHA-256 {digest}")
    for row in table.iter_rows(named=True):
        labels = solar_labels if row["technology"] == "solar" else wind
        print(
            f"{row['technology']}: {row['criterion']}"
            f"{'' if row['season'] is None else ', ' + row['season']}: farm "
            f"{labels[row['time_series_id']]}, {row['day']:%B %Y}",
            flush=True,
        )


if __name__ == "__main__":
    paths.guarded_main(main)
