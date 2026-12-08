# ruff: noqa: E501
"""Experiment 766: per-row losses and block sums of arms M, W, and P at both networks (CPU).

The scorer streams one fold (grid supply points) or one refit (Primaries) at a time. For each unit
(a grid supply point series, or a Primary) it reads the seeds of every arm, keeps the rows that
every arm and the truth hold, and writes:

- `blocks/<network>_<month>.parquet`: the sums of the CRPS and of the median's absolute error per
  arm and variant (the seed average, each leave-one-seed-out average, each single seed), lead day,
  and `late` flag (origin on day 7 or later of the month): the inputs of the counted contrasts;
- `extras/<network>_<month>.parquet`: per arm, lead band, and subset, the sums of the readouts that
  are reported but not counted: tails, threshold-weighted CRPS, normalised-MAE inputs, errors of
  the median, the median minus the mixture mean, and the second difference;
- `edge/<network>_<month>.parquet`: the window-edge changes of each arm's median;
- `seam/<network>_<month>.parquet`: for each pair of origins one day apart, the mean absolute
  difference of the two medians over the valid times both cover at leads of 24 hours or more, and
  whether the forecasting network changes between the two origins.

Arm M is read from the stored files of experiments 760 (grid supply points) and 754 and 759
(Primaries, re-read out at 13 levels by `e00766_primary.py`). If the placebo arm has fewer seeds
than the other arms, the scorer adds an arm `M@P`, arm M restricted to the placebo's seeds, so that
every contrast pairs the same seeds.

**The development scorer cannot read the sealed block.** A fold outside the development window
raises, and `e00766_sealed.py` is the only script that builds the sealed window.

Usage: python e00766_score.py {gsp|primary} [--months ...] [--seeds ...] [--rows {test|validation}]
[--smoke]

Exit codes: see `e00766_common`.
"""

import argparse
import json
import resource
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

import e00751_score as s751  # ty: ignore[unresolved-import]
import e00766_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
GSP_UNITS: Final[dict[int, str]] = {28: "S28", 27: "S27"}
BANDS: Final[dict[str, tuple[int, int]]] = {
    "0-1": (0, 1), "1-3": (1, 3), "3-7": (3, 7), "7-14": (7, 14), "0-5": (0, 6),
}  # fmt: skip
"""Lead bands in lead days, as half-open ranges `[low, high)` of the lead-day index."""
LATE_DAY: Final[int] = 7
"""Origins from this day of the month (counted from 0) onward are the origins of days 7 to 31."""
DEV_VALID_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)


class ScoringError(RuntimeError):
    """A scorer's input breaks a rule: a missing file, other rows, or a fold outside the window."""


@dataclass(frozen=True)
class Window:
    """The folds or refits a scorer may read, and the folder it writes.

    Attributes:
        name: `development` or `sealed`.
        gsp_folds: The grid supply point folds.
        primary_refits: The Primary refits.
        valid_end: Grid supply point rows with a valid time at or after this instant are dropped
            (None for no limit).
        folder: The sub-folder of `scores/` that the outputs go in.
    """

    name: str
    gsp_folds: tuple[str, ...]
    primary_refits: tuple[str, ...]
    valid_end: datetime | None
    folder: str


DEVELOPMENT: Final[Window] = Window(
    "development", mine.GSP_DEV_FOLDS, mine.PRIMARY_DEV_REFITS, DEV_VALID_END, "dev"
)


def scores_dir() -> Path:
    """Return the folder this module writes and the report reads."""
    return mine.experiment_root() / "scores"


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file through a temporary name, so a crash leaves no half file."""
    mine.assert_writable(path=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


# --- where the forecasts are --------------------------------------------------------------------


def gsp_folder(*, arm: mine.ArmType | Literal["M"], rows: str) -> Path:
    """Return the folder of an arm's 13-level grid supply point forecasts."""
    suffix = "_val" if rows == "validation" else ""
    if arm == "M":
        return mine.E760_CONTROL_WORK / f"seed_preds13{suffix}" / mine.GSP_TAG
    work = mine.gsp_work_dir(arm=arm)
    return work / f"seed_preds13_weekly{suffix}" / mine.GSP_TAG


def primary_folder(*, arm: str) -> Path:
    """Return the folder of an arm's 13-level Primary forecasts (`<refit>_s<seed>.parquet`)."""
    if arm == "M":
        return mine.experiment_root() / "primary" / "control13"
    return mine.primary_readout_dir(arm=arm)  # ty: ignore[invalid-argument-type]


def arm_seeds(
    *, arms: tuple[str, ...], seeds: tuple[int, ...], placebo: tuple[int, ...]
) -> dict[str, tuple[int, ...]]:
    """Return the seeds of each arm, with `M@P` added when the placebo has fewer seeds."""
    out = {a: (placebo if a == "P" else seeds) for a in arms}
    if "P" in arms and set(placebo) != set(seeds):
        out["M@P"] = placebo
    return out


# --- truth --------------------------------------------------------------------------------------


def load_gsp_truth() -> pl.DataFrame:
    """Return experiment 760's cleaned truth (read only): series, valid time, share of capacity."""
    return pl.read_parquet(mine.E760_DATA / "scores" / "truth.parquet")


def threshold_share(*, truth: pl.DataFrame, unit_ids: dict[str, int]) -> dict[str, float]:
    """Return each grid supply point series' 90th percentile of the cleaned reading, as a share."""
    out = {}
    for name, series in unit_ids.items():
        sub = truth.filter(
            pl.col("time_series_id") == series, pl.col("valid_time") < DEV_VALID_END
        )["observed"]
        level = sub.quantile(0.9)
        if level is None:
            msg = f"{name}: no readings before {DEV_VALID_END} to set the 90th percentile"
            raise ScoringError(msg)
        out[name] = float(level)
    return out


# --- one unit of one fold -----------------------------------------------------------------------


def tw_crps(*, q: np.ndarray, y: np.ndarray, threshold: float) -> np.ndarray:
    """Return the threshold-weighted CRPS per row, with the weight 1 above `threshold`.

    Chaining function `max(z, threshold)` applied to the forecast quantiles and the reading
    (Gneiting and Ranjan, 2011), then the 13-level CRPS, in points of capacity.
    """
    return s751.crps_and_error(q=np.maximum(q, threshold), y=np.maximum(y, threshold))[0]


def seam_pairs(*, keys: pl.DataFrame, median: np.ndarray) -> pl.DataFrame:
    """Return, per origin, the mean absolute change of the median to the origin one day later.

    Args:
        keys: The unit's rows (any order).
        median: The median share of capacity per row, in points of capacity.

    Returns:
        One row per origin `o` with `jump`, the mean over the valid times that both `o` and
        `o + 1 day` cover at a lead of at least 24 hours (for the later origin) of the absolute
        difference of the two medians. Origins whose next-day origin is absent are left out.
    """
    frame = keys.select("power_fcst_init_time", "valid_time").with_columns(median=pl.Series(median))
    later = frame.select(
        origin=pl.col("power_fcst_init_time") - timedelta(days=1),
        valid_time=pl.col("valid_time"),
        later_median=pl.col("median"),
        later_lead=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_hours(),
    ).filter(pl.col("later_lead") >= 24)
    joined = frame.rename({"power_fcst_init_time": "origin"}).join(
        later, on=["origin", "valid_time"], how="inner"
    )
    return (
        joined.group_by("origin")
        .agg(jump=(pl.col("median") - pl.col("later_median")).abs().mean(), n=pl.len())
        .sort("origin")
    )


def aggregate_extras(
    *, flags: dict[str, np.ndarray], metrics: dict[str, np.ndarray], extra: dict[str, np.ndarray],
    late: np.ndarray,
) -> pl.DataFrame:  # fmt: skip
    """Return the sums of the per-row readouts per lead band and subset.

    Args:
        flags: Per-row flags from `e00751_score.row_flags` (scored rows only).
        metrics: Per-row metrics of the seed-averaged forecast from `row_metrics`.
        extra: Further per-row arrays: `tw`, `y_abs`, `mm_stored`, `mm_trap`, `d2`.
        late: Whether each row's origin is on day 7 or later of the month.

    Returns:
        One row per band and subset (`all`, `cold_night`, `late`) with the row count and sums.
    """
    columns = {**metrics, **extra}
    pieces = []
    subsets = {
        "all": np.ones(len(late), dtype=bool),
        "cold_night": flags["cold_night"],
        "late": late,
    }
    for band, (low, high) in BANDS.items():
        in_band = (flags["lead_day"] >= low) & (flags["lead_day"] < high)
        for name, subset in subsets.items():
            mask = in_band & subset
            row: dict[str, Any] = {"band": band, "subset": name, "n": int(mask.sum())}
            for column, value in columns.items():
                finite = mask & np.isfinite(value)
                row[f"{column}_sum"] = float(value[finite].sum())
                row[f"{column}_n"] = int(finite.sum())
            pieces.append(row)
    return pl.DataFrame(pieces)


@dataclass
class UnitResult:
    """The tables of one unit (a series or a Primary) of one fold."""

    blocks: list[pl.DataFrame]
    extras: list[pl.DataFrame]
    edge: pl.DataFrame
    seam: list[pl.DataFrame]
    rows: int
    scored_rows: int


def score_unit(
    *, network: str, unit: str, month: str, keys: pl.DataFrame, y: np.ndarray,
    quantiles: dict[str, np.ndarray], means: dict[str, np.ndarray],
    seeds: dict[str, tuple[int, ...]], threshold: float,
) -> UnitResult:  # fmt: skip
    """Score every arm on one unit of a fold.

    Args:
        network: `gsp` or `primary`.
        unit: The series name or the Primary's label.
        month: The fold or refit.
        keys: The unit's rows, sorted by origin and valid time.
        y: The cleaned reading as a share of capacity per row (NaN where there is none).
        quantiles: Each arm's 13 quantiles, shape (seeds, rows, 13), share of capacity.
        means: Each arm's stored mean forecast, shape (seeds, rows).
        seeds: Each arm's seeds.
        threshold: The unit's 90th percentile of the reading, as a share of capacity.

    Returns:
        The unit's tables.
    """
    flags = s751.row_flags(keys=keys)
    scored = np.isfinite(y)
    origin_day = keys["power_fcst_init_time"].dt.day().to_numpy().astype(np.int64) - 1
    late_all = origin_day >= LATE_DAY
    connected = s751.connected_rows(keys=keys)
    scored_flags = s751.subset(flags=flags, mask=scored)
    ys = y[scored]
    blocks: list[pl.DataFrame] = []
    extras: list[pl.DataFrame] = []
    medians: dict[str, np.ndarray] = {}
    seam: list[pl.DataFrame] = []
    for arm, arm_q in quantiles.items():
        q = arm_q[:, scored, :].astype(np.float64)
        blocks.append(
            s751.arm_sums(
                q=q, y=ys, flags=scored_flags, selection=late_all[scored], seeds=seeds[arm],
                arm=arm, series=0, month=month,
            ).drop("time_series_id").rename({"selection": "late"}).with_columns(
                network=pl.lit(network), unit=pl.lit(unit)
            )
        )  # fmt: skip
        average = s751.sorted_mean(q=q)
        metrics = s751.row_metrics(q=average, y=ys)
        full = s751.sorted_mean(q=arm_q.astype(np.float64))
        median = full[:, s751.MEDIAN_INDEX] * 100
        medians[arm] = median
        extra = {
            "tw": tw_crps(q=average, y=ys, threshold=threshold),
            "y_abs": np.abs(ys) * 100,
            "mm_stored": (average[:, s751.MEDIAN_INDEX] - means[arm][:, scored].mean(axis=0)) * 100,
            "mm_trap": (average[:, s751.MEDIAN_INDEX] - s751.trapezoid_mean(quantiles=average))
            * 100,
            "d2": s751.second_difference(connected=connected, value=median)[scored],
        }
        extras.append(
            aggregate_extras(
                flags=scored_flags, metrics=metrics, extra=extra, late=late_all[scored]
            ).with_columns(
                arm=pl.lit(arm), network=pl.lit(network), unit=pl.lit(unit), month=pl.lit(month)
            )
        )
        pairs = seam_pairs(keys=keys, median=median)
        seam.append(
            pairs.with_columns(
                arm=pl.lit(arm), network=pl.lit(network), unit=pl.lit(unit), month=pl.lit(month)
            )
        )
    edge_keys = keys.with_columns(time_series_id=pl.lit(0, dtype=pl.Int32))
    edge = (
        s751.edge_rows(keys=edge_keys, values=medians)
        .drop("time_series_id")
        .with_columns(network=pl.lit(network), unit=pl.lit(unit), month=pl.lit(month))
    )
    return UnitResult(
        blocks=blocks, extras=extras, edge=edge, seam=seam, rows=len(keys), scored_rows=len(ys)
    )


# --- seam changes -------------------------------------------------------------------------------


def mark_changes(*, seam: pl.DataFrame, month: str) -> pl.DataFrame:
    """Add `change`: whether the forecasting network changes between origin o and o plus 1 day.

    Arm M changes network at no origin pair inside a fold. Arms W and P change it where the day
    of the latest cut-off differs between the two origins.
    """
    changes = []
    for arm, origin in zip(seam["arm"].to_list(), seam["origin"].to_list(), strict=True):
        if arm.startswith("M"):
            changes.append(False)
        else:
            changes.append(
                mine.fit_day_of_origin(month=month, origin=origin)
                != mine.fit_day_of_origin(month=month, origin=origin + timedelta(days=1))
            )
    return seam.with_columns(change=pl.Series(changes, dtype=pl.Boolean))


def cross_fold_seam(
    *, previous: pl.DataFrame | None, current_first: pl.DataFrame
) -> pl.DataFrame | None:
    """Return the seam pairs that span two consecutive folds (change is True for every arm).

    Args:
        previous: The last origin of the previous fold's medians: columns `arm`, `unit`, `origin`,
            `valid_time`, `median`.
        current_first: The same columns for the first origin of this fold.

    Returns:
        One row per arm and unit whose two origins are one day apart, or None.
    """
    if previous is None or previous.is_empty() or current_first.is_empty():
        return None
    later = (
        current_first.rename({"origin": "later_origin", "median": "later_median"})
        .with_columns(origin=pl.col("later_origin") - timedelta(days=1))
        .filter((pl.col("valid_time") - pl.col("later_origin")).dt.total_hours() >= 24)
    )
    joined = previous.join(later, on=["arm", "unit", "origin", "valid_time"], how="inner")
    if joined.is_empty():
        return None
    return (
        joined.group_by("arm", "unit", "origin")
        .agg(jump=(pl.col("median") - pl.col("later_median")).abs().mean(), n=pl.len())
        .with_columns(change=pl.lit(True))
    )


# --- grid supply points -------------------------------------------------------------------------


def load_gsp_fold(
    *, month: str, seeds: dict[str, tuple[int, ...]], truth: pl.DataFrame, rows: str,
    valid_end: datetime | None,
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:  # fmt: skip
    """Read one fold of every arm, align the rows, and add the truth.

    Args:
        month: The fold's month.
        seeds: The seeds of each arm.
        truth: The cleaned readings.
        rows: Which rows to read, `test` or `validation`.
        valid_end: The first valid time that is not scored, or None for no cut.

    Returns:
        The keys, each arm's quantiles (seeds, rows, 13), each arm's means, and the observed share
        of capacity per row (NaN where there is none).

    Raises:
        ScoringError: If a row's origin is outside the fold's month, or a row is at or after the
            window's valid-time end.
    """
    quantiles: dict[str, np.ndarray] = {}
    means: dict[str, np.ndarray] = {}
    keys = None
    for arm, arm_seeds_ in seeds.items():
        folder_arm: Literal["M", "W", "P"] = "M" if arm == "M@P" else arm  # ty: ignore[invalid-assignment]
        arm_keys, quantiles[arm], means[arm] = s751.read_arm(
            arm=arm,
            month=month,
            seeds=arm_seeds_,
            folder=gsp_folder(arm=folder_arm, rows=rows),
            reference=keys,
        )
        keys = arm_keys if keys is None else keys
    assert keys is not None
    if rows == "test":
        wrong = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
        if wrong:
            msg = f"{month}: {wrong} rows have an origin outside the fold's month"
            raise ScoringError(msg)
    keep = np.ones(len(keys), dtype=bool)
    if valid_end is not None:
        keep = (keys["valid_time"] < valid_end).to_numpy()
    joined = keys.with_row_index("row").join(
        truth, on=["time_series_id", "valid_time"], how="left", validate="m:1"
    )
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    keys = keys.filter(pl.Series(keep))
    return (
        keys, {a: q[:, keep, :] for a, q in quantiles.items()},
        {a: m[:, keep] for a, m in means.items()}, observed[keep],
    )  # fmt: skip


def score_gsp(
    *, months: list[str], seeds: tuple[int, ...], placebo: tuple[int, ...], window: Window,
    rows: str, arms: tuple[str, ...],
) -> None:  # fmt: skip
    """Score every fold of `window` at the two grid supply point series."""
    allowed = (mine.GSP_SMOKE_FOLD,) if rows == "validation" else window.gsp_folds
    for month in months:
        if month not in allowed:
            msg = f"{window.name} scorer: fold {month} is outside {allowed[0]}..{allowed[-1]}"
            raise ScoringError(msg)
    out = scores_dir() / window.folder
    truth = load_gsp_truth()
    thresholds = threshold_share(truth=truth, unit_ids={n: s for s, n in GSP_UNITS.items()})
    arm_set = arm_seeds(arms=arms, seeds=seeds, placebo=placebo)
    meta: dict[str, Any] = {
        "network": "gsp", "window": window.name, "months": months, "arms": arm_set,
        "thresholds_share": thresholds, "folds": {}, "root": str(mine.experiment_root()),
    }  # fmt: skip
    previous: pl.DataFrame | None = None
    for month in months:
        keys, quantiles, means, observed = load_gsp_fold(
            month=month, seeds=arm_set, truth=truth, rows=rows, valid_end=window.valid_end
        )
        results = []
        tails = []
        for series, unit in GSP_UNITS.items():
            mask = (keys["time_series_id"] == series).to_numpy()
            result = score_unit(
                network="gsp", unit=unit, month=month, keys=keys.filter(pl.Series(mask)),
                y=observed[mask], quantiles={a: q[:, mask, :] for a, q in quantiles.items()},
                means={a: m[:, mask] for a, m in means.items()}, seeds=arm_set,
                threshold=thresholds[unit],
            )  # fmt: skip
            results.append(result)
            tails.append(
                (
                    unit,
                    keys.filter(pl.Series(mask)),
                    {
                        a: s751.sorted_mean(q=q[:, mask, :].astype(np.float64))[
                            :, s751.MEDIAN_INDEX
                        ]
                        * 100
                        for a, q in quantiles.items()
                    },
                )
            )
        write_fold(network="gsp", month=month, results=results, out=out, rows=rows)
        previous = write_seams(
            network="gsp",
            month=month,
            results=results,
            tails=tails,
            previous=previous,
            out=out,
            rows=rows,
        )
        meta["folds"][month] = {
            "rows": sum(r.rows for r in results),
            "scored_rows": sum(r.scored_rows for r in results),
        }
        print(f"{month}: scored arms {', '.join(arm_set)}", flush=True)
    finish(out=out, meta=meta)


def write_fold(
    *, network: str, month: str, results: list[UnitResult], out: Path, rows: str
) -> None:
    """Write the blocks, extras, and edge tables of one fold."""
    suffix = "_val" if rows == "validation" else ""
    name = f"{network}_{month}{suffix}.parquet"
    write_atomic(
        frame=pl.concat([b for r in results for b in r.blocks]), target=out / "blocks" / name
    )
    write_atomic(
        frame=pl.concat([e for r in results for e in r.extras], how="diagonal"),
        target=out / "extras" / name,
    )
    write_atomic(frame=pl.concat([r.edge for r in results]), target=out / "edge" / name)


def write_seams(
    *, network: str, month: str, results: list[UnitResult], tails: list[tuple[str, pl.DataFrame, dict[str, np.ndarray]]],
    previous: pl.DataFrame | None, out: Path, rows: str,
) -> pl.DataFrame | None:  # fmt: skip
    """Write the seam pairs of one fold and return the last origin's medians for the next fold.

    The table includes the pairs that span the previous fold.
    """
    suffix = "_val" if rows == "validation" else ""
    inside = pl.concat([s for r in results for s in r.seam])
    inside = mark_changes(seam=inside, month=month)
    first_rows = []
    last_rows = []
    for unit, keys, medians in tails:
        origins = keys["power_fcst_init_time"]
        first, last = origins.min(), origins.max()
        for arm, median in medians.items():
            frame = (
                keys.select("power_fcst_init_time", "valid_time")
                .with_columns(median=pl.Series(median), arm=pl.lit(arm), unit=pl.lit(unit))
                .rename({"power_fcst_init_time": "origin"})
            )
            first_rows.append(frame.filter(pl.col("origin") == first))
            last_rows.append(frame.filter(pl.col("origin") == last))
    across = cross_fold_seam(previous=previous, current_first=pl.concat(first_rows))
    pieces = [inside.select("arm", "unit", "origin", "jump", "n", "change")]
    if across is not None:
        pieces.append(across.select("arm", "unit", "origin", "jump", "n", "change"))
    table = pl.concat(pieces).with_columns(network=pl.lit(network), month=pl.lit(month))
    write_atomic(frame=table, target=out / "seam" / f"{network}_{month}{suffix}.parquet")
    return pl.concat(last_rows)


def finish(*, out: Path, meta: dict[str, Any]) -> None:
    """Write `meta.json` beside the tables."""
    meta["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    path = out / f"meta_{meta['network']}.json"
    mine.assert_writable(path=path)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=1, default=str))


# --- Primaries ----------------------------------------------------------------------------------


def cut_primary_rows(
    *, keys: pl.DataFrame, quantiles: dict[str, np.ndarray], means: dict[str, np.ndarray],
    refit: str, valid_end: datetime | None, short_ids: tuple[int, ...],
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:  # fmt: skip
    """Drop the Primary rows the window must not score.

    Rows with a valid time at or after `valid_end` are dropped, as `load_gsp_fold` does. At the
    refits in `mine.PRIMARY_NEW_REFITS`, the rows of the report-only Primaries `short_ids` (D15 and
    D18) are dropped as well, because their forecasts are absent or ragged there.
    """
    keep = np.ones(len(keys), dtype=bool)
    if valid_end is not None:
        keep &= (keys["valid_time"] < valid_end).to_numpy()
    if refit in mine.PRIMARY_NEW_REFITS:
        keep &= ~keys["time_series_id"].cast(pl.Int64).is_in(list(short_ids)).to_numpy()
    return (
        keys.filter(pl.Series(keep)), {a: q[:, keep, :] for a, q in quantiles.items()},
        {a: m[:, keep] for a, m in means.items()},
    )  # fmt: skip


def score_primary(
    *, refits: list[str], seeds: tuple[int, ...], placebo: tuple[int, ...], window: Window,
    arms: tuple[str, ...],
) -> None:  # fmt: skip
    """Score every refit of `window` at every Primary (the counted contrast pools the six)."""
    import e00704_score as sc  # ty: ignore[unresolved-import]

    for refit in refits:
        if refit not in window.primary_refits:
            msg = f"{window.name} scorer: refit {refit} is outside {window.primary_refits}"
            raise ScoringError(msg)
    out = scores_dir() / window.folder
    arm_set = arm_seeds(arms=arms, seeds=seeds, placebo=placebo)
    meta: dict[str, Any] = {
        "network": "primary", "window": window.name, "months": refits, "arms": arm_set,
        "folds": {}, "root": str(mine.experiment_root()),
    }  # fmt: skip
    previous: pl.DataFrame | None = None
    for refit in refits:
        quantiles: dict[str, np.ndarray] = {}
        means: dict[str, np.ndarray] = {}
        keys = None
        for arm, arm_seeds_ in arm_set.items():
            folder_arm = "M" if arm == "M@P" else arm
            arm_keys, quantiles[arm], means[arm] = s751.read_arm(
                arm=arm,
                month=refit,
                seeds=arm_seeds_,
                folder=primary_folder(arm=folder_arm),
                reference=keys,
            )
            keys = arm_keys if keys is None else keys
        assert keys is not None
        site = sc.site_map()
        short_ids = tuple(
            int(i)
            for i in site.filter(pl.col("label").is_in(sc.SHORT_HISTORY))[
                "time_series_id"
            ].to_list()
        )
        keys, quantiles, means = cut_primary_rows(
            keys=keys, quantiles=quantiles, means=means, refit=refit,
            valid_end=window.valid_end, short_ids=short_ids,
        )  # fmt: skip
        rows_, _ = sc.build_rows(frame=keys, cut_short_history=refit not in mine.PRIMARY_NEW_REFITS)
        y_share = rows_.y / 100.0
        labels = np.asarray(rows_.label)
        threshold_by_label = {
            label: float(np.nanquantile(y_share[labels == label], 0.9)) for label in set(labels)
        }
        results = []
        tails = []
        for label in sorted(set(labels)):
            mask = labels == label
            unit_keys = keys.filter(pl.Series(mask))
            results.append(
                score_unit(
                    network="primary", unit=label, month=refit, keys=unit_keys, y=y_share[mask],
                    quantiles={a: q[:, mask, :] for a, q in quantiles.items()},
                    means={a: m[:, mask] for a, m in means.items()}, seeds=arm_set,
                    threshold=threshold_by_label[label],
                )
            )  # fmt: skip
            tails.append(
                (
                    label,
                    unit_keys,
                    {
                        a: s751.sorted_mean(q=q[:, mask, :].astype(np.float64))[
                            :, s751.MEDIAN_INDEX
                        ]
                        * 100
                        for a, q in quantiles.items()
                    },
                )
            )
        write_fold(network="primary", month=refit, results=results, out=out, rows="test")
        previous = write_seams(
            network="primary",
            month=refit,
            results=results,
            tails=tails,
            previous=previous,
            out=out,
            rows="test",
        )
        meta["folds"][refit] = {"rows": sum(r.rows for r in results), "units": len(results)}
        print(f"{refit}: scored arms {', '.join(arm_set)} at {len(results)} Primaries", flush=True)
    finish(out=out, meta=meta)


# --- command line -------------------------------------------------------------------------------


def main() -> None:
    """Parse the arguments and run the development scorer under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", choices=("gsp", "primary"))
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--placebo-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--arms", nargs="+", default=["M", "W", "P"])
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and mine.under_data_dir(path=mine.experiment_root()):
        msg = "a smoke run writes under the repository's .claude/scratch; set E766_ROOT there"
        raise SystemExit(msg)
    gsp = args.network == "gsp"
    default_months = list(DEVELOPMENT.gsp_folds if gsp else DEVELOPMENT.primary_refits)
    smoke_month = mine.GSP_SMOKE_FOLD if gsp else mine.PRIMARY_SMOKE_REFIT
    months = args.months or ([smoke_month] if args.smoke else default_months)
    seeds = tuple(
        args.seeds
        or (
            mine.GSP_SMOKE_SEEDS
            if args.smoke and gsp
            else mine.GSP_SEEDS
            if gsp
            else mine.PRIMARY_SEEDS
        )
    )
    placebo = tuple(args.placebo_seeds or seeds)
    arms = tuple(args.arms)
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review", script="e766/e00766_score.py"
    )
    if gsp:

        def main_() -> None:
            score_gsp(
                months=months,
                seeds=seeds,
                placebo=placebo,
                window=DEVELOPMENT,
                rows=args.rows,
                arms=arms,
            )
    else:

        def main_() -> None:
            score_primary(
                refits=months, seeds=seeds, placebo=placebo, window=DEVELOPMENT, arms=arms
            )

    raise SystemExit(
        mine.run_guarded(phase=f"score {args.network} {args.rows}", arm="-", main=main_)
    )


if __name__ == "__main__":
    main()
