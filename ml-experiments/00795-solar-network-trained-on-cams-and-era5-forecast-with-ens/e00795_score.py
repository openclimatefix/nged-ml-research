r"""Score experiment 795: arms E0, A2, E0B, and the descriptive rows, with the registered contrasts.

Rows are experiment 792's scored rows (`e00792_score.base_rows`): the daylight half-hours (sun at
least 5 degrees up) of the six farms on 00 UTC runs, at refit age 0, for origin months 2025-09 to
2026-11. Each fitted arm's quantiles are the mean over its finished seeds, sorted. The error is
`100 * (q50 / capacity - observed / capacity)` in points of the stored effective capacity, positive
when the median is too high.

- **E0B** multiplies every quantile and the mixture mean of E0 by r, the sum of observed power over
  the sum of E0's seed-averaged median on the farm's daylight half-hours with valid time from 28
  days before to 1 day before the origin (origin = run + 12 h), over every stored E0 forecast,
  clipped to [0.5, 2.0], 1 when under 50 half-hours, then capped at the new capacity. A2B is the
  same for A2.
- **Statistics.** `e00788_decompose.Blocks` resamples the four origin blocks of each month with one
  set of draws for every arm, seed 795; each deciding and control interval inflates every draw's
  deviation from the point estimate by the square root of 4/3 and prints the uninflated interval
  beside it. The draws of the first 14 months do not depend on whether month 15 is included, so
  `--part confirm` reproduces the development draws.
- **Parts.** `--part dev` scores origin months 2025-09 to 2026-10 and writes `facts_dev.json`;
  `--part confirm` scores 2026-11 once, refuses to run until `facts_dev.json` is committed, and
  writes `facts_confirm.json` with the verdict. `--power-check` runs the registered bootstrap on
  experiment 791's stored tables to record the expected interval widths.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, and 795> \
        .venv/bin/python ml-experiments/00795-*/e00795_score.py --part dev
"""

import argparse
import json
import math
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00788_decompose as e788
import e00792_score as e792
import e00795_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e788: ("Blocks", "observed_power", "RNG_SEED", "RESAMPLES", "build_rows", "month_label"),
        e792: ("arm_statistics", "base_rows", "climatology_mae", "served_arm"),
        common: ("QUANTILES",),
    }
)

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
STATS: Final[tuple[str, ...]] = (
    "err",
    "abs",
    "crps",
    "q01",
    "q05",
    "q95",
    "q99",
    "above99",
    "gap",
)
HOURS_PER_DAY: Final[float] = 24.0
RUN_TO_ORIGIN: Final[timedelta] = timedelta(hours=12)
INDEX_OF: Final[dict[date, int]] = {m: i for i, m in enumerate(paths.ORIGIN_MONTHS)}
Array = np.ndarray


def mean_of(series: pl.Series) -> float:
    """Return the mean of a series as a float."""
    return float(series.to_numpy().mean())


def finished_seeds(*, families: tuple[str, ...], root: Path = paths.FIT_DIR) -> list[int]:
    """Return the seeds whose table exists for every family at every refit."""
    return [
        seed
        for seed in paths.SEEDS
        if all(
            paths.fit_path(family=family, refit=refit, seed=seed, root=root).exists()
            for family in families
            for refit in paths.REFITS
        )
    ]


def served(
    *,
    family: str,
    refit: datetime,
    seeds: list[int],
    root: Path = paths.FIT_DIR,
    fit_path: Callable[..., Path] = paths.fit_path,
) -> pl.DataFrame:
    """Return the seed-averaged, row-sorted quantiles and mixture mean of a family for one refit.

    Args:
        family: The family folder under `root`.
        refit: The first day of the refit month.
        seeds: The seeds to average.
        root: The folder of the fits.
        fit_path: The function that names one fit's table.

    Returns:
        One row per scored half-hour with `new_mw`, `mean_mw`, and the 11 quantiles in MW.

    Raises:
        ValueError: If a row is missing from some seed's table.
    """
    end = datetime.combine(
        paths.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
    )
    pieces = [
        pl.scan_parquet(fit_path(family=family, refit=refit, seed=seed, root=root))
        .filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "init_time",
            "time",
            "new_mw",
            "mean_mw",
            *common.QUANTILES,
        )
        .collect()
        for seed in seeds
    ]
    merged = (
        pl.concat(pieces)
        .group_by(KEYS)
        .agg(
            pl.col("new_mw").mean(),
            pl.col("mean_mw").mean(),
            *[pl.col(q).mean() for q in common.QUANTILES],
            n=pl.len(),
        )
    )
    if not (merged["n"] == len(seeds)).all():
        msg = f"{family} refit {refit:%Y-%m}: a row is missing from some seed's table"
        raise ValueError(msg)
    values = np.sort(merged.select(list(common.QUANTILES)).to_numpy(), axis=1)
    return merged.select(*KEYS, "new_mw", "mean_mw").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def trailing_ratios(*, tables: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the trailing bias ratio r of every (farm, run) from stored forecast tables.

    Args:
        tables: The family's seed-averaged tables for every refit (2025-08 to 2026-11).

    Returns:
        `time_series_id`, `init_time`, `ratio`, and `window_rows` (half-hours in the window).

    Raises:
        AssertionError: If a stored row has a lead under 12 h or a window ends after the day before
            its origin.
    """
    capacity = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw"
    )
    observed = e788.observed_power().rename({"valid_time": "time"})
    elevation = pl.concat(
        [
            pl.read_parquet(
                paths.ens_input_path(site=site),
                columns=["time_series_id", "time", "elevation_deg"],
            )
            .with_columns(pl.col("time_series_id").cast(pl.Int8))
            .unique(subset=["time_series_id", "time"])
            for site in pv_sites()["site"].to_list()
        ]
    )
    stored = pl.concat(tables)
    leads = (stored["time"] - stored["init_time"]).dt.total_minutes() / 60.0
    assert float(leads.to_numpy().min()) >= 12.0, "a stored forecast has a lead under 12 h"
    daylight = (
        stored.join(elevation, on=["time_series_id", "time"], how="inner")
        .filter(pl.col("elevation_deg") >= paths.E0B_MIN_ELEVATION_DEG)
        .join(observed, on=["time_series_id", "time"], how="inner")
        .join(capacity, on="time_series_id")
        .with_columns(observed_mw=pl.col("actual") * pl.col("cap_mw"))
    )
    per_time = (
        daylight.group_by("time_series_id", "time")
        .agg(q=pl.col("q50").sum(), a=pl.col("observed_mw").sum())
        .sort("time_series_id", "time")
    )
    runs = stored.select("time_series_id", "init_time").unique().sort("time_series_id", "init_time")
    out = []
    for farm in runs["time_series_id"].unique().to_list():
        series = per_time.filter(pl.col("time_series_id") == farm)
        times = series["time"].dt.epoch("us").to_numpy()
        cum_q = np.concatenate([[0.0], np.cumsum(series["q"].to_numpy())])
        cum_a = np.concatenate([[0.0], np.cumsum(series["a"].to_numpy())])
        farm_runs = runs.filter(pl.col("time_series_id") == farm)["init_time"]
        origins = (farm_runs + RUN_TO_ORIGIN).dt.epoch("us").to_numpy()
        day = int(timedelta(days=1) / timedelta(microseconds=1))
        window = int(timedelta(days=paths.E0B_WINDOW_DAYS) / timedelta(microseconds=1))
        end_time = origins - paths.E0B_LAG_DAYS * day
        start_time = origins - window
        assert (end_time <= origins - day).all(), "a window ends after the day before the origin"
        hi = np.searchsorted(times, end_time, side="right")
        lo = np.searchsorted(times, start_time, side="left")
        count = hi - lo
        sum_q = cum_q[hi] - cum_q[lo]
        sum_a = cum_a[hi] - cum_a[lo]
        ok = (count >= paths.E0B_MIN_ROWS) & (sum_q > 0)
        ratio = np.where(ok, np.clip(sum_a / np.where(sum_q > 0, sum_q, 1.0), *paths.E0B_CLIP), 1.0)
        out.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([farm] * len(farm_runs), dtype=pl.Int8),
                    "init_time": farm_runs,
                    "ratio": ratio,
                    "window_rows": count,
                }
            )
        )
    return pl.concat(out)


def corrected(*, table: pl.DataFrame, ratios: pl.DataFrame) -> pl.DataFrame:
    """Return a served table with the quantiles and the mean multiplied by the run's ratio."""
    joined = table.join(
        ratios.select("time_series_id", "init_time", "ratio"),
        on=["time_series_id", "init_time"],
        how="left",
        validate="m:1",
    )
    if joined["ratio"].null_count():
        msg = "a scored run has no trailing ratio"
        raise ValueError(msg)
    return joined.with_columns(
        *[
            (pl.col(q) * pl.col("ratio")).clip(upper_bound=pl.col("new_mw"))
            for q in common.QUANTILES
        ],
        mean_mw=pl.col("mean_mw") * pl.col("ratio"),
    ).drop("ratio")


class TableSet:
    """Seed-averaged tables per arm and refit."""

    def __init__(self, *, tables: dict[str, dict[datetime, pl.DataFrame]]) -> None:
        """Hold the tables and name the arms."""
        self.tables = tables
        self.arms = tuple(tables)


class ArmSource(TableSet):
    """The seed-averaged tables of the arms for every refit, built once."""

    def __init__(self, *, seeds: list[int], with_e0s: bool) -> None:
        """Read E0, A2 (and E0S) for every refit and build E0B and A2B and the seed halves."""
        self.seeds = seeds
        families = ["E0", "A2", *(["E0S"] if with_e0s else [])]
        self.tables: dict[str, dict[datetime, pl.DataFrame]] = {
            f: {r: served(family=f, refit=r, seeds=seeds) for r in paths.REFITS} for f in families
        }
        self.ratios: dict[str, pl.DataFrame] = {}
        for base, name in (("E0", "E0B"), ("A2", "A2B")):
            ratios = trailing_ratios(tables=list(self.tables[base].values()))
            self.ratios[name] = ratios
            self.tables[name] = {
                r: corrected(table=t, ratios=ratios) for r, t in self.tables[base].items()
            }
        half = len(seeds) // 2
        for name, part in (("E0a", seeds[:half]), ("E0b", seeds[half : half * 2])):
            if not part:
                continue
            self.tables[name] = {
                r: served(family="E0", refit=r, seeds=part)
                for r in paths.REFITS
                if r.date() in INDEX_OF
            }
        self.arms = tuple(self.tables)


def add_statistics(*, rows: pl.DataFrame, source: TableSet, months: list[date]) -> pl.DataFrame:
    """Join every arm's per-row statistics, named `<stat>_<arm>`, onto the rows."""
    for arm in source.arms:
        frames = [
            e792.arm_statistics(
                rows=rows.filter(pl.col("month_start") == month),
                served=source.tables[arm][datetime.combine(month, datetime.min.time(), tzinfo=UTC)],
            )
            for month in months
        ]
        stats = pl.concat(frames).select(*KEYS, *STATS)
        rows = rows.join(
            stats.rename({s: f"{s}_{arm}" for s in STATS}), on=KEYS, how="left", validate="1:1"
        )
    return rows


def contrast_facts(
    *, point: Array, draws: Array, fn: Callable[[Array], Array], level: float
) -> dict[str, Any]:
    """Return a contrast's point value, inflated interval, and uninflated interval."""
    centre = fn(point)
    spread = fn(draws)
    tail = (100.0 - level) / 2.0
    inflated = float(centre) + paths.INFLATION * (spread - float(centre))
    return {
        "point": float(centre),
        "interval": [float(x) for x in np.percentile(inflated, [tail, 100.0 - tail])],
        "interval_uninflated": [float(x) for x in np.percentile(spread, [tail, 100.0 - tail])],
        "level": level,
    }


class Contrasts:
    """Block statistics and contrasts over the arrays of the point estimate and the draws."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in STATS]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}

    def pos(self, *, months: tuple[date, ...] | list[date]) -> list[int]:
        """Return the array positions of the months that are scored."""
        return [self.where[INDEX_OF[m]] for m in months if INDEX_OF[m] in self.where]

    def stat(self, a: Array, arm: str, name: str, months: list[int]) -> Array:
        """Return the equal-weight mean over months of one statistic (absolute for `bias`)."""
        values = a[..., months, self.col[f"{'err' if name == 'bias' else name}_{arm}"]]
        return (np.abs(values) if name == "bias" else values).mean(axis=-1)

    def diff(
        self, first: str, second: str, name: str, months: list[int]
    ) -> Callable[[Array], Array]:
        """Return the function `stat(first) - stat(second)` (positive favours `second`)."""
        return lambda a: self.stat(a, first, name, months) - self.stat(a, second, name, months)

    def facts(self, *, fn: Callable[[Array], Array], level: float) -> dict[str, Any]:
        """Return one contrast's facts."""
        return contrast_facts(point=self.point, draws=self.draws, fn=fn, level=level)


def gain(entry: dict[str, Any]) -> bool:
    """Return True when the inflated interval excludes zero in A2's favour (positive)."""
    return entry["interval"][0] > 0.0


def loss(entry: dict[str, Any]) -> bool:
    """Return True when the inflated interval excludes zero against A2 (negative)."""
    return entry["interval"][1] < 0.0


def block_contrasts(
    *, stats: Contrasts, months: tuple[date, ...], first: str, second: str, level: float
) -> dict[str, Any]:
    """Return the bias and error contrasts `first - second` over a block's months."""
    pos = stats.pos(months=months)
    out: dict[str, Any] = {"months_scored": len(pos)}
    if not pos:
        return out
    out["bias"] = stats.facts(fn=stats.diff(first, second, "bias", pos), level=level)
    out["mae"] = stats.facts(fn=stats.diff(first, second, "abs", pos), level=level)
    out["crps"] = stats.facts(fn=stats.diff(first, second, "crps", pos), level=level)
    out["signed_error_difference"] = stats.facts(
        fn=lambda a: stats.stat(a, second, "err", pos) - stats.stat(a, first, "err", pos),
        level=level,
    )
    return out


def arm_table(*, stats: Contrasts, arms: tuple[str, ...], blocks: dict[str, Any]) -> dict[str, Any]:
    """Return each arm's B, MAE, CRPS, tails, and mean error over each block, with intervals."""
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {}
        for name, months in blocks.items():
            pos = stats.pos(months=months)
            if not pos:
                continue
            entry: dict[str, Any] = {}
            for label, stat in (
                ("B", "bias"),
                ("MAE", "abs"),
                ("CRPS", "crps"),
                ("E", "err"),
                ("q01", "q01"),
                ("q05", "q05"),
                ("q95", "q95"),
                ("q99", "q99"),
                ("share_above_q99", "above99"),
                ("median_minus_mean", "gap"),
            ):
                entry[label] = stats.facts(
                    fn=lambda a, arm=arm, stat=stat, pos=pos: stats.stat(a, arm, stat, pos),
                    level=paths.CONTROL_LEVEL,
                )
            out[arm][name] = entry
    return out


def per_month(*, stats: Contrasts, arms: tuple[str, ...]) -> dict[str, Any]:
    """Return the mean error and the mean absolute error of each arm by origin month."""
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {}
        for month in paths.ORIGIN_MONTHS:
            if INDEX_OF[month] not in stats.where:
                continue
            i = stats.where[INDEX_OF[month]]
            out[arm][f"{month:%Y-%m}"] = {
                "E": float(stats.point[i, stats.col[f"err_{arm}"]]),
                "MAE": float(stats.point[i, stats.col[f"abs_{arm}"]]),
                "interval_E": [
                    float(x)
                    for x in np.percentile(stats.draws[:, i, stats.col[f"err_{arm}"]], [2.5, 97.5])
                ],
            }
    return out


def per_seed_readings(*, rows: pl.DataFrame, source: ArmSource, months: tuple[date, ...]) -> dict:
    """Return, per seed, the D bias and error contrasts of A2 seed k against E0 seed k (points)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    out: dict[str, Any] = {}
    for seed in source.seeds:
        values: dict[str, dict[date, tuple[float, float]]] = {}
        for family in ("E0", "A2"):
            per = {}
            for month in months:
                refit = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
                table = served(family=family, refit=refit, seeds=[seed])
                stats = e792.arm_statistics(
                    rows=sub.filter(pl.col("month_start") == month), served=table
                )
                per[month] = (mean_of(stats["err"]), mean_of(stats["abs"]))
            values[family] = per
        bias = np.mean([abs(values["E0"][m][0]) - abs(values["A2"][m][0]) for m in months])
        mae = np.mean([values["E0"][m][1] - values["A2"][m][1] for m in months])
        out[str(seed)] = {"bias": float(bias), "mae": float(mae)}
    return out


def leave_one_farm_out(*, rows: pl.DataFrame, months: tuple[date, ...]) -> dict[str, Any]:
    """Return the range of the D point contrasts when each farm is dropped (no farm IDs)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    bias, mae = [], []
    for farm in sub["time_series_id"].unique().to_list():
        keep = sub.filter(pl.col("time_series_id") != farm)
        grouped = keep.group_by("month_start").agg(
            pl.col("err_E0").mean(),
            pl.col("err_A2").mean(),
            pl.col("abs_E0").mean().alias("mae_E0"),
            pl.col("abs_A2").mean().alias("mae_A2"),
        )
        bias.append(mean_of(grouped["err_E0"].abs() - grouped["err_A2"].abs()))
        mae.append(mean_of(grouped["mae_E0"] - grouped["mae_A2"]))
    return {
        "farms": len(bias),
        "bias_range": [min(bias), max(bias)],
        "mae_range": [min(mae), max(mae)],
    }


def lead_bands(*, rows: pl.DataFrame, arms: tuple[str, ...], months: tuple[date, ...]) -> dict:
    """Return the mean error of each arm by lead day band (0 is leads 12 to 23.5 hours)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months))).with_columns(
        band=(pl.col("lead_hours") // HOURS_PER_DAY).cast(pl.Int64)
    )
    return {
        arm: {
            int(r["band"]): float(r["e"])
            for r in sub.group_by("band").agg(e=pl.col(f"err_{arm}").mean()).sort("band").to_dicts()
        }
        for arm in arms
    }


def decide(*, dev: dict[str, Any], confirm: dict[str, Any] | None, checks_ok: bool) -> dict:
    """Apply the registered verdict mapping (first match); `confirm` None gives the interim."""
    reasons: dict[str, bool] = {}
    if dev.get("stop_line_reached") and dev.get("seeds_finished", 0) < dev.get("seeds_expected", 0):
        return {
            "verdict": "inconclusive",
            "reasons": {"the stop line was reached before every deciding fit existed": True},
        }
    if not checks_ok or dev.get("seeds_finished", 0) < 3 or dev.get("sparse_blocks"):
        return {"verdict": "inconclusive", "reasons": {"a control or the seed count failed": True}}
    d = dev["D"]["A2_vs_E0"]
    gain_b, gain_m = gain(d["bias"]), gain(d["mae"])
    bias_bar = d["bias"]["point"] >= paths.BIAS_BAR_POINTS
    mae_ok = d["mae"]["point"] >= -paths.MAE_NO_HARM_POINTS
    y1 = dev["autumns"]["year1"]["bias_contrast"]["point"] > 0
    y2 = dev["autumns"]["year2"]["bias_contrast"]["point"] > 0
    seeds = dev["per_seed"]
    need = math.ceil(paths.MIN_SEED_SHARE * len(seeds))
    seeds_ok = (
        sum(v["bias"] > 0 for v in seeds.values()) >= need
        and sum(v["mae"] >= -paths.MAE_NO_HARM_POINTS for v in seeds.values()) >= need
    )
    control = dev["D"]["A2_vs_E0B"]
    control_ok = (
        control["mae"]["point"] >= -paths.MAE_NO_HARM_POINTS
        and not loss(control["mae"])
        and not loss(control["bias"])
    )
    harm = dev["harm_guard"]
    harm_ok = not any(v["interval"][0] > 0.0 for v in harm.values())
    k_ok = True
    k_loss = False
    if confirm is not None:
        k = confirm["K"]["A2_vs_E0"]
        k_ok = (
            k["bias"]["point"] >= 0
            and k["mae"]["point"] >= -paths.MAE_NO_HARM_POINTS
            and not (loss(k["bias"]) or loss(k["mae"]))
        )
        k_loss = loss(k["bias"]) or loss(k["mae"])
    reasons = {
        "gain_bias_D": gain_b,
        "gain_mae_D": gain_m,
        "bias_bar_met": bias_bar,
        "mae_no_harm_D": mae_ok,
        "mae_bonus_D": d["mae"]["point"] > paths.MAE_NO_HARM_POINTS,
        "both_autumns_bias_positive": y1 and y2,
        "K_conditions": k_ok,
        "control_E0B": control_ok,
        "harm_guard": harm_ok,
        "per_seed": seeds_ok,
    }
    rest_ok = reasons["both_autumns_bias_positive"] and k_ok and control_ok and harm_ok and seeds_ok
    if loss(d["bias"]) or loss(d["mae"]):
        verdict = "refuted"
    elif gain_b and mae_ok and rest_ok and bias_bar:
        verdict = "supported"
    elif gain_b and mae_ok and rest_ok:
        verdict = "small gain"
    elif (gain_b or gain_m) and not k_loss:
        verdict = "partly supported"
    else:
        verdict = "not supported"
    return {"verdict": verdict, "reasons": reasons, "confirmatory_scored": confirm is not None}


def reference_791(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return experiment 791's stored A2 (hourly CAMS) on the 791 cut, by development month."""
    cut = rows.filter(
        pl.col("month_start").is_in(list(paths.D_MONTHS)) & (pl.col("time") <= paths.LAST_VALID_791)
    )
    seeds = list(range(300, 310))
    out: dict[str, Any] = {}
    for month in paths.D_MONTHS:
        refit = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
        table = served(family="A2", refit=refit, seeds=seeds, root=paths.DIR_791 / "fits")
        stats = e792.arm_statistics(rows=cut.filter(pl.col("month_start") == month), served=table)
        out[f"{month:%Y-%m}"] = {"E": mean_of(stats["err"]), "MAE": mean_of(stats["abs"])}
    return out


def reference_production_like(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return experiment 788's stored reference R (18 inputs) on the rows, by origin month."""
    out: dict[str, Any] = {}
    for index in range(14):
        month = e788.month_of(index=index)
        if month not in paths.Y_MONTHS or month not in set(rows["month_start"].to_list()):
            continue
        stored = e788.build_rows(indices=[index]).select(
            pl.col("time_series_id").cast(pl.Int8), "init_time", "time", "err"
        )
        joined = rows.filter(pl.col("month_start") == month).join(stored, on=KEYS, how="inner")
        if joined.height:
            out[f"{month:%Y-%m}"] = {
                "E": mean_of(joined["err"]),
                "MAE": mean_of(joined["err"].abs()),
                "rows_matched": joined.height,
            }
    return out


def power_check(*, sites: list[str]) -> None:
    """Run the registered bootstrap on experiment 791's stored tables and record the widths."""
    seeds = list(range(300, 310))
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in paths.D_MONTHS]
    tables = {
        family: {
            r: served(family=family, refit=r, seeds=seeds, root=paths.DIR_791 / "fits")
            for r in refits
        }
        for family in ("E0", "A2")
    }
    rows = e792.base_rows(refits=refits, sites=sites).filter(pl.col("time") <= paths.LAST_VALID_791)
    rows = add_statistics(rows=rows, source=TableSet(tables=tables), months=list(paths.D_MONTHS))
    stats = Contrasts(rows=rows, arms=("E0", "A2"))
    result = block_contrasts(
        stats=stats, months=paths.D_MONTHS, first="E0", second="A2", level=paths.DECIDING_LEVEL
    )
    half = {
        name: (result[name]["interval"][1] - result[name]["interval"][0]) / 2.0
        for name in ("bias", "mae")
    }
    result["half_widths_inflated"] = half
    result["limits"] = {
        "bias_bar": paths.BIAS_BAR_POINTS,
        "mae_no_harm_limit": paths.MAE_NO_HARM_POINTS,
    }
    write_facts(part="power_check_791", facts=result)
    print(json.dumps(result["half_widths_inflated"]), flush=True)


def head_sha() -> str:
    """Return the repository's current commit."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=paths.CODE_DIR
    ).stdout.strip()


def facts_dev_committed() -> bool:
    """Return True when a copy of `facts_dev.json` is tracked by git in the experiment's docs."""
    if paths.SMOKE:
        return True
    copy = paths.CODE_DIR.parents[1] / "docs" / "ml-experiments" / paths.SLUG / "facts_dev.json"
    stored = paths.SCORE_DIR / "facts_dev.json"
    if not copy.exists() or not stored.exists() or copy.read_text() != stored.read_text():
        return False
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(copy)],
        capture_output=True,
        check=False,
        cwd=paths.CODE_DIR,
    )
    return tracked.returncode == 0


def checks_pass() -> bool:
    """Return True when every control recorded in `checks.json` passed."""
    if not paths.CHECKS_PATH.exists():
        return False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    needed = (
        "look_ahead_rows",
        "training_rows",
        "cams_15_minute",
        "known_answer",
        "same_keys_e0_a2",
        "verdict_mapping",
    )
    return (
        all(k in checks for k in needed)
        and all(v["passed"] for v in checks["known_answer"].values())
        and all(checks["verdict_mapping"].values())
    )


def stop_line_reached() -> bool:
    """Return True when a fit process hit its budget or the logged hours reach the stop line."""
    if not paths.TIME_LOG_PATH.exists():
        return False
    log = pl.read_csv(paths.TIME_LOG_PATH)
    process = log.filter(pl.col("job").str.starts_with("process worker "))
    seconds = float(process["seconds"].sum()) if process.height else 0.0
    ended_at_budget = log.filter(pl.col("status") == f"failed({paths.BUDGET_EXIT_CODE})").height > 0
    return ended_at_budget or seconds >= paths.GPU_HOURS_STOP * 3600.0


def write_facts(*, part: str, facts: dict[str, Any]) -> None:
    """Write the facts file of one part atomically."""
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def dev_facts(
    *,
    facts: dict[str, Any],
    stats: Contrasts,
    rows: pl.DataFrame,
    source: ArmSource,
    sites: list[str],
) -> None:
    """Add the development block's facts (block D, harm guard Y, autumns, seeds, references)."""
    arms = source.arms
    level = paths.DECIDING_LEVEL
    blocks = {"D": paths.D_MONTHS, "Y": paths.Y_MONTHS}
    outside = tuple(m for m in paths.Y_MONTHS if m not in paths.D_MONTHS)
    facts["arm_table"] = arm_table(
        stats=stats,
        arms=arms,
        blocks={
            **blocks,
            "year1": paths.YEAR1_MONTHS,
            "year2": paths.YEAR2_MONTHS,
            "Y_outside_D": outside,
        },
    )
    facts["D"] = {
        "A2_vs_E0": block_contrasts(
            stats=stats, months=paths.D_MONTHS, first="E0", second="A2", level=level
        ),
        "A2_vs_E0B": block_contrasts(
            stats=stats,
            months=paths.D_MONTHS,
            first="E0B",
            second="A2",
            level=paths.CONTROL_LEVEL,
        ),
        "A2B_vs_E0B": block_contrasts(
            stats=stats,
            months=paths.D_MONTHS,
            first="E0B",
            second="A2B",
            level=paths.CONTROL_LEVEL,
        ),
        "null_E0a_vs_E0b": block_contrasts(
            stats=stats, months=paths.D_MONTHS, first="E0a", second="E0b", level=level
        ),
    }
    if "E0S" in arms:
        facts["D"]["E0S_vs_E0"] = block_contrasts(
            stats=stats,
            months=paths.D_MONTHS,
            first="E0",
            second="E0S",
            level=paths.CONTROL_LEVEL,
        )
        facts["D"]["A2_vs_E0S"] = block_contrasts(
            stats=stats,
            months=paths.D_MONTHS,
            first="E0S",
            second="A2",
            level=paths.CONTROL_LEVEL,
        )
    harm_pos = {"Y": stats.pos(months=paths.Y_MONTHS), "Y_outside_D": stats.pos(months=outside)}
    facts["harm_guard"] = {
        f"{stat}_{name}": stats.facts(
            fn=lambda a, stat=stat, pos=pos: (
                stats.stat(a, "A2", stat, pos) - stats.stat(a, "E0", stat, pos)
            ),
            level=paths.CONTROL_LEVEL,
        )
        for name, pos in harm_pos.items()
        for stat in ("abs", "crps")
    }
    facts["autumns"] = {}
    for label, months_y in (("year1", paths.YEAR1_MONTHS), ("year2", paths.YEAR2_MONTHS)):
        pos = stats.pos(months=months_y)
        facts["autumns"][label] = {
            "bias_contrast": stats.facts(
                fn=stats.diff("E0", "A2", "bias", pos), level=paths.CONTROL_LEVEL
            ),
            "bias_contrast_brief_definition": stats.facts(
                fn=lambda a, pos=pos: (
                    np.abs(stats.stat(a, "E0", "err", pos))
                    - np.abs(stats.stat(a, "A2", "err", pos))
                ),
                level=paths.CONTROL_LEVEL,
            ),
            "shift_S": stats.facts(
                fn=lambda a, pos=pos: (
                    stats.stat(a, "A2", "err", pos) - stats.stat(a, "E0", "err", pos)
                ),
                level=paths.CONTROL_LEVEL,
            ),
        }
    facts["per_seed"] = per_seed_readings(rows=rows, source=source, months=paths.D_MONTHS)
    facts["leave_one_farm_out"] = leave_one_farm_out(rows=rows, months=paths.D_MONTHS)
    facts["lead_bands"] = {
        "year1": lead_bands(rows=rows, arms=("E0", "A2"), months=paths.YEAR1_MONTHS),
        "year2": lead_bands(rows=rows, arms=("E0", "A2"), months=paths.YEAR2_MONTHS),
    }
    cut = rows.filter(pl.col("time") <= paths.LAST_VALID_791)
    facts["cut_791"] = {
        arm: {
            f"{m:%Y-%m}": mean_of(cut.filter(pl.col("month_start") == m)[f"err_{arm}"])
            for m in paths.D_MONTHS
        }
        for arm in ("E0", "A2")
    }
    facts["climatology_mae"] = e792.climatology_mae(rows=rows, sites=sites)
    facts["reference_A2_hourly_791"] = reference_791(rows=rows)
    facts["reference_production_like_R"] = reference_production_like(rows=rows)
    facts["decision_interim"] = decide(
        dev=facts, confirm=None, checks_ok=checks_pass() and not paths.SMOKE
    )


def confirm_facts(
    *, facts: dict[str, Any], stats: Contrasts, rows: pl.DataFrame, arms: tuple
) -> None:
    """Add the confirmatory block's facts (block K) and the verdict."""
    level = paths.DECIDING_LEVEL
    facts["K"] = {
        "A2_vs_E0": block_contrasts(
            stats=stats, months=paths.K_MONTHS, first="E0", second="A2", level=level
        ),
        "A2_vs_E0B": block_contrasts(
            stats=stats,
            months=paths.K_MONTHS,
            first="E0B",
            second="A2",
            level=paths.CONTROL_LEVEL,
        ),
    }
    facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks={"K": paths.K_MONTHS})
    late = rows.filter(
        (pl.col("month_start") == paths.K_MONTHS[0]) & (pl.col("time") >= paths.K_LATE_VALID_AFTER)
    )
    facts["K_valid_from_2026_11_15"] = {arm: mean_of(late[f"err_{arm}"]) for arm in ("E0", "A2")}
    facts["lead_bands"] = lead_bands(rows=rows, arms=("E0", "A2"), months=paths.K_MONTHS)
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    facts["decision"] = decide(dev=dev, confirm=facts, checks_ok=checks_pass() and not paths.SMOKE)


def run_part(*, part: str, sites: list[str], months: list[date]) -> None:
    """Score the development or the confirmatory block and write its facts file."""
    seeds = finished_seeds(families=paths.MAIN_FAMILIES)
    e0s_ready = bool(finished_seeds(families=("E0S",)))
    source = ArmSource(seeds=seeds, with_e0s=e0s_ready)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows = add_statistics(rows=rows, source=source, months=months)
    arms = source.arms
    print(f"rows: {rows.height:,}; seeds {seeds}; arms {arms}", flush=True)
    try:
        stats = Contrasts(rows=rows, arms=arms)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        write_facts(part=part, facts={"verdict": "inconclusive", "reason": f"{error}"})
        return
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": head_sha(),
        "seeds_finished": len(seeds),
        "seeds_expected": len(paths.SEEDS),
        "stop_line_reached": stop_line_reached(),
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "per_month": per_month(stats=stats, arms=arms),
    }
    if paths.SMOKE:
        facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks={"smoke": tuple(months)})
        write_facts(part=part, facts=facts)
        return
    if part == "dev":
        dev_facts(facts=facts, stats=stats, rows=rows, source=source, sites=sites)
    else:
        confirm_facts(facts=facts, stats=stats, rows=rows, arms=arms)
    write_facts(part=part, facts=facts)


def main() -> None:
    """Parse the options and score one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm", "power-check"), required=True)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    args = parser.parse_args()
    sites = args.sites or pv_sites()["site"].to_list()
    if args.part == "power-check":
        power_check(sites=sites)
        return
    if args.part == "confirm":
        if (paths.SCORE_DIR / "facts_confirm.json").exists() and not paths.SMOKE:
            msg = "the confirmatory block is scored once and facts_confirm.json exists"
            raise SystemExit(msg)
        if not facts_dev_committed():
            msg = "the confirmatory block is scored once facts_dev.json is committed"
            raise SystemExit(msg)
        months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    elif args.months:
        months = [date.fromisoformat(f"{m}-01") for m in args.months]
    else:
        months = list(paths.Y_MONTHS)
    run_part(part=args.part, sites=sites, months=months)


if __name__ == "__main__":
    paths.guarded_main(main)
