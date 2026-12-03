"""Print the checks of experiment 742 that its audit asked for. Every number here is post hoc.

The script reads the stored forecast files of experiment 666 and of arms I, IX, and P, and the
per-seed fit files, and scores them with the rows and losses of `e00742_score.py`. It prints, in
order:

1. Per refit period (the origins each refit forecasts), the mean daylight CRPS of every file and the
   paired changes P - 666, I - 666, IX - 666, I - P, and IX - P. Refits 1 to 3 are scored on the
   headline rows, refit 4 on its own descriptive rows (origins from 2026-08).
2. Per refit period, P - 666 at each farm, under the page's private chart letters.
3. Each seed's CRPS per arm and refit period, the pooled within-cell standard deviation of single
   seeds, and the rough refit-noise standard deviation that follows for the difference of two
   three-seed means, per refit period and over the headline rows. The refit noise is combined with
   the standard deviation of the 14-day-block bootstrap of the overall IX - 666 change into a rough
   95% half-width and a rough 99.861% upper bound for IX - 666.
4. Per farm and overall, q50 minus the forecast mean, where the mean comes from a piecewise-linear
   quantile function through the 11 levels, held flat below q01 and above q99, and the bias of q50
   against observed power, both in points of capacity, on the headline rows.
5. The agreement of the CRPS and the median-error changes of I - 666 across 14-day blocks (their
   correlation and the ratio of their standard deviations), and both changes on rows whose observed
   power is below 5% of capacity and on the other rows.
6. Leave-one-farm-out: the overall CRPS change of every contrast, with its 99.861% 14-day-block
   interval, with each farm dropped in turn.
7. Block-length sensitivity: the overall CRPS change of I - 666, IX - 666, I - P, and IX - P at
   99.861% with 7-, 14-, and 28-day blocks, and P - 666 at 95% with 1-, 7-, 14-, and 28-day blocks.

Run the script with these commands:

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* \
        <python> e00742_audit_checks.py [--resamples N] [--workers 8]
"""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_common as paths
import e00742_export as export
import e00742_score as score
import numpy as np
import polars as pl
from scipy import stats
from studies.pv_dataset import pv_sites

from studies import bootstrap

FILES: Final[tuple[str, ...]] = ("ref", "I", "IX", "P")
"""The scored files: experiment 666's stored file (`ref`) and arms I, IX, and P."""
NAMES: Final[dict[str, str]] = {"ref": "666", "I": "I", "IX": "IX", "P": "P"}
CONTRASTS: Final[tuple[tuple[str, str], ...]] = (
    ("P", "ref"),
    ("I", "ref"),
    ("IX", "ref"),
    ("I", "P"),
    ("IX", "P"),
)
LOW_OUTPUT: Final[float] = 0.05
"""Observed power below this share of capacity counts as a low-output row."""
BLOCK_START: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)


def refit_period() -> pl.Expr:
    """Return the index (1 to 4) of the refit whose forecasts hold the row's origin."""
    origin = pl.col("nwp_init_time")
    expr = pl.lit(0)
    for i, refit in enumerate(solar_fit.REFITS, start=1):
        expr = pl.when(origin >= refit).then(pl.lit(i)).otherwise(expr)
    return expr


def blocks(*, days: int) -> pl.Expr:
    """Return each row's block of `days` days of origins, counted from 2025-11-01."""
    elapsed = (pl.col("nwp_init_time") - pl.lit(BLOCK_START)).dt.total_days()
    return (elapsed // days).cast(pl.String)


def scored() -> pl.DataFrame:
    """Return every scored daylight row with the per-row losses and quantiles of all four files.

    Returns:
        The rows, each with its farm's private chart letter.
    """
    reference = pl.read_parquet(common.OUTPUT_DIR / "solar.parquet")
    arms: dict[str, pl.DataFrame] = {
        arm: pl.read_parquet(paths.export_path(arm=arm)) for arm in ("I", "IX", "P")
    }
    ids = reference["time_series_id"].unique().sort().to_list()
    flags_dir = paths.inputs_dir(arm="P")
    flags = (
        pl.scan_parquet(
            [
                flags_dir / f"{s}.parquet"
                for s in pv_sites().filter(pl.col("time_series_id").is_in(ids))["site"].to_list()
            ]
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_time="time",
            daylight="daylight",
        )
        .collect()
    )
    rows = score.scored_rows(
        reference=reference, arms=arms, flags=flags, refits=list(solar_fit.REFITS)
    )
    for name, frame in {"ref": reference, **arms}.items():
        rows = rows.join(
            frame.select(*score.KEYS, **{f"{q}_{name}": pl.col(q) for q in common.QUANTILES}),
            on=score.KEYS,
            how="left",
            validate="1:1",
        )
    labels = paths.farm_labels(time_series_ids=[int(i) for i in ids])
    return rows.with_columns(
        refit=refit_period(),
        farm=pl.col("time_series_id").cast(pl.Int64).replace_strict(labels, return_dtype=pl.String),
    )


def period_rows(rows: pl.DataFrame) -> pl.DataFrame:
    """Return headline rows of refits 1 to 3 and the descriptive rows of refit 4's origins."""
    return rows.filter((pl.col("headline") & (pl.col("refit") < 4)) | (pl.col("refit") == 4))


def divisor_drift(*, labels: dict[int, str]) -> None:
    """Print, per refit and farm, how far arm P's capacity divisor sits from experiment 666's."""
    out = []
    for path in sorted(paths.fit_dir(arm="P").glob("refit=*_seed=0.parquet")):
        placebo = pl.read_parquet(path).select("time_series_id", "refit", "new_mw").unique()
        stored = (
            pl.read_parquet(common.FIT_DIR / "solar" / path.name)
            .select("time_series_id", new_mw_666="new_mw")
            .unique()
        )
        out.append(placebo.join(stored, on="time_series_id", how="inner", validate="1:1"))
    table = (
        pl.concat(out)
        .with_columns(
            refit=pl.col("refit").dt.strftime("%Y-%m-%d"),
            farm=pl.col("time_series_id")
            .cast(pl.Int64)
            .replace_strict(labels, return_dtype=pl.String),
            drift_pct=100 * (pl.col("new_mw") / pl.col("new_mw_666") - 1),
        )
        .pivot(on="farm", index="refit", values="drift_pct", sort_columns=True)
        .sort("refit")
    )
    print(
        "\n0. Arm P's capacity divisor over experiment 666's, minus 1 (percent), per refit and farm"
    )
    print(table)


def per_refit(rows: pl.DataFrame) -> None:
    """Print each file's mean CRPS and the paired changes per refit, then P - 666 per farm."""
    periods = period_rows(rows)
    table = (
        periods.group_by("refit")
        .agg(
            rows=pl.len(),
            **{f"crps_{NAMES[f]}": pl.col(f"score_{f}").mean() for f in FILES},
            **{
                f"{NAMES[a]}-{NAMES[b]}": (pl.col(f"score_{a}") - pl.col(f"score_{b}")).mean()
                for a, b in CONTRASTS
            },
        )
        .sort("refit")
    )
    print(
        "\n1. Mean daylight CRPS and paired changes per refit period (points of capacity). "
        "Refits 1 to 3: headline rows; refit 4: origins from 2026-08 (descriptive)."
    )
    print(table)
    farm = (
        periods.group_by("refit", "farm")
        .agg(d=(pl.col("score_P") - pl.col("score_ref")).mean())
        .pivot(on="farm", index="refit", values="d")
        .sort("refit")
    )
    print("\n2. P - 666 daylight CRPS per refit period (rows) and farm (columns, chart letters)")
    print(farm.select("refit", *sorted(c for c in farm.columns if c != "refit")))


def seed_table(rows: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's daylight CRPS per file and refit period, scored as `seed_scores` does."""
    periods = period_rows(rows).select(*score.KEYS, "actual", "capacity_mw", "refit")
    folders = {
        "ref": common.FIT_DIR / "solar",
        **{a: paths.fit_dir(arm=a) for a in ("I", "IX", "P")},
    }
    out = []
    for name, folder in folders.items():
        fits = pl.concat(
            [pl.read_parquet(f) for f in sorted(folder.glob("refit=*_seed=*.parquet"))]
        ).select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            seed="seed",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        joined = periods.join(fits, on=score.KEYS, how="inner")
        night = export.night_mask(frame=joined)
        values = np.sort(joined.select(common.QUANTILES).to_numpy(), axis=1)
        values[night] = 0.0
        frame = joined.select("seed", "refit", "actual", "capacity_mw").with_columns(
            **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
        )
        losses = score.per_row_losses(frame=frame, suffix="").with_columns(
            seed=frame["seed"], refit=frame["refit"]
        )
        out.append(
            losses.group_by("refit", "seed")
            .agg(crps=pl.col("score").mean())
            .with_columns(file=pl.lit(NAMES[name]))
        )
    return pl.concat(out)


def refit_noise(rows: pl.DataFrame) -> None:
    """Print the seed table and the rough refit-noise estimate (see the module docstring)."""
    seeds = seed_table(rows)
    wide = seeds.pivot(on="seed", index=["refit", "file"], values="crps", sort_columns=True).sort(
        "refit", "file"
    )
    print("\n3. Each seed's daylight CRPS per refit period and file")
    print(wide)
    headline = seeds.filter(pl.col("refit") < 4)
    cells = headline.group_by("refit", "file").agg(var=pl.col("crps").var(ddof=1))
    pooled = float(np.sqrt(cells["var"].to_numpy().mean()))
    per_period = pooled * np.sqrt(2.0 / 3.0)
    weights = (
        rows.filter(pl.col("headline") & (pl.col("refit") < 4))
        .group_by("refit")
        .agg(n=pl.len())["n"]
        .to_numpy()
    )
    weights = weights / weights.sum()
    year = per_period * float(np.sqrt((weights**2).sum()))
    head = rows.filter(pl.col("headline"))
    difference = (head["score_IX"] - head["score_ref"]).to_numpy()
    block = head["14-day block"].to_numpy()
    unique, index = np.unique(block, return_inverse=True)
    sums = np.bincount(index, weights=difference)
    counts = np.bincount(index).astype(float)
    generator = np.random.default_rng(742)
    drawn = generator.integers(0, len(unique), size=(20_000, len(unique)))
    origin_sd = float((sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)).std(ddof=1))
    total = float(np.hypot(year, origin_sd))
    change = float(difference.mean())
    z95 = float(stats.norm.ppf(0.975))
    z_family = float(stats.norm.ppf(1 - (100 - score.LEVEL) / 200))
    print(
        "Rough refit-noise estimate (normal approximation; about 24 degrees of freedom):\n"
        f"  pooled within-cell SD of single-seed CRPS, 12 cells of refits 1-3: {pooled:.4f}\n"
        f"  SD of a difference of two three-seed means, one refit period: {per_period:.4f}\n"
        f"  the same over the headline rows (refits weighted by rows): {year:.4f}\n"
        f"  SD of the 14-day-block bootstrap of the overall IX - 666 change: {origin_sd:.4f}\n"
        f"  combined SD {total:.4f}; 95% half-width {z95 * total:.4f}; IX - 666 "
        f"{change:+.4f}, rough {score.LEVEL:.3f}% upper bound {change + z_family * total:+.4f}"
    )


def mean_of_quantiles(values: np.ndarray) -> np.ndarray:
    """Return the mean of a piecewise-linear quantile function through 11 levels, flat in the tails.

    Args:
        values: Sorted quantiles, one row per forecast, at `e00666_score.LEVELS`.

    Returns:
        The mean of each row's distribution.
    """
    levels = np.asarray(score.old.LEVELS, dtype=np.float64)
    inner = ((values[:, 1:] + values[:, :-1]) / 2.0 * np.diff(levels)).sum(axis=1)
    return inner + values[:, 0] * levels[0] + values[:, -1] * (1.0 - levels[-1])


def median_and_bias(rows: pl.DataFrame) -> None:
    """Print q50 minus the forecast mean and the bias of q50, per farm and overall."""
    head = rows.filter(pl.col("headline"))
    capacity = head["capacity_mw"].to_numpy()
    actual = head["actual"].to_numpy()
    columns = {"farm": head["farm"]}
    for f in FILES:
        values = np.sort(head.select([f"{q}_{f}" for q in common.QUANTILES]).to_numpy(), axis=1)
        q50 = values[:, 5]
        columns[f"gap_{NAMES[f]}"] = 100 * (q50 - mean_of_quantiles(values)) / capacity
        columns[f"bias_{NAMES[f]}"] = 100 * (q50 / capacity - actual)
    frame = pl.DataFrame(columns)
    means = [pl.col(c).mean() for c in frame.columns if c != "farm"]
    table = pl.concat(
        [
            frame.group_by("farm").agg(means).sort("farm"),
            frame.select(pl.lit("all").alias("farm"), *means),
        ]
    )
    print(
        "\n4. q50 minus the forecast mean (gap_) and q50 minus observed power (bias_), points of "
        "capacity, headline rows; the mean is that of a piecewise-linear quantile function through "
        "the 11 levels, flat below q01 and above q99"
    )
    print(table)


def metric_agreement(rows: pl.DataFrame) -> None:
    """Print how the CRPS and median-error changes of I - 666 agree across blocks and output."""
    head = rows.filter(pl.col("headline")).with_columns(
        d_crps=pl.col("score_I") - pl.col("score_ref"),
        d_mae=pl.col("mae_median_I") - pl.col("mae_median_ref"),
    )
    per_block = head.group_by("14-day block").agg(pl.col("d_crps").mean(), pl.col("d_mae").mean())
    correlation = float(np.corrcoef(per_block["d_crps"], per_block["d_mae"])[0, 1])
    ratio = float(
        per_block["d_mae"].to_numpy().std(ddof=1) / per_block["d_crps"].to_numpy().std(ddof=1)
    )
    split = (
        head.group_by(low=pl.col("actual") < LOW_OUTPUT)
        .agg(rows=pl.len(), d_crps=pl.col("d_crps").mean(), d_mae=pl.col("d_mae").mean())
        .sort("low")
    )
    print(
        f"\n5. I - 666 across {per_block.height} 14-day blocks: correlation of the CRPS and "
        f"median-error changes {correlation:.3f}; SD of the median-error change over SD of the "
        f"CRPS change {ratio:.2f}. By observed power below {LOW_OUTPUT:.0%} of capacity (low):"
    )
    print(split)


@dataclass(frozen=True)
class Task:
    """One interval for a worker process."""

    section: str
    label: str
    level: float
    resamples: int
    losses: pl.DataFrame


def run_task(task: Task) -> dict[str, object]:
    """Return one paired interval of the overall daylight CRPS change; run in a worker."""
    lower, upper = bootstrap.bootstrap_difference_at_level(
        losses=task.losses,
        treatment="arm",
        reference="reference",
        metric="score",
        level=task.level,
        n_resamples=task.resamples,
    )
    arm = task.losses.filter(pl.col("arm") == "arm")["score"].to_numpy()
    reference = task.losses.filter(pl.col("arm") == "reference")["score"].to_numpy()
    return {
        "section": task.section,
        "label": task.label,
        "level": task.level,
        "change": float(arm.mean() - reference.mean()),
        "lower": lower,
        "upper": upper,
    }


def losses_frame(*, rows: pl.DataFrame, arm: str, reference: str, days: int) -> pl.DataFrame:
    """Return the long losses frame of one contrast with blocks of `days` days."""
    keyed = rows.with_columns(
        block=blocks(days=days) if days > 1 else pl.col("origin"),
        row_id=pl.col("valid_time").dt.epoch("s") * 1_000_000
        + (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes(),
    )
    return pl.concat(
        [
            keyed.select(
                arm=pl.lit(name),
                site=pl.col("time_series_id").cast(pl.String),
                time="row_id",
                seed=pl.lit(0),
                month="block",
                score=pl.col(f"score_{suffix}"),
            )
            for name, suffix in (("arm", arm), ("reference", reference))
        ]
    )


def interval_checks(*, rows: pl.DataFrame, resamples: int, workers: int) -> None:
    """Print the leave-one-farm-out and block-length intervals."""
    head = rows.filter(pl.col("headline"))
    tasks: list[Task] = []
    for farm in sorted(head["farm"].unique().to_list()):
        kept = head.filter(pl.col("farm") != farm)
        tasks.extend(
            Task(
                section="6",
                label=f"without farm {farm}: {NAMES[a]} - {NAMES[b]}",
                level=score.LEVEL,
                resamples=resamples,
                losses=losses_frame(rows=kept, arm=a, reference=b, days=14),
            )
            for a, b in CONTRASTS
        )
    for days in (7, 14, 28):
        tasks.extend(
            Task(
                section="7",
                label=f"{days}-day blocks: {NAMES[a]} - {NAMES[b]}",
                level=score.LEVEL,
                resamples=resamples,
                losses=losses_frame(rows=head, arm=a, reference=b, days=days),
            )
            for a, b in CONTRASTS
            if (a, b) != ("P", "ref")
        )
    tasks.extend(
        Task(
            section="7",
            label=f"{days}-day blocks: P - 666",
            level=95.0,
            resamples=resamples,
            losses=losses_frame(rows=head, arm="P", reference="ref", days=days),
        )
        for days in (1, 7, 14, 28)
    )
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        out = list(pool.map(run_task, tasks))
    print(
        "\n6. Leave-one-farm-out, overall daylight CRPS change (points of capacity), "
        f"{score.LEVEL:.3f}% 14-day-block intervals"
    )
    for row in out:
        if row["section"] == "6":
            print(
                f"  {row['label']:32s} {row['change']:+.4f} [{row['lower']:+.4f}, "
                f"{row['upper']:+.4f}]"
            )
    print("\n7. Block-length sensitivity, overall daylight CRPS change (1-day blocks: origins)")
    for row in out:
        if row["section"] == "7":
            print(
                f"  {row['label']:32s} at {row['level']:.3f}%  {row['change']:+.4f} "
                f"[{row['lower']:+.4f}, {row['upper']:+.4f}]"
            )


def main() -> None:
    """Print the audit checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=72_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_float_precision(4)
    print("Experiment 742 audit checks. Every number below is post hoc.")
    rows = scored()
    ids = rows["time_series_id"].unique().cast(pl.Int64).to_list()
    divisor_drift(labels=paths.farm_labels(time_series_ids=ids))
    print(f"scored daylight rows {rows.height:,}; headline {int(rows['headline'].sum()):,}")
    per_refit(rows)
    refit_noise(rows)
    median_and_bias(rows)
    metric_agreement(rows)
    interval_checks(rows=rows, resamples=args.resamples, workers=args.workers)


if __name__ == "__main__":
    main()
