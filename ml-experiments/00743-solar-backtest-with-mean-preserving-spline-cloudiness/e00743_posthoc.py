"""Print experiment 743's post-hoc checks, after the full run. Every number here is post hoc.

The script reads `scores/seed_scores.csv` and `scores/seed_changes.csv`, which `e00743_score.py`
wrote, and the ten-seed exports of arms I and S. It prints, in order:

1. Retraining noise: the standard deviation across the ten seeds of each arm's single-seed daylight
   CRPS and normalised MAE of the median on the headline rows, the standard deviation of the ten
   paired per-seed changes (arm S minus arm I), the standard error of their mean, and a rough
   normal-approximation 95% half-width for the ten-seed paired change.
2. The ensemble gain of each arm: the mean single-seed CRPS minus the CRPS of the ten-seed export,
   which explains why the export-level change differs from the per-seed paired change.
3. Per farm and overall, on the headline rows: q50 minus the forecast mean, where the mean comes
   from a piecewise-linear quantile function through the 11 levels, held flat below q01 and above
   q99, and q50 minus observed power, both in points of capacity, for the ten-seed exports.
4. Leave-one-farm-out: the export-level CRPS change (S10 minus I10) on the headline rows with each
   farm dropped in turn, as a point estimate.

Farms are named by experiment 742's private letters; the output carries no generator name or id.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_posthoc.py
"""

import math
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

Z_95 = 1.959964


def retraining_noise() -> None:
    """Print the spread across seeds of each arm's score and of the paired change."""
    seeds = pl.read_csv(paths.SCORE_DIR / "seed_scores.csv").filter(
        pl.col("source").is_in(["I", "S"])
    )
    print("\n1. Spread across the ten seeds, headline rows, points of capacity")
    print(
        seeds.group_by("source")
        .agg(
            seeds=pl.len(),
            crps_mean=pl.col("crps").mean(),
            crps_sd=pl.col("crps").std(),
            crps_min=pl.col("crps").min(),
            crps_max=pl.col("crps").max(),
            nmae_sd=pl.col("nmae").std(),
        )
        .sort("source")
    )
    changes = pl.read_csv(paths.SCORE_DIR / "seed_changes.csv")["change"]
    sd = float(changes.to_numpy().std(ddof=1))
    error = sd / math.sqrt(changes.len())
    print(
        f"paired change S - I: mean {changes.mean():+.4f}, SD across seeds {sd:.4f}, range "
        f"{changes.min():+.4f} to {changes.max():+.4f}, standard error of the ten-seed mean "
        f"{error:.4f}, rough 95% half-width +/-{Z_95 * error:.4f}"
    )
    seed_ensemble = seeds.group_by("source").agg(pl.col("crps").mean()).sort("source")
    print("\n2. Mean single-seed CRPS by arm (the ensemble gain is this minus the export's CRPS)")
    print(seed_ensemble)


def mean_of_quantiles(values: np.ndarray) -> np.ndarray:
    """Return the mean of a piecewise-linear quantile function through 11 levels, flat in the tails.

    Args:
        values: Sorted quantiles, one row per forecast.

    Returns:
        The mean of each row's distribution.
    """
    levels = np.asarray(e742.old.LEVELS, dtype=np.float64)
    inner = ((values[:, 1:] + values[:, :-1]) / 2.0 * np.diff(levels)).sum(axis=1)
    return inner + values[:, 0] * levels[0] + values[:, -1] * (1.0 - levels[-1])


def export_checks() -> None:
    """Print the export CRPS, q50 minus mean, bias, and the leave-one-farm-out change."""
    arm_i = pl.read_parquet(paths.I10_EXPORT_PATH)
    arm_s = pl.read_parquet(paths.EXPORT_PATH)
    ids = arm_s["time_series_id"].unique().cast(pl.Int64).to_list()
    flags = (
        pl.scan_parquet(
            [
                e742_paths.inputs_dir(arm="P") / f"{s}.parquet"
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
    rows = e742.scored_rows(
        reference=arm_i, arms={"S": arm_s}, flags=flags, refits=list(solar_fit.REFITS)
    ).filter(pl.col("headline"))
    for name, frame in (("I", arm_i), ("S", arm_s)):
        rows = rows.join(
            frame.select(*e742.KEYS, **{f"{q}_{name}": pl.col(q) for q in common.QUANTILES}),
            on=e742.KEYS,
            how="left",
            validate="1:1",
        )
    labels = paths.farm_labels()
    rows = rows.with_columns(
        farm=pl.col("time_series_id").cast(pl.Int64).replace_strict(labels, return_dtype=pl.String)
    )
    print(
        f"\n2b. Ten-seed export CRPS, headline rows ({rows.height:,}): I10 "
        f"{rows['score_ref'].mean():.4f}, S10 {rows['score_S'].mean():.4f}"
    )
    capacity = rows["capacity_mw"].to_numpy()
    actual = rows["actual"].to_numpy()
    columns: dict[str, object] = {"farm": rows["farm"]}
    for name in ("I", "S"):
        values = np.sort(
            rows.select([f"{q}_{name}" for q in common.QUANTILES]).to_numpy().astype(np.float64),
            axis=1,
        )
        columns[f"gap_{name}"] = 100 * (values[:, 5] - mean_of_quantiles(values)) / capacity
        columns[f"bias_{name}"] = 100 * (values[:, 5] / capacity - actual)
    frame = pl.DataFrame(columns)
    means = [pl.col(c).mean() for c in frame.columns if c != "farm"]
    print(
        "\n3. q50 minus the forecast mean (gap_) and q50 minus observed power (bias_), points of "
        "capacity, ten-seed exports, headline rows"
    )
    print(
        pl.concat(
            [
                frame.group_by("farm").agg(means).sort("farm"),
                frame.select(pl.lit("all").alias("farm"), *means),
            ]
        )
    )
    change = rows.select(farm="farm", change=pl.col("score_S") - pl.col("score_ref"))
    dropped = [
        (farm, float(change.filter(pl.col("farm") != farm)["change"].mean()))
        for farm in sorted(change["farm"].unique().to_list())
    ]
    print("\n4. Leave-one-farm-out export-level CRPS change S10 - I10, headline rows")
    print(f"all farms {change['change'].mean():+.4f}")
    for farm, value in dropped:
        print(f"without farm {farm}: {value:+.4f}")


def main() -> None:
    """Print the post-hoc checks."""
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_float_precision(4)
    print("Experiment 743 post-hoc checks. Every number below is post hoc.")
    retraining_noise()
    export_checks()


if __name__ == "__main__":
    main()
