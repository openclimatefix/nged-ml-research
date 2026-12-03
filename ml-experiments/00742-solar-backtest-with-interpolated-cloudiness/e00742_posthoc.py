"""Post-hoc analysis of experiment 742: why the placebo moved, and arms I and IX against arm P.

Every number this script prints is post hoc: the analysis was written after the full-run report
(`e00742_score.py`) had been read, and the pre-registered verdicts stay as that report printed
them.

Part 1 checks the capacity divisor of each refit. Each fit scales its training target by the ratio
of a new capacity (`capacity_before`, the 99.9th percentile of cleaned power over the 730 days
before the refit) to the farm's stored effective capacity, and multiplies the predicted fraction by
the new capacity. Experiment 666 computed the new capacity from the cleaned power of its own day,
and stored it as `new_mw` in its fit files. For each refit, the script prints the largest relative
difference between arm P's `new_mw` and experiment 666's, whether arms I and IX share arm P's
`new_mw`, and the largest absolute difference between arm P's and experiment 666's q50 for each
seed, in points of the farm's stored effective capacity.

Part 2 scores the paired contrasts I minus P and IX minus P. Arm P shares the capacity divisor, the
training truth, the rows, the seeds, and the network with arms I and IX, so the contrasts isolate
the change of inputs. The rows, the losses, the scopes, the 14-day-block bootstrap, and the
Bonferroni level are those of `e00742_score.py`, with arm P's stored file in place of experiment
666's as the reference.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* \
        <python> e00742_posthoc.py [--resamples N] [--workers 8]
"""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_common as paths
import e00742_score as score
import polars as pl
from studies.pv_dataset import pv_sites

POSTHOC_ARMS: Final[tuple[paths.ArmType, ...]] = ("I", "IX")
FIT_KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]


def capacity_check() -> None:
    """Print, per refit and seed, how arm P's capacity divisor and q50 differ from experiment 666's.

    Raises:
        AssertionError: When arm P's fit rows differ from experiment 666's, or when arms I and IX
            do not share arm P's `new_mw`.
    """
    stored = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int32), stored_mw="effective_capacity_mw"
    )
    rows = []
    for path in sorted(paths.fit_dir(arm="P").glob("refit=*_seed=*.parquet")):
        placebo = pl.read_parquet(path)
        reference = pl.read_parquet(common.FIT_DIR / "solar" / path.name)
        assert (
            placebo.select(FIT_KEYS)
            .sort(FIT_KEYS)
            .equals(reference.select(FIT_KEYS).sort(FIT_KEYS))
        ), f"{path.name}: arm P and experiment 666 hold different rows"
        for arm in POSTHOC_ARMS:
            other = pl.read_parquet(paths.fit_dir(arm=arm) / path.name)
            same = (
                other.select("time_series_id", "new_mw")
                .unique()
                .sort("time_series_id")
                .equals(placebo.select("time_series_id", "new_mw").unique().sort("time_series_id"))
            )
            assert same, f"{path.name}: arm {arm}'s new_mw differs from arm P's"
        joined = placebo.join(reference, on=FIT_KEYS, how="inner", validate="1:1", suffix="_666")
        joined = joined.join(stored, on="time_series_id", how="left", validate="m:1")
        rows.append(
            joined.select(
                refit=pl.col("refit").first().dt.strftime("%Y-%m-%d"),
                seed=pl.col("seed").first(),
                rows=pl.len(),
                max_new_mw_rel_pct=(100 * (pl.col("new_mw") / pl.col("new_mw_666") - 1))
                .abs()
                .max(),
                min_new_mw_rel_pct=(100 * (pl.col("new_mw") / pl.col("new_mw_666") - 1)).min(),
                max_new_mw_rel_pct_signed=(
                    100 * (pl.col("new_mw") / pl.col("new_mw_666") - 1)
                ).max(),
                max_abs_dq50_points=(
                    100 * (pl.col("q50") - pl.col("q50_666")).abs() / pl.col("stored_mw")
                ).max(),
                mean_abs_dq50_points=(
                    100 * (pl.col("q50") - pl.col("q50_666")).abs() / pl.col("stored_mw")
                ).mean(),
                identical_q50=(pl.col("q50") == pl.col("q50_666")).all(),
            )
        )
    table = pl.concat(rows).sort("refit", "seed")
    print(
        "\nPart 1. Arm P against experiment 666, per refit and seed: relative difference of the "
        "capacity divisor new_mw (percent; signed minimum and maximum, and largest absolute), and "
        "the absolute difference in q50 (points of the farm's stored effective capacity). Arms I "
        "and IX share arm P's new_mw at every refit and seed (asserted)."
    )
    print(table)


def headline_rows() -> pl.DataFrame:
    """Return the scored daylight rows with arm P's file as the reference and arms I and IX."""
    reference = pl.read_parquet(paths.export_path(arm="P"))
    arms: dict[str, pl.DataFrame] = {
        arm: pl.read_parquet(paths.export_path(arm=arm)) for arm in POSTHOC_ARMS
    }
    for arm, frame in arms.items():
        assert (
            frame.select(score.KEYS)
            .sort(score.KEYS)
            .equals(reference.select(score.KEYS).sort(score.KEYS))
        ), f"arm {arm} and arm P do not hold the same rows"
    flags_dir = paths.inputs_dir(arm="P")
    ids = reference["time_series_id"].unique().to_list()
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
        .join(
            reference.select("time_series_id", "nwp_init_time").unique().lazy(),
            on=["time_series_id", "nwp_init_time"],
            how="semi",
        )
        .collect()
    )
    return score.scored_rows(
        reference=reference, arms=arms, flags=flags, refits=list(solar_fit.REFITS)
    )


def contrasts_against_placebo(*, rows: pl.DataFrame, resamples: int, workers: int) -> None:
    """Print the paired changes I minus P and IX minus P with their intervals."""
    headline = rows.filter(pl.col("headline")).with_columns(
        row_id=pl.col("valid_time").dt.epoch("s") * 1_000_000
        + (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes(),
    )
    print(f"\nheadline rows: {headline.height:,}")
    means = headline.select(
        crps_P=pl.col("score_ref").mean(),
        nmae_P=pl.col("mae_median_ref").mean(),
        **{f"crps_{a}": pl.col(f"score_{a}").mean() for a in POSTHOC_ARMS},
        **{f"nmae_{a}": pl.col(f"mae_median_{a}").mean() for a in POSTHOC_ARMS},
    )
    print("Absolute scores on the headline rows (points of capacity)")
    print(means)
    tasks = score.contrast_tasks(headline=headline, arms=list(POSTHOC_ARMS), resamples=resamples)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        out = list(pool.map(score.interval_task, tasks))
    table = pl.DataFrame(out)
    print(
        f"\nPart 2 (post hoc). Paired change, arm minus arm P (points of capacity; negative is "
        f"better), headline rows. Each interval at {score.LEVEL:.3f}% (the level of the "
        f"pre-registered family of {score.N_CONTRASTS} contrasts); 14-day blocks of origins "
        "unless the row says origin or calendar month."
    )
    for row in table.iter_rows(named=True):
        print(
            f"{row['arm']:3s}-P {row['metric']:10s} {row['scope']:18s} {row['blocks_kind']:14s} "
            f"{row['rows']:>9,} rows  {row['change']:+.4f} [{row['lower']:+.4f}, "
            f"{row['upper']:+.4f}]",
            flush=True,
        )
    table.write_csv(paths.SCORE_DIR / "posthoc_contrasts_vs_P.csv")


def main() -> None:
    """Print the post-hoc report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=72_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    print("Experiment 742 post-hoc report. Every number below is post hoc.")
    capacity_check()
    rows = headline_rows()
    contrasts_against_placebo(rows=rows, resamples=args.resamples, workers=args.workers)


if __name__ == "__main__":
    main()
