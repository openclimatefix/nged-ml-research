"""Experiment 761: the median forecast minus the mean forecast, per series and arm (CPU).

The seam stitching and the recalibration transform the 13 quantiles only, so only M0 and M1 have a
mean forecast. Each is the 5-seed average of experiment 756's stored `mean` column. The check is
the mean over experiment 756's selection rows of (the 5-seed average median minus the 5-seed
average mean), in points of capacity. Usage: `python e00761_checks.py`.
"""

import e00761_core as core
import e00761_run as run
import numpy as np
import polars as pl


def main() -> None:
    """Print the median minus mean forecast per arm and series."""
    truth = pl.read_parquet(run.SOURCE_DIR / "scores" / "truth.parquet")
    sums: dict[tuple[str, int], list[float]] = {}
    for fold in run.FOLDS:
        for arm in run.BASE_ARMS:
            keys, stack = run.read_seed_stack(arm=arm, fold=fold)
            means = np.stack(
                [
                    pl.read_parquet(
                        run.SOURCE_DIR / "seed_preds13" / arm / f"{fold}_s{seed}.parquet"
                    )
                    .with_columns(
                        power_fcst_init_time=pl.col("power_fcst_init_time") + run.ORIGIN_RELABEL,
                        time_series_id=pl.col("time_series_id").cast(pl.Int32),
                    )
                    .sort(run.KEYS)["mean"]
                    .to_numpy()
                    .astype(np.float64)
                    for seed in run.SEEDS
                ]
            ).mean(axis=0)
            ctx = run.fold_context(fold=fold, keys=keys, truth=truth)
            median = run.seed_average(stack=stack, deleted=run.NO_DELETION)[:, core.Q50]
            for series in run.SERIES:
                mask = ctx["scored"] & ctx["selection"] & (ctx["series"] == series)
                total, count = sums.setdefault((arm, series), [0.0, 0.0])
                sums[(arm, series)] = [
                    total + float((median[mask] - means[mask]).sum()),
                    count + float(mask.sum()),
                ]
    for (arm, series), (total, count) in sorted(sums.items()):
        print(
            f"median minus mean forecast, {arm}, series {series}: {total / count * 100:+.4f} points"
        )


if __name__ == "__main__":
    main()
