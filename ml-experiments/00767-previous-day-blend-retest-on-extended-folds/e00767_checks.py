"""Experiment 767: the median-minus-mean check of arm R's stored forecasts (CPU).

For each series and development month, prints the mean over the scored rows of the 10-seed average
median minus the 10-seed average mean (points of capacity), and the mean over all development
months. The scored rows are the rows of `rows.parquet` (cleaned readings, 672-half-hour windows).

Usage: python e00767_checks.py
"""

import json
import os
from pathlib import Path
from typing import Final

import e00767_run as run
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00767-previous-day-blend-retest-on-extended-folds"
DATA: Final[Path] = Path(os.environ.get("E767_OUT", ML_EXPERIMENTS_DATA_DIR / NAME))


def main() -> None:
    """Write `median_minus_mean.json` and print the per-series mean over the development months."""
    rows = pl.read_parquet(
        DATA / "rows.parquet",
        columns=["month", "time_series_id", "power_fcst_init_time", "valid_time", "R_q50"],
    )
    out: dict[str, float] = {}
    sums = {28: [0.0, 0], 27: [0.0, 0]}
    for month in sorted(rows["month"].unique().to_list()):
        frames = []
        for seed in run.SEEDS:
            frame = (
                pl.read_parquet(
                    run.PREDS / f"{month}_s{seed}.parquet",
                    columns=["time_series_id", "power_fcst_init_time", "valid_time", "mean"],
                )
                .with_columns(
                    pl.col("time_series_id").cast(pl.Int32),
                    power_fcst_init_time=pl.col("power_fcst_init_time")
                    + pl.duration(hours=run.STAMP_SHIFT_HOURS),
                )
                .filter(pl.col("valid_time") < run.VALID_END)
            )
            frames.append(frame.rename({"mean": f"m{seed}"}))
        merged = frames[0]
        for f in frames[1:]:
            merged = merged.join(f, on=run.KEYS, how="inner", validate="1:1")
        merged = merged.with_columns(mean10=pl.mean_horizontal([f"m{s}" for s in run.SEEDS]))
        joined = rows.filter(pl.col("month") == month).join(
            merged.select(*run.KEYS, "mean10"), on=run.KEYS, how="inner", validate="1:1"
        )
        for series in (28, 27):
            sub = joined.filter(pl.col("time_series_id") == series)
            gap = (sub["R_q50"] - sub["mean10"]).to_numpy().astype(np.float64) * 100
            out[f"{month}_{series}"] = float(gap.mean())
            sums[series][0] += float(gap.sum())
            sums[series][1] += len(gap)
    out["mean_28"] = sums[28][0] / sums[28][1]
    out["mean_27"] = sums[27][0] / sums[27][1]
    (DATA / "median_minus_mean.json").write_text(json.dumps(out, indent=1))
    print(out["mean_28"], out["mean_27"])


if __name__ == "__main__":
    main()
