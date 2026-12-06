"""Experiment 760: extra readings that the write-up quotes (CPU, read only).

Reads `scores/{dev,sealed}/rows/` under the experiment's data folder and prints, per series
(27 is Walpole, 28 is Bicker Fen): the mean CRPS of arm R and of the month-by-half-hour
climatology in every one of the 25 folds, the series-folds where arm R scores worse than the
climatology (split into development and sealed folds), and the sealed block's mean CRPS of every
arm and baseline. CRPS is in points of capacity and is the mean over the stored rows, which hold
the 10-seed quantile average, as in `e00760_score.py`.

Usage: python e00760_extra_readings.py
"""

from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00760-gsp-extended-folds-arm-r-family"
SERIES: Final[tuple[int, int]] = (28, 27)


def read_rows() -> pl.DataFrame:
    """Return the mean CRPS per series, model, fold, and block, over every stored row."""
    frames = []
    for block in ("dev", "sealed"):
        folder = ML_EXPERIMENTS_DATA_DIR / NAME / "scores" / block / "rows"
        frames.append(
            pl.scan_parquet(sorted(folder.glob("20??-??.parquet")))
            .filter(pl.col("model") != "observed")
            .group_by("time_series_id", "model", "month")
            .agg(crps=pl.col("crps13").mean(), rows=pl.len())
            .with_columns(block=pl.lit(block))
            .collect()
        )
    return pl.concat(frames)


def print_phase_hours() -> None:
    """Print the hours of each device in the phase time log of the real run and the smoke run."""
    for log in ("phase_times.tsv", "smoke_phase_times.tsv"):
        frame = (
            pl.read_csv(
                ML_EXPERIMENTS_DATA_DIR / NAME / "logs" / log,
                separator="\t",
                has_header=False,
                new_columns=["phase", "device", "start", "end", "exit_code"],
            )
            .with_columns(
                hours=(
                    pl.col("end").str.to_datetime("%Y-%m-%dT%H:%M:%SZ")
                    - pl.col("start").str.to_datetime("%Y-%m-%dT%H:%M:%SZ")
                ).dt.total_seconds()
                / 3600
            )
            .group_by("device")
            .agg(hours=pl.col("hours").sum(), phases=pl.len())
            .sort("device")
        )
        for row in frame.iter_rows(named=True):
            print(f"{log}: {row['device']} {row['hours']:.3f} hours in {row['phases']} phases")


def main() -> None:
    """Print the readings."""
    fold = read_rows()
    for series in SERIES:
        sub = fold.filter(pl.col("time_series_id") == series)
        wide = sub.pivot(on="model", index=["month", "block"], values="crps").sort("month")
        print(f"series {series}: arm R and climatology CRPS per fold")
        for row in wide.iter_rows(named=True):
            print(
                f"  {row['month']} ({row['block']}): R {row['R']:.2f}, "
                f"climatology {row['climatology']:.2f}"
            )
        worse = wide.filter(pl.col("R") > pl.col("climatology"))
        print(
            f"series {series}: arm R is worse than climatology in {worse.height} of "
            f"{wide.height} folds ({worse.filter(pl.col('block') == 'dev').height} development, "
            f"{worse.filter(pl.col('block') == 'sealed').height} sealed): "
            f"{worse['month'].to_list()}"
        )
    sealed = (
        fold.filter(pl.col("block") == "sealed")
        .group_by("time_series_id", "model")
        .agg(
            crps=(pl.col("crps") * pl.col("rows")).sum() / pl.col("rows").sum(),
            rows=pl.col("rows").sum(),
        )
        .sort("time_series_id", "model")
    )
    print("sealed block: mean CRPS per series and model")
    for row in sealed.iter_rows(named=True):
        print(
            f"  series {row['time_series_id']} {row['model']}: "
            f"{row['crps']:.3f} ({row['rows']} rows)"
        )
    print_phase_hours()


if __name__ == "__main__":
    main()
