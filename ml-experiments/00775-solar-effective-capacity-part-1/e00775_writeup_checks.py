"""Read-only checks that the write-up of experiment 775 quotes beside the printed score report.

The script rescored nothing and refits nothing. It reads the stored per-row score tables, the base
rows, and the served forecasts that `e00775_score.py` and `e00775_predict.py` wrote, and prints:

1. The median minus the approximate mean of each arm's forecast, per farm (the forecast stores
   quantiles only, so the mean is the trapezoid integral of the quantile function over the 11
   levels, rescaled to the span from the 0.01 to the 0.99 level).
2. Leave-one-farm-out point estimates of the nine deciding contrasts' T and CRPS (no interval).
3. The paired difference between the stored forecast R and the rebuilt control R0 on file 666, with
   its 14-day-block bootstrap interval at the deciding level, to size the control against the
   audit's trigger 5.
4. How arm C changes the 0.01 quantile at half-hours whose observed power is exactly zero, which
   explains the jump of its strictly-below-q01 share.
5. The mean shift of the median forecast that each arm makes, in points of capacity.

    .venv/bin/python e00775_writeup_checks.py > $DATA/00775-.../scores/writeup_checks.txt

Only farm labels (A to F) are printed, read from the private labels file at run time.
"""

import json
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DATA_DIR: Final = ML_EXPERIMENTS_DATA_DIR / "00775-solar-effective-capacity-part-1"
SCORE_DIR: Final = DATA_DIR / "scores"
LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
    0.95,
    0.99,
)
QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(f"q{round(100 * p):02d}" for p in LEVELS)
KEYS: Final[tuple[str, ...]] = ("time_series_id", "valid_time", "nwp_init_time")
OTHER_COLUMNS: Final[tuple[str, ...]] = ("crps", "tail", "gt99", "le99")
RESAMPLES: Final = 40_000
LEVEL_LOW: Final = 100 * (0.05 / 9) / 2
SEED: Final = 775


def labels() -> dict[int, str]:
    """Return the private map from `time_series_id` to the anonymous farm label."""
    raw = json.loads((DATA_DIR / "private" / "labels.json").read_text())
    return {int(key): value for key, value in raw.items()}


def block_difference_interval(
    *, difference: np.ndarray, block: np.ndarray, mask: np.ndarray
) -> tuple[float, float, float]:
    """Return the mean difference and its interval from 14-day blocks of origins resampled."""
    ids = np.unique(block[mask])
    sums = np.array([difference[mask & (block == b)].sum() for b in ids])
    counts = np.array([(mask & (block == b)).sum() for b in ids], dtype=float)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ids), size=(RESAMPLES, len(ids)))
    resampled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(resampled, [LEVEL_LOW, 100 - LEVEL_LOW])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def median_minus_mean(*, base: pl.DataFrame) -> None:
    """Print the median minus the approximate mean, per farm, in points of capacity."""
    farm_label = labels()
    weights = np.diff(np.array(LEVELS))
    for arm in ("R0", "A", "B", "C"):
        served = pl.read_parquet(DATA_DIR / "served" / "PM30" / f"{arm}.parquet").join(
            base.select([*KEYS, "capacity_mw"]), on=list(KEYS), how="inner"
        )
        q = served.select(QUANTILE_COLUMNS).to_numpy().astype(float)
        mean = ((q[:, 1:] + q[:, :-1]) / 2 * weights).sum(axis=1) / weights.sum()
        gap = 100 * (q[:, 5] - mean) / served["capacity_mw"].to_numpy().astype(float)
        ids = served["time_series_id"].to_numpy()
        parts = ", ".join(
            f"{farm_label[i]} {gap[ids == i].mean():+.3f}" for i in sorted(farm_label)
        )
        print(f"median minus approximate mean, PM30 {arm}: pooled {gap.mean():+.3f}; {parts}")


def leave_one_farm_out(*, base: pl.DataFrame) -> None:
    """Print the point estimates of K1 to K3 without each farm, for T and CRPS."""
    farm_label = labels()
    rows = pl.read_parquet(SCORE_DIR / "rows_PM30.parquet")
    ids = base["time_series_id"].to_numpy()
    clear = base["clear"].to_numpy()
    for arm in ("A", "B", "C"):
        t_diff = rows[f"tail__{arm}"].to_numpy() - rows["tail__R0"].to_numpy()
        c_diff = rows[f"crps__{arm}"].to_numpy() - rows["crps__R0"].to_numpy()
        parts = []
        for i in sorted(farm_label):
            keep = ids != i
            t_point = t_diff[keep & clear].mean()
            c_point = c_diff[keep].mean()
            parts.append(f"without {farm_label[i]}: T {t_point:+.5f}, CRPS {c_point:+.5f}")
        full_t, full_c = t_diff[clear].mean(), c_diff.mean()
        print(
            f"leave one farm out, arm {arm} minus R0 on PM30 (all farms: T {full_t:+.5f}, "
            f"CRPS {full_c:+.5f}): " + "; ".join(parts)
        )


def stored_against_rebuilt(*, base: pl.DataFrame) -> None:
    """Print R minus R0 on file 666 and on the other files, with block intervals."""
    block = base["block"].to_numpy()
    clear = base["clear"].to_numpy()
    everything = np.ones(base.height, dtype=bool)
    for file in ("PM30", "C30", "IX", "666"):
        rows = pl.read_parquet(SCORE_DIR / f"rows_{file}.parquet")
        for metric, mask, name in (("tail", clear, "T"), ("crps", everything, "CRPS")):
            diff = rows[f"{metric}__R"].to_numpy().astype(float) - rows[
                f"{metric}__R0"
            ].to_numpy().astype(float)
            point, low, high = block_difference_interval(difference=diff, block=block, mask=mask)
            print(
                f"R minus R0, {file}, {name}: {point:+.6f} [{low:+.6f}, {high:+.6f}] "
                f"half-width {(high - low) / 2:.6f}"
            )


def zero_ties(*, base: pl.DataFrame) -> None:
    """Print how often arm C's q01 is above zero where the observed power is exactly zero."""
    for arm in ("R0", "C"):
        served = pl.read_parquet(DATA_DIR / "served" / "PM30" / f"{arm}.parquet").join(
            base.select([*KEYS, "actual"]), on=list(KEYS), how="inner"
        )
        zeros = served.filter(pl.col("actual") == 0)
        print(
            f"PM30 {arm}: {zeros.height} half-hours with observed power exactly zero "
            f"({100 * zeros.height / served.height:.2f}% of headline rows); "
            f"q01 above zero at {100 * float(np.mean(zeros['q01'].to_numpy() > 0)):.1f}% of them"
        )


def median_shift(*, base: pl.DataFrame) -> None:
    """Print each arm's mean change of q50 against R0, in points of capacity, on all rows."""
    r0 = pl.read_parquet(DATA_DIR / "served" / "PM30" / "R0.parquet").join(
        base.select([*KEYS, "capacity_mw"]), on=list(KEYS), how="inner"
    )
    for arm in ("A", "B", "C"):
        served = pl.read_parquet(DATA_DIR / "served" / "PM30" / f"{arm}.parquet").join(
            base.select(KEYS), on=list(KEYS), how="inner"
        )
        joined = r0.join(served, on=list(KEYS), suffix="_arm")
        shift = 100 * (joined["q50_arm"] - joined["q50"]) / joined["capacity_mw"]
        print(f"PM30 arm {arm}: mean q50 minus R0's q50 {shift.mean():+.4f} points of capacity")


def other_slices(*, base: pl.DataFrame) -> None:
    """Print the share above q99, T, and CRPS of PM30 on the observed-clear and cloudy slices."""
    rows = pl.read_parquet(SCORE_DIR / "rows_PM30.parquet")
    observed_clear = base["obs_clear"].fill_null(value=False).to_numpy()
    cloudy = base["cloudy"].fill_null(value=False).to_numpy()
    for name, mask in (("observed-clear (CAMS)", observed_clear), ("forecast-cloudy", cloudy)):
        for arm in ("R0", "A", "B", "C"):
            values = {c: float(rows[f"{c}__{arm}"].to_numpy()[mask].mean()) for c in OTHER_COLUMNS}
            parts = ", ".join(f"{c} {v:.4f}" for c, v in values.items())
            print(f"PM30 {name} slice, {int(mask.sum())} rows, arm {arm}: {parts}")


def main() -> None:
    """Run every check."""
    base = pl.read_parquet(SCORE_DIR / "base_rows.parquet")
    for file in ("PM30", "C30", "IX", "666"):
        keys = pl.read_parquet(SCORE_DIR / f"rows_{file}.parquet", columns=list(KEYS))
        if not keys.equals(base.select(KEYS)):
            msg = f"rows_{file}.parquet is not in the order of base_rows.parquet"
            raise AssertionError(msg)
    median_minus_mean(base=base)
    leave_one_farm_out(base=base)
    stored_against_rebuilt(base=base)
    zero_ties(base=base)
    median_shift(base=base)
    other_slices(base=base)


if __name__ == "__main__":
    main()
