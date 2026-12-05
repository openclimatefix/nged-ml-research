"""Size experiment 745's wind seeds from experiment 666's three stored seeds; fits nothing.

Experiment 666 stored three seeds (0, 1, 2) of one wind recipe and of one solar recipe, so no stored
wind contrast exists to bootstrap as `e00745_power.py` does for solar. The script measures, for each
recipe, the seed variance of the overall CRPS of a three-seed export: it enumerates all 27 ordered
draws of three seeds with replacement, averages each draw's quantiles into an export, scores it, and
scales the variance of the 27 scores by n / (n - 1). The contrast of two independent n-seed exports
then has a seed standard error of `sqrt(2 * V3 * 3 / n)`.

The solar recipe calibrates that estimate. `e00745_power.py` measured the standard error of
experiment 743's paired ten-seed solar contrast from its joint resamples (blocks and seeds, 0.0155
points of capacity); the ratio of that measurement to the solar estimate from three seeds at ten
seeds gives a factor that carries the block part and the effect of pairing. The wind standard error
at ten seeds is that factor times the wind estimate. At other seed counts the wind standard error
follows solar's projected ratios, SE(n) / SE(10) from `power_report.txt`, because the block part
does not shrink with seeds and a pure seed scaling would overstate the gain from more seeds. Both
recipes are scored on valid times before 2026-07-01; solar on daylight half-hours only, wind with
experiment 210's idle mask, as experiment 666 scores them. Three seeds give the seed variance only
two degrees of freedom, so the result is a rough sizing, not a measurement.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug> OMP_NUM_THREADS=1 \
        uv run --no-sync python ml-experiments/00745-*/e00745_wind_power.py
"""

import itertools
import math
import os
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common  # ty: ignore[unresolved-import]
import e00666_score as score  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites, wind_sites

HEADLINE_END: Final = datetime(2026, 7, 1, tzinfo=UTC)
SOLAR_MEASURED_SE_TEN: Final[float] = 0.0155
"""`power_report.txt`: experiment 743's paired ten-seed solar contrast, projected from the joint
resamples of blocks and seeds."""
SOLAR_PROJECTED_SE: Final[dict[int, float]] = {10: 0.0155, 20: 0.0124, 25: 0.0117, 30: 0.0112}
"""`power_report.txt`: the projected standard error of the paired solar contrast at n seeds."""
MARGIN: Final[float] = 0.03
PLACEBO_PASS: Final[float] = 0.95
"""The chance that the placebo's two-sided 90% interval includes zero when the arms truly match."""
SEED_COUNTS: Final[tuple[int, ...]] = (10, 20, 25, 30)
ONE_SIDED_Z: Final[float] = NormalDist().inv_cdf(0.95)
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def cube(*, frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return quantiles over capacity as (rows, seeds, levels) and the observations, by key."""
    seeds = sorted(frame["seed"].unique().to_list())
    wide = frame.sort([*KEYS, "seed"])
    n_rows = wide.height // len(seeds)
    if n_rows * len(seeds) != wide.height:
        msg = "a row lacks a seed"
        raise ValueError(msg)
    values = wide.select(common.QUANTILES).to_numpy() / wide["capacity_mw"].to_numpy()[:, None]
    actual = wide["actual"].to_numpy()[:: len(seeds)]
    return values.reshape(n_rows, len(seeds), len(common.QUANTILES)), actual


def crps(*, quantiles: np.ndarray, actual: np.ndarray) -> float:
    """Return the mean CRPS in points of capacity."""
    d = actual[:, None] - quantiles
    return float(100.0 * np.maximum(score.LEVELS * d, (score.LEVELS - 1.0) * d).mean())


def three_seed_variance(*, values: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Return the CRPS of the three-seed export and V3, the seed variance of that CRPS."""
    n = values.shape[1]
    scores = [
        crps(quantiles=values[:, list(draw)].mean(axis=1), actual=actual)
        for draw in itertools.product(range(n), repeat=n)
    ]
    full = crps(quantiles=values.mean(axis=1), actual=actual)
    return full, float(np.var(scores)) * n / (n - 1)


def wind_frame() -> pl.DataFrame:
    """Return experiment 666's wind seeds with observations and capacity."""
    forecast = pl.read_parquet(common.DATA_DIR / "fits" / "wind" / "*.parquet").with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )
    return score.prepare(forecast=forecast, sites=wind_sites(), mask=True).filter(
        pl.col("valid_time") < HEADLINE_END
    )


def solar_frame() -> pl.DataFrame:
    """Return experiment 666's solar seeds on daylight half-hours with observations and capacity."""
    sites = pv_sites()
    flags = pl.concat(
        [
            pl.read_parquet(common.SOLAR_DIR / f"{s}.parquet").select(
                pl.col("time_series_id").cast(pl.Int8), "init_time", "time", "daylight"
            )
            for s in sites["site"].to_list()
        ]
    )
    forecast = (
        pl.read_parquet(common.DATA_DIR / "fits" / "solar" / "*.parquet")
        .with_columns(pl.col("time_series_id").cast(pl.Int8))
        .join(flags, on=["time_series_id", "init_time", "time"], how="inner")
        .filter(pl.col("daylight"))
        .select(
            "time_series_id",
            "seed",
            *common.QUANTILES,
            power_fcst_init_time="init_time",
            valid_time="time",
        )
    )
    return score.prepare(forecast=forecast, sites=sites, mask=False).filter(
        pl.col("valid_time") < HEADLINE_END
    )


def main() -> None:
    """Print the seed variances, the calibration factor, and the wind seed sizing."""
    results = {}
    for name, frame in (("solar", solar_frame()), ("wind", wind_frame())):
        values, actual = cube(frame=frame)
        full, v3 = three_seed_variance(values=values, actual=actual)
        results[name] = v3
        print(
            f"{name}: {values.shape[0]:,} rows, three-seed export CRPS {full:.4f} points, "
            f"seed SD of that CRPS {math.sqrt(v3):.4f}",
            flush=True,
        )

    def seed_se(v3: float, n: int) -> float:
        return math.sqrt(2.0 * v3 * 3.0 / n)

    factor = SOLAR_MEASURED_SE_TEN / seed_se(results["solar"], 10)
    print(
        f"\nsolar seed-only SE at ten seeds from three stored seeds: "
        f"{seed_se(results['solar'], 10):.4f}; measured (743, blocks and paired seeds): "
        f"{SOLAR_MEASURED_SE_TEN:.4f}; calibration factor {factor:.2f}"
    )
    print(f"\nwind sizing, margin M = {MARGIN} points, one-sided 95%")
    print(
        "seeds per arm | SE | one-sided half-width | P(supported) at true 0 | at true +0.01 | "
        f"at true 0 with the placebo rule (x {PLACEBO_PASS})"
    )
    for n in SEED_COUNTS:
        se = factor * seed_se(results["wind"], 10) * SOLAR_PROJECTED_SE[n] / SOLAR_PROJECTED_SE[10]
        at_zero = NormalDist().cdf(MARGIN / se - ONE_SIDED_Z)
        at_one = NormalDist().cdf((MARGIN - 0.01) / se - ONE_SIDED_Z)
        print(
            f"{n} | {se:.4f} | {ONE_SIDED_Z * se:.4f} | {at_zero:.3f} | {at_one:.3f} | "
            f"{at_zero * PLACEBO_PASS:.3f}"
        )
    print(f"\nrun finished {datetime.now(tz=UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
