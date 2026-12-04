"""Estimate the noise of a ten-seed and a twenty-seed export contrast, fitting nothing.

The script reads experiment 743's stored ten-seed solar arms I (seeds 0 to 9, experiment 666's
recipe) and S (seeds 0 to 9, production's interpolation) and treats the S10 - I10 export contrast
as a stand-in for experiment 745's deciding contrast PM20 - C20: the overall daylight CRPS of the
ten-seed mean forecast, on experiment 742's headline rows. An export is the mean of the seeds'
quantiles, each seed sorted within the row and zeroed at night, as experiment 743 scores it.

The interval resamples 14-day blocks of origins and seeds jointly. Each of `SEED_DRAWS` seed draws
takes ten seed indices with replacement, the same indices in both arms because experiment 745's
arms share their seed numbers, and averages each arm's drawn seeds into an export. The per-block
sums of the paired CRPS change are stored per seed draw. Each of `RESAMPLES` resamples then pairs
one seed draw at random with a draw of the blocks. A sensitivity row draws the two arms' seeds
independently.

The projection to n seeds starts from the joint resamples, so the interaction of blocks and seeds
stays in: `V(n) = V_joint - V_seed + V_seed * n0 / (n0 - 1) * n0 / n`, where `V_joint` is the
variance of the joint resamples, `V_seed` the variance over seed draws with every block (as drawn,
with replacement), and `n0 = 10`. The factor n0 / (n0 - 1) undoes the shrinkage of a
with-replacement draw; the variance of ten seeds has nine degrees of freedom, so the seed part
itself is uncertain by about a third of its standard deviation. A normal approximation with the
block-only and seed-only parts added is printed beside the projection.

Under a true difference of zero, the one-sided 95% test of `PM20 - C20 < M` gives `supported` with
probability
`Phi(M / SE - 1.645)` and `refuted` (the lower bound at or above M) with probability
`1 - Phi(M / SE + 1.645)`.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        OMP_NUM_THREADS=1 uv run --no-sync python ml-experiments/00745-*/e00745_power.py
"""

import math
import os
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common  # ty: ignore[unresolved-import]
import e00666_solar_fit as solar_fit  # ty: ignore[unresolved-import]
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as paths  # ty: ignore[unresolved-import]
import e00743_score as e743  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

SEED_DRAWS: Final[int] = 400
RESAMPLES: Final[int] = 40_000
RANDOM_SEED: Final[int] = 745
ONE_SIDED_Z: Final[float] = NormalDist().inv_cdf(0.95)
TWO_SIDED_Z: Final[float] = NormalDist().inv_cdf(0.975)
MARGINS: Final[tuple[float, ...]] = (0.01, 0.02, 0.03, 0.05)
TRUE_DIFFERENCES: Final[tuple[float, ...]] = (0.0, 0.01, 0.02)
SEED_COUNTS: Final[tuple[int, ...]] = (10, 20, 25, 30)
DECIDING_MARGIN: Final[float] = 0.03
"""The margin the maintainer chose on 2026-12-04."""


def export_crps(*, quantiles: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Return the per-row CRPS in points of capacity of quantiles already in units of capacity."""
    d = actual[:, None] - quantiles
    levels = np.asarray(e742.old.LEVELS, dtype=np.float64)
    return 100.0 * np.maximum(levels * d, (levels - 1.0) * d).mean(axis=1)


def seed_cube(*, frame: pl.DataFrame, headline: pl.DataFrame, name: str) -> np.ndarray:
    """Return the quantiles over capacity as (rows, seeds, levels), rows in `headline` order."""
    e743.check_seeds(frame=frame, name=name, seeds=list(paths.SEEDS))
    joined = (
        headline.select(*e742.KEYS, "capacity_mw")
        .with_row_index("row")
        .join(frame, on=e742.KEYS, how="inner")
    )
    seeds = sorted(joined["seed"].unique().to_list())
    cube = np.full((headline.height, len(seeds), len(common.QUANTILES)), np.nan)
    rows = joined["row"].to_numpy()
    seed_index = np.searchsorted(seeds, joined["seed"].to_numpy())
    values = joined.select(common.QUANTILES).to_numpy() / joined["capacity_mw"].to_numpy()[:, None]
    cube[rows, seed_index] = values
    if np.isnan(cube).any():
        msg = "a headline row lacks a seed"
        raise ValueError(msg)
    return cube


def block_change(
    *,
    cubes: dict[str, np.ndarray],
    draw_s: np.ndarray,
    draw_i: np.ndarray,
    actual: np.ndarray,
    block: np.ndarray,
) -> np.ndarray:
    """Return the per-block sums of the export CRPS change S - I for one draw of seeds."""
    change = export_crps(quantiles=cubes["S"][:, draw_s].mean(axis=1), actual=actual) - export_crps(
        quantiles=cubes["I"][:, draw_i].mean(axis=1), actual=actual
    )
    return np.bincount(block, weights=change, minlength=int(block.max()) + 1)


def percentile_half_width(values: np.ndarray, *, z: float) -> float:
    """Return half the width of the central interval of `values` at the level of `z`."""
    tail = 100.0 * (1.0 - NormalDist().cdf(z))
    return float((np.percentile(values, 100.0 - tail) - np.percentile(values, tail)) / 2.0)


def main() -> None:
    """Print the power table."""
    arm_s = pl.read_parquet(paths.EXPORT_PATH)
    origins = arm_s.select("time_series_id", "nwp_init_time").unique()
    arm_i = pl.read_parquet(paths.I10_EXPORT_PATH).join(
        origins, on=["time_series_id", "nwp_init_time"], how="semi"
    )
    ids = arm_s["time_series_id"].unique().to_list()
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
        .join(origins.lazy(), on=["time_series_id", "nwp_init_time"], how="semi")
        .collect()
    )
    rows = e742.scored_rows(
        reference=arm_i,
        arms={"S": arm_s},
        flags=flags,
        refits=list(solar_fit.REFITS),
    )
    headline = rows.filter(pl.col("headline")).sort(e742.KEYS)
    print(f"headline daylight rows: {headline.height:,}")
    stored = float((headline["score_S"] - headline["score_ref"]).mean())
    print(f"stored exports' S10 - I10 overall CRPS change: {stored:+.4f} points")

    cubes = {
        "S": seed_cube(
            frame=e743.seed_forecasts(
                files=sorted(paths.FIT_DIR.glob("refit=*_seed=*.parquet")), origins=origins
            ),
            headline=headline,
            name="S",
        ),
        "I": seed_cube(
            frame=e743.seed_forecasts(
                files=paths.arm_i_fit_files(seeds=list(paths.SEEDS)), origins=origins
            ),
            headline=headline,
            name="I",
        ),
    }
    n_seeds = cubes["S"].shape[1]
    block_labels, block = np.unique(headline["14-day block"].to_numpy(), return_inverse=True)
    arrays = {"actual": headline["actual"].to_numpy().astype(np.float64), "block": block}
    counts = np.bincount(block, minlength=len(block_labels)).astype(np.float64)
    everything = np.arange(n_seeds)
    full = block_change(cubes=cubes, draw_s=everything, draw_i=everything, **arrays)
    point = float(full.sum() / counts.sum())
    print(
        f"recomputed S10 - I10 from the seeds: {point:+.4f} points, over {len(block_labels)} "
        f"14-day blocks; difference from the stored exports {point - stored:+.2e}"
    )
    if abs(point - stored) > 1e-9:
        msg = f"the recomputed contrast {point} does not match the stored exports' {stored}"
        raise AssertionError(msg)

    generator = np.random.default_rng(RANDOM_SEED)
    paired = np.empty((SEED_DRAWS, len(block_labels)))
    independent = np.empty((SEED_DRAWS, len(block_labels)))
    for k in range(SEED_DRAWS):
        draw_s = generator.integers(0, n_seeds, n_seeds)
        draw_i = generator.integers(0, n_seeds, n_seeds)
        paired[k] = block_change(cubes=cubes, draw_s=draw_s, draw_i=draw_s, **arrays)
        independent[k] = block_change(cubes=cubes, draw_s=draw_s, draw_i=draw_i, **arrays)
    blocks = e743.draw_counts(generator=generator, size=len(block_labels), resamples=RESAMPLES)
    blocks_only = (blocks @ full) / (blocks @ counts)
    variance_blocks = float(blocks_only.var())
    results: dict[str, dict[str, Any]] = {}
    for name, sums in (("paired seeds", paired), ("independent seeds", independent)):
        pick = generator.integers(0, SEED_DRAWS, RESAMPLES)
        joint = (blocks * sums[pick]).sum(axis=1) / (blocks @ counts)
        seed_only = sums.sum(axis=1) / counts.sum()
        results[name] = {
            "joint": joint,
            "variance_seeds": float(seed_only.var()) * n_seeds / (n_seeds - 1),
            "variance_seeds_raw": float(seed_only.var()),
            "seed_mean": float(seed_only.mean()),
        }

    print(f"\nblocks only (all ten seeds): SD {math.sqrt(variance_blocks):.4f}")
    for name, result in results.items():
        joint = result["joint"]
        print(
            f"{name}: joint SD {joint.std():.4f}, joint mean {joint.mean():+.4f}, seed-draw mean "
            f"{result['seed_mean']:+.4f}, seed-part SD (n/(n-1)) "
            f"{math.sqrt(result['variance_seeds']):.4f}; joint percentile half-widths: two-sided "
            f"95% {percentile_half_width(joint, z=TWO_SIDED_Z):.4f}, one-sided 95% (90% central) "
            f"{percentile_half_width(joint, z=ONE_SIDED_Z):.4f}"
        )

    project(results=results, n_seeds=n_seeds, variance_blocks=variance_blocks)
    print(f"\nrun finished {datetime.now(tz=UTC):%Y-%m-%d %H:%M} UTC")


def project(*, results: dict[str, dict[str, Any]], n_seeds: int, variance_blocks: float) -> None:
    """Print the projected standard errors, the verdict probabilities, and the seeds needed."""
    print("\nexpected half-widths, points of capacity")
    print(
        "seeds per arm | seed pairing | SE projected from the joint resamples | one-sided 95% "
        "half-width | two-sided 95% half-width | SE, block and seed parts added"
    )
    standard_errors = {}
    for name, result in results.items():
        joint_variance = float(result["joint"].var())
        for n in SEED_COUNTS:
            se = math.sqrt(
                joint_variance
                - result["variance_seeds_raw"]
                + result["variance_seeds"] * n_seeds / n
            )
            added = math.sqrt(variance_blocks + result["variance_seeds"] * n_seeds / n)
            standard_errors[name, n] = se
            print(
                f"{n} | {name} | {se:.4f} | {ONE_SIDED_Z * se:.4f} | {TWO_SIDED_Z * se:.4f} | "
                f"{added:.4f}"
            )

    probabilities(standard_errors=standard_errors)
    result = results["paired seeds"]
    joint_variance = float(result["joint"].var())
    target = 0.85
    for n in range(10, 41):
        se = math.sqrt(
            joint_variance - result["variance_seeds_raw"] + result["variance_seeds"] * n_seeds / n
        )
        if NormalDist().cdf(DECIDING_MARGIN / se - ONE_SIDED_Z) >= target:
            print(
                f"\nfewest seeds per arm giving P(supported) >= {target} at M = {DECIDING_MARGIN} "
                f"and a true change of 0 (paired seeds, projected): {n} (SE {se:.4f})"
            )
            break


def probabilities(*, standard_errors: dict[tuple[str, int], float]) -> None:
    """Print the verdict probabilities of each margin, seed count, and true difference."""
    print(
        "\nverdict probabilities: supported if the one-sided 95% upper bound < M; refuted if the "
        "one-sided 95% lower bound >= M; inconclusive otherwise"
    )
    print("seeds | margin M | true difference | P(supported) | P(inconclusive) | P(refuted)")
    for n in SEED_COUNTS:
        se = standard_errors["paired seeds", n]
        for margin in MARGINS:
            for truth in TRUE_DIFFERENCES:
                supported = NormalDist().cdf((margin - truth) / se - ONE_SIDED_Z)
                refuted = 1.0 - NormalDist().cdf((margin - truth) / se + ONE_SIDED_Z)
                print(
                    f"{n} | {margin:.2f} | {truth:+.2f} | {supported:.3f} | "
                    f"{1.0 - supported - refuted:.3f} | {refuted:.3f}"
                )


if __name__ == "__main__":
    main()
