# ruff: noqa: E402
"""Experiment 745's paired step gate on the difference of two forecasts, and its calibration.

The jump H at a knot (`e00745_kinks.py` defines it) is linear in the forecast, so the difference
of two forecasts' jumps on the same knots, `ΔH = H_new - H_ref`, is the jump of the difference
trajectory `new - ref`. The gate measures `ΔH` directly, which cancels every feature that the two
forecasts share (the diurnal shape, the weather, and the corners both forecasts have) and leaves
only the steps and corners one forecast has and the other has not.

For one quantile band and one lead regime, on the knots that `e00745_kinks.py` keeps (forecast and
observed power present at all six half-hours of the stencil, the stencil inside one regime, and
for solar the sun up 90 minutes before and after the knot):

- **R_Δ** is the signed square root of the unweighted mean over the edge clock times of the mean
  of `ΔH²` minus the same over the control clock times: the root-mean-square step height that the
  new forecast adds or removes at the edges, relative to the reference.
- **The signed mean `ΔH` at each edge clock time** catches a step of one sign at one edge, which a
  root-mean-square measure dilutes.
- **Intervals** resample 14-day blocks of origins with replacement (2,000 draws, 95% percentile
  intervals); the interval of R_Δ is the signed root of the interval of the mean-square excess.

Each cell has two floors, in points of capacity of step height. The R floor is the largest of the
visibility floor (0.1), the half-width of R_Δ's 95% block interval, and the R seed term. The edge
floor is the largest of the visibility floor, the largest half-width of the 95% block intervals of
the mean `ΔH` over the edge clock times, and the edge seed term. For the solar gate, PM30 against
IX30, `permutation_terms` draws 200 random matched splits of the sixty seeds with
`default_rng(745)`; each split compares the mean of fifteen PM30 and fifteen IX30 seeds with that of
the other fifteen of each, so the difference of the mixes has the seed noise of the difference of
the arms and none of its systematic part. For each of the six cells (three bands, two regimes) and
each of the two criteria (R_Δ, and the largest `|mean ΔH|` at one edge clock time), the scale is
the median of that statistic over the splits. A split's score is the largest ratio of a statistic
to its scale over the twelve cell-and-criterion pairs, and the multiplier T is the 95th percentile
of the split scores: one T for the whole gate. The R seed term of a cell is T times its R scale,
and the edge seed term is T times its edge scale. The cell passes when R_Δ is at most the R floor
and the largest `|mean ΔH|` at one edge clock time is at most the edge floor. Where no seed terms
are supplied, the R seed term is R_Δ between two given halves (the one-sided check), and the edge
floor equals the R floor.

**One-sided step check (wind).** `one_sided_check` asks whether the new arm's own R_edge (its jumps
against a zero forecast) is at most the reference's own R_edge plus the floor, with the new arm's
seed halves for the seed term. The paired form counts every corner that a smooth arm removes as a
difference, because H responds to a corner at half its size, so it cannot tell a removed corner
from an added step.

**Calibration.** Adding a pattern `h · g(clock time)` to the difference trajectory adds `h · G(k)`
to every knot's `ΔH`, where `G(k)` is the weighted sum of `g` over the knot's six half-hours with
the weights of H (5/12, -1/3, -13/12, 13/12, 1/3, -5/12). The calibration therefore needs only each
cell's count, sum of `ΔH`, and sum of `ΔH²`. It injects four patterns, each in both signs, at
heights from 0.05 to 3.0 points of capacity, and prints the smallest height at which the gate
fails with the base pair's floor: a bump from 09:00 to 12:00 UTC, a bump from 12:00 to 15:00, a step
up from 12:00 to the end of the day, and a step up from 15:00. No stored solar arm has thirty
seeds, so the matched floor is checked on the largest null pairs the stored seeds allow: experiment
743's arm S seeds 0-4 against 5-9 and arm I (experiment 742's seeds 0-2 with experiment 743's 3-9)
seeds 0-4 against 5-9, each with the matched mixes {0, 1, 5, 6, 7} and {2, 3, 4, 8, 9}. Arm S's ten
seeds against arm I's ten, with the mixes S 0-4 and I 0-4 against S 5-9 and I 5-9, stand for PM30
against IX30: the two arms differ in the shortwave interpolation, so that pair need not pass. The
wind check is calibrated in its one-sided form on a rough proxy: experiment 666's wind seed 0
against the mean of its seeds 1 and 2, with no seed halves.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 \
        taskset -c 0-7 uv run --no-sync python ml-experiments/00745-*/e00745_gate.py --calibrate
"""

import argparse
import itertools
import json
import os
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00742_common as e742  # ty: ignore[unresolved-import]
import e00743_common as e743  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_export as export
import e00745_kinks as kinks
import numpy as np
import polars as pl

paths.require_attributes(
    required={
        kinks: (
            "BACKTEST_DIR",
            "HEADLINE_END",
            "THREE_HOURLY_UNTIL_MINUTES",
            "STENCIL_HALF_WIDTH_MINUTES",
            "BANDS",
            "RESAMPLES",
            "RANDOM_SEED",
            "VISIBILITY_FLOOR",
            "knot_statistics",
            "knot_class",
            "step_of",
            "sun_up_both_sides",
            "block_of",
            "signed_root",
        ),
        e742: ("inputs_dir",),
        e743: ("FIT_DIR", "INPUTS_DIR", "arm_i_fit_files"),
    }
)

type PatternType = Literal["bump 09-12", "bump 12-15", "step at 12:00", "step at 15:00"]

PATTERNS: Final[dict[PatternType, tuple[int, int]]] = {
    "bump 09-12": (540, 720),
    "bump 12-15": (720, 900),
    "step at 12:00": (720, 1440),
    "step at 15:00": (900, 1440),
}
"""Each pattern is 1 on half-hours whose end label is in (start, end] minutes after 00:00 UTC."""
HEIGHTS: Final[tuple[float, ...]] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
H_WEIGHTS: Final[tuple[float, ...]] = (5 / 12, -1 / 3, -13 / 12, 13 / 12, 1 / 3, -5 / 12)
"""The weights of H on the half-hours ending at k - 60, k - 30, k, k + 30, k + 60, and k + 90."""
REGIMES: Final[tuple[str, ...]] = ("3h", "6h")
KEYS: Final[list[str]] = ["time_series_id", "nwp_init_time", "power_fcst_init_time", "valid_time"]
REPORT_PATH: Final[Path] = paths.DATA_DIR / "gate_calibration_matched.json"
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00745_kinks.py",
    paths.CODE_DIR / "e00745_export.py",
)


def difference_knots(
    *, new: pl.DataFrame, ref: pl.DataFrame, band: str, solar: bool
) -> pl.DataFrame:
    """Return the knots of `new - ref` in one band, with `H_d`, `regime`, `minute`, and `block`.

    Both frames have the served layout (`KEYS` and the quantiles in MW). Values are in points of
    capacity, and the knots are those `e00745_kinks.load_knots` keeps.
    """
    truth_name = "ground_truth_solar.parquet" if solar else "ground_truth_wind.parquet"
    capacity = pl.read_parquet(kinks.BACKTEST_DIR / "series_capacity.parquet").select(
        pl.col("time_series_id").cast(pl.Int8), scale=pl.col("capacity").cast(pl.Float64)
    )
    truth = pl.read_parquet(kinks.BACKTEST_DIR / truth_name).select(
        pl.col("time_series_id").cast(pl.Int8),
        "valid_time",
        power=pl.when(pl.col("power").is_finite()).then(pl.col("power").cast(pl.Float64)),
    )
    frame = (
        new.select(*KEYS, a=pl.col(band).cast(pl.Float64))
        .with_columns(pl.col("time_series_id").cast(pl.Int8))
        .join(
            ref.select(
                pl.col("time_series_id").cast(pl.Int8),
                "power_fcst_init_time",
                "valid_time",
                b=pl.col(band).cast(pl.Float64),
            ),
            on=["time_series_id", "power_fcst_init_time", "valid_time"],
            how="inner",
            validate="1:1",
        )
        .filter(pl.col("valid_time") < kinks.HEADLINE_END)
        .join(capacity, on="time_series_id", how="inner")
        .join(truth, on=["time_series_id", "valid_time"], how="left")
        .select(
            *KEYS,
            d=100 * (pl.col("a") - pl.col("b")) / pl.col("scale"),
            o=100 * pl.col("power") / pl.col("scale"),
        )
    )
    knots = kinks.knot_statistics(
        frame=frame,
        by=["time_series_id", "power_fcst_init_time"],
        values={"d": "_d", "o": "_o"},
    ).select(*KEYS, "H_d")
    lead = (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
    half = kinks.STENCIL_HALF_WIDTH_MINUTES
    knots = knots.with_columns(
        regime=pl.when(lead + half <= kinks.THREE_HOURLY_UNTIL_MINUTES)
        .then(pl.lit("3h"))
        .when(lead - half >= kinks.THREE_HOURLY_UNTIL_MINUTES)
        .then(pl.lit("6h"))
        .otherwise(pl.lit("straddle")),
        minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
        + pl.col("valid_time").dt.minute().cast(pl.Int32),
        block=kinks.block_of(origin=pl.col("power_fcst_init_time")),
    ).filter(pl.col("regime") != "straddle")
    if solar:
        knots = knots.filter(pl.Series(kinks.sun_up_both_sides(knots=knots)))
    return knots


def pattern_g(*, minutes: np.ndarray, pattern: PatternType) -> np.ndarray:
    """Return G at each knot clock time: the pattern's effect on H, per unit height."""
    start, end = PATTERNS[pattern]
    total = np.zeros(len(minutes))
    for j, weight in zip(range(-2, 4), H_WEIGHTS, strict=True):
        label = (minutes + 30 * j) % 1440
        label = np.where(label == 0, 1440, label)
        total += weight * ((label > start) & (label <= end))
    return total


@dataclass(frozen=True)
class Cells:
    """Per 14-day block and clock minute of one regime: knot count, sum of ΔH, and sum of ΔH²."""

    minutes: np.ndarray
    cls: np.ndarray
    n: np.ndarray
    s1: np.ndarray
    s2: np.ndarray


def cells_of(*, knots: pl.DataFrame, regime: str) -> Cells:
    """Return the cell sums of one regime's knots, blocks by rows and clock minutes by columns."""
    part = knots.filter(pl.col("regime") == regime)
    if part.is_empty():
        msg = f"no knots in the {regime} regime; observed power may not cover these valid times"
        raise ValueError(msg)
    blocks = np.array(part["block"].unique().sort().to_list())
    minutes = np.array(part["minute"].unique().sort().to_list())
    b_index = np.searchsorted(blocks, part["block"].to_numpy())
    m_index = np.searchsorted(minutes, part["minute"].to_numpy())
    h = part["H_d"].to_numpy().astype(np.float64)
    shape = (len(blocks), len(minutes))
    n, s1, s2 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(n, (b_index, m_index), 1.0)
    np.add.at(s1, (b_index, m_index), h)
    np.add.at(s2, (b_index, m_index), h * h)
    cls = (
        pl.DataFrame({"minute": minutes})
        .select(kinks.knot_class(minute=pl.col("minute"), step_minutes=kinks.step_of(regime)))
        .to_series()
        .to_numpy()
    )
    return Cells(minutes=minutes, cls=cls, n=n, s1=s1, s2=s2)


def inject(*, cells: Cells, pattern: PatternType, height: float) -> Cells:
    """Return the cell sums after adding `height` times the pattern to the difference trajectory."""
    g = height * pattern_g(minutes=cells.minutes, pattern=pattern)[None, :]
    return Cells(
        minutes=cells.minutes,
        cls=cells.cls,
        n=cells.n,
        s1=cells.s1 + g * cells.n,
        s2=cells.s2 + 2 * g * cells.s1 + g * g * cells.n,
    )


def measures(*, cells: Cells, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return R_Δ and the mean ΔH at each edge clock time, one row per row of block weights."""
    with np.errstate(invalid="ignore", divide="ignore"):
        count = weights @ cells.n
        mean1 = (weights @ cells.s1) / count
        mean2 = (weights @ cells.s2) / count
    edge, control = cells.cls == "edge", cells.cls == "control"
    excess = np.nanmean(mean2[:, edge], axis=1) - np.nanmean(mean2[:, control], axis=1)
    return kinks.signed_root(excess), mean1[:, edge]


def block_weights(*, n_blocks: int, generator: np.random.Generator) -> np.ndarray:
    """Return the full sample (row 0) and `RESAMPLES` draws of blocks with replacement."""
    weights = np.zeros((kinks.RESAMPLES + 1, n_blocks))
    weights[0] = 1.0
    drawn = generator.integers(0, n_blocks, size=(kinks.RESAMPLES, n_blocks))
    np.add.at(weights, (np.arange(1, kinks.RESAMPLES + 1)[:, None], drawn), 1.0)
    return weights


def generator_for(name: str) -> np.random.Generator:
    """Return a random generator seeded from the run's seed and a name, as `e00745_kinks` does."""
    return np.random.default_rng([kinks.RANDOM_SEED, zlib.crc32(name.encode())])


def cell_report(
    *,
    cells: Cells,
    halves: Cells | None,
    name: str,
    seed_term: float | None = None,
    edge_seed_term: float | None = None,
) -> dict[str, float | list[float] | bool]:
    """Return the gate's numbers for one cell: R_Δ with its interval, the edge means, the floors.

    Args:
        cells: The cell sums of the cell's knots.
        halves: The cell sums of the seed halves' difference, for the R seed term when
            `seed_term` is None.
        name: A name that seeds the block draws.
        seed_term: The R seed term, or None to take R_Δ of `halves` (0 without halves).
        edge_seed_term: The edge seed term, or None to give the edge floor the R floor's value.

    Returns:
        R_Δ, its interval, the edge means and their intervals, both seed terms, both floors, and
        whether the cell passes.
    """
    weights = block_weights(n_blocks=cells.n.shape[0], generator=generator_for(name))
    r, edges = measures(cells=cells, weights=weights)
    lo, hi = np.nanpercentile(r[1:], [2.5, 97.5])
    edge_lo = np.nanpercentile(edges[1:], 2.5, axis=0)
    edge_hi = np.nanpercentile(edges[1:], 97.5, axis=0)
    if seed_term is None:
        seed_term = (
            float(abs(measures(cells=halves, weights=np.ones((1, halves.n.shape[0])))[0][0]))
            if halves is not None
            else 0.0
        )
    floor = max(kinks.VISIBILITY_FLOOR, float(hi - lo) / 2, seed_term)
    largest = float(np.nanmax(np.abs(edges[0])))
    edge_half_width = float(np.nanmax((edge_hi - edge_lo) / 2))
    edge_floor = (
        floor
        if edge_seed_term is None
        else max(kinks.VISIBILITY_FLOOR, edge_half_width, edge_seed_term)
    )
    return {
        "R_delta_edge": float(r[0]),
        "R_delta_edge_lo": float(lo),
        "R_delta_edge_hi": float(hi),
        "edge_minutes": cells.minutes[cells.cls == "edge"].tolist(),
        "edge_mean_dH": edges[0].tolist(),
        "edge_mean_dH_lo": edge_lo.tolist(),
        "edge_mean_dH_hi": edge_hi.tolist(),
        "largest_abs_edge_mean_dH": largest,
        "half_width": float(hi - lo) / 2,
        "seed_halves_R": seed_term,
        "floor": floor,
        "edge_seed_term": floor if edge_seed_term is None else edge_seed_term,
        "edge_half_width": edge_half_width,
        "edge_floor": edge_floor,
        "passes": bool(r[0] <= floor and largest <= edge_floor),
    }


def paired_gate(
    *,
    new: pl.DataFrame,
    ref: pl.DataFrame,
    halves: tuple[pl.DataFrame, pl.DataFrame] | None,
    solar: bool,
    label: str,
    seed_terms: dict[str, SeedTerms] | None = None,
) -> dict[str, dict[str, float | list[float] | bool]]:
    """Return the gate's report per band and regime for `new` against `ref`.

    Args:
        new: The served forecast under test.
        ref: The reference served forecast (arm IX for solar, arm WC20 for wind).
        halves: Two served forecasts whose R_Δ is the floor's seed term, when `seed_terms` is
            None.
        solar: Whether to keep only the knots with the sun up 90 minutes either side.
        label: A name that seeds the block draws.
        seed_terms: The R and edge seed terms per `<band> <regime>` key, from `permutation_terms`.

    Returns:
        A report per `<band> <regime>` key.
    """
    out = {}
    for band in kinks.BANDS:
        knots = difference_knots(new=new, ref=ref, band=band, solar=solar)
        half_knots = (
            difference_knots(new=halves[0], ref=halves[1], band=band, solar=solar)
            if halves is not None
            else None
        )
        for regime in REGIMES:
            cells = cells_of(knots=knots, regime=regime)
            half_cells = (
                cells_of(knots=half_knots, regime=regime) if half_knots is not None else None
            )
            key = f"{band} {regime}"
            out[key] = cell_report(
                cells=cells,
                halves=half_cells,
                name=f"{label} {key}",
                seed_term=None if seed_terms is None else seed_terms[key].r,
                edge_seed_term=None if seed_terms is None else seed_terms[key].edge,
            )
    return out


def blend(*, parts: list[tuple[pl.DataFrame, int]]) -> pl.DataFrame:
    """Return the seed-weighted mean of served forecasts on their shared rows, level by level.

    Each part is a served forecast and the number of seeds it averages, so the result equals the
    served forecast of all the parts' seeds together wherever every part forecasts the row.
    """
    total = sum(n for _, n in parts)
    joined = parts[0][0].select(
        *KEYS, **{q: pl.col(q).cast(pl.Float64) * parts[0][1] for q in common.QUANTILES}
    )
    for i, (frame, n) in enumerate(parts[1:]):
        joined = joined.join(
            frame.select(
                *KEYS, **{f"{q}_{i}": pl.col(q).cast(pl.Float64) * n for q in common.QUANTILES}
            ),
            on=KEYS,
            how="inner",
            validate="1:1",
        ).with_columns(pl.col(q) + pl.col(f"{q}_{i}") for q in common.QUANTILES)
    return joined.select(*KEYS, *(pl.col(q) / total for q in common.QUANTILES))


def one_sided_check(
    *,
    new: pl.DataFrame,
    ref: pl.DataFrame,
    halves: tuple[pl.DataFrame, pl.DataFrame] | None,
    solar: bool,
    label: str,
) -> dict[str, dict[str, object]]:
    """Return, per cell, the new arm's own R_edge against the reference's own R_edge plus a floor.

    The floor is the new arm's: the largest of 0.1, the half-width of its own R_edge's block
    interval, and R_Δ of its two seed halves. Each cell also keeps the new arm's own cell sums, so
    that the calibration can inject a pattern without recomputing the knots.
    """
    zero = new.with_columns(pl.lit(0.0).alias(q) for q in common.QUANTILES)
    out: dict[str, dict[str, object]] = {}
    for band in kinks.BANDS:
        own = difference_knots(new=new, ref=zero, band=band, solar=solar)
        other = difference_knots(new=ref, ref=zero, band=band, solar=solar)
        half_knots = (
            difference_knots(new=halves[0], ref=halves[1], band=band, solar=solar)
            if halves is not None
            else None
        )
        for regime in REGIMES:
            cells = cells_of(knots=own, regime=regime)
            mine = cell_report(
                cells=cells,
                halves=cells_of(knots=half_knots, regime=regime)
                if half_knots is not None
                else None,
                name=f"{label} own {band} {regime}",
            )
            theirs = cell_report(
                cells=cells_of(knots=other, regime=regime),
                halves=None,
                name=f"{label} ref {band} {regime}",
            )
            r_new, r_ref = float(mine["R_delta_edge"]), float(theirs["R_delta_edge"])  # ty: ignore[invalid-argument-type]
            floor = float(mine["floor"])  # ty: ignore[invalid-argument-type]
            out[f"{band} {regime}"] = {
                "R_edge_new": r_new,
                "R_edge_ref": r_ref,
                "floor": floor,
                "passes": r_new <= r_ref + floor,
                "cells": cells,
            }
    return out


def calibrate_one_sided(
    *, new: pl.DataFrame, ref: pl.DataFrame, solar: bool, label: str
) -> dict[str, object]:
    """Return the base one-sided check and the smallest injected height at which a cell fails.

    The pattern is added to the new arm's jumps; the reference's R_edge and the floor stay at their
    base values.
    """
    base = one_sided_check(new=new, ref=ref, halves=None, solar=solar, label=label)
    failing: dict[str, float | None] = {}
    for key, cell in base.items():
        cells: Cells = cell.pop("cells")  # ty: ignore[invalid-assignment]
        limit = float(cell["R_edge_ref"]) + float(cell["floor"])  # ty: ignore[invalid-argument-type]
        ones = np.ones((1, cells.n.shape[0]))
        for pattern in PATTERNS:
            for sign in (1.0, -1.0):
                first = None
                for height in HEIGHTS:
                    injected = inject(cells=cells, pattern=pattern, height=sign * height)
                    if measures(cells=injected, weights=ones)[0][0] > limit:
                        first = height
                        break
                failing[f"{key} {pattern} {'+' if sign > 0 else '-'}"] = first
    return {"base": base, "smallest_failing_height": failing}


PERMUTATION_SPLITS: Final[int] = 200
# The joint multiplier's percentile. 97.5 is the fallback if the calibrated family-wise false-fail
# rate on held-out null pairs exceeds about 10%.
JOINT_PERCENTILE: Final[float] = 95.0
PERMUTATION_SEED: Final[int] = 745


@dataclass(frozen=True)
class SeedTerms:
    """One cell's seed terms: the R_Δ term and the largest-edge-mean term, in points of capacity."""

    r: float
    edge: float


@dataclass(frozen=True)
class JointTerms:
    """The joint threshold: the multiplier T, its percentile, and the per-cell scales and terms.

    `scales` holds each cell's median R_Δ (`r`) and median largest edge mean (`edge`) over the
    splits, and `terms` holds T times each of them. `fallbacks` names each cell and criterion
    whose median was not above zero, so that its scale came from `scale_of`'s fallback.
    """

    multiplier: float
    percentile: float
    scales: dict[str, SeedTerms]
    terms: dict[str, SeedTerms]
    fallbacks: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeedKnots:
    """One regime's knots of one band, with each seed's jump H in its own column of `h`."""

    cells_index: tuple[np.ndarray, np.ndarray]
    shape: tuple[int, int]
    minutes: np.ndarray
    cls: np.ndarray
    h: np.ndarray


def seed_knots(*, frames: Iterable[pl.DataFrame], solar: bool) -> dict[str, SeedKnots]:
    """Return, per `<band> <regime>`, every seed's H on the knots all the seeds share.

    Each frame is one seed's served forecast. H is linear in the forecast and a served forecast is
    the mean of its seeds' sorted quantiles (sorted already, and zero on the same night rows), so
    the H of any mix of seeds is the matching weighted sum of these columns.
    """
    tables: dict[str, pl.DataFrame] = {}
    for i, frame in enumerate(frames):
        zero = frame.with_columns(pl.lit(0.0).alias(q) for q in common.QUANTILES)
        for band in kinks.BANDS:
            knots = difference_knots(new=frame, ref=zero, band=band, solar=solar).rename(
                {"H_d": f"h{i}"}
            )
            tables[band] = (
                knots
                if band not in tables
                else tables[band].join(
                    knots.select(*KEYS, f"h{i}"), on=KEYS, how="inner", validate="1:1"
                )
            )
    out = {}
    for band, table in tables.items():
        columns = [c for c in table.columns if c.startswith("h") and c[1:].isdigit()]
        for regime in REGIMES:
            part = table.filter(pl.col("regime") == regime)
            if part.is_empty():
                msg = f"no knots in the {regime} regime of {band}"
                raise ValueError(msg)
            blocks = np.array(part["block"].unique().sort().to_list())
            minutes = np.array(part["minute"].unique().sort().to_list())
            cls = (
                pl.DataFrame({"minute": minutes})
                .select(
                    kinks.knot_class(minute=pl.col("minute"), step_minutes=kinks.step_of(regime))
                )
                .to_series()
                .to_numpy()
            )
            out[f"{band} {regime}"] = SeedKnots(
                cells_index=(
                    np.searchsorted(blocks, part["block"].to_numpy()),
                    np.searchsorted(minutes, part["minute"].to_numpy()),
                ),
                shape=(len(blocks), len(minutes)),
                minutes=minutes,
                cls=cls,
                h=part.select(columns).to_numpy().astype(np.float64),
            )
    return out


def cells_for(*, knots: SeedKnots, weights: np.ndarray) -> Cells:
    """Return the cell sums of the jump of the seed mix that `weights` defines."""
    h = knots.h @ weights
    n, s1, s2 = np.zeros(knots.shape), np.zeros(knots.shape), np.zeros(knots.shape)
    np.add.at(n, knots.cells_index, 1.0)
    np.add.at(s1, knots.cells_index, h)
    np.add.at(s2, knots.cells_index, h * h)
    return Cells(minutes=knots.minutes, cls=knots.cls, n=n, s1=s1, s2=s2)


def matched_split(
    *, groups: list[np.ndarray], n_seeds: int, generator: np.random.Generator
) -> np.ndarray:
    """Return the weights of one random matched split: half of each group's seeds in each mix.

    Each mix gets +1 or -1 over its own seed count, so the weights give mix 1 minus mix 2. A group
    of odd size puts its spare seed in a random mix.
    """
    first: list[int] = []
    second: list[int] = []
    for group in groups:
        order = generator.permutation(group)
        cut = len(order) // 2 + (int(generator.integers(0, 2)) if len(order) % 2 else 0)
        first.extend(order[:cut].tolist())
        second.extend(order[cut:].tolist())
    weights = np.zeros(n_seeds)
    weights[first] = 1.0 / len(first)
    weights[second] = -1.0 / len(second)
    return weights


def split_measures(*, knots: SeedKnots, weights: np.ndarray) -> tuple[float, float]:
    """Return R_Δ and the largest `|mean ΔH|` at one edge clock time of one seed mix."""
    cells = cells_for(knots=knots, weights=weights)
    r, edges = measures(cells=cells, weights=np.ones((1, cells.n.shape[0])))
    return float(r[0]), float(np.nanmax(np.abs(edges[0])))


def percentile_terms(
    *, knots: dict[str, SeedKnots], draws: list[np.ndarray], percentile: float
) -> dict[str, SeedTerms]:
    """Return, per cell, the percentile of R_Δ and of the largest edge mean over seed-mix draws."""
    out = {}
    for key, k in knots.items():
        pairs = np.array([split_measures(knots=k, weights=w) for w in draws])
        r, edge = np.percentile(pairs, percentile, axis=0)
        out[key] = SeedTerms(r=float(r), edge=float(edge))
    return out


MINIMUM_SCALE: Final[float] = 1e-6


def scale_of(*, values: np.ndarray) -> tuple[float, str | None]:
    """Return the scale of one criterion in one cell over the splits, and how it was found.

    The scale is the median of `values`. When that median is not above zero (R_Δ is signed, so a
    cell with little seed noise can have a negative median), the scale is the median of the absolute
    values, and when that is not above `MINIMUM_SCALE` either, the visibility floor. The second
    element is None when the median itself was used, else `"median of absolute values"` or
    `"visibility floor"`.
    """
    median = float(np.median(values))
    if median > 0:
        return median, None
    absolute = float(np.median(np.abs(values)))
    if absolute > MINIMUM_SCALE:
        return absolute, "median of absolute values"
    return kinks.VISIBILITY_FLOOR, "visibility floor"


def joint_terms(
    *, knots: dict[str, SeedKnots], draws: list[np.ndarray], percentile: float
) -> JointTerms:
    """Return the joint threshold over seed-mix draws.

    For each cell and each criterion (R_Δ, and the largest `|mean ΔH|` at one edge clock time) the
    scale is the median of the statistic over the draws. A draw's score is the largest signed ratio
    of a statistic to its scale over all cells and criteria, and T is the `percentile` of the
    scores. Each cell's seed terms are T times its scales. A median that is not above zero takes
    `scale_of`'s fallback scale, and `fallbacks` of the result names those cells and criteria.

    Args:
        knots: Each cell's seeds' jumps.
        draws: The seed-mix weights of each draw.
        percentile: The percentile of the draws' scores that sets T.

    Returns:
        T, its percentile, each cell's scales and seed terms, and the fallbacks used.
    """
    stats = {
        key: np.array([split_measures(knots=k, weights=w) for w in draws])
        for key, k in knots.items()
    }
    scales = {}
    fallbacks: list[str] = []
    for key, values in stats.items():
        r_scale, r_how = scale_of(values=values[:, 0])
        edge_scale, edge_how = scale_of(values=values[:, 1])
        scales[key] = SeedTerms(r=r_scale, edge=edge_scale)
        fallbacks.extend(
            f"{key} {criterion}: {how}"
            for criterion, how in (("R_delta", r_how), ("edge mean", edge_how))
            if how is not None
        )
    ratios = np.stack([stats[key] / np.array([scales[key].r, scales[key].edge]) for key in stats])
    multiplier = float(np.percentile(ratios.max(axis=(0, 2)), percentile))
    return JointTerms(
        multiplier=multiplier,
        percentile=percentile,
        scales=scales,
        terms={
            key: SeedTerms(r=multiplier * s.r, edge=multiplier * s.edge)
            for key, s in scales.items()
        },
        fallbacks=tuple(fallbacks),
    )


def permutation_terms(
    *,
    knots: dict[str, SeedKnots],
    groups: list[np.ndarray],
    splits: int = PERMUTATION_SPLITS,
    percentile: float = JOINT_PERCENTILE,
    seed: int = PERMUTATION_SEED,
) -> JointTerms:
    """Return the joint threshold from random matched splits of the seeds.

    Every mix in a split holds half of each group's seeds, so a systematic difference between two
    groups (PM30 against IX30) cancels and only seed noise is left. `joint_terms` turns the splits
    into the multiplier T, the per-cell scales, and the per-cell seed terms.
    """
    generator = np.random.default_rng(seed)
    n_seeds = next(iter(knots.values())).h.shape[1]
    draws = [
        matched_split(groups=groups, n_seeds=n_seeds, generator=generator) for _ in range(splits)
    ]
    return joint_terms(knots=knots, draws=draws, percentile=percentile)


def calibrate(
    *,
    new: pl.DataFrame,
    ref: pl.DataFrame,
    halves: tuple[pl.DataFrame, pl.DataFrame] | None,
    solar: bool,
    label: str,
) -> dict[str, object]:
    """Return the base gate and, per band, regime, pattern, and sign, two smallest heights.

    `smallest_failing_height` is the smallest injected height at which the gate fails with the base
    pair's R floor and edge floor (None above 3.0); it says nothing where the base pair already
    fails.
    `smallest_resolved_height` is the smallest height at which R_Δ or the mean ΔH at one edge
    clock time leaves the base pair's own 95% block interval: the smallest step the measurement
    resolves, whether or not the gate passes.
    """
    base = paired_gate(new=new, ref=ref, halves=halves, solar=solar, label=label)
    out: dict[str, object] = {
        "base": base,
        "smallest_failing_height": {},
        "smallest_resolved_height": {},
    }
    for band in kinks.BANDS:
        knots = difference_knots(new=new, ref=ref, band=band, solar=solar)
        for regime in REGIMES:
            cells = cells_of(knots=knots, regime=regime)
            cell = base[f"{band} {regime}"]
            floor = float(cell["floor"])  # ty: ignore[invalid-argument-type]
            edge_floor = float(cell["edge_floor"])  # ty: ignore[invalid-argument-type]
            edge_lo = np.asarray(cell["edge_mean_dH_lo"])
            edge_hi = np.asarray(cell["edge_mean_dH_hi"])
            ones = np.ones((1, cells.n.shape[0]))
            for pattern in PATTERNS:
                for sign in (1.0, -1.0):
                    failing, resolved = None, None
                    for height in HEIGHTS:
                        injected = inject(cells=cells, pattern=pattern, height=sign * height)
                        r, edges = measures(cells=injected, weights=ones)
                        if failing is None and (
                            r[0] > floor or np.nanmax(np.abs(edges[0])) > edge_floor
                        ):
                            failing = height
                        outside = (
                            r[0] > cell["R_delta_edge_hi"]
                            or r[0] < cell["R_delta_edge_lo"]
                            or bool(((edges[0] < edge_lo) | (edges[0] > edge_hi)).any())
                        )
                        if resolved is None and outside:
                            resolved = height
                    key = f"{band} {regime} {pattern} {'+' if sign > 0 else '-'}"
                    out["smallest_failing_height"][key] = failing  # ty: ignore[invalid-assignment]
                    out["smallest_resolved_height"][key] = resolved  # ty: ignore[invalid-assignment]
    return out


def print_calibration(*, name: str, report: dict[str, object]) -> None:
    """Print the base gate and the calibration's smallest failing heights."""
    print(f"\n== {name} ==", flush=True)
    base = report["base"]
    for key, cell in base.items():  # ty: ignore[unresolved-attribute]
        print(
            f"{key}: R_delta_edge {cell['R_delta_edge']:+.3f} "
            f"[{cell['R_delta_edge_lo']:+.3f}, {cell['R_delta_edge_hi']:+.3f}], largest |mean dH| "
            f"at an edge {cell['largest_abs_edge_mean_dH']:.3f}, seed halves R "
            f"{cell['seed_halves_R']:.3f}, floor {cell['floor']:.3f}, edge floor "
            f"{cell['edge_floor']:.3f}, passes {cell['passes']}",
            flush=True,
        )
    print(
        "smallest injected height (points of capacity) at which the gate fails / at which the "
        "measurement leaves the base pair's interval:",
        flush=True,
    )
    failing = report["smallest_failing_height"]
    resolved = report["smallest_resolved_height"]
    for key in failing:  # ty: ignore[not-iterable]
        shown = [
            f"above {HEIGHTS[-1]:g}" if h is None else f"{h:g}"
            for h in (failing[key], resolved[key])  # ty: ignore[not-subscriptable]
        ]
        print(f"  {key}: fails at {shown[0]}, resolved at {shown[1]}", flush=True)


def solar_base_pair() -> dict[str, tuple[pl.DataFrame, int]]:
    """Return served forecasts of seed sets of experiment 743's arm S and of arm I, with counts."""
    s_files = sorted(e743.FIT_DIR.glob("refit=*_seed=*.parquet"))
    s_flags = export.daylight_flags(folder=e743.INPUTS_DIR, column="daylight")
    i_flags = export.daylight_flags(folder=e742.inputs_dir(arm="I"), column="daylight")

    def served_s(seeds: tuple[int, ...]) -> tuple[pl.DataFrame, int]:
        chosen = [p for p in s_files if int(p.stem.split("seed=")[1]) in seeds]
        return export.served_solar(files=chosen, flags=s_flags, full_year=True), len(seeds)

    def served_i(seeds: tuple[int, ...]) -> tuple[pl.DataFrame, int]:
        chosen = e743.arm_i_fit_files(seeds=list(seeds))
        return export.served_solar(files=chosen, flags=i_flags, full_year=True), len(seeds)

    sets = {
        "0-4": (0, 1, 2, 3, 4),
        "5-9": (5, 6, 7, 8, 9),
        "mix 1": (0, 1, 5, 6, 7),
        "mix 2": (2, 3, 4, 8, 9),
        "0-9": tuple(range(10)),
    }
    out = {f"S {k}": served_s(v) for k, v in sets.items()}
    out |= {f"I {k}": served_i(v) for k, v in sets.items()}
    return out


def wind_base_pair() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return experiment 666's wind seed 0 and the mean of its seeds 1 and 2, served alike."""
    files = sorted((common.FIT_DIR / "wind").glob("refit=*_seed=*.parquet"))

    def served(seeds: tuple[int, ...]) -> pl.DataFrame:
        chosen = [p for p in files if int(p.stem.split("seed=")[1]) in seeds]
        return export.served_wind(files=chosen, full_year=True)

    return served((0,)), served((1, 2))


PERMUTATION_REPORT_PATH: Final[Path] = paths.DATA_DIR / "gate_calibration_permutation_edge.json"
JOINT_REPORT_PATH: Final[Path] = paths.DATA_DIR / "gate_calibration_permutation_joint.json"
JOINT_CALIBRATION_PERCENTILES: Final[tuple[float, ...]] = (95.0, 97.5)


def single_seed_frames(*, arm: Literal["S", "I"]) -> list[pl.DataFrame]:
    """Return experiment 743's arm S or arm I served one seed at a time, seeds 0 to 9."""
    if arm == "S":
        files = sorted(e743.FIT_DIR.glob("refit=*_seed=*.parquet"))
        flags = export.daylight_flags(folder=e743.INPUTS_DIR, column="daylight")
        by_seed = {s: [p for p in files if int(p.stem.split("seed=")[1]) == s] for s in range(10)}
    else:
        flags = export.daylight_flags(folder=e742.inputs_dir(arm="I"), column="daylight")
        by_seed = {s: e743.arm_i_fit_files(seeds=[s]) for s in range(10)}
    return [export.served_solar(files=by_seed[s], flags=flags, full_year=True) for s in range(10)]


def calibrate_permutation(*, arm: Literal["S", "I"]) -> dict[str, object]:
    """Calibrate the two permutation seed terms on ten stored seeds of one arm, five against five.

    The 126 distinct splits of ten seeds into two fives are shuffled with a fixed seed; the first
    63 set the terms (the 95th and the 99th percentile, per cell, of R_Δ and of the largest
    `|mean ΔH|` at one edge clock time) and the other 63, held out, are null pairs tested against
    the gate with those terms: a null pair fails when R_Δ exceeds the R floor or the largest edge
    mean exceeds the edge floor. The split of seeds 0-4 against 5-9 then takes injected steps and
    bumps to find the smallest height at which the gate fails.
    """
    knots = seed_knots(frames=single_seed_frames(arm=arm), solar=True)
    firsts = [c for c in itertools.combinations(range(10), 5) if 0 in c]
    generator = np.random.default_rng(PERMUTATION_SEED)
    order = generator.permutation(len(firsts))
    weights = []
    for i in order:
        w = np.full(10, -0.2)
        w[list(firsts[i])] = 0.2
        weights.append(w)
    calibration, held_out = weights[: len(weights) // 2], weights[len(weights) // 2 :]
    out: dict[str, object] = {
        "splits": {"calibration": len(calibration), "held_out": len(held_out)}
    }
    base_w = np.where(np.arange(10) < 5, 0.2, -0.2)
    for percentile in (95.0, 99.0):
        terms = percentile_terms(knots=knots, draws=calibration, percentile=percentile)
        fails = dict.fromkeys(knots, 0)
        any_fail = 0
        for j, w in enumerate(held_out):
            failed = False
            for key, k in knots.items():
                report = cell_report(
                    cells=cells_for(knots=k, weights=w),
                    halves=None,
                    name=f"held out {arm} {j} {key}",
                    seed_term=terms[key].r,
                    edge_seed_term=terms[key].edge,
                )
                if not report["passes"]:
                    fails[key] += 1
                    failed = True
            any_fail += failed
        smallest: dict[str, float | None] = {}
        for key, k in knots.items():
            base_cells = cells_for(knots=k, weights=base_w)
            base = cell_report(
                cells=base_cells,
                halves=None,
                name=f"base {arm} {key}",
                seed_term=terms[key].r,
                edge_seed_term=terms[key].edge,
            )
            floor = float(base["floor"])  # ty: ignore[invalid-argument-type]
            edge_floor = float(base["edge_floor"])  # ty: ignore[invalid-argument-type]
            ones = np.ones((1, base_cells.n.shape[0]))
            for pattern in PATTERNS:
                for sign in (1.0, -1.0):
                    first = None
                    for height in HEIGHTS:
                        r, edges = measures(
                            cells=inject(cells=base_cells, pattern=pattern, height=sign * height),
                            weights=ones,
                        )
                        if r[0] > floor or np.nanmax(np.abs(edges[0])) > edge_floor:
                            first = height
                            break
                    smallest[f"{key} {pattern} {'+' if sign > 0 else '-'}"] = first
        out[f"p{percentile:g}"] = {
            "terms": {key: {"r": t.r, "edge": t.edge} for key, t in terms.items()},
            "false_fail_rate": {key: fails[key] / len(held_out) for key in knots},
            "family_wise_false_fail_rate": any_fail / len(held_out),
            "smallest_failing_height": smallest,
        }
    return out


def print_permutation(*, arm: str, report: dict[str, object]) -> None:
    """Print one arm's permutation calibration: both seed terms and false-fail rates per cell."""
    print(
        f"\n== arm {arm}: permutation seed term, five-seed nulls {report['splits']} ==", flush=True
    )
    for name in ("p95", "p99"):
        part = report[name]
        print(f"-- {name}: family-wise false-fail rate {part['family_wise_false_fail_rate']:.3f}")  # ty: ignore[not-subscriptable]
        for key, term in part["terms"].items():  # ty: ignore[not-subscriptable]
            heights = [
                h
                for k, h in part["smallest_failing_height"].items()  # ty: ignore[not-subscriptable]
                if k.startswith(key) and not (key.endswith("6h") and "15:00" in k)
            ]
            shown = (
                f"{min(heights):g} to {max(heights):g}"
                if heights and all(h is not None for h in heights)
                else f"above {HEIGHTS[-1]:g} for some patterns"
            )
            print(
                f"{key}: R term {term['r']:.3f}, edge term {term['edge']:.3f}, false-fail rate "
                f"{part['false_fail_rate'][key]:.3f}, smallest failing height (all edge "  # ty: ignore[not-subscriptable]
                f"patterns, 15:00 left out in the 6-hourly regime) {shown}",
                flush=True,
            )


def main_permutation() -> None:
    """Calibrate the permutation seed terms on arms S and I and write the report."""
    stamp = paths.code_stamp(scripts=SCRIPTS, options="permutation_edge")
    if not paths.claim(path=PERMUTATION_REPORT_PATH, stamp=stamp):
        print(f"{PERMUTATION_REPORT_PATH} exists with a matching stamp", flush=True)
        return
    reports = {}
    for arm in ("S", "I"):
        reports[arm] = calibrate_permutation(arm=arm)
        print_permutation(arm=arm, report=reports[arm])
    PERMUTATION_REPORT_PATH.write_text(json.dumps(reports, indent=2))
    paths.write_stamp(path=PERMUTATION_REPORT_PATH, stamp=stamp)
    print(f"wrote {PERMUTATION_REPORT_PATH}", flush=True)


def split_weights() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return the 126 five-against-five splits of ten seeds, shuffled: 63 to calibrate, 63 held out.

    The splits are the 126 distinct choices of a first mix of five seeds that contains seed 0,
    shuffled with `default_rng(PERMUTATION_SEED)`.
    """
    firsts = [c for c in itertools.combinations(range(10), 5) if 0 in c]
    order = np.random.default_rng(PERMUTATION_SEED).permutation(len(firsts))
    weights = []
    for i in order:
        w = np.full(10, -0.2)
        w[list(firsts[i])] = 0.2
        weights.append(w)
    return weights[: len(weights) // 2], weights[len(weights) // 2 :]


def smallest_failing_heights(
    *, base_cells: Cells, floor: float, edge_floor: float
) -> dict[str, float | None]:
    """Return, per injected pattern and sign, the smallest height at which the gate fails.

    The gate fails when R_Δ exceeds `floor` or the largest `|mean ΔH|` at one edge clock time
    exceeds `edge_floor`. A pattern that never fails within `HEIGHTS` maps to None.
    """
    smallest: dict[str, float | None] = {}
    ones = np.ones((1, base_cells.n.shape[0]))
    for pattern in PATTERNS:
        for sign in (1.0, -1.0):
            first = None
            for height in HEIGHTS:
                r, edges = measures(
                    cells=inject(cells=base_cells, pattern=pattern, height=sign * height),
                    weights=ones,
                )
                if r[0] > floor or np.nanmax(np.abs(edges[0])) > edge_floor:
                    first = height
                    break
            smallest[f"{pattern} {'+' if sign > 0 else '-'}"] = first
    return smallest


def calibrate_joint(*, arm: Literal["S", "I"]) -> dict[str, object]:
    """Calibrate the joint threshold on ten stored seeds of one arm, five against five.

    The first 63 of the 126 splits (`split_weights`) set the scales and T at each percentile in
    `JOINT_CALIBRATION_PERCENTILES`. The other 63 are held-out null pairs: a pair fails when any
    cell's R_Δ exceeds its R floor or any cell's largest edge mean exceeds its edge floor, with the
    floors `cell_report` builds (block half-widths, the visibility floor, and the joint seed
    terms). The split of seeds 0-4 against 5-9 then takes injected steps and bumps to find the
    smallest height at which each cell fails.
    """
    knots = seed_knots(frames=single_seed_frames(arm=arm), solar=True)
    calibration, held_out = split_weights()
    base_w = np.where(np.arange(10) < 5, 0.2, -0.2)
    out: dict[str, object] = {
        "splits": {"calibration": len(calibration), "held_out": len(held_out)}
    }
    for percentile in JOINT_CALIBRATION_PERCENTILES:
        joint = joint_terms(knots=knots, draws=calibration, percentile=percentile)
        fails = dict.fromkeys(knots, 0)
        any_fail = 0
        for j, w in enumerate(held_out):
            failed = False
            for key, k in knots.items():
                report = cell_report(
                    cells=cells_for(knots=k, weights=w),
                    halves=None,
                    name=f"held out {arm} {j} {key}",
                    seed_term=joint.terms[key].r,
                    edge_seed_term=joint.terms[key].edge,
                )
                if not report["passes"]:
                    fails[key] += 1
                    failed = True
            any_fail += failed
        smallest: dict[str, float | None] = {}
        floors = {}
        for key, k in knots.items():
            base_cells = cells_for(knots=k, weights=base_w)
            base = cell_report(
                cells=base_cells,
                halves=None,
                name=f"base {arm} {key}",
                seed_term=joint.terms[key].r,
                edge_seed_term=joint.terms[key].edge,
            )
            floor = float(base["floor"])  # ty: ignore[invalid-argument-type]
            edge_floor = float(base["edge_floor"])  # ty: ignore[invalid-argument-type]
            floors[key] = {"r": floor, "edge": edge_floor}
            for pattern, height in smallest_failing_heights(
                base_cells=base_cells, floor=floor, edge_floor=edge_floor
            ).items():
                smallest[f"{key} {pattern}"] = height
        out[f"p{percentile:g}"] = {
            "multiplier": joint.multiplier,
            "fallbacks": list(joint.fallbacks),
            "scales": {key: {"r": t.r, "edge": t.edge} for key, t in joint.scales.items()},
            "terms": {key: {"r": t.r, "edge": t.edge} for key, t in joint.terms.items()},
            "base_floors": floors,
            "false_fail_rate": {key: fails[key] / len(held_out) for key in knots},
            "family_wise_false_fail_rate": any_fail / len(held_out),
            "smallest_failing_height": smallest,
        }
    return out


def print_joint(*, arm: str, report: dict[str, object]) -> None:
    """Print one arm's joint calibration: T, scales, terms, false-fail rates, failing heights."""
    print(f"\n== arm {arm}: joint threshold, five-seed nulls {report['splits']} ==", flush=True)
    for percentile in JOINT_CALIBRATION_PERCENTILES:
        part = report[f"p{percentile:g}"]
        print(
            f"-- p{percentile:g}: T {part['multiplier']:.3f}, family-wise false-fail rate "  # ty: ignore[not-subscriptable]
            f"{part['family_wise_false_fail_rate']:.3f}",  # ty: ignore[not-subscriptable]
            flush=True,
        )
        print(
            f"   fallback scales: {part['fallbacks'] or 'none'}",  # ty: ignore[not-subscriptable]
            flush=True,
        )
        for key, term in part["terms"].items():  # ty: ignore[not-subscriptable]
            scale = part["scales"][key]  # ty: ignore[not-subscriptable]
            heights = {
                k: h
                for k, h in part["smallest_failing_height"].items()  # ty: ignore[not-subscriptable]
                if k.startswith(key)
            }
            numeric = [h for h in heights.values() if h is not None]
            shown = (
                f"{min(numeric):g} to {max(numeric):g}"
                if numeric
                else f"above {HEIGHTS[-1]:g} for every pattern"
            )
            unfailed = [k for k, h in heights.items() if h is None]
            print(
                f"{key}: R scale {scale['r']:.3f}, edge scale {scale['edge']:.3f}, R term "
                f"{term['r']:.3f}, edge term {term['edge']:.3f}, false-fail rate "
                f"{part['false_fail_rate'][key]:.3f}, smallest failing height {shown}"  # ty: ignore[not-subscriptable]
                + (f", never fails: {unfailed}" if unfailed else ""),
                flush=True,
            )


def main_joint() -> None:
    """Calibrate the joint threshold on arms S and I and write the report."""
    stamp = paths.code_stamp(scripts=SCRIPTS, options="permutation_joint")
    if not paths.claim(path=JOINT_REPORT_PATH, stamp=stamp):
        print(f"{JOINT_REPORT_PATH} exists with a matching stamp", flush=True)
        return
    reports = {}
    for arm in ("S", "I"):
        reports[arm] = calibrate_joint(arm=arm)
        print_joint(arm=arm, report=reports[arm])
    JOINT_REPORT_PATH.write_text(json.dumps(reports, indent=2))
    paths.write_stamp(path=JOINT_REPORT_PATH, stamp=stamp)
    print(f"wrote {JOINT_REPORT_PATH}", flush=True)


def self_test_scale_fallback() -> None:
    """Check `scale_of` on a positive, a negative, and an all-zero median, and print the outcomes.

    Raises:
        AssertionError: If a scale or its reason is not the one the rule gives.
    """
    positive = scale_of(values=np.array([0.1, 0.2, 0.3]))
    assert positive == (0.2, None), positive
    negative = scale_of(values=np.array([-0.3, -0.1, 0.05]))
    assert negative == (0.1, "median of absolute values"), negative
    zero = scale_of(values=np.zeros(5))
    assert zero == (kinks.VISIBILITY_FLOOR, "visibility floor"), zero
    tiny = scale_of(values=np.full(5, -1e-9))
    assert tiny == (kinks.VISIBILITY_FLOOR, "visibility floor"), tiny
    print(f"scale_of self-test passed: {positive}, {negative}, {zero}, {tiny}", flush=True)


def main() -> None:
    """Run the calibration on the solar and wind base pairs and write the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true", required=True)
    parser.add_argument("--permutation", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test_scale_fallback()
        return
    if args.joint:
        main_joint()
        return
    if args.permutation:
        main_permutation()
        return
    stamp = paths.code_stamp(scripts=SCRIPTS, options="calibrate")
    if not paths.claim(path=REPORT_PATH, stamp=stamp):
        print(f"{REPORT_PATH} exists with a matching stamp", flush=True)
        return
    s = solar_base_pair()
    pairs = {
        "solar null pair, matched floor: arm S seeds 0-4 against 5-9, mixes {0,1,5,6,7} and "
        "{2,3,4,8,9}": (s["S 0-4"][0], s["S 5-9"][0], (s["S mix 1"][0], s["S mix 2"][0]), True),
        "solar null pair, matched floor: arm I seeds 0-4 against 5-9, mixes {0,1,5,6,7} and "
        "{2,3,4,8,9}": (s["I 0-4"][0], s["I 5-9"][0], (s["I mix 1"][0], s["I mix 2"][0]), True),
        "solar, matched floor: arm S (10 seeds) against arm I (10 seeds), mixes S 0-4 + I 0-4 "
        "against S 5-9 + I 5-9": (
            s["S 0-9"][0],
            s["I 0-9"][0],
            (blend(parts=[s["S 0-4"], s["I 0-4"]]), blend(parts=[s["S 5-9"], s["I 5-9"]])),
            True,
        ),
    }
    reports = {}
    for name, (new, ref, halves, solar) in pairs.items():
        reports[name] = calibrate(new=new, ref=ref, halves=halves, solar=solar, label=name)
        print_calibration(name=name, report=reports[name])
    wind_new, wind_ref = wind_base_pair()
    name = "wind (rough proxy), one-sided check: experiment 666's seed 0 against its seeds 1 and 2"
    reports[name] = calibrate_one_sided(new=wind_new, ref=wind_ref, solar=False, label=name)
    print(f"\n== {name} ==", flush=True)
    for key, cell in reports[name]["base"].items():  # ty: ignore[unresolved-attribute]
        print(
            f"{key}: own R_edge {cell['R_edge_new']:+.3f}, reference R_edge "
            f"{cell['R_edge_ref']:+.3f}, floor {cell['floor']:.3f}, passes {cell['passes']}",
            flush=True,
        )
    print("smallest injected height (points of capacity) at which the check fails:", flush=True)
    for key, height in reports[name]["smallest_failing_height"].items():  # ty: ignore[unresolved-attribute]
        shown = f"above {HEIGHTS[-1]:g}" if height is None else f"{height:g}"
        print(f"  {key}: fails at {shown}", flush=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(reports, indent=2))
    paths.write_stamp(path=REPORT_PATH, stamp=stamp)
    print(f"wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
