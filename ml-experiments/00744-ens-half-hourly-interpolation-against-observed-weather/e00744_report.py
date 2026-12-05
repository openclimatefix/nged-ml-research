# ruff: noqa: PLR0912, PLR0915
"""Report of experiment 744: the four gates, the planned contrasts, the recipes, and the verdict.

Reads Test 1's and Test 2's tables of sums and applies the decision rule in the plan
(`docs/ml-experiments/00744-*/result.md`), as amended before any number was computed:

- **G1, smoothness.** For each statistic (S1 the step excess, S2 the corner excess), the allowance
  comes from the reference's own knot set (the hold's window edges for S1, the linear reference's
  joins for S2), pooled over every knot hour of that set, per truth (Test 1) or series (Test 2),
  group, and regime: 10% of the hold's mean excess per knot over the truth's, or 25% of the
  linear reference's. A method's mean excess over the truth's, per knot, must not exceed the
  allowance at any knot hour of the method's own joins or of production's joins that holds at
  least `MIN_KNOTS` knots. Other knot hours are reported, not gated. In Test 2 the truth's excess
  is zero. Test 1 is gated against each primary truth; Test 2 on the ensemble mean, the ensemble
  standard deviation, and member 0. Shortwave is gated on the clear-sky index, at knots whose
  every stencil sample has the sun at least 10 degrees high; its statistics in W/m² are reported,
  not gated.
- **G2, accuracy.** Each candidate's mean absolute error minus production's, Test 1, per primary
  truth and regime, as a share of production's: the upper end of the Bonferroni interval
  (99.891%, Bonferroni over 46 contrasts, 100,000 resamples of 7-day blocks with every point drawn
  together) must be below +1%.
- **G3, physical bounds.** No larger share of half-hours outside a hard bound than production's,
  and below 0.01%; for shortwave, the share of daylight half-hours with a clear-sky index above
  1.5 no more than 0.1 percentage points above production's. The dew point above the
  temperature is counted half-hourly in Test 2 only.
- **G4, mean keeping.** For period means, the root-mean-square window-mean error is at most 0.5%
  of the mean native window value, in every primary truth and regime.

A method passes G1 only if every primary truth (Test 1) and every series (Test 2) holds at least
one gated knot hour in each regime for each statistic, so a method cannot pass G1 untested.

Then each group's recipe by the plan's recipe rule, Test 2's second family and conflict check at
its short-lead bands, and the verdict mapping. Where no method passes all four gates, the
fallback amended on 2026-12-04 recommends the method passing G2 to G4 with the smallest
worst-knot-hour G1 excess over allowance, prints that factor, and caps the verdict at "partly
supported"; "none found (production kept)" is printed only if no method passes G2 to G4. The
report also prints every output the plan lists outside the gates: the reliable CAMS variant, the
block-length sensitivity, ERA5's sensitivity row without its own join hours, the flattening flag,
the roughness ratio R, the dry-window leakage, Test 2's errors by lead band, and S1 and S2 across
the switch at 144 h and in the first 12 hours.

Outside a smoke test, a missing truth, a missing Test 2 table, or a missing timing table stops
the report. The script refuses to report unless `e00744_check.py` passed with the current code
stamp, and maps a failed look-ahead check to `invalid`.

`timing` rows hold the shift applied to the rebuilt series (positive moves it later): a method
that runs late is best at a negative shift, so its lateness is the negative of the best shift.

    ml-experiments/00744-*/e00744_run.sh 16G e00744_report.py [--smoke [--min-knots 50]]
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import e00744_common as common
import e00744_truth as truths
import numpy as np
import polars as pl
from studies.bootstrap import BOOTSTRAP_SEED, bootstrap_month_totals

S1_SHARE: Final[float] = 0.10
S2_SHARE: Final[float] = 0.25
MIN_KNOTS: Final[int] = 200
"""A knot hour is gated only when it holds at least this many knots (see the plan's G1
amendment): a knot hour at the edge of daylight or of a wet stretch can otherwise hold a handful
of knots, and a ratio over so few knots says more about those days than about the method."""
N_CONTRASTS: Final[int] = 46
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / N_CONTRASTS)
N_RESAMPLES: Final[int] = 100_000
G2_MARGIN: Final[float] = 0.01
G3_SHARE: Final[float] = 1e-4
G3_CSI_SLACK: Final[float] = 0.001
G4_SHARE: Final[float] = 0.005
REFERENCE_RESAMPLES: Final[int] = 10_000
"""Resamples of the interval that decides whether a reference's pooled excess is gated."""
REFERENCE_LEVEL: Final[float] = 95.0
"""Coverage in percent of the interval that decides whether a reference's pooled excess is gated."""
REFERENCE_BLOCK_RUNS: Final[int] = 2
"""Weekly runs in one block (14 days) of the reference interval in Test 2."""
BLOCK_DAYS: Final[int] = 7
BLOCK_RUNS: Final[int] = 4
CHECK_RECORD: Final[str] = "checks.json"
SERIES: Final[tuple[str, ...]] = ("mean", "sd", "member0")
"""Test 2's gated series: the ensemble mean, the ensemble standard deviation, and member 0."""
ERA5_JOIN_CLOCKS: Final[tuple[int, ...]] = (360, 540, 1080, 1260)
"""ERA5's own joins (06, 09, 18, and 21 UTC, in minutes), left out of ERA5's sensitivity row."""

PRODUCTION: Final[dict[str, str]] = {
    "shortwave": "SW-P",
    "longwave": "LW-P",
    "precipitation": "PR-P",
    "temperature": "IN-L",
    "dew_point": "IN-L",
    "wind_10m": "IN-L",
    "wind_100m": "IN-L",
    "surface_pressure": "IN-L",
}
LINEAR: Final[dict[str, str]] = {
    "shortwave": "SW-L",
    "longwave": "LW-L",
    "precipitation": "PR-L",
    "temperature": "IN-L",
    "dew_point": "IN-L",
    "wind_10m": "IN-L",
    "wind_100m": "IN-L",
    "surface_pressure": "IN-L",
}
CANDIDATES: Final[dict[str, tuple[str, ...]]] = {
    "shortwave": ("SW-H", "SW-S", "SW-R"),
    "longwave": ("LW-S",),
    "precipitation": ("PR-M",),
    "temperature": ("IN-H", "IN-A", "IN-C"),
    "dew_point": ("IN-H", "IN-A", "IN-C"),
    "wind_10m": ("IN-H", "IN-A", "IN-C"),
    "wind_100m": ("IN-H", "IN-A", "IN-C"),
    "surface_pressure": ("IN-H", "IN-A", "IN-C"),
}
"""The planned contrasts' candidates, each against `PRODUCTION`."""
DESCRIPTIVE: Final[frozenset[str]] = frozenset({"SW-L", "LW-L", "PR-L"})
"""Methods that fail a gate by construction: reported, outside the family."""
JOINS: Final[dict[str, frozenset[str]]] = {
    "hold": frozenset({"edge"}),
    "SW-P": frozenset({"midpoint", "edge"}),
    "SW-L": frozenset({"midpoint"}),
    "SW-H": frozenset({"midpoint"}),
    "SW-S": frozenset({"edge"}),
    "SW-R": frozenset({"midpoint"}),
    "LW-P": frozenset({"midpoint"}),
    "LW-L": frozenset({"midpoint"}),
    "LW-S": frozenset({"edge"}),
    "PR-P": frozenset({"edge"}),
    "PR-L": frozenset({"midpoint"}),
    "PR-M": frozenset({"edge"}),
    "IN-L": frozenset({"edge"}),
    "IN-H": frozenset({"edge"}),
    "IN-A": frozenset({"edge"}),
    "IN-C": frozenset({"edge"}),
}
"""The knot set where each method's pieces join: window edges (the stamps) or window midpoints.
SW-P joins its index at the midpoints and rescales each window, which steps at the edges; PR-P
joins its straight lines at the stamps; the spline methods and PR-M join at the window edges."""
SIMPLICITY: Final[dict[str, int]] = {
    "IN-L": 0,
    "LW-L": 0,
    "PR-L": 0,
    "SW-L": 0,
    "PR-P": 0,
    "SW-P": 0,
    "IN-H": 1,
    "LW-P": 1,
    "SW-H": 1,
    "IN-A": 2,
    "IN-C": 3,
    "SW-R": 3,
    "LW-S": 4,
    "SW-S": 4,
    "PR-M": 4,
}
"""The plan's tie order: linear, PCHIP, modified Akima, smooth rescale, mean-preserving spline.
Production's methods rank with linear, which their pieces are. IN-C, added on 2026-12-04, ranks
after modified Akima; it never ties with the smooth rescale, which is shortwave's."""
PERIOD_GROUPS: Final[frozenset[str]] = frozenset({"shortwave", "longwave", "precipitation"})


GATED_SPACE: Final[dict[str, str]] = {
    group: "clear_sky_index" if group == "shortwave" else "unit" for group in PRODUCTION
}


def gated_space(group: str) -> str:
    """Return the knot space G1 gates: the clear-sky index for shortwave, the unit otherwise."""
    return "clear_sky_index" if group == "shortwave" else "unit"


def gated_kinds(*, group: str, method: str) -> frozenset[str]:
    """Return the knot kinds gated for a method: its own joins and production's."""
    return JOINS[method] | JOINS[PRODUCTION[group]]


def bootstrap_block_totals(
    *, block_sums: np.ndarray, block_counts: np.ndarray, level: float, n_resamples: int
) -> tuple[float, float]:
    """Bound a mean from block totals, resampling whole blocks.

    A copy of `studies.bootstrap.bootstrap_month_totals` that takes the resample count, with the
    same seed and draw order, so at 2,000 resamples it returns that function's bounds exactly
    (`check_bootstrap_copy`). A block here is 7 days (Test 1) or 4 weekly runs (Test 2), with every
    point of the block together.

    Args:
        block_sums: Each seed's total of the per-row value in each block, shape (n_seeds,
            n_blocks).
        block_counts: The rows in each block, shape (n_blocks,).
        level: The interval's coverage in percent.
        n_resamples: The number of resamples.

    Returns:
        The lower and upper percentiles of the resampled mean.

    Raises:
        ValueError: If `level` is not above 1 and below 100, or the shapes disagree.
    """
    if not 1.0 < level < 100.0:
        msg = f"level is a coverage in percent, above 1 and below 100: {level}"
        raise ValueError(msg)
    if block_sums.ndim != 2 or block_sums.shape[1] != block_counts.shape[0]:
        msg = f"block_sums {block_sums.shape} and block_counts {block_counts.shape} disagree"
        raise ValueError(msg)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    n_blocks = block_counts.shape[0]
    resampled = np.empty(n_resamples)
    for resample in range(n_resamples):
        seed_index = generator.integers(0, block_sums.shape[0])
        drawn = generator.integers(0, n_blocks, size=n_blocks)
        resampled[resample] = block_sums[seed_index, drawn].sum() / block_counts[drawn].sum()
    tail = (100.0 - level) / 2.0
    return float(np.percentile(resampled, tail)), float(np.percentile(resampled, 100.0 - tail))


def check_bootstrap_copy() -> None:
    """Raise unless the copy returns `bootstrap_month_totals`'s bounds exactly at 2,000 and 95%.

    Raises:
        ValueError: If the bounds differ.
    """
    rng = np.random.default_rng(744)
    sums = rng.normal(0.0, 5.0, size=(1, 40))
    counts = rng.integers(50, 200, size=40).astype(float)
    original = bootstrap_month_totals(month_sums=sums, month_counts=counts, level=95.0)
    copy = bootstrap_block_totals(
        block_sums=sums, block_counts=counts, level=95.0, n_resamples=2000
    )
    if original != copy:
        msg = f"bootstrap copy {copy} differs from bootstrap_month_totals {original}"
        raise ValueError(msg)
    print(f"bootstrap copy matches bootstrap_month_totals exactly: {copy}", flush=True)


@dataclass(frozen=True)
class Interval:
    """A paired difference of mean absolute error as a share of production's.

    Attributes:
        share: The point estimate.
        low: The interval's lower end.
        high: The interval's upper end.
        production_mae: Production's mean absolute error.
        n: The rows paired.
    """

    share: float
    low: float
    high: float
    production_mae: float
    n: int


def paired_interval(
    *, errors: pl.DataFrame, block: pl.Expr, method: str, reference: str
) -> Interval | None:
    """Return `method` minus `reference` on their shared rows, blocks resampled whole.

    `errors` holds per-row sums (`sum_abs`, `n`) with key columns; rows pair on every key column
    except `method`, so both methods are read on the same rows.
    """
    keys = [c for c in errors.columns if c not in ("method", "sum_abs", "sum_sq", "n")]
    a = errors.filter(pl.col("method") == method).select(*keys, "sum_abs", "n")
    b = errors.filter(pl.col("method") == reference).select(*keys, "sum_abs", "n")
    paired = a.join(b, on=keys, suffix="_ref").filter(pl.col("n") == pl.col("n_ref"))
    if paired.is_empty():
        return None
    blocks = (
        paired.with_columns(block=block)
        .group_by("block")
        .agg(
            difference=(pl.col("sum_abs") - pl.col("sum_abs_ref")).sum(),
            reference=pl.col("sum_abs_ref").sum(),
            n=pl.col("n").sum(),
        )
        .sort("block")
    )
    production_mae = float(blocks["reference"].sum()) / float(blocks["n"].sum())
    low, high = bootstrap_block_totals(
        block_sums=blocks["difference"].to_numpy()[None, :],
        block_counts=blocks["n"].to_numpy(),
        level=LEVEL,
        n_resamples=N_RESAMPLES,
    )
    point = float(blocks["difference"].sum()) / float(blocks["n"].sum())
    return Interval(
        share=point / production_mae,
        low=low / production_mae,
        high=high / production_mae,
        production_mae=production_mae,
        n=int(blocks["n"].sum()),
    )


def read_tables(*, folder: Path, name: str) -> pl.DataFrame | None:
    """Read every truth and group's table of one name from Test 1, or None if there is none."""
    paths = sorted(folder.glob(f"test1/*/*/{name}.parquet"))
    if not paths:
        return None
    return pl.concat([pl.read_parquet(p) for p in paths], how="diagonal_relaxed")


def reference_interval(
    *, blocks: pl.DataFrame | None, method: str, excess: str, truth: str, compute: bool
) -> tuple[float, float]:
    """Return the 95% block-bootstrap interval of a reference's pooled excess per knot.

    The excess is pooled over the reference's own join knots, as the allowance is, and each block
    is resampled whole.

    Args:
        blocks: One cell's per-block sums with `method`, `knot_kind`, `block`, the excess column,
            the truth column, and `n`; None where the cell has none.
        method: The reference method (the hold for S1, the linear reference for S2).
        excess: The column holding the method's summed excess.
        truth: The column holding the truth's summed excess on the same knots.
        compute: Whether the cell is in the space G1 gates; other cells are not bootstrapped.

    Returns:
        The lower and upper ends, or NaN for both when the cell is not gated, or the reference has
        no knots.
    """
    if blocks is None or not compute:
        return math.nan, math.nan
    own = blocks.filter(
        (pl.col("method") == method) & pl.col("knot_kind").is_in(list(JOINS[method]))
    )
    if own.height == 0:
        return math.nan, math.nan
    totals = (
        own.group_by("block")
        .agg(total=(pl.col(excess) - pl.col(truth)).sum(), n=pl.col("n").sum())
        .sort("block")
    )
    counts = totals["n"].to_numpy()
    if counts.sum() <= 0:
        return math.nan, math.nan
    return bootstrap_block_totals(
        block_sums=totals["total"].to_numpy()[None, :],
        block_counts=counts,
        level=REFERENCE_LEVEL,
        n_resamples=REFERENCE_RESAMPLES,
    )


def g1_rows(
    *,
    knots: pl.DataFrame,
    keys: list[str],
    has_truth: bool,
    block: pl.Expr,
    min_knots: int = MIN_KNOTS,
) -> pl.DataFrame:
    """Return each method's excess per knot over the truth's, against the reference's allowance.

    Args:
        knots: Knot sums with `keys`, `method`, `knot_kind`, `clock`, and the four terms.
        keys: The columns one allowance is pooled within (such as truth, group, regime).
        has_truth: Whether `knots` holds the truth's own rows (`method` "truth"); Test 2 does not,
            and the truth's excess is then zero.
        block: The expression naming the block of `knots` that the reference's interval resamples
            whole: the calendar month in Test 1 (the finest block its stored sums allow) and 14
            days (two weekly runs) in Test 2.
        min_knots: The fewest knots a gated knot hour holds.

    Returns:
        One row per key, method, statistic, and knot hour, with `excess`, `allowance`, `n`,
        `gated`, `excluded` (the cell is not gated because the reference's pooled excess, which is
        the allowance divided by its share, is at or below zero or its 95% block-bootstrap
        interval includes zero), `ref_low` and `ref_high` (that interval), `passes` (the
        hour-level comparison, a diagnostic only),
        `flattening` (S1 below minus the S1 allowance), and the reported ratio
        `ratio` (Test 1 only: the method's summed excess over the truth's, divided by the truth's
        summed neighbouring change for S1, or summed neighbouring second difference for S2, at
        the knot hour).
    """
    hour = [*keys, "knot_kind", "clock"]
    sums = knots.group_by([*hour, "method"]).agg(
        e1=(pl.col("change") - pl.col("neighbour_change")).sum(),
        e2=(pl.col("corner") - pl.col("neighbour_corner")).sum(),
        neighbour=pl.col("neighbour_change").sum(),
        neighbour_corner=pl.col("neighbour_corner").sum(),
        n=pl.col("n").sum(),
    )
    if has_truth:
        truth = sums.filter(pl.col("method") == "truth").select(
            *hour,
            t1=pl.col("e1"),
            t2=pl.col("e2"),
            t_neighbour=pl.col("neighbour"),
            t_corner=pl.col("neighbour_corner"),
        )
        sums = sums.filter(pl.col("method") != "truth").join(truth, on=hour, how="left")
    else:
        sums = sums.with_columns(
            t1=pl.lit(0.0), t2=pl.lit(0.0), t_neighbour=pl.lit(None), t_corner=pl.lit(None)
        )
    sums = sums.with_columns(
        d1=(pl.col("e1") - pl.col("t1")) / pl.col("n"),
        d2=(pl.col("e2") - pl.col("t2")) / pl.col("n"),
    )
    references = ["hold", *sorted(set(LINEAR.values()))]
    by_block = (
        knots.filter(pl.col("method").is_in(["truth", *references]))
        .with_columns(block=block)
        .group_by([*hour, "block", "method"])
        .agg(
            e1=(pl.col("change") - pl.col("neighbour_change")).sum(),
            e2=(pl.col("corner") - pl.col("neighbour_corner")).sum(),
            n=pl.col("n").sum(),
        )
    )
    if has_truth:
        truth_blocks = by_block.filter(pl.col("method") == "truth").select(
            *hour, "block", t1=pl.col("e1"), t2=pl.col("e2")
        )
        by_block = by_block.filter(pl.col("method") != "truth").join(
            truth_blocks, on=[*hour, "block"], how="left"
        )
    else:
        by_block = by_block.with_columns(t1=pl.lit(0.0), t2=pl.lit(0.0))
    block_frames = by_block.partition_by(keys, as_dict=True)
    rows = []
    for key_values, frame in sums.group_by(keys, maintain_order=True):
        key = dict(zip(keys, key_values, strict=True))
        group = str(key["group"])
        blocks_here = block_frames.get(tuple(key_values))

        def pooled(method: str, column: str, frame: pl.DataFrame = frame) -> float:
            own = frame.filter(
                (pl.col("method") == method) & pl.col("knot_kind").is_in(list(JOINS[method]))
            )
            excess = column.replace("d", "e")
            truth_col = column.replace("d", "t")
            total = float(own[excess].sum()) - float(own[truth_col].sum())
            count = float(own["n"].sum())
            return total / count if count > 0 else math.nan

        allowance = {
            "S1": S1_SHARE * pooled("hold", "d1"),
            "S2": S2_SHARE * pooled(LINEAR[group], "d2"),
        }
        # Where a reference's pooled excess is at or below zero, has no knots, or has a 95%
        # interval that includes zero, the reference shows no feature beyond the truth's own to
        # remove, so the cell (truth or series, group, regime, statistic) is not gated. No gated
        # row then has an allowance that is not positive, so no factor is infinite.
        gated_here = key["space"] == gated_space(group)
        interval = {
            "S1": reference_interval(
                blocks=blocks_here, method="hold", excess="e1", truth="t1", compute=gated_here
            ),
            "S2": reference_interval(
                blocks=blocks_here,
                method=LINEAR[group],
                excess="e2",
                truth="t2",
                compute=gated_here,
            ),
        }
        # The cell is gated only where the reference's pooled excess is positive and its 95%
        # block-bootstrap interval excludes zero, so a reference whose excess is not
        # distinguishable from zero does not set an allowance.
        excluded = {
            statistic: not (allowance[statistic] > 0 and interval[statistic][0] > 0)
            for statistic in allowance
        }
        for row in frame.iter_rows(named=True):
            method = row["method"]
            for statistic, column, summed, truth_summed, truth_neighbour in (
                ("S1", "d1", "e1", "t1", "t_neighbour"),
                ("S2", "d2", "e2", "t2", "t_corner"),
            ):
                # A reference is gated like every other method, so it fails its own statistic by
                # construction (its excess is the whole of what the allowance is a share of); IN-L,
                # production's method and the linear reference for the instantaneous groups,
                # therefore fails S2.
                gated = (
                    key["space"] == gated_space(group)
                    and row["knot_kind"] in gated_kinds(group=group, method=method)
                    and row["n"] >= min_knots
                    and not excluded[statistic]
                )
                ratio = None
                if row[truth_neighbour]:
                    ratio = (row[summed] - row[truth_summed]) / row[truth_neighbour]
                rows.append(
                    {
                        **key,
                        "method": method,
                        "statistic": statistic,
                        "knot_kind": row["knot_kind"],
                        "clock": row["clock"],
                        "n": row["n"],
                        "excess": row[column],
                        "allowance": allowance[statistic],
                        "ratio": ratio,
                        "gated": gated,
                        "excluded": excluded[statistic],
                        "ref_low": interval[statistic][0],
                        "ref_high": interval[statistic][1],
                        "passes": (not gated) or row[column] <= allowance[statistic],
                        "flattening": statistic == "S1" and row[column] < -allowance[statistic],
                    }
                )
    return pl.DataFrame(rows)


def report_ungated(*, table: pl.DataFrame, label: str, column: str) -> None:
    """Print the cells not gated, because the reference's excess is not shown to be positive.

    A cell is not gated where the reference's pooled excess is at or below zero, or its 95%
    block-bootstrap interval includes zero. The table gives the reference's pooled excess per
    knot (the allowance divided by its share), its interval, and each method's pooled excess.

    Args:
        table: The `g1_rows` table of one test.
        label: The test's name, for the printed headings.
        column: The column naming the truth or series.
    """
    cells = ["group", column, "space", "regime", "statistic"]
    in_gated_space = pl.col("space") == (
        pl.when(pl.col("group") == "shortwave")
        .then(pl.lit("clear_sky_index"))
        .otherwise(pl.lit("unit"))
    )
    table = table.filter(in_gated_space).with_columns(
        reference_excess=pl.col("allowance")
        / pl.when(pl.col("statistic") == "S1").then(S1_SHARE).otherwise(S2_SHARE)
    )
    ungated = table.filter(pl.col("excluded"))
    print(
        f"{label}: ungated cells: the reference's pooled excess is at or below zero or its 95% "
        "interval includes zero (cells and each method's pooled excess)"
    )
    if ungated.height == 0:
        print("none")
    else:
        print(
            ungated.group_by(
                [*cells, "reference_excess", "ref_low", "ref_high", "allowance", "method"]
            )
            .agg(excess=(pl.col("excess") * pl.col("n")).sum() / pl.col("n").sum())
            .sort([*cells, "method"])
        )
    # A truth or series that holds no gated cell at all, for a group and regime.
    gated = table.filter(pl.col("gated")).select("group", column, "regime").unique()
    every = table.select("group", column, "regime").unique()
    empty = every.join(gated, on=["group", column, "regime"], how="anti")
    if empty.height:
        print(f"!!! {label}: NO GATED CELL for these (group, {column}, regime); G1 fails them:")
        print(empty.sort("group", column, "regime"))


def g1_summary(
    *, tables: dict[str, tuple[pl.DataFrame, str, dict[str, list[str]]]]
) -> pl.DataFrame:
    """Return G1 per group and method, pooled over gated knot hours, failing any untested method.

    A method passes G1 in one test only if every expected (truth or series, regime) holds at
    least one gated knot hour, across the statistics whose cells are gated, and the method's
    excess pooled over its gated knot hours (weighted by knots) is at most the allowance in every
    cell (truth or series, group, regime, statistic). A cell whose reference excess is not gated is
    not applicable and counts toward neither condition. Without the first condition a method with
    no gated knot hour would pass by default. The worst single knot hour is a diagnostic and gates
    nothing. Where both tests are present, Test 2 decides G1 and Test 1's verdict is reported.

    Args:
        tables: Per test label, the `g1_rows` table, the column naming the truth or series, and
            per group the values that column must cover.

    Returns:
        One row per group and method: `gated` (gated knot hours), `failing` (cells whose pooled
        excess is above the allowance, in the deciding test), `untested` (the uncovered
        combinations, in the deciding test), `worst` (the largest pooled excess over allowance in
        the deciding test, whose allowances are all positive), `worst_hour` (the largest single
        knot hour's excess over allowance in the deciding test, a diagnostic), `G1_Test 1` and
        `G1_Test 2` (each test's verdict, null where the test is absent), `decided_by`, and `G1`.
    """
    regimes = ("3-hourly", "6-hourly")
    rows = []
    for test, (table, column, expected_of) in tables.items():
        gated = table.filter(pl.col("gated")).with_columns(
            factor=pl.col("excess") / pl.col("allowance")
        )
        pooled = (
            gated.group_by("group", "method", column, "regime", "statistic")
            .agg(
                pooled=(pl.col("excess") * pl.col("n")).sum() / pl.col("n").sum(),
                allowance=pl.col("allowance").first(),
                worst_hour=pl.col("factor").max(),
            )
            .with_columns(pooled_factor=pl.col("pooled") / pl.col("allowance"))
        )
        for (group, method), frame in table.group_by("group", "method"):
            expected = expected_of.get(str(group), [])
            mine = gated.filter((pl.col("group") == group) & (pl.col("method") == method))
            mine_pooled = pooled.filter((pl.col("group") == group) & (pl.col("method") == method))
            covered = set(mine.select(column, "regime").unique().iter_rows())
            untested = [
                f"{test}:{value}:{regime}"
                for value in expected
                for regime in regimes
                if (value, regime) not in covered
                and frame.filter(pl.col(column) == value).height > 0
            ]
            missing = [f"{test}:{value}" for value in expected if value not in frame[column]]
            rows.append(
                {
                    "group": group,
                    "method": method,
                    "test": test,
                    "gated": mine.height,
                    "failing": int((mine_pooled["pooled"] > mine_pooled["allowance"]).sum()),
                    "untested": [*missing, *untested],
                    "worst": float(mine_pooled["pooled_factor"].max())  # ty: ignore[invalid-argument-type]
                    if mine_pooled.height
                    else math.nan,
                    "worst_hour": float(mine["factor"].max()) if mine.height else math.nan,  # ty: ignore[invalid-argument-type]
                }
            )
    per_test = pl.DataFrame(rows).with_columns(
        passes=(pl.col("failing") == 0) & (pl.col("untested").list.len() == 0)
    )
    deciding = "Test 2" if "Test 2" in tables else "Test 1"
    summary = (
        per_test.filter(pl.col("test") == deciding)
        .select(
            "group",
            "method",
            "gated",
            "failing",
            "untested",
            "worst",
            "worst_hour",
            G1=pl.col("passes"),
            decided_by=pl.lit(deciding),
        )
        .join(
            per_test.filter(pl.col("test") == "Test 1").select(
                "group", "method", **{"G1_Test 1": pl.col("passes")}
            ),
            on=["group", "method"],
            how="left",
        )
    )
    if "Test 2" in tables:
        summary = summary.join(
            per_test.filter(pl.col("test") == "Test 2").select(
                "group", "method", **{"G1_Test 2": pl.col("passes")}
            ),
            on=["group", "method"],
            how="left",
        )
    else:
        summary = summary.with_columns(**{"G1_Test 2": pl.lit(None, dtype=pl.Boolean)})
    return summary.sort("group", "method")


def contrast_rows(
    *,
    errors: pl.DataFrame,
    primary: dict[str, tuple[str, ...]],
    variant: str,
    block_days: int,
    descriptive: bool = True,
) -> pl.DataFrame:
    """Return Test 1's contrasts of each candidate (and descriptive method) with production."""
    contrasts = []
    scoped = errors.filter(pl.col("variant") == variant)
    for group, candidates in CANDIDATES.items():
        for truth in primary.get(group, ()):
            for regime in ("3-hourly", "6-hourly"):
                scope = scoped.filter(
                    (pl.col("group") == group)
                    & (pl.col("truth") == truth)
                    & (pl.col("regime") == regime)
                )
                extra = sorted(DESCRIPTIVE & set(scope["method"])) if descriptive else []
                for method in (*candidates, *extra):
                    interval = paired_interval(
                        errors=scope.drop("variant", "code_stamp"),
                        block=pl.col("day") // block_days,
                        method=method,
                        reference=PRODUCTION[group],
                    )
                    if interval is None:
                        continue
                    contrasts.append(
                        {
                            "group": group,
                            "truth": truth,
                            "regime": regime,
                            "method": method,
                            "family": method not in DESCRIPTIVE,
                            "share": interval.share,
                            "low": interval.low,
                            "high": interval.high,
                            "production_mae": interval.production_mae,
                            "n": interval.n,
                        }
                    )
    return pl.DataFrame(contrasts)


def test2_truths(
    *, group: str, primary: dict[str, tuple[str, ...]], present: list[str]
) -> list[str]:
    """Return the truths Test 2 contrasts a group with: its primary truths there, else ERA5."""
    truths_here = [t for t in primary[group] if t in present]
    return truths_here or ["era5"]


def test2_contrasts(
    *,
    errors: pl.DataFrame,
    primary: dict[str, tuple[str, ...]],
    block_runs: int,
    methods: dict[str, tuple[str, ...]],
) -> pl.DataFrame:
    """Return Test 2's short-lead contrasts of each method with production, the second family."""
    runs = sorted(errors["run"].unique().to_list())
    block_of = pl.DataFrame({"run": runs, "block": [i // block_runs for i in range(len(runs))]})
    t2 = errors.filter(pl.col("variant") == "all").join(block_of, on="run")
    present = t2["truth"].unique().to_list()
    rows = []
    for group, candidates in methods.items():
        for truth in test2_truths(group=group, primary=primary, present=present):
            for band in common.SHORT_LEAD_BANDS:
                scope = (
                    t2.filter(
                        (pl.col("group") == group)
                        & (pl.col("truth") == truth)
                        & (pl.col("short") == band)
                    )
                    .group_by("run", "site", "method", "block")
                    .agg(pl.col("sum_abs", "n").sum())
                )
                for method in candidates:
                    if method == PRODUCTION[group]:
                        continue
                    interval = paired_interval(
                        errors=scope,
                        block=pl.col("block"),
                        method=method,
                        reference=PRODUCTION[group],
                    )
                    if interval is None:
                        continue
                    rows.append(
                        {
                            "group": group,
                            "truth": truth,
                            "band": band,
                            "method": method,
                            "share": interval.share,
                            "low": interval.low,
                            "high": interval.high,
                            "production_mae": interval.production_mae,
                            "n": interval.n,
                        }
                    )
    return pl.DataFrame(rows)


def require(*, ok: bool, message: str, smoke: bool) -> None:
    """Stop the report on a missing input, or warn about the gap in a smoke test.

    Args:
        ok: Whether the input is present.
        message: What is missing.
        smoke: Whether this is a smoke test, which only warns.

    Raises:
        SystemExit: If `ok` is false outside a smoke test.
    """
    if ok:
        return
    if not smoke:
        raise SystemExit(message)
    print(f"WARNING (smoke): {message}", flush=True)


def post_hoc_point_shares(*, errors: pl.DataFrame) -> pl.DataFrame:
    """Return each candidate's point share of the linear method's error, per truth and regime.

    The share is the candidate's summed absolute error over the linear method's (IN-L), minus 1,
    on the rows both score; it has no interval. Exploratory: the plan did not ask for it.
    """
    keys = [c for c in errors.columns if c not in ("method", "sum_abs", "sum_sq", "n")]
    rows = []
    for truth in ("era5", "midas"):
        for group in ("wind_10m", "dew_point", "temperature"):
            scope = errors.filter(
                (pl.col("variant") == "all")
                & (pl.col("truth") == truth)
                & (pl.col("group") == group)
            )
            reference = scope.filter(pl.col("method") == "IN-L").select(*keys, "sum_abs", "n")
            for method in ("IN-H", "IN-A", "IN-C"):
                candidate = scope.filter(pl.col("method") == method).select(*keys, "sum_abs", "n")
                paired = candidate.join(reference, on=keys, suffix="_ref").filter(
                    pl.col("n") == pl.col("n_ref")
                )
                for regime in ("3-hourly", "6-hourly"):
                    rows_here = paired.filter(pl.col("regime") == regime)
                    if rows_here.is_empty():
                        continue
                    rows.append(
                        {
                            "truth": truth,
                            "group": group,
                            "method": method,
                            "regime": regime,
                            "share_of_linear": float(rows_here["sum_abs"].sum())
                            / float(rows_here["sum_abs_ref"].sum())
                            - 1.0,
                            "n": int(rows_here["n"].sum()),
                        }
                    )
    return pl.DataFrame(rows)


def report_post_hoc(*, errors: pl.DataFrame, test2: dict[str, pl.DataFrame | None]) -> None:
    """Print the exploratory post hoc numbers that `result.md` quotes; none enters the verdict."""
    print("Post hoc (exploratory, outside the plan's family and the verdict)")
    print("Test 1: point share of the linear method's error (IN-L), against ERA5 and MIDAS Open")
    print(post_hoc_point_shares(errors=errors).sort("group", "method", "regime", "truth"))
    if test2["errors"] is not None:
        print(
            f"Test 2 against ERA5, 10 m wind speed: candidates minus IN-L, {LEVEL:.3f}% intervals"
        )
        print(
            test2_contrasts(
                errors=test2["errors"],
                primary={"wind_10m": ("era5",)},
                block_runs=BLOCK_RUNS,
                methods={"wind_10m": CANDIDATES["wind_10m"]},
            ).sort("method", "band")
        )
    if test2["bounds"] is not None:
        shortwave = (
            test2["bounds"]
            .filter(pl.col("group") == "shortwave")
            .group_by("method")
            .agg(csi_high=pl.col("csi_high").sum(), n_daylight=pl.col("n_daylight").sum())
            .with_columns(share_percent=100.0 * pl.col("csi_high") / pl.col("n_daylight"))
        )
        print("Test 2: real ENS daylight half-hours with a clear-sky index above 1.5, summed over")
        print("every run and point (a count, no interval)")
        print(shortwave.sort("method"))


def main() -> None:
    """Print every gate, contrast, recipe, and the verdict; write `report.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--min-knots",
        type=int,
        default=MIN_KNOTS,
        help="smoke tests only: the fewest knots a gated knot hour holds",
    )
    args = parser.parse_args()
    if args.min_knots != MIN_KNOTS and not args.smoke:
        msg = f"--min-knots is for smoke tests; the plan fixes {MIN_KNOTS}"
        raise SystemExit(msg)
    smoke = bool(args.smoke)
    min_knots = int(args.min_knots)
    out = common.scratch_or_data(smoke=smoke)
    stamp = common.code_stamp()
    check_bootstrap_copy()
    record_path = out / CHECK_RECORD
    if not record_path.exists():
        msg = f"run e00744_check.py first: no {record_path}"
        raise SystemExit(msg)
    record = json.loads(record_path.read_text())
    if record["code_stamp"] != stamp:
        msg = f"{record_path} was written by code stamp {record['code_stamp']}, not {stamp}"
        raise SystemExit(msg)
    look_ahead_failed = any("look-ahead" in f for f in record["failures"])
    other_failures = [f for f in record["failures"] if "look-ahead" not in f]
    if other_failures:
        msg = f"e00744_check.py failed: {other_failures}"
        raise SystemExit(msg)
    pl.Config.set_tbl_rows(400)
    pl.Config.set_tbl_width_chars(240)
    pl.Config.set_tbl_cols(30)
    if smoke:
        print(f"SMOKE TEST: every number is interim; gated knot hours hold >= {min_knots} knots")

    errors = read_tables(folder=out, name="errors")
    knots = read_tables(folder=out, name="knots")
    windows = read_tables(folder=out, name="windows")
    bounds = read_tables(folder=out, name="bounds")
    timing = read_tables(folder=out, name="timing")
    if errors is None or knots is None or windows is None or bounds is None:
        msg = "Test 1's tables are missing"
        raise SystemExit(msg)
    require(ok=timing is not None, message="Test 1's timing tables are missing", smoke=smoke)
    for name, table in (("errors", errors), ("knots", knots), ("windows", windows)):
        stamps = table["code_stamp"].unique().to_list()
        if stamps != [stamp]:
            msg = f"Test 1 {name} carries code stamps {stamps}, not {stamp}"
            raise SystemExit(msg)
    test2_folder = out / "test2"
    test2 = {
        name: (
            pl.read_parquet(test2_folder / "run=*" / f"{name}.parquet")
            if any(test2_folder.glob(f"run=*/{name}.parquet"))
            else None
        )
        for name in ("knots", "errors", "bounds")
    }
    for name, table in test2.items():
        require(ok=table is not None, message=f"Test 2's {name} tables are missing", smoke=smoke)
        if table is not None:
            stamps = table["code_stamp"].unique().to_list()
            if stamps != [stamp]:
                msg = f"Test 2 {name} carries code stamps {stamps}, not {stamp}"
                raise SystemExit(msg)

    primary: dict[str, tuple[str, ...]] = {
        group: truths.primary_truths(group) for group in truths.GROUPS
    }
    is_primary = pl.struct("group", "truth").map_elements(
        lambda r: r["truth"] in primary[r["group"]], return_dtype=pl.Boolean
    )
    for group in truths.GROUPS:
        for truth in primary[group]:
            for name, table in (("errors", errors), ("knots", knots)):
                here = table.filter((pl.col("group") == group) & (pl.col("truth") == truth))
                require(
                    ok=here.height > 0,
                    message=f"Test 1 {name} has no rows for {group} against {truth}",
                    smoke=smoke,
                )
    if test2["errors"] is not None:
        runs = test2["errors"]["run"].n_unique()
        print(f"Test 2 holds {runs} runs at {test2['errors']['site'].n_unique()} points")

    # G1. Test 2's block is 14 days (two weekly runs) from its first run; Test 1's stored sums are
    # monthly, so its block is the calendar month.
    test2_block = (
        (pl.col("run").str.to_date() - pl.col("run").str.to_date().min()).dt.total_days()
        // (7 * REFERENCE_BLOCK_RUNS)
    ).alias("block")
    g1_test1 = g1_rows(
        knots=knots.filter((pl.col("variant") == "all") & is_primary),
        keys=["truth", "group", "regime", "space"],
        has_truth=True,
        block=pl.col("month"),
        min_knots=min_knots,
    )
    tables: dict[str, tuple[pl.DataFrame, str, dict[str, list[str]]]] = {
        "Test 1": (g1_test1, "truth", {g: list(ts) for g, ts in primary.items()})
    }
    g1_test2 = None
    if test2["knots"] is not None:
        g1_test2 = g1_rows(
            knots=test2["knots"],
            keys=["group", "regime", "series", "space"],
            has_truth=False,
            block=test2_block,
            min_knots=min_knots,
        )
        tables["Test 2"] = (g1_test2, "series", {g: list(SERIES) for g in truths.GROUPS})
    g1_table = g1_summary(tables=tables)
    print(
        "G1 per group and method, pooled over gated knot hours (Test 2 decides where it is "
        "present): gated knot hours, failing cells, untested, worst pooled excess/allowance, and "
        "the worst single knot hour's excess/allowance (a diagnostic, ungated)"
    )
    print(g1_table)
    disagree = g1_table.filter(
        pl.col("G1_Test 2").is_not_null() & (pl.col("G1_Test 1") != pl.col("G1_Test 2"))
    )
    print("G1 where Test 1 and Test 2 disagree (Test 2 decides)")
    print(
        disagree.select("group", "method", "G1_Test 1", "G1_Test 2", "G1")
        if disagree.height
        else "none"
    )
    column_of = {"Test 1": "truth", "Test 2": "series"}
    for table, label in ((g1_test1, "Test 1"), (g1_test2, "Test 2")):
        if table is None:
            continue
        print(
            label,
            table.filter(pl.col("gated"))
            .group_by("group", "space", "method", "statistic")
            .agg(
                gated=pl.len(),
                failing_hours=(~pl.col("passes")).sum(),
                worst=pl.col("excess").max(),
            )
            .sort("group", "space", "method", "statistic"),
        )
        report_ungated(table=table, label=label, column=column_of[label])
        flattening = table.filter(pl.col("flattening") & (pl.col("method") != "hold"))
        print(f"{label}: knot hours flagged as flattening (S1 below minus the allowance)")
        print(
            flattening.select(
                *[c for c in ("truth", "series") if c in flattening.columns],
                "group",
                "regime",
                "space",
                "method",
                "knot_kind",
                "clock",
                "n",
                "excess",
                "allowance",
            ).sort("group", "method", "clock")
            if flattening.height
            else "none"
        )
    # ERA5's own joins: the sensitivity row without the knots at 06, 09, 18, and 21 UTC.
    era5_knots = knots.filter(
        (pl.col("variant") == "all")
        & (pl.col("truth") == "era5")
        & is_primary
        & ~pl.col("clock").is_in(ERA5_JOIN_CLOCKS)
    )
    if era5_knots.height:
        era5_rows = g1_rows(
            knots=era5_knots,
            keys=["truth", "group", "regime", "space"],
            has_truth=True,
            block=pl.col("month"),
            min_knots=min_knots,
        )
        print("ERA5 sensitivity: G1 on Test 1 without the knots at 06, 09, 18, and 21 UTC")
        print(
            era5_rows.filter(pl.col("gated"))
            .group_by("group", "method", "statistic", "truth", "regime")
            .agg(
                pooled=(pl.col("excess") * pl.col("n")).sum() / pl.col("n").sum(),
                allowance=pl.col("allowance").first(),
                gated_hours=pl.len(),
            )
            .group_by("group", "method", "statistic")
            .agg(
                cells=pl.len(),
                cells_failing_pooled=(pl.col("pooled") > pl.col("allowance")).sum(),
                passes_pooled=(pl.col("pooled") <= pl.col("allowance")).all(),
            )
            .sort("group", "method", "statistic")
        )

    # G2 and the planned contrasts.
    test1_errors = errors.filter(is_primary)
    contrast_table = contrast_rows(
        errors=test1_errors, primary=primary, variant="all", block_days=BLOCK_DAYS
    )
    print(f"G2: planned contrasts, {LEVEL:.3f}% intervals, share of production's error")
    print(contrast_table.sort("group", "method", "truth", "regime"))
    family = contrast_table.filter(pl.col("family")).height
    if family != N_CONTRASTS:
        print(f"WARNING: {family} contrasts in the family, the plan pre-registers {N_CONTRASTS}")
    print(f"Block sensitivity (outside the family): Test 1 with {2 * BLOCK_DAYS}-day blocks")
    print(
        contrast_rows(
            errors=test1_errors,
            primary=primary,
            variant="all",
            block_days=2 * BLOCK_DAYS,
            descriptive=False,
        ).sort("group", "method", "truth", "regime")
    )
    cams_truths = {t: ts for t, ts in primary.items() if any("cams" in x for x in ts)}
    reliable = errors.filter(pl.col("variant") == "reliable")
    if reliable.height:
        print("Reliable CAMS variant (outside the family): windows with a flag below 0.9 dropped")
        print(
            contrast_rows(
                errors=reliable,
                primary={g: tuple(t for t in ts if "cams" in t) for g, ts in cams_truths.items()},
                variant="reliable",
                block_days=BLOCK_DAYS,
            ).sort("group", "method", "truth", "regime")
        )

    def g2(group: str, method: str) -> bool:
        if method == PRODUCTION[group]:
            return True
        rows = contrast_table.filter((pl.col("group") == group) & (pl.col("method") == method))
        expected = len(primary[group]) * 2
        return rows.height == expected and bool((rows["high"] < G2_MARGIN).all())

    # G3: Test 1 bounds for every bound but the dew point above the temperature, which is
    # counted half-hourly in Test 2.
    primary_bounds = bounds.filter((pl.col("variant") == "all") & is_primary)
    bound_sums = (
        primary_bounds.filter(pl.col("method") != "truth")
        .group_by("group", "method")
        .agg(pl.col("negative", "n_values", "csi_high", "n_daylight").sum())
    )
    dew = None
    if test2["bounds"] is not None:
        dew = (
            test2["bounds"]
            .filter(pl.col("group") == "dew_point")
            .group_by("method")
            .agg(
                dew_above=pl.col("depression_negative").sum(),
                dew_n=pl.col("n_values").sum(),
            )
        )
    print("G3: bound counts")
    print(bound_sums.sort("group", "method"))
    if dew is not None:
        print(dew.sort("method"))
        print(
            "Variant, outside the gates: the dew point's bound with the interpolated depression "
            "floored at zero. Flooring leaves no half-hour with the dew point above the "
            "temperature, so the share is zero by construction for every method; the unfloored "
            "share is what the floor removes. The floor's effect on the dew point's errors and "
            "on S1 and S2 is not stored."
        )
        print(
            dew.with_columns(
                unfloored_share=pl.col("dew_above") / pl.col("dew_n"),
                floored_share=pl.lit(0.0),
                unfloored_below_g3_share=(pl.col("dew_above") / pl.col("dew_n")) < G3_SHARE,
            ).sort("method")
        )
    roughness = primary_bounds.group_by("group", "truth", "regime", "method").agg(
        d2=pl.col("sum_abs_d2").sum() / pl.col("n_d2").sum()
    )
    truth_d2 = roughness.filter(pl.col("method") == "truth").select(
        "group", "truth", "regime", truth_d2=pl.col("d2")
    )
    print("Roughness ratio R (reported, not gated): mean |second difference| over the truth's")
    print(
        roughness.filter(pl.col("method") != "truth")
        .join(truth_d2, on=["group", "truth", "regime"])
        .with_columns(R=pl.col("d2") / pl.col("truth_d2"))
        .select("group", "truth", "regime", "method", "R")
        .sort("group", "truth", "regime", "method")
    )
    leakage = primary_bounds.filter(
        (pl.col("group") == "precipitation") & (pl.col("method") != "truth")
    )
    if leakage.height:
        print("Dry-window leakage: share of half-hours in dry windows given rain (%)")
        print(
            leakage.group_by("truth", "regime", "method")
            .agg(share=100 * pl.col("dry_rain").sum() / pl.col("n_dry").sum())
            .sort("truth", "regime", "method")
        )

    def g3(group: str, method: str) -> bool:
        def share(row: pl.DataFrame, count: str, total: str) -> float:
            value = float(row[count].fill_null(0).sum())
            n = float(row[total].fill_null(0).sum())
            return value / n if n > 0 else 0.0

        mine = bound_sums.filter((pl.col("group") == group) & (pl.col("method") == method))
        prod = bound_sums.filter(
            (pl.col("group") == group) & (pl.col("method") == PRODUCTION[group])
        )
        ok = True
        if group in PERIOD_GROUPS:
            s, p = share(mine, "negative", "n_values"), share(prod, "negative", "n_values")
            ok &= s <= p and s < G3_SHARE
        if group == "shortwave":
            s, p = share(mine, "csi_high", "n_daylight"), share(prod, "csi_high", "n_daylight")
            ok &= s <= p + G3_CSI_SLACK
        if group == "dew_point" and dew is not None:
            mine_dew = dew.filter(pl.col("method") == method)
            prod_dew = dew.filter(pl.col("method") == PRODUCTION[group])
            s, p = share(mine_dew, "dew_above", "dew_n"), share(prod_dew, "dew_above", "dew_n")
            ok &= s <= p and s < G3_SHARE
        return ok

    # G4.
    g4_table = (
        windows.filter((pl.col("variant") == "all") & is_primary & (pl.col("method") != "truth"))
        .group_by("group", "truth", "regime", "method")
        .agg(
            rms=(pl.col("sum_sq").sum() / pl.col("n").sum()).sqrt(),
            mean_native=pl.col("sum_native").sum() / pl.col("n").sum(),
        )
        .with_columns(share=pl.col("rms") / pl.col("mean_native"))
    )
    print("G4: root-mean-square window-mean error as a share of the mean native window value")
    print(g4_table.sort("group", "method", "truth", "regime"))

    def g4(group: str, method: str) -> bool:
        if group not in PERIOD_GROUPS:
            return True
        rows = g4_table.filter((pl.col("group") == group) & (pl.col("method") == method))
        return rows.height > 0 and bool((rows["share"] <= G4_SHARE).all())

    # Gates per group and method.
    g1_of = {(r["group"], r["method"]): r for r in g1_table.iter_rows(named=True)}
    gates = [
        {
            "group": group,
            "method": method,
            "G1": bool(g1_of.get((group, method), {}).get("G1", False)),
            "G1_worst": g1_of.get((group, method), {}).get("worst", math.nan),
            "G1_worst_hour": g1_of.get((group, method), {}).get("worst_hour", math.nan),
            "G1_Test 1": g1_of.get((group, method), {}).get("G1_Test 1"),
            "G1_Test 2": g1_of.get((group, method), {}).get("G1_Test 2"),
            "G2": g2(group, method),
            "G3": g3(group, method),
            "G4": g4(group, method),
        }
        for group in truths.GROUPS
        for method in sorted({PRODUCTION[group], *CANDIDATES[group], LINEAR[group]})
    ]
    gate_table = pl.DataFrame(gates).with_columns(
        passes=pl.col("G1") & pl.col("G2") & pl.col("G3") & pl.col("G4")
    )
    print(
        "Gates (G1 is decided by Test 2 where present; G1_worst: the largest pooled excess over "
        "allowance; G1_worst_hour: the largest single knot hour's, a diagnostic)"
    )
    print(gate_table)

    def gate(group: str, method: str, name: str) -> bool:
        rows = gate_table.filter((pl.col("group") == group) & (pl.col("method") == method))
        return rows.height > 0 and bool(rows[name][0])

    def passing(group: str, names: tuple[str, ...] = ("G1", "G2", "G3", "G4")) -> list[str]:
        methods = gate_table.filter(pl.col("group") == group)["method"].to_list()
        return [m for m in methods if all(gate(group, m, n) for n in names)]

    def first_truth_mae(group: str, method: str) -> float:
        scope = test1_errors.filter(
            (pl.col("variant") == "all")
            & (pl.col("group") == group)
            & (pl.col("truth") == primary[group][0])
            & (pl.col("method") == method)
        )
        return float(scope["sum_abs"].sum()) / float(scope["n"].sum())

    def choose(group: str, allowed: list[str]) -> str | None:
        production = PRODUCTION[group]
        if not allowed:
            return None
        if production in allowed:
            better = contrast_table.filter(
                (pl.col("group") == group)
                & pl.col("method").is_in(allowed)
                & (pl.col("truth") == primary[group][0])
            )
            winners = [
                m
                for m in allowed
                if m != production
                and better.filter(pl.col("method") == m).height > 0
                and bool((better.filter(pl.col("method") == m)["high"] < -G2_MARGIN).all())
            ]
            if not winners:
                return production
            allowed = winners
        best = min(allowed, key=lambda m: first_truth_mae(group, m))
        scope = test1_errors.filter(
            (pl.col("variant") == "all")
            & (pl.col("group") == group)
            & (pl.col("truth") == primary[group][0])
        ).drop("variant", "code_stamp")
        tied = [best]
        for other in allowed:
            if other == best:
                continue
            interval = paired_interval(
                errors=scope.drop("regime")
                .group_by(
                    [c for c in scope.columns if c not in ("regime", "sum_abs", "sum_sq", "n")]
                )
                .agg(pl.col("sum_abs", "sum_sq", "n").sum()),
                block=pl.col("day") // BLOCK_DAYS,
                method=other,
                reference=best,
            )
            if interval is not None and interval.low <= 0.0 <= interval.high:
                tied.append(other)
        return min(tied, key=lambda m: (SIMPLICITY[m], first_truth_mae(group, m)))

    def window_error(group: str, method: str) -> float:
        rows = g4_table.filter((pl.col("group") == group) & (pl.col("method") == method))
        return float(rows["share"].mean()) if rows.height else math.inf  # ty: ignore[invalid-argument-type]

    def worst_g1(groups: tuple[str, ...], method: str) -> float:
        """Return the largest pooled G1 factor over `groups`, with a NaN (no gated cell) as inf."""
        factors = [float(g1_of.get((g, method), {}).get("worst", math.inf)) for g in groups]
        return max(math.inf if math.isnan(f) else f for f in factors)

    recipes: dict[str, str | None] = {}
    basis: dict[str, str] = {}
    for groups in (
        ("shortwave",),
        ("longwave",),
        ("precipitation",),
        ("temperature", "dew_point"),
        ("wind_10m",),
        ("wind_100m",),
        ("surface_pressure",),
    ):
        group = groups[0]
        # Temperature and dew point take one method, which must pass both groups' gates.
        if group == "precipitation":
            # G4 decides among the methods passing G1, G2, and G3.
            ranked = sorted(
                passing(group, ("G1", "G2", "G3")), key=lambda m: window_error(group, m)
            )
            chosen = next((m for m in ranked if gate(group, m, "G4")), None)
        else:
            shared = [m for m in passing(group) if all(m in passing(g) for g in groups)]
            chosen = choose(group, shared)
        if chosen is not None:
            why = "passes all four gates"
        else:
            # The fallback fixed on 2026-12-04: the method passing G2 to G4 with the smallest
            # pooled G1 excess over allowance (the amendment of 2026-12-04, second, pools over
            # gated knot hours), reported with that factor. Production is the fallback's own
            # choice only when no candidate passing G2 to G4 has a smaller factor, and then no
            # factor is printed.
            fallback = [
                m
                for m in passing(group, ("G2", "G3", "G4"))
                if all(m in passing(g, ("G2", "G3", "G4")) for g in groups)
            ]
            candidates = [m for m in fallback if m != PRODUCTION[group]]
            if not candidates:
                why = "production kept (every candidate fails G2 to G4)"
            else:
                chosen = min(fallback, key=lambda m: (worst_g1(groups, m), SIMPLICITY[m]))
                if chosen == PRODUCTION[group]:
                    why = (
                        "production kept (no candidate that passes G2 to G4 has a smaller "
                        "pooled G1 excess than production)"
                    )
                    chosen = None
                else:
                    pair = (
                        " (the maximum over the temperature and dew-point groups)"
                        if len(groups) > 1
                        else ""
                    )
                    why = (
                        f"fallback: no method passes all four gates; {chosen} passes G2 to G4 "
                        f"and fails G1 by a factor of {worst_g1(groups, chosen):.2f} in its "
                        f"worst pooled cell{pair}"
                    )
        for g in groups:
            recipes[g] = chosen
            basis[g] = why

    # Test 2: the second family at the short-lead bands, and the conflict check on the recipe.
    conflicts: dict[str, bool] = dict.fromkeys(truths.GROUPS, False)
    if test2["errors"] is not None:
        t2_family = test2_contrasts(
            errors=test2["errors"], primary=primary, block_runs=BLOCK_RUNS, methods=CANDIDATES
        )
        print(f"Test 2 short-lead family, {LEVEL:.3f}% intervals, share of production's error")
        print(t2_family.sort("group", "method", "truth", "band") if t2_family.height else "none")
        print(f"Block sensitivity (outside the family): Test 2 with {2 * BLOCK_RUNS}-run blocks")
        sensitivity = test2_contrasts(
            errors=test2["errors"], primary=primary, block_runs=2 * BLOCK_RUNS, methods=CANDIDATES
        )
        print(
            sensitivity.sort("group", "method", "truth", "band") if sensitivity.height else "none"
        )
        recipe_methods: dict[str, tuple[str, ...]] = {
            g: (r,) for g, r in recipes.items() if r is not None and r != PRODUCTION[g]
        }
        if recipe_methods:
            recipe_rows = test2_contrasts(
                errors=test2["errors"],
                primary={g: primary[g][:1] for g in primary},
                block_runs=BLOCK_RUNS,
                methods=recipe_methods,
            )
            for row in recipe_rows.iter_rows(named=True):
                if row["low"] > G2_MARGIN:
                    conflicts[row["group"]] = True
        t2 = test2["errors"].filter(pl.col("variant") == "all")
        by_band = t2.group_by("group", "truth", "band", "method").agg(
            mae=pl.col("sum_abs").sum() / pl.col("n").sum()
        )
        production_mae = by_band.filter(
            pl.col("method") == pl.col("group").replace_strict(PRODUCTION)
        ).select("group", "truth", "band", production=pl.col("mae"))
        print("Test 2: mean absolute error by lead band as a share of production's (0-12 h is the")
        print("first step from lead 0)")
        print(
            by_band.join(production_mae, on=["group", "truth", "band"])
            .with_columns(share=pl.col("mae") / pl.col("production") - 1.0)
            .pivot(on="band", index=["group", "truth", "method"], values="share")
            .sort("group", "truth", "method")
        )
        switch = (
            t2.filter(pl.col("switch"))
            .group_by("group", "truth", "method")
            .agg(mae=pl.col("sum_abs").sum() / pl.col("n").sum())
        )
        print("Test 2: mean absolute error at leads 132 to 156 h (the switch at 144 h)")
        print(switch.sort("group", "truth", "method"))
    if test2["knots"] is not None:
        at_switch = (
            test2["knots"]
            .filter(
                (pl.col("switch_lead") >= 0)
                & (pl.col("series") == "mean")
                & (pl.col("space") == pl.col("group").replace_strict(GATED_SPACE))
            )
            .group_by("group", "method", "switch_lead")
            .agg(
                S1=(pl.col("change") - pl.col("neighbour_change")).sum() / pl.col("n").sum(),
                S2=(pl.col("corner") - pl.col("neighbour_corner")).sum() / pl.col("n").sum(),
                n=pl.col("n").sum(),
            )
        )
        print("Test 2: S1 and S2 of the ensemble mean by exact lead across the switch at 144 h")
        print(at_switch.sort("group", "method", "switch_lead"))
        first_step = (
            test2["knots"]
            .filter(
                (pl.col("band") == "0-12")
                & (pl.col("series") == "mean")
                & (pl.col("space") == pl.col("group").replace_strict(GATED_SPACE))
            )
            .group_by("group", "method")
            .agg(
                S1=(pl.col("change") - pl.col("neighbour_change")).sum() / pl.col("n").sum(),
                S2=(pl.col("corner") - pl.col("neighbour_corner")).sum() / pl.col("n").sum(),
                n=pl.col("n").sum(),
            )
        )
        print("Test 2: S1 and S2 of the ensemble mean in the 0 to 12 h band (the first step)")
        print(first_step.sort("group", "method"))
    print("Conflicts with Test 2:", conflicts)
    shortwave_refuted = not bool(gate_table.filter(pl.col("group") == "shortwave")["passes"].any())
    for group in truths.GROUPS:
        chosen_here = recipes[group] or PRODUCTION[group]
        gates_here = g1_of.get((group, chosen_here), {})
        # The plan's specific rule governs: when the verdict is refuted, step 2 gets no recommended
        # shortwave recipe and production's shortwave method stays.
        label = f"Recipe, {group}: {chosen_here}"
        if group == "shortwave" and shortwave_refuted:
            label = (
                f"Recipe, shortwave: best-ranked fallback {chosen_here}, for the maintainer's "
                f"decision; production's shortwave method ({PRODUCTION[group]}) stays"
            )
        print(
            f"{label} ({basis[group]}); G1 by Test 1: "
            f"{gates_here.get('G1_Test 1')}, by Test 2: {gates_here.get('G1_Test 2')}, decided "
            f"by {gates_here.get('decided_by')}; Test 2 G2 conflict: {conflicts[group]}"
        )

    # Verdict mapping, first match.
    shortwave_passes = bool(gate_table.filter(pl.col("group") == "shortwave")["passes"].any())
    all_pass = all(basis[g] == "passes all four gates" for g in truths.GROUPS)
    if look_ahead_failed:
        verdict = "invalid"
    elif not shortwave_passes:
        verdict = "refuted"
    elif all_pass and not any(conflicts.values()):
        verdict = "supported"
    else:
        verdict = "partly supported"
    print(f"Verdict: {verdict}")
    if timing is not None:
        best_shift = (
            timing.filter((pl.col("variant") == "all") & is_primary)
            .group_by("group", "truth", "regime", "method", "shift_minutes")
            .agg(mae=pl.col("sum_abs").sum() / pl.col("n").sum())
            .sort("mae")
            .group_by("group", "truth", "regime", "method", maintain_order=True)
            .first()
            .with_columns(lateness_minutes=-pl.col("shift_minutes"))
        )
        print("Timing: the best shift applied to the rebuilt series; lateness is its negative")
        print(best_shift.sort("group", "method", "truth", "regime"))
    report_post_hoc(errors=errors, test2=test2)
    (out / "report.json").write_text(
        json.dumps(
            {
                "code_stamp": stamp,
                "smoke": smoke,
                "min_knots": min_knots,
                "verdict": verdict,
                "recipes": recipes,
                "recipe_basis": basis,
                "conflicts": conflicts,
                "gates": gate_table.to_dicts(),
                "contrasts": contrast_table.to_dicts(),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
