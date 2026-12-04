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
  (99.861%, 100,000 resamples of 7-day blocks with every point drawn together) must be below +1%.
- **G3, physical bounds.** No larger share of half-hours outside a hard bound than production's,
  and below 0.01%; for shortwave, the share of daylight half-hours with a clear-sky index above
  1.5 no more than 0.1 percentage points above production's. The dew point above the
  temperature is counted half-hourly in Test 2 only.
- **G4, mean keeping.** For period means, the root-mean-square window-mean error is at most 0.5%
  of the mean native window value, in every primary truth and regime.

Then each group's recipe by the plan's recipe rule, Test 2's conflict check at its short-lead
bands, and the verdict mapping. The script refuses to report unless `e00744_check.py` passed with
the current code stamp, and maps a failed look-ahead check to `invalid`.

`timing` rows hold the shift applied to the rebuilt series (positive moves it later): a method
that runs late is best at a negative shift, so its lateness is the negative of the best shift.

    ml-experiments/00744-*/e00744_run.sh 16G e00744_report.py [--smoke]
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
N_CONTRASTS: Final[int] = 36
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / N_CONTRASTS)
N_RESAMPLES: Final[int] = 100_000
G2_MARGIN: Final[float] = 0.01
G3_SHARE: Final[float] = 1e-4
G3_CSI_SLACK: Final[float] = 0.001
G4_SHARE: Final[float] = 0.005
BLOCK_DAYS: Final[int] = 7
BLOCK_RUNS: Final[int] = 4
CHECK_RECORD: Final[str] = "checks.json"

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
    "temperature": ("IN-H", "IN-A"),
    "dew_point": ("IN-H", "IN-A"),
    "wind_10m": ("IN-H", "IN-A"),
    "wind_100m": ("IN-H", "IN-A"),
    "surface_pressure": ("IN-H", "IN-A"),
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
    "SW-R": 3,
    "LW-S": 4,
    "SW-S": 4,
    "PR-M": 4,
}
"""The plan's tie order: linear, PCHIP, modified Akima, smooth rescale, mean-preserving spline.
Production's methods rank with linear, which their pieces are."""
PERIOD_GROUPS: Final[frozenset[str]] = frozenset({"shortwave", "longwave", "precipitation"})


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


def g1_rows(*, knots: pl.DataFrame, keys: list[str], has_truth: bool) -> pl.DataFrame:
    """Return each method's excess per knot over the truth's, against the reference's allowance.

    Args:
        knots: Knot sums with `keys`, `method`, `knot_kind`, `clock`, and the four terms.
        keys: The columns one allowance is pooled within (such as truth, group, regime).
        has_truth: Whether `knots` holds the truth's own rows (`method` "truth"); Test 2 does not,
            and the truth's excess is then zero.

    Returns:
        One row per key, method, statistic, and knot hour, with `excess`, `allowance`, `n`,
        `gated`, `passes`, and the reported ratio `ratio` (Test 1 only: the method's summed
        excess over the truth's summed neighbouring change at the knot hour).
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
    rows = []
    for key_values, frame in sums.group_by(keys, maintain_order=True):
        key = dict(zip(keys, key_values, strict=True))
        group = str(key["group"])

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
        for row in frame.iter_rows(named=True):
            method = row["method"]
            for statistic, column, neighbour, truth_neighbour in (
                ("S1", "d1", "e1", "t_neighbour"),
                ("S2", "d2", "e2", "t_corner"),
            ):
                # A reference is gated like every other method, so it fails its own statistic by
                # construction (its excess is the whole of what the allowance is a share of); IN-L,
                # production's method and the linear reference for the instantaneous groups,
                # therefore fails S2.
                gated = (
                    key["space"] == gated_space(group)
                    and row["knot_kind"] in gated_kinds(group=group, method=method)
                    and row["n"] >= MIN_KNOTS
                )
                ratio = None
                if row[truth_neighbour]:
                    ratio = row[neighbour] / row[truth_neighbour]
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
                        "passes": (not gated) or row[column] <= allowance[statistic],
                    }
                )
    return pl.DataFrame(rows)


def g1_verdicts(*, test1: pl.DataFrame | None, test2: pl.DataFrame | None) -> dict:
    """Return, per group and method, whether G1 passes on every gated row of both tests."""
    verdict: dict[tuple[str, str], bool] = {}
    for table in (test1, test2):
        if table is None:
            continue
        for (group, method), frame in table.group_by("group", "method"):
            ok = bool(frame.filter(pl.col("gated"))["passes"].all())
            verdict[(str(group), str(method))] = verdict.get((str(group), str(method)), True) and ok
    return verdict


def main() -> None:
    """Print every gate, contrast, recipe, and the verdict; write `report.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = common.scratch_or_data(smoke=args.smoke)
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
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_tbl_cols(30)

    errors = read_tables(folder=out, name="errors")
    knots = read_tables(folder=out, name="knots")
    windows = read_tables(folder=out, name="windows")
    bounds = read_tables(folder=out, name="bounds")
    timing = read_tables(folder=out, name="timing")
    if errors is None or knots is None or windows is None or bounds is None:
        msg = "Test 1's tables are missing"
        raise SystemExit(msg)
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
    if test2["errors"] is not None:
        stamps = test2["errors"]["code_stamp"].unique().to_list()
        if stamps != [stamp]:
            msg = f"Test 2 carries code stamps {stamps}, not {stamp}"
            raise SystemExit(msg)

    primary: dict[str, tuple[str, ...]] = {
        group: truths.primary_truths(group) for group in truths.GROUPS
    }
    is_primary = pl.struct("group", "truth").map_elements(
        lambda r: r["truth"] in primary[r["group"]], return_dtype=pl.Boolean
    )

    # G1.
    g1_test1 = g1_rows(
        knots=knots.filter((pl.col("variant") == "all") & is_primary),
        keys=["truth", "group", "regime", "space"],
        has_truth=True,
    )
    g1_test2 = None
    if test2["knots"] is not None:
        g1_test2 = g1_rows(
            knots=test2["knots"], keys=["group", "regime", "series", "space"], has_truth=False
        )
    g1 = g1_verdicts(test1=g1_test1, test2=g1_test2)
    print("G1: gated knot hours failing, per group and method (Test 1 and Test 2)")
    for table, label in ((g1_test1, "Test 1"), (g1_test2, "Test 2")):
        if table is None:
            continue
        print(
            label,
            table.filter(pl.col("gated"))
            .group_by("group", "space", "method", "statistic")
            .agg(gated=pl.len(), failing=(~pl.col("passes")).sum(), worst=pl.col("excess").max())
            .sort("group", "space", "method", "statistic"),
        )
        no_allowance = table.filter(pl.col("gated") & (pl.col("allowance") <= 0.0))
        print(
            f"{label}: gated rows whose allowance is not positive (the reference adds no excess "
            f"at its own joins; see the plan's open question): {no_allowance.height}"
        )
        if no_allowance.height:
            print(no_allowance.group_by("group", "space", "statistic", "regime").len())

    # G2 and the planned contrasts.
    test1_errors = errors.filter((pl.col("variant") == "all") & is_primary)
    contrasts = []
    for group, candidates in CANDIDATES.items():
        for truth in primary[group]:
            for regime in ("3-hourly", "6-hourly"):
                scope = test1_errors.filter(
                    (pl.col("group") == group)
                    & (pl.col("truth") == truth)
                    & (pl.col("regime") == regime)
                )
                for method in (*candidates, *sorted(DESCRIPTIVE & set(scope["method"]))):
                    interval = paired_interval(
                        errors=scope.drop("variant", "code_stamp"),
                        block=pl.col("day") // BLOCK_DAYS,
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
    contrast_table = pl.DataFrame(contrasts)
    print(f"G2: planned contrasts, {LEVEL:.3f}% intervals, share of production's error")
    print(contrast_table.sort("group", "method", "truth", "regime"))
    family = contrast_table.filter(pl.col("family")).height
    if family != N_CONTRASTS:
        print(f"WARNING: {family} contrasts in the family, the plan pre-registers {N_CONTRASTS}")

    def g2(group: str, method: str) -> bool:
        if method == PRODUCTION[group]:
            return True
        rows = contrast_table.filter((pl.col("group") == group) & (pl.col("method") == method))
        return rows.height > 0 and bool((rows["high"] < G2_MARGIN).all())

    # G3: Test 1 bounds for every bound but the dew point above the temperature, which is
    # counted half-hourly in Test 2.
    bound_sums = (
        bounds.filter((pl.col("variant") == "all") & is_primary & (pl.col("method") != "truth"))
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
    gates = [
        {
            "group": group,
            "method": method,
            "G1": g1.get((group, method), False),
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
    print("Gates")
    print(gate_table)

    def passing(group: str) -> list[str]:
        return gate_table.filter((pl.col("group") == group) & pl.col("passes"))["method"].to_list()

    def first_truth_mae(group: str, method: str) -> float:
        scope = test1_errors.filter(
            (pl.col("group") == group)
            & (pl.col("truth") == primary[group][0])
            & (pl.col("method") == method)
        )
        return float(scope["sum_abs"].sum()) / float(scope["n"].sum())

    def choose(group: str, allowed: list[str]) -> str | None:
        production = PRODUCTION[group]
        if not allowed:
            return None
        if group == "precipitation":
            g4_first = (
                g4_table.filter(pl.col("group") == group)
                .group_by("method")
                .agg(rms=pl.col("rms").mean())
            )
            ranked = g4_first.filter(pl.col("method").is_in(allowed)).sort("rms")
            return str(ranked["method"][0])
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
            (pl.col("group") == group) & (pl.col("truth") == primary[group][0])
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

    recipes: dict[str, str | None] = {}
    for group in truths.GROUPS:
        if group in ("temperature", "dew_point"):
            continue
        recipes[group] = choose(group, passing(group))
    # Temperature and dew point take one method, which must pass both groups' gates.
    shared = [m for m in passing("temperature") if m in passing("dew_point")]
    recipes["temperature"] = recipes["dew_point"] = choose("temperature", shared)

    # Test 2 confirms: conflict if the recipe is worse than production by more than 1% with
    # confidence at either short-lead band, against the group's first primary truth (ERA5 for
    # the MIDAS Open groups, which Test 2 cannot read).
    conflicts: dict[str, bool] = {}
    if test2["errors"] is not None:
        runs = sorted(test2["errors"]["run"].unique().to_list())
        block_of = pl.DataFrame({"run": runs, "block": [i // BLOCK_RUNS for i in range(len(runs))]})
        t2 = test2["errors"].filter(pl.col("variant") == "all").join(block_of, on="run")
        for group, recipe in recipes.items():
            conflicts[group] = False
            if recipe is None or recipe == PRODUCTION[group]:
                continue
            first = primary[group][0]
            truth = first if first in t2["truth"].unique().to_list() else "era5"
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
                interval = paired_interval(
                    errors=scope,
                    block=pl.col("block"),
                    method=recipe,
                    reference=PRODUCTION[group],
                )
                if interval is not None and interval.low > G2_MARGIN:
                    conflicts[group] = True
    print("Recipes:", recipes)
    print("Conflicts with Test 2:", conflicts)

    # Verdict mapping, first match.
    shortwave_passes = bool(gate_table.filter(pl.col("group") == "shortwave")["passes"].any())
    if look_ahead_failed:
        verdict = "invalid"
    elif not shortwave_passes:
        verdict = "refuted"
    elif all(r is not None for r in recipes.values()) and not any(conflicts.values()):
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
    (out / "report.json").write_text(
        json.dumps(
            {
                "code_stamp": stamp,
                "verdict": verdict,
                "recipes": recipes,
                "conflicts": conflicts,
                "gates": gate_table.to_dicts(),
                "contrasts": contrast_table.to_dicts(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
