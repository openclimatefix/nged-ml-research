"""Experiment 771: the contrast arithmetic and the pre-registered verdict (pure NumPy).

Everything works on per-origin-month block sums from `e00771_score.py`. The counted interval of a
contrast is the point estimate plus or minus `Z_COUNTED` times the square root of the sum of two
variances: the month-block bootstrap variance of the per-row contrast of the seed-averaged
forecasts, and the delete-one-seed jackknife variance. The arms share no fitted stage, so the seeds
are not paired and each arm's jackknife variance is added (`independent`). A Student t interval on
`blocks - 1` degrees of freedom is returned beside it as a sensitivity reading and decides nothing.

The module imports nothing from experiment 740's closure. The bootstrap is experiment 751's
(whole month blocks of per-row sums, 20,000 resamples), because `studies.bootstrap` resamples rows
of one loss frame and cannot add the independent seed jackknife of two arms that share no stage.
"""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

import e00751_stats as s751  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from scipy import stats

ArmBlocks = s751.ArmBlocks
jackknife_variance = s751.jackknife_variance
bootstrap_variance = s751.bootstrap_variance

N_CONTRASTS: Final[int] = 4
FAMILY_ALPHA: Final[float] = 0.05
Z_COUNTED: Final[float] = float(stats.norm.ppf(1 - FAMILY_ALPHA / N_CONTRASTS / 2))
PORT_THRESHOLD: Final[float] = -0.10
"""A point estimate at or below this many points of CRPS is large enough to port."""
SERIES_28: Final[int] = 28
SERIES_27: Final[int] = 27

Verdict = Literal["supported", "refuted", "partly supported", "small gain", "inconclusive"]


def arm_blocks(
    *, blocks: pl.DataFrame, arm: str, series: int, seeds: list[int], folds: tuple[str, ...]
) -> ArmBlocks:
    """Return one arm's per-month sums of the CRPS for one series, from the scorer's block table.

    Args:
        blocks: The scorer's `blocks/*.parquet` tables stacked.
        arm: The arm.
        series: The series (`time_series_id`).
        seeds: The seeds, in the order of the rows of `leave_out` and `single`.
        folds: The folds the blocks must be, exactly (the 20 development folds).

    Returns:
        The arm's `ArmBlocks`, with one block per fold month.

    Raises:
        ValueError: If the blocks are not exactly `folds`, or a month lacks a variant.
    """
    base = blocks.filter(pl.col("arm") == arm, pl.col("time_series_id") == series)
    per = base.group_by("month", "variant").agg(
        pl.col("n").sum().alias("n"), pl.col("crps_sum").sum().alias("crps")
    )
    months = sorted(per["month"].unique().to_list())
    if months != sorted(folds):
        msg = f"arm {arm} series {series}: blocks {months} are not the folds {sorted(folds)}"
        raise ValueError(msg)

    def column(variant: str) -> np.ndarray:
        frame = per.filter(pl.col("variant") == variant).sort("month")
        if frame["month"].to_list() != months:
            msg = f"arm {arm} series {series}: variant {variant} lacks months"
            raise ValueError(msg)
        return frame["crps"].to_numpy()

    counts = per.filter(pl.col("variant") == "avg").sort("month")["n"].to_numpy().astype(np.float64)
    return ArmBlocks(
        months=months, counts=counts, full=column("avg"),
        leave_out=np.stack([column(f"loo_{s}") for s in seeds]),
        single=np.stack([column(f"seed_{s}") for s in seeds]),
        seeds=list(seeds),
    )  # fmt: skip


def contrast(
    *, a: ArmBlocks, b: ArmBlocks, resamples: int = 20_000, z: float = Z_COUNTED
) -> dict[str, Any]:
    """Return the CRPS of arm `a` minus the CRPS of arm `b`, with the counted and the t interval.

    Args:
        a: The first arm's blocks.
        b: The second arm's blocks.
        resamples: The number of month-block bootstrap resamples.
        z: The normal quantile of the counted interval.

    Returns:
        The point estimate, the variances, both intervals, and the per-block differences.

    Raises:
        ValueError: If the arms hold different blocks, rows, or seeds.
    """
    if a.months != b.months or not np.array_equal(a.counts, b.counts) or a.seeds != b.seeds:
        msg = "the two arms hold different blocks, rows, or seeds"
        raise ValueError(msg)
    total = a.rows
    point = float((a.full - b.full).sum() / total)
    boot = bootstrap_variance(values=a.full - b.full, counts=a.counts, resamples=resamples)
    seed = jackknife_variance(thetas=a.leave_out.sum(axis=1) / total) + jackknife_variance(
        thetas=b.leave_out.sum(axis=1) / total
    )
    spread = math.sqrt(boot["variance"] + seed)
    t = float(stats.t.ppf(1 - FAMILY_ALPHA / N_CONTRASTS / 2, df=len(a.counts) - 1))
    return {
        "point": point, "variance_bootstrap": boot["variance"], "variance_seed": seed,
        "z": z, "half_width": z * spread, "lower": point - z * spread, "upper": point + z * spread,
        "t": t, "t_lower": point - t * spread, "t_upper": point + t * spread,
        "bootstrap_lower_95": boot["lower_95"], "bootstrap_upper_95": boot["upper_95"],
        "n_blocks": len(a.counts), "rows": int(total),
        "per_block": ((a.full - b.full) / a.counts).tolist(), "months": a.months,
    }  # fmt: skip


def counted_contrasts(
    *, blocks: pl.DataFrame, seeds: list[int], folds: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """Return C1 to C4: PA minus O2 and PN minus O2, at series 28 and at series 27."""
    plan = {
        "C1": ("PA", SERIES_28), "C2": ("PA", SERIES_27),
        "C3": ("PN", SERIES_28), "C4": ("PN", SERIES_27),
    }  # fmt: skip
    out = {}
    for name, (arm, series) in plan.items():
        a = arm_blocks(blocks=blocks, arm=arm, series=series, seeds=seeds, folds=folds)
        b = arm_blocks(blocks=blocks, arm="O2", series=series, seeds=seeds, folds=folds)
        out[name] = contrast(a=a, b=b)
    return out


STOP_RULES: Final[tuple[str, ...]] = (
    "hidden_power_gate_passed", "origin_test_passed", "climatology_stop_clear",
)  # fmt: skip
"""The checks that must all hold before a verdict is issued."""


class StopRuleError(RuntimeError):
    """A stop rule did not hold or was not reported, so no verdict may be issued."""


def verdict(
    *, c1: dict[str, Any], c2: dict[str, Any], stops: Mapping[str, bool | np.bool_]
) -> Verdict:
    """Return the verdict, read in the order of the plan's decision rule.

    Supported: C1 and C2 both have upper bounds below 0 and points at or below `PORT_THRESHOLD`.
    Refuted: C1 or C2 has a lower bound above 0. Partly supported: one of C1 and C2 meets the
    supported condition and the other has an interval containing 0. Small gain: C1 and C2 have
    upper bounds below 0 and a point above `PORT_THRESHOLD`. Otherwise inconclusive.

    Args:
        c1: The contrast C1 (PA minus O2 at series 28), as `contrast` returns it.
        c2: The contrast C2 (PA minus O2 at series 27).
        stops: Whether each rule of `STOP_RULES` holds.

    Returns:
        The verdict.

    Raises:
        ValueError: If the point or a bound of C1 or C2 is not finite.
        StopRuleError: If a rule of `STOP_RULES` is missing from `stops` or is not true: the
            hidden-power gate, the origin-time test, or the climatology stop (an arm worse than
            climatology) leaves the experiment without a verdict.
    """
    for contrast_ in (c1, c2):
        if not all(np.isfinite(contrast_[key]) for key in ("point", "lower", "upper")):
            msg = f"no verdict: a counted contrast has a non-finite point or bound: {contrast_}"
            raise ValueError(msg)
    failed = [
        rule
        for rule in STOP_RULES
        if not isinstance(stops.get(rule), bool | np.bool_) or not stops[rule]
    ]
    if failed:
        msg = f"no verdict: stop rules not met or not reported: {failed}"
        raise StopRuleError(msg)

    def meets(c: dict[str, Any]) -> bool:
        return bool(c["upper"] < 0 and c["point"] <= PORT_THRESHOLD)

    def contains_zero(c: dict[str, Any]) -> bool:
        return bool(c["lower"] <= 0 <= c["upper"])

    if meets(c1) and meets(c2):
        return "supported"
    if c1["lower"] > 0 or c2["lower"] > 0:
        return "refuted"
    if (meets(c1) and contains_zero(c2)) or (meets(c2) and contains_zero(c1)):
        return "partly supported"
    if c1["upper"] < 0 and c2["upper"] < 0:
        return "small gain"
    return "inconclusive"


def dose_response(*, points: dict[str, dict[str, float]]) -> dict[str, bool]:
    """Return, per series, whether the PN point lies between the O2 and PA points.

    Args:
        points: Per series (`"28"`, `"27"`), the point CRPS differences `{"PA": ..., "PN": ...}`
            from arm O2 (that is, C1 and C3 for series 28, C2 and C4 for series 27).

    Returns:
        Per series, whether the PN point lies between zero and the PA point.
    """
    return {
        series: bool(min(0.0, p["PA"]) <= p["PN"] <= max(0.0, p["PA"]))
        for series, p in points.items()
    }


def dose_response_holds(*, points: dict[str, dict[str, float]]) -> bool:
    """Return True when "PN lies between O2 and PA" holds at both series (28 and 27)."""
    if set(points) != {"28", "27"}:
        msg = f"the dose-response check needs series 28 and 27, not {sorted(points)}"
        raise ValueError(msg)
    return all(dose_response(points=points).values())


def port_after_sealed(*, development: Verdict, sealed_points: dict[int, float]) -> bool | None:
    """Return whether a supported or small-gain verdict may be ported, or None otherwise.

    The sealed block can only veto: PA minus O2 must have a negative point at both series.
    """
    if development not in {"supported", "small gain"}:
        return None
    return bool(all(sealed_points[s] < 0 for s in (SERIES_28, SERIES_27)))


def read_blocks(*, folder: Path) -> pl.DataFrame:
    """Return every `blocks/<arm>/YYYY-MM.parquet` table of a scores folder, stacked (no `_val`)."""
    files = sorted((folder / "blocks").glob("*/????-??.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files])
