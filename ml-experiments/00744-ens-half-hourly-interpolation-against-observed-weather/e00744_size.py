"""Size Test 2 of experiment 744 from the smoke test's per-run statistics.

The rule is the plan's "Sizing Test 2 from the smoke test" section. For each gated smoothness
statistic, the runs needed are the fewest for which 3.27 between-run standard errors are at most a
quarter of the gate's allowance; for each short-lead error contrast, the fewest for which 3.27
standard errors of the paired difference are at most 0.5% of production's mean absolute error.

Each statistic follows the amended G1 rule in `e00744_report.py`: a method's mean excess per knot,
in the variable's own unit, at each knot hour of the method's own joins and of production's joins;
the allowance is the reference's mean excess per knot pooled over the reference's own knot set
(the hold's window edges for S1, the linear reference's joins for S2), per group, regime, and
series. The sizing skips the hold's S1 and the linear reference's S2, which fail by construction.

    python e00744_size.py [--smoke]
"""

import argparse
import math
from datetime import date
from typing import Final

import e00744_common as common
import e00744_report as report
import polars as pl
from scipy.stats import norm

Z: Final[float] = float(norm.ppf(1.0 - (1.0 - report.LEVEL / 100.0) / 2.0))
"""Two-sided normal quantile at the plan's Bonferroni level (99.891% over 46 contrasts: 3.27)."""
SHARE_OF_ALLOWANCE: Final[float] = 0.25
ERROR_SHARE: Final[float] = 0.005
BLOCK_RUNS: Final[int] = 4
MIN_RUNS: Final[int] = 26
FIRST_RUN: Final[date] = date(2024, 4, 2)
LAST_RUN: Final[date] = date(2026, 7, 21)
"""The last weekly run whose short-lead bands (to 198 h) end before ERA5's last hour on disk,
2026-07-31 23:00 UTC."""
AVAILABLE_RUNS: Final[int] = (LAST_RUN - FIRST_RUN).days // 7 + 1


def runs_needed(*, sd: float, margin: float) -> float:
    """Return the fewest runs for which `Z` standard errors are at most `margin`."""
    if margin <= 0.0:
        return math.inf
    return float(math.ceil((Z * sd / margin) ** 2))


def smoothness(knots: pl.DataFrame) -> pl.DataFrame:
    """Return the runs each gated S1 and S2 statistic needs, per gated knot hour."""
    keys = ["group", "regime", "series", "space"]
    hour = [*keys, "knot_kind", "clock"]
    terms = {
        "S1": pl.col("change") - pl.col("neighbour_change"),
        "S2": pl.col("corner") - pl.col("neighbour_corner"),
    }
    per_run = knots.group_by([*hour, "method", "run"]).agg(
        *[(term.sum() / pl.col("n").sum()).alias(name) for name, term in terms.items()]
    )
    pooled = knots.group_by([*hour, "method"]).agg(
        *[term.sum().alias(f"{name}_sum") for name, term in terms.items()],
        n=pl.col("n").sum(),
    )
    rows = []
    for key_values, frame in pooled.group_by(keys, maintain_order=True):
        key = dict(zip(keys, key_values, strict=True))
        group = str(key["group"])
        allowance = {}
        for name, reference, share in (
            ("S1", "hold", report.S1_SHARE),
            ("S2", report.LINEAR[group], report.S2_SHARE),
        ):
            own = frame.filter(
                (pl.col("method") == reference)
                & pl.col("knot_kind").is_in(list(report.JOINS[reference]))
            )
            allowance[name] = share * float(own[f"{name}_sum"].sum()) / float(own["n"].sum())
        spread = per_run.filter(
            (pl.col("group") == key["group"])
            & (pl.col("regime") == key["regime"])
            & (pl.col("series") == key["series"])
            & (pl.col("space") == key["space"])
        )
        for row in frame.iter_rows(named=True):
            method = row["method"]
            if key["space"] != report.gated_space(group) or row["knot_kind"] not in (
                report.gated_kinds(group=group, method=method)
            ):
                continue
            here = spread.filter(
                (pl.col("method") == method)
                & (pl.col("knot_kind") == row["knot_kind"])
                & (pl.col("clock") == row["clock"])
            )
            for name in ("S1", "S2"):
                reference = "hold" if name == "S1" else report.LINEAR[group]
                if method in {"hold", reference}:
                    continue
                sd = float(here[name].std())  # ty: ignore[invalid-argument-type]
                rows.append(
                    {
                        **key,
                        "knot_kind": row["knot_kind"],
                        "clock": row["clock"],
                        "method": method,
                        "statistic": name,
                        "allowance": allowance[name],
                        "excess": row[f"{name}_sum"] / row["n"],
                        "sd": sd,
                        "needed": runs_needed(sd=sd, margin=SHARE_OF_ALLOWANCE * allowance[name]),
                    }
                )
    return pl.DataFrame(rows)


def contrasts(errors: pl.DataFrame) -> pl.DataFrame:
    """Return the runs each short-lead error contrast needs."""
    short = errors.filter(pl.col("short") != "")
    per_run = short.group_by("group", "truth", "short", "method", "run").agg(
        sum_abs=pl.col("sum_abs").sum(), n=pl.col("n").sum()
    )
    rows = []
    for group, candidates in report.CANDIDATES.items():
        production = report.PRODUCTION[group]
        base = per_run.filter((pl.col("group") == group) & (pl.col("method") == production))
        for candidate in candidates:
            other = per_run.filter((pl.col("group") == group) & (pl.col("method") == candidate))
            paired = base.join(other, on=["truth", "short", "run"], suffix="_c")
            for (truth, band), frame in paired.group_by("truth", "short"):
                difference = (frame["sum_abs_c"] - frame["sum_abs"]) / frame["n"]
                mae = frame.select(pl.col("sum_abs").sum() / pl.col("n").sum()).item()
                sd = float(difference.std())  # ty: ignore[invalid-argument-type]
                rows.append(
                    {
                        "group": group,
                        "candidate": candidate,
                        "truth": truth,
                        "band": band,
                        "runs": frame.height,
                        "production_mae": mae,
                        "difference": float(difference.mean()),  # ty: ignore[invalid-argument-type]
                        "sd": sd,
                        "needed": runs_needed(sd=sd, margin=ERROR_SHARE * mae),
                    }
                )
    return pl.DataFrame(rows)


def main() -> None:
    """Print the sizing tables and the run count the rule sets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folder = common.scratch_or_data(smoke=args.smoke) / "test2"
    knots = pl.read_parquet(folder / "run=*" / "knots.parquet")
    errors = pl.read_parquet(folder / "run=*" / "errors.parquet")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_cols(20)
    gates = smoothness(knots)
    no_allowance = gates.filter(pl.col("allowance") <= 0.0)
    print(
        f"gated statistics with no positive allowance (cannot size): {no_allowance.height} "
        f"of {gates.height}"
    )
    print(no_allowance.group_by("group", "statistic", "series", "regime").len())
    gated = gates.filter(pl.col("allowance") > 0.0)
    worst = (
        gated.sort("needed", descending=True)
        .group_by("group", "statistic", "series", maintain_order=True)
        .first()
        .sort("needed", descending=True)
    )
    print("smoothness: the knot hour needing most runs, per group, statistic, and series")
    print(
        worst.select(
            "group",
            "statistic",
            "series",
            "regime",
            "knot_kind",
            "clock",
            "method",
            "excess",
            "allowance",
            "sd",
            "needed",
        )
    )
    errors_table = contrasts(errors)
    print("short-lead error contrasts")
    print(errors_table.sort("needed", descending=True))
    largest = max(float(worst["needed"].max()), float(errors_table["needed"].max()))  # ty: ignore[invalid-argument-type]
    by_kind = {
        "smoothness, mean": worst.filter(pl.col("series") == "mean")["needed"].max(),
        "smoothness, sd": worst.filter(pl.col("series") == "sd")["needed"].max(),
        "smoothness, member0": worst.filter(pl.col("series") == "member0")["needed"].max(),
        "error contrasts": errors_table["needed"].max(),
    }
    for name, value in by_kind.items():
        print(f"largest runs needed, {name}: {value}")
    wanted = (
        BLOCK_RUNS * math.ceil(max(MIN_RUNS, largest) / BLOCK_RUNS)
        if math.isfinite(largest)
        else largest
    )
    runs = min(wanted, AVAILABLE_RUNS)
    print(
        f"runs the rule asks for: {wanted}; weekly runs available to {LAST_RUN}: {AVAILABLE_RUNS}"
    )
    print(f"Test 2 runs by the rule: {runs}")
    margin = Z / math.sqrt(runs)
    resolved = gated.with_columns(
        resolved=(pl.col("excess") - pl.col("allowance")).abs() > margin * pl.col("sd")
    )
    print(
        f"gated smoothness statistics whose pass or fail is resolved at {runs} runs "
        f"(|excess - allowance| > {Z} standard errors): "
        f"{resolved['resolved'].sum()} of {resolved.height}"
    )
    print(
        resolved.group_by("group", "statistic")
        .agg(resolved=pl.col("resolved").sum(), gated=pl.len())
        .sort("group", "statistic")
    )
    contrast = errors_table.with_columns(
        half_width_share=margin * pl.col("sd") / pl.col("production_mae")
    )
    print(
        f"short-lead contrasts: interval half-width as a share of production's error, {runs} runs"
    )
    print(
        contrast.select("group", "candidate", "band", "half_width_share").sort("half_width_share")
    )


if __name__ == "__main__":
    main()
