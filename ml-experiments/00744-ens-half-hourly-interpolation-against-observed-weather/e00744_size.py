"""Size Test 2 of experiment 744 from the smoke test's per-run statistics.

The rule is the plan's "Sizing Test 2 from the smoke test" section. For each gated smoothness
statistic, the runs needed are the fewest for which 3.20 between-run standard errors are at most a
quarter of the gate's allowance; for each short-lead error contrast, the fewest for which 3.20
standard errors of the paired difference are at most 0.5% of production's mean absolute error.

The smoke test has no Test 1 truth at the same points and months, so each statistic is read in the
variable's own unit, before the division by the truth's change. The division is by a quantity
common to every method at a point, month, and hour, so the ratio of a method's standard error to
the gate's allowance is the same either way when the months are pooled.

A knot hour whose allowance is below `ALLOWANCE_FLOOR` of the largest allowance in its group,
regime, and series is reported but does not set the size: at such an hour (shortwave at night,
mostly) the reference itself barely changes across the knot, and the gate cannot fail by more than
the floor.

    python e00744_size.py [--smoke]
"""

import argparse
import math
from datetime import date
from typing import Final

import e00744_common as common
import polars as pl

Z: Final[float] = 3.20
"""Two-sided normal quantile at the plan's Bonferroni level of 99.861%."""
SHARE_OF_ALLOWANCE: Final[float] = 0.25
ERROR_SHARE: Final[float] = 0.005
S1_SHARE: Final[float] = 0.10
S2_SHARE: Final[float] = 0.25
ALLOWANCE_FLOOR: Final[float] = 0.05
BLOCK_RUNS: Final[int] = 4
MIN_RUNS: Final[int] = 26
FIRST_RUN: Final[date] = date(2024, 4, 2)
LAST_RUN: Final[date] = date(2026, 7, 21)
"""The last weekly run whose short-lead bands (to 198 h) end before ERA5's last hour on disk,
2026-07-31 23:00 UTC."""
AVAILABLE_RUNS: Final[int] = (LAST_RUN - FIRST_RUN).days // 7 + 1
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
"""The planned contrasts' candidates, each against `PRODUCTION`; SW-L, LW-L, and PR-L are
descriptive rows."""


def runs_needed(*, sd: float, margin: float) -> float:
    """Return the fewest runs for which `Z` standard errors are at most `margin`."""
    if margin <= 0.0:
        return math.inf
    return math.ceil((Z * sd / margin) ** 2)


def smoothness(knots: pl.DataFrame) -> pl.DataFrame:
    """Return the runs each gated S1 and S2 statistic needs, per knot hour."""
    keys = ["group", "regime", "series", "knot_kind", "clock"]
    per_run = knots.group_by([*keys, "method", "run"]).agg(
        s1=(pl.col("change") - pl.col("neighbour_change")).sum() / pl.col("n").sum(),
        s2=(pl.col("corner") - pl.col("neighbour_corner")).sum() / pl.col("n").sum(),
    )
    pooled = knots.group_by([*keys, "method"]).agg(
        s1_all=(pl.col("change") - pl.col("neighbour_change")).sum() / pl.col("n").sum(),
        s2_all=(pl.col("corner") - pl.col("neighbour_corner")).sum() / pl.col("n").sum(),
    )
    hold = pooled.filter(pl.col("method") == "hold").select(
        *keys, allowance_s1=S1_SHARE * pl.col("s1_all")
    )
    linear = pooled.join(
        pl.DataFrame({"group": list(LINEAR), "method": list(LINEAR.values())}),
        on=["group", "method"],
    ).select(*keys, allowance_s2=S2_SHARE * pl.col("s2_all"))
    spread = per_run.group_by([*keys, "method"]).agg(
        runs=pl.len(), sd_s1=pl.col("s1").std(), sd_s2=pl.col("s2").std()
    )
    out = spread.join(hold, on=keys).join(linear, on=keys).join(pooled, on=[*keys, "method"])
    largest = ["group", "regime", "series"]
    out = out.with_columns(
        floor_s1=pl.col("allowance_s1").max().over(largest) * ALLOWANCE_FLOOR,
        floor_s2=pl.col("allowance_s2").max().over(largest) * ALLOWANCE_FLOOR,
    )
    rows = []
    for row in out.iter_rows(named=True):
        linear_method = LINEAR[row["group"]]
        for name, gated in (
            ("S1", row["method"] != "hold"),
            ("S2", row["method"] not in ("hold", linear_method)),
        ):
            if not gated:
                continue
            key = name.lower()
            allowance = row[f"allowance_{key}"]
            rows.append(
                {
                    **{k: row[k] for k in keys},
                    "method": row["method"],
                    "statistic": name,
                    "allowance": allowance,
                    "excess": row[f"{key}_all"],
                    "sd": row[f"sd_{key}"],
                    "above_floor": allowance >= row[f"floor_{key}"] and allowance > 0.0,
                    "needed": runs_needed(
                        sd=row[f"sd_{key}"], margin=SHARE_OF_ALLOWANCE * allowance
                    ),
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
    for group, candidates in CANDIDATES.items():
        production = PRODUCTION[group]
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
    gated = gates.filter(pl.col("above_floor"))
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
    below = gates.filter(~pl.col("above_floor"))
    print(f"knot hours below the allowance floor (not sizing): {below.height} of {gates.height}")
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
