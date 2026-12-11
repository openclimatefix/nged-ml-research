"""Score the idle rules on experiment 444's pseudo-labels and on rule-based checks (A2 and A5).

Experiment 444 scored four candidate rules on pseudo-labels: recall on injected idle blocks, and
false-drop rates on three sets of genuine or synthetic low output. This script reads experiment
444's stored tables (`gate.parquet` and `oof_flags_private.parquet`) and gives, for the rules that
experiment 784 compares, the scores that the plan names and three rule-based checks that need no
labels: the flag rate by ERA5 wind bin, the agreement of each pair of rules, and the flag rate of
each rule on the rows that 444 defines as clearly generating.

The rules are R0 (experiment 210's wind-speed rule, as 444 ported it: threshold and idle band
fitted on the opposite-parity years, cut-in speed from experiment 210's fit on all years), D1 and
D4 (texture rules), D3 (the power-curve residual rule), and D1 with D3 together.
Nothing is fitted here, and no pseudo-label can show whether a flag at moderate wind is a
whole-farm outage or an error in the ERA5 wind.

    uv run --no-sync python ml-experiments/00784-*/e00784_pseudo.py
"""

import sys
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training"
)
SOURCE_DIR: Final = ML_EXPERIMENTS_DATA_DIR / "00444-wind-idle-detectors-label-free-bake-off"
GATE_RULES: Final[tuple[str, ...]] = ("R0", "D1", "D4", "D1&D3")
FLAG_RULES: Final[tuple[str, ...]] = ("R0", "D1", "D4", "D3")
WIND_BINS: Final[tuple[float, ...]] = (2.0, 4.0, 6.0, 8.0, 10.0, 15.0)
WIND_BIN_LABELS: Final[tuple[str, ...]] = (
    "a: up to 2 m/s",
    "b: 2 to 4",
    "c: 4 to 6",
    "d: 6 to 8",
    "e: 8 to 10",
    "f: 10 to 15",
    "g: above 15",
)


def pseudo_label_table() -> pl.DataFrame:
    """Return recall and false-drop rates of the compared rules, from experiment 444's gate table.

    Returns:
        One row per farm and rule.
    """
    return (
        pl.read_parquet(SOURCE_DIR / "gate.parquet")
        .filter(pl.col("cand").is_in(GATE_RULES))
        .select(
            "site",
            "cand",
            "recall",
            "recall_lo",
            "recall_hi",
            "fd_SG",
            "fd_SGm",
            "fd_G0s",
            "flag_rate_clear",
        )
        .sort("site", "cand")
    )


def flag_rate_by_wind() -> pl.DataFrame:
    """Return each rule's share of half-hours flagged, by ERA5 wind bin.

    The bins are 2 m/s wide up to 10 m/s, then 10 to 15 m/s and above 15 m/s.

    Returns:
        One row per rule and wind bin, pooled over the three farms.
    """
    flags = pl.read_parquet(SOURCE_DIR / "oof_flags_private.parquet").with_columns(
        wind_bin=pl.col("wind").bin_intervals(
            list(WIND_BINS), labels=list(WIND_BIN_LABELS), right_closed=True
        )
    )
    return (
        flags.group_by("wind_bin")
        .agg(
            pl.len().alias("n"),
            *[pl.col(rule).mean().alias(f"flag_rate_{rule}") for rule in FLAG_RULES],
        )
        .sort("wind_bin")
    )


def mean_of(series: pl.Series) -> float:
    """Return the mean of a boolean series as a float.

    Args:
        series: The flags.

    Returns:
        The share of true values.
    """
    return float(series.cast(pl.Float64).to_numpy().mean())


def pair_agreement() -> pl.DataFrame:
    """Return Cohen's kappa of each pair of rules over every half-hour, pooled over the farms.

    Returns:
        One row per pair of rules.
    """
    flags = pl.read_parquet(SOURCE_DIR / "oof_flags_private.parquet")
    rows = []
    for i, first in enumerate(FLAG_RULES):
        for second in FLAG_RULES[i + 1 :]:
            a, b = flags[first], flags[second]
            observed = mean_of(a == b)
            pa, pb = mean_of(a), mean_of(b)
            expected = pa * pb + (1 - pa) * (1 - pb)
            rows.append(
                {
                    "rule_a": first,
                    "rule_b": second,
                    "kappa": (observed - expected) / (1 - expected),
                    "share_both": mean_of(a & b),
                }
            )
    return pl.DataFrame(rows)


def main() -> int:
    """Print and store the three tables.

    Returns:
        The process exit code.
    """
    out = EXPERIMENT_DIR / "pseudo"
    out.mkdir(parents=True, exist_ok=True)
    with pl.Config(tbl_rows=40, tbl_width_chars=220, tbl_cols=14):
        for name, table in (
            ("pseudo_label_scores", pseudo_label_table()),
            ("flag_rate_by_wind", flag_rate_by_wind()),
            ("pair_agreement", pair_agreement()),
        ):
            table.write_parquet(out / f"{name}.parquet")
            print(name)
            print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
