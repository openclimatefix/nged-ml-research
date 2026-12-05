"""Experiment 758: print every number the write-up quotes, from the tables of `e00758_run`.

Run after `e00758_run`; the output is saved as `report.txt` beside the tables.
"""

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT = ML_EXPERIMENTS_DATA_DIR / "00758-gsp-level-steps-across-connected-substations-part-1"


def show(title: str, frame: pl.DataFrame) -> None:
    """Print a titled table in full."""
    print(f"\n## {title}")
    with pl.Config(tbl_rows=60, tbl_cols=40, tbl_width_chars=260, fmt_str_lengths=30):
        print(frame)


def null_summary(
    *, null: pl.DataFrame, real: dict[str, int], pairs: dict[str, str]
) -> pl.DataFrame:
    """Compare each real count with its circular-shift null.

    Args:
        null: One row per shift, one column per count.
        real: Real counts by column.
        pairs: Column mapped to the denominator column.

    Returns:
        The real count, the denominator, the null mean, its 2.5% and 97.5% quantiles, and the share
        of shifts with a count at least as large as the real one.
    """
    rows = []
    for col, den in pairs.items():
        v = null[col].to_numpy()
        rows.append(
            {
                "count": col,
                "real": real[col],
                "of": real[den],
                "null_mean": float(v.mean()),
                "null_q025": float(np.quantile(v, 0.025)),
                "null_q975": float(np.quantile(v, 0.975)),
                "share_of_shifts_at_least_real": float((v >= real[col]).mean()),
            }
        )
    return pl.DataFrame(rows)


def main() -> None:
    """Print the tables."""
    ta = pl.read_csv(OUT / "tier_a_steps.csv", try_parse_dates=True)
    tb = pl.read_csv(OUT / "tier_b_steps.csv", try_parse_dates=True)
    cl = pl.read_csv(OUT / "tier_a_classes.csv", try_parse_dates=True)
    show("Thresholds", pl.read_csv(OUT / "thresholds.csv"))
    show("Wrangle sign check", pl.read_csv(OUT / "wrangle_sign_check.csv"))
    show(
        "Tier A: every candidate step at the GSPs",
        ta.select(
            "label",
            "day",
            "size",
            "pct_capacity",
            "after_cutoff",
            "reverted",
            "unverified",
            "persistence",
            "size_night",
            "size_midday",
            "bsp_data",
            "bsp_peak",
            "bsp_steps",
            "n_primaries_step",
            "n_mva_primaries_step",
            "mirror_data",
            "mirror_size",
            "mirror",
        ),
    )
    elig = ta.filter(pl.col("large") & ~pl.col("reverted") & pl.col("bsp_data"))
    print(
        "\nTier A: large, not-reverted steps with BSP data:",
        elig.height,
        "; BSP steps within 3 days:",
        int(elig["bsp_steps"].sum()),
        "; BSP steps within 14 days:",
        int(elig["bsp_steps_radius14"].sum()),
        "; of which unverified persistence:",
        int(elig["unverified"].sum()),
    )
    print(
        "Tier A: candidates with BSP data (reverted included):",
        ta.filter(pl.col("bsp_data")).height,
        "; without BSP data:",
        ta.filter(~pl.col("bsp_data")).height,
    )
    show("Tier A: classes (class = the plan's rules as written; the other column is post hoc)", cl)
    show(
        "Tier A: class counts, the plan's rules as written",
        cl.group_by("class").len().sort("class"),
    )
    show(
        "Tier A: class counts without the log cue (post hoc)",
        cl.group_by("class_without_log_cue_posthoc").len().sort("class_without_log_cue_posthoc"),
    )
    show(
        "Tier A: steps before and after 2026-07-01",
        ta.group_by("after_cutoff", "reverted").len().sort("after_cutoff", "reverted"),
    )
    show("Tier A: accounting (MW, import positive)", pl.read_csv(OUT / "tier_a_accounting.csv"))
    real_b = pl.read_csv(OUT / "real_tier_b_counts.csv").row(0, named=True)
    show("Tier A: sensitivity of the step count", pl.read_csv(OUT / "tier_a_sensitivity.csv"))
    real_a = pl.read_csv(OUT / "real_tier_a_counts.csv").row(0, named=True)
    show(
        "Tier A: real match counts against the circular-shift null",
        null_summary(
            null=pl.read_csv(OUT / "null_tier_a.csv"),
            real=real_a,
            pairs={"bsp": "n_bsp", "primary_any": "n_bsp", "mirror": "n_mirror"},
        ),
    )
    print(
        "\nTier B: BSP steps at whose date at least one MW Primary below the OTHER BSP steps the "
        f"same way: {real_b['other_bsp_primaries']} of {real_b['n']} "
        f"(own BSP: {real_b['primary_any']})"
    )
    show("Tier B: every large BSP step", tb.drop("persistence", "threshold"))
    show(
        "Tier B: real match counts against the circular-shift null",
        null_summary(
            null=pl.read_csv(OUT / "null_tier_b.csv"),
            real=real_b,
            pairs={"gsp_z2": "n", "primary_any": "n", "mirror_bsp": "n"},
        ),
    )
    show(
        "Tier B: how many Primaries carry how much of a BSP step",
        tb.select(
            "label",
            "day",
            "size",
            "n_primaries_same",
            "n_primaries_opposite",
            "primary_top1_pct",
            "primary_top3_pct",
            "primary_sum_pct",
        ),
    )
    show(
        "Tier B: summary of the share carried by the same-direction MW Primaries",
        tb.select(
            pl.col("primary_sum_pct").median().alias("median_sum_pct"),
            pl.col("primary_sum_pct").quantile(0.25).alias("q25_sum_pct"),
            pl.col("primary_sum_pct").quantile(0.75).alias("q75_sum_pct"),
            pl.col("n_primaries_same").median().alias("median_n_primaries"),
            (pl.col("n_primaries_opposite") > 0).sum().alias("steps_with_an_opposite_primary"),
            pl.len().alias("steps"),
        ),
    )
    log = pl.read_csv(OUT / "log_rows_random_dates.csv")
    show(
        "Confirmed switching-log rows within 3 days of a random date, below each GSP",
        log.group_by("gsp").agg(
            pl.col("log_rows").mean().alias("mean_rows"),
            (pl.col("log_rows") > 0).mean().alias("share_with_any"),
            pl.len().alias("dates"),
        ),
    )


if __name__ == "__main__":
    main()
