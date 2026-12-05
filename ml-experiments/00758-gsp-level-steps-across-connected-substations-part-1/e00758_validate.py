"""Experiment 758: the data-validation checks on every series the experiment uses.

Prints, per series: the first and last valid reading, the share of half-hours present between them,
the longest gap, duplicate keys, the longest run of identical readings, and the 1st and 99th
percentiles. Generator series appear as anonymous rows `G1`, `G2`, and so on, with no identifier.
"""

import e00758_core as core
import polars as pl
from studies.power import scan_power
from studies.sources import REPO_DATA_DIR


def main() -> None:
    """Print the validation table."""
    meta = pl.read_parquet(REPO_DATA_DIR / "NGED" / "metadata.parquet")
    hier = pl.read_csv(
        REPO_DATA_DIR / "NGED" / "substation_hierarchy_2026-10-15" / "Substations.csv"
    )
    nodes = core.build_nodes(metadata=meta, hierarchy=hier)
    gens = sorted(
        g for v in core.generator_series(metadata=meta, hierarchy=hier).values() for g in v
    )
    names = {s: n.label for n in nodes for s in n.series}
    names.update({g: f"G{i + 1}" for i, g in enumerate(gens)})
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(list(names)))
        .collect()
        .sort("time_series_id", "time")
    )
    stats = (
        power.group_by("time_series_id")
        .agg(
            pl.col("time").min().dt.date().cast(pl.String).alias("first"),
            pl.col("time").max().dt.date().cast(pl.String).alias("last"),
            pl.len().alias("readings"),
            (
                pl.len()
                / ((pl.col("time").max() - pl.col("time").min()).dt.total_minutes() // 30 + 1)
            )
            .round(3)
            .alias("present_share"),
            (pl.col("time").diff().dt.total_minutes().max() / 1440)
            .round(1)
            .alias("longest_gap_days"),
            (pl.len() - pl.col("time").n_unique()).alias("duplicate_keys"),
            pl.col("power").rle().struct.field("len").max().alias("longest_flat_run_half_hours"),
            pl.col("power").quantile(0.01).round(2).alias("p01"),
            pl.col("power").quantile(0.99).round(2).alias("p99"),
        )
        .with_columns(pl.col("time_series_id").replace_strict(names).alias("series"))
        .drop("time_series_id")
        .select("series", pl.all().exclude("series"))
        .sort("series")
    )
    rows = stats
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=220):
        print(rows)


if __name__ == "__main__":
    main()
