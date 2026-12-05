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
    rows = []
    for sid, label in names.items():
        f = power.filter(pl.col("time_series_id") == sid)
        if f.height < 2:
            rows.append({"series": label, "readings": f.height})
            continue
        t0, t1 = f["time"].min(), f["time"].max()
        expected = int((t1 - t0).total_seconds() // 1800) + 1
        gaps = f["time"].diff().dt.total_minutes().drop_nulls()
        runs = (f["power"] != f["power"].shift(1)).cum_sum()
        longest_flat = int(f.with_columns(runs.alias("r")).group_by("r").len()["len"].max())
        rows.append(
            {
                "series": label,
                "first": str(t0.date()),
                "last": str(t1.date()),
                "readings": f.height,
                "present_share": round(f.height / expected, 3),
                "longest_gap_days": round(float(gaps.max()) / 1440, 1),
                "duplicate_keys": f.height - f["time"].n_unique(),
                "longest_flat_run_half_hours": longest_flat,
                "p01": round(float(f["power"].quantile(0.01)), 2),
                "p99": round(float(f["power"].quantile(0.99)), 2),
            }
        )
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=220):
        print(pl.DataFrame(rows, infer_schema_length=None))


if __name__ == "__main__":
    main()
