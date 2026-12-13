"""Print every number that experiment 797's page quotes, from the two facts files.

.venv/bin/python ml-experiments/00797-*/post/e00797_report.py
"""

import json
from datetime import UTC, datetime
from typing import Any, Final

import e00797_common as paths
import polars as pl

ARMS: Final[tuple[str, ...]] = ("E0C", "E0", "E0B", "A2", "E0CB")
STATS: Final[tuple[tuple[str, str], ...]] = (
    ("B", "B"),
    ("MAE", "MAE"),
    ("CRPS", "CRPS"),
    ("inside90", "inside90"),
    ("share_above_q99", "above q99"),
    ("q01", "q01"),
    ("q05", "q05"),
    ("q95", "q95"),
    ("q99", "q99"),
    ("median_minus_mean", "median-mean"),
    ("E", "mean error"),
)
PLOTTED_BANDS: Final[tuple[int, ...]] = (1, 4, 7, 14)
AFTER_APRIL_2024: Final[datetime] = datetime(2024, 5, 1, tzinfo=UTC)


def print_input_figures() -> None:
    """Print the figures of the page's 'Input check' bullet and of the GPU time."""
    rho = pl.read_parquet(paths.RHO_PATH)
    full = rho.filter(pl.col("rows") >= paths.RHO_MIN_ROWS)
    short = rho.filter(pl.col("rows") < paths.RHO_MIN_ROWS)
    print("\n== input figures")
    monthly = (
        full.filter(pl.col("band").is_in(PLOTTED_BANDS))
        .group_by("band", pl.col("init_time").dt.truncate("1mo").alias("month"))
        .agg(mean_rho=pl.col("rho").mean())
        .sort("band", "month")
        .with_columns(change=pl.col("mean_rho").diff().over("band").abs())
        .drop_nulls("change")
        .sort("change", descending=True)
    )
    top = monthly.row(0, named=True)
    print(
        f"largest change in the monthly mean of rho between neighbouring months, bands "
        f"{PLOTTED_BANDS}, windows >= {paths.RHO_MIN_ROWS} rows: {top['change']:.3f} "
        f"(band {top['band']}, into {top['month']:%Y-%m})"
    )
    print(
        f"run-bands with under {paths.RHO_MIN_ROWS} rows: {short.height}, "
        f"spanning {short['init_time'].n_unique()} distinct runs"
    )
    clip_low, clip_high = paths.RHO_CLIP
    at_clip = full.filter(
        (pl.col("rho") <= clip_low + 1e-12) | (pl.col("rho") >= clip_high - 1e-12)
    )
    print(
        f"run-bands with a full window: {full.height} of {rho.height}; "
        f"at a clip limit: {at_clip.height}"
    )
    steps = (
        full.sort("band", "init_time")
        .with_columns(step=pl.col("rho").diff().over("band").abs())
        .drop_nulls("step")
    )
    for label, part in (
        ("all", steps),
        ("from May 2024", steps.filter(pl.col("init_time") >= AFTER_APRIL_2024)),
    ):
        worst = part.sort("step", descending=True).row(0, named=True)
        print(
            f"largest day-to-day step of rho ({label}): {worst['step']:.3f} "
            f"(band {worst['band']}, run {worst['init_time']:%Y-%m-%d})"
        )
    log = pl.read_csv(paths.TIME_LOG_PATH)
    workers = log.filter((pl.col("device") == "GPU") & pl.col("job").str.starts_with("process "))
    print(
        f"total GPU-process-hours in time_log.csv (the {workers.height} 'process' rows): "
        f"{workers['seconds'].sum() / 3600:.2f}"
    )


def fmt(entry: dict[str, Any], *, digits: int = 2) -> str:
    """Format a point estimate with its inflated-free 95% interval."""
    lo, hi = entry["interval"]
    return f"{entry['point']:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def contrast(label: str, entry: dict[str, Any]) -> None:
    """Print a contrast's point, inflated interval, and uninflated interval."""
    lo, hi = entry["interval"]
    ulo, uhi = entry["interval_uninflated"]
    print(
        f"{label}: {entry['point']:+.2f} ({lo:+.2f} to {hi:+.2f}; "
        f"uninflated {ulo:+.2f} to {uhi:+.2f}; level {entry['level']})"
    )


def main() -> None:  # noqa: PLR0912
    """Print the tables and contrasts."""
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())
    print(
        "seeds finished",
        dev["seeds_finished"],
        "rows dev",
        dev["rows"],
        "rows confirm",
        confirm["rows"],
    )
    for block in ("D", "year1", "year2", "Y", "Y10", "K"):
        print(f"\n== block {block}")
        for arm in (*ARMS, "E0Ca", "E0Cb") if block == "D" else ARMS:
            source = confirm if block == "K" else dev
            row = source["arm_table"][arm][block]
            print(arm, "; ".join(f"{label} {fmt(row[key])}" for key, label in STATS))
    print("\n== contrasts D")
    for name, entry in dev["D"].items():
        for metric in ("bias", "mae", "crps", "inside90"):
            contrast(f"D {name} {metric}", entry[metric])
    print("\n== contrasts Y")
    for name, entry in dev["Y"].items():
        for metric in ("bias", "mae", "crps", "inside90"):
            contrast(f"Y {name} {metric}", entry[metric])
    print("\n== harm guard")
    for name, entry in dev["harm_guard"].items():
        contrast(name, entry)
    print("\n== autumns")
    for name, entry in dev["autumns"].items():
        contrast(f"{name} bias", entry["bias_contrast"])
        contrast(f"{name} shift S (E0C minus E0 mean error)", entry["shift_S"])
    print("\n== K")
    for name, entry in confirm["K"]["E0C_vs_E0"].items():
        contrast(f"K {name}", entry)
    print("\n== per seed", {k: round(v["bias"], 2) for k, v in dev["per_seed"].items()})
    print("per seed mae", {k: round(v["mae"], 2) for k, v in dev["per_seed"].items()})
    print("== leave one farm out", dev["leave_one_farm_out"])
    print("== climatology mae", dev["climatology_mae"])
    print("== rho by autumn", dev["rho_by_autumn"])
    print("== decision", confirm["decision"])
    print("== per month E (E0C, E0, E0B, A2)")
    for month in dev["per_month"]["E0C"]:
        print(
            month, *(f"{dev['per_month'][a][month]['E']:+.2f}" for a in ("E0C", "E0", "E0B", "A2"))
        )
    print("== lead bands year1/year2/K (E0C, E0, A2, E0B)")
    for label, bands in (
        ("year1", dev["lead_bands"]["year1"]),
        ("year2", dev["lead_bands"]["year2"]),
        ("K", confirm["lead_bands"]),
    ):
        for arm in ("E0C", "E0", "A2", "E0B"):
            print(label, arm, " ".join(f"{v:+.1f}" for v in bands[arm].values()))
    print("== reliability Y")
    for arm, shares in dev["reliability_Y"].items():
        print(arm, " ".join(f"{q}:{v:.3f}" for q, v in shares.items()))
    print_input_figures()


if __name__ == "__main__":
    main()
