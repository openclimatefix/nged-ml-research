"""Experiment 768: validate the public GSP table and compare it with NGED's series 27 and 28.

Run with `DATA_PATH_INTERNAL` set, after `e00768_build.py`. Writes `validation.txt`.
"""

from datetime import timedelta
from typing import Final

import numpy as np
import polars as pl
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT: Final = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
PAIRS: Final = {"Walpole": (("WALP_1", "WALP_B"), 27), "Bicker Fen": (("BICF_1",), 28)}
MIN_HALF_HOURS: Final = 40


def corr(x: np.ndarray, y: np.ndarray) -> float:
    """Return the Pearson correlation of two arrays."""
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    """Print every check, and write the lines to `validation.txt`."""
    lines: list[str] = []

    def say(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    pub = pl.read_parquet(OUT / "gsp_power.parquet")
    say(
        f"rows {pub.height}, GSPs {pub['gsp'].n_unique()}, "
        f"{pub['time'].min()} to {pub['time'].max()}"
    )

    # Duplicates and gaps per GSP.
    dup = pub.group_by("gsp", "time").len().filter(pl.col("len") > 1).height
    say(f"duplicate (gsp, time) keys: {dup}")
    per = (
        pub.group_by("gsp")
        .agg(
            n=pl.len(),
            first=pl.col("time").min(),
            last=pl.col("time").max(),
            zeros=(pl.col("mw") == 0).sum(),
        )
        .with_columns(
            expected=((pl.col("last") - pl.col("first")).dt.total_minutes() // 30 + 1),
        )
        .with_columns(coverage=pl.col("n") / pl.col("expected"))
    )
    say("GSPs with coverage under 99%:")
    say(str(per.filter(pl.col("coverage") < 0.99).sort("coverage").head(25)))
    longest_flat = (
        pub.sort("gsp", "time")
        .with_columns(run=(pl.col("mw") != pl.col("mw").shift()).over("gsp").cum_sum().over("gsp"))
        .group_by("gsp", "run")
        .len()
        .group_by("gsp")
        .agg(flat=pl.col("len").max())
        .sort("flat", descending=True)
    )
    say("longest run of identical half-hours (top 8):")
    say(str(longest_flat.head(8)))
    for gsp in ("WALP_1", "WALP_B", "BICF_1"):
        runs = (
            pub.filter(pl.col("gsp") == gsp)
            .sort("time")
            .with_columns(run=(pl.col("mw") != pl.col("mw").shift()).cum_sum())
            .group_by("run")
            .agg(
                n=pl.len(),
                start=pl.col("time").min(),
                end=pl.col("time").max(),
                mw=pl.col("mw").first(),
            )
            .sort("n", descending=True)
            .head(1)
        )
        r = runs.row(0, named=True)
        say(
            f"{gsp} longest flat run: {r['n']} half-hours of {r['mw']} MW, "
            f"{r['start']} to {r['end']}"
        )
    say("share of rows by run rank (7 DF, 6 RF, ..., 1 II):")
    say(str(pub.group_by("rank").len().sort("rank")))

    # Comparison with NGED's own series (period-end stamps there, period-start here).
    ids = [sid for _, sid in PAIRS.values()]
    nged = scan_power().filter(pl.col("time_series_id").is_in(ids)).collect()
    for name, (members, sid) in PAIRS.items():
        a = (
            pub.filter(pl.col("gsp").is_in(members))
            .group_by("time")
            .agg(public=pl.col("mw").sum(), n=pl.len())
            .filter(pl.col("n") == len(members))
            .select(pl.col("time") + timedelta(minutes=30), "public")
        )
        b = nged.filter(pl.col("time_series_id") == sid).select("time", nged="power")
        j = a.join(b, on="time", how="inner").drop_nulls()
        x, y = j["public"].to_numpy(), j["nged"].to_numpy()
        p99 = float(np.percentile(np.abs(x), 99))
        mad = float(np.median(np.abs(x - y)))
        joined = "+".join(members)
        say(f"{name} ({joined}) vs series {sid}: {j.height} half-hours, corr {corr(x, y):.4f}")
        say(f"  median abs diff {mad:.2f} MW ({100 * mad / p99:.2f}% of p99 {p99:.0f} MW)")
        say(
            f"  mean diff (public - NGED) {np.mean(x - y):.2f} MW, "
            f"slope {np.polyfit(y, x, 1)[0]:.3f}"
        )
        d = (
            j.with_columns(day=pl.col("time").dt.date())
            .group_by("day")
            .agg(public=pl.col("public").mean(), nged=pl.col("nged").mean(), n=pl.len())
            .filter(pl.col("n") >= MIN_HALF_HOURS)
        )
        dx, dy = d["public"].to_numpy(), d["nged"].to_numpy()
        say(f"  daily means: {d.height} days, corr {corr(dx, dy):.4f}")
        say(f"  daily median abs diff {np.median(np.abs(dx - dy)):.2f} MW")
        # Lag check: correlation at -2..+2 half-hours.
        for lag in (-2, -1, 0, 1, 2):
            jl = (
                a.with_columns(time=pl.col("time") + timedelta(minutes=30 * lag))
                .join(b, on="time", how="inner")
                .drop_nulls()
            )
            say(f"  lag {lag:+d}: corr {corr(jl['public'].to_numpy(), jl['nged'].to_numpy()):.4f}")
    n27 = nged.filter(pl.col("time_series_id") == PAIRS["Walpole"][1]).select("time", nged="power")
    for gsp in PAIRS["Walpole"][0]:
        one = (
            pub.filter(pl.col("gsp") == gsp)
            .select(pl.col("time") + timedelta(minutes=30), public="mw")
            .join(n27, on="time", how="inner")
            .drop_nulls()
        )
        c = corr(one["public"].to_numpy(), one["nged"].to_numpy())
        say(f"{gsp} alone vs series 27: {one.height} half-hours, corr {c:.4f}")
    (OUT / "validation.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
