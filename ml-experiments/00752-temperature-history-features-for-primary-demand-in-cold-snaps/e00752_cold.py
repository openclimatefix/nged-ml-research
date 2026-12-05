# ruff: noqa: ANN001, ANN201, D103, E501, PERF401
"""Experiment 752: cold-day definitions on ERA5, and the seed noise of near-null contrasts on those days.

README. Prints, for daily means at or below 2, 3, and 4 degrees C, the cold Primary-days and the runs
of 3 or more and 5 or more cold days in the scored months; then, from experiment 735 part 2's stored
score cells (R1, SKE, SKE-CP), the seed and month standard deviations and the minimum detectable
effect of near-null contrasts on five day slices. These numbers sized the plan's power table.
PYTHONPATH: source `ml-experiments/00524*/env.sh`. Usage: `python e00752_cold.py`.
"""

from datetime import date

import e00752_features as feat
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ERA5 = feat.ERA5_PATH
ROOT = (
    ML_EXPERIMENTS_DATA_DIR
    / "00735-school-columns-in-the-date-time-encoder-part-2"
    / "scores"
    / "cells"
)
prim = feat.primaries()
SIX, EIGHT = feat.SIX_SIGNED, feat.EIGHT_MVA
MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
EPOCH = date(1970, 1, 1)

era = (
    pl.scan_parquet(ERA5)
    .select("valid_time", "time_series_id", "temperature_2m")
    .join(prim.lazy().select("time_series_id", "primary_index"), on="time_series_id")
    .with_columns(
        local=(pl.col("valid_time") - pl.duration(minutes=15))
        .dt.convert_time_zone("Europe/London")
        .dt.date()
    )
    .group_by("primary_index", "local")
    .agg(tmean=pl.col("temperature_2m").mean(), tmin=pl.col("temperature_2m").min())
    .collect()
    .with_columns(vday=(pl.col("local") - pl.lit(EPOCH)).dt.total_days().cast(pl.Int32))
    .sort("primary_index", "local")
)
# Climatology of daily mean by Primary and month over 2019-09 to 2025-06 (training years only).
clim = (
    era.filter(pl.col("local") < date(2025, 7, 1))
    .group_by("primary_index", pl.col("local").dt.month().alias("mo"))
    .agg(cm=pl.col("tmean").mean())
)
era = (
    era.with_columns(mo=pl.col("local").dt.month())
    .join(clim, on=["primary_index", "mo"])
    .with_columns(anom=pl.col("tmean") - pl.col("cm"))
)
scored = era.filter(pl.col("local").is_between(date(2025, 11, 1), date(2026, 6, 30)))
for thr in (2.0, 3.0, 4.0):
    cold = scored.with_columns(c=pl.col("tmean") <= thr)
    # runs of cold days per Primary
    cold = cold.with_columns(
        run_id=(pl.col("c") != pl.col("c").shift(1).over("primary_index"))
        .fill_null(True)
        .cum_sum()
        .over("primary_index")
    )
    runs = (
        cold.filter(pl.col("c"))
        .group_by("primary_index", "run_id")
        .agg(n=pl.len(), start=pl.col("local").min())
    )
    print(
        f"daily mean <= {thr}: cold Primary-days {cold['c'].sum()}, runs>=3 days {runs.filter(pl.col('n') >= 3).height},"
        f" runs>=5 days {runs.filter(pl.col('n') >= 5).height}, days in runs>=5 {runs.filter(pl.col('n') >= 5)['n'].sum()}"
    )
    if thr == 3.0:
        print(
            runs.filter(pl.col("n") >= 3)
            .group_by("start")
            .agg(pl.len(), pl.col("n").max())
            .sort("start")
        )
an = scored.with_columns(c=pl.col("anom") <= -3.0)
print("anomaly <= -3 K Primary-days", an["c"].sum())

# Seed noise of near-null contrasts on day slices.
slices = {
    "all rows": scored.select("primary_index", "vday"),
    "winter Dec-Feb": scored.filter(pl.col("local").dt.month().is_in([12, 1, 2])).select(
        "primary_index", "vday"
    ),
    "cold-min day (tmin<=3)": scored.filter(pl.col("tmin") <= 3.0).select("primary_index", "vday"),
    "anomaly<=-3K": scored.filter(pl.col("anom") <= -3.0).select("primary_index", "vday"),
    "cold day (mean<=3)": scored.filter(pl.col("tmean") <= 3.0).select("primary_index", "vday"),
}
print("cold-min Primary-days", scored.filter(pl.col("tmin") <= 3.0).height)


def load(arm):
    out = []
    for m in MONTHS:
        for s in range(3):
            out.append(
                pl.read_parquet(ROOT / arm / f"{m}_s{s}.parquet").with_columns(
                    month=pl.lit(m), seed=pl.lit(s)
                )
            )
    return pl.concat(out, how="diagonal_relaxed").filter(pl.col("lead_day").is_between(1, 10))


arms = {a: load(a) for a in ("R1", "SKE", "SKE-CP")}
lab = dict(zip(prim["d_label"], prim["primary_index"], strict=True))
Z = 2.64 + 0.84
for gname, g in (("six", SIX), ("eight", EIGHT)):
    idx = [lab[x] for x in g]
    for sname, keys in slices.items():
        k = (
            keys.filter(pl.col("primary_index").is_in(idx))
            .rename({"primary_index": "primary"})
            .with_columns(pl.col("primary").cast(pl.Int8))
        )
        per = {
            a: f.join(k, on=["primary", "vday"])
            .group_by("month", "seed")
            .agg(crps=pl.col("crps").sum() / pl.col("n").sum(), n=pl.col("n").sum())
            for a, f in arms.items()
        }
        for a, b in (("SKE-CP", "SKE"), ("SKE", "R1")):
            d = (
                per[a]
                .join(per[b], on=["month", "seed"], suffix="_b")
                .with_columns(d=pl.col("crps") - pl.col("crps_b"))
            )
            mm = d.group_by("month").agg(
                mu=pl.col("d").mean(), v=pl.col("d").var(), n=pl.col("n").mean()
            )
            M = mm.height
            ss2 = float(mm["v"].mean())
            sm2 = max(float(mm["mu"].var()) - ss2 / 3, 0.0)
            mde = {S: Z * np.sqrt(sm2 / M + ss2 / (M * S)) for S in (3, 5, 6, 8, 11)}
            print(
                f"{gname:5s} {sname:24s} {a}-{b}: months {M}, rows/fit {int(d['n'].mean())}, seed SD {np.sqrt(ss2):.3f}, month SD {np.sqrt(sm2):.3f}, MDE "
                + " ".join(f"S{S}={v:.3f}" for S, v in mde.items())
            )
