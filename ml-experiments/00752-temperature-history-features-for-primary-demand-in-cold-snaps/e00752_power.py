# ruff: noqa: D103, E501
"""Experiment 752: seed noise of re-pre-trained step-5 arms, from experiment 735 part 2's stored cells.

README. For each metering group it prints the seed standard deviation of a single fit's CRPS inside a
month and, for four contrasts of arms that differ in nothing that moves the score, the pooled
difference, the fit standard deviation, the standard deviation of the 3-seed month means, and the
standard error over the 8 refit months. The plan's power table uses these numbers.
PYTHONPATH: source `ml-experiments/00524*/env.sh`. Usage: `python e00752_power.py`.
"""

import e00752_features as feat
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ROOT = (
    ML_EXPERIMENTS_DATA_DIR
    / "00735-school-columns-in-the-date-time-encoder-part-2"
    / "scores"
    / "cells"
)
prim = feat.primaries().to_dicts()
SIX, EIGHT = feat.SIX_SIGNED, feat.EIGHT_MVA
lab = {p["d_label"]: p["primary_index"] for p in prim}
groups = {"six signed-MW": [lab[x] for x in SIX], "eight MVA-only": [lab[x] for x in EIGHT]}
MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
WINTER = {"2025-12", "2026-01", "2026-02"}


def load(arm: str) -> pl.DataFrame:
    out = []
    for m in MONTHS:
        for s in range(3):
            f = pl.read_parquet(ROOT / arm / f"{m}_s{s}.parquet").with_columns(
                month=pl.lit(m), seed=pl.lit(s)
            )
            out.append(f)
    return pl.concat(out, how="diagonal_relaxed")


arms = {a: load(a) for a in ("R1", "SKE", "SKE-CP", "SKE-S21")}
for gname in ("six signed-MW", "eight MVA-only"):
    idx = groups[gname]
    per = {}
    for a, f in arms.items():
        g = (
            f.filter(pl.col("primary").is_in(idx) & pl.col("lead_day").is_between(1, 10))
            .group_by("month", "seed")
            .agg(
                crps=pl.col("crps").sum() / pl.col("n").sum(),
                mae=pl.col("mae").sum() / pl.col("n").sum(),
                n=pl.col("n").sum(),
            )
            .sort("month", "seed")
        )
        per[a] = g
    r1 = per["R1"]
    print(gname, "R1 per-fit CRPS: mean", round(r1["crps"].mean(), 3))  # ty: ignore[no-matching-overload]
    sd_within = r1.group_by("month").agg(sd=pl.col("crps").std())["sd"].mean()
    print("  R1 seed SD of single-fit CRPS within a month (mean over months):", round(sd_within, 4))  # ty: ignore[no-matching-overload]
    for a, b in (("SKE-CP", "SKE"), ("SKE", "R1"), ("SKE-CP", "R1"), ("SKE-S21", "R1")):
        d = (
            per[a]
            .join(per[b], on=["month", "seed"], suffix="_b")
            .with_columns(d=pl.col("crps") - pl.col("crps_b"), dm=pl.col("mae") - pl.col("mae_b"))
        )
        sd_fit = d["d"].std()
        monthly = d.group_by("month").agg(dmean=pl.col("d").mean()).sort("month")
        pooled = float(d["d"].mean())  # ty: ignore[invalid-argument-type]
        se_months = monthly["dmean"].std() / np.sqrt(len(monthly))
        wd = d.filter(pl.col("month").is_in(list(WINTER)))
        print(
            f"  {a}-{b}: pooled {pooled:+.4f}, fit SD {sd_fit:.4f}, SD of 3-seed month means {monthly['dmean'].std():.4f},"
            f" SE over 8 months {se_months:.4f}; winter pooled {wd['d'].mean():+.4f} fit SD {wd['d'].std():.4f};"
            f" MAE pooled {d['dm'].mean():+.4f} fit SD {d['dm'].std():.4f}"
        )
