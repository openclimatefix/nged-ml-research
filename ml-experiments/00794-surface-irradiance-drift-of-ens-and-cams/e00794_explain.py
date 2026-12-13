"""Post hoc check: the ENS-to-CAMS irradiance ratio at the 10 stations, by year and by station.

Experiment 792 found the ratio of ENS to CAMS irradiance for April to October at 1.088 (2024),
1.040 (2025), and 1.009 (2026) at its own points. This script computes the same kind of ratio (the
ratio of the mean ENS window value to the mean CAMS window value, daytime windows, April to
October) at the 10 MIDAS Open stations, to test whether the stations' geography explains why the
stations do not reproduce the fall. Everything here is post hoc and decides no verdict.

Run: `.venv/bin/python ml-experiments/00794-*/e00794_explain.py`
"""

import json
import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00794-surface-irradiance-drift-of-ens-and-cams"
RESAMPLES: Final[int] = 5000
SEED: Final[int] = 7940


def ratio(*, frame: pl.DataFrame) -> float:
    """Return the mean ENS window value over the mean CAMS window value."""
    return float(frame["ens"].mean() / frame["cams"].mean())  # ty: ignore[unsupported-operator]


def main() -> None:
    """Print the ratio by year, by year and month, and by year and station, with intervals."""
    data = (
        pl.read_parquet(DATA_DIR / "matched.parquet")
        .with_columns(
            year=pl.col("window_end").dt.offset_by("-1s").dt.year(),
            month=pl.col("window_end").dt.offset_by("-1s").dt.month(),
            doy=pl.col("window_end").dt.offset_by("-1s").dt.ordinal_day(),
        )
        .filter(
            (pl.col("elevation") >= 5.0)
            & (pl.col("members") == 51)
            & pl.col("month").is_between(4, 10)
        )
        .drop_nulls(["ens", "cams"])
    )
    rng = np.random.default_rng(SEED)
    report: dict[str, object] = {}
    by_year = {}
    for year in (2024, 2025, 2026):
        part = data.filter(pl.col("year") == year)
        blocks = (part["doy"] // 7).to_numpy()
        unique = np.unique(blocks)
        ens = np.array([part["ens"].to_numpy()[blocks == b].sum() for b in unique])
        cams = np.array([part["cams"].to_numpy()[blocks == b].sum() for b in unique])
        n = np.array([(blocks == b).sum() for b in unique])
        draws = []
        for _ in range(RESAMPLES):
            pick = rng.integers(0, len(unique), len(unique))
            draws.append(ens[pick].sum() / cams[pick].sum())
        by_year[str(year)] = {
            "ratio": ratio(frame=part),
            "interval": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
            "windows": int(n.sum()),
        }
    report["ratio_by_year_all_stations"] = by_year
    report["ratio_by_year_and_month"] = {
        f"{r['year']}-{r['month']:02d}": r["ratio"]
        for r in data.group_by("year", "month")
        .agg(ratio=pl.col("ens").mean() / pl.col("cams").mean())
        .sort("year", "month")
        .to_dicts()
    }
    report["ratio_by_station_and_year"] = {
        r["site"]: {str(y): r[str(y)] for y in (2024, 2025, 2026)}
        for r in data.group_by("site", "year")
        .agg(ratio=pl.col("ens").mean() / pl.col("cams").mean())
        .pivot(on="year", index="site", values="ratio")
        .sort("site")
        .to_dicts()
    }
    (DATA_DIR / "explain_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
