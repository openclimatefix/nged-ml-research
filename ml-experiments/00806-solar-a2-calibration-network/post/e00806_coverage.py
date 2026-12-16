"""Compute coverage of the 5% to 95% band by origin month and by season, for the page's tables.

`inside90` is the share (%) of scored half-hours where observed power lies between the 5% and 95%
quantiles (both divided by the farm's stored effective capacity); its ideal is 90. The rows are
the daylight half-hours (sun at least 5 degrees up) with observed power of the six metered solar
farms, in the 14-day horizon of each 00 UTC run. The script reads the stored arm tables only and
writes `scores/coverage_by_month.json`; it fits and scores nothing that a verdict uses.

    .venv/bin/python ml-experiments/00806-*/post/e00806_coverage.py
"""

import json
from datetime import date
from typing import Any, Final

import e00792_score as e792
import e00796_score as s796
import e00806_common as paths
import e00806_score as score
import polars as pl

ARMS: Final[tuple[str, ...]] = ("E0", "A2", "E0B", "A2S", "Cmed", "Call")
SEASONS: Final[dict[int, str]] = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}
"""The meteorological season of a calendar month (northern hemisphere)."""
MONTH_NAMES: Final[tuple[str, ...]] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def label(*, month: date) -> str:
    """Return `Sep Y1` for 2025-09, counting the first origin year as year 1."""
    return f"{MONTH_NAMES[month.month - 1]} Y{1 if (month.year, month.month) < (2026, 9) else 2}"


def main() -> None:
    """Write the coverage of every shown arm by origin month and by season."""
    paths.assert_environment()
    months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    source = score.build_source(months=months)
    refits = [score.month_refit(month=m) for m in months]
    sites = score.pv_sites()["site"].to_list()
    rows = e792.base_rows(refits=refits, sites=sites)
    rows, _ = s796.add_all_statistics(rows=rows, source=source, months=months)
    by_month: dict[str, Any] = {}
    for month in months:
        sub = rows.filter(pl.col("month_start") == month)
        by_month[label(month=month)] = {
            "rows": sub.height,
            **{arm: score.e795.mean_of(sub[f"inside90_{arm}"]) for arm in ARMS},
        }
    by_season: dict[str, Any] = {}
    for season in ("autumn", "winter", "spring", "summer"):
        wanted = [m for m in months if SEASONS[m.month] == season]
        monthly = [by_month[label(month=m)] for m in wanted]
        by_season[season] = {
            "months": [label(month=m) for m in wanted],
            **{arm: sum(v[arm] for v in monthly) / len(monthly) for arm in ARMS},
        }
    out = {"by_month": by_month, "by_season": by_season}
    (paths.SCORE_DIR / "coverage_by_month.json").write_text(json.dumps(out, indent=2))
    for name, table in (("month", by_month), ("season", by_season)):
        print(name)
        for key, value in table.items():
            print(key, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in value.items()})


if __name__ == "__main__":
    paths.guarded_main(main)
