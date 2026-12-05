"""Experiment 767: the contrasts, intervals, and tables from the per-month sums (CPU).

Reads `month_band_sums.parquet` (written by `e00767_run.py`) and prints and stores the counted
contrast D1 and every reported measure. The interval of a contrast is the estimate plus or minus t
(blocks - 1 degrees of freedom) times the standard deviation of a month-block bootstrap times
sqrt(blocks / (blocks - 1)); the plain percentile interval is stored beside it. Each resample's
difference is the sum of the per-row differences over the sum of the row counts.

Usage: python e00767_stats.py [--folder DIR]
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
from scipy.stats import t as student_t
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00767-previous-day-blend-retest-on-extended-folds"
FOLDER: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
N_BOOT: Final[int] = 20_000
BOOT_SEED: Final[int] = 20261205
ALPHA: Final[float] = 0.05
THRESHOLD: Final[float] = 0.05
"""The port cost in points of capacity, fixed in the plan."""
FIRST_SEEN: Final[tuple[str, ...]] = (
    "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
)  # fmt: skip
"""The seven origin months that experiment 762 already scored."""
BANDS: Final[tuple[str, ...]] = ("d0_1", "d1_3", "d3_7", "d7_14", "D1", "D1_all", "all")
SUMS: Final[tuple[str, ...]] = (
    "crps13", "abs_err", "err", "in90", "below_q01", "below_q05", "above_q95", "above_q99",
    "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
)  # fmt: skip


def bootstrap(*, diff: np.ndarray, n: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return the estimate of a mean difference with two 95% month-block bootstrap intervals.

    The corrected interval is the estimate plus or minus t (blocks - 1 degrees of freedom) times
    the bootstrap standard deviation times sqrt(blocks / (blocks - 1)); the percentile interval is
    the plain one.

    Args:
        diff: Each month's sum of the per-row differences.
        n: Each month's row count.

    Returns:
        The estimate (sum of differences over rows), the corrected interval's low and high, and the
        percentile interval's low and high.
    """
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    values = diff[draws].sum(axis=1) / n[draws].sum(axis=1)
    p_low, p_high = np.quantile(values, [ALPHA / 2, 1 - ALPHA / 2])
    point = float(diff.sum() / n.sum())
    blocks = len(diff)
    half = float(
        student_t.ppf(1 - ALPHA / 2, blocks - 1)
        * values.std(ddof=1)
        * np.sqrt(blocks / (blocks - 1))
    )
    return point, point - half, point + half, float(p_low), float(p_high)


def reading(*, point: float, low: float, high: float) -> str:
    """Return the pre-registered reading of a CRPS difference (blend minus arm R)."""
    if high < 0:
        return "gain" if point <= -THRESHOLD else "small gain"
    if low > 0:
        return "harm"
    return "no gain"


def total(frame: pl.DataFrame, column: str) -> float:
    """Return the sum of a column as a float."""
    return float(frame[column].sum())


def contrast_row(
    *, frame: pl.DataFrame, series: int, band: str, months: tuple[str, ...] | None = None
) -> dict[str, Any]:
    """Return arm R's and the blend's mean CRPS and their bootstrap difference for one cell."""
    sub = frame.filter((pl.col("series") == series) & (pl.col("band") == band))
    if months is not None:
        sub = sub.filter(pl.col("month").is_in(months))
    sub = sub.sort("month")
    n = sub["n"].to_numpy().astype(np.float64)
    diff = (sub["crps13_B"] - sub["crps13_R"]).to_numpy()
    point, low, high, p_low, p_high = bootstrap(diff=diff, n=n)
    per_month = diff / n
    out: dict[str, Any] = {
        "series": series, "band": band, "months": len(sub), "rows": int(n.sum()),
        "crps_R": float(total(sub, "crps13_R") / n.sum()),
        "crps_B": float(total(sub, "crps13_B") / n.sum()),
        "diff": point, "low": low, "high": high, "pct_low": p_low, "pct_high": p_high,
        "negative_months": int((per_month < 0).sum()),
        "reading": reading(point=point, low=low, high=high),
    }  # fmt: skip
    for arm in ("R", "B"):
        out[f"mae_{arm}"] = float(total(sub, f"abs_err_{arm}") / n.sum())
        for name in ("below_q01", "below_q05", "above_q95", "above_q99"):
            out[f"{name}_{arm}"] = float(total(sub, f"{name}_{arm}") / n.sum())
        for name in ("pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99"):
            out[f"{name}_{arm}"] = float(total(sub, f"{name}_{arm}") / n.sum())
        count = total(sub, f"change_n_{arm}")
        out[f"change_{arm}"] = float(total(sub, f"change_{arm}") / count) if count else float("nan")
    return out


GAP_MONTHS: Final[tuple[str, ...]] = ("2025-08", "2025-09")
"""Months with a gap in series 28's readings (under 66% of window rows; post hoc)."""
EXPECTED_MONTHS: Final[tuple[str, ...]] = (
    "2024-12", "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06", "2025-07",
    "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03",
    "2026-04", "2026-05", "2026-06",
)  # fmt: skip
"""The 19 scored origin months."""


def smoothness(*, folder: Path) -> list[dict[str, Any]]:
    """Return the median absolute change of the q50 between consecutive issues, by series and band.

    The change is in points of capacity, over the rows that have a previous-day partner.
    """
    rows = pl.read_parquet(folder / "rows.parquet", columns=[
        "time_series_id", "lead_h", "change_R", "change_B", "has_partner",
    ])  # fmt: skip
    out = []
    for series in (28, 27):
        for name, low, high in (("d3_7", 72.0, 168.0), ("D1", 168.0, 336.0)):
            sub = rows.filter(
                (pl.col("time_series_id") == series)
                & (pl.col("lead_h") >= low) & (pl.col("lead_h") < high)
                & pl.col("has_partner")
            )  # fmt: skip
            median_r = float(sub["change_R"].median())  # ty: ignore[invalid-argument-type]
            median_b = float(sub["change_B"].median())  # ty: ignore[invalid-argument-type]
            out.append(
                {"series": series, "band": name, "median_R": median_r, "median_B": median_b,
                 "ratio": median_b / median_r, "rows": sub.height}
            )  # fmt: skip
    return out


def main() -> None:
    """Write `stats.json` with every table of the page."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path(os.environ.get("E767_OUT", FOLDER)))
    args = parser.parse_args()
    gates = json.loads((args.folder / "gates.json").read_text())
    frame = pl.read_parquet(args.folder / "month_band_sums.parquet")
    months = tuple(sorted(frame["month"].unique().to_list()))
    full = months == EXPECTED_MONTHS
    seen = tuple(m for m in months if m in FIRST_SEEN)
    new = tuple(m for m in months if m not in FIRST_SEEN)
    result: dict[str, Any] = {
        "months": months, "bands": [], "split": [], "by_month": [], "gates_passed": gates["passed"],
        "full_run": full, "dropped": gates["dropped"],
    }  # fmt: skip
    result["smoothness"] = smoothness(folder=args.folder)
    for series in (28, 27):
        for band in BANDS:
            result["bands"].append(contrast_row(frame=frame, series=series, band=band))
        gap = tuple(m for m in months if m not in GAP_MONTHS)
        for label, subset in (
            ("seen_by_762", seen), ("not_seen_by_762", new), ("without_gap_months_post_hoc", gap),
        ):  # fmt: skip
            if subset:
                row = contrast_row(frame=frame, series=series, band="D1", months=subset)
                result["split"].append({"subset": label, **row})
        sub = frame.filter((pl.col("series") == series) & (pl.col("band") == "D1")).sort("month")
        result["by_month"].extend(
            {
                "series": series,
                "month": r["month"],
                "diff": (r["crps13_B"] - r["crps13_R"]) / r["n"],
                "crps_R": r["crps13_R"] / r["n"],
            }
            for r in sub.iter_rows(named=True)
        )
    d1 = next(r for r in result["bands"] if r["series"] == 28 and r["band"] == "D1")
    if not (gates["passed"] and full):
        result["verdict"] = "invalid"
    else:
        result["verdict"] = {
            "gain": "supported", "small gain": "partly supported",
        }.get(d1["reading"], "not supported")  # fmt: skip
    (args.folder / "stats.json").write_text(json.dumps(result, indent=1))
    for row in result["bands"]:
        print(
            f"s{row['series']} {row['band']:>6}: R {row['crps_R']:.3f} blend {row['crps_B']:.3f}"
            f" diff {row['diff']:+.4f} ({row['low']:+.4f} to {row['high']:+.4f})"
            f" neg {row['negative_months']}/{row['months']} {row['reading']}"
        )
    print(f"verdict {result['verdict']}; gates passed {gates['passed']}; full run {full}")
    for row in result["smoothness"]:
        print(f"median change s{row['series']} {row['band']}: {row}")
    for row in result["split"]:
        print(
            f"s{row['series']} D1 {row['subset']}: diff {row['diff']:+.4f}"
            f" ({row['low']:+.4f} to {row['high']:+.4f})"
            f" neg {row['negative_months']}/{row['months']}"
        )


if __name__ == "__main__":
    main()
