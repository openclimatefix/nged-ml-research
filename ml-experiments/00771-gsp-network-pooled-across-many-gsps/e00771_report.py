"""Experiment 771: the development report, the verdict, and the tables of the write-up (CPU).

Reads `scores/dev/` (the scorer's block and tail tables) and writes:

- `scores/verdict.json`: the counted contrasts C1 to C4 with their 98.75% intervals, the three stop
  rules, the dose-response check, and the verdict from `e00771_stats.verdict`. The development
  verdict is issued only if every stop rule holds; otherwise the script raises and writes nothing.
- `scores/dev/tables.md`: the tables the page quotes (pooled CRPS and the median's error per arm
  and series, CRPS by lead band, tail coverage, the public GSPs, and the reference rows).

The climatology (`CLIM`) and arm R (`R`, experiment 760's stored forecasts, the first 3 seeds) are
scored as pseudo-arms by `e00771_score.py` and are reference rows, not counted contrasts.

Usage: python e00771_report.py
"""

import json
from pathlib import Path
from typing import Final

import e00771_common as k
import e00771_control as mine
import e00771_score as score
import e00771_stats as stats
import polars as pl

COUNTED_ARMS: Final[tuple[str, ...]] = ("O2", "PN", "PA")
REFERENCE_ARMS: Final[tuple[str, ...]] = ("R", "CLIM")
NGED_SERIES: Final[tuple[int, int]] = (28, 27)
LEAD_BANDS: Final[dict[str, tuple[int, int]]] = {
    "day 0 to 1": (0, 1), "day 2 to 6": (2, 6), "day 7 to 13": (7, 13),
}  # fmt: skip


def markdown(*, frame: pl.DataFrame, digits: int = 3) -> str:
    """Return a Polars frame as a GitHub-flavoured markdown table."""
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = []
    for row in frame.iter_rows():
        cells = [
            "-" if v is None else f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])


def pooled(*, blocks: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """Return the 3-seed average forecasts' pooled CRPS and median error, in points of capacity.

    The scorer's row sums are already in points of capacity (percent of capacity), so a pooled mean
    divides by the row count only.
    """
    keys = ["arm", "time_series_id", *(by or [])]
    return (
        blocks.filter(pl.col("variant") == "avg")
        .group_by(keys)
        .agg(n=pl.col("n").sum(), crps=pl.col("crps_sum").sum(), mae=pl.col("mae_sum").sum())
        .with_columns(crps=pl.col("crps") / pl.col("n"), mae=pl.col("mae") / pl.col("n"))
        .sort(keys)
    )


def stop_rules(*, blocks: pl.DataFrame, folder: Path) -> dict[str, bool]:
    """Return whether the hidden-power gate, the origin-time test, and the climatology stop hold.

    The origin-time test raises when it fails, so a stored `origin-test` record means it passed; the
    gate's record holds its own `passed` flag.
    """
    for arm in (*COUNTED_ARMS, *REFERENCE_ARMS):
        months = sorted(blocks.filter(pl.col("arm") == arm)["month"].unique().to_list())
        if months != sorted(mine.DEV_FOLDS):
            msg = f"arm {arm} holds the months {months}, not exactly the development folds"
            raise ValueError(msg)
    hidden, origin = [], []
    for arm in COUNTED_ARMS:
        checks = mine.arm_root(arm=arm) / "checks"
        files = list(checks.glob("hidden-compare_test_*.json"))
        hidden.append(
            bool(files) and all(json.loads(f.read_text())["hidden_gate"]["passed"] for f in files)
        )
        origin.append(bool(list(checks.glob("origin-test_test_*.json"))))
    table = pooled(blocks=blocks).filter(pl.col("time_series_id").is_in(list(NGED_SERIES)))
    clear = True
    for series in NGED_SERIES:
        clim = table.filter(pl.col("arm") == "CLIM", pl.col("time_series_id") == series)["crps"][0]
        for arm in COUNTED_ARMS:
            value = table.filter(pl.col("arm") == arm, pl.col("time_series_id") == series)["crps"]
            clear &= bool(value[0] < clim)
    return {
        "hidden_power_gate_passed": all(hidden),
        "origin_test_passed": all(origin),
        "climatology_stop_clear": clear,
    }


def tables(*, blocks: pl.DataFrame, tails: pl.DataFrame) -> str:
    """Return the markdown tables of the page, for the NGED series and the public GSPs."""
    admission = pl.read_parquet(k.ADMISSION_TABLE).filter(pl.col("summary_rank").is_not_null())
    names = admission.select(
        time_series_id=(pl.col("summary_rank") + k.GSP_ID_BASE).cast(pl.Int32), gsp="gsp"
    )
    nged = pl.DataFrame({"time_series_id": [28, 27], "gsp": ["Bicker Fen", "Walpole"]}).cast(
        {"time_series_id": pl.Int32}
    )
    names = pl.concat([nged, names])
    parts = ["## Pooled CRPS and the median's error (points of capacity)\n"]
    total = pooled(blocks=blocks).join(names, on="time_series_id")
    for series, label in ((28, "series 28 (Bicker Fen)"), (27, "series 27 (Walpole)")):
        sub = total.filter(pl.col("time_series_id") == series).select("arm", "n", "crps", "mae")
        parts += [f"### {label}\n", markdown(frame=sub), ""]
    banded = blocks.filter(pl.col("variant") == "avg", pl.col("time_series_id").is_in([28, 27]))
    for band, (lo, hi) in LEAD_BANDS.items():
        part = pooled(
            blocks=banded.filter(pl.col("lead_day").is_between(lo, hi)).with_columns(
                band=pl.lit(band)
            ),
            by=["band"],
        ).select("arm", "time_series_id", "band", "crps")
        parts += [f"### CRPS, {band}\n", markdown(frame=part), ""]
    share = (
        tails.group_by("arm", "time_series_id")
        .agg(pl.all().exclude("month").sum())
        .with_columns(
            in90=pl.col("in90_sum") / pl.col("n"),
            below_q01=pl.col("below_q01_sum") / pl.col("n"),
            above_q99=pl.col("above_q99_sum") / pl.col("n"),
        )
        .filter(pl.col("time_series_id").is_in([28, 27]))
        .select("arm", "time_series_id", "in90", "below_q01", "above_q99")
        .sort("arm", "time_series_id")
    )
    parts += [
        "### Tail coverage (share of readings; targets 0.90, 0.01, 0.01)\n",
        markdown(frame=share),
        "",
    ]
    public = (
        total.filter(pl.col("time_series_id") >= k.GSP_ID_BASE, pl.col("arm").is_in(["PA", "PN"]))
        .pivot(on="arm", index=["time_series_id", "gsp"], values="crps")
        .sort("time_series_id")
        .drop("time_series_id")
    )
    parts += [
        "## Public GSPs: CRPS in points of scoring capacity (settlement data, development folds)\n",
        markdown(frame=public),
    ]
    return "\n".join(parts)


def main() -> None:
    """Write `scores/verdict.json` and `scores/dev/tables.md`."""
    folder = score.scores_dir()
    blocks = stats.read_blocks(folder=folder / "dev")
    tails = pl.concat(
        [pl.read_parquet(f) for f in sorted((folder / "dev" / "tails").glob("*/????-??.parquet"))]
    )
    seeds = list(mine.SEEDS)
    counted = stats.counted_contrasts(
        blocks=blocks.filter(pl.col("arm").is_in(COUNTED_ARMS)), seeds=seeds, folds=mine.DEV_FOLDS
    )
    stops = stop_rules(blocks=blocks, folder=folder)
    text = tables(blocks=blocks, tails=tails)
    try:
        verdict = stats.verdict(c1=counted["C1"], c2=counted["C2"], stops=stops)
    except stats.StopRuleError:
        banner = f"**NO VERDICT: a stop rule failed or was not reported: {stops}**\n\n"
        (folder / "dev" / "tables.md").write_text(banner + text)
        raise
    (folder / "dev" / "tables.md").write_text(text)
    points = {
        "28": {"PA": counted["C1"]["point"], "PN": counted["C3"]["point"]},
        "27": {"PA": counted["C2"]["point"], "PN": counted["C4"]["point"]},
    }
    result = {
        "verdict": verdict, "stops": stops,
        "dose_response_holds": stats.dose_response_holds(points=points),
        "contrasts": {
            n: {a: b for a, b in c.items() if a != "per_block"} for n, c in counted.items()
        },
        "per_block": {n: c["per_block"] for n, c in counted.items()},
        "seeds": seeds, "folds": list(mine.DEV_FOLDS),
    }  # fmt: skip
    (folder / "verdict.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"verdict {verdict}; stops {stops}", flush=True)


if __name__ == "__main__":
    mine.require_marker(marker="fixed_code_review", script="e771/e00771_report.py")
    main()
