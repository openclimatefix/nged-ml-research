"""Experiment 771: the climatology and the manual heuristic at series 27 and 28 (CPU).

Both baselines forecast the rows of arm O2's seed-0 13-level forecast of each development fold,
which are the two NGED series' rows, from the cleaned power of `e00771_score.load_truth`. The
functions are experiment 740's, unchanged:

- **Climatology** (`b740.climatology`): the production `ClimatologyForecaster`, trained per fold on
  the 730 days before the month start, minus 3.5 hours.
- **Manual heuristic** (`b740.manual_heuristic`): the production heuristic's 13 lags, one member
  each, a member dropped where its analogue half-hour is later than the origin minus 3.5 hours.

The climatology is written as the pseudo-arm `CLIM` in the layout of a fitted arm, one identical
copy per seed, so `e00771_score.py` scores it with the arms' code. The scorer writes one file
per arm, so `--arms CLIM` can run after the other arms without replacing their tables. The manual
heuristic has no members at long lead for some rows, so it is scored here: its CRPS and arm O2's
CRPS on the rows the heuristic covers, with the share of rows covered, to
`scores/dev/heuristic.json`.

Usage: python e00771_baselines.py [--months ...] [--smoke]
"""

import argparse
import json
from typing import Final

import e00740_baselines as b740  # ty: ignore[unresolved-import]
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00751_score as s751  # ty: ignore[unresolved-import]
import e00771_control as mine
import e00771_score as score
import numpy as np
import polars as pl

KEYS: Final[list[str]] = b740.KEYS
CLIM: Final[str] = "CLIM"


def keys_of(*, month: str) -> pl.DataFrame:
    """Return the forecast keys of arm O2's seed-0 13-level forecast (series 27 and 28 only)."""
    path = score.seed_dir(arm="O2") / f"{month}_s0.parquet"
    return pl.read_parquet(path, columns=KEYS).with_columns(pl.col("time_series_id").cast(pl.Int32))


def heuristic_scores(*, month: str, table: pl.DataFrame, truth: pl.DataFrame) -> list[dict]:
    """Return per series the heuristic's and arm O2's CRPS on the rows the heuristic covers.

    `table` holds the heuristic's quantiles on the native keys (origin 09:00 UTC), where the 3.5 h
    availability rule used the native origin. Both it and arm O2 are cut to the scored window
    (origin relabelled to 12:00 UTC), as the scorer cuts every arm.
    """
    keys, o2, _ = s751.read_arm(
        arm="O2", month=month, seeds=mine.SEEDS, folder=score.seed_dir(arm="O2"), reference=None
    )
    keys = keys.with_row_index("row")
    window = k740score.scored_window(frame=table).select(*KEYS, *k740.DELIVERY_COLUMNS)
    aligned = keys.join(window, on=KEYS, how="left", validate="1:1").sort("row")
    heuristic = aligned.select(k740.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
    joined = keys.join(
        truth.rename({"power": "observed"}), on=["time_series_id", "valid_time"], how="left"
    ).sort("row")
    observed = joined["observed"].fill_null(float("nan")).to_numpy().astype(np.float64)
    in_window = (keys["valid_time"] < score.DEV_VALID_END).to_numpy()
    scored = np.isfinite(observed) & in_window
    keep = scored & np.isfinite(heuristic).all(axis=1)
    o2_mean = s751.sorted_mean(q=o2)
    out = []
    series_of = keys["time_series_id"].to_numpy()
    for series in np.unique(series_of):
        sel = series_of == series
        use = sel & keep
        if not use.any():
            continue
        out.append(
            {
                "month": month, "series": int(series), "rows": int((sel & scored).sum()),
                "rows_covered": int(use.sum()),
                "heuristic_crps_sum": float(
                    s751.row_metrics(q=heuristic[use], y=observed[use])["crps13"].sum()
                ),
                "o2_crps_sum": float(
                    s751.row_metrics(q=o2_mean[use], y=observed[use])["crps13"].sum()
                ),
            }
        )  # fmt: skip
    return out


def run(*, months: list[str]) -> None:
    """Write the climatology pseudo-arm and the heuristic's scores for every fold."""
    truth, _ = score.load_truth()
    truth = truth.filter(pl.col("time_series_id").is_in([k740.SERIES_27, k740.SERIES_28]))
    power = truth.rename({"observed": "power"}).with_columns(pl.col("power").cast(pl.Float32))
    rows: list[dict] = []
    for month in months:
        score.check_fold(month=month, rows="test")
        keys = keys_of(month=month)
        members = b740.climatology(truth=power, keys=keys, month=month)
        table = b740.quantiles_of(members=members, keys=keys)
        empty = int(table["members"].is_null().sum())
        if empty:
            msg = f"climatology {month}: {empty:,} rows have no members"
            raise k740.IsolationError(msg)
        table = table.with_columns(mean=pl.col("q50")) if "mean" not in table.columns else table
        folder = score.seed_dir(arm=CLIM)
        for seed in mine.SEEDS:
            score.write_atomic(frame=table, target=folder / f"{month}_s{seed}.parquet")
        heuristic = b740.quantiles_of(
            members=b740.manual_heuristic(truth=power, keys=keys, month=month), keys=keys
        )
        rows += heuristic_scores(month=month, table=heuristic, truth=power)
        print(
            f"{month}: climatology written, heuristic covers {heuristic.height:,} keys", flush=True
        )
    target = score.scores_dir() / "dev" / "heuristic.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rows, indent=1))


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    months = args.months or ([mine.SMOKE_MONTH] if args.smoke else list(mine.DEV_FOLDS))
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review",
        script="e771/e00771_baselines.py",
    )
    raise SystemExit(mine.run_guarded(phase="baselines", arm="-", main=lambda: run(months=months)))


if __name__ == "__main__":
    main()
