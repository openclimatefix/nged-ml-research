"""Experiment 740: experiment 669's seed-pair gaps per series and fold, before any fit (CPU).

Reads experiment 669's stored GSP forecasts (seed 0 and seed 1, 11 research levels, a share of
capacity), cuts each to the scored window of `e00740_score`, and reports per series and fold the
median and largest absolute quantile difference between the seeds (points of capacity) and each
seed's 11-level CRPS against experiment 669's truth (arm W's convention), with the seed-1 minus
seed-0 difference. The numbers size an explained miss of the reproduction gate only: the verdict
margin is arm R's own seed gap in 13-level CRPS, read after the fits.

Usage: python e00740_margins.py [--out DIR] [--smoke]
"""

import argparse
import json
import os
from pathlib import Path

import e00740_common as mine
import e00740_score as score
import numpy as np
import polars as pl


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def run(*, args: argparse.Namespace) -> None:
    """Compute and write the seed-pair gaps."""
    out = args.out or mine.experiment_root() / "margins"
    mine.gate_phase(marker="code_review", smoke=args.smoke, writes=out)
    os.environ["E00669_HIDE"] = "0"
    mine.install_arm(arm="W")
    truth = score.truth_frame()
    rows = []
    for month in mine.MONTHS:
        frames = []
        for seed in mine.SEEDS:
            frame = pl.read_parquet(mine.E669_SEED_PREDS / f"{month}_s{seed}.parquet")
            frame = score.with_truth(frame=score.scored_window(frame=frame), truth=truth)
            crps = score.crps_of(
                frame=frame, columns=mine.RESEARCH_COLUMNS, levels=mine.RESEARCH_LEVELS
            )
            frames.append(frame.with_columns(crps11=pl.Series(crps)).sort(score.KEYS))
        first, second = frames
        if not first.select(score.KEYS).equals(second.select(score.KEYS)):
            msg = f"{month}: experiment 669's seeds hold different rows"
            raise mine.IsolationError(msg)
        gaps = np.abs(
            first.select(mine.RESEARCH_COLUMNS).to_numpy()
            - second.select(mine.RESEARCH_COLUMNS).to_numpy()
        )
        for series in (mine.SERIES_28, mine.SERIES_27):
            mask = (first["time_series_id"] == series).to_numpy()
            crps0 = float(first.filter(pl.col("time_series_id") == series)["crps11"].mean())  # ty: ignore[invalid-argument-type]
            crps1 = float(second.filter(pl.col("time_series_id") == series)["crps11"].mean())  # ty: ignore[invalid-argument-type]
            rows.append(
                {
                    "month": month,
                    "time_series_id": series,
                    "rows": int(mask.sum()),
                    "median_abs_quantile_gap_points": float(np.median(gaps[mask]) * 100),
                    "largest_abs_quantile_gap_points": float(gaps[mask].max() * 100),
                    "crps11_s0_points": crps0 * 100,
                    "crps11_s1_points": crps1 * 100,
                    "crps11_s1_minus_s0_points": (crps1 - crps0) * 100,
                }
            )
            print(rows[-1], flush=True)
    table = pl.DataFrame(rows)
    pooled = table.group_by("time_series_id").agg(
        pl.col("median_abs_quantile_gap_points").median(),
        pl.col("crps11_s1_minus_s0_points").abs().max().alias("largest_monthly_crps11_gap_points"),
        pl.col("crps11_s1_minus_s0_points").mean().alias("crps11_gap_over_12_folds_points"),
    )
    out.mkdir(parents=True, exist_ok=True)
    table.write_csv(out / "seed_pair_gaps.csv")
    (out / "seed_pair_gaps_by_series.json").write_text(json.dumps(pooled.to_dicts(), indent=1))
    print(pooled, flush=True)


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    args = parse_args()
    raise SystemExit(mine.run_guarded(phase="margins", arm="W", main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
