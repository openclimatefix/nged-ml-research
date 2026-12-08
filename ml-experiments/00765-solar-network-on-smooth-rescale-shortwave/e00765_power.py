"""Estimate the noise of experiment 765's deciding contrast from experiment 745's stored fits.

The deciding contrast SR20 - PM20 has no SR20 fits yet, so this script stands in PM20 - C20, which
experiment 745's stored arms PM30 and C30 restricted to seeds 100 to 119 give: the same rows, the
same twenty paired seeds, and the same interval machinery as `e00765_score.py`. The standard error
of that contrast approximates the deciding contrast's, because both are differences of two
twenty-seed served forecasts that share rows and seed numbers. Under a true difference of zero the
one-sided 95% test of `D < M` gives `supported` with probability `Phi(M / SE - 1.645)`, and the
placebo rule lowers that by a factor of about 0.95. The numbers go into the plan before any SR20
fit.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        .venv/bin/python ml-experiments/00765-*/e00765_power.py
"""

import math
import os
from statistics import NormalDist

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00745_score as s745  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_score as score
import numpy as np
import polars as pl


def main() -> None:
    """Print the standard error of PM20 - C20 and the implied probability of `supported`."""
    names = ("PM20", "C20")
    frames = {name: score.served(name=name, smoke=False) for name in names}
    rows = score.headline_rows(frames=frames, smoke=False).sort(s745.KEYS)
    scoring = s745.scoring_of(rows)
    counts = s745.counts_of(scoring)
    cubes = {
        name: s745.seed_cube(
            frame=score.seed_frame(name=name, rows=rows), rows=rows, seeds=score.ARMS[name][1]
        )
        for name in names
    }
    generator = np.random.default_rng(score.RANDOM_SEED)
    table = score.contrast(
        new=cubes["PM20"],
        old=cubes["C20"],
        scoring=scoring,
        counts=counts,
        paired=True,
        draws=s745.SEED_DRAWS,
        resamples=s745.RESAMPLES,
        generator=generator,
        low=5.0,
        high=95.0,
    )
    row = table.row(0, named=True)
    se = row["resample_sd"]
    p_supported = NormalDist().cdf(score.MARGIN / se - 1.645)
    print(pl.DataFrame([row]))
    print(
        f"PM20 - C20 over {rows.height:,} rows: D {row['point']:+.4f}, SE {se:.4f}, one-sided "
        f"95% upper end {row['upper']:+.4f}; P(supported | no change) {p_supported:.2f}, "
        f"{0.95 * p_supported:.2f} with the placebo rule; half-width {1.645 * se:.4f} "
        f"(experiment 745 projected SE 0.0124 at 20 seeds; {math.sqrt(30 / 20):.3f} = sqrt(30/20))"
    )
    print(f"data folder {paths.DATA_DIR}")


if __name__ == "__main__":
    paths.guarded_main(main)
