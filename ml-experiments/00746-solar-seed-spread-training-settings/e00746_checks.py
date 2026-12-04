# ruff: noqa: E402
"""Print the numbers behind the write-up's Checks list that `e00746_score.py` does not print.

Read-only and CPU only. It reuses `e00746_score.py`'s row builder, arm loader, and pinball loss, and
prints, to standard output and to `scores/checks_report.txt`:

- the per-refit change in mean single-seed headline CRPS of arms CL, C, L, K, and E against arm B;
- the per-refit seed standard deviation of single-seed CRPS of arms B and CL, and the smallest and
  largest kept epoch of arm B at each refit;
- the per-refit loss of the last epoch minus the loss of the best epoch on the stopping window (in
  nats, raw weights) of the cosine run and of the 8-epoch run, from the history files in `fits/`;
- the training and stopping-window row counts of arm B's fits at each refit;
- a plain percentile interval for arm CL's R (2,000 resamples of 14-day blocks and of the 40
  seeds, at the Bonferroni level of the primary arms), with its bootstrap median;
- the range of arm CL's R and D when each of the six farms is left out in turn (point estimates);
- the seed standard deviation of experiment 699's per-seed mean CRPS.

    export DATA_PATH_INTERNAL=/path/to/internal/data
    export PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00746-*
    export OMP_NUM_THREADS=1
    export SCOPE="systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0"
    taskset -c 8-15 $SCOPE -p OOMPolicy=continue uv run --no-sync python e00746_checks.py
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00746_common as paths
import e00746_score as score
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

COMPARED_ARMS: Final[tuple[paths.ArmName, ...]] = ("CL", "C", "L", "K", "E")
"""The arms whose per-refit change against arm B is printed."""
BOOTSTRAP_RESAMPLES: Final[int] = 2_000
"""Resamples of the percentile interval of arm CL's R."""
REPORT_PATH: Final[Path] = paths.SCORE_DIR / "checks_report.txt"
SCORES_699_GLOB: Final[str] = (
    "00699-*/roots/clean/scores/step5w_with_injected_sp1_s{seed}/scores.csv"
)
"""Experiment 699's per-seed score files (the Primary demand network's stored seeds 0 to 7)."""


@dataclass
class Reduced:
    """What the checks need from one arm: per-seed scores by refit, by farm, and by block."""

    arm: paths.ArmName
    by_refit: np.ndarray
    """Mean single-seed headline CRPS per seed and refit, shape (seeds, refits)."""
    farm_sum: np.ndarray
    """Sum over each farm's headline rows of each seed's CRPS, shape (seeds, farms)."""
    served_farm_sum: np.ndarray
    """The same sum for the 20-seed served forecast, shape (farms,)."""
    block: np.ndarray
    """Per-block sums of each seed's headline CRPS, shape (blocks, seeds)."""


def reduce_arm(
    *, arm: paths.ArmName, rows: score.Rows, refit_of_row: np.ndarray, farm_of_row: np.ndarray
) -> Reduced:
    """Load one arm and reduce its forecasts to the sums the checks use.

    Args:
        arm: The arm.
        rows: The scored rows.
        refit_of_row: Each scored row's refit position (0 to 2).
        farm_of_row: Each scored row's farm position (0 to 5).

    Returns:
        The arm's reduced scores.
    """
    seeds = list(paths.RUNS[paths.ARM_RUN[arm]].seeds)
    refits = list(paths.REFITS)
    forecasts = score.load_arm(arm=arm, seeds=seeds, rows=rows, refits=refits)
    head = rows.headline
    n_refits = len(refits)
    n_farms = int(farm_of_row.max()) + 1
    by_refit = np.empty((len(seeds), n_refits))
    farm_sum = np.zeros((len(seeds), n_farms))
    loss = np.empty((len(seeds), len(rows.y)))
    for k in range(len(seeds)):
        loss[k] = score.pinball(y=rows.y, q=forecasts[k].astype(np.float64))
        for r in range(n_refits):
            by_refit[k, r] = loss[k, head & (refit_of_row == r)].mean()
        farm_sum[k] = np.bincount(farm_of_row[head], weights=loss[k, head], minlength=n_farms)
    served_seeds = [seeds.index(s) for s in paths.SERVED_SEEDS]
    served = np.sort(forecasts[served_seeds].mean(axis=0), axis=1).astype(np.float64)
    served_loss = score.pinball(y=rows.y, q=served)
    served_farm_sum = np.bincount(farm_of_row[head], weights=served_loss[head], minlength=n_farms)
    block = score.block_sums(values=loss.T, rows=rows)
    del forecasts
    return Reduced(
        arm=arm,
        by_refit=by_refit,
        farm_sum=farm_sum,
        served_farm_sum=served_farm_sum,
        block=block,
    )


def history_rows(*, arm: paths.ArmName, field: str) -> dict[str, list[Any]]:
    """Return one field of every history file of an arm, by refit date."""
    out: dict[str, list[Any]] = {}
    for path in sorted((paths.DATA_DIR / "fits" / arm).glob("refit=*_seed=*.json")):
        history = json.loads(path.read_text())
        out.setdefault(history["refit"], []).append(history[field])
    return out


def print_histories(*, lines: list[str]) -> None:
    """Add the loss-history checks and the row counts to the report lines."""
    for arm, label in (("CL", "cosine run"), ("S8", "8-epoch run")):
        stops = history_rows(arm=arm, field="stop_raw")
        lines.append(f"\nLast-epoch minus best-epoch stopping-window loss of the {label} (nats)")
        for refit, curves in stops.items():
            gap = np.array([c[-1] - min(c) for c in curves])
            lines.append(
                f"  {refit}: {len(curves)} seeds, mean {gap.mean():.4f}, "
                f"min {gap.min():.4f}, max {gap.max():.4f}"
            )
    kept = history_rows(arm="B", field="best_epoch_raw")
    lines.append("\nArm B's kept epoch (1-based) at each refit")
    for refit, epochs in kept.items():
        lines.append(
            f"  {refit}: min {min(epochs)}, median {float(np.median(epochs)):.1f}, "
            f"max {max(epochs)}"
        )
    lines.append("\nArm B's rows per fit (seed 0's history)")
    for refit in kept:
        path = paths.DATA_DIR / "fits" / "B" / f"refit={refit}_seed=0.json"
        history = json.loads(path.read_text())
        lines.append(
            f"  {refit}: training rows {history['fit_rows']:,}, stopping-window rows "
            f"{history['stop_rows']:,}, steps per epoch {history['steps_per_epoch']}"
        )


def percentile_r(
    *, base: Reduced, arm: Reduced, rows: score.Rows
) -> tuple[float, float, float, float]:
    """Return R's point estimate, plain percentile interval, and bootstrap median.

    Args:
        base: Arm B's reduced scores.
        arm: The arm whose R is wanted.
        rows: The scored rows.

    Returns:
        The point estimate, the lower and upper ends, and the median of the resamples.
    """
    counts = np.bincount(rows.block[rows.headline], minlength=rows.n_blocks).astype(np.float64)
    n = base.block.shape[1]
    generator = np.random.default_rng(paths.BOOTSTRAP_SEED)
    blocks = score.draw_counts(generator=generator, size=rows.n_blocks, draws=BOOTSTRAP_RESAMPLES)
    seeds = score.draw_counts(generator=generator, size=n, draws=BOOTSTRAP_RESAMPLES)
    a = score.seed_means(block=arm.block, blocks=blocks, counts=counts)
    b = score.seed_means(block=base.block, blocks=blocks, counts=counts)
    boot = np.sqrt(
        score.weighted_variance(values=a, weights=seeds)
        / score.weighted_variance(values=b, weights=seeds)
    )
    tail = (1.0 - paths.INTERVAL_LEVEL) / 2.0
    lower, upper = np.quantile(boot, [tail, 1.0 - tail])
    total = float(counts.sum())
    point = float(
        (arm.farm_sum.sum(axis=1) / total).std(ddof=1)
        / (base.farm_sum.sum(axis=1) / total).std(ddof=1)
    )
    return point, float(lower), float(upper), float(np.median(boot))


def seed_sd_699() -> list[str]:
    """Return report lines with the seed standard deviation of experiment 699's per-seed CRPS."""
    means = []
    for seed in range(8):
        files = list(ML_EXPERIMENTS_DATA_DIR.glob(SCORES_699_GLOB.format(seed=seed)))
        if len(files) != 1:
            return [f"experiment 699: {len(files)} score files for seed {seed}; not computed"]
        frame = pl.read_csv(files[0]).filter(
            (pl.col("slice") == "all rows")
            & (pl.col("group") == "all")
            & (pl.col("system") == "Model")
            & (pl.col("metric") == "crps")
        )
        means.append(float(frame["mean"][0]))
    values = np.array(means)
    return [
        "\nExperiment 699's per-seed mean CRPS of the Primary demand network (all rows, 8 seeds)",
        (
            f"  mean {values.mean():.4f}, seed SD (ddof 1) {values.std(ddof=1):.4f}, "
            f"min {values.min():.4f}, max {values.max():.4f}"
        ),
    ]


def main() -> None:
    """Compute the checks and write the report."""
    refits = list(paths.REFITS)
    rows = score.build_rows(refits=refits, seed=0)
    init = rows.keys["nwp_init_time"].to_numpy().astype("datetime64[us]")
    edges = np.array([np.datetime64(r.replace(tzinfo=None), "us") for r in refits])
    refit_of_row = np.searchsorted(edges, init, side="right") - 1
    farms, farm_of_row = np.unique(rows.keys["time_series_id"].to_numpy(), return_inverse=True)
    if refit_of_row.min() < 0:
        msg = "a scored row's origin is before the first refit"
        raise ValueError(msg)
    reduced = {
        arm: reduce_arm(arm=arm, rows=rows, refit_of_row=refit_of_row, farm_of_row=farm_of_row)
        for arm in ("B", *COMPARED_ARMS)
    }
    base = reduced["B"]
    lines = ["Experiment 746: checks beyond the printed score report", ""]
    lines.append("Per-refit change in mean single-seed headline CRPS, arm minus B (points)")
    lines.append("  refits: " + ", ".join(f"{r:%Y-%m-%d}" for r in refits))
    for arm in COMPARED_ARMS:
        change = reduced[arm].by_refit.mean(axis=0) - base.by_refit.mean(axis=0)
        lines.append(f"  {arm}: " + ", ".join(f"{v:+.4f}" for v in change))
    lines.append("\nPer-refit seed SD of single-seed headline CRPS (ddof 1)")
    for arm in ("B", "CL"):
        sd = reduced[arm].by_refit.std(axis=0, ddof=1)
        lines.append(f"  {arm}: " + ", ".join(f"{v:.4f}" for v in sd))
    print_histories(lines=lines)
    point, lower, upper, median = percentile_r(base=base, arm=reduced["CL"], rows=rows)
    lines.append(
        f"\nArm CL's R: point {point:.3f}; plain percentile interval at "
        f"{paths.INTERVAL_LEVEL:.2%} from {BOOTSTRAP_RESAMPLES:,} resamples [{lower:.3f}, "
        f"{upper:.3f}]; bootstrap median {median:.3f}"
    )
    head = rows.headline
    total_rows = np.bincount(farm_of_row[head], minlength=len(farms)).astype(np.float64)
    cl = reduced["CL"]
    all_rows = total_rows.sum()
    full_r = (cl.farm_sum.sum(axis=1) / all_rows).std(ddof=1) / (
        base.farm_sum.sum(axis=1) / all_rows
    ).std(ddof=1)
    full_d = (cl.served_farm_sum.sum() - base.served_farm_sum.sum()) / all_rows
    lines.append(
        f"\nLeave-one-farm-out, arm CL against arm B (point estimates; all farms: R {full_r:.3f}, "
        f"D {full_d:+.4f})"
    )
    ratios, differences = [], []
    for f in range(len(farms)):
        keep = np.arange(len(farms)) != f
        n_rows = total_rows[keep].sum()
        cl_seed = cl.farm_sum[:, keep].sum(axis=1) / n_rows
        base_seed = base.farm_sum[:, keep].sum(axis=1) / n_rows
        ratio = cl_seed.std(ddof=1) / base_seed.std(ddof=1)
        difference = (cl.served_farm_sum[keep].sum() - base.served_farm_sum[keep].sum()) / n_rows
        ratios.append(ratio)
        differences.append(difference)
        lines.append(f"  without farm {f + 1} of {len(farms)}: R {ratio:.3f}, D {difference:+.4f}")
    lines.append(
        f"  range: R {min(ratios):.3f} to {max(ratios):.3f}, "
        f"D {min(differences):+.4f} to {max(differences):+.4f}"
    )
    lines += seed_sd_699()
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    REPORT_PATH.write_text(text)


if __name__ == "__main__":
    main()
