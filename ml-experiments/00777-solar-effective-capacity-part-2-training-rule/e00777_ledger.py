# ruff: noqa: E402
"""Project a pair of fit processes' GPU-process-hours from the smoke ledger, before they start.

The smoke test's ledger (`<smoke folder>/gpu_ledger.csv`) gives each arm's training seconds per
training row per epoch and its prediction seconds per target row. The smoke test fits every arm at
2 epochs and again at 1 epoch (the `one_epoch` variant) on the same rows, so the training rate is
the difference between the two, divided by the rows, and leaves out the cost per fit of building
the tensors and the network; an arm without both falls back to its total training seconds per row
per epoch, which over-projects. A full fit of the arm takes the training rate times the refit's
training rows times 20 epochs, plus the prediction rate times the refit's target rows, summed over
the arm's seeds and the three refits. A process's first fit carries the CUDA start-up, so it is
left out wherever the process made another fit. The script runs behind the pair's review marker.
The pair's projection plus the hours the main ledger already holds is compared with the stop line
of 15.0 GPU-process-hours; above it the script exits with `BUDGET_EXIT_CODE` (8), and
`e00777_phases.sh` does not start the pair. An arm absent from the smoke ledger takes the slowest
rates of any arm.

    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        .venv/bin/python ml-experiments/00777-*/e00777_ledger.py --smoke-ledger <path> R2 TA
"""

import argparse
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_solar_fit as old
import e00777_common as paths
import e00777_fit as fit
import polars as pl
from studies.pv_dataset import pv_sites


def smoke_rates(*, ledger: Path) -> dict[str, tuple[float, float]]:
    """Return each arm's (training seconds per row per epoch, prediction seconds per row)."""
    table = (
        pl.read_csv(ledger)
        .filter(
            (pl.col("status") == "ok")
            & (pl.col("train_rows") > 0)
            & (pl.col("epochs") > 0)
            & (pl.col("target_rows") > 0)
        )
        .sort("start_utc")
        .with_columns(order=pl.int_range(pl.len()).over("pid"), fits=pl.len().over("pid"))
        .filter((pl.col("order") > 0) | (pl.col("fits") == 1))
        .with_columns(base=pl.col("arm").str.split("_").list.first())
    )
    means = table.group_by("base", "train_rows", "epochs").agg(train=pl.col("train_seconds").mean())
    difference = (
        means.filter(pl.col("epochs") == 2)
        .join(means.filter(pl.col("epochs") == 1), on=["base", "train_rows"], suffix="_one")
        .with_columns(rate=(pl.col("train") - pl.col("train_one")) / pl.col("train_rows"))
        .filter(pl.col("rate") > 0)
        .group_by("base")
        .agg(pl.col("rate").max())
    )
    by_difference = {str(r["base"]): float(r["rate"]) for r in difference.iter_rows(named=True)}
    rates = table.group_by("base").agg(
        train=(pl.col("train_seconds") / (pl.col("train_rows") * pl.col("epochs"))).max(),
        predict=(pl.col("predict_seconds") / pl.col("target_rows")).max(),
    )
    return {
        str(r["base"]): (by_difference.get(str(r["base"]), float(r["train"])), float(r["predict"]))
        for r in rates.iter_rows(named=True)
    }


def full_rows() -> dict[str, tuple[int, int]]:
    """Return the (training, target) row counts of each refit at all six farms."""
    sites = pv_sites()
    frame = fit.load_frame(sites=sorted(sites["site"].to_list()), smoke=False)
    out = {}
    for refit in paths.REFITS:
        caps = paths.capacity_table(refit=refit, sites=sites)
        train, target = fit.split_rows(frame=frame, refit=refit, caps=caps, plants={}, smoke=False)
        out[f"{refit:%Y-%m-%d}"] = (train.height, target.height)
    return out


def main() -> None:
    """Print the pair's projection and exit 8 if it would cross the stop line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-ledger", type=Path, required=True)
    parser.add_argument("arms", nargs="+", choices=paths.FITTED_ARMS)
    args = parser.parse_args()
    paths.require_marker(
        phase=fit.phase_of(arm=args.arms[0], variant=None, smoke=False, check=None)
    )
    rates = smoke_rates(ledger=args.smoke_ledger)
    slowest = (max(r[0] for r in rates.values()), max(r[1] for r in rates.values()))
    rows = full_rows()
    projected = 0.0
    for arm in args.arms:
        train_rate, predict_rate = rates.get(arm, slowest)
        per_seed = sum(
            train_rate * train * old.EPOCHS + predict_rate * target
            for train, target in rows.values()
        )
        seconds = per_seed * len(paths.ARM_SEEDS[arm])
        projected += seconds / 3600
        print(f"arm {arm}: {seconds / 3600:.2f} GPU-process-hours projected", flush=True)
    used = paths.ledger_hours()
    total = used + projected
    print(
        f"ledger {used:.2f} h + pair {projected:.2f} h = {total:.2f} h; stop line "
        f"{paths.GPU_HOURS_STOP} h",
        flush=True,
    )
    if total > paths.GPU_HOURS_STOP:
        sys.exit(paths.BUDGET_EXIT_CODE)


if __name__ == "__main__":
    paths.guarded_main(main)
