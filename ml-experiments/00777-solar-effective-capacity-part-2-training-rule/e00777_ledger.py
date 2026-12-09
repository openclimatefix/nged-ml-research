# ruff: noqa: E402
"""Project a pair of fit processes' GPU-process-hours from the smoke ledger, before they start.

The smoke test's ledger (`<smoke folder>/gpu_ledger.csv`) gives each arm's seconds per training
row per epoch. A full fit of the arm takes that rate times the refit's training rows times 20
epochs, summed over the arm's seeds and the three refits. The pair's projection plus the hours
the main ledger already holds is compared with the stop line of 15.0 GPU-process-hours; above
it the script exits with `BUDGET_EXIT_CODE` (8), and `e00777_phases.sh` does not start the pair.
An arm that is absent from the smoke ledger takes the slowest smoke rate of any arm.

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


def smoke_rates(*, ledger: Path) -> dict[str, float]:
    """Return each arm's seconds per training row per epoch in the smoke ledger."""
    table = pl.read_csv(ledger).filter(
        (pl.col("status") == "ok") & (pl.col("train_rows") > 0) & (pl.col("epochs") > 0)
    )
    rates = table.group_by("arm").agg(
        rate=(pl.col("seconds") / (pl.col("train_rows") * pl.col("epochs"))).max()
    )
    return {str(r["arm"]): float(r["rate"]) for r in rates.iter_rows(named=True)}


def full_training_rows() -> dict[str, int]:
    """Return the training-row count of each refit at all six farms."""
    sites = pv_sites()
    frame = fit.load_frame(sites=sorted(sites["site"].to_list()), smoke=False)
    out = {}
    for refit in paths.REFITS:
        caps = paths.capacity_table(refit=refit, sites=sites)
        train, _ = fit.split_rows(frame=frame, refit=refit, caps=caps, plants={}, smoke=False)
        out[f"{refit:%Y-%m-%d}"] = train.height
    return out


def main() -> None:
    """Print the pair's projection and exit 8 if it would cross the stop line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-ledger", type=Path, required=True)
    parser.add_argument("arms", nargs="+", choices=paths.FITTED_ARMS)
    args = parser.parse_args()
    rates = smoke_rates(ledger=args.smoke_ledger)
    slowest = max(rates.values())
    rows = full_training_rows()
    projected = 0.0
    for arm in args.arms:
        rate = rates.get(arm, slowest)
        seconds = sum(rate * n * old.EPOCHS for n in rows.values()) * len(paths.ARM_SEEDS[arm])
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
