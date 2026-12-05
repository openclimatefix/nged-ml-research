"""Experiment 757: the per-fold shift of the median in solar hours and at night (CPU, post hoc).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E755_ROOT` set to this experiment's root and `E00740_ROOT` set to `<757 data>/K` (`gpu.sh`
does, with `E757_ARM=K`). The script is post hoc and descriptive; it enters no verdict. It reads the
seed-mean forecasts of `S1` (experiment 753's stored arm S, the control), `SP` (experiment 755's
stored arm), and `K`, one model at a time, and prints for series 28 and each of the 8 selection
folds the number of primary rows (leads above 0 and up to 120 hours, valid times before
2026-07-01) and the mean difference of each of `SP` and `K` from the control's median forecast, in
MW, over solar hours (09:00 to 15:30 UTC valid time) and at night (before 06:00 and from 20:00 UTC
valid time). The night here is a fixed clock window, not the clear-sky daylight floor that the
shift script's night rows use.

Output: the text on stdout only; `run_score.sh` does not call this script, so run it through
`gpu.sh` and redirect the output to `<757 root>/logs/perfold_stdout.txt`.

Usage: python e00757_perfold.py
"""

from typing import Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00757_common as mine
import e00757_score as score
import numpy as np
import polars as pl

SERIES: Final[int] = 28
"""The series that decides the verdict."""
SOLAR_START_MINUTE: Final[int] = 9 * 60
SOLAR_END_MINUTE: Final[int] = 15 * 60 + 30
NIGHT_END_MINUTE: Final[int] = 6 * 60
NIGHT_START_MINUTE: Final[int] = 20 * 60
ARMS: Final[tuple[str, ...]] = ("SP", "K")
MEDIAN_AT: Final[int] = list(mine.DELIVERY_COLUMNS).index("q50")


def fold_shifts(
    *, month: str, seeds: tuple[int, ...], truth: pl.DataFrame, capacity: float
) -> tuple[int, dict[str, tuple[float, float]]]:
    """Return one fold's primary-row count and each arm's median shift from the control in MW.

    Args:
        month: The fold.
        seeds: The seeds to average.
        truth: The cleaned observed share of capacity.
        capacity: The series' effective capacity in MW.

    Returns:
        The number of primary rows, and for each arm the mean median shift in solar hours and at
        night, in MW.
    """
    fold = score.mean_fold(month=month, seeds=seeds, truth=truth, arms=ARMS)
    keys = fold.keys
    lead_minutes = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
    minute = (
        keys["valid_time"].dt.hour().cast(pl.Int32) * 60
        + keys["valid_time"].dt.minute().cast(pl.Int32)
    ).to_numpy()
    keep = (
        (keys["time_series_id"].to_numpy() == SERIES)
        & np.isfinite(fold.observed)
        & (lead_minutes > 0)
        & (lead_minutes <= mine.PRIMARY_MAX_HOURS * 60)
        & (keys["valid_time"] < s753.SELECTION_END_UTC).to_numpy()
    )
    solar = keep & (minute >= SOLAR_START_MINUTE) & (minute <= SOLAR_END_MINUTE)
    night = keep & ((minute < NIGHT_END_MINUTE) | (minute >= NIGHT_START_MINUTE))
    median = {
        model: np.sort(fold.quantiles[model][0], axis=1)[:, MEDIAN_AT] * capacity
        for model in (score.CONTROL, *ARMS)
    }
    shifts = {}
    for arm in ARMS:
        difference = median[arm] - median[score.CONTROL]
        shifts[arm] = (float(difference[solar].mean()), float(difference[night].mean()))
    return int(keep.sum()), shifts


def run() -> None:
    """Read each selection fold and print the per-fold shifts of series 28."""
    mine.bind_root(arm="K")
    score.check_roots()
    seeds = score.active_seeds()
    before = k740.shared_listing()
    with mine.listing_guard():
        truth, capacity = s753.truth_and_capacity()
        print(f"series {SERIES}, effective capacity {capacity[SERIES]:.3f} MW")
        for month in mine.SELECTION_MONTHS:
            rows, shifts = fold_shifts(
                month=month, seeds=seeds, truth=truth, capacity=capacity[SERIES]
            )
            text = "; ".join(
                f"{arm} minus S1 solar {solar:+.2f} night {night:+.2f}"
                for arm, (solar, night) in shifts.items()
            )
            print(f"{month} rows {rows}; {text}", flush=True)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Run the per-fold shifts under experiment 740's failure guard."""
    raise SystemExit(k740.run_guarded(phase="perfold 757", arm="K", main=run))


if __name__ == "__main__":
    main()
