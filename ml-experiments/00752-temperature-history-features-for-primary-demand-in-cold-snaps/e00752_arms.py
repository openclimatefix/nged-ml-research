# ruff: noqa: E501
"""Experiment 752: the arms, the refit months, the seeds, and the ENS-window rule (data only).

README. This module holds the one table that the runner, the phases script, and the scorer read. It
reads no file.

- **Arms.** R1 (experiment 677's step-5 network with CAMS columns at zero; no new column), TH (the 16
  temperature-history columns), THP (the same 16 columns from a donor day).
- **Months and seeds.** The primary readings use the 8 refit months 2025-11 to 2026-06: 9 seeds at
  2025-11 to 2026-03 and 3 seeds at 2026-04 to 2026-06 (162 fits). The pre-registered secondary
  readout (descriptive, outside the verdict) uses the replicate refit months 2024-12 to 2025-03 with
  3 seeds each (36 fits).
- **The ENS window.** Every arm trains stages 2 and 3 on one longer window, filled from experiment
  707's back-fill: for the refits 2025-11 to 2026-02 the window starts on 2023-09-01 (adding winter
  2023-24), and for every other refit it is the 730 days before the refit. `window_days` gives the
  number of days before the refit at which the window starts.
- **The gate.** The replay gate runs R1 once at 2026-02 on experiment 677's own 730-day window and
  inputs (`GATE_WINDOW_DAYS`), so it can be compared with experiment 704's stored `drop` forecast.
"""

from datetime import UTC, datetime
from typing import Final, Literal

ArmType = Literal["R1", "TH", "THP"]

ARMS: Final[tuple[ArmType, ...]] = ("R1", "TH", "THP")
N_NEW: Final[dict[str, int]] = {"R1": 0, "TH": 16, "THP": 16}
"""The number of columns the weather encoder gains in each arm."""
PRIMARY_MONTHS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
)  # fmt: skip
REPLICATE_MONTHS: Final[tuple[str, ...]] = ("2024-12", "2025-01", "2025-02", "2025-03")
ALL_MONTHS: Final[tuple[str, ...]] = (*REPLICATE_MONTHS, *PRIMARY_MONTHS)
SEEDS_9: Final[tuple[int, ...]] = tuple(range(9))
SEEDS_3: Final[tuple[int, ...]] = (0, 1, 2)
NINE_SEED_MONTHS: Final[frozenset[str]] = frozenset(
    {"2025-11", "2025-12", "2026-01", "2026-02", "2026-03"}
)
LONG_WINDOW_MONTHS: Final[frozenset[str]] = frozenset({"2025-11", "2025-12", "2026-01", "2026-02"})
LONG_WINDOW_FLOOR: Final = datetime(2023, 9, 1, tzinfo=UTC)
STANDARD_WINDOW_DAYS: Final = 730
GATE_MONTH: Final = "2026-02"
GATE_WINDOW_DAYS: Final = 730
SMOKE_MONTH: Final = "2026-01"
HOLDOUT_FIRST_DAY: Final = datetime(2026, 7, 1, tzinfo=UTC)
"""No scored valid time is on or after this date."""


def seeds_for(*, month: str) -> tuple[int, ...]:
    """Return the seeds of a refit month: 9 at 2025-11 to 2026-03, otherwise 3."""
    return SEEDS_9 if month in NINE_SEED_MONTHS else SEEDS_3


def month_start(*, month: str) -> datetime:
    """Return 00:00 UTC on the first day of a refit month."""
    year, mon = (int(v) for v in month.split("-"))
    return datetime(year, mon, 1, tzinfo=UTC)


def window_days(*, month: str, gate: bool = False) -> int:
    """Return how many days before the refit the ENS window starts.

    Args:
        month: The refit month.
        gate: True for the replay gate, which uses experiment 677's own window.

    Returns:
        730 for the gate and for every refit outside `LONG_WINDOW_MONTHS`; otherwise the days from
        2023-09-01 to the refit.
    """
    if gate or month not in LONG_WINDOW_MONTHS:
        return STANDARD_WINDOW_DAYS
    return (month_start(month=month) - LONG_WINDOW_FLOOR).days


def uses_backfill(*, month: str, gate: bool = False) -> bool:
    """Return True if the month's ENS window reads experiment 707's back-filled rows.

    The refits 2025-11 to 2026-02 start the window on 2023-09-01, and the replicate refits (2024-12
    to 2025-03) start 730 days before the refit, which is before 2024-04-01. The refits 2026-03 to
    2026-06 read experiment 677's own rows, as experiment 677 did.
    """
    return not gate and (month in LONG_WINDOW_MONTHS or month in REPLICATE_MONTHS)


def jobs(*, replicate: bool) -> list[tuple[str, str, tuple[int, ...]]]:
    """Return the fit jobs as (arm, month, seeds), month-major so a stop leaves whole months."""
    months = REPLICATE_MONTHS if replicate else PRIMARY_MONTHS
    return [(a, m, seeds_for(month=m)) for m in months for a in ARMS]


def n_fits(*, replicate: bool) -> int:
    """Return the number of fitted networks of a set of jobs."""
    return sum(len(s) for _, _, s in jobs(replicate=replicate))


if __name__ == "__main__":
    print("primary fits", n_fits(replicate=False), "replicate fits", n_fits(replicate=True))
    for month in ALL_MONTHS:
        print(month, "seeds", len(seeds_for(month=month)), "window days", window_days(month=month))
