"""Experiment 802: check that the only post-origin input of the oracle arms is the PV_Live pair.

Experiment 799's own look-ahead script (`e00799_lookahead.py`) checks every input of the rows
table that experiment 802 reads, and its reports sit in experiment 799's `lookahead/` folder.
This script adds three checks for the columns that experiment 802 joins:

- the oracle rows (rows plus `pv_live_generation_mw` and `pv_live_load_factor`) equal experiment
  799's rows in every other column, with the same row count and order;
- no PV_Live value is missing for any row, the placebo rows hold the values of another year's same
  calendar month, and no lit row's day-lag or week-lag slot holds the row's own true generation;
- every lag that the expected-input table reads for the PV_Live columns (the day lag and the week
  lag, each at its own hour) ends by the row's measured cutoff, which is before the origin, so the
  PV_Live values a lag slot carries were known at the origin.

Run it after the PV_Live download has passed `e00802_validate_pv_live.py`. It needs no review
marker. It exits non-zero on any violation, and writes `lookahead/pv_live.json` under the output
root, which the launcher requires:

```bash
PYTHONPATH=$(.venv/bin/python ml-experiments/00802-*/e00802_paths.py) \
    .venv/bin/python ml-experiments/00802-*/e00802_lookahead.py [--smoke]
```
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_settings import ORIGINS
from e00799_world import read_rows
from e00802_gate import (
    add_common_arguments,
    code_fingerprint,
    output_root,
    reference_dir,
    write_atomic,
)
from e00802_inputs import (
    add_pv_live,
    audit_oracle_rows,
    donor_range,
    placebo_donors,
    pv_live_hourly,
)
from e00802_settings import PLACEBO_SEED, PV_COLUMNS, SCORE_SEEDS, SETTINGS_BY_NAME

EXIT_VIOLATION: Final[int] = 1
REFERENCE_REPORTS: Final[tuple[str, ...]] = ("09utc", "training_targets")
"""Experiment 799's look-ahead reports this experiment's rows and targets rest on."""
LAG_TIME_COLUMNS: Final[tuple[str, ...]] = ("day_lag_time", "week_lag_time")
"""The rows' columns that name the time each lag slot reads."""
MIN_PLACEBO_DIFFERENCE_SHARE: Final[float] = 0.9
"""At least this share of the placebo's rows must differ from the oracle's value."""


def reference_problems(*, root: Path) -> list[str]:
    """Return the reasons experiment 799's look-ahead reports do not clear this experiment.

    Args:
        root: Experiment 799's output root.

    Returns:
        One message per missing or violated report.
    """
    problems = []
    for name in REFERENCE_REPORTS:
        path = root / "lookahead" / f"{name}.json"
        if not path.exists():
            problems.append(f"{path} is missing")
            continue
        report = json.loads(path.read_text())
        if report.get("violations") or report.get("violation"):
            problems.append(f"{path} records a violation")
    return problems


def lag_leak_count(*, oracle: pl.DataFrame, donors: dict[date, date]) -> dict[str, int]:
    """Count the lit rows whose lag slot reads the placebo's copy of the row's own target hour.

    A row's lag slot holds the placebo's value at the lag time of the same series, which is the PV
    of the donor date of the lag time's date. If that donor were the row's own date, the slot
    would hold the row's own true generation and hand the network the answer. The count compares
    where the slot's value comes from, not the value, because two different hours can share a
    value to three decimals by chance.

    Args:
        oracle: The oracle rows, with `local_date`, `day_lag_time`, and `week_lag_time`.
        donors: The placebo's donor of each local date.

    Returns:
        The number of lit rows that leak, by lag column.
    """
    shift = pl.DataFrame(
        {
            "local_date": list(donors),
            "shift_days": [(donor - day).days for day, donor in donors.items()],
        },
        schema={"local_date": pl.Date, "shift_days": pl.Int64},
    )
    dated = oracle.join(shift, on="local_date", how="left", maintain_order="left")
    source = dated.select(
        "series_id",
        pl.col("time").alias("lag_time"),
        (pl.col("time") + pl.duration(days=pl.col("shift_days"))).alias("lag_source_time"),
    )
    lit = oracle["pv_live_generation_mw"] > 1.0
    counts = {}
    for column in LAG_TIME_COLUMNS:
        joined = oracle.select("series_id", "time", pl.col(column).alias("lag_time")).join(
            source, on=["series_id", "lag_time"], how="left", maintain_order="left"
        )
        counts[column] = int(((joined["lag_source_time"] == joined["time"]) & lit).sum())
    return counts


def placebo_report(
    *,
    oracle: pl.DataFrame,
    placebo: pl.DataFrame,
    seed: int = PLACEBO_SEED,
    donor_range: tuple[date, date] | None = None,
) -> dict[str, Any]:
    """Check that the placebo borrows another year's PV_Live values and leaks nothing by a lag.

    Args:
        oracle: The oracle rows.
        placebo: The placebo rows.
        seed: The seed the placebo rows were built with.
        donor_range: The range the placebo rows were built with (see `placebo_donors`).

    Returns:
        The share of lit rows whose generation differs from the oracle's, the dates that borrow
        from themselves or from their own year, the leaking lit rows by lag column, and the
        violations.
    """
    donors = placebo_donors(
        dates=oracle["local_date"].unique().to_list(), seed=seed, donor_range=donor_range
    )
    own = sorted(str(day) for day, donor in donors.items() if donor.year == day.year)
    # A night hour is zero for both, so the share counts only hours the oracle lit.
    lit = oracle["pv_live_generation_mw"] > 1.0
    differs = float(
        pl.DataFrame(
            {"differs": oracle["pv_live_generation_mw"] != placebo["pv_live_generation_mw"]}
        )
        .filter(lit)
        .select(pl.col("differs").cast(pl.Float64).mean())
        .item()
    )
    leaks = lag_leak_count(oracle=oracle, donors=donors)
    violations = []
    if own:
        violations.append(f"dates that borrow from their own year: {own[:5]}")
    if differs < MIN_PLACEBO_DIFFERENCE_SHARE:
        violations.append(f"only {differs} of the lit rows differ from the oracle")
    if any(leaks.values()):
        violations.append(f"lit rows whose lag slot holds their own true generation: {leaks}")
    return {
        "share_of_lit_rows_that_differ": differs,
        "lag_slot_leaks": leaks,
        "violations": violations,
    }


def main() -> None:
    """Audit the oracle and placebo rows; exit non-zero on any violation."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = output_root(smoke=args.smoke, smoke_dir=args.smoke_dir)
    original = read_rows(settings=settings, root=reference_dir(), origin=ORIGINS[0])
    pv = pv_live_hourly()
    oracle = add_pv_live(rows=original, pv=pv)
    oracle_report = audit_oracle_rows(original=original, oracle=oracle)
    placebo_audits: list[dict[str, Any]] = []
    placebo_checks: list[dict[str, Any]] = []
    for seed in SCORE_SEEDS:
        placebo = add_pv_live(rows=original, pv=pv, placebo_seed=PLACEBO_SEED + seed)
        placebo_audits.append(audit_oracle_rows(original=original, oracle=placebo))
        placebo_checks.append(
            placebo_report(
                oracle=oracle,
                placebo=placebo,
                seed=PLACEBO_SEED + seed,
                donor_range=donor_range(pv=pv),
            )
            | {"seed": seed}
        )
    problems = reference_problems(root=reference_dir())
    middle = oracle.sort("time").select(
        "series_id", "time", "day_lag_time", "week_lag_time", "measured_cutoff", *PV_COLUMNS
    )
    example = middle.row(middle.height // 2, named=True)
    violations = [
        *oracle_report["violations"],
        *[violation for audit in placebo_audits for violation in audit["violations"]],
        *[violation for check in placebo_checks for violation in check["violations"]],
        *problems,
    ]
    report = {
        "code_fingerprint": code_fingerprint(),
        "rows": oracle.height,
        "post_origin_columns": oracle_report["post_origin_columns"],
        "oracle": oracle_report,
        "placebo": [
            audit | check for audit, check in zip(placebo_audits, placebo_checks, strict=True)
        ],
        "reference_problems": problems,
        "example": {column: str(value) for column, value in example.items()},
        "violations": violations,
    }
    print(json.dumps(report, indent=1, default=str))
    out = root / "lookahead"
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(path=out / "pv_live.json", text=json.dumps(report, indent=1, default=str) + "\n")
    if violations:
        print("Look-ahead check FAILED.", file=sys.stderr)
        sys.exit(EXIT_VIOLATION)
    print(
        f"Look-ahead check passed: the only post-origin inputs are {list(PV_COLUMNS)}.", flush=True
    )


if __name__ == "__main__":
    main()
