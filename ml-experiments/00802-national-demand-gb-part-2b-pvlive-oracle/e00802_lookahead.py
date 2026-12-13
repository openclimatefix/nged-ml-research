"""Experiment 802: check that the only post-origin input of the oracle arms is the PV_Live pair.

Experiment 799's own look-ahead script (`e00799_lookahead.py`) checks every input of the rows
table that experiment 802 reads, and its reports sit in experiment 799's `lookahead/` folder.
This script adds three checks for the columns that experiment 802 joins:

- the oracle rows (rows plus `pv_live_generation_mw` and `pv_live_load_factor`) equal experiment
  799's rows in every other column, with the same row count and order;
- no PV_Live value is missing for any row, and the placebo rows hold another date's values;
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
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_settings import ORIGINS
from e00799_world import read_rows
from e00802_gate import add_common_arguments, output_root, reference_dir, write_atomic
from e00802_inputs import add_pv_live, audit_oracle_rows, placebo_donors, pv_live_hourly
from e00802_settings import PLACEBO_SEED, PV_COLUMNS, SETTINGS_BY_NAME

EXIT_VIOLATION: Final[int] = 1
REFERENCE_REPORTS: Final[tuple[str, ...]] = ("09utc", "training_targets")
"""Experiment 799's look-ahead reports this experiment's rows and targets rest on."""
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


def placebo_report(*, oracle: pl.DataFrame, placebo: pl.DataFrame) -> dict[str, Any]:
    """Check that the placebo borrows another date's PV_Live values, the same for every series.

    Args:
        oracle: The oracle rows.
        placebo: The placebo rows.

    Returns:
        The share of rows whose generation differs from the oracle's, the dates that borrow from
        themselves, and the violations.
    """
    donors = placebo_donors(dates=oracle["local_date"].unique().to_list(), seed=PLACEBO_SEED)
    own = sorted(str(day) for day, donor in donors.items() if donor == day)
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
    violations = []
    if own:
        violations.append(f"dates that borrow from themselves: {own[:5]}")
    if differs < MIN_PLACEBO_DIFFERENCE_SHARE:
        violations.append(f"only {differs} of the lit rows differ from the oracle")
    return {"share_of_lit_rows_that_differ": differs, "violations": violations}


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
    placebo = add_pv_live(rows=original, pv=pv, placebo_seed=PLACEBO_SEED)
    oracle_report = audit_oracle_rows(original=original, oracle=oracle)
    placebo_audit = audit_oracle_rows(original=original, oracle=placebo)
    placebo_check = placebo_report(oracle=oracle, placebo=placebo)
    problems = reference_problems(root=reference_dir())
    middle = oracle.sort("time").select(
        "series_id", "time", "day_lag_time", "week_lag_time", "measured_cutoff", *PV_COLUMNS
    )
    example = middle.row(middle.height // 2, named=True)
    violations = [
        *oracle_report["violations"],
        *placebo_audit["violations"],
        *placebo_check["violations"],
        *problems,
    ]
    report = {
        "rows": oracle.height,
        "post_origin_columns": oracle_report["post_origin_columns"],
        "oracle": oracle_report,
        "placebo": placebo_audit | placebo_check,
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
