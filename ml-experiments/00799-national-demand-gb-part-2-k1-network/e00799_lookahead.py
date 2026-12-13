"""Experiment 799: check, row by row, that no input row reads data from after its origin.

The rules live in `e00799_world.known_at_origin_rules`, so the chains and this script apply the
same checks. For each origin, with origin time `O` and measured cutoff `C = O - measured_lag_hours`:

- the ENS run is no newer than the permitted run, was published by `O`, and the row's lead is its
  valid time minus the run;
- the temperature-history columns read no run newer than the row's run;
- the solar capacity, the wind capacity, and the NESO embedded forecast were issued by `O`;
- the day lag and the week lag end by `C`, were published by `O`, and read ENS weather published
  by `O`;
- the target hour is after `O`, and `O` follows the origin rule.

Every provenance column is taken from the rows a value actually read, and every rule fails where a
value was read but its provenance column is null. A second check applies the training-target rule
to the first and last fold of each stage: every target of an hour that ends by the fold's cutoff
was published by the cutoff.

Run on the workstation after `e00799_world.py build`. It needs no review marker, so it runs on a
`--smoke` build for the code review, and again on the real build after the markers exist:

```bash
.venv/bin/python ml-experiments/<this folder>/e00799_lookahead.py [--smoke]
```

The script prints one example row of each origin, every provenance column beside its limit, and
exits non-zero if any rule is violated. It writes `lookahead/<origin>.json` under the output root.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Final

from e00799_gate import add_common_arguments, output_root, write_atomic
from e00799_settings import ORIGINS, SETTINGS_BY_NAME, RunSettings, training_cutoff
from e00799_world import (
    LAG_WEATHER_COLUMNS,
    OriginError,
    add_lag_weather_init,
    apply_training_targets,
    assert_targets_known_at_cutoff,
    known_at_origin_rules,
    read_rows,
    read_vintages,
    violation_counts,
)

EXIT_VIOLATION: Final[int] = 1
PROVENANCE_COLUMNS: Final[tuple[str, ...]] = (
    "origin_time",
    "measured_cutoff",
    "ens_init_time",
    "ens_available_at",
    "history_newest_init",
    "solar_capacity_issue_time",
    "wind_capacity_issue_time",
    "embedded_issue_time",
    "day_lag_end",
    "day_lag_published_at",
    "day_lag_weather_init",
    "week_lag_end",
    "week_lag_published_at",
    "week_lag_weather_init",
)
"""The provenance columns printed for the example row."""
TARGET_CHECK_MONTHS: Final[int] = 2
"""How many folds at each end of the development months get the training-target check."""


def check_origin(*, settings: RunSettings, root: Path, origin_name: str) -> dict[str, object]:
    """Apply every rule to one origin's rows, and print the example row.

    Args:
        settings: The run settings.
        root: The output root holding the rows table.
        origin_name: The origin's name.

    Returns:
        The report: the row count, the violation counts, and the example row.
    """
    origin = next(origin for origin in ORIGINS if origin.name == origin_name)
    stored = read_rows(settings=settings, root=root, origin=origin)
    rows = add_lag_weather_init(rows=stored.drop(*LAG_WEATHER_COLUMNS, strict=False))
    rules = known_at_origin_rules(settings=settings, origin=origin)
    failed = violation_counts(rows=rows, rules=rules)
    example = rows.sort("time").select(
        [column for column in PROVENANCE_COLUMNS if column in rows.columns]
    )
    middle = example.row(example.height // 2, named=True)
    print(f"--- {origin.name}: {rows.height} rows, {len(rules)} rules ---", flush=True)
    for column, value in middle.items():
        print(f"  {column}: {value}")
    print(f"  violations: {failed or 'none'}", flush=True)
    return {
        "origin": origin.name,
        "rows": rows.height,
        "rules": sorted(rules),
        "violations": failed,
        "example": {column: str(value) for column, value in middle.items()},
    }


def check_training_targets(*, settings: RunSettings, root: Path) -> dict[str, object]:
    """Check the training-target rule on the folds at both ends of the development months.

    Args:
        settings: The run settings.
        root: The output root holding the vintages and rows tables.

    Returns:
        The months checked and the first violation, or None.
    """
    vintages = read_vintages(root=root)
    rows = read_rows(settings=settings, root=root, origin=ORIGINS[0]).select(
        "series_id", "time", "target_mw"
    )
    months = settings.country.dev_months
    checked = [*months[:TARGET_CHECK_MONTHS], *months[-TARGET_CHECK_MONTHS:]]
    problem = None
    for month in checked:
        cutoff = datetime.combine(training_cutoff(month=month), datetime.min.time())
        frame = apply_training_targets(frame=rows, vintages=vintages, cutoff=cutoff)
        try:
            assert_targets_known_at_cutoff(frame=frame, cutoff=cutoff)
        except OriginError as error:
            problem = f"{month}: {error}"
            break
        print(f"Training targets of {month} were published by {cutoff}.", flush=True)
    return {"months": checked, "violation": problem}


def main() -> None:
    """Check every origin and the training targets; exit non-zero on any violation."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = output_root(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    reports = [
        check_origin(settings=settings, root=root, origin_name=origin.name) for origin in ORIGINS
    ]
    targets = check_training_targets(settings=settings, root=root)
    out = root / "lookahead"
    out.mkdir(parents=True, exist_ok=True)
    for report in reports:
        write_atomic(
            path=out / f"{report['origin']}.json", text=json.dumps(report, indent=1) + "\n"
        )
    write_atomic(path=out / "training_targets.json", text=json.dumps(targets, indent=1) + "\n")
    if any(report["violations"] for report in reports) or targets["violation"]:
        print("Look-ahead check FAILED.", file=sys.stderr)
        sys.exit(EXIT_VIOLATION)
    print("Look-ahead check passed.", flush=True)


if __name__ == "__main__":
    main()
