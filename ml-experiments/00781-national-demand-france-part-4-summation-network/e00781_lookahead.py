"""Experiment 781: the look-ahead test of every fold's rows, and its command-line run.

A fold's rows pass when, row by row:

- every training and held-out row reads a stored forecast made by experiment 779's chain of the
  row's own month (`source_month` equals the row's local month), and that month is before the
  fold's test month, so no training forecast saw its own month or any later one;
- the chain behind each stored forecast held out no day on or after the first day of its own month
  (`source_train_last_day`, the newest held-out day of its last training step), a check on the
  chain's training window that experiment 779's own embargo and look-ahead test make in full;
- every training and held-out target day is at least `embargo_days` (3) before the fold's first
  day, so the fold uses only data before the fold;
- every test row reads the chain of the test month itself, whose held-out days also end before
  that month;
- the temperature of every row comes from an ENS run no newer than `ens_run_days_before` (2) days
  before the target day, published (`ens_publication_delay_hours`, 9, after the run starts) by the
  origin, which is 08:00 UTC on the day before the target day.

The command-line run builds the rows of every development fold and seed from the real stored
forecasts, checks them, and writes `lookahead/counts.json` (rows checked per fold and seed, and one
example row). It needs every review marker, as every real entry point does.

Usage: `python e00781_lookahead.py` (or `--smoke`, which checks the first screen fold's training
rows and writes under the smoke folder).
"""

import argparse
import json
from datetime import timedelta
from typing import Final

import polars as pl
from e00779_gate import write_atomic
from e00779_world import month_start
from e00781_gate import add_common_arguments, check_months, gate_or_smoke, source_dir
from e00781_rows import FoldRows, context_rows, fold_rows, stored_forecasts
from e00781_settings import SETTINGS_BY_NAME, SumSettings

EXAMPLE_COLUMNS: Final[tuple[str, ...]] = (
    "time",
    "local_date",
    "source_month",
    "source_train_last_day",
    "ens_init_time",
    "origin_time",
)


class LookAheadError(AssertionError):
    """A 781 row reads a value that was not known when its forecast was made."""


def _ens_rules(*, settings: SumSettings) -> dict[str, pl.Expr]:
    """Return the rules on each row's ENS temperature."""
    country = settings.base.country
    origin = country.origins[0]
    permitted = (pl.col("local_date") - pl.duration(days=origin.ens_run_days_before)).cast(
        pl.Datetime("us")
    )
    origin_time = (pl.col("local_date") - pl.duration(days=1)).cast(
        pl.Datetime("us")
    ) + pl.duration(hours=origin.hour_utc)
    delay = pl.duration(hours=country.ens_publication_delay_hours)
    return {
        "ENS temperature read with a null run": pl.col("ens_init_time").is_null(),
        "ENS run newer than permitted": pl.col("ens_init_time") > permitted,
        "ENS run published after the origin": pl.col("ens_init_time") + delay > origin_time,
        "origin time differs from the origin rule": pl.col("origin_time") != origin_time,
    }


def _fail_counts(*, frame: pl.DataFrame, rules: dict[str, pl.Expr]) -> dict[str, int]:
    """Return how many rows break each rule, keeping only the rules that some row breaks."""
    if frame.is_empty():
        return {}
    counts = frame.select(
        **{label: rule.fill_null(value=True).sum() for label, rule in rules.items()}
    ).row(0, named=True)
    return {label: int(count) for label, count in counts.items() if count}


def assert_fold_rows(*, settings: SumSettings, rows: FoldRows) -> dict[str, int]:
    """Check every row of one fold against the look-ahead rules of the module docstring.

    Args:
        settings: The run settings.
        rows: The fold's rows.

    Returns:
        The number of training, held-out, and test rows checked.

    Raises:
        LookAheadError: If a row breaks a rule; the message counts the rows breaking each rule.
    """
    country = settings.base.country
    start = month_start(month=rows.month)
    local_month = pl.col("local_date").dt.strftime("%Y-%m")
    own_month_start = pl.col("local_date").dt.month_start()
    ens = _ens_rules(settings=settings)
    fitted = {
        "training forecast from the test month or later": pl.col("source_month") >= rows.month,
        "training forecast made by another month's chain": pl.col("source_month") != local_month,
        "source chain held out a day of its own month": pl.col("source_train_last_day")
        >= own_month_start,
        "source chain's held-out days unknown": pl.col("source_train_last_day").is_null(),
        "target day inside the embargo": pl.col("local_date")
        > pl.lit(start - timedelta(days=country.embargo_days)),
        **ens,
    }
    test = {
        "test forecast from another chain": pl.col("source_month") != rows.month,
        "test row outside the test month": local_month != rows.month,
        "test chain held out a day of its own month": pl.col("source_train_last_day")
        >= pl.lit(start),
        "test chain's held-out days unknown": pl.col("source_train_last_day").is_null(),
        "test row carries the actual load": pl.lit(value="actual_mw" in rows.test.columns),
        **ens,
    }
    failed = {
        f"{name}: {label}": count
        for name, frame, rules in (
            ("train", rows.train, fitted),
            ("held", rows.held, fitted),
            ("test", rows.test, test),
        )
        for label, count in _fail_counts(frame=frame, rules=rules).items()
    }
    if failed:
        msg = f"fold {rows.month} reads values not known at its origin: {failed}"
        raise LookAheadError(msg)
    return {"train": rows.train.height, "held": rows.held.height, "test": rows.test.height}


def main() -> None:
    """Check every development fold and seed, and write the counts and an example row."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    country = settings.base.country
    months = [country.screen_months[0]] if args.smoke else list(country.dev_months)
    check_months(settings=settings, months=months, sealed=args.sealed)
    context = context_rows(settings=settings, sealed=args.sealed)
    counts: dict[str, dict[str, int]] = {}
    example: dict[str, str] = {}
    for month in months:
        for seed in settings.seeds:
            sources = settings.source_months(month=month)
            forecasts = stored_forecasts(
                settings=settings,
                source_root=source_dir(settings=settings),
                months=sources if args.smoke else [*sources, month],
                seed=seed,
            )
            rows = fold_rows(settings=settings, forecasts=forecasts, context=context, month=month)
            counts[f"{month}_s{seed}"] = assert_fold_rows(settings=settings, rows=rows)
            if not example:
                example = {
                    key: str(value)
                    for key, value in rows.train.select(EXAMPLE_COLUMNS).row(-1, named=True).items()
                }
            print(f"{month} s{seed}: {counts[f'{month}_s{seed}']}", flush=True)
    print(f"Every row passed. Example training row: {example}", flush=True)
    write_atomic(
        path=root / "lookahead" / "counts.json",
        text=json.dumps({"counts": counts, "example_row": example}, indent=1),
    )


if __name__ == "__main__":
    main()
