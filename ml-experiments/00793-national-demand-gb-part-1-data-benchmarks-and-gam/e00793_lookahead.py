"""Experiment 793: the look-ahead rules, asserted row by row on every forecast frame.

Each rule is a Polars expression that must be true on every row; a null where a value is required
counts as a failure. The limits are computed per row from `local_date` (the target day) and
`origin` (the origin's name), so a frame mixing origins is checked correctly:

- `origin_time`: `hour_utc` on the UTC day before the target day;
- `measured_cutoff`: the origin minus `measured_lag_hours`;
- `permitted_run`: 00:00 UTC `ens_run_days_before` days before the target day;
- `target_day_start`: 00:00 UTC on the target day.

The GAM rules (`gam_rules`) cover INDO (each lag ends by the cutoff and was published by the
origin), ENS (the run read is at or before the permitted run and was committed to Dynamical's
store by the origin), the correction (ERA5 at least `era5_correction_gap_days` before the target
day), the training rows (targets by the fold's target cutoff, ERA5 at least `era5_training_gap_days`
before the fold's first day), the filter state (features known by the cutoff), and NESO's embedded
capacity (issued by the origin, except the declared exception before the archive). The benchmark
rules cover NESO's NDF (published by the decision time), the debiasing window, the last-week lag,
and the regional settlement runs (published by the origin).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl
from e00793_settings import GB_793


class LookaheadError(AssertionError):
    """A row reads a value that was not known at its origin."""


@dataclass(frozen=True)
class Rule:
    """One look-ahead rule: a name, the expression every row must satisfy, and its columns."""

    name: str
    holds: pl.Expr
    columns: tuple[str, ...]


def _per_origin(attribute: str) -> pl.Expr:
    """Return an origin attribute per row, from the row's `origin` name."""
    mapping = {origin.name: getattr(origin, attribute) for origin in GB_793.origins}
    return pl.col("origin").replace_strict(mapping, return_dtype=pl.Int64)


def with_limits(frame: pl.DataFrame) -> pl.DataFrame:
    """Add `origin_time`, `measured_cutoff`, `permitted_run`, and `target_day_start` per row.

    Args:
        frame: Rows with `local_date` and `origin`.

    Returns:
        The rows with the four limits.
    """
    day_start = pl.col("local_date").cast(pl.Datetime("us"))
    origin_time = day_start - pl.duration(days=1) + pl.duration(hours=_per_origin("hour_utc"))
    return frame.with_columns(
        origin_time=origin_time,
        measured_cutoff=origin_time - pl.duration(hours=GB_793.measured_lag_hours),
        permitted_run=day_start - pl.duration(days=_per_origin("ens_run_days_before")),
        target_day_start=day_start,
    )


def _not_after(column: str, limit: pl.Expr) -> pl.Expr:
    """Return whether a column is present and at or before a limit."""
    return pl.col(column).is_not_null() & (pl.col(column) <= limit)


def _null_or_not_after(column: str, limit: pl.Expr) -> pl.Expr:
    """Return whether a column is null or at or before a limit."""
    return pl.col(column).is_null() | (pl.col(column) <= limit)


def gam_rules() -> list[Rule]:
    """Return the rules every scored GAM row must satisfy."""
    first = pl.col("fold_first_day").cast(pl.Datetime("us"))
    cutoff = pl.col("measured_cutoff")
    return [
        Rule("load1d ends by the cutoff", _not_after("load1d_end", cutoff), ("load1d_end",)),
        Rule(
            "load1d was published by the origin",
            _not_after("load1d_publish_time", pl.col("origin_time")),
            ("load1d_publish_time",),
        ),
        Rule("load1w ends by the cutoff", _not_after("load1w_end", cutoff), ("load1w_end",)),
        Rule(
            "the ENS run is at or before the permitted run",
            _not_after("ens_init_time", pl.col("permitted_run")),
            ("ens_init_time",),
        ),
        Rule(
            "the ENS run was committed by the origin",
            _not_after("ens_available_at", pl.col("origin_time")),
            ("ens_available_at",),
        ),
        Rule(
            "the ENS correction reads ERA5 at least 8 days before the target day",
            _not_after(
                "correction_window_end",
                pl.col("target_day_start") - pl.duration(days=GB_793.era5_correction_gap_days),
            ),
            ("correction_window_end",),
        ),
        Rule(
            "the forecast path reads ERA5 at least 7 days before the fold",
            _null_or_not_after(
                "path_era5_end", first - pl.duration(days=GB_793.era5_training_gap_days)
            ),
            ("path_era5_end",),
        ),
        Rule(
            "training rows read ERA5 at least 7 days before the fold",
            _null_or_not_after(
                "train_era5_end", first - pl.duration(days=GB_793.era5_training_gap_days)
            ),
            ("train_era5_end",),
        ),
        Rule(
            "training targets end by the fold's target cutoff",
            _not_after("train_target_end", first - pl.duration(days=GB_793.target_cutoff_days)),
            ("train_target_end",),
        ),
        Rule(
            "training features were known by the fold's target cutoff",
            _not_after("train_features_end", first - pl.duration(days=GB_793.target_cutoff_days)),
            ("train_features_end",),
        ),
        Rule(
            "the filter state holds only rows known by the cutoff",
            (pl.col("states_used") == 0)
            | (_not_after("filter_features_end", cutoff) & _not_after("filter_row_end", cutoff)),
            ("states_used", "filter_features_end", "filter_row_end"),
        ),
        Rule(
            "the smoothers start from a row known by the cutoff",
            _not_after("smoother_start_end", cutoff),
            ("smoother_start_end",),
        ),
        Rule(
            "the embedded capacity was issued by the origin",
            ~pl.col("capacity_from_archive")
            | _not_after("capacity_issue_time", pl.col("origin_time")),
            ("capacity_from_archive", "capacity_issue_time"),
        ),
        Rule(
            "every forecast hour has ENS weather",
            pl.col("forecast_weather_missing") == 0,
            ("forecast_weather_missing",),
        ),
    ]


def benchmark_rules() -> list[Rule]:
    """Return the rules every scored national benchmark row must satisfy."""
    return [
        Rule(
            "NESO's issue was published by the decision time",
            _not_after("ndf_publish_time", pl.col("decision_time")),
            ("ndf_publish_time", "decision_time"),
        ),
        Rule(
            "the debiasing window ends 2 days before the target day",
            _null_or_not_after(
                "debias_window_end",
                pl.col("target_day_start") - pl.duration(days=GB_793.debias_gap_days - 1),
            ),
            ("debias_window_end",),
        ),
        Rule(
            "the last-week value was published by the origin",
            _null_or_not_after("last_week_publish_time", pl.col("origin_time")),
            ("last_week_publish_time",),
        ),
        Rule(
            "the climatology's training rows end by the fold's target cutoff",
            _null_or_not_after(
                "climatology_train_end",
                pl.col("fold_first_day").cast(pl.Datetime("us"))
                - pl.duration(days=GB_793.target_cutoff_days),
            ),
            ("climatology_train_end",),
        ),
    ]


def regional_rules() -> list[Rule]:
    """Return the rules every regional benchmark row must satisfy."""
    return [
        Rule(
            "the settlement run read was published by the origin",
            _null_or_not_after("lag_published_at", pl.col("origin_time")),
            ("lag_published_at",),
        ),
        Rule(
            "the climatology read runs published by the fold's target cutoff",
            _null_or_not_after(
                "climatology_vintage",
                pl.col("fold_first_day").cast(pl.Datetime("us"))
                - pl.duration(days=GB_793.target_cutoff_days),
            ),
            ("climatology_vintage",),
        ),
    ]


MAX_EXAMPLES: Final[int] = 3


def check_frame(*, frame: pl.DataFrame, rules: list[Rule]) -> pl.DataFrame:
    """Assert every rule on every row.

    Args:
        frame: Rows with `local_date`, `origin`, and the rules' columns.
        rules: The rules.

    Returns:
        The frame with its limits.

    Raises:
        LookaheadError: If a rule's column is missing, or a row breaks a rule.
    """
    limited = with_limits(frame)
    failures = []
    for rule in rules:
        absent = [column for column in rule.columns if column not in limited.columns]
        if absent:
            failures.append(f"{rule.name}: columns {absent} are missing")
            continue
        broken = limited.filter(~rule.holds.fill_null(value=False))
        if broken.height:
            example = broken.select("local_date", "origin", *rule.columns).head(MAX_EXAMPLES)
            failures.append(f"{rule.name}: {broken.height} rows, e.g. {example.rows()}")
    if failures:
        raise LookaheadError("; ".join(failures))
    return limited


def check_gam_frame(*, frame: pl.DataFrame, tables: Path) -> None:
    """Assert the GAM rules, and that each run read is the run the origin table chose.

    Args:
        frame: A fold's output.
        tables: The tables folder.

    Raises:
        LookaheadError: If a rule fails or a row's run differs from its origin table's run.
    """
    check_frame(frame=frame, rules=gam_rules())
    for origin_name in frame["origin"].unique().to_list():
        chosen = pl.read_parquet(tables / f"origins_{origin_name}.parquet").select(
            "local_date", chosen="ens_init_time"
        )
        rows = frame.filter(pl.col("origin") == origin_name).join(
            chosen, on="local_date", how="left"
        )
        if (rows["ens_init_time"] != rows["chosen"]).any():
            msg = f"{origin_name}: a row read a run its origin table did not choose"
            raise LookaheadError(msg)
