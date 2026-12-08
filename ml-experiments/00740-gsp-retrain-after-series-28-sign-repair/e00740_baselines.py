"""Experiment 740: the climatology and the manual heuristic for each arm, fold, and row set (CPU).

Both baselines forecast the same rows as the arm's network: the keys of the arm's seed-0 forecast
of the fold (`seed_preds` for the test month, `seed_preds_val` for the validation rows of a smoke
run). Each baseline sees the arm's own cleaned power (experiment 669's cleaning, in the arm's sign
convention, as a share of effective capacity), so arm R's baselines carry the repaired sign and arm
W's the wrong one.

- **Climatology.** The production `ClimatologyForecaster`, trained per fold on the cleaned power
  with valid time in (month start minus 730 days, month start minus 3.5 hours], the window the
  fold's network trains on.
- **Manual heuristic.** The production `ManualHeuristicForecaster`'s 13 lags (6 weekly lags of 168
  to 1008 hours, 7 annual lags of 49 to 55 weeks), each one member. A member is dropped when its
  analogue half-hour (valid time minus the lag) is later than the native origin minus 3.5 hours,
  the cap every power reading of the network obeys, or when the analogue has no cleaned power.

The quantiles are the members' linear quantiles at the 13 delivery levels and the 11 research
levels, written to `arm_X/baselines/{rows}/{name}/{month}.parquet`.

Usage: python e00740_baselines.py --arm {R|W} [--months ...] [--rows {test|validation}] [--smoke]
"""

import argparse
import os
from datetime import UTC, datetime, timedelta
from typing import Final

import e00740_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
CLIMATOLOGY_DAYS: Final[int] = 730
LAG_CAP: Final[timedelta] = timedelta(hours=3.5)
LAGS_HOURS: Final[list[int]] = sorted(
    [*range(168, 1009, 168), *(weeks * 168 for weeks in range(49, 56))]
)
"""The 13 power lags of the production `conf/model/manual_heuristic.yaml` (as experiment 701)."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke else list(mine.MONTHS)
    return args


def truth_frame() -> pl.DataFrame:
    """Return the installed arm's cleaned power (share of capacity) as a long frame, NaN dropped."""
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    clean, _, sites = mine.cleaned_truth()
    parts = []
    for series, site in sites.items():
        values = clean[site]
        times = prep422.GRID_START_US + np.arange(len(values), dtype=np.int64) * prep422.STEP_US
        keep = np.isfinite(values)
        parts.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([series] * int(keep.sum()), dtype=pl.Int32),
                    "valid_time": pl.Series(times[keep]).cast(pl.Datetime("us", "UTC")),
                    "power": pl.Series(values[keep], dtype=pl.Float32),
                }
            )
        )
    return pl.concat(parts)


def keys_of(*, arm: mine.ArmType, month: str, rows: str) -> pl.DataFrame:
    """Return the forecast keys of the arm's seed-0 network forecast of the fold."""
    folder = "seed_preds" if rows == "test" else "seed_preds_val"
    path = mine.arm_root(arm=arm) / "work" / mine.GROUP / folder / mine.TAG / f"{month}_s0.parquet"
    return pl.read_parquet(path, columns=KEYS).with_columns(pl.col("time_series_id").cast(pl.Int32))


def quantiles_of(*, members: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """Return the members' linear quantiles at 13 and 11 levels per key (null without members)."""
    levels = dict(zip(mine.DELIVERY_COLUMNS, _delivery_levels(), strict=True))
    levels |= dict(zip(mine.RESEARCH_COLUMNS, mine.RESEARCH_LEVELS, strict=True))
    table = members.group_by(KEYS).agg(
        *[
            pl.col("power_fcst").quantile(level, "linear").alias(name)
            for name, level in levels.items()
        ],
        members=pl.len(),
    )
    return keys.join(table, on=KEYS, how="left", validate="1:1").sort(KEYS)


def _delivery_levels() -> list[float]:
    """Return NGED's 13 delivery levels from the production contract."""
    from contracts.common import DELIVERY_QUANTILES  # ty: ignore[unresolved-import]

    return [float(q) for q in DELIVERY_QUANTILES]


def climatology(*, truth: pl.DataFrame, keys: pl.DataFrame, month: str) -> pl.DataFrame:
    """Return the production climatology's members, trained on the fold's earlier power."""
    from baseline_forecasters.climatology import (  # ty: ignore[unresolved-import]
        ClimatologyForecaster,
    )
    from ml_core import BaseForecasterConfig  # ty: ignore[unresolved-import]

    start = datetime.strptime(month, "%Y-%m").replace(tzinfo=UTC)
    train = truth.filter(
        pl.col("valid_time") > start - timedelta(days=CLIMATOLOGY_DAYS),
        pl.col("valid_time") <= start - LAG_CAP,
    )
    forecaster = ClimatologyForecaster(BaseForecasterConfig(selected_features=set()))
    forecaster.train(
        data=train.lazy(),  # ty: ignore[invalid-argument-type]
        time_series_ids=sorted(train["time_series_id"].unique().to_list()),
    )
    out = forecaster.predict(keys.lazy())  # ty: ignore[invalid-argument-type]
    return pl.DataFrame(out).select(*KEYS, "ensemble_member", "power_fcst")


def manual_heuristic(*, truth: pl.DataFrame, keys: pl.DataFrame, month: str) -> pl.DataFrame:
    """Return the manual heuristic's members: one per lag whose analogue was known at the origin."""
    from baseline_forecasters.manual_heuristic import (  # ty: ignore[unresolved-import]
        ManualHeuristicForecaster,
    )
    from ml_core import BaseForecasterConfig  # ty: ignore[unresolved-import]

    forecaster = ManualHeuristicForecaster(
        BaseForecasterConfig(selected_features={f"power_lag_{h}h" for h in LAGS_HOURS})
    )
    lags = list(forecaster._lag_hours)
    if lags != LAGS_HOURS:
        msg = f"the manual heuristic parses its lags as {lags}"
        raise mine.IsolationError(msg)
    pieces = []
    for member, hours in enumerate(lags):
        shifted = truth.select(
            "time_series_id",
            valid_time=pl.col("valid_time") + pl.duration(hours=hours),
            power_fcst=pl.col("power"),
        )
        known = pl.col("valid_time") - pl.duration(hours=hours) <= pl.col(
            "power_fcst_init_time"
        ) - pl.duration(minutes=int(LAG_CAP.total_seconds() // 60))
        pieces.append(
            keys.filter(known)
            .join(shifted, on=["time_series_id", "valid_time"], how="inner")
            .with_columns(ensemble_member=pl.lit(member, dtype=pl.Int8))
        )
    return pl.concat(pieces)


def run(*, args: argparse.Namespace) -> None:
    """Build both baselines for every requested fold of the arm."""
    arm: mine.ArmType = args.arm
    out_root = mine.arm_root(arm=arm) / "baselines" / args.rows
    mine.gate_phase(marker="smoke_review", smoke=args.smoke, writes=out_root)
    os.environ["E00669_HIDE"] = "0"
    mine.install_arm(arm=arm)
    truth = truth_frame()
    for month in args.months:
        keys = keys_of(arm=arm, month=month, rows=args.rows)
        for name, build in (("climatology", climatology), ("manual_heuristic", manual_heuristic)):
            members = build(truth=truth, keys=keys, month=month)
            table = quantiles_of(members=members, keys=keys)
            empty = table["members"].is_null().sum()
            if empty and args.rows == "test":
                msg = f"{name} {month}: {empty:,} test rows have no members"
                raise mine.IsolationError(msg)
            target = out_root / name / f"{month}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            table.write_parquet(temporary)
            temporary.replace(target)
            print(f"arm {arm} {name} {month}: {table.height:,} rows, {empty:,} without members")


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    args = parse_args()
    raise SystemExit(
        mine.run_guarded(phase=f"baselines {args.rows}", arm=args.arm, main=lambda: run(args=args))
    )


if __name__ == "__main__":
    main()
