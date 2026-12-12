"""Experiment 779: run one chain, one arm × fold × seed, and store everything it produced.

A chain builds the rows of its arm's origin from experiment 778's tables, checks that every input
was known at the origin, trains the arm's steps (`e00779_settings.Arm.steps`), and forecasts the
test month for France and all 12 regions. It also forecasts the held-out rows of its last step,
which a smoke run's scorer reads instead of the test month. A `--smoke` run forecasts the held-out
rows only and never reads a test month's rows.

Outputs, in `chains/<arm>/<month>/s<seed>/` under the output root:

- `model_<step>.pt`: the state dict after each step, and `summary.json`: the layout, the
  standardiser, the target scale, the knot count, the row counts, each step's result, the device,
  the peak GPU memory, and the seconds;
- `losses.json`: each step's training and held-out loss per epoch, and the kept epoch;
- `predictions.parquet`: `series_id`, `time`, `valid_time` (UTC), `local_date`, `row_kind`
  (`test` or `val`), `target_mw`, and the 11 quantiles `q01` to `q99`, in MW;
- `done.json`, written last.

The folder is written under a temporary name and renamed into place, so an interrupted chain
leaves no folder, and a rerun skips a chain whose `done.json` exists. A chain that raises writes
`s<seed>.failure.json` beside the folder (the exception message and the traceback) and exits with
`EXIT_CHAIN_FAILED`.

Usage:

```bash
python e00779_chain.py --arm k1 --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00779_chain.py --arm k1 --month 2026-01 --seed 0 --smoke --max-epochs 1 [--limit-days 60]
```
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
import torch
from e00778_gate import month_bounds
from e00779_gate import (
    EXIT_CHAIN_FAILED,
    add_common_arguments,
    chain_dir,
    check_months,
    failure_path,
    gate_or_smoke,
    input_tables,
    write_atomic,
)
from e00779_model import FranceK1, Widths
from e00779_settings import QUANTILE_LEVELS, SETTINGS_BY_NAME, Arm, RunSettings, Step
from e00779_train import StepResult, Tensors, forecast, train_step
from e00779_world import (
    STATION_WEATHER,
    Layout,
    Standardiser,
    TargetScale,
    assert_known_at_origin,
    build_arrays,
    build_grid,
    ens_frame,
    expected_table,
    fit_standardiser,
    fit_target_scale,
    knot_count,
    layout_for,
    select_rows,
    station_frame,
    test_rows,
)

QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"q{round(level * 100):02d}" for level in QUANTILE_LEVELS
)
"""The quantile columns of a chain's predictions, `q01` to `q99`."""
GRID_MARGIN_DAYS: Final[int] = 9
"""The grid starts this many days before the first training day, so every lag has an hour."""


def _limit(*, rows: pl.DataFrame, limit_days: int | None) -> pl.DataFrame:
    """Keep the rows of the newest `limit_days` target days, for a CPU smoke on a tiny slice."""
    if limit_days is None or rows.is_empty():
        return rows
    newest = rows["local_date"].max()
    if newest is None:
        return rows
    return rows.filter(pl.col("local_date") > pl.lit(newest) - pl.duration(days=limit_days))


def _frames(
    *, settings: RunSettings, arm: Arm, month: str
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Build the ENS rows of the arm's origin, and the station rows if the arm pre-trains.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.

    Returns:
        The ENS rows up to the end of the test month, and the station rows or None.
    """
    country = settings.country
    origin = country.origin(name=arm.origin)
    tables = input_tables(settings=settings)
    last_day = month_bounds(month=month)[1]
    first_day = settings.station_first_day if arm.station_pretraining else settings.ens_first_day
    first = datetime.combine(first_day - timedelta(days=GRID_MARGIN_DAYS), datetime.min.time())
    last = datetime.combine(last_day + timedelta(days=1), datetime.min.time())
    grid = build_grid(settings=settings, tables=tables, first=first, last=last)
    ens = ens_frame(settings=settings, tables=tables, origin=origin, grid=grid).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=settings, origin=origin, frame=ens, ens=True)
    station = None
    if arm.station_pretraining:
        station = station_frame(settings=settings, tables=tables, origin=origin, grid=grid).filter(
            pl.col("local_date") <= last_day
        )
        assert_known_at_origin(settings=settings, origin=origin, frame=station, ens=False)
    return ens, station


def _standardiser(
    *,
    arm: Arm,
    step: Step,
    layout: Layout,
    train: pl.DataFrame,
    previous: Standardiser | None,
) -> Standardiser:
    """Return the step's standardiser: fitted on the first step, reused after.

    The station control's ENS steps fit the mixer columns on the ENS rows and read the two
    weather-encoder columns with the station statistics, so the frozen encoder sees the same
    scale in degrees Celsius.

    Args:
        arm: The arm.
        step: The step.
        layout: The step's layout.
        train: The step's training rows.
        previous: The previous step's standardiser, or None at the first step.

    Returns:
        The standardiser of every column of the layout.
    """
    if previous is not None and all(column in previous for column in layout.features):
        return previous
    fitted = fit_standardiser(frame=train, columns=layout.features)
    if arm.station_pretraining and previous is not None and step.rows != "station":
        for ens_column, station_column in STATION_WEATHER.items():
            fitted[ens_column] = previous[station_column]
    return fitted


def _predict(
    *,
    settings: RunSettings,
    model: FranceK1,
    ens: pl.DataFrame,
    pieces: list[tuple[str, pl.DataFrame]],
    layout: Layout,
    standardiser: Standardiser,
    scale: TargetScale,
    device: str,
    counts: dict[str, int],
) -> list[pl.DataFrame]:
    """Forecast each row set with the trained network, and count its imputed rows.

    Args:
        settings: The run settings.
        model: The trained network.
        ens: Every ENS row of the arm's origin, from which the expected-input table is built.
        pieces: Each row kind (`val` or `test`) with its rows.
        layout: The last step's layout.
        standardiser: The last step's standardiser.
        scale: The target scale.
        device: The torch device.
        counts: The chain's counts, to which `<kind>_imputed_rows` is added.

    Returns:
        One predictions frame per row set.
    """
    table, table_start = expected_table(
        rows=ens, layout=layout, standardiser=standardiser, country=settings.country
    )
    model.table = torch.from_numpy(table).to(device)
    model.pretraining = False
    model.use_widths(widths=Widths.of(layout=layout))
    predictions = []
    for kind, rows in pieces:
        arrays = build_arrays(
            settings=settings,
            rows=rows,
            layout=layout,
            standardiser=standardiser,
            scale=scale,
            table=table,
            table_start=table_start,
        )
        counts[f"{kind}_imputed_rows"] = arrays.imputed
        quantiles = forecast(
            model=model, data=Tensors.of(arrays=arrays, device=device), scale=scale
        )
        predictions.append(
            rows.select(
                "series_id",
                "time",
                valid_time=pl.col("time").dt.replace_time_zone("UTC"),
                local_date="local_date",
                row_kind=pl.lit(kind),
                target_mw="target_mw",
            ).hstack(pl.DataFrame(quantiles, schema=list(QUANTILE_COLUMNS), orient="row"))
        )
    return predictions


def run_chain(
    *,
    settings: RunSettings,
    arm: Arm,
    month: str,
    seed: int,
    device: str,
    destination: Path,
    smoke: bool,
    max_epochs: int | None,
    limit_days: int | None,
) -> None:
    """Train one chain and write its folder.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        destination: The chain's folder (written under a temporary name first).
        smoke: Whether to forecast the held-out rows only.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.
    """
    started = time.monotonic()
    country = settings.country
    ens, station = _frames(settings=settings, arm=arm, month=month)
    last_layout = layout_for(settings=settings, arm=arm, step=arm.steps[-1])
    ens_step = next(step for step in arm.steps if step.rows == "ens_all")
    scale_rows, _ = select_rows(
        settings=settings, frame=ens, step=ens_step, month=month, layout=last_layout
    )
    scale = fit_target_scale(frame=scale_rows, country=country)
    torch.manual_seed(seed)
    model = FranceK1(
        n_series=len(country.series_ids),
        n_knots=knot_count(settings=settings, month=month),
        widths=Widths.of(layout=last_layout),
    ).to(device)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    standardiser: Standardiser | None = None
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    val_rows = pl.DataFrame()
    for index, step in enumerate(arm.steps):
        layout = layout_for(settings=settings, arm=arm, step=step)
        frame = station if step.rows == "station" and station is not None else ens
        train_rows, held_rows = select_rows(
            settings=settings, frame=frame, step=step, month=month, layout=layout
        )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        standardiser = _standardiser(
            arm=arm, step=step, layout=layout, train=train_rows, previous=standardiser
        )
        table, table_start = expected_table(
            rows=frame, layout=layout, standardiser=standardiser, country=country
        )
        model.table = torch.from_numpy(table).to(device)
        model.pretraining = step.rows == "station"
        model.use_widths(widths=Widths.of(layout=layout))
        arrays = {
            name: build_arrays(
                settings=settings,
                rows=rows,
                layout=layout,
                standardiser=standardiser,
                scale=scale,
                table=table,
                table_start=table_start,
            )
            for name, rows in (("train", train_rows), ("val", held_rows))
        }
        result = train_step(
            model=model,
            step=step,
            train=Tensors.of(arrays=arrays["train"], device=device),
            val=Tensors.of(arrays=arrays["val"], device=device),
            seed=seed * 1000 + index,
            max_epochs=max_epochs,
        )
        results.append(result)
        counts[f"{step.name}_train_rows"] = result.train_rows
        counts[f"{step.name}_val_rows"] = result.val_rows
        torch.save(model.state_dict(), staging / f"model_{step.name}.pt")
        print(
            f"{arm.name} {month} s{seed} {step.name}: {result.epochs} epochs, kept epoch "
            f"{result.best_epoch}, held-out loss {result.initial_val:.4f} -> "
            f"{result.best_val:.4f}, {result.train_rows} training rows, {result.seconds:.0f} s",
            flush=True,
        )
        if index == 0:
            model.freeze_old_knots()
        val_rows = held_rows
    standardiser_final = standardiser or {}
    pieces = [("val", val_rows)]
    if not smoke:
        pieces.append(("test", test_rows(frame=ens, month=month)))
    predictions = _predict(
        settings=settings,
        model=model,
        ens=ens,
        pieces=pieces,
        layout=last_layout,
        standardiser=standardiser_final,
        scale=scale,
        device=device,
        counts=counts,
    )
    pl.concat(predictions).write_parquet(staging / "predictions.parquet")
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
    _write_losses(staging=staging, results=results)
    summary = {
        "arm": arm.name,
        "month": month,
        "seed": seed,
        "origin": arm.origin,
        "device": device,
        "smoke": smoke,
        "max_epochs": max_epochs,
        "limit_days": limit_days,
        "layout": asdict(last_layout),
        "standardiser": standardiser_final,
        "target_scale": {
            series: {"mean_mw": float(mean), "std_mw": float(std)}
            for series, mean, std in zip(scale.series_ids, scale.mean_mw, scale.std_mw, strict=True)
        },
        "n_knots": knot_count(settings=settings, month=month),
        "counts": counts,
        "steps": [
            {key: value for key, value in asdict(result).items() if key != "log"}
            for result in results
        ],
        "peak_gpu_memory_gb": peak,
        "seconds": time.monotonic() - started,
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    _finish(staging=staging, destination=destination)


def _write_losses(*, staging: Path, results: list[StepResult]) -> None:
    """Write each step's loss history and kept epoch to `losses.json`."""
    losses = {
        result.step: {"best_epoch": result.best_epoch, "log": result.log} for result in results
    }
    (staging / "losses.json").write_text(json.dumps(losses, indent=1))


def _finish(*, staging: Path, destination: Path) -> None:
    """Write `done.json` last, then rename the staging folder into place."""
    finished = datetime.now(tz=UTC).isoformat()
    (staging / "done.json").write_text(json.dumps({"finished_utc": finished}))
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)


def main() -> None:
    """Run one chain, or skip it if it finished; exit `EXIT_CHAIN_FAILED` if it raises."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--month", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None, help="a smoke cap on every step")
    parser.add_argument("--limit-days", type=int, default=None, help="a smoke cap on the rows")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    check_months(settings=settings, months=[args.month], sealed=args.sealed)
    if not args.smoke and (args.max_epochs is not None or args.limit_days is not None):
        print("Refused: --max-epochs and --limit-days are for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    arm = settings.arm(name=args.arm)
    destination = chain_dir(root=root, arm=arm.name, month=args.month, seed=args.seed)
    failure = failure_path(root=root, arm=arm.name, month=args.month, seed=args.seed)
    if (destination / "done.json").exists():
        print(f"Skipped: {destination} is finished.", flush=True)
        return
    if args.device.startswith("cuda") and args.gpu_memory_gb is not None:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb / total))
    try:
        run_chain(
            settings=settings,
            arm=arm,
            month=args.month,
            seed=args.seed,
            device=args.device,
            destination=destination,
            smoke=args.smoke,
            max_epochs=args.max_epochs,
            limit_days=args.limit_days,
        )
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the chain exits
        write_atomic(
            path=failure,
            text=json.dumps(
                {
                    "arm": arm.name,
                    "month": args.month,
                    "seed": args.seed,
                    "message": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                },
                indent=1,
            ),
        )
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        sys.exit(EXIT_CHAIN_FAILED)
    failure.unlink(missing_ok=True)
    print(f"Finished: {destination}", flush=True)


if __name__ == "__main__":
    main()
