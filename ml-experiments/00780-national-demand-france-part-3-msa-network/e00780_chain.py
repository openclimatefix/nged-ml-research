"""Experiment 780: run one chain, one arm × fold × seed, and store everything it produced.

A chain builds the grid of its arm's origin from experiment 778's tables: experiment 779's ENS rows
(the target row) and 779's date-time grid, both checked by 779's `assert_known_at_origin`, and 780's
history weather and demand (`e00780_world.build_world`). It draws the arm's history rows
(`history_ages`), checks every history token of every training, held-out, and test sample against
its origin (`assert_history_known`), trains the arm's two steps, and forecasts the test month for
France and all 12 regions. It also forecasts the held-out samples of its last step, which a smoke
run's scorer reads instead of the test month. A `--smoke` run forecasts the held-out samples only
and never reads a test month's rows.

Outputs, in `chains/<arm>/<month>/s<seed>/` under the output root:

- `model_<step>.pt`: the state dict after each step, and `summary.json`: the layout, the
  standardiser, the target scale, the sample and token counts, the history checks, each step's
  result, its kept epoch, and whether it ran to its epoch cap, the device, the peak GPU memory,
  and the seconds;
- `losses.json`: each step's training and held-out loss per epoch, and the kept epoch;
- `predictions.parquet`: `series_id`, `time`, `valid_time` (UTC), `local_date`, `row_kind`
  (`test` or `val`), `target_mw`, and the 11 quantiles `q01` to `q99`, in MW;
- `attention.npz`, for the seed `MsaSettings.attention_seed` only: the national samples' target
  dates, history ages, day types, read-out weights, read-out mean, and across-day attention of the
  target row in each block (none in arm `k`), for the test month (the held-out samples in a smoke
  run);
- `done.json`, written last.

The folder is written under a temporary name and renamed into place, so an interrupted chain
leaves no folder, and a rerun skips a chain whose `done.json` exists. A chain that raises, an
unknown `--arm` included, writes `s<seed>.failure.json` beside the folder (the exception message
and the traceback) and exits with `EXIT_CHAIN_FAILED`. A real run given a smoke cap
(`--max-epochs` or `--limit-days`) is refused with `EXIT_PHASE_REFUSED`.

Usage:

```bash
python e00780_chain.py --arm m --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00780_chain.py --arm m --month 2025-07 --seed 0 --smoke --max-epochs 1 --limit-days 60
```
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import torch
from e00778_gate import month_bounds
from e00779_gate import chain_dir, failure_path, remove_stale_staging, write_atomic
from e00779_settings import QUANTILE_LEVELS
from e00779_world import (
    Layout,
    Standardiser,
    TargetScale,
    assert_known_at_origin,
    build_grid,
    ens_frame,
    fit_target_scale,
    layout_for,
    select_rows,
    step_standardiser,
    test_rows,
)
from e00780_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_PHASE_REFUSED,
    add_common_arguments,
    check_months,
    gate_or_smoke,
    input_tables,
)
from e00780_model import FranceMsaNet, GridWidths, parameter_count
from e00780_settings import SETTINGS_BY_NAME, MsaArm, MsaSettings
from e00780_train import Forecast, SampleTensors, Source, StepResult, forecast, train_step
from e00780_world import (
    HistoryIndex,
    Samples,
    World,
    assert_history_known,
    build_world,
    history_ages,
    history_index,
    samples_from_rows,
    standard_arrays,
    with_column_index,
)

QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"q{round(level * 100):02d}" for level in QUANTILE_LEVELS
)
"""The quantile columns of a chain's predictions, `q01` to `q99`."""


def _limit(*, rows: pl.DataFrame, limit_days: int | None) -> pl.DataFrame:
    """Keep the rows of the newest `limit_days` target days, for a CPU smoke on a tiny slice."""
    if limit_days is None or rows.is_empty():
        return rows
    newest = rows["local_date"].max()
    if newest is None:
        return rows
    return rows.filter(pl.col("local_date") > pl.lit(newest) - pl.duration(days=limit_days))


def build_frames(
    *, settings: MsaSettings, arm: MsaArm, month: str, sealed: bool
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the date-time grid and the ENS target rows of the arm's origin, with grid columns.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        sealed: Whether `--sealed` was given; otherwise no sealed row is read.

    Returns:
        The grid from `history_margin_days` before the first ENS day, and the ENS rows, both up to
        the end of the test month; 779's origin check has passed on the ENS rows.
    """
    base = settings.base
    origin = settings.country.origin(name=arm.origin)
    tables = input_tables(settings=settings)
    last_day = month_bounds(month=month)[1]
    first_day = base.ens_first_day - timedelta(days=settings.history_margin_days)
    first = datetime.combine(first_day, datetime.min.time())
    last = datetime.combine(last_day + timedelta(days=1), datetime.min.time())
    grid = build_grid(settings=base, tables=tables, first=first, last=last)
    ens = ens_frame(settings=base, tables=tables, origin=origin, grid=grid, sealed=sealed).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=base, origin=origin, frame=ens, ens=True)
    grid = with_column_index(
        frame=grid.filter((pl.col("local_date") >= first_day) & (pl.col("local_date") <= last_day))
    )
    return grid, with_column_index(frame=ens)


def checked_samples(
    *, settings: MsaSettings, arm: MsaArm, world: World, samples: Samples, checks: dict[str, int]
) -> tuple[np.ndarray, HistoryIndex]:
    """Draw a row set's history rows, check every history token, and return the history index.

    Args:
        settings: The run settings.
        arm: The arm.
        world: The world.
        samples: The row set.
        checks: The chain's history-check counts, to which this row set's are added.

    Returns:
        The ages (N, 14) and the history index.
    """
    ages = history_ages(
        settings=settings, world=world, draw=arm.draw, series=samples.series, day=samples.day
    )
    index = history_index(world=world, series=samples.series, day=samples.day, ages=ages)
    counts = assert_history_known(world=world, series=samples.series, day=samples.day, index=index)
    for name, value in counts.items():
        checks[name] = checks.get(name, 0) + value
    checks["absent_history_rows"] = checks.get("absent_history_rows", 0) + int(
        (~index.row_exists).sum()
    )
    return ages, index


def _prediction_frame(
    *, rows: pl.DataFrame, samples: Samples, result: Forecast, kind: str
) -> pl.DataFrame:
    """Return one row set's predictions: one row per series and hour, with 11 quantiles.

    Args:
        rows: The hourly rows of the row set, with `series_id`, `local_date`, `column`, `time`,
            and `target_mw`.
        samples: The row set's samples.
        result: The forecast of the samples.
        kind: `val` or `test`.

    Returns:
        The predictions.

    Raises:
        RuntimeError: If a row has no forecast.
    """
    keyed = rows.join(samples.keys, on=["series_id", "local_date"], how="left")
    if keyed["sample"].null_count():
        msg = f"{keyed['sample'].null_count()} {kind} rows have no sample"
        raise RuntimeError(msg)
    values = result.quantiles[keyed["sample"].to_numpy(), keyed["column"].to_numpy()]
    if not np.isfinite(values).all():
        msg = f"{kind} forecast holds a value that is not finite"
        raise RuntimeError(msg)
    return keyed.select(
        "series_id",
        "time",
        valid_time=pl.col("time").dt.replace_time_zone("UTC"),
        local_date="local_date",
        row_kind=pl.lit(kind),
        target_mw="target_mw",
    ).hstack(pl.DataFrame(values, schema=list(QUANTILE_COLUMNS), orient="row"))


def _attention_arrays(
    *, world: World, samples: Samples, ages: np.ndarray, result: Forecast, national: int
) -> dict[str, np.ndarray]:
    """Return the national samples' attention arrays for `attention.npz`.

    Args:
        world: The world.
        samples: The row set's samples.
        ages: (N, 14) their history ages.
        result: Their forecast, with attention recorded.
        national: The national series' index.

    Returns:
        The arrays, each with the national samples first along axis 0.
    """
    keep = samples.series == national
    dates = np.array(
        [world.axis.day(number=int(day)).isoformat() for day in samples.day[keep]], dtype="U10"
    )
    hist_days = samples.day[keep][:, None] - np.where(ages[keep] >= 1, ages[keep], 0)
    out = {
        "target_date": dates,
        "ages": ages[keep],
        "day_type_top": world.day_type[samples.day[keep]],
        "day_type_hist": world.day_type[np.clip(hist_days, 0, None)],
        "token_exists": world.token_exists[samples.day[keep]],
    }
    out |= {name: values[keep].astype(np.float32) for name, values in result.attention.items()}
    return out


@dataclass
class RowSet:
    """One row set a chain forecasts: its hourly rows, samples, history ages, and tensors.

    Attributes:
        kind: `train`, `val`, or `test`.
        rows: The hourly rows.
        samples: The samples.
        ages: (N, 14) their history ages.
        tensors: The samples on the device.
    """

    kind: str
    rows: pl.DataFrame
    samples: Samples
    ages: np.ndarray
    tensors: SampleTensors


@dataclass
class Trained:
    """What the training steps of one chain leave behind.

    Attributes:
        source: The arrays on the device, standardised with the last step's standardiser.
        standardiser: The last step's standardiser.
        results: Each step's result.
        held: The last step's held-out row set.
        counts: The sample and token counts.
        checks: The history checks' counts.
    """

    source: Source
    standardiser: Standardiser
    results: list[StepResult]
    held: RowSet
    counts: dict[str, int]
    checks: dict[str, int]


def checked_row_set(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    world: World,
    kind: str,
    rows: pl.DataFrame,
    checks: dict[str, int],
    device: str,
) -> RowSet:
    """Group rows into samples, draw and check their history rows, and move them to the device.

    Args:
        settings: The run settings.
        arm: The arm.
        world: The world.
        kind: `train`, `val`, or `test`.
        rows: The hourly rows.
        checks: The chain's history-check counts, to which this row set's are added.
        device: The torch device.

    Returns:
        The row set.
    """
    samples = samples_from_rows(world=world, rows=rows)
    ages, history = checked_samples(
        settings=settings, arm=arm, world=world, samples=samples, checks=checks
    )
    tensors = SampleTensors.of(samples=samples, index=history, device=device)
    return RowSet(kind=kind, rows=rows, samples=samples, ages=ages, tensors=tensors)


def train_steps(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    month: str,
    seed: int,
    device: str,
    staging: Path,
    model: FranceMsaNet,
    world: World,
    ens: pl.DataFrame,
    layout: Layout,
    scale: TargetScale,
    max_epochs: int | None,
    limit_days: int | None,
) -> Trained:
    """Run the arm's steps in order, saving the state dict after each step.

    The arrays are standardised again only when a step's standardiser differs from the last.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        staging: The chain's staging folder.
        model: The network, trained in place.
        world: The world.
        ens: The ENS target rows.
        layout: The arm's layout.
        scale: The target scale.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.

    Returns:
        The trained state.

    Raises:
        RuntimeError: If a step's layout differs from the arm's, or the arm has no steps.
    """
    base = settings.base
    k1_arm = arm.as_k1_arm()
    standardiser: Standardiser | None = None
    source: Source | None = None
    source_standardiser: Standardiser = {}
    trained: Trained | None = None
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    checks: dict[str, int] = {}
    for index, step in enumerate(arm.steps):
        if layout_for(settings=base, arm=k1_arm, step=step) != layout:
            msg = f"step {step.name}'s layout differs from the arm's; 780 builds one grid per chain"
            raise RuntimeError(msg)
        train_rows, held_rows = select_rows(
            settings=base, frame=ens, step=step, month=month, layout=layout
        )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        standardiser = step_standardiser(
            arm=k1_arm, step=step, layout=layout, train=train_rows, previous=standardiser
        )
        if source is None or standardiser != source_standardiser:
            arrays = standard_arrays(
                world=world, layout=layout, standardiser=standardiser, scale=scale
            )
            counts["imputed_target_tokens"] = arrays.imputed_tokens
            source = None
            source = Source.of(world=world, arrays=arrays, scale=scale, device=device)
            source_standardiser = dict(standardiser)
        sets = {
            kind: checked_row_set(
                settings=settings,
                arm=arm,
                world=world,
                kind=kind,
                rows=rows,
                checks=checks,
                device=device,
            )
            for kind, rows in (("train", train_rows), ("val", held_rows))
        }
        result = train_step(
            model=model,
            step=step,
            source=source,
            train=sets["train"].tensors,
            val=sets["val"].tensors,
            seed=seed * 1000 + index,
            batch_samples=settings.batch_samples,
            max_epochs=max_epochs,
        )
        results.append(result)
        counts |= {
            f"{step.name}_train_samples": result.train_samples,
            f"{step.name}_val_samples": result.val_samples,
            f"{step.name}_train_tokens": result.train_tokens,
        }
        torch.save(model.state_dict(), staging / f"model_{step.name}.pt")
        print(
            f"{arm.name} {month} s{seed} {step.name}: {result.epochs} epochs, kept epoch "
            f"{result.best_epoch}, held-out loss {result.initial_val:.4f} -> "
            f"{result.best_val:.4f}, {result.train_samples} training samples, "
            f"{result.seconds:.0f} s",
            flush=True,
        )
        trained = Trained(
            source=source,
            standardiser=standardiser,
            results=results,
            held=sets["val"],
            counts=counts,
            checks=checks,
        )
    if trained is None:
        msg = "the arm has no steps"
        raise RuntimeError(msg)
    return trained


def forecast_row_sets(
    *,
    settings: MsaSettings,
    model: FranceMsaNet,
    world: World,
    trained: Trained,
    scale: TargetScale,
    row_sets: list[RowSet],
    attention_kind: str | None,
    staging: Path,
) -> None:
    """Forecast each row set, and write `predictions.parquet` and one kind's `attention.npz`.

    Args:
        settings: The run settings.
        model: The trained network.
        world: The world.
        trained: The trained state.
        scale: The target scale.
        row_sets: The row sets to forecast.
        attention_kind: The kind of row set whose attention is stored, or None.
        staging: The chain's staging folder.
    """
    country = settings.country
    national = list(country.series_ids).index(country.national_series_id)
    predictions = []
    for row_set in row_sets:
        record = row_set.kind == attention_kind
        result = forecast(
            model=model,
            source=trained.source,
            data=row_set.tensors,
            scale=scale,
            attention=record,
        )
        predictions.append(
            _prediction_frame(
                rows=row_set.rows, samples=row_set.samples, result=result, kind=row_set.kind
            )
        )
        if record:
            np.savez_compressed(
                staging / "attention.npz",
                allow_pickle=False,
                row_kind=np.array(row_set.kind),
                **_attention_arrays(
                    world=world,
                    samples=row_set.samples,
                    ages=row_set.ages,
                    result=result,
                    national=national,
                ),
            )
    pl.concat(predictions).write_parquet(staging / "predictions.parquet")


def run_chain(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    month: str,
    seed: int,
    device: str,
    destination: Path,
    smoke: bool,
    max_epochs: int | None,
    limit_days: int | None,
    sealed: bool = False,
) -> None:
    """Train one chain and write its folder.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        destination: The chain's folder (written under a temporary name first).
        smoke: Whether to forecast the held-out samples only.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.
        sealed: Whether `--sealed` was given.
    """
    started = time.monotonic()
    base = settings.base
    country = settings.country
    grid, ens = build_frames(settings=settings, arm=arm, month=month, sealed=sealed)
    layout: Layout = layout_for(settings=base, arm=arm.as_k1_arm(), step=arm.steps[-1])
    world = build_world(
        settings=settings,
        tables=input_tables(settings=settings),
        origin=country.origin(name=arm.origin),
        grid=grid,
        ens_rows=ens,
        layout=layout,
        sealed=sealed,
    )
    built_seconds = time.monotonic() - started
    scale_rows, _ = select_rows(
        settings=base, frame=ens, step=arm.steps[0], month=month, layout=layout
    )
    scale = fit_target_scale(frame=scale_rows, country=country)
    torch.manual_seed(seed)
    widths = GridWidths(
        weather=len(layout.weather),
        history=len(layout.history),
        datetime=len(layout.datetime),
        mixer=len(layout.mixer),
        n_series=len(country.series_ids),
    )
    model = FranceMsaNet(widths=widths, switches=arm.switches).to(device)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    remove_stale_staging(root=destination.parents[3], arm=arm.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    trained = train_steps(
        settings=settings,
        arm=arm,
        month=month,
        seed=seed,
        device=device,
        staging=staging,
        model=model,
        world=world,
        ens=ens,
        layout=layout,
        scale=scale,
        max_epochs=max_epochs,
        limit_days=limit_days,
    )
    row_sets = [trained.held]
    if not smoke:
        row_sets.append(
            checked_row_set(
                settings=settings,
                arm=arm,
                world=world,
                kind="test",
                rows=test_rows(frame=ens, month=month),
                checks=trained.checks,
                device=device,
            )
        )
    forecast_row_sets(
        settings=settings,
        model=model,
        world=world,
        trained=trained,
        scale=scale,
        row_sets=row_sets,
        attention_kind=("val" if smoke else "test") if seed == settings.attention_seed else None,
        staging=staging,
    )
    _write_losses(staging=staging, results=trained.results)
    summary = {
        "arm": arm.name,
        "month": month,
        "seed": seed,
        "origin": arm.origin,
        "draw": arm.draw,
        "switches": arm.switches,
        "device": device,
        "smoke": smoke,
        "max_epochs": max_epochs,
        "limit_days": limit_days,
        "layout": asdict(layout),
        "standardiser": trained.standardiser,
        "target_scale": {
            series: {"mean_mw": float(mean), "std_mw": float(std)}
            for series, mean, std in zip(scale.series_ids, scale.mean_mw, scale.std_mw, strict=True)
        },
        "parameters": parameter_count(model=model),
        "counts": trained.counts,
        "history_checks": trained.checks,
        "days": {
            "first": world.axis.first_day.isoformat(),
            "last": world.axis.day(number=world.axis.n_days - 1).isoformat(),
        },
        "steps": [
            {key: value for key, value in asdict(result).items() if key != "log"}
            for result in trained.results
        ],
        "kept_epochs": {result.step: result.best_epoch for result in trained.results},
        "hit_epoch_cap": {
            result.step: result.stopped_by == "epoch_limit" for result in trained.results
        },
        "build_seconds": built_seconds,
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
        ),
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
    if not args.smoke and (args.max_epochs is not None or args.limit_days is not None):
        print("Refused: --max-epochs and --limit-days are for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    destination = chain_dir(root=root, arm=args.arm, month=args.month, seed=args.seed)
    failure = failure_path(root=root, arm=args.arm, month=args.month, seed=args.seed)
    try:
        check_months(settings=settings, months=[args.month], sealed=args.sealed)
        arm = settings.arm(name=args.arm)
        if (destination / "done.json").exists():
            print(f"Skipped: {destination} is finished.", flush=True)
            return
        if args.device.startswith("cuda") and args.gpu_memory_gb is not None:
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb / total))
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
            sealed=args.sealed,
        )
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the chain exits
        write_atomic(
            path=failure,
            text=json.dumps(
                {
                    "arm": args.arm,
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
