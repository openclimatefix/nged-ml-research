"""Experiment 801: run one chain, one arm x fold x seed, and store everything it produced.

A chain reads experiment 799's rows of the 09:00 UTC origin (experiment 799's `read_rows`, under
experiment 799's output folder, which this experiment only reads) and builds the grid from them
and from experiment 799's date-time grid and vintages table (`e00801_world.build_world`). It
replaces each training target by its value as of the fold's training cutoff, as experiment 799
does, draws the arm's history rows (`history_ages`), checks every history token of every training,
held-out, and test sample against its own origin (`assert_history_known`), trains the arm's two
steps, and forecasts the test month for Great Britain and its 14 GSP groups. It also forecasts the
held-out samples of its last step, which a smoke run's scorer reads instead of the test month. A
`--smoke` run forecasts the held-out samples only and never reads a test month's rows.

Outputs, in `chains/<arm>/<month>/s<seed>/` under the output root:

- `model_<step>.pt`: the state dict after each step, and `summary.json`: the layout, the
  standardiser, the target scale, the sample and token counts, the history checks, the
  distribution of the first fully visible history row, each step's result, its kept epoch, and
  whether it ran to its epoch cap, the device, the peak GPU memory, the seconds, and the code
  fingerprint;
- `losses.json`: each step's training and held-out loss per epoch, and the kept epoch;
- `predictions.parquet`: `series_id`, `time`, `valid_time` (UTC), `local_date`, `row_kind`
  (`test` or `val`), `target_mw`, and the 11 quantiles `q01` to `q99`, in MW;
- `attention.npz`, for the seed `MsaSettings.attention_seed` only: the national samples' target
  dates, history ages, day types, read-out weights, read-out mean, and across-day attention of the
  target row in each block (none in arm `k`), for the test month (the held-out samples in a smoke
  run);
- `done.json`, written last, with the code fingerprint.

The folder is written under a temporary name and renamed into place, so an interrupted chain
leaves no folder, and a rerun skips a chain whose `done.json` records the current code
fingerprint (a chain that finished under other code reruns). A chain that raises, an unknown `--arm`
included, writes `s<seed>.failure.json` beside the folder (the exception message and the
traceback) and exits with `EXIT_CHAIN_FAILED`. A real run given a smoke cap (`--max-epochs` or
`--limit-days`) is refused with `EXIT_PHASE_REFUSED`.

Usage:

```bash
python e00801_chain.py --arm m --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00801_chain.py --arm m --month 2025-07 --seed 0 --smoke --max-epochs 1 --limit-days 60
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
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import torch
from e00778_gate import month_bounds
from e00799_gate import chain_dir, failure_path, remove_stale_staging, write_atomic
from e00799_settings import NATIONAL_SERIES_ID, QUANTILE_LEVELS
from e00799_world import (
    INPUT_ARCHIVES,
    Layout,
    Standardiser,
    TargetScale,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    bank_holiday_sets,
    build_grid,
    fit_target_scale,
    layout_for,
    read_rows,
    read_vintages,
    sealed_start,
    select_rows,
    source_dir,
    step_standardiser,
    test_rows,
    training_cutoff_time,
    with_calendar,
)
from e00801_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_PHASE_REFUSED,
    add_common_arguments,
    chain_finished,
    check_months,
    code_fingerprint,
    gate_or_smoke,
    input_tables,
    reference_root,
)
from e00801_model import BritishMsaNet, GridWidths, parameter_count
from e00801_settings import SETTINGS_BY_NAME, MsaArm, MsaSettings
from e00801_train import Forecast, SampleTensors, Source, StepResult, forecast, train_step
from e00801_world import (
    ENS_MEANS_FILE,
    HistoryIndex,
    Samples,
    World,
    assert_history_known,
    build_world,
    first_fully_visible_row,
    history_ages,
    history_index,
    read_ens_means,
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


@dataclass
class Frames:
    """The tables of one chain's fold, read once.

    Attributes:
        grid: The date-time grid of every series and hour, with `column`.
        ens: The rows, with `column`, the date-time columns, and each training target as of the
            fold's training cutoff.
        vintages: Experiment 799's vintages table.
        ens_means: The hourly ENS means that the history weather reads.
        commit: Experiment 793's ENS commit times.
        holidays: The bank-holiday dates by nation.
    """

    grid: pl.DataFrame
    ens: pl.DataFrame
    vintages: pl.DataFrame
    ens_means: pl.DataFrame
    commit: pl.DataFrame
    holidays: dict[str, set[date]]


def build_frames(
    *, settings: MsaSettings, arm: MsaArm, month: str, root: Path, sealed: bool
) -> Frames:
    """Read the rows of the arm's origin up to the end of the test month, with the fold's targets.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        root: The output root, whose `tables/` holds the ENS-means cache.
        sealed: Whether `--sealed` was given; otherwise no sealed row is read.

    Returns:
        The tables. Experiment 799's origin and training-target checks have passed on the rows.
    """
    base = settings.base
    origin = settings.origin
    tables = input_tables(settings=settings)
    reference = reference_root()
    last_day = month_bounds(month=month)[1]
    rows = read_rows(settings=base, root=reference, origin=origin, sealed=sealed).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=base, origin=origin, frame=rows)
    grid = build_grid(
        settings=base,
        tables=tables,
        source=source_dir(settings=base),
        first=rows["time"].min(),
        last=rows["time"].max(),
    )
    rows = with_calendar(rows=rows, grid=grid)
    cutoff = training_cutoff_time(month=month)
    vintages = read_vintages(root=reference)
    rows = apply_training_targets(frame=rows, vintages=vintages, cutoff=cutoff)
    assert_targets_known_at_cutoff(frame=rows, cutoff=cutoff)
    grid = with_column_index(frame=grid)
    columns = grid.select("series_id", "time", "column")
    return Frames(
        grid=grid,
        ens=rows.join(columns, on=["series_id", "time"], how="left"),
        vintages=vintages,
        ens_means=read_ens_means(
            tables=tables,
            cache=root / "tables" / ENS_MEANS_FILE,
            first_sealed=None if sealed else sealed_start(settings=base),
        ),
        commit=pl.read_parquet(tables / "ens_commit_times.parquet"),
        holidays=bank_holiday_sets(
            path=source_dir(settings=base) / INPUT_ARCHIVES["bank_holidays"]
        ),
    )


def checked_samples(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    world: World,
    samples: Samples,
    checks: dict[str, int],
    visibility: dict[str, dict[str, int]],
    kind: str,
) -> tuple[np.ndarray, HistoryIndex]:
    """Draw a row set's history rows, check every history token, and return the history index.

    Args:
        settings: The run settings.
        arm: The arm.
        world: The world.
        samples: The row set.
        checks: The chain's history-check counts, to which this row set's are added.
        visibility: The distribution of the first fully visible history row, by row set kind and
            series group (`gb` or `gsp`), to which this row set's is added.
        kind: The row set's kind.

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
    first = first_fully_visible_row(world=world, index=index)
    national = samples.series == world.series_ids.index(NATIONAL_SERIES_ID)
    for group, mask in (("gb", national), ("gsp", ~national)):
        values, counted = np.unique(first[mask], return_counts=True)
        record = visibility.setdefault(f"{kind}_{group}", {})
        for value, count in zip(values, counted, strict=True):
            record[str(int(value))] = record.get(str(int(value)), 0) + int(count)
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
        "day_type_top": world.day_type[national, samples.day[keep]],
        "day_type_hist": world.day_type[national, np.clip(hist_days, 0, None)],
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
        visibility: The distribution of the first fully visible history row, by row set kind and
            series group.
    """

    source: Source
    standardiser: Standardiser
    results: list[StepResult]
    held: RowSet
    counts: dict[str, int]
    checks: dict[str, int]
    visibility: dict[str, dict[str, int]]


def checked_row_set(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    world: World,
    kind: str,
    rows: pl.DataFrame,
    scale: TargetScale,
    checks: dict[str, int],
    visibility: dict[str, dict[str, int]],
    device: str,
) -> RowSet:
    """Group rows into samples, draw and check their history rows, and move them to the device.

    Args:
        settings: The run settings.
        arm: The arm.
        world: The world.
        kind: `train`, `val`, or `test`.
        rows: The hourly rows.
        scale: The target scale.
        checks: The chain's history-check counts, to which this row set's are added.
        visibility: The first-fully-visible-row distribution, to which this row set's is added.
        device: The torch device.

    Returns:
        The row set.
    """
    samples = samples_from_rows(world=world, rows=rows)
    ages, history = checked_samples(
        settings=settings,
        arm=arm,
        world=world,
        samples=samples,
        checks=checks,
        visibility=visibility,
        kind=kind,
    )
    tensors = SampleTensors.of(samples=samples, index=history, scale=scale, device=device)
    return RowSet(kind=kind, rows=rows, samples=samples, ages=ages, tensors=tensors)


def train_steps(
    *,
    settings: MsaSettings,
    arm: MsaArm,
    month: str,
    seed: int,
    device: str,
    staging: Path,
    model: BritishMsaNet,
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
    visibility: dict[str, dict[str, int]] = {}
    for index, step in enumerate(arm.steps):
        if layout_for(settings=base, arm=k1_arm, step=step) != layout:
            msg = f"step {step.name}'s layout differs from the arm's; 801 builds one grid per chain"
            raise RuntimeError(msg)
        train_rows, held_rows = select_rows(
            settings=base, frame=ens, step=step, month=month, layout=layout
        )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        standardiser = step_standardiser(layout=layout, train=train_rows, previous=standardiser)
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
                scale=scale,
                checks=checks,
                visibility=visibility,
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
            visibility=visibility,
        )
    if trained is None:
        msg = "the arm has no steps"
        raise RuntimeError(msg)
    return trained


def forecast_row_sets(
    *,
    settings: MsaSettings,
    model: BritishMsaNet,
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
    national = world.series_ids.index(NATIONAL_SERIES_ID)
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
    country = base.country
    torch.set_num_threads(1)
    print(
        f"Chain {arm.name} {month} s{seed}: {torch.get_num_threads()} torch thread, "
        f"cores {sorted(os.sched_getaffinity(0))}.",
        flush=True,
    )
    frames = build_frames(
        settings=settings, arm=arm, month=month, root=destination.parents[3], sealed=sealed
    )
    ens = frames.ens
    layout: Layout = layout_for(settings=base, arm=arm.as_k1_arm(), step=arm.steps[-1])
    world = build_world(
        settings=settings,
        grid=frames.grid,
        ens_rows=ens,
        layout=layout,
        ens_means=frames.ens_means,
        vintages=frames.vintages,
        commit=frames.commit,
        holidays=frames.holidays,
    )
    built_seconds = time.monotonic() - started
    scale_rows, _ = select_rows(
        settings=base, frame=ens, step=arm.steps[0], month=month, layout=layout
    )
    scale = fit_target_scale(frame=scale_rows, settings=base)
    torch.manual_seed(seed)
    widths = GridWidths(
        weather=len(layout.weather),
        history=len(layout.history),
        datetime=len(layout.datetime),
        mixer=len(layout.mixer),
        n_series=len(country.series_ids),
    )
    model = BritishMsaNet(widths=widths, switches=arm.switches).to(device)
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
                scale=scale,
                checks=trained.checks,
                visibility=trained.visibility,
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
        "first_fully_visible_row": trained.visibility,
        "fingerprint": code_fingerprint(),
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
    (staging / "done.json").write_text(
        json.dumps({"finished_utc": finished, "fingerprint": code_fingerprint()})
    )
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
        if chain_finished(folder=destination):
            print(f"Skipped: {destination} is finished under the current code.", flush=True)
            return
        if (destination / "done.json").exists():
            print(f"Rerunning {destination}: it finished under other code.", flush=True)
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
