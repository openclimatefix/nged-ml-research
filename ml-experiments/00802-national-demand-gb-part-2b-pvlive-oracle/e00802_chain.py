"""Experiment 802: run one chain, one arm × fold × seed, and store everything it produced.

This is experiment 799's chain (`e00799_chain.py`) with three changes. The rows and the training
targets are read from experiment 799's folder, which holds the built tables. The arm's two extra
columns are joined to the rows (`e00802_inputs.add_pv_live`) after experiment 799's own look-ahead
assertion has run on the unchanged rows. The chain's folder, markers, and fingerprint are
experiment 802's.

The outputs are experiment 799's: `chains/<arm>/<month>/s<seed>/` holds `model_<step>.pt`,
`summary.json`, `losses.json`, `predictions.parquet`, and `done.json`, written last, and a chain
that raises writes `s<seed>.failure.json` and exits with `EXIT_CHAIN_FAILED`.

Usage:

```bash
python e00802_chain.py --arm k1-o --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00802_chain.py --arm k1-o --month 2026-01 --seed 0 --smoke --max-epochs 1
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
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import polars as pl
import torch
from e00778_gate import month_bounds
from e00799_gate import input_tables
from e00799_model import GbK1, Widths
from e00799_settings import QUANTILE_LEVELS, Arm, RunSettings
from e00799_train import StepResult, Tensors, forecast, train_step
from e00799_world import (
    Layout,
    Standardiser,
    TargetScale,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    build_arrays,
    build_grid,
    expected_table,
    fit_target_scale,
    knot_count,
    layout_for,
    read_rows,
    read_vintages,
    select_rows,
    source_dir,
    step_standardiser,
    test_rows,
    training_cutoff_time,
    use_lag_source,
    with_calendar,
)
from e00802_gate import (
    EXIT_CHAIN_FAILED,
    add_common_arguments,
    chain_dir,
    chain_finished,
    check_months,
    code_fingerprint,
    failure_path,
    gate_or_smoke,
    reference_dir,
    remove_stale_staging,
    write_atomic,
)
from e00802_inputs import add_pv_live, pv_live_hourly
from e00802_settings import PLACEBO_ARM, PLACEBO_SEED, PV_COLUMNS, SETTINGS_BY_NAME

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


def _frames(
    *, settings: RunSettings, arm: Arm, month: str, seed: int, root: Path, sealed: bool
) -> pl.DataFrame:
    """Build the rows of the arm's origin up to the end of the test month, with the fold's targets.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The chain's seed; the placebo arm shuffles its donor years with `PLACEBO_SEED + seed`.
        root: Experiment 799's output root, whose `tables/` holds the rows table and the vintages.
        sealed: Whether `--sealed` was given; otherwise no sealed row is read.

    Returns:
        The rows: the arm's lag columns under the plain names, the date-time columns, and each
        training target as of the fold's training cutoff.
    """
    origin = settings.origin(name=arm.origin)
    last_day = month_bounds(month=month)[1]
    rows = read_rows(settings=settings, root=root, origin=origin, sealed=sealed).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=settings, origin=origin, frame=rows)
    rows = use_lag_source(frame=rows, arm=arm)
    if any(column in PV_COLUMNS for column in arm.add_weather):
        # Experiment 799's rule has just passed on the unchanged rows. The PV_Live columns are
        # post-origin by design (the oracle), so they are joined after it and audited separately.
        rows = add_pv_live(
            rows=rows,
            pv=pv_live_hourly(),
            placebo_seed=PLACEBO_SEED + seed if arm.name == PLACEBO_ARM else None,
        )
    grid = build_grid(
        settings=settings,
        tables=input_tables(settings=settings),
        source=source_dir(settings=settings),
        first=rows["time"].min(),
        last=rows["time"].max(),
    )
    rows = with_calendar(rows=rows, grid=grid)
    cutoff = training_cutoff_time(month=month)
    rows = apply_training_targets(frame=rows, vintages=read_vintages(root=root), cutoff=cutoff)
    assert_targets_known_at_cutoff(frame=rows, cutoff=cutoff)
    return rows


def _predict(
    *,
    settings: RunSettings,
    model: GbK1,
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
        rows=ens, layout=layout, standardiser=standardiser, settings=settings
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
        smoke: Whether to forecast the held-out rows only.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.
        sealed: Whether `--sealed` was given.
    """
    started = time.monotonic()
    torch.set_num_threads(1)
    print(
        f"Chain {arm.name} {month} s{seed}: {torch.get_num_threads()} torch thread, "
        f"cores {sorted(os.sched_getaffinity(0))}.",
        flush=True,
    )
    ens = _frames(
        settings=settings, arm=arm, month=month, seed=seed, root=reference_dir(), sealed=sealed
    )
    last_layout = layout_for(settings=settings, arm=arm, step=arm.steps[-1])
    ens_step = next(step for step in arm.steps if step.rows == "ens_all")
    scale_rows, _ = select_rows(
        settings=settings, frame=ens, step=ens_step, month=month, layout=last_layout
    )
    scale = fit_target_scale(frame=scale_rows, settings=settings)
    torch.manual_seed(seed)
    model = GbK1(
        n_series=len(scale.series_ids),
        n_knots=knot_count(settings=settings, month=month),
        widths=Widths.of(layout=last_layout),
    ).to(device)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    remove_stale_staging(root=destination.parents[3], arm=arm.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    standardiser: Standardiser | None = None
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    val_rows = pl.DataFrame()
    for index, step in enumerate(arm.steps):
        layout = layout_for(settings=settings, arm=arm, step=step)
        train_rows, held_rows = select_rows(
            settings=settings, frame=ens, step=step, month=month, layout=layout
        )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        standardiser = step_standardiser(layout=layout, train=train_rows, previous=standardiser)
        table, table_start = expected_table(
            rows=ens, layout=layout, standardiser=standardiser, settings=settings
        )
        model.table = torch.from_numpy(table).to(device)
        model.pretraining = False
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
        "fingerprint": code_fingerprint(),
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
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    check_months(settings=settings, months=[args.month], sealed=args.sealed)
    if not args.smoke and (args.max_epochs is not None or args.limit_days is not None):
        print("Refused: --max-epochs and --limit-days are for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    arm = settings.arm(name=args.arm)
    destination = chain_dir(root=root, arm=arm.name, month=args.month, seed=args.seed)
    failure = failure_path(root=root, arm=arm.name, month=args.month, seed=args.seed)
    if chain_finished(folder=destination):
        print(f"Skipped: {destination} is finished under the current code.", flush=True)
        return
    if (destination / "done.json").exists():
        print(f"Rerunning {destination}: it finished under other code.", flush=True)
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
            sealed=args.sealed,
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
