"""Experiment 804: run one chain, one sweep arm × test month × seed, and store what it produced.

The chain loop follows experiment 799's `run_chain` (read the rows of the 09:00 UTC origin, check
that every input was known at the origin, train the two steps, forecast the test month for Great
Britain and its 14 GSP groups), with four differences: the network is `e00804_model.Gb804K1` at
the arm's sizes, the steps are the arm's (`SweepArm.steps`), the trainer's weight decay and batch
size are set by `patched_training`, and the output root, the markers, and the code fingerprint are
804's. The rows, the vintages, and the date-time tables are read from experiment 799's data folder
and never written.

Outputs, in `chains/<arm>/<month>/s<seed>/` under the output root, are those of experiment 799's
chain (`model_<step>.pt`, `summary.json`, `losses.json`, `predictions.parquet`, `done.json`), and
`summary.json` also records, per step, whether the step stopped at its epoch cap.

Usage:

```bash
python e00804_chain.py --arm enc128 --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00804_chain.py --arm k1-ns --month 2025-07 --seed 0 --smoke --max-epochs 1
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

import e00799_train as trainer
import polars as pl
import torch
from e00799_chain import QUANTILE_COLUMNS, _frames, _limit, _predict, _write_losses
from e00799_model import Widths
from e00799_settings import Arm
from e00799_train import StepResult, Tensors, train_step
from e00799_world import (
    Standardiser,
    build_arrays,
    expected_table,
    fit_target_scale,
    knot_count,
    layout_for,
    select_rows,
    step_standardiser,
    test_rows,
)
from e00804_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    SMOKE_DIR,
    chain_dir,
    chain_finished,
    code_fingerprint,
    failure_path,
    gate_or_smoke,
    remove_stale_staging,
    rows_root,
    write_atomic,
)
from e00804_model import Gb804K1, patched_training
from e00804_settings import (
    BASE_ARM_799,
    CONFIRM_MONTHS,
    RUN_SETTINGS,
    SCREEN_MONTHS,
    SweepArm,
    arm_by_name,
    arm_fingerprint,
)

__all__ = ["QUANTILE_COLUMNS", "run_chain"]


def base_arm() -> Arm:
    """Return K1-Ns as a 799 `Arm`: the origin, columns, and lags every sweep arm shares."""
    return BASE_ARM_799


def run_chain(  # noqa: PLR0915
    *,
    sweep: SweepArm,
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
        sweep: The sweep arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        destination: The chain's folder (written under a temporary name first).
        smoke: Whether to forecast the held-out rows only.
        max_epochs: A cap on every step's epochs, or None (a smoke run only).
        limit_days: Keep only the newest this-many training days per step, or None.
    """
    started = time.monotonic()
    torch.set_num_threads(1)
    print(
        f"Chain {sweep.name} {month} s{seed}: {torch.get_num_threads()} torch thread, "
        f"cores {sorted(os.sched_getaffinity(0))}.",
        flush=True,
    )
    settings, arm = RUN_SETTINGS, base_arm()
    ens = _frames(settings=settings, arm=arm, month=month, root=rows_root(), sealed=False)
    steps = sweep.steps
    last_layout = layout_for(settings=settings, arm=arm, step=steps[-1])
    ens_step = next(step for step in steps if step.rows == "ens_all")
    scale_rows, _ = select_rows(
        settings=settings, frame=ens, step=ens_step, month=month, layout=last_layout
    )
    scale = fit_target_scale(frame=scale_rows, settings=settings)
    torch.manual_seed(seed)
    model = Gb804K1(
        n_series=len(scale.series_ids),
        n_knots=knot_count(settings=settings, month=month),
        widths=Widths.of(layout=last_layout),
        arm=sweep,
    ).to(device)
    root = destination.parents[3]
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    remove_stale_staging(root=root, arm=sweep.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    standardiser: Standardiser | None = None
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    val_rows = pl.DataFrame()
    for index, step in enumerate(steps):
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
        with patched_training(weight_decay=sweep.weight_decay, batch=sweep.batch):
            weight_decay_read, batch_read = trainer.WEIGHT_DECAY, trainer.BATCH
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
            f"{sweep.name} {month} s{seed} {step.name}: {result.epochs} epochs, kept epoch "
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
        "arm": sweep.name,
        "sweep_arm": asdict(sweep),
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
        "weight_decay_read": weight_decay_read,
        "batch_read": batch_read,
        "counts": counts,
        "steps": [
            {key: value for key, value in asdict(result).items() if key != "log"}
            | {"cap": step.max_epochs, "at_cap": result.epochs >= step.max_epochs}
            for result, step in zip(results, steps, strict=True)
        ],
        "fingerprint": code_fingerprint(),
        "peak_gpu_memory_gb": peak,
        "seconds": time.monotonic() - started,
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    _finish_files(
        staging=staging,
        destination=destination,
        fingerprint=code_fingerprint(),
        arm_sha=arm_fingerprint(arm=sweep),
    )


def _finish_files(*, staging: Path, destination: Path, fingerprint: str, arm_sha: str) -> None:
    """Write `done.json` (with the code fingerprint and the arm's hash) last, then rename."""
    (staging / "done.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.now(tz=UTC).isoformat(),
                "fingerprint": fingerprint,
                "arm_sha": arm_sha,
            }
        )
    )
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)


def main() -> None:
    """Run one chain, or skip it if it finished; exit `EXIT_CHAIN_FAILED` if it raises."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--month", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None, help="a smoke cap on every step")
    parser.add_argument("--limit-days", type=int, default=None, help="a smoke cap on the rows")
    parser.add_argument(
        "--combined-json", type=Path, default=None, help="the combined arm's fields"
    )
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    if args.month not in (*SCREEN_MONTHS, *CONFIRM_MONTHS):
        print(f"Refused: {args.month} is not a development month.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    if not args.smoke and (args.max_epochs is not None or args.limit_days is not None):
        print("Refused: --max-epochs and --limit-days are for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    try:
        combined = None
        if args.combined_json is not None:
            combined = SweepArm(**json.loads(args.combined_json.read_text()))
        sweep = arm_by_name(name=args.arm, combined=combined)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Refused: the arm cannot be built: {error!r}", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    destination = chain_dir(root=root, arm=sweep.name, month=args.month, seed=args.seed)
    failure = failure_path(root=root, arm=sweep.name, month=args.month, seed=args.seed)
    if chain_finished(folder=destination, arm_sha=arm_fingerprint(arm=sweep)):
        print(f"Skipped: {destination} is finished under the current code.", flush=True)
        return
    if args.device.startswith("cuda") and args.gpu_memory_gb is not None:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb / total))
    try:
        run_chain(
            sweep=sweep,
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
                    "arm": sweep.name,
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
