"""Experiment 798: run one chain, one arm × fold × seed, and store everything it produced.

The chain is experiment 779's `run_chain` with three changes, so that arms `p` and `placebo` can
run a step 0 on ERA5 and CAMS rows:

- step 0 reads the frame of `e00798_world.build_step0` (the ERA5 frame for `p`, the donor-year
  frame for `placebo`) and has no mixer columns, and the neural network's `pretraining` flag is true
  in step 0 only;
- the old monthly knots freeze after the ENS step (`e00798_settings.knot_freeze_index`), which is
  step index 1 for `p` and `placebo` and index 0 for `k1` and `l`;
- `summary.json` also records the torch version, the git commit, whether each step stopped at its
  epoch limit, step 0's cut-off, its row counts, and the placebo's permutation.

For `k1` and `l` the chain builds exactly the rows of experiment 779's chain, and the 779 modules
do the rest. The outputs are those of experiment 779 (see `e00779_chain`).

Usage:

```bash
python e00798_chain.py --arm p --month 2025-07 --seed 0 [--device cuda] [--gpu-memory-gb 3]
python e00798_chain.py --arm placebo --month 2026-01 --seed 0 --smoke --max-epochs 1 --limit-days 60
```
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import polars as pl
import torch
from e00779_chain import _finish, _frames, _limit, _predict, _write_losses
from e00779_model import FranceK1, Widths
from e00779_settings import Arm, RunSettings
from e00779_train import StepResult, Tensors, train_step
from e00779_world import (
    OriginError,
    Standardiser,
    build_arrays,
    expected_table,
    fit_target_scale,
    knot_count,
    step_standardiser,
    test_rows,
)
from e00798_gate import (
    CODE_DIR,
    EXIT_CHAIN_FAILED,
    add_common_arguments,
    chain_dir,
    check_months,
    failure_path,
    gate_or_smoke,
    remove_stale_staging,
    write_atomic,
)
from e00798_settings import (
    SEED_STRIDE,
    SETTINGS_BY_NAME_798,
    SOURCE_BY_ARM,
    is_pretraining,
    knot_freeze_index,
    step0_cutoff,
    steps_for,
)
from e00798_world import (
    ERA5T_FIRST,
    FRAME_KINDS,
    Step0Rows,
    build_step0,
    latest_times,
    local_midnight_utc,
    select_rows_798,
    step0_layout,
)


def git_state() -> dict[str, str | bool]:
    """Return the git commit of the code folder and whether any tracked file differs from it.

    Returns:
        `commit` (the hash, or `unknown`) and `dirty`.
    """

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=CODE_DIR,
                capture_output=True,
                text=True,
                check=True,
            )
        except OSError, subprocess.CalledProcessError:
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit or "unknown", "dirty": bool(status)}


def run_chain(  # noqa: PLR0915 - one function holds the chain state, as in 779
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
    country = settings.country
    steps = steps_for(arm=arm)
    ens, _ = _frames(settings=settings, arm=arm, month=month, sealed=sealed)
    step0: Step0Rows | None = None
    if SOURCE_BY_ARM[arm.name] != "ens":
        step0 = build_step0(settings=settings, month=month, sealed=sealed)
    last_layout = step0_layout(settings=settings, arm=arm, step=steps[-1])
    ens_step = steps[knot_freeze_index(steps=steps)]
    scale_rows, _ = select_rows_798(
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
    remove_stale_staging(root=destination.parents[3], arm=arm.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    standardiser: Standardiser | None = None
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    latest: dict[str, str] = {}
    val_rows = pl.DataFrame()
    for index, step in enumerate(steps):
        layout = step0_layout(settings=settings, arm=arm, step=step)
        if step.rows == "era5":
            if step0 is None:
                msg = f"arm {arm.name} has a step on ERA5 rows but no step-0 frame"
                raise RuntimeError(msg)
            frame = step0.frames[SOURCE_BY_ARM[arm.name]]
        else:
            frame = ens
        train_rows, held_rows = select_rows_798(
            settings=settings, frame=frame, step=step, month=month, layout=layout
        )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        if step.rows == "era5":
            weather_time, demand_time = latest_times(rows=pl.concat([train_rows, held_rows]))
            limit = local_midnight_utc(country=country, day=step0_cutoff(month=month))
            print(
                f"{arm.name} {month} step 0: cut-off {limit} UTC, latest weather {weather_time}, "
                f"latest demand {demand_time}, ERA5T starts {ERA5T_FIRST}",
                flush=True,
            )
            latest_stamp = weather_time + timedelta(
                hours=1
            )  # an hourly mean reads the stamp at t + 1 h
            if not (latest_stamp < limit and demand_time < limit and latest_stamp < ERA5T_FIRST):
                msg = f"step 0 of {arm.name} {month} reads past the cut-off {limit}"
                raise OriginError(msg)
            latest = {
                "latest_weather_time": str(weather_time),
                "latest_demand_time": str(demand_time),
            }
        standardiser = step_standardiser(
            arm=arm, step=step, layout=layout, train=train_rows, previous=standardiser
        )
        table, table_start = expected_table(
            rows=frame, layout=layout, standardiser=standardiser, country=country
        )
        model.table = torch.from_numpy(table).to(device)
        model.pretraining = is_pretraining(step=step)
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
            seed=seed * SEED_STRIDE + index,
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
        if index == knot_freeze_index(steps=steps):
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
        "torch_version": torch.__version__,
        "git": git_state(),
        "layout": asdict(last_layout),
        "standardiser": standardiser_final,
        "target_scale": {
            series: {"mean_mw": float(mean), "std_mw": float(std)}
            for series, mean, std in zip(scale.series_ids, scale.mean_mw, scale.std_mw, strict=True)
        },
        "n_knots": knot_count(settings=settings, month=month),
        "knots_frozen_after_step_index": knot_freeze_index(steps=steps),
        "counts": counts,
        "steps": [
            {
                **{key: value for key, value in asdict(result).items() if key != "log"},
                "epoch_limit": result.stopped_by == "epoch_limit",
            }
            for result in results
        ],
        "step0": None
        if step0 is None
        else {
            "cutoff": str(step0_cutoff(month=month)),
            "frame_kinds": list(FRAME_KINDS),
            **latest,
            "permutation": step0.donors.as_json() if arm.name == "placebo" else None,
        },
        "peak_gpu_memory_gb": peak,
        "seconds": time.monotonic() - started,
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    _finish(staging=staging, destination=destination)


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
    settings = SETTINGS_BY_NAME_798[args.country]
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
