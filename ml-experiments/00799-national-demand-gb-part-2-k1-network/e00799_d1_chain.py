"""Experiment 799, stage D1: run one chain of a D1 arm, one arm x fold x seed.

The chain is `e00799_chain.run_chain` with the arm's steps taken from the D1 settings
(`D1Arm.steps`), and its outputs are those of `e00799_chain`: `model_<step>.pt`, `summary.json`,
`losses.json`, `predictions.parquet`, and `done.json`. Three things differ:

- an arm with a step 0 builds the step-0 frames (`e00799_d1_step0.build_step0`) and trains its
  first step on them, with no mixer columns, and the network's `pretraining` flag is true in step
  0 only;
- the target scale is fitted once on the ENS rows of the arm's first ENS step, before the step
  loop, and every step uses it, step 0 included; the standardiser keeps the first step's
  statistics (`e00799_world.step_standardiser`);
- `summary.json` also records, for each step, whether it stopped at its epoch limit, the torch
  version, the step-0 cut-off, the latest weather and demand times it read, the shuffled-year
  permutation of the placebo, and the seconds that building step 0 took.

An arm whose step 0 needs the GB ERA5 and CAMS tables exits with `EXIT_WEATHER_TABLES_ABSENT`,
and records no failure, when those tables do not exist.

Usage:

```bash
python e00799_d1_chain.py --arm k1-e200 --month 2025-07 --seed 0 [--device cuda]
python e00799_d1_chain.py --arm k1-p --month 2025-07 --seed 0 --smoke --max-epochs 1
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
from pathlib import Path
from typing import Any, Final

import polars as pl
import torch
from e00799_chain import QUANTILE_COLUMNS, _finish, _frames, _limit, _predict, _write_losses
from e00799_d1_calendar import with_public_holiday_flag
from e00799_d1_settings import (
    D1_SETTINGS_BY_NAME,
    EXIT_WEATHER_TABLES_ABSENT,
    NESO_SOLAR_COLUMN,
    STEP0_ROWS,
    D1Arm,
    held_loss_weighted,
    knot_freeze_index,
)
from e00799_d1_step0 import (
    Step0Rows,
    assert_before_cutoff,
    build_step0,
    data_root,
    kept_column_shift,
    rows_within_months,
    select_step0_rows,
    step0_layout,
    weight_share_within_months,
)
from e00799_d1_weather import weather_tables_problem
from e00799_gate import (
    D1_MARKERS,
    EXIT_CHAIN_FAILED,
    add_common_arguments,
    chain_dir,
    chain_finished,
    check_months,
    code_fingerprint,
    failure_path,
    gate_or_smoke,
    remove_stale_staging,
    write_atomic,
)
from e00799_model import GbK1, Widths
from e00799_settings import RunSettings
from e00799_train import StepResult, Tensors, train_step
from e00799_world import (
    Layout,
    Standardiser,
    TargetScale,
    build_arrays,
    expected_table,
    fit_standardiser,
    fit_target_scale,
    knot_count,
    select_rows,
    step_standardiser,
    test_rows,
)

SEED_STRIDE: Final[int] = 1000
"""A step's seed is `seed * SEED_STRIDE + step index`, as in `e00799_chain`."""

__all__ = ["QUANTILE_COLUMNS", "run_chain"]


@dataclass
class Fitted:
    """What `fit_chain` returns.

    Attributes:
        model: The trained network.
        results: Each step's result, in order.
        counts: Each step's training and held-out row counts.
        standardiser: The standardiser kept from the first step.
        scale: The target scale.
        layout: The last step's layout.
        val_rows: The held-out rows of the last step.
        step0: What step 0 read (empty for an arm without a step 0).
        shift: For each step after the first, each column that the kept standardiser already
            held, with the step's own mean and standard deviation beside the kept ones.
        scale_rows: How many ENS rows fixed the target scale.
    """

    model: GbK1
    results: list[StepResult]
    counts: dict[str, int]
    standardiser: Standardiser
    scale: TargetScale
    layout: Layout
    val_rows: pl.DataFrame
    step0: dict[str, Any]
    shift: dict[str, dict[str, dict[str, float]]]
    scale_rows: int


def neso_step0_constant(
    *, arm: D1Arm, step0: Step0Rows | None, scale_rows: pl.DataFrame
) -> tuple[float | None, Standardiser | None]:
    """Return step 0's constant for NESO's solar forecast, and the standardiser seeded with it.

    ERA5 and CAMS have no NESO forecast, so for an arm with a step 0 that adds the column
    (`K1-P-Ns`), step 0 holds the column at its ENS-step training mean. The standardiser keeps the
    ENS-step statistics for it, so the column is 0 after standardising in step 0. The column's
    input weights then train in the ENS step and the fine-tune.

    Args:
        arm: The arm.
        step0: The step-0 frames, or None for an arm without a step 0.
        scale_rows: The ENS step's training rows.

    Returns:
        The constant and the seeded standardiser, or `(None, None)` for any other arm.
    """
    if NESO_SOLAR_COLUMN not in arm.add_weather or step0 is None:
        return None, None
    neso = fit_standardiser(frame=scale_rows, columns=(NESO_SOLAR_COLUMN,))
    return neso[NESO_SOLAR_COLUMN][0], dict(neso)


def step0_report(
    *,
    settings: RunSettings,
    arm: D1Arm,
    month: str,
    step0: Step0Rows,
    used: pl.DataFrame,
    neso_constant: float | None,
) -> dict[str, Any]:
    """Return what step 0 read, checked against the cut-off, and print it.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The fold's test month.
        step0: The step-0 frames.
        used: The training and held-out rows of step 0.
        neso_constant: The value of NESO's solar forecast in step 0, or None.

    Returns:
        The record `summary.json` keeps under `step0`.
    """
    info: dict[str, Any] = {
        "cutoff": str(step0.cutoff),
        "source": arm.step0_source,
        **assert_before_cutoff(settings=settings, rows=used, cutoff=step0.cutoff),
        "rows_within_3_months": rows_within_months(rows=used, month=month),
        "weight_share_within_3_months": weight_share_within_months(rows=used, month=month),
        "recency_weighted": arm.recency_weighted,
        "neso_solar_constant": neso_constant,
        "rows": used.height,
        "clock_change_days_dropped": step0.clock_change_days,
        "permutation": step0.donors.as_json() if arm.step0_source == "placebo" else None,
    }
    print(
        f"{arm.name} {month} step 0: cut-off {step0.cutoff}, latest weather "
        f"{info['latest_weather_time']}, latest demand {info['latest_demand_time']}, "
        f"{used.height} rows, {info['rows_within_3_months']} within 3 months "
        f"({info['weight_share_within_3_months']:.1%} of the step-0 weight), "
        f"{step0.clock_change_days} placebo clock-change days dropped",
        flush=True,
    )
    return info


def fit_chain(
    *,
    settings: RunSettings,
    arm: D1Arm,
    month: str,
    seed: int,
    device: str,
    ens: pl.DataFrame,
    step0: Step0Rows | None,
    max_epochs: int | None,
    limit_days: int | None,
    staging: Path | None = None,
) -> Fitted:
    """Train every step of an arm on prepared frames.

    The target scale is fitted once, on the rows of the first ENS step, before the step loop, and
    every step uses it, step 0 included. The standardiser keeps the first step's statistics.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        ens: Every ENS row of the arm's origin, with the fold's targets.
        step0: The step-0 frames, or None for an arm without a step 0.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.
        staging: A folder to which each step's weights are saved, or None.

    Returns:
        The trained network and what the chain records.

    Raises:
        RuntimeError: If a step reads ERA5 rows and no step-0 frame is given.
    """
    steps = arm.steps
    freeze_index = knot_freeze_index(arm=arm)
    last_layout = step0_layout(settings=settings, arm=arm, step=steps[-1])
    scale_rows, _ = select_rows(
        settings=settings,
        frame=ens,
        step=steps[freeze_index],
        month=month,
        layout=last_layout,
    )
    scale = fit_target_scale(frame=scale_rows, settings=settings)
    torch.manual_seed(seed)
    model = GbK1(
        n_series=len(scale.series_ids),
        n_knots=knot_count(settings=settings, month=month),
        widths=Widths.of(layout=last_layout),
    ).to(device)
    neso_constant, standardiser = neso_step0_constant(arm=arm, step0=step0, scale_rows=scale_rows)
    results: list[StepResult] = []
    counts: dict[str, int] = {}
    info: dict[str, Any] = {}
    shift: dict[str, dict[str, dict[str, float]]] = {}
    val_rows = pl.DataFrame()
    for index, step in enumerate(steps):
        layout = step0_layout(settings=settings, arm=arm, step=step)
        if step.rows == STEP0_ROWS:
            if step0 is None:
                msg = f"arm {arm.name} has a step on ERA5 rows but no step-0 frame"
                raise RuntimeError(msg)
            frame = step0.frames[arm.step0_source]
            if neso_constant is not None:
                frame = frame.with_columns(pl.lit(neso_constant).alias(NESO_SOLAR_COLUMN))
            train_rows, held_rows = select_step0_rows(
                settings=settings,
                frame=frame,
                month=month,
                cutoff=step0.cutoff,
                layout=layout,
                recency_weighted=arm.recency_weighted,
            )
        else:
            frame = ens
            train_rows, held_rows = select_rows(
                settings=settings, frame=frame, step=step, month=month, layout=layout
            )
        train_rows = _limit(rows=train_rows, limit_days=limit_days)
        held_rows = _limit(rows=held_rows, limit_days=limit_days)
        if step.rows == STEP0_ROWS and step0 is not None:
            info = step0_report(
                settings=settings,
                arm=arm,
                month=month,
                step0=step0,
                used=pl.concat([train_rows, held_rows]),
                neso_constant=neso_constant,
            )
        if standardiser is not None:
            already = tuple(column for column in layout.features if column in standardiser)
            shift[step.name] = kept_column_shift(
                train=train_rows, kept=standardiser, columns=already
            )
        standardiser = step_standardiser(layout=layout, train=train_rows, previous=standardiser)
        table, table_start = expected_table(
            rows=frame, layout=layout, standardiser=standardiser, settings=settings
        )
        model.table = torch.from_numpy(table).to(device)
        model.pretraining = step.rows == STEP0_ROWS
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
            weighted_held=held_loss_weighted(arm=arm, step=step),
        )
        results.append(result)
        counts[f"{step.name}_train_rows"] = result.train_rows
        counts[f"{step.name}_val_rows"] = result.val_rows
        if staging is not None:
            torch.save(model.state_dict(), staging / f"model_{step.name}.pt")
        print(
            f"{arm.name} {month} s{seed} {step.name}: {result.epochs} epochs, kept epoch "
            f"{result.best_epoch}, held-out loss {result.initial_val:.4f} -> "
            f"{result.best_val:.4f}, {result.train_rows} training rows, {result.seconds:.0f} s",
            flush=True,
        )
        if index == freeze_index:
            model.freeze_old_knots()
        val_rows = held_rows
    return Fitted(
        model=model,
        results=results,
        counts=counts,
        standardiser=standardiser or {},
        scale=scale,
        layout=last_layout,
        val_rows=val_rows,
        step0=info,
        shift=shift,
        scale_rows=scale_rows.height,
    )


def ens_frame(
    *, settings: RunSettings, arm: D1Arm, month: str, root: Path, sealed: bool
) -> pl.DataFrame:
    """Build the ENS rows of the arm, with the rule-based holiday flag where the arm asks for it.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        root: The folder the run writes under.
        sealed: Whether `--sealed` was given.

    Returns:
        The rows of `e00799_chain._frames`.
    """
    rows = _frames(
        settings=settings,
        arm=arm,
        month=month,
        root=data_root(settings=settings, root=root, holds="vintages.parquet"),
        sealed=sealed,
    )
    return with_public_holiday_flag(frame=rows) if arm.corrected_holidays else rows


def run_chain(
    *,
    settings: RunSettings,
    arm: D1Arm,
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
    root = destination.parents[3]
    ens = ens_frame(settings=settings, arm=arm, month=month, root=root, sealed=sealed)
    step0: Step0Rows | None = None
    step0_seconds = 0.0
    if arm.step0_source != "ens":
        built = time.monotonic()
        step0 = build_step0(settings=settings, arm=arm, month=month, root=root, sealed=sealed)
        step0_seconds = time.monotonic() - built
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    remove_stale_staging(root=root, arm=arm.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    fitted = fit_chain(
        settings=settings,
        arm=arm,
        month=month,
        seed=seed,
        device=device,
        ens=ens,
        step0=step0,
        max_epochs=max_epochs,
        limit_days=limit_days,
        staging=staging,
    )
    pieces = [("val", fitted.val_rows)]
    if not smoke:
        pieces.append(("test", test_rows(frame=ens, month=month)))
    predictions = _predict(
        settings=settings,
        model=fitted.model,
        ens=ens,
        pieces=pieces,
        layout=fitted.layout,
        standardiser=fitted.standardiser,
        scale=fitted.scale,
        device=device,
        counts=fitted.counts,
    )
    pl.concat(predictions).write_parquet(staging / "predictions.parquet")
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
    _write_losses(staging=staging, results=fitted.results)
    scale = fitted.scale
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
        "layout": asdict(fitted.layout),
        "standardiser": fitted.standardiser,
        "standardiser_shift_by_step": fitted.shift,
        "target_scale": {
            series: {"mean_mw": float(mean), "std_mw": float(std)}
            for series, mean, std in zip(scale.series_ids, scale.mean_mw, scale.std_mw, strict=True)
        },
        "target_scale_rows": fitted.scale_rows,
        "n_knots": knot_count(settings=settings, month=month),
        "knots_frozen_after_step_index": knot_freeze_index(arm=arm),
        "counts": fitted.counts,
        "steps": [
            {
                **{key: value for key, value in asdict(result).items() if key != "log"},
                "epoch_limit": result.stopped_by == "epoch_limit",
                "step_max_epochs": step.max_epochs,
                "epochs_allowed": min(step.max_epochs, max_epochs or step.max_epochs),
                "held_loss_weighted": held_loss_weighted(arm=arm, step=step),
            }
            for result, step in zip(fitted.results, arm.steps, strict=True)
        ],
        "step0": fitted.step0 or None,
        "step0_build_seconds": step0_seconds,
        "corrected_holidays": arm.corrected_holidays,
        "fingerprint": code_fingerprint(),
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
    settings = D1_SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir, markers=D1_MARKERS
    )
    check_months(settings=settings, months=[args.month], sealed=args.sealed)
    if not args.smoke and (args.max_epochs is not None or args.limit_days is not None):
        print("Refused: --max-epochs and --limit-days are for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    arm = settings.arm(name=args.arm)
    if not isinstance(arm, D1Arm):
        print(f"Refused: {args.arm} is not an arm of stage D1.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    problem = weather_tables_problem() if arm.step0_source != "ens" else None
    if problem is not None:
        print(f"Refused: {problem}.", file=sys.stderr)
        sys.exit(EXIT_WEATHER_TABLES_ABSENT)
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
