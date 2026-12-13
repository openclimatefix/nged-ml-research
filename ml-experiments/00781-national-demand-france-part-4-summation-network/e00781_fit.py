"""Experiment 781: run one chain, one arm × fold × seed, and store everything it produced.

A chain reads seed `seed` of experiment 779's stored K1 forecasts for every month from
`source_first_month` to the test month (`e00781_rows.stored_forecasts`), builds the fold's rows,
checks them with the look-ahead test (`e00781_lookahead.assert_fold_rows`), and fits its arm:

- `n` and `f`: the summation network (`e00781_model`), on the CPU unless `--device cuda`;
- `s`: the scaled sum's 24 hourly lines (closed form).

It forecasts France for the held-out weeks (`row_kind` `val`) and the test month (`test`). A
`--smoke` run never reads the test month's stored forecasts, forecasts the held-out weeks only, and
writes only under the smoke folder.

Outputs, in `chains/<arm>/<month>/s<seed>/` under the output root:

- `predictions.parquet`: `series_id` (`FR`), `time` (naive UTC), `valid_time` (UTC), `local_date`,
  `row_kind`, and the 11 quantiles `q01` to `q99` in MW (the scaled sum fills only `q50`);
- for `n` and `f`: `model.pt` (the kept state dict), `losses.json` (the training and held-out loss
  per epoch and the kept epoch), and `attributions.json` (each input group's share of the mean
  absolute gradient times input, on the test rows, or the held-out rows in a smoke run);
- for `s`: `coefficients.json`, the intercept and slope of each hour;
- `summary.json`: the arm, month, seed, device, layout, scales, row counts, the fit's result, the
  look-ahead counts, and the seconds; then `done.json`, written last.

The folder is written under a temporary name and renamed into place, so an interrupted chain leaves
no folder, and a rerun skips a chain whose `done.json` exists. A chain that raises writes
`s<seed>.failure.json` beside the folder (the exception message and the traceback) and exits with
`EXIT_CHAIN_FAILED`.

Usage:

```bash
python e00781_fit.py --arm n --month 2025-07 --seed 0 [--device cpu]
python e00781_fit.py --arm n --month 2025-07 --seed 0 --smoke --max-epochs 1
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

import numpy as np
import polars as pl
import torch
from e00779_gate import (
    EXIT_CHAIN_FAILED,
    chain_dir,
    failure_path,
    remove_stale_staging,
    write_atomic,
)
from e00779_score import QUANTILE_COLUMNS
from e00781_gate import add_common_arguments, check_months, gate_or_smoke, source_dir
from e00781_lookahead import assert_fold_rows
from e00781_model import (
    FitResult,
    SummationNetwork,
    fit_scaled_sum,
    forecast_quantiles,
    input_attributions,
    predict_scaled_sum,
    train_network,
)
from e00781_rows import (
    DAY_TYPE_COLUMNS,
    HOUR_COLUMNS,
    MEDIAN_COLUMN,
    TEMPERATURE,
    FoldRows,
    Layout,
    context_rows,
    fit_scales,
    fold_rows,
    forecast_column,
    input_matrix,
    layout_for,
    regional_medians,
    stored_forecasts,
    target_vector,
)
from e00781_settings import SETTINGS_BY_NAME, SumArm, SumSettings

TORCH_THREADS: Final[int] = 1
"""Threads per chain; the launcher runs one chain per core."""


def prediction_frame(*, rows: pl.DataFrame, kind: str, quantiles: np.ndarray) -> pl.DataFrame:
    """Return the stored layout of one row set's national forecasts.

    Args:
        rows: The rows forecast, with `time` and `local_date`.
        kind: `val` or `test`.
        quantiles: An array (rows, 11) of quantiles in MW, or (rows,) of medians.

    Returns:
        Columns `series_id`, `time`, `valid_time`, `local_date`, `row_kind`, and `q01` to `q99`
        (Float32; only `q50` is filled when `quantiles` holds medians).
    """
    base = rows.select(
        series_id=pl.lit("FR"),
        time="time",
        valid_time=pl.col("time").dt.replace_time_zone("UTC"),
        local_date="local_date",
        row_kind=pl.lit(kind),
    )
    if quantiles.ndim == 1:
        values = {
            column: pl.Series(name=column, values=quantiles, dtype=pl.Float32)
            if column == MEDIAN_COLUMN
            else pl.Series(name=column, values=[None] * len(quantiles), dtype=pl.Float32)
            for column in QUANTILE_COLUMNS
        }
    else:
        values = {
            column: pl.Series(name=column, values=quantiles[:, index], dtype=pl.Float32)
            for index, column in enumerate(QUANTILE_COLUMNS)
        }
    return base.with_columns(**values)


def attribution_groups(*, settings: SumSettings, layout: Layout) -> dict[str, list[str]]:
    """Return the input groups whose attributions the report draws.

    Args:
        settings: The run settings.
        layout: The arm's layout.

    Returns:
        Each series id present in the layout mapped to its 11 quantile columns, then `hour`,
        `day type`, and `temperature`.
    """
    country = settings.base.country
    groups = {
        series: [forecast_column(series=series, quantile=quantile) for quantile in QUANTILE_COLUMNS]
        for series in country.series_ids
        if forecast_column(series=series, quantile=MEDIAN_COLUMN) in layout.forecasts
    }
    return groups | {
        "hour": list(HOUR_COLUMNS),
        "day type": list(DAY_TYPE_COLUMNS),
        "temperature": [TEMPERATURE],
    }


def _fit_network(
    *,
    settings: SumSettings,
    arm: SumArm,
    rows: FoldRows,
    seed: int,
    device: str,
    staging: Path,
    max_epochs: int | None,
) -> tuple[list[pl.DataFrame], dict]:
    """Fit `n` or `f`, write its model, losses, and attributions, and return its forecasts.

    Args:
        settings: The run settings.
        arm: The arm.
        rows: The fold's rows.
        seed: The seed.
        device: The torch device.
        staging: The chain's staging folder.
        max_epochs: A smoke run's cap on the epochs, or None.

    Returns:
        The forecasts of each row set, and the summary's arm-specific entries.
    """
    layout = layout_for(country=settings.base.country, arm=arm)
    scales = fit_scales(train=rows.train, layout=layout)

    def tensors(frame: pl.DataFrame) -> torch.Tensor:
        return torch.from_numpy(input_matrix(frame=frame, layout=layout, scales=scales)).to(device)

    def targets(frame: pl.DataFrame) -> torch.Tensor:
        return torch.from_numpy(target_vector(frame=frame, scales=scales)).to(device)

    arm_index = [candidate.name for candidate in settings.arms].index(arm.name)
    torch.manual_seed(seed * 1000 + arm_index)
    model = SummationNetwork(
        n_inputs=len(layout.columns),
        hidden_width=settings.hidden_width,
        hidden_layers=settings.hidden_layers,
    ).to(device)
    result: FitResult = train_network(
        model=model,
        settings=settings,
        train=(tensors(rows.train), targets(rows.train)),
        held=(tensors(rows.held), targets(rows.held)),
        seed=seed * 1000 + arm_index,
        max_epochs=max_epochs,
    )
    torch.save(model.state_dict(), staging / "model.pt")
    losses = {"best_epoch": result.best_epoch, "log": result.log}
    (staging / "losses.json").write_text(json.dumps(losses, indent=1))
    predictions = []
    for kind, frame in (("val", rows.held), ("test", rows.test)):
        if frame.height:
            quantiles = forecast_quantiles(model=model, x=tensors(frame), scales=scales)
            predictions.append(prediction_frame(rows=frame, kind=kind, quantiles=quantiles))
    attributed = rows.test if rows.test.height else rows.held
    shares = input_attributions(
        model=model,
        x=tensors(attributed),
        layout=layout,
        groups=attribution_groups(settings=settings, layout=layout),
    )
    attribution_kind = "test" if rows.test.height else "val"
    (staging / "attributions.json").write_text(
        json.dumps({"row_kind": attribution_kind, "shares": shares}, indent=1)
    )
    print(
        f"{arm.name} {rows.month} s{seed}: {result.epochs} epochs, kept epoch {result.best_epoch}, "
        f"held-out loss {result.initial_val:.4f} -> {result.best_val:.4f}, "
        f"{result.train_rows} training rows, {result.seconds:.1f} s",
        flush=True,
    )
    extra = {
        "layout": asdict(layout),
        "scales": asdict(scales),
        "fit": {key: value for key, value in asdict(result).items() if key != "log"},
    }
    return predictions, extra


def _fit_scaled_sum(
    *, settings: SumSettings, rows: FoldRows, staging: Path
) -> tuple[list[pl.DataFrame], dict]:
    """Fit `s`, write its coefficients, and return its forecasts.

    Args:
        settings: The run settings.
        rows: The fold's rows.
        staging: The chain's staging folder.

    Returns:
        The forecasts of each row set, and the summary's arm-specific entries.
    """
    medians = regional_medians(country=settings.base.country)
    coefficients = fit_scaled_sum(rows=pl.concat([rows.train, rows.held]), medians=medians)
    (staging / "coefficients.json").write_text(json.dumps(coefficients.to_dicts(), indent=1))
    predictions = [
        prediction_frame(
            rows=frame,
            kind=kind,
            quantiles=predict_scaled_sum(rows=frame, medians=medians, coefficients=coefficients),
        )
        for kind, frame in (("val", rows.held), ("test", rows.test))
        if frame.height
    ]
    return predictions, {"fit": {"hours": coefficients.height}}


def run_chain(
    *,
    settings: SumSettings,
    arm: SumArm,
    month: str,
    seed: int,
    device: str,
    destination: Path,
    smoke: bool,
    max_epochs: int | None,
    sealed: bool = False,
) -> None:
    """Fit one chain and write its folder.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        seed: The seed.
        device: The torch device.
        destination: The chain's folder (written under a temporary name first).
        smoke: Whether to skip the test month and forecast the held-out weeks only.
        max_epochs: A smoke run's cap on the epochs, or None.
        sealed: Whether `--sealed` was given.
    """
    started = time.monotonic()
    sources = settings.source_months(month=month)
    forecasts = stored_forecasts(
        settings=settings,
        source_root=source_dir(settings=settings),
        months=sources if smoke else [*sources, month],
        seed=seed,
    )
    context = context_rows(settings=settings, sealed=sealed)
    rows = fold_rows(settings=settings, forecasts=forecasts, context=context, month=month)
    lookahead = assert_fold_rows(settings=settings, rows=rows)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    remove_stale_staging(root=destination.parents[3], arm=arm.name, month=month, seed=seed)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    if arm.kind == "network":
        predictions, extra = _fit_network(
            settings=settings,
            arm=arm,
            rows=rows,
            seed=seed,
            device=device,
            staging=staging,
            max_epochs=max_epochs,
        )
    else:
        predictions, extra = _fit_scaled_sum(settings=settings, rows=rows, staging=staging)
    pl.concat(predictions).write_parquet(staging / "predictions.parquet")
    summary = {
        "arm": arm.name,
        "month": month,
        "seed": seed,
        "device": device,
        "smoke": smoke,
        "max_epochs": max_epochs,
        "source_months": sorted(set(forecasts["source_month"].to_list())),
        "counts": lookahead,
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
        ),
        **extra,
        "seconds": time.monotonic() - started,
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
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
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None, help="a smoke cap on the epochs")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    check_months(settings=settings, months=[args.month], sealed=args.sealed)
    if not args.smoke and args.max_epochs is not None:
        print("Refused: --max-epochs is for a smoke run only.", file=sys.stderr)
        sys.exit(EXIT_CHAIN_FAILED)
    torch.set_num_threads(TORCH_THREADS)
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
