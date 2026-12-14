r"""Fit experiment 807's calibrators, one fold (origin month) at a time, and store their quantiles.

A fold's calibrator trains only on A2's out-of-fold forecasts of earlier months (valid time before
the fold's refit minus one day), stops on the last 61 days of that pool, and forecasts the fold's
own
month. Each (arm, month) job fits the arm's seeds one after the other, writes each seed's table to
`seed_tables/`, the seed-averaged and sorted table to `fits/<arm>/refit=<month>.parquet`, the loss
history of each seed to `losses/`, and the network state to `models/`. The upper clip applies to
each
seed's table and again after the seed mean. The mixture mean keeps A2's gap between the mean and the
median, so it moves with the median.

Arms (see `e00807_common.ARMS`): C-med (`Cmed`), the five loss forms on block Z (`Sel*`), V-cov and
its cloud variants (the form chosen on Z, read from `selected_form.json`), V-recent (recency
weights), V-clean (exact-zero rows removed from training and stopping rows), the cloud arms with the
real and the permuted cloud, V-cov without month inputs, and the diagnostic C-med with experiment
806's clip at `new_mw` on two folds.

    PYTHONPATH=<folders of experiments 666, 742, 745, 788, 791, 792, 795, 796, and 807> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 \
        taskset -c 20 .venv/bin/python ml-experiments/00807-*/e00807_fit.py \
        --worker 0 --workers 6 [--arms Cmed] [--months 2025-09] [--epochs 1] [--sites A]
"""

import argparse
import json
import sys
import time
from datetime import date
from typing import Final

import e00807_calibrator as cal
import e00807_common as paths
import e00807_rows as rows_module
import numpy as np
import polars as pl
import torch

assert torch.__version__.startswith("2.15.0"), f"torch {torch.__version__}; 2.15.0 only"
torch.set_num_threads(1)

QUANTILES: Final[tuple[str, ...]] = paths.QUANTILES
PLACEBO_SEED_BASE: Final[int] = 807_000
SPLIT_CODE: Final[dict[str, int]] = {"train": 1, "stop": 2, "test": 3}


def placebo_seed(*, month: date, seed_index: int, split: str) -> int:
    """Return the permutation seed of one model seed's placebo, for one fold and split."""
    return (
        PLACEBO_SEED_BASE
        + 100_000 * (month.year - 2024)
        + 1_000 * month.month
        + 10 * seed_index
        + SPLIT_CODE[split]
    )


def design(
    *, frame: pl.DataFrame, columns: list[str], clip_factor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the inputs, A2's quantiles, the target, and the upper clip, in units of `new_mw`.

    A2's quantiles are capped at `clip_factor` (1.025 for every arm; 1.0 for the diagnostic arm
    C-med-806clip, which also clips its outputs there), as production caps the calibrator's inputs.
    """
    x = rows_module.feature_frame(rows=frame).select(columns).to_numpy()
    nm = frame["new_mw"].to_numpy().astype(np.float64)
    base = np.minimum(frame.select(list(QUANTILES)).to_numpy() / nm[:, None], clip_factor)
    y = frame["actual"].to_numpy().astype(np.float64) * frame["cap_mw"].to_numpy() / nm
    hi = np.full(frame.height, clip_factor)
    return x, base, y, hi


def input_spec(*, columns: list[str]) -> cal.InputSpec:
    """Return the cloud and flag column positions of an arm's input columns."""
    return cal.InputSpec(
        cloud=tuple(columns.index(c) for c in rows_module.CLOUD_STANDARDISED if c in columns),
        flag=tuple(columns.index(c) for c in (rows_module.FLAG_COLUMN,) if c in columns),
    )


def fold_arrays(
    *,
    spec: paths.ArmSpec,
    train: pl.DataFrame,
    stop: pl.DataFrame,
    test: pl.DataFrame,
    month: date,
    seed_index: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, object]]:
    """Return the fold's three splits as one model seed sees them, and the notes of the fold.

    A permuted-cloud arm permutes the cloud inside each split with a seed of its own, and V-clean
    removes exact-zero rows from the training and stopping rows (never from the test rows).
    """
    notes: dict[str, object] = {}
    if spec.cloud == "perm":
        permuted = {}
        for name, frame in (("train", train), ("stop", stop), ("test", test)):
            seed = placebo_seed(month=month, seed_index=seed_index, split=name)
            permuted[name], info = rows_module.permute_cloud(frame=frame, seed=seed)
            notes[f"placebo_{name}"] = {"seed": seed, **info}
        train, stop, test = permuted["train"], permuted["stop"], permuted["test"]
    if spec.drop_zero:
        train, removed_train = rows_module.drop_zero_rows(frame=train)
        stop, removed_stop = rows_module.drop_zero_rows(frame=stop)
        notes["zero_rows_removed"] = {"train": removed_train, "stop": removed_stop}
    return train, stop, test, notes


def fit_job(
    *,
    frame: pl.DataFrame,
    spec: paths.ArmSpec,
    month: date,
    epochs: int,
    validation_month: date | None,
) -> None:
    """Fit every seed of one arm for one fold and write the tables and histories."""
    form = paths.form_of(spec=spec)
    train0, stop0, test0 = rows_module.split_fold(rows=frame, fold_month=month)
    if validation_month is not None:
        # The smoke test predicts the stopping rows of one earlier run month, never the test month.
        test0 = stop0.filter(pl.col("month_start") == validation_month)
        month_out = validation_month
    else:
        month_out = month
    columns = rows_module.columns_for(use_month=spec.use_month, cloud=spec.cloud != "none")
    in_spec = input_spec(columns=columns)
    clip_factor = paths.CLIP_FACTOR if spec.clip == "prod" else 1.0
    cloud_days = rows_module.cloud_run_days(fitting_rows=train0)
    tables: list[np.ndarray] = []
    mean_tables: list[np.ndarray] = []
    for index in range(spec.seeds):
        train, stop, test, notes = fold_arrays(
            spec=spec, train=train0, stop=stop0, test=test0, month=month, seed_index=index
        )
        x_tr, b_tr, y_tr, h_tr = design(frame=train, columns=columns, clip_factor=clip_factor)
        x_st, b_st, y_st, h_st = design(frame=stop, columns=columns, clip_factor=clip_factor)
        x_te, b_te, _, h_te = design(frame=test, columns=columns, clip_factor=clip_factor)
        weights = None
        if spec.recent:
            weights, ess = rows_module.recent_weights(train=train, fold_month=month)
            notes["effective_sample_size"] = ess
        fitted = cal.fit(
            x_train=x_tr,
            base_train=b_tr,
            y_train=y_tr,
            hi_train=h_tr,
            x_stop=x_st,
            base_stop=b_st,
            y_stop=y_st,
            hi_stop=h_st,
            train_spec=cal.FORM_TRAIN[form],
            stop_spec=cal.FORM_STOP[form],
            seed=paths.CALIBRATOR_SEED_BASE + index,
            weights_train=weights,
            input_spec=in_spec,
            max_epochs=epochs,
        )
        quantiles, crossing, scale = cal.predict(fitted=fitted, x=x_te, base=b_te, hi=h_te)
        nm = test["new_mw"].to_numpy().astype(np.float64)
        upper = (clip_factor * nm)[:, None]
        mw = np.minimum(quantiles * nm[:, None], upper)
        tables.append(mw)
        mean_mw = np.clip(
            test["mean_mw"].to_numpy() - test["q50"].to_numpy() + mw[:, paths.MEDIAN_INDEX],
            0.0,
            clip_factor * nm,
        )
        mean_tables.append(mean_mw)
        keys = test.select(*paths.KEYS, "new_mw")
        seed_frame = keys.with_columns(
            mean_mw=pl.Series(mean_mw), **{q: pl.Series(mw[:, i]) for i, q in enumerate(QUANTILES)}
        )
        extra = f"form={form}"
        paths.write_atomic(
            frame=seed_frame,
            path=paths.seed_path(arm=spec.name, month=month_out, index=index),
            extra=extra,
        )
        history = {
            **fitted.history,
            **notes,
            "arm": spec.name,
            "form": form,
            "month": f"{month_out:%Y-%m}",
            "seed_index": index,
            "crossing_share": crossing,
            "mean_scale_factor": scale,
            "n_test": int(test.height),
            "input_columns": columns,
            "cloud_run_days_fitting": cloud_days,
            "cloud_untrained": spec.cloud != "none" and cloud_days == 0,
            "clip_factor": clip_factor,
        }
        paths.write_json_atomic(
            payload=history,
            path=paths.LOSS_DIR / spec.name / f"refit={month_out:%Y-%m-01}_seed={index}.json",
        )
        model_path = paths.MODEL_DIR / spec.name / f"refit={month_out:%Y-%m-01}_seed={index}.pt"
        paths.assert_may_write()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = model_path.with_suffix(".tmp")
        torch.save(
            {"state": fitted.model.state_dict(), "mean": fitted.mean, "std": fitted.std}, tmp
        )
        tmp.rename(model_path)
    test_keys = test0.select(*paths.KEYS, "new_mw")
    nm_all = test_keys["new_mw"].to_numpy()
    average = np.minimum(np.sort(np.mean(tables, axis=0), axis=1), (clip_factor * nm_all)[:, None])
    out = test_keys.with_columns(
        mean_mw=pl.Series(np.mean(mean_tables, axis=0)),
        **{q: pl.Series(average[:, i]) for i, q in enumerate(QUANTILES)},
    )
    paths.write_atomic(
        frame=out, path=paths.arm_path(arm=spec.name, month=month_out), extra=f"form={form}"
    )


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=tuple(paths.ARMS),
        default=["Cmed", *paths.DECIDING_FITTED, "VcovNM", "Cmed806clip"],
        help="Arms to fit (default: every arm except the selection arms).",
    )
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=cal.MAX_EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument(
        "--from-month",
        default="2024-10",
        help="First refit month used (a smoke test uses 2025-08).",
    )
    parser.add_argument(
        "--validation-month",
        default=None,
        help="Smoke test: predict this run month inside the fold's stopping window.",
    )
    parser.add_argument("--force", action="store_true", help="Refit jobs whose table exists.")
    parser.add_argument(
        "--any-month",
        action="store_true",
        help="Smoke test: run every named arm on the named month, whatever the arm's own folds.",
    )
    return parser.parse_args()


def make_jobs(
    *, arms: list[str], months: list[date], any_month: bool = False
) -> list[tuple[str, date]]:
    """Return the (arm, month) jobs in a fixed order: each arm only on its own folds.

    `any_month` (a smoke test) runs every arm on every month named, whatever the arm's own folds.
    """
    return [
        (arm, month)
        for month in months
        for arm in arms
        if any_month or month in paths.arm_months(spec=paths.ARMS[arm])
    ]


def main() -> None:
    """Build the calibration rows once, then fit this worker's jobs."""
    paths.assert_environment()
    args = parse_args()
    months = (
        [date.fromisoformat(f"{m}-01") for m in args.months]
        if args.months
        else list(paths.FOLD_MONTHS)
    )
    sites = args.sites or rows_module.all_sites()
    validation = (
        date.fromisoformat(f"{args.validation_month}-01") if args.validation_month else None
    )
    jobs = make_jobs(arms=args.arms, months=months, any_month=args.any_month)
    mine = jobs[args.worker :: args.workers]
    start = time.time()
    first = date.fromisoformat(f"{args.from_month}-01")
    refits = [r for r in paths.ALL_REFITS if first <= r.date() <= max(months)]
    frame = rows_module.calibration_rows(refits=refits, sites=sites)
    paths.log_time(job=f"build rows worker {args.worker}", start=start, end=time.time())
    print(
        f"worker {args.worker}/{args.workers}: {len(mine)} of {len(jobs)} jobs; {frame.height:,} "
        f"rows",
        flush=True,
    )
    warned = False
    for arm, month in mine:
        spec = paths.ARMS[arm]
        form = paths.form_of(spec=spec)
        out_month = validation or month
        if (
            paths.table_is_current(
                table=paths.arm_path(arm=arm, month=out_month), extra=f"form={form}"
            )
            and not args.force
        ):
            continue
        spent = paths.cpu_seconds_logged()
        if spent >= paths.CPU_HOURS_STOP * 3600.0:
            print("the CPU stop line is reached; stopping before the next fit", flush=True)
            sys.exit(paths.BUDGET_EXIT_CODE)
        if spent >= paths.CPU_HOURS_WARN * 3600.0 and not warned:
            print(f"WARNING: {spent / 3600.0:.2f} CPU hours logged, at the warn line", flush=True)
            warned = True
        job_start = time.time()
        fit_job(
            frame=frame, spec=spec, month=month, epochs=args.epochs, validation_month=validation
        )
        paths.log_time(job=f"fit {arm} {month:%Y-%m}", start=job_start, end=time.time())
        print(f"{arm} {month:%Y-%m}: {time.time() - job_start:.0f} s", flush=True)
    summary = {"worker": args.worker, "jobs": len(mine)}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
