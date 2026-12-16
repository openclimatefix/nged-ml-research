# ruff: noqa: E402
"""Fit experiment 816's arm Z: experiment 811's wind network with idle targets set to zero.

The recipe is experiment 811's arm WS (PCHIP inputs, experiment 745's `fit_and_predict` unedited,
40 epochs, the 62-day stopping window, one pooled network per monthly refit and seed). The only
change is the training target: the target of every half-hour that the refit's as-of idle mask
flags is 0, and the row stays (experiment 784's arm Z). The mask of a refit is rule R0 fitted on
the half-hours before the refit, stopping 5 days earlier, so no flag looks ahead.

Phases (the manager runs one at a time; each skips fits whose stamp matches):

- `--phase gate`: refits seed 100 at 2026-06-01 and compares its 11-level quantiles with
  experiment 784's stored arm Z table, which must agree to 1e-4 MW.
- `--phase empty-mask`: the same fit with no flagged half-hours (the code path of arm Z with an
  empty mask), compared with experiment 811's arm WS table, which must agree to 1e-4 MW. It writes
  to `fits/Z_empty`, never to arm Z's folder.
- `--phase dev`: seeds 105 to 119 at the eight development refits (experiment 784 stored seeds
  100 to 104).
- `--phase held-out`: seeds 100 to 119 at the five held-out refits.

Limits (the manager's slot): cores 26 to 31 through `taskset`, one BLAS thread, at most two
processes of this script at once while the GPU is light, `MemoryMax=16G`, and a stop line of 6.5
GPU-process-hours summed over every recorded fit (warning at 5.5), checked before each fit.

```bash
PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug>:\
ml-experiments/00811-<slug> OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G \
    -p MemorySwapMax=0 taskset -c CORES .venv/bin/python ml-experiments/00816-*/e00816_fit.py \
    --phase PHASE [--seeds 105 106] [--refits 2026-03-01] [--epochs 2 --smoke-farm SITE]
```
"""

import argparse
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00666_network as network  # ty: ignore[import-not-found]
import e00666_wind_fit as old  # ty: ignore[import-not-found]
import e00745_fitting as fitting  # ty: ignore[import-not-found]
import e00745_wind_fit as e745  # ty: ignore[import-not-found]
import e00811_common as common_811  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00816_common as paths
import polars as pl
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        e745: ("fit_and_predict", "SCRIPTS"),
        fitting: ("write_fit", "check_gpu_memory", "files_digest"),
        network: ("DEVICE",),
        common: ("QUANTILES",),
        data: ("load_cases", "refit_frames"),
    }
)

PHASES: Final[tuple[str, ...]] = ("gate", "empty-mask", "dev", "held-out")
GATE_TOLERANCE_MW: Final[float] = 1e-4
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00816_common.py",
    *e745.SCRIPTS,
)


def plan(*, phase: str) -> tuple[tuple[int, ...], tuple[datetime, ...]]:
    """Return the seeds and refits of a phase."""
    match phase:
        case "gate" | "empty-mask":
            return (100,), (paths.GATE_REFIT,)
        case "dev":
            return (
                tuple(s for s in paths.SEEDS if s not in paths.DEV_STORED_SEEDS),
                paths.DEV_REFITS,
            )
        case _:
            return paths.SEEDS, paths.HELD_OUT_REFITS


def zero_flagged(
    *, train: pl.DataFrame, refit: datetime, empty: bool = False
) -> tuple[pl.DataFrame, int]:
    """Return `train` with the target of every flagged half-hour set to 0, and the flag count.

    Args:
        train: The training frame of `e00811_data.refit_frames`, whose `target` is the reading over
            the refit's capacity scale.
        refit: The refit time; the mask is the as-of mask of this refit.
        empty: Use an empty mask (gate G2), which runs every other line of arm Z's code path.

    Returns:
        The frame with the new `target`, and the number of flagged training rows.

    Raises:
        AssertionError: If the mask flags a half-hour inside the 5 days before the refit, which
            the as-of rule leaves unflagged because ERA5 wind does not exist yet.
    """
    mask = (
        pl.read_parquet(paths.mask_path(refit=refit))
        .select("time_series_id", "valid_time")
        .with_columns(masked=pl.lit(value=True))
    )
    if empty:
        mask = mask.clear()
    elif not mask.select(pl.col("valid_time").max()).item() < refit - timedelta(
        days=paths.ERA5_LAG_DAYS
    ):
        msg = f"refit {refit:%Y-%m-%d}: the mask flags a half-hour in the last 5 days"
        raise AssertionError(msg)
    joined = train.join(
        mask.with_columns(pl.col("time_series_id").cast(train["time_series_id"].dtype)),
        on=["time_series_id", "valid_time"],
        how="left",
        validate="m:1",
    ).with_columns(masked=pl.col("masked").fill_null(value=False))
    flagged = int(joined["masked"].sum())
    return (
        joined.with_columns(target=pl.when(pl.col("masked")).then(0.0).otherwise(pl.col("target")))
        .drop("masked")
        .sort("site", *old.KEYS),
        flagged,
    )


def check_gate(*, table: pl.DataFrame, refit: datetime, stored_path: Path) -> float:
    """Return the largest MW difference from a stored table; raise above 1e-4."""
    stored = pl.read_parquet(stored_path)
    joined = stored.join(table, on=old.KEYS, how="inner", suffix="_new")
    if joined.height != stored.height:
        msg = f"the gate fit has {joined.height} of the stored table's {stored.height} rows"
        raise AssertionError(msg)
    worst = max(
        float(joined.select((pl.col(q) - pl.col(f"{q}_new")).abs().max()).item())
        for q in common.QUANTILES
    )
    if worst > GATE_TOLERANCE_MW:
        msg = (
            f"the refit gate failed: largest difference {worst:.2e} MW (limit {GATE_TOLERANCE_MW})"
        )
        raise AssertionError(msg)
    return worst


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear driver
    """Fit every refit and seed of the phase, skipping fits whose stamp matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument(
        "--smoke-farm", help="Fit on the farm with this site name only (a smoke test)."
    )
    parser.add_argument("--refits", nargs="+", help="Override the phase's refits.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the phase's seeds.")
    args = parser.parse_args()
    seeds, refits = plan(phase=args.phase)
    empty = args.phase == "empty-mask"
    if args.refits:
        refits = tuple(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
        if "E00816_DATA_DIR" not in os.environ and not set(refits) <= set(
            plan(phase=args.phase)[1]
        ):
            parser.error("a phase fits only its own refits, so no fit skips the gate check")
    if args.seeds:
        seeds = tuple(args.seeds)
        if args.phase == "dev" and set(seeds) & set(paths.DEV_STORED_SEEDS):
            parser.error(
                "the dev phase never fits seeds 100 to 104: experiment 784's networks stand"
            )
    if not torch.__version__.startswith(paths.TORCH_VERSION):
        msg = f"torch {torch.__version__} is installed; the fits need {paths.TORCH_VERSION}"
        raise RuntimeError(msg)
    smoke = args.smoke_farm is not None or args.epochs != old.EPOCHS
    if smoke and "E00816_DATA_DIR" not in os.environ:
        parser.error("a smoke test (--smoke-farm or --epochs) needs E00816_DATA_DIR set")
    sites_frame = wind_sites().sort("site")
    if args.smoke_farm:
        sites_frame = sites_frame.filter(pl.col("site") == args.smoke_farm)
        if sites_frame.height != 1:
            parser.error(f"--smoke-farm {args.smoke_farm} matches no site name")
    sites = sites_frame["site"].to_list()
    folder = common_811.features_dir(inputs="WS")
    frame = data.load_cases(sites=sites_frame, folder=folder)
    mask_files = [paths.mask_path(refit=r) for r in sorted(refits)]
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm=Z empty={empty} epochs={args.epochs} farm={args.smoke_farm}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites])
        + "".join(f"{p.parent.name}:{fitting.files_digest(files=[p])}" for p in mask_files),
    )
    print(
        f"phase {args.phase} arm Z: {frame.height:,} cases on {network.DEVICE}; stamp {stamp[:12]}"
    )
    started = time.time()
    fit_seconds = 0.0
    fits_done = 0
    for refit in sorted(refits):
        max_valid = paths.HELD_OUT_END if refit in paths.HELD_OUT_REFITS else None
        train, target, cap = data.refit_frames(
            frame=frame, sites=sites_frame, refit=refit, max_valid=max_valid
        )
        train, flagged = zero_flagged(train=train, refit=refit, empty=empty)
        last_train = train.select(pl.col("valid_time").max()).item()
        for seed in seeds:
            folder_out = paths.fit_dir(empty=empty)
            path = folder_out / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s; stopping before refit "
                    f"{refit:%Y-%m-%d} seed {seed}",
                    flush=True,
                )
                sys.exit(paths.BUDGET_EXIT_CODE)
            recorded = paths.recorded_gpu_hours()
            if recorded >= paths.STOP_LINE_HOURS:
                print(f"STOP LINE: {recorded:.2f} GPU-process-hours recorded", flush=True)
                sys.exit(paths.BUDGET_EXIT_CODE)
            if recorded >= paths.WARN_HOURS:
                print(f"WARNING: {recorded:.2f} GPU-process-hours recorded", flush=True)
            fit_started = time.time()
            state_path = paths.model_dir(empty=empty) / f"wind_S_Z_{refit:%Y-%m-%d}_seed{seed}.pt"
            fraction, history, state_tmp = e745.fit_and_predict(
                state_path=state_path,
                train=train,
                target=target,
                sites=sites,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
            )
            history["seconds"] = time.time() - fit_started
            fit_seconds += history["seconds"]
            fits_done += 1
            history["phase"] = args.phase
            history["train_rows"] = train.height
            history["train_rows_flagged"] = flagged
            history["target_rows"] = target.height
            history["last_train_time"] = f"{last_train}"
            history["gpu_peak_gb"] = fitting.check_gpu_memory()
            history["stamp"] = stamp
            history["torch_version"] = torch.__version__
            new_mw = target["site"].replace_strict(
                {f: cap[f]["new_mw"] for f in sites}, return_dtype=pl.Float64
            )
            table = target.select(*old.KEYS).with_columns(
                refit=pl.lit(refit),
                seed=pl.lit(seed),
                new_mw=new_mw,
                **{
                    q: pl.Series(fraction[:, i] * new_mw.to_numpy())
                    for i, q in enumerate(common.QUANTILES)
                },
            )
            if args.phase in ("gate", "empty-mask") and not smoke:
                stored_path = (
                    paths.EXP784_DIR / "fits" / "Z"
                    if args.phase == "gate"
                    else paths.EXP811_DIR / "fits" / "WS"
                ) / f"refit={refit:%Y-%m-%d}_seed=100.parquet"
                worst = check_gate(table=table, refit=refit, stored_path=stored_path)
                print(f"{args.phase} gate passed: largest difference {worst:.2e} MW", flush=True)
            fitting.write_fit(
                path=path,
                table=table,
                history=history,
                stamp=stamp,
                state_tmp=state_tmp,
                state_path=state_path,
            )
            print(
                f"arm Z refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
                f"{history['seconds']:.0f} s the fit, best epoch {history['best_epoch']}, "
                f"{flagged:,} flagged training rows, GPU peak {history['gpu_peak_gb']:.2f} GB; "
                f"mean {fit_seconds / fits_done:.0f} s per fit so far",
                flush=True,
            )
    print(
        f"fits took {fit_seconds:.0f} s in all, {time.time() - started:.0f} s elapsed", flush=True
    )


if __name__ == "__main__":
    paths.guarded_main(main)
