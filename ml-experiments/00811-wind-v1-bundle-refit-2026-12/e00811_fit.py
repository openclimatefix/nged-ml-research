# ruff: noqa: E402
"""Fit experiment 811's wind networks: arm WS (PCHIP inputs) and arm WL (linear inputs).

The recipe is experiment 784's arm R, which is experiment 745's `fit_and_predict` unedited with no
idle mask: raw power over the capacity scale `new_mw`, 40 epochs, the 62-day stopping window, one
pooled network per monthly refit and seed. A refit trains on cases whose run stamp and valid time
are both before the refit, which `e00811_data.refit_frames` asserts, and the manifest records the
refit time as the training cut-off. Every output goes to experiment 811's data folder (or to
`E00811_DATA_DIR`, for a smoke test), never to an earlier experiment's folder.

Phases (the manager runs one at a time; each skips fits whose stamp matches):

- `--phase gate`: refits arm WS seed 100 at 2026-06-01 and compares its 11-level quantiles with
  experiment 784's stored arm R table, which must agree to 1e-4 MW.
- `--phase dev`: arm WS seeds 105 to 119 at the eight development refits (experiment 784 stored
  seeds 100 to 104).
- `--phase held-out`: arm WS seeds 100 to 119 at the five held-out refits.
- `--phase wl`: arm WL seeds 100 to 104 at the five held-out refits.
- `--phase release`: arm WS seeds 100 to 119 at 2026-12-01.

    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        taskset -c CORES .venv/bin/python ml-experiments/00811-*/e00811_fit.py --phase PHASE \
        [--epochs 2 --smoke-farm W1 --refits 2026-03-01] [--budget-seconds 4000]
"""

import argparse
import os
import sys
import time
from datetime import UTC, datetime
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
import e00811_common as paths
import e00811_data as data
import polars as pl
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        e745: ("fit_and_predict", "SCRIPTS"),
        fitting: ("write_fit", "check_gpu_memory", "files_digest"),
        network: ("DEVICE",),
        common: ("QUANTILES",),
    }
)

PHASES: Final[tuple[str, ...]] = ("gate", "dev", "held-out", "wl", "release")
GATE_TOLERANCE_MW: Final[float] = 1e-4
TORCH_VERSION: Final[str] = "2.15.0"
"""Every fit of the release recipe runs under this torch version."""
GATE_REFIT: Final[datetime] = datetime(2026, 6, 1, tzinfo=UTC)
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00811_common.py",
    paths.CODE_DIR / "e00811_data.py",
    *e745.SCRIPTS,
)


def plan(*, phase: str) -> tuple[paths.ArmType, tuple[int, ...], tuple[datetime, ...]]:
    """Return the arm, seeds, and refits of a phase."""
    match phase:
        case "gate":
            return "WS", (100,), (GATE_REFIT,)
        case "dev":
            return (
                "WS",
                tuple(s for s in paths.SEEDS if s not in paths.DEV_STORED_SEEDS),
                paths.DEV_REFITS,
            )
        case "held-out":
            return "WS", paths.SEEDS, paths.HELD_OUT_REFITS
        case "wl":
            return "WL", paths.WL_SEEDS, paths.HELD_OUT_REFITS
        case _:
            return "WS", paths.SEEDS, (paths.RELEASE_REFIT,)


def check_gate(*, table: pl.DataFrame, refit: datetime) -> float:
    """Return the largest MW difference from experiment 784's stored table; raise above 1e-4."""
    stored = pl.read_parquet(
        paths.EXP784_DIR / "fits" / "R" / f"refit={refit:%Y-%m-%d}_seed=100.parquet"
    )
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


def main() -> None:  # noqa: PLR0915 - one linear driver
    """Fit every refit and seed of the phase, skipping fits whose stamp matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--smoke-farm", help="Fit on one farm only (a smoke test).")
    parser.add_argument("--refits", nargs="+", help="Override the phase's refits (a smoke test).")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the phase's seeds.")
    args = parser.parse_args()
    arm, seeds, refits = plan(phase=args.phase)
    if args.refits:
        refits = tuple(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    if args.seeds:
        seeds = tuple(args.seeds)
        if args.phase == "dev" and set(seeds) & set(paths.DEV_STORED_SEEDS):
            parser.error(
                "the dev phase never fits seeds 100 to 104: experiment 784's networks stand"
            )
    if not torch.__version__.startswith(TORCH_VERSION):
        msg = f"torch {torch.__version__} is installed; the fits need {TORCH_VERSION}"
        raise RuntimeError(msg)
    smoke = args.smoke_farm is not None or args.epochs != old.EPOCHS
    if smoke and "E00811_DATA_DIR" not in os.environ:
        parser.error("a smoke test (--smoke-farm or --epochs) needs E00811_DATA_DIR set")
    sites_frame = wind_sites().sort("site")
    if args.smoke_farm:
        sites_frame = sites_frame.filter(pl.col("site") == args.smoke_farm)
    sites = sites_frame["site"].to_list()
    folder = paths.features_dir(inputs=paths.ARM_INPUTS[arm])
    frame = data.load_cases(sites=sites_frame, folder=folder)
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm={arm} epochs={args.epochs} farm={args.smoke_farm}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites]),
    )
    print(
        f"phase {args.phase} arm {arm}: {frame.height:,} cases on {network.DEVICE}; "
        f"stamp {stamp[:12]}"
    )
    started = time.time()
    fit_seconds = 0.0
    fits_done = 0
    for refit in sorted(refits):
        max_valid = paths.HELD_OUT_END if refit in paths.HELD_OUT_REFITS else None
        train, target, cap = data.refit_frames(
            frame=frame, sites=sites_frame, refit=refit, max_valid=max_valid
        )
        last_train = train.select(pl.col("valid_time").max()).item()
        for seed in seeds:
            path = paths.fit_dir(arm=arm) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s; stopping before refit "
                    f"{refit:%Y-%m-%d} seed {seed}",
                    flush=True,
                )
                sys.exit(paths.BUDGET_EXIT_CODE)
            fit_started = time.time()
            state_path = paths.model_dir(arm=arm) / f"wind_S_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"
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
            history["train_rows"] = train.height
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
            if args.phase == "gate":
                worst = check_gate(table=table, refit=refit)
                print(f"refit gate passed: largest difference {worst:.2e} MW", flush=True)
            fitting.write_fit(
                path=path,
                table=table,
                history=history,
                stamp=stamp,
                state_tmp=state_tmp,
                state_path=state_path,
            )
            print(
                f"arm {arm} refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
                f"{history['seconds']:.0f} s the fit, best epoch {history['best_epoch']}, "
                f"GPU peak {history['gpu_peak_gb']:.2f} GB; mean {fit_seconds / fits_done:.0f} s "
                f"per fit so far",
                flush=True,
            )
    print(
        f"fits took {fit_seconds:.0f} s in all, {time.time() - started:.0f} s elapsed", flush=True
    )


if __name__ == "__main__":
    paths.guarded_main(main)
