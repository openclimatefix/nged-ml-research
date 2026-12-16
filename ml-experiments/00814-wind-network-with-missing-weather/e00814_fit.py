# ruff: noqa: E402
"""Fit experiment 814's wind networks with masked training copies (arms A and B).

The recipe is experiment 811's arm WS: raw power over the capacity scale `new_mw`, PCHIP wind
inputs, 40 epochs, the 62-day stopping window, one pooled network per refit and seed. The training
set is augmented: every training row appears once unmasked and once (`COPIES` = 1) with a mask
(`e00814_masking.draw_masks`), and the network gets one indicator column (arm A and B) and, for arm
B, ten climatology-spread columns. A masked copy belongs to the fit or stopping split of the row it
copies. Standardisation uses every fit row, copies included.

Phases (each skips fits whose stamp matches):

- `--phase gate`: refits experiment 811's stored arm WS seed 100 at 2026-07-01 with masking and the
  extra columns switched off, and compares the 11-level quantiles with experiment 811's stored
  table to 1e-4 MW. The output goes to `fits/gate`, outside the GPU-hour ledger.
- `--phase held-out --arm A|B`: seeds 100 to 119 at the five held-out refits.
- `--phase release --arm A|B`: seeds 100 to 119 at 2026-12-01.

```bash
PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug>:\
ml-experiments/00811-<slug>:ml-experiments/00814-<slug> OMP_NUM_THREADS=1 \
    systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
    taskset -c 14-19 .venv/bin/python ml-experiments/00814-*/e00814_fit.py --phase held-out --arm A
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
import e00742_solar_fit as e742  # ty: ignore[import-not-found]
import e00745_fitting as fitting  # ty: ignore[import-not-found]
import e00811_common as base  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00814_common as paths
import e00814_masking as masking
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        e742: ("fit_network_with_history",),
        fitting: ("write_fit", "check_gpu_memory", "files_digest", "save_state"),
        network: ("DEVICE", "predict_quantiles"),
        common: ("QUANTILES",),
    }
)

PHASES: Final[tuple[str, ...]] = ("gate", "held-out", "release")
GATE_TOLERANCE_MW: Final[float] = 1e-4
TORCH_VERSION: Final[str] = "2.15.0"
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00814_common.py",
    paths.CODE_DIR / "e00814_masking.py",
)


def split_flags(*, train: pl.DataFrame, refit: datetime) -> tuple[np.ndarray, np.ndarray]:
    """Return the fit and stopping-window flags of experiment 745's 62-day rule."""
    cutoff = refit - timedelta(days=old.STOP_WINDOW_DAYS)
    is_fit = ((train["power_fcst_init_time"] < cutoff) & (train["valid_time"] < cutoff)).to_numpy()
    is_stop = ((train["power_fcst_init_time"] >= cutoff) & (train["valid_time"] < refit)).to_numpy()
    return is_fit, is_stop


def fit_masked(
    *,
    arm: paths.ArmType,
    state_path: Path,
    train: pl.DataFrame,
    sites: list[str],
    refit: datetime,
    seed: int,
    epochs: int,
    copies: int = paths.COPIES,
) -> tuple[dict[str, object], Path, tuple[network.MixtureHead, float, np.ndarray, np.ndarray]]:
    """Train one network on the unmasked rows plus masked copies.

    Returns the history, the temporary state file, and the network with its constant, mean, and
    standard deviation.

    With `copies = 0` the network reads experiment 666's plain design (no indicator, no spread
    columns), which is experiment 811's recipe, used by the gate.
    """
    is_fit, is_stop = split_flags(train=train, refit=refit)
    y = train["target"].to_numpy()
    constant = float(y[is_fit].mean())
    fill = train.filter(pl.Series(is_fit)).select(list(old.WEATHER)).mean().to_numpy()[0]
    year_clims = None
    if arm == "B" and copies:
        years = sorted(train["valid_time"].dt.year().unique().to_list())
        year_clims = {
            y_: masking.build_climatology(train=train, sites=sites, leave_out_year=y_, refit=refit)
            for y_ in years
        }
    none = np.zeros(train.height, dtype=bool)
    if copies == 0:
        x = old.design(frame=train, sites=sites)
        fit_flags, stop_flags, y_all = is_fit, is_stop, y
    else:
        parts = [
            masking.design(
                frame=train,
                sites=sites,
                arm=arm,
                masked=none,
                fill=fill,
                clim=None,
                year_clims=year_clims,
            )
        ]
        for copy in range(copies):
            mask = masking.draw_masks(frame=train, seed=paths.MASK_SEED_BASE + seed * 10 + copy)
            parts.append(
                masking.design(
                    frame=train,
                    sites=sites,
                    arm=arm,
                    masked=mask,
                    fill=fill,
                    clim=None,
                    year_clims=year_clims,
                )
            )
        x = np.concatenate(parts)
        fit_flags, stop_flags = np.tile(is_fit, copies + 1), np.tile(is_stop, copies + 1)
        y_all = np.tile(y, copies + 1)
    mean = x[fit_flags].mean(axis=0)
    std = np.maximum(x[fit_flags].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=np.full(len(y_all), constant),
        y=y_all,
        is_fit=fit_flags,
        is_stop=stop_flags,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    state_tmp = fitting.save_state(
        path=state_path,
        payload={
            "state": state,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "constant": constant,
            "fill": fill.tolist(),
        },
    )
    history["rows"] = len(y_all)
    if year_clims:
        history["climatology_cells"] = sum(c.cells for c in year_clims.values())
        history["climatology_widened_window_cells"] = sum(
            c.widened_window_cells for c in year_clims.values()
        )
        history["climatology_pooled_half_hour_cells"] = sum(
            c.pooled_half_hour_cells for c in year_clims.values()
        )
    return history, state_tmp, (model, constant, mean, std)


def check_gate(*, quantiles: np.ndarray, target: pl.DataFrame, cap: dict, refit: datetime) -> float:
    """Return the largest MW difference from experiment 811's stored table; raise above 1e-4."""
    stored = pl.read_parquet(
        base.fit_dir(arm="WS") / f"refit={refit:%Y-%m-%d}_seed={paths.GATE_SEED}.parquet"
    )
    new_mw = target["site"].replace_strict(
        {f: c["new_mw"] for f, c in cap.items()}, return_dtype=pl.Float64
    )
    table = target.select(*old.KEYS).with_columns(
        **{
            q: pl.Series(quantiles[:, i] * new_mw.to_numpy())
            for i, q in enumerate(common.QUANTILES)
        }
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
        msg = f"the gate failed: largest difference {worst:.2e} MW (limit {GATE_TOLERANCE_MW})"
        raise AssertionError(msg)
    return worst


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear driver
    """Fit every refit and seed of the phase, skipping fits whose stamp matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--arm", choices=("A", "B"))
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--refits", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.phase != "gate" and args.arm is None:
        parser.error("--arm is required outside the gate")
    arm: paths.ArmType = args.arm or "A"
    if args.phase == "gate":
        seeds, refits = (paths.GATE_SEED,), (paths.GATE_REFIT,)
    elif args.phase == "held-out":
        seeds, refits = paths.SEEDS, paths.HELD_OUT_REFITS
    else:
        seeds, refits = paths.SEEDS, (paths.RELEASE_REFIT,)
    if args.refits:
        refits = tuple(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    if args.seeds:
        seeds = tuple(args.seeds)
    if not torch.__version__.startswith(TORCH_VERSION):
        msg = f"torch {torch.__version__} is installed; the fits need {TORCH_VERSION}"
        raise RuntimeError(msg)
    smoke = args.epochs != old.EPOCHS or args.refits is not None or args.seeds is not None
    if smoke and "E00814_DATA_DIR" not in os.environ:
        parser.error("a smoke test (--epochs, --refits, or --seeds) needs E00814_DATA_DIR set")
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    folder = base.features_dir(inputs="WS")
    frame = data.load_cases(sites=sites_frame, folder=folder)
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm={arm} epochs={args.epochs} phase={args.phase}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites]),
    )
    print(
        f"phase {args.phase} arm {arm}: {frame.height:,} cases on {network.DEVICE}; "
        f"stamp {stamp[:12]}",
        flush=True,
    )
    fit_seconds, fits_done = 0.0, 0
    for refit in sorted(refits):
        max_valid = base.HELD_OUT_END if refit in paths.HELD_OUT_REFITS else None
        train, target, cap = data.refit_frames(
            frame=frame, sites=sites_frame, refit=refit, max_valid=max_valid
        )
        for seed in seeds:
            folder_arm = "gate" if args.phase == "gate" else arm
            path = paths.fit_dir(arm=folder_arm) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(f"GPU budget: the fits took {fit_seconds:.0f} s; stopping", flush=True)
                sys.exit(base.BUDGET_EXIT_CODE)
            started = time.time()
            state_path = paths.state_path(arm=folder_arm, refit=refit, seed=seed)
            gate = args.phase == "gate"
            history, state_tmp, fitted = fit_masked(
                arm=arm,
                state_path=state_path,
                train=train,
                sites=sites,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
                copies=0 if gate else paths.COPIES,
            )
            model, constant, mean, std = fitted
            if gate:
                quantiles = network.predict_quantiles(
                    model=model,
                    x=old.design(frame=target, sites=sites),
                    mu=np.full(target.height, constant),
                    mean=mean,
                    std=std,
                )
                worst = check_gate(quantiles=quantiles, target=target, cap=cap, refit=refit)
                print(f"gate passed: largest difference {worst:.2e} MW", flush=True)
                history["gate_largest_difference_mw"] = worst
            history["seconds"] = time.time() - started
            fit_seconds += history["seconds"]
            fits_done += 1
            history["gpu_peak_gb"] = fitting.check_gpu_memory()
            history["stamp"] = stamp
            history["torch_version"] = torch.__version__
            table = (
                target.select(*old.KEYS)
                .head(1)
                .with_columns(refit=pl.lit(refit), seed=pl.lit(seed))
            )
            fitting.write_fit(
                path=path,
                table=table,
                history=history,
                stamp=stamp,
                state_tmp=state_tmp,
                state_path=state_path,
            )
            print(
                f"arm {arm} refit {refit:%Y-%m-%d} seed {seed}: {history['seconds']:.0f} s, "
                f"best epoch {history['best_epoch']}, rows {history['rows']:,}; "
                f"mean {fit_seconds / fits_done:.0f} s per fit",
                flush=True,
            )
    print(f"fits took {fit_seconds:.0f} s", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
