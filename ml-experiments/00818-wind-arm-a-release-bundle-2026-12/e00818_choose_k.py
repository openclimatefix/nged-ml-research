# ruff: noqa: E402
"""Choose the widening constant for masked rows (step 1 of experiment 818), on development refits.

Stage `fit` fits arm A of experiment 814 at the eight development refits (2025-11-01 to
2026-06-01) with seeds 100 to 104, by experiment 814's own `fit_masked`, and writes each fit's
state and loss history under this experiment's `dev/` folder. Stage `choose` reads those fits,
and for every k of the grid reads the 5-seed mean on every development row (valid time before
2026-07-01) with the whole run masked and with every lead past 24, 72, and 144 hours masked. It
picks k by `pick_k`'s rule, shifted by `seed_shift.json`, and writes `k_choice.json` once. No
held-out row is read.

```bash
PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811, 00814, and 00818 folders> OMP_NUM_THREADS=1 \
    taskset -c 8-13 .venv/bin/python ml-experiments/00818-*/e00818_choose_k.py --stage fit
```
"""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_wind_fit as old  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00745_fitting as fitting  # ty: ignore[import-not-found]
import e00811_calibration as calibration  # ty: ignore[import-not-found]
import e00811_common as base  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00814_common as e814  # ty: ignore[import-not-found]
import e00814_fit as fit814  # ty: ignore[import-not-found]
import e00814_masking as masking  # ty: ignore[import-not-found]
import e00814_scoring as scoring  # ty: ignore[import-not-found]
import e00818_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

TORCH_VERSION = "2.15.0"
"""The version every fit of this experiment needs."""


def fit_stage(
    *, refits: tuple[datetime, ...], seeds: tuple[int, ...], epochs: int, budget_seconds: float
) -> None:
    """Fit arm A at each development refit and seed, skipping fits whose stamp matches."""
    if not torch.__version__.startswith(TORCH_VERSION):
        msg = f"torch {torch.__version__} is installed; the fits need {TORCH_VERSION}"
        raise RuntimeError(msg)
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    folder = base.features_dir(inputs="WS")
    frame = data.load_cases(sites=sites_frame, folder=folder)
    stamp = paths.code_stamp(
        scripts=(Path(__file__), paths.CODE_DIR / "e00818_common.py", *fit814.SCRIPTS),
        options=f"dev arm=A epochs={epochs}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites]),
    )
    fit_seconds, fits_done = 0.0, 0
    for refit in sorted(refits):
        train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
        for seed in seeds:
            path = paths.dev_fit_dir() / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= budget_seconds:
                print(f"GPU budget: the fits took {fit_seconds:.0f} s; stopping", flush=True)
                sys.exit(base.BUDGET_EXIT_CODE)
            started = time.time()
            state_path = paths.dev_state_path(refit=refit, seed=seed)
            history, state_tmp, _ = fit814.fit_masked(
                arm="A",
                state_path=state_path,
                train=train,
                sites=sites,
                refit=refit,
                seed=seed,
                epochs=epochs,
            )
            history["seconds"] = time.time() - started
            fit_seconds += history["seconds"]
            fits_done += 1
            history["gpu_peak_gb"] = fitting.check_gpu_memory()
            history["stamp"] = stamp
            history["torch_version"] = torch.__version__
            table = (
                train.select(*old.KEYS).head(1).with_columns(refit=pl.lit(refit), seed=pl.lit(seed))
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
                f"dev refit {refit:%Y-%m-%d} seed {seed}: {history['seconds']:.0f} s, "
                f"best epoch {history['best_epoch']}; mean {fit_seconds / fits_done:.0f} s per fit",
                flush=True,
            )
    print(f"fits took {fit_seconds:.0f} s", flush=True)


SCENARIOS: Final[tuple[str, ...]] = ("S1", "S2_24h", "S2_72h", "S2_144h", "S3_25", "S3_50", "S3_75")
"""The masked scenarios scored on development rows; the S3 ones are reported and do not choose."""
CHOOSING: Final[tuple[str, ...]] = ("S1", "S2_24h", "S2_72h", "S2_144h")


def pick_k(*, table: dict[float, dict[str, Any]], shift: float) -> dict[str, Any]:
    """Return the decision of the plan's rule on a table keyed by k.

    The rule: with `target` = 90% minus the seed-count shift, take the k whose whole-run-masked (S1)
    share inside the 5-95% band is closest to `target` among the k that meet every condition: S1
    inside within 2 points of `target`; S1 below q01 at most 1.5% and above q99 at most 1.0%; the
    share inside in each of S1's four lead bands and in each of the three cut-off scenarios (every
    lead past 24, 72, or 144 hours masked) at least 88% minus the shift. With no such k, return `k`
    None.

    Args:
        table: Per k, the shares of each scenario (`S1`, `S2_*`, `S3_*`) and `S1_bands`.
        shift: Seeds 20 minus seeds 10 share inside the band, from `seed_shift.json`.

    Returns:
        `k`, `status`, `at_grid_edge`, `target`, and `floor`.
    """
    target = paths.TARGET - shift
    floor = paths.FLOOR - shift
    allowed = {}
    for k, row in table.items():
        s1 = row["S1"]
        ok = (
            abs(s1["inside"] - target) <= paths.DEV_HALF_WINDOW
            and s1["below_q01"] <= paths.LOWER_TAIL_LIMIT
            and s1["above_q99"] <= paths.UPPER_TAIL_LIMIT
            and all(band["inside"] >= floor for band in row["S1_bands"])
            and all(row[name]["inside"] >= floor for name in CHOOSING[1:])
        )
        if ok:
            allowed[k] = row
    out = {"target": target, "floor": floor}
    if not allowed:
        return {
            **out,
            "k": None,
            "status": "no k meets the development rule",
            "at_grid_edge": False,
        }
    best = min(allowed, key=lambda k: (abs(allowed[k]["S1"]["inside"] - target), k))
    edge = best in (min(paths.K_GRID), max(paths.K_GRID))
    status = "chosen at the edge of the grid; widen the grid" if edge else "chosen"
    return {**out, "k": best, "status": status, "at_grid_edge": edge}


def pick_k_amended(*, table: dict[float, dict[str, Any]], shift: float) -> dict[str, Any]:
    """Return the amended rule's decision (the plan page's Amendment of 2026-12-16).

    The amended rule is one-sided: S1 inside the band at least `target` minus 2 points, which is
    `floor`; S1 below q01 at most 1.5% and above q99 at most 1.0%; every S1 lead band and each
    cut-off scenario at least `floor`. It takes the smallest k that meets every condition.

    Args:
        table: Per k, the shares of each scenario and `S1_bands`, as `pick_k` takes them.
        shift: The seed-count shift of `seed_shift.json`.

    Returns:
        `k` (None when no k qualifies), `status`, `at_grid_edge`, `target`, and `floor`.
    """
    target = paths.TARGET - shift
    floor = paths.FLOOR - shift
    allowed = [
        k
        for k, row in sorted(table.items())
        if row["S1"]["inside"] >= floor
        and row["S1"]["below_q01"] <= paths.LOWER_TAIL_LIMIT
        and row["S1"]["above_q99"] <= paths.UPPER_TAIL_LIMIT
        and all(band["inside"] >= floor for band in row["S1_bands"])
        and all(row[name]["inside"] >= floor for name in CHOOSING[1:])
    ]
    out = {"target": target, "floor": floor, "rule": "amended 2026-12-16 (post hoc)"}
    if not allowed:
        return {**out, "k": None, "status": "no k meets the amended rule", "at_grid_edge": False}
    best = allowed[0]
    edge = best in (min(paths.K_GRID), max(paths.K_GRID))
    status = "chosen post hoc at the edge of the grid" if edge else "chosen post hoc"
    return {**out, "k": best, "status": status, "at_grid_edge": edge}


def amend_stage() -> None:
    """Apply the amended rule to the stored development table, and write `k_choice_amended.json`."""
    out_path = paths.DATA_DIR / "k_choice_amended.json"
    if out_path.exists():
        msg = f"{out_path} exists; the amended k is chosen once"
        raise FileExistsError(msg)
    original = json.loads((paths.DATA_DIR / "k_choice.json").read_text())
    table = {float(k): row for k, row in original["development"].items()}
    decision = pick_k_amended(table=table, shift=float(original["seed_count_shift"]))
    record = {**decision, "pre_registered_outcome": original["status"]}
    out_path.write_text(json.dumps(record, indent=2))
    print(f"{decision}; wrote {out_path}", flush=True)
    if decision["k"] is None:
        sys.exit(base.FAILURE_EXIT_CODE)


def choose_stage(*, refits: tuple[datetime, ...], seeds: tuple[int, ...], smoke: bool) -> None:
    """Score the development fits at every k, and write `k_choice.json` once."""
    out_path = paths.DATA_DIR / ("k_choice_smoke.json" if smoke else "k_choice.json")
    if out_path.exists():
        msg = f"{out_path} exists; k is chosen once"
        raise FileExistsError(msg)
    shift = float(
        json.loads((paths.DATA_DIR / "seed_shift.json").read_text())["shift_20_minus_dev_seeds"]
    )
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=base.features_dir(inputs="WS"))
    # rows, inside, below q01, above q99
    counts = {k: {n: np.zeros(4) for n in SCENARIOS} for k in paths.K_GRID}
    band_counts = {k: np.zeros((4, 4)) for k in paths.K_GRID}
    full_counts = np.zeros(4)
    for refit in refits:
        train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
        )
        actual = rows["power"].to_numpy() / calibration.new_mw_of(rows=rows, cap=cap)
        lead = rows["lead_run_hours"].to_numpy()
        band = rows["band"].to_numpy()
        run_key = rows["power_fcst_init_time"].dt.epoch("s").to_numpy()
        unique, inverse = np.unique(run_key, return_inverse=True)
        uniform = np.random.default_rng(e814.SCENARIO_SEED).random(len(unique))[inverse]
        masks = scoring.scenario_masks(lead_hours=lead, run_uniform=uniform)
        fill = paths.fit_fill(train=train, refit=refit)
        states = [readout.load_state(path=paths.dev_state_path(refit=refit, seed=s)) for s in seeds]
        stored_fill = np.array(
            torch.load(
                paths.dev_state_path(refit=refit, seed=seeds[0]),
                weights_only=True,
                map_location="cpu",
            )["fill"]
        )
        if not np.allclose(stored_fill, fill):
            msg = f"refit {refit:%Y-%m-%d}: the stored fill differs from the recomputed one"
            raise AssertionError(msg)
        x_masked = masking.design(
            frame=rows,
            sites=sites,
            arm="A",
            masked=np.ones(rows.height, dtype=bool),
            fill=fill,
            clim=None,
        )
        x_full = masking.design(
            frame=rows,
            sites=sites,
            arm="A",
            masked=np.zeros(rows.height, dtype=bool),
            fill=fill,
            clim=None,
        )
        f0 = readout.forecast(
            states=states, x=x_full, levels=paths.LEVELS, k=paths.K_FULL_WEATHER, cap=paths.CAP
        )
        full_counts += _counts(actual=actual, forecast=f0)
        for k in paths.K_GRID:
            f1 = readout.forecast(
                states=states, x=x_masked, levels=paths.LEVELS, k=k, cap=paths.CAP
            )
            for name in SCENARIOS:
                fc = np.where(masks[name][:, None], f1, f0)
                sel = masks[name]
                counts[k][name] += _counts(actual=actual[sel], forecast=fc[sel])
            for b in range(4):
                sel = band == b
                band_counts[k][b] += _counts(actual=actual[sel], forecast=f1[sel])
        print(f"refit {refit:%Y-%m-%d}: {rows.height:,} rows scored", flush=True)
    table = {
        k: {
            **{n: _shares(counts[k][n]) for n in SCENARIOS},
            "S1_bands": [_shares(band_counts[k][b]) for b in range(4)],
        }
        for k in paths.K_GRID
    }
    decision = pick_k(table=table, shift=shift)
    record = {
        **decision,
        "seed_count_shift": shift,
        "development": {f"{k:.3f}": row for k, row in table.items()},
        "development_full_weather_at_k_full_weather": _shares(full_counts),
        "refits": [f"{r:%Y-%m-%d}" for r in refits],
        "seeds": list(seeds),
    }
    out_path.write_text(json.dumps(record, indent=2))
    print(f"{decision}; wrote {out_path}", flush=True)
    if decision["k"] is None and not smoke:
        sys.exit(base.FAILURE_EXIT_CODE)


def _counts(*, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return rows, rows inside the 5-95% band, below q01, and above q99."""
    clipped = np.clip(actual, 0.0, None)
    return np.array(
        [
            len(actual),
            ((clipped >= forecast[:, scoring.Q05]) & (clipped <= forecast[:, scoring.Q95])).sum(),
            (clipped < forecast[:, scoring.Q01]).sum(),
            (clipped > forecast[:, scoring.Q99]).sum(),
        ],
        dtype=np.float64,
    )


def _shares(counts: np.ndarray) -> dict[str, float]:
    """Return the shares inside the band, below q01, and above q99, and the row count."""
    return {
        "count": int(counts[0]),
        "inside": float(counts[1] / counts[0]),
        "below_q01": float(counts[2] / counts[0]),
        "above_q99": float(counts[3] / counts[0]),
    }


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("fit", "choose", "amend"), required=True)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--refits", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    refits = (
        tuple(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
        if args.refits
        else paths.DEV_REFITS
    )
    seeds = tuple(args.seeds) if args.seeds else paths.DEV_SEEDS
    smoke = "E00818_DATA_DIR" in os.environ
    if args.epochs != old.EPOCHS and not smoke:
        parser.error("--epochs other than the recipe's needs E00818_DATA_DIR set (a smoke test)")
    if args.stage == "fit":
        fit_stage(
            refits=refits, seeds=seeds, epochs=args.epochs, budget_seconds=args.budget_seconds
        )
    elif args.stage == "amend":
        amend_stage()
    else:
        choose_stage(refits=refits, seeds=seeds, smoke=smoke)


if __name__ == "__main__":
    paths.guarded_main(main)
