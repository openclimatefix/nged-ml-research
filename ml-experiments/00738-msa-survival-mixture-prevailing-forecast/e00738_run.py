# ruff: noqa: E501
"""The one entry point of experiment 738: one function per stage, started by `run.sh` or `run_workers.sh`.

Stages in run order: `phase0` (curves, the stratum check, the gallery, the age head check),
`review-mark`, `smoke-fit`, `smoke-predict`, `smoke-collect`, `screen-fits` (fits, then predictions
of the 4 screen folds at seed 0), `gate`, `gate-remedy`, `screen-score`, `full-fits`, `predict`,
`score`, `members`, `protocol`, `report`, and `figures`. A stage needs the marker of the stage before
it, and the review marker must hold the hash of the current code. A failed task writes
`failed/task_<name>.json` with the message and the traceback, and a later successful run of the task
moves that record into `failed/archive/`. A failed CPU stage exits with code 3, a failed GPU chain with
code 5 (and the gate's second failure), the gate's first failure with code 6, and a launcher that
finds the GPU busy with code 75.

Every fit and every prediction job runs in a child process of its own (`one-task`), because
experiment 713's pipeline reads its month and phase once, when it is imported. The parent process
keeps the ledger, the failure records, and the done markers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import e00738_common as common
import e00738_phases as phases
import numpy as np

SMOKE_STAGES: Final[frozenset[str]] = frozenset({"smoke-fit", "smoke-predict", "smoke-collect"})
"""The stages that read their prerequisite markers from the data folder and write the rest to a
scratch folder."""
GPU_STAGES: Final[frozenset[str]] = frozenset(
    {"smoke-fit", "smoke-predict", "screen-fits", "full-fits", "predict", "gate-remedy"}
)
STAGES: Final[tuple[str, ...]] = (
    "phase0",
    "review-mark",
    "smoke-fit",
    "smoke-predict",
    "smoke-collect",
    "screen-fits",
    "gate",
    "gate-remedy",
    "screen-score",
    "full-fits",
    "predict",
    "score",
    "members",
    "protocol",
    "report",
    "figures",
    "one-task",
)
PROJECTED_GPU_HOURS: Final[float] = 6.3


# ---------------------------------------------------------------------------------------------
# Job lists (pure)
# ---------------------------------------------------------------------------------------------
def fit_jobs(
    *, screen: bool, drop_ld: bool = False, seeds: tuple[int, ...] = common.SEEDS
) -> list[tuple[str, dict[str, Any]]]:
    """Return the fit jobs in the order seed, then fold, then arm.

    Args:
        screen: True for the 20 screen fits (4 folds, seed 0, 5 arms); False for the other fits.
        drop_ld: Cut LD from the fits outside the screen (the first cut of the cost plan).
        seeds: The seeds of the full set (the second cut keeps seeds 0 and 1).

    Returns:
        The names and keyword arguments of the tasks.
    """
    arms = tuple(a for a in common.FIT_ARMS if not (drop_ld and not screen and a == "LD"))
    jobs: list[tuple[str, dict[str, Any]]] = []
    if screen:
        jobs.extend(
            (
                f"fit_{a}_{m}_s{common.SCREEN_SEED}",
                {"arm": a, "month": m, "seed": common.SCREEN_SEED},
            )
            for m in common.SCREEN_FOLDS
            for a in arms
        )
        return jobs
    for s in seeds:
        for m in common.FOLDS:
            if s == common.SCREEN_SEED and m in common.SCREEN_FOLDS:
                continue
            jobs.extend((f"fit_{a}_{m}_s{s}", {"arm": a, "month": m, "seed": s}) for a in arms)
    return jobs


def predict_jobs(
    *, screen: bool, seeds: tuple[int, ...] = common.SEEDS
) -> list[tuple[str, dict[str, Any]]]:
    """Return the prediction jobs, one per fold and seed (the 4 screen jobs, or the other 20)."""
    out = []
    for s in seeds:
        for m in common.FOLDS:
            is_screen = s == common.SCREEN_SEED and m in common.SCREEN_FOLDS
            if is_screen == screen:
                out.append((f"predict_{m}_s{s}", {"month": m, "seed": s}))
    return out


def count_fits() -> int:
    """Return the number of fits of the full plan: 120."""
    return len(fit_jobs(screen=True)) + len(fit_jobs(screen=False))


# ---------------------------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------------------------
def task_fit(*, arm: str, month: str, seed: int, device: str) -> None:
    """Fit one arm in this process; the gate's remedy flag, once set, applies to every head fit.

    Run only in a child process (`one-task`), because the pipeline of experiment 713 is imported for
    one month and one phase per process.
    """
    import e00738_fit as fit
    import e00738_gate as gate

    fit.fit_job(
        arm=arm,
        month=month,
        seed=seed,
        device=device,
        remedy=arm != common.ARM_W0 and gate.remedy_active(),
    )


def task_predict(
    *,
    month: str,
    seed: int,
    device: str,
    arms: tuple[str, ...] | None = None,
    only: tuple[str, ...] | None = None,
) -> None:
    """Predict the arms and panels of one fold and seed in this process (a child process only)."""
    import e00738_predict as pred

    pred.run_job(month=month, seed=seed, device=device, arms=arms, only=only)


def child_argv(
    *,
    kind: str,
    month: str,
    seed: int,
    device: str,
    arm: str | None = None,
    arms: tuple[str, ...] | None = None,
    only: tuple[str, ...] | None = None,
) -> list[str]:
    """Return the command line of the child process that runs one fit or prediction job."""
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "one-task",
        "--kind",
        kind,
        "--month",
        month,
        "--seed",
        str(seed),
        "--device",
        device,
    ]
    if arm is not None:
        argv += ["--arm", arm]
    if arms is not None:
        argv += ["--arms", ",".join(arms)]
    if only is not None:
        argv += ["--only", ",".join(only)]
    return argv


def sub_fit(
    *, arm: str, month: str, seed: int, device: str, extra_env: dict[str, str] | None = None
) -> None:
    """Fit one arm in a child process of its own, in the training phase of its month."""
    phases.run_child(
        argv=child_argv(kind="fit", arm=arm, month=month, seed=seed, device=device),
        env=phases.child_env(month=month, phase="train", extra=extra_env),
    )


def sub_predict(
    *,
    month: str,
    seed: int,
    device: str,
    arms: tuple[str, ...] | None = None,
    only: tuple[str, ...] | None = None,
    extra_env: dict[str, str] | None = None,
) -> None:
    """Predict the arms and panels of one fold and seed in a child process of its own, in the prediction phase."""
    phases.run_child(
        argv=child_argv(
            kind="predict", arms=arms, only=only, month=month, seed=seed, device=device
        ),
        env=phases.child_env(month=month, phase="predict", extra=extra_env),
    )


def stage_one_task(*, args: argparse.Namespace) -> None:
    """Run one fit or prediction job in this process; the parent process started it for this job alone."""
    if args.kind == "age_rows":
        task_age_rows(month=args.month)
    elif args.kind == "fit":
        task_fit(arm=args.arm, month=args.month, seed=args.seed, device=args.device)
    else:
        task_predict(
            month=args.month,
            seed=args.seed,
            device=args.device,
            arms=tuple(args.arms.split(",")) if args.arms else None,
            only=tuple(args.only.split(",")) if args.only else None,
        )


def load_fold(*, month: str, phase: str, device: str) -> tuple[Any, Any, np.ndarray]:
    """Return (data, 713 world, is_mw) of a fold in the given phase; the phase variable is read at import."""
    os.environ["E00667_PHASE"] = phase
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00738_fit as fit

    data = fit.load_fold_data(month=month, phase=phase, seed=0, device=device)
    tw = tr.World(
        source=data.source,
        cutoff_idx=data.cutoff_idx,
        clean=data.clean,
        target_mean=data.target_mean,
        target_std=data.target_std,
        month=month,
        placebo_pool=tr.block_pool(clean=data.clean),
    )
    return data, tw, fit.fold_world()[2]


def task_curves(*, month: str) -> None:
    """Build the fold's empirical survival curve and record its error against the generator's.

    The arms use the empirical curve of the training worlds' drawn durations. A fitted Weibull (or
    the best of the four families) is recorded beside it for the report only. The task fails when the
    empirical curve is more than `CURVE_ERROR_MAX` from the generator's at a checkpoint.
    """
    import e00650_common as c650  # ty: ignore[unresolved-import]
    import e00738_fit as fit
    import e00738_survival as surv
    import numpy as np

    is_mw = fit.fold_world()[2]
    cutoff = c650.month_start_idx(month=month)
    durations = fit.fold_durations(month=month, seed=0, cutoff_idx=cutoff, is_mw=is_mw)
    curve = surv.EmpiricalCurve.of(durations_days=durations)
    weibull = surv.fit_curve(durations_days=durations)
    err = surv.curve_error(curve=curve)
    weibull_err = surv.curve_error(curve=weibull)
    result = {
        "family": "empirical",
        "n_durations": int(durations.size),
        "error": err,
        "error_ok": surv.curve_error_ok(curve=curve),
        "worst": float(np.max(list(err.values()))),
        "report_only_fitted_family": {
            "family": weibull.family,
            "params": list(weibull.params),
            "error": weibull_err,
            "worst": float(np.max(list(weibull_err.values()))),
        },
    }
    common.atomic_json(obj=result, path=common.OUT / "curves" / f"{month}.json")
    if not result["error_ok"]:
        msg = f"the empirical survival curve of fold {month} is off the generator's: {err}"
        raise AssertionError(msg)


def task_strata_check() -> None:
    """Write every fold's injected shifts to disk, read them back, and check strata and holdout.

    The stratum shares come from the files that were written (the drawn end and the drawn shift),
    not from a simulation. The same check confirms that no shift reaches 2026-07-01 and that the
    forecast's valid-time filter drops rows of the 2026-06 fold and of no other fold, which needs no
    fit. The shares at a lead of 10 days (the plan's first figures) come from the simulation, beside
    the file-based pooled shares.
    """
    import e00738_world as world
    import e00738_worldcheck as wc

    for month in common.FOLDS:
        wc.write_worlds(month=month)
    found = wc.check_worlds(months=common.FOLDS)
    result = wc.verdict(found=found)
    common.atomic_json(
        obj={
            "pooled_leads_from_files": found["shares"],
            "simulated_lead_10_days": world.simulate_stratum_shares(lead_days=(10.0,)),
            "expected": common.EXPECTED_SHARES,
            "expected_lead_10_days": common.EXPECTED_SHARES_LEAD_10,
            "dropped_rows_by_fold": found["dropped_rows"],
            "latest_shift_end_idx": found["latest_shift_end_idx"],
            "holdout_idx": found["holdout_idx"],
            **result,
        },
        path=common.OUT / "checks" / "strata_shares.json",
    )
    if result["off"] or result["faults"]:
        msg = f"injected worlds differ from the plan: {result}"
        raise AssertionError(msg)


AGE_ROW_PASSES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
"""The training-space world passes of the age head's rows: pass 0 is held out, the others fit it."""
TRANSFER_STRIDE: int = 6
"""Half-hours between the origins taken inside a real transfer (3 hours)."""


def history_rows(
    *, tr: Any, source: Any, prim: np.ndarray, cc: np.ndarray, noise: float
) -> np.ndarray:
    """Return the age head's history-only inputs (N, `N_AGE_FEATURES`) at the given origins.

    Args:
        tr: Experiment 713's training module.
        source: The source whose history power is read (injected or real).
        prim: The Primary of each row.
        cc: The origin index of each row.
        noise: The fold's noise unit.

    Returns:
        The inputs, one row per origin.
    """
    import e00738_model as lmdl
    import e00738_survival as surv
    import numpy as np
    import torch  # ty: ignore[unresolved-import]

    samples = tr.SampleSet(primary=prim, c_idx=cc, is_val=np.zeros(len(prim), bool))
    out = []
    for start in range(0, len(prim), 512):
        sel = np.arange(start, min(start + 512, len(prim)))
        b = tr.batch_for(
            source=source,
            samples=samples,
            index=sel,
            lead=np.zeros(len(sel), int),
            ensemble=False,
            cut=10**9,
            dropout=None,
        )
        power, visible = b.inputs.hist_power.numpy(), b.inputs.hist_visible.numpy()
        soft = surv.soft_features(hist_power=power, visible=visible, noise=noise)
        x = lmdl.history_inputs(
            hist_power=b.inputs.hist_power,
            hist_visible=b.inputs.hist_visible,
            primary=b.inputs.primary,
            soft=torch.from_numpy(soft),
        )
        out.append(x.numpy())
    return np.concatenate(out)


def real_transfer_origins(*, ids: np.ndarray, lo: int, hi: int) -> dict[str, np.ndarray]:
    """Return the origins inside the 66 hand-filtered real transfers, on the Primaries they touch.

    Args:
        ids: The `time_series_id` of each Primary in `primary` order.
        lo: The first origin index a row may have.
        hi: The first origin index a row may not have.

    Returns:
        `prim`, `c` (origin index), and `age` (days since the transfer's onset) of each row, and
        `daily_inside` is not included: the caller marks the daily rows inside a transfer.
    """
    import e00738_world as world
    import numpy as np
    import polars as pl
    from studies.sources import ML_EXPERIMENTS_DATA_DIR

    table = pl.read_parquet(ML_EXPERIMENTS_DATA_DIR / world.REAL_TRANSFERS_FILE)
    prims, cs, ages, spans = [], [], [], []
    for row in table.iter_rows(named=True):
        series = {int(v) for v in str(row["series"]).split(",")}
        for p, ts in enumerate(ids):
            if int(ts) not in series:
                continue
            spans.append((p, int(row["onset"]), int(row["end"])))
            for c in range(int(row["onset"]), int(row["end"]), TRANSFER_STRIDE):
                if lo <= c < hi:
                    prims.append(p)
                    cs.append(c)
                    ages.append((c - int(row["onset"])) / world.PER_DAY)
    return {
        "prim": np.array(prims, dtype=np.int64),
        "c": np.array(cs, dtype=np.int64),
        "age": np.array(ages),
        "spans": np.array(spans, dtype=np.int64).reshape(-1, 3),
    }


def task_age_rows(*, month: str) -> None:
    """Build one fold's history-only inputs of the age head and write them to `agehead/rows_<month>.npz`.

    The injected rows are the daily origins of `AGE_ROW_PASSES` training-space worlds, with the true
    age class, true age, and depth in noise units. The real rows are the same origins on the real
    record, and the transfer rows are origins every 3 hours inside the 66 real transfers. No fit.
    """
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00738_fit as fit
    import e00738_survival as surv
    import e00738_train as train
    import numpy as np

    data, tw, is_mw = load_fold(month=month, phase="train", device="cpu")
    z = (data.clean - data.target_mean[:, None]) / data.target_std[:, None]
    noise = surv.noise_unit_from_panel(z=z, cutoff_idx=data.cutoff_idx)
    n_prim, grid_len = data.clean.shape
    lo, hi = 48 * 20 + 24, data.cutoff_idx - 48 * 3
    origins = np.arange(lo, hi, 48)
    prim, cc = np.meshgrid(np.arange(n_prim), origins, indexing="ij")
    prim, cc = prim.ravel(), cc.ravel()
    arrays: dict[str, np.ndarray] = {"noise": np.array(noise)}
    for pass_no in AGE_ROW_PASSES:
        shifts = train.draw_shifts(
            space="train",
            fit_seed=0,
            month=month,
            pass_no=pass_no,
            n_primaries=n_prim,
            cutoff_idx=data.cutoff_idx,
            is_mw=is_mw,
        )
        own = world_build_own(clean=data.clean, shifts=shifts, is_mw=is_mw)
        src = train.world_source(
            base=tw.source,
            clean=data.clean,
            own=own,
            target_mean=data.target_mean,
            target_std=data.target_std,
            device="cpu",
        )
        grid = train.age_label_grid(shifts=shifts, n_primaries=n_prim, grid_len=grid_len)
        label = grid[prim, cc].astype(np.int64)
        true_age = np.full(len(prim), -1.0)
        depth_noise = np.zeros(len(prim))
        for s in shifts:
            sel = (prim == s.primary) & (cc >= s.onset_idx) & (cc < s.end_idx)
            true_age[sel] = (cc[sel] - s.onset_idx) / 48.0
            depth_noise[sel] = s.depth / float(data.target_std[s.primary]) / noise
        arrays[f"x_{pass_no}"] = history_rows(tr=tr, source=src, prim=prim, cc=cc, noise=noise)
        arrays[f"label_{pass_no}"] = label
        arrays[f"age_{pass_no}"] = true_age
        arrays[f"depth_{pass_no}"] = depth_noise
    ids = fit.site_table()["time_series_id"].to_numpy()
    moves = real_transfer_origins(ids=ids, lo=lo, hi=hi)
    inside = np.zeros(len(prim), dtype=bool)
    for p, onset, end in moves["spans"]:
        inside |= (prim == p) & (cc >= onset) & (cc < end)
    arrays["real_x"] = history_rows(tr=tr, source=tw.source, prim=prim, cc=cc, noise=noise)
    arrays["real_inside_transfer"] = inside
    arrays["transfer_x"] = (
        history_rows(tr=tr, source=tw.source, prim=moves["prim"], cc=moves["c"], noise=noise)
        if moves["c"].size
        else np.zeros((0, arrays["real_x"].shape[1]), dtype=np.float32)
    )
    arrays["transfer_age"] = moves["age"]
    path = common.OUT / "agehead" / f"rows_{month}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)  # ty: ignore[invalid-argument-type]
    tmp.replace(path)


def world_build_own(*, clean: Any, shifts: list, is_mw: Any) -> Any:
    """Return the shift over capacity (16, grid) of a world's shifts."""
    import e00738_world as world

    return world.build_own(clean=clean, shifts=shifts, is_mw=is_mw)


def task_age_head_check() -> None:
    """Fit the age head on the training fold's injected rows, and write AH1, AH2, AH3, and the transfer table.

    The head is fit on passes 1 to 6 of the first screen fold (2025-11). AH1 and AH2 are read on that
    fold's pass 0 and on the last fold's pass 0. AH3 is read on every fold's real rows. A failed rule
    raises, so the stage stops before any GPU fit.
    """
    import e00738_agehead as ah
    import numpy as np

    train_month, last_month = common.FOLDS[0], common.FOLDS[-1]
    rows = {m: np.load(common.OUT / "agehead" / f"rows_{m}.npz") for m in common.FOLDS}
    fit_passes = [p for p in AGE_ROW_PASSES if p != 0]
    x = np.concatenate([rows[train_month][f"x_{p}"] for p in fit_passes])
    y = np.concatenate([rows[train_month][f"label_{p}"] for p in fit_passes])
    head = ah.train_head(x=x, label=y)
    held: dict[str, dict] = {}
    for m in (train_month, last_month):
        r = rows[m]
        held[f"{m}_pass0"] = ah.evaluate(
            pi_inj=ah.probabilities(head=head, x=r["x_0"]),
            true_age=r["age_0"],
            depth_noise=r["depth_0"],
            label=r["label_0"],
            pi_real=ah.probabilities(head=head, x=r["real_x"]),
        )
    flagged, total, by_fold = 0, 0, {}
    for m in common.FOLDS:
        p_vis = ah.probabilities(head=head, x=rows[m]["real_x"])[:, ah.VISIBLE_CLASSES].sum(axis=1)
        by_fold[m] = float((p_vis > 0.5).mean())
        flagged += int((p_vis > 0.5).sum())
        total += int(p_vis.size)
    result = ah.verdict(held=held, s3_by_fold=by_fold, s3_pooled=flagged / max(total, 1))
    r = rows[train_month]
    outside = ~r["real_inside_transfer"]
    result["held_out_sets"] = held
    result["real_transfers"] = ah.transfer_table(
        pi_inside=ah.probabilities(head=head, x=r["transfer_x"]),
        age_inside=r["transfer_age"],
        pi_outside=ah.probabilities(head=head, x=r["real_x"][outside]),
    )
    result["s1_mae_days"] = {k: v["s1_mae_days"] for k, v in held.items()}
    result["s2_auc"] = {k: v["s2_auc"] for k, v in held.items()}
    result["s3_false_alarm"] = result["s3"]["pooled"]
    result["train_rows"] = len(y)
    common.atomic_json(obj=result, path=common.OUT / "agehead" / f"check_{train_month}.json")
    print(json.dumps(result, indent=1), flush=True)
    if not result["passed"]:
        msg = (
            "the age head fails a Phase 0 rule: "
            f"AH1 {result['s1']['passed']}, AH2 {result['s2']['passed']}, AH3 {result['s3']['passed']}. "
            "Stop and report to the coordinator."
        )
        raise RuntimeError(msg)


def task_age_rows_folds() -> None:
    """Build the age head's rows of all 8 folds, one child process per fold.

    Experiment 713 reads its month at import, so each fold needs a process of its own.
    """
    for month in common.FOLDS:
        phases.run_child(
            argv=child_argv(kind="age_rows", month=month, seed=0, device="cpu"),
            env=phases.child_env(month=month, phase="train"),
        )


def task_gallery(*, month: str) -> None:
    """Draw the gallery from the cleaned power of one fold's first Primary other than D8."""
    import e00738_gallery as gallery

    data, _, _ = load_fold(month=month, phase="train", device="cpu")
    import numpy as np

    row = data.clean[0]
    start = int(np.argmax(np.isfinite(row).astype(int).cumsum() > 48 * 60))
    gallery.draw_gallery(clean_row=row[start : start + 48 * 45])


# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------
def run_cpu_tasks(
    *,
    jobs: list[tuple[str, dict[str, Any]]],
    fn: Callable[..., None],
    stage: str,
    args: argparse.Namespace,
) -> None:
    """Run a worker's share of CPU tasks with the CPU budget check between tasks."""
    mine = phases.shard(items=jobs, worker=args.worker, of=args.of)
    phases.run_chain(jobs=mine, fn=fn, device="cpu", stage=stage, exit_code=common.EXIT_FAILED)


def run_gpu_tasks(
    *,
    jobs: list[tuple[str, dict[str, Any]]],
    fn: Callable[..., None],
    stage: str,
    args: argparse.Namespace,
) -> None:
    """Run the GPU chain: one GPU process at a time, stopping between fits at the stop line."""
    mine = phases.shard(items=jobs, worker=args.worker, of=args.of)
    phases.run_chain(
        jobs=[(n, {**kw, "device": args.device}) for n, kw in mine],
        fn=fn,
        device="gpu",
        stage=stage,
        exit_code=common.EXIT_CHAIN_FAILED,
    )


def mark(*, name: str, out: Path | None = None) -> None:
    """Write a stage marker holding the code hash (under `OUT` unless `out` is given)."""
    path = (out if out is not None else common.OUT) / phases.STAGE_MARKERS.get(name, f"{name}.done")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"code_hash={phases.code_hash()} {time.strftime('%FT%TZ', time.gmtime())}\n")


def finish_stage(*, name: str, tasks: list[str]) -> None:
    """Write the stage marker when every task of the stage has finished, whichever worker finishes last.

    Each worker calls this after its own share. The marker is written by the first call that finds
    every task done and no failure record left, so a run with several workers writes it too.

    Args:
        name: The stage's key in `phases.STAGE_MARKERS`.
        tasks: The names of every task of the stage, not only this worker's.
    """
    try:
        phases.require_finished(names=tasks)
    except RuntimeError as exc:
        print(f"stage marker {name} not written yet: {exc}", flush=True)
        return
    mark(name=name)


def stage_phase0(*, args: argparse.Namespace) -> None:
    """Curves, the stratum check, the gallery, and the age head check; then print the projection."""
    jobs: list[tuple[str, dict[str, Any]]] = [("strata_check", {})]
    jobs += [(f"curves_{m}", {"month": m}) for m in common.FOLDS]
    jobs += [("gallery_2025-11", {"month": "2025-11"})]
    jobs += [("age_rows", {}), ("age_head_check", {})]

    # a task's name selects its function, so each job carries its own callable
    failed = 0
    for name, kw in phases.shard(items=jobs, worker=args.worker, of=args.of):
        phases.require_budget(device="cpu")
        fn = (
            task_strata_check
            if name == "strata_check"
            else task_age_rows_folds
            if name == "age_rows"
            else task_age_head_check
            if name == "age_head_check"
            else task_gallery
            if name.startswith("gallery")
            else task_curves
        )
        failed += not phases.run_task(name=name, fn=fn, kwargs=kw, device="cpu", stage="phase0")
    if failed:
        sys.exit(common.EXIT_FAILED)
    finish_stage(name="phase0", tasks=[n for n, _ in jobs])
    print(
        f"projection: {count_fits()} fits, {PROJECTED_GPU_HOURS} GPU-process-hours, stop at {common.STOP_GPU_HOURS}",
        flush=True,
    )


def stage_review_mark() -> None:
    """Write the review marker with the code hash, once the reviewer has passed the code."""
    phases.require_stage(stage="review")
    print("review marker written for", phases.write_review_marker(), flush=True)


def smoke_marker_root() -> Path:
    """Return the folder whose markers the smoke stages read: the data folder, read-only."""
    return common.REAL_OUT


def stage_smoke_fit(*, args: argparse.Namespace) -> None:
    """One pass of every arm on the real device and the real files; scratch output only.

    The prerequisite markers (`phase0.done` and the review marker) are read from the data folder.
    Every fit runs in a child process whose environment alone holds the one-pass cap.
    """
    require_scratch()
    phases.require_stage(stage="smoke", out=smoke_marker_root())
    jobs = [
        (
            f"smoke_fit_{arm}",
            {
                "arm": arm,
                "month": common.SCREEN_FOLDS[0],
                "seed": 0,
                "extra_env": {common.PASS_CAP_ENV: "1"},
            },
        )
        for arm in common.FIT_ARMS
    ]
    run_gpu_tasks(jobs=jobs, fn=sub_fit, stage="smoke", args=args)


def stage_smoke_predict(*, args: argparse.Namespace) -> None:
    """Predict the real record and one world pass of the first screen fold.

    The stage reproduces stored `M1` and reads the files with the scoring code.
    """
    require_scratch()
    phases.require_stage(stage="smoke", out=smoke_marker_root())
    jobs = [
        (
            "smoke_predict",
            {"month": common.SCREEN_FOLDS[0], "seed": 0, "only": ("real", "pass00")},
        )
    ]
    run_gpu_tasks(jobs=jobs, fn=sub_predict, stage="smoke", args=args)


def stage_smoke_collect() -> None:
    """Read the smoke predictions with the scoring code and write `smoke.ok`.

    The file goes to the scratch folder and to the data folder.

    The marker in the data folder is the one file the smoke test writes there. `screen-fits` needs it.
    """
    require_scratch()
    phases.require_stage(stage="smoke", out=smoke_marker_root())
    import e00738_predict as pred
    import e00738_score as score
    import numpy as np
    import polars as pl

    month = common.SCREEN_FOLDS[0]
    for arm in common.ALL_ARMS:
        for name in ("real", "pass00"):
            f = pl.read_parquet(pred.panel_path(arm=arm, month=month, seed=0, name=name))
            origin, valid, lead = score.row_indices(frame=f)
            y = f["actual"].to_numpy().astype(float)
            q = f.select(*score._QCOLS).to_numpy().astype(float)
            ok = np.isfinite(y)
            assert ok.any()
            assert np.isfinite(score.crps_points(y=y[ok], q=q[ok])).all()
            assert len(origin) == len(valid) == len(lead)
    import e00738_worldcheck as wc

    shifts = screen_shifts(month=month)["pass00"]
    real = pl.read_parquet(pred.panel_path(arm=common.ARM_M1, month=month, seed=0, name="real"))
    ids = site_labels()[1]
    seen = {}
    for arm in common.ALL_ARMS:
        frame = pl.read_parquet(pred.panel_path(arm=arm, month=month, seed=0, name="pass00"))
        seen[arm] = wc.check_injected_panel(frame=frame, real=real, shifts=shifts, ids=ids)
    common.atomic_json(obj=seen, path=common.OUT / "checks" / "smoke_injection.json")
    print("injected power read back from the predicted panels:", seen[common.ARM_M1], flush=True)
    assert (common.OUT / "checks" / f"reproduce_m1_{month}_s0.json").exists(), (
        "stored M1 was not reproduced"
    )
    book_smoke_ledger()
    mark(name="smoke")
    mark(name="smoke", out=smoke_marker_root())
    print("smoke ok", flush=True)


def book_smoke_ledger() -> int:
    """Copy the smoke lines of the scratch ledger into the real ledger, once, and return how many.

    The smoke stages run on the real GPU, so their hours count against the stop line.
    """
    scratch = common.OUT / "time_log.csv"
    real = common.REAL_OUT / "time_log.csv"
    if not scratch.exists():
        return 0
    have = set(real.read_text().splitlines()) if real.exists() else set()
    new = [
        line
        for line in scratch.read_text().splitlines()
        if line.split(",")[0] == "smoke" and line not in have
    ]
    if new:
        real.parent.mkdir(parents=True, exist_ok=True)
        with real.open("a") as f:
            f.writelines(line + "\n" for line in new)
    return len(new)


def require_scratch() -> None:
    """Stop unless `E00738_OUT` names a scratch folder (the smoke test never writes its output to the data folder)."""
    if "E00738_OUT" not in os.environ or not common.is_scratch():
        sys.exit("refusing to run the smoke test outside a scratch folder: set E00738_OUT")


def stage_screen_fits(*, args: argparse.Namespace) -> None:
    """The 20 screen fits, then the 4 screen predictions."""
    phases.require_stage(stage="screen_fits")
    print(
        f"fits starting: {len(fit_jobs(screen=True))} screen fits, {count_fits()} in all, projected {PROJECTED_GPU_HOURS} GPU-process-hours, memory cap {common.MEMORY_MAX_GB} GB, cores from SLOT_CPUS",
        flush=True,
    )
    run_gpu_tasks(jobs=fit_jobs(screen=True), fn=sub_fit, stage="screen_fit", args=args)
    run_gpu_tasks(jobs=predict_jobs(screen=True), fn=sub_predict, stage="screen_predict", args=args)
    names = [n for n, _ in (*fit_jobs(screen=True), *predict_jobs(screen=True))]
    if all(phases.is_done(name=n) for n in names):
        common.atomic_json(obj=recompute_projection(), path=common.OUT / "projection.json")
    finish_stage(name="screen_fits", tasks=names)


def recompute_projection() -> dict[str, float]:
    """Recompute the projection from the mean and 90th percentile of the 20 screen fit times.

    The projection does not rest on one fit.
    """
    import e00738_fit as fit
    import numpy as np

    seconds = np.array(
        [
            fit.read_log(arm=a, month=m, seed=0)["seconds"]
            for m in common.SCREEN_FOLDS
            for a in common.FIT_ARMS
        ]
    )
    n_remaining = count_fits() - len(seconds)
    mean, p90 = float(seconds.mean()), float(np.percentile(seconds, 90))
    gpu = phases.spent_hours(device="gpu")
    return {
        "mean_seconds": mean,
        "p90_seconds": p90,
        "projected_remaining_hours_mean": n_remaining * mean / 3600.0,
        "projected_remaining_hours_p90": n_remaining * p90 / 3600.0,
        "spent_gpu_hours": gpu,
        "projected_total_p90": gpu + n_remaining * p90 / 3600.0 + 1.8,
        "cut_list_fires": gpu + n_remaining * p90 / 3600.0 + 1.8 > common.STOP_GPU_HOURS,
    }


def screen_shifts(*, month: str):  # noqa: ANN201
    """Return the shifts of every scoring panel of a fold.

    The fold's draws are keyed as experiment 650 keys them.
    """
    import e00650_common as c650  # ty: ignore[unresolved-import]
    import e00738_fit as fit
    import e00738_predict as pred
    import e00738_world as world

    is_mw = fit.fold_world()[2]
    return pred.all_panel_shifts(
        month=month,
        month_start=int(c650.month_start_idx(month=month)),
        window_end=fit.window_end_idx(),
        is_mw=is_mw,
        real_days=world.load_real_durations_days(),
    )


def gate_discounts() -> dict[str, float]:
    """Return the survival discounts of a correct lead-free head, from the first screen fold's empirical curve."""
    import e00650_common as c650  # ty: ignore[unresolved-import]
    import e00738_fit as fit
    import e00738_gate as gate

    month = common.SCREEN_FOLDS[0]
    curve = fit.fold_curve(
        month=month,
        seed=0,
        cutoff_idx=int(c650.month_start_idx(month=month)),
        is_mw=fit.fold_world()[2],
    )
    return {
        "check2": gate.survival_discount(curve=curve, ages=gate.CHECK2_AGES),
        "check3": gate.survival_discount(curve=curve, ages=gate.CHECK3_AGES),
    }


def stage_gate() -> None:
    """Run the known-answer gate on the screen fits and predictions.

    A first failure sets the remedy flag, and a second failure exits with code 5.
    """
    phases.require_stage(stage="gate")
    phases.require_all_recipes()
    import e00738_gate as gate
    import e00738_predict as pred
    import e00738_score as score
    import numpy as np
    import polars as pl

    total = {
        "num": 0.0, "den": 0.0, "num_visible": 0.0, "den_visible": 0.0,
        "m1_num": 0.0, "m1_num_visible": 0.0, "rows": 0, "rows_visible": 0,
    }  # fmt: skip
    ratios: list[float] = []
    by_band: dict[str, list[float]] = {}
    ids = site_labels()[1]
    for m in common.SCREEN_FOLDS:
        shifts = screen_shifts(month=m)
        real = pl.read_parquet(pred.panel_path(arm="M1", month=m, seed=0, name="real"))
        for name in (n for n in pred.panel_names() if score.world_of(name=n) == "train_family"):
            lp_path = pred.panel_path(arm="LP", month=m, seed=0, name=name)
            diag_path = lp_path.with_name(f"{name}_diag.parquet")
            got = gate.panel_readings(
                m1=pl.read_parquet(pred.panel_path(arm="M1", month=m, seed=0, name=name)),
                lp=pl.read_parquet(lp_path),
                real=real,
                diag=pl.read_parquet(diag_path) if diag_path.exists() else None,
                shifts=shifts[name],
                ids=ids,
            )
            for k in total:
                total[k] += got[k]
            ratios.extend(got["depth_ratio"])
            for band, vals in got["depth_bands"].items():
                by_band.setdefault(band, []).extend(vals)
    discounts = gate_discounts()
    m1_follow = total["m1_num_visible"] / total["den_visible"] if total["den_visible"] > 0 else 0.0
    record = gate.evaluate(
        oracle={
            "midday": gate.oracle_follow_synthetic(onset_half_hour_of_day=24),
            "midnight": gate.oracle_follow_synthetic(onset_half_hour_of_day=0),
        },
        lp_follow=total["num_visible"] / total["den_visible"]
        if total["den_visible"] > 0
        else float("nan"),
        lp_follow_all_far=total["num"] / total["den"] if total["den"] > 0 else float("nan"),
        depth_ratio=float(np.median(ratios)) if ratios else float("nan"),
        m1_follow=m1_follow,
        discount_follow=discounts["check2"],
        discount_depth=discounts["check3"],
        diagnostics={
            "m1_follow_all_far_rows": total["m1_num"] / total["den"] if total["den"] > 0 else None,
            "depth_ratio_by_band": {k: float(np.median(v)) for k, v in by_band.items()},
            "far_rows_lead_1_2": total["rows"],
            "far_rows_visible": total["rows_visible"],
            "share_of_far_rows_visible": total["rows_visible"] / max(total["rows"], 1),
        },
    )
    decision = gate.write_gate(
        record=record, remedy_done=gate.remedy_complete(), code_hash=phases.code_hash()
    )
    print(json.dumps(record, indent=1), "decision:", decision, flush=True)
    if decision == "remedy":
        sys.exit(common.EXIT_REMEDY)
    if decision == "stop":
        sys.exit(common.EXIT_CHAIN_FAILED)


def archive_first_attempt() -> bool:
    """Move the 16 first-attempt screen head fits and their forecasts aside, once.

    The function returns whether it moved them.

    A marker records that the move happened, so a rerun after a crash in the remedy resumes the
    remedy fits (each has its own done marker) and never moves the finished remedy fits away. The
    first attempt is kept under `gate_first_attempt/`, because the gate's first reading rests on it.
    """
    import shutil

    marker = common.OUT / "gate_remedy_started.ok"
    if marker.exists():
        return False
    keep = common.OUT / "gate_first_attempt"
    for m in common.SCREEN_FOLDS:
        for arm in common.HEAD_ARMS:
            paths = list(common.fit_paths(arm=arm, month=m, seed=0).values())
            paths.append(phases.recipe_path(path=paths[0]))
            for path in paths:
                if path.exists():
                    target = keep / path.relative_to(common.OUT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, target)
            folder = common.OUT / "predictions" / arm / f"{m}_s0"
            if folder.exists():
                target = keep / folder.relative_to(common.OUT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(folder, target)
    marker.write_text(f"code_hash={phases.code_hash()}\n")
    return True


def stage_gate_remedy(*, args: argparse.Namespace) -> None:
    """Refit the 16 screen head fits with the remedy, predict them, and run the gate again.

    The fits are LP, LD, LM, and LR on 4 folds.

    The remedy (cap 120, patience 15) applies to every head arm alike, so every screen head fit is
    refitted under it. Then S* is chosen, and C2 is compared, between fits made with one recipe. The
    screen fits of W0 are not refitted, because the remedy does not apply to W0. A rerun after a crash
    resumes: the first attempt is moved aside once, and each finished remedy task is skipped.
    """
    import e00738_gate as gate

    assert gate.remedy_active(), "the gate has not set the remedy flag"
    arms = common.HEAD_ARMS
    archive_first_attempt()
    run_gpu_tasks(
        jobs=[
            (f"fit_{arm}_{m}_s0_remedy", {"arm": arm, "month": m, "seed": 0})
            for m in common.SCREEN_FOLDS
            for arm in arms
        ],
        fn=sub_fit,
        stage="gate_remedy",
        args=args,
    )
    run_gpu_tasks(
        jobs=[
            (f"predict_{m}_s0_remedy", {"month": m, "seed": 0, "arms": arms})
            for m in common.SCREEN_FOLDS
        ],
        fn=sub_predict,
        stage="gate_remedy",
        args=args,
    )
    stage_gate()


def stage_screen_score(*, args: argparse.Namespace) -> None:
    """Score the screen folds at seed 0 and choose S* by the decision rule (interim).

    The stage also prints the seed spread of stored `M1`.
    """
    phases.require_stage(stage="screen_score")
    phases.require_all_recipes()
    import e00738_fit as fit
    import e00738_report as report
    import e00738_score as score

    labels, ids = site_labels()
    for m in common.SCREEN_FOLDS:
        score.score_fold_seed(
            month=m, seed=0, labels=labels, ids=ids, shifts_of=screen_shifts(month=m)
        )
    tables = report.load_tables(months=common.SCREEN_FOLDS, seeds=(0,))
    unscaled = report.screen_in_force(tables=tables, months=common.SCREEN_FOLDS, labels=labels)
    scaled = report.screen_in_force(
        tables=tables, months=common.SCREEN_FOLDS, labels=labels, metric="crps_scaled"
    )
    star = score.choose_s_star(in_force=unscaled)
    common.atomic_json(
        obj={
            "s_star": star,
            "in_force_unscaled": unscaled,
            "in_force_scaled_report_only": scaled,
            "interim": True,
            "tie_margin": common.TIE_MARGIN,
        },
        path=common.OUT / "sstar.json",
    )
    print(
        "interim screen in-force unscaled CRPS:", unscaled, "(scaled, report only:", scaled, ") S* =", star,
        flush=True,
    )  # fmt: skip
    print(
        "seed spread of stored M1 on one screen fold:",
        m1_seed_spread(month=common.SCREEN_FOLDS[0]),
        flush=True,
    )
    del fit
    mark(name="screen_score")


def m1_seed_spread(*, month: str) -> float:
    """Return the standard deviation of the fold's mean CRPS on the real record over `M1`'s seeds.

    The unit is points of capacity.
    """
    import e00738_score as score
    import numpy as np
    import polars as pl

    vals = []
    for s in common.SEEDS:
        f = pl.read_parquet(common.ROOT_713 / "work" / "fits" / "M1" / f"{month}_s{s}.parquet")
        y = f["actual"].to_numpy().astype(float)
        q = f.select(*score._QCOLS).to_numpy().astype(float)
        ok = np.isfinite(y)
        vals.append(float(score.crps_points(y=y[ok], q=q[ok]).mean()))
    return float(np.std(vals, ddof=1))


def site_labels():  # noqa: ANN201
    """Return the 16 Primaries' labels and `time_series_id`s in index order."""
    import e00738_fit as fit

    sites = fit.site_table()
    return sites["label"].to_list(), sites["time_series_id"].to_numpy()


def stage_full_fits(*, args: argparse.Namespace) -> None:
    """The other 100 fits, with the manager's cuts applied if the screen projection fired them."""
    phases.require_stage(stage="full_fits")
    cuts = common.read_cuts()
    if cuts["drop_ld"]:
        star = json.loads((common.OUT / "sstar.json").read_text())["s_star"]
        assert star != "LD", "the cut list drops LD, but the screen chose LD as S*"
    jobs = fit_jobs(screen=False, drop_ld=cuts["drop_ld"], seeds=common.active_seeds())
    run_gpu_tasks(jobs=jobs, fn=sub_fit, stage="full_fit", args=args)
    finish_stage(name="full_fits", tasks=[n for n, _ in jobs])


def stage_predict(*, args: argparse.Namespace) -> None:
    """The other prediction jobs (20, fewer after the seed cut)."""
    phases.require_stage(stage="predict")
    jobs = predict_jobs(screen=False, seeds=common.active_seeds())
    run_gpu_tasks(jobs=jobs, fn=sub_predict, stage="predict", args=args)
    finish_stage(name="predict", tasks=[n for n, _ in jobs])


def stage_score(*, args: argparse.Namespace) -> None:
    """Score each fold and seed, streaming, and write `score.done`."""
    phases.require_stage(stage="score")
    phases.require_all_recipes()
    import e00738_score as score

    labels, ids = site_labels()
    jobs = [
        (f"score_{m}_s{s}", {"month": m, "seed": s, "labels": labels, "ids": ids})
        for s in common.active_seeds()
        for m in common.FOLDS
    ]

    def one(*, month: str, seed: int, labels: list[str], ids: Any) -> None:
        score.score_fold_seed(
            month=month, seed=seed, labels=labels, ids=ids, shifts_of=screen_shifts(month=month)
        )

    run_cpu_tasks(jobs=jobs, fn=one, stage="score", args=args)
    finish_stage(name="score", tasks=[n for n, _ in jobs])


MEMBER_PANELS: Final[tuple[str, ...]] = ("pass00", "pass01", "pass02", "pass03")


def stage_members(*, args: argparse.Namespace) -> None:
    """Run the 51-path check on `LM` over the screen folds and write `checks/members.json`.

    The check needs a mixture arm with one fitted curve, so it runs on `LM`. `LR` learns its hazards
    from the features of each sample, which no stored file holds, and `LD` is not a mixture. The
    result applies to the chosen arm only when that arm is `LM`; the file says which.
    """
    del args
    phases.require_stage(stage="score")
    phases.require_all_recipes()
    import e00738_fit as fit
    import e00738_members as members
    import e00738_predict as pred
    import e00738_survival as surv
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    star = json.loads((common.OUT / "sstar.json").read_text())["s_star"]
    per_fold: dict[str, dict[str, float]] = {}
    for month in common.SCREEN_FOLDS:
        saved = torch.load(
            common.fit_paths(arm="LM", month=month, seed=0)["state"], map_location="cpu"
        )
        curve = surv.curve_from_record(record=saved["curve"])
        rows = []
        for name in MEMBER_PANELS:
            arm_path = pred.panel_path(arm="LM", month=month, seed=0, name=name)
            result = members.check_frames(
                arm=pl.read_parquet(arm_path),
                base=pl.read_parquet(
                    pred.panel_path(arm=common.ARM_M1, month=month, seed=0, name=name)
                ),
                diag=pl.read_parquet(arm_path.with_name(f"{name}_diag.parquet")),
                curve=curve,
            )
            rows.append(result)
        weight = np.array([r["rows"] for r in rows])
        per_fold[month] = {
            k: float(np.average([r[k] for r in rows], weights=weight))
            for k in rows[0]
            if k != "rows"
        } | {"rows": float(weight.sum())}
    pooled = {
        k: float(
            np.average(
                [v[k] for v in per_fold.values()], weights=[v["rows"] for v in per_fold.values()]
            )
        )
        for k in next(iter(per_fold.values()))
        if k != "rows"
    }
    passed = members.passes(
        ended_gap=pooled["ended_gap"],
        quantile_gap=pooled["quantile_gap"],
        crps_gap=pooled["crps_gap"],
    )
    common.atomic_json(
        obj={
            "arm_checked": "LM",
            "s_star": star,
            "applies_to_s_star": star == "LM",
            "per_fold": per_fold,
            "pooled": pooled,
            "passed": passed,
        },
        path=common.OUT / "checks" / "members.json",
    )
    print("member-path check on LM:", json.dumps(pooled, indent=1), "passed:", passed, flush=True)
    del fit
    if not passed:
        sys.exit(common.EXIT_FAILED)


def stage_protocol(*, args: argparse.Namespace) -> None:
    """Score the real record of every arm by experiment 713's evaluation protocol (four scenarios)."""
    del args
    phases.require_stage(stage="score")
    phases.require_all_recipes()
    import e00738_protocol as protocol

    folder = protocol.run()
    print("protocol tables written to", folder, flush=True)


def stage_report() -> None:
    """Print every number of the page, with the verdict, and write `report.done`."""
    phases.require_stage(stage="report")
    phases.require_all_recipes()
    import e00738_report as report

    labels, _ = site_labels()
    star = json.loads((common.OUT / "sstar.json").read_text())["s_star"]
    invalid = not (common.OUT / "gate_passed.json").exists()
    seeds = common.active_seeds()
    tables = report.load_tables(months=common.FOLDS, seeds=seeds)
    rep = report.compute_report(
        tables=tables,
        labels=labels,
        s_star=star,
        seeds=seeds,
        invalid=invalid,
        drop_ld=common.read_cuts()["drop_ld"],
    )
    rep["audit_triggers"] = report.audit_triggers(report=rep)
    report.write_report(report=rep)
    print(report.render(report=rep), flush=True)
    mark(name="report")


def stage_figures() -> None:
    """Draw the result figures from the report."""
    phases.require_stage(stage="figures")
    phases.require_all_recipes()
    import e00738_figures as figures
    import e00738_report as report

    rep = report.read_report()
    figures.forest_plot(report=rep)
    figures.stratum_plot(report=rep)
    figures.age_band_plot(report=rep)
    figures.loss_plots(month=common.SCREEN_FOLDS[0], seed=0)
    mark(name="figures")


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------
def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--kind", choices=("fit", "predict", "age_rows"), help="one-task only")
    p.add_argument("--arm", help="one-task fit only")
    p.add_argument("--month", help="one-task only")
    p.add_argument("--seed", type=int, default=0, help="one-task only")
    p.add_argument("--arms", help="one-task predict only: comma-separated arms")
    p.add_argument("--only", help="one-task predict only: comma-separated panel names")
    return p.parse_args(argv)


def dispatch(*, args: argparse.Namespace) -> None:
    """Run the stage named in `args`, after the guards that need no review marker."""
    s = args.stage
    if s not in {"phase0", "review-mark", "one-task"}:
        # the parent process of a `one-task` child has already checked the marker
        phases.require_review(out=smoke_marker_root() if s in SMOKE_STAGES else None)
    table: dict[str, Callable[[], None]] = {
        "one-task": lambda: stage_one_task(args=args),
        "phase0": lambda: stage_phase0(args=args),
        "review-mark": stage_review_mark,
        "smoke-fit": lambda: stage_smoke_fit(args=args),
        "smoke-predict": lambda: stage_smoke_predict(args=args),
        "smoke-collect": stage_smoke_collect,
        "screen-fits": lambda: stage_screen_fits(args=args),
        "gate": stage_gate,
        "gate-remedy": lambda: stage_gate_remedy(args=args),
        "screen-score": lambda: stage_screen_score(args=args),
        "full-fits": lambda: stage_full_fits(args=args),
        "predict": lambda: stage_predict(args=args),
        "score": lambda: stage_score(args=args),
        "members": lambda: stage_members(args=args),
        "protocol": lambda: stage_protocol(args=args),
        "report": stage_report,
        "figures": stage_figures,
    }
    table[s]()


def main(*, argv: list[str] | None = None) -> None:
    """Run a stage.

    A failure writes `failed/stage_<stage>.json` with the message and the traceback, and exits with
    code 3 (CPU) or 5 (GPU).
    """
    args = parse_args(argv=argv)
    gpu = args.stage in GPU_STAGES
    if gpu and args.of != 1:
        print(
            f"refusing to run: {args.stage} is a GPU stage, which runs as one worker "
            f"(got --of {args.of}); two workers would both train on the one GPU",
            file=sys.stderr,
        )
        sys.exit(common.EXIT_BAD_CALL)
    phases.assert_blas_pinned()
    if args.stage != "one-task" and common.PASS_CAP_ENV in os.environ:
        sys.exit(
            f"refusing to run: {common.PASS_CAP_ENV} is set in the environment (only the smoke "
            "stages set it, and only for their child processes)"
        )
    if gpu and args.device.startswith("cuda"):
        phases.require_gpu_free()
    if args.stage == "one-task":
        dispatch(args=args)  # the parent process records a failure
        return
    try:
        dispatch(args=args)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - the failure record is the point of this boundary
        phases.write_failure(name=f"{args.stage}_worker_{args.worker}", exc=exc, kind="stage")
        print(f"FAILED stage {args.stage}: {exc}", file=sys.stderr, flush=True)
        if args.stage == "gate-remedy":
            sys.exit(common.EXIT_REMEDY_CRASH)
        sys.exit(common.EXIT_CHAIN_FAILED if gpu else common.EXIT_FAILED)
    phases.archive_stage_failures(stage=args.stage)


if __name__ == "__main__":
    main()
