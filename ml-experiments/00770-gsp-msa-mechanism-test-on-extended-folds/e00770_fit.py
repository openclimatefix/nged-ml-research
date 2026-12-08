# ruff: noqa: E501
"""Experiment 770: fit one arm at one fold for several seeds (GPU).

Usage: python e00770_fit.py --arm M0 --fold 2026-01 --seeds 0 1 2 3 [--smoke] [--hidden]
       [--max-passes N]

One process per (arm, fold) builds the fold's data once and loops over the seeds. The cold arms
(M0, M0f, M0g) run stages 1, 2, and 3: their encoders are arm R's pre-trained encoders of
experiment 760 for the fold and seed, frozen (date-time encoders included), so no arm memorises a
calendar pattern beyond arm R's. The warm arms (M1, M1P, MH) need `models/M0/<fold>_s<seed>_stage1.pt`
(exit 4 if it is missing) and run stages 2 and 3 from it. M0g fits two networks per seed, one per
grid supply point, each on the samples of its own series. A finished (arm, fold, seed) whose log
and states exist, and whose code hash matches, is skipped; when every seed is finished, the process
exits before it builds the fold's data.

`--smoke` runs one pass per stage under the scratch root. `--hidden` reads the power copy of
`e00770_checks.py hidden-power`, with every reading from the cutoff set to NaN, and writes under
`hidden/`.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Final

import e00713_train as tr  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_inputs as inputs
import e00770_patch  # noqa: F401
import e00770_train as train
import torch  # ty: ignore[unresolved-import]
from e00770_model import GspMsaNet

torch.set_num_threads(1)
CUBLAS_WORKSPACE_CONFIG: Final[str] = ":4096:8"


def git_record() -> dict[str, object]:
    """Return the git commit and whether the tree has uncommitted changes."""
    root = mine.REPO_DIR
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--", "ml-experiments/"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    return {"git_commit": commit, "git_dirty": bool(dirty)}


def stages_of(*, arm: str) -> tuple[int, ...]:
    """Return the stages an arm fits: all three for a cold arm, stages 2 and 3 for a warm arm."""
    return (2, 3) if arm in mine.WARM_ARMS else (1, 2, 3)


def new_model(*, arm: str, seed: int, fold: str, device: str, load_encoders: bool) -> GspMsaNet:
    """Build the arm's network for `seed`, with arm R's encoders loaded and frozen when asked."""
    torch.manual_seed(seed)
    model = GspMsaNet(arm=arm)
    if load_encoders:
        model.load_encoders_from_arm_r(path=mine.E760_PRETRAINED / f"{fold}_s{seed}.pt")
    model.freeze_encoders()
    return model.to(device)


def write_json(*, obj: dict, path: Path) -> None:
    """Write a JSON file atomically."""
    inputs.write_json(obj=obj, path=path)


def finished(*, arm: str, fold: str, seed: int, hidden: bool) -> bool:
    """Return whether the log and the states of this fit exist and carry the current code hash."""
    log = mine.fit_log_path(arm=arm, fold=fold, seed=seed, hidden=hidden)
    states = [
        mine.state_path(arm=unit, fold=fold, seed=seed, stage=k, hidden=hidden)
        for unit, _rows in mine.units_of(arm=arm)
        for k in stages_of(arm=arm)
    ]
    if not log.exists() or not all(p.exists() for p in states):
        return False
    return json.loads(log.read_text()).get("code_hash") == mine.code_hash()


def worlds(*, data: inputs.FoldData, fold: str) -> tuple[tr.World, tr.World]:
    """Return the stage 1 world (analysis weather everywhere) and the world of stages 2 and 3."""
    common = {
        "cutoff_idx": data.cutoff_idx, "clean": data.clean, "target_mean": data.target_mean,
        "target_std": data.target_std, "month": fold,
    }  # fmt: skip
    world1 = tr.World(
        source=inputs.stage_one_source(source=data.source, fresh=data.fresh), **common
    )
    world3 = tr.World(source=data.source, **common)
    return world1, world3


def fit_unit(
    *, arm: str, unit: str, rows: tuple[int, ...] | None, fold: str, seed: int, device: str,
    data: inputs.FoldData, hidden: bool, max_passes: int, warmup: int,
) -> tuple[list[dict], dict | None]:  # fmt: skip
    """Fit the stages of one network (one arm, or one group of M0g).

    Args:
        arm: The arm.
        unit: The fit unit (the arm's name, or the group of M0g).
        rows: The series rows the network reads, or None for every series.
        fold: The fold.
        seed: The seed.
        device: `cuda` or `cpu`.
        data: The fold's data.
        hidden: Whether the fit reads the hidden power file.
        max_passes: The cap on passes per stage.
        warmup: The number of warm-up passes.

    Returns:
        The stage logs, and for a warm arm the M0 stage 1 state it started from (path, SHA-256,
        and the M0 fit log's code hash), else None.
    """
    world1, world3 = worlds(data=data, fold=fold)
    warm = arm in mine.WARM_ARMS
    model = new_model(arm=arm, seed=seed, fold=fold, device=device, load_encoders=not warm)
    if warm:
        stage1 = mine.state_path(arm="M0", fold=fold, seed=seed, stage=1, hidden=hidden)
        if not stage1.exists():
            msg = f"{stage1} is missing: fit M0 first"
            raise mine.CheckFailedError(msg)
        model.load_stage(state=torch.load(stage1, map_location=device))
        m0_log = json.loads(
            mine.fit_log_path(arm="M0", fold=fold, seed=seed, hidden=hidden).read_text()
        )
        if (m0_log["stats_hash"], m0_log["fingerprint"]) != (data.stats_hash, data.fingerprint):
            msg = (
                f"{arm} {fold} s{seed}: the B1 statistics or the fold fingerprint differ from M0's"
            )
            raise mine.CheckFailedError(msg)
    stage_logs: list[dict] = []
    started_from = None
    if warm:
        started_from = {
            "path": str(stage1),
            "sha256": hashlib.sha256(stage1.read_bytes()).hexdigest(),
            "m0_code_hash": m0_log["code_hash"],
        }
    for stage in stages_of(arm=arm):
        world = world1 if stage == 1 else world3
        samples = tr.make_samples(world=world, stage=stage, placebo=False, primaries=rows)
        record = train.train_stage(
            model=model, world=world, stage=stage, samples=samples, seed=seed, arm=arm,
            max_passes=max_passes, warmup_passes=warmup,
        )  # fmt: skip
        entry = {**vars(record), "pairs": len(samples), "unit": unit}
        stage_logs.append(entry)
        write_json(
            obj={"arm": arm, "unit": unit, "fold": fold, "seed": seed, **entry},
            path=mine.loss_history_path(arm=unit, fold=fold, seed=seed, stage=stage, hidden=hidden),
        )
        tr.save_atomic(
            state=model.state_dict(),
            path=mine.state_path(arm=unit, fold=fold, seed=seed, stage=stage, hidden=hidden),
        )
        print(
            f"{unit} {fold} s{seed} stage {stage}: {record.passes} passes, best pass "
            f"{record.best_pass}, val {record.best_val:.4f}, cap hit {record.cap_hit}",
            flush=True,
        )
    return stage_logs, started_from


def fit_one(
    *, arm: str, fold: str, seed: int, device: str, data: inputs.FoldData, hidden: bool,
    max_passes: int, warmup: int,
) -> dict:  # fmt: skip
    """Fit every network of (arm, fold, seed) and return the fit log."""
    started = time.monotonic()
    stage_logs: list[dict] = []
    stage1_from: dict | None = None
    for unit, rows in mine.units_of(arm=arm):
        unit_logs, stage1_from = fit_unit(
            arm=arm, unit=unit, rows=rows, fold=fold, seed=seed, device=device, data=data,
            hidden=hidden, max_passes=max_passes, warmup=warmup,
        )  # fmt: skip
        stage_logs += unit_logs
    log = {
        "stage1_started_from": stage1_from,
        "arm": arm, "fold": fold, "seed": seed, "hidden": hidden, "stages": stage_logs,
        "passes": {f"{e['unit']}-{e['stage']}": e["passes"] for e in stage_logs},
        "cap_hit": {f"{e['unit']}-{e['stage']}": e["cap_hit"] for e in stage_logs},
        "best_val": {f"{e['unit']}-{e['stage']}": e["best_val"] for e in stage_logs},
        "seconds": round(time.monotonic() - started, 1),
        "peak_host_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0,
        "code_hash": mine.code_hash(), **git_record(),
        "step_summary": [e["steps"] for e in stage_logs if e["steps"]],
        "fingerprint": data.fingerprint, "stats_hash": data.stats_hash,
        "fold_counts": data.dropped_per_fold,
        "live_source_counters": inputs.counters(data=data),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "power_cap_steps": mine.FRESH_CAP_STEPS if data.fresh else mine.POWER_CAP_STEPS,
        "first_history_age_days": mine.FRESH_FIRST_AGE if data.fresh else mine.DEFAULT_FIRST_AGE,
    }  # fmt: skip
    write_json(obj=log, path=mine.fit_log_path(arm=arm, fold=fold, seed=seed, hidden=hidden))
    return log


def run(*, args: argparse.Namespace) -> None:
    """Gate, build the fold's data once, and fit every seed."""
    mine.require_marker(
        marker="code_review" if args.smoke else "smoke_review", script="e770/e00770_fit.py"
    )
    mine.assert_under_gpu_stop()
    device = args.device
    # The hidden-power gate compares two fits within 1e-3 of capacity, which needs repeatable
    # kernels. `warn_only` lets an operation without a deterministic kernel run and warn.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    torch.use_deterministic_algorithms(True, warn_only=True)
    pending = [
        seed
        for seed in args.seeds
        if not finished(arm=args.arm, fold=args.fold, seed=seed, hidden=args.hidden)
    ]
    if not pending:
        print(f"{args.arm} {args.fold}: every seed is done, skipped", flush=True)
        return
    pipe = inputs.load_closure(month=args.fold, phase="train", hidden=args.hidden)
    data = inputs.build_fold_data(
        pipe=pipe, device=device, fresh=args.arm in mine.FRESH_ARMS, hidden=args.hidden
    )
    max_passes = 1 if args.smoke else (args.max_passes or mine.MAX_PASSES)
    warmup = 1 if args.smoke else mine.WARMUP_PASSES
    for seed in args.seeds:
        if finished(arm=args.arm, fold=args.fold, seed=seed, hidden=args.hidden):
            print(f"{args.arm} {args.fold} s{seed}: done, skipped", flush=True)
            continue
        mine.assert_under_gpu_stop()
        fit_one(
            arm=args.arm, fold=args.fold, seed=seed, device=device, data=data, hidden=args.hidden,
            max_passes=max_passes, warmup=warmup,
        )  # fmt: skip


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--max-passes", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    phase = f"fit {args.arm} {args.fold}{' hidden' if args.hidden else ''}"
    sys.exit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
