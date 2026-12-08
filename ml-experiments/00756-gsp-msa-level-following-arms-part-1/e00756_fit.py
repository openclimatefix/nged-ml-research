# ruff: noqa: E501
"""Experiment 756: fit one arm at one fold for several seeds (GPU).

Usage: python e00756_fit.py --arm M0 --fold 2026-03 --seeds 0 1 2 3 4 [--smoke] [--hidden]
       [--max-passes N]

One process per (arm, fold) builds the fold's data once and loops over the seeds. M0 runs stages 1,
2, and 3: its encoders are arm R's pre-trained encoders for the fold and seed, frozen (date-time
encoders included), so M0 memorises no calendar pattern beyond arm R's. M1 to M3 need
`models/M0/<fold>_s<seed>_stage1.pt` (exit 4 if it is missing) and run stages 2 and 3. A finished
(arm, fold, seed) whose log and states exist, and whose code hash matches, is skipped; when
every seed is finished, the process exits before it builds the fold's data.

`--smoke` runs one pass per stage under the scratch root. `--hidden` reads the power copy of
`e00756_checks.py hidden-power`, with every reading from the cutoff set to NaN, and writes under
`hidden/`.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Final

import e00713_train as tr  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_inputs as inputs
import e00756_patch  # noqa: F401
import e00756_train as train
import numpy as np
import torch  # ty: ignore[unresolved-import]
from e00756_model import GspMsaNet

torch.set_num_threads(1)
CUBLAS_WORKSPACE_CONFIG: Final[str] = ":4096:8"


def git_record() -> dict[str, object]:
    """Return the git commit and whether the tree has uncommitted changes."""
    root = mine.CODE_DIR.parents[1]
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--", "ml-experiments/"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    return {"git_commit": commit, "git_dirty": bool(dirty)}


def new_model(*, arm: str, seed: int, fold: str, device: str, load_encoders: bool) -> GspMsaNet:
    """Build the arm's network for `seed`, with arm R's encoders loaded and frozen when asked."""
    torch.manual_seed(seed)
    model = GspMsaNet(arm=arm, seed=seed)
    if load_encoders:
        model.load_encoders_from_arm_r(path=mine.E750_PRETRAINED / f"{fold}_s{seed}.pt")
    model.freeze_encoders()
    return model.to(device)


def write_json(*, obj: dict, path: Path) -> None:
    """Write a JSON file atomically."""
    inputs.write_json(obj=obj, path=path)


def finished(*, arm: str, fold: str, seed: int, hidden: bool) -> bool:
    """Return whether the log and the states of this fit exist and carry the current code hash."""
    log = mine.fit_log_path(arm=arm, fold=fold, seed=seed, hidden=hidden)
    stages = (1, 2, 3) if arm == "M0" else (2, 3)
    states = [
        mine.state_path(arm=arm, fold=fold, seed=seed, stage=k, hidden=hidden) for k in stages
    ]
    if not log.exists() or not all(p.exists() for p in states):
        return False
    return json.loads(log.read_text()).get("code_hash") == mine.code_hash()


def sample_summaries(
    *, arm: str, world: tr.World, samples: tr.SampleSet, cut: int, seed: int
) -> dict[str, float]:
    """Summarise M2's `Δ` and M3's PV visibility on a few stage 2 training batches."""
    rng = np.random.default_rng([seed, 99])
    pick = rng.choice(np.nonzero(~samples.is_val)[0], size=min(512, len(samples)), replace=False)
    lead = rng.integers(0, 14, size=len(pick))
    b = tr.batch_for(
        source=world.source, samples=samples, index=pick, lead=lead, ensemble=True, cut=cut,
        dropout=None,
    )  # fmt: skip
    out: dict[str, float] = {}
    if arm == "M2":
        delta = b.inputs.delta  # ty: ignore[unresolved-attribute]
        out["delta_mean_abs"] = float(delta[:, 0].abs().mean())
        out["delta_flag_share"] = float(delta[:, 1].mean())
    if arm == "M3":
        out["pv_visible_share"] = float(b.inputs.hist_pv_ok.float().mean())  # ty: ignore[unresolved-attribute]
    return out


def fit_one(
    *, arm: str, fold: str, seed: int, device: str, data: inputs.FoldData, hidden: bool,
    max_passes: int, warmup: int,
) -> dict:  # fmt: skip
    """Fit the stages of one (arm, fold, seed) and return the fit log."""
    started = time.monotonic()
    world3 = tr.World(
        source=data.source, cutoff_idx=data.cutoff_idx, clean=data.clean,
        target_mean=data.target_mean, target_std=data.target_std, month=fold,
    )  # fmt: skip
    world1 = tr.World(
        source=inputs.stage_one_source(source=data.source), cutoff_idx=data.cutoff_idx, clean=data.clean,
        target_mean=data.target_mean, target_std=data.target_std, month=fold,
    )  # fmt: skip
    model = new_model(arm=arm, seed=seed, fold=fold, device=device, load_encoders=(arm == "M0"))
    stage_logs: list[dict] = []
    if arm != "M0":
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
    stages = (1, 2, 3) if arm == "M0" else (2, 3)
    summary: dict[str, float] = {}
    for stage in stages:
        world = world1 if stage == 1 else world3
        samples = tr.make_samples(world=world, stage=stage, placebo=False)
        record = train.train_stage(
            model=model, world=world, stage=stage, samples=samples, seed=seed, arm=arm,
            max_passes=max_passes, warmup_passes=warmup,
        )  # fmt: skip
        entry = {**vars(record), "pairs": len(samples)}
        stage_logs.append(entry)
        write_json(
            obj={"arm": arm, "fold": fold, "seed": seed, **entry},
            path=mine.loss_history_path(arm=arm, fold=fold, seed=seed, stage=stage, hidden=hidden),
        )
        tr.save_atomic(
            state=model.state_dict(),
            path=mine.state_path(arm=arm, fold=fold, seed=seed, stage=stage, hidden=hidden),
        )
        if stage == 2:
            summary = sample_summaries(
                arm=arm, world=world, samples=samples, cut=tr.target_end(world=world, stage=2),
                seed=seed,
            )  # fmt: skip
        print(
            f"{arm} {fold} s{seed} stage {stage}: {record.passes} passes, best pass "
            f"{record.best_pass}, val {record.best_val:.4f}, cap hit {record.cap_hit}",
            flush=True,
        )
    log = {
        "arm": arm, "fold": fold, "seed": seed, "hidden": hidden, "stages": stage_logs,
        "passes": {e["stage"]: e["passes"] for e in stage_logs},
        "cap_hit": {e["stage"]: e["cap_hit"] for e in stage_logs},
        "best_val": {e["stage"]: e["best_val"] for e in stage_logs},
        "seconds": round(time.monotonic() - started, 1),
        "peak_host_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0,
        "code_hash": mine.code_hash(), **git_record(), "summary": summary,
        "step_summary": [e["steps"] for e in stage_logs if e["steps"]],
        "new_parameters": model.new_parameter_count(),
        "fingerprint": data.fingerprint, "stats_hash": data.stats_hash,
        "fold_counts": data.dropped_per_fold,
        "live_source_counters": inputs.counters(data=data),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }  # fmt: skip
    write_json(obj=log, path=mine.fit_log_path(arm=arm, fold=fold, seed=seed, hidden=hidden))
    return log


def run(*, args: argparse.Namespace) -> None:
    """Gate, build the fold's data once, and fit every seed."""
    mine.require_marker(
        marker="code_review" if args.smoke else "smoke_review", script="e756/e00756_fit.py"
    )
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
        pipe=pipe, device=device, with_pv=(args.arm == "M3"), hidden=args.hidden
    )
    max_passes = 1 if args.smoke else (args.max_passes or mine.MAX_PASSES)
    warmup = 1 if args.smoke else mine.WARMUP_PASSES
    for seed in args.seeds:
        if finished(arm=args.arm, fold=args.fold, seed=seed, hidden=args.hidden):
            print(f"{args.arm} {args.fold} s{seed}: done, skipped", flush=True)
            continue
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
