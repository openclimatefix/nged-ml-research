"""Experiment 780: run a phase's chains in parallel, log their times, and hold the stop line.

The launcher plans a phase's chains (`e00780_settings.plan_jobs`), skips every chain whose
`done.json` exists, and runs the rest as separate `e00780_chain.py` processes, at most `--workers`
at a time. Each worker gets `--gpu-share-gb / --workers` GB of GPU memory less its CUDA context as
its cap, and the launcher refuses to start when that is below the settings' `chain_gpu_gb`.

Four refusals come before any chain starts:

- another process holds the GPU (`nvidia-smi --query-compute-apps` lists it): exit `EXIT_GPU_BUSY`;
- the phase needs an earlier result that is missing: `main` and `ablation` need
  `scores/screen.json` with `advance` true; `ablation` also needs `m`'s finished chains on every
  ablation month and seed, and experiment 779's scored ablation, whose ranking
  (`e00780_gate.ranked_ablation_arm`) chooses the ablation arm; an `--ablation-arm` that differs
  from the ranking's choice is refused too; exit `EXIT_PHASE_REFUSED`;
- the workers would get less GPU memory each than `chain_gpu_gb`: exit `EXIT_PHASE_REFUSED`;
- the GPU-process-hours already logged reach the stop line: exit `EXIT_STOP_LINE`.

A compute process another experiment runs on the GPU counts as busy unless its process id is passed
with `--allow-gpu-pid` (repeatable), which the slot's manager approves. The launcher
still refuses any process not named there, and appends each allowed sharing to
`logs/gpu_sharing.jsonl` with the phase, the time (UTC), and the `nvidia-smi` lines it saw. Chains
timed while sharing give an upper bound on the idle-GPU time.

Every finished chain appends one line to `logs/time_log.jsonl`: the phase, arm, month, seed,
device, start and end (UTC), seconds, and exit code. The GPU-process-hours are the summed seconds
of every logged chain on a CUDA device, over all phases, divided by 3,600. The launcher starts no
new chain once that sum, plus the running chains' elapsed time, reaches the stop line; it waits for
the running chains and exits `EXIT_STOP_LINE`. A chain that failed makes the launcher exit
`EXIT_CHAIN_FAILED` once every chain has ended.

The `measure` phase runs one real chain, `m` on the first screen month with seed 0, alone, and
prints its seconds per epoch of each step and the projected GPU-process-hours of all the chains:
at the measured epochs, and at every step's epoch cap (`projection`), and writes them to
`logs/measure.json`. Its time enters the time log, and the screen phase later skips the finished
chain. Run it once, on the GPU, before the screen.

The `smoke` phase runs one chain of every arm of the screen (`m`, `q`, `k`, `p`, and the calendar
control `m-no-doy`) and, given `--ablation-arm`, that arm too, on the first screen month, one epoch
per step, under `--smoke-dir`, and forecasts the held-out rows only; `--limit-days` keeps a CPU
smoke small. A smoke run's time
log stays in the smoke folder, so it never counts towards the stop line.

The helpers that do not depend on the experiment (the signal handling, the time log, the GPU check)
are experiment 779's, imported unchanged.

Usage:

```bash
python e00780_launch.py measure --workers 1 --gpu-share-gb 4
python e00780_launch.py screen --workers 4 --gpu-share-gb 16
python e00780_launch.py ablation --workers 3 --gpu-share-gb 12
python e00780_launch.py smoke --smoke --workers 2 --gpu-share-gb 8
```
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, NoReturn

from e00779_gate import chain_dir, remove_stale_staging, write_atomic
from e00779_launch import (
    CUDA_CONTEXT_GB,
    POLL_SECONDS,
    SECONDS_PER_HOUR,
    SMOKE_MAX_EPOCHS,
    STOP_SIGNALS,
    LauncherStopped,
    Running,
    append_log,
    chain_memory_gb,
    failures_since,
    gpu_processes,
    launcher_exit_code,
    logged_gpu_hours,
    stop_workers,
    worker_preexec,
)
from e00779_settings import Job
from e00780_gate import (
    CODE_DIR,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    check_months,
    gate_or_smoke,
    ranked_ablation_arm,
)
from e00780_paths import pythonpath
from e00780_settings import (
    CONTROL_ARMS,
    PLANNED_ARMS,
    SCREEN_ONLY_ARMS,
    SETTINGS_BY_NAME,
    MsaPhaseType,
    MsaSettings,
    plan_jobs,
)

LaunchPhaseType = Literal["measure", "screen", "main", "ablation", "smoke"]
LAUNCH_PHASES: Final[tuple[LaunchPhaseType, ...]] = (
    "measure",
    "screen",
    "main",
    "ablation",
    "smoke",
)
MEASURE_ARM: Final[str] = "m"


def _raise_stopped(signum: int, frame: object) -> None:
    """Turn a termination signal into `LauncherStopped`, so the workers are stopped and logged."""
    del frame
    msg = f"signal {signum}"
    raise LauncherStopped(msg)


def phase_jobs(
    *, settings: MsaSettings, phase: LaunchPhaseType, ablation_arm: str | None = None
) -> list[Job]:
    """Return the chains of a launcher phase.

    Args:
        settings: The run settings.
        phase: A `plan_jobs` phase; `measure`: `m` on the first screen month with seed 0; or
            `smoke`: one chain of every screen arm and the calendar control, and of the ablation
            arm when one is given, on the first screen month with seed 0.
        ablation_arm: The ablation arm, which the `ablation` phase needs.

    Returns:
        The jobs.
    """
    month = settings.country.screen_months[0]
    if phase == "measure":
        return [Job(phase="screen", arm=MEASURE_ARM, month=month, seed=0)]
    if phase == "smoke":
        arms = [*PLANNED_ARMS, *SCREEN_ONLY_ARMS, *CONTROL_ARMS]
        if ablation_arm is not None:
            arms.append(ablation_arm)
        return [Job(phase="screen", arm=arm, month=month, seed=0) for arm in arms]
    planned: MsaPhaseType = phase
    return plan_jobs(settings=settings, phase=planned, ablation_arm=ablation_arm)


def refuse_phase(
    *, settings: MsaSettings, root: Path, phase: LaunchPhaseType, ablation_arm: str | None
) -> str | None:
    """Return why a phase may not start yet, or None.

    Args:
        settings: The run settings.
        root: The output folder.
        phase: The phase.
        ablation_arm: The `--ablation-arm` choice, or None.

    Returns:
        The reason, or None when the phase may start.
    """
    if phase in ("main", "ablation"):
        screen = root / "scores" / "screen.json"
        if not screen.exists():
            return f"{screen} is missing; score the screen first"
        if not json.loads(screen.read_text()).get("advance", False):
            return f"{screen} says M does not advance"
    if phase == "ablation":
        if ablation_arm not in settings.ablation_arms:
            return f"the ablation phase needs --ablation-arm, one of {list(settings.ablation_arms)}"
        missing = [
            f"{month} s{seed}"
            for month in settings.base.ablation_months
            for seed in settings.seeds
            if not (
                chain_dir(root=root, arm=MEASURE_ARM, month=month, seed=seed) / "done.json"
            ).exists()
        ]
        if missing:
            return f"m has no finished chain for the ablation months {missing}"
    if ablation_arm is not None and ablation_arm not in settings.ablation_arms:
        return f"--ablation-arm must be one of {list(settings.ablation_arms)}"
    return None


def chain_command(
    *,
    job: Job,
    device: str,
    memory_gb: float,
    smoke: bool,
    smoke_dir: Path,
    sealed: bool,
    limit_days: int | None = None,
) -> list[str]:
    """Return the command line of one chain.

    Args:
        job: The chain.
        device: The torch device.
        memory_gb: The chain's GPU memory cap.
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke folder.
        sealed: Whether `--sealed` was given.
        limit_days: A smoke run's cap on the training days, or None.

    Returns:
        The arguments.
    """
    command = [
        sys.executable,
        str(CODE_DIR / "e00780_chain.py"),
        f"--arm={job.arm}",
        f"--month={job.month}",
        f"--seed={job.seed}",
        f"--device={device}",
        f"--gpu-memory-gb={memory_gb}",
    ]
    if smoke:
        command += ["--smoke", f"--smoke-dir={smoke_dir}", f"--max-epochs={SMOKE_MAX_EPOCHS}"]
        if limit_days is not None:
            command.append(f"--limit-days={limit_days}")
    if sealed:
        command.append("--sealed")
    return command


def run_phase(
    *,
    settings: MsaSettings,
    root: Path,
    phase: LaunchPhaseType,
    jobs: list[Job],
    args: argparse.Namespace,
) -> int:
    """Run the phase's unfinished chains and return the launcher's exit code.

    A SIGTERM, SIGHUP, or SIGINT to the launcher, or any exception, terminates every running
    worker (and kills one that has not exited within experiment 779's `TERMINATE_WAIT_SECONDS`)
    and logs its time. Each worker gets SIGTERM if the launcher dies (`worker_preexec`).

    Args:
        settings: The run settings.
        root: The output folder.
        phase: The phase.
        jobs: The phase's chains.
        args: The parsed arguments.

    Returns:
        `launcher_exit_code` of the failed chains and the stop line.
    """
    log_path = root / "logs" / "time_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    memory_gb = chain_memory_gb(gpu_share_gb=args.gpu_share_gb, workers=args.workers)
    queue = [
        job
        for job in jobs
        if not (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    ]
    print(f"Phase {phase}: {len(jobs)} chains, {len(queue)} unfinished, {args.workers} workers.")
    running: list[Running] = []
    stopped = False
    started = datetime.now(tz=UTC)
    for signum in STOP_SIGNALS:
        signal.signal(signum, _raise_stopped)
    try:
        stopped = _loop(
            settings=settings,
            root=root,
            phase=phase,
            queue=queue,
            running=running,
            args=args,
            memory_gb=memory_gb,
            log_path=log_path,
        )
    except (LauncherStopped, KeyboardInterrupt) as error:
        print(f"Launcher stopped ({error}); terminating {len(running)} workers.", flush=True)
    finally:
        for signum in STOP_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
        stop_workers(running=running, log_path=log_path, phase=phase, device=args.device)
    failed = failures_since(log_path=log_path, since=started)
    hours = logged_gpu_hours(log_path=log_path)
    print(f"Phase {phase} ended: {failed} failed chains; {hours:.2f} GPU-process-hours logged.")
    return launcher_exit_code(failed=failed, stopped=stopped)


def _loop(
    *,
    settings: MsaSettings,
    root: Path,
    phase: LaunchPhaseType,
    queue: list[Job],
    running: list[Running],
    args: argparse.Namespace,
    memory_gb: float,
    log_path: Path,
) -> bool:
    """Start and reap the workers until the queue is empty; return whether the stop line was hit.

    Args:
        settings: The run settings.
        root: The output folder.
        phase: The phase.
        queue: The unfinished chains, consumed in order.
        running: The running workers, updated in place so the caller can stop them.
        args: The parsed arguments.
        memory_gb: Each chain's allocator cap.
        log_path: The time log.

    Returns:
        Whether the stop line was reached.
    """
    on_gpu = args.device.startswith("cuda")
    env = os.environ | {"PYTHONPATH": pythonpath()}
    stopped = False
    while queue or running:
        for chain in [chain for chain in running if chain.process.poll() is not None]:
            running.remove(chain)
            append_log(log_path=log_path, running=chain, phase=phase, device=args.device)
        elapsed = sum((datetime.now(tz=UTC) - chain.started).total_seconds() for chain in running)
        used = logged_gpu_hours(log_path=log_path) + (elapsed / SECONDS_PER_HOUR if on_gpu else 0)
        if on_gpu and used >= settings.stop_line_gpu_hours and queue:
            print(f"Stop line: {used:.2f} GPU-process-hours used; no new chain starts.", flush=True)
            queue.clear()
            stopped = True
        while queue and len(running) < args.workers:
            job = queue.pop(0)
            remove_stale_staging(root=root, arm=job.arm, month=job.month, seed=job.seed)
            chain_log = root / "logs" / "chains" / f"{job.arm}_{job.month}_s{job.seed}.log"
            chain_log.parent.mkdir(parents=True, exist_ok=True)
            command = chain_command(
                job=job,
                device=args.device,
                memory_gb=memory_gb,
                smoke=args.smoke,
                smoke_dir=args.smoke_dir,
                sealed=args.sealed,
                limit_days=args.limit_days,
            )
            # A stop signal waits until the worker is started and tracked, then is delivered.
            signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
            try:
                with chain_log.open("a") as handle:
                    process = subprocess.Popen(
                        command,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        env=env,
                        preexec_fn=worker_preexec,  # noqa: PLW1509 - the launcher starts no threads
                    )
                running.append(
                    Running(
                        job=job, process=process, started=datetime.now(tz=UTC), log_path=chain_log
                    )
                )
            finally:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
        time.sleep(POLL_SECONDS if running else 0)
    return stopped


def total_chains(*, settings: MsaSettings) -> int:
    """Return the number of chains of the screen, main, and ablation phases."""
    return sum(
        len(plan_jobs(settings=settings, phase=phase, ablation_arm=settings.ablation_arms[0]))
        for phase in ("screen", "main", "ablation")
    )


def projection(*, settings: MsaSettings, summary: dict) -> dict[str, float]:
    """Return a measured chain's seconds per epoch and the projected hours of every chain.

    Args:
        settings: The run settings.
        summary: The measured chain's `summary.json`.

    Returns:
        Each step's seconds per epoch; the chain's hours; the chain's hours had every step run to
        its epoch cap; and both times the number of chains. The time outside the steps (building
        the grid, the checks, and the forecasts) is counted once per chain.
    """
    caps = {step.name: step.max_epochs for step in settings.arm(name=MEASURE_ARM).steps}
    per_epoch = {
        step["step"]: float(step["seconds"]) / max(int(step["epochs"]), 1)
        for step in summary["steps"]
    }
    in_steps = sum(float(step["seconds"]) for step in summary["steps"])
    other = float(summary["seconds"]) - in_steps
    capped = other + sum(per_epoch[name] * caps[name] for name in per_epoch)
    chains = total_chains(settings=settings)
    hours = float(summary["seconds"]) / SECONDS_PER_HOUR
    return {
        **{f"seconds_per_epoch_{name}": value for name, value in per_epoch.items()},
        "chain_hours": hours,
        "chain_hours_at_epoch_caps": capped / SECONDS_PER_HOUR,
        "chains": chains,
        "projected_hours": hours * chains,
        "projected_hours_at_epoch_caps": capped / SECONDS_PER_HOUR * chains,
        "peak_gpu_memory_gb": float(summary.get("peak_gpu_memory_gb", 0.0)),
    }


def refuse(*, reason: str, code: int) -> NoReturn:
    """Print a refusal and exit with its code.

    Args:
        reason: Why the launcher refuses.
        code: The exit code.
    """
    print(f"Refused: {reason}", file=sys.stderr, flush=True)
    sys.exit(code)


def check_arguments(*, args: argparse.Namespace) -> None:
    """Refuse the argument combinations that no phase accepts."""
    if args.phase == "smoke" and not args.smoke:
        refuse(reason="the smoke phase needs --smoke.", code=EXIT_PHASE_REFUSED)
    if args.limit_days is not None and not args.smoke:
        refuse(reason="--limit-days is for a smoke run only.", code=EXIT_PHASE_REFUSED)
    if args.phase == "measure" and args.workers != 1:
        refuse(
            reason="the measure phase runs one chain alone: --workers 1.", code=EXIT_PHASE_REFUSED
        )


def ablation_arm_or_refuse(*, requested: str | None) -> str:
    """Return experiment 779's ranked ablation arm, refusing a different arm or a missing ranking.

    Args:
        requested: The arm given with `--ablation-arm`, or None.

    Returns:
        The ranked ablation arm.
    """
    try:
        ranked = ranked_ablation_arm()
    except FileNotFoundError as error:
        refuse(reason=str(error), code=EXIT_PHASE_REFUSED)
    if requested is None:
        print(f"Experiment 779's ablation ranking chooses {ranked}.", flush=True)
    elif requested != ranked:
        refuse(
            reason=f"--ablation-arm {requested} differs from 779's ranking ({ranked})",
            code=EXIT_PHASE_REFUSED,
        )
    return ranked


def unexpected_gpu_processes(*, busy: list[str], allowed: frozenset[int]) -> list[str]:
    """Return the `nvidia-smi` lines whose process id is not in `allowed`.

    Args:
        busy: One line per compute process, as `gpu_processes` returns them, with the process id
            as the first comma-separated field.
        allowed: The process ids the slot's manager approved for sharing.

    Returns:
        The lines of processes not allowed; a line whose first field is not an integer counts as
        not allowed.
    """
    unexpected = []
    for line in busy:
        field = line.split(",", maxsplit=1)[0].strip()
        if not (field.isdigit() and int(field) in allowed):
            unexpected.append(line)
    return unexpected


def check_resources(*, settings: MsaSettings, root: Path, args: argparse.Namespace) -> None:
    """Refuse too little GPU memory per chain, a busy GPU, or a reached stop line."""
    if (
        chain_memory_gb(gpu_share_gb=args.gpu_share_gb, workers=args.workers)
        < settings.chain_gpu_gb
    ):
        refuse(
            reason=(
                f"{args.workers} workers in {args.gpu_share_gb} GB leave under "
                f"{settings.chain_gpu_gb} GB per chain after {CUDA_CONTEXT_GB} GB of CUDA "
                "context each."
            ),
            code=EXIT_PHASE_REFUSED,
        )
    if not args.device.startswith("cuda"):
        return
    try:
        busy = gpu_processes()
    except RuntimeError as error:
        refuse(reason=str(error), code=EXIT_GPU_BUSY)
    others = unexpected_gpu_processes(busy=busy, allowed=frozenset(args.allow_gpu_pid))
    if others:
        refuse(reason=f"the GPU is busy: {others}", code=EXIT_GPU_BUSY)
    if busy:
        record = {"phase": args.phase, "at": datetime.now(tz=UTC).isoformat(), "shared_with": busy}
        sharing_log = root / "logs" / "gpu_sharing.jsonl"
        sharing_log.parent.mkdir(parents=True, exist_ok=True)
        with sharing_log.open(mode="a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"Sharing the GPU with the allowed processes: {busy}", flush=True)
    used = logged_gpu_hours(log_path=root / "logs" / "time_log.jsonl")
    if used >= settings.stop_line_gpu_hours:
        refuse(reason=f"{used:.2f} GPU-process-hours reach the stop line.", code=EXIT_STOP_LINE)


def main() -> None:
    """Check the refusals, then run the phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("phase", choices=LAUNCH_PHASES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu-share-gb", type=float, required=True, help="the slot's GPU memory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--ablation-arm", default=None, help="the ablation arm; 779's ranking by default"
    )
    parser.add_argument(
        "--allow-gpu-pid",
        type=int,
        action="append",
        default=[],
        help="a GPU process id the manager approved for sharing (repeatable)",
    )
    parser.add_argument(
        "--limit-days", type=int, default=None, help="a smoke run's cap on the training days"
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    check_arguments(args=args)
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    if args.phase == "ablation":
        args.ablation_arm = ablation_arm_or_refuse(requested=args.ablation_arm)
    reason = refuse_phase(
        settings=settings, root=root, phase=args.phase, ablation_arm=args.ablation_arm
    )
    if reason is not None:
        refuse(reason=reason, code=EXIT_PHASE_REFUSED)
    jobs = phase_jobs(settings=settings, phase=args.phase, ablation_arm=args.ablation_arm)
    check_months(settings=settings, months=sorted({job.month for job in jobs}), sealed=args.sealed)
    check_resources(settings=settings, root=root, args=args)
    code = run_phase(settings=settings, root=root, phase=args.phase, jobs=jobs, args=args)
    if args.phase == "measure" and code == 0:
        job = jobs[0]
        summary = chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "summary.json"
        result = projection(settings=settings, summary=json.loads(summary.read_text()))
        print(json.dumps(result, indent=1), flush=True)
        write_atomic(path=root / "logs" / "measure.json", text=json.dumps(result, indent=1))
    sys.exit(code)


if __name__ == "__main__":
    main()
