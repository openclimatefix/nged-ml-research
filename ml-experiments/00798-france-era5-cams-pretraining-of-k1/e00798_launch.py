"""Experiment 798: run a phase's chains in parallel, log their times, and hold the stop line.

The launcher plans a phase's chains (`e00798_settings.plan_jobs_798`), skips every chain whose
`done.json` exists, and runs the rest as separate `e00798_chain.py` processes, at most `--workers`
at a time and never more than `MAX_GPU_PROCESSES` (2) on the GPU. Each worker gets
`--gpu-share-gb / --workers` GB of GPU memory as its cap, less the CUDA context. The workers run
with single-threaded matrix libraries, and `--cpus` pins them with `taskset` (a `systemd-run` unit's
`AllowedCPUs` setting is ignored under `uv run`; start the launcher with `.venv/bin/python`).

Four refusals come before any chain starts:

- no review marker, or a script changed after its review (`e00798_gate`): exit `EXIT_GATE`;
- the GPU holds more than `--foreign-gpu-processes` (default 0) compute processes that are not this
  experiment's: exit `EXIT_GPU_BUSY`;
- the phase needs an earlier result that is missing: `stage_a` needs `scores/control_check.json`
  (and, if the check failed, K1's 72 re-run chains); `stage_b` needs `scores/stage_a.json` with
  `advance` true; `k1_rerun` needs a failed control check: exit `EXIT_PHASE_REFUSED`;
- the GPU-process-hours already logged reach the stop line (8): exit `EXIT_STOP_LINE`.

Every finished chain appends one line to `logs/time_log.jsonl`: the phase, arm, month, seed, device,
start and end (UTC), seconds, and exit code. The GPU-process-hours are the summed seconds of every
logged chain on a CUDA device, over all phases, divided by 3,600. The launcher starts no new chain
once that sum, plus the running chains' elapsed time, reaches the stop line.

The `smoke` phase runs one chain of every arm on the first screen month, one epoch per step, under
`--smoke-dir`, and forecasts the held-out rows only. A smoke run's time log stays in the smoke
folder, so it never counts towards the stop line.

Usage:

```bash
.venv/bin/python e00798_launch.py control_check --workers 2 --gpu-share-gb 8 --cpus 14-19
.venv/bin/python e00798_launch.py smoke --smoke --workers 2 --gpu-share-gb 8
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
from typing import Final

from e00779_launch import (
    CUDA_CONTEXT_GB,
    POLL_SECONDS,
    SECONDS_PER_HOUR,
    SMOKE_MAX_EPOCHS,
    STOP_SIGNALS,
    LauncherStopped,
    Running,
    _raise_stopped,
    append_log,
    chain_memory_gb,
    failures_since,
    gpu_processes,
    launcher_exit_code,
    logged_gpu_hours,
    stop_workers,
    worker_preexec,
)
from e00779_settings import RunSettings
from e00798_gate import (
    CODE_DIR,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    chain_dir,
    check_months,
    gate_or_smoke,
    remove_stale_staging,
)
from e00798_paths import pythonpath
from e00798_settings import (
    MAX_GPU_PROCESSES,
    SETTINGS_BY_NAME_798,
    Job798,
    Phase798Type,
    plan_jobs_798,
)

REPORT_GPU_HOURS: Final[float] = 6.5
"""The GPU-process-hours at which the run rules ask for a report to the manager."""
LAUNCH_PHASES: Final[tuple[Phase798Type, ...]] = (
    "smoke",
    "control_check",
    "stage_a",
    "stage_b",
    "k1_rerun",
)
SINGLE_THREAD_ENV: Final[dict[str, str]] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
"""Every worker runs its matrix libraries on one thread."""


def refuse_phase(  # noqa: PLR0911 - one return per refusal
    *, settings: RunSettings, root: Path, phase: Phase798Type
) -> str | None:
    """Return why a phase may not start yet, or None.

    Args:
        settings: The run settings.
        root: The output folder.
        phase: The phase.

    Returns:
        The reason, or None when the phase may start.
    """
    check = root / "scores" / "control_check.json"
    if phase == "stage_a":
        if not check.exists():
            return f"{check} is missing; run and score the control check first"
        if not json.loads(check.read_text()).get("passed", False):
            missing = [
                job
                for job in plan_jobs_798(settings=settings, phase="k1_rerun")
                if not (
                    chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
                ).exists()
            ]
            if missing:
                return (
                    f"the control check failed and {len(missing)} K1 re-run chains are unfinished"
                )
    if phase == "k1_rerun":
        if not check.exists():
            return f"{check} is missing; run and score the control check first"
        if json.loads(check.read_text()).get("passed", False):
            return f"{check} says the control check passed, so K1 is not re-run"
    if phase == "stage_b":
        screen = root / "scores" / "stage_a.json"
        if not screen.exists():
            return f"{screen} is missing; score stage A first"
        if not json.loads(screen.read_text()).get("advance", False):
            return f"{screen} says stage A does not advance"
    return None


def chain_command(
    *,
    job: Job798,
    device: str,
    memory_gb: float,
    smoke: bool,
    smoke_dir: Path,
    sealed: bool,
    cpus: str | None,
) -> list[str]:
    """Return the command line of one chain.

    Args:
        job: The chain.
        device: The torch device.
        memory_gb: The chain's GPU memory cap.
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke folder.
        sealed: Whether `--sealed` was given.
        cpus: A `taskset` CPU list such as `14-19`, or None.

    Returns:
        The arguments.
    """
    command = [
        sys.executable,
        str(CODE_DIR / "e00798_chain.py"),
        f"--arm={job.arm}",
        f"--month={job.month}",
        f"--seed={job.seed}",
        f"--device={device}",
        f"--gpu-memory-gb={memory_gb}",
    ]
    if smoke:
        command += ["--smoke", f"--smoke-dir={smoke_dir}", f"--max-epochs={SMOKE_MAX_EPOCHS}"]
    if sealed:
        command.append("--sealed")
    return ["taskset", "-c", cpus, *command] if cpus else command


def run_phase(
    *,
    settings: RunSettings,
    root: Path,
    phase: Phase798Type,
    jobs: list[Job798],
    args: argparse.Namespace,
) -> int:
    """Run the phase's unfinished chains and return the launcher's exit code.

    A SIGTERM, SIGHUP, or SIGINT to the launcher, or any exception, terminates every running
    worker and logs its time, as in experiment 779's launcher.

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
    settings: RunSettings,
    root: Path,
    phase: Phase798Type,
    queue: list[Job798],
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
    env = os.environ | {"PYTHONPATH": pythonpath()} | SINGLE_THREAD_ENV
    stopped = False
    reported = False
    while queue or running:
        for chain in [chain for chain in running if chain.process.poll() is not None]:
            running.remove(chain)
            append_log(log_path=log_path, running=chain, phase=phase, device=args.device)
        elapsed = sum((datetime.now(tz=UTC) - chain.started).total_seconds() for chain in running)
        used = logged_gpu_hours(log_path=log_path) + (elapsed / SECONDS_PER_HOUR if on_gpu else 0)
        if on_gpu and used >= REPORT_GPU_HOURS and not reported:
            print(
                f"Report to the manager now: {used:.2f} GPU-process-hours used, past the "
                f"{REPORT_GPU_HOURS} hour mark.",
                flush=True,
            )
            reported = True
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
                cpus=args.cpus,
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


def main() -> None:
    """Check the refusals, then run the phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("phase", choices=LAUNCH_PHASES)
    parser.add_argument("--workers", type=int, default=MAX_GPU_PROCESSES)
    parser.add_argument("--gpu-share-gb", type=float, required=True, help="the slot's GPU memory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", default=None, help="a taskset CPU list for every worker")
    parser.add_argument(
        "--foreign-gpu-processes",
        type=int,
        default=0,
        help="how many other compute processes the GPU may hold at the start",
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME_798[args.country]
    if args.phase == "smoke" and not args.smoke:
        print("Refused: the smoke phase needs --smoke.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda") and not 1 <= args.workers <= MAX_GPU_PROCESSES:
        print(
            f"Refused: {args.workers} workers; at most {MAX_GPU_PROCESSES} chains share the GPU.",
            file=sys.stderr,
        )
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda") and not args.smoke and args.cpus is None:
        print("Refused: a CUDA phase needs --cpus, the manager's CPU cores.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    jobs = plan_jobs_798(settings=settings, phase=args.phase)
    check_months(settings=settings, months=sorted({job.month for job in jobs}), sealed=args.sealed)
    if (
        chain_memory_gb(gpu_share_gb=args.gpu_share_gb, workers=args.workers)
        < settings.chain_gpu_gb
    ):
        print(
            f"Refused: {args.workers} workers in {args.gpu_share_gb} GB leave under "
            f"{settings.chain_gpu_gb} GB per chain after {CUDA_CONTEXT_GB} GB of CUDA context "
            "each.",
            file=sys.stderr,
        )
        sys.exit(EXIT_PHASE_REFUSED)
    reason = refuse_phase(settings=settings, root=root, phase=args.phase)
    if reason is not None:
        print(f"Refused: {reason}", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda"):
        try:
            busy = gpu_processes()
        except RuntimeError as error:
            print(f"Refused: {error}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        if len(busy) > args.foreign_gpu_processes:
            print(f"Refused: the GPU is busy: {busy}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        used = logged_gpu_hours(log_path=root / "logs" / "time_log.jsonl")
        if used >= settings.stop_line_gpu_hours:
            print(f"Refused: {used:.2f} GPU-process-hours reach the stop line.", file=sys.stderr)
            sys.exit(EXIT_STOP_LINE)
    sys.exit(run_phase(settings=settings, root=root, phase=args.phase, jobs=jobs, args=args))


if __name__ == "__main__":
    main()
