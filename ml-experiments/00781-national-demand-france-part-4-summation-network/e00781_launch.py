"""Experiment 781: run a phase's chains in parallel, log their times, and hold the stop line.

The launcher plans a phase's chains (`e00781_settings.plan_jobs`), skips every chain whose
`done.json` exists, and runs the rest as separate `e00781_fit.py` processes, at most `--workers` at
a time, on `--device` (the CPU by default: the summation network is small, so a chain spends most of
its time reading files, and the GPU is shared with other experiments). Each chain uses one thread.

Four refusals come before any chain starts:

- on CUDA, a compute process on the GPU whose process id is not passed with `--allow-gpu-pid`
  (repeatable; the slot's manager approves each): exit `EXIT_GPU_BUSY`. Each allowed sharing is
  appended to `logs/gpu_sharing.jsonl` with the phase, the time (UTC), and the `nvidia-smi` lines;
- the phase needs an earlier result that is missing: `main` needs `scores/screen.json` with
  `advance` true; exit `EXIT_PHASE_REFUSED`;
- refused arguments (a smoke phase without `--smoke`, a measure phase with more than one worker,
  CUDA without `--gpu-share-gb`, or too little GPU memory per chain): exit `EXIT_PHASE_REFUSED`;
- the process-hours already logged reach the stop line: exit `EXIT_STOP_LINE`.

Every finished chain appends one line to `logs/time_log.jsonl`: the phase, arm, month, seed,
device, start and end (UTC), seconds, and exit code (experiment 779's `append_log`). The
process-hours are the summed seconds of every logged chain on any device, over all phases, divided
by 3,600, and the stop line (`stop_line_process_hours`, 3) applies to that sum. The launcher starts
no new chain once that sum, plus the running chains' elapsed time, reaches the stop line; it waits
for the running chains and exits `EXIT_STOP_LINE`. A chain that failed makes the launcher exit
`EXIT_CHAIN_FAILED` once every chain has ended.

The `measure` phase runs one real chain, `n` on the first screen month with seed 0, alone, and
writes to `logs/measure.json` its seconds, its seconds per epoch, and the projected process-hours
of all 216 chains, at the measured epochs and at the epoch cap. The screen phase later skips the
finished chain.

The `smoke` phase runs one chain of every arm on the first screen month with seed 0, one epoch,
under `--smoke-dir`, and forecasts the held-out weeks only. A smoke run's time log stays in the
smoke folder, so it never counts towards the stop line.

The helpers that do not depend on the experiment (the signal handling, the time log, the GPU check)
are experiment 779's, imported unchanged.

Usage:

```bash
python e00781_launch.py smoke --smoke --workers 3
python e00781_launch.py measure --workers 1
python e00781_launch.py screen --workers 6
python e00781_launch.py main --workers 6
python e00781_launch.py screen --workers 2 --device cuda --gpu-share-gb 4 --allow-gpu-pid 12345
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
from typing import Final, Literal, NoReturn, TypedDict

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
    stop_workers,
    worker_preexec,
)
from e00779_settings import Job
from e00781_gate import (
    CODE_DIR,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    check_months,
    gate_or_smoke,
)
from e00781_paths import pythonpath
from e00781_settings import SETTINGS_BY_NAME, SumPhaseType, SumSettings, plan_jobs

LaunchPhaseType = Literal["smoke", "measure", "screen", "main"]
LAUNCH_PHASES: Final[tuple[LaunchPhaseType, ...]] = ("smoke", "measure", "screen", "main")
MEASURE_ARM: Final[str] = "n"


def _raise_stopped(signum: int, frame: object) -> None:
    """Turn a termination signal into `LauncherStopped`, so the workers are stopped and logged."""
    del frame
    msg = f"signal {signum}"
    raise LauncherStopped(msg)


def logged_process_hours(*, log_path: Path) -> float:
    """Return the process-hours of every chain in a time log, on any device.

    Args:
        log_path: The `time_log.jsonl` file.

    Returns:
        The summed seconds of every line, over 3,600.
    """
    if not log_path.exists():
        return 0.0
    seconds = sum(
        float(json.loads(line)["seconds"]) for line in log_path.read_text().splitlines() if line
    )
    return seconds / SECONDS_PER_HOUR


def phase_jobs(*, settings: SumSettings, phase: LaunchPhaseType) -> list[Job]:
    """Return the chains of a launcher phase.

    Args:
        settings: The run settings.
        phase: A `plan_jobs` phase; `measure`: `n` on the first screen month with seed 0; or
            `smoke`: every arm on the first screen month with seed 0.

    Returns:
        The jobs.
    """
    month = settings.base.country.screen_months[0]
    if phase == "measure":
        return [Job(phase="screen", arm=MEASURE_ARM, month=month, seed=0)]
    if phase == "smoke":
        return [Job(phase="screen", arm=arm.name, month=month, seed=0) for arm in settings.arms]
    planned: SumPhaseType = phase
    return plan_jobs(settings=settings, phase=planned)


def refuse_phase(*, root: Path, phase: LaunchPhaseType) -> str | None:
    """Return why a phase may not start yet, or None.

    Args:
        root: The output folder.
        phase: The phase.

    Returns:
        The reason, or None when the phase may start.
    """
    if phase == "main":
        screen = root / "scores" / "screen.json"
        if not screen.exists():
            return f"{screen} is missing; score the screen first"
        if not json.loads(screen.read_text()).get("advance", False):
            return f"{screen} says N does not advance"
    return None


def chain_command(
    *, job: Job, device: str, memory_gb: float | None, smoke: bool, smoke_dir: Path, sealed: bool
) -> list[str]:
    """Return the command line of one chain.

    Args:
        job: The chain.
        device: The torch device.
        memory_gb: The chain's GPU memory cap on CUDA, or None.
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke folder.
        sealed: Whether `--sealed` was given.

    Returns:
        The arguments.
    """
    command = [
        sys.executable,
        str(CODE_DIR / "e00781_fit.py"),
        f"--arm={job.arm}",
        f"--month={job.month}",
        f"--seed={job.seed}",
        f"--device={device}",
    ]
    if memory_gb is not None:
        command.append(f"--gpu-memory-gb={memory_gb}")
    if smoke:
        command += ["--smoke", f"--smoke-dir={smoke_dir}", f"--max-epochs={SMOKE_MAX_EPOCHS}"]
    if sealed:
        command.append("--sealed")
    return command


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
        pid = line.split(",", maxsplit=1)[0].strip()
        if not (pid.isdigit() and int(pid) in allowed):
            unexpected.append(line)
    return unexpected


def refuse(*, reason: str, code: int) -> NoReturn:
    """Print a refusal and exit with its code.

    Args:
        reason: Why the launcher refuses.
        code: The exit code.
    """
    print(f"Refused: {reason}", file=sys.stderr, flush=True)
    sys.exit(code)


def check_arguments(*, settings: SumSettings, args: argparse.Namespace) -> None:
    """Refuse the argument combinations that no phase accepts."""
    if args.phase == "smoke" and not args.smoke:
        refuse(reason="the smoke phase needs --smoke.", code=EXIT_PHASE_REFUSED)
    if args.phase != "smoke" and args.smoke:
        refuse(reason="--smoke is for the smoke phase only.", code=EXIT_PHASE_REFUSED)
    if args.phase == "measure" and args.workers != 1:
        refuse(
            reason="the measure phase runs one chain alone: --workers 1.", code=EXIT_PHASE_REFUSED
        )
    if args.workers < 1:
        refuse(reason="--workers must be at least 1.", code=EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda"):
        if args.gpu_share_gb is None:
            refuse(reason="a CUDA run needs --gpu-share-gb.", code=EXIT_PHASE_REFUSED)
        memory = chain_memory_gb(gpu_share_gb=args.gpu_share_gb, workers=args.workers)
        if memory < settings.chain_gpu_gb:
            refuse(
                reason=(
                    f"{args.workers} workers in {args.gpu_share_gb} GB leave under "
                    f"{settings.chain_gpu_gb} GB per chain after {CUDA_CONTEXT_GB} GB of CUDA "
                    "context each."
                ),
                code=EXIT_PHASE_REFUSED,
            )


def check_resources(*, settings: SumSettings, root: Path, args: argparse.Namespace) -> None:
    """Refuse a GPU process that is not allowed, and a reached stop line."""
    if args.device.startswith("cuda"):
        try:
            busy = gpu_processes()
        except RuntimeError as error:
            refuse(reason=str(error), code=EXIT_GPU_BUSY)
        others = unexpected_gpu_processes(busy=busy, allowed=frozenset(args.allow_gpu_pid))
        if others:
            refuse(reason=f"the GPU is busy: {others}", code=EXIT_GPU_BUSY)
        if busy:
            record = {
                "phase": args.phase,
                "at": datetime.now(tz=UTC).isoformat(),
                "shared_with": busy,
            }
            sharing_log = root / "logs" / "gpu_sharing.jsonl"
            sharing_log.parent.mkdir(parents=True, exist_ok=True)
            with sharing_log.open(mode="a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"Sharing the GPU with the allowed processes: {busy}", flush=True)
    used = logged_process_hours(log_path=root / "logs" / "time_log.jsonl")
    if used >= settings.stop_line_process_hours:
        refuse(reason=f"{used:.2f} process-hours reach the stop line.", code=EXIT_STOP_LINE)


def run_phase(
    *,
    settings: SumSettings,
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
            log_path=log_path,
        )
    except (LauncherStopped, KeyboardInterrupt) as error:
        print(f"Launcher stopped ({error}); terminating {len(running)} workers.", flush=True)
    finally:
        for signum in STOP_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
        stop_workers(running=running, log_path=log_path, phase=phase, device=args.device)
    failed = failures_since(log_path=log_path, since=started)
    hours = logged_process_hours(log_path=log_path)
    print(f"Phase {phase} ended: {failed} failed chains; {hours:.3f} process-hours logged.")
    return launcher_exit_code(failed=failed, stopped=stopped)


def _loop(
    *,
    settings: SumSettings,
    root: Path,
    phase: LaunchPhaseType,
    queue: list[Job],
    running: list[Running],
    args: argparse.Namespace,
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
        log_path: The time log.

    Returns:
        Whether the stop line was reached.
    """
    env = worker_environment()
    memory_gb = (
        chain_memory_gb(gpu_share_gb=args.gpu_share_gb, workers=args.workers)
        if args.device.startswith("cuda")
        else None
    )
    stopped = False
    while queue or running:
        for chain in [chain for chain in running if chain.process.poll() is not None]:
            running.remove(chain)
            append_log(log_path=log_path, running=chain, phase=phase, device=args.device)
        elapsed = sum((datetime.now(tz=UTC) - chain.started).total_seconds() for chain in running)
        used = logged_process_hours(log_path=log_path) + elapsed / SECONDS_PER_HOUR
        if used >= settings.stop_line_process_hours and queue:
            print(f"Stop line: {used:.2f} process-hours used; no new chain starts.", flush=True)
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
            )
            # A stop signal waits until the worker is started and tracked, then is delivered.
            signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
            try:
                with chain_log.open(mode="a") as handle:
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


WORKER_THREAD_VARIABLES: Final[tuple[str, ...]] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)
"""The thread-count variables set to 1 in every chain worker, so a worker uses one core."""


def worker_environment() -> dict[str, str]:
    """Return a chain worker's environment: this process's, one thread each, and `PYTHONPATH`.

    Returns:
        The environment variables.
    """
    return os.environ | dict.fromkeys(WORKER_THREAD_VARIABLES, "1") | {"PYTHONPATH": pythonpath()}


class Projection(TypedDict):
    """A measured chain's timings and the projected process-hours of the whole run."""

    device: str
    chain_seconds: float
    fit_seconds: float
    epochs: int
    seconds_per_epoch: float
    chains: int
    network_chains: int
    projected_process_hours: float
    projected_process_hours_at_epoch_cap: float
    stop_line_process_hours: float


def projection(*, settings: SumSettings, summary: dict) -> Projection:
    """Return a measured `n` chain's seconds and the projected process-hours of every chain.

    A network chain's time outside its fit (reading the stored forecasts, building the rows, the
    look-ahead check, the forecasts) is counted once per chain, and a scaled-sum chain is counted
    at that time alone, since its closed form takes well under a second.

    Args:
        settings: The run settings.
        summary: The measured chain's `summary.json`.

    Returns:
        The measured chain's seconds, fit seconds, epochs, and seconds per epoch; and the
        projected process-hours of the screen and main chains at the measured epochs and at
        `max_epochs`.
    """
    fit = summary["fit"]
    seconds = float(summary["seconds"])
    fit_seconds = float(fit["seconds"])
    epochs = max(int(fit["epochs"]), 1)
    per_epoch = fit_seconds / epochs
    other = seconds - fit_seconds
    jobs = plan_jobs(settings=settings, phase="screen") + plan_jobs(settings=settings, phase="main")
    networks = sum(1 for job in jobs if settings.arm(name=job.arm).kind == "network")
    closed = len(jobs) - networks
    measured = (networks * seconds + closed * other) / SECONDS_PER_HOUR
    capped = (networks * (other + per_epoch * settings.max_epochs) + closed * other) / (
        SECONDS_PER_HOUR
    )
    return {
        "device": str(summary["device"]),
        "chain_seconds": seconds,
        "fit_seconds": fit_seconds,
        "epochs": epochs,
        "seconds_per_epoch": per_epoch,
        "chains": len(jobs),
        "network_chains": networks,
        "projected_process_hours": measured,
        "projected_process_hours_at_epoch_cap": capped,
        "stop_line_process_hours": settings.stop_line_process_hours,
    }


def main() -> None:
    """Check the refusals, then run the phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("phase", choices=LAUNCH_PHASES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--gpu-share-gb", type=float, default=None, help="the slot's GPU memory (CUDA only)"
    )
    parser.add_argument(
        "--allow-gpu-pid",
        type=int,
        action="append",
        default=[],
        help="a GPU process id the manager approved for sharing (repeatable)",
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    check_arguments(settings=settings, args=args)
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    reason = refuse_phase(root=root, phase=args.phase)
    if reason is not None:
        refuse(reason=reason, code=EXIT_PHASE_REFUSED)
    jobs = phase_jobs(settings=settings, phase=args.phase)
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
