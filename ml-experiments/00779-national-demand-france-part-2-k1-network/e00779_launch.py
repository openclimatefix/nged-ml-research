"""Experiment 779: run a phase's chains in parallel, log their times, and hold the stop line.

The launcher plans a phase's chains (`e00779_settings.plan_jobs`), skips every chain whose
`done.json` exists, and runs the rest as separate `e00779_chain.py` processes, at most `--workers`
at a time. Each worker gets `--gpu-share-gb / --workers` GB of GPU memory as its cap, and the
launcher refuses to start when that is below the settings' `chain_gpu_gb`.

Three refusals come before any chain starts:

- another process holds the GPU (`nvidia-smi --query-compute-apps` lists it): exit `EXIT_GPU_BUSY`;
- the phase needs an earlier result that is missing: `main` needs `scores/screen.json` with
  `advance` true, and `extension` needs `scores/verdict.json`; exit `EXIT_PHASE_REFUSED`;
- the GPU-process-hours already logged reach the stop line: exit `EXIT_STOP_LINE`.

Every finished chain appends one line to `logs/time_log.jsonl`: the phase, arm, month, seed,
device, start and end (UTC), seconds, and exit code. The GPU-process-hours are the summed seconds
of every logged chain on a CUDA device, over all phases, divided by 3,600. The launcher starts no
new chain once that sum, plus the running chains' elapsed time, reaches the stop line; it waits for
the running chains and exits `EXIT_STOP_LINE`. A chain that failed makes the launcher exit
`EXIT_CHAIN_FAILED` once every chain has ended.

The `smoke` phase runs one chain of every arm on the first screen month, one epoch per step, under
`--smoke-dir`, and forecasts the held-out rows only. A smoke run's time log stays in the smoke
folder, so it never counts towards the stop line.

Usage:

```bash
python e00779_launch.py screen --workers 4 --gpu-share-gb 12
python e00779_launch.py smoke --smoke --workers 3 --gpu-share-gb 9
```
"""

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from e00779_gate import (
    CODE_DIR,
    EXIT_CHAIN_FAILED,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    chain_dir,
    check_months,
    gate_or_smoke,
    remove_stale_staging,
)
from e00779_paths import pythonpath
from e00779_settings import SETTINGS_BY_NAME, Job, PhaseType, RunSettings, plan_jobs

LaunchPhaseType = Literal["screen", "main", "ablation", "extension", "smoke"]
LAUNCH_PHASES: Final[tuple[LaunchPhaseType, ...]] = (
    "screen",
    "main",
    "ablation",
    "extension",
    "smoke",
)
SECONDS_PER_HOUR: Final[float] = 3600.0
POLL_SECONDS: Final[float] = 5.0
"""How often the launcher checks its running chains."""
SMOKE_MAX_EPOCHS: Final[int] = 1
CUDA_CONTEXT_GB: Final[float] = 0.5
"""GPU memory each worker's CUDA context takes outside its allocator cap."""
TERMINATE_WAIT_SECONDS: Final[float] = 30.0
"""How long a terminated worker gets to exit before it is killed."""


STOP_SIGNALS: Final[tuple[signal.Signals, ...]] = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
"""The signals that stop the launcher and its workers."""
PR_SET_PDEATHSIG: Final[int] = 1
"""Linux `prctl` option: the signal a process receives when its parent dies."""


def worker_preexec() -> None:
    """Prepare a worker between fork and exec: unblock the stop signals, and die with the launcher.

    The launcher blocks the stop signals while it starts a worker, and a forked child inherits
    the blocked set, so the child unblocks them. `PR_SET_PDEATHSIG` sends the worker SIGTERM when
    the launcher dies, even by SIGKILL.
    """
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)


class LauncherStopped(RuntimeError):
    """The launcher received a signal and stops its workers."""


def chain_memory_gb(*, gpu_share_gb: float, workers: int) -> float:
    """Return each chain's allocator cap: its share of the GPU less its CUDA context.

    Args:
        gpu_share_gb: The slot's GPU memory.
        workers: The number of workers.

    Returns:
        The cap in GB.
    """
    return gpu_share_gb / workers - CUDA_CONTEXT_GB


def launcher_exit_code(*, failed: int, stopped: bool) -> int:
    """Return the launcher's exit code: a failed chain wins over the stop line.

    Args:
        failed: The number of chains that failed or were killed.
        stopped: Whether the stop line was reached.

    Returns:
        `EXIT_CHAIN_FAILED`, `EXIT_STOP_LINE`, or 0.
    """
    if failed:
        return EXIT_CHAIN_FAILED
    return EXIT_STOP_LINE if stopped else 0


def _raise_stopped(signum: int, frame: object) -> None:
    """Turn a termination signal into `LauncherStopped`, so the workers are stopped and logged."""
    del frame
    msg = f"signal {signum}"
    raise LauncherStopped(msg)


def stop_workers(
    *, running: list[Running], log_path: Path, phase: LaunchPhaseType, device: str
) -> int:
    """Terminate every running worker, kill any that do not exit, and log each one's time.

    Args:
        running: The running workers.
        log_path: The time log.
        phase: The launcher phase.
        device: The torch device.

    Returns:
        How many workers were stopped.
    """
    for chain in running:
        if chain.process.poll() is None:
            chain.process.terminate()
    for chain in running:
        try:
            chain.process.wait(timeout=TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            chain.process.kill()
            chain.process.wait()
        append_log(log_path=log_path, running=chain, phase=phase, device=device)
    stopped = len(running)
    running.clear()
    return stopped


@dataclass
class Running:
    """A chain process the launcher started.

    Attributes:
        job: The chain.
        process: The process.
        started: The UTC start time.
        log_path: The chain's own stdout and stderr log.
    """

    job: Job
    process: subprocess.Popen
    started: datetime
    log_path: Path


def gpu_processes() -> list[str]:
    """Return one line per compute process on the GPU, as `nvidia-smi` lists them.

    Returns:
        The lines, empty when the GPU is idle.

    Raises:
        RuntimeError: If `nvidia-smi` is missing or fails, because a busy GPU cannot be ruled out.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        msg = f"nvidia-smi failed, so the launcher cannot tell whether the GPU is busy: {error}"
        raise RuntimeError(msg) from error
    return [line for line in result.stdout.splitlines() if line.strip()]


def logged_gpu_hours(*, log_path: Path) -> float:
    """Return the GPU-process-hours of every chain in a time log.

    Args:
        log_path: The `time_log.jsonl` file.

    Returns:
        The summed seconds of every line whose device is CUDA, over 3,600.
    """
    if not log_path.exists():
        return 0.0
    seconds = 0.0
    for line in log_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if str(entry["device"]).startswith("cuda"):
                seconds += float(entry["seconds"])
    return seconds / SECONDS_PER_HOUR


def failures_since(*, log_path: Path, since: datetime) -> int:
    """Return how many chains in the time log started at or after `since` and exited non-zero.

    Args:
        log_path: The `time_log.jsonl` file.
        since: The launcher's start time (UTC).

    Returns:
        The count; a worker killed by a signal has a negative exit code and counts.
    """
    if not log_path.exists():
        return 0
    entries = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    return sum(
        1
        for entry in entries
        if datetime.fromisoformat(entry["start"]) >= since and entry["exit_code"] != 0
    )


def phase_jobs(*, settings: RunSettings, phase: LaunchPhaseType) -> list[Job]:
    """Return the chains of a launcher phase.

    Args:
        settings: The run settings.
        phase: A `plan_jobs` phase, or `smoke`: one chain of every arm on the first screen month.

    Returns:
        The jobs.
    """
    if phase == "smoke":
        month = settings.country.screen_months[0]
        return [Job(phase="screen", arm=arm.name, month=month, seed=0) for arm in settings.arms]
    planned: PhaseType = phase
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
            return f"{screen} says K1 does not advance"
    if phase == "extension" and not (root / "scores" / "verdict.json").exists():
        return "scores/verdict.json is missing; the extension runs only after the verdict"
    return None


def chain_command(
    *, job: Job, device: str, memory_gb: float, smoke: bool, smoke_dir: Path, sealed: bool
) -> list[str]:
    """Return the command line of one chain.

    Args:
        job: The chain.
        device: The torch device.
        memory_gb: The chain's GPU memory cap.
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke folder.
        sealed: Whether `--sealed` was given.

    Returns:
        The arguments.
    """
    command = [
        sys.executable,
        str(CODE_DIR / "e00779_chain.py"),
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
    return command


def append_log(*, log_path: Path, running: Running, phase: LaunchPhaseType, device: str) -> int:
    """Append a finished chain's line to the time log and return its exit code.

    Args:
        log_path: The time log.
        running: The finished chain.
        phase: The launcher phase.
        device: The torch device.

    Returns:
        The chain's exit code.
    """
    ended = datetime.now(tz=UTC)
    code = running.process.returncode
    entry = {
        "phase": phase,
        "arm": running.job.arm,
        "month": running.job.month,
        "seed": running.job.seed,
        "device": device,
        "start": running.started.isoformat(),
        "end": ended.isoformat(),
        "seconds": (ended - running.started).total_seconds(),
        "exit_code": code,
    }
    with log_path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(
        f"{running.job.arm} {running.job.month} s{running.job.seed}: exit {code}, "
        f"{entry['seconds']:.0f} s (log {running.log_path})",
        flush=True,
    )
    return code


def run_phase(
    *,
    settings: RunSettings,
    root: Path,
    phase: LaunchPhaseType,
    jobs: list[Job],
    args: argparse.Namespace,
) -> int:
    """Run the phase's unfinished chains and return the launcher's exit code.

    Args:
        settings: The run settings.
        root: The output folder.
        phase: The phase.
        jobs: The phase's chains.
        args: The parsed arguments.

    Returns:
        `launcher_exit_code` of the failed chains and the stop line. A worker killed by a signal
        to the launcher counts as failed.

    The workers stay in the launcher's process group, so a signal to the group reaches them too.
    A SIGTERM, SIGHUP, or SIGINT to the launcher alone, or any exception, terminates every running
    worker (and kills one that has not exited after `TERMINATE_WAIT_SECONDS`) and logs its time.
    The cleanup ignores further stop signals, a stop signal is held while a worker is started and
    tracked, and each worker gets SIGTERM if the launcher dies (`worker_preexec`).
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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu-share-gb", type=float, required=True, help="the slot's GPU memory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    if args.phase == "smoke" and not args.smoke:
        print("Refused: the smoke phase needs --smoke.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    jobs = phase_jobs(settings=settings, phase=args.phase)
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
    reason = refuse_phase(root=root, phase=args.phase)
    if reason is not None:
        print(f"Refused: {reason}", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda"):
        try:
            busy = gpu_processes()
        except RuntimeError as error:
            print(f"Refused: {error}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        if busy:
            print(f"Refused: the GPU is busy: {busy}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        used = logged_gpu_hours(log_path=root / "logs" / "time_log.jsonl")
        if used >= settings.stop_line_gpu_hours:
            print(f"Refused: {used:.2f} GPU-process-hours reach the stop line.", file=sys.stderr)
            sys.exit(EXIT_STOP_LINE)
    sys.exit(run_phase(settings=settings, root=root, phase=args.phase, jobs=jobs, args=args))


if __name__ == "__main__":
    main()
