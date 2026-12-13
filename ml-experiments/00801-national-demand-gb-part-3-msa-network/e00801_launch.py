"""Experiment 801: run a stage's chains, log their times, and hold the stop lines.

The launcher plans a stage's chains (`e00801_settings.plan_jobs`), skips every chain whose
`done.json` records the current code fingerprint, and runs the rest as separate `e00801_chain.py`
processes, one at a time (`--workers 1`; the limit is `MAX_WORKERS`). Each worker gets
`--gpu-share-gb / --workers` GB of GPU memory less its CUDA context as its cap, and the launcher
refuses to start when that is below the settings' `chain_gpu_gb`. Every launch prints a "Fits
starting" line: the number of chains it will fit, the projected GPU-process-hours, the memory cap,
and the cores.

Every real stage starts only if the three review markers exist and match the scripts on disk
(`e00801_gate.require_markers`: `code_review`, `fixed_code_review`, `smoke_review`), and no stage
reads a sealed month (June 2026 on) without `--sealed`. Further refusals come before any chain
starts:

- more than `MAX_OTHER_GPU_PROCESSES` other processes hold the GPU (`nvidia-smi
  --query-compute-apps` lists them): exit `EXIT_GPU_BUSY`;
- the look-ahead report `lookahead/09utc.json` is missing, covers only part of the development
  window (`--limit-months`), or was written before the last edit to the world, the settings, or
  the look-ahead script: exit `EXIT_PHASE_REFUSED`;
- the stage needs an earlier result that is missing: `main` needs `scores/screen.json` with
  `advance` true (the futility gate of the screen), and `comparison` needs the manager's approval
  file (`e00801_settings.APPROVAL_FILE`); exit `EXIT_PHASE_REFUSED`;
- the stage's GPU-process-hours already logged reach its stop line (screen 5, main 15, comparison
  26), or the screen's and the main stage's hours together reach 18: exit `EXIT_STOP_LINE`.

**The first chain of a stage runs alone and measures the stage's cost.** Its GPU-process-hours are
compared with the stage's estimate per chain, and the launcher starts nothing more when the
measurement exceeds `ESTIMATE_OVERRUN_FACTOR` times the estimate (exit `EXIT_STOP_LINE`).

Every finished chain appends one line to `logs/time_log.jsonl`: the stage, arm, month, seed,
device, start and end (UTC), seconds, exit code, and, for a failed chain, the exception message
and traceback that the chain stored in its `s<seed>.failure.json`. Each stage also writes
`logs/stage_<stage>.json` with its device, start and end, and counts. A chain that failed makes
the launcher exit `EXIT_CHAIN_FAILED` (6) once every chain has ended; the busy-GPU exit code is 7.

The `smoke` stage runs one chain of every arm on the first screen month, one epoch per step, under
`--smoke-dir`. Each smoke chain takes the test-month path on its held-out validation rows and never
reads the test month (`e00801_chain.smoke_test_rows`). A smoke run's time log stays in the smoke
folder, so it never counts towards a stop line.

Usage:

```bash
python e00801_launch.py screen --workers 1 --gpu-share-gb 6
python e00801_launch.py smoke --smoke --workers 1 --gpu-share-gb 6 --device cpu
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

from e00799_gate import chain_dir, failure_path, remove_stale_staging
from e00801_gate import (
    CODE_DIR,
    EXIT_CHAIN_FAILED,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    chain_finished,
    check_months,
    comparison_approved,
    gate_or_smoke,
    lookahead_fingerprint,
)
from e00801_paths import pythonpath
from e00801_settings import (
    APPROVAL_FILE,
    SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS,
    SETTINGS_BY_NAME,
    STAGES,
    Job,
    MsaSettings,
    PhaseType,
    Stage,
    plan_jobs,
)

LaunchPhaseType = Literal["screen", "main", "comparison", "smoke"]
LAUNCH_PHASES: Final[tuple[LaunchPhaseType, ...]] = ("screen", "main", "comparison", "smoke")
MAX_WORKERS: Final[int] = 1
"""One GPU process of this experiment at a time."""
MAX_OTHER_GPU_PROCESSES: Final[int] = 2
"""The most compute processes of other experiments the launcher tolerates on the GPU."""
ESTIMATE_OVERRUN_FACTOR: Final[float] = 2.0
"""The first chain of a stage may take this many times its estimated GPU-process-hours."""
SECONDS_PER_HOUR: Final[float] = 3600.0
POLL_SECONDS: Final[float] = 5.0
LOOKAHEAD_REPORTS: Final[tuple[str, ...]] = ("09utc",)
"""The look-ahead reports (`lookahead/<name>.json`) that a real stage needs, each clean."""
SINGLE_THREAD_ENVIRONMENT: Final[dict[str, str]] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
"""Every worker runs one BLAS thread, whatever the launcher's own environment says."""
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


def gpu_is_busy(*, processes: list[str]) -> bool:
    """Return whether more than `MAX_OTHER_GPU_PROCESSES` other processes hold the GPU.

    Args:
        processes: The lines of `gpu_processes`.

    Returns:
        True when the launcher must refuse to start.
    """
    return len(processes) > MAX_OTHER_GPU_PROCESSES


def logged_gpu_hours(*, log_path: Path, phase: str | None = None) -> float:
    """Return the GPU-process-hours of every chain in a time log, or of one stage's chains.

    Args:
        log_path: The `time_log.jsonl` file.
        phase: Count only this stage's lines, or every line if None.

    Returns:
        The summed seconds of every line whose device is CUDA, over 3,600.
    """
    if not log_path.exists():
        return 0.0
    seconds = 0.0
    for line in log_path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if str(entry["device"]).startswith("cuda") and phase in (None, entry["phase"]):
                seconds += float(entry["seconds"])
    return seconds / SECONDS_PER_HOUR


def stage_of(*, phase: LaunchPhaseType) -> Stage | None:
    """Return the plan's stage of a launcher phase, or None for the smoke phase.

    Args:
        phase: The launcher phase.

    Returns:
        The stage.
    """
    return next((stage for stage in STAGES if stage.name == phase), None)


def stop_line_reached(*, log_path: Path, phase: LaunchPhaseType, extra_hours: float) -> str | None:
    """Return why a stop line is reached, or None.

    The stage's own line counts the stage's hours. The screen and the main stage also share one
    line (`SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS`) over their hours together; the comparison has its
    own line only.

    Args:
        log_path: The time log.
        phase: The launcher phase.
        extra_hours: GPU-process-hours of chains that are running and not yet logged.

    Returns:
        A message naming the line, or None.
    """
    stage = stage_of(phase=phase)
    if stage is None:
        return None
    if phase in {"screen", "main"}:
        together = (
            logged_gpu_hours(log_path=log_path, phase="screen")
            + logged_gpu_hours(log_path=log_path, phase="main")
            + extra_hours
        )
        if together >= SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS:
            return (
                f"{together:.2f} GPU-process-hours of the screen and the main stage reach their "
                f"shared stop line of {SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS}"
            )
    own = logged_gpu_hours(log_path=log_path, phase=phase) + extra_hours
    if own >= stage.stop_line_gpu_hours:
        line = stage.stop_line_gpu_hours
        return f"{own:.2f} GPU-process-hours reach stage {phase}'s stop line of {line}"
    return None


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


def phase_jobs(*, settings: MsaSettings, phase: LaunchPhaseType) -> list[Job]:
    """Return the chains of a launcher phase.

    Args:
        settings: The run settings.
        phase: A `plan_jobs` phase, or `smoke`: one chain of every arm on the first screen month.

    Returns:
        The jobs.
    """
    if phase == "smoke":
        month = settings.base.country.screen_months[0]
        return [Job(phase="screen", arm=arm.name, month=month, seed=0) for arm in settings.arms]
    planned: PhaseType = phase
    return plan_jobs(settings=settings, phase=planned)


def lookahead_problem(*, root: Path) -> str | None:
    """Return why the look-ahead check does not clear a real stage, or None.

    Args:
        root: The output folder.

    Returns:
        The reason: a report is missing, or it records a violation.
    """
    for name in LOOKAHEAD_REPORTS:
        path = root / "lookahead" / f"{name}.json"
        if not path.exists():
            return f"{path} is missing; run e00801_lookahead.py on the real tables first"
        report = json.loads(path.read_text())
        if report.get("violations") or report.get("violation"):
            return f"{path} records a look-ahead violation"
        if report.get("limit_months") is not None or "limit_months" not in report:
            return f"{path} covers only part of the development window (--limit-months)"
        if report.get("fingerprint") != lookahead_fingerprint():
            return f"{path} was written under other code; rerun e00801_lookahead.py"
    return None


def refuse_phase(*, root: Path, phase: LaunchPhaseType, smoke: bool = False) -> str | None:
    """Return why a phase may not start yet, or None.

    Args:
        root: The output folder.
        phase: The phase.
        smoke: Whether this is a smoke run, which needs no look-ahead report or earlier result.

    Returns:
        The reason, or None when the phase may start.
    """
    if smoke:
        return None
    problem = lookahead_problem(root=root)
    if problem is not None:
        return problem
    if phase == "main":
        screen = root / "scores" / "screen.json"
        if not screen.exists():
            return f"{screen} is missing; score the screen first"
        if not json.loads(screen.read_text()).get("advance", False):
            return f"{screen} says M does not advance"
    if phase == "comparison" and not comparison_approved(root=root):
        return f"{root / APPROVAL_FILE} is missing or does not approve stage C"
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
        str(CODE_DIR / "e00801_chain.py"),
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


def failure_record(*, root: Path, job: Job) -> dict[str, str] | None:
    """Return the exception message and traceback a failed chain stored, or None if it stored none.

    Args:
        root: The output root.
        job: The chain.

    Returns:
        The `message` and `traceback` of the chain's `s<seed>.failure.json`, or None where the
        process was killed before it could write one.
    """
    path = failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed)
    if not path.exists():
        return None
    stored = json.loads(path.read_text())
    return {"message": stored["message"], "traceback": stored["traceback"]}


def append_log(
    *, log_path: Path, running: Running, phase: LaunchPhaseType, device: str
) -> dict[str, object]:
    """Append a finished chain's line to the time log and return the line.

    Args:
        log_path: The time log.
        running: The finished chain.
        phase: The launcher phase.
        device: The torch device.

    Returns:
        The logged line, with the chain's exit code under `exit_code`.
    """
    ended = datetime.now(tz=UTC)
    code = running.process.returncode
    entry: dict[str, object] = {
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
    if code != 0:
        entry["failure"] = failure_record(root=log_path.parents[1], job=running.job)
    with log_path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(
        f"{running.job.arm} {running.job.month} s{running.job.seed}: exit {code}, "
        f"{entry['seconds']:.0f} s (log {running.log_path})",
        flush=True,
    )
    return entry


def fits_starting_line(
    *, phase: LaunchPhaseType, n_fits: int, memory_gb: float, workers: int
) -> str:
    """Return the line that tells the manager how many fits start and what they should cost.

    Args:
        phase: The launcher phase.
        n_fits: The number of unfinished chains, each one fit.
        memory_gb: Each chain's GPU memory cap, in GB.
        workers: The number of workers.

    Returns:
        A line with the fit count, the projected GPU-process-hours at the stage's estimate per
        chain, the stage's stop line, the memory caps, and the cores.
    """
    stage = stage_of(phase=phase)
    per_chain = stage.estimate_gpu_hours_per_chain if stage is not None else 0.0
    line = stage.stop_line_gpu_hours if stage is not None else 0.0
    return (
        f"Fits starting: {n_fits} fits in stage {phase}, projected {n_fits * per_chain:.2f} "
        f"GPU-process-hours at {per_chain:.3f} per chain (stop line {line:g}); "
        f"{workers} worker, {memory_gb:.1f} GB GPU memory cap each, 12 GB of host memory per chain "
        f"(`MemoryMax` of the manager's scope), cores {sorted(os.sched_getaffinity(0))}."
    )


def run_phase(
    *,
    settings: MsaSettings,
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
        if not chain_finished(
            folder=chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed)
        )
    ]
    queue_at_start = list(queue)
    print(f"Phase {phase}: {len(jobs)} chains, {len(queue)} unfinished, {args.workers} workers.")
    print(
        fits_starting_line(
            phase=phase, n_fits=len(queue), memory_gb=memory_gb, workers=args.workers
        ),
        flush=True,
    )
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
    ended = datetime.now(tz=UTC)
    (root / "logs" / f"stage_{phase}.json").write_text(
        json.dumps(
            {
                "stage": phase,
                "device": args.device,
                "start": started.isoformat(),
                "end": ended.isoformat(),
                "chains": len(jobs),
                "unfinished_at_start": len(queue_at_start),
                "failed": failed,
                "stopped_by_stop_line": stopped,
                "gpu_process_hours_logged": hours,
            },
            indent=1,
        )
    )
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
    env = os.environ | {"PYTHONPATH": pythonpath(), **SINGLE_THREAD_ENVIRONMENT}
    stopped = False
    stage = stage_of(phase=phase)
    measured = args.smoke or not on_gpu or stage is None or stage.chains == 0
    while queue or running:
        for chain in [chain for chain in running if chain.process.poll() is not None]:
            running.remove(chain)
            entry = append_log(log_path=log_path, running=chain, phase=phase, device=args.device)
            if not measured and stage is not None:
                measured = True
                hours = float(str(entry["seconds"])) / SECONDS_PER_HOUR
                estimate = stage.estimate_gpu_hours_per_chain
                print(
                    f"First chain of stage {phase}: {hours:.3f} GPU-process-hours against an "
                    f"estimate of {estimate:.3f} per chain.",
                    flush=True,
                )
                if hours > ESTIMATE_OVERRUN_FACTOR * estimate and queue:
                    print("The first chain overran the estimate; no new chain starts.", flush=True)
                    queue.clear()
                    stopped = True
        elapsed = sum((datetime.now(tz=UTC) - chain.started).total_seconds() for chain in running)
        extra = elapsed / SECONDS_PER_HOUR if on_gpu else 0.0
        reason = stop_line_reached(log_path=log_path, phase=phase, extra_hours=extra)
        if on_gpu and reason is not None and queue:
            print(f"Stop line: {reason}; no new chain starts.", flush=True)
            queue.clear()
            stopped = True
        while queue and len(running) < (args.workers if measured else 1):
            job = queue.pop(0)
            remove_stale_staging(root=root, arm=job.arm, month=job.month, seed=job.seed)
            failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).unlink(
                missing_ok=True
            )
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
    if not 1 <= args.workers <= MAX_WORKERS:
        print(f"Refused: --workers must be 1 to {MAX_WORKERS}.", file=sys.stderr)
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
    reason = refuse_phase(root=root, phase=args.phase, smoke=args.smoke)
    if reason is not None:
        print(f"Refused: {reason}", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda"):
        try:
            busy = gpu_processes()
        except RuntimeError as error:
            print(f"Refused: {error}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        if gpu_is_busy(processes=busy):
            print(f"Refused: the GPU is busy: {busy}", file=sys.stderr)
            sys.exit(EXIT_GPU_BUSY)
        reason = stop_line_reached(
            log_path=root / "logs" / "time_log.jsonl", phase=args.phase, extra_hours=0.0
        )
        if reason is not None:
            print(f"Refused: {reason}.", file=sys.stderr)
            sys.exit(EXIT_STOP_LINE)
    sys.exit(run_phase(settings=settings, root=root, phase=args.phase, jobs=jobs, args=args))


if __name__ == "__main__":
    main()
