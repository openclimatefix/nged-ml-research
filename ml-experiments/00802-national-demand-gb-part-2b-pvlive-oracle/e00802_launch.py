"""Experiment 802: run a stage's chains, log their times, and hold the stop lines.

This is experiment 799's launcher (`e00799_launch.py`), whose process handling, GPU checks, and
time-log helpers it imports, with experiment 802's stages, arms, chain script, review markers, and
look-ahead report. The launcher plans a stage's chains (`e00802_settings.plan_jobs`), skips every
chain whose `done.json` records the current code fingerprint, and runs the rest as separate
`e00802_chain.py` processes, one at a time by default.

Every real stage starts only if the three review markers exist and match the scripts of both
folders (`e00802_gate.require_markers`), and no stage reads a sealed month without `--sealed`.
Four further refusals come before any chain starts:

- more than `MAX_OTHER_GPU_PROCESSES` other processes hold the GPU: exit `EXIT_GPU_BUSY`;
- stage B needs `scores/screen.json` with `advance` true, and every stage needs
  `lookahead/pv_live.json` with no violation: exit `EXIT_PHASE_REFUSED`;
- the stage's GPU-process-hours already logged reach the stage's stop line, or all stages' hours
  reach the experiment's 5: exit `EXIT_STOP_LINE`;
- the first chain of a stage, which runs alone, takes more than twice its estimate: the launcher
  starts nothing more and exits `EXIT_STOP_LINE`.

Every finished chain appends one line to `logs/time_log.jsonl`: the stage, arm, month, seed,
device, start and end (UTC), seconds, exit code, and, for a failed chain, the exception message and
traceback. A chain that failed makes the launcher exit `EXIT_CHAIN_FAILED` once every chain has
ended. The `smoke` stage runs one chain of every arm on the first screen month, one epoch per step,
under `--smoke-dir`, and forecasts the held-out rows only.

Usage:

```bash
python e00802_launch.py A --workers 1 --gpu-share-gb 6
python e00802_launch.py smoke --smoke --workers 1 --gpu-share-gb 6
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
from typing import Final, Literal

from e00799_launch import (
    CUDA_CONTEXT_GB,
    ESTIMATE_OVERRUN_FACTOR,
    MAX_OTHER_GPU_PROCESSES,
    MAX_WORKERS,
    POLL_SECONDS,
    SECONDS_PER_HOUR,
    SINGLE_THREAD_ENVIRONMENT,
    SMOKE_MAX_EPOCHS,
    STOP_SIGNALS,
    LauncherStopped,
    Running,
    _raise_stopped,
    append_log,
    chain_memory_gb,
    failures_since,
    gpu_is_busy,
    gpu_processes,
    launcher_exit_code,
    logged_gpu_hours,
    stop_workers,
    worker_preexec,
)
from e00799_settings import Job, RunSettings, Stage, StageType
from e00802_gate import (
    CODE_DIR,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    chain_dir,
    chain_finished,
    check_months,
    code_fingerprint,
    gate_or_smoke,
    remove_stale_staging,
    write_atomic,
)
from e00802_paths import pythonpath
from e00802_settings import (
    ARMS_802,
    PART_STOP_LINE_GPU_HOURS,
    SETTINGS_BY_NAME,
    STAGES,
    plan_jobs,
)

__all__ = ["MAX_OTHER_GPU_PROCESSES", "gpu_is_busy"]

LaunchPhaseType = Literal["A", "B", "smoke"]
LAUNCH_PHASES: Final[tuple[LaunchPhaseType, ...]] = ("A", "B", "smoke")
LOOKAHEAD_REPORTS: Final[tuple[str, ...]] = ("pv_live",)
"""The look-ahead reports (`lookahead/<name>.json`) that a real stage needs, each clean."""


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

    The stage's own line counts the stage's hours; the part's line counts every stage's hours.

    Args:
        log_path: The time log.
        phase: The launcher phase.
        extra_hours: GPU-process-hours of chains that are running and not yet logged.

    Returns:
        A message naming the line, or None.
    """
    stage = stage_of(phase=phase)
    part = logged_gpu_hours(log_path=log_path) + extra_hours
    if part >= PART_STOP_LINE_GPU_HOURS:
        return (
            f"{part:.2f} GPU-process-hours reach the part's stop line of {PART_STOP_LINE_GPU_HOURS}"
        )
    if stage is not None:
        own = logged_gpu_hours(log_path=log_path, phase=phase) + extra_hours
        if own >= stage.stop_line_gpu_hours:
            line = stage.stop_line_gpu_hours
            return f"{own:.2f} GPU-process-hours reach stage {phase}'s stop line of {line}"
    return None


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
        return [Job(phase="A", arm=arm.name, month=month, seed=0) for arm in ARMS_802]
    planned: StageType = phase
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
            return f"{path} is missing; run e00802_lookahead.py first"
        report = json.loads(path.read_text())
        if report.get("violations") or report.get("violation"):
            return f"{path} records a look-ahead violation"
        if report.get("code_fingerprint") != code_fingerprint():
            return f"{path} was written under other code than the code now; rerun the check"
    return None


def refuse_phase(*, root: Path, phase: LaunchPhaseType, smoke: bool = False) -> str | None:
    """Return why a phase may not start yet, or None.

    Args:
        root: The output folder.
        phase: The phase.
        smoke: Whether this is a smoke run, which needs no look-ahead report.

    Returns:
        The reason, or None when the phase may start.
    """
    stage = stage_of(phase=phase)
    if stage is not None and not stage.ready:
        return f"stage {phase} is not ready: {stage.starts_when}"
    problem = lookahead_problem(root=root) if phase in {"A", "B"} and not smoke else None
    if problem is not None:
        return problem
    if phase == "B":
        screen = root / "scores" / "screen.json"
        if not screen.exists():
            return f"{screen} is missing; score the screen first"
        decision = json.loads(screen.read_text())
        if decision.get("code_fingerprint") != code_fingerprint():
            return f"{screen} was scored under other code than the code now; score the screen again"
        if not decision.get("advance", False):
            return f"{screen} says K1 does not advance"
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
        str(CODE_DIR / "e00802_chain.py"),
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
        if not chain_finished(
            folder=chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed)
        )
    ]
    queue_at_start = list(queue)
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
    unfinished = [
        job
        for job in jobs
        if not chain_finished(
            folder=chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed)
        )
    ]
    if phase == "B" and not unfinished and not args.smoke:
        write_atomic(
            path=root / "scores" / "stage_b_done.json",
            text=json.dumps({"chains": len(jobs), "finished_utc": ended.isoformat()}),
        )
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
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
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
