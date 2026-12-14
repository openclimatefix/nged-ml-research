"""Experiment 804: run a stage's chains one at a time, log their times, and hold the stop lines.

The launcher plans a stage's chains (`e00804_settings.plan_jobs`), skips every chain that finished
under the current code, and runs the rest as separate `e00804_chain.py` processes, one at a time.
Every real stage starts only if the three review markers, the pins, and the tables hash hold
(`e00804_gate.require_markers`). Four further refusals come before any chain starts:

- another process holds the GPU (`e00799_launch.gpu_is_busy`): exit `EXIT_GPU_BUSY`;
- stage `R` lacks `scores/reference_source.json` naming `804`, or stage `S2` or `C` lacks
  `scores/screen.json` (or stage `C` lacks arms to confirm, or the combined arm's screen is not
  scored): exit
  `EXIT_PHASE_REFUSED`;
- the stage's logged GPU-process-hours reach its stop line, or the sweep's reach theirs: exit
  `EXIT_STOP_LINE`;
- the first chain of the stage measured more than `ESTIMATE_OVERRUN_FACTOR` times the plan's
  estimate per chain: exit `EXIT_STOP_LINE`.

Every finished chain appends a line to `logs/time_log.jsonl` (stage, arm, month, seed, device,
start, end, seconds, exit code, and the exception message of a failed chain). A failed chain makes
the launcher exit `EXIT_CHAIN_FAILED` once the stage ends. The `smoke` phase runs one epoch of every
arm on the first screen month under `--smoke-dir` and forecasts the held-out rows only.

Usage:

```bash
python e00804_launch.py S1 --gpu-share-gb 6
python e00804_launch.py smoke --smoke --gpu-share-gb 6
```
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from e00799_launch import (
    CUDA_CONTEXT_GB,
    SINGLE_THREAD_ENVIRONMENT,
    gpu_is_busy,
    gpu_processes,
    worker_preexec,
)
from e00804_gate import (
    CODE_DIR,
    EXIT_CHAIN_FAILED,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    SMOKE_DIR,
    chain_dir,
    chain_finished,
    gate_or_smoke,
    reference_source,
)
from e00804_paths import pythonpath
from e00804_settings import (
    ESTIMATE_OVERRUN_FACTOR,
    ONE_CHANGE_ARMS,
    SCREEN_MONTHS,
    STAGE_BY_NAME,
    SWEEP_STOP_LINE_GPU_HOURS,
    Job,
    SweepArm,
    arm_by_name,
    arm_fingerprint,
    plan_jobs,
)

SECONDS_PER_HOUR: Final[float] = 3600.0
SMOKE_MAX_EPOCHS: Final[int] = 1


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


def screen_record(*, root: Path) -> dict | None:
    """Return `scores/screen.json`, which `e00804_report.py screen` writes, or None."""
    path = root / "scores" / "screen.json"
    return json.loads(path.read_text()) if path.exists() else None


def combined_arm(*, root: Path) -> SweepArm | None:
    """Return the combined arm from `scores/combined_arm.json`, or None."""
    path = root / "scores" / "combined_arm.json"
    return SweepArm(**json.loads(path.read_text())) if path.exists() else None


def refuse_phase(*, root: Path, phase: str) -> str | None:  # noqa: PLR0911
    """Return why a stage cannot start, or None.

    Args:
        root: The output folder.
        phase: The stage.

    Returns:
        The reason, or None.
    """
    if phase in ("S1", "smoke", "repro"):
        return None
    if phase == "R":
        if reference_source(root=root) != "804":
            return (
                "stage R refits K1-Ns only after scores/reference_source.json names `804`, "
                "because experiment 802's chains never arrived"
            )
        return None
    record = screen_record(root=root)
    if record is None:
        return f"stage {phase} needs {root / 'scores' / 'screen.json'}, which is missing"
    if phase == "C" and record.get("combined") and not record.get("combined_row"):
        return "the combined arm's screen is not scored yet: run stage S2, then score the screen"
    if phase == "S2" and not record.get("combined"):
        return "the screen kept no arms of 2 or more axes, so there is no combined arm to run"
    if phase == "C" and not record.get("confirm"):
        return "the screen advanced no arm, so there is nothing to confirm"
    return None


def jobs_of(*, root: Path, phase: str) -> list[Job]:
    """Return the chains of a phase (`smoke` is one chain of every one-change arm).

    Args:
        root: The output folder.
        phase: `S1`, `S2`, `C`, `repro`, `R`, or `smoke`.

    Returns:
        The jobs.
    """
    if phase == "smoke":
        return [
            Job(phase="S1", arm=arm.name, month=SCREEN_MONTHS[0], seed=0) for arm in ONE_CHANGE_ARMS
        ]
    record = screen_record(root=root) or {}
    return plan_jobs(phase=phase, confirm_arms=tuple(record.get("confirm", ())))


def chain_command(
    *, job: Job, device: str, memory_gb: float, smoke: bool, smoke_dir: Path, root: Path
) -> list[str]:
    """Return the command line of one chain."""
    command = [
        sys.executable,
        str(CODE_DIR / "e00804_chain.py"),
        f"--arm={job.arm}",
        f"--month={job.month}",
        f"--seed={job.seed}",
        f"--device={device}",
        f"--gpu-memory-gb={memory_gb}",
    ]
    if job.arm == "combined":
        command.append(f"--combined-json={root / 'scores' / 'combined_arm.json'}")
    if smoke:
        command += ["--smoke", f"--smoke-dir={smoke_dir}", f"--max-epochs={SMOKE_MAX_EPOCHS}"]
    return command


def stop_reason(*, log_path: Path, phase: str, extra_hours: float = 0.0) -> str | None:
    """Return the stop line that is reached, or None."""
    stage = STAGE_BY_NAME.get(phase if phase != "smoke" else "S1")
    if stage and logged_gpu_hours(log_path=log_path, phase=phase) + extra_hours >= (
        stage.stop_line_gpu_hours
    ):
        return f"stage {phase} reached its stop line of {stage.stop_line_gpu_hours} GPU-hours"
    if logged_gpu_hours(log_path=log_path) + extra_hours >= SWEEP_STOP_LINE_GPU_HOURS:
        return f"the sweep reached its stop line of {SWEEP_STOP_LINE_GPU_HOURS} GPU-hours"
    return None


def append_log(*, log_path: Path, job: Job, device: str, start: datetime, end: datetime,
               code: int, message: str | None) -> None:  # fmt: skip
    """Append one line to the time log."""
    entry = {
        "phase": job.phase,
        "arm": job.arm,
        "month": job.month,
        "seed": job.seed,
        "device": device,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "seconds": (end - start).total_seconds(),
        "exit_code": code,
        "failure": message,
    }
    with log_path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def main() -> None:  # noqa: PLR0915
    """Run the phase and exit with the launcher's code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["S1", "S2", "C", "repro", "R", "smoke"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    parser.add_argument("--gpu-share-gb", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "smoke" and not args.smoke:
        print("Refused: the smoke phase needs --smoke.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    reason = refuse_phase(root=root, phase=args.phase)
    if reason:
        print(f"Refused: {reason}", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda") and gpu_is_busy(processes=gpu_processes()):
        print("Refused: another process holds the GPU.", file=sys.stderr)
        sys.exit(EXIT_GPU_BUSY)
    log_path = root / "logs" / "time_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    combined = combined_arm(root=root)
    jobs = [
        job
        for job in jobs_of(root=root, phase=args.phase)
        if not chain_finished(
            folder=chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed),
            arm_sha=arm_fingerprint(arm=arm_by_name(name=job.arm, combined=combined)),
        )
    ]
    stage = STAGE_BY_NAME.get("S1" if args.phase == "smoke" else args.phase)
    memory_gb = args.gpu_share_gb - CUDA_CONTEXT_GB
    env = {**os.environ, **SINGLE_THREAD_ENVIRONMENT, "PYTHONPATH": pythonpath()}
    print(f"Phase {args.phase}: {len(jobs)} unfinished chains.", flush=True)
    failed, stopped = 0, False
    started = datetime.now(tz=UTC)
    for number, job in enumerate(jobs):
        if args.device.startswith("cuda") and gpu_is_busy(processes=gpu_processes()):
            print("Stop: another process holds the GPU.", flush=True)
            sys.exit(EXIT_GPU_BUSY)
        stop = None if args.smoke else stop_reason(log_path=log_path, phase=args.phase)
        if stop:
            print(f"Stop: {stop}", flush=True)
            stopped = True
            break
        start = datetime.now(tz=UTC)
        process = subprocess.run(
            chain_command(
                job=job,
                device=args.device,
                memory_gb=memory_gb,
                smoke=args.smoke,
                smoke_dir=args.smoke_dir,
                root=root,
            ),
            env=env,
            preexec_fn=worker_preexec,
            check=False,
        )
        end = datetime.now(tz=UTC)
        message = None
        if process.returncode:
            failure = chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed).with_name(
                f"s{job.seed}.failure.json"
            )
            message = json.loads(failure.read_text())["message"] if failure.exists() else "killed"
            failed += 1
        append_log(
            log_path=log_path, job=job, device=args.device, start=start, end=end,
            code=process.returncode, message=message,
        )  # fmt: skip
        if number == 0 and stage and not args.smoke and not process.returncode:
            hours = (end - start).total_seconds() / SECONDS_PER_HOUR
            per_chain = stage.estimate_gpu_hours / stage.chains
            if hours > ESTIMATE_OVERRUN_FACTOR * per_chain:
                print(f"Stop: the first chain took {hours:.3f} h against {per_chain:.3f}.")
                stopped = True
                break
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs" / f"stage_{args.phase}.json").write_text(
        json.dumps(
            {
                "stage": args.phase,
                "device": args.device,
                "start": started.isoformat(),
                "end": datetime.now(tz=UTC).isoformat(),
                "failed": failed,
                "stopped": stopped,
                "gpu_process_hours_logged": logged_gpu_hours(log_path=log_path),
                "wall_seconds": time.time() - started.timestamp(),
            },
            indent=1,
        )
    )
    sys.exit(EXIT_CHAIN_FAILED if failed else (EXIT_STOP_LINE if stopped else 0))


if __name__ == "__main__":
    main()
