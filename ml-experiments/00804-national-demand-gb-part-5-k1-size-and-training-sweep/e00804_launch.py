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
- the first chain of an arm in the stage measured more than `ESTIMATE_OVERRUN_FACTOR` times the
  plan's estimate per chain: exit `EXIT_STOP_LINE`.

Every finished chain appends a line to `logs/time_log.jsonl` (stage, arm, month, seed, device,
start, end, seconds, exit code, and the exception message of a failed chain). A failed chain makes
the launcher exit `EXIT_CHAIN_FAILED` once the stage ends. The `smoke` phase runs one epoch of every
arm on the reproduction month (2025-07) under `--smoke-dir` and forecasts the held-out rows only.

Usage:

```bash
python e00804_launch.py S1 --gpu-share-gb 6
python e00804_launch.py smoke --smoke --gpu-share-gb 6
```
"""

import argparse
import hashlib
import json
import os
import signal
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
    lookahead_problem,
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
    rows_root,
)
from e00804_paths import REPO_ROOT, pythonpath
from e00804_settings import (
    ESTIMATE_OVERRUN_FACTOR,
    ONE_CHANGE_ARMS,
    REPRO_MONTH,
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
ALLOWED_CORES: Final[frozenset[int]] = frozenset(range(26, 32))
"""The cores the brief gives this experiment."""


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


def gpu_busy() -> bool:
    """Return whether another process holds the GPU, treating an `nvidia-smi` failure as busy."""
    try:
        return gpu_is_busy(processes=gpu_processes())
    except RuntimeError as error:
        print(f"Treating the GPU as busy: {error}", file=sys.stderr)
        return True


def cores_problem() -> str | None:
    """Return why the process's CPU affinity is outside the brief's cores, or None."""
    cores = set(os.sched_getaffinity(0))
    if cores <= ALLOWED_CORES:
        return None
    return f"the launcher may run on cores {sorted(cores)}, outside {sorted(ALLOWED_CORES)}"


def record_inputs(*, root: Path, phase: str) -> str | None:
    """Pin the stage's inputs on first launch and return why a later launch differs, or None.

    Stage `C` records the sha256 of `scores/screen.json` and `scores/combined_arm.json`; every real
    stage records the git commits of this repository and of `src/studies`, and the sha256 of
    `pyproject.toml` and `uv.lock`, which pin the production packages.

    Args:
        root: The output folder.
        phase: The stage.

    Returns:
        The reason a recorded input has changed, or None.
    """

    def sha(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=REPO_ROOT
        ).stdout.strip()

    inputs: dict[str, str | None] = {
        "repository_head": git("rev-parse", "HEAD"),
        "src_studies_last_commit": git("log", "-1", "--format=%H", "--", "src/studies"),
        "pyproject_sha256": sha(REPO_ROOT / "pyproject.toml"),
        "uv_lock_sha256": sha(REPO_ROOT / "uv.lock"),
    }
    if phase == "C":
        inputs["screen_json_sha256"] = sha(root / "scores" / "screen.json")
        inputs["combined_arm_json_sha256"] = sha(root / "scores" / "combined_arm.json")
    path = root / "logs" / f"inputs_{phase}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        before = json.loads(path.read_text())
        changed = sorted(
            key
            for key in before
            if key in inputs and before[key] != inputs[key] and key.endswith("json_sha256")
        )
        path.with_name(f"inputs_{phase}_latest.json").write_text(json.dumps(inputs, indent=1))
        return (
            f"inputs of stage {phase} changed since the first launch: {changed}"
            if changed
            else None
        )
    path.write_text(json.dumps(inputs, indent=1))
    return None


def newest_write(*, root: Path, job: Job) -> datetime | None:
    """Return the newest file time under the chain's staging folders, or None if there is none.

    A chain that is killed leaves its staging folder (`.s<seed>.<pid>.tmp`) behind, and the
    newest file time in it bounds how long the chain ran.
    """
    folder = chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed).parent
    times = [
        path.stat().st_mtime
        for staging in folder.glob(f".s{job.seed}.*.tmp")
        for path in (staging, *staging.rglob("*"))
    ]
    return datetime.fromtimestamp(max(times), tz=UTC) if times else None


def log_killed_chain(*, root: Path, log_path: Path) -> None:
    """Add a time-log line for a chain that a killed launcher left running, if there is one.

    The line ends at the newest file time in the chain's staging folder, or at the chain's start
    (zero seconds) if the chain wrote nothing, so a relaunch long after the kill adds no hours. The
    seconds are then a lower bound, and the message says so. A marker whose launcher is still alive
    is left alone.

    Args:
        root: The output folder.
        log_path: The time log.
    """
    marker = root / "logs" / "running.json"
    if not marker.exists():
        return
    job = json.loads(marker.read_text())
    if job.get("launcher_pid") and job["launcher_pid"] != os.getpid():
        try:
            os.kill(job["launcher_pid"], 0)
        except OSError:
            pass
        else:
            return
    start = datetime.fromisoformat(job["start"])
    entry = Job(phase=job["phase"], arm=job["arm"], month=job["month"], seed=job["seed"])
    written = newest_write(root=root, job=entry)
    end = min(datetime.now(tz=UTC), max(start, written)) if written else start
    append_log(
        log_path=log_path,
        job=entry,
        device=job["device"],
        start=start,
        end=end,
        code=-9,
        message="the launcher was killed during this chain; the seconds are a lower bound",
    )
    marker.unlink()


class Interrupted(Exception):
    """Raised in the launcher by SIGTERM or SIGINT, so the running chain is logged at kill time."""


def _raise_interrupted(signum: int, frame: object) -> None:
    del frame
    msg = f"signal {signum}"
    raise Interrupted(msg)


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
    if phase in ("smoke", "repro"):
        return None
    if phase == "S1":
        path = root / "scores" / "repro.json"
        if not path.exists() or not json.loads(path.read_text()).get("passed"):
            return f"stage S1 needs {path} to record a passed reproduction check: run `repro`"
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
        return [Job(phase="S1", arm=arm.name, month=REPRO_MONTH, seed=0) for arm in ONE_CHANGE_ARMS]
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


def main() -> None:  # noqa: PLR0912, PLR0915
    """Run the phase and exit with the launcher's code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["S1", "S2", "C", "repro", "R", "smoke"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    parser.add_argument("--gpu-share-gb", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _raise_interrupted)
    signal.signal(signal.SIGINT, _raise_interrupted)
    if args.phase == "smoke" and not args.smoke:
        print("Refused: the smoke phase needs --smoke.", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    reason = refuse_phase(root=root, phase=args.phase)
    if reason:
        print(f"Refused: {reason}", file=sys.stderr)
        sys.exit(EXIT_PHASE_REFUSED)
    if not args.smoke:
        problem = cores_problem() or lookahead_problem(root=rows_root())
        if problem:
            print(f"Refused: {problem}", file=sys.stderr)
            sys.exit(EXIT_PHASE_REFUSED)
    if args.device.startswith("cuda") and gpu_busy():
        print("Refused: another process holds the GPU.", file=sys.stderr)
        sys.exit(EXIT_GPU_BUSY)
    log_path = root / "logs" / "time_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_killed_chain(root=root, log_path=log_path)
    if not args.smoke:
        problem = record_inputs(root=root, phase=args.phase)
        if problem:
            print(f"Refused: {problem}", file=sys.stderr)
            sys.exit(EXIT_PHASE_REFUSED)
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
    timed_arms: set[str] = set()
    started = datetime.now(tz=UTC)
    for job in jobs:
        if args.device.startswith("cuda") and gpu_busy():
            print("Stop: another process holds the GPU.", flush=True)
            sys.exit(EXIT_GPU_BUSY)
        stop = None if args.smoke else stop_reason(log_path=log_path, phase=args.phase)
        if stop:
            print(f"Stop: {stop}", flush=True)
            stopped = True
            break
        start = datetime.now(tz=UTC)
        (root / "logs" / "running.json").write_text(
            json.dumps(
                {
                    "phase": job.phase,
                    "arm": job.arm,
                    "month": job.month,
                    "seed": job.seed,
                    "device": args.device,
                    "start": start.isoformat(),
                    "launcher_pid": os.getpid(),
                }
            )
        )
        child = subprocess.Popen(
            chain_command(
                job=job,
                device=args.device,
                memory_gb=memory_gb,
                smoke=args.smoke,
                smoke_dir=args.smoke_dir,
                root=root,
            ),
            env=env,
            preexec_fn=worker_preexec,  # noqa: PLW1509 - as in 799
        )
        try:
            returncode = child.wait()
        except Interrupted:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            append_log(
                log_path=log_path, job=job, device=args.device, start=start,
                end=datetime.now(tz=UTC), code=-15,
                message="the launcher was stopped by a signal during this chain",
            )  # fmt: skip
            (root / "logs" / "running.json").unlink(missing_ok=True)
            print("Stopped by a signal; the running chain was logged.", flush=True)
            sys.exit(EXIT_CHAIN_FAILED)
        end = datetime.now(tz=UTC)
        (root / "logs" / "running.json").unlink(missing_ok=True)
        message = None
        if returncode:
            failure = chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed).with_name(
                f"s{job.seed}.failure.json"
            )
            message = json.loads(failure.read_text())["message"] if failure.exists() else "killed"
            failed += 1
        append_log(
            log_path=log_path, job=job, device=args.device, start=start, end=end,
            code=returncode, message=message,
        )  # fmt: skip
        if job.arm not in timed_arms and stage and not args.smoke and not returncode:
            timed_arms.add(job.arm)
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
