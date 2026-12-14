r"""Experiment 803: the launcher. One GPU process runs the pairs of a stage, one after another.

Stages: `S` (the screen: 4 months, 3 seeds, every arm) and `F` (the full run: the other 37
development months, 3 seeds, the four main arms). The launcher

- refuses a real run without the three review markers (`e00803_gate`);
- refuses stage `F` unless `scores/screen.json` says the futility gate advanced, and the manager's
  approval file `approvals/full.json` exists (the hold on experiment 799's pre-training verdict);
- refuses when another process holds the GPU (`EXIT_GPU_BUSY`), and checks again before each pair;
- stops at a pair boundary when a stop line of GPU-process-hours is reached (`EXIT_STOP_LINE`):
  4 for the screen, 15 for the full run (12 for stage 1 and 3 for the fine-tunes, which one pair
  does not separate), and 20 in all;
- starts each pair as a child process with one BLAS thread, and appends one line per pair to
  `logs/phases.jsonl`: the device, the start and end times, the pair's GPU seconds, and the exit
  code.

Experiment 799's look-ahead reports (`lookahead/09utc.json`, `lookahead/training_targets.json`
under its data folder) must exist and record no violation, because 803 reads 799's tables.

```bash
systemd-run --user --scope -p MemoryMax=12G taskset -c 26-31 \\
    .venv/bin/python ml-experiments/00803-*/e00803_launch.py --stage S --device cuda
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
from typing import Final, Literal

from e00799_launch import gpu_is_busy, gpu_processes
from e00803_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    add_common_arguments,
    gate_or_smoke,
    pair_dir,
    pair_finished,
    write_atomic,
)
from e00803_paths import CODE_DIR, pythonpath
from e00803_settings import (
    INPUT_ROOT_SLUG,
    STOP_LINE_FULL_H3_GPU_HOURS,
    STOP_LINE_FULL_STAGE1_GPU_HOURS,
    STOP_LINE_SCREEN_GPU_HOURS,
    STOP_LINE_TOTAL_GPU_HOURS,
    Job,
    arms_of,
    plan_jobs,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SINGLE_THREAD_ENVIRONMENT: Final[dict[str, str]] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
STAGE_STOP_LINES: Final[dict[str, float]] = {
    "S": STOP_LINE_SCREEN_GPU_HOURS,
    "F": STOP_LINE_FULL_STAGE1_GPU_HOURS + STOP_LINE_FULL_H3_GPU_HOURS,
}
LOOKAHEAD_REPORTS: Final[tuple[str, ...]] = ("09utc", "training_targets")
"""Experiment 799's look-ahead reports that 803 needs, each clean."""


def logged_gpu_hours(*, log_path: Path, stage: str | None = None) -> float:
    """Return the GPU-process-hours the log records, for one stage or for all."""
    if not log_path.exists():
        return 0.0
    seconds = 0.0
    for line in log_path.read_text().splitlines():
        record = json.loads(line)
        if record.get("exit_code") == 0 and (stage is None or record["stage"] == stage):
            seconds += record["gpu_seconds"] if record["device"].startswith("cuda") else 0.0
    return seconds / 3600


def stop_line_reached(*, log_path: Path, stage: str) -> str | None:
    """Return which stop line the log has reached, or None."""
    if logged_gpu_hours(log_path=log_path, stage=stage) >= STAGE_STOP_LINES[stage]:
        return f"stage {stage} reached its stop line of {STAGE_STOP_LINES[stage]} GPU-process-hours"
    if logged_gpu_hours(log_path=log_path) >= STOP_LINE_TOTAL_GPU_HOURS:
        return f"the experiment reached its {STOP_LINE_TOTAL_GPU_HOURS} GPU-process-hours"
    return None


def lookahead_problem() -> str | None:
    """Return why experiment 799's look-ahead reports do not clear the run, or None."""
    root = ML_EXPERIMENTS_DATA_DIR / INPUT_ROOT_SLUG
    for name in LOOKAHEAD_REPORTS:
        path = root / "lookahead" / f"{name}.json"
        if not path.exists():
            return f"{path} is missing"
        report = json.loads(path.read_text())
        if report.get("violations") or report.get("violation"):
            return f"{path} records a look-ahead violation"
    return None


def refuse_stage(*, root: Path, stage: str, smoke: bool) -> str | None:
    """Return why a stage may not start, or None."""
    if smoke:
        return None
    problem = lookahead_problem()
    if problem:
        return problem
    if stage == "F":
        screen = root / "scores" / "screen.json"
        if not screen.exists() or not json.loads(screen.read_text()).get("advance"):
            return "the screen has not advanced (scores/screen.json)"
        if not (root / "approvals" / "full.json").exists():
            return "the manager's approval file approvals/full.json is missing"
    return None


def pair_command(
    *,
    job: Job,
    device: str,
    gpu_memory_gb: float,
    smoke: bool,
    smoke_dir: Path,
    max_epochs: int | None,
    limit_days: int | None,
) -> list[str]:
    """Return the command line of one pair."""
    command = [
        sys.executable,
        str(CODE_DIR / "e00803_chain.py"),
        "--month",
        job.month,
        "--seed",
        str(job.seed),
        "--arms",
        ",".join(arms_of(stage=job.stage)),
        "--device",
        device,
        "--gpu-memory-gb",
        str(gpu_memory_gb),
    ]
    if smoke:
        command += ["--smoke", "--smoke-dir", str(smoke_dir)]
    if max_epochs is not None:
        command += ["--max-epochs", str(max_epochs)]
    if limit_days is not None:
        command += ["--limit-days", str(limit_days)]
    return command


def run_stage(
    *,
    root: Path,
    stage: Literal["S", "F"],
    device: str,
    gpu_memory_gb: float,
    smoke: bool,
    smoke_dir: Path,
    max_epochs: int | None,
    limit_days: int | None,
    limit: int | None,
) -> int:
    """Run the pairs of a stage and return the exit code."""
    jobs = plan_jobs(stage=stage)
    if limit is not None:
        jobs = jobs[:limit]
    log_path = root / "logs" / "phases.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for job in jobs:
        if pair_finished(folder=pair_dir(root=root, month=job.month, seed=job.seed)):
            continue
        if not smoke:
            reason = stop_line_reached(log_path=log_path, stage=stage)
            if reason:
                print(f"Stopped at a pair boundary: {reason}.", flush=True)
                return EXIT_STOP_LINE
        if device.startswith("cuda") and gpu_is_busy(processes=gpu_processes()):
            print("Refused: another process holds the GPU.", file=sys.stderr, flush=True)
            return EXIT_GPU_BUSY
        start = datetime.now(UTC)
        tick = time.monotonic()
        env = os.environ | SINGLE_THREAD_ENVIRONMENT | {"PYTHONPATH": pythonpath()}
        done = subprocess.run(
            pair_command(
                job=job,
                device=device,
                gpu_memory_gb=gpu_memory_gb,
                smoke=smoke,
                smoke_dir=smoke_dir,
                max_epochs=max_epochs,
                limit_days=limit_days,
            ),
            env=env,
            check=False,
        )
        summary = pair_dir(root=root, month=job.month, seed=job.seed) / "summary.json"
        gpu_seconds = (
            json.loads(summary.read_text()).get("gpu_seconds", 0.0)
            if done.returncode == 0 and summary.exists()
            else 0.0
        )
        record = {
            "stage": stage,
            "month": job.month,
            "seed": job.seed,
            "device": device,
            "start": start.isoformat(),
            "end": datetime.now(UTC).isoformat(),
            "seconds": time.monotonic() - tick,
            "gpu_seconds": gpu_seconds,
            "exit_code": done.returncode,
        }
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if done.returncode != 0:
            failed += 1
            print(f"Pair {job.month} s{job.seed} exited {done.returncode}.", flush=True)
    return EXIT_CHAIN_FAILED if failed else 0


def main() -> None:
    """Run a stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["S", "F"], required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory-gb", type=float, default=3.0)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--limit-days", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="run only the first N pairs")
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    reason = refuse_stage(root=root, stage=args.stage, smoke=args.smoke)
    if reason:
        print(f"Refused: {reason}", file=sys.stderr, flush=True)
        sys.exit(EXIT_GATE if "marker" in reason else EXIT_PHASE_REFUSED)
    code = run_stage(
        root=root,
        stage=args.stage,
        device=args.device,
        gpu_memory_gb=args.gpu_memory_gb,
        smoke=args.smoke,
        smoke_dir=args.smoke_dir,
        max_epochs=args.max_epochs,
        limit_days=args.limit_days,
        limit=args.limit,
    )
    write_atomic(path=root / "logs" / f"stage_{args.stage}_exit.txt", text=f"{code}\n")
    sys.exit(code)


if __name__ == "__main__":
    main()
