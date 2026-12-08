# ruff: noqa: E501, PLR0912, PLR0915
"""Experiment 752: run the phases behind review markers, with a GPU-hours stop.

README. This script runs the phases of experiment 752 by calling `e00752_run.sh` (the GPU jobs) and
the CPU scripts `e00752_synthetic.py`, `e00752_leakage.py`, `e00752_score.py`, and
`e00752_figures.py`. It follows experiment 735 part 2's `e00735b_phases.py`. It needs no PYTHONPATH
itself, because the shell driver and the child commands source `ml-experiments/00524*/env.sh`; set
`DATA_PATH_INTERNAL`.

A phase starts only when the file `<root>/review_markers/<phase>` exists, so that a reviewer has signed
off on the code first (the manager or the reviewer creates the marker; this script never does). The
phases, in order:

- `features` (CPU): the synthetic known-answer checks (`e00752_synthetic.py`) and the leakage test
  (`e00752_leakage.py`); no fit;
- `smoke` (GPU): every arm at one refit month (2026-01), seed 0, one epoch per stage (`pretrain`,
  `step2`, `fit`), then `valpred`, a forecast of the stage-3 validation rows only, scored by
  `e00752_score.py --smoke`, which exits non-zero when an arm has no forecast file or a feature
  check fails; output goes to `.claude/scratch/e752_smoke/`, never to the experiment's data folder;
- `gate` (GPU): arm R1 at 2026-02 on experiment 677's own 730-day window and inputs, seed 0, written
  to `<root>/gate`, compared with experiment 704's stored `drop` forecast by `e00752_score.py
  --gate` (tolerance 1e-5). The long-window arms skip this gate by design: they cannot be replayed;
- `fit` (GPU): the 162 fits of the 8 primary refit months, one job at a time, month by month;
- `replicate` (GPU): the 36 fits of the replicate refit months 2024-12 to 2025-03 (descriptive);
- `score` (CPU): `e00752_score.py --stage all`;
- `figures` (CPU): `e00752_figures.py`.

Every job's stage times go to `<root>/logs/phase_times.csv` (arm, month, phase, device, start, end).
Before each GPU job this script sums the device-`cuda` rows of that file, of the gate's file, and of
the smoke file into GPU-process-hours, prints the running total, and refuses to start a job when the
total reaches the stop line (`STOP_HOURS`, 13.0 hours: the plan's estimate of 12.0 hours plus 8%) or
when the total plus the mean job time would pass it. A failed job writes a record with the exception
message and the traceback to `<root>/failures/` and ends the chain with exit code 20. The stop line
ends the chain with exit code 21, a failed replay gate with 22, a busy GPU with 75 (nothing failed:
run the same command again later), and a missing marker or a bad argument with 2. The full list is
at the top of `e00752_run.sh`.

Usage: python e00752_phases.py PHASE [--arms R1 TH ...] [--months 2025-11 ...] [--dry-run]
[--accept-over-budget]. Environment: `CORES` (default 24,25), `CAP` (memory cap per process, default
16G; the GPU memory of each process is capped at 12 GB by `E00752_GPU_CAP_GB`), `R752` (the data
folder, which must contain 00752).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

HERE: Final = Path(__file__).resolve().parent
REPO: Final = HERE.parents[1]
sys.path.insert(0, str(HERE))
import e00752_arms as arms_table  # noqa: E402

NAME: Final = "00752-temperature-history-features-for-primary-demand-in-cold-snaps"
ARMS: Final = ("R1", "TH", "THP")
PHASES: Final = ("features", "smoke", "gate", "fit", "replicate", "score", "figures")
STOP_HOURS: Final = min(
    float(os.environ.get("STOP_HOURS", "16.0")), 16.0
)  # raised from 13.0 on 2026-12-04, manager
"""The line, in GPU-process-hours, past which the runner stops and asks.

13.0 is the plan's estimate of 12.0 hours (198 fits, the replay fit, and the smoke test) plus 8%. The
environment variable `STOP_HOURS` may lower the line and cannot raise it above 16.0.
"""
PLANNED_MINUTES_PER_FIT: Final = 3.5
"""The plan's estimate of the minutes one fit takes (stages 1, 2, and 3 and the prediction pass), used until a job has been measured."""
EXIT_FAILED: Final = 20
EXIT_STOP: Final = 21
EXIT_USAGE: Final = 2
EXIT_GATE_FAILED: Final = 22
EXIT_BUSY: Final = 75
"""All exit codes are listed at the top of `e00752_run.sh`."""
SMOKE_ROOT: Final = REPO / ".claude" / "scratch" / "e752_smoke" / "00752-smoke"
JOB_STAGES: Final = ("pretrain", "step2", "fit", "pfit")
SMOKE_STAGES: Final = ("pretrain", "step2", "fit", "valpred")
"""The smoke test trains (stages 1 to 3) and then forecasts the stage-3 validation rows (`valpred`); it never runs the prediction pass."""


def seeds_of(*, month: str) -> list[str]:
    """Return the seeds of a refit month as strings."""
    return [str(s) for s in arms_table.seeds_for(month=month)]


def root_folder() -> Path:
    """Return experiment 752's data folder and refuse any other."""
    data = os.environ.get("DATA_PATH_INTERNAL")
    assert data, "set DATA_PATH_INTERNAL to the private data folder"
    root = Path(os.environ.get("R752", Path(data) / "ml-experiments" / NAME))
    assert "00752" in str(root), root
    assert "00677" not in str(root), root
    return root


def gpu_hours(*, csv_paths: list[Path]) -> float:
    """Return the GPU-process-hours in the time logs: the sum of end minus start over rows with device cuda."""
    total = 0.0
    for path in csv_paths:
        if not path.exists():
            continue
        with path.open() as handle:
            for row in csv.DictReader(handle):
                if row["device"] != "cuda":
                    continue
                start = datetime.fromisoformat(row["start_utc"])
                end = datetime.fromisoformat(row["end_utc"])
                total += (end - start).total_seconds() / 3600.0  # ty: ignore[unsupported-operator]
    return total


def job_minutes(*, path: Path, arm: str, month: str) -> float:
    """Return the minutes that the stages of one arm-month took, from the time log."""
    total = 0.0
    if not path.exists():
        return total
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if row["arm"] == arm and row["month"] == month and row["phase"] in JOB_STAGES:
                start = datetime.fromisoformat(row["start_utc"])
                end = datetime.fromisoformat(row["end_utc"])
                total += (end - start).total_seconds() / 60.0  # ty: ignore[unsupported-operator]
    return total


def log_cpu_phase(*, root: Path, phase: str, start: datetime, end: datetime) -> None:
    """Append one device-`cpu` row to the time log."""
    path = root / "logs" / "phase_times.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a") as handle:
        if new:
            handle.write("arm,month,phase,device,start_utc,end_utc\n")
        handle.write(f"-,-,{phase},cpu,{start:%Y-%m-%dT%H:%M:%SZ},{end:%Y-%m-%dT%H:%M:%SZ}\n")


def failure_record(*, root: Path, arm: str, month: str, stage: str, code: int) -> Path:
    """Write the exception message and traceback of a failed stage to `<root>/failures/` and return its path."""
    log = root / "logs" / f"{month}_{arm}_{stage}.log"
    smoke_log = SMOKE_ROOT / "logs" / f"smoke_{month}_{arm}_{stage}.log"
    source = log if log.exists() else smoke_log
    text = source.read_text(errors="replace") if source.exists() else ""
    at = text.rfind("Traceback (most recent call last)")
    trace = text[at:] if at >= 0 else text[-4000:]
    message = trace.strip().splitlines()[-1] if trace.strip() else "no log"
    path = root / "failures" / f"{month}_{arm}_{stage}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(
        json.dumps(
            {
                "arm": arm, "month": month, "stage": stage, "exit_code": code,
                "when_utc": datetime.now(UTC).isoformat(), "exception_message": message,
                "traceback": trace, "log": str(source),
            },
            indent=1,
        )
    )  # fmt: skip
    tmp.rename(path)
    return path


def write_cpu_failure(*, root: Path, cmd: list[str], code: int, output: str) -> Path:
    """Write the exit code and the traceback (or the end of the output) of a failed CPU command to `<root>/failures/`."""
    at = output.rfind("Traceback (most recent call last)")
    trace = output[at:] if at >= 0 else output[-4000:]
    message = trace.strip().splitlines()[-1] if trace.strip() else "no output"
    stamp = datetime.now(UTC)
    path = root / "failures" / f"cpu_{Path(cmd[0]).stem}_{stamp:%Y%m%dT%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(
        json.dumps(
            {
                "command": cmd, "exit_code": code, "when_utc": stamp.isoformat(),
                "exception_message": message, "traceback": trace,
            },
            indent=1,
        )
    )  # fmt: skip
    tmp.rename(path)
    print("failure record", path, flush=True)
    return path


def run_job(
    *, arm: str, month: str, stage: str, root: Path, smoke: bool, cores: str, gate: bool = False
) -> int:
    """Run one arm-month stage through the shell driver and return its exit code."""
    seeds = ["0"] if (smoke or gate) else seeds_of(month=month)
    env = {
        **os.environ, "CORES": cores, "R752": str(root), "SMOKE": "1" if smoke else "0",
        "GATE": "1" if gate else "0", "SEEDS": " ".join(seeds),
    }  # fmt: skip
    cmd = [str(HERE / "e00752_run.sh"), arm, month, stage]
    print("start", cmd, "cores", cores, "seeds", seeds, flush=True)
    return subprocess.call(cmd, env=env)


def run_cpu(*, cmd: list[str], root: Path, cores: str, cap: str) -> int:
    """Run a CPU command in a capped scope on the slot's cores, with one BLAS thread."""
    scoped = [
        "systemd-run", "--user", "--scope", "-q",
        "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
        "bash", "-c",
        f'cd {REPO} && source "$(ls -d ml-experiments/00524*)/env.sh" && '
        f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "
        f"NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x "
        f"E00677_ROOT={root} R752={root} taskset -c {cores} {REPO}/.venv/bin/python " + " ".join(cmd),
    ]  # fmt: skip
    print("cpu:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        scoped, env=os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
        del lines[:-400]  # keep the last 400 lines for the failure record
    code = proc.wait()
    if code != 0:
        write_cpu_failure(root=root, cmd=cmd, code=code, output="".join(lines))
    return code


def gate_passed(*, root: Path) -> bool:
    """Return True when `scores/gate.json` records a passed replay gate."""
    gate = root / "scores" / "gate.json"
    return gate.exists() and bool(json.loads(gate.read_text()).get("passed"))


def _done(root: Path, arm: str, month: str) -> bool:
    """Return True when the arm-month's seeds already have a prediction file."""
    base = root / "arms" / f"k1_{arm}_sp1" / "work" / "fits" / "P5"
    return all((base / f"{month}_d0_s{s}.parquet").exists() for s in seeds_of(month=month))


def main() -> int:  # noqa: PLR0911
    """Check the review marker, then run the phase's jobs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--arms", nargs="+", default=None, choices=ARMS)
    parser.add_argument("--months", nargs="+", default=None, choices=arms_table.ALL_MONTHS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--accept-over-budget", action="store_true")
    args = parser.parse_args()
    root = root_folder()
    cores = os.environ.get("CORES", "24,25")
    cap = os.environ.get("CAP", "16G")
    marker = root / "review_markers" / args.phase
    if not marker.exists() and not args.dry_run:
        print(f"refusing to start phase {args.phase}: no review marker {marker}")
        return EXIT_USAGE
    csvs = [
        root / "logs" / "phase_times.csv",
        root / "gate" / "logs" / "phase_times.csv",
        SMOKE_ROOT / "logs" / "phase_times.csv",
    ]
    if args.phase in {"features", "score", "figures"}:
        start = datetime.now(UTC)
        if args.phase == "features":
            cmds = [[str(HERE / "e00752_synthetic.py")], [str(HERE / "e00752_leakage.py")]]
        elif args.phase == "score":
            cmds = [[str(HERE / "e00752_score.py"), "--stage", "all"]]
        else:
            cmds = [[str(HERE / "e00752_figures.py")]]
        if args.dry_run:
            print("cpu phase:", cmds)
            return 0
        for cmd in cmds:
            code = run_cpu(cmd=cmd, root=root, cores=cores, cap=cap)
            if code != 0:
                print("FAILED", cmd, code)
                return EXIT_GATE_FAILED if "--gate" in cmd else EXIT_FAILED
        log_cpu_phase(root=root, phase=args.phase, start=start, end=datetime.now(UTC))
        return 0
    gate = False
    if args.phase == "smoke":
        jobs = [(a, arms_table.SMOKE_MONTH) for a in (args.arms or list(ARMS))]
        smoke, work_root = True, SMOKE_ROOT
    elif args.phase == "gate":
        jobs = [("R1", arms_table.GATE_MONTH)]
        smoke, work_root, gate = False, root, True
    else:
        if not gate_passed(root=root) and not args.dry_run:
            print(f"refusing to start phase {args.phase}: the replay gate has not passed")
            return EXIT_USAGE
        months = args.months or list(
            arms_table.REPLICATE_MONTHS if args.phase == "replicate" else arms_table.PRIMARY_MONTHS
        )
        arms = args.arms or list(ARMS)
        jobs = [(a, m) for m in months for a in arms]  # month-major, so a stop leaves whole months
        smoke, work_root = False, root
    if args.phase in {"fit", "replicate"}:
        spent = gpu_hours(csv_paths=csvs)
        todo = sum(len(seeds_of(month=m)) for a, m in jobs if not _done(root, a, m))
        projected = spent + PLANNED_MINUTES_PER_FIT / 60.0 * todo
        print(
            f"planned {PLANNED_MINUTES_PER_FIT} min per fit; {todo} fits to do; spent {spent:.2f} GPU-process-hours;"
            f" projected total {projected:.2f} (stop line {STOP_HOURS})"
        )
        if projected > STOP_HOURS and not args.accept_over_budget:
            print("over the line: stop and ask the manager")
            return EXIT_STOP
    print(
        f"{args.phase}: {len(jobs)} jobs, one at a time per invocation (at most 2 GPU processes of experiment 752 run at once), cores {cores}",
        flush=True,
    )
    print(
        f"fits starting: {len(jobs)} arm-months, memory cap {cap}, cores {cores},"
        f" spent {gpu_hours(csv_paths=csvs):.2f} GPU-process-hours",
        flush=True,
    )  # fmt: skip
    for arm, month in jobs:
        spent = gpu_hours(csv_paths=csvs)
        per_fit = [
            job_minutes(path=csvs[0], arm=a, month=m) / len(seeds_of(month=m)) for a, m in jobs
        ]
        measured = [x for x in per_fit if x > 0]
        mean_minutes = (
            sum(measured) / len(measured) if measured else PLANNED_MINUTES_PER_FIT
        ) * len(seeds_of(month=month))
        print(f"running total {spent:.3f} GPU-process-hours (stop line {STOP_HOURS})", flush=True)
        if spent >= STOP_HOURS or spent + mean_minutes / 60.0 > STOP_HOURS:
            print(f"STOP: {spent:.3f} GPU-process-hours, the next job would pass {STOP_HOURS}: ask")
            return EXIT_STOP
        if args.dry_run:
            print("dry run:", arm, month, SMOKE_STAGES if smoke else JOB_STAGES)
            continue
        for stage in SMOKE_STAGES if smoke else JOB_STAGES:
            code = run_job(
                arm=arm,
                month=month,
                stage=stage,
                root=work_root,
                smoke=smoke,
                cores=cores,
                gate=gate,
            )
            if code == EXIT_BUSY:
                print("GPU busy: nothing failed; run the same command again later", flush=True)
                return EXIT_BUSY
            if code != 0:
                fail_root = work_root / "gate" if gate else work_root
                record = failure_record(
                    root=fail_root, arm=arm, month=month, stage=stage, code=code
                )
                print("FAILED", arm, month, stage, code, "record", record, flush=True)
                return EXIT_FAILED
    if args.dry_run:
        return 0
    print(
        f"{args.phase} done: {gpu_hours(csv_paths=csvs):.3f} GPU-process-hours in total", flush=True
    )
    if args.phase == "smoke":
        return run_cpu(
            cmd=[str(HERE / "e00752_score.py"), "--smoke"], root=root, cores=cores, cap=cap
        )
    if args.phase == "gate":
        return run_cpu(
            cmd=[str(HERE / "e00752_score.py"), "--gate"], root=root, cores=cores, cap=cap
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001  # a crash of this script itself is a failed chain, never the launcher's code
        traceback.print_exc()
        sys.exit(EXIT_FAILED)
