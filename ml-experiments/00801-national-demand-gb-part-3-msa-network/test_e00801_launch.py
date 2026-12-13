# ruff: noqa: E402 - sys.path is set first
"""Tests of the launcher's loop on stand-in chains: order, logging, stop lines, a kill, and a rerun.

Each stand-in chain is a short Python process that writes the `done.json` a finished chain
writes. The tests start real processes and need no `torch` and no GPU.
"""

import argparse
import json
import os
import signal
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

import e00801_gate
import e00801_launch
from e00799_gate import chain_dir, failure_path
from e00801_settings import GB_801, Job

STAND_IN = (
    "import json, sys, time\n"
    "from pathlib import Path\n"
    "folder, fingerprint, seconds, code = sys.argv[1:5]\n"
    "time.sleep(float(seconds))\n"
    "if int(code) == 0:\n"
    "    Path(folder).mkdir(parents=True)\n"
    "    (Path(folder) / 'done.json').write_text(json.dumps({'fingerprint': fingerprint}))\n"
    "sys.exit(int(code))\n"
)
"""A chain that sleeps, then writes `done.json` and exits 0, or exits with the given code."""
MONTHS = ("2025-01", "2025-04", "2025-07")


@pytest.fixture(autouse=True)
def keep_signal_handlers() -> Iterator[None]:
    """Restore the stop signals' handlers, which `run_phase` replaces and then ignores."""
    saved = {number: signal.getsignal(number) for number in e00801_launch.STOP_SIGNALS}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def jobs() -> list[Job]:
    """Return three chains of arm M, one per month."""
    return [Job(phase="screen", arm="m", month=month, seed=0) for month in MONTHS]


def arguments(*, root: Path, device: str = "cpu") -> argparse.Namespace:
    """Return the parsed arguments `run_phase` reads."""
    return argparse.Namespace(
        workers=1,
        gpu_share_gb=6.0,
        device=device,
        smoke=False,
        smoke_dir=root / "smoke",
        sealed=False,
    )


def install_stand_in(
    *, monkeypatch: pytest.MonkeyPatch, root: Path, seconds: float, codes: dict[str, int]
) -> None:
    """Replace the chain command with the stand-in process.

    Args:
        monkeypatch: The fixture.
        root: The output root.
        seconds: How long each stand-in chain sleeps.
        codes: The exit code of the chain of each month; 0 where absent.
    """
    fingerprint = e00801_gate.code_fingerprint()

    def command(*, job: Job, **_: object) -> list[str]:
        folder = chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed)
        code = codes.get(job.month, 0)
        return [sys.executable, "-c", STAND_IN, str(folder), fingerprint, str(seconds), str(code)]

    monkeypatch.setattr(e00801_launch, "chain_command", command)
    monkeypatch.setattr(e00801_launch, "POLL_SECONDS", 0.02)


def read_log(*, root: Path) -> list[dict[str, object]]:
    """Return the lines of the time log."""
    path = root / "logs" / "time_log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_loop_runs_each_chain_in_order_and_logs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three chains run one at a time, each is logged, and a stale failure record is cleared."""
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=0.0, codes={})
    stale = failure_path(root=tmp_path, arm="m", month=MONTHS[0], seed=0)
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"message": "an old attempt", "traceback": ""}))
    code = e00801_launch.run_phase(
        settings=GB_801, root=tmp_path, phase="screen", jobs=jobs(), args=arguments(root=tmp_path)
    )
    assert code == 0
    log = read_log(root=tmp_path)
    assert [entry["month"] for entry in log] == list(MONTHS)
    assert all(entry["exit_code"] == 0 and "failure" not in entry for entry in log)
    assert not stale.exists()
    stage = json.loads((tmp_path / "logs" / "stage_screen.json").read_text())
    assert stage["failed"] == 0
    assert stage["unfinished_at_start"] == 3
    for job in jobs():
        assert e00801_gate.chain_finished(
            folder=chain_dir(root=tmp_path, arm=job.arm, month=job.month, seed=job.seed)
        )


def test_a_failing_chain_makes_the_launcher_exit_six_after_the_others_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One chain exits 1: the others still run, the log names the exit code, the exit is 6."""
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=0.0, codes={MONTHS[1]: 1})
    code = e00801_launch.run_phase(
        settings=GB_801, root=tmp_path, phase="screen", jobs=jobs(), args=arguments(root=tmp_path)
    )
    assert code == e00801_gate.EXIT_CHAIN_FAILED
    log = read_log(root=tmp_path)
    assert [entry["exit_code"] for entry in log] == [0, 1, 0]
    assert json.loads((tmp_path / "logs" / "stage_screen.json").read_text())["failed"] == 1


def test_the_stop_line_reached_mid_stage_starts_no_further_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hours already logged put the stage just under its line; the running chain crosses it."""
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=1.5, codes={})
    log = tmp_path / "logs" / "time_log.jsonl"
    log.parent.mkdir(parents=True)
    limit_seconds = GB_801.stage(phase="screen").stop_line_gpu_hours * 3600
    earlier = {
        "phase": "screen",
        "device": "cuda:0",
        "seconds": limit_seconds - 0.2,
        "start": "2020-01-01T00:00:00+00:00",
        "exit_code": 0,
    }
    log.write_text(json.dumps(earlier) + "\n")
    code = e00801_launch.run_phase(
        settings=GB_801,
        root=tmp_path,
        phase="screen",
        jobs=jobs(),
        args=arguments(root=tmp_path, device="cuda:0"),
    )
    assert code == e00801_gate.EXIT_STOP_LINE
    lines = [entry for entry in read_log(root=tmp_path) if "month" in entry]
    assert [entry["month"] for entry in lines] == [MONTHS[0]]
    stage = json.loads((tmp_path / "logs" / "stage_screen.json").read_text())
    assert stage["stopped_by_stop_line"]


def test_a_killed_launcher_logs_the_running_chain_and_a_rerun_finishes_the_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGTERM mid-chain stops the worker and logs it; the rerun skips finished chains only."""
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=0.0, codes={})
    first = [job for job in jobs() if job.month == MONTHS[0]]
    e00801_launch.run_phase(
        settings=GB_801, root=tmp_path, phase="screen", jobs=first, args=arguments(root=tmp_path)
    )
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=30.0, codes={})
    timer = threading.Timer(1.5, os.kill, args=(os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code = e00801_launch.run_phase(
            settings=GB_801,
            root=tmp_path,
            phase="screen",
            jobs=jobs(),
            args=arguments(root=tmp_path),
        )
    finally:
        timer.cancel()
    assert code == e00801_gate.EXIT_CHAIN_FAILED
    killed = read_log(root=tmp_path)[-1]
    assert killed["month"] == MONTHS[1]
    assert killed["exit_code"] != 0
    assert not chain_dir(root=tmp_path, arm="m", month=MONTHS[1], seed=0).exists()
    install_stand_in(monkeypatch=monkeypatch, root=tmp_path, seconds=0.0, codes={})
    code = e00801_launch.run_phase(
        settings=GB_801, root=tmp_path, phase="screen", jobs=jobs(), args=arguments(root=tmp_path)
    )
    assert code == 0
    months_run = [entry["month"] for entry in read_log(root=tmp_path)]
    assert months_run == [MONTHS[0], MONTHS[1], MONTHS[1], MONTHS[2]]
    assert (
        json.loads((tmp_path / "logs" / "stage_screen.json").read_text())["unfinished_at_start"]
        == 2
    )
