# ruff: noqa: E402 - sys.path is set before the experiment imports
"""Tests of experiment 781's review gate, launcher, and verdict mapping.

None of these tests needs torch or the real data.
"""

import importlib
import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00781_paths import add_to_sys_path

add_to_sys_path()

import e00781_gate
from e00781_gate import EXIT_GATE, MARKERS, fingerprint, gate_or_smoke, output_root, script_hashes
from e00781_launch import (
    WORKER_THREAD_VARIABLES,
    logged_process_hours,
    projection,
    refuse_phase,
    unexpected_gpu_processes,
    worker_environment,
)
from e00781_score import BoundType, verdict
from e00781_settings import FRANCE_781

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]


# ---------------------------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------------------------


def test_the_gate_hashes_match_gate_record() -> None:
    """The gate's hashes and fingerprint are the ones `ml-experiments/gate_record.py` writes."""
    sys.path.insert(0, str(REPO_ROOT / "ml-experiments"))
    gate_record = importlib.import_module("gate_record")
    ours = script_hashes()
    assert ours == gate_record.script_hashes(code_dir=CODE_DIR)
    assert fingerprint(hashes=ours) == gate_record.fingerprint(hashes=ours)
    assert "e00781_fit.py" in ours
    assert "test_e00781_rows.py" in ours
    assert "test_e00781_gate.py" in ours


def _markers(*, folder: Path, hashes: dict[str, str]) -> None:
    """Write every review marker with the given hashes."""
    review = folder / "review"
    review.mkdir(parents=True, exist_ok=True)
    for marker in MARKERS:
        (review / f"{marker}.json").write_text(json.dumps({"scripts": hashes}))


def test_a_real_run_without_markers_exits_with_the_gate_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No marker: `gate_or_smoke` exits 5."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    with pytest.raises(SystemExit) as raised:
        gate_or_smoke(settings=FRANCE_781, smoke=False)
    assert raised.value.code == EXIT_GATE


def test_a_real_run_after_a_script_changed_exits_with_the_gate_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers recording one changed hash: `gate_or_smoke` exits 5."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    hashes = script_hashes() | {"e00781_fit.py": "0" * 64}
    _markers(folder=tmp_path / FRANCE_781.experiment_slug, hashes=hashes)
    with pytest.raises(SystemExit) as raised:
        gate_or_smoke(settings=FRANCE_781, smoke=False)
    assert raised.value.code == EXIT_GATE


def test_a_real_run_with_every_marker_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers recording every script as it is: the gate returns the data folder."""
    monkeypatch.setattr(e00781_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    folder = tmp_path / FRANCE_781.experiment_slug
    _markers(folder=folder, hashes=script_hashes())
    assert gate_or_smoke(settings=FRANCE_781, smoke=False) == folder


def test_a_smoke_folder_outside_the_scratch_folder_is_refused(tmp_path: Path) -> None:
    """A smoke run may write only under `.claude/scratch/`."""
    with pytest.raises(ValueError, match="not under"):
        output_root(settings=FRANCE_781, smoke=True, smoke_dir=tmp_path)


# ---------------------------------------------------------------------------------------------
# The launcher and the verdict
# ---------------------------------------------------------------------------------------------


def test_only_allowed_gpu_processes_may_share() -> None:
    """A process not named with `--allow-gpu-pid`, or an unreadable line, blocks the launcher."""
    busy = ["123, python, 500 MiB", "456, python, 300 MiB", "bad line"]
    assert unexpected_gpu_processes(busy=busy, allowed=frozenset({123})) == busy[1:]
    assert unexpected_gpu_processes(busy=busy[:2], allowed=frozenset({123, 456})) == []


def test_a_chain_worker_runs_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every thread-count variable is 1 in a worker, whatever the launcher was given."""
    monkeypatch.setenv("POLARS_MAX_THREADS", "8")
    env = worker_environment()
    assert set(WORKER_THREAD_VARIABLES) >= {"OMP_NUM_THREADS", "POLARS_MAX_THREADS"}
    assert all(env[name] == "1" for name in WORKER_THREAD_VARIABLES)
    assert "PYTHONPATH" in env


def test_the_main_phase_waits_for_an_advancing_screen(tmp_path: Path) -> None:
    """`main` is refused without `scores/screen.json`, or when it says N does not advance."""
    assert refuse_phase(root=tmp_path, phase="screen") is None
    assert "missing" in str(refuse_phase(root=tmp_path, phase="main"))
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": False}))
    assert "does not advance" in str(refuse_phase(root=tmp_path, phase="main"))
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": True}))
    assert refuse_phase(root=tmp_path, phase="main") is None


def test_the_process_hours_count_every_device(tmp_path: Path) -> None:
    """The stop line counts CPU and CUDA chains alike."""
    log = tmp_path / "time_log.jsonl"
    log.write_text(
        json.dumps({"device": "cpu", "seconds": 1800})
        + "\n"
        + json.dumps({"device": "cuda", "seconds": 1800})
        + "\n"
    )
    assert logged_process_hours(log_path=log) == pytest.approx(1.0)
    assert logged_process_hours(log_path=tmp_path / "missing.jsonl") == 0.0


def test_the_projection_counts_144_network_chains_and_72_closed_forms() -> None:
    """A 36-second chain with 30 seconds of fit over 60 epochs projects as the arithmetic says."""
    summary = {"device": "cpu", "seconds": 36.0, "fit": {"seconds": 30.0, "epochs": 60}}
    result = projection(settings=FRANCE_781, summary=summary)
    assert result["chains"] == 216
    assert result["network_chains"] == 144
    assert result["projected_process_hours"] == pytest.approx((144 * 36 + 72 * 6) / 3600)
    assert result["projected_process_hours_at_epoch_cap"] == pytest.approx(
        (144 * (6 + 0.5 * 200) + 72 * 6) / 3600
    )


def _contrast(lower: float, upper: float) -> dict[str, float]:
    """Return a contrast whose bootstrap and t intervals are both `lower` to `upper`."""
    return {"bootstrap_lower": lower, "bootstrap_upper": upper, "t_lower": lower, "t_upper": upper}


@pytest.mark.parametrize(
    ("c1", "c2", "plain", "expected"),
    [
        ((-30, -5), (-20, -1), (-40, -15), "supported"),
        ((-30, 5), (-20, -1), (-40, -15), "small gain"),
        ((2, 20), (-20, -1), (-40, -15), "small gain"),
        ((2, 20), (-20, 10), (-40, -15), "partly supported"),
        ((-30, -5), (-20, 10), (-40, -15), "partly supported"),
        ((-30, 5), (-20, 10), (-40, -15), "partly supported"),
        ((10, 40), (-20, 10), (5, 30), "refuted"),
        ((-30, 5), (-20, 10), (-40, 10), "inconclusive"),
        ((-30, -5), (5, 20), (-40, -15), "inconclusive"),
    ],
)
def test_the_verdict_mapping(
    c1: tuple[float, float], c2: tuple[float, float], plain: tuple[float, float], expected: str
) -> None:
    """The verdict follows the plan's mapping, amended so a C1 above zero can be a small gain."""
    result = verdict(c1=_contrast(*c1), c2=_contrast(*c2), plain=_contrast(*plain))
    assert result == expected


def test_a_t_interval_that_disagrees_keeps_a_contrast_containing_zero() -> None:
    """A bootstrap bound below zero with a t bound above it does not count as below zero."""
    c1 = {"bootstrap_lower": -30, "bootstrap_upper": -5, "t_lower": -35, "t_upper": 2}
    plain = _contrast(-40, -15)
    assert verdict(c1=c1, c2=_contrast(-20, -1), plain=plain) == "small gain"


VERDICT_RANK: dict[str, int] = {
    "refuted": 0,
    "inconclusive": 1,
    "partly supported": 2,
    "small gain": 3,
    "supported": 4,
}
"""The verdicts from weakest to strongest."""

BOUND_RANK: dict[BoundType, int] = {"below": 0, "contains": 1, "above": 2}
"""Where an interval lies, from best (below zero, `n` better) to worst."""

INTERVALS: dict[BoundType, tuple[float, float]] = {
    "below": (-20, -5),
    "contains": (-10, 10),
    "above": (5, 20),
}


def _feasible(*, first: BoundType, gain: BoundType) -> bool:
    """Return whether C1 and the plain contrast can lie so.

    C1 is the plain contrast plus 1% of K1's MAE, so C1 lies above the plain contrast: C1 below
    zero needs the plain contrast below zero, and the plain contrast above zero puts C1 above too.
    """
    return BOUND_RANK[first] >= BOUND_RANK[gain]


def test_the_verdict_never_rewards_a_worse_result() -> None:
    """Moving any contrast's interval toward `n` never gives a weaker verdict."""
    bounds: list[BoundType] = ["below", "contains", "above"]
    cases = [
        (first, second, gain)
        for first in bounds
        for second in bounds
        for gain in bounds
        if _feasible(first=first, gain=gain)
    ]

    def verdict_of(case: tuple[BoundType, BoundType, BoundType]) -> str:
        first, second, gain = case
        return verdict(
            c1=_contrast(*INTERVALS[first]),
            c2=_contrast(*INTERVALS[second]),
            plain=_contrast(*INTERVALS[gain]),
        )

    for better, worse in itertools.product(cases, repeat=2):
        if all(BOUND_RANK[b] <= BOUND_RANK[w] for b, w in zip(better, worse, strict=True)):
            stronger, weaker = verdict_of(better), verdict_of(worse)
            assert VERDICT_RANK[stronger] >= VERDICT_RANK[weaker], (
                f"{better} gives {stronger} but the worse {worse} gives {weaker}"
            )
