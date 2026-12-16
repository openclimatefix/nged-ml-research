# ruff: noqa: E402 - sys.path is set first
"""Tests of experiment 798's job plan, gate, launcher refusals, control check, and verdict rule."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00798_paths import add_to_sys_path

add_to_sys_path()

import e00798_gate
from e00798_gate import GateError, require_markers, script_hashes
from e00798_launch import chain_command, refuse_phase
from e00798_score import LABELS, decide, evaluate_control_check, wide_bounds
from e00798_settings import FRANCE_798, Job798, plan_jobs_798


def test_job_plan_counts() -> None:
    """Stage A is 36 chains, stage B 180, the control check 3, and a K1 re-run 72."""
    counts = {
        phase: len(plan_jobs_798(settings=FRANCE_798, phase=phase))
        for phase in ("smoke", "control_check", "stage_a", "stage_b", "k1_rerun")
    }
    assert counts == {"smoke": 4, "control_check": 3, "stage_a": 36, "stage_b": 180, "k1_rerun": 72}
    screen = set(FRANCE_798.country.screen_months)
    stage_a = plan_jobs_798(settings=FRANCE_798, phase="stage_a")
    stage_b = plan_jobs_798(settings=FRANCE_798, phase="stage_b")
    assert {job.month for job in stage_a} == screen
    assert not {job.month for job in stage_b} & screen
    assert {job.arm for job in stage_a + stage_b} == {"p", "placebo", "l"}
    assert {job.seed for job in stage_a} == {0, 1, 2}
    assert len({(job.arm, job.month, job.seed) for job in stage_a + stage_b}) == 216


def test_the_stop_line_is_eight_gpu_process_hours() -> None:
    """The settings carry the stop line the plan states."""
    assert FRANCE_798.stop_line_gpu_hours == 8.0
    assert FRANCE_798.experiment_id == 798


def test_markers_gate_every_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing marker, then a marker with a stale hash, refuse; a matching marker passes."""
    monkeypatch.setattr(e00798_gate, "experiment_dir", lambda *, settings: tmp_path)
    hashes = script_hashes()
    assert "e00798_chain.py" in hashes
    assert "test_e00798_world.py" in hashes
    assert all("/" not in name for name in hashes)
    assert set(hashes) == {path.name for path in e00798_gate.CODE_DIR.glob("*.py")}
    with pytest.raises(GateError, match="missing"):
        require_markers(settings=FRANCE_798)
    review = tmp_path / "review"
    review.mkdir()
    for marker in e00798_gate.MARKERS:
        (review / f"{marker}.json").write_text(json.dumps({"scripts": hashes}))
    require_markers(settings=FRANCE_798)
    stale = dict(hashes) | {"e00798_chain.py": "0" * 64}
    (review / "smoke_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(GateError, match="changed"):
        require_markers(settings=FRANCE_798)


def test_phases_refuse_until_their_earlier_result_exists(tmp_path: Path) -> None:
    """Stage A needs the control check, stage B an advancing stage A, a re-run a failed check."""
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="control_check") is None
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_a") is not None
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_b") is not None
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="k1_rerun") is not None
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "control_check.json").write_text(json.dumps({"passed": True}))
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_a") is None
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="k1_rerun") is not None
    (scores / "control_check.json").write_text(json.dumps({"passed": False}))
    assert "unfinished" in (refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_a") or "")
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="k1_rerun") is None
    (scores / "stage_a.json").write_text(json.dumps({"advance": False}))
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_b") is not None
    (scores / "stage_a.json").write_text(json.dumps({"advance": True}))
    assert refuse_phase(settings=FRANCE_798, root=tmp_path, phase="stage_b") is None


def test_chain_command_pins_cpus_and_caps_a_smoke_run(tmp_path: Path) -> None:
    """A worker runs under `taskset` on the given cores, and a smoke run gets one epoch."""
    job = Job798(phase="smoke", arm="p", month="2025-07", seed=0)
    command = chain_command(
        job=job,
        device="cpu",
        memory_gb=3.0,
        smoke=True,
        smoke_dir=tmp_path,
        sealed=False,
        cpus="14-19",
    )
    assert command[:3] == ["taskset", "-c", "14-19"]
    assert "--arm=p" in command
    assert "--max-epochs=1" in command
    assert Path(command[4]).name == "e00798_chain.py"


def test_the_control_check_rule() -> None:
    """The check passes inside 25 MW of the stored mean with each seed in the widened range."""
    stored = [800.0, 810.0, 820.0]
    assert evaluate_control_check(stored=stored, new=[805.0, 815.0, 825.0])["passed"]
    assert not evaluate_control_check(stored=stored, new=[850.0, 850.0, 850.0])["passed"]
    spread = evaluate_control_check(stored=stored, new=[780.0, 815.0, 850.0])
    assert abs(float(spread["difference_mw"])) <= 25
    assert not spread["seeds_inside_range"]
    assert not spread["passed"]


def contrast(estimate: float, lower: float, upper: float) -> dict[str, float]:
    """Return a contrast with the same bootstrap and t bounds."""
    return {
        "estimate": estimate,
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": lower,
        "t_upper": upper,
    }


def verdict(
    *,
    c1: dict[str, float] | None = None,
    c2: dict[str, float] | None = None,
    c3: dict[str, float] | None = None,
    c4: dict[str, float] | None = None,
    placebo_k1: dict[str, float] | None = None,
) -> dict[str, object]:
    """Return the verdict of a case in which P beats K1 and L, and the placebo and K1 tie."""
    return decide(
        c1=c1 or contrast(-40, -60, -20),
        c2=c2 or contrast(-30, -50, -10),
        c3=c3 or contrast(-30, -50, -10),
        c4=c4 or contrast(-5, -20, 10),
        placebo_k1=placebo_k1 or contrast(-5, -20, 10),
    )


def test_the_verdict_rule_checks_outcomes_in_order() -> None:
    """Each of the six outcomes is reached by its own case."""
    assert verdict()["outcome"] == 1
    assert verdict(placebo_k1=contrast(10, 5, 15))["outcome"] == 2
    assert verdict(c3=contrast(-5, -20, 10))["outcome"] == 2
    assert verdict(c2=contrast(-5, -15, 5))["outcome"] == 3
    assert verdict(c1=contrast(-10, -15, -5), c2=contrast(-10, -30, -5))["outcome"] == 4
    assert verdict(c1=contrast(-3, -10, 5))["outcome"] == 5
    assert verdict(c1=contrast(-30, -80, 20))["outcome"] == 6
    assert set(LABELS) == {1, 2, 3, 4, 5, 6}


def test_under_training_needs_c4_below_zero() -> None:
    """The page calls K1 under-trained only if C4's upper bound is below zero."""
    assert not verdict()["k1_under_trained"]
    result = verdict(c4=contrast(-25, -40, -10))
    assert result["k1_under_trained"]
    assert result["recommend_120_epoch_cap_in_k1"]


def test_every_statement_uses_the_wider_interval() -> None:
    """A t interval wider than the bootstrap interval sets the bound."""
    result = {
        "estimate": -30.0,
        "bootstrap_lower": -50.0,
        "bootstrap_upper": -10.0,
        "t_lower": -70.0,
        "t_upper": 5.0,
    }
    assert wide_bounds(result=result) == (-70.0, 5.0)
    assert verdict(c1=result)["outcome"] == 6
