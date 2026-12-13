# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 799's stage D1: the arms, the stages, the gate, and the scorer.

The tests build small synthetic frames and read no data file, except where a test says it skips
without the private data folder. Tests that need `torch` skip where it is missing, as in CI.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

import e00799_d1_score
import e00799_gate
from e00799_d1_score import D_C4, epoch_limit_share, wider_bounds
from e00799_d1_settings import (
    D1_ARMS,
    D1_SETTINGS_BY_NAME,
    D1_STAGES,
    E200_ARM,
    GB_799_D1,
    STEP_ENS_E200,
    plan_jobs_d1,
)
from e00799_gate import D1_MARKERS, GateError, require_markers, script_hashes
from e00799_launch import (
    D1_PHASES,
    LAUNCH_PHASES,
    chain_command,
    phase_jobs,
    refuse_phase,
    stage_of,
    stop_line_reached,
)
from e00799_settings import ARMS, GB_799, STEP_ENS, STEP_FINETUNE, plan_jobs

CODE_DIR = Path(__file__).resolve().parent


# --- Settings and gate ---------------------------------------------------------------------------


def test_every_top_level_script_of_the_folder_is_hashed() -> None:
    """The gate hashes each `e00799_*.py` file, so a new D1 script voids an earlier marker."""
    hashes = script_hashes()
    on_disk = {path.name for path in CODE_DIR.glob("e00799_*.py")}
    assert on_disk <= set(hashes)
    assert {"e00799_d1_settings.py", "e00799_d1_chain.py", "e00799_d1_score.py"} <= set(hashes)


def test_the_d1_arms_are_not_among_the_arms_of_stages_a_to_e() -> None:
    """Stages A, B, and E plan the chains they planned before, and the D1 arms are separate."""
    names = {arm.name for arm in ARMS}
    assert not names & {arm.name for arm in D1_ARMS}
    assert {arm.name for arm in D1_ARMS} <= {arm.name for arm in GB_799_D1.arms}
    counts = {phase: len(plan_jobs(settings=GB_799, phase=phase)) for phase in ("A", "B", "E")}
    assert counts == {"A": 48, "B": 225, "E": 33}
    assert D1_SETTINGS_BY_NAME["gb"] is GB_799_D1


def test_k1_e200_is_k1_with_a_first_step_of_up_to_200_epochs() -> None:
    """Only the first step's epoch cap differs from K1's steps."""
    arm = GB_799_D1.arm(name=E200_ARM)
    first, second = arm.steps
    assert first.max_epochs == 200
    assert first == STEP_ENS_E200
    assert first.patience == STEP_ENS.patience
    assert first.lr == STEP_ENS.lr
    assert first.rows == STEP_ENS.rows
    assert second == STEP_FINETUNE
    assert arm.origin == "09utc"
    assert arm.drop == ()
    assert arm.add_weather == ()
    assert arm.lag_source == "vintage"


def test_stage_d1c_plans_123_chains_of_k1_e200_over_41_folds_and_3_seeds() -> None:
    """Stage D1c runs 41 folds with seeds 0 to 2, and its stop line is 3 GPU-process-hours."""
    jobs = plan_jobs_d1(settings=GB_799_D1, phase="D1c")
    assert len(jobs) == 123
    assert {job.arm for job in jobs} == {E200_ARM}
    assert {job.month for job in jobs} == set(GB_799_D1.country.dev_months)
    assert {job.seed for job in jobs} == {0, 1, 2}
    stage = stage_of(phase="D1c")
    assert stage is not None
    assert stage.stop_line_gpu_hours == 3.0
    assert stage.chains == 123
    assert stage in D1_STAGES


def test_the_smoke_phase_runs_one_chain_of_each_d1_arm_on_the_july_2025_fold() -> None:
    """The D1 smoke run names the fold before any result exists."""
    jobs = phase_jobs(settings=GB_799_D1, phase="D1smoke")
    assert {job.month for job in jobs} == {"2025-07"}
    assert {job.arm for job in jobs} == {arm.name for arm in D1_ARMS}
    assert {job.seed for job in jobs} == {0}


def test_d1_chains_run_the_d1_chain_script_and_the_older_stages_do_not() -> None:
    """The launcher starts `e00799_d1_chain.py` for a D1 phase."""
    d1_job = plan_jobs_d1(settings=GB_799_D1, phase="D1c")[0]
    old_job = plan_jobs(settings=GB_799, phase="E")[0]
    kwargs = {
        "device": "cpu",
        "memory_gb": 3.0,
        "smoke": False,
        "smoke_dir": Path("x"),
        "sealed": False,
    }
    assert "e00799_d1_chain.py" in chain_command(job=d1_job, **kwargs)[1]
    assert "e00799_chain.py" in chain_command(job=old_job, **kwargs)[1]
    assert set(D1_PHASES) <= set(LAUNCH_PHASES)


def test_a_d1_stage_refuses_without_its_own_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three D1 markers are separate from the three markers of stages A to E."""
    monkeypatch.setattr(e00799_gate, "experiment_dir", lambda *, settings: tmp_path)
    (tmp_path / "review").mkdir()
    for marker in e00799_gate.MARKERS:
        (tmp_path / "review" / f"{marker}.json").write_text(
            json.dumps({"scripts": script_hashes()})
        )
    require_markers(settings=GB_799)
    with pytest.raises(GateError, match="d1_code_review"):
        require_markers(settings=GB_799_D1, markers=D1_MARKERS)
    for marker in D1_MARKERS:
        (tmp_path / "review" / f"{marker}.json").write_text(
            json.dumps({"scripts": script_hashes() | {"e00799_extra.py": "0" * 64}})
        )
    with pytest.raises(GateError, match="scripts changed"):
        require_markers(settings=GB_799_D1, markers=D1_MARKERS)
    for marker in D1_MARKERS:
        (tmp_path / "review" / f"{marker}.json").write_text(
            json.dumps({"scripts": script_hashes()})
        )
    require_markers(settings=GB_799_D1, markers=D1_MARKERS)


def test_a_d1_stage_needs_clean_look_ahead_reports(tmp_path: Path) -> None:
    """Stage D1c reads the same rows tables as stage A, so it needs the same reports."""
    assert refuse_phase(root=tmp_path, phase="D1c") is not None
    assert refuse_phase(root=tmp_path, phase="D1c", smoke=True) is None


def test_the_stop_line_of_stage_d1c_is_checked_against_its_own_hours(tmp_path: Path) -> None:
    """Stage D1c stops at 3 GPU-process-hours, whatever other stages logged."""
    log = tmp_path / "time_log.jsonl"
    entry = {"phase": "D1c", "device": "cuda", "seconds": 3600.0 * 3.1}
    log.write_text(json.dumps(entry) + "\n")
    assert stop_line_reached(log_path=log, phase="D1c", extra_hours=0.0) is not None
    log.write_text(json.dumps(entry | {"phase": "A", "seconds": 3600.0 * 2.0}) + "\n")
    assert stop_line_reached(log_path=log, phase="D1c", extra_hours=0.0) is None


# --- The scorer ----------------------------------------------------------------------------------


def test_the_wider_bounds_take_the_lower_lower_and_the_higher_upper_bound() -> None:
    """A contrast is read through the wider of its bootstrap and t intervals."""
    result = {"bootstrap_lower": -5.0, "bootstrap_upper": -1.0, "t_lower": -6.0, "t_upper": 0.5}
    assert wider_bounds(result=result) == (-6.0, 0.5)


def _summary(root: Path, arm: str, month: str, seed: int, *, capped: bool) -> None:
    folder = root / "chains" / arm / month / f"s{seed}"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"steps": [{"epoch_limit": capped}, {}]}))


def test_the_share_of_chains_at_the_epoch_cap_is_counted_on_the_first_step(
    tmp_path: Path,
) -> None:
    """Two of four chains stopped at the cap, so the share is a half."""
    for month, seed, capped in (
        ("2023-01", 0, True),
        ("2023-01", 1, False),
        ("2023-02", 0, True),
        ("2023-02", 1, False),
    ):
        _summary(tmp_path, E200_ARM, month, seed, capped=capped)
    found = epoch_limit_share(
        root=tmp_path, arm=E200_ARM, months=["2023-01", "2023-02"], seeds=(0, 1)
    )
    assert found == {"chains": 4, "capped": 2, "share": 0.5}
    with pytest.raises(FileNotFoundError):
        epoch_limit_share(root=tmp_path, arm=E200_ARM, months=["2023-03"], seeds=(0,))


def _synthetic_losses(*, shift: float) -> pl.DataFrame:
    """Return per-row losses of K1 and K1-E200 over six months, E200 lower by `shift` MW."""
    rng = np.random.default_rng(0)
    months = [f"2023-{number:02d}" for number in range(1, 7)]
    frames = []
    for index, month in enumerate(months):
        first = datetime(2023, index + 1, 1)
        times = [first + timedelta(hours=hour) for hour in range(48)]
        base = rng.uniform(300, 500, size=48)
        for system, offset in (("k1", 0.0), (E200_ARM, -shift)):
            frames.extend(
                pl.DataFrame(
                    {
                        "origin": "09utc",
                        "system": system,
                        "seed": seed,
                        "time": times,
                        "month": month,
                        "ae": base + offset + rng.normal(0, 3, size=48),
                    }
                )
                for seed in (0, 1)
            )
    return pl.concat(frames)


def test_d_c4_is_k1_e200_minus_k1_and_reports_the_epoch_cap_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scorer writes `D-C4` with a negative estimate where K1-E200 has the lower error."""
    losses = _synthetic_losses(shift=20.0)
    monkeypatch.setattr(e00799_d1_score, "gather", lambda **_: (losses, pl.DataFrame()))
    monkeypatch.setattr(
        e00799_d1_score,
        "epoch_limit_share",
        lambda **_: {"chains": 123, "capped": 100, "share": 100 / 123},
    )
    settings = GB_799_D1
    e00799_d1_score.score_d1c(settings=settings, root=tmp_path, source=tmp_path)
    written = json.loads((tmp_path / "scores" / "d1_e200.json").read_text())
    result = written["D-C4"]
    assert D_C4.treatment == E200_ARM
    assert result["treatment"] == E200_ARM
    assert result["reference"] == "k1"
    assert result["level_pct"] == 95.0
    assert result["estimate"] == pytest.approx(-20.0, abs=1.0)
    assert result["wider_upper"] < 0
    assert result["lower_bound_on_more_training"] is True
    assert written["exploratory"] is True
