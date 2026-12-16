# ruff: noqa: D103, ANN001, E402 - tests name themselves; sys.path is set first
"""Tests of experiment 804's arms, advance rule, gate, sized network, and training settings.

The tests build small synthetic tensors and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import ast
import importlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00804_paths import add_to_sys_path

add_to_sys_path()

import e00804_gate
import e00804_launch
from e00804_settings import (
    ADVANCE_MARGIN_MW,
    ARM_NAMES,
    CONFIRM_MONTHS,
    ONE_CHANGE_ARMS,
    SCREEN_MONTHS,
    SEEDS,
    SweepArm,
    arm_by_name,
    arm_fingerprint,
    choose,
    combine,
    plan_jobs,
)

CODE_DIR = Path(__file__).resolve().parent
K1 = SweepArm("k1", "reference", "K1")


def test_arm_counts_and_months() -> None:
    assert len(ONE_CHANGE_ARMS) == 13
    assert len(set(ARM_NAMES)) == 14
    assert len(SCREEN_MONTHS) == 4
    assert len(CONFIRM_MONTHS) == 37
    assert not set(SCREEN_MONTHS) & set(CONFIRM_MONTHS)
    assert len(plan_jobs(phase="S1")) == 13 * 4 * len(SEEDS)
    assert len(plan_jobs(phase="S2")) == 4 * len(SEEDS)
    assert len(plan_jobs(phase="C", confirm_arms=("enc128", "combined"))) == 2 * 37 * len(SEEDS)
    with pytest.raises(ValueError, match="needs the arms"):
        plan_jobs(phase="C")


def test_each_arm_changes_only_what_its_label_says() -> None:
    defaults = SweepArm("k1", "reference", "K1")
    for arm in ONE_CHANGE_ARMS:
        changed = [
            key
            for key in ("enc_hidden", "enc_layers", "mixer_hidden", "mixer_layers", "embedding",
                        "dropout", "lr_scale", "weight_decay", "batch", "step1_max_epochs")
            if getattr(arm, key) != getattr(defaults, key)
        ]  # fmt: skip
        assert changed, arm.name
        assert len(changed) <= 2, arm.name
    assert arm_by_name(name="lr-down").step1_max_epochs == 200
    assert K1.steps[0].max_epochs == 100
    assert not K1.resizes
    assert arm_by_name(name="emb16").resizes
    assert not arm_by_name(name="drop0").resizes
    assert arm_by_name(name="lr-up").steps[1].lr == pytest.approx(4e-4)


def test_combined_arm_takes_every_changed_setting_once_per_axis() -> None:
    kept = (arm_by_name(name="enc128"), arm_by_name(name="drop20"), arm_by_name(name="wd-up"))
    combined = combine(kept=kept)
    assert (combined.enc_hidden, combined.dropout, combined.weight_decay) == (128, 0.2, 1e-2)
    assert combined.mixer_hidden == 64
    with pytest.raises(ValueError, match="share an axis"):
        combine(kept=(arm_by_name(name="drop0"), arm_by_name(name="drop20")))


def _row(arm: str, axis: str, diff: float, below: int) -> dict:
    return {"arm": arm, "axis": axis, "difference_mw": diff, "months_below_k1": below,
            "advances": diff <= -ADVANCE_MARGIN_MW and below >= 3}  # fmt: skip


def test_choose_keeps_best_per_axis_and_needs_two_axes_to_combine() -> None:
    rows = [
        _row("enc128", "width", -30.0, 4),
        _row("mix128", "width", -40.0, 3),
        _row("drop0", "dropout", -25.0, 2),  # fewer than 3 months below K1
        _row("lr-up", "learning rate", -19.0, 4),  # under the margin
    ]
    record = choose(rows=rows)
    assert record["kept"] == ["mix128"]
    assert record["best_single"] == "mix128"
    assert record["combined"] is None
    assert record["confirm"] == ["mix128"]
    rows.append(_row("wd-up", "weight decay", -22.0, 4))
    record = choose(rows=rows)
    assert record["kept"] == ["mix128", "wd-up"]
    assert record["combined"]["mixer_hidden"] == 128
    assert record["combined"]["weight_decay"] == 1e-2
    assert choose(rows=[_row("a", "width", -1.0, 4)])["confirm"] == []


def test_gate_refuses_without_markers_and_with_a_changed_pin(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(e00804_gate, "experiment_dir", lambda: tmp_path)
    with pytest.raises(e00804_gate.GateError, match="missing"):
        e00804_gate.require_markers()
    (tmp_path / "review").mkdir()
    for marker in e00804_gate.MARKERS:
        body = {"scripts": e00804_gate.script_hashes()}
        (tmp_path / "review" / f"{marker}.json").write_text(json.dumps(body))
    monkeypatch.setattr(e00804_gate, "check_tables_hash", lambda: None)
    monkeypatch.setattr(e00804_gate, "check_pins", lambda: ["00799-x/e00799_world.py"])
    with pytest.raises(e00804_gate.GateError, match="pins"):
        e00804_gate.require_markers()
    monkeypatch.setattr(e00804_gate, "check_pins", list)
    e00804_gate.require_markers()
    (tmp_path / "review" / "smoke_review.json").write_text(json.dumps({"scripts": {"a.py": "0"}}))
    with pytest.raises(e00804_gate.GateError, match="changed"):
        e00804_gate.require_markers()


def test_pins_match_the_disk_and_the_import_closure_is_pinned() -> None:
    pytest.importorskip("torch")
    pins = e00804_gate.pinned_hashes()
    assert any(name.endswith("e00799_world.py") for name in pins)
    assert e00804_gate.check_pins() == [], "run `python e00804_gate.py pin` after the review"
    for module in ("e00804_chain", "e00804_launch", "e00804_report", "e00804_figures"):
        importlib.import_module(module)
    closure = e00804_gate.disk_hashes(files=e00804_gate.import_closure())
    assert set(closure) <= set(pins), sorted(set(closure) - set(pins))
    assert len(pins) < 60, "only the imported modules are pinned"


def test_every_imported_attribute_exists() -> None:
    """Every `from module import name` of the 804 scripts names an attribute that exists."""
    pytest.importorskip("torch")
    for path in sorted(CODE_DIR.glob("e00804_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("e00"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"


def test_stage_s1_needs_a_passed_reproduction_check(tmp_path) -> None:
    assert "repro" in str(e00804_launch.refuse_phase(root=tmp_path, phase="S1"))
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "repro.json").write_text(json.dumps({"passed": False}))
    assert "repro" in str(e00804_launch.refuse_phase(root=tmp_path, phase="S1"))
    (tmp_path / "scores" / "repro.json").write_text(json.dumps({"passed": True}))
    assert e00804_launch.refuse_phase(root=tmp_path, phase="S1") is None
    assert e00804_launch.refuse_phase(root=tmp_path, phase="repro") is None


def test_the_launcher_pins_the_screen_files_at_the_first_stage_c_launch(tmp_path) -> None:
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text("{}")
    assert e00804_launch.record_inputs(root=tmp_path, phase="C") is None
    (tmp_path / "scores" / "screen.json").write_text('{"confirm": ["enc128"]}')
    assert "screen_json_sha256" in str(e00804_launch.record_inputs(root=tmp_path, phase="C"))


def test_a_chain_left_running_by_a_killed_launcher_is_logged(tmp_path) -> None:
    (tmp_path / "logs").mkdir()
    marker = {"phase": "S1", "arm": "enc128", "month": "2025-07", "seed": 0, "device": "cuda",
              "start": "2026-12-14T10:00:00+00:00"}  # fmt: skip
    (tmp_path / "logs" / "running.json").write_text(json.dumps(marker))
    log = tmp_path / "logs" / "time_log.jsonl"
    e00804_launch.log_killed_chain(root=tmp_path, log_path=log)
    assert json.loads(log.read_text())["exit_code"] == -9
    assert not (tmp_path / "logs" / "running.json").exists()


def test_launcher_refuses_a_stage_before_its_screen(tmp_path) -> None:
    assert "missing" in str(e00804_launch.refuse_phase(root=tmp_path, phase="C"))
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"confirm": [], "combined": None}))
    assert "nothing to confirm" in str(e00804_launch.refuse_phase(root=tmp_path, phase="C"))
    assert "no combined arm" in str(e00804_launch.refuse_phase(root=tmp_path, phase="S2"))


def test_stop_line_counts_cuda_hours_only(tmp_path) -> None:
    log = tmp_path / "time_log.jsonl"
    lines = [
        {"phase": "S1", "device": "cuda", "seconds": 5.0 * 3600},
        {"phase": "S1", "device": "cpu", "seconds": 99 * 3600},
    ]
    log.write_text("\n".join(json.dumps(line) for line in lines))
    assert e00804_launch.logged_gpu_hours(log_path=log, phase="S1") == pytest.approx(5.0)
    assert "stop line" in str(e00804_launch.stop_reason(log_path=log, phase="S1"))
    assert e00804_launch.stop_reason(log_path=log, phase="S2") is None


def test_a_chain_finished_under_other_arm_settings_is_unfinished(tmp_path) -> None:
    folder = tmp_path / "chain"
    folder.mkdir()
    arm = arm_by_name(name="drop0")
    done = {"fingerprint": e00804_gate.code_fingerprint(), "arm_sha": arm_fingerprint(arm=arm)}
    (folder / "done.json").write_text(json.dumps(done))
    assert e00804_gate.chain_finished(folder=folder, arm_sha=arm_fingerprint(arm=arm))
    other = arm_fingerprint(arm=arm_by_name(name="drop20"))
    assert not e00804_gate.chain_finished(folder=folder, arm_sha=other)
    (folder / "done.json").write_text(json.dumps({**done, "fingerprint": "older code"}))
    assert not e00804_gate.chain_finished(folder=folder, arm_sha=arm_fingerprint(arm=arm))


def test_stage_c_waits_for_the_combined_arms_screen(tmp_path) -> None:
    (tmp_path / "scores").mkdir()
    record = {"confirm": ["enc128"], "combined": {"enc_hidden": 128}}
    (tmp_path / "scores" / "screen.json").write_text(json.dumps(record))
    assert "not scored" in str(e00804_launch.refuse_phase(root=tmp_path, phase="C"))
    record["combined_row"] = {"advances": False}
    (tmp_path / "scores" / "screen.json").write_text(json.dumps(record))
    assert e00804_launch.refuse_phase(root=tmp_path, phase="C") is None


def test_stage_r_needs_the_reference_to_be_named_804(tmp_path) -> None:
    assert "reference_source" in str(e00804_launch.refuse_phase(root=tmp_path, phase="R"))
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "reference_source.json").write_text(json.dumps({"source": "804"}))
    assert e00804_launch.refuse_phase(root=tmp_path, phase="R") is None
    assert len(plan_jobs(phase="R")) == 41 * len(SEEDS)
    assert len(plan_jobs(phase="repro")) == 1


def _marker(root, *, pid: int, start: str) -> None:
    (root / "logs").mkdir(exist_ok=True)
    marker = {"phase": "repro", "arm": "k1-ns", "month": "2025-07", "seed": 0, "device": "cuda",
              "start": start, "launcher_pid": pid}  # fmt: skip
    (root / "logs" / "running.json").write_text(json.dumps(marker))


def test_a_relaunch_long_after_a_kill_adds_no_hours_to_the_stop_lines(tmp_path) -> None:
    long_ago = "2020-01-01T00:00:00+00:00"
    _marker(tmp_path, pid=2**22 + 1, start=long_ago)  # a pid that is not running
    log = tmp_path / "logs" / "time_log.jsonl"
    e00804_launch.log_killed_chain(root=tmp_path, log_path=log)
    entry = json.loads(log.read_text())
    assert entry["exit_code"] == -9
    assert entry["seconds"] == 0.0
    assert e00804_launch.stop_reason(log_path=log, phase="repro") is None


def test_a_killed_chains_line_ends_at_its_newest_staging_file(tmp_path) -> None:
    start = datetime.now(tz=UTC) - timedelta(seconds=60)
    _marker(tmp_path, pid=2**22 + 1, start=start.isoformat())
    staging = tmp_path / "chains" / "k1-ns" / "2025-07" / ".s0.123.tmp"
    staging.mkdir(parents=True)
    (staging / "model_ens.pt").write_bytes(b"x")
    log = tmp_path / "logs" / "time_log.jsonl"
    e00804_launch.log_killed_chain(root=tmp_path, log_path=log)
    assert 59 < json.loads(log.read_text())["seconds"] < 120


def test_a_marker_of_a_live_launcher_is_left_alone(tmp_path) -> None:
    import os

    _marker(tmp_path, pid=os.getppid(), start="2026-12-14T10:00:00+00:00")
    log = tmp_path / "logs" / "time_log.jsonl"
    e00804_launch.log_killed_chain(root=tmp_path, log_path=log)
    assert not log.exists()
    assert (tmp_path / "logs" / "running.json").exists()


def test_sigterm_raises_interrupted_in_the_launcher() -> None:
    import os
    import signal

    old = signal.signal(signal.SIGTERM, e00804_launch._raise_interrupted)
    try:
        with pytest.raises(e00804_launch.Interrupted):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, old)
