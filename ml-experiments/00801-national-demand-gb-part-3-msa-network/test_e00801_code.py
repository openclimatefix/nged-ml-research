# ruff: noqa: E402 - sys.path is set first
"""Tests of experiment 801's settings, gate, launcher helpers, scorer decisions, and imports.

The tests read no data file and need no `torch`; a module that imports `torch` is skipped by the
import test where `torch` is absent.
"""

import ast
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

import e00801_gate
import e00801_launch
from e00801_score import futility_gate, verdict
from e00801_settings import (
    APPROVAL_FILE,
    COMPARISON_STOP_LINE_GPU_HOURS,
    GB_801,
    MAIN_STOP_LINE_GPU_HOURS,
    SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS,
    SCREEN_STOP_LINE_GPU_HOURS,
    STAGES,
    plan_jobs,
)

CODE_DIR = Path(__file__).resolve().parent


def interval(*, lower: float, upper: float) -> dict[str, float]:
    """Return a contrast whose bootstrap and t intervals are the same."""
    return {
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": lower,
        "t_upper": upper,
    }


BELOW = interval(lower=-30.0, upper=-5.0)
ZERO = interval(lower=-10.0, upper=10.0)
ABOVE = interval(lower=5.0, upper=30.0)
PENDING = {"pending": "the chains of Q and K"}


# --- settings -----------------------------------------------------------------------------------


def test_plan_counts_match_the_plan() -> None:
    """The three stages hold 36, 111, and 222 chains, and the stages' own counts agree."""
    counts = {
        phase: len(plan_jobs(settings=GB_801, phase=phase))
        for phase in ("screen", "main", "comparison")
    }
    assert counts == {"screen": 36, "main": 111, "comparison": 222}
    assert {stage.name: stage.chains for stage in STAGES} == counts


def test_main_and_comparison_cover_disjoint_months_and_the_first_job_is_m() -> None:
    """Stage B and stage C use the 37 months outside the screen; the first chain is arm m."""
    screen = {job.month for job in plan_jobs(settings=GB_801, phase="screen")}
    main = {job.month for job in plan_jobs(settings=GB_801, phase="main")}
    comparison = {job.month for job in plan_jobs(settings=GB_801, phase="comparison")}
    assert len(main) == 37
    assert main == comparison
    assert not main & screen
    assert plan_jobs(settings=GB_801, phase="screen")[0].arm == "m"


def test_stop_lines_are_the_plans() -> None:
    """The stop lines are 5, 15, 18 (shared), and 26 GPU-process-hours."""
    assert (
        SCREEN_STOP_LINE_GPU_HOURS,
        MAIN_STOP_LINE_GPU_HOURS,
        SCREEN_AND_MAIN_STOP_LINE_GPU_HOURS,
        COMPARISON_STOP_LINE_GPU_HOURS,
    ) == (5.0, 15.0, 18.0, 26.0)


# --- the verdict --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("c1", "c2", "plain", "expected"),
    [
        (BELOW, BELOW, BELOW, "supported"),
        (ZERO, BELOW, BELOW, "small gain"),
        (BELOW, ZERO, BELOW, "partly supported"),
        (ZERO, ZERO, BELOW, "partly supported"),
        (BELOW, ABOVE, BELOW, "inconclusive"),
        (ZERO, ZERO, ABOVE, "refuted"),
        (ZERO, ZERO, ZERO, "inconclusive"),
        (BELOW, PENDING, BELOW, "partly supported"),
        (ZERO, None, BELOW, "partly supported"),
        (ZERO, PENDING, ZERO, "inconclusive"),
        (ZERO, PENDING, ABOVE, "refuted"),
    ],
)
def test_verdict_mapping(*, c1: dict, c2: dict | None, plain: dict, expected: str) -> None:
    """The verdict follows the plan; without Q it is at most partly supported."""
    assert verdict(c1=c1, c2=c2, plain=plain) == expected


def test_verdict_needs_both_intervals_to_agree() -> None:
    """A bootstrap bound below zero with a t bound above zero is not below zero."""
    split = {"bootstrap_lower": -9.0, "bootstrap_upper": -1.0, "t_lower": -20.0, "t_upper": 4.0}
    assert verdict(c1=split, c2=BELOW, plain=BELOW) == "small gain"


def test_the_gate_advances_only_near_k1_with_few_failures() -> None:
    """M within 1.2 times K1's MAE and at most 5% failed chains advance."""
    ok = futility_gate(m_mae_mw=1100.0, k1_mae_mw=1000.0, failed_chains=1, total_chains=36)
    assert ok["advance"]
    far = futility_gate(m_mae_mw=1300.0, k1_mae_mw=1000.0, failed_chains=0, total_chains=36)
    assert not far["advance"]
    assert len(far["reasons"]) == 1
    failing = futility_gate(m_mae_mw=1000.0, k1_mae_mw=1000.0, failed_chains=2, total_chains=36)
    assert not failing["advance"]
    assert failing["failed_share"] == pytest.approx(2 / 36)
    nothing = futility_gate(m_mae_mw=None, k1_mae_mw=1000.0, failed_chains=36, total_chains=36)
    assert not nothing["advance"]
    assert nothing["m_over_k1_mae"] is None
    assert len(nothing["reasons"]) == 2


# --- the gate -----------------------------------------------------------------------------------


def test_the_gate_has_a_pinned_hash_for_every_imported_file_and_each_matches_the_disk() -> None:
    """The imported files of experiments 799, 778, 713, 559, and 397 equal the pinned commit."""
    assert e00801_gate.changed_imports() == []
    assert len(e00801_gate.PINNED_IMPORT_HASHES) == 14
    assert all(name.startswith("e00799_") for name in list(e00801_gate.PINNED_IMPORT_HASHES)[:10])
    found = e00801_gate.imported_hashes()
    assert found == e00801_gate.PINNED_IMPORT_HASHES


def test_an_edited_or_missing_imported_file_is_found_and_changes_the_chain_fingerprint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One changed byte in an imported file refuses the phase and turns finished chains foreign."""
    original = dict(e00801_gate.imported_hashes())
    edited = {**original, "e00799_world.py": "0" * 64}
    assert e00801_gate.changed_imports(imported=edited) == ["e00799_world.py"]
    missing = {name: digest for name, digest in original.items() if name != "e00799_score.py"}
    assert e00801_gate.changed_imports(imported=missing) == ["e00799_score.py"]
    before = e00801_gate.code_fingerprint()
    monkeypatch.setattr(e00801_gate, "imported_hashes", lambda **_: edited)
    assert e00801_gate.code_fingerprint() != before
    monkeypatch.setattr(e00801_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.py").write_text("x = 1\n")
    folder = e00801_gate.experiment_dir(settings=GB_801) / "review"
    folder.mkdir(parents=True)
    body = json.dumps({"scripts": e00801_gate.script_hashes(code_dir=code)})
    for marker in e00801_gate.MARKERS:
        (folder / f"{marker}.json").write_text(body)
    with pytest.raises(e00801_gate.GateError, match=r"e00799_world\.py"):
        e00801_gate.require_markers(settings=GB_801, code_dir=code)
    monkeypatch.undo()
    folder = tmp_path / "chains" / "m" / "2025-01" / "s0"
    folder.mkdir(parents=True)
    (folder / "done.json").write_text(json.dumps({"fingerprint": "stale"}))
    assert e00801_gate.foreign_chains(root=tmp_path) == {"chains/m/2025-01/s0": "stale"}


def test_exit_codes_are_distinct_and_nonzero() -> None:
    """A failed chain, a busy GPU, a stop line, a refused phase, and a refused gate differ."""
    codes = [
        e00801_gate.EXIT_GATE,
        e00801_gate.EXIT_CHAIN_FAILED,
        e00801_gate.EXIT_GPU_BUSY,
        e00801_gate.EXIT_STOP_LINE,
        e00801_gate.EXIT_PHASE_REFUSED,
    ]
    assert len(set(codes)) == len(codes)
    assert 0 not in codes


def test_markers_need_every_review_and_every_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing marker or a changed script stops the gate; matching markers pass."""
    monkeypatch.setattr(e00801_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.py").write_text("x = 1\n")
    folder = e00801_gate.experiment_dir(settings=GB_801) / "review"
    folder.mkdir(parents=True)
    with pytest.raises(e00801_gate.GateError, match="missing"):
        e00801_gate.require_markers(settings=GB_801, code_dir=code)
    body = json.dumps({"scripts": e00801_gate.script_hashes(code_dir=code)})
    for marker in e00801_gate.MARKERS:
        (folder / f"{marker}.json").write_text(body)
    e00801_gate.require_markers(settings=GB_801, code_dir=code)
    (code / "a.py").write_text("x = 2\n")
    with pytest.raises(e00801_gate.GateError, match=r"a\.py"):
        e00801_gate.require_markers(settings=GB_801, code_dir=code)
    (code / "a.py").write_text("x = 1\n")
    (code / "b.py").write_text("y = 1\n")
    with pytest.raises(e00801_gate.GateError, match=r"b\.py"):
        e00801_gate.require_markers(settings=GB_801, code_dir=code)


def test_fingerprint_changes_with_any_hash() -> None:
    """The fingerprint is a function of every file's hash."""
    first = e00801_gate.fingerprint(hashes={"a.py": "1", "b.py": "2"})
    assert first == e00801_gate.fingerprint(hashes={"b.py": "2", "a.py": "1"})
    assert first != e00801_gate.fingerprint(hashes={"a.py": "1", "b.py": "3"})


def test_comparison_approval_file(tmp_path: Path) -> None:
    """Only a file holding approved true approves stage C."""
    assert not e00801_gate.comparison_approved(root=tmp_path)
    path = tmp_path / APPROVAL_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"approved": False}))
    assert not e00801_gate.comparison_approved(root=tmp_path)
    path.write_text("not json")
    assert not e00801_gate.comparison_approved(root=tmp_path)
    path.write_text(json.dumps({"approved": True}))
    assert e00801_gate.comparison_approved(root=tmp_path)


def test_sealed_months_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    """A sealed month exits with the gate's code unless `--sealed` was given."""
    first = GB_801.base.country.sealed_from_month
    with pytest.raises(SystemExit) as stopped:
        e00801_gate.check_months(settings=GB_801, months=[first], sealed=False)
    assert stopped.value.code == e00801_gate.EXIT_GATE
    e00801_gate.check_months(settings=GB_801, months=[first], sealed=True)
    e00801_gate.check_months(settings=GB_801, months=["2025-01"], sealed=False)
    assert "sealed" in capsys.readouterr().err


# --- the launcher -------------------------------------------------------------------------------


def write_log(*, path: Path, lines: list[tuple[str, str, float]]) -> None:
    """Write a time log of (phase, device, seconds) lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for phase, device, seconds in lines:
            handle.write(json.dumps({"phase": phase, "device": device, "seconds": seconds}) + "\n")


def test_logged_gpu_hours_counts_only_cuda(tmp_path: Path) -> None:
    """CPU lines do not count towards the GPU-process-hours."""
    log = tmp_path / "time_log.jsonl"
    write_log(
        path=log,
        lines=[("screen", "cuda", 3600.0), ("screen", "cpu", 7200.0), ("main", "cuda", 1800.0)],
    )
    assert e00801_launch.logged_gpu_hours(log_path=log) == pytest.approx(1.5)
    assert e00801_launch.logged_gpu_hours(log_path=log, phase="screen") == pytest.approx(1.0)


def test_stop_lines(tmp_path: Path) -> None:
    """Each stage stops at its own line, and the screen and main stage share the 18-hour line."""
    log = tmp_path / "time_log.jsonl"
    hour = 3600.0
    write_log(path=log, lines=[("screen", "cuda", 4.0 * hour), ("main", "cuda", 10.0 * hour)])
    assert e00801_launch.stop_line_reached(log_path=log, phase="screen", extra_hours=0.0) is None
    assert e00801_launch.stop_line_reached(log_path=log, phase="screen", extra_hours=1.0)
    assert e00801_launch.stop_line_reached(log_path=log, phase="main", extra_hours=0.0) is None
    shared = e00801_launch.stop_line_reached(log_path=log, phase="main", extra_hours=4.0)
    assert shared is not None
    assert "shared" in shared
    own = e00801_launch.stop_line_reached(log_path=log, phase="main", extra_hours=5.0)
    assert own is not None
    assert e00801_launch.stop_line_reached(log_path=log, phase="smoke", extra_hours=99.0) is None
    comparison = tmp_path / "comparison.jsonl"
    write_log(path=comparison, lines=[("comparison", "cuda", 25.0 * hour)])
    assert (
        e00801_launch.stop_line_reached(log_path=comparison, phase="comparison", extra_hours=0.0)
        is None
    )
    assert e00801_launch.stop_line_reached(log_path=comparison, phase="comparison", extra_hours=1.0)


def test_phases_are_refused_until_their_gate(tmp_path: Path) -> None:
    """A real phase needs the look-ahead report, main the screen, and the comparison approval."""
    assert e00801_launch.refuse_phase(root=tmp_path, phase="screen", smoke=True) is None
    assert "09utc.json" in (e00801_launch.refuse_phase(root=tmp_path, phase="screen") or "")
    report = tmp_path / "lookahead" / "09utc.json"
    report.parent.mkdir()
    report.write_text(json.dumps(lookahead_report()))
    assert e00801_launch.refuse_phase(root=tmp_path, phase="screen") is None
    assert "screen.json" in (e00801_launch.refuse_phase(root=tmp_path, phase="main") or "")
    screen = tmp_path / "scores" / "screen.json"
    screen.parent.mkdir()
    screen.write_text(json.dumps({"advance": False}))
    assert "does not advance" in (e00801_launch.refuse_phase(root=tmp_path, phase="main") or "")
    screen.write_text(json.dumps({"advance": True}))
    assert e00801_launch.refuse_phase(root=tmp_path, phase="main") is None
    assert e00801_launch.refuse_phase(root=tmp_path, phase="comparison")
    approval = tmp_path / APPROVAL_FILE
    approval.parent.mkdir()
    approval.write_text(json.dumps({"approved": True}))
    assert e00801_launch.refuse_phase(root=tmp_path, phase="comparison") is None
    report.write_text(json.dumps(lookahead_report(violations=3)))
    assert "violation" in (e00801_launch.refuse_phase(root=tmp_path, phase="comparison") or "")


def lookahead_report(**changes: object) -> dict[str, object]:
    """Return a clean look-ahead report of the full window under the current code."""
    return {
        "violations": 0,
        "limit_months": None,
        "fingerprint": e00801_gate.lookahead_fingerprint(),
        **changes,
    }


def test_a_partial_or_stale_lookahead_report_does_not_clear_a_stage(tmp_path: Path) -> None:
    """A report of `--limit-months`, a report with no such field, and a stale one are refused."""
    report = tmp_path / "lookahead" / "09utc.json"
    report.parent.mkdir()
    for changes, wanted in (
        ({"limit_months": 1}, "part of the development window"),
        ({"fingerprint": "0" * 64}, "other code"),
        ({"fingerprint": None}, "other code"),
    ):
        report.write_text(json.dumps(lookahead_report(**changes)))
        assert wanted in (e00801_launch.refuse_phase(root=tmp_path, phase="screen") or "")
    old = lookahead_report()
    del old["limit_months"]
    report.write_text(json.dumps(old))
    assert "part of" in (e00801_launch.refuse_phase(root=tmp_path, phase="screen") or "")
    report.write_text(json.dumps(lookahead_report()))
    assert e00801_launch.refuse_phase(root=tmp_path, phase="screen") is None


def test_the_lookahead_fingerprint_covers_the_world_and_the_imports_but_not_the_scorer() -> None:
    """Only the world, the settings, the look-ahead script, and the pinned imports invalidate it."""
    assert set(e00801_gate.LOOKAHEAD_FILES) == {
        "e00801_lookahead.py",
        "e00801_settings.py",
        "e00801_world.py",
    }
    now = e00801_gate.lookahead_fingerprint()
    assert now == e00801_gate.lookahead_fingerprint()
    assert now != e00801_gate.code_fingerprint()


def test_fits_starting_line() -> None:
    """The line names the fit count, the projected hours, the stop line, the caps, and the cores."""
    line = e00801_launch.fits_starting_line(phase="screen", n_fits=36, memory_gb=2.5, workers=1)
    assert line.startswith("Fits starting: 36 fits in stage screen")
    assert "projected 4.10 GPU-process-hours" in line
    assert "stop line 5" in line
    assert "2.5 GB GPU memory cap" in line
    assert "cores" in line


def test_launcher_exit_codes() -> None:
    """A failed chain wins over the stop line; a clean phase exits 0."""
    assert e00801_launch.launcher_exit_code(failed=1, stopped=True) == e00801_gate.EXIT_CHAIN_FAILED
    assert e00801_launch.launcher_exit_code(failed=0, stopped=True) == e00801_gate.EXIT_STOP_LINE
    assert e00801_launch.launcher_exit_code(failed=0, stopped=False) == 0


def test_one_worker_and_chain_memory() -> None:
    """The launcher runs one GPU process, and a chain's cap is its share less the CUDA context."""
    assert e00801_launch.MAX_WORKERS == 1
    assert e00801_launch.chain_memory_gb(gpu_share_gb=3.0, workers=1) == pytest.approx(2.5)


# --- imports ------------------------------------------------------------------------------------


def imported_names() -> list[tuple[str, str, str]]:
    """Return (file, module, name) for every `from module import name` of the experiment's files."""
    found = []
    for path in sorted(CODE_DIR.glob("e00801_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.extend((path.name, node.module, alias.name) for alias in node.names)
    return found


@pytest.mark.parametrize(("file", "module", "name"), imported_names())
def test_every_imported_attribute_exists(*, file: str, module: str, name: str) -> None:
    """Each name a script takes from another module exists there (a typo fails every chain)."""
    try:
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name == "torch":
            pytest.skip("torch is not installed")
        raise
    assert hasattr(loaded, name) or importlib.util.find_spec(f"{module}.{name}"), (
        f"{file} imports {name} from {module}, which has no such attribute"
    )


def test_script_basenames_are_unique_across_the_repository() -> None:
    """No two scripts under `studies/` or `ml-experiments/` share a basename."""
    root = CODE_DIR.parents[1]
    names: dict[str, int] = {}
    for folder in ("studies", "ml-experiments"):
        for path in (root / folder).rglob("*.py"):
            names[path.name] = names.get(path.name, 0) + 1
    ours = {path.name for path in CODE_DIR.glob("*.py")}
    assert not [name for name in ours if names[name] > 1]


def test_no_workstation_path_in_the_scripts() -> None:
    """A script names no absolute path under /home/jack."""
    for path in CODE_DIR.glob("*.py"):
        if path.name == Path(__file__).name:
            continue
        assert "/home/jack" not in path.read_text(), path.name


def test_the_chain_fingerprint_ignores_the_scripts_a_chain_does_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edit to the scorer, the report, the launcher, or a test leaves finished chains valid."""
    real = e00801_gate.script_hashes()
    before = e00801_gate.code_fingerprint()
    for name in ("e00801_score.py", "e00801_report.py", "e00801_launch.py", "test_e00801_code.py"):
        monkeypatch.setattr(
            e00801_gate, "script_hashes", lambda name=name: {**real, name: "0" * 64}
        )
        assert e00801_gate.code_fingerprint() == before
    monkeypatch.setattr(e00801_gate, "script_hashes", lambda: {**real, "e00801_world.py": "0" * 64})
    assert e00801_gate.code_fingerprint() != before
    assert set(e00801_gate.CHAIN_FILES) <= set(real)
