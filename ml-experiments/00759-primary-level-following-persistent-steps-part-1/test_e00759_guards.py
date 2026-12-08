# ruff: noqa: E501, E402, D103
"""Experiment 759: guard tests for the imported names, look-ahead guards, sealed gate, and k1 copy.

The tests run on the CPU. A test that needs `torch` skips where it is absent (CI has none). The tests
read no stored forecast and fit nothing.
"""

import ast
import difflib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00759_common as paths
import e00759_level as level
import numpy as np
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "common", "level", "stats", "score", "gate", "sealed", "banks", "reach", "gallery", "charts",
    "train", "k1", "bankp", "run",
)  # fmt: skip
TORCH_MODULES: Final[frozenset[str]] = frozenset(
    {
        "train",
        "k1",
        "bankp",
        "run",
        "score",
        "gate",
        "charts",
        "reach",
        "banks",
        "sealed",
        "gallery",
    }
)
EXPERIMENT_MODULE: Final[re.Pattern[str]] = re.compile(r"^e00\d{3}_")


def need_torch() -> None:
    """Skip the test where `torch` is absent."""
    pytest.importorskip("torch")


# --- imports -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODULES)
def test_imported_attributes_exist(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every `module.attr` or `from module import attr` that a script takes from an `e00*` module exists."""
    if name in TORCH_MODULES:
        need_torch()
    monkeypatch.setattr(sys, "argv", ["pytest"])
    tree = ast.parse((FOLDER / f"e00759_{name}.py").read_text())
    aliases: dict[str, str] = {}
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if EXPERIMENT_MODULE.match(alias.name) and not alias.name.startswith("e00759_"):
                    aliases[alias.asname or alias.name] = alias.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and EXPERIMENT_MODULE.match(node.module)
            and not node.module.startswith("e00759_")
        ):
            try:
                module = importlib.import_module(node.module)
            except SystemExit:  # a module that parses the command line at import
                continue
            missing.extend(
                f"{node.module}.{a.name}" for a in node.names if not hasattr(module, a.name)
            )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        ):
            try:
                module = importlib.import_module(aliases[node.value.id])
            except SystemExit:
                continue
            if not hasattr(module, node.attr):
                missing.append(f"{aliases[node.value.id]}.{node.attr}")
    assert not missing, missing


def test_attribute_list_exists() -> None:
    """The common module's list of attributes taken from earlier experiments all exist (CPU modules)."""
    need_torch()
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)


def test_torch_attribute_list_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Experiment 591's arm module parses `A1 fit` at import, then sets the command line of experiment 574's."""
    need_torch()
    monkeypatch.setenv("E00704_ARM", "drop")
    monkeypatch.setattr(sys, "argv", ["e00591_arm.py", "A1", "fit"])
    importlib.import_module("e00591_arm")
    paths.check_imports(attributes=paths.TORCH_ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)


def test_no_workstation_home_paths() -> None:
    """No script or shell file of the folder names a path under the maintainer home folder."""
    home = "/hom" + "e/" + "jack"
    for path in FOLDER.iterdir():
        if path.suffix in {".py", ".sh"}:
            assert home not in path.read_text(), path.name


@pytest.mark.parametrize("script", ["e00759_chain.sh", "run_e00759.sh"])
def test_shell_scripts_parse(script: str) -> None:
    done = subprocess.run(
        ["bash", "-n", str(FOLDER / script)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_pythonpath_folders_exist_and_hold_this_folder() -> None:
    names = (FOLDER / "pythonpath_folders.txt").read_text().split()
    assert paths.SLUG in names
    assert all((FOLDER.parent / n).is_dir() for n in names), [
        n for n in names if not (FOLDER.parent / n).is_dir()
    ]
    imported = {
        m.group(1)[1:]
        for f in FOLDER.glob("e00759_*.py")
        for m in re.finditer(r"^\s*(?:import|from) (e00\d{3})_", f.read_text(), re.MULTILINE)
        if not m.group(1).startswith("e00759")
    }
    folders = {n[:5] for n in names}
    for number in imported:
        assert number in folders, number


# --- the safe data folder ----------------------------------------------------------------------


def test_data_folder_refuses_earlier_experiments(tmp_path: Path) -> None:
    paths.assert_safe_data_dir(data_dir=tmp_path / "00759-x")
    for forbidden in paths.FORBIDDEN_FOLDERS:
        with pytest.raises(Exception, match=forbidden):
            paths.assert_safe_data_dir(data_dir=tmp_path / f"{forbidden}-some-experiment")


# --- look-ahead --------------------------------------------------------------------------------


def test_onset_never_within_a_day_of_the_origin() -> None:
    """No drawn onset exceeds origin minus 48 half-hours, over many epochs."""
    n = 2000
    origin = np.repeat(np.arange(n // 4) * 48 + 5000, 4)
    lead = np.tile(np.arange(4), n // 4) * 5
    day = np.minimum(origin + lead + 48 - 96, origin - paths.CAP_STEPS)
    week = day - 6 * 48
    table = level.build_run_table(
        primary=np.zeros(n, dtype=np.int64), origin_idx=origin.astype(np.int64),
        day_idx=day.astype(np.int64), week_idx=week.astype(np.int64),
        day_visible=np.ones(n, dtype=bool), week_visible=np.ones(n, dtype=bool),
        is_val=np.zeros(n, dtype=bool),
    )  # fmt: skip
    for epoch in range(20):
        draw = level.draw_epoch(
            table=table, rng=np.random.default_rng([epoch, paths.STEP_SEED_TAG]), placebo_rng=None
        )
        runs = np.flatnonzero(draw.inject)
        assert (draw.onset[runs] <= table.run_origin_idx[runs] - paths.CAP_STEPS).all()


def test_only_two_lag_columns_are_named() -> None:
    assert paths.DAY_LAG_COLUMN == 37
    assert paths.WEEK_LAG_COLUMN == 40
    assert {paths.DAY_MISSING_COLUMN, paths.WEEK_MISSING_COLUMN} == {38, 41}


def test_predict_phase_refuses_to_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    need_torch()
    import e00759_train as train

    n = 40
    context = level.RowContext(
        primary=np.zeros(n, dtype=np.int64), origin_idx=np.full(n, 3000, dtype=np.int64),
        day_idx=np.full(n, 2000, dtype=np.int64), week_idx=np.full(n, 1500, dtype=np.int64),
        day_visible=np.ones(n, dtype=bool), week_visible=np.ones(n, dtype=bool),
        is_val=np.zeros(n, dtype=bool), lag_std=np.ones(2), target_std=np.ones(n),
    )  # fmt: skip
    plan = train.make_plan(context=context, stage=2, seed=0, kind="linked")
    monkeypatch.setenv("E00677_PHASE", "fit")
    shifts, stats = train.draw_for_epoch(plan=plan, epoch=0, device="cpu")
    assert set(shifts) == {"add_day", "add_week", "add_z"}
    assert "step_draw_seconds" in stats
    monkeypatch.setenv("E00677_PHASE", "predict")
    with pytest.raises(RuntimeError, match="predict phase"):
        train.draw_for_epoch(plan=plan, epoch=0, device="cpu")


def test_train_selftest() -> None:
    need_torch()
    import e00759_train as train

    train.selftest()


# --- the copy of experiment 677's k1 -----------------------------------------------------------


def test_k1_copy_differs_only_in_marked_blocks_and_two_deletions() -> None:
    """Outside the `# E00759 PATCH` blocks the copy equals experiment 677's file, minus two deletions."""
    original = next(FOLDER.parent.glob("00677*/e00677_k1.py")).read_text().splitlines()
    kept, inside = [], False
    for line in (FOLDER / "e00759_k1.py").read_text().splitlines():
        if "# E00759 PATCH" in line:
            inside = True
        elif "# E00759 END" in line:
            inside = False
        elif not inside:
            kept.append(line)
    changes = [
        d for d in difflib.unified_diff(original, kept, lineterm="", n=0)
        if d[:1] in {"+", "-"} and d[:3] not in {"+++", "---"} and d[1:].strip()
    ]  # fmt: skip
    added = [c for c in changes if c.startswith("+")]
    removed = [c for c in changes if c.startswith("-")]
    assert not added, added
    text = "\n".join(removed)
    assert 'choices=("fit", "pretrain", "step2")' in text
    assert "assert set(MINE.months)" in text
    assert len(removed) == 1 + 14, removed


# --- the failure record ------------------------------------------------------------------------


def test_record_failure_writes_the_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "FAILURE_DIR", tmp_path / "failures")
    error = ValueError("deliberate")
    paths.record_failure(label="unit", error=error)
    (written,) = (tmp_path / "failures").glob("unit_*.json")
    record = json.loads(written.read_text())
    assert record["exception"] == "ValueError: deliberate"
    assert any("deliberate" in line for line in record["traceback"])


def test_run_script_rejects_a_bad_arm(tmp_path: Path) -> None:
    need_torch()
    env = os.environ | {"E00759_ARM": "nonsense", "E00759_DATA_DIR": str(tmp_path / "00759-data")}
    done = subprocess.run(
        [sys.executable, str(FOLDER / "e00759_run.py"), "e00759_k1.py"],
        capture_output=True, text=True, env=env, check=False, cwd=FOLDER,
    )  # fmt: skip
    assert done.returncode == paths.EXIT_FAILED, done.stderr[-500:]


# --- the sealed gate ---------------------------------------------------------------------------


def git(*, repo: Path, args: list[str]) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def test_sealed_marker_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo=repo, args=["init", "-q", "-b", "main"])
    relative = "dev/verdict_dev.json"
    verdict = tmp_path / "verdict_dev.json"
    marker = tmp_path / "sealed_commit.txt"
    (repo / "dev").mkdir()
    (repo / relative).write_text('{"a": 1}\n')
    git(repo=repo, args=["add", "."])
    git(repo=repo, args=["commit", "-q", "-m", "verdict"])
    good = git(repo=repo, args=["rev-parse", "HEAD"])
    args = {
        "repo": repo,
        "marker": marker,
        "verdict": verdict,
        "committed_verdict_relative": relative,
    }

    assert "does not exist" in str(paths.sealed_marker_problem(**args))  # no marker
    marker.write_text(good)
    assert "does not exist" in str(paths.sealed_marker_problem(**args))  # no data-folder verdict
    verdict.write_text('{"a": 1}\n')
    assert paths.sealed_marker_problem(**args) is None
    verdict.write_text('{"a": 2}\n')
    assert "differs" in str(paths.sealed_marker_problem(**args))  # mismatched verdict
    verdict.write_text('{"a": 1}\n')
    marker.write_text("0" * 40)
    assert "does not exist" in str(paths.sealed_marker_problem(**args))  # unknown commit
    git(repo=repo, args=["checkout", "-q", "-b", "other"])
    (repo / "x").write_text("x")
    git(repo=repo, args=["add", "."])
    git(repo=repo, args=["commit", "-q", "-m", "other"])
    other = git(repo=repo, args=["rev-parse", "HEAD"])
    git(repo=repo, args=["checkout", "-q", "main"])
    marker.write_text(other)
    assert "not an ancestor" in str(paths.sealed_marker_problem(**args))  # not an ancestor of HEAD
    marker.write_text("")
    assert "empty" in str(paths.sealed_marker_problem(**args))


def test_require_sealed_marker_exits_without_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(paths, "SEALED_MARKER", tmp_path / "none.txt")
    with pytest.raises(SystemExit) as raised:
        paths.require_sealed_marker()
    assert raised.value.code == paths.EXIT_SEALED


def test_code_fingerprint_is_stable() -> None:
    assert paths.code_sha256() == paths.code_sha256()
    assert len(paths.code_sha256()) == 64


def test_gallery_check() -> None:
    import e00759_gallery as gallery

    gallery.check()


def toy_plan() -> tuple[Any, Any]:
    import e00759_train as train

    n = 600
    rng = np.random.default_rng(0)
    origin = np.repeat(np.arange(n // 6) * 48 + 5000, 6).astype(np.int64)
    day = origin - 48 - rng.integers(0, 3, size=n) * 48
    context = level.RowContext(
        primary=np.zeros(n, dtype=np.int64), origin_idx=origin, day_idx=day, week_idx=day - 288,
        day_visible=np.ones(n, dtype=bool), week_visible=rng.random(n) > 0.5,
        is_val=np.zeros(n, dtype=bool), lag_std=np.ones(2), target_std=np.ones(n),
    )  # fmt: skip
    return train, train.make_plan(context=context, stage=3, seed=0, kind="linked")


def test_pattern_record_holds_both_patterns_and_the_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    need_torch()
    monkeypatch.setenv("E00677_PHASE", "fit")
    train, plan = toy_plan()
    n = len(plan.context.primary)
    aux = np.full((n, 2), np.nan, dtype=np.float32)
    aux[::3, 0] = 0.1  # the temporary bank shifts only the day lag, on every third row
    record = train.pattern_record(plan=plan, aux=aux)  # ty: ignore[invalid-argument-type]
    assert record["lag_patterns_temporary"] == {"day only": 1.0, "week only": 0.0, "both": 0.0}
    assert sum(record["lag_patterns_persistent"].values()) == pytest.approx(1.0)  # ty: ignore[unresolved-attribute]
    assert 0.0 <= record["pattern_overlap"] <= 1.0  # ty: ignore[unsupported-operator]
    assert np.isnan(train.pattern_record(plan=plan, aux=None)["pattern_overlap"])  # ty: ignore[invalid-argument-type]


def test_arm_p2_is_not_wired() -> None:
    need_torch()
    import e00759_train as train

    with pytest.raises(NotImplementedError):
        train.make_train(e=object(), arm="P2")


def test_sealed_scorer_refuses_when_a_verdict_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    need_torch()
    import e00759_score as score
    import e00759_sealed as sealed

    sealed_dir = tmp_path / "sealed"
    sealed_dir.mkdir()
    (sealed_dir / "sealed_verdict.json").write_text("{}")
    monkeypatch.setattr(paths, "sealed_marker_problem", lambda: None)
    monkeypatch.setattr(paths, "SEALED_DIR", sealed_dir)
    monkeypatch.setattr(
        score, "process_refit", lambda **_: pytest.fail("the sealed block was scored")
    )
    with pytest.raises(SystemExit) as raised:
        sealed.main()
    assert raised.value.code == paths.EXIT_SEALED
    assert "exists" in capsys.readouterr().err


def test_stale_gate_files_are_only_the_gate_seeds_under_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    work = paths.chain_work(arm="P0", refit="2026-04")
    fits = paths.fit_path(arm="P0", refit="2026-04", seed=0).parent
    models = fits.parent.parent / "models" / "P5"
    keep = [
        work / "pretrained_x" / "2026-04_s0.pt",
        fits / "2026-04_d0_s3.parquet",
        models / "2026-04_d3_s7.pt",
        fits / "2026-02_d0_s0.parquet",
    ]
    drop = [
        work / "step2" / "P5" / "2026-04_s1.pt",
        fits / "2026-04_d0_s0.parquet",
        fits / "2026-04_d0_s2.empty",
        models / "2026-04_d9_s2.pt",
    ]
    for path in [*keep, *drop]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    found = set(paths.stale_gate_files())
    assert set(drop) == found
    assert not found & set(keep)


def test_gate_files_problem(tmp_path: Path) -> None:
    fit = tmp_path / "fit.parquet"
    fit.write_text("abc")
    import hashlib

    recorded = {"mtime": fit.stat().st_mtime, "sha256": hashlib.sha256(b"abc").hexdigest()}
    gate = {"started_at": recorded["mtime"] - 10, "fit_files": {str(fit): recorded}}
    assert paths.gate_files_problem(gate=gate) is None
    assert "older" in str(
        paths.gate_files_problem(gate=gate | {"started_at": recorded["mtime"] + 10})
    )
    fit.write_text("abd")
    assert "changed" in str(paths.gate_files_problem(gate=gate))
    fit.unlink()
    assert "no longer exists" in str(paths.gate_files_problem(gate=gate))


def test_fallback_fit_count() -> None:
    need_torch()
    import e00759_gate as gate

    assert gate.FALLBACK_P0_FITS == 37


def test_gate_shape_and_files_reject_incomplete_gates(tmp_path: Path) -> None:
    fit = tmp_path / "fit.parquet"
    fit.write_text("abc")
    import hashlib

    recorded = {"mtime": fit.stat().st_mtime, "sha256": hashlib.sha256(b"abc").hexdigest()}
    full = {
        "smoke": False,
        "refit": paths.GATE_REFIT,
        "seeds": [{"seed": s} for s in paths.GATE_SEEDS],
        "started_at": recorded["mtime"] - 1,
        "fit_files": {str(tmp_path / f"f{s}"): recorded for s in paths.GATE_SEEDS},
    }
    assert paths.gate_shape_problem(gate=full) is None
    for change in (
        {"smoke": True},
        {"refit": "2026-02"},
        {"seeds": [{"seed": 0}]},
        {"started_at": None},
        {"fit_files": {}},
    ):
        assert paths.gate_shape_problem(gate=full | change) is not None, change
    assert paths.gate_files_problem(gate=full | {"fit_files": {}}) is not None
    assert paths.gate_files_problem(gate=full | {"started_at": None}) is not None
    assert "e00759_gate.py" in paths.FINGERPRINT_FILES


@pytest.mark.parametrize(
    ("l1", "l2", "fired"),
    [
        (0.06, 0.06, True),
        (0.06, 0.05, False),  # strictly above: 0.05 does not count
        (0.05, 0.06, False),
        (0.06, -0.2, False),
        (-0.1, -0.1, False),
    ],
)
def test_interim_futility_rule_and_json(
    l1: float, l2: float, fired: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    need_torch()
    from types import SimpleNamespace

    import e00759_score as score

    monkeypatch.setattr(paths, "SCORE_DIR", tmp_path)
    monkeypatch.setattr(score, "process_refit", lambda **_: None)
    monkeypatch.setattr(score, "load_parts", lambda **_: [])
    monkeypatch.setattr(score, "group_masks", lambda: {"six": "six", "eight": "eight"})
    values = {"six": l1, "eight": l2}
    monkeypatch.setattr(
        score,
        "contrast_input",
        lambda *, mask, **_: SimpleNamespace(
            totals=np.array([values[mask] * 10]), counts=np.array([10.0])
        ),
    )
    code = score.interim(refits=["2025-11", "2026-02"])
    assert code == (paths.EXIT_FUTILITY if fired else 0)
    written = json.loads((tmp_path / "interim.json").read_text())
    assert written["fired"] is fired
    assert written["L1"] == pytest.approx(l1)
    assert written["L2"] == pytest.approx(l2)
    assert written["threshold"] == paths.FUTILITY
    assert {"time_utc", "git_head"} <= set(written)


def test_phases_check_the_interim_file() -> None:
    text = (FOLDER / "run_e00759.sh").read_text()
    for phase, required in (
        ("fit_p0_new", False),
        ("fit_rest", True),
        ("fit_p1l", False),
        ("banks", False),
        ("score_dev", True),
    ):
        start = text.index(f"start_phase {phase} ")
        line = text[start : text.index("\n", text.index("check_interim", start))]
        assert line.endswith("check_interim require" if required else "check_interim"), phase


def test_dev_scorer_refuses_to_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    need_torch()
    import e00759_score as score

    monkeypatch.setattr(paths, "DEV_VERDICT", tmp_path / "verdict_dev.json")
    monkeypatch.setattr(paths, "SEALED_MARKER", tmp_path / "sealed_commit.txt")
    score.refuse_overwrite()  # neither exists: no exit
    (tmp_path / "verdict_dev.json").write_text("{}")
    with pytest.raises(SystemExit) as raised:
        score.refuse_overwrite()
    assert raised.value.code == paths.EXIT_FAILED
    assert "exists" in capsys.readouterr().err
    (tmp_path / "verdict_dev.json").unlink()
    (tmp_path / "sealed_commit.txt").write_text("abc")
    with pytest.raises(SystemExit) as raised:
        score.refuse_overwrite()
    assert raised.value.code == paths.EXIT_SEALED


def test_read_blockers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    need_torch()
    import e00759_stats as stats

    monkeypatch.setattr(paths, "GATE_PATH", tmp_path / "gate.json")
    monkeypatch.setattr(paths, "SCORE_DIR", tmp_path)
    assert stats.read_blockers() == (False, False)
    (tmp_path / "gate.json").write_text('{"passed": false}')
    (tmp_path / "interim.json").write_text('{"fired": true}')
    assert stats.read_blockers() == (True, True)
    (tmp_path / "gate.json").write_text('{"passed": true}')
    (tmp_path / "interim.json").write_text('{"fired": false}')
    assert stats.read_blockers() == (False, False)


# --- the scorer's contract rows at the early refits --------------------------------------------


def synthetic_native(*, rows_of: dict[int, int], drop_valid: dict[int, int] | None = None) -> Any:
    """Return a native frame: series -> rows per run (678 = a full run), two origins at 09:00 UTC."""
    from datetime import UTC, datetime, timedelta

    import polars as pl

    frames = []
    for series, n in rows_of.items():
        for day in (1, 2):
            origin = datetime(2025, 3, day, 9, tzinfo=UTC)
            valid = [origin + timedelta(minutes=30 * k) for k in range(n)]
            if drop_valid and series in drop_valid and day == 1:
                del valid[drop_valid[series]]
            frame = pl.DataFrame({"valid_time": valid}).with_columns(
                time_series_id=pl.lit(series, dtype=pl.Int64),
                power_fcst_init_time=pl.lit(origin).cast(pl.Datetime("us", "UTC")),
                valid_time=pl.col("valid_time").cast(pl.Datetime("us", "UTC")),
                **{
                    q: pl.lit(0.1 * i + series * 0.01, dtype=pl.Float64)
                    for i, q in enumerate(
                        [
                            "q01",
                            "q05",
                            "q10",
                            "q25",
                            "q40",
                            "q50",
                            "q60",
                            "q75",
                            "q90",
                            "q95",
                            "q99",
                        ]
                    )
                },
            )
            frames.append(frame)
    return pl.concat(frames)


@pytest.fixture
def small_site(monkeypatch: pytest.MonkeyPatch) -> None:
    need_torch()
    import e00759_score as score
    import polars as pl

    site = pl.DataFrame(
        {
            "label": ["D2", "D3", "D15", "D18"],
            "time_series_id": [1, 2, 12, 13],
            "capacity_mw": [10.0, 5.0, 3.0, 4.0],
        }
    )
    monkeypatch.setattr(score.sc, "site_map", lambda: site)
    monkeypatch.setattr(
        score.x667, "capacity_mw", lambda: site.select("time_series_id", "capacity_mw")
    )


def test_early_refit_drops_ragged_report_only_primaries(small_site: None) -> None:
    import e00759_score as score

    native = synthetic_native(rows_of={1: 678, 2: 678, 12: 2, 13: 400})
    out = score.contract_rows_scored(native=native, refit="2025-03")
    assert sorted(out["time_series_id"].unique().to_list()) == [1, 2]
    assert set(out.group_by("time_series_id", "power_fcst_init_time").len()["len"]) == {672}


def test_early_refit_raises_for_a_ragged_scored_primary_or_a_late_refit(small_site: None) -> None:
    import e00759_score as score

    ragged = synthetic_native(rows_of={1: 678, 2: 650, 12: 2, 13: 400})
    with pytest.raises(AssertionError, match="ragged"):
        score.contract_rows_scored(native=ragged, refit="2025-03")
    missing = synthetic_native(rows_of={1: 678, 12: 678, 13: 678})
    with pytest.raises(AssertionError, match="scored Primaries present"):
        score.contract_rows_scored(native=missing, refit="2025-03")
    complete = synthetic_native(rows_of={1: 678, 2: 678, 12: 678, 13: 678})
    with pytest.raises(AssertionError, match="dropped only at"):
        score.contract_rows_scored(native=complete, refit="2025-11")


def test_known_gap_is_allowed_only_where_listed(
    small_site: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    need_torch()
    from datetime import UTC, datetime, timedelta

    import e00759_score as score

    native = synthetic_native(rows_of={1: 678, 2: 678}, drop_valid={2: 100})
    with pytest.raises(AssertionError, match="ragged"):
        score.contract_rows_scored(native=native, refit="2025-03")
    gap = datetime(2025, 3, 1, 9, tzinfo=UTC) + timedelta(minutes=30 * 100)
    monkeypatch.setitem(score.KNOWN_GAPS, ("2025-03", 2), frozenset({gap}))
    out = score.contract_rows_scored(native=native, refit="2025-03")
    assert out.height == 2 * 2 * 672 - 1


def test_real_gap_entry_is_d14_at_2025_03() -> None:
    need_torch()
    import e00759_score as score

    assert set(score.KNOWN_GAPS) == {("2025-03", 16)}
