# ruff: noqa: E501, E402
"""Experiment 757: guard tests for the constant-scaled solar column (CPU).

The tests run on the CPU, read no stored forecast, and fit nothing. A test that needs `torch` or
experiment 397's network module skips where either is absent (CI has neither). They cover the
root binding that keeps every write out of experiments 753 and 755, the constant and the rows that
may enter it, the patch that writes the constant into the last B1 column, the constant table and
its loaders, the review markers and exit codes, the scorer, the report's verdict map, the
anonymisation scan, and the imported names.
"""

import argparse
import ast
import importlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00755_common as common755  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import e00757_common as mine
import numpy as np
import polars as pl
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "common",
    "fit",
    "gate",
    "score",
    "report",
    "checks",
    "shift",
    "perfold",
    "figures",
)
LIGHT_MODULES: Final[frozenset[str]] = frozenset({"common"})
"""The modules whose imports need neither `torch` nor the plotting stack."""
REUSED_PREFIXES: Final[tuple[str, ...]] = ("e00753_", "e00740_", "e00755_", "e00757_")
FORBIDDEN_IMPORTS: Final[tuple[str, ...]] = (
    "e00755_posthoc",
    "e00755_audit_",
    "e00755_score",
    "e00755_report",
)
N_BASE_B1: Final[int] = 5
CUT: Final[datetime] = datetime(2026, 3, 1, tzinfo=UTC)
HOUR_US: Final[int] = 3_600_000_000
DAY_US: Final[int] = 24 * HOUR_US


def us(*, t: datetime) -> int:
    """Return a UTC datetime as microseconds."""
    return int(t.timestamp() * 1_000_000)


def origin_index(*, when: datetime) -> int:
    """Return the grid index of a time on experiment 607's half-hour grid."""
    return int((when.timestamp() * 1e6 - s755.GRID_START_US) // s755.STEP_US)


def import_or_skip(name: str) -> ModuleType:
    """Return `e00757_<name>`, or skip where `torch` or experiment 397's network module is absent."""
    if name not in LIGHT_MODULES:
        pytest.importorskip("torch")
        pytest.importorskip("e00397_models")
    return importlib.import_module(f"e00757_{name}")


# --- imports, paths, and shell scripts -----------------------------------------------------------


@pytest.mark.parametrize("name", MODULES)
def test_imported_attributes_exist(name: str) -> None:
    """Every attribute a script takes from an `e00753_*`, `e00740_*`, `e00755_*`, or `e00757_*` module exists."""
    if name not in LIGHT_MODULES:
        pytest.importorskip("torch")
        pytest.importorskip("e00397_models")
    tree = ast.parse((FOLDER / f"e00757_{name}.py").read_text())
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(REUSED_PREFIXES):
                    aliases[alias.asname or alias.name] = alias.name
    missing = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        ):
            module = importlib.import_module(aliases[node.value.id])
            if not hasattr(module, node.attr):
                missing.append(f"{aliases[node.value.id]}.{node.attr}")
    assert not missing, missing


def test_never_imports_experiment_755_writers() -> None:
    """No script imports experiment 755's posthoc, audit, scorer, or report modules."""
    offenders = []
    for path in FOLDER.glob("e00757_*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path.name}: {n}" for n in names if n.startswith(FORBIDDEN_IMPORTS)]
    assert not offenders, offenders


def test_no_script_uses_experiment_755_writers_through_an_alias() -> None:
    """No script reaches 755's `write_paths_frozen*` or `log_phase*` through `common755`, `s755`, or `f755`."""
    offenders = [
        f"{path.name}: {node.value.id}.{node.attr}"
        for path in FOLDER.glob("e00757_*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in {"common755", "s755", "f755"}
        and node.attr.startswith(("write_paths_frozen", "log_phase"))
    ]
    assert not offenders, offenders


def test_no_workstation_home_paths() -> None:
    """No script or shell file of the folder names a path under the maintainer home folder."""
    home = "/hom" + "e/" + "jack"
    for path in FOLDER.iterdir():
        if path.suffix in {".py", ".sh"}:
            assert home not in path.read_text(), path.name


@pytest.mark.parametrize("script", ["gpu.sh", "run_fits.sh", "run_score.sh"])
def test_shell_scripts_parse(script: str) -> None:
    """Each launcher script is valid bash."""
    result = subprocess.run(
        ["bash", "-n", str(FOLDER / script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_exit_codes_are_distinct_and_wired() -> None:
    """The nine exit codes differ, and the launcher and the chains name them."""
    codes = {
        "failed": mine.FAILED_EXIT,
        "gate": mine.GATE_FAILED_EXIT,
        "marker": mine.MISSING_MARKER_EXIT,
        "busy": mine.GPU_BUSY_EXIT,
        "memory": mine.GPU_MEMORY_EXIT,
        "hours": mine.GPU_HOURS_STOP_EXIT,
        "nan": mine.NAN_LOSS_EXIT,
        "constants": mine.CONSTANTS_EXIT,
        "scorer": mine.SCORER_GATE_EXIT,
    }
    assert sorted(codes.values()) == [3, 4, 5, 75, 76, 77, 78, 79, 80]
    launcher = (FOLDER / "gpu.sh").read_text()
    for code in ("exit 75", "exit 76", "79", "80", "78"):
        assert code in launcher
    assert "exit 77" in (FOLDER / "run_fits.sh").read_text()
    assert "exit 4" in (FOLDER / "run_fits.sh").read_text()
    assert "source ml-experiments/00524*/env.sh" in launcher
    assert "E755_ROOT" in launcher
    assert "E757_SMOKE" in launcher
    assert "E755_SMOKE" in launcher
    assert "taskset -c 8-15" in launcher
    assert "4000" in launcher
    assert "0|3|4|5|76|78|79|80) exit $code" in launcher


# --- the root binding ----------------------------------------------------------------------------


def clean_environment(*, monkeypatch: pytest.MonkeyPatch, root: Path, arm: str | None) -> None:
    """Set the variables `bind_root` reads to a non-smoke run's, with `monkeypatch` restoring them."""
    monkeypatch.delenv("E757_SMOKE", raising=False)
    monkeypatch.delenv("E755_SMOKE", raising=False)
    monkeypatch.delenv("E753_SMOKE", raising=False)
    monkeypatch.setenv("E755_ROOT", str(root))
    monkeypatch.setenv("E753_ROOT", "placeholder")
    monkeypatch.setattr(common755, "OUTPUT_DIR", root)
    if arm is None:
        monkeypatch.delenv("E00740_ROOT", raising=False)
    else:
        monkeypatch.setenv("E00740_ROOT", str(root / arm))


def test_bind_root_points_every_helper_at_this_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    """After `bind_root`, the roots of experiments 753 and 755 are this experiment's."""
    clean_environment(monkeypatch=monkeypatch, root=mine.DATA_DIR, arm="K")
    root = mine.bind_root(arm="K")
    assert root == mine.DATA_DIR.resolve()
    assert s755.top_root().resolve() == mine.DATA_DIR.resolve()
    assert s755.top_root().resolve() != s755.DATA_DIR.resolve()
    assert Path(__import__("os").environ["E753_ROOT"]).resolve() == mine.DATA_DIR.resolve()


def test_bind_root_refuses_experiment_755s_data_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """An `E755_ROOT` that names experiment 755's folder, or a stale `OUTPUT_DIR`, is refused."""
    clean_environment(monkeypatch=monkeypatch, root=s755.DATA_DIR, arm=None)
    with pytest.raises(mine.RootError, match="755"):
        mine.bind_root()
    clean_environment(monkeypatch=monkeypatch, root=mine.DATA_DIR, arm=None)
    monkeypatch.setattr(common755, "OUTPUT_DIR", s755.DATA_DIR)
    with pytest.raises(mine.RootError, match="OUTPUT_DIR"):
        mine.bind_root()


def test_bind_root_refuses_a_wrong_arm_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """`E00740_ROOT` must be the named arm's folder under this experiment's root."""
    clean_environment(monkeypatch=monkeypatch, root=mine.DATA_DIR, arm="K1")
    with pytest.raises(mine.RootError, match="E00740_ROOT"):
        mine.bind_root(arm="K")
    monkeypatch.setenv("E00740_ROOT", str(s755.DATA_DIR / "S1"))
    with pytest.raises(mine.RootError, match="E00740_ROOT"):
        mine.bind_root(arm="K1")


def test_smoke_root_must_be_inside_scratch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A smoke run refuses a root outside `.claude/scratch`, and a 755 smoke flag without this experiment's."""
    scratch = mine.SMOKE_SCRATCH.resolve()
    clean_environment(monkeypatch=monkeypatch, root=scratch, arm=None)
    monkeypatch.setenv("E757_SMOKE", "1")
    monkeypatch.setenv("E755_SMOKE", "1")
    assert mine.bind_root() == scratch
    monkeypatch.setattr(mine, "SMOKE_SCRATCH", tmp_path / "elsewhere")
    with pytest.raises(mine.RootError, match="scratch"):
        mine.bind_root()
    monkeypatch.undo()
    clean_environment(monkeypatch=monkeypatch, root=mine.DATA_DIR, arm=None)
    monkeypatch.setenv("E755_SMOKE", "1")
    with pytest.raises(mine.RootError, match="E757_SMOKE"):
        mine.bind_root()


def test_listing_guard_sees_a_change_under_experiments_753_and_755(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file that appears, changes, or vanishes anywhere under `00753-*` or `00755-*` fails the guard."""
    monkeypatch.setattr(mine, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    folder = tmp_path / "00755-x" / "deep"
    folder.mkdir(parents=True)
    (folder / "a.txt").write_text("a")
    with mine.listing_guard():
        pass
    with pytest.raises(Exception, match="changed"), mine.listing_guard():
        (folder / "b.txt").write_text("b")
    with pytest.raises(Exception, match="changed"), mine.listing_guard():
        (folder / "a.txt").write_text("longer")
    with pytest.raises(Exception, match="changed"), mine.listing_guard():
        (folder / "a.txt").unlink()
    (tmp_path / "00999-other").mkdir()
    with mine.listing_guard():
        (tmp_path / "00999-other" / "c.txt").write_text("not watched")


def test_listing_guard_still_checks_when_the_body_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A body that raises after changing a file raises the isolation error, chained from the body's error."""
    monkeypatch.setattr(mine, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    folder = tmp_path / "00755-x"
    folder.mkdir()

    def body_that_changes_a_file_then_fails() -> None:
        with mine.listing_guard():
            (folder / "b.txt").write_text("b")
            msg = "body failed"
            raise ValueError(msg)

    def body_that_fails() -> None:
        with mine.listing_guard():
            msg = "body failed"
            raise ValueError(msg)

    with pytest.raises(k740.IsolationError, match="changed") as caught:
        body_that_changes_a_file_then_fails()
    assert isinstance(caught.value.__context__, ValueError)
    with pytest.raises(ValueError, match="body failed"):
        body_that_fails()


def test_output_paths_resolve_under_this_experiments_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every output path function resolves under this experiment's root; the read-only sources do not."""
    clean_environment(monkeypatch=monkeypatch, root=mine.DATA_DIR, arm="K")
    mine.bind_root(arm="K")
    root = mine.DATA_DIR.resolve()
    for path in (
        mine.arm_dir(arm="K"),
        mine.arm_dir(arm="K1"),
        mine.seed_dir(arm="K"),
        mine.seed_dir(arm="K1", validation=True),
        mine.constants_file(),
        mine.scores_dir(),
        mine.shift_dir(),
        mine.logs_dir(),
        mine.reviews_dir(),
        mine.model_dir(model="K"),
        s755.paths_file(),
    ):
        assert path.resolve().is_relative_to(root), path
    assert mine.S1_DIR.is_relative_to(s755.E753_DATA)
    assert mine.SP_DIR.is_relative_to(s755.DATA_DIR)
    assert mine.model_dir(model="S1") == mine.S1_DIR
    assert mine.model_dir(model="SP") == mine.SP_DIR
    with pytest.raises(ValueError, match="unknown"):
        mine.model_dir(model="C")


def test_smoke_model_dirs_hold_validation_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a smoke run arm K1 plays S1 and SP, and every folder is a validation folder under scratch."""
    scratch = mine.SMOKE_SCRATCH.resolve()
    clean_environment(monkeypatch=monkeypatch, root=scratch, arm=None)
    monkeypatch.setenv("E757_SMOKE", "1")
    monkeypatch.setenv("E755_SMOKE", "1")
    mine.bind_root()
    assert mine.model_dir(model="S1") == mine.model_dir(model="SP")
    assert mine.model_dir(model="S1") == mine.seed_dir(arm="K1", validation=True)
    assert mine.model_dir(model="K") == mine.seed_dir(arm="K", validation=True)
    for model in ("S1", "SP", "K"):
        assert mine.model_dir(model=model).is_relative_to(scratch)


WRITE_WORDS: Final[tuple[str, ...]] = (
    "write",
    "mkdir",
    "unlink",
    "rename",
    "copy",
    "replace(",
    "touch",
    "rmtree",
    "open(",
)


def test_read_only_sources_are_never_written() -> None:
    """No line of a script that names `S1_DIR`, `SP_DIR`, or a 755 data path also calls a write."""
    sources = ("S1_DIR", "SP_DIR", "E755_PATHS", "E755_FROZEN", "E755_HEADLINE", "E753_S_KG")
    offenders = []
    for path in FOLDER.glob("e00757_*.py"):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if any(s in line for s in sources) and any(w in line for w in WRITE_WORDS):
                if path.name == "e00757_fit.py" and "copy_verified" in line:
                    continue  # the path table is copied from 755's file into 757's own folder
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, offenders


# --- the constant --------------------------------------------------------------------------------


def test_constant_by_hand_and_when_the_ratio_is_constant() -> None:
    """The constant is the weighted mean of r under weights `w*u`, and equals r when r is constant."""
    r = np.array([0.5, 1.0])
    u = np.array([1.0, 1.0])
    w = np.array([1.0, 3.0])
    assert mine.constant_of(r=r, u=u, w=w) == pytest.approx(0.875)
    assert mine.constant_of(
        r=np.full(5, 0.73), u=np.arange(1.0, 6.0), w=np.ones(5)
    ) == pytest.approx(0.73)


def test_constant_ignores_rows_without_daylight_and_matches_the_weighted_sum() -> None:
    """Rows with u = 0 have no effect, and `sum(w*c*u)` equals `sum(w*r*u)` to 1e-12."""
    rng = np.random.default_rng(0)
    n = 500
    r = rng.uniform(0.5, 1.2, n)
    u = np.where(rng.uniform(size=n) < 0.4, 0.0, rng.uniform(0.0, 1.0, n))
    w = rng.uniform(0.1, 2.0, n)
    c = mine.constant_of(r=r, u=u, w=w)
    assert np.sum(w * c * u) == pytest.approx(np.sum(w * r * u), abs=1e-12, rel=1e-12)
    r_changed = r.copy()
    r_changed[u == 0] = 77.0
    assert mine.constant_of(r=r_changed, u=u, w=w) == c


@pytest.mark.parametrize(
    "bad",
    ["zero_daylight", "nan_r", "nan_u", "inf_w", "negative_w", "negative_u", "length"],
)
def test_constant_refuses_bad_input(bad: str) -> None:
    """Zero daylight weight, a non-finite input, a negative weight or load factor, or unequal lengths raise."""
    r, u, w = np.full(4, 0.9), np.full(4, 0.5), np.ones(4)
    if bad == "zero_daylight":
        u = np.zeros(4)
    elif bad == "nan_r":
        r[1] = np.nan
    elif bad == "nan_u":
        u[2] = np.nan
    elif bad == "inf_w":
        w[0] = np.inf
    elif bad == "negative_w":
        w[3] = -0.1
    elif bad == "negative_u":
        u[0] = -0.5
    else:
        w = np.ones(3)
    with pytest.raises(ValueError, match=r"."):
        mine.constant_of(r=r, u=u, w=w)


def test_stage_names() -> None:
    """Step 2 gets the step-2 constant; every other stage the fine-tune constant."""
    assert mine.stage_of(state_stage="step2") == "step2"
    assert mine.stage_of(state_stage="ft") == "finetune"
    assert mine.stage_of(state_stage="finetune") == "finetune"
    f740 = import_or_skip("fit").f740
    for command, stage in f740.STAGE_OF.items():
        assert mine.stage_of(state_stage=stage) == ("step2" if command == "step2" else "finetune")


# --- the rows that enter the constant ------------------------------------------------------------


def fake_fit_module() -> Any:
    """Return a stand-in for experiment 574's module with its real row selection and a copied embargo rule."""
    c = importlib.import_module("e00510_common")

    def embargoed(*, mr: Any, refit: Any, cut: datetime) -> Any:
        keep = mr.valid_us[refit.index] <= c.us(t=cut) - 3 * c.DAY_US
        return c.Refit(
            refit.index[keep], refit.y[keep], refit.weight[keep], refit.is_val[keep], refit.report
        )

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "fake build_test called"
        raise AssertionError(msg)

    return SimpleNamespace(
        c=SimpleNamespace(
            select_rows=c.select_rows,
            us=c.us,
            CUTOFF_AGE_US=c.CUTOFF_AGE_US,
            Refit=c.Refit,
            DAY_US=c.DAY_US,
            month_start=lambda *, month: datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC),
        ),
        embargoed=embargoed,
        SPEC=SimpleNamespace(sched="3sE", half_life=90.0),
        UNIFORM_HALF_LIFE=1e12,
        data=SimpleNamespace(build_test=fail),
    )


def synthetic_rows() -> tuple[SimpleNamespace, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Return rows of a fold at `CUT`, the index sets of each kind of row, and `r` and `u` per row.

    The kept rows are the first 60. The other sets are rows that must not enter a constant: valid
    time after the cut minus 3.5 hours, origin after the cut, valid time inside the 3-day embargo,
    early-stopping rows, and rows of the test month.
    """
    rng = np.random.default_rng(5)
    cut = us(t=CUT)
    valid, origin, primary, is_val = [], [], [], []
    for i in range(60):
        o = cut - (10 + i % 40) * DAY_US
        valid.append(o + (6 + i % 20) * HOUR_US)
        origin.append(o)
        primary.append(i % 2)
        is_val.append(False)
    groups: dict[str, list[int]] = {}

    def add(*, name: str, valid_us: int, origin_us: int, val: bool, count: int = 4) -> None:
        start = len(valid)
        for j in range(count):
            valid.append(valid_us - j * HOUR_US)
            origin.append(origin_us - j * HOUR_US)
            primary.append(j % 2)
            is_val.append(val)
        groups.setdefault(name, []).extend(range(start, len(valid)))

    add(
        name="valid_after_cut_minus_3.5h",
        valid_us=cut - HOUR_US,
        origin_us=cut - 2 * DAY_US,
        val=False,
    )
    add(name="origin_after_cut", valid_us=cut - 5 * DAY_US, origin_us=cut + DAY_US, val=False)
    add(name="inside_embargo", valid_us=cut - 2 * DAY_US, origin_us=cut - 3 * DAY_US, val=False)
    add(name="early_stopping", valid_us=cut - 20 * DAY_US, origin_us=cut - 21 * DAY_US, val=True)
    add(name="test_month", valid_us=cut + 2 * DAY_US, origin_us=cut + DAY_US, val=False)
    n = len(valid)
    mr = SimpleNamespace(
        valid_us=np.array(valid, dtype=np.int64),
        origin_us=np.array(origin, dtype=np.int64),
        primary=np.array(primary, dtype=np.int64),
        is_val=np.array(is_val, dtype=bool),
        y=rng.normal(size=n).astype(np.float32),
    )
    r = rng.uniform(0.6, 1.0, n)
    u = rng.uniform(0.1, 1.0, n)
    return mr, {k: np.array(v) for k, v in groups.items()}, r, u


def constants_of_rows(
    *, fit: ModuleType, r: np.ndarray, u: np.ndarray
) -> dict[tuple[str, str], float]:
    """Return the constants `constant_rows_of` gives, keyed by stage and series."""
    mr, _groups, _r, _u = synthetic_rows()
    rows = fit.constant_rows_of(
        e=fake_fit_module(), mr=mr, month="2026-03", r=r, u=u, paths_sha256="0" * 64
    )
    return {(row["stage"], row["series"]): row["c"] for row in rows}


def test_constants_ignore_every_row_the_fit_does_not_train_on() -> None:
    """Changing r and u on late, post-origin, embargoed, early-stopping, and test-month rows leaves every c unchanged."""
    fit = import_or_skip("fit")
    _mr, groups, r, u = synthetic_rows()
    base = constants_of_rows(fit=fit, r=r, u=u)
    assert len(base) == 4
    assert set(groups) == {
        "valid_after_cut_minus_3.5h",
        "origin_after_cut",
        "inside_embargo",
        "early_stopping",
        "test_month",
    }
    for name, index in groups.items():
        r_changed, u_changed = r.copy(), u.copy()
        r_changed[index] = 9.0
        u_changed[index] = 7.0
        assert constants_of_rows(fit=fit, r=r_changed, u=u_changed) == base, name
    # A training row does move its constant (the test can fail).
    r_changed = r.copy()
    r_changed[:60] = 0.5
    assert constants_of_rows(fit=fit, r=r_changed, u=u) != base


def test_step2_weights_are_one_and_finetune_weights_halve_every_90_days() -> None:
    """Step 2 weights every kept row 1; the fine-tune's weight is `0.5 ** (age / 90)`."""
    fit = import_or_skip("fit")
    mr, _groups, _r, _u = synthetic_rows()
    e = fake_fit_module()
    step2 = fit.refit_rows(e=e, mr=mr, month="2026-03", stage="step2")
    assert step2.weight.min() > 0.999
    finetune = fit.refit_rows(e=e, mr=mr, month="2026-03", stage="finetune")
    age = (us(t=CUT) - mr.valid_us[finetune.index]) / DAY_US
    assert finetune.weight == pytest.approx((0.5 ** (age / 90)).astype(np.float32))
    assert finetune.report["rows_past_valid_cut"] == 0
    assert finetune.report["rows_past_origin_cut"] == 0
    assert mr.valid_us[finetune.index].max() <= us(t=CUT) - 3 * DAY_US


def test_the_ratio_and_so_the_constant_ignore_path_knots_after_the_refit() -> None:
    """Moving the value of a knot after the refit month changes no training row's ratio."""
    knots = np.array([us(t=datetime(2026, m, 1, tzinfo=UTC)) for m in (1, 2, 3, 4, 5)])
    values = np.array([100.0, 150.0, 200.0, 300.0, 400.0])
    origins = np.array(
        [
            origin_index(when=datetime(2026, 1, 15, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 2, 20, 9, tzinfo=UTC)),
        ]
    )
    refit_us = int(knots[2])
    kwargs = {"primary": np.zeros(2, dtype=np.int64), "origin_idx": origins, "refit_us": refit_us}
    base = s755.ratio_column(paths=[(knots, values), (knots, values)], **kwargs)
    moved = values.copy()
    moved[3:] = 999.0
    again = s755.ratio_column(paths=[(knots, moved), (knots, moved)], **kwargs)
    assert np.array_equal(base, again)


def test_the_per_month_function_never_builds_test_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """`month_constants` and `build_constants` never name `build_test`, and a fake module that refuses test rows is not touched."""
    fit = import_or_skip("fit")
    tree = ast.parse((FOLDER / "e00757_fit.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "month_constants",
            "build_constants",
            "constant_rows_of",
        }:
            assert "build_test" not in ast.unparse(node), node.name
    mr, _groups, r, u = synthetic_rows()
    e = fake_fit_module()
    e.k = SimpleNamespace(build_month=lambda *, month, clean: mr)
    mr.x = np.concatenate([np.zeros((len(r), 2)), r[:, None]], axis=1)
    monkeypatch.setattr(fit, "u_of_rows", lambda *, x: u)
    monkeypatch.setattr(fit.f755, "R_LOG", [])
    grid = np.ones((len(r), 2), dtype=np.float32)
    mr.x = np.concatenate([grid, r[:, None]], axis=1)
    mr.target_idx = np.zeros(len(r), dtype=int)
    monkeypatch.setattr(fit.columns, "solar_columns", lambda *, primary, target_idx: grid)

    def logging_build(*, month: str, clean: np.ndarray) -> Any:
        fit.f755.R_LOG.append((month, mr.primary, mr.target_idx, r))
        return mr

    e.k = SimpleNamespace(build_month=logging_build)
    rows = fit.month_constants(e=e, month="2026-03", clean=np.zeros(1), paths_sha256="0" * 64)
    assert len(rows) == 4
    # A ratio column that differs from the logged ratio, or solar columns that differ from the grid, are refused.
    mr.x = np.concatenate([grid, r[:, None] + 0.1], axis=1)
    with pytest.raises(mine.ConstantsError, match="not arm SP's ratio"):
        fit.month_constants(e=e, month="2026-03", clean=np.zeros(1), paths_sha256="0" * 64)
    mr.x = np.concatenate([grid + 1.0, r[:, None]], axis=1)
    with pytest.raises(mine.ConstantsError, match="solar grid"):
        fit.month_constants(e=e, month="2026-03", clean=np.zeros(1), paths_sha256="0" * 64)
    mr.x = np.concatenate([grid, r[:, None]], axis=1)
    e.k = SimpleNamespace(build_month=lambda *, month, clean: mr)
    with pytest.raises(mine.ConstantsError, match="logged no ratio"):
        fit.month_constants(e=e, month="2026-03", clean=np.zeros(1), paths_sha256="0" * 64)
    e.build_test = e.data.build_test
    fit.install_no_test_rows(e=e)
    with pytest.raises(k740.IsolationError, match="c-build must not build test rows"):
        e.data.build_test()
    with pytest.raises(k740.IsolationError, match="c-build must not build test rows"):
        e.build_test()


# --- the patch -----------------------------------------------------------------------------------


def fake_experiment_574() -> Any:
    """Return a stand-in for experiment 574's module with the attributes the patches use."""
    fake = ModuleType("fake_e00574")
    fake.__dict__.update(
        N_B1=N_BASE_B1,
        COLUMNS=["mean_shortwave", "mean_longwave"],
        KNOTS=4,
        CTX={},
        pretrain_b1_columns=lambda *, month, pre: np.zeros(
            (len(pre.primary), N_BASE_B1), dtype=np.float32
        ),
        finetune_b1_columns=lambda *, month, primary, origin_idx, target_idx: np.zeros(
            (len(primary), N_BASE_B1 + 2), dtype=np.float32
        ),
        k=SimpleNamespace(build_month=lambda *, month, clean: None),
        c=SimpleNamespace(
            month_start=lambda *, month: datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC),
            us=lambda *, t: int(t.timestamp() * 1e6),
        ),
        new_model=None,
        train=lambda **_kwargs: (1, 0.5),
        pretrain_wt=None,
    )
    return fake


def stub_753_patches(monkeypatch: pytest.MonkeyPatch, fit: ModuleType) -> None:
    """Replace experiment 753's patch installer with one that sets what the ratio patch reads."""

    def stub(*, e: Any, args: argparse.Namespace) -> None:
        assert args.arm == "S"
        fit.f753.BASE.update(n_b1=int(e.N_B1), sw_col=0, arm="S")
        fit.f753.CTX753["sw_scale"] = (300.0, 200.0)

    monkeypatch.setattr(fit.f753, "install_patches", stub)
    monkeypatch.setattr(fit.f753, "BASE", dict(fit.f753.BASE))
    monkeypatch.setattr(fit.f753, "CTX753", {})


def table_for(*, months: tuple[str, ...]) -> dict[tuple[str, str], np.ndarray]:
    """Return a constant table whose value names its fold, stage, and primary."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for i, month in enumerate(months):
        out[(month, "step2")] = np.array([0.50 + 0.01 * i, 0.60 + 0.01 * i])
        out[(month, "finetune")] = np.array([0.70 + 0.01 * i, 0.80 + 0.01 * i])
    return out


def test_constant_patch_writes_the_constant_on_training_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training rows get the (fold, stage, primary) constant, rows of the refit month get exactly 1, other columns stay."""
    fit = import_or_skip("fit")
    monkeypatch.setenv("E755_SMOKE", "1")
    stub_753_patches(monkeypatch, fit)
    table = table_for(months=("2026-03",))
    monkeypatch.setattr(mine, "load_constants", lambda *, verify: table)
    experiment = fake_experiment_574()
    fit.install_constant_patch(
        e=experiment, args=argparse.Namespace(arm="K", command="fit", smoke=True)
    )
    origins = np.array(
        [
            origin_index(when=datetime(2026, 1, 20, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 2, 28, 23, 30, tzinfo=UTC)),
            origin_index(when=datetime(2026, 3, 1, 0, tzinfo=UTC)),
            origin_index(when=datetime(2026, 3, 20, 9, tzinfo=UTC)),
        ]
    )
    primary = np.array([0, 1, 0, 1])
    monkeypatch.setitem(fit.f740.STATE, "stage", "step2")
    fit.LOG_ON[0] = False
    step2 = experiment.finetune_b1_columns(
        month="2026-03", primary=primary, origin_idx=origins, target_idx=origins
    )
    assert step2.shape == (4, N_BASE_B1 + 3)
    assert step2[:, -1].tolist() == pytest.approx([0.50, 0.60, 1.0, 1.0])
    assert (step2[:, :-1] == 0).all()
    monkeypatch.setitem(fit.f740.STATE, "stage", "ft")
    finetune = experiment.finetune_b1_columns(
        month="2026-03", primary=primary, origin_idx=origins, target_idx=origins
    )
    assert finetune[:, -1].tolist() == pytest.approx([0.70, 0.80, 1.0, 1.0])
    assert step2[2, -1] == 1.0
    assert step2[3, -1] == 1.0


def test_arm_k1_writes_one_on_every_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arm K1 reads no table and returns exactly 1 on every row, as experiment 755's arm S1 does."""
    fit = import_or_skip("fit")
    monkeypatch.setenv("E755_SMOKE", "1")
    stub_753_patches(monkeypatch, fit)

    def refuse(**_kwargs: object) -> None:
        msg = "arm K1 must not read the constant table"
        raise AssertionError(msg)

    monkeypatch.setattr(mine, "load_constants", refuse)
    experiment = fake_experiment_574()
    fit.install_constant_patch(
        e=experiment, args=argparse.Namespace(arm="K1", command="fit", smoke=True)
    )
    origins = np.array(
        [
            origin_index(when=datetime(2026, 1, 20, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 3, 5, 9, tzinfo=UTC)),
        ]
    )
    monkeypatch.setitem(fit.f740.STATE, "stage", "ft")
    out = experiment.finetune_b1_columns(
        month="2026-03", primary=np.array([0, 1]), origin_idx=origins, target_idx=origins
    )
    assert (out[:, -1] == 1.0).all()
    with pytest.raises(Exception, match=r"pre-train|refus|not"):
        experiment.pretrain_b1_columns(month="2026-03", pre=None)


def test_logged_rows_check_catches_a_wrong_constant() -> None:
    """`check_logged_rows` passes the patch's own output and refuses a perturbed training row or a non-1 test row."""
    fit = import_or_skip("fit")
    table = table_for(months=("2026-03",))
    refit_us = us(t=CUT)
    origins = np.array(
        [
            origin_index(when=datetime(2026, 2, 1, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 3, 9, 9, tzinfo=UTC)),
        ]
    )
    primary = np.array([0, 1])
    good = np.array([0.70, 1.0], dtype=np.float32)
    counts = fit.check_logged_rows(
        calls=[("2026-03", "finetune", primary, origins, good)],
        table=table,
        month="2026-03",
        stage="finetune",
        refit_us=refit_us,
    )
    assert counts == {"training": 1, "other": 1}
    for bad in (np.array([0.71, 1.0], dtype=np.float32), np.array([0.70, 0.9], dtype=np.float32)):
        with pytest.raises(Exception, match="differs"):
            fit.check_logged_rows(
                calls=[("2026-03", "finetune", primary, origins, bad)],
                table=table,
                month="2026-03",
                stage="finetune",
                refit_us=refit_us,
            )
    with pytest.raises(Exception, match="logged for"):
        fit.check_logged_rows(
            calls=[("2026-03", "step2", primary, origins, good)],
            table=table,
            month="2026-03",
            stage="finetune",
            refit_us=refit_us,
        )


# --- the constant table --------------------------------------------------------------------------


def table_rows(*, months: tuple[str, ...], c: float = 0.8) -> list[dict[str, Any]]:
    """Return the rows of a valid constant table."""
    stamp = datetime(2026, 3, 1, tzinfo=UTC)
    return [
        {
            "month": month,
            "stage": stage,
            "series": series,
            "primary": s755.SERIES_OF_PRIMARY.index(series),
            "c": c,
            "c_u2": c,
            "c_mean_r": c,
            "soft_mismatch": 0.0,
            "train_rows": 100,
            "val_rows_excluded": 10,
            "daylight_rows": 50,
            "weight_sum": 100.0,
            "r_min": 0.5,
            "r_max": 1.0,
            "latest_valid_used": stamp,
            "latest_origin_used": stamp,
            "cut": stamp,
            "paths_sha256": "0" * 64,
        }
        for month in months
        for series in mine.SERIES
        for stage in mine.STAGES
    ]


def write_table(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: list[dict[str, Any]]
) -> Path:
    """Write a constant table under `tmp_path` and point the loaders at it."""
    path = tmp_path / "constants.parquet"
    mine.constants_frame(rows=rows).write_parquet(path)
    monkeypatch.delenv("E757_SMOKE", raising=False)
    monkeypatch.setattr(mine, "constants_file", lambda: path)
    monkeypatch.setattr(mine, "reviews_dir", lambda: tmp_path / "reviews")
    (tmp_path / "reviews").mkdir(exist_ok=True)
    return path


def test_load_constants_returns_the_table_in_primary_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A valid 48-row table loads, with each series' constant in the order of the network primaries."""
    rows = table_rows(months=mine.MONTHS)
    rows[0]["c"] = 0.9  # first row: month 0, series 27, step2
    path = write_table(monkeypatch=monkeypatch, tmp_path=tmp_path, rows=rows)
    assert len(rows) == 48
    monkeypatch.setattr(mine, "frozen_paths_body", lambda: {"paths_sha256": "0" * 64})
    (tmp_path / "reviews" / "constants_frozen.ok").write_text(
        json.dumps({"constants_sha256": mine.sha256_of(path=path)})
    )
    table = mine.load_constants(verify=True)
    assert len(table) == 24
    primary_of_27 = s755.SERIES_OF_PRIMARY.index(27)
    assert table[(mine.MONTHS[0], "step2")][primary_of_27] == pytest.approx(0.9)
    assert table[(mine.MONTHS[0], "finetune")].tolist() == [0.8, 0.8]


def test_load_constants_accepts_the_smoke_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A smoke run's table holds the 4 rows of fold 2026-03."""
    write_table(
        monkeypatch=monkeypatch, tmp_path=tmp_path, rows=table_rows(months=(mine.SMOKE_MONTH,))
    )
    monkeypatch.setenv("E757_SMOKE", "1")
    assert set(mine.load_constants(verify=False)) == {
        (mine.SMOKE_MONTH, "step2"),
        (mine.SMOKE_MONTH, "finetune"),
    }
    monkeypatch.delenv("E757_SMOKE")
    with pytest.raises(mine.ConstantsError):
        mine.load_constants(verify=False)


@pytest.mark.parametrize(
    "fault", ["missing_key", "duplicate_key", "nan", "inf", "too_low", "too_high", "extra_row"]
)
def test_load_constants_refuses_a_bad_table(
    fault: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing or repeated key, a non-finite constant, or one outside 0.4 to 1.3 is refused."""
    rows = table_rows(months=mine.MONTHS)
    if fault == "missing_key":
        rows.pop(5)
    elif fault == "duplicate_key":
        rows[5] = {
            **rows[5],
            "month": rows[4]["month"],
            "stage": rows[4]["stage"],
            "series": rows[4]["series"],
        }
    elif fault == "nan":
        rows[3]["c"] = float("nan")
    elif fault == "inf":
        rows[3]["c"] = float("inf")
    elif fault == "too_low":
        rows[3]["c"] = 0.39
    elif fault == "too_high":
        rows[3]["c"] = 1.31
    else:
        rows.append({**rows[0], "month": "2030-01"})
    write_table(monkeypatch=monkeypatch, tmp_path=tmp_path, rows=rows)
    with pytest.raises(mine.ConstantsError):
        mine.load_constants(verify=False)


def test_load_constants_refuses_a_table_that_differs_from_the_frozen_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With `verify`, a missing marker or a different SHA-256 refuses the table."""
    path = write_table(
        monkeypatch=monkeypatch, tmp_path=tmp_path, rows=table_rows(months=mine.MONTHS)
    )
    with pytest.raises(mine.GateError, match="missing"):
        mine.load_constants(verify=True)
    (tmp_path / "reviews" / "constants_frozen.ok").write_text(
        json.dumps({"constants_sha256": "0" * 64})
    )
    with pytest.raises(mine.ConstantsError, match="differs"):
        mine.load_constants(verify=True)
    (tmp_path / "reviews" / "constants_frozen.ok").write_text(
        json.dumps({"constants_sha256": mine.sha256_of(path=path)})
    )
    monkeypatch.setattr(mine, "frozen_paths_body", lambda: {"paths_sha256": "0" * 64})
    assert mine.load_constants(verify=True)
    monkeypatch.setattr(mine, "frozen_paths_body", lambda: {"paths_sha256": "1" * 64})
    with pytest.raises(mine.ConstantsError, match="paths_sha256"):
        mine.load_constants(verify=True)


def test_the_table_is_written_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`write_constants` refuses to overwrite the table, and refuses once `constants_frozen.ok` exists."""
    monkeypatch.delenv("E757_SMOKE", raising=False)
    target = tmp_path / "inputs" / "constants.parquet"
    monkeypatch.setattr(mine, "constants_file", lambda: target)
    monkeypatch.setattr(mine, "reviews_dir", lambda: tmp_path / "reviews")
    (tmp_path / "reviews").mkdir()
    (tmp_path / "inputs").mkdir()
    frame = mine.constants_frame(rows=table_rows(months=mine.MONTHS))
    assert mine.write_constants(frame=frame) == target
    with pytest.raises(mine.ConstantsError, match="overwrite"):
        mine.write_constants(frame=frame)
    target.unlink()
    (tmp_path / "reviews" / "constants_frozen.ok").write_text("{}")
    with pytest.raises(mine.ConstantsError, match="overwrite"):
        mine.write_constants(frame=frame)


def test_the_copied_path_table_must_match_experiment_755s_frozen_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`prepare` refuses a copy of the path table whose SHA-256 differs from `paths_frozen.ok`'s."""
    fit = import_or_skip("fit")
    source = tmp_path / "source.parquet"
    pl.DataFrame({"a": [1, 2, 3]}).write_parquet(source)
    target = tmp_path / "inputs" / "paths.parquet"
    target.parent.mkdir()

    def copy_verified(*, source: Path, target: Path, manifest: dict[str, str], key: str) -> None:
        target.write_bytes(source.read_bytes())
        manifest[key] = "copied"

    monkeypatch.setattr(fit.f755, "prepare", lambda *, args: None)
    monkeypatch.setattr(fit.f755, "copy_verified", copy_verified)
    monkeypatch.setattr(s755, "paths_file", lambda: target)
    monkeypatch.setattr(mine, "E755_PATHS", source)
    monkeypatch.setattr(mine, "frozen_paths_body", lambda: {"paths_sha256": "f" * 64})
    with pytest.raises(mine.ConstantsError, match="differs"):
        fit.prepare(args=argparse.Namespace(arm="K"))
    monkeypatch.setattr(
        mine, "frozen_paths_body", lambda: {"paths_sha256": mine.sha256_of(path=source)}
    )
    fit.prepare(args=argparse.Namespace(arm="K"))
    assert json.loads((target.parent / "paths_copy.json").read_text())["sha256"] == mine.sha256_of(
        path=source
    )


# --- the review markers --------------------------------------------------------------------------


def test_marker_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing marker raises, a hashed marker compares this folder's scripts, and an edited script is refused."""
    monkeypatch.setattr(mine, "reviews_dir", lambda: tmp_path)
    with pytest.raises(mine.GateError, match="missing"):
        mine.require_marker(marker="code_review")
    hashes = mine.script_hashes()
    (tmp_path / "plan_review.ok").write_text("")
    assert mine.require_marker(marker="plan_review") == {}
    for body in ("", "{}", '{"scripts": []}', '{"scripts": "x"}', "[1]"):
        (tmp_path / "code_review.ok").write_text(body)
        with pytest.raises(mine.GateError, match="must hold the scripts hashes"):
            mine.require_marker(marker="code_review", script="e00757_fit.py")
    (tmp_path / "code_review.ok").write_text(json.dumps({"scripts": hashes}))
    assert mine.require_marker(marker="code_review", script="e00757_fit.py")["scripts"] == hashes
    # `constants_frozen.ok` holds the table's hash and the scripts, and passes.
    (tmp_path / "constants_frozen.ok").write_text(
        json.dumps({"constants_sha256": "0" * 64, "scripts": hashes})
    )
    mine.require_marker(marker="constants_frozen", script="e00757_fit.py")
    (tmp_path / "constants_frozen.ok").write_text(json.dumps({"constants_sha256": "0" * 64}))
    with pytest.raises(mine.GateError, match="must hold the scripts hashes"):
        mine.require_marker(marker="constants_frozen")
    assert {"e00757_fit.py", "e00757_gate.py", "gpu.sh", "run_fits.sh", "run_score.sh"} <= set(
        hashes
    )
    (tmp_path / "second_review.ok").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="second_review", script="e00757_fit.py")
    (tmp_path / "second_review.ok").write_text(
        json.dumps({"scripts": {"e00757_fit.py": hashes["e00757_fit.py"]}})
    )
    with pytest.raises(mine.GateError, match="not among"):
        mine.require_marker(marker="second_review", script="e00757_gate.py")
    (tmp_path / "second_review.ok").write_text(json.dumps({"scripts": {"e00757_fit.py": "0" * 64}}))
    with pytest.raises(mine.GateError, match="changed"):
        mine.require_marker(marker="second_review", script="e00757_fit.py")


def test_markers_are_this_experiments_and_in_its_own_data_folder() -> None:
    """The marker names are the plan's, the folder is this experiment's, and the hashes are of this folder."""
    assert set(mine.MARKERS) == {
        "plan_review",
        "code_review",
        "smoke_review",
        "second_review",
        "constants_frozen",
        "results_review",
    }
    assert mine.reviews_dir() == mine.DATA_DIR / "reviews"
    assert mine.CODE_DIR == FOLDER
    assert "00757" in mine.DATA_DIR.name


@pytest.mark.parametrize(
    ("command", "smoke", "arm", "expected"),
    [
        ("prepare", False, "K", ("code_review",)),
        ("prepare", False, "K1", ("code_review",)),
        ("fit", True, "K", ("code_review",)),
        ("c-build", False, "K", ("smoke_review", "second_review")),
        ("step2", False, "K1", ("smoke_review", "second_review")),
        ("readout", False, "K1", ("smoke_review", "second_review")),
        ("step2", False, "K", ("smoke_review", "second_review", "constants_frozen")),
        ("k-origin-test", False, "K", ("smoke_review", "second_review", "constants_frozen")),
        ("kg-log", False, "K", ("smoke_review", "second_review", "constants_frozen")),
    ],
)
def test_required_markers(command: str, smoke: bool, arm: str, expected: tuple[str, ...]) -> None:
    """Each command needs the markers of its phase."""
    fit = import_or_skip("fit")
    args = argparse.Namespace(command=command, smoke=smoke, arm=arm)
    assert fit.required_markers(args=args) == expected
    assert set(expected) <= set(mine.MARKERS)


def test_arm_k_only_commands_and_the_parser() -> None:
    """`c-build` and `k-origin-test` are arm K's; arm K1 is refused for them, and the parser takes the two arms."""
    fit = import_or_skip("fit")
    assert {"c-build", "k-origin-test"} == fit.ARM_K_ONLY
    assert fit.COMMANDS == (
        "prepare",
        "c-build",
        "step2",
        "fit",
        "assemble",
        "readout",
        "k-origin-test",
        "kg-log",
    )
    assert mine.ARMS == ("K", "K1")


def test_the_chains_map_phases_to_markers() -> None:
    """The fit chain asks for the markers of the plan's table, and the scoring chain for its own."""
    fits = (FOLDER / "run_fits.sh").read_text()
    assert "smoke_review,second_review,constants_frozen" in fits
    assert "smoke_review,second_review" in fits
    assert "code_review" in fits
    assert "pytest" in fits
    assert "stop rule 1" in fits
    assert "export E757_SMOKE=1" in fits
    score = (FOLDER / "run_score.sh").read_text()
    assert "second_review,constants_frozen cpu score" in score
    assert "second_review,constants_frozen cpu report" in score
    assert "results_review cpu checks" in score
    assert "results_review cpu shift" in score
    assert "results_review cpu figures" in score
    assert "code_review cpu figures" in score


# --- the time log and the GPU cap ----------------------------------------------------------------


def test_time_log_sums_gpu_hours_and_the_stop_line_is_2(tmp_path: Path) -> None:
    """Only gpu rows are summed, the note is at 1.5 hours, and the stop line is 2.0."""
    start = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    for device, hours in (("gpu", 1.0), ("cpu", 3.0), ("gpu", 0.5)):
        mine.append_phase_time(
            arm="K",
            phase="fit",
            device=device,
            start=start,
            end=start + timedelta(hours=hours),
            code=0,
            folder=tmp_path,
        )
    log = tmp_path / "phase_times.tsv"
    assert mine.gpu_hours(log=log) == pytest.approx(1.5)
    assert mine.gpu_hours(log=tmp_path / "missing.tsv") == 0.0
    assert mine.GPU_HOURS_NOTE == 1.5
    assert mine.GPU_HOURS_STOP == 2.0
    assert mine.gpu_hours(log=log) <= mine.GPU_HOURS_NOTE
    mine.append_phase_time(
        arm="K",
        phase="fit",
        device="gpu",
        start=start,
        end=start + timedelta(hours=0.6),
        code=0,
        folder=tmp_path,
    )
    assert mine.gpu_hours(log=log) > mine.GPU_HOURS_STOP
    fits = (FOLDER / "run_fits.sh").read_text()
    assert "GPU_HOURS_NOTE:-1.5" in fits
    assert "GPU_HOURS_STOP:-2.0" in fits


def test_the_gpu_cap_is_12_gib() -> None:
    """A peak over 12 GiB raises; one under it returns the peak in GiB."""
    assert mine.GPU_CAP_BYTES == 12 * 2**30
    assert mine.assert_gpu_peak(peak_bytes=6 * 2**30, phase="fit") == pytest.approx(6.0)
    with pytest.raises(mine.GpuMemoryError, match="12 GiB"):
        mine.assert_gpu_peak(peak_bytes=12 * 2**30 + 1, phase="fit")


# --- the scorer ----------------------------------------------------------------------------------


def test_score_model_writes_seed_rows_average_and_jackknife() -> None:
    """One model's scores hold one table per seed plus the average, and a jackknife row per seed."""
    pytest.importorskip("scipy")
    score = import_or_skip("score")
    s753 = importlib.import_module("e00753_score")
    n_rows, seeds = 96, (0, 1, 2)
    origin = datetime(2026, 3, 1, 12, tzinfo=UTC)
    valid = [origin + timedelta(minutes=30 * (i + 1)) for i in range(n_rows)]
    keys = pl.DataFrame(
        {
            "time_series_id": pl.Series([28] * n_rows, dtype=pl.Int32),
            "power_fcst_init_time": pl.Series([origin] * n_rows).cast(pl.Datetime("us", "UTC")),
            "valid_time": pl.Series(valid).cast(pl.Datetime("us", "UTC")),
        }
    )
    rng = np.random.default_rng(1)
    base = np.linspace(-0.2, 0.2, 13)
    stack = np.sort(base[None, None, :] + rng.normal(0, 0.02, (3, n_rows, 13)), axis=2)
    observed = rng.normal(0, 0.1, n_rows)
    tables, jack, median = score.score_model(
        model="K",
        stack=stack,
        seeds=seeds,
        keys=keys,
        observed=observed,
        series=28,
        month="2026-03",
    )
    assert [t["model"][0] for t in tables] == ["K_seed_0", "K_seed_1", "K_seed_2", "K_avg"]
    assert [j["del_seed"] for j in jack] == [0, 1, 2]
    assert all(j["model"] == "K" for j in jack)
    average = np.sort(stack.mean(axis=0), axis=1)
    assert tables[-1]["crps13"].to_numpy() == pytest.approx(s753.crps_of(q=average, y=observed))
    assert median == pytest.approx(average[:, 6] * 100)
    rest = np.sort(np.delete(stack, 1, axis=0).mean(axis=0), axis=1)
    lead = np.arange(1, n_rows + 1) * 30
    primary = (lead > 0) & (lead <= 5 * 1440)
    selection = np.array([v < s753.SELECTION_END_UTC for v in valid])
    assert jack[1]["primary_selection_sum"] == pytest.approx(
        s753.crps_of(q=rest, y=observed)[selection & primary].sum()
    )


def test_scorer_never_holds_two_models_at_once() -> None:
    """The scorer reads a model's seeds one at a time and frees the stack before the next model."""
    text = (FOLDER / "e00757_score.py").read_text()
    assert "del stack" in text
    assert "one at a time" in text
    assert text.count("read_stack(") >= 2
    assert 'MODELS: Final[tuple[str, ...]] = ("S1", "SP", "K")' in text
    assert 'CONTROL: Final[str] = "S1"' in text


# --- the report ----------------------------------------------------------------------------------


def test_the_family_wise_z_is_2_2414_and_the_minimum_detectable_effect() -> None:
    """Z is the 97.5% normal quantile (Bonferroni over two contrasts), and the minimum detectable effect follows from it."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    assert pytest.approx(2.2414, abs=1e-4) == mine.Z
    parts = report.interval_parts(se_data=0.03, se_seed=0.04, z=mine.Z)
    assert parts["half_width"] == pytest.approx(mine.Z * 0.05)
    assert parts["half_width_data"] == pytest.approx(mine.Z * 0.03)
    assert parts["half_width_seed"] == pytest.approx(mine.Z * 0.04)
    assert parts["minimum_detectable_effect"] == pytest.approx((mine.Z + mine.POWER_Z) * 0.05)
    assert pytest.approx(0.8416, abs=1e-3) == mine.POWER_Z


@pytest.mark.parametrize(
    ("lower", "upper", "pairs", "expected"),
    [
        (-0.09, -0.02, 7, "supported"),
        (-0.09, -0.02, 10, "supported"),
        (-0.09, -0.02, 6, "inconclusive"),
        (-0.09, 0.01, 10, "inconclusive"),
        (0.0, 0.05, 0, "refuted"),
        (0.01, 0.05, 3, "refuted"),
        (-0.01, 0.0, 9, "inconclusive"),
    ],
)
def test_ck_verdict_map(lower: float, upper: float, pairs: int, expected: str) -> None:
    """CK is supported if its upper bound is below 0 and 7 of 10 seed pairs are, refuted if its lower bound is at or above 0."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    assert report.contrast_verdict(lower=lower, upper=upper, pairs_below=pairs) == expected


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [
        (-0.1, -0.05, "met"),
        (-0.1, -0.06, "met"),
        (-0.1, -0.03, "not shown"),
        (-0.04, 0.0, "failed"),
    ],
)
def test_size_reading(lower: float, upper: float, expected: str) -> None:
    """The formal size test needs the upper bound at or below -0.05; a lower bound above -0.05 fails it."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    assert report.size_reading(lower=lower, upper=upper) == expected


def test_k_beats_sp_needs_the_upper_bound_below_zero_and_seven_pairs() -> None:
    """The pair rule is CKP's upper bound below 0 and at least 7 of 10 seed pairs below 0."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    assert report.beats_sp(upper=-0.001, pairs_below=7)
    assert not report.beats_sp(upper=-0.001, pairs_below=6)
    assert not report.beats_sp(upper=0.0, pairs_below=10)
    assert not report.beats_sp(upper=0.02, pairs_below=10)


def contrast(
    *, verdict: str | None = None, lower: float = -0.1, upper: float = 0.1, pairs: int = 5
) -> dict[str, Any]:
    """Return a contrast record with the fields the verdict map reads."""
    out: dict[str, Any] = {"lower": lower, "upper": upper, "pairs_below_zero": pairs}
    if verdict is not None:
        out["verdict"] = verdict
    return out


@pytest.mark.parametrize(
    ("ck", "ckp", "share", "verdict", "beats"),
    [
        # supported: CK supported, CKP's lower bound at or below 0, share at least 0.5
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=-0.05, upper=0.05),
            0.8,
            "supported",
            False,
        ),
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=0.0, upper=0.05),
            0.5,
            "supported",
            False,
        ),
        # the share is exactly 0.5: still supported
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=-0.01, upper=0.05),
            0.5,
            "supported",
            False,
        ),
        # partly supported: CKP's lower bound above 0, or the share below 0.5
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=0.01, upper=0.08),
            0.9,
            "partly supported",
            False,
        ),
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=-0.05, upper=0.05),
            0.49,
            "partly supported",
            False,
        ),
        # K beats SP outright
        (
            contrast(verdict="supported", upper=-0.02),
            contrast(lower=-0.09, upper=-0.01, pairs=8),
            1.4,
            "supported",
            True,
        ),
        # K beats SP outright even though CK is inconclusive
        (
            contrast(verdict="inconclusive"),
            contrast(lower=-0.09, upper=-0.01, pairs=8),
            1.4,
            "supported",
            True,
        ),
        # refuted: CK refuted, or CK inconclusive with CKP's lower bound above 0
        (
            contrast(verdict="refuted", lower=0.01, upper=0.05),
            contrast(lower=-0.05, upper=0.05),
            0.0,
            "refuted",
            False,
        ),
        (contrast(verdict="inconclusive"), contrast(lower=0.01, upper=0.06), 0.1, "refuted", False),
        # inconclusive: CK inconclusive and CKP's lower bound at or below 0
        (
            contrast(verdict="inconclusive"),
            contrast(lower=-0.02, upper=0.06),
            0.4,
            "inconclusive",
            False,
        ),
        (
            contrast(verdict="inconclusive"),
            contrast(lower=0.0, upper=0.06),
            0.4,
            "inconclusive",
            False,
        ),
    ],
)
def test_experiment_verdict_map(
    ck: dict[str, Any], ckp: dict[str, Any], share: float, verdict: str, beats: bool
) -> None:
    """The experiment's verdict follows the plan's outcome table row by row."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    out = report.experiment_verdict(ck=ck, ckp=ckp, share=share)
    assert out["verdict"] == verdict
    assert out["k_beats_sp"] is beats
    assert report.share_of(ck_point=-0.04, cp_point=-0.08) == pytest.approx(0.5)
    assert np.isnan(report.share_of(ck_point=-0.04, cp_point=0.0))


def test_paired_jackknife_is_narrower_than_the_unpaired_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeds shared by both arms cancel in the paired jackknife (seed i left out of both)."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    monkeypatch.setattr(mine, "expected_root", lambda: tmp_path)
    (tmp_path / "scores" / "jack").mkdir(parents=True)
    noise = np.random.default_rng(3).normal(0, 0.05, 10)
    rows = []
    for month in ("2026-01", "2026-02"):
        for seed in range(10):
            for model, shift in (("S1", 0.0), ("K", -0.02)):
                rows.append(
                    {
                        "time_series_id": 28,
                        "month": month,
                        "model": model,
                        "del_seed": seed,
                        "primary_selection_sum": (1.0 + noise[seed] + shift) * 100,
                        "primary_selection_rows": 100,
                        "selection_sum": 0.0,
                        "selection_rows": 100,
                    }
                )
    pl.DataFrame(rows).write_parquet(tmp_path / "scores" / "jack" / "all.parquet")
    paired = report.contrast_jackknife(a="K", b="S1", series=28)
    assert paired["variance"] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(paired["thetas"], -0.02)
    combo = report.weighted_jackknife(weights={"K": 1.0, "S1": -0.5}, series=28)
    assert combo["variance"] > 1e-6
    with pytest.raises(ValueError, match="lacks"):
        report.contrast_jackknife(a="SP", b="S1", series=28)


def test_scorer_gate_compares_experiment_755s_cp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scorer gate refuses a CP whose point differs from experiment 755's by more than 1e-8."""
    pytest.importorskip("scipy")
    report = import_or_skip("report")
    stored = {
        "point": -0.07,
        "se_seed": 0.01,
        "se_data": 0.02,
        "lower": -0.12,
        "upper": -0.02,
    }
    assert report.check_scorer_gate(ours=dict(stored), stored=stored) is not None
    with pytest.raises(mine.ScorerGateError):
        report.check_scorer_gate(ours={**stored, "point": -0.07 + 1e-6}, stored=stored)
    with pytest.raises(mine.ScorerGateError):
        report.check_scorer_gate(ours={**stored, "lower": -0.12 + 1e-4}, stored=stored)
    assert mine.GATE_TOLERANCE_POINT == 1e-8
    assert mine.GATE_TOLERANCE_INTERVAL == 1e-6


# --- the selection scope and the shift analyses --------------------------------------------------


def test_selection_scope_ends_before_july_2026_and_primary_leads_are_up_to_five_days() -> None:
    """No selection block reaches 2026-07-01 or later; the primary rows have a lead above 0 and at most 120 hours."""
    assert mine.SELECTION_END == "2026-07-01"
    assert mine.SELECTION_MONTHS[0] == "2025-11"
    assert mine.SELECTION_MONTHS[-1] == "2026-06"
    assert len(mine.SELECTION_MONTHS) == 8
    assert mine.PRIMARY_MAX_HOURS == 120
    assert mine.GATE_MONTHS == ("2025-12", "2026-06")
    assert mine.GATE_TOLERANCE == 1e-3
    assert mine.GATE_LOOSE == 1e-4
    assert (mine.C_LOW, mine.C_HIGH) == (0.4, 1.3)
    assert len(mine.MONTHS) == 12
    assert mine.N_CONSTANTS == 48


def test_pearson_of_a_constant_is_not_a_number() -> None:
    """The per-origin correlation is NaN when an input is constant or there are fewer than 3 origins."""
    pytest.importorskip("scipy")
    shift = import_or_skip("shift")
    assert shift.pearson(a=np.arange(5.0), b=2 * np.arange(5.0)) == pytest.approx(1.0)
    assert np.isnan(shift.pearson(a=np.ones(5), b=np.arange(5.0)))
    assert np.isnan(shift.pearson(a=np.arange(2.0), b=np.arange(2.0)))


# --- anonymisation -------------------------------------------------------------------------------


FARM_PATTERNS: Final[tuple[str, ...]] = (
    r"\bfarms? [A-F]\b",
    r"\bfarms [A-F](,| and| to) ",
    r"farm_distance_band",
    r"farm[_ ]?(name|coordinate|latitude|longitude)",
)


def test_published_files_name_no_farm() -> None:
    """No page under docs, and no report of the data folder, names a farm, its label, or its place."""
    root = FOLDER.parents[1]
    pages = list((root / "docs" / "ml-experiments").glob("00757-*/*.md"))
    logs = mine.DATA_DIR / "logs"
    reports = [logs / "report.txt"] if logs.exists() else []
    for path in [*pages, *reports]:
        if not path.exists():
            continue
        text = path.read_text()
        for pattern in FARM_PATTERNS:
            assert not re.search(pattern, text), (path.name, pattern)


def test_series_of_primary_follows_the_grid_sites() -> None:
    """`SERIES_OF_PRIMARY` lists the series of 753's `GRID_SITES`, in order."""
    import e00753_columns as columns753  # ty: ignore[unresolved-import]

    assert [common755.SITE_OF_SERIES[s] for s in s755.SERIES_OF_PRIMARY] == list(
        columns753.GRID_SITES
    )
    assert set(mine.CLIP_LEVEL) == set(mine.SERIES)


@pytest.mark.parametrize("which", ["tmp", "755"])
def test_gpu_launcher_refuses_a_foreign_root(tmp_path: Path, which: str) -> None:
    """`gpu.sh` exits 3 for a root that is not this experiment's, and creates no `logs/` folder there."""
    root = tmp_path / "foreign" if which == "tmp" else s755.DATA_DIR
    logs = root / "logs"
    existed = logs.exists()
    env = {
        "PATH": os.environ["PATH"],
        "DATA_PATH_INTERNAL": str(tmp_path / "data"),
        "E757_ARM": "K",
        "E757_ROOT": str(root),
        "E757_ENV_SOURCED": "1",
    }
    done = subprocess.run(
        ["bash", str(FOLDER / "gpu.sh"), "code_review", "cpu", "x", "e00757_fit.py"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 3, done.stderr
    assert "refusing root" in done.stderr
    assert logs.exists() == existed
    assert which == "755" or not root.exists()


@pytest.mark.parametrize("missing", ["DATA_PATH_INTERNAL", "E757_ARM"])
def test_gpu_launcher_exits_3_without_its_variables(missing: str) -> None:
    """`gpu.sh` exits 3, not the shell's 1, when `DATA_PATH_INTERNAL` or `E757_ARM` is unset."""
    env = {"PATH": os.environ["PATH"], "DATA_PATH_INTERNAL": "/nonexistent", "E757_ARM": "K"}
    del env[missing]
    done = subprocess.run(
        ["bash", str(FOLDER / "gpu.sh"), "code_review", "cpu", "x", "e00757_fit.py"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 3, done.stderr
    assert missing in done.stderr
