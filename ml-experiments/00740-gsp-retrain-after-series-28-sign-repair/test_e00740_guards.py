"""Tests of experiment 740's guards: failure records, review markers, and imported attributes."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(*, name: str) -> ModuleType:
    """Import one of this folder's scripts by path (pytest leaves the folder off `sys.path`)."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_failure_record_holds_message_and_traceback(tmp_path: Path) -> None:
    """A failed phase leaves a record with the exception's type, message, and traceback."""
    mine = load(name="e00740_common")

    def broken() -> None:
        msg = "the fold has no rows"
        raise ValueError(msg)

    try:
        broken()
    except ValueError as error:
        path = mine.write_failure_record(folder=tmp_path, phase="fit 2026-03", arm="R", error=error)
    record = json.loads(path.read_text())
    assert record["phase"] == "fit 2026-03"
    assert record["arm"] == "R"
    assert record["exception_type"] == "ValueError"
    assert record["message"] == "the fold has no rows"
    assert "in broken" in record["traceback"]
    assert "ValueError: the fold has no rows" in record["traceback"]


def test_run_guarded_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A gate refusal exits 5, any other failure exits 3 with a record, success exits 0."""
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))
    mine = load(name="e00740_common")

    def refused() -> None:
        msg = "no marker"
        raise mine.GateError(msg)

    def failed() -> None:
        msg = "boom"
        raise RuntimeError(msg)

    assert mine.run_guarded(phase="p", arm="W", main=lambda: None) == 0
    assert mine.run_guarded(phase="p", arm="W", main=refused) == mine.MISSING_MARKER_EXIT
    assert mine.run_guarded(phase="p", arm="W", main=failed) == mine.FAILED_CHAIN_EXIT
    records = list((tmp_path / "logs").glob("failure_*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["message"] == "boom"


def test_marker_refuses_changed_and_unrecorded_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker passes only for recorded scripts whose hashes still match."""
    mine = load(name="e00740_common")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    with pytest.raises(mine.GateError, match="missing"):
        mine.require_marker(marker="code_review", script="e00740_fit.py")
    hashes = mine.script_hashes()
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="code_review", script="e00740_fit.py")
    with pytest.raises(mine.GateError, match="not among"):
        mine.require_marker(marker="code_review", script="e00740_report.py")
    stale = dict(hashes, **{"e00740_fit.py": "0" * 64})
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(mine.GateError, match="changed"):
        mine.require_marker(marker="code_review", script="e00740_fit.py")


def test_library_attributes_exist() -> None:
    """Every library function the scripts call exists under the name they use."""
    pytest.importorskip("contracts")
    import baseline_forecasters.manual_heuristic as manual
    import studies.experiment_store as store
    from baseline_forecasters import climatology
    from contracts.common import DELIVERY_QUANTILES

    from studies import bootstrap

    assert hasattr(bootstrap, "bootstrap_difference_at_level")
    assert hasattr(store, "losses_for_bootstrap")
    assert hasattr(climatology, "ClimatologyForecaster")
    from ml_core import BaseForecasterConfig

    lags = load(name="e00740_baselines").LAGS_HOURS
    features = {f"power_lag_{h}h" for h in lags}
    forecaster = manual.ManualHeuristicForecaster(BaseForecasterConfig(selected_features=features))
    assert forecaster._lag_hours == lags
    assert len(DELIVERY_QUANTILES) == 13


def test_closure_attributes_exist_under_both_arms(tmp_path: Path) -> None:
    """Every attribute experiment 740 reads from experiment 669's closure exists, in each arm.

    Runs `e00740_fit.py --arm X import-check` in a subprocess, because the closure reads its
    configuration at import and can be installed once per process. Arm R's power file is built
    under a temporary root first. Needs the private data and `torch`, so it skips without them.
    """
    root = tmp_path / "root"
    pytest.importorskip("torch")
    if not os.environ.get("DATA_PATH_INTERNAL"):
        pytest.skip("needs the private data folder (DATA_PATH_INTERNAL)")
    folders = ":".join(str(p) for p in sorted((REPO / "ml-experiments").glob("*/")) if p.is_dir())
    env = dict(os.environ, PYTHONPATH=folders, CUDA_VISIBLE_DEVICES="", E00669_HIDE="0")
    env.pop("E00669_ROOT", None)
    env["E00740_ROOT"] = str(root)
    build = subprocess.run(
        [sys.executable, str(HERE / "e00740_inputs.py"), "build"],
        env=env, capture_output=True, text=True, check=False, timeout=3600,
    )  # fmt: skip
    assert build.returncode == 0, build.stdout[-3000:] + build.stderr[-3000:]
    for arm, sign in (("R", "+"), ("W", "-")):
        done = subprocess.run(
            [sys.executable, str(HERE / "e00740_fit.py"), "import-check", "--arm", arm],
            env=env, capture_output=True, text=True, check=False, timeout=3600,
        )  # fmt: skip
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        assert "missing attributes" not in done.stdout
        assert f"arm {arm}: D1 clean_stack() row mean {sign}" in done.stdout
