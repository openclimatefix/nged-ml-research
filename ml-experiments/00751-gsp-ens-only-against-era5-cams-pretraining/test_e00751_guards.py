"""Tests of experiment 751's guards: markers, exit codes, attributes, knots, and scalers."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(*, name: str) -> ModuleType:
    """Import a script of this folder or of experiment 740 by path."""
    folders = [HERE, *sorted((REPO / "ml-experiments").glob("00740-*"))]
    for folder in folders:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    for folder in folders:
        if (folder / f"{name}.py").exists():
            spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
            assert spec is not None
            assert spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(name)


def test_experiment_740_attributes_exist() -> None:
    """Every attribute of experiment 740's scripts that this experiment's scripts use exists."""
    mine = load(name="e00751_common")
    modules = {name: load(name=name) for name in mine.FROM_740}
    assert mine.missing_attributes(modules=modules, wanted=mine.FROM_740) == []


def test_every_experiment_740_attribute_used_is_listed() -> None:
    """`FROM_740` names every `k740.` and `f740.` attribute this folder's scripts read."""
    import re

    mine = load(name="e00751_common")
    used: dict[str, set[str]] = {"e00740_common": set(), "e00740_fit": set()}
    for name in ("e00751_common.py", "e00751_fit.py"):
        text = (HERE / name).read_text()
        used["e00740_common"] |= set(re.findall(r"\bk740\.(\w+)", text))
        used["e00740_fit"] |= set(re.findall(r"\bf740\.(\w+)", text))
    assert {m: sorted(a - set(mine.FROM_740[m])) for m, a in used.items()} == {
        "e00740_common": [],
        "e00740_fit": [],
    }


def test_marker_refuses_changed_and_unrecorded_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker passes only for recorded scripts whose hashes still match."""
    mine = load(name="e00751_common")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    with pytest.raises(mine.k740.GateError, match="missing"):
        mine.require_marker(marker="code_review", script="e751/e00751_fit.py")
    hashes = mine.script_hashes()
    assert "e751/e00751_fit.py" in hashes
    assert "e751/e00751_fetch_cams15.py" not in hashes
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="code_review", script="e751/e00751_fit.py")
    with pytest.raises(mine.k740.GateError, match="not among"):
        mine.require_marker(marker="code_review", script="e751/e00751_absent.py")
    stale = dict(hashes, **{"e751/e00751_fit.py": "0" * 64})
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(mine.k740.GateError, match="changed"):
        mine.require_marker(marker="code_review", script="e751/e00751_fit.py")


def test_run_guarded_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A gate refusal exits 5, a failed gate 4, a missing control 6, any other failure 3."""
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))
    mine = load(name="e00751_common")

    def raiser(error: Exception):  # noqa: ANN202
        def run() -> None:
            raise error

        return run

    guarded = mine.run_guarded
    assert guarded(phase="p", arm="O", main=lambda: None) == 0
    assert guarded(phase="p", arm="O", main=raiser(mine.k740.GateError("m"))) == 5
    assert guarded(phase="p", arm="O", main=raiser(mine.GateFailedError("g"))) == 4
    assert guarded(phase="p", arm="O", main=raiser(mine.ControlMissingError("c"))) == 6
    assert guarded(phase="p", arm="O", main=raiser(RuntimeError("boom"))) == 3
    records = [json.loads(p.read_text()) for p in (tmp_path / "logs").glob("failure_*.json")]
    assert sorted(r["message"] for r in records) == ["boom", "c", "g"]
    assert all(r["traceback"] for r in records)


def test_long_window_starts_on_2021_10_01() -> None:
    """The long window reaches back to 2021-10-01 00:00, not to the day before."""
    mine = load(name="e00751_common")
    days = mine.long_window_days(month="2026-03")
    assert days == pytest.approx(1612 + mine.LONG_WINDOW_SLACK_DAYS)
    assert 0 < mine.LONG_WINDOW_SLACK_DAYS < 1 / 48


def _tiny_network(torch: ModuleType, *, n_series: int, n_knots: int) -> Any:
    class Tiny(torch.nn.Module):  # ty: ignore[unresolved-attribute]
        """An `ft`-stage network's knots and one weight."""

        def __init__(self) -> None:
            super().__init__()
            self.n_knots = n_knots
            self.register_buffer("knots_old", torch.zeros(n_series, n_knots - 1, 1))
            self.knot_new = torch.nn.Parameter(torch.zeros(n_series, 1))
            self.weight = torch.nn.Parameter(torch.ones(3))

        def all_knots(self) -> Any:
            return torch.cat([self.knots_old, self.knot_new[:, None, :]], dim=1)

    return Tiny()


def test_knots_are_trainable_and_copied_into_stage_b() -> None:
    """Stage A's knots are one parameter that trains, and stage B receives all of them."""
    torch = pytest.importorskip("torch")
    mine = load(name="e00751_common")
    stage_a = _tiny_network(torch, n_series=2, n_knots=4)
    mine.make_knots_trainable(model=stage_a)
    assert not hasattr(stage_a, "knots_old")
    assert stage_a.knots.shape == (2, 4, 1)
    assert stage_a.knots.requires_grad
    assert stage_a.all_knots() is stage_a.knots
    loss = (stage_a.all_knots() * torch.arange(8.0).reshape(2, 4, 1)).sum()
    loss.backward()
    assert float(stage_a.knots.grad.abs().sum()) > 0
    with torch.no_grad():
        stage_a.knots.copy_(torch.arange(1.0, 9.0).reshape(2, 4, 1))
    state = stage_a.state_dict()
    assert "knots" in state
    stage_b = _tiny_network(torch, n_series=2, n_knots=4)
    stage_b.load_state_dict(mine.stage_b_state(state=state))
    assert torch.equal(stage_b.all_knots(), stage_a.knots.detach())
    assert torch.equal(stage_b.knots_old, stage_a.knots.detach()[:, :-1])
    assert torch.equal(stage_b.knot_new, stage_a.knots.detach()[:, -1])


def test_knot_summary_flags_all_zero_knots() -> None:
    """The summary reads the knots from 2021-10 to the fold's month and flags an all-zero set."""
    mine = load(name="e00751_common")
    n = mine.knot_index(month="2025-11") + 1
    zero = np.zeros((2, n, 1))
    assert mine.knot_summary(knots=zero, last_month="2025-11")["all_zero"]
    first = mine.knot_index(month="2021-10")
    assert first == 25
    knots = zero.copy()
    knots[0, first - 1] = 1.0  # a knot before 2021-10 does not count
    assert mine.knot_summary(knots=knots, last_month="2025-11")["all_zero"]
    knots[1, first + 3] = 0.5
    summary = mine.knot_summary(knots=knots, last_month="2025-11")
    assert not summary["all_zero"]
    assert summary["nonzero"] == 1
    assert summary["knots_from_2021_10"] == n - first


def _scalers(mine: ModuleType) -> Any:
    rng = np.random.default_rng(0)
    return mine.Scalers(
        mean=rng.normal(size=5), std=rng.uniform(1, 2, size=5), mask=np.ones(5, dtype=bool),
        target_mean=rng.normal(size=2), target_std=rng.uniform(1, 2, size=2),
        lag_stats=rng.normal(size=(2, 2)),
    )  # fmt: skip


def test_scaler_equality_is_byte_exact() -> None:
    """Equal scalers pass; a one-bit difference in any scaler names that scaler."""
    mine = load(name="e00751_common")
    a, b = _scalers(mine), _scalers(mine)
    mine.assert_scalers_equal(a=a, b=b, what="fold")
    b.std = np.nextafter(b.std, np.inf)
    assert mine.scaler_differences(a=a, b=b) == ["std"]
    b = _scalers(mine)
    b.lag_stats = b.lag_stats.copy()
    b.lag_stats[1, 1] += 1e-12
    with pytest.raises(mine.GateFailedError, match="lag_stats"):
        mine.assert_scalers_equal(a=a, b=b, what="fold")


def test_climatology_replaces_columns_by_month_and_half_hour() -> None:
    """The climatology is the mean by series, UTC month, and half-hour; other columns are kept."""
    mine = load(name="e00751_common")
    day = 86_400 * 1_000_000
    half = mine.HALF_HOUR_US
    jan, feb = 1_640_995_200_000_000, 1_643_673_600_000_000  # 2022-01-01 and 2022-02-01 00:00 UTC
    valid = np.array([jan + 2 * half, jan + 2 * half + 7 * day, feb + 2 * half, jan + 3 * half])
    primary = np.zeros(4, dtype=np.int64)
    x = np.array([[1.0, 9.0], [3.0, 9.0], [10.0, 9.0], [5.0, 9.0]], dtype=np.float32)
    columns = np.array([0])
    months, half_hours = mine.clim_keys(valid_us=valid)
    assert months.tolist() == [0, 0, 1, 0]
    assert half_hours.tolist() == [2, 2, 2, 3]
    with pytest.raises(ValueError, match="no fine-tune row"):
        mine.climatology_table(primary=primary, valid_us=valid, x=x, columns=columns, n_primary=1)
    # Add one filler row of value 100 to every cell, so that no cell is empty.
    cell = np.arange(12 * 48)
    filler_time = (np.datetime64("2022-01", "M") + cell // 48).astype("datetime64[us]").astype(
        np.int64
    ) + (cell % 48) * half
    filler = np.full((len(cell), 2), 100.0, dtype=np.float32)
    table = mine.climatology_table(
        primary=np.concatenate([np.zeros(len(cell), dtype=np.int64), primary]),
        valid_us=np.concatenate([filler_time, valid]),
        x=np.concatenate([filler, x]), columns=columns, n_primary=1,
    )  # fmt: skip
    assert table[0, 0, 2, 0] == pytest.approx((100 + 1 + 3) / 3)
    assert table[0, 0, 3, 0] == pytest.approx((100 + 5) / 2)
    assert table[0, 1, 2, 0] == pytest.approx((100 + 10) / 2)
    out = mine.apply_climatology(x=x, primary=primary, valid_us=valid, table=table, columns=columns)
    assert out[:, 1].tolist() == [9.0] * 4
    assert out[0, 0] == pytest.approx(table[0, 0, 2, 0])
    assert out[2, 0] == pytest.approx(table[0, 1, 2, 0])
    assert x[0, 0] == 1.0


def test_closure_attributes_exist(tmp_path: Path) -> None:
    """`e00751_fit.py import-check` finds every attribute it takes from experiment 669's closure.

    Needs `torch`, the private data folder, and the inputs of `e00751_inputs.py`, so it skips
    without them.
    """
    pytest.importorskip("torch")
    if not os.environ.get("DATA_PATH_INTERNAL"):
        pytest.skip("needs the private data folder (DATA_PATH_INTERNAL)")
    mine = load(name="e00751_common")
    if not (mine.SUMMARY_DIR / "init=2020-10-15.parquet").exists():
        pytest.skip("needs the inputs of e00751_inputs.py")
    folders = ":".join(str(p) for p in sorted((REPO / "ml-experiments").glob("*/")) if p.is_dir())
    env = dict(os.environ, PYTHONPATH=folders, CUDA_VISIBLE_DEVICES="", E00669_HIDE="0")
    env.pop("E00669_ROOT", None)
    env["E751_ROOT"] = env["E00740_ROOT"] = str(tmp_path / "root")
    for arm in ("O", "R3L"):
        done = subprocess.run(
            [sys.executable, str(HERE / "e00751_fit.py"), "import-check", "--arm", arm],
            env=env, capture_output=True, text=True, check=False, timeout=3600,
        )  # fmt: skip
        if done.returncode == mine.CONTROL_MISSING_EXIT:
            pytest.skip("needs the inputs of e00751_inputs.py")
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        assert "missing attributes" not in done.stdout
