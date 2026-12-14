# ruff: noqa: D103, ANN001, ANN002, ANN003, ANN202, E402 - tests name themselves; sys.path is set first
"""Tests of experiment 804's arms, advance rule, gate, sized network, and training settings.

The tests build small synthetic tensors and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00804_paths import add_to_sys_path

add_to_sys_path()

import e00799_train
import e00804_gate
import e00804_launch
import e00804_report
from e00799_model import Widths
from e00804_settings import (
    ADVANCE_MARGIN_MW,
    ARM_NAMES,
    CONFIRM_MONTHS,
    ONE_CHANGE_ARMS,
    SCREEN_MONTHS,
    SEEDS,
    SweepArm,
    arm_by_name,
    combine,
    plan_jobs,
)

CODE_DIR = Path(__file__).resolve().parent
K1 = SweepArm("k1", "reference", "K1")
WIDTHS = Widths(weather=14, history=11, datetime=25, mixer=13)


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
    record = e00804_report.choose(rows=rows)
    assert record["kept"] == ["mix128"]
    assert record["best_single"] == "mix128"
    assert record["combined"] is None
    assert record["confirm"] == ["mix128"]
    rows.append(_row("wd-up", "weight decay", -22.0, 4))
    record = e00804_report.choose(rows=rows)
    assert record["kept"] == ["mix128", "wd-up"]
    assert record["combined"]["mixer_hidden"] == 128
    assert record["combined"]["weight_decay"] == 1e-2
    assert e00804_report.choose(rows=[_row("a", "width", -1.0, 4)])["confirm"] == []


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


def test_pins_cover_the_imported_files_and_match_the_disk() -> None:
    pins = e00804_gate.pinned_hashes()
    assert any(name.endswith("e00799_world.py") for name in pins)
    assert e00804_gate.check_pins() == [], "run `python e00804_gate.py pin` after the review"


def test_every_imported_attribute_exists() -> None:
    """Every `from module import name` of the 804 scripts names an attribute that exists."""
    for path in sorted(CODE_DIR.glob("e00804_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("e00"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"


def test_launcher_refuses_a_stage_before_its_screen(tmp_path) -> None:
    assert e00804_launch.refuse_phase(root=tmp_path, phase="S1") is None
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


torch = pytest.importorskip("torch")
from e00799_model import GbK1
from e00799_world import LAG_BLOCK
from e00804_model import Gb804K1, patched_training

N_SERIES, N_KNOTS = 3, 4


def _build(*, arm: SweepArm, seed: int = 0) -> Gb804K1:
    torch.manual_seed(seed)
    return Gb804K1(n_series=N_SERIES, n_knots=N_KNOTS, widths=WIDTHS, arm=arm)


def _inputs(*, rows: int):
    rng = np.random.default_rng(0)
    n_columns = WIDTHS.n_features + len(LAG_BLOCK)
    x = torch.from_numpy(rng.normal(size=(rows, n_columns)).astype(np.float32))
    x[:, WIDTHS.lag_column(name="day_lag_index")] = -1
    x[:, WIDTHS.lag_column(name="week_lag_index")] = -1
    x[:, WIDTHS.lag_column(name="knot_position")] = 1.5
    series = torch.from_numpy(rng.integers(0, N_SERIES, size=rows))
    return x, series


def _attach_table(model: GbK1) -> None:
    model.table = torch.zeros(N_SERIES, 5, WIDTHS.weather + WIDTHS.datetime)
    model.use_widths(widths=WIDTHS)


def test_an_unresized_arm_has_the_initial_weights_of_gbk1() -> None:
    torch.manual_seed(7)
    reference = GbK1(n_series=N_SERIES, n_knots=N_KNOTS, widths=WIDTHS)
    for arm in (
        K1,
        arm_by_name(name="drop0"),
        arm_by_name(name="lr-up"),
        arm_by_name(name="wd-up"),
    ):
        model = _build(arm=arm, seed=7)
        state, ref = model.state_dict(), reference.state_dict()
        assert state.keys() == ref.keys()
        assert all(torch.equal(state[key], ref[key]) for key in ref), arm.name
        reference_dropout = {m.p for m in reference.modules() if isinstance(m, torch.nn.Dropout)}
        assert reference_dropout == {0.1}
        assert {m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)} == {arm.dropout}


def test_gbk1_state_dict_loads_into_the_unresized_network_and_gives_the_same_output() -> None:
    reference = GbK1(n_series=N_SERIES, n_knots=N_KNOTS, widths=WIDTHS).eval()
    model = _build(arm=K1, seed=1).eval()
    model.load_state_dict(reference.state_dict())
    for network in (reference, model):
        _attach_table(network)
    x, series = _inputs(rows=6)
    assert torch.equal(reference(x, series), model(x, series))


@pytest.mark.parametrize("name", ["enc128", "mix128", "all256", "mix3", "enc2", "emb16"])
def test_a_resized_arm_runs_forward_with_nine_outputs_and_changes_its_layers(name: str) -> None:
    arm = arm_by_name(name=name)
    model = _build(arm=arm).eval()
    reference = GbK1(n_series=N_SERIES, n_knots=N_KNOTS, widths=WIDTHS)
    _attach_table(model)
    x, series = _inputs(rows=5)
    out = model(x, series)
    assert out.shape == (5, 9)
    assert torch.isfinite(out).all()
    sizes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ref_sizes = {k: tuple(v.shape) for k, v in reference.state_dict().items()}
    assert sizes != ref_sizes
    assert model.embedding.embedding_dim == arm.embedding
    assert model.mixer_ft[0].out_features == arm.mixer_hidden
    assert model.weather[0].out_features == arm.enc_hidden
    assert len([m for m in model.mixer_ft if isinstance(m, torch.nn.Linear)]) == (
        arm.mixer_layers + 1
    )


def test_patched_training_sets_and_restores_the_trainer_constants() -> None:
    before = (e00799_train.WEIGHT_DECAY, e00799_train.BATCH)
    with patched_training(weight_decay=0.5, batch=123):
        assert (e00799_train.WEIGHT_DECAY, e00799_train.BATCH) == (0.5, 123)
    assert before == (e00799_train.WEIGHT_DECAY, e00799_train.BATCH)
    with pytest.raises(RuntimeError), patched_training(weight_decay=0.5, batch=123):
        raise RuntimeError
    assert before == (e00799_train.WEIGHT_DECAY, e00799_train.BATCH)


def _run_one_epoch(monkeypatch, *, arm: SweepArm) -> tuple[list[float], int]:
    """Train one epoch on 10,000 synthetic rows; return AdamW's weight decays and step count."""
    decays: list[float] = []
    steps = [0]
    real = torch.optim.AdamW

    class Spy(real):  # ty: ignore[unsupported-base]
        def __init__(self, params, **kwargs) -> None:
            decays.append(kwargs["weight_decay"])
            super().__init__(params, **kwargs)

        def step(self, *args, **kwargs):
            steps[0] += 1
            return super().step(*args, **kwargs)

    monkeypatch.setattr(e00799_train.torch.optim, "AdamW", Spy)
    model = _build(arm=arm)
    _attach_table(model)
    x, series = _inputs(rows=10_000)
    z = torch.randn(10_000)
    data = e00799_train.Tensors(x=x, z=z, series=series, weight=torch.ones(10_000))
    with patched_training(weight_decay=arm.weight_decay, batch=arm.batch):
        e00799_train.train_step(
            model=model, step=arm.steps[0], train=data, val=data, seed=0, max_epochs=1
        )
    return decays, steps[0]


def test_weight_decay_and_batch_take_effect(monkeypatch) -> None:
    decays, steps = _run_one_epoch(monkeypatch, arm=K1)
    assert decays == [1e-3]
    assert steps == 1
    decays, steps = _run_one_epoch(monkeypatch, arm=arm_by_name(name="wd-up"))
    assert decays == [1e-2]
    decays, steps = _run_one_epoch(monkeypatch, arm=arm_by_name(name="batch4k"))
    assert steps == 3  # ceil(10,000 / 4,096), against 1 at K1's batch of 16,384
