# ruff: noqa: D103, ANN001, ANN002, ANN003, ANN202, E402 - tests name themselves; sys.path is set first
"""Tests of experiment 804's sized network, trainer settings, and report rules (need `torch`).

They skip where `torch` is missing, as in CI.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00804_paths import add_to_sys_path

add_to_sys_path()

torch = pytest.importorskip("torch")
import e00804_gate
import e00804_report
from e00804_settings import SweepArm, arm_by_name

K1 = SweepArm("k1", "reference", "K1")

import e00799_train
from e00799_model import GbK1, Widths
from e00799_world import LAG_BLOCK
from e00804_model import Gb804K1, patched_training

N_SERIES, N_KNOTS = 3, 4
WIDTHS = Widths(weather=14, history=11, datetime=25, mixer=13)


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


def test_the_verdict_mapping_follows_the_plan() -> None:
    better = e00804_report.arm_verdict(upper=-5, t_upper=-3, lower=-30, t_lower=-28, threshold=0.0)
    worse = e00804_report.arm_verdict(upper=40, t_upper=39, lower=5, t_lower=3, threshold=0.0)
    unresolved = e00804_report.arm_verdict(
        upper=10, t_upper=-3, lower=-30, t_lower=-28, threshold=0
    )
    assert (better, worse, unresolved) == ("better", "worse", "unresolved")
    strict = e00804_report.arm_verdict(upper=-5, t_upper=-3, lower=-30, t_lower=-28, threshold=-10)
    assert strict == "unresolved"
    verdict = e00804_report.overall_verdict
    assert verdict(arm_verdicts=["worse", "better"]) == "supported"
    assert verdict(arm_verdicts=["worse", "unresolved"]) == "inconclusive"
    assert verdict(arm_verdicts=["worse"]) == "not supported"
    assert verdict(arm_verdicts=[]) == "not supported"


def _write_chain(folder, **fields: Any) -> None:
    folder.mkdir(parents=True)
    summary = {
        "smoke": False, "max_epochs": None, "limit_days": None, "arm": "k1-ns", "seed": 0, **fields
    }  # fmt: skip
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "predictions.parquet").write_bytes(b"x")
    (folder / "done.json").write_text("{}")


def test_reference_chains_are_checked_hashed_and_compared(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(e00804_report, "SEEDS", (0,))
    month = e00804_report.SCREEN_MONTHS[0]
    folder = tmp_path / "chains" / "k1-ns" / month / "s0"
    _write_chain(folder)
    hashes = e00804_report.check_reference_chains(ref_root=tmp_path, months=(month,))
    assert set(hashes) == {
        f"{month}/s0/{name}" for name in ("summary.json", "predictions.parquet", "done.json")
    }
    e00804_report.record_reference_hashes(
        root=tmp_path / "own", name="screen", hashes=hashes, source="802"
    )
    (folder / "predictions.parquet").write_bytes(b"changed")
    changed = e00804_report.check_reference_chains(ref_root=tmp_path, months=(month,))
    with pytest.raises(RuntimeError, match="changed"):
        e00804_report.record_reference_hashes(
            root=tmp_path / "own", name="confirm", hashes=changed, source="802"
        )
    for kwargs in ({"smoke": True}, {"max_epochs": 1}, {"arm": "k1"}):
        other = tmp_path / "other"
        _write_chain(other / "chains" / "k1-ns" / month / "s0", **kwargs)
        with pytest.raises(RuntimeError, match="refused"):
            e00804_report.check_reference_chains(ref_root=other, months=(month,))
        import shutil

        shutil.rmtree(other)
    with pytest.raises(RuntimeError, match="not finished"):
        e00804_report.check_reference_chains(ref_root=tmp_path / "none", months=(month,))


def test_the_k1_ns_arm_adds_only_neso_solar_and_matches_a_stored_chain_layout() -> None:
    from e00799_world import layout_for
    from e00804_settings import BASE_ARM_799, NESO_SOLAR_COLUMNS, RUN_SETTINGS

    assert BASE_ARM_799.add_weather == NESO_SOLAR_COLUMNS == ("embedded_solar_forecast_gw",)
    assert BASE_ARM_799.drop == ()
    plain = layout_for(
        settings=RUN_SETTINGS, arm=RUN_SETTINGS.arm(name="k1"), step=BASE_ARM_799.steps[-1]
    )
    ns = layout_for(settings=RUN_SETTINGS, arm=BASE_ARM_799, step=BASE_ARM_799.steps[-1])
    assert len(ns.weather) == len(plain.weather) + 1
    assert ns.weather[-1] == "embedded_solar_forecast_gw"
    stored = (
        e00804_gate.reference_root(root=Path("/nonexistent"))
        / "chains/k1-ns/2025-07/s0/summary.json"
    )
    if stored.exists():
        from dataclasses import asdict

        assert json.loads(stored.read_text())["layout"] == json.loads(json.dumps(asdict(ns)))


def test_the_default_arm_trains_exactly_as_the_799_trainer_does() -> None:
    """Gb804K1 at K1's settings, through `patched_training`, reproduces 799's own training."""

    def train(model: GbK1, *, patched: bool) -> list[dict[str, float]]:
        _attach_table(model)
        x, series = _inputs(rows=2_000)
        data = e00799_train.Tensors(
            x=x, z=torch.randn(2_000, generator=torch.Generator().manual_seed(3)),
            series=series, weight=torch.ones(2_000),
        )  # fmt: skip
        step = K1.steps[0]
        if patched:
            with patched_training(weight_decay=K1.weight_decay, batch=K1.batch):
                result = e00799_train.train_step(
                    model=model, step=step, train=data, val=data, seed=5, max_epochs=3
                )
        else:
            result = e00799_train.train_step(
                model=model, step=step, train=data, val=data, seed=5, max_epochs=3
            )
        return result.log

    torch.manual_seed(11)
    reference = GbK1(n_series=N_SERIES, n_knots=N_KNOTS, widths=WIDTHS)
    ours = _build(arm=K1, seed=11)
    assert train(reference, patched=False) == train(ours, patched=True)


def test_the_shared_base_arm_has_k1_ns_columns_at_every_step() -> None:
    """Every arm trains on `base_arm()`, so its steps have K1-Ns's layouts with the NESO column."""
    from e00799_world import layout_for
    from e00804_chain import base_arm
    from e00804_settings import BASE_ARM_799, ONE_CHANGE_ARMS, RUN_SETTINGS

    reference = {
        step.name: layout_for(settings=RUN_SETTINGS, arm=BASE_ARM_799, step=step)
        for step in BASE_ARM_799.steps
    }
    for arm in ONE_CHANGE_ARMS:
        for step in arm.steps:
            layout = layout_for(settings=RUN_SETTINGS, arm=base_arm(), step=step)
            assert layout == reference[step.name], arm.name
            assert "embedded_solar_forecast_gw" in repr(layout), arm.name
