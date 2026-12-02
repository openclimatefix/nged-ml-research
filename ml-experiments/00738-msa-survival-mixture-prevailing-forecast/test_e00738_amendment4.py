"""Tests of Amendment 4: soft inputs, the age head, the marginalised survival ratio, and the checks."""
# ruff: noqa: D103, E402, E501, PT018, ANN001

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

for _k in ("NGED_S3_BUCKET_URL", "NGED_S3_BUCKET_ACCESS_KEY", "NGED_S3_BUCKET_SECRET"):
    os.environ.setdefault(_k, "dummy")
os.environ.setdefault("E00738_OUT", str(Path(tempfile.gettempdir()) / "scratch" / "e738_tests"))
os.environ.setdefault("E00738_SCRATCH", "1")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
for _d in HERE.parent.glob("*"):
    if _d.is_dir() and _d.name[:5].isdigit() and int(_d.name[:5]) in {
        11, 87, 377, 378, 381, 391, 397, 400, 402, 404, 407, 410, 418, 422, 425, 428, 435, 437, 448,
        454, 470, 510, 511, 513, 515, 521, 545, 558, 559, 560, 562, 565, 568, 569, 572, 574, 578,
        581, 632, 667, 668, 709, 647, 650, 652, 654, 713, 726,
    }:  # fmt: skip
        sys.path.append(str(_d))

import e00738_common as common
import e00738_members as members
import e00738_score as score
import e00738_survival as surv
import e00738_world as world


def _ah() -> ModuleType:
    """Return the age-head module, which imports `torch` and so skips the test in CI."""
    pytest.importorskip("torch", reason="the age-head module needs torch (workstation only)")
    import e00738_agehead

    return e00738_agehead


def flat_history(
    *, n: int = 6, shift_rows: int = 0, depth: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    power = rng.normal(0.0, 0.01, (n, 14, 48))
    power[:, :shift_rows, :] += depth
    return power, np.ones_like(power, dtype=bool)


# --- the soft inputs ---------------------------------------------------------------------------


def test_soft_features_are_zero_on_a_flat_history_and_signed_on_a_shift() -> None:
    power, vis = flat_history()
    flat = surv.soft_features(hist_power=power, visible=vis, noise=0.01)
    assert flat.shape == (6, common.N_SOFT) and flat.dtype == np.float32
    assert np.abs(flat[:, :3]).max() < 3.0
    up_p, up_v = flat_history(shift_rows=5, depth=0.2)
    dn_p, dn_v = flat_history(shift_rows=5, depth=-0.2)
    up = surv.soft_features(hist_power=up_p, visible=up_v, noise=0.01)
    down = surv.soft_features(hist_power=dn_p, visible=dn_v, noise=0.01)
    assert (up[:, :3] > 10).all() and (down[:, :3] < -10).all()
    assert (up[:, 3] > 0.3).all(), "the share of rows A1 flags is 5 of 14"


def test_soft_features_clip_and_need_three_reference_rows() -> None:
    power, vis = flat_history(shift_rows=14, depth=50.0)
    assert np.abs(surv.soft_features(hist_power=power, visible=vis, noise=0.01)).max() <= 20.0
    vis2 = vis.copy()
    vis2[:, 9:, :] = False
    assert (surv.soft_features(hist_power=power, visible=vis2, noise=0.01) == 0.0).all()


# --- classes and weights -----------------------------------------------------------------------


def test_age_classes_follow_the_edges() -> None:
    age = np.array([0.0, 2.9, 3.0, 5.9, 6.0, 10.9, 11.0, 13.9, 14.0, 90.0, 4.0])
    inf = np.array([True] * 10 + [False])
    got = surv.age_class_of(age_days=age, in_force=inf)
    assert got.tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0]
    assert len(common.AGE_CLASSES) == common.N_AGE_CLASSES == 6
    assert len(common.AGE_CLASS_DAYS) == 5


def test_class_weights_have_mean_one_and_favour_rare_classes() -> None:
    w = surv.class_weights(counts=np.array([900, 10, 10, 20, 10, 50]))
    assert w.mean() == pytest.approx(1.0)
    assert w[1] > w[0] and w[1] > w[5]
    assert np.isfinite(surv.class_weights(counts=np.array([10, 0, 5, 5, 5, 5]))).all()


def test_the_label_grid_marks_each_shift_by_age() -> None:
    pytest.importorskip("torch", reason="the module under test imports torch (workstation only)")
    import e00738_train as train

    s = world.Shift(primary=1, kind="constant", onset_idx=100, ramp_half_hours=1, end_idx=100 + 48 * 20,
                    drawn_days=20.0, depth=0.1, sign=1, family="train")  # fmt: skip
    grid = train.age_label_grid(shifts=[s], n_primaries=3, grid_len=100 + 48 * 40)
    assert grid[0].max() == 0 and grid[2].max() == 0
    assert grid[1, 99] == 0 and grid[1, 100] == 1
    assert grid[1, 100 + 48 * 4] == 2 and grid[1, 100 + 48 * 8] == 3
    assert grid[1, 100 + 48 * 12] == 4 and grid[1, 100 + 48 * 15] == 5
    assert grid[1, 100 + 48 * 20] == 0, "the shift is out of force at its end"


# --- the marginalised ratio (needs torch) ------------------------------------------------------


def test_the_marginal_ratio_with_a_one_hot_class_equals_the_hard_ratio() -> None:
    torch = pytest.importorskip("torch", reason="needs torch")
    import e00738_model as model

    curve = surv.GeneratorCurve()
    table = torch.from_numpy(surv.class_ratio_table(curve=curve, n_leads=14).astype(np.float32))
    lead_day = torch.tensor([0, 3, 9])
    ratios = table[:, lead_day, :].permute(1, 0, 2)
    for k, age in enumerate(common.AGE_CLASS_DAYS, start=1):
        pi = torch.zeros(3, common.N_AGE_CLASSES)
        pi[:, k] = 1.0
        got = model.marginal_ratio(pi=pi, ratios=ratios)
        lead = (lead_day[:, None] * 48 + torch.arange(48)[None, :]).numpy() / 48.0
        want = surv.ratio(curve=curve, age_days=np.full_like(lead, age), lead_days=lead)
        np.testing.assert_allclose(got.numpy(), want, atol=1e-6)
    none = torch.zeros(3, common.N_AGE_CLASSES)
    none[:, 0] = 1.0
    assert float(model.marginal_ratio(pi=none, ratios=ratios).abs().max()) == 0.0
    mixed = torch.full((3, common.N_AGE_CLASSES), 1.0 / 6.0)
    got = model.marginal_ratio(pi=mixed, ratios=ratios)
    assert float(got.max()) <= 5.0 / 6.0 + 1e-6, "the none class carries no level"


def test_the_survival_arms_carry_an_age_head_and_lp_does_not() -> None:
    torch = pytest.importorskip("torch", reason="needs torch")
    import e00738_model as model

    for mode in ("LD", "LM", "LR"):
        net = model.LevelNet(mode=mode, target_std=np.full(16, 0.2), noise=0.05,
                             curve=surv.GeneratorCurve() if mode != "LR" else None)  # fmt: skip
        assert net.age_head is not None
        ids = {id(p) for p in net.level_parameters()}
        assert {id(p) for p in net.age_head.parameters()} <= ids
        out = net.age_head(torch.zeros(2, model.N_AGE_FEATURES))
        assert out.shape == (2, common.N_AGE_CLASSES) and float(out.detach().abs().max()) == 0.0
    lp = model.LevelNet(mode="LP", target_std=np.full(16, 0.2), noise=0.05, curve=None)
    assert lp.age_head is None


def test_the_head_loss_adds_the_age_cross_entropy_only_with_labels() -> None:
    torch = pytest.importorskip("torch", reason="needs torch")
    import e00738_model as model
    import e00738_train as train
    from test_e00738_model import make_inputs

    net = model.LevelNet(
        mode="LD", target_std=np.full(16, 0.2), noise=0.05, curve=surv.GeneratorCurve()
    )
    net.eval()
    inp = make_inputs()

    class B:
        inputs = inp
        target = torch.zeros(4, 48)

    plain = train.head_forward(net, B, None)
    labels = torch.tensor([0, 1, 2, 5])
    with_ce = train.head_forward(net, B, labels)
    # zero final weights give a uniform class distribution: the cross-entropy is log 6 per sample
    np.testing.assert_allclose(
        (with_ce - plain).detach().numpy(), np.full((4, 48), np.log(6.0)), atol=1e-5
    )


# --- the age head's Phase 0 check ---------------------------------------------------------------


def synthetic_rows(*, n: int, seed: int, separable: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    label = rng.choice(common.N_AGE_CLASSES, size=n, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    x = rng.normal(size=(n, 48)).astype(np.float32)
    if separable:
        x[np.arange(n), label] += 6.0
    age = np.where(label > 0, np.array([0, 1.0, 4.0, 8.0, 12.0, 30.0])[label], -1.0)
    return {"x": x, "label": label, "age": age, "depth": np.where(label > 0, 3.0, 0.0)}


def test_the_age_head_check_passes_on_separable_rows_and_fails_on_noise(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("torch", reason="needs torch")
    import e00738_run as run

    monkeypatch.setattr(common, "OUT", tmp_path)
    monkeypatch.setattr(_ah(), "EPOCHS", 40)
    monkeypatch.setattr(common, "HEAD_LR", 1e-2)
    monkeypatch.setattr(run, "AGE_ROW_PASSES", (0, 1))
    for separable, should_pass in ((True, True), (False, False)):
        for m in common.FOLDS:
            tr = synthetic_rows(n=600, seed=hash(m) % 1000, separable=separable)
            real = synthetic_rows(n=300, seed=1, separable=separable)
            real = real["x"][real["label"] == 0]
            arrays = {"noise": np.array(0.2), "real_x": real,
                      "real_inside_transfer": np.zeros(len(real), bool),
                      "transfer_x": real[:5], "transfer_age": np.array([0.1, 1.0, 3.0, 4.0, 5.0])}  # fmt: skip
            for p in (0, 1):
                arrays |= {f"x_{p}": tr["x"], f"label_{p}": tr["label"], f"age_{p}": tr["age"],
                           f"depth_{p}": tr["depth"]}  # fmt: skip
            (tmp_path / "agehead").mkdir(exist_ok=True)
            np.savez_compressed(tmp_path / "agehead" / f"rows_{m}.npz", **arrays)  # ty: ignore[invalid-argument-type]
        if should_pass:
            run.task_age_head_check()
            out = (tmp_path / "agehead" / f"check_{common.FOLDS[0]}.json").read_text()
            assert '"passed": true' in out
        else:
            with pytest.raises(RuntimeError, match="age head"):
                run.task_age_head_check()


def test_the_age_head_verdict_applies_each_limit() -> None:
    held = {"a": {"s1_mae_days": 2.0, "s2_auc": 0.9}, "b": {"s1_mae_days": 2.4, "s2_auc": 0.89}}
    ok = _ah().verdict(held=held, s3_by_fold={"a": 0.04, "b": 0.06}, s3_pooled=0.05)
    assert ok["passed"]
    assert not _ah().verdict(
        held={**held, "c": {"s1_mae_days": 2.6, "s2_auc": 0.9}}, s3_by_fold={}, s3_pooled=0.0
    )["s1"]["passed"]
    assert not _ah().verdict(
        held={"a": {"s1_mae_days": 2.0, "s2_auc": 0.87}}, s3_by_fold={}, s3_pooled=0.0
    )["s2"]["passed"]
    assert not _ah().verdict(held=held, s3_by_fold={"a": 0.11}, s3_pooled=0.03)["s3"]["passed"]
    assert not _ah().verdict(held=held, s3_by_fold={"a": 0.04}, s3_pooled=0.051)["s3"]["passed"]


def test_the_posterior_median_age_reads_the_visible_classes() -> None:
    pi = np.array(
        [
            [0.0, 0.7, 0.2, 0.1, 0.0, 0.0],
            [0.0, 0.1, 0.1, 0.7, 0.1, 0.0],
            [0.9, 0.0, 0.0, 0.0, 0.05, 0.05],
        ]
    )
    assert _ah().posterior_median_age(pi=pi).tolist() == [1.0, 8.0, 12.0]


# --- the visible and older slices and the net effect ---------------------------------------------


def test_the_visible_and_older_slices_split_the_in_force_rows_at_14_days() -> None:
    origin = np.array([48 * 10, 48 * 10, 48 * 10, 48 * 10])
    onset = np.array([48 * 10 - 48 * 2, 48 * 10 - 48 * 13, 48 * 10 - 48 * 14, 48 * 10 - 48 * 40])
    end = onset + 48 * 60
    masks = score.row_masks(
        prim=np.arange(4), origin_idx=origin, valid_idx=origin + 48 * 5, lead_day=np.full(4, 5),
        onset=onset, end=end, clipped=np.zeros(4, bool),
    )  # fmt: skip
    assert masks[common.VISIBLE_SLICE].tolist() == [True, True, False, False]
    assert masks[common.OLDER_SLICE].tolist() == [False, False, True, True]
    assert (masks[common.VISIBLE_SLICE] | masks[common.OLDER_SLICE]).tolist() == masks[
        "in_force"
    ].tolist()


def test_the_visible_share_and_its_sensitivities() -> None:
    assert common.Q_MAIN == 0.02
    assert common.Q_VALUES == (0.0145, 0.02, 0.04)
    assert score.net_effect(c=-2.5, v=0.0, q=common.Q_MAIN) == pytest.approx(-0.05)
    assert score.net_effect(c=-1.5, v=0.0, q=common.Q_MAIN) == pytest.approx(common.N3_THRESHOLD)
    assert common.N1_THRESHOLD == -0.05 and common.N3_THRESHOLD == -0.03


# --- the gate bars and the member-path check -----------------------------------------------------


def test_the_gate_bars_carry_the_separable_mass() -> None:
    import e00738_gate as gate

    bars = gate.follow_bars(m1_follow=0.2, discount_follow=0.8, discount_depth=0.74)
    assert bars["separable"] == common.SEPARABLE_MASS == 0.90
    assert bars["lp_follow_bar"] == pytest.approx(0.75 * 0.8 * 0.8 * 0.9)
    assert bars["depth_ratio_bar"] == pytest.approx(0.7 * 0.8 * 0.74 * 0.9)
    assert gate.CHECK2_AGES == (3.0, 13.0)


def test_marginal_paths_with_a_one_hot_class_match_the_conditional_paths() -> None:
    curve = surv.GeneratorCurve()
    base_q = np.tile(np.linspace(0.1, 0.5, 11), (48, 1))
    leads = np.arange(48) / 48.0 + 2.0
    age = common.AGE_CLASS_DAYS[1]
    pi = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    got, off = members.marginal_paths_at_leads(
        base_q=base_q, depth=0.1, pi=pi, lead_days=leads, curve=curve
    )
    want, ended = members.paths_at_leads(
        base_q=base_q, depth=0.1, age_days=age, lead_days=leads, curve=curve
    )
    np.testing.assert_allclose(got, want)
    np.testing.assert_allclose(off, ended)


def test_marginal_paths_hold_no_shift_for_the_none_share() -> None:
    curve = surv.GeneratorCurve()
    base_q = np.tile(np.linspace(0.1, 0.5, 11), (48, 1))
    leads = np.full(48, 0.5)
    pi = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    _, off = members.marginal_paths_at_leads(
        base_q=base_q, depth=0.1, pi=pi, lead_days=leads, curve=curve
    )
    p = surv.ratio(curve=curve, age_days=np.full(48, 1.0), lead_days=leads)
    assert abs((1.0 - off[0]) - 0.5 * p[0]) < 0.03
