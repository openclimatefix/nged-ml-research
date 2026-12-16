# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 803: the out-of-fold split, the knot clamp, the moments, and the gate.

The tests build small synthetic frames and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import ast
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00803_paths import add_to_sys_path

add_to_sys_path()

import e00803_gate
import e00803_oof
import e00803_settings as cfg
from e00799_world import knot_position

CODE_DIR = Path(__file__).resolve().parent


def _dates(first: date, days: int) -> pl.DataFrame:
    return pl.DataFrame({"local_date": [first + timedelta(days=i) for i in range(days)]})


# --- the out-of-fold split ----------------------------------------------------------------------


def test_every_date_has_one_group_and_blocks_are_four_weeks() -> None:
    """Check that every date has one group and blocks are four weeks."""
    frame = _dates(date(2020, 10, 12), 28 * 8).with_columns(
        group=e00803_oof.oof_group(dates=pl.col("local_date")),
        start=e00803_oof.block_start(dates=pl.col("local_date")),
    )
    assert set(frame["group"].unique().to_list()) == set(range(cfg.OOF_GROUPS))
    assert frame["start"].n_unique() == 8
    first = frame.filter(pl.col("start") == date(2020, 10, 12))
    assert first.height == 28
    assert first["group"].n_unique() == 1


def test_drop_group_removes_its_blocks_and_three_embargo_days_each_side() -> None:
    """Check that drop group removes its blocks and three embargo days each side."""
    frame = _dates(date(2020, 10, 12), 28 * 8)
    kept = e00803_oof.drop_group(frame=frame, group=1)
    removed = set(frame["local_date"]) - set(kept["local_date"])
    block_dates = {
        d
        for d in frame["local_date"]
        if e00803_oof.oof_group(dates=pl.lit(d)) is not None
        and frame.filter(pl.col("local_date") == d).select(
            g=e00803_oof.oof_group(dates=pl.col("local_date"))
        )["g"][0]
        == 1
    }
    assert block_dates <= removed
    embargo = removed - block_dates
    assert embargo
    for day in embargo:
        near = [abs((day - b).days) for b in block_dates]
        assert min(near) <= cfg.OOF_EMBARGO_DAYS
    # Each held block (28 days) loses 3 days before and 3 days after, except at the frame's edge.
    assert len(removed) <= len(block_dates) + 2 * cfg.OOF_EMBARGO_DAYS * 2 * 2


def test_the_embargo_never_touches_a_date_of_the_held_group() -> None:
    """Check that the embargo never touches a date of the held group."""
    frame = _dates(date(2020, 10, 12), 28 * 8).with_columns(
        g=e00803_oof.oof_group(dates=pl.col("local_date")),
        e=e00803_oof.in_embargo(dates=pl.col("local_date"), group=2),
    )
    assert frame.filter((pl.col("g") == 2) & pl.col("e")).is_empty()


def test_look_ahead_check_a_a_network_never_trains_on_its_held_block() -> None:
    """Check (a) of the plan: no out-of-fold network's rows touch the held block or its embargo."""
    frame = _dates(date(2020, 10, 12), 28 * 12)
    for group in range(cfg.OOF_GROUPS):
        kept = e00803_oof.drop_group(frame=frame, group=group)
        held = kept.with_columns(g=e00803_oof.oof_group(dates=pl.col("local_date")))
        assert held.filter(pl.col("g") == group).is_empty()
        embargoed = kept.filter(e00803_oof.in_embargo(dates=pl.col("local_date"), group=group))
        assert embargoed.is_empty()


def test_clamp_knot_position_reads_the_last_knot_before_the_start() -> None:
    """Check that clamp knot position reads the last knot before the start."""
    from e00799_settings import GB_799

    times = pl.Series(
        "time", [datetime(2021, 3, 20, 12), datetime(2021, 3, 27, 0), datetime(2021, 1, 5, 0)]
    )
    position = (
        pl.DataFrame({"time": times})
        .select(p=knot_position(settings=GB_799, times=pl.col("time")))["p"]
        .to_numpy()
    )
    starts = pl.Series("start", [date(2021, 3, 10), date(2021, 3, 10), date(2021, 2, 1)])
    clamped = e00803_oof.clamp_knot_position(settings=GB_799, starts=starts, position=position)
    # 10 March 2021 is in the knot month 2021-03, which is knot 5 from 2020-10; floor is 5.
    assert clamped[0] == pytest.approx(5.0)
    assert clamped[1] == pytest.approx(5.0)
    # A row before its start's knot keeps its own (smaller) position.
    assert clamped[2] == pytest.approx(position[2])
    assert (clamped <= position).all()


# --- the moments, the gradient, and stage 2 -------------------------------------------------------


def test_moments_do_not_depend_on_the_order_of_the_components() -> None:
    """Check that moments do not depend on the order of the components."""
    torch = pytest.importorskip("torch")
    import e00803_stage2 as stage2

    gen = torch.Generator().manual_seed(0)
    out = torch.randn(20, 9, generator=gen)
    permutation = [2, 0, 1]
    shuffled = torch.cat(
        [out[:, :3][:, permutation], out[:, 3:6][:, permutation], out[:, 6:][:, permutation]], dim=1
    )
    torch.testing.assert_close(
        stage2.mixture_moments(out=out), stage2.mixture_moments(out=shuffled)
    )


def test_moments_match_a_direct_computation() -> None:
    """Check that moments match a direct computation."""
    torch = pytest.importorskip("torch")
    import e00803_stage2 as stage2

    out = torch.tensor([[0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    mean, log_sd, skew = stage2.mixture_moments(out=out)[0]
    assert float(mean) == pytest.approx(0.0, abs=1e-6)
    # Variance of three equal-weight unit Gaussians at -1, 0, 1: 1 + 2/3.
    assert float(log_sd) == pytest.approx(0.5 * np.log(1 + 2 / 3), abs=1e-5)
    assert float(skew) == pytest.approx(0.0, abs=1e-5)


def test_moments_gradient_is_finite_for_a_near_degenerate_mixture() -> None:
    """Check that moments gradient is finite for a near degenerate mixture."""
    torch = pytest.importorskip("torch")
    import e00803_stage2 as stage2

    out = torch.tensor(
        [
            [
                20.0,
                -20.0,
                -20.0,
                0.0,
                6.0,
                -6.0,
                -3.0,
                -3.0,
                -3.0,
            ],  # one weight near 1, sds at the floor
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 3.0, 3.0, 3.0],
        ],
        requires_grad=True,
    )
    stage2.mixture_moments(out=out).sum().backward()
    assert torch.isfinite(out.grad).all()


def _tiny_stage1_and_stage2(torch):  # noqa: ANN001, ANN202
    import e00803_stage2 as stage2

    gen = torch.Generator().manual_seed(1)
    rows = 64
    group_out = torch.randn(rows, cfg.N_GROUPS, 9, generator=gen)
    moments = stage2.mixture_moments(out=group_out).numpy()
    target = moments[:, :, 0].sum(axis=1)
    coef, intercept = stage2.fit_ridge(features=moments[:, :, 0], target=target)
    net = stage2.SummationNet(
        scale=stage2.InputScale.fit(moments=moments),
        ridge_coef=coef,
        ridge_intercept=intercept,
        widths=None,
    )
    # A trained H1 has a non-zero last layer; the zero start would give stage 1 no gradient.
    torch.nn.init.normal_(net.mixer[-1].weight, std=0.1)
    return stage2, net, group_out


def test_the_national_loss_reaches_stage_one_and_the_gradient_is_finite() -> None:
    """The national loss gives a non-zero, finite gradient on stage 1's weights (H3a)."""
    torch = pytest.importorskip("torch")
    import e00799_model as m799

    stage2, net, _ = _tiny_stage1_and_stage2(torch)
    widths = m799.Widths(weather=2, history=1, datetime=2, mixer=1)
    stage1 = m799.GbK1(n_series=15, n_knots=3, widths=widths)
    stage1.pretraining = False
    stage1.table = torch.zeros(15, 4, widths.weather + widths.datetime)
    stage1.freeze_old_knots()
    n_columns = widths.n_features + 9
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(8, cfg.N_GROUPS, n_columns, generator=gen)
    x[:, :, widths.lag_column(name="knot_position")] = 1.0
    x[:, :, widths.lag_column(name="day_lag_index")] = -1.0
    x[:, :, widths.lag_column(name="week_lag_index")] = -1.0
    data = stage2.Stage2Data(
        group_out=torch.zeros(8, cfg.N_GROUPS, 9),
        lag=torch.randn(8, 6, generator=gen),
        national=torch.zeros(8, 1),
        z=torch.randn(8, generator=gen),
        group_z=torch.randn(8, cfg.N_GROUPS, generator=gen),
        group_x=x,
    )
    series = torch.arange(1, cfg.N_GROUPS + 1)
    loss, _ = stage2.joint_loss(
        stage1=stage1, net=net, data=data, index=torch.arange(8), series=series, group_weight=0.0
    )
    loss.backward()
    grads = [p.grad for p in stage1.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0.0 for g in grads)


def test_ridge_recovers_a_linear_map() -> None:
    """Check that ridge recovers a linear map."""
    pytest.importorskip("torch")
    from e00803_stage2 import fit_ridge

    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 5))
    y = x @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 4.0
    coef, intercept = fit_ridge(features=x, target=y)
    assert np.allclose(coef, [1.0, -2.0, 0.5, 0.0, 3.0], atol=0.1)
    assert intercept == pytest.approx(4.0, abs=0.2)


def test_stage2_fit_lowers_the_held_loss_on_a_learnable_target() -> None:
    """Check that stage2 fit lowers the held loss on a learnable target."""
    torch = pytest.importorskip("torch")
    stage2, net, group_out = _tiny_stage1_and_stage2(torch)
    moments = stage2.mixture_moments(out=group_out)
    z = moments[:, :, 0].sum(dim=1) * 0.5
    data = stage2.Stage2Data(
        group_out=group_out,
        lag=torch.zeros(len(z), 6),
        national=torch.zeros(len(z), 1),
        z=z.detach(),
    )
    result = stage2.train_stage2(net=net, train=data, held=data, seed=0, max_epochs=30)
    assert result.best_val < result.initial_val


# --- the gate and the code guards ----------------------------------------------------------------


def test_the_pinned_import_hashes_match_the_files_on_disk() -> None:
    """Check that the pinned import hashes match the files on disk."""
    assert e00803_gate.edited_imports() == []


def test_every_attribute_taken_from_an_imported_module_exists() -> None:
    """The guard of the `ml-experiment` skill: a name imported from 799 must exist."""
    import importlib

    pytest.importorskip("torch")
    for path in sorted(CODE_DIR.glob("e00803_*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            ours = (
                isinstance(node, ast.ImportFrom)
                and node.module
                and not node.level
                and node.module.startswith(("e00799", "e00778", "e00397", "e00803", "studies"))
            )
            if ours:
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"


def test_the_exit_codes_differ() -> None:
    """Check that the exit codes differ."""
    codes = [
        e00803_gate.EXIT_GATE,
        e00803_gate.EXIT_CHAIN_FAILED,
        e00803_gate.EXIT_GPU_BUSY,
        e00803_gate.EXIT_STOP_LINE,
        e00803_gate.EXIT_PHASE_REFUSED,
    ]
    assert len(set(codes)) == len(codes)
    pytest.importorskip("torch")
    import e00803_chain

    assert e00803_chain.EXIT_SHORT_FOLD not in codes


def test_a_failure_record_keeps_the_message_and_the_traceback(tmp_path: Path) -> None:
    """Check that a failure record keeps the message and the traceback."""
    pytest.importorskip("torch")
    import traceback

    def fail() -> None:
        msg = "boom"
        raise RuntimeError(msg)

    try:
        fail()
    except RuntimeError as error:
        record = {"message": str(error), "traceback": traceback.format_exc()}
    path = e00803_gate.failure_path(root=tmp_path, month="2025-01", seed=0)
    e00803_gate.write_atomic(path=path, text=json.dumps(record))
    loaded = json.loads(path.read_text())
    assert loaded["message"] == "boom"
    assert "RuntimeError" in loaded["traceback"]


def test_a_real_run_without_markers_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a real run without markers is refused."""
    monkeypatch.setattr(e00803_gate, "experiment_dir", lambda: tmp_path)
    with pytest.raises(e00803_gate.GateError, match="missing"):
        e00803_gate.require_markers()


def test_the_smoke_folder_must_lie_under_the_scratch_folder(tmp_path: Path) -> None:
    """Check that the smoke folder must lie under the scratch folder."""
    with pytest.raises(ValueError, match="not under"):
        e00803_gate.gate_or_smoke(smoke=True, smoke_dir=tmp_path)


def test_no_script_names_a_home_path() -> None:
    """Check that no script names a home path."""
    for path in CODE_DIR.glob("*.py"):
        assert "/home/" + "jack" not in path.read_text(), path.name


def test_the_contrasts_and_the_levels_match_the_plan() -> None:
    """Check that the contrasts and the levels match the plan."""
    assert cfg.CONTRAST_COUNT == 5
    assert pytest.approx(99.0) == cfg.CONTRAST_LEVEL
    assert [name for name, _, _ in cfg.CONTRASTS] == [f"C{i}" for i in range(1, 6)]
    assert cfg.FULL_ARMS == ("h1", "h2", "h1-all15")
    assert [a.name for a in cfg.ARMS if a.kind == "main"] == list(cfg.FULL_ARMS)
    assert cfg.arms_of(stage="F") == cfg.FULL_ARMS
    assert set(cfg.arms_of(stage="S")) >= {"h3a", "h3b", "h1-ins", "h1-held"}
    used = {arm for _, t, r in cfg.CONTRASTS for arm in (t, r)} - {"k1-ns"}
    assert used <= set(cfg.FULL_ARMS)
    assert cfg.STAGE2_INPUTS == 42
    assert len(cfg.plan_jobs(stage="S")) == 12
    assert len(cfg.plan_jobs(stage="F")) == 111


def test_keep_mask_selects_the_same_rows_as_drop_group() -> None:
    """Check that the chain's row mask and the look-ahead check's filter keep the same dates."""
    pytest.importorskip("torch")
    from e00803_chain import keep_mask

    dates = pl.date_range(date(2019, 1, 1), date(2021, 6, 30), "1d", eager=True)
    frame = pl.DataFrame({"local_date": dates})
    for group in range(cfg.OOF_GROUPS):
        mask = keep_mask(keys=frame, group=group)
        kept = e00803_oof.drop_group(frame=frame, group=group)
        assert frame.filter(pl.Series(mask))["local_date"].to_list() == kept["local_date"].to_list()
    assert keep_mask(keys=frame, group=None).all()


def test_stop_lines_count_each_part_and_failed_pairs(tmp_path: Path) -> None:
    """Check that stage F has separate stage 1 and fine-tune stop lines and counts failed time."""
    import e00803_launch

    log = tmp_path / "phases.jsonl"
    base = {"stage": "F", "device": "cuda", "month": "2020-01", "seed": 0}
    lines = [
        {
            **base,
            "exit_code": 0,
            "seconds": 9.0,
            "gpu_seconds": 8.0,
            "stage1_gpu_seconds": 8.0,
            "joint_gpu_seconds": 0.0,
        },
        {
            **base,
            "exit_code": 1,
            "seconds": 3600.0,
            "gpu_seconds": 0.0,
            "stage1_gpu_seconds": 0.0,
            "joint_gpu_seconds": 0.0,
        },
    ]
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    assert e00803_launch.logged_gpu_hours(log_path=log, stage="F") == pytest.approx(1 + 8 / 3600)
    assert e00803_launch.logged_gpu_hours(log_path=log, stage="F", part="joint_gpu_seconds") == 0.0
    assert e00803_launch.stop_line_reached(log_path=log, stage="F") is None
    big = {
        **base,
        "exit_code": 0,
        "seconds": 1.0,
        "gpu_seconds": 3.1 * 3600,
        "stage1_gpu_seconds": 0.0,
        "joint_gpu_seconds": 3.1 * 3600,
    }
    log.write_text(json.dumps(big) + "\n")
    assert "joint_gpu_seconds" in (e00803_launch.stop_line_reached(log_path=log, stage="F") or "")


def test_score_final_refuses_a_missing_pair(tmp_path: Path) -> None:
    """Check that the final scorer raises when a pair has no done file."""
    pytest.importorskip("torch")
    import e00803_score

    bad = e00803_score.bad_pairs(root=tmp_path, months=["2023-01"], seeds=(0, 1))
    assert bad == {("2023-01", 0), ("2023-01", 1)}


def test_a_retried_pair_does_not_count_as_failed(tmp_path: Path) -> None:
    """Check that a pair with a stale failure record but a current done file is good."""
    pytest.importorskip("torch")
    import e00803_score

    folder = e00803_gate.pair_dir(root=tmp_path, month="2023-01", seed=0)
    folder.mkdir(parents=True)
    (folder / "done.json").write_text(json.dumps({"fingerprint": e00803_gate.code_fingerprint()}))
    e00803_gate.failure_path(root=tmp_path, month="2023-01", seed=0).write_text("{}")
    assert e00803_score.bad_pairs(root=tmp_path, months=["2023-01"], seeds=(0,)) == frozenset()
    (folder / "done.json").write_text(json.dumps({"fingerprint": "old"}))
    assert e00803_score.bad_pairs(root=tmp_path, months=["2023-01"], seeds=(0,)) == {("2023-01", 0)}


def test_the_projection_uses_whole_bundle_seconds(tmp_path: Path) -> None:
    """Check that the screen's projection reads the groups bundle's wall seconds."""
    pytest.importorskip("torch")
    import e00803_score

    for seed, seconds in ((0, 100.0), (1, 200.0)):
        folder = e00803_gate.pair_dir(root=tmp_path, month="2022-06", seed=seed)
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(
            json.dumps({"stage1_seconds_by_mode": {"groups": seconds, "all15": 999.0}})
        )
    out = e00803_score.projected_full_stage1_hours(root=tmp_path, months=["2022-06"], seeds=(0, 1))
    assert out["measured_bundles"] == 2
    assert out["projected_stage1_gpu_hours"] == pytest.approx(150.0 * cfg.FULL_RUN_PAIRS / 3600)


def test_stage2_widths_are_recorded_for_both_kinds_of_net() -> None:
    """Check that the stage 2 widths come from the net: a tuple with encoders, else None."""
    pytest.importorskip("torch")
    from e00803_chain import stage2_widths
    from e00803_stage2 import InputScale, SummationNet

    moments = np.random.default_rng(0).normal(size=(50, cfg.N_GROUPS, 3))
    kwargs = {
        "scale": InputScale.fit(moments=moments),
        "ridge_coef": np.zeros(cfg.N_GROUPS),
        "ridge_intercept": 0.0,
    }
    assert stage2_widths(net=SummationNet(widths=None, **kwargs)) is None
    assert stage2_widths(net=SummationNet(widths=(5, 4, 3, 2), **kwargs)) == [5, 4, 3, 2]


def test_a_short_fold_uses_five_out_of_fold_groups() -> None:
    """Check that the fold rule picks 4 groups when long enough, else 5, else raises."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from e00803_chain import ShortFoldError, choose_oof_groups, oof_training_hours

    def fold(days: int) -> SimpleNamespace:
        frame = _dates(date(2020, 10, 29), days)
        frame = frame.join(pl.DataFrame({"hour": range(24 * cfg.N_GROUPS)}), how="cross")
        return SimpleNamespace(keys=frame)

    found = None
    for days in range(500, 900, 5):
        train = fold(days)
        four = min(oof_training_hours(train=train, mode="groups", n_oof=4))
        five = min(oof_training_hours(train=train, mode="groups", n_oof=5))
        if four < cfg.MIN_OOF_TRAIN_HOURS <= five:
            found = days
            break
    assert found is not None
    kwargs = {"mode": "groups", "month": "2023-01", "limit_days": None}
    assert choose_oof_groups(train=fold(found), **kwargs) == 5
    assert choose_oof_groups(train=fold(1000), **kwargs) == 4
    with pytest.raises(ShortFoldError):
        choose_oof_groups(train=fold(100), **kwargs)
    assert choose_oof_groups(train=fold(300), mode="groups", month="2023-01", limit_days=10) == 4


def test_five_group_blocks_keep_the_same_rule_as_four() -> None:
    """Check that keep_mask and drop_group agree with five groups, and no block is trained on."""
    pytest.importorskip("torch")
    from e00803_chain import keep_mask

    frame = _dates(date(2019, 1, 1), 900)
    for group in range(5):
        mask = keep_mask(keys=frame, group=group, groups=5)
        kept = e00803_oof.drop_group(frame=frame, group=group, groups=5)
        assert frame.filter(pl.Series(mask))["local_date"].to_list() == kept["local_date"].to_list()
        assert not kept.select(
            held=e00803_oof.oof_group(dates=pl.col("local_date"), groups=5) == group
        )["held"].any()
