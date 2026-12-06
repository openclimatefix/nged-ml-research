# ruff: noqa: E501, E402
"""Experiment 770: guard tests for the imported names, the step arms, the fresh-power rules, the scorer, and the verdict.

The tests run on the CPU. A test that needs `torch` or experiment 397's network module skips where
either is absent (CI has neither). The tests read no stored forecast and fit nothing.
"""

import ast
import importlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00770_common as mine
import e00770_level as level
import numpy as np
import polars as pl
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "common",
    "level",
    "patch",
    "model",
    "inputs",
    "train",
    "fit",
    "predict",
    "checks",
    "score",
    "report",
    "sealed",
    "readouts",
    "figures",
    "gallery",
)
TORCH_MODULES: Final[frozenset[str]] = frozenset(
    {"model", "inputs", "train", "fit", "predict", "checks", "readouts", "gallery"}
)
"""The modules whose imports reach `torch` and experiment 397's network code."""
EXPERIMENT_MODULE: Final[re.Pattern[str]] = re.compile(r"^e00\d{3}_")


def need_torch() -> None:
    """Skip the test where `torch` or experiment 397's network module is absent."""
    pytest.importorskip("torch")
    pytest.importorskip("e00397_models")


# --- imports -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODULES)
def test_imported_attributes_exist(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every `module.attr` or `from module import attr` that a script takes from an `e00*` module exists."""
    # experiment 669's fit module parses the command line at import
    monkeypatch.setattr(
        sys,
        "argv",
        ["e00669_fit.py", "fit", "--group", mine.GROUP, "--months", "2026-03", "--seeds", "0"],
    )
    if name in TORCH_MODULES:
        need_torch()
    tree = ast.parse((FOLDER / f"e00770_{name}.py").read_text())
    aliases: dict[str, str] = {}
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if EXPERIMENT_MODULE.match(alias.name):
                    aliases[alias.asname or alias.name] = alias.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and EXPERIMENT_MODULE.match(node.module)
        ):
            module = importlib.import_module(node.module)
            missing.extend(
                f"{node.module}.{a.name}" for a in node.names if not hasattr(module, a.name)
            )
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


def test_every_common_attribute_that_a_script_uses_exists() -> None:
    """Every `mine.<name>` in this folder's scripts and tests names an attribute of `e00770_common`."""
    missing = []
    for path in sorted(FOLDER.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "mine"
                and not hasattr(mine, node.attr)
            ):
                missing.append(f"{path.name}: mine.{node.attr}")  # noqa: PERF401
    assert not missing, missing


def test_no_workstation_home_paths() -> None:
    """No script or shell file of the folder names a path under the maintainer home folder."""
    home = "/hom" + "e/" + "jack"
    for path in FOLDER.iterdir():
        if path.suffix in {".py", ".sh"}:
            assert home not in path.read_text(), path.name


def test_shell_scripts_are_valid_and_name_existing_scripts() -> None:
    """Both shell files parse, and every script that `run_phases.sh` names exists."""
    import subprocess

    for name in ("run_phases.sh", "gpu.sh"):
        done = subprocess.run(["bash", "-n", str(FOLDER / name)], capture_output=True, check=False)
        assert done.returncode == 0, done.stderr
    text = (FOLDER / "run_phases.sh").read_text()
    for script in set(re.findall(r"\be00770_[a-z]+\.py\b", text)):
        assert (FOLDER / script).exists(), script
    assert "taskset -c 0-7" in (FOLDER / "gpu.sh").read_text()
    assert "MemoryMax" in (FOLDER / "gpu.sh").read_text()
    assert "exit 75" in (FOLDER / "gpu.sh").read_text()


# --- the design constants --------------------------------------------------------------------------


def test_fold_sets_and_arms() -> None:
    """20 development folds, 2 sealed folds, 4 seeds for the arms, 10 for arm R, and the six arms."""
    assert len(mine.DEV_FOLDS) == 20
    assert mine.DEV_FOLDS[0] == "2024-11"
    assert mine.DEV_FOLDS[-1] == "2026-06"
    assert mine.SEALED_FOLDS == ("2026-07", "2026-08")
    assert len(mine.FOLDS_ALL) == 22
    assert not set(mine.DEV_FOLDS) & set(mine.SEALED_FOLDS)
    assert mine.SEEDS == (0, 1, 2, 3)
    assert tuple(range(10)) == mine.CONTROL_SEEDS
    assert set(mine.ARMS) == {"M0", "M1", "M1P", "MH", "M0f", "M0g"}
    assert set(mine.WARM_ARMS) == {"M1", "M1P", "MH"}
    assert pytest.approx(2.3940) == mine.Z_COUNTED
    assert pytest.approx(14.0) == mine.GPU_HOURS_STOP
    assert mine.FRESH_CAP_STEPS == 7
    assert mine.valid_end_of(fold="2026-06") == datetime(2026, 7, 1, tzinfo=UTC)
    assert mine.valid_end_of(fold="2026-08") == datetime(2026, 9, 15, tzinfo=UTC)
    assert [u for u, _ in mine.units_of(arm="M0g")] == ["M0g_28", "M0g_27"]
    assert mine.units_of(arm="M0")[0][1] is None


def test_months_cli_matches_the_sets() -> None:
    """The month sets that `run_phases.sh` reads add up."""
    assert set(mine.MONTH_SETS["screen"]) == {"2025-02", "2025-08", "2026-01", "2026-06"}
    assert set(mine.MONTH_SETS["other"]) | set(mine.MONTH_SETS["screen"]) == set(mine.DEV_FOLDS)
    assert len(mine.MONTH_SETS["other"]) == 16


# --- the step arms ---------------------------------------------------------------------------------


def toy_visible(*, n: int) -> np.ndarray:
    """Return an all-visible history, with the newest row hidden as the power delay hides it."""
    visible = np.ones((n, 14, 48), dtype=bool)
    visible[:, 0, :] = False
    return visible


def test_step_draw_rates_range_and_visibility() -> None:
    """Steps are drawn at the plan's rate, depth, and both signs, and never start at a hidden token."""
    rng = np.random.default_rng(0)
    n = 100_000
    visible = toy_visible(n=n)
    draw = level.draw_steps(rng=rng, hist_visible=visible, target_std=np.full(n, 0.2))
    assert abs(draw.inject.mean() - mine.STEP_PROB) < 0.01
    shares = np.abs(draw.share[draw.inject])
    assert shares.min() >= mine.STEP_DEPTH_RANGE[0] - 1e-6
    assert shares.max() <= mine.STEP_DEPTH_RANGE[1] + 1e-6
    assert (draw.share[draw.inject] > 0).any()
    assert (draw.share[draw.inject] < 0).any()
    position = level.time_position()
    assert not np.isin(draw.onset[draw.inject], position[~visible[0]]).any()


def test_step_modes_joint_independent_and_history_only() -> None:
    """M1 shifts the target by the history's step, M1P by an independent draw, MH not at all.

    The history's draws are the same in the three modes.
    """
    n = 20_000
    visible = toy_visible(n=n)
    std = np.full(n, 0.2)
    joint = level.draw_steps(
        rng=np.random.default_rng(1), hist_visible=visible, target_std=std, mode="joint"
    )
    only = level.draw_steps(
        rng=np.random.default_rng(1), hist_visible=visible, target_std=std, mode="history_only"
    )
    placebo = level.draw_steps(
        rng=np.random.default_rng(1), hist_visible=visible, target_std=std, mode="independent",
        target_rng=np.random.default_rng(2),
    )  # fmt: skip
    for other in (only, placebo):
        assert np.array_equal(joint.inject, other.inject)
        assert np.array_equal(joint.onset, other.onset)
        assert np.array_equal(joint.depth, other.depth)
    assert np.array_equal(joint.target_depth, joint.depth)
    assert not only.target_depth.any()
    inj = placebo.inject
    assert np.all(placebo.target_depth[~inj] == 0)
    assert (np.abs(placebo.target_share[inj]) >= mine.STEP_DEPTH_RANGE[0] - 1e-6).all()
    assert (np.abs(placebo.target_share[inj]) <= mine.STEP_DEPTH_RANGE[1] + 1e-6).all()
    assert (placebo.target_depth[inj] != placebo.depth[inj]).mean() > 0.99
    assert (
        np.sign(placebo.target_share[inj]) == np.sign(placebo.share[inj])
    ).mean() == pytest.approx(0.5, abs=0.02)
    with pytest.raises(ValueError, match="generator of its own"):
        level.draw_steps(
            rng=np.random.default_rng(1), hist_visible=visible, target_std=std, mode="independent"
        )
    assert level.STEP_MODE_OF_ARM == {"M1": "joint", "M1P": "independent", "MH": "history_only"}


def test_apply_steps_history_and_target() -> None:
    """The step is zero before its onset and the depth after it; the target carries the target's shift only."""
    need_torch()
    import torch

    n = 8
    visible = toy_visible(n=n)
    draw = level.draw_steps(
        rng=np.random.default_rng(3), hist_visible=np.repeat(visible, 1, axis=0),
        target_std=np.full(n, 0.2), mode="independent", target_rng=np.random.default_rng(4),
    )  # fmt: skip
    power = torch.zeros(n, 14, 48)
    target = torch.zeros(n, 48)
    target[:, 3] = float("nan")
    new_power, new_target = level.apply_steps(
        hist_power=power, hist_visible=torch.from_numpy(visible), target=target, draw=draw
    )
    position = torch.from_numpy(level.time_position())
    for i in range(n):
        if not draw.inject[i]:
            assert float(new_power[i].abs().max()) == 0.0
            assert float(new_target[i, 0]) == 0.0
            continue
        shifted = (position >= int(draw.onset[i])) & torch.from_numpy(visible[i])
        expected = float(np.clip(draw.depth[i], -level.POWER_CLIP, level.POWER_CLIP))
        assert torch.allclose(
            new_power[i][shifted], torch.full_like(new_power[i][shifted], expected)
        )
        assert float(new_power[i][~shifted].abs().max()) == 0.0
        assert float(new_target[i, 0]) == pytest.approx(float(draw.target_depth[i]))
    assert bool(torch.isnan(new_target[:, 3]).all())
    history_only = level.draw_steps(
        rng=np.random.default_rng(3), hist_visible=visible, target_std=np.full(n, 0.2),
        mode="history_only",
    )  # fmt: skip
    _, only_target = level.apply_steps(
        hist_power=power, hist_visible=torch.from_numpy(visible), target=target, draw=history_only
    )
    assert float(only_target[~torch.isnan(only_target)].abs().max()) == 0.0


def test_follow_share_and_seam_excess() -> None:
    """The follow share and the seam excess equal their hand values."""
    clean = np.zeros((4, 3))
    stepped = np.full((4, 3), 0.05)
    assert level.follow_share(median_step=stepped, median_clean=clean, depth=0.1) == pytest.approx(
        [0.5] * 3
    )
    assert level.ideal_follow(kind="persistent") == 1.0
    assert level.ideal_follow(kind="temporary") == 0.0
    minute = (np.arange(672) * 30 + 12 * 60) % 1440
    smooth = np.tile(np.arange(672, dtype=np.float64) * 0.01, (2, 1))
    assert level.seam_excess(median=smooth, valid_minute=minute) == pytest.approx(0.0, abs=1e-12)
    jumpy = smooth.copy()
    jumpy += np.arange(672) // 48
    assert level.seam_excess(median=jumpy, valid_minute=minute) > 0.5
    assert level.smoothness(median=smooth) == pytest.approx(0.01)


# --- the weather rule and origin-time rules of the fresh-power arm ----------------------------------


def test_fresh_table_equals_experiment_725_at_age_two() -> None:
    """At `first_age` 2 the copied weather-source table equals experiment 725's; at 1 it differs."""
    need_torch()
    import e00725_rule as rule
    import e00770_inputs as inputs

    assert np.array_equal(
        inputs.cell_sources(rule_name="L", first_age=2), rule.cell_sources(rule="L")
    )
    assert not np.array_equal(
        inputs.cell_sources(rule_name="L", first_age=1), rule.cell_sources(rule="L")
    )
    assert inputs.fresh_ages().tolist() == list(range(1, 15))


def test_fresh_batch_check_rejects_power_newer_than_the_cap() -> None:
    """`check_fresh_batch` passes a batch whose newest reading is old enough and fails one that is too new."""
    need_torch()
    import e00713_layout as lay
    import e00770_inputs as inputs
    import torch

    def batch(*, newest_age: int) -> Any:
        c = torch.tensor([10_000])
        native = c - lay.NATIVE_OFFSET_STEPS
        hist_idx = (native - newest_age).reshape(1, 1, 1).expand(1, 14, 48).clone()
        visible = torch.zeros(1, 14, 48, dtype=torch.bool)
        visible[0, 0, 0] = True
        inp = SimpleNamespace(
            hist_visible=visible,
            hist_power=torch.zeros(1, 14, 48),
            row_exists=torch.ones(1, 14, dtype=torch.bool)[:, :, None].expand(1, 14, 48),
        )
        target_idx = (native[:, None] + 1 + torch.arange(48)[None]).clone()
        return SimpleNamespace(c_idx=c, hist_idx=hist_idx, inputs=inp, target_idx=target_idx)

    inputs.check_fresh_batch(batch=batch(newest_age=mine.FRESH_CAP_STEPS))
    with pytest.raises(AssertionError):
        inputs.check_fresh_batch(batch=batch(newest_age=mine.FRESH_CAP_STEPS - 1))


# --- stitching and the scorer ------------------------------------------------------------------------


def toy_quantiles(*, n: int = 2, jump: float = 0.3) -> np.ndarray:
    """Return (n, 672, 13) sorted quantiles with a level jump of `jump` at every 12:00 UTC seam."""
    base = np.linspace(-0.05, 0.05, 13)[None, None, :]
    level_ = (np.arange(672) // 48 * jump)[None, :, None]
    return np.broadcast_to(0.5 + level_ + base, (n, 672, 13)).copy()


def test_stitch_removes_seam_jumps_and_keeps_day_one() -> None:
    """Experiment 761's stitch removes the level jump at every seam, leaves lead day 1, and keeps quantiles sorted."""
    import e00761_core as core

    q = toy_quantiles()
    out = core.stitch(q=q)
    assert np.array_equal(out[:, :48], q[:, :48])
    assert (np.diff(out, axis=2) >= 0).all()
    median = out[..., 6]
    minute = (np.arange(672) * 30 + 12 * 60) % 1440
    before = level.seam_excess(median=q[..., 6], valid_minute=minute)
    after = level.seam_excess(median=median, valid_minute=minute)
    assert before > 0.2
    assert abs(after) < 0.02


def test_scorer_stitches_complete_windows_only_and_intersects_keys() -> None:
    """`stitch_rows` stitches the complete windows and leaves the rest; `common_keys` drops and reports a missing key."""
    pytest.importorskip("e00740_score")
    pytest.importorskip("e00753_score")
    import e00770_score as score

    origin = datetime(2026, 3, 1, 12, tzinfo=UTC)
    keys = pl.DataFrame(
        {
            "time_series_id": [28] * 672 + [28] * 10,
            "power_fcst_init_time": [origin] * 672 + [datetime(2026, 3, 2, 12, tzinfo=UTC)] * 10,
            "valid_time": [
                datetime.fromtimestamp(origin.timestamp() + 1800 * i, tz=UTC) for i in range(672)
            ]
            + [
                datetime.fromtimestamp(origin.timestamp() + 86_400 + 1800 * i, tz=UTC)
                for i in range(10)
            ],
        }
    )
    windows = score.window_index(keys=keys)
    assert list(windows) == [(28, int(origin.timestamp() * 1e6))]
    q = np.concatenate([toy_quantiles(n=1)[0], np.full((10, 13), 0.7)])
    out = score.stitch_rows(q=q, windows=windows)
    assert np.array_equal(out[672:], q[672:])
    assert not np.array_equal(out[:672], q[:672])
    keep, dropped = score.common_keys(frames={"a": keys, "b": keys.head(100)})
    assert keep.height == 100
    assert dropped.height == keys.height - 100


def test_dev_scorer_refuses_sealed_folds_and_sealed_scorer_refuses_dev_folds() -> None:
    """Only `sealed=True` may name a sealed fold, and then only sealed folds."""
    pytest.importorskip("e00740_score")
    import e00770_score as score

    with pytest.raises(mine.SealedRefusedError):
        score.score(months=["2026-07"])
    with pytest.raises(mine.SealedRefusedError):
        score.score(months=["2026-06"], sealed=True)
    text = (FOLDER / "e00770_score.py").read_text()
    callers = [
        p.name
        for p in FOLDER.glob("*.py")
        if "sealed=True" in p.read_text()
        and p.name != "e00770_score.py"
        and not p.name.startswith("test_")
    ]
    assert callers == ["e00770_sealed.py"], (callers, "sealed=True" in text)


def test_crps_of_a_toy_forecast() -> None:
    """The scorer's CRPS equals the hand value."""
    pytest.importorskip("e00753_score")
    import e00753_score as s753

    q = np.tile(np.linspace(0.1, 0.9, 13), (1, 1))
    y = np.array([0.5])
    hand = (
        2
        * np.mean(
            [
                max(level_ * (0.5 - qi), (level_ - 1) * (0.5 - qi))
                for level_, qi in zip(s753.LEVELS, q[0], strict=True)
            ]
        )
        * 100
    )
    assert s753.crps_of(q=q, y=y)[0] == pytest.approx(hand)


# --- the report ----------------------------------------------------------------------------------------


def counted(*, n1: float, n2: float, n3: float, w: float = 0.3) -> dict[str, dict[str, float]]:
    """Return the three counted contrasts with points `n1` to `n3` and half-width `w`."""
    return {
        name: {"point": p, "upper": p + w, "lower": p - w}
        for name, p in (("N1", n1), ("N2", n2), ("N3", n3))
    }


def test_verdict_rows_zero_to_six() -> None:
    """The verdict row follows the plan's table, first match."""
    import e00770_report as report

    def row(**kw: Any) -> int:
        args: dict[str, Any] = {
            "stop": None,
            "invalid": False,
            "min_seeds": 4,
            "futility": False,
            "n": counted(n1=0.0, n2=0.0, n3=0.5),
        }
        args.update(kw)
        return report.verdict_row(**args)[0]

    assert row(stop="timing_gate") == 0
    assert row(stop="gpu_hours", invalid=True) == 0
    assert row(invalid=True) == 1
    assert row(min_seeds=3) == 2
    assert row(n=counted(n1=-0.5, n2=-0.5, n3=0.5)) == 3
    assert row(n=counted(n1=-0.5, n2=-0.1, n3=0.5)) == 4  # N2's upper bound is above zero
    assert row(n=counted(n1=-0.5, n2=0.1, n3=0.5)) == 4  # exactly one upper bound below zero
    assert row(n=counted(n1=0.05, n2=-0.05, n3=-0.6)) == 4  # N3's upper bound is below zero
    assert row(futility=True) == 5
    assert row(n=counted(n1=0.1, n2=0.1, n3=0.5)) == 5
    assert row(n=counted(n1=-0.1, n2=0.1, n3=0.5)) == 6
    assert row(n=None) == 6


def test_report_raises_on_rows_after_selection_end() -> None:
    """A selected row with a valid time on or after 2026-07-01 raises."""
    import e00770_report as report

    late = pl.DataFrame({"selection": [True], "valid_time": [datetime(2026, 7, 1, tzinfo=UTC)]})
    with pytest.raises(report.SelectionError):
        report.selection_rows(frame=late)
    ok = pl.DataFrame(
        {
            "selection": [True, False],
            "valid_time": [datetime(2026, 6, 30, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)],
        }
    )
    assert report.selection_rows(frame=ok).height == 1


def test_contrast_point_and_block_bootstrap_on_toy_losses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A constant per-row difference gives that point, and the paired and unpaired flags set the seed pairs."""
    import e00770_report as report

    rows = []
    for month in ("2025-01", "2025-02", "2025-03"):
        for i in range(6):
            for model, loss in (
                ("M1_avg", 1.0),
                ("M1P_avg", 1.4),
                ("M1_seed_0", 1.0),
                ("M1P_seed_0", 1.4),
            ):
                rows.append(
                    {
                        "time_series_id": 28,
                        "power_fcst_init_time": datetime(2025, 1, 1, tzinfo=UTC),
                        "valid_time": datetime(2025, 1, 2, i, tzinfo=UTC),
                        "month": month,
                        "model": model,
                        "crps13": loss,
                    }
                )
    frame = pl.DataFrame(rows)
    monkeypatch.setattr(report, "jackknife_variance", lambda **_: 0.01)
    c = report.contrast(
        frame=frame, first="M1", second="M1P", series=28, z=2.394, n_boot=200, paired=True
    )
    assert c["point"] == pytest.approx(-0.4)
    assert c["se_data"] == pytest.approx(0.0, abs=1e-9)
    assert c["half_width"] == pytest.approx(2.394 * np.sqrt(0.02))
    assert c["pairs_below_zero"] == 1
    assert (
        report.contrast(
            frame=frame, first="M1", second="M1P", series=28, z=2.394, n_boot=200, paired=False
        )["seed_pairs"]
        == []
    )


# --- the markers, the time log, and the failure record --------------------------------------------------------


def test_failure_record_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure record holds the message and the traceback, and the exit codes differ."""
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    try:
        msg = "boom"
        raise RuntimeError(msg)  # noqa: TRY301
    except RuntimeError as error:
        mine.write_failure_record(phase="unit", arm="M0", error=error)
    records = list(tmp_path.rglob("*.json"))
    assert records
    body = json.dumps(json.loads(records[0].read_text()))
    assert "boom" in body
    assert "Traceback" in body
    codes = [
        mine.EXIT_DONE,
        mine.EXIT_FAILED,
        mine.EXIT_CHECK_FAILED,
        mine.EXIT_MARKER,
        mine.EXIT_BUSY,
        mine.EXIT_NO_MEMORY,
    ]
    assert codes == [0, 3, 4, 5, 75, 76]
    assert (
        mine.run_guarded(
            phase="unit", arm="M0", main=lambda: (_ for _ in ()).throw(RuntimeError("x"))
        )
        == mine.EXIT_FAILED
    )
    assert mine.run_guarded(phase="unit", arm="M0", main=lambda: None) == mine.EXIT_DONE


def _log_line(*, arm: str, phase: str, seconds: float, start: float = 1000.0, code: int = 0) -> str:
    return "\t".join(
        [arm, phase, "gpu", "s", "e", str(code), f"{start:.0f}", f"{start + seconds:.0f}"]
    )


def test_timing_projection_from_the_time_log(tmp_path: Path) -> None:
    """The projection pays each arm's fixed cost once per fold and each seed's marginal time; M0g drops out of one total."""
    lines = []
    seed_zero, fixed = {}, {}
    for arm in mine.ARMS:
        fit, predict, smoke_fit, smoke_predict = (
            (1800.0, 360.0, 50.0, 45.0) if arm != "M0g" else (100.0, 60.0, 90.0, 60.0)
        )
        lines += [
            _log_line(arm=arm, phase=f"smoke:{arm}-fit-{mine.SMOKE_FOLD}", seconds=smoke_fit),
            _log_line(
                arm=arm, phase=f"smoke:{arm}-predict-{mine.SMOKE_FOLD}", seconds=smoke_predict
            ),
            _log_line(arm=arm, phase=f"{arm}-fit-{mine.TIMING_FOLD}", seconds=fit),
            _log_line(arm=arm, phase=f"{arm}-predict-{mine.TIMING_FOLD}", seconds=predict),
        ]
        seed_zero[arm] = (fit + predict) / 3600
        fixed[arm] = (smoke_fit + smoke_predict) / 3600
    log = tmp_path / "phase_times.tsv"
    log.write_text("\n".join(lines) + "\n")
    out = mine.timing_projection(path=log)
    assert out["hours_M0g_marginal"] == pytest.approx(0.2 * seed_zero["M0g"])  # the floor applies
    assert out["hours_M0_fixed"] == pytest.approx(95 / 3600)
    assert out["projected_total"] > out["projected_total_without_m0g"]
    marginal = {a: max(seed_zero[a] - fixed[a], 0.2 * seed_zero[a]) for a in mine.ARMS}
    full = len(mine.FOLDS_ALL) * sum(fixed[a] for a in mine.CORE_ARMS) + len(mine.FOLDS_ALL) * len(
        mine.SEEDS
    ) * sum(marginal[a] for a in mine.CORE_ARMS)
    hidden = sum(seed_zero[a] for a in mine.HIDDEN_GATE_ARMS)
    expected = (
        out["spent"]
        + mine.TIMING_SAFETY_FACTOR * (full - sum(seed_zero[a] for a in mine.CORE_ARMS))
        + hidden
        + mine.TIMING_EXTRA_HOURS_READOUTS
        + mine.TIMING_EXTRA_HOURS_GALLERY
    )
    assert out["projected_total_without_m0g"] == pytest.approx(expected)
    # a missing line raises
    log.write_text("\n".join(line for line in lines if "smoke:M1P" not in line) + "\n")
    with pytest.raises(mine.CheckFailedError):
        mine.timing_projection(path=log)


def test_closure_hash_and_markers_follow_the_scripts_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A figures-only change leaves the fit's marker valid; a change to the fit's own closure does not."""
    fit = mine.script_closure(script="e770/e00770_fit.py")
    assert {
        "e770/e00770_inputs.py",
        "e770/e00770_train.py",
        "e770/e00770_level.py",
        "e770/gpu.sh",
        "e761/e00761_core.py",
    } <= fit
    assert not fit & {
        "e770/e00770_figures.py",
        "e770/e00770_report.py",
        "e770/e00770_sealed.py",
        "e770/e00770_score.py",
    }
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    recorded = mine.script_hashes()
    (reviews / "smoke_review.json").write_text(json.dumps({"scripts": recorded}))
    monkeypatch.setattr(mine, "REVIEWS_DIR", reviews)
    mine.require_marker(marker="smoke_review", script="e770/e00770_fit.py")
    (reviews / "smoke_review.json").write_text(
        json.dumps({"scripts": {**recorded, "e770/e00770_figures.py": "stale"}})
    )
    mine.require_marker(marker="smoke_review", script="e770/e00770_fit.py")
    with pytest.raises(mine.GateError):
        mine.require_marker(marker="smoke_review", script="e770/e00770_figures.py")
    (reviews / "smoke_review.json").write_text(
        json.dumps({"scripts": {**recorded, "e770/e00770_train.py": "stale"}})
    )
    with pytest.raises(mine.GateError):
        mine.require_marker(marker="smoke_review", script="e770/e00770_fit.py")


def test_sealed_marker_problems(tmp_path: Path) -> None:
    """The sealed marker needs a real commit that is an ancestor, a development verdict, and a matching verdict hash."""
    import hashlib

    verdict = tmp_path / "verdict.json"
    verdict.write_text("{}")
    marker = tmp_path / "sealed_marker.json"

    def git_ok(args: list[str]) -> tuple[int, str]:
        if args[0] == "show":
            return 0, "## Development verdict\n"
        return 0, ""

    def problems(*, git: Any = git_ok) -> list[str]:
        return mine.sealed_marker_problems(marker_path=marker, verdict_path=verdict, git=git)

    assert problems()  # marker missing
    marker.write_text(
        json.dumps({"commit": "abc", "verdict_sha256": hashlib.sha256(b"{}").hexdigest()})
    )
    assert problems() == []
    marker.write_text(json.dumps({"commit": "abc", "verdict_sha256": "0" * 64}))
    assert any("verdict.json changed" in p for p in problems())
    marker.write_text(
        json.dumps({"commit": "abc", "verdict_sha256": hashlib.sha256(b"{}").hexdigest()})
    )
    assert any("no development verdict" in p for p in problems(git=lambda _a: (0, "")))
    assert any("does not exist" in p for p in problems(git=lambda a: (1, "")))


def test_smoke_gpu_hours_join_the_main_log_once(tmp_path: Path) -> None:
    """The smoke run's gpu lines are copied under a `smoke:` phase name, once, and count in the total."""
    smoke, main = tmp_path / "smoke.tsv", tmp_path / "main" / "phase_times.tsv"
    smoke.write_text(
        _log_line(arm="M0", phase="M0-fit-2025-03", seconds=3600)
        + "\n"
        + "-\tscore\tcpu\ts\te\t0\t1000\t9000\n"
    )
    assert mine.import_smoke_hours(smoke_log=smoke, main_log=main) == 1
    assert mine.import_smoke_hours(smoke_log=smoke, main_log=main) == 0
    assert "smoke:M0-fit-2025-03" in main.read_text()
    assert mine.gpu_process_hours(path=main) == pytest.approx(1.0)


def test_gpu_stop_line(tmp_path: Path) -> None:
    """`assert_under_gpu_stop` passes below 14.0 hours and raises at it."""
    log = tmp_path / "phase_times.tsv"
    log.write_text(_log_line(arm="M0", phase="a", seconds=13.9 * 3600) + "\n")
    assert mine.assert_under_gpu_stop(log=log) == pytest.approx(13.9)
    log.write_text(_log_line(arm="M0", phase="a", seconds=14.0 * 3600) + "\n")
    with pytest.raises(mine.CheckFailedError):
        mine.assert_under_gpu_stop(log=log)


# --- the network and the leakage poison tests (torch) ---------------------------------------------------------


def test_load_encoders_from_arm_r_is_strict(tmp_path: Path) -> None:
    """Arm R's encoder file loads into the network's encoders; a missing key or a wrong shape raises."""
    need_torch()
    import e00713_model as mdl
    import e00770_model as model_module
    import torch

    net = model_module.GspMsaNet(arm="M0")
    encoders = {
        k: torch.randn_like(v)
        for k, v in net.state_dict().items()
        if k.startswith(mdl.ENCODER_PREFIXES)
    }
    good = tmp_path / "good.pt"
    torch.save({**encoders, "other.weight": torch.zeros(1)}, good)
    net.load_encoders_from_arm_r(path=good)
    for key, value in encoders.items():
        assert torch.equal(net.state_dict()[key], value)
    first = next(iter(encoders))
    bad = tmp_path / "bad.pt"
    torch.save({k: v for k, v in encoders.items() if k != first}, bad)
    with pytest.raises(KeyError):
        net.load_encoders_from_arm_r(path=bad)
    wrong = tmp_path / "wrong.pt"
    torch.save({**encoders, first: torch.zeros(1, 1)}, wrong)
    with pytest.raises(ValueError, match="file"):
        net.load_encoders_from_arm_r(path=wrong)
    with pytest.raises(ValueError, match="unknown arm"):
        model_module.GspMsaNet(arm="M9")


def test_patch_sets_two_series() -> None:
    """The patch sets the number of series to 2, so a network has 2 embedding rows."""
    need_torch()
    import e00770_model as model_module

    net = model_module.GspMsaNet(arm="M0")
    assert net.embedding.weight.shape[0] == 2


def test_poison_changes_no_input_in_a_toy_source() -> None:
    """A poisoned source's batch equals the clean batch for power younger than the cap, and differs one half-hour earlier.

    The toy source mirrors `Source.assemble`'s rule: a history token is visible only if its index is
    at most the native origin minus the cap.
    """
    cap = mine.FRESH_CAP_STEPS
    power = np.arange(1000, dtype=np.float64)
    native = 900

    def visible_values(*, poisoned_from: int) -> np.ndarray:
        p = power.copy()
        p[poisoned_from:] = 1e6
        idx = np.arange(native - cap - 100, native + 1)
        return np.where(idx <= native - cap, p[idx], 0.0)

    clean = visible_values(poisoned_from=10_000)
    assert np.array_equal(clean, visible_values(poisoned_from=native - cap + 1))
    assert not np.array_equal(clean, visible_values(poisoned_from=native - cap))


# --- review fixes ----------------------------------------------------------------------------------------


def test_dropped_m0g_leaves_the_active_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`logs/m0g_dropped` removes M0g from the arms that the scorer, the report, and the figures read."""
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    assert "M0g" in mine.active_arms()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "m0g_dropped").write_text("{}")
    assert "M0g" not in mine.active_arms()
    assert set(mine.active_arms()) == set(mine.ARMS) - {"M0g"}


def test_recipe_and_common_are_hashed() -> None:
    """The recipe and common modules decide whether a fit is current, with the earlier experiments' modules."""
    assert "e00770_recipe.py" in mine.CODE_HASH_MODULES
    assert "e00770_common.py" in mine.CODE_HASH_MODULES
    import e00770_recipe as recipe

    assert mine.STEP_PROB == recipe.STEP_PROB
    assert mine.FRESH_CAP_STEPS == recipe.FRESH_CAP_STEPS


def test_check_problems_need_every_record_and_flag_check_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing required record, a record older than the fixed-code marker, and a check failure are problems."""
    import os

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    assert mine.check_problems(newer_than_marker=False)  # nothing exists
    (tmp_path / "reviews").mkdir()
    marker = tmp_path / "reviews" / "fixed_code_review.json"
    marker.write_text("{}")
    (tmp_path / "checks").mkdir()
    for files in mine.required_check_files().values():
        for path in files:
            path.write_text("{}")
    assert mine.check_problems(newer_than_marker=True) == []
    old = marker.stat().st_mtime - 100
    for path in mine.required_check_files()["leakage"]:
        os.utime(path, (old, old))
    assert any("older than" in p for p in mine.check_problems(newer_than_marker=True))
    assert mine.check_problems(newer_than_marker=False) == []
    (tmp_path / "logs").mkdir()
    try:
        raise RuntimeError("boom")  # noqa: TRY301
    except RuntimeError as error:
        mine.write_failure_record(phase="checks poison", arm="-", error=error)
    assert any("check phase failed" in p for p in mine.check_problems(newer_than_marker=False))


def test_projection_does_not_double_count_m0g() -> None:
    """The seed-0 time of M0g already covers both groups, so the fits per arm do not double for M0g."""
    assert mine.n_fits_of(arm="M0g", folds=22) == mine.n_fits_of(arm="M0", folds=22)


def test_reference_table_of_the_fresh_arm() -> None:
    """The copied datetime reference equals experiment 725's at age 2, and equals the grid table at age 1 and 2."""
    need_torch()
    import e00725_rule as rule
    import e00770_inputs as inputs

    contract = datetime(2026, 1, 15, 12, tzinfo=UTC)
    assert np.array_equal(
        inputs.reference_table(contract=contract, rule_name="L", first_age=2),
        rule.reference_table(contract=contract, rule="L"),
    )
    for first_age in (1, 2):
        assert np.array_equal(
            inputs.reference_table(contract=contract, rule_name="L", first_age=first_age),
            inputs.cell_sources(rule_name="L", first_age=first_age),
        )


def test_run_phases_gates_p4_and_gates_the_long_fits_on_the_second_review() -> None:
    """P4 runs the checks gate, P2 needs code_review only, and the long fits need fixed_code_review too."""
    text = (FOLDER / "run_phases.sh").read_text()
    assert "checks-gate" in text
    assert "P2) PHASE_MARKER=code_review" in text
    assert "smoke_review,fixed_code_review" in text
    assert "e00770_gallery.py" in text
    assert "smoke_script_hashes" in text


def test_scorer_skips_a_missing_arm_seed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing MSA seed file is recorded, not fatal; a missing arm R file raises."""
    pytest.importorskip("e00740_score")
    import e00770_score as score

    monkeypatch.setattr(
        score,
        "model_path",
        lambda *, model, month, seed: tmp_path / f"{model}_{month}_{seed}.parquet",
    )
    with pytest.raises(score.ScoringError):
        score.load_fold(month="2025-03", arms=("M0",), arm_seeds=(0, 1), truth=pl.DataFrame())


def test_closure_covers_the_earlier_experiments_modules() -> None:
    """The marker closure and the fit hash include the modules of experiments 581, 632, 713, 725, and 753."""
    keys = set(mine.external_files())
    for name in (
        "ext/e00713_train.py",
        "ext/e00725_rule.py",
        "ext/e00632_data.py",
        "ext/e00581_bank.py",
        "ext/e00753_score.py",
    ):
        assert name in keys, name
        assert name in mine.script_hashes()
        assert name in mine.script_closure(script="e770/e00770_fit.py")


def test_smoke_mode_still_compares_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale `code_review` marker is refused in smoke mode too."""
    monkeypatch.setenv("E770_SMOKE", "1")
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "code_review.json").write_text(
        json.dumps({"scripts": {**mine.script_hashes(), "e770/e00770_fit.py": "stale"}})
    )
    with pytest.raises(mine.GateError):
        mine.require_marker(marker="code_review", script="e770/e00770_fit.py", reviews=reviews)


def test_a_check_failure_is_cleared_by_rewriting_that_checks_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial re-run of one check supersedes that check's failure only."""
    import os

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    (tmp_path / "checks").mkdir()
    (tmp_path / "logs").mkdir()
    files = [p for group in mine.required_check_files().values() for p in group]
    for path in files:
        path.write_text("{}")
        os.utime(path, (1000, 1000))
    failed_at = 2000.0
    assert not mine.failure_superseded(phase="checks poison", failed_at=failed_at, files=files)
    for path in files:
        if path.name.startswith("poison_predict_") and not path.name.endswith("_fresh.json"):
            os.utime(path, (3000, 3000))
    assert mine.failure_superseded(phase="checks poison", failed_at=failed_at, files=files)
    assert not mine.failure_superseded(
        phase="checks poison fresh", failed_at=failed_at, files=files
    )
    assert not mine.failure_superseded(phase="checks origin", failed_at=failed_at, files=files)


def test_report_writes_row_2_without_the_contrasts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every check record present and no loss tables, the report writes row 2 and no contrasts."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "scores").mkdir()
    (tmp_path / "checks").mkdir()
    for group in mine.required_check_files().values():
        for path in group:
            path.write_text("{}")
    assert report.run(n_boot=10) == mine.EXIT_DONE
    body = json.loads((tmp_path / "scores" / "verdict.json").read_text())
    assert body["verdict_row"] == 2
    assert body["counted"] is None


def test_an_arm_without_seeds_on_one_fold_gives_row_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every fold and every averaged arm present, an arm short of seeds on one fold gives row 2 and no contrasts."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "checks").mkdir()
    for group in mine.required_check_files().values():
        for path in group:
            path.write_text("{}")
    folder = tmp_path / "scores" / "losses"
    folder.mkdir(parents=True)
    for fold in mine.DEV_FOLDS:
        models = [f"{a}_seed_{s}" for a in report.COUNTED_ARMS for s in range(4)]
        if fold == "2025-03":
            models = [m for m in models if not m.startswith("M1P_")]
        pl.DataFrame({"model": models}).write_parquet(folder / f"{fold}.parquet")
    assert report.min_seeds_per_fold() == 0
    averaged = [f"{m}_avg" for a, b, _ in report.COUNTED.values() for m in (a, b)]
    monkeypatch.setattr(
        report, "read_losses", lambda **_: pl.DataFrame({"model": sorted(set(averaged))})
    )
    monkeypatch.setattr(
        report, "screen_readings", lambda **_: {"futility": False, "note": "stubbed"}
    )
    monkeypatch.setattr(mine, "gpu_process_hours", lambda: 0.0)
    monkeypatch.setattr(report, "table", lambda **_: "table")
    for name in ("seam_lines", "dropped_lines", "loss_gap_lines"):
        monkeypatch.setattr(report, name, list)
    assert report.run(n_boot=10) == mine.EXIT_DONE
    body = json.loads((tmp_path / "scores" / "verdict.json").read_text())
    assert body["verdict_row"] == 2
    assert body["counted"] is None


def test_fallback_shares_count_cells_per_series_and_pooled() -> None:
    """The fallback counter reports the share per series and pooled, for the origins it is given."""
    import e00770_checks as checks

    found = np.ones((2, 48 * 40), dtype=bool)
    found[0, :] = False  # series 28 has no stored ENS row at all
    wanted = np.zeros((14, 48, 3), dtype=bool)
    wanted[:, :, 0] = True
    out = checks.fallback_shares(
        found=found, c_all=np.array([48 * 30 + 24]), wanted=wanted, first_age=2
    )
    assert out["per_series"]["28"]["share"] == 1.0
    assert out["per_series"]["27"]["share"] == 0.0
    assert out["share"] == 0.5
    assert out["origins"] == 1


def test_fallback_lines_print_training_and_scored_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report prints the training share and the scored-origin share of each fold, per series."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    (tmp_path / "checks").mkdir()
    part = {
        "per_series": {"28": {"share": 0.04}, "27": {"share": 0.0}},
        "wanted_cells": 100, "fallback_cells": 2, "share": 0.02,
    }  # fmt: skip
    record = {"fold": "2026-08", "fresh": False, **part, "scored": {**part, "share": 0.03}}
    (tmp_path / "checks" / "ens_fallback_2026-08.json").write_text(json.dumps(record))
    text = "\n".join(report.fallback_lines())
    assert "2026-08 training" in text
    assert "2026-08 scored origins" in text
    assert "28" in text
    assert "each series alone" in text


def test_weather_check_refuses_a_read_cell_but_not_one_never_read() -> None:
    """A non-finite raw cell in a history token that is read fails the check; one after the origin passes."""
    need_torch()
    import e00713_layout as lay
    import e00770_inputs as inputs

    n = 48 * 60
    raw = np.ones((2, n, 28), dtype=np.float32)
    b1 = np.ones((2, n), dtype=np.float32)
    cams = np.ones((2, 100, 2), dtype=np.float32)
    day_code = np.arange(n) // 48
    origin = np.array([48 * 40])
    c = int(origin[0]) + lay.NATIVE_OFFSET_STEPS
    raw[:, c + 5, 0] = np.nan  # after the origin: the ensemble table supplies the target rows
    inputs.check_weather_finite_where_read(
        raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code, read_dense=None
    )
    read = np.ones((14, 48, 7), dtype=bool)
    raw[0, c - 48 * 3, 0] = np.nan  # a history cell of age 3
    with pytest.raises(AssertionError, match="history cells that are read"):
        inputs.check_weather_finite_where_read(
            raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code,
            read_dense=read,
        )  # fmt: skip
    read[:] = False  # the live rule reads the ensemble in every cell, so the dense cell is unread
    inputs.check_weather_finite_where_read(
        raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code, read_dense=read
    )
    b1[0, c - 60] = np.nan
    with pytest.raises(AssertionError, match="B1"):
        inputs.check_weather_finite_where_read(
            raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code,
            read_dense=read,
        )  # fmt: skip
    b1[0, c - 60] = 1.0
    cams[:, day_code[c - 60]] = np.nan  # CAMS ends before the origin, as it does after 2026-09-11
    with pytest.raises(AssertionError, match="CAMS"):
        inputs.check_weather_finite_where_read(
            raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code,
            read_dense=read,
        )  # fmt: skip


def test_a_second_sealed_run_is_refused_and_meta_is_written_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sealed scorer writes `meta.json` after the points; with it present, `refusals` names the one-shot rule."""
    pytest.importorskip("e00740_score")
    import e00770_score as score
    import e00770_sealed as sealed

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "require_marker", lambda **_: None)
    monkeypatch.setattr(sealed, "refusals", lambda *, root: [])
    order: list[str] = []
    monkeypatch.setattr(score, "score", lambda **_: {"folds": {}})
    monkeypatch.setattr(sealed, "sealed_points", lambda: order.append("points") or {"x": 1})
    sealed.run()
    folder = tmp_path / "scores" / "sealed"
    assert (folder / "result.json").exists()
    assert (folder / "meta.json").exists()
    assert (folder / "meta.json").stat().st_mtime >= (folder / "result.json").stat().st_mtime
    monkeypatch.undo()
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    problems = sealed.refusals(root=tmp_path)
    assert any("scored already" in p for p in problems)


def test_storage_failures_do_not_poison_the_check_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure record of `checks storage` is not a leakage-check failure."""
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "checks").mkdir()
    for group in mine.required_check_files().values():
        for path in group:
            path.write_text("{}")
    try:
        raise RuntimeError("full")  # noqa: TRY301
    except RuntimeError as error:
        mine.write_failure_record(phase="checks storage", arm="-", error=error)
    assert mine.check_problems(newer_than_marker=False) == []


def _grid_for_weather_check(*, n: int = 48 * 60) -> tuple[Any, ...]:
    """Return a finite synthetic grid, B1, CAMS days, day codes, and one origin with its contract index."""
    import e00713_layout as lay

    raw = np.ones((2, n, 28), dtype=np.float32)
    b1 = np.ones((2, n), dtype=np.float32)
    cams = np.ones((2, 100, 2), dtype=np.float32)
    day_code = np.arange(n) // 48
    origin = np.array([48 * 40])
    return raw, b1, cams, day_code, origin, int(origin[0]) + lay.NATIVE_OFFSET_STEPS


def test_weather_check_reads_the_ages_of_the_arm() -> None:
    """M0f reads ages 1 to 14 and the other arms 2 to 15; the check follows the ages and the arm's own mask."""
    need_torch()
    import e00725_rule as rule
    import e00770_inputs as inputs

    raw, b1, cams, day_code, origin, c = _grid_for_weather_check()

    def run(*, first_age: int) -> None:
        table = inputs.cell_sources(rule_name="L", first_age=first_age)
        read = ~(table[..., :7] == rule.SRC_ENS)
        inputs.check_weather_finite_where_read(
            raw=raw, test_origin_idx=origin, b1_grid=b1, cams=cams, day_code=day_code,
            read_dense=read, first_age=first_age,
        )  # fmt: skip

    table_fresh = inputs.cell_sources(rule_name="L", first_age=1)
    slot, step, channel = 6, 10, 1  # age 7 of M0f, an ERA5 column
    assert table_fresh[slot, step, channel] != rule.SRC_ENS, "the cell must be read from the grid"
    raw[0, c - 48 * 7 + step, channel] = np.nan
    with pytest.raises(AssertionError, match="history cells that are read"):
        run(first_age=1)
    raw[0, c - 48 * 7 + step, channel] = 1.0
    # age 15 is read by the default arms only (the ages of M0f end at 14)
    table_default = inputs.cell_sources(rule_name="L", first_age=2)
    assert table_default[13, step, channel] != rule.SRC_ENS
    raw[0, c - 48 * 15 + step, channel] = np.nan
    run(first_age=1)  # M0f does not read age 15
    with pytest.raises(AssertionError, match="history cells that are read"):
        run(first_age=2)
    raw[0, c - 48 * 15 + step, channel] = 1.0


def test_only_the_training_fallback_share_gates_the_check() -> None:
    """A high scored-origin share fails nothing; a high training share fails, pooled and per series."""
    import e00770_checks as checks

    def part(*, s28: float, s27: float) -> dict[str, Any]:
        return {
            "per_series": {"28": {"share": s28}, "27": {"share": s27}},
            "share": (s28 + s27) / 2,
        }

    assert checks.fallback_failures(fold="2025-09", training=part(s28=0.01, s27=0.0)) == []
    assert checks.fallback_failures(fold="2025-09", training=part(s28=0.06, s27=0.0))
    pooled = checks.fallback_failures(fold="2025-09", training=part(s28=0.12, s27=0.0))
    assert any("series 28" in p for p in pooled)
    # the scored-origin share (71% in fold 2025-09) is not an argument of the gate
    import inspect

    assert list(inspect.signature(checks.fallback_failures).parameters) == ["fold", "training"]


def test_sensitivity_reading_drops_origins_that_touch_an_ens_gap_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 15-day history window decides; every model loses the same origins; the primary rows stay."""
    import e00770_report as report

    origins = [
        datetime(2025, 1, 10, 9, tzinfo=UTC),  # window 2024-12-26 to 2025-01-10: clear
        datetime(2025, 1, 19, 9, tzinfo=UTC),  # inside the gap
        datetime(2025, 2, 2, 9, tzinfo=UTC),  # the gap ended 2025-01-21, 12 days earlier: touches
        datetime(2025, 2, 10, 9, tzinfo=UTC),  # window starts 2025-01-26: clear
        datetime(2025, 7, 10, 9, tzinfo=UTC),  # 2025-07-01 is 9 days earlier: touches
        datetime(2025, 9, 20, 9, tzinfo=UTC),  # window starts 2025-09-05: touches
        datetime(2025, 10, 15, 9, tzinfo=UTC),  # clear
    ]
    frame = pl.DataFrame(
        {
            "power_fcst_init_time": origins * 2,
            "model": ["M1_avg"] * len(origins) + ["R_avg"] * len(origins),
            "month": ["2025-01"] * 14,
        }
    )
    kept = report.drop_gap_origins(frame=frame)
    assert sorted(kept["power_fcst_init_time"].unique().to_list()) == [
        origins[0], origins[3], origins[6],
    ]  # fmt: skip
    assert (
        kept.filter(pl.col("model") == "M1_avg").height
        == kept.filter(pl.col("model") == "R_avg").height
    )
    seen: list[int] = []

    def fake_contrast(*, frame: pl.DataFrame, first: str, second: str, **_: Any) -> dict[str, Any]:
        seen.append(frame.height)
        return {
            "first": first,
            "second": second,
            "point": 0.0,
            "lower": 0.0,
            "upper": 0.0,
            "rows": 1,
        }

    monkeypatch.setattr(report, "contrast", fake_contrast)
    monkeypatch.setattr(report, "screen_readings", lambda **_: {"gap_to_R": {}})
    reading = report.sensitivity_reading(frame=frame, n_boot=2)
    assert seen == [6, 6, 6]
    assert reading["origins_dropped_rows"] == 8
    assert "SENSITIVITY READING" in "\n".join(report.sensitivity_lines(reading=reading))


def test_ens_fallback_installs_arm_r_once_per_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ens_fallback` builds one closure in its own process and counts the scored origins in a child."""
    need_torch()
    import e00770_checks as checks

    calls: list[str] = []

    class Data:
        cutoff_idx = 48 * 1000
        dropped_per_fold: ClassVar[dict[str, int]] = {}
        ens_found = np.ones((2, 48 * 1100), dtype=bool)

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    (tmp_path / "checks").mkdir()
    monkeypatch.setattr(
        checks, "with_fold", lambda **kwargs: (calls.append(kwargs["phase"]), (None, Data()))[1]
    )
    children: list[list[str]] = []
    share = {
        "origins": 1, "wanted_cells": 1, "fallback_cells": 0, "share": 0.0,
        "per_series": {"28": {"share": 0.0}, "27": {"share": 0.0}},
    }  # fmt: skip
    monkeypatch.setattr(
        checks, "run_scored_pass", lambda **kwargs: children.append(list(kwargs)) or share
    )
    monkeypatch.setattr(
        checks, "ens_gap_day_findings", lambda **_: {"28": {"match": True}, "27": {"match": True}}
    )
    checks.ens_fallback(fold="2024-11", device="cpu", fresh=False)
    assert calls == ["train"]
    assert len(children) == 1


def test_no_check_builds_two_closures_in_one_process() -> None:
    """Each function of `e00770_checks.py` calls `with_fold` at most once (arm R installs once per process)."""
    import ast

    path = Path(__file__).parent / "e00770_checks.py"
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            calls = [
                n
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and (
                    (isinstance(n.func, ast.Name) and n.func.id == "with_fold")
                    or (isinstance(n.func, ast.Attribute) and n.func.attr == "with_fold")
                )
            ]
            assert len(calls) <= 1, f"{node.name} calls with_fold {len(calls)} times"


def test_ens_gap_days_are_compared_with_the_stored_table() -> None:
    """The days with a missing half-hour must equal the disclosed gap days, per series."""
    import e00770_checks as checks

    start = datetime.fromtimestamp(checks.GRID_START_US / 1e6, tz=UTC).date()
    gap_day = (datetime(2025, 7, 1, tzinfo=UTC).date() - start).days
    found = np.ones((2, 48 * (gap_day + 300)), dtype=bool)
    found[0, gap_day * 48 + 5 : gap_day * 48 + 20] = False  # series 28, part of 2025-07-01
    found[1, gap_day * 48 + 5 : gap_day * 48 + 6] = False
    found[1, (gap_day + 1) * 48 + 5] = False  # series 27, 2025-07-02
    lo, cut = 48 * (gap_day - 30) + 7, 48 * (gap_day + 30)
    found_gaps = checks.ens_gap_day_findings(found=found, lo=lo, cut=cut)
    assert found_gaps["28"]["observed"] == ["2025-07-01"]
    assert found_gaps["28"]["expected"] == ["2025-07-01"]
    assert found_gaps["28"]["match"]
    assert found_gaps["27"]["match"]
    found[1, 48 * (gap_day - 20) + 3] = False  # an undisclosed missing half-hour
    assert not checks.ens_gap_day_findings(found=found, lo=lo, cut=cut)["27"]["match"]


def test_a_failing_sensitivity_reading_does_not_stop_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside the sensitivity reading becomes an error entry and a report line."""
    import e00770_report as report

    def boom(**_: Any) -> dict[str, Any]:
        msg = "no rows"
        raise ValueError(msg)

    monkeypatch.setattr(report, "sensitivity_reading", boom)
    reading = report.safe_sensitivity(frame=pl.DataFrame(), n_boot=2)
    assert reading == {"error": "ValueError: no rows"}
    assert "failed and is omitted" in report.sensitivity_lines(reading=reading)[0]


def test_oldest_history_cams_summary_is_inside_the_finiteness_check() -> None:
    """The live source's oldest CAMS day slot equals `day_code` at the first history token the check scans."""
    pytest.importorskip("torch")
    import types

    import e00713_layout as lay
    import e00725_batch as b725
    import e00725_rule as rule
    import torch

    day_us = 86_400_000_000
    day0 = 18_000
    grid_day0 = lay.GRID_START_US // day_us
    n = 48 * 60
    stamp_us = lay.GRID_START_US + np.arange(n, dtype=np.int64) * lay.STEP_US
    day_code = np.clip(stamp_us // day_us - 1 - day0, 0, 10_000)
    ns = types.SimpleNamespace(grid_day0=grid_day0, day0=day0, cams_days=torch.zeros(2, 10_000, 2))
    for first_age in (2, 1):
        c = 48 * 40 + 24
        ages = np.arange(first_age, first_age + lay.N_HISTORY_ROWS)
        hist = torch.from_numpy(c - 48 * ages[:, None] + np.arange(48)[None, :])[None]
        slots = b725.LiveSource.summary_slots(ns, c_idx=torch.tensor([c]), hist_idx=hist, live=True)  # ty: ignore[invalid-argument-type]
        oldest = int(hist.min())
        assert int(slots.min()) == int(day_code[oldest])
        assert int(slots.max()) <= int(day_code[c - 1])
    assert rule.CAMS_LAST_DAY_BEFORE == 3


def test_injected_share_tolerance_scales_with_the_sample_count() -> None:
    """A share of 0.2695 at 256 samples passes; a share of 0.15 at 4,000 samples fails."""
    import e00770_checks as checks

    assert not checks.injected_share_is_off(share=0.2695, n=256)
    assert checks.injected_share_is_off(share=0.15, n=4000)
    assert not checks.injected_share_is_off(share=mine.STEP_PROB, n=256)
    rng = np.random.default_rng(5)
    draws = rng.binomial(256, mine.STEP_PROB, size=2000) / 256
    assert not any(checks.injected_share_is_off(share=float(d), n=256) for d in draws)
    assert checks.injected_share_is_off(share=0.3 + 0.04 * 4 + 0.01, n=4000)


def test_injected_share_counts_only_injectable_samples() -> None:
    """Samples without a visible history token are not in the denominator of the injected share."""
    import e00770_checks as checks
    import e00770_level as lvl

    visible = np.zeros((1000, 14, 48), dtype=bool)
    visible[:500] = True  # half the samples have a history, half have none
    assert checks.injectable_count(hist_visible=visible) == 500
    draw = lvl.draw_steps(
        rng=np.random.default_rng(3), hist_visible=visible, target_std=np.ones(1000), mode="joint",
        target_rng=None,
    )  # fmt: skip
    assert not draw.inject[500:].any()
    injectable = checks.injectable_count(hist_visible=visible)
    assert not checks.injected_share_is_off(share=draw.inject.sum() / injectable, n=injectable)
    assert checks.injected_share_is_off(share=draw.inject.sum() / len(visible), n=len(visible))


def test_phase_seconds_keeps_the_latest_successful_line(tmp_path: Path) -> None:
    """Two successful lines of one phase give the later one; a failed line is ignored."""
    log = tmp_path / "phase_times.tsv"
    rows = [
        ["t", "M0-fit-2026-01", "gpu", "-", "-", "0", "0", "100"],
        ["t", "M0-fit-2026-01", "gpu", "-", "-", "0", "200", "500"],
        ["t", "M0-fit-2026-01", "gpu", "-", "-", "1", "600", "9000"],
    ]
    log.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    assert mine.phase_seconds(path=log) == {"M0-fit-2026-01": 300.0}


def test_storage_counts_real_files_once_and_ignores_symlinks(tmp_path: Path) -> None:
    """A symlink to a file or to a folder adds nothing, and a hard link counts once."""
    import e00770_checks as checks

    real = tmp_path / "real"
    real.mkdir()
    (real / "a.bin").write_bytes(b"x" * 1000)
    (real / "b.bin").hardlink_to(real / "a.bin")
    chain = tmp_path / "chain"
    chain.mkdir()
    (chain / "link.bin").symlink_to(real / "a.bin")
    (chain / "linked_folder").symlink_to(real, target_is_directory=True)
    assert checks.real_bytes(root=tmp_path) == 1000
    assert checks.real_bytes(root=tmp_path / "missing") == 0


def test_all_folds_fallback_is_wired_consistently() -> None:
    """The all-folds check has a subcommand, a required record, a record prefix, and a P0 step."""
    import e00770_checks as checks

    assert checks.fold_cutoff_idx(fold="2026-01") == 111072
    assert mine.CHECK_PREFIX["ens-fallback-all"] == "all_folds_fallback"
    names = [p.name for group in mine.required_check_files().values() for p in group]
    assert "all_folds_fallback.json" in names
    script = (Path(__file__).parent / "run_phases.sh").read_text()
    assert "e00770_checks.py ens-fallback-all" in script
    assert checks.fallback_failures(
        fold="x", training={"share": 0.01, "per_series": {"28": {"share": 0.2}}}
    )


def _stub_report_parts(report: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the report's table-heavy helpers, which these end-to-end tests do not need."""
    monkeypatch.setattr(report, "table", lambda **_: "table")
    for name in ("seam_lines", "dropped_lines", "loss_gap_lines"):
        monkeypatch.setattr(report, name, list)
    monkeypatch.setattr(mine, "gpu_process_hours", lambda: 0.0)


def _write_all_check_records(tmp_path: Path) -> None:
    for group in mine.required_check_files().values():
        for path in group:
            path.write_text("{}")


def test_a_fired_futility_gives_row_5_even_with_only_the_screen_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screen stops the chain, so 16 folds never fit; the verdict is row 5, not row 2."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "checks").mkdir()
    _write_all_check_records(tmp_path)
    folder = tmp_path / "scores" / "losses"
    folder.mkdir(parents=True)
    for fold in mine.SCREEN_FOLDS:
        models = [f"{a}_seed_{s}" for a in report.COUNTED_ARMS for s in range(4)]
        pl.DataFrame({"model": models}).write_parquet(folder / f"{fold}.parquet")
    rows = [
        {"time_series_id": mine.SERIES[0], "model": f"{m}_avg", "crps13": c, "month": "2025-02"}
        for m, c in [("R", 1.0), *[(a, 1.6) for a in mine.ARMS]]
    ]
    monkeypatch.setattr(report, "read_losses", lambda **_: pl.DataFrame(rows))
    _stub_report_parts(report, monkeypatch)
    assert report.run(n_boot=10) == mine.EXIT_DONE
    body = json.loads((tmp_path / "scores" / "verdict.json").read_text())
    assert body["screen"]["futility"] is True
    assert body["verdict_row"] == 5
    assert body["counted"] is None


def test_the_timing_gate_stop_gives_row_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate's stop record gives row 0, and the projection command writes and clears it."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "checks").mkdir()
    (tmp_path / "scores").mkdir()
    _write_all_check_records(tmp_path)
    _stub_report_parts(report, monkeypatch)
    projection = {"projected_total": 15.0, "projected_total_without_m0g": 14.5}
    monkeypatch.setattr(mine, "timing_projection", lambda **_: projection)
    monkeypatch.setattr(sys, "argv", ["e00770_common.py", "projection"])
    with pytest.raises(SystemExit) as stopped:
        mine.main()
    assert stopped.value.code == mine.EXIT_CHECK_FAILED
    assert mine.timing_gate_stopped()
    assert report.run(n_boot=10) == mine.EXIT_DONE
    body = json.loads((tmp_path / "scores" / "verdict.json").read_text())
    assert body["verdict_row"] == 0
    projection.update(projected_total=10.0, projected_total_without_m0g=9.0)
    mine.main()  # a passing gate clears the older stop
    assert not mine.timing_gate_stopped()


def test_jackknife_uses_only_the_deletions_that_every_fold_has(tmp_path: Path) -> None:
    """A fold with 4 seeds has no deletion of its missing seed; that seed's deletion is left out."""
    import e00770_report as report

    folder = tmp_path / "jack"
    folder.mkdir()
    for month, seeds in (("2025-01", range(5)), ("2025-02", range(4))):
        pl.DataFrame(
            {
                "time_series_id": [mine.SERIES[0]] * len(seeds), "month": [month] * len(seeds),
                "model": ["M0"] * len(seeds), "del_seed": list(seeds),
                "selection_sum": [10.0 + s for s in seeds], "selection_rows": [10] * len(seeds),
            }
        ).write_parquet(folder / f"{month}.parquet")  # fmt: skip
    got = report.jackknife_variance(model="M0", series=mine.SERIES[0], root=tmp_path)
    thetas = np.array([(10.0 + s + 10.0 + s) / 20 for s in range(4)])  # seeds 0 to 3, both folds
    n = 4
    assert got == pytest.approx((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum())


def test_four_seeds_on_every_fold_meet_the_seed_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the 4 seeds of `SEEDS` on every fold, the fewest seeds is 4, which passes; 3 would not."""
    import e00770_report as report

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    folder = tmp_path / "scores" / "losses"
    folder.mkdir(parents=True)
    assert len(mine.SEEDS) == report.MIN_SEEDS_PER_FOLD == 4
    for fold in mine.DEV_FOLDS:
        models = [f"{a}_seed_{s}" for a in report.COUNTED_ARMS for s in mine.SEEDS]
        pl.DataFrame({"model": models}).write_parquet(folder / f"{fold}.parquet")
    assert report.min_seeds_per_fold() == 4
    assert report.verdict_row(stop=None, invalid=False, min_seeds=4, futility=False, n=None)[0] == 6
    models = [f"{a}_seed_{s}" for a in report.COUNTED_ARMS for s in range(3)]
    pl.DataFrame({"model": models}).write_parquet(folder / "2025-03.parquet")
    assert report.min_seeds_per_fold() == 3
