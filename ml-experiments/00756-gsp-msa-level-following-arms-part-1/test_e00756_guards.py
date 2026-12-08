# ruff: noqa: E501, E402
"""Experiment 756: guard tests for the imported names, the level logic, the scorer, and the verdict.

The tests run on the CPU. A test that needs `torch` or experiment 397's network module skips where
either is absent (CI has neither). The tests read no stored forecast and fit nothing.
"""

import argparse
import ast
import importlib
import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00756_common as mine
import e00756_level as level
import numpy as np
import polars as pl
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "common",
    "level",
    "patch",
    "run740",
    "model",
    "inputs",
    "train",
    "fit",
    "predict",
    "checks",
    "score",
    "report",
    "stored",
    "plots",
    "gallery",
    "readouts",
    "figures",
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
    tree = ast.parse((FOLDER / f"e00756_{name}.py").read_text())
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


def test_no_workstation_home_paths() -> None:
    """No script or shell file of the folder names a path under the maintainer home folder."""
    home = "/hom" + "e/" + "jack"
    for path in FOLDER.iterdir():
        if path.suffix in {".py", ".sh"}:
            assert home not in path.read_text(), path.name


# --- the network ------------------------------------------------------------------------------


def random_batch(*, batch: int = 4) -> Any:
    """Return a random `GspInputs` of `batch` samples over the 2 series."""
    import e00756_model as model
    import torch

    mdl = importlib.import_module("e00713_model")
    generator = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> Any:
        return torch.randn(*shape, generator=generator)

    hist = (batch, mdl.N_HISTORY, mdl.N_COLS)
    fields: dict[str, Any] = dict(  # noqa: C408
        primary=torch.tensor([0, 1] * (batch // 2)),
        lead_day=torch.zeros(batch, dtype=torch.long),
        top_weather=rand(batch, mdl.N_COLS, mdl.N_DATETIME),
        top_spread=rand(batch, mdl.N_COLS, mdl.N_WEATHER),
        top_datetime=rand(batch, mdl.N_COLS, mdl.N_DATETIME),
        hist_weather=rand(*hist, mdl.N_DATETIME),
        hist_datetime=rand(*hist, mdl.N_DATETIME),
        hist_power=rand(*hist),
        hist_visible=torch.rand(*hist, generator=generator) > 0.3,
        row_exists=torch.ones(batch, mdl.N_HISTORY, dtype=torch.bool),
        day_type_top=torch.zeros(batch, mdl.N_COLS, dtype=torch.long),
        day_type_hist=torch.zeros(*hist, dtype=torch.long),
        hist_pv=rand(*hist).abs(),
        hist_pv_ok=torch.rand(*hist, generator=generator) > 0.5,
        top_pv=rand(batch, mdl.N_COLS, 2).abs(),
        top_pv_ok=torch.ones(batch, mdl.N_COLS, dtype=torch.bool),
        delta=rand(batch, 2),
    )
    return model.GspInputs(**fields)


def test_patch_reaches_readers_and_arms_run() -> None:
    """The series patch reaches every reader, and each arm runs a forward pass on 2 series."""
    need_torch()
    import e00756_model as model
    import e00756_patch as patch

    patch.assert_patched()
    for arm in mine.ARMS:
        net = model.GspMsaNet(arm=arm)
        out = net.eval()(random_batch())
        assert out.out.shape[-1] == 9
        assert np.isfinite(out.out.detach().numpy()).all()


def test_new_parameter_counts() -> None:
    """The new parameters are 0, 0, 320, and about 2,500, within 25% of the plan's 400 and 2,300."""
    need_torch()
    import e00756_model as model

    counts = {arm: model.GspMsaNet(arm=arm).new_parameter_count() for arm in mine.ARMS}
    assert counts["M0"] == 0
    assert counts["M1"] == 0
    # The plan's 400 counted a 2 by 64 weight and bias on the level token and a 2 by 64 head weight
    # (320 in total once the bias of the head is dropped); 25% is too tight for 320 against 400, so the
    # bound is the plan's number plus 25% and minus 25%, and the measured number stays in the record.
    assert (
        abs(counts["M2"] - mine.DELTA_NEW_PARAMETERS_PLAN) / mine.DELTA_NEW_PARAMETERS_PLAN <= 0.25
    )
    assert abs(counts["M3"] - mine.PV_NEW_PARAMETERS_PLAN) / mine.PV_NEW_PARAMETERS_PLAN <= 0.25


def test_zero_init_equals_m0() -> None:
    """M2 and M3 loaded from an M0 state give M0's output bit for bit, for random inputs."""
    need_torch()
    import e00756_model as model
    import torch

    torch.manual_seed(0)
    m0 = model.GspMsaNet(arm="M0").eval()
    batch = random_batch()
    with torch.no_grad():
        reference = m0(batch).out
        for arm in ("M2", "M3"):
            other = model.GspMsaNet(arm=arm).eval()
            other.load_stage(state=m0.state_dict())
            if arm == "M3":
                other.calibrate_pv(batches=[batch])
            assert torch.equal(other(batch).out, reference), arm


def test_mixture_quantiles_copy_equals_experiment_740() -> None:
    """The copy of `mixture_quantiles_at` equals experiment 397's function at 13 levels."""
    need_torch()
    import e00397_models as base  # ty: ignore[unresolved-import]
    import e00756_predict as predict
    import torch

    generator = torch.Generator().manual_seed(1)
    log_w = torch.log_softmax(torch.randn(6, 3, generator=generator), dim=-1)
    mean = torch.randn(6, 3, generator=generator)
    std = torch.rand(6, 3, generator=generator) + 0.1
    levels = tuple(mine.DELIVERY_LEVELS)
    ours = predict.mixture_quantiles_at(log_w=log_w, mean=mean, std=std, levels=levels)
    if hasattr(base, "mixture_quantiles_at"):
        reference = base.mixture_quantiles_at(log_w=log_w, mean=mean, std=std, levels=levels)
        assert torch.equal(ours, reference)
    assert bool((ours[:, 1:] >= ours[:, :-1]).all())


# --- M1 and M2 --------------------------------------------------------------------------------


def test_step_injection() -> None:
    """Steps are zero before the onset and the depth after it and on the target.

    NaN stays, both signs occur, and the share and range are as drawn.
    """
    need_torch()
    import torch

    rng = np.random.default_rng(0)
    n = 100_000
    visible = np.ones((n, 14, 48), dtype=bool)
    visible[:, 0, :] = False  # the newest row hidden, as the power delay hides it
    std = np.full(n, 0.2)
    draw = level.draw_steps(rng=rng, hist_visible=visible, target_std=std)
    assert abs(draw.inject.mean() - mine.STEP_PROB) < 0.01
    shares = np.abs(draw.share[draw.inject])
    assert shares.min() >= mine.STEP_DEPTH_RANGE[0] - 1e-6
    assert shares.max() <= mine.STEP_DEPTH_RANGE[1] + 1e-6
    assert (draw.share[draw.inject] > 0).any()
    assert (draw.share[draw.inject] < 0).any()
    position = level.time_position()
    onset_positions = draw.onset[draw.inject]
    hidden_positions = position[~visible[0]]
    assert not np.isin(onset_positions, hidden_positions).any()
    # one small batch, applied by hand
    small = slice(0, 6)
    sub = level.StepDraw(
        inject=draw.inject[small],
        onset=draw.onset[small],
        depth=draw.depth[small],
        share=draw.share[small],
    )
    power = torch.zeros(6, 14, 48)
    target = torch.zeros(6, 48)
    target[:, 3] = float("nan")
    new_power, new_target = level.apply_steps(
        hist_power=power, hist_visible=torch.from_numpy(visible[small]), target=target, draw=sub
    )
    for i in range(6):
        if not sub.inject[i]:
            assert float(new_power[i].abs().max()) == 0.0
            continue
        shifted = (torch.from_numpy(position) >= int(sub.onset[i])) & torch.from_numpy(visible[0])
        expected = float(np.clip(sub.depth[i], -level.POWER_CLIP, level.POWER_CLIP))
        assert torch.allclose(
            new_power[i][shifted], torch.full_like(new_power[i][shifted], expected)
        )
        assert float(new_power[i][~shifted].abs().max()) == 0.0
        assert float(new_target[i, 0]) == pytest.approx(float(sub.depth[i]))
    assert bool(torch.isnan(new_target[:, 3]).all())


def test_delta_input_and_night_mask() -> None:
    """Delta equals a hand computation and the flag is set with few night tokens.

    The mask selects 10 half-hours a day.
    """
    need_torch()
    import torch

    ends = (np.arange(48) + 1) * 30 * level.MINUTE_US
    assert int(level.night_mask(token_end_us=ends).sum()) == level.HALF_HOURS_PER_NIGHT
    night = torch.from_numpy(
        np.broadcast_to(level.night_mask(token_end_us=ends), (1, 14, 48)).copy()
    )
    power = torch.zeros(1, 14, 48)
    power[0, 2:, :] = 1.0  # rows 2 to 13 at level 1
    power[0, 0:2, :] = 3.0  # the 2 newest rows at level 3
    visible = torch.ones(1, 14, 48, dtype=torch.bool)
    delta, flag = level.delta_input(hist_power=power, hist_visible=visible, night=night)
    mean_all = (3.0 * 2 + 1.0 * 12) / 14
    assert float(delta[0]) == pytest.approx(3.0 - mean_all, abs=1e-5)
    assert float(flag[0]) == 0.0
    sparse = visible.clone()
    sparse[0, 0:2] = False
    sparse[0, 0, :8] = True
    delta2, flag2 = level.delta_input(hist_power=power, hist_visible=sparse, night=night)
    assert float(flag2[0]) == 1.0
    assert float(delta2[0]) == 0.0


def test_pv_visibility_mask() -> None:
    """A PV_Live token is visible only if its end stamp is at least 48 hours before the native origin."""
    pytest.importorskip("torch")
    need_torch()
    import e00756_inputs as inputs

    origin = int(datetime(2026, 3, 10, 9, 0, tzinfo=UTC).timestamp() * 1_000_000)
    ends = origin - (np.arange(672)[::-1] + 1) * 30 * level.MINUTE_US + 0
    visible = inputs.pv_visible(origin_native_us=origin, token_end_us=ends)
    limit = origin - 48 * 3_600 * 1_000_000
    assert np.array_equal(visible, ends <= limit)
    assert not bool(visible[-1])
    assert bool(visible[0])


# --- the hindsight detector and the readings ------------------------------------------------


def synthetic_readings(
    *, steps: list[tuple[int, float]], n_days: int = 90
) -> tuple[np.ndarray, int]:
    """Return a half-hourly series of constant 0.5 with steps (day, size) added, and its first end stamp."""
    first_end = int(datetime(2026, 1, 1, 0, 30, tzinfo=UTC).timestamp() * 1_000_000)
    values = np.full(n_days * 48, 0.5)
    for day, size in steps:
        values[day * 48 :] += size
    return values, first_end


def day_number(*, day: int) -> int:
    """Return the day number since 1970-01-01 of the `day`th day of the synthetic series."""
    return int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() // 86400) + day


def test_detect_shifts() -> None:
    """A step of 0.10 gives one onset on its day, 0.05 gives none, and two steps 10 days apart give one."""
    cap = 1.0
    values, first_end = synthetic_readings(steps=[(40, 0.10)])
    onsets = level.detect_shifts(readings=values, first_end_us=first_end, capacity=cap)
    assert [o.day for o in onsets] == [day_number(day=40)]
    assert onsets[0].sign == 1
    small, first_end = synthetic_readings(steps=[(40, 0.05)])
    assert level.detect_shifts(readings=small, first_end_us=first_end, capacity=cap) == []
    two, first_end = synthetic_readings(steps=[(30, 0.10), (40, 0.10)])
    assert len(level.detect_shifts(readings=two, first_end_us=first_end, capacity=cap)) == 1


def test_detector_not_imported_by_fit_or_predict() -> None:
    """The fit and predict scripts never import the hindsight detector (`e00756_level`'s detector is for slices)."""
    for name in ("fit", "predict"):
        tree = ast.parse((FOLDER / f"e00756_{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name != "e00756_level" for a in node.names), name
            if isinstance(node, ast.ImportFrom):
                assert node.module != "e00756_level", name
                assert "detect_shifts" not in [a.name for a in node.names], name
        assert "detect_shifts" not in (FOLDER / f"e00756_{name}.py").read_text(), name


def test_follow_share_oracle() -> None:
    """An oracle that returns the mean of its history column gives the oracle fraction.

    The temporary move's ideal is 0.
    """
    history = np.zeros((5, 14))
    clean = history.mean(axis=1, keepdims=True) + np.zeros((5, 3))
    stepped = history.copy()
    stepped[:, 7:] += 0.10  # onset at the middle: half of the 14 rows carry the step
    step_forecast = stepped.mean(axis=1, keepdims=True) + np.zeros((5, 3))
    share = level.follow_share(median_step=step_forecast, median_clean=clean, depth=0.10)
    assert share == pytest.approx(np.full(3, 0.5))
    assert level.ideal_follow(kind="persistent") == 1.0
    assert level.ideal_follow(kind="temporary") == 0.0
    with pytest.raises(ValueError, match="unknown kind"):
        level.ideal_follow(kind="other")


def test_seam_excess() -> None:
    """A jump of 1 at a 12:00 UTC boundary gives an excess of 1; a smooth line gives 0.

    The neighbour changes are 0.
    """
    times = np.datetime64("2026-03-10T12:30") + np.arange(672) * np.timedelta64(30, "m")
    minutes = (times - times.astype("datetime64[D]")) / np.timedelta64(1, "m")
    seam_index = int(np.flatnonzero(minutes == 12 * 60)[1])
    jump = np.zeros((1, 672))
    jump[0, seam_index:] = 1.0
    n_seams = 13  # 14 daily seams in 14 days, minus the last, which the function skips
    assert level.seam_excess(median=jump, valid_time=times) == pytest.approx(
        1.0 / n_seams, abs=1e-9
    )
    line = np.linspace(0, 10, 672)[None, :]
    assert level.seam_excess(median=line, valid_time=times) == pytest.approx(0.0, abs=1e-9)


# --- the scorer ----------------------------------------------------------------------------


def test_scorer_key_rules_and_crps() -> None:
    """The intersection drops and reports a missing key, and a late selection row raises.

    A toy CRPS equals the hand value.
    """
    pytest.importorskip("e00740_common")
    pytest.importorskip("e00753_common")
    import e00753_score as s753  # ty: ignore[unresolved-import]
    import e00756_score as score

    keys = pl.DataFrame(
        {
            "time_series_id": [28, 28, 28],
            "power_fcst_init_time": [datetime(2026, 3, 1, 9, tzinfo=UTC)] * 3,
            "valid_time": [datetime(2026, 3, 2, 9 + i, tzinfo=UTC) for i in range(3)],
        }
    )
    keep, dropped = score.common_keys(frames={"a": keys, "b": keys.head(2)})
    assert keep.height == 2
    assert dropped.height == 1
    late = pl.DataFrame(
        {
            "time_series_id": [28],
            "power_fcst_init_time": [datetime(2026, 7, 1, 9, tzinfo=UTC)],
            "valid_time": [datetime(2026, 6, 30, 12, tzinfo=UTC)],
        }
    )
    with pytest.raises(score.ScoringError):
        score.check_selection_rows(keys=late, month="2026-07")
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
    # jackknife variance of a toy set: thetas 1, 2, 3 -> (n - 1) / n * sum((t - mean)^2) = 2/3 * 2
    thetas = np.array([1.0, 2.0, 3.0])
    assert (len(thetas) - 1) / len(thetas) * ((thetas - thetas.mean()) ** 2).sum() == pytest.approx(
        4 / 3
    )


# --- the report ---------------------------------------------------------------------------


def contrasts(
    *, upper: float, point: float, lower: float, pairs: int = 5
) -> dict[int, dict[str, float]]:
    """Return four identical constructed contrasts."""
    return {
        k: {"upper": upper, "point": point, "lower": lower, "pairs_below_zero": pairs}
        for k in range(4)
    }


def test_verdict_rows_zero_to_eight() -> None:
    """`verdict_row` returns each of rows 0 to 8 on constructed inputs."""
    import e00756_report as report

    def row(
        *,
        c: dict[int, dict[str, float]] | None,
        d: dict[int, float] | None,
        stop: str | None = None,
        invalid: bool = False,
        min_seeds: int = 5,
        futility: bool = False,
    ) -> int:
        return report.verdict_row(
            stop=stop, invalid=invalid, min_seeds=min_seeds, futility=futility, c=c, d_points=d
        )[0]

    g = mine.G
    good = contrasts(upper=-0.05, point=-(g + 0.05), lower=-0.3)
    d_neg = {1: -0.1, 2: -0.1, 3: -0.1}
    d_pos = {1: 0.1, 2: 0.1, 3: 0.1}
    assert row(c=good, d=d_neg, stop="timing_gate") == 0
    assert row(c=good, d=d_neg, invalid=True) == 1
    assert row(c=good, d=d_neg, min_seeds=3) == 2
    assert row(c=good, d=d_neg) == 3
    small = contrasts(upper=-0.01, point=-0.05, lower=-0.1)
    assert row(c=small, d=d_neg) == 4
    assert row(c=small, d=d_pos) == 5
    refuted = contrasts(upper=0.4, point=0.2, lower=0.0)
    assert row(c=refuted, d=d_pos) == 6
    assert row(c=None, d=None, futility=True) == 7
    wide = contrasts(upper=0.3, point=0.0, lower=-0.3)
    assert row(c=wide, d=d_pos) == 8


def test_report_raises_on_rows_after_selection_end() -> None:
    """A selected row with a valid time on or after 2026-07-01 cannot reach a counted reading."""
    import e00756_report as report

    frame = pl.DataFrame(
        {
            "valid_time": [datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 6, 30, tzinfo=UTC)],
            "selection": [True, True],
        }
    )
    with pytest.raises(report.SelectionError):
        report.selection_rows(frame=frame)
    clean = frame.with_columns(selection=pl.col("valid_time") < datetime(2026, 7, 1, tzinfo=UTC))
    assert report.selection_rows(frame=clean).height == 1


# --- failure records and exit codes --------------------------------------------------------


def test_failure_record_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure record holds the message and the traceback, and the exit codes differ."""
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    try:
        msg = "boom"
        raise RuntimeError(msg)  # noqa: TRY301
    except RuntimeError as error:
        mine.write_failure_record(phase="unit", arm="M0", error=error)
    records = (
        list((tmp_path / "failures").glob("*.json"))
        if (tmp_path / "failures").exists()
        else list(tmp_path.rglob("*.json"))
    )
    assert records
    body = json.loads(records[0].read_text())
    assert "boom" in json.dumps(body)
    assert "Traceback" in json.dumps(body)
    codes = [
        mine.EXIT_DONE,
        mine.EXIT_FAILED,
        mine.EXIT_CHECK_FAILED,
        mine.EXIT_MARKER,
        mine.EXIT_BUSY,
        mine.EXIT_NO_MEMORY,
    ]
    assert codes == [0, 3, 4, 5, 75, 76]
    assert len(set(codes)) == len(codes)
    script = (FOLDER / "gpu.sh").read_text()
    assert "exit 75" in script
    assert "exit 76" in script


def test_code_hash_covers_only_the_modules_that_decide_a_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The code hash reads the seven modules that decide a fit, and no other file."""
    assert set(mine.CODE_HASH_MODULES) == {
        f"e00756_{name}.py"
        for name in ("common", "inputs", "level", "model", "patch", "train", "fit")
    }
    for name in mine.CODE_HASH_MODULES:
        assert (mine.CODE_DIR / name).exists()
    before = mine.code_hash()
    # a file outside the list does not change the hash
    monkeypatch.setattr(mine, "CODE_DIR", tmp_path)
    for name in mine.CODE_HASH_MODULES:
        (tmp_path / name).write_text(name)
    first = mine.code_hash()
    (tmp_path / "e00756_score.py").write_text("changed")
    assert mine.code_hash() == first
    (tmp_path / "e00756_fit.py").write_text("changed")
    assert mine.code_hash() != first
    assert before != first


def _log_line(*, arm: str, phase: str, seconds: float, start: float = 1000.0, code: int = 0) -> str:
    return "\t".join(
        [arm, phase, "gpu", "s", "e", str(code), f"{start:.0f}", f"{start + seconds:.0f}"]
    )


def test_timing_projection_from_the_time_log(tmp_path: Path) -> None:
    """The projection pays each arm's fixed cost once per fold, and each seed's marginal time."""
    arms = (
        # arm, seed-0 fit, seed-0 predict, smoke fit, smoke predict
        ("M0", 1800.0, 360.0, 50.0, 45.0),
        ("M1", 600.0, 360.0, 50.0, 45.0),
        ("M2", 600.0, 360.0, 50.0, 45.0),
        ("M3", 100.0, 60.0, 90.0, 60.0),  # marginal time would be 10 s, so the floor applies
    )
    lines = []
    for arm, fit, predict, smoke_fit, smoke_predict in arms:
        fold = mine.TIMING_FOLD
        lines.append(_log_line(arm=arm, phase=f"smoke:{arm}-fit-{fold}", seconds=smoke_fit))
        lines.append(_log_line(arm=arm, phase=f"smoke:{arm}-predict-{fold}", seconds=smoke_predict))
        lines.append(_log_line(arm=arm, phase=f"{arm}-fit-{fold}", seconds=fit))
        lines.append(_log_line(arm=arm, phase=f"{arm}-predict-{fold}", seconds=predict))
    log = tmp_path / "phase_times.tsv"
    log.write_text("\n".join(lines) + "\n")
    out = mine.timing_projection(path=log)
    seed_zero = {a: (f + p) / 3600 for a, f, p, _, _ in arms}
    fixed = {a: (sf + sp) / 3600 for a, _, _, sf, sp in arms}
    marginal = {a: max(seed_zero[a] - fixed[a], 0.2 * seed_zero[a]) for a in seed_zero}
    assert out["hours_M3_marginal"] == pytest.approx(0.2 * 160 / 3600)
    assert out["hours_M0_fixed"] == pytest.approx(95 / 3600)
    phase_a = 8 * sum(fixed.values()) + 40 * sum(marginal.values())
    assert out["phase_a"] == pytest.approx(phase_a)
    assert out["remaining_phase_a"] == pytest.approx(phase_a - sum(seed_zero.values()))
    expected = (
        out["spent"]
        + phase_a
        - sum(seed_zero.values())
        + seed_zero["M0"]
        + seed_zero["M1"]
        + mine.TIMING_EXTRA_HOURS_READOUTS
    )
    assert out["projected_total"] == pytest.approx(expected)
    # a failed line does not count, and a missing line raises
    log.write_text(
        "\n".join(
            [*lines[:-1], _log_line(arm="M3", phase="M3-predict-2026-03", seconds=360.0, code=3)]
        )
        + "\n"
    )
    with pytest.raises(mine.CheckFailedError):
        mine.timing_projection(path=log)
    # the smoke lines are required
    log.write_text("\n".join(line for line in lines if "smoke:M2" not in line) + "\n")
    with pytest.raises(mine.CheckFailedError):
        mine.timing_projection(path=log)


def test_link_chain_links_read_only_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The chain root links experiment 740's raw test rows and experiment 750's weather cache."""
    raw_test = tmp_path / "e740" / "arm_R" / "inputs" / "raw_test"
    w560 = tmp_path / "e750" / "arm_R" / "inputs" / "w560"
    raw_test.mkdir(parents=True)
    w560.mkdir(parents=True)
    monkeypatch.setattr(mine.k740, "DATA_DIR", tmp_path / "e740")
    monkeypatch.setattr(mine, "E750_ROOT", tmp_path / "e750")
    root = tmp_path / "chain"
    mine.link_chain(root=root)
    mine.link_chain(root=root)  # idempotent
    assert (root / "arm_R" / "inputs" / "raw_test").resolve() == raw_test.resolve()
    assert (root / "arm_R" / "inputs" / "w560").resolve() == w560.resolve()
    w560.rmdir()
    with pytest.raises(mine.CheckFailedError):
        mine.link_chain(root=tmp_path / "other")


def test_scorer_arm_seeds_option() -> None:
    """The scorer's `--seeds` option narrows the arms' seeds and leaves arm R's 10."""
    score = importlib.import_module("e00756_score")
    saved = dict(score.MODEL_SEEDS)
    try:
        score.set_arm_seeds(seeds=(0,))
        assert score.MODEL_SEEDS["M0"] == (0,)
        assert score.MODEL_SEEDS["R"] == mine.CONTROL_SEEDS
        with pytest.raises(ValueError, match="subset"):
            score.set_arm_seeds(seeds=(7,))
    finally:
        score.MODEL_SEEDS.update(saved)


def test_min_seeds_is_the_fewest_on_any_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed minimum is the fewest seeds of any arm on any fold."""
    report = importlib.import_module("e00756_report")
    losses = tmp_path / "losses"
    losses.mkdir()
    five = [f"{arm}_seed_{s}" for arm in mine.ARMS for s in range(5)]
    two = [f"{arm}_seed_{s}" for arm in mine.ARMS for s in range(2)]
    pl.DataFrame({"model": five}).write_parquet(losses / "2026-03.parquet")
    monkeypatch.setattr(report, "scores_dir", lambda: tmp_path)
    assert report.min_seeds_per_fold() == 5
    pl.DataFrame({"model": two}).write_parquet(losses / "2026-04.parquet")
    assert report.min_seeds_per_fold() == 2


def test_fit_and_predict_skip_before_building_fold_data() -> None:
    """The fit checks every seed, and the predict checks every forecast, before `load_closure`."""
    for name, check in (("fit", "finished("), ("predict", "forecast_current(")):
        source = (FOLDER / f"e00756_{name}.py").read_text()
        body = source[source.index("\ndef run(") :]
        assert body.index(check) < body.index("load_closure(")


def test_predict_skips_a_forecast_newer_than_its_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forecast file counts as current only when it is newer than the stage 3 state."""
    need_torch()
    predict = importlib.import_module("e00756_predict")
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    args = argparse.Namespace(arm="M0", fold="2026-03", rows="test", variant="base", hidden=False)
    state = mine.state_path(arm="M0", fold="2026-03", seed=0, stage=3, hidden=False)
    out = mine.forecast_path(arm="M0", fold="2026-03", seed=0, rows="test")
    assert not predict.forecast_current(args=args, seed=0)
    for path in (state, out):
        path.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("s")
    out.write_text("f")
    record = out.with_suffix(".counters.json")
    record.write_text(json.dumps({"code_hash": predict.predict_code_hash()}))
    os.utime(state, (1000, 1000))
    os.utime(out, (2000, 2000))
    assert predict.forecast_current(args=args, seed=0)
    record.write_text(json.dumps({"code_hash": "stale"}))
    assert not predict.forecast_current(args=args, seed=0)
    record.write_text(json.dumps({"code_hash": predict.predict_code_hash()}))
    os.utime(out, (500, 500))
    assert not predict.forecast_current(args=args, seed=0)


def test_closure_hash_follows_the_scripts_closure(monkeypatch: pytest.MonkeyPatch) -> None:
    """The closure hash changes when a file of the script's closure changes, and only then."""
    base = mine.script_hashes()
    script = "e756/e00756_predict.py"
    first = mine.closure_hash(script=script)
    inside = min(mine.script_closure(script=script))
    outside = "e756/e00756_figures.py"
    assert outside not in mine.script_closure(script=script)
    monkeypatch.setattr(mine, "script_hashes", lambda: {**base, outside: "x"})
    assert mine.closure_hash(script=script) == first
    monkeypatch.setattr(mine, "script_hashes", lambda: {**base, inside: "x"})
    assert mine.closure_hash(script=script) != first


def test_marker_hashes_only_the_code_the_script_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A figures-only change leaves the fit's marker valid; a change to the fit's own closure does not."""
    fit = mine.script_closure(script="e756/e00756_fit.py")
    assert {"e756/e00756_inputs.py", "e756/e00756_train.py", "e756/gpu.sh"} <= fit
    assert not fit & {
        "e756/e00756_figures.py",
        "e756/e00756_plots.py",
        "e756/e00756_stored.py",
        "e756/e00756_gallery.py",
        "e756/e00756_readouts.py",
        "e756/e00756_report.py",
    }
    assert "e756/e00756_stored.py" in mine.script_closure(script="e756/e00756_figures.py")
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    recorded = mine.script_hashes()
    (reviews / "smoke_review.json").write_text(json.dumps({"scripts": recorded}))
    monkeypatch.setattr(mine, "REVIEWS_DIR", reviews)
    mine.require_marker(marker="smoke_review", script="e756/e00756_fit.py")
    changed = {**recorded, "e756/e00756_figures.py": "stale"}
    (reviews / "smoke_review.json").write_text(json.dumps({"scripts": changed}))
    mine.require_marker(marker="smoke_review", script="e756/e00756_fit.py")
    with pytest.raises(mine.GateError):
        mine.require_marker(marker="smoke_review", script="e756/e00756_figures.py")
    changed = {**recorded, "e756/e00756_train.py": "stale"}
    (reviews / "smoke_review.json").write_text(json.dumps({"scripts": changed}))
    with pytest.raises(mine.GateError):
        mine.require_marker(marker="smoke_review", script="e756/e00756_fit.py")


def test_smoke_gpu_hours_join_the_main_log_once(tmp_path: Path) -> None:
    """The smoke run's gpu lines are copied under a `smoke:` phase name, once, and count in the total."""
    smoke, main = tmp_path / "smoke.tsv", tmp_path / "main" / "phase_times.tsv"
    smoke.write_text(
        _log_line(arm="M0", phase="M0-fit-2026-03", seconds=3600)
        + "\n"
        + "-\tscore\tcpu\ts\te\t0\t1000\t9000"
        + "\n"
    )
    assert mine.import_smoke_hours(smoke_log=smoke, main_log=main) == 1
    assert mine.import_smoke_hours(smoke_log=smoke, main_log=main) == 0
    assert "smoke:M0-fit-2026-03" in main.read_text()
    assert mine.gpu_process_hours(path=main) == pytest.approx(1.0)


def test_atomic_text_write(tmp_path: Path) -> None:
    """An atomic write leaves the file and no temporary file."""
    path = tmp_path / "deep" / "record.json"
    mine.write_text_atomic(path=path, text="{}")
    assert path.read_text() == "{}"
    assert not list(path.parent.glob("*.tmp"))


# --- the stored readings, the gallery, the read-outs, and the figures -----------------------------


def test_oracle_reading_hand_value() -> None:
    """The oracle shifts every quantile by minus the fold's mean median error and cannot raise the CRPS."""
    pytest.importorskip("e00753_common")
    import e00753_score as s753  # ty: ignore[unresolved-import]
    import e00756_stored as stored

    levels = np.linspace(0.1, 0.9, 13)
    q = np.tile(levels + 0.05, (4, 1))
    y = np.array([0.4, 0.5, 0.45, 0.55])
    reading = stored.oracle_reading(q=q, y=y)
    shift = float(np.mean(q[:, 6] - y))
    assert reading["mean_err_points"] == pytest.approx(shift * 100)
    assert reading["crps_sum"] == pytest.approx(s753.crps_of(q=q, y=y).sum())
    assert reading["crps_shifted_sum"] == pytest.approx(s753.crps_of(q=q - shift, y=y).sum())
    assert reading["crps_shifted_sum"] <= reading["crps_sum"] + 1e-12
    # a forecast that is already unbiased on its median gains nothing
    unbiased = stored.oracle_reading(q=q - shift, y=y)
    assert unbiased["crps_sum"] == pytest.approx(unbiased["crps_shifted_sum"])


def test_stored_tables_and_shrink_word() -> None:
    """The model-level readings are sums over folds divided by rows, and the shrink word follows the plan."""
    import e00756_stored as stored

    oracle = pl.DataFrame(
        {
            "model": ["R_avg", "R_avg", "M1_avg", "M1_avg"],
            "time_series_id": [28] * 4,
            "month": ["2026-01", "2026-02"] * 2,
            "rows": [10.0, 10.0, 10.0, 10.0],
            "mean_err_points": [4.0, -4.0, 1.0, -1.0],
            "crps_sum": [30.0, 30.0, 25.0, 25.0],
            "crps_shifted_sum": [20.0, 20.0, 24.0, 24.0],
        }
    )
    reading = stored.oracle_by_model(oracle=oracle, series=28)
    assert reading["R_avg"]["oracle_gain"] == pytest.approx(1.0)
    assert reading["M1_avg"]["oracle_gain"] == pytest.approx(0.1)
    assert reading["R_avg"]["crps"] == pytest.approx(3.0)
    assert reading["R_avg"]["monthly_mean_err_sd"] == pytest.approx(np.std([4.0, -4.0], ddof=1))
    assert stored.shrinks_level_swing(reading=reading, model="M1_avg", control="R_avg")
    reading["M1_avg"]["crps"] = 3.5
    assert not stored.shrinks_level_swing(reading=reading, model="M1_avg", control="R_avg")
    gap = pl.DataFrame(
        {
            "model": ["R_avg", "R_avg"],
            "time_series_id": [28, 28],
            "month": ["2026-01", "2026-02"],
            "rows": [10.0, 30.0],
            "mean_minus_median_sum": [10.0, 30.0],
        }
    )
    assert stored.mean_gap_by_model(gap=gap)["mean_minus_median"].to_list() == [1.0]


def test_tail_groups() -> None:
    """The tail masks pick the lowest and highest readings and the cold winter nights."""
    import e00756_stored as stored

    y = np.array([0.0, 0.5, 1.0, 0.5])
    temperature = np.array([np.nan, -3.0, np.nan, 5.0])
    masks = stored.tail_masks(
        y=y, night_winter_temperature=temperature, low=0.0, high=1.0, cold=0.0
    )
    assert masks[stored.TAIL_GROUPS[0]].tolist() == [True, False, False, False]
    assert masks[stored.TAIL_GROUPS[1]].tolist() == [False, False, True, False]
    assert masks[stored.TAIL_GROUPS[2]].tolist() == [False, True, False, False]
    q = np.tile(np.linspace(0.0, 1.0, 13), (4, 1))
    empty = stored.tail_reading(q=q, y=y, mask=np.zeros(4, dtype=bool))
    assert empty["rows"] == 0.0
    assert stored.tail_reading(q=q, y=y, mask=masks[stored.TAIL_GROUPS[0]])["rows"] == 1.0


def test_stored_readings_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The report's stored lines read the tables, and say so when a table is missing."""
    pytest.importorskip("e00740_common")
    pytest.importorskip("e00753_common")
    import e00756_report as report
    import e00756_stored as stored

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    assert stored.read_stored(kind="oracle") is None
    assert any("missing" in line for line in report.stored_lines())
    folder = tmp_path / "scores" / "stored" / "oracle"
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            "model": ["R_avg", "M0_avg"],
            "time_series_id": [28, 28],
            "month": ["2026-01"] * 2,
            "rows": [10.0, 10.0],
            "mean_err_points": [2.0, 1.0],
            "crps_sum": [30.0, 20.0],
            "crps_shifted_sum": [10.0, 18.0],
        },
        schema_overrides={"time_series_id": pl.Int32},
    ).write_parquet(folder / "2026-01.parquet")
    lines = report.stored_lines()
    assert any("oracle gain 2.0000" in line for line in lines)
    assert any("shrinks the level swing" in line for line in lines)


def test_adapter_sub_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The dense-array and ensemble-table comparisons pass on equal data and fail on a changed value."""
    pytest.importorskip("e00740_common")
    need_torch()
    import e00756_checks as checks
    import torch

    grid = 200
    dense = np.random.default_rng(0).normal(size=(2, grid, 28)).astype(np.float32)
    folder = tmp_path / "pretrain"
    folder.mkdir()
    valid = checks.GRID_START_US + np.arange(100, 180, dtype=np.int64) * checks.STEP_US
    for row, site in enumerate(checks.SITE_OF_ROW):
        x = np.zeros((80, 46), dtype=np.float32)
        x[:, :7] = dense[row, 100:180, :7]
        np.savez(folder / f"{site}.npz", x=x, valid=valid)
    monkeypatch.setattr(checks, "PRETRAIN_ROWS_DIR", folder)
    out = checks.dense_vs_pretrain_matrix(dense_raw=dense, n_keys=20, seed=1)
    assert max(max(v) for v in out["max_abs_difference_per_weather_column"].values()) == 0.0
    dense[0, 120, 0] += 1.0
    with pytest.raises(mine.CheckFailedError):
        checks.dense_vs_pretrain_matrix(dense_raw=dense, n_keys=80, seed=1)

    # the ensemble table
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    n_days, n_pos = 3, 672
    first_day = 10
    origin_idx = np.array([(first_day + 1) * 48 - 6])
    mean, std = np.zeros(46), np.ones(46)
    rel = np.arange(0, 100)
    target_idx = origin_idx[0] + 6 + rel
    rng = np.random.default_rng(1)
    x = rng.normal(size=(len(rel), 46)).astype(np.float32)
    summary = tmp_path / "chain" / "arm_R" / "inputs" / "raw_test" / "summary"
    summary.mkdir(parents=True)
    for site in checks.SITE_OF_ROW:
        np.savez(
            summary / f"{site}.npz", x=x,
            origin=np.full(len(rel), checks.GRID_START_US + origin_idx[0] * checks.STEP_US),
            valid=checks.GRID_START_US + target_idx * checks.STEP_US,
        )  # fmt: skip

    weather = torch.zeros(2, n_days, n_pos, 21, dtype=torch.float16)
    spread = torch.zeros(2, n_days, n_pos, 7, dtype=torch.float16)
    filled = torch.zeros(2, n_days, n_pos, dtype=torch.bool)
    for row in range(2):
        weather[row, 1, rel, :7] = torch.from_numpy(x[:, :7]).half()
        spread[row, 1, rel] = torch.from_numpy(x[:, 7:14]).half()
        filled[row, 1, rel] = True
    ens = SimpleNamespace(first_day=first_day, weather=weather, spread=spread, filled=filled)
    ok = checks.ens_table_vs_summaries(
        ens=ens, mean=mean, std=std, scored_origin_idx=origin_idx, n_keys=50, seed=2
    )
    assert ok["D1"]["max_abs_weather_difference"] < checks.ENS_ATOL
    weather[1, 1, rel, 0] += 1.0
    with pytest.raises(mine.CheckFailedError):
        checks.ens_table_vs_summaries(
            ens=ens, mean=mean, std=std, scored_origin_idx=origin_idx, n_keys=50, seed=2
        )


def test_gallery_window_rules_and_exact_zero_before_onset() -> None:
    """A gallery window's difference is exactly zero before the onset, and the selection rules follow the plan."""
    import e00756_gallery as gallery

    spec = gallery.PanelSpec(0, -1, "midday", "large")
    midday = 5 * 48 + 6  # 15:00 UTC on a row with rows after it
    assert gallery.matches(spec=spec, row=0, onset=midday, share=-0.25)
    assert not gallery.matches(spec=spec, row=1, onset=midday, share=-0.25)
    assert not gallery.matches(spec=spec, row=0, onset=midday, share=0.25)
    assert not gallery.matches(spec=spec, row=0, onset=midday, share=-0.05)
    newest = gallery.PanelSpec(0, 1, "newest", "small")
    assert gallery.matches(spec=newest, row=0, onset=gallery.NEWEST_ROW_START + 3, share=0.05)
    assert not gallery.matches(spec=newest, row=0, onset=midday, share=0.05)
    order = np.argsort(level.time_position().reshape(-1))
    visible = np.ones((14, 48), dtype=bool)
    target = np.zeros(48)
    assert gallery.has_data(visible=visible, target=target, onset=midday)
    assert not gallery.has_data(visible=visible, target=np.full(48, np.nan), onset=midday)
    assert not gallery.has_data(visible=np.zeros((14, 48), dtype=bool), target=target, onset=midday)
    del order
    hist = np.random.default_rng(0).normal(size=(14, 48))
    depth = -1.5
    pos = level.time_position()
    stepped = hist + depth * (pos >= midday)
    window = gallery.build_window(
        spec=spec, hist=hist, hist_stepped=stepped, visible=visible, target=target,
        target_stepped=target + depth, mean=0.3, std=0.2, onset=midday, share=-0.3,
    )  # fmt: skip
    assert gallery.step_difference_is_exact(window=window)
    report = gallery.step_difference_report(window=window)
    assert report["before_onset"] == 0.0
    assert report["after_onset"] == pytest.approx(30.0)
    assert window.onset_day == pytest.approx((midday - 720) / 48)
    age = gallery.onset_age_days(onset=np.array([0, 671]))
    assert age[0] == pytest.approx(15.0)
    assert age[1] == pytest.approx(49 / 48)
    assert len(gallery.PANELS) == 8


def test_gallery_charts_build() -> None:
    """The gallery charts convert to specifications."""
    import e00756_gallery as gallery

    visible = np.ones((14, 48), dtype=bool)
    hist = np.zeros((14, 48))
    spec = gallery.PANELS[0]
    window = gallery.build_window(
        spec=spec, hist=hist, hist_stepped=hist + 0.5, visible=visible, target=np.zeros(48),
        target_stepped=np.full(48, 0.5), mean=0.3, std=0.2, onset=300, share=0.1,
    )  # fmt: skip
    assert gallery.window_chart(window=window).to_dict()
    draws = gallery.draws_chart(
        share=np.array([0.1, -0.2]), onset=np.array([10, 600]), per_pass=[0.3, 0.31]
    )
    assert draws.to_dict()
    levels = {
        s: pl.DataFrame({"date": np.datetime64("2025-01-01") + np.arange(30), "level": np.linspace(10, 20, 30)})
        for s in mine.SERIES
    }  # fmt: skip
    onsets = pl.DataFrame(
        {
            "time_series_id": [28],
            "onset_date": [datetime(2025, 1, 10, tzinfo=UTC).date()],
            "sign": [1],
        },
        schema_overrides={"time_series_id": pl.Int32},
    )
    assert gallery.night_levels_chart(levels=levels, onsets=onsets).to_dict()


def test_readout_positions_and_cases() -> None:
    """The follow bank's onset and end positions follow the plan, and the attention cases pick the right origins."""
    need_torch()
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00756_readouts as readouts

    # 13:30 UTC is column 3; age 2 is the newest row (row 0, positions 624 to 671)
    assert readouts.onset_position(age=2) == 13 * 48 + 3
    assert readouts.onset_position(age=15) == 3
    assert readouts.end_position(kind="persistent") == 672
    assert readouts.end_position(kind="temporary") == 13 * 48
    kinds = [(c.kind, c.sign) for c in readouts.conditions()]
    assert len(kinds) == len(mine.FOLLOW_ONSET_AGES) * 2 + 2
    assert kinds.count(("temporary", 1)) == 1
    assert (
        readouts.best_arm(counted={"1": {"point": 0.1}, "2": {"point": -0.2}, "3": {"point": 0.0}})
        == "M2"
    )
    origins = (
        np.array([(d * 48 - 6) + lay.GRID_START_US // lay.STEP_US * 0 for d in range(20000, 20060)])
        + 0
    )
    # days since 1970 of origin d is (GRID_START + (c - 6) * STEP) // DAY; build origins from days
    base = lay.GRID_START_US // lay.STEP_US
    c = np.array([(day * 48) - base + 6 for day in range(20000, 20060)], dtype=np.int64)
    del origins
    onset = 20030
    cases = readouts.case_origins(onsets=[onset], origins=c)
    assert cases[f"onset{onset}_plus3"] == int(c[33])
    assert cases[f"onset{onset}_plus7"] == int(c[37])
    assert readouts.origin_day(c_idx=int(cases["quiet"])) in (20000, 20059)
    assert "quiet" not in readouts.case_origins(onsets=list(range(20000, 20060, 5)), origins=c)


def test_figure_helpers() -> None:
    """Stitching, lead days, fold names, contrast rows, and the charts of the figures module."""
    pytest.importorskip("e00740_common")
    pytest.importorskip("e00753_common")
    import e00756_figures as figures

    origin = datetime(2026, 1, 1, 12, tzinfo=UTC)
    valid = [origin + timedelta(minutes=30 * i) for i in range(1, 97)]
    frame = pl.DataFrame(
        {"power_fcst_init_time": [origin] * 96, "valid_time": valid, "q50": list(range(96))}
    )
    days = figures.lead_day_of(frame=frame)["lead_day"].to_list()
    assert days[:48] == [1] * 48
    assert days[48:] == [2] * 48
    stitched = figures.stitched_medians(frame=frame, lead_day=2)
    assert stitched.height == 48
    assert stitched["q50"][0] == 48
    assert figures.months_between(lo=datetime(2026, 2, 5, tzinfo=UTC), hi=datetime(2026, 2, 20, tzinfo=UTC)) == [
        "2026-01", "2026-02",
    ]  # fmt: skip
    point = {"point": -0.1, "lower": -0.3, "upper": 0.1}
    verdict = {
        "counted": {str(k): point for k in range(4)},
        "series_27": {str(k): point for k in range(4)},
        "nested": {f"{s}_{k}_all": point for s in (28, 27) for k in (1, 2, 3)},
    }
    rows = figures.contrast_rows(verdict=verdict)
    assert rows.height == 2 * 4 + 2 * 3
    assert (
        figures.best_arm(
            verdict={"counted": {"1": {"point": 0.2}, "2": {"point": 0.1}, "3": {"point": 0.3}}}
        )
        == "M2"
    )
    assert figures.headline_chart(verdict=verdict).to_dict()
    losses = pl.DataFrame(
        {
            "arm": ["M0"] * 4, "stage": ["Stage 2"] * 4, "pass": [1, 2] * 2,
            "kind": ["Training", "Training", "Validation", "Validation"],
            "loss": [1.0, 0.9, 1.1, 1.0], "best": [2] * 4,
        }
    )  # fmt: skip
    assert figures.loss_chart(frame=losses, fold="2026-03").to_dict()
    model_rows = [
        {"model": f"{m}_avg", "time_series_id": s, "month": mo, "rows": 10.0, "mean_err_points": 1.0,
         "crps_sum": 20.0, "crps_shifted_sum": 15.0}
        for m in ("R", "M0") for s in (28, 27) for mo in ("2026-01", "2026-02")
    ]  # fmt: skip
    oracle = pl.DataFrame(model_rows, schema_overrides={"time_series_id": pl.Int32})
    assert figures.level_swing_chart(oracle=oracle).to_dict()
    tails = pl.DataFrame(
        [
            {"model": f"{m}_avg", "time_series_id": 28, "group": g, "rows": 5.0, "crps_sum": 10.0,
             "err_sum": 1.0, "abs_err_sum": 2.0, "below_q01": 0.0, "above_q99": 1.0}
            for m in ("R", "M0") for g in figures.stored.TAIL_GROUPS
        ],
        schema_overrides={"time_series_id": pl.Int32},
    )  # fmt: skip
    assert figures.tails_chart(tails=tails).to_dict()
    follow = pl.DataFrame(
        {
            "arm": ["M0", "M1"], "time_series_id": [28, 28], "kind": ["persistent", "temporary"],
            "onset_age_days": [2, 8], "lead_day": [1, 1], "follow_share": [0.9, 0.1],
        },
        schema_overrides={"time_series_id": pl.Int32},
    )  # fmt: skip
    assert figures.follow_chart(follow=follow).to_dict()


def test_every_figure_stays_in_the_text_column_and_uses_main_colours() -> None:
    """Charts are drawn at the docs text width, with the OCF main data colours only."""
    import e00756_plots as plots

    assert plots.WIDTH == 680
    allowed = {
        "#FF4901",
        "#306BFF",
        "#10C5F7",
        "#B701FF",
        "#17E58F",
        "#666666",
        "#9A9A9A",
        "#222222",
    }
    assert {c.upper() for c in plots.SYSTEM_COLOUR.values()} <= allowed
    assert all(len(line) <= plots.TEXT_CHARACTERS for line in plots.lines(text="word " * 80))


def test_missing_onsets_raise_outside_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing `onsets.parquet` raises in a full run and warns in a smoke run."""
    pytest.importorskip("e00740_common")
    pytest.importorskip("e00753_common")
    import e00756_score as score

    monkeypatch.setattr(mine, "DATA_DIR", tmp_path)
    monkeypatch.delenv("E756_SMOKE", raising=False)
    with pytest.raises(score.ScoringError):
        score.onsets_by_series()
    monkeypatch.setenv("E756_SMOKE", "1")
    assert all(v == [] for v in score.onsets_by_series().values())
    assert "WARNING" in capsys.readouterr().out


def test_single_seed_jackknife_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With one seed the scorer writes no jackknife row and the report gives a null seed variance."""
    pytest.importorskip("e00740_common")
    pytest.importorskip("e00753_common")
    import e00756_report as report
    import e00756_score as score

    empty = score.jack_frame(jacks=[])
    assert empty.height == 0
    (tmp_path / "jack").mkdir()
    empty.write_parquet(tmp_path / "jack" / "2026-03.parquet")
    monkeypatch.setattr(report, "scores_dir", lambda: tmp_path)
    assert report.jackknife_variance(model="M0", series=28) is None
    assert report.seed_se_text(None) == "n/a"
