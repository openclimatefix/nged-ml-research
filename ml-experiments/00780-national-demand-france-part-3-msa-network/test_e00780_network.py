# ruff: noqa: E402 - sys.path is set before the experiment imports
"""Tests of experiment 780's network, training, gate, launcher, and scorer.

The network and training tests skip where torch is missing, as in CI; they run on the synthetic
world of `test_e00780_world.tiny_world`.
"""

import ast
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00780_paths import add_to_sys_path

add_to_sys_path()

from e00779_settings import STEP_ENS, Job
from e00779_world import TargetScale
from e00780_gate import (
    ABLATION_CHOICE,
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_PHASE_REFUSED,
    EXIT_STOP_LINE,
    fingerprint,
    script_hashes,
)
from e00780_settings import FRANCE_780, N_COLUMNS, N_HISTORY, HistoryDrawType
from e00780_world import (
    Samples,
    StandardArrays,
    World,
    history_ages,
    history_index,
    history_inputs,
)
from test_e00780_world import late_samples, tiny_world

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]


def _imported_names(path: Path) -> list[tuple[str, str]]:
    """Return every (module, attribute) a script takes from another module, by `from` or alias."""
    tree = ast.parse(path.read_text())
    pairs: list[tuple[str, str]] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            pairs += [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and aliases[node.value.id].startswith("e00")
        ):
            pairs.append((aliases[node.value.id], node.attr))
    return pairs


def test_every_attribute_taken_from_an_imported_module_exists() -> None:
    """Every `from module import name` and every `alias.name` of an experiment module resolves."""
    try:
        importlib.import_module("torch")
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False
    checked = 0
    for path in sorted(CODE_DIR.glob("e00780_*.py")):
        for module_name, attribute in _imported_names(path):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if not has_torch and error.name == "torch":
                    continue
                raise
            assert hasattr(module, attribute), f"{path.name}: {module_name}.{attribute} is missing"
            checked += 1
    assert checked > 50 if has_torch else checked > 20


def test_the_exit_codes_differ() -> None:
    """The gate, a failed chain, a busy GPU, the stop line, and a refusal exit differently."""
    codes = [EXIT_GATE, EXIT_CHAIN_FAILED, EXIT_GPU_BUSY, EXIT_STOP_LINE, EXIT_PHASE_REFUSED]
    assert len(set(codes)) == len(codes)
    assert 0 not in codes


def test_the_gate_hashes_match_gate_record() -> None:
    """The gate's hashes and fingerprint are the ones `ml-experiments/gate_record.py` writes."""
    sys.path.insert(0, str(REPO_ROOT / "ml-experiments"))
    gate_record = importlib.import_module("gate_record")
    ours = script_hashes()
    assert ours == gate_record.script_hashes(code_dir=CODE_DIR)
    assert fingerprint(hashes=ours) == gate_record.fingerprint(hashes=ours)
    assert "e00780_chain.py" in ours
    assert "test_e00780_world.py" in ours


def test_the_ablation_ranking_picks_t_mean_when_t_mm_ranks_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`T-mm` or `T-mean` best gives `m-t-mean`; `T-max` best gives `m-t-max`."""
    import e00780_gate

    monkeypatch.setattr(e00780_gate, "ML_EXPERIMENTS_DATA_DIR", tmp_path)
    scores = tmp_path / e00780_gate.FRANCE_779.experiment_slug / "scores"
    scores.mkdir(parents=True)

    def write(maes: dict[str, float], reference: float) -> None:
        contrasts = {
            f"{label}_{scope}": {
                "label": label,
                "scope": scope,
                "treatment_mean": mae,
                "reference_mean": reference,
            }
            for label, mae in maes.items()
            for scope in ("a", "b")
        }
        (scores / "ablation.json").write_text(json.dumps({"contrasts": contrasts}))

    write({"T-mm": 900.0, "T-max": 950.0, "T-min": 960.0}, reference=940.0)
    assert e00780_gate.ranked_ablation_arm() == "m-t-mean"
    write({"T-mm": 990.0, "T-max": 950.0, "T-min": 960.0}, reference=940.0)
    assert e00780_gate.ranked_ablation_arm() == "m-t-mean"
    write({"T-mm": 990.0, "T-max": 930.0, "T-min": 960.0}, reference=940.0)
    assert e00780_gate.ranked_ablation_arm() == "m-t-max"
    assert set(ABLATION_CHOICE.values()) == set(FRANCE_780.ablation_arms)


def _contrast(lower: float, upper: float) -> dict[str, float]:
    return {"bootstrap_lower": lower, "bootstrap_upper": upper, "t_lower": lower, "t_upper": upper}


@pytest.mark.parametrize(
    ("c1", "c2", "plain", "expected"),
    [
        ((-30, -5), (-20, -1), (-50, -20), "supported"),
        ((-10, 5), (-20, -1), (-50, -2), "small gain"),
        ((5, 30), (-20, -1), (-50, -2), "small gain"),
        ((-30, -5), (-10, 10), (-50, -20), "partly supported"),
        ((-10, 5), (-10, 10), (-50, -2), "partly supported"),
        ((10, 50), (-10, 10), (5, 30), "refuted"),
        ((-10, 5), (-10, 10), (-20, 10), "inconclusive"),
        ((-30, -5), (5, 20), (-50, -20), "inconclusive"),
    ],
)
def test_the_verdict_mapping(
    c1: tuple[float, float], c2: tuple[float, float], plain: tuple[float, float], expected: str
) -> None:
    """Each branch of the pre-registered verdict mapping."""
    from e00780_score import verdict

    assert verdict(c1=_contrast(*c1), c2=_contrast(*c2), plain=_contrast(*plain)) == expected


def test_the_verdict_needs_the_t_interval_to_agree() -> None:
    """A bootstrap bound below zero with a t bound above it is not support."""
    from e00780_score import verdict

    c1 = {"bootstrap_lower": -30, "bootstrap_upper": -5, "t_lower": -30, "t_upper": 2}
    assert verdict(c1=c1, c2=_contrast(-20, -1), plain=_contrast(-10, 5)) == "inconclusive"


def test_seed_maes_reports_the_mean_of_seed_maes_and_the_seed_averaged_median() -> None:
    """Two seeds erring by +10 and -10 MW: per-seed MAE 10 MW, seed-averaged median MAE 0 MW."""
    from e00780_score import seed_maes

    losses = pl.DataFrame(
        {
            "origin": ["08utc"] * 4,
            "system": ["k1"] * 4,
            "seed": [0, 0, 1, 1],
            "time": [1, 2, 1, 2],
            "actual_mw": [100.0, 200.0, 100.0, 200.0],
            "q50": [110.0, 210.0, 90.0, 190.0],
            "ae": [10.0, 10.0, 10.0, 10.0],
        }
    )
    result = seed_maes(losses=losses, origin="08utc", system="k1")
    assert result == {"mean_of_seed_maes_mw": 10.0, "seed_averaged_median_mae_mw": 0.0, "seeds": 2}


def test_the_approximate_mean_of_a_normal_distributions_quantiles_is_its_mean() -> None:
    """The 11 quantiles of N(1000, 100): the integrated mean lies within 1 MW of 1000 MW."""
    from statistics import NormalDist

    from e00779_score import QUANTILE_COLUMNS
    from e00779_settings import QUANTILE_LEVELS
    from e00780_report import approximate_mean

    normal = NormalDist(mu=1000.0, sigma=100.0)
    row = {
        column: [normal.inv_cdf(level)]
        for level, column in zip(QUANTILE_LEVELS, QUANTILE_COLUMNS, strict=True)
    }
    mean = pl.DataFrame(row).select(approximate_mean()).item()
    assert mean == pytest.approx(1000.0, abs=1.0)


def test_seed_gaps_average_the_absolute_gap_of_each_pair_of_seeds() -> None:
    """Seeds 0, 1, and 2 at 0, 10, and 40 MW: gaps 10, 40, and 30 MW."""
    from e00780_report import seed_gaps

    rows = pl.DataFrame({"time": [1, 1, 1], "seed": [0, 1, 2], "q50": [0.0, 10.0, 40.0]})
    assert seed_gaps(rows=rows) == {"seed_0_vs_1_mw": 10.0, "all_pairs_mw": pytest.approx(80 / 3)}


def test_season_contrasts_leave_each_season_out() -> None:
    """M beats K1 by 10 MW in January and loses by 30 MW in July."""
    from datetime import date

    from e00780_report import season_contrasts

    wide = pl.DataFrame(
        {
            "local_date": [date(2025, 1, 5), date(2025, 7, 5)],
            "m": [90.0, 130.0],
            "k": [100.0, 100.0],
            "k1": [100.0, 100.0],
        }
    )
    table = season_contrasts(wide=wide)
    winter_only = table.filter((pl.col("season") == "winter") & (pl.col("scope") == "only"))
    no_winter = table.filter((pl.col("season") == "winter") & (pl.col("scope") == "leave out"))
    assert winter_only["m_minus_k1_mw"].item() == -10.0
    assert winter_only["C1_mw"].item() == pytest.approx(-8.0)
    assert no_winter["C3_mw"].item() == 30.0


def test_fine_tune_worse_counts_a_kept_epoch_above_the_entering_loss(tmp_path: Path) -> None:
    """One chain ends 0.1 above its entering loss and one 0.1 below: one of two is worse."""
    from e00780_report import fine_tune_worse

    paths = []
    for k, best in enumerate((0.6, 0.4)):
        path = tmp_path / f"{k}.json"
        steps = [{"step": "finetune", "best_val": best, "initial_val": 0.5}]
        path.write_text(json.dumps({"steps": steps}))
        paths.append(path)
    counts = fine_tune_worse(paths=paths)
    assert counts is not None
    assert (counts["chains"], counts["worse"]) == (2, 1)
    assert fine_tune_worse(paths=[]) is None


def test_gpu_hours_split_finished_and_killed_processes(tmp_path: Path, capsys: Any) -> None:
    """A finished hour and a half-hour killed by a signal: 1.50 GPU-process-hours in total."""
    from e00780_report import print_gpu_hours

    (tmp_path / "logs").mkdir()
    lines = [
        {"phase": "main", "seconds": 3600.0, "exit_code": 0},
        {"phase": "main", "seconds": 1800.0, "exit_code": -15},
    ]
    (tmp_path / "logs" / "time_log.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    print_gpu_hours(root=tmp_path)
    out = capsys.readouterr().out
    assert "Killed: 0.50 GPU-process-hours over 1 process\n" in out
    assert "Grand total: 1.50 GPU-process-hours over 2 processes" in out


def test_the_planned_level_is_bonferroni_across_three() -> None:
    """Three planned contrasts at 5% overall give 98.33% each."""
    from e00780_score import CONTRAST_LEVEL

    assert pytest.approx(100 - 5 / 3) == CONTRAST_LEVEL


def test_the_launcher_refuses_a_main_phase_without_an_advancing_screen(tmp_path: Path) -> None:
    """`main` needs `scores/screen.json` with `advance`; `ablation` needs a candidate arm."""
    from e00780_launch import refuse_phase

    assert "missing" in str(
        refuse_phase(settings=FRANCE_780, root=tmp_path, phase="main", ablation_arm=None)
    )
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": False}))
    assert "does not advance" in str(
        refuse_phase(settings=FRANCE_780, root=tmp_path, phase="main", ablation_arm=None)
    )
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": True}))
    assert refuse_phase(settings=FRANCE_780, root=tmp_path, phase="main", ablation_arm=None) is None
    assert refuse_phase(settings=FRANCE_780, root=tmp_path, phase="ablation", ablation_arm=None)
    assert "no finished chain" in str(
        refuse_phase(settings=FRANCE_780, root=tmp_path, phase="ablation", ablation_arm="m-t-min")
    )


def test_the_launcher_refuses_an_ablation_without_ms_chains(tmp_path: Path) -> None:
    """`ablation` needs an advancing screen and M's finished chains on every ablation month."""
    from e00779_gate import chain_dir
    from e00780_launch import refuse_phase

    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": True}))
    reason = refuse_phase(
        settings=FRANCE_780, root=tmp_path, phase="ablation", ablation_arm="m-t-mean"
    )
    assert "no finished chain" in str(reason)
    for month in FRANCE_780.base.ablation_months:
        for seed in FRANCE_780.seeds:
            folder = chain_dir(root=tmp_path, arm="m", month=month, seed=seed)
            folder.mkdir(parents=True)
            (folder / "done.json").write_text("{}")
    assert (
        refuse_phase(settings=FRANCE_780, root=tmp_path, phase="ablation", ablation_arm="m-t-mean")
        is None
    )
    (tmp_path / "scores" / "screen.json").write_text(json.dumps({"advance": False}))
    assert refuse_phase(
        settings=FRANCE_780, root=tmp_path, phase="ablation", ablation_arm="m-t-mean"
    )


def test_the_projection_scales_a_measured_chain_to_250_chains() -> None:
    """The projection divides each step's seconds by its epochs and multiplies by 250 chains."""
    from e00780_launch import projection, total_chains

    assert total_chains(settings=FRANCE_780) == 250
    steps = FRANCE_780.arm(name="m").steps
    summary = {
        "seconds": 400.0,
        "steps": [
            {"step": steps[0].name, "seconds": 200.0, "epochs": 10},
            {"step": steps[1].name, "seconds": 100.0, "epochs": 5},
        ],
        "peak_gpu_memory_gb": 2.0,
    }
    result = projection(settings=FRANCE_780, summary=summary)
    assert result[f"seconds_per_epoch_{steps[0].name}"] == 20.0
    assert result["chains"] == 250
    assert result["projected_hours"] == pytest.approx(400 / 3600 * 250)
    capped = 100 + 20 * steps[0].max_epochs + 20 * steps[1].max_epochs
    assert result["chain_hours_at_epoch_caps"] == pytest.approx(capped / 3600)


def test_the_chain_writes_a_failure_for_an_unknown_arm(tmp_path: Path, monkeypatch: Any) -> None:
    """An unknown `--arm` writes `failure.json` and exits with the failed-chain code."""
    pytest.importorskip("torch")
    import e00780_chain
    import e00780_gate
    from e00779_gate import failure_path

    monkeypatch.setattr(e00780_gate, "SCRATCH_DIR", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "e00780_chain.py",
            "--arm=nope",
            "--month=2025-07",
            "--seed=0",
            "--smoke",
            f"--smoke-dir={tmp_path}",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        e00780_chain.main()
    assert raised.value.code == EXIT_CHAIN_FAILED
    assert failure_path(root=tmp_path, arm="nope", month="2025-07", seed=0).exists()


def test_the_chain_refuses_an_epoch_cap_outside_a_smoke_run(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """`--max-epochs` without `--smoke` takes the phase-refused code."""
    pytest.importorskip("torch")
    import e00780_chain

    monkeypatch.setattr(
        sys,
        "argv",
        ["e00780_chain.py", "--arm=m", "--month=2025-07", "--seed=0", "--max-epochs=1"],
    )
    with pytest.raises(SystemExit) as raised:
        e00780_chain.main()
    assert raised.value.code == EXIT_PHASE_REFUSED


def test_the_smoke_phase_runs_every_screen_arm_and_passes_its_caps(tmp_path: Path) -> None:
    """The smoke phase plans m, q, k, p (and the ablation arm) and caps epochs and days."""
    from e00780_launch import chain_command, phase_jobs

    jobs = phase_jobs(settings=FRANCE_780, phase="smoke", ablation_arm="m-t-mean")
    assert [job.arm for job in jobs] == ["m", "q", "k", "p", "m-no-doy", "m-t-mean"]
    command = chain_command(
        job=Job(phase="screen", arm="m", month="2025-07", seed=0),
        device="cpu",
        memory_gb=3.5,
        smoke=True,
        smoke_dir=tmp_path,
        sealed=False,
        limit_days=30,
    )
    assert command[1].endswith("e00780_chain.py")
    assert "--smoke" in command
    assert "--max-epochs=1" in command
    assert "--limit-days=30" in command


# ---------------------------------------------------------------------------------------------
# The network and its training, on the synthetic world (torch only)
# ---------------------------------------------------------------------------------------------


def _source_and_samples(*, world: World, draw: HistoryDrawType = "recent") -> tuple[Any, ...]:
    """Return the torch source, the sample tensors, and the numpy history index of a world."""
    pytest.importorskip("torch")
    from e00780_train import SampleTensors, Source

    series, day = late_samples(world=world)
    ages = history_ages(settings=FRANCE_780, world=world, draw=draw, series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    mask = np.broadcast_to(world.token_exists[day], (len(day), N_COLUMNS)).copy()
    samples = Samples(
        series=series,
        day=day,
        weight=np.ones(len(day), dtype=np.float32),
        token_mask=mask,
        keys=pl.DataFrame(),
    )
    scale = TargetScale(
        series_ids=world.series_ids,
        mean_mw=np.array([50_000.0, 5_000.0]),
        std_mw=np.array([5_000.0, 500.0]),
    )
    standard = np.nan_to_num(world.datetime).astype(np.float32)
    arrays = StandardArrays(
        top_weather=np.nan_to_num(world.top).astype(np.float32),
        top_history=np.zeros((*world.top.shape[:3], 1), dtype=np.float32),
        top_mixer=np.zeros((*world.top.shape[:3], 2), dtype=np.float32),
        datetime=standard,
        own_weather=np.nan_to_num(world.own_weather).astype(np.float32),
        row1_weather=np.nan_to_num(world.row1_weather).astype(np.float32),
        target_z=(
            (world.target_mw - scale.mean_mw[:, None, None]) / scale.std_mw[:, None, None]
        ).astype(np.float32),
        imputed_tokens=0,
    )
    source = Source.of(world=world, arrays=arrays, scale=scale, device="cpu")
    tensors = SampleTensors.of(samples=samples, index=index, device="cpu")
    return source, tensors, index, scale, series, day


def test_the_torch_assembly_equals_the_numpy_history_inputs() -> None:
    """The batch the network reads holds the numpy history weather and the standardised demand."""
    torch = pytest.importorskip("torch")
    from e00780_train import assemble

    world = tiny_world()
    world.row1_weather[:] = np.nan_to_num(world.row1_weather) / 100.0  # Inside float16's range.
    world.own_weather[:] = np.nan_to_num(world.own_weather)
    source, tensors, index, scale, series, day = _source_and_samples(world=world)
    weather, demand = history_inputs(world=world, series=series, day=day, index=index)
    inputs, target, _ = assemble(source=source, samples=tensors, idx=torch.arange(len(series)))
    assert np.allclose(inputs.hist_weather.numpy(), weather, atol=2e-3)
    expected = (demand - scale.mean_mw[series][:, None, None]) / scale.std_mw[series][:, None, None]
    expected = np.where(index.visible, expected, 0.0)
    assert np.allclose(inputs.hist_power.numpy(), expected, atol=1e-4)
    assert np.array_equal(inputs.hist_visible.numpy(), index.visible)
    assert np.array_equal(inputs.row_exists.numpy(), index.row_exists)
    assert np.isnan(target.numpy()[:, EXTRA_COLUMN_INDEX]).all()


EXTRA_COLUMN_INDEX = N_COLUMNS - 1


def _model(switches: str) -> Any:
    torch = pytest.importorskip("torch")
    from e00780_model import FranceMsaNet, GridWidths

    torch.manual_seed(0)
    widths = GridWidths(weather=2, history=1, datetime=3, mixer=2, n_series=2)
    return FranceMsaNet(widths=widths, switches=switches)


def _perturbed_model(switches: str) -> Any:
    """Return a model with every parameter redrawn, so no layer is zero as at initialisation.

    At initialisation the attention output, the transition's last layer, and `w_k` are zero, so a
    test on an unperturbed model checks only the read-out.
    """
    torch = pytest.importorskip("torch")
    model = _model(switches)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.1)
    model.eval()
    return model


@pytest.mark.parametrize("switches", ["M", "K"])
def test_one_batch_forward_and_backward_per_switch(switches: str) -> None:
    """M and K run forward and backward with finite gradients; M records across-day attention."""
    torch = pytest.importorskip("torch")
    from e00780_model import per_token_nll
    from e00780_train import assemble

    world = tiny_world()
    source, tensors, *_ = _source_and_samples(world=world)
    model = _model(switches)
    inputs, target, _ = assemble(source=source, samples=tensors, idx=torch.arange(16))
    output = model(inputs, return_attention=True)
    assert output.out.shape == (16, N_COLUMNS, 9)
    assert output.alpha.shape == (16, N_HISTORY, N_COLUMNS)
    if switches == "M":
        assert output.attention is not None
        assert output.attention["across_0"].shape == (16, N_COLUMNS, 4, N_HISTORY + 1)
        sums = output.attention["across_0"].sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
    else:
        assert not output.attention
    ok = ~torch.isnan(target)
    loss = (per_token_nll(out=output.out, target=torch.nan_to_num(target)) * ok).sum() / ok.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)


@pytest.mark.parametrize("switches", ["M", "K"])
def test_the_forecast_does_not_read_demand_it_must_not_see(switches: str) -> None:
    """Changing the demand a sample may not see leaves that sample's forecast unchanged.

    Each sample is checked alone, because a token hidden from one sample (row 1 after the cutoff)
    is visible to a later sample (as its row 2). Changing a visible token does change the forecast,
    which shows the perturbed model reads the history.
    """
    torch = pytest.importorskip("torch")
    from e00780_train import assemble

    world = tiny_world()
    source, tensors, *_ = _source_and_samples(world=world)
    model = _perturbed_model(switches)
    clean = source.demand_mw.clone()
    for k in (0, 7, 30):
        idx = torch.tensor([k])
        source.demand_mw.copy_(clean)
        before = model(assemble(source=source, samples=tensors, idx=idx)[0]).out
        hidden = ~tensors.visible[k]
        d = tensors.hist_day[k][:, None].expand_as(hidden)
        c = torch.arange(N_COLUMNS)[None, :].expand_as(hidden)
        source.demand_mw[tensors.series[k], d[hidden], c[hidden]] = 1e9
        source.demand_mw[:, int(tensors.day[k]) :] = 1e9
        after = model(assemble(source=source, samples=tensors, idx=idx)[0]).out
        # A tolerance, not bit equality: a thread pool under load may reorder a sum's terms.
        assert torch.allclose(before, after, rtol=0, atol=1e-5)
        visible = tensors.visible[k].nonzero()[0]
        source.demand_mw[tensors.series[k], tensors.hist_day[k][visible[0]], visible[1]] += 1000.0
        changed = model(assemble(source=source, samples=tensors, idx=idx)[0]).out
        assert (after - changed).abs().max() > 1e-3


def test_one_training_step_runs_on_cpu() -> None:
    """One epoch of step 1 trains and keeps a finite held-out loss."""
    pytest.importorskip("torch")
    from e00780_train import train_step

    world = tiny_world()
    source, tensors, *_ = _source_and_samples(world=world)
    model = _model("M")
    result = train_step(
        model=model,
        step=STEP_ENS,
        source=source,
        train=tensors,
        val=tensors,
        seed=0,
        batch_samples=32,
        max_epochs=1,
    )
    assert result.epochs == 1
    assert np.isfinite(result.best_val)
    assert len(result.log) == 1


@pytest.mark.parametrize("switches", ["M", "K"])
def test_a_samples_forecast_does_not_depend_on_its_batch(switches: str) -> None:
    """A sample forecast in a batch equals the same sample forecast alone."""
    torch = pytest.importorskip("torch")
    from e00780_train import assemble

    world = tiny_world()
    source, tensors, *_ = _source_and_samples(world=world)
    model = _perturbed_model(switches)
    together = model(assemble(source=source, samples=tensors, idx=torch.arange(12))[0]).out
    for k in (0, 5, 11):
        alone = model(assemble(source=source, samples=tensors, idx=torch.tensor([k]))[0]).out
        assert torch.allclose(together[k], alone[0], atol=1e-5)


def test_only_the_allowed_gpu_processes_pass() -> None:
    """A process counts as busy unless its id is allowed, and a malformed line never passes."""
    from e00780_launch import unexpected_gpu_processes

    busy = ["123, python, 1748 MiB", "456, python, 900 MiB"]
    assert unexpected_gpu_processes(busy=busy, allowed=frozenset({123, 456})) == []
    assert unexpected_gpu_processes(busy=busy, allowed=frozenset({123})) == [busy[1]]
    assert unexpected_gpu_processes(busy=busy, allowed=frozenset()) == busy
    assert unexpected_gpu_processes(busy=["[N/A], x, 1 MiB"], allowed=frozenset({1})) == [
        "[N/A], x, 1 MiB"
    ]


def test_the_launcher_shares_the_gpu_only_with_allowed_pids(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An allowed process is logged and passes; any other process refuses with the busy code."""
    import argparse

    import e00780_launch

    monkeypatch.setattr(e00780_launch, "gpu_processes", lambda: ["123, python, 1748 MiB"])
    args = argparse.Namespace(
        workers=1, gpu_share_gb=16.0, device="cuda", allow_gpu_pid=[123], phase="measure"
    )
    e00780_launch.check_resources(settings=FRANCE_780, root=tmp_path, args=args)
    record = json.loads((tmp_path / "logs" / "gpu_sharing.jsonl").read_text().splitlines()[0])
    assert record["phase"] == "measure"
    assert record["shared_with"] == ["123, python, 1748 MiB"]
    args.allow_gpu_pid = [999]
    with pytest.raises(SystemExit) as refused:
        e00780_launch.check_resources(settings=FRANCE_780, root=tmp_path, args=args)
    assert refused.value.code == EXIT_GPU_BUSY
