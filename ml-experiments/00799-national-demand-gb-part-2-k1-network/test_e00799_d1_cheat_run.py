# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of the cheat arms' runner that need `torch`; they skip where it is missing, as in CI."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

pytest.importorskip("torch")
import e00799_d1_chain
import e00799_d1_cheat as cheat
import e00799_d1_cheat_run as run
import e00799_gate
import e00799_world
from e00799_chain import _predict
from e00799_d1_cheat import file_hashes
from e00799_d1_settings import STEPS_PRETRAINED
from e00799_d1_step0 import step0_layout
from e00799_world import knot_count
from test_e00799_d1_cheat import cheat_inputs
from test_e00799_d1_step0 import SETTINGS, P, synthetic_ens, synthetic_step0_frame


def test_a_stored_chain_reloads_and_reproduces_its_forecasts_without_touching_its_files(
    tmp_path: Path,
) -> None:
    """Reloading `model_finetune.pt` and predicting on the same rows gives the stored forecasts."""
    month = "2021-03"
    full = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    ens = synthetic_ens(layout_columns=[*full.features])
    step0 = synthetic_step0_frame(ens=ens, layout_columns=[*full.features])
    fitted = e00799_d1_chain.fit_chain(
        settings=SETTINGS,
        arm=P,
        month=month,
        seed=0,
        device="cpu",
        ens=ens,
        step0=step0,
        max_epochs=1,
        limit_days=20,
        staging=tmp_path,
    )
    rows = e00799_world.test_rows(frame=ens, month=month)
    (stored,) = _predict(
        settings=SETTINGS,
        model=fitted.model,
        ens=ens,
        pieces=[("test", rows)],
        layout=fitted.layout,
        standardiser=fitted.standardiser,
        scale=fitted.scale,
        device="cpu",
        counts={},
    )
    scale = fitted.scale
    summary = {
        "standardiser": fitted.standardiser,
        "target_scale": {
            series: {"mean_mw": float(mean), "std_mw": float(std)}
            for series, mean, std in zip(scale.series_ids, scale.mean_mw, scale.std_mw, strict=True)
        },
        "n_knots": knot_count(settings=SETTINGS, month=month),
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert (tmp_path / "model_finetune.pt").exists()
    before = file_hashes(folder=tmp_path)
    model, layout, standardiser, target_scale = run.load_stored_model(
        settings=SETTINGS, arm=P, folder=tmp_path, device="cpu"
    )
    new = run.predict_cheat(
        settings=SETTINGS,
        month=month,
        model=model,
        layout=layout,
        standardiser=standardiser,
        scale=target_scale,
        rows=ens,
        device="cpu",
    )
    assert file_hashes(folder=tmp_path) == before
    keys = ["series_id", "time"]
    joined = stored.join(new, on=keys, suffix="_new")
    assert joined.height == stored.height == new.height
    for name in run.QUANTILE_COLUMNS:
        difference = (pl.col(name) - pl.col(f"{name}_new")).abs().max()
        assert joined.select(difference).item() < 1e-3


def test_option_a_refuses_a_fingerprint_without_a_passing_reproduction(tmp_path: Path) -> None:
    """No record, a failed record, and a passing record give a refusal, a refusal, and None."""
    assert "no reproduction record" in str(
        run.option_a_refusal(root=tmp_path, arm_name="k1", fingerprint="abc")
    )
    path = run.reproduction_path(root=tmp_path)
    path.parent.mkdir(parents=True)
    records = [
        {"arm": "k1", "fingerprint": "abc", "passed": True},
        {"arm": "k1", "fingerprint": "abc", "passed": False},
        {"arm": "k1-p", "fingerprint": "def", "passed": True},
    ]
    path.write_text(json.dumps(records))
    assert "failed their reproduction" in str(
        run.option_a_refusal(root=tmp_path, arm_name="k1", fingerprint="abc")
    )
    assert run.option_a_refusal(root=tmp_path, arm_name="k1-p", fingerprint="def") is None
    assert run.option_a_refusal(root=tmp_path, arm_name="k1-p", fingerprint="other") is not None


# --- The stage loop, option B, and the scorer -----------------------------------------------------

from e00799_gate import EXIT_CHAIN_FAILED, EXIT_GATE, EXIT_GPU_BUSY, EXIT_STOP_LINE


def fake_chain(calls: list[tuple[str, int]], *, fail: bool = False) -> Any:
    """Return a stand-in for a chain runner that records its call and writes `done.json`."""

    def chain(**kwargs: Any) -> None:
        calls.append((kwargs["month"], kwargs["seed"]))
        if fail:
            msg = "boom"
            raise RuntimeError(msg)
        folder = cheat.cheat_destination(
            root=kwargs["root"],
            option="b",
            arm=cheat.CHEAT_ARM_FOLDERS[("b", kwargs["arm_name"])],
            month=kwargs["month"],
            seed=kwargs["seed"],
        )
        folder.mkdir(parents=True)
        (folder / "done.json").write_text("{}")

    return chain


def stage(tmp_path: Path, **overrides: Any) -> int:
    """Run option B's K1 stage on the CPU against the temporary folder."""
    arguments: dict[str, Any] = {
        "settings": SETTINGS,
        "root": tmp_path,
        "option": "b",
        "arm_name": "k1",
        "device": "cpu",
        "allow": True,
        "limit_chains": None,
    }
    return run.run_stage(**{**arguments, **overrides})


def test_the_stage_logs_every_chain_and_stops_at_its_line_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each chain is logged under `cheat-b-k1`; logged hours persist; a limit stops the loop."""
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(run, "run_option_b_chain", fake_chain(calls))
    assert stage(tmp_path, limit_chains=2) == 0
    assert len(calls) == 2
    log = [
        json.loads(line) for line in (tmp_path / "logs" / "time_log.jsonl").read_text().splitlines()
    ]
    assert [entry["phase"] for entry in log] == ["cheat-b-k1", "cheat-b-k1"]
    assert [entry["exit_code"] for entry in log] == [0, 0]
    assert stage(tmp_path, limit_chains=1) == 0  # a restart skips the finished chains
    assert calls[2] != calls[0]
    for index in range(2):  # 1.5 CUDA hours already logged by a previous process
        cheat.log_cheat_chain(
            root=tmp_path,
            key="b-k1",
            arm="k1-cheat",
            month="2020-01",
            seed=index,
            device="cuda",
            start=datetime(2026, 12, 20),
            end=datetime(2026, 12, 20, 0, 45),
            exit_code=0,
        )
    before = len(calls)
    assert stage(tmp_path) == EXIT_STOP_LINE
    assert len(calls) == before


def test_the_stage_stops_after_three_failures_and_logs_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing chain is logged with exit code 1; the stage stops at the failure limit."""
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(run, "run_option_b_chain", fake_chain(calls, fail=True))
    assert stage(tmp_path) == EXIT_CHAIN_FAILED
    assert len(calls) == run.MAX_FAILED_CHAINS
    log = (tmp_path / "logs" / "time_log.jsonl").read_text().splitlines()
    assert [json.loads(line)["exit_code"] for line in log] == [1] * run.MAX_FAILED_CHAINS


def test_the_stage_refuses_a_busy_gpu_the_waiver_and_an_ungated_k1_p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three other GPU processes give exit 7; the waiver is required; K1-P needs the trigger."""
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(run, "run_option_b_chain", fake_chain(calls))
    monkeypatch.setattr(run, "gpu_processes", lambda: ["1", "2", "3"])
    assert stage(tmp_path, device="cuda") == EXIT_GPU_BUSY
    monkeypatch.setattr(run, "gpu_processes", lambda: ["1", "2"])
    assert run.gpu_refusal(device="cuda") is None
    assert stage(tmp_path, arm_name="k1-p") == EXIT_GATE
    assert not calls


def test_option_a_skips_a_chain_only_when_both_outputs_exist(tmp_path: Path) -> None:
    """A crash between the corrected and the uncorrected write leaves the chain unfinished."""
    args = {"root": tmp_path, "arm_name": "k1", "month": "2025-02", "seed": 0}
    assert not run.option_a_done(**args)
    corrected = cheat.cheat_destination(
        root=tmp_path, option="a", arm="k1", month="2025-02", seed=0
    )
    corrected.mkdir(parents=True)
    (corrected / "done.json").write_text("{}")
    assert not run.option_a_done(**args)
    uncorrected = cheat.cheat_destination(
        root=tmp_path, option="a", arm="k1-uncorrected", month="2025-02", seed=0
    )
    uncorrected.mkdir(parents=True)
    (uncorrected / "done.json").write_text("{}")
    assert run.option_a_done(**args)


def test_option_b_writes_a_chain_under_cheat_with_the_marks_and_leaves_chains_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_option_b_chain` fits on cheat rows and writes only under `cheat/b/`."""
    month = "2021-03"
    ens, weather, _, _ = cheat_inputs()
    monkeypatch.setattr(run, "normal_frame", lambda **_: ens)
    monkeypatch.setattr(run, "month_weather", lambda **_: weather)
    real = run.fit_chain

    def short(**kwargs: Any) -> Any:
        kwargs.update(max_epochs=1, limit_days=20)
        return real(**kwargs)

    monkeypatch.setattr(run, "fit_chain", short)
    with pytest.raises(PermissionError):
        run.run_option_b_chain(
            settings=SETTINGS,
            arm_name="k1",
            month=month,
            seed=0,
            root=tmp_path,
            device="cpu",
            allow_post_origin_weather=False,
        )
    run.run_option_b_chain(
        settings=SETTINGS,
        arm_name="k1",
        month=month,
        seed=0,
        root=tmp_path,
        device="cpu",
        allow_post_origin_weather=True,
    )
    folder = cheat.cheat_destination(root=tmp_path, option="b", arm="k1-cheat", month=month, seed=0)
    assert (folder / "done.json").exists()
    assert (folder / "predictions.parquet").exists()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["post_origin_weather_by_design"] is True
    assert cheat.data_root_of_destination(destination=folder) == tmp_path
    assert not (tmp_path / "chains").exists()
    assert not (tmp_path / "scores").exists()


def synthetic_losses(*, months: list[str], gains: dict[str, float]) -> pl.DataFrame:
    """Return national per-row losses for K1, NESO, and each system with a mean gain over K1."""
    rng = np.random.default_rng(3)
    frames = []
    for system, gain in {"k1": 0.0, "k1-p": 0.0, "neso": 60.0, **gains}.items():
        for index, month in enumerate(months):
            for seed in (0, 1, 2):
                errors = 200.0 - gain + rng.normal(0, 3, 6) + index
                frames.append(
                    pl.DataFrame(
                        {
                            "origin": "09utc",
                            "system": system,
                            "seed": seed,
                            "month": month,
                            "time": [datetime(2025, 1 + index, 1, hour) for hour in range(6)],
                            "local_date": datetime(2025, 1 + index, 1).date(),
                            "ae": errors,
                        }
                    )
                )
    return pl.concat(frames)


def test_score_cheat_writes_only_a_cheat_score_with_the_option_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Option B scoring writes `scores/cheat_b.json` and nothing else, with no verdict."""
    months = [f"2025-{number:02d}" for number in range(1, 7)]
    losses = synthetic_losses(months=months, gains={"k1-cheat": 40.0})
    reference = losses.filter(pl.col("system").is_in(["k1", "neso"]))
    monkeypatch.setattr(cheat, "gather", lambda **_: (reference, None))
    monkeypatch.setattr(
        cheat, "cheat_losses", lambda **_: losses.filter(pl.col("system") == "k1-cheat")
    )
    for month in months:
        for seed in SETTINGS.seeds:
            folder = cheat.cheat_destination(
                root=tmp_path, option="b", arm="k1-cheat", month=month, seed=seed
            )
            folder.mkdir(parents=True)
            (folder / "done.json").write_text("{}")
    payload = cheat.score_cheat(
        settings=SETTINGS, root=tmp_path, source=tmp_path, option="b", months=months
    )
    assert sorted(path.name for path in (tmp_path / "scores").iterdir()) == ["cheat_b.json"]
    assert "k1-cheat minus k1" in payload["contrasts"]
    assert payload["contrasts"]["k1-cheat minus k1"]["estimate"] < -30
    assert "approximate ceiling" in payload["wording"]["k1-cheat minus k1"]
    body = json.loads((tmp_path / "scores" / "cheat_b.json").read_text())
    assert body["exploratory"] is True
    assert "production_candidate" not in body
    assert cheat.option_b_k1p_allowed(root=tmp_path) is True


def test_option_a_stops_with_the_gate_code_without_a_passing_reproduction(tmp_path: Path) -> None:
    """A stored chain with no reproduction record stops option A with the gate exit code."""
    folder = e00799_gate.chain_dir(root=tmp_path, arm="k1", month="2020-01", seed=0)
    folder.mkdir(parents=True)
    (folder / "done.json").write_text(json.dumps({"fingerprint": "abc"}))
    month = SETTINGS.country.dev_months[0]
    stored = e00799_gate.chain_dir(root=tmp_path, arm="k1", month=month, seed=SETTINGS.seeds[0])
    stored.mkdir(parents=True)
    (stored / "done.json").write_text(json.dumps({"fingerprint": "abc"}))
    code = run.run_stage(
        settings=SETTINGS,
        root=tmp_path,
        option="a",
        arm_name="k1",
        device="cpu",
        allow=True,
        limit_chains=None,
    )
    assert code == EXIT_GATE
