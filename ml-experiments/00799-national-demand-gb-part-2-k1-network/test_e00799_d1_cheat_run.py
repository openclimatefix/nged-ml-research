# ruff: noqa: E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of the cheat arms' runner that need `torch`; they skip where it is missing, as in CI."""

import json
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

pytest.importorskip("torch")
import e00799_d1_chain
import e00799_d1_cheat_run as run
import e00799_world
from e00799_chain import _predict
from e00799_d1_cheat import file_hashes
from e00799_d1_settings import STEPS_PRETRAINED
from e00799_d1_step0 import step0_layout
from e00799_world import knot_count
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
