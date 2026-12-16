"""Tests of the phase launcher (marker format and phase order), controls(), and fit_job."""

import dataclasses
import importlib.util
import json
import os
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import e00807_common as paths
import e00807_score as score
import numpy as np
import polars as pl
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "e00807_phases.sh"
GATE = HERE.parent / "gate_record.py"


def gate_hashes() -> dict[str, str]:
    """Return the per-file hashes that `gate_record.py` writes under the key `scripts`."""
    spec = importlib.util.spec_from_file_location("gate_record", GATE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.script_hashes(code_dir=HERE)


def write_marker(*, root: Path, name: str, scripts: dict[str, str]) -> None:
    """Write `review/<name>.json` in the format of `gate_record.py record`."""
    folder = root / "ml-experiments" / paths.SLUG / "review"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"scripts": scripts, "verdict": "x"}))


def run_phases(*, root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the launcher in dry mode (it prints each command and runs none)."""
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("E00807")},
        "DATA_PATH_INTERNAL": str(root),
        "E00807_PHASES_DRY": "1",
    }
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False
    )


def test_phase_refuses_without_marker(tmp_path: Path) -> None:
    """A gated phase exits 5 with no marker file."""
    done = run_phases(root=tmp_path, args=["score_dev"])
    assert done.returncode == 5, done.stderr


def test_marker_in_gate_record_format_is_accepted(tmp_path: Path) -> None:
    """Markers in `gate_record.py` format open the gate; a stale one does not."""
    hashes = gate_hashes()
    for name in ("fixed_code_review", "smoke_review"):
        write_marker(root=tmp_path, name=name, scripts=hashes)
    done = run_phases(root=tmp_path, args=["score_dev"])
    assert done.returncode == 0, done.stderr
    stale = {**hashes, "e00807_fit.py": "0" * 64}
    write_marker(root=tmp_path, name="smoke_review", scripts=stale)
    assert run_phases(root=tmp_path, args=["score_dev"]).returncode == 5


def test_a2_predict_needs_the_smoke_review(tmp_path: Path) -> None:
    """The A2 pass writes real outputs, so it needs both markers."""
    write_marker(root=tmp_path, name="fixed_code_review", scripts=gate_hashes())
    assert run_phases(root=tmp_path, args=["a2_predict"]).returncode == 5
    write_marker(root=tmp_path, name="smoke_review", scripts=gate_hashes())
    assert run_phases(root=tmp_path, args=["a2_predict"]).returncode == 0


def test_phase_order_puts_folder_checks_before_scoring(tmp_path: Path) -> None:
    """Fingerprints come first, each score is preceded by the folder verify, and verify is last."""
    for name in ("fixed_code_review", "smoke_review"):
        write_marker(root=tmp_path, name=name, scripts=gate_hashes())
    done = run_phases(root=tmp_path, args=[])
    assert done.returncode == 0, done.stderr
    order = [
        line.split()[2].rstrip(":") for line in done.stdout.splitlines() if line.startswith("== ")
    ]
    assert order[0] == "checks_cheap"
    assert order[1] == "fingerprints"
    assert order.index("folders_before_score_dev") < order.index("score_dev")
    assert order.index("folders_before_score_confirm") < order.index("score_confirm")
    assert order.index("score_dev") < order.index("score_confirm")
    assert order[-1] == "verify_folders"


def passing_checks() -> dict[str, dict[str, bool]]:
    """Return a `checks.json` in which every check controls() reads has passed."""
    keys = (
        "look_ahead",
        "environment",
        "folders_unchanged",
        "synthetic_known_answer",
        "synthetic_null",
        "positive_control",
        "q05_gradient",
        "verdict_mapping",
        "step_oracle",
        "parameter_counts",
        "median_control",
        "a2_known_answer",
    )
    return {k: {"passed": True} for k in keys}


def test_controls_read_the_folder_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """controls() needs the folder check, and a failed folder check invalidates."""
    path = tmp_path / "checks.json"
    monkeypatch.setattr(paths, "CHECKS_PATH", path)
    checks = passing_checks()
    path.write_text(json.dumps(checks))
    assert score.controls() == (True, False)
    del checks["folders_unchanged"]
    path.write_text(json.dumps(checks))
    assert score.controls() == (False, False)
    checks["folders_unchanged"] = {"passed": False}
    path.write_text(json.dumps(checks))
    assert score.controls() == (False, True)


def synthetic_calibration_rows() -> pl.DataFrame:
    """Return constructed R0 rows of one farm with the top quantiles above the cap."""
    rng = np.random.default_rng(0)
    records = []
    start = datetime(2025, 4, 1, tzinfo=UTC)
    for day in range(180):
        run = start + timedelta(days=day)
        for lead in (12.0, 12.5, 13.0, 13.5):
            time = run + timedelta(hours=lead)
            base = np.linspace(2.0, 11.0, len(paths.QUANTILES)) + rng.normal(0.0, 0.05)
            records.append(
                {
                    "time_series_id": 1,
                    "init_time": run,
                    "time": time,
                    "lead_hours": lead,
                    "month_start": date(run.year, run.month, 1),
                    "new_mw": 10.0,
                    "cap_mw": 10.0,
                    "mean_mw": float(base[6]),
                    "actual": float(rng.uniform(0.0, 1.0)),
                    "elevation_deg": 20.0 + float(rng.uniform(-5.0, 5.0)),
                    "ghi_sd": float(rng.uniform(0, 1)),
                    "temp_sd": float(rng.uniform(0, 1)),
                    "wind_sd": float(rng.uniform(0, 1)),
                    "pl_sd": float(rng.uniform(0, 1)),
                    "has_tcc": 0.0,
                    "tcc_mean": None,
                    "tcc_sd": None,
                    **dict(zip(paths.QUANTILES, (float(v) for v in base), strict=True)),
                }
            )
    return pl.DataFrame(records, infer_schema_length=None).with_columns(
        pl.col("time_series_id").cast(pl.Int8),
        pl.col("tcc_mean").cast(pl.Float64),
        pl.col("tcc_sd").cast(pl.Float64),
        r5=pl.col("elevation_deg") >= 5.0,
    )


def test_fit_job_caps_after_the_seed_mean() -> None:
    """The stored seed-mean table is sorted and capped at 1.025 new_mw."""
    pytest.importorskip("torch")
    import e00807_fit as fit

    frame = synthetic_calibration_rows()
    spec = dataclasses.replace(paths.ARMS["Cmed"], name="CmedUnitTest", seeds=2)
    fit.fit_job(frame=frame, spec=spec, month=date(2025, 9, 1), epochs=1, validation_month=None)
    table = pl.read_parquet(paths.arm_path(arm=spec.name, month=date(2025, 9, 1)))
    values = table.select(list(paths.QUANTILES)).to_numpy()
    cap = paths.CLIP_FACTOR * table["new_mw"].to_numpy()
    assert (values <= cap[:, None] + 1e-9).all()
    assert (np.diff(values, axis=1) >= -1e-9).all()
    assert values.max() > 0.99 * cap.min()  # the cap binds on the top quantiles
    assert table.height == frame.filter(pl.col("month_start") == date(2025, 9, 1)).height


def test_placebo_seeds_are_distinct_across_folds() -> None:
    """No two folds, seeds, and splits share a placebo seed."""
    pytest.importorskip("torch")
    import e00807_fit as fit

    seeds = [
        fit.placebo_seed(month=m, seed_index=i, split=split)
        for m in paths.FOLD_MONTHS
        for i in range(paths.DECIDING_SEEDS)
        for split in ("train", "stop", "test")
    ]
    assert len(seeds) == len(set(seeds))


def test_unknown_phase_exits_2(tmp_path: Path) -> None:
    """A misspelt phase name is rejected, not ignored."""
    assert run_phases(root=tmp_path, args=["score-dev"]).returncode == 2


def test_smoke_folder_must_be_under_scratch(tmp_path: Path) -> None:
    """The smoke folder is deleted, so a path outside .claude/scratch is refused."""
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("E00807")},
        "DATA_PATH_INTERNAL": str(tmp_path),
        "E00807_PHASES_DRY": "1",
        "E00807_SMOKE_DIR": str(tmp_path / "elsewhere"),
    }
    done = subprocess.run(
        ["bash", str(SCRIPT), "--smoke"], capture_output=True, text=True, env=env, check=False
    )
    assert done.returncode == 2, done.stderr


def test_fingerprints_are_not_overwritten(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`--mode write` refuses when the baseline exists, unless forced."""
    pytest.importorskip("torch")
    import e00807_checks as checks

    path = tmp_path / "fingerprints.json"
    path.write_text("{}")
    monkeypatch.setattr(paths, "FINGERPRINT_PATH", path)
    monkeypatch.setattr(paths, "folder_fingerprint", lambda *, folder: str(folder))
    with pytest.raises(RuntimeError, match="exists"):
        checks.check_folders(mode="write")
    checks.check_folders(mode="write", force=True)
    assert path.read_text() != "{}"
