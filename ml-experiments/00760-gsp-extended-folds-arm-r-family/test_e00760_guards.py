"""Tests of experiment 760's guards: attributes, markers, exit codes, leakage, and rules."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_ENVIRONMENT = {
    "NGED_S3_BUCKET_URL": "https://example.com",
    "NGED_S3_BUCKET_ACCESS_KEY": "dummy",
    "NGED_S3_BUCKET_SECRET": "dummy",
}


def load(*, name: str) -> ModuleType:
    """Import a script of this folder, of experiment 740, or of experiment 751 by path."""
    for key, value in SOURCE_ENVIRONMENT.items():
        os.environ.setdefault(key, value)
    folders = [HERE, *sorted(p for p in (REPO / "ml-experiments").glob("*/") if p != HERE)]
    for folder in folders:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    if name in sys.modules:
        return sys.modules[name]
    for folder in folders:
        if (folder / f"{name}.py").exists():
            spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
            assert spec is not None
            assert spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException as error:
                del sys.modules[name]  # a half-initialised module must not satisfy the next load
                if isinstance(error, StopIteration):  # a glob of the private data folder was empty
                    pytest.skip("needs the private data folder that DATA_PATH_INTERNAL names")
                raise
            return module
    raise FileNotFoundError(name)


# --- imported attributes ------------------------------------------------------------------------


def test_experiment_740_and_751_attributes_exist() -> None:
    """Every attribute of experiments 740 and 751 that this experiment's scripts use exists."""
    pytest.importorskip("torch")
    mine = load(name="e00760_common")
    wanted = {**mine.FROM_740, **mine.FROM_751}
    modules = {name: load(name=name) for name in wanted}
    assert mine.missing_attributes(modules=modules, wanted=wanted) == []


def test_every_attribute_used_from_experiments_740_and_751_is_listed() -> None:
    """`FROM_740` and `FROM_751` name every attribute this folder's scripts read from them."""
    mine = load(name="e00760_common")
    aliases = {
        "k740": "e00740_common", "f740": "e00740_fit", "b740": "e00740_baselines",
        "score740": "e00740_score", "k751": "e00751_common", "in751": "e00751_inputs",
    }  # fmt: skip
    used: dict[str, set[str]] = {name: set() for name in aliases.values()}
    sealed_or_stats: set[str] = set()
    for path in sorted(HERE.glob("e00760_*.py")):
        text = path.read_text()
        for alias, module in aliases.items():
            used[module] |= set(re.findall(rf"\b{alias}\.(\w+)", text))
        sealed_or_stats |= set(re.findall(r"\bs751\.(\w+)", text))
    listed = {**mine.FROM_740, **mine.FROM_751}
    unlisted = {m: sorted(a - set(listed[m])) for m, a in used.items() if a - set(listed[m])}
    assert unlisted == {}
    both = set(mine.FROM_751["e00751_score"]) | set(mine.FROM_751["e00751_stats"])
    assert sorted(sealed_or_stats - both) == []


def test_every_attribute_of_the_closure_modules_is_a_string_name() -> None:
    """`FROM_CLOSURE` is a table of module names and attribute names (checked at import time)."""
    mine = load(name="e00760_common")
    assert all(isinstance(a, str) for attrs in mine.FROM_CLOSURE.values() for a in attrs)
    assert mine.FROM_CLOSURE["e00669_common"][:4] == (
        "ROOT", "MONTHS", "FIRST_ORIGIN_DAY", "N_ORIGINS",
    )  # fmt: skip


# --- folds and constants ------------------------------------------------------------------------


def test_fold_sets_and_origin_count() -> None:
    """The folds are 25 months from 2024-11, split 20 and 5, and the ship fold follows them."""
    mine = load(name="e00760_common")
    assert mine.FOLDS[0] == "2024-11"
    assert mine.FOLDS[-1] == "2026-11"
    assert len(mine.FOLDS) == 25
    assert len(mine.DEV_FOLDS) == 20
    assert len(mine.SEALED_FOLDS) == 5
    assert mine.DEV_FOLDS[-1] == "2026-06"
    assert mine.SEALED_FOLDS[0] == "2026-07"
    assert mine.SHIP_FOLD == "2026-12"
    assert mine.ALL_FIT_MONTHS[-1] == mine.SHIP_FOLD
    assert sum(mine.fold_origin_count(month=m) for m in mine.FOLDS) == mine.N_ORIGINS
    assert set(mine.MONTH_SETS["gate"]) | set(mine.MONTH_SETS["rest"]) == set(mine.FOLDS)
    assert not set(mine.MONTH_SETS["gate"]) & set(mine.MONTH_SETS["rest"])


def test_development_and_sealed_windows_do_not_overlap() -> None:
    """Development rows end on 2026-07-01 and sealed rows begin there."""
    mine = load(name="e00760_common")
    score = load(name="e00760_score")
    assert datetime(2026, 7, 1, tzinfo=UTC) == mine.DEV_VALID_END
    assert score.DEVELOPMENT.folds == mine.DEV_FOLDS
    assert score.DEVELOPMENT.valid_end == mine.DEV_VALID_END
    sealed = load(name="e00760_sealed").SEALED
    assert sealed.folds == mine.SEALED_FOLDS
    assert sealed.valid_end == mine.SEALED_VALID_END
    assert not set(sealed.folds) & set(score.DEVELOPMENT.folds)


# --- review markers and exit codes --------------------------------------------------------------


def test_marker_refuses_changed_and_unrecorded_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker passes only for recorded scripts whose hashes still match."""
    mine = load(name="e00760_common")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    with pytest.raises(mine.k740.GateError, match="missing"):
        mine.require_marker(marker="code_review", script="e760/e00760_fit.py")
    hashes = mine.script_hashes()
    assert "e760/e00760_fit.py" in hashes
    assert "e760/e00760_sealed.py" in hashes
    assert "e760/e00760_data.py" in hashes
    assert any(key.startswith("e751/") for key in hashes)
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="code_review", script="e760/e00760_fit.py")
    with pytest.raises(mine.k740.GateError, match="not among"):
        mine.require_marker(marker="code_review", script="e760/e00760_absent.py")
    stale = dict(hashes, **{"e760/e00760_fit.py": "0" * 64})
    (tmp_path / "code_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(mine.k740.GateError, match="changed"):
        mine.require_marker(marker="code_review", script="e760/e00760_fit.py")


def test_run_guarded_exit_codes_and_failure_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate refusal exits 5, a failed gate 4, a missing control 6, any other failure 3."""
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))
    monkeypatch.setenv("E760_ROOT", str(tmp_path))
    mine = load(name="e00760_common")

    def raiser(error: Exception):  # noqa: ANN202
        def run() -> None:
            raise error

        return run

    guarded = mine.run_guarded
    assert guarded(phase="p", arm="R", main=lambda: None) == 0
    assert guarded(phase="p", arm="R", main=raiser(mine.k740.GateError("m"))) == 5
    assert guarded(phase="p", arm="R", main=raiser(mine.SealedRefusedError("s"))) == 5
    assert guarded(phase="p", arm="R", main=raiser(mine.GateFailedError("g"))) == 4
    assert guarded(phase="p", arm="R", main=raiser(mine.ControlMissingError("c"))) == 6
    assert guarded(phase="p", arm="R", main=raiser(RuntimeError("boom"))) == 3
    records = [json.loads(p.read_text()) for p in (tmp_path / "logs").glob("failure_*.json")]
    assert sorted(r["message"] for r in records) == ["boom", "c", "g"]
    assert all(r["traceback"] for r in records)


def test_chain_exit_codes_differ_from_the_launcher_codes() -> None:
    """The chain's codes are 3, 4, 5, and 6, none of them a launcher code (75 or 76)."""
    mine = load(name="e00760_common")
    assert sorted(mine.CHAIN_EXITS) == [3, 4, 5, 6]
    assert not set(mine.CHAIN_EXITS) & {75, 76}
    assert mine.GPU_LOW_MEMORY_EXIT == 76
    assert mine.GPU_BUSY_EXIT == 75
    assert mine.GPU_FREE_MIB == 4000
    launcher = (HERE / "gpu.sh").read_text()
    assert "-lt 4000" in launcher
    assert "exit 75" in launcher
    assert "exit 76" in launcher


def test_gpu_hours_sums_only_gpu_lines(tmp_path: Path) -> None:
    """The GPU budget counts the `gpu` lines of the phase log and nothing else."""
    mine = load(name="e00760_common")
    log = tmp_path / "phase_times.tsv"
    log.write_text(
        "a\tgpu\t2026-12-05T00:00:00+00:00\t2026-12-05T01:30:00+00:00\t0\n"
        "b\tcpu\t2026-12-05T00:00:00+00:00\t2026-12-05T05:00:00+00:00\t0\n"
    )
    assert mine.gpu_hours(log=log) == pytest.approx(1.5)
    assert mine.gpu_hours(log=tmp_path / "absent.tsv") == 0.0


def test_scripts_name_no_absolute_home_path() -> None:
    """No script or shell file of this folder names a path under the maintainer's home folder."""
    forbidden = "/ho" + "me/" + "jack"
    for path in [*HERE.glob("*.py"), *HERE.glob("*.sh")]:
        assert forbidden not in path.read_text(), path.name


def test_shell_scripts_parse_and_name_every_marker() -> None:
    """`gpu.sh` and `run_fits.sh` are valid bash, and the chain names every review marker."""
    import subprocess

    for name in ("gpu.sh", "run_fits.sh"):
        done = subprocess.run(["bash", "-n", str(HERE / name)], capture_output=True, check=False)
        assert done.returncode == 0, done.stderr
    chain = (HERE / "run_fits.sh").read_text()
    for marker in ("data_review", "code_review", "smoke_review", "fixed_code_review"):
        assert marker in chain
    assert ".claude/scratch/e760_smoke" in chain


# --- sealed scorer ------------------------------------------------------------------------------


def _git(*, known: set[str], development: bool = True):  # noqa: ANN202
    """Return a fake `git` that knows the commits of `known` (all ancestors of HEAD)."""

    def run(arguments: list[str]) -> tuple[int, str]:
        if arguments[0] == "cat-file":
            return (0 if arguments[2].split("^")[0] in known else 1), ""
        if arguments[0] == "merge-base":
            return 0, ""
        text = "development_verdict: supported\n" if development else "# Result\n"
        return 0, text

    return run


def test_sealed_scorer_refuses_without_a_matching_marker(tmp_path: Path) -> None:
    """The sealed block needs a marker with a real commit, a verdict line, and a matching hash."""
    import hashlib

    mine = load(name="e00760_common")
    verdict = tmp_path / "verdict.json"
    verdict.write_text('{"a": 1}')
    marker = tmp_path / "sealed_marker.json"
    git = _git(known={"abc"})

    def problems() -> list[str]:
        return mine.sealed_marker_problems(marker_path=marker, verdict_path=verdict, git=git)

    assert "missing" in problems()[0]
    marker.write_text("not json")
    assert "JSON" in problems()[0]
    digest = hashlib.sha256(verdict.read_bytes()).hexdigest()
    marker.write_text(json.dumps({"commit": "zzz", "verdict_sha256": digest}))
    assert any("does not exist" in p for p in problems())
    marker.write_text(json.dumps({"commit": "abc", "verdict_sha256": "0" * 64}))
    assert any("changed since" in p for p in problems())
    marker.write_text(json.dumps({"commit": "abc", "verdict_sha256": digest}))
    assert problems() == []
    git = _git(known={"abc"}, development=False)
    assert any("no development verdict" in p for p in problems())


def test_sealed_scorer_exits_5_without_the_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the review marker present but no sealed marker, the sealed scorer refuses (exit 5)."""
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))
    monkeypatch.setenv("E760_ROOT", str(tmp_path))
    mine = load(name="e00760_common")
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mine, "SEALED_MARKER", tmp_path / "reviews" / "sealed_marker.json")
    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews" / "fixed_code_review.json").write_text(
        json.dumps({"scripts": mine.script_hashes()})
    )
    sealed = load(name="e00760_sealed")
    code = mine.run_guarded(phase="sealed", arm="-", main=sealed.run)
    assert code == 5
    assert not (tmp_path / "scores" / "sealed").exists()


def test_sealed_scorer_refuses_a_second_scoring(tmp_path: Path) -> None:
    """A sealed block that has a `meta.json` is not scored again."""
    sealed = load(name="e00760_sealed")
    (tmp_path / "scores" / "sealed").mkdir(parents=True)
    (tmp_path / "scores" / "sealed" / "meta.json").write_text("{}")
    assert any("scored already" in p for p in sealed.refusals(root=tmp_path))


def test_development_scorer_cannot_name_the_sealed_window() -> None:
    """The development scorer's command line has no option that selects the sealed folds."""
    text = (HERE / "e00760_score.py").read_text()
    assert "SEALED_FOLDS" not in text
    assert "SEALED_VALID_END" not in text


# --- leakage ------------------------------------------------------------------------------------


def test_weather_inputs_are_never_issued_after_the_origin() -> None:
    """A run issued at 00:00 UTC is known at the 09:00 origin of its day, and never earlier."""
    mine = load(name="e00760_common")
    run = datetime(2026, 11, 5, tzinfo=UTC)
    origin = datetime(2026, 11, 5, 9, tzinfo=UTC)
    assert not mine.weather_leaks(run_init=run, origin=origin)
    assert mine.weather_leaks(run_init=datetime(2026, 11, 5, 12, tzinfo=UTC), origin=origin)
    assert mine.summary_origin_problems(run_date=run, origins=[origin]) == []
    assert mine.summary_origin_problems(
        run_date=run, origins=[datetime(2026, 11, 5, 3, tzinfo=UTC)]
    )  # a 03:00 origin is not the native 09:00 origin
    assert mine.summary_origin_problems(
        run_date=run, origins=[datetime(2026, 11, 4, 9, tzinfo=UTC)]
    )  # yesterday's origin is wrong for today's run


def test_stored_ens_summaries_hold_only_native_origins() -> None:
    """Every extended summary file on disk has origins at 09:00 UTC of its own day (if built)."""
    import polars as pl

    mine = load(name="e00760_common")
    folder = mine.INPUTS / "ens_summary_nodes"
    files = sorted(folder.glob("init=2026-1[12]-*.parquet")) if folder.exists() else []
    if not files:
        pytest.skip("the extended ENS summaries are not built on this machine")
    for path in files[:8]:
        run_date = datetime.fromisoformat(path.stem.removeprefix("init=")).replace(tzinfo=UTC)
        columns = pl.read_parquet_schema(path)
        origin_column = next(c for c in columns if "origin" in c or c == "power_fcst_init_time")
        origins = pl.read_parquet(path, columns=[origin_column])[origin_column].unique().to_list()
        origins = [o.replace(tzinfo=UTC) if o.tzinfo is None else o for o in origins]
        assert mine.summary_origin_problems(run_date=run_date, origins=origins) == []


# --- statistics and decision rules --------------------------------------------------------------


def test_counted_multiplier_and_t_quantile() -> None:
    """The counted z is the two-sided 98.75% normal quantile; the t quantile is wider."""
    mine = load(name="e00760_common")
    stats = load(name="e00760_stats")
    assert stats.z_counted() == pytest.approx(mine.Z_COUNTED, abs=1e-6)
    assert stats.t_quantile(blocks=20) > stats.z_counted()


def test_decision_rules_at_their_boundaries() -> None:
    """A bound equal to 0 is neither below nor above it, and RZ's margin is inclusive."""
    stats = load(name="e00760_stats")
    assert stats.verdict(c1={"upper": 0.0, "lower": -1.0}) == "inconclusive"
    assert stats.verdict(c1={"upper": -0.01, "lower": -1.0}) == "supported"
    assert stats.verdict(c1={"upper": 1.0, "lower": 0.01}) == "refuted"
    assert stats.rz_rule(c4={"upper": 0.12})
    assert not stats.rz_rule(c4={"upper": 0.1201})
    up = {"point": -0.1, "lower": -0.3, "upper": -0.01}
    flat = {"point": -0.1, "lower": -0.3, "upper": 0.2}
    worse = {"point": 0.2, "lower": 0.05, "upper": 0.4}
    assert stats.rg_rule(c2=up, c3=flat) == "recommended"
    assert stats.rg_rule(c2=flat, c3=flat) == "inconclusive"
    assert stats.rg_rule(c2=flat, c3=worse) == "pooling kept"
    held = stats.rl_ship(c1={"upper": -0.1}, rl27_point=0.01, sealed28_point=None)
    assert held["development_conditions"]
    assert held["ships"] is None
    vetoed = stats.rl_ship(c1={"upper": -0.1}, rl27_point=0.01, sealed28_point=0.02)
    assert vetoed["ships"] is False
    assert vetoed["sealed_veto"] is True
    assert not stats.rl_ship(c1={"upper": 0.0}, rl27_point=0.0, sealed28_point=-1.0)[
        "development_conditions"
    ]


def test_contrast_of_identical_arms_is_zero() -> None:
    """Two identical arms give a zero point estimate and a counted interval around zero."""
    import numpy as np

    stats = load(name="e00760_stats")
    s751 = load(name="e00751_stats")
    counts = np.full(6, 100.0)
    full = np.linspace(1.0, 2.0, 6) * counts
    leave = np.stack([full * (1 + 0.01 * s) for s in range(4)])
    arm = s751.ArmBlocks(
        months=[f"2026-0{i}" for i in range(1, 7)], counts=counts, full=full,
        leave_out=leave, single=leave, seeds=list(range(4)),
    )  # fmt: skip
    result = stats.contrast(a=arm, b=arm, seed_variance="paired", resamples=200)
    assert result["point"] == 0.0
    assert result["lower"] <= 0.0 <= result["upper"]
    with pytest.raises(ValueError, match="seed_variance"):
        stats.contrast(a=arm, b=arm, seed_variance="other", resamples=10)


def test_climatology_stop_and_audit() -> None:
    """The climatology stop lists series worse than the climatology; the audit lists folds."""
    stats = load(name="e00760_stats")
    assert stats.climatology_stop(
        arm_dev_crps={"28": 5.0, "27": 3.0}, clim_dev_crps={"28": 6.0, "27": 2.0}
    ) == ["27"]
    assert stats.audit_folds(arm_fold={"a": 4.0, "b": 2.5}, r_fold={"a": 1.0, "b": 1.0}) == ["a"]


def test_hidden_decision_uses_the_determinism_control() -> None:
    """A difference up to 1e-5 passes, one up to 1e-3 needs the control, a larger one fails."""
    pytest.importorskip("torch")
    fit = load(name="e00760_fit")
    assert fit.hidden_decision(difference=1e-6, repeat=None) == {
        "passed": True, "needs_determinism": False,
    }  # fmt: skip
    assert fit.hidden_decision(difference=1e-4, repeat=None) == {
        "passed": False, "needs_determinism": True,
    }  # fmt: skip
    assert fit.hidden_decision(difference=1e-4, repeat=6e-5)["passed"]
    assert not fit.hidden_decision(difference=1e-4, repeat=4e-5)["passed"]
    assert fit.hidden_decision(difference=2e-3, repeat=1.0) == {
        "passed": False, "needs_determinism": False,
    }  # fmt: skip


# --- failure paths found by the code review ----------------------------------------------------


def _bash(script: str, *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run a bash snippet from the repository root with `env` added to the environment."""
    import subprocess

    return subprocess.run(
        ["bash", "-c", script], cwd=REPO, env={**os.environ, **env}, capture_output=True,
        text=True, check=False,
    )  # fmt: skip


def test_sourcing_env_twice_leaves_pythonpath_unchanged(tmp_path: Path) -> None:
    """The path-content guard of both scripts keeps PYTHONPATH one copy long (B1, N-M1)."""
    guard = (
        'case ":${PYTHONPATH:-}:" in '
        '*":$R/ml-experiments/00760-gsp-extended-folds-arm-r-family/:"*) ;; '
        "*) source ml-experiments/00524*/env.sh ;; esac"
    )
    for name in ("gpu.sh", "run_fits.sh"):
        text = (HERE / name).read_text()
        assert '*":$R/ml-experiments/00760-gsp-extended-folds-arm-r-family/:"*)' in text
    done = _bash(
        f'R="$PWD"; {guard}; a=${{#PYTHONPATH}}; {guard}; b=${{#PYTHONPATH}}; echo "$a $b"',
        env={"DATA_PATH_INTERNAL": str(tmp_path), "PYTHONPATH": ""},
    )
    first, second = done.stdout.split()
    assert first == second
    assert int(first) > 0


def test_launcher_refusal_survives_a_parent_that_sourced_env(tmp_path: Path) -> None:
    """With PYTHONPATH already set by the parent, `gpu.sh` reaches its marker check (exit 5)."""
    done = _bash(
        f'export DATA_PATH_INTERNAL="{tmp_path}"; source ml-experiments/00524*/env.sh; '
        f"bash {HERE}/gpu.sh no_such_marker cpu t e00760_gate.py",
        env={"E760_ROOT": str(tmp_path), "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONPATH": ""},
    )
    assert done.returncode == 5, done.stderr


def test_dry_run_lists_fold_steps_from_any_directory_and_shell(tmp_path: Path) -> None:
    """`run_fits.sh --dry-run P2` finds the folds from any directory and with PYTHONPATH empty."""
    done = subprocess.run(
        [str(HERE / "run_fits.sh"), "--dry-run", "P2"], cwd=tmp_path, capture_output=True,
        text=True, check=False,
        env={
            **os.environ,
            "PYTHONPATH": "",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", str(tmp_path)),
        },
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert sum(line.startswith("DRY") for line in done.stdout.splitlines()) > 30


def test_demand_frame_comes_from_the_summary_when_no_frame_exists(tmp_path: Path) -> None:
    """A test origin without a demand frame is checked against the run's own ENS summary (B2)."""
    import polars as pl

    pytest.importorskip("torch")
    fit = load(name="e00760_fit")
    mine = load(name="e00760_common")
    k740 = mine.k740
    run = datetime(2024, 11, 1, tzinfo=UTC)
    summaries = tmp_path / "summaries"
    summaries.mkdir()
    origin = datetime(2024, 11, 1, 9, tzinfo=UTC)
    pl.DataFrame({"power_fcst_init_time": [origin, origin]}).write_parquet(
        summaries / "init=2024-11-01.parquet"
    )
    path = fit.summary_demand_frame(run=run, summary_dir=summaries, folder=tmp_path / "frames")
    frame = pl.read_parquet(path)
    assert (frame["nwp_init_time"] <= frame["power_fcst_init_time"]).all()
    assert (frame["power_fcst_init_time"] == origin).all()
    with pytest.raises(k740.IsolationError, match="no demand frame"):
        fit.summary_demand_frame(
            run=datetime(2024, 11, 2, tzinfo=UTC), summary_dir=summaries, folder=tmp_path / "f"
        )
    pl.DataFrame({"power_fcst_init_time": [datetime(2024, 11, 3, 3, tzinfo=UTC)]}).write_parquet(
        summaries / "init=2024-11-03.parquet"
    )
    with pytest.raises(k740.IsolationError, match="not"):
        fit.summary_demand_frame(
            run=datetime(2024, 11, 3, tzinfo=UTC), summary_dir=summaries, folder=tmp_path / "f"
        )


def test_every_test_origin_has_a_valid_summary_when_inputs_are_built() -> None:
    """Every origin of every fit month has an ENS summary whose origin is 09:00 of the run day."""
    mine = load(name="e00760_common")
    folder = mine.INPUTS / "ens_summary_nodes"
    if not folder.exists():
        pytest.skip("the extended ENS summaries are not built on this machine")
    missing = [
        f"{month}-{day:02d}"
        for month in mine.ALL_FIT_MONTHS
        for day in range(
            1,
            (
                mine.N_SHIP_ORIGINS
                if month == mine.SHIP_FOLD
                else mine.fold_origin_count(month=month)
            )
            + 1,
        )
        if not (folder / f"init={month}-{day:02d}.parquet").exists()
    ]
    assert missing == []


def test_ship_fold_fit_points_raw_test_at_the_ship_matrices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """During the ship fold's `fit_arm`, `inputs/raw_test` links to `raw_ship` (B3)."""
    import argparse

    pytest.importorskip("torch")
    fit = load(name="e00760_fit")
    mine = load(name="e00760_common")
    monkeypatch.setenv("E00669_ROOT", str(tmp_path))
    monkeypatch.setenv("E760_ROOT", str(tmp_path))
    seen = {}

    class Fake:
        def fit_arm(self, **kwargs: object) -> None:
            seen[kwargs["months"][0]] = (tmp_path / "inputs" / "raw_test").readlink().name  # ty: ignore[not-subscriptable]

    args = argparse.Namespace(months=[mine.SHIP_FOLD, "2026-11"], seeds=[0], device="cpu")
    fit.fit_all(e=Fake(), args=args)
    assert seen == {"2026-12": "raw_ship", "2026-11": "raw_test"}
    assert (tmp_path / "inputs" / "raw_test").readlink().name == "raw_test"


def test_cams_exempt_origins_are_the_ship_days_only() -> None:
    """Only origins of 2026-12-02 to 04 may hold NaN CAMS; any other NaN is counted (B4)."""
    pytest.importorskip("torch")
    import polars as pl

    data = load(name="e00760_data")
    f437 = load(name="e00437_features")
    mine = load(name="e00760_common")

    def table(*, nan_day: int) -> pl.DataFrame:
        days = [datetime(2026, 12, d, 9, tzinfo=UTC) for d in (1, 2, 3, 4)]
        columns = {c: [1.0] * 4 for c in f437.BUNDLES["T"] + f437.BUNDLES["S"]}
        for c in mine.CAMS_COLUMNS:
            columns[c] = [float("nan") if d.day == nan_day else 1.0 for d in days]
        return pl.DataFrame({"origin_us": [int(d.timestamp() * 1e6) for d in days], **columns})

    assert not any(data.non_finite_counts(table=table(nan_day=3)).values())
    assert any(data.non_finite_counts(table=table(nan_day=1)).values())


def test_dropped_readings_are_counted_before_the_truth_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw half-hour missing from the cleaned truth is counted as dropped (M1)."""
    import polars as pl

    score = load(name="e00760_score")
    mine = load(name="e00760_common")
    monkeypatch.setattr(mine, "INPUTS", tmp_path)
    series = score.SERIES[0]
    times = [datetime(2025, 1, 1, h, tzinfo=UTC) for h in range(3)]
    pl.DataFrame(
        {"time_series_id": [series] * 3, "valid_time": times, "power": [1.0, 2.0, 3.0]}
    ).write_parquet(tmp_path / "observed.parquet")
    keys = pl.DataFrame({"time_series_id": [series] * 3, "valid_time": times})
    truth = keys.head(2).with_columns(observed=pl.lit(0.5))
    result = score.dropped_readings(window_keys=keys, truth=truth)
    assert result[str(series)] == 1


def test_rz_scale_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RZ's B1 scale must equal arm R's, array by array (M2)."""
    import argparse

    import numpy as np

    pytest.importorskip("torch")
    fit = load(name="e00760_fit")
    mine = load(name="e00760_common")
    monkeypatch.setenv("E760_ROOT", str(tmp_path))
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))
    args = argparse.Namespace(arm="RZ", group=None, months=["2025-03"], hidden=False, repeat=False)
    for arm, shift in (("R", 0.0), ("RZ", 0.0)):
        folder = tmp_path / f"arm_{arm}" / "work" / mine.k740.GROUP / "stats" / "B1"
        folder.mkdir(parents=True)
        np.savez(folder / "2025-03.npz", mean=np.arange(3.0) + shift, std=np.ones(3))
    assert fit.check_rz_scale(args=args) == {"2025-03": True}
    np.savez(
        tmp_path / "arm_RZ" / "work" / mine.k740.GROUP / "stats" / "B1" / "2025-03.npz",
        mean=np.arange(3.0) + 1.0, std=np.ones(3),
    )  # fmt: skip
    with pytest.raises(mine.GateFailedError, match="differs"):
        fit.check_rz_scale(args=args)


def test_finite_cams_recorder_raises_outside_the_ship_fold() -> None:
    """A NaN raw CAMS value stops a real fit, except in pre-training and the ship fold (M4)."""
    from types import SimpleNamespace

    import numpy as np

    pytest.importorskip("torch")
    fit = load(name="e00760_fit")
    mine = load(name="e00760_common")
    f740 = fit.f740
    names = ["a", *mine.CAMS_COLUMNS]
    ex = SimpleNamespace(scale=lambda *, raw: raw)
    fake = SimpleNamespace(
        EX=ex, cols569=SimpleNamespace(COLUMNS={"b1": names}), SPEC=SimpleNamespace(b1="b1")
    )
    fit.record_cams_finite(e=fake)
    raw = np.array([[1.0, np.nan, 2.0]])
    f740.STATE.update(stage="finetune", month="2025-03")
    with pytest.raises(mine.GateFailedError, match="not finite"):
        ex.scale(raw=raw)
    f740.STATE.update(stage="finetune", month=mine.SHIP_FOLD)
    ex.scale(raw=raw)
    f740.STATE.update(stage="pretrain", month="2025-03")
    ex.scale(raw=raw)
    assert fit.CAMS_FINITE["finetune"][mine.SHIP_FOLD] == [1, 2]


def test_report_reads_validation_tables_in_smoke_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The smoke report reads the `_val` tables the smoke scorer writes (B5)."""
    import polars as pl

    report = load(name="e00760_report")
    monkeypatch.setattr(report, "dev_dir", lambda: tmp_path)
    (tmp_path / "blocks").mkdir()
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "blocks" / "2025-03_val.parquet")
    assert report.read_folder(name="blocks", months=["2025-03"], suffix="_val").height == 1
    with pytest.raises(FileNotFoundError):
        report.read_folder(name="blocks", months=["2025-03"])


def test_smoke_chain_reads_the_ship_fold_on_test_rows_and_compares_hidden_on_test_rows(
    tmp_path: Path,
) -> None:
    """The smoke chain reads the ship fold on test rows and gives the hidden gate test rows (B5)."""
    import subprocess

    done = subprocess.run(
        [str(HERE / "run_fits.sh"), "--dry-run", "P1"], capture_output=True, text=True,
        check=False, env={
            **os.environ,
            "PYTHONPATH": "",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", str(tmp_path)),
        },
    )  # fmt: skip
    lines = [line for line in done.stdout.splitlines() if line.startswith("DRY")]
    ship = next(x for x in lines if "readout-R-ship-2026-12" in x)
    assert "--rows test" in ship
    names = [x.split()[4] for x in lines]
    assert names.index("readout-test-R-2025-03") < names.index("hidden-compare-R-2025-03")
    assert any("MEM_CAP" in (HERE / "run_fits.sh").read_text() for _ in [0])
    assert "repeat-pretrain-R-for-RL" in (HERE / "run_fits.sh").read_text()


def test_validation_rows_are_bounded_by_valid_time_and_origin() -> None:
    """Validation rows need valid time after cut-off minus 730 days and origin before cut-off."""
    import polars as pl

    score = load(name="e00760_score")
    cut = datetime(2025, 3, 1, tzinfo=UTC)
    low = cut - timedelta(days=730)
    keys = pl.DataFrame(
        {
            "power_fcst_init_time": [
                cut - timedelta(days=5),  # inside
                low - timedelta(days=3),  # origin before the lower bound, valid after it: inside
                cut,  # origin at the cut-off: outside
                cut + timedelta(days=1),  # an extension row: outside
            ],
            "valid_time": [
                cut - timedelta(days=4),
                low + timedelta(hours=10),
                cut + timedelta(days=1),
                cut + timedelta(days=2),
            ],
        }
    )
    assert score.origin_window_violations(keys=keys, month="2025-03", rows="validation") == 2
    old = keys.with_columns(
        valid_time=pl.lit(low - timedelta(days=1)).cast(keys["valid_time"].dtype)
    )
    assert score.origin_window_violations(keys=old, month="2025-03", rows="validation") == 4
    assert score.origin_window_violations(keys=keys, month="2025-03", rows="test") == 2


def test_flag_gate_holds_all_flags_and_names_the_subsets() -> None:
    """The flag gate is 882 and 10 in all, with 855 and 1 from 2024 and 856 and 2 from 2022-11."""
    pytest.importorskip("torch")
    data = load(name="e00760_data")
    k740 = load(name="e00740_common")
    assert data.FLAG_COUNTS == {k740.SERIES_28: 882, k740.SERIES_27: 10}
    assert {n: c for n, (_, c) in data.FLAG_SUBSETS.items()} == {
        "from_2024_01_01": {k740.SERIES_28: 855, k740.SERIES_27: 1},
        "from_2022_11_01": {k740.SERIES_28: 856, k740.SERIES_27: 2},
    }


def _truth_case(*, window_value: float, scored_value: float):  # noqa: ANN202
    """Return a synthetic truth with one training-window row and a scored frame for fold 2025-05."""
    import polars as pl

    score = load(name="e00760_score")
    series = score.k740.SERIES_28
    truth = pl.DataFrame(
        {
            "time_series_id": [series],
            "valid_time": [datetime(2025, 4, 1, tzinfo=UTC)],
            "observed": [window_value],
        }
    ).with_columns(pl.col("time_series_id").cast(pl.Int32))
    scored = pl.DataFrame({"time_series_id": [series] * 2, "observed": [scored_value] * 2})
    return score, truth, scored.with_columns(pl.col("time_series_id").cast(pl.Int32))


def test_series_28_sign_gate_allows_a_slightly_negative_fold() -> None:
    """A scored mean of -0.07 points passes; a flipped sign fails on the pooled mean."""
    mine = load(name="e00760_common")
    score, truth, scored = _truth_case(window_value=0.068, scored_value=-0.0744)
    record = score.truth_means(truth=truth, month="2025-05", scored=scored)
    assert record["series_28_scored_mean"] == pytest.approx(-0.0744)
    assert (
        score.pooled_truth_check(
            records={"a": record, "b": {**record, "series_28_scored_sum": 5.0}}
        )
        > 0
    )
    # A solar-heavy month at -12.7 points passes alone, but a pooled mean of -10 points fails.
    _, _, summer = _truth_case(window_value=0.068, scored_value=-0.127)
    low = score.truth_means(truth=truth, month="2025-05", scored=summer)
    with pytest.raises(mine.GateFailedError, match="pooled"):
        score.pooled_truth_check(
            records={"a": {**low, "series_28_scored_sum": -10.0, "series_28_scored_rows": 100}}
        )


def test_series_28_sign_gate_fails_on_a_flip_or_a_negative_training_window() -> None:
    """A fold mean below -20 points, or a non-positive training-window mean, fails."""
    mine = load(name="e00760_common")
    score, truth, scored = _truth_case(window_value=0.068, scored_value=-0.25)
    with pytest.raises(mine.GateFailedError, match="below"):
        score.truth_means(truth=truth, month="2025-05", scored=scored)
    score, truth, scored = _truth_case(window_value=-0.05, scored_value=0.1)
    with pytest.raises(mine.GateFailedError, match="training-window"):
        score.truth_means(truth=truth, month="2025-05", scored=scored)
