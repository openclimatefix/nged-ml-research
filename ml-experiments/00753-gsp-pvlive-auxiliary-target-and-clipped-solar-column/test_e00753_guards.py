# ruff: noqa: E501, E402
"""Experiment 753: guard tests for the label embargo, the solar column, and the imported names.

The tests run on the CPU. A test that needs `torch` or experiment 397's network module skips where
either is absent (CI has neither). The tests read no stored forecast and fit nothing.
"""

import argparse
import ast
import importlib
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00753_columns as columns
import e00753_common as mine
import numpy as np
import polars as pl
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "common",
    "columns",
    "model",
    "fit",
    "grid",
    "gate",
    "score",
    "report",
    "checks",
    "figures",
    "run740",
)
TORCH_MODULES: Final[frozenset[str]] = frozenset({"model", "fit"})
"""The modules whose imports reach `torch` and experiment 397's network code."""


def test_label_embargo_and_missing_sentinel() -> None:
    """A row whose valid time is within 3 days of the refit has no label, and a NaN has none."""
    labels = np.full((2, 24 * 2 * 40), 0.5)
    labels[0, 10] = np.nan
    refit = columns.GRID_START.replace(day=20)
    day = 48
    inside = 19 * day - 1
    late = 17 * day + 1
    target_idx = np.array([10, 11, 5 * day, inside, late])
    primary = np.array([0, 0, 1, 0, 0])
    out = columns.row_labels(labels=labels, primary=primary, target_idx=target_idx, refit=refit)
    assert out[0] == np.float32(mine.LABEL_MISSING)
    assert out[1] == np.float32(0.5)
    assert out[2] == np.float32(0.5)
    assert out[3] == np.float32(mine.LABEL_MISSING)
    assert out[4] == np.float32(mine.LABEL_MISSING)
    assert mine.LABEL_MISSING < mine.LABEL_LIMIT < -1.0


def test_u_hand_values() -> None:
    """The column `u` is 0 at night, close to 0.95 on a clear June noon, and small under overcast."""
    night = columns.u_numpy(shortwave=np.array([0.0]), ghi_cs=np.array([0.0]), g_cs=np.array([1.1]))
    assert night[0] == 0.0
    clear = columns.u_numpy(
        shortwave=np.array([850.0]), ghi_cs=np.array([850.0]), g_cs=np.array([1.1])
    )
    assert clear[0] == pytest.approx(0.85 * 1.1)
    overcast = columns.u_numpy(
        shortwave=np.array([85.0]), ghi_cs=np.array([850.0]), g_cs=np.array([1.1])
    )
    assert overcast[0] == pytest.approx(0.085 * (1 + 0.1 * 0.1))
    negative = columns.u_numpy(
        shortwave=np.array([-5.0]), ghi_cs=np.array([100.0]), g_cs=np.array([1.0])
    )
    assert negative[0] == 0.0


def test_softmin_limits() -> None:
    """The soft minimum approaches the smaller input and is below both inputs."""
    k = np.array([0.8, 0.8, 0.8])
    u = np.array([0.1, 0.8, 1.5])
    out = columns.softmin_numpy(u=u, k=k)
    assert out[0] == pytest.approx(0.1, abs=1e-3)
    assert out[2] == pytest.approx(0.8, abs=1e-3)
    assert np.all(out <= np.minimum(u, k) + 1e-12)
    assert np.all(np.isfinite(out))


def test_grid_constants() -> None:
    """The grid covers a whole number of half-hours and the shift is the one the plan names."""
    assert columns.grid_length() == int((columns.GRID_END - columns.GRID_START) / columns.STEP) + 1
    assert columns.CHOSEN_SHIFT_MINUTES == 30
    assert datetime(2019, 9, 1, tzinfo=UTC) == columns.GRID_START


def test_scaled_load_factor() -> None:
    """The scaling maps a load factor of 0.1 to 0 and 0.3 to 1."""
    out = columns.scaled(value=np.array([0.1, 0.3]))
    assert out == pytest.approx(np.array([0.0, 1.0]))


@pytest.mark.parametrize("name", MODULES)
def test_imported_attributes_exist(name: str) -> None:
    """Every `module.attr` that a script takes from an `e00753_*` module exists in that module."""
    if name in TORCH_MODULES:
        pytest.importorskip("torch")
        pytest.importorskip("e00397_models")
    tree = ast.parse((FOLDER / f"e00753_{name}.py").read_text())
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("e00753_"):
                    aliases[alias.asname or alias.name] = alias.name
    missing = []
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


# --- the solar grid covers every test row --------------------------------------------------------


def last_test_valid_time() -> datetime:
    """Return a bound on the last valid time of the last fold's test rows (15 days past its month)."""
    year, month = (int(part) for part in mine.MONTHS[-1].split("-"))
    start = datetime(year + month // 12, month % 12 + 1, 1, tzinfo=UTC)
    return start + timedelta(days=15)


def test_solar_grid_covers_the_last_test_valid_time() -> None:
    """The solar grid ends after the last test row, which the label grid's end does not guarantee."""
    assert last_test_valid_time() <= columns.SOLAR_GRID_END
    assert columns.SOLAR_GRID_END >= columns.GRID_END + columns.SOLAR_GRID_MIN_MARGIN
    last_index = int((last_test_valid_time() - columns.GRID_START) / columns.STEP)
    assert last_index < columns.solar_grid_length()
    assert columns.solar_grid_length() > columns.grid_length()


def test_solar_columns_accept_the_last_test_valid_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """`solar_columns` returns rows at the last test valid time and raises beyond the grid."""
    length = columns.solar_grid_length()
    grid = {
        "ghi_cs": np.zeros((2, length), dtype=np.float32),
        "g_cs": np.ones((2, length), dtype=np.float32),
    }
    monkeypatch.setattr(columns, "_GRID_CACHE", grid)
    last = int((last_test_valid_time() - columns.GRID_START) / columns.STEP)
    out = columns.solar_columns(primary=np.array([0, 1]), target_idx=np.array([last, last]))
    assert out.shape == (2, 2)
    with pytest.raises(ValueError, match="outside the solar grid"):
        columns.solar_columns(primary=np.array([0]), target_idx=np.array([length]))


# --- the checks and figures read experiment 633's node summaries ---------------------------------


@pytest.mark.parametrize("name", ["checks", "figures"])
def test_checks_and_figures_do_not_read_experiment_397_primaries(name: str) -> None:
    """The checks and figures never take the summary folder or the Primary order of experiment 397."""
    text = (FOLDER / f"e00753_{name}.py").read_text()
    assert "prep.primaries" not in text
    assert "prep.SUMMARY_DIR" not in text
    assert "read_node_summary" in text


def test_node_summary_dir_is_experiment_633s_node_folder() -> None:
    """The folder is experiment 633's `inputs/ens_summary_nodes`, which arms X and S and C read."""
    try:
        k633 = importlib.import_module("e00633_common")
    except (
        ImportError,
        StopIteration,
    ):  # CI has no data folder, which experiment 633 globs at import
        pytest.skip("experiment 633's module needs the private data folder")
    assert columns.node_summary_dir() == k633.ROOT / "inputs" / "ens_summary_nodes"


def test_read_node_summary_asserts_series_and_origin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reader keeps one series' rows and refuses a file whose origin is not 09:00 on its day."""
    monkeypatch.setattr(columns, "node_summary_dir", lambda: tmp_path)
    day = datetime(2026, 6, 10, tzinfo=UTC)
    valid = [day.replace(hour=10), day.replace(hour=11)]

    def write(*, origin_hour: int) -> None:
        frame = pl.DataFrame(
            {
                "time_series_id": [28, 28, 27, 27],
                "power_fcst_init_time": [day.replace(hour=origin_hour)] * 4,
                "valid_time": valid + valid,
                "mean_shortwave": [1.0, 2.0, 3.0, 4.0],
            }
        )
        frame.write_parquet(tmp_path / "init=2026-06-10.parquet")

    write(origin_hour=9)
    assert columns.read_node_summary(run_day=day, series=27)["mean_shortwave"].to_list() == [
        3.0,
        4.0,
    ]
    with pytest.raises(ValueError, match="no rows of series"):
        columns.read_node_summary(run_day=day, series=3)
    write(origin_hour=12)
    with pytest.raises(ValueError, match="origin is not"):
        columns.read_node_summary(run_day=day, series=28)


# --- the gate error class and the exit code ------------------------------------------------------


def test_stale_marker_exits_with_the_marker_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A refusal raised inside the fit script's guard returns 5, as `gpu.sh` does for the marker."""
    k740 = importlib.import_module("e00740_common")
    if not issubclass(mine.GateError, k740.GateError):
        # The two experiment modules can be imported under different module objects, for example
        # when pytest collects the experiment folders; the behaviour test needs one shared class.
        pytest.skip("e00740_common was imported twice, so its GateError class is not shared")
    assert mine.MISSING_MARKER_EXIT == k740.MISSING_MARKER_EXIT == 5
    monkeypatch.setenv("E00740_ROOT", str(tmp_path))

    def refuse() -> None:
        msg = "review marker is stale"
        raise mine.GateError(msg)

    assert k740.run_guarded(phase="fit fit X", arm="X", main=refuse) == 5


# --- the PV_Live grid supply points --------------------------------------------------------------


def test_pvlive_names_are_asserted() -> None:
    """The label builder names the grid supply points it expects."""
    assert mine.PVLIVE_GSP_NAMES == ("BICF_1", "WALP_B")
    assert len(mine.PVLIVE_GSP_NAMES) == len(mine.PVLIVE_GSP_OF_PRIMARY)


# --- the networks (CPU, torch) -------------------------------------------------------------------


def torch_modules() -> tuple[Any, Any, Any, Any]:
    """Return `torch` and experiment 753's, 591's, and 574's network modules, or skip the test."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("e00397_models")
    return (
        torch,
        importlib.import_module("e00753_model"),
        importlib.import_module("e00591_model"),
        importlib.import_module("e00574_model"),
    )


N_BASE_B1: Final[int] = 5
N_ROWS: Final[int] = 6


def make_rows(*, torch: Any, mod: Any, extra: int) -> tuple[Any, Any]:
    """Return random rows of arm R's input width plus `extra` columns, and their primaries."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(N_ROWS, mod.TAU + 1 + N_BASE_B1, generator=generator)
    x[:, mod.TAU] = torch.rand(N_ROWS, generator=generator)
    x[:, 43] = torch.tensor([0, 1, 2, -1, 5, 6.0])
    x[:, 44] = torch.tensor([3, 4, 2, -1, 7, 8.0])
    if extra:
        x = torch.cat([x, torch.randn(N_ROWS, extra, generator=generator)], dim=1)
    primary = torch.tensor([0, 1, 0, 1, 0, 1])
    return x, primary


def build_pair(*, variant: str, stage: str) -> tuple[Any, Any, Any]:
    """Return experiment 669's `AuxLagMdn` and experiment 753's network, both with seed 0 and a table."""
    torch, net, aux, _ = torch_modules()
    table = torch.randn(2, 20, 28, generator=torch.Generator().manual_seed(2)).half()
    torch.manual_seed(0)
    reference = aux.AuxLagMdn(n_primaries=2, stage=stage, n_knots=4, n_b1=N_BASE_B1, kind="shared")
    torch.manual_seed(0)
    other = net.SolarAuxLagMdn(
        n_primaries=2,
        stage=stage,
        n_knots=4,
        base_n_b1=N_BASE_B1,
        variant=variant,
        sw_col=0,
        zero_solar=variant == "solar",
    )
    reference.table, other.table = table, table
    return torch, reference.eval(), other.eval()


@pytest.mark.parametrize("stage", ["pre", "ft"])
@pytest.mark.parametrize("variant", ["plain", "aux", "solar"])
def test_initial_weights_equal_arm_r(variant: str, stage: str) -> None:
    """Every key of experiment 669's `AuxLagMdn` is equal in arms X0 and S0, `weather.0.weight` included."""
    _, reference, other = build_pair(variant=variant, stage=stage)
    ours, theirs = other.state_dict(), reference.state_dict()
    assert set(theirs) <= set(ours)
    for key, value in theirs.items():
        if variant == "solar" and key == "weather.0.weight":
            continue
        assert (ours[key] == value).all(), (variant, key)
    if variant == "solar":
        wide, narrow = ours["weather.0.weight"], theirs["weather.0.weight"]
        assert wide.shape[1] == narrow.shape[1] + 2
        assert (wide[:, :-2] == narrow).all()
        assert (wide[:, -2:] == 0).all()
    assert {k for k in ours if k not in theirs} == {
        "plain": set(),
        "aux": {"aux_pv.0.weight", "aux_pv.0.bias", "aux_pv.2.weight", "aux_pv.2.bias"},
        "solar": {"r_g"},
    }[variant]


@pytest.mark.parametrize("stage", ["pre", "ft"])
@pytest.mark.parametrize("variant", ["plain", "aux", "solar"])
def test_forward_equals_arm_r_at_initialisation(variant: str, stage: str) -> None:
    """On the CPU in evaluation mode, X0's and S0's forward pass equals `AuxLagMdn`'s with the same weights.

    Arm S0's two extra input columns carry random values that the network must ignore.
    """
    torch, reference, other = build_pair(variant=variant, stage=stage)
    _, _, _, mod = torch_modules()
    x, primary = make_rows(torch=torch, mod=mod, extra=0)
    wide = torch.cat([x, torch.randn(len(x), 2)], dim=1) if variant == "solar" else x
    with torch.no_grad():
        expected = reference(x, primary)
        actual = other(wide, primary)
    assert torch.allclose(expected, actual, atol=1e-6, rtol=0.0)


def test_arm_s_with_solar_columns_changes_nothing_at_initialisation() -> None:
    """Arm S's new weights are zero, so its output equals arm R's whatever the solar columns hold."""
    torch, net, aux, mod = torch_modules()
    table = torch.randn(2, 20, 28, generator=torch.Generator().manual_seed(2)).half()
    torch.manual_seed(0)
    reference = aux.AuxLagMdn(n_primaries=2, stage="ft", n_knots=4, n_b1=N_BASE_B1, kind="shared")
    torch.manual_seed(0)
    arm_s = net.SolarAuxLagMdn(
        n_primaries=2,
        stage="ft",
        n_knots=4,
        base_n_b1=N_BASE_B1,
        variant="solar",
        sw_col=0,
        sw_mean=300.0,
        sw_std=200.0,
    )
    reference.table, arm_s.table = table, table
    x, primary = make_rows(torch=torch, mod=mod, extra=0)
    solar = torch.stack([torch.full((N_ROWS,), 600.0), torch.full((N_ROWS,), 1.2)], dim=1)
    with torch.no_grad():
        assert torch.allclose(
            reference.eval()(x, primary),
            arm_s.eval()(torch.cat([x, solar], dim=1), primary),
            atol=1e-6,
            rtol=0.0,
        )


def test_label_column_reaches_forward_only_inside_the_training_loop() -> None:
    """Arm X's network raises on a label column outside `labels_allowed()` and strips it inside."""
    torch, net, _, mod = torch_modules()
    _, _, other = build_pair(variant="aux", stage="pre")
    x, primary = make_rows(torch=torch, mod=mod, extra=1)
    x[:, -1] = 0.5
    x[1, -1] = mine.LABEL_MISSING
    with pytest.raises(ValueError, match="label column"):
        other(x, primary)
    with net.labels_allowed():
        other(x, primary)
    assert net.AUX["ok"].tolist() == [True, False, True, True, True, True]
    assert net.LABELS["allowed"] is False
    with pytest.raises(ValueError, match="label column"):
        other(x, primary)
    # Arms S and plain refuse an extra column at all.
    _, _, solar = build_pair(variant="solar", stage="pre")
    with pytest.raises(ValueError, match="input width"):
        solar(torch.cat([x, x[:, :2]], dim=1), primary)


def fake_experiment_574() -> Any:
    """Return a stand-in for experiment 574's module with the attributes `install_patches` uses."""
    fake = ModuleType("fake_e00574")
    fake.__dict__.update(
        N_B1=N_BASE_B1,
        COLUMNS=["mean_shortwave", "mean_longwave"],
        KNOTS=4,
        CTX={},
        pretrain_b1_columns=lambda *, month, pre: np.zeros(
            (len(pre.primary), N_BASE_B1), dtype=np.float32
        ),
        finetune_b1_columns=lambda *, month, primary, origin_idx, target_idx: np.zeros(
            (len(primary), N_BASE_B1), dtype=np.float32
        ),
        k=SimpleNamespace(build_month=lambda *, month, clean: None),
        c=SimpleNamespace(
            month_start=lambda *, month: datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
        ),
        new_model=None,
        train=None,
    )
    return fake


@pytest.mark.parametrize(
    "command", ["step2", "fit", "assemble", "readout", "origin-test", "u-origin-test", "testrows"]
)
def test_no_label_column_outside_pretraining(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """For arm X only the `pretrain-wt` command widens a matrix, and only the pre-training one."""
    pytest.importorskip("torch")
    pytest.importorskip("e00397_models")
    fit = importlib.import_module("e00753_fit")
    f740 = importlib.import_module("e00740_fit")
    monkeypatch.setattr(fit, "BASE", dict(fit.BASE))
    monkeypatch.setattr(f740, "CHECKS", {"months": {}})
    monkeypatch.setattr(
        columns, "pvlive_labels", lambda: np.zeros((2, columns.grid_length()), dtype=np.float32)
    )
    pre = SimpleNamespace(
        primary=np.zeros(4, dtype=np.int64), target_idx=np.array([10, 20, 30, 40])
    )
    kwargs = {
        "month": "2026-03",
        "primary": pre.primary,
        "origin_idx": pre.target_idx,
        "target_idx": pre.target_idx,
    }

    experiment = fake_experiment_574()
    original_pre, original_ft = experiment.pretrain_b1_columns, experiment.finetune_b1_columns
    fit.install_patches(e=experiment, args=argparse.Namespace(arm="X", command=command))
    assert experiment.N_B1 == N_BASE_B1
    assert experiment.pretrain_b1_columns is original_pre
    assert experiment.finetune_b1_columns is original_ft
    assert experiment.finetune_b1_columns(**kwargs).shape[1] == N_BASE_B1

    experiment = fake_experiment_574()
    original_ft = experiment.finetune_b1_columns
    fit.install_patches(e=experiment, args=argparse.Namespace(arm="X", command="pretrain-wt"))
    assert experiment.N_B1 == N_BASE_B1 + 1
    assert experiment.finetune_b1_columns is original_ft
    widened = experiment.pretrain_b1_columns(month="2026-03", pre=pre)
    assert widened.shape == (4, N_BASE_B1 + 1)
    assert (widened[:, -1] == 0.0).all()  # the stubbed labels, all known


def test_torch_load_factor_u_equals_the_numpy_reference() -> None:
    """The network's `u` equals `u_numpy` on random inputs, including night, overcast, and negative rows."""
    torch, net, _, _ = torch_modules()
    generator = np.random.default_rng(3)
    shortwave = np.concatenate([generator.uniform(-20.0, 1100.0, 500), [0.0, 5000.0]])
    ghi = np.concatenate([generator.uniform(0.0, 1000.0, 500), [0.0, 900.0]])
    gain = np.concatenate([generator.uniform(0.4, 2.4, 500), [1.1, 1.1]])
    mean, std = 310.0, 240.0
    expected = columns.u_numpy(shortwave=shortwave, ghi_cs=ghi, g_cs=gain)
    actual = net.load_factor_u(
        sw_standardised=torch.from_numpy((shortwave - mean) / std),
        ghi=torch.from_numpy(ghi),
        gain=torch.from_numpy(gain),
        sw_mean=mean,
        sw_std=std,
    ).numpy()
    assert np.allclose(actual, expected, atol=1e-9)


# --- the smoke mode of the scoring stages --------------------------------------------------------


def test_smoke_mode_reads_validation_forecasts_of_the_smoke_arms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """In smoke mode the control is the smoke arm R and every folder holds validation rows."""
    score = importlib.import_module("e00753_score")
    monkeypatch.setenv("E753_ROOT", str(tmp_path))
    monkeypatch.delenv(mine.SMOKE_ENV, raising=False)
    assert mine.active_months() == mine.MONTHS
    assert mine.active_seeds() == mine.SEEDS
    assert score.model_dir(model="C") == mine.E750_SEED_PREDS13
    assert score.model_dir(model="X") == mine.seed_dir(arm="X")
    assert score.active_baselines() == score.BASELINES
    monkeypatch.setenv(mine.SMOKE_ENV, "1")
    assert mine.active_months() == ("2026-03",)
    assert mine.active_seeds() == (0, 9)
    assert score.active_baselines() == ()
    for model in ("X", "S"):
        assert score.model_dir(model=model) == mine.seed_dir(arm=model, validation=True)
    control = score.model_dir(model="C")
    assert control == mine.seed_dir(arm="R", validation=True)
    assert control.parts[-2] == "seed_preds13_val"
    assert tmp_path.resolve() in control.parents
    assert mine.E750_NAME not in str(control)


def test_smoke_mode_refuses_the_experiments_own_data_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A smoke run without a scratch root, or on the data folder, raises."""
    monkeypatch.setenv(mine.SMOKE_ENV, "1")
    monkeypatch.delenv("E753_ROOT", raising=False)
    with pytest.raises(mine.GateError):
        mine.top_root()
    monkeypatch.setenv("E753_ROOT", str(mine.DATA_DIR))
    with pytest.raises(mine.GateError):
        mine.top_root()
    monkeypatch.setenv("E753_ROOT", str(tmp_path))
    assert mine.top_root() == tmp_path.resolve()


def test_smoke_mode_accepts_only_the_code_review_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Smoke mode needs `code_review.json` to exist, ignores its hashes, and refuses later markers."""
    monkeypatch.setattr(mine, "REVIEWS_DIR", tmp_path)
    monkeypatch.setenv("E753_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv(mine.SMOKE_ENV, "1")
    with pytest.raises(mine.GateError, match="missing"):
        mine.require_marker(marker="code_review", script="e753/e00753_score.py")
    (tmp_path / "code_review.json").write_text('{"scripts": {"e753/e00753_score.py": "stale"}}')
    mine.require_marker(marker="code_review", script="e753/e00753_score.py")
    (tmp_path / "fixed_code_review.json").write_text('{"scripts": {}}')
    with pytest.raises(mine.GateError, match="smoke mode may use only"):
        mine.require_marker(marker="fixed_code_review", script="e753/e00753_score.py")
    monkeypatch.delenv(mine.SMOKE_ENV)
    with pytest.raises(mine.GateError, match="changed since the review"):
        mine.require_marker(marker="code_review", script="e753/e00753_score.py")


def test_smoke_figures_never_write_the_docs_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Smoke mode's figure folder is under the scratch root, and `--out` cannot name the docs."""
    figures = importlib.import_module("e00753_figures")
    monkeypatch.setenv("E753_ROOT", str(tmp_path))
    monkeypatch.setenv(mine.SMOKE_ENV, "1")
    monkeypatch.setattr(sys, "argv", ["e00753_figures.py"])
    args = figures.parse_args()
    assert args.out == tmp_path.resolve() / "figures"
    assert args.loss_fold == mine.SMOKE_MONTH
    assert args.winter_origin == figures.SMOKE_DATES["winter"]
    monkeypatch.setattr(sys, "argv", ["e00753_figures.py", "--out", str(figures.DOCS)])
    with pytest.raises(ValueError, match="docs folder"):
        figures.parse_args()
    monkeypatch.delenv(mine.SMOKE_ENV)
    monkeypatch.setattr(sys, "argv", ["e00753_figures.py"])
    assert figures.parse_args().out == figures.DOCS


def test_minute_of_day_does_not_overflow() -> None:
    """The report's minute of the day counts to 1,439 (an 8-bit hour times 60 would wrap)."""
    report = importlib.import_module("e00753_report")
    frame = pl.DataFrame({"valid_time": [datetime(2026, 3, 1, 12, 30, tzinfo=UTC)]})
    assert frame.select(m=report.minute_of_day())["m"].to_list() == [750]
