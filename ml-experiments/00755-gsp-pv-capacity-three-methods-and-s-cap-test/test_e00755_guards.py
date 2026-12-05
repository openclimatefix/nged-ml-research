# ruff: noqa: E501, E402
"""Experiment 755: guard tests for the S-cap arms (CPU).

The tests run on the CPU and read no stored forecast and fit nothing. A test that needs `torch`
or experiment 397's network module skips where either is absent (CI has neither). They cover the
capacity-ratio column and its origin-time rule, the model's equality with experiment 753's arm S
when `r` is 1, the loader of the pre-trained state, the review markers and exit codes, the paired
jackknife, the verdict map, the scorer's per-model scores, the anonymisation scan, and the
imported names. The perturbation tests of the convex and probe knots are in
`test_e00755_capacity_guards.py`. The hand-off from `e00755_paths.py` to the fit and the scorer is
tested end to end from the writer's own output.
"""

import argparse
import ast
import importlib
import json
import re
import subprocess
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

import e00755_common as common
import e00755_paths as paths_module
import e00755_scap_common as mine
import numpy as np
import polars as pl
import pytest

FOLDER: Final[Path] = HERE
MODULES: Final[tuple[str, ...]] = (
    "scap_common",
    "model",
    "fit",
    "gate",
    "score",
    "report",
    "checks",
    "figures",
)
TORCH_MODULES: Final[frozenset[str]] = frozenset({"model", "fit", "checks", "figures"})
"""The modules whose imports reach `torch`, experiment 397's network code, or the plotting stack."""
REUSED_PREFIXES: Final[tuple[str, ...]] = ("e00753_", "e00740_", "e00755_")
N_BASE_B1: Final[int] = 5
N_ROWS: Final[int] = 6


def knot(*, year: int, month: int) -> datetime:
    """Return the first instant of a month, UTC."""
    return datetime(year, month, 1, tzinfo=UTC)


def write_path_table(
    *,
    target: Path,
    name: str,
    months: list[tuple[int, int]],
    values: list[float],
    lead_days: float,
    values_27: list[float] | None = None,
) -> None:
    """Write a path table with `e00755_paths.assemble_paths`, windows ending `lead_days` before each knot.

    Series 28 gets `values` and series 27 gets `values_27` (twice `values` if not given).
    """
    knots = [knot(year=y, month=m) for y, m in months]
    window_end = [k - timedelta(days=lead_days) for k in knots]

    def rows(*, series_values: list[float]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "knot": pl.Series(knots).cast(pl.Datetime("us", "UTC")),
                "value_mw": series_values,
                "window_start": pl.Series([w - timedelta(days=365) for w in window_end]).cast(
                    pl.Datetime("us", "UTC")
                ),
                "window_end": pl.Series(window_end).cast(pl.Datetime("us", "UTC")),
                "source_max_time": pl.Series(window_end).cast(pl.Datetime("us", "UTC")),
                "held_flat": [False] * len(knots),
            }
        )

    other = values_27 if values_27 is not None else [2 * v for v in values]
    table = paths_module.assemble_paths(
        per_path_by_series={
            28: {name: rows(series_values=values)},
            27: {name: rows(series_values=other)},
        }
    )
    common.write_parquet_atomic(frame=table, target=target)


def ratio_of(
    *, knots: np.ndarray, values: np.ndarray, origin_idx: np.ndarray, refit_us: int
) -> np.ndarray:
    """Return `ratio_column` of one path used for both primaries, with every row on primary 0."""
    return mine.ratio_column(
        paths=[(knots, values), (knots, values)],
        primary=np.zeros(len(origin_idx), dtype=np.int64),
        origin_idx=origin_idx,
        refit_us=refit_us,
    )


# --- imports, paths, and shell scripts -----------------------------------------------------------


@pytest.mark.parametrize("name", MODULES)
def test_imported_attributes_exist(name: str) -> None:
    """Every `module.attr` that a script takes from an `e00753_*`, `e00740_*`, or `e00755_*` module exists."""
    if name in TORCH_MODULES:
        pytest.importorskip("torch")
        pytest.importorskip("e00397_models")
    tree = ast.parse((FOLDER / f"e00755_{name}.py").read_text())
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(REUSED_PREFIXES):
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


@pytest.mark.parametrize("script", ["gpu.sh", "run_fits.sh", "run_score.sh"])
def test_shell_scripts_parse(script: str) -> None:
    """Each launcher script is valid bash."""
    result = subprocess.run(
        ["bash", "-n", str(FOLDER / script)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_launcher_exit_codes_are_distinct() -> None:
    """The busy-GPU and memory codes belong to the launcher; the fit's failure codes differ."""
    codes = {
        "failed": mine.FAILED_EXIT,
        "gate": mine.GATE_FAILED_EXIT,
        "marker": mine.MISSING_MARKER_EXIT,
        "hours": mine.GPU_HOURS_STOP_EXIT,
        "nan": mine.NAN_LOSS_EXIT,
    }
    assert len(set(codes.values())) == len(codes)
    assert {mine.GPU_BUSY_EXIT, mine.GPU_MEMORY_EXIT}.isdisjoint(codes.values())
    assert mine.GPU_HOURS_NOTE < mine.GPU_HOURS_STOP == 4.0
    launcher = (FOLDER / "gpu.sh").read_text()
    assert "exit 75" in launcher
    assert "78" in launcher


# --- the arms and the path table -----------------------------------------------------------------


def test_arms_and_paths_agree() -> None:
    """Every arm but S1 reads one path, and the contrast names follow the plan."""
    assert mine.ARMS == ("S1", "SP", "SV", "SL", "SQ")
    assert mine.PATH_OF_ARM["S1"] is None
    assert mine.ARM_OF_PATH == {
        "probe": "SP",
        "convex": "SV",
        "pvlive": "SL",
        "pvlive_stale": "SQ",
    }
    assert mine.CONTRAST_OF_ARM == {"SP": "CP", "SV": "CV", "SL": "CL"}
    assert set(mine.LEAKAGE_MARGIN_HOURS) == set(mine.ARM_OF_PATH)


def test_path_knot_windows_end_before_the_knot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A knot's data window ends at least the path's margin before the knot, and no reading is newer than the window."""
    table = tmp_path / "paths.parquet"
    monkeypatch.setattr(mine, "paths_file", lambda: table)
    months = [(2026, 1), (2026, 2)]
    write_path_table(target=table, name="convex", months=months, values=[100.0, 110.0], lead_days=7)
    assert mine.assert_path_origin_legal(name="convex")["knots"] == 4
    write_path_table(target=table, name="convex", months=months, values=[100.0, 110.0], lead_days=6)
    with pytest.raises(mine.k753.k740.IsolationError):
        mine.assert_path_origin_legal(name="convex")
    write_path_table(target=table, name="pvlive", months=months, values=[100.0, 110.0], lead_days=2)
    assert mine.assert_path_origin_legal(name="pvlive")["knots"] == 4
    write_path_table(target=table, name="pvlive", months=months, values=[100.0, 110.0], lead_days=1)
    with pytest.raises(mine.k753.k740.IsolationError):
        mine.assert_path_origin_legal(name="pvlive")
    write_path_table(target=table, name="pvlive", months=months, values=[100.0, 110.0], lead_days=2)
    pl.read_parquet(table).with_columns(
        source_max_time=pl.col("window_end") + pl.duration(hours=1)
    ).write_parquet(table)
    with pytest.raises(mine.k753.k740.IsolationError):
        mine.assert_path_origin_legal(name="pvlive")


def test_load_path_rejects_bad_values(tmp_path: Path) -> None:
    """A repeated knot, a missing path, and a non-positive capacity all raise."""
    table = tmp_path / "paths.parquet"
    write_path_table(
        target=table, name="probe", months=[(2026, 1), (2026, 2)], values=[10.0, 11.0], lead_days=7
    )
    knots, values = mine.load_path(name="probe", series=28, table=table)
    assert len(knots) == len(values) == 2
    with pytest.raises(ValueError, match="no rows"):
        mine.load_path(name="convex", series=28, table=table)
    write_path_table(
        target=table, name="probe", months=[(2026, 1), (2026, 2)], values=[10.0, 0.0], lead_days=7
    )
    with pytest.raises(ValueError, match="non-positive"):
        mine.load_path(name="probe", series=28, table=table)
    write_path_table(
        target=table, name="probe", months=[(2026, 1), (2026, 1)], values=[10.0, 11.0], lead_days=7
    )
    with pytest.raises(ValueError, match="repeats a knot"):
        mine.load_path(name="probe", series=28, table=table)


def origin_index(*, when: datetime) -> int:
    """Return the grid index of a time on experiment 607's half-hour grid."""
    return int((when.timestamp() * 1e6 - mine.GRID_START_US) // mine.STEP_US)


def test_ratio_uses_the_origin_month_knot_and_is_one_on_test_rows() -> None:
    """The knot used is the start of the origin's month, and r is exactly 1 for origins in the refit month."""
    knots = np.array([int(knot(year=2026, month=m).timestamp() * 1e6) for m in (1, 2, 3, 4)])
    values = np.array([100.0, 150.0, 200.0, 300.0])
    refit = int(knot(year=2026, month=4).timestamp() * 1e6)
    origins = [
        datetime(2026, 1, 31, 23, 30, tzinfo=UTC),
        datetime(2026, 2, 1, 0, 0, tzinfo=UTC),
        datetime(2026, 3, 20, 9, 0, tzinfo=UTC),
        datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        datetime(2026, 4, 28, 9, 0, tzinfo=UTC),
        datetime(2025, 12, 1, 9, 0, tzinfo=UTC),
    ]
    idx = np.array([origin_index(when=w) for w in origins])
    ratio = ratio_of(knots=knots, values=values, origin_idx=idx, refit_us=refit)
    assert ratio.dtype == np.float32
    expected = np.array([100, 150, 200, 300, 300, 100]) / 300.0
    assert ratio == pytest.approx(expected.astype(np.float32))
    assert ratio[3] == 1.0
    assert ratio[4] == 1.0
    # A later knot never reaches an earlier origin: moving a later knot's value changes nothing.
    changed = values.copy()
    changed[3] = 999.0
    again = ratio_of(knots=knots, values=changed, origin_idx=idx[:3], refit_us=int(knots[2]))
    base = ratio_of(knots=knots, values=values, origin_idx=idx[:3], refit_us=int(knots[2]))
    assert np.array_equal(again, base)


def test_flat_path_gives_ratio_one() -> None:
    """A constant path gives r = 1 on every row, which is arm S1's column."""
    knots = np.array([int(knot(year=2026, month=m).timestamp() * 1e6) for m in (1, 2)])
    values = np.array([200.0, 200.0])
    idx = np.array([origin_index(when=datetime(2026, 1, 15, tzinfo=UTC))])
    ratio = ratio_of(knots=knots, values=values, origin_idx=idx, refit_us=int(knots[1]))
    assert ratio.tolist() == [1.0]


def test_rows_before_the_first_knot_hold_its_value() -> None:
    """An origin before the first knot gets the first knot's capacity."""
    knots = np.array([int(knot(year=2026, month=m).timestamp() * 1e6) for m in (3, 4)])
    values = np.array([100.0, 200.0])
    idx = np.array([origin_index(when=datetime(2024, 1, 15, tzinfo=UTC))])
    ratio = ratio_of(knots=knots, values=values, origin_idx=idx, refit_us=int(knots[1]))
    assert ratio[0] == pytest.approx(0.5)


def import_fit_or_skip() -> ModuleType:
    """Return `e00755_fit`, or skip where `torch` or experiment 397's network module is absent."""
    pytest.importorskip("torch")
    pytest.importorskip("e00397_models")
    return importlib.import_module("e00755_fit")


def test_independent_recomputation_equals_the_ratio_column() -> None:
    """The r-origin test's loop recomputation and the vectorised column agree on varied origins."""
    fit = import_fit_or_skip()
    knots = np.array(
        [int(knot(year=y, month=m).timestamp() * 1e6) for y in (2025, 2026) for m in range(1, 13)]
    )
    values = np.linspace(100.0, 300.0, len(knots))
    rng = np.random.default_rng(0)
    idx = rng.integers(
        origin_index(when=datetime(2025, 1, 1, tzinfo=UTC)),
        origin_index(when=datetime(2026, 11, 1, tzinfo=UTC)),
        200,
    )
    refit = int(knot(year=2026, month=6).timestamp() * 1e6)
    fast = ratio_of(knots=knots, values=values, origin_idx=idx, refit_us=refit)
    slow = fit._independent_ratio(
        paths=[(knots, values), (knots, values)],
        primary=np.zeros(len(idx), dtype=np.int64),
        origin_idx=idx,
        refit_us=refit,
    )
    assert np.array_equal(fast, slow)


# --- the fit wrapper -----------------------------------------------------------------------------


def test_pretraining_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """`pretrain-wt` is not a command of the fit script, and the patch refuses every pre-training hook."""
    fit = import_fit_or_skip()
    assert "pretrain-wt" not in fit.COMMANDS
    assert "pretrain-wt" in fit.REFUSED_COMMANDS
    monkeypatch.setattr(sys, "argv", ["e00755_fit.py", "pretrain-wt", "--arm", "S1"])
    with pytest.raises(SystemExit):
        fit.parse_args()
    with pytest.raises(mine.k753.k740.IsolationError):
        fit.refuse_pretraining()


@pytest.mark.parametrize(
    ("command", "smoke", "arm", "expected"),
    [
        ("prepare", False, "SP", ("code_review",)),
        ("fit", True, "SP", ("code_review",)),
        ("fit", False, "S1", ("smoke_review",)),
        ("fit", False, "SQ", ("smoke_review", "paths_frozen", "second_review")),
        ("step2", False, "SL", ("smoke_review", "paths_frozen", "second_review")),
    ],
)
def test_required_markers(command: str, smoke: bool, arm: str, expected: tuple[str, ...]) -> None:
    """Each command needs the markers of its phase; no marker belongs to experiment 753."""
    fit = import_fit_or_skip()
    args = argparse.Namespace(command=command, smoke=smoke, arm=arm)
    assert fit.required_markers(args=args) == expected
    assert set(expected) <= set(mine.MARKERS)


def fake_experiment_574() -> Any:
    """Return a stand-in for experiment 574's module with the attributes the patches use."""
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
            (len(primary), N_BASE_B1 + 2), dtype=np.float32
        ),
        k=SimpleNamespace(build_month=lambda *, month, clean: None),
        c=SimpleNamespace(
            month_start=lambda *, month: datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC),
            us=lambda *, t: int(t.timestamp() * 1e6),
        ),
        new_model=None,
        train=lambda **_kwargs: (1, 0.5),
        pretrain_wt=None,
    )
    return fake


def stub_753_patches(monkeypatch: pytest.MonkeyPatch, fit: ModuleType) -> None:
    """Replace experiment 753's patch installer with one that sets what the ratio patch reads."""

    def stub(*, e: Any, args: argparse.Namespace) -> None:
        assert args.arm == "S"
        fit.f753.BASE.update(n_b1=int(e.N_B1), sw_col=0, arm="S")
        fit.f753.CTX753["sw_scale"] = (300.0, 200.0)

    monkeypatch.setattr(fit.f753, "install_patches", stub)
    monkeypatch.setattr(fit.f753, "BASE", dict(fit.f753.BASE))
    monkeypatch.setattr(fit.f753, "CTX753", {})


def test_ratio_patch_appends_r_as_the_last_b1_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The appended last column equals the path table's ratio, N_B1 is 3 wider, and pre-training is refused."""
    fit = import_fit_or_skip()
    table = tmp_path / "paths.parquet"
    write_path_table(
        target=table,
        name="convex",
        months=[(2026, 1), (2026, 2), (2026, 3)],
        values=[100.0, 150.0, 300.0],
        lead_days=7,
        values_27=[200.0, 200.0, 200.0],
    )
    monkeypatch.setattr(mine, "paths_file", lambda: table)
    monkeypatch.setenv(mine.SMOKE_ENV, "1")  # no paths_frozen.ok marker exists in this test
    stub_753_patches(monkeypatch, fit)
    monkeypatch.setattr(fit, "R_LOG", [])
    experiment = fake_experiment_574()
    fit.install_ratio_patch(e=experiment, args=argparse.Namespace(arm="SV", command="fit"))
    assert experiment.N_B1 == N_BASE_B1 + 3
    origins = np.array(
        [
            origin_index(when=datetime(2026, 1, 20, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 2, 10, 9, tzinfo=UTC)),
            origin_index(when=datetime(2026, 3, 5, 9, tzinfo=UTC)),
        ]
    )
    out = experiment.finetune_b1_columns(
        month="2026-03", primary=np.zeros(3, dtype=np.int64), origin_idx=origins, target_idx=origins
    )
    assert out.shape == (3, N_BASE_B1 + 3)
    assert out[:, -1].tolist() == pytest.approx([1 / 3, 0.5, 1.0])
    # Primary 1 (series 27) reads its own flat path, so r is 1 on its rows.
    both = experiment.finetune_b1_columns(
        month="2026-03", primary=np.array([0, 1, 1]), origin_idx=origins, target_idx=origins
    )
    assert both[:, -1].tolist() == pytest.approx([1 / 3, 1.0, 1.0])
    assert out[2, -1] == 1.0
    assert len(fit.R_LOG) == 2
    with pytest.raises(mine.k753.k740.IsolationError):
        experiment.pretrain_b1_columns(month="2026-03", pre=None)
    with pytest.raises(mine.k753.k740.IsolationError):
        experiment.pretrain_wt(device="cpu")
    # Arm S1 appends 1 on every row, whatever the origin.
    stub_753_patches(monkeypatch, fit)
    flat = fake_experiment_574()
    fit.install_ratio_patch(e=flat, args=argparse.Namespace(arm="S1", command="fit"))
    out = flat.finetune_b1_columns(
        month="2026-03", primary=np.zeros(3, dtype=np.int64), origin_idx=origins, target_idx=origins
    )
    assert (out[:, -1] == 1.0).all()


def test_nan_loss_stops_with_its_own_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit whose best loss is not finite, or whose epochs all failed, raises the NaN-loss error."""
    fit = import_fit_or_skip()
    stub_753_patches(monkeypatch, fit)
    experiment = fake_experiment_574()
    experiment.train = lambda **_kwargs: (3, float("nan"))
    fit.install_ratio_patch(e=experiment, args=argparse.Namespace(arm="S1", command="fit"))
    with pytest.raises(mine.NanLossError):
        experiment.train()
    experiment = fake_experiment_574()

    def failing(**_kwargs: Any) -> tuple[int, float]:
        raise AssertionError

    experiment.train = failing
    fit.install_ratio_patch(e=experiment, args=argparse.Namespace(arm="S1", command="fit"))
    with pytest.raises(mine.NanLossError):
        experiment.train()


# --- the network (CPU, torch) --------------------------------------------------------------------


def torch_modules() -> tuple[Any, Any, Any, Any, Any]:
    """Return `torch` and the network modules of experiments 755, 753, 591, and 574, or skip."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("e00397_models")
    return (
        torch,
        importlib.import_module("e00755_model"),
        importlib.import_module("e00753_model"),
        importlib.import_module("e00591_model"),
        importlib.import_module("e00574_model"),
    )


def make_rows(*, torch: Any, mod: Any, ratio: Any) -> tuple[Any, Any]:
    """Return random rows of arm S's width plus the ratio column, and their primaries.

    The last three columns are `GHI_cs`, `g_cs`, and `r`.
    """
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(N_ROWS, mod.TAU + 1 + N_BASE_B1, generator=generator)
    x[:, mod.TAU] = torch.rand(N_ROWS, generator=generator)
    x[:, 43] = torch.tensor([0, 1, 2, -1, 5, 6.0])
    x[:, 44] = torch.tensor([3, 4, 2, -1, 7, 8.0])
    ghi = torch.tensor([0.0, 300.0, 600.0, 800.0, 100.0, 50.0])
    gain = torch.tensor([1.0, 1.1, 1.2, 1.15, 1.0, 1.3])
    r = torch.full((N_ROWS,), float(ratio)) if not hasattr(ratio, "shape") else ratio
    x = torch.cat([x, torch.stack([ghi, gain], dim=1)], dim=1)
    return torch.cat([x, r[:, None]], dim=1), torch.tensor([0, 1, 0, 1, 0, 1])


def build_networks(*, trained: bool) -> tuple[Any, Any, Any]:
    """Return experiment 753's arm S network and this experiment's, built from one seed."""
    torch, ours, theirs, _, _ = torch_modules()
    table = torch.randn(2, 20, 28, generator=torch.Generator().manual_seed(2)).half()
    kwargs: dict[str, Any] = {
        "n_primaries": 2,
        "stage": "ft",
        "n_knots": 4,
        "base_n_b1": N_BASE_B1,
        "variant": "solar",
        "sw_col": 0,
        "sw_mean": 300.0,
        "sw_std": 200.0,
    }
    torch.manual_seed(0)
    arm_s = theirs.SolarAuxLagMdn(**kwargs)
    torch.manual_seed(0)
    capped = ours.CapSolarLagMdn(**kwargs)
    if trained:
        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for p in arm_s.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=generator))
        capped.load_state_dict(arm_s.state_dict(), strict=True)
    arm_s.table, capped.table = table, table
    return torch, arm_s.eval(), capped.eval()


@pytest.mark.parametrize("trained", [False, True])
def test_forward_with_r_one_equals_arm_s(trained: bool) -> None:
    """With r = 1 the S-cap network's forward pass equals arm S's on a fixed batch, weights equal."""
    torch, arm_s, capped = build_networks(trained=trained)
    _, _, _, _, mod = torch_modules()
    x, primary = make_rows(torch=torch, mod=mod, ratio=1.0)
    with torch.no_grad():
        expected = arm_s(x[:, :-1], primary)
        actual = capped(x, primary)
    assert torch.allclose(expected, actual, atol=1e-6, rtol=0.0)
    assert set(arm_s.state_dict()) == set(capped.state_dict())


def test_arm_s_state_loads_with_the_pretrained_loader_rules() -> None:
    """Arm S's pre-trained state (without `mixer_ft.*`) loads with only `mixer_ft.*` missing and no unexpected key."""
    _, arm_s, capped = build_networks(trained=True)
    raw = arm_s.state_dict()
    state = {a: v for a, v in raw.items() if not a.startswith("mixer_ft.")}
    outcome = capped.load_state_dict(state, strict=False)
    assert all(key.startswith("mixer_ft.") for key in outcome.missing_keys), outcome
    assert not outcome.unexpected_keys, outcome
    assert capped.n_inputs == arm_s.n_inputs + 1


def test_ratio_scales_both_solar_columns_after_the_clip() -> None:
    """R multiplies u and softmin(u, k_g) before the affine map, and the network width is checked."""
    torch, arm_s, capped = build_networks(trained=False)
    _, ours, theirs, _, mod = torch_modules()
    ratio = torch.tensor([1.0, 0.5, 2.0, 1.0, 0.8, 1.25])
    x, primary = make_rows(torch=torch, mod=mod, ratio=ratio)
    columns = capped.solar_inputs(x=x, primary=primary)
    plain = arm_s.solar_inputs(x=x[:, :-1], primary=primary)
    centre, width = 0.1, 0.2
    unscaled = plain * width + centre
    expected = (unscaled * ratio[:, None] - centre) / width
    assert torch.allclose(columns, expected, atol=1e-5)
    assert torch.allclose(columns[ratio == 1.0], plain[ratio == 1.0], atol=1e-6)
    with pytest.raises(ValueError, match="input width"):
        capped(x[:, :-1], primary)
    scaled_up = ours.scaled_columns(
        u=torch.tensor([0.5]), k=torch.tensor([0.8]), ratio=torch.tensor([2.0])
    )
    soft = theirs.softmin(u=torch.tensor([0.5]), k=torch.tensor([0.8]))
    assert scaled_up[0].item() == pytest.approx(((2.0 * soft - centre) / width).item())
    assert scaled_up[1].item() == pytest.approx((2.0 * 0.5 - centre) / width)


def test_only_the_solar_variant_takes_a_ratio() -> None:
    """The plain variant refuses the ratio column."""
    _, ours, _, _, _ = torch_modules()
    with pytest.raises(ValueError, match="solar variant"):
        ours.CapSolarLagMdn(
            n_primaries=2, stage="ft", n_knots=4, base_n_b1=N_BASE_B1, variant="plain"
        )


# --- markers, time log, and the paths marker -----------------------------------------------------


def test_marker_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing marker raises, a hashed marker compares scripts, and an edited script is refused."""
    monkeypatch.setattr(mine, "reviews_dir", lambda: tmp_path)
    with pytest.raises(mine.GateError, match="missing"):
        mine.require_marker(marker="code_review")
    (tmp_path / "code_review.ok").write_text("")
    assert mine.require_marker(marker="code_review", script="e00755_fit.py") == {}
    hashes = {"e00755_fit.py": mine.sha256_of(path=FOLDER / "e00755_fit.py")}
    (tmp_path / "second_review.ok").write_text(json.dumps({"scripts": hashes}))
    mine.require_marker(marker="second_review", script="e00755_fit.py")
    with pytest.raises(mine.GateError, match="not among"):
        mine.require_marker(marker="second_review", script="e00755_gate.py")
    (tmp_path / "second_review.ok").write_text(json.dumps({"scripts": {"e00755_fit.py": "0" * 64}}))
    with pytest.raises(mine.GateError, match="changed"):
        mine.require_marker(marker="second_review", script="e00755_fit.py")


def pooled_stats(
    *, spread: float = 1.2, placebo: float = 0.1
) -> dict[str, dict[str, dict[str, float]]]:
    """Return a pooled recovery table in which both calibrated methods pass the gate at both series."""
    stats = {"farm_spread": spread, "placebo_p95": placebo, "median_recovery": 1.0}
    return {m: {"28": dict(stats), "27": dict(stats)} for m in paths_module.CALIBRATED}


def write_handoff(*, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, convex_zero: bool) -> Path:
    """Run `e00755_paths.write_outputs` (the real writer) into a temporary folder and point `mine` at it."""
    reviews = tmp_path / "reviews"
    out_dir = tmp_path / "inputs"
    monkeypatch.setattr(common, "REVIEWS_DIR", reviews)
    monkeypatch.setattr(mine, "reviews_dir", lambda: reviews)
    monkeypatch.setattr(mine, "paths_file", lambda: out_dir / "paths.parquet")
    monkeypatch.delenv(mine.SMOKE_ENV, raising=False)
    knots = common.knot_times()
    n = len(knots)
    ends = [k - timedelta(days=7) for k in knots]
    pv_ends = [k - timedelta(hours=48) for k in knots]

    def rows(*, values: list[float], window_end: list[datetime]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "knot": knots,
                "value_mw": values,
                "window_start": [w - timedelta(days=365) for w in window_end],
                "window_end": window_end,
                "source_max_time": window_end,
                "held_flat": [False] * n,
            }
        )

    convex_28 = [0.0 if convex_zero and i == 5 else 100.0 + i for i in range(n)]
    per_series = {}
    for series, scale in ((28, 1.0), (27, 10.0)):
        pv = rows(values=[scale * (50.0 + i) for i in range(n)], window_end=pv_ends)
        per_series[series] = {
            "probe": rows(values=[scale * (100.0 + i) for i in range(n)], window_end=ends),
            "convex": rows(
                values=convex_28 if series == 28 else [scale * (100.0 + i) for i in range(n)],
                window_end=ends,
            ),
            "pvlive": pv,
            "pvlive_stale": paths_module.stale_rows(pv=pv, knots=knots),
        }
    pooled = pooled_stats()
    paths_module.write_outputs(
        paths=paths_module.assemble_paths(per_path_by_series=per_series),
        gate_result=paths_module.gate(pooled=pooled),
        div=paths_module.divisors(pooled=pooled),
        quarterly=False,
        out_dir=out_dir,
        smoke=False,
    )
    return out_dir / "paths.parquet"


def test_paths_handoff_from_writer_to_loader_ratio_and_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """paths.py's own output loads per series, gives each primary its own ratio, and the marker reads back."""
    table = write_handoff(tmp_path=tmp_path, monkeypatch=monkeypatch, convex_zero=False)
    assert pl.read_parquet(table).columns == list(mine.PATH_COLUMNS)
    entering, z = mine.entering_paths_and_z()
    assert entering == ("probe", "convex", "pvlive")
    assert z == pytest.approx(common.z_for(n_contrasts=3))
    assert mine.arms_to_run() == ["SP", "SV", "SL", "SQ"]
    for name in mine.PATH_OF_ARM.values():
        if name is not None:
            assert mine.assert_path_origin_legal(name=name)["knots"] > 0
    # Each primary reads its own series: the two series' paths differ.
    paths = mine.load_paths_by_primary(name="probe")
    assert paths[0][1][0] == pytest.approx(100.0)
    assert paths[1][1][0] == pytest.approx(1000.0)
    k0 = paths[0][0]
    values_28 = np.arange(len(k0), dtype=np.float64) + 100.0
    values_27 = 1000.0 * np.exp(np.linspace(0.0, 1.0, len(k0)))  # a different shape
    # Two rows with the same origin and refit but different primaries get different ratios.
    origin = origin_index(when=datetime(2024, 5, 20, 12, tzinfo=UTC))
    refit = int(knot(year=2026, month=3).timestamp() * 1e6)
    ratio = mine.ratio_column(
        paths=[(k0, values_28), (k0, values_27)],
        primary=np.array([0, 1]),
        origin_idx=np.array([origin, origin]),
        refit_us=refit,
    )
    on_28 = ratio_of(knots=k0, values=values_28, origin_idx=np.array([origin]), refit_us=refit)[0]
    on_27 = ratio_of(knots=k0, values=values_27, origin_idx=np.array([origin]), refit_us=refit)[0]
    assert ratio[0] == on_28
    assert ratio[1] == on_27
    assert ratio[0] != ratio[1]
    # The arms read the table the marker hashed, and only entering paths run.
    mine.assert_paths_frozen_match(arm="SP")
    mine.assert_paths_frozen_match(arm="S1")
    pl.read_parquet(table).with_columns(value_mw=pl.col("value_mw") * 2).write_parquet(table)
    with pytest.raises(mine.GateError, match="differs from the table"):
        mine.assert_paths_frozen_match(arm="SP")


def test_a_path_with_no_positive_capacity_leaves_the_entering_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A calibrated path with a zero knot does not enter, its reason is in gate.json, and SV refuses to run."""
    table = write_handoff(tmp_path=tmp_path, monkeypatch=monkeypatch, convex_zero=True)
    entering, _ = mine.entering_paths_and_z()
    assert entering == ("probe", "pvlive")
    assert mine.arms_to_run() == ["SP", "SL", "SQ"]
    gate_json = json.loads((table.parent / "gate.json").read_text())
    assert "positivity_failure" in gate_json["gate"]["convex"]
    with pytest.raises(mine.GateError, match="did not enter"):
        mine.assert_paths_frozen_match(arm="SV")
    mine.assert_paths_frozen_match(arm="SQ")


def test_smoke_paths_are_written_where_the_fit_reads_them() -> None:
    """The smoke table goes to `<smoke root>/inputs`, which is `inputs_dir()` when `E755_ROOT` is the smoke root."""
    source = (FOLDER / "e00755_paths.py").read_text()
    assert 'SMOKE_DIR / "inputs"' in source


def test_every_asof_window_ends_by_the_era5_record() -> None:
    """The knots that are fitted (before `FLAT_AFTER_KNOT`) have windows that end at or before the ERA5 end."""
    for knot_time in common.knot_times():
        if knot_time < common.FLAT_AFTER_KNOT:
            assert common.window_of_knot(knot=knot_time)[1] <= common.ERA5_END


def test_temperature_forward_fill_stops_after_a_few_hours() -> None:
    """A gap of up to `max_steps` takes the last value; a longer gap stays NaN."""
    from e00755_inputs import forward_fill

    values = np.array([5.0, np.nan, np.nan, np.nan, np.nan, 7.0])
    filled = forward_fill(values=values, max_steps=2)
    assert filled.tolist()[:3] == [5.0, 5.0, 5.0]
    assert np.isnan(filled[3])
    assert np.isnan(filled[4])
    assert filled[5] == 7.0


def test_r_origin_row_check_compares_each_rows_knot_window_with_its_origin() -> None:
    """The per-row check passes for a window ending a week before the origin month and fails for one ending later."""
    fit = import_fit_or_skip()
    knots = np.array([int(knot(year=2026, month=m).timestamp() * 1e6) for m in (1, 2)])
    early = np.array([k - 7 * 86_400 * 10**6 for k in knots])
    origin = np.array([origin_index(when=datetime(2026, 2, 10, tzinfo=UTC))] * 2)
    margin = 7 * 24 * 3_600_000_000
    primary = np.array([0, 1])
    fit._assert_knot_windows_end_early(
        window_ends=[(knots, early), (knots, early)],
        margin_us=margin,
        primary=primary,
        origin_idx=origin,
        label="ok",
    )
    late = np.array([k + 10 * 86_400 * 10**6 for k in knots])  # ends after the origin - margin
    with pytest.raises(mine.k753.k740.IsolationError):
        fit._assert_knot_windows_end_early(
            window_ends=[(knots, early), (knots, late)],
            margin_us=margin,
            primary=primary,
            origin_idx=origin,
            label="bad",
        )


def test_time_log_sums_gpu_hours(tmp_path: Path) -> None:
    """The time log's GPU-process-hours sum only the gpu rows."""
    start = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    mine.append_phase_time(
        arm="SP",
        phase="step2",
        device="gpu",
        start=start,
        end=start + timedelta(hours=1),
        code=0,
        folder=tmp_path,
    )
    mine.append_phase_time(
        arm="SP",
        phase="assemble",
        device="cpu",
        start=start,
        end=start + timedelta(hours=3),
        code=0,
        folder=tmp_path,
    )
    mine.append_phase_time(
        arm="SP",
        phase="fit",
        device="gpu",
        start=start,
        end=start + timedelta(minutes=30),
        code=0,
        folder=tmp_path,
    )
    assert mine.gpu_hours(log=tmp_path / "phase_times.tsv") == pytest.approx(1.5)
    assert mine.gpu_hours(log=tmp_path / "missing.tsv") == 0.0


def test_smoke_mode_refuses_the_experiments_own_data_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In smoke mode the root must be a scratch folder, never the data folder."""
    monkeypatch.setenv(mine.SMOKE_ENV, "1")
    monkeypatch.delenv(mine.ROOT_ENV, raising=False)
    with pytest.raises(mine.GateError):
        mine.top_root()
    monkeypatch.setenv(mine.ROOT_ENV, str(mine.DATA_DIR))
    with pytest.raises(mine.GateError):
        mine.top_root()


def test_selection_scope_ends_before_july_2026() -> None:
    """No selection block reaches the valid times of 2026-07-01 or later through its origin month."""
    assert mine.SELECTION_END == "2026-07-01"
    assert mine.SELECTION_MONTHS[0] == "2025-11"
    assert mine.SELECTION_MONTHS[-1] == "2026-06"
    assert len(mine.SELECTION_MONTHS) == 8
    assert pytest.approx(2.394, abs=1e-3) == mine.DEFAULT_Z


# --- the report ----------------------------------------------------------------------------------


def test_verdict_map_and_size_reading() -> None:
    """The pre-registered verdict map, the size reading, and the experiment verdict follow the rules."""
    pytest.importorskip("scipy")
    report = importlib.import_module("e00755_report")
    assert report.verdict(lower=-0.2, upper=-0.01, pairs_below=7) == "supported"
    assert report.verdict(lower=-0.2, upper=-0.01, pairs_below=6) == "inconclusive"
    assert report.verdict(lower=0.0, upper=0.1, pairs_below=0) == "refuted"
    assert report.size_prediction(lower=-0.2, upper=-0.05) == "met"
    assert report.size_prediction(lower=-0.04, upper=0.1) == "failed"
    assert report.size_prediction(lower=-0.1, upper=0.0) == "not shown"

    def contrast(*, verdict: str, size: str, lower: float = -0.1) -> dict[str, Any]:
        return {"verdict": verdict, "size_prediction": size, "lower": lower}

    cases = [
        ({"SP": contrast(verdict="supported", size="met")}, "supported"),
        (
            {
                "SP": contrast(verdict="supported", size="not shown"),
                "SL": contrast(verdict="supported", size="met"),
            },
            "small gain",
        ),
        ({"SV": contrast(verdict="supported", size="not shown")}, "small gain"),
        (
            {
                "SP": contrast(verdict="inconclusive", size="not shown"),
                "SL": contrast(verdict="supported", size="met"),
            },
            "partly supported",
        ),
        (
            {
                "SP": contrast(verdict="refuted", size="failed", lower=0.01),
                "SV": contrast(verdict="refuted", size="failed", lower=0.02),
            },
            "refuted",
        ),
        (
            {
                "SP": contrast(verdict="inconclusive", size="failed", lower=-0.04),
                "SV": contrast(verdict="inconclusive", size="failed", lower=-0.03),
            },
            "refuted",
        ),
        ({"SP": contrast(verdict="inconclusive", size="not shown")}, "inconclusive"),
    ]
    for contrasts, expected in cases:
        assert report.experiment_verdict(contrasts=contrasts)["verdict"] == expected, contrasts
    # The size must come from the supported path: CP supported without it, CV meets it unsupported.
    mixed = {
        "SP": contrast(verdict="supported", size="not shown"),
        "SV": contrast(verdict="inconclusive", size="met"),
    }
    assert report.experiment_verdict(contrasts=mixed)["verdict"] == "small gain"


def test_minimum_detectable_effect_is_1_35_half_widths_at_z_2_394() -> None:
    """The 80%-power minimum detectable effect is (z + 0.8416) / z times the half-width."""
    pytest.importorskip("scipy")
    report = importlib.import_module("e00755_report")
    parts = report.interval_parts(se_data=0.03, se_seed=0.04, z=2.394)
    assert parts["half_width"] == pytest.approx(2.394 * 0.05)
    assert parts["half_width_data"] == pytest.approx(2.394 * 0.03)
    assert parts["half_width_seed"] == pytest.approx(2.394 * 0.04)
    assert parts["minimum_detectable_effect"] / parts["half_width"] == pytest.approx(
        1.3516, abs=1e-3
    )


def test_paired_jackknife_is_narrower_than_the_unpaired_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeds shared by the arm and the control cancel in the paired jackknife but not in the unpaired sum."""
    pytest.importorskip("scipy")
    report = importlib.import_module("e00755_report")
    r753 = importlib.import_module("e00753_report")
    monkeypatch.setenv("E753_ROOT", str(tmp_path))
    monkeypatch.setenv(mine.ROOT_ENV, str(tmp_path))
    monkeypatch.delenv(mine.SMOKE_ENV, raising=False)
    (tmp_path / "scores" / "jack").mkdir(parents=True)
    noise = np.random.default_rng(3).normal(0, 0.05, 10)
    rows = []
    for month in ("2026-01", "2026-02"):
        for seed in range(10):
            for model, shift in (("C", 0.0), ("SP", -0.02)):
                rows.append(
                    {
                        "time_series_id": 28,
                        "month": month,
                        "model": model,
                        "del_seed": seed,
                        "primary_selection_sum": (1.0 + noise[seed] + shift) * 100,
                        "primary_selection_rows": 100,
                        "selection_sum": 0.0,
                        "selection_rows": 100,
                    }
                )
    pl.DataFrame(rows).write_parquet(tmp_path / "scores" / "jack" / "all.parquet")
    paired = report.contrast_jackknife(arm="SP", series=28)
    unpaired = (
        r753.jackknife(model="SP", series=28)["variance"]
        + r753.jackknife(model="C", series=28)["variance"]
    )
    assert paired["variance"] == pytest.approx(0.0, abs=1e-12)
    assert unpaired > 1e-4
    assert np.allclose(paired["thetas"], -0.02)


# --- the scorer ----------------------------------------------------------------------------------


def test_score_model_writes_seed_rows_average_and_jackknife() -> None:
    """One model's scores hold one table per seed plus the average, and a jackknife row per seed."""
    pytest.importorskip("scipy")
    score = importlib.import_module("e00755_score")
    s753 = importlib.import_module("e00753_score")
    n_rows, seeds = 96, (0, 1, 2)
    origin = datetime(2026, 3, 1, 12, tzinfo=UTC)
    valid = [origin + timedelta(minutes=30 * (i + 1)) for i in range(n_rows)]
    keys = pl.DataFrame(
        {
            "time_series_id": pl.Series([28] * n_rows, dtype=pl.Int32),
            "power_fcst_init_time": pl.Series([origin] * n_rows).cast(pl.Datetime("us", "UTC")),
            "valid_time": pl.Series(valid).cast(pl.Datetime("us", "UTC")),
        }
    )
    rng = np.random.default_rng(1)
    base = np.linspace(-0.2, 0.2, 13)
    stack = np.sort(base[None, None, :] + rng.normal(0, 0.02, (3, n_rows, 13)), axis=2)
    observed = rng.normal(0, 0.1, n_rows)
    tables, jack, median = score.score_model(
        model="SP",
        stack=stack,
        seeds=seeds,
        keys=keys,
        observed=observed,
        series=28,
        month="2026-03",
    )
    assert [t["model"][0] for t in tables] == ["SP_seed_0", "SP_seed_1", "SP_seed_2", "SP_avg"]
    assert [j["del_seed"] for j in jack] == [0, 1, 2]
    assert all(j["model"] == "SP" for j in jack)
    average = np.sort(stack.mean(axis=0), axis=1)
    expected = s753.crps_of(q=average, y=observed)
    assert tables[-1]["crps13"].to_numpy() == pytest.approx(expected)
    assert median == pytest.approx(average[:, 6] * 100)
    rest = np.sort(np.delete(stack, 1, axis=0).mean(axis=0), axis=1)
    lead = np.arange(1, n_rows + 1) * 30
    primary = (lead > 0) & (lead <= 5 * 1440)
    selection = np.array([v < s753.SELECTION_END_UTC for v in valid])
    assert jack[1]["primary_selection_sum"] == pytest.approx(
        s753.crps_of(q=rest, y=observed)[selection & primary].sum()
    )


def test_scorer_never_holds_two_models_at_once() -> None:
    """The scorer reads a model's seeds one at a time and frees the stack before the next model."""
    text = (FOLDER / "e00755_score.py").read_text()
    assert "del stack" in text
    assert "one model at a time" in text


# --- the series 28 sign guard and anonymisation --------------------------------------------------


def test_series_28_readings_are_the_repaired_ones() -> None:
    """Series 28's readings in experiment 753's arm S inputs have a positive mean (the sign repair of experiment 739)."""
    path = mine.E753_S_ROOT / "inputs" / "observed.parquet"
    if not path.exists():
        pytest.skip("experiment 753's data folder is absent")
    frame = pl.read_parquet(path, columns=["time_series_id", "power"])
    assert frame.filter(pl.col("time_series_id") == 28)["power"].mean() > 0  # ty: ignore[unsupported-operator]


FARM_PATTERNS: Final[tuple[str, ...]] = (
    r"\bfarms? [A-F]\b",
    r"\bfarms [A-F](,| and| to) ",
    r"farm_distance_band",
    r"farm[_ ]?(name|coordinate|latitude|longitude)",
)


def test_published_files_name_no_farm() -> None:
    """No page under docs, and no report of the data folder, names a farm, its label, or its place."""
    root = FOLDER.parents[1]
    pages = list((root / "docs" / "ml-experiments").glob("00755-*/*.md"))
    reports = [mine.DATA_DIR / "logs" / "report.txt"] if (mine.DATA_DIR / "logs").exists() else []
    for path in [*pages, *reports]:
        if not path.exists():
            continue
        text = path.read_text()
        for pattern in FARM_PATTERNS:
            assert not re.search(pattern, text), (path.name, pattern)


def test_series_of_primary_follows_the_grid_sites() -> None:
    """`SERIES_OF_PRIMARY` lists the series of 753's `GRID_SITES`, in order."""
    import e00753_columns as columns753  # ty: ignore[unresolved-import]

    assert [common.SITE_OF_SERIES[s] for s in mine.SERIES_OF_PRIMARY] == list(columns753.GRID_SITES)


def test_ratio_column_refuses_a_primary_outside_zero_and_one() -> None:
    """A row on primary 2 raises instead of leaving its ratio unset."""
    knots = np.array([0, 10**12], dtype=np.int64)
    values = np.array([1.0, 2.0])
    with pytest.raises(AssertionError, match="primary"):
        mine.ratio_column(
            paths=[(knots, values), (knots, values)],
            primary=np.array([0, 2]),
            origin_idx=np.array([1, 1]),
            refit_us=0,
        )


def test_smoke_chain_and_failure_exit_codes_are_wired() -> None:
    """The smoke chain needs only code_review, and every fit script exits 2 on an unknown mode."""
    capacity = (FOLDER / "run_capacity.sh").read_text()
    smoke_block = capacity.split("  smoke)")[1].split("  figures)")[0]
    assert "smoke_review" not in smoke_block
    assert "e00755_paths.py smoke-flat" in smoke_block
    fits = (FOLDER / "run_fits.sh").read_text()
    assert "source ml-experiments/00524*/env.sh" in fits
    assert "ARMS=(S1 SP SV SL SQ)" in fits
    for script in ("e00755_convex.py", "e00755_probe.py"):
        assert "sys.exit(2)" in (FOLDER / script).read_text()


def test_the_cadence_file_is_required() -> None:
    """`probe.py asof` and `paths.py build` do not fall back to monthly knots."""
    for script in ("e00755_probe.py", "e00755_paths.py"):
        source = (FOLDER / script).read_text()
        assert "probe_cadence.json" in source
        assert "is missing; run `e00755_probe.py smoke` first" in source
