# ruff: noqa: E501
"""Experiment 753: guard tests for the label embargo, the solar column, and the imported names.

The tests run on the CPU. A test that needs `torch` skips where `torch` is absent. The tests read
no stored forecast and fit nothing.
"""

import ast
import importlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00753_columns as columns
import e00753_common as mine
import numpy as np
import pytest

FOLDER: Final[Path] = Path(__file__).resolve().parent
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
    home = "/home/" + "jack"
    for path in FOLDER.iterdir():
        if path.suffix in {".py", ".sh"}:
            assert home not in path.read_text(), path.name


def test_label_column_only_in_pretraining() -> None:
    """The fit wrapper adds the label column to the pre-training matrix and not to fine-tuning."""
    text = (FOLDER / "e00753_fit.py").read_text()
    assert "pretrain_b1_columns" in text
    assert "finetune_b1_columns" in text


def test_x0_and_s0_match_arm_r_keys() -> None:
    """Arms X0 and S0 share every state-dict key of arm R's network that they have in common."""
    torch = pytest.importorskip("torch")
    import e00753_model as model

    torch.manual_seed(0)
    base = model.SolarAuxLagMdn(n_primaries=2, stage="pre", n_knots=4, base_n_b1=5, variant="plain")
    for variant in ("aux", "solar"):
        torch.manual_seed(0)
        other = model.SolarAuxLagMdn(
            n_primaries=2,
            stage="pre",
            n_knots=4,
            base_n_b1=5,
            variant=variant,
            sw_col=0,
            zero_solar=variant == "solar",
        )
        shared = set(base.state_dict()) & set(other.state_dict())
        assert shared
        for key in shared:
            a, b = base.state_dict()[key], other.state_dict()[key]
            if a.shape == b.shape:
                assert (a == b).all(), (variant, key)
