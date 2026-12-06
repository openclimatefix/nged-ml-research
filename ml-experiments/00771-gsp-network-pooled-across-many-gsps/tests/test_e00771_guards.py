"""Guard tests of experiment 771: the half-hour shift, the B1 scale cut, the polygon rule, and the
stamps on stored outputs. Tests that need experiment 87's or 740's closure skip when it is not on
`PYTHONPATH` (CI); on the workstation `source ml-experiments/00524*/env.sh` puts it there."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e00771_common as k
import numpy as np
import polars as pl


def test_stamp_matches_only_under_the_code_that_wrote_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out.npz"
    output.write_bytes(b"x")
    assert not k.stamp_matches(path=output, group="inputs")
    k.write_stamp(path=output, group="inputs")
    assert k.stamp_matches(path=output, group="inputs")
    monkeypatch.setattr(k, "code_hash", lambda *, group: "other code")
    assert not k.stamp_matches(path=output, group="inputs")
    output.unlink()
    assert not k.stamp_matches(path=output, group="inputs")


def test_every_code_group_names_existing_scripts() -> None:
    for group, names in k.CODE_GROUPS.items():
        for name in names:
            assert (k.CODE_DIR / name).exists(), (group, name)


def test_the_polygon_rule_leaves_only_flagged_neighbours() -> None:
    if not k.ADMISSION_TABLE.exists():
        pytest.skip("no admission table on this machine")
    table = pl.read_parquet(k.ADMISSION_TABLE)
    several = table.filter(pl.col("admitted") & (pl.col("n_polygons") > 1))
    assert several.height == several.filter(pl.col("multi_polygon_neighbour")).height
    assert table.filter(pl.col("multi_polygon_neighbour") & ~pl.col("near_nged")).height == 0
    assert table.filter(pl.col("admitted"))["summary_rank"].null_count() == 0


def test_a_public_gsp_reading_moves_on_by_half_an_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common = pytest.importorskip("e00087_common")
    sites = pytest.importorskip("e00771_sites")
    start = pl.Series(["2024-01-01 00:00"]).str.to_datetime(time_zone="UTC")
    frame = pl.DataFrame({"gsp": ["X"], "time": start, "mw": [50.0]})
    path = tmp_path / "power.parquet"
    frame.write_parquet(path)
    monkeypatch.setattr(sites.k, "GSP_POWER", path)
    values = sites.gsp_power_on_grid(gsp="X", capacity_mw=100.0, common=common)
    index = int(np.flatnonzero(np.isfinite(values))[0])
    labelled = common.grid_times()[index]
    assert str(labelled)[:16].replace("T", " ") == "2024-01-01 00:30"
    assert values[index] == pytest.approx(0.5)


def test_the_b1_scale_ignores_rows_after_the_cut_off_minus_three_and_a_half_hours(
    tmp_path: Path,
) -> None:
    pytest.importorskip("e00740_common")
    fit = pytest.importorskip("e00771_fit")
    step, start, age = 1_800_000_000, 0, 7 * 1_800_000_000
    cut_us = 100 * step
    seen: dict[str, np.ndarray] = {}

    class Columns:
        def __init__(self, **_: object) -> None: ...

        def _raw_real(
            self, *, arm: str, primary: np.ndarray, origin_idx: np.ndarray, valid_idx: np.ndarray
        ) -> np.ndarray:
            seen["valid"] = valid_idx
            return np.ones((len(valid_idx), 2), dtype=np.float32)

    class Extras:
        mean = std = None

        def fit(self, *, raw: np.ndarray) -> None:
            self.mean, self.std = raw.mean(axis=0), raw.std(axis=0) + 1.0

    e = types.SimpleNamespace(
        stats_file=lambda *, month: tmp_path / f"{month}.npz",
        FOLDS={},
        fit_until=lambda *, month: 100,
        c562=types.SimpleNamespace(FoldColumns=Columns),
        c=types.SimpleNamespace(
            us=lambda *, t: cut_us,
            month_start=lambda *, month: None,
            CUTOFF_AGE_US=age,
            prep422=types.SimpleNamespace(GRID_START_US=start, STEP_US=step),
        ),
        EX=Extras(),
        finetune_b1_columns=lambda **_: "inner",
    )
    fit.install_b1_scale(e=e)
    target_idx = np.arange(80, 120)
    assert (
        e.finetune_b1_columns(
            month="2025-03", primary=np.zeros(40), origin_idx=target_idx, target_idx=target_idx
        )
        == "inner"
    )
    assert seen["valid"].max() * step <= cut_us - age
    with pytest.raises(fit.mine.GateFailedError):
        e.finetune_b1_columns(
            month="2025-04",
            primary=np.zeros(5),
            origin_idx=np.arange(110, 115),
            target_idx=np.arange(110, 115),
        )


def test_the_hidden_run_defaults_to_the_first_fold() -> None:
    pytest.importorskip("e00740_common")
    fit = pytest.importorskip("e00771_fit")
    args = fit.parse_args(argv=["fit", "--arm", "O2", "--hidden"])
    assert args.months == ["2024-11"]
    assert fit.parse_args(argv=["fit", "--arm", "O2", "--smoke"]).months == ["2025-03"]


def test_the_development_folds_end_before_the_sealed_block() -> None:
    control = pytest.importorskip("e00740_common") and pytest.importorskip("e00771_control")
    assert control.DEV_FOLDS[-1] == "2026-06"
    assert control.SEALED_FOLDS[0] == "2026-07"
    assert len(control.FOLDS) == 25
