# ruff: noqa: E501, E402, D103
"""Experiment 759: smoke tests of the chart functions on small synthetic frames (CPU, no stored data)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import numpy as np
import polars as pl
import pytest

pytest.importorskip(
    "torch"
)  # e00759_charts imports the 397 modules, which import torch; CI has none

import e00759_charts as ch
import e00759_stats as st


def test_banks_and_pattern_charts() -> None:
    banks: dict[str, Any] = {
        f"{arm} {reading}": [0.1, 0.2, 0.3]
        for arm in ch.ARMS
        for reading in ("temporary", "persistent day only", "persistent both")
    }
    banks["training pattern overlap"] = 1.0
    frame = ch.banks_frame(banks=banks)
    assert frame.height == 27
    assert set(frame["ideal"].to_list()) == {0.0, 1.0}
    ch.banks_chart(frame=frame).to_dict()
    record = {
        "lag_patterns_persistent": {"day only": 0.5, "week only": 0.1, "both": 0.4},
        "lag_patterns_temporary": {"day only": 0.2, "week only": 0.3, "both": 0.5},
    }
    ch.pattern_chart(frame=ch.pattern_frame(record=record), overlap=1.0).to_dict()


def test_refit_points_and_contrast_charts() -> None:
    refits = [
        "2024-11",
        "2024-12",
        "2025-01",
        "2025-03",
        "2025-11",
        "2026-02",
        "2026-04",
        "2026-06",
    ]
    inp = st.ContrastInput(
        totals=np.arange(8.0),
        counts=np.full(8, 2.0),
        jack=np.zeros((8, 3)),
        block_totals=[],
        block_counts=[],
    )
    frame = ch.refit_points(inputs={"L1 (P1 - P0, six)": inp}, refits=refits)
    assert frame["period"].to_list() == ["early refit"] * 4 + ["reused refit"] * 4
    assert frame["point"].to_list() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    ch.per_refit_chart(frame=frame, refits=refits).to_dict()
    result = {
        "point": -0.1,
        "lower": -0.2,
        "upper": 0.0,
        "lower_inflated": -0.3,
        "upper_inflated": 0.1,
    }
    verdict: dict[str, Any] = {
        "counted": {"L1": result, "L2": result, "L3": result},
        "per_primary": {
            "D1": {"point": -0.1, "lower": -0.3, "upper": 0.1},
            "D2": {"point": 0.2, "lower": 0.0, "upper": 0.4},
        },
    }
    ch.contrasts_chart(verdict=verdict).to_dict()
    ch.per_primary_chart(verdict=verdict).to_dict()


def make_info() -> Any:
    """Two Primaries, one origin at grid index 100, 14 days of half-hours."""
    n = 14 * 48
    lead = np.tile(np.arange(n) / 48.0, 2)
    return SimpleNamespace(
        primary=np.repeat([0, 1], n),
        oidx=np.full(2 * n, 100),
        lead_days=lead,
        vidx=100 + np.tile(np.arange(n), 2),
        y=np.sin(lead * 6.28),
    )


def test_forecast_charts_and_level_change() -> None:
    info = make_info()
    rng = np.random.default_rng(0)
    base = np.sort(rng.normal(size=(info.y.size, 11)), axis=1)
    served = {arm: base + i for i, arm in enumerate(ch.ARMS)}
    frame = ch.example_frame(info=info, served=served, primary=1, origin_idx=100)
    assert frame.height == 3 * 14 * 48
    assert frame["hours"].min() == 0.0
    ch.forecast_chart(frame=frame, label="D1", max_hours=24, horizon="day ahead").to_dict()
    ch.forecast_chart(frame=frame, label="D1", max_hours=336, horizon="14 days").to_dict()
    series = np.concatenate([np.zeros(400), np.full(400, 5.0)])
    idx, size = ch.largest_level_change(series=series, lo=0, hi=800)
    assert abs(idx - 400) <= 48
    assert size > 0
    assert ch.largest_level_change(series=np.full(800, np.nan), lo=0, hi=800)[0] == -1
    lc = ch.level_change_frame(
        info=info, served={"P0": served["P0"], "P1": served["P1"]}, primary=0, change_idx=300
    )
    assert set(lc["series"].to_list()) == {"P0", "P1", "reading"}
    ch.level_change_chart(frames={"D1": lc}).to_dict()


def test_loss_chart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_path(*, arm: str, stage: str, refit: str, seed: int) -> Path:
        path = tmp_path / f"{arm}_{stage}_{refit}_{seed}.json"
        records = [
            {"epoch": e, "train_loss": 1 / e, "val_nll": 1 / e + 0.1, "kept": float(e == 3)}
            for e in range(1, 6)
        ]
        path.write_text(json.dumps({"records": records}))
        return path

    monkeypatch.setattr(ch.paths, "history_path", fake_path)
    frame = ch.loss_frame(arms=ch.ARMS, refit="2026-04", seed=0)
    assert frame.height == 3 * 2 * 5
    assert frame.filter(pl.col("kept"))["epoch"].unique().to_list() == [3]
    ch.loss_chart(frame=frame).to_dict()


def test_save_writes_svg_without_svgo(tmp_path: Path) -> None:
    frame = pl.DataFrame({"x": [1, 2], "y": [1, 2]})
    import altair as alt

    chart = alt.Chart(frame).mark_line().encode(x="x:Q", y="y:Q")  # ty: ignore[unresolved-attribute]
    try:
        ch.save(chart=chart, name="t", out_dir=tmp_path)
    except Exception as error:  # noqa: BLE001 - no SVG renderer on this machine
        pytest.skip(f"no renderer: {error}")
    assert (tmp_path / "t.svg").exists()


def test_level_change_never_reads_the_holdout() -> None:
    # A step at index 400 is real; a much larger step at index 700 is after `end` and must not be chosen.
    series = np.concatenate([np.zeros(400), np.full(300, 1.0), np.full(300, 50.0)])
    idx, size = ch.largest_level_change(series=series, lo=0, hi=1000, end=700)
    assert abs(idx - 400) <= 48
    assert size < 2.0
    # Only the holdout side has a step: the best change found is zero.
    flat = np.concatenate([np.zeros(700), np.full(300, 50.0)])
    assert ch.largest_level_change(series=flat, lo=0, hi=1000, end=700)[1] == 0.0
    # The grid index of 2026-07-01 is the holdout boundary.
    assert ch.holdout_idx() == int(
        (ch.paths.HOLDOUT.timestamp() - ch.score.TRANSFER_GRID_START.timestamp()) / 1800
    )


def test_level_change_frame_skips_or_clips() -> None:
    info = make_info()
    served = {"P0": np.zeros((info.y.size, 11)), "P1": np.zeros((info.y.size, 11))}
    # The change is before any origin has a day of lead: empty frame, not a half-empty panel.
    assert ch.level_change_frame(info=info, served=served, primary=0, change_idx=120).is_empty()
    # Valid times from index 300 are cut by the holdout.
    frame = ch.level_change_frame(info=info, served=served, primary=0, change_idx=250, end_idx=300)
    assert float(frame["hours"].to_numpy().max()) < (300 - 250) / 2.0


def test_output_folders_and_svg_sizes(tmp_path: Path) -> None:
    assert ch.paths.CHART_DIR.name == "charts"
    assert ch.paths.CHART_DIR.parent == ch.paths.DATA_DIR
    (tmp_path / "small.svg").write_text("<svg/>\n")
    (tmp_path / "big.svg").write_text("x" * 600_000)
    assert [m.split(":")[0] for m in ch.oversize_svgs(out_dir=tmp_path)] == ["big.svg"]


def test_verdict_hash_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mine = tmp_path / "v.json"
    mine.write_text("{}")
    monkeypatch.setattr(ch.paths, "DEV_VERDICT", mine)
    with pytest.raises(RuntimeError, match="differs"):
        ch.check_verdict_is_committed()
    monkeypatch.setattr(ch.paths, "COMMITTED_VERDICT_DIR", tmp_path)
    (tmp_path / "verdict_dev.json").write_text("{}")
    ch.check_verdict_is_committed()


def test_level_change_end_bound_is_inclusive() -> None:
    width = ch.LEVEL_WINDOW_DAYS * ch.DAY_SLOTS
    end = 624
    last = end - width  # 480: the last day start whose window after it fits before `end`
    assert last % ch.DAY_SLOTS == 0
    assert (last - width) % ch.DAY_SLOTS == 0
    # A step exactly at `last` is scanned and chosen.
    step_at_last = np.concatenate([np.zeros(last), np.full(1000 - last, 10.0)])
    idx, size = ch.largest_level_change(series=step_at_last, lo=0, hi=1000, end=end)
    assert (idx, size) == (last, 10.0)
    # A step one day later has no scanned day start of its own: its window would pass `end`.
    step_after = np.concatenate(
        [np.zeros(last + ch.DAY_SLOTS), np.full(1000 - last - ch.DAY_SLOTS, 10.0)]
    )
    idx_after, _ = ch.largest_level_change(series=step_after, lo=0, hi=1000, end=end)
    assert idx_after <= last
