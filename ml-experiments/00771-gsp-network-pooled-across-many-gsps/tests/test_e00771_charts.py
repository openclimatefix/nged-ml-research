"""Chart builders: every figure of experiment 771 builds, serialises, and renders on small frames.

The builders take frames, so the tests need neither the data folder, nor `torch`, nor the review
markers. They skip when `altair`, `vl_convert`, or the `plotting` package is missing.
"""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

alt = pytest.importorskip("altair")
vl_convert = pytest.importorskip("vl_convert")
pytest.importorskip("plotting")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e00771_charts as charts  # noqa: E402

HOURS = 48


def times() -> list[datetime]:
    """Return 48 half-hourly times."""
    start = datetime(2025, 12, 9, 12, tzinfo=UTC)
    return [start + timedelta(minutes=30 * i) for i in range(HOURS)]


def forecast_frame(*, panels: list[str], arms: list[str]) -> pl.DataFrame:
    """Return quantiles of the given arms for the given panels."""
    rng = np.random.default_rng(0)
    frames = []
    for panel in panels:
        for arm in arms:
            median = 50 + 10 * rng.standard_normal(HOURS).cumsum() / 5
            frames.append(
                pl.DataFrame(
                    {
                        "valid_time": times(),
                        "arm": arm,
                        "panel": panel,
                        "q05": median - 10,
                        "q50": median,
                        "q95": median + 10,
                    }
                )
            )
    return pl.concat(frames)


def observed_frame(*, panels: list[str]) -> pl.DataFrame:
    """Return an observed series for each panel."""
    return pl.concat(
        [
            pl.DataFrame(
                {"valid_time": times(), "panel": p, "observed": np.linspace(40, 60, HOURS)}
            )
            for p in panels
        ]
    )


def check(chart: object) -> None:
    """Assert that a chart serialises to a Vega-Lite dictionary and renders to SVG."""
    spec = chart.to_dict()  # ty: ignore[unresolved-attribute]
    assert spec["$schema"]
    svg = vl_convert.vegalite_to_svg(spec)
    assert svg.lstrip().startswith("<svg")


def test_contrasts_chart() -> None:
    """The contrasts chart builds from four rows."""
    order = [
        "PA minus O2, Bicker Fen",
        "PA minus O2, Walpole",
        "PN minus O2, Bicker Fen",
        "PN minus O2, Walpole",
    ]
    frame = pl.DataFrame(
        {
            "contrast": order,
            "point": [0.2, 0.0, -0.1, -0.1],
            "lower": [-0.1, -0.4, -0.3, -0.4],
            "upper": [0.5, 0.5, 0.3, 0.3],
        }
    )
    check(charts.contrasts_chart(frame=frame, order=order))


def test_forecast_panels_chart() -> None:
    """The O2 and PA forecast panels build, with one shared y scale."""
    panels = ["Bicker Fen, winter 2025-12", "Walpole, winter 2025-12"]
    chart = charts.forecast_panels_chart(
        forecasts=forecast_frame(panels=panels, arms=["O2", "PA"]),
        observed=observed_frame(panels=panels),
        title="test",
    )
    check(chart)
    spec = chart.to_dict()
    assert spec["resolve"]["scale"]["y"] == "shared"
    assert "x" not in spec["resolve"]["scale"]
    assert "3-seed average" in " ".join(spec["title"]["subtitle"])


def test_public_panels_chart() -> None:
    """The public-GSP panels build."""
    panels = ["SHEC_3 (100 MW, 53.0 N)", "SALT_1 (900 MW, 54.0 N)"]
    check(
        charts.public_panels_chart(
            forecasts=forecast_frame(panels=panels, arms=["PA"]),
            observed=observed_frame(panels=panels),
            title="test",
        )
    )


def test_map_chart() -> None:
    """The map builds with the named OCF ramp."""
    frame = pl.DataFrame(
        {
            "gsp": ["A", "B", "C"],
            "east": [-1.0, 0.0, 1.0],
            "lat": [52.0, 53.0, 54.0],
            "scoring_capacity_mw": [100.0, 300.0, 900.0],
            "crps": [2.0, 4.0, 6.0],
        }
    )
    check(charts.map_chart(frame=frame))


def test_embeddings_chart() -> None:
    """The embeddings chart builds."""
    frame = pl.DataFrame(
        {
            "gsp": ["Bicker Fen", "Walpole", "A"],
            "x": [0.1, 0.2, -0.3],
            "y": [0.0, 0.5, -0.2],
            "kind": ["NGED GSP", "NGED GSP", "public GSP"],
        }
    )
    check(charts.embeddings_chart(frame=frame, share=(0.5, 0.2)))


def test_loss_chart() -> None:
    """The loss-curve chart builds."""
    rows = [
        {
            "arm": arm,
            "epoch": e,
            "loss": 1.0 / (e + 1) + (0.1 if s == "validation" else 0.0),
            "set": s,
        }
        for arm in ("O2", "PN", "PA")
        for e in range(5)
        for s in ("training", "validation")
    ]
    chart = charts.loss_chart(rows=rows)
    check(chart)
    assert chart.to_dict()["spec"]["encoding"]["y"]["title"] == "Loss"
