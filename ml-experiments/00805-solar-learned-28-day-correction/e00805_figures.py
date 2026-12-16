"""Draw the two figures of experiment 805's write-up from the stored facts and fold files.

Run: `.venv/bin/python ml-experiments/00805-solar-learned-28-day-correction/e00805_figures.py`.
Reads `scores/facts_dev.json`, `scores/facts_confirm.json`, and `combiner/L/fold=2026-10.json`,
which hold no per-farm series, and writes two SVG files beside the write-up. The loss figure draws the
last blocked-validation fit of the lambda the fold chose, not the fold's final fit.
"""

import json
from pathlib import Path
from typing import Final

import altair as alt
import vl_convert
from plotting import ocf_theme as theme
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00805-solar-learned-28-day-correction"
DOCS_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2]
    / "docs/ml-experiments/00805-solar-learned-28-day-correction"
)
LOSS_FOLD: Final[str] = "2026-10"
ARM_LABELS: Final[dict[str, str]] = {
    "E0": "E0 (network, no correction)",
    "E0B": "E0B (network times 28-day ratio)",
    "L": "L (learned combiner)",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "E0": theme.DATA_BLUE,
    "E0B": theme.DATA_GREEN,
    "L": theme.BRAND_ORANGE,
}
ARM_ORDER: Final[list[str]] = list(ARM_LABELS.values())


def month_rows() -> list[dict[str, object]]:
    """Return one row per arm and scored month with the signed mean error of the median.

    The confirm facts repeat the months of the dev facts, so each (arm, month) is kept once, and the
    two copies must agree.

    Returns:
        The rows of the chart's data.
    """
    errors: dict[tuple[str, str], float] = {}
    for name in ("facts_dev.json", "facts_confirm.json"):
        facts = json.loads((DATA_DIR / "scores" / name).read_text())
        for arm, by_month in facts["per_month"].items():
            if arm not in ARM_LABELS:
                continue
            for month, entry in by_month.items():
                previous = errors.setdefault((arm, month), entry["E"])
                assert abs(previous - entry["E"]) < 1e-9, (arm, month)
    return [
        {"arm": ARM_LABELS[arm], "month": month, "error": error}
        for (arm, month), error in sorted(errors.items())
    ]


def error_chart() -> alt.LayerChart:
    """Return the monthly signed-error figure: three lines, a zero rule, shared month axis."""
    data = alt.Data(values=month_rows())
    colour = alt.Color(
        "arm:N",
        title=None,
        scale=alt.Scale(domain=ARM_ORDER, range=[ARM_COLOURS[a] for a in ARM_LABELS]),
        legend=alt.Legend(
            orient="top", columns=1, symbolType="stroke", symbolStrokeWidth=3, labelLimit=500
        ),
    )
    lines = (
        alt.Chart(data)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(
                "month:O", title="Origin month (2025-09 to 2026-11)", axis=alt.Axis(labelAngle=-60)
            ),
            y=alt.Y(
                "error:Q",
                title="Mean error of the median (points of capacity; 0 is best)",
            ),
            color=colour,
        )
    )
    zero = alt.Chart(alt.Data(values=[{"y": 0}])).mark_rule(color=theme.GREY_1).encode(y="y:Q")  # ty: ignore[missing-attribute]
    return (zero + lines).properties(
        width=CONTENT_WIDTH_PX - 90,
        height=240,
        title=alt.TitleParams(
            [
                "Monthly mean error of the median forecast, daylight half-hours of six solar farms",
                "Negative: the forecast is too low. The grey line is zero error.",
            ],
            anchor="start",
            fontSize=12,
            subtitleFontSize=11,
        ),
    )


def loss_chart() -> alt.LayerChart:
    """Return the loss figure of the final L fit of one fold: training solid, validation dashed."""
    fold = json.loads((DATA_DIR / "combiner" / "L" / f"fold={LOSS_FOLD}.json").read_text())
    chosen_lambda = fold["lambda"]
    chosen = fold["validation_loss_by_lambda"][str(chosen_lambda)]["loss_history_last_block"]
    every = chosen["step_every"]
    rows = []
    for kind, key in (("Training", "train"), ("Validation", "validation")):
        for i, value in enumerate(chosen[key]):
            rows.append({"step": (i + 1) * every, "loss": value, "kind": kind})
    kinds = ["Training", "Validation"]
    return (
        alt.Chart(alt.Data(values=rows))  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("step:Q", title="Adam step"),
            y=alt.Y(
                "loss:Q",
                title="Mean pinball loss (points of capacity)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(domain=kinds, range=[theme.BRAND_ORANGE, theme.BRAND_ORANGE]),
                legend=alt.Legend(orient="top", symbolType="stroke", symbolStrokeWidth=3),
            ),
            strokeDash=alt.StrokeDash(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[[1, 0], [6, 4]]),
                legend=alt.Legend(orient="top", title=None, symbolStrokeWidth=3),
            ),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 90,
            height=200,
            title=alt.TitleParams(
                [
                    f"Loss of L, fold of {LOSS_FOLD}, last validation fit, lambda = {chosen_lambda:g}",
                    f"Rows before {chosen['block']}; solid: training, dashed: {chosen['block']}",
                ],
                anchor="start",
                fontSize=12,
                subtitleFontSize=11,
            ),
        )
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write `chart` as an SVG file in the docs folder."""
    svg = vl_convert.vegalite_to_svg(chart.to_json())
    (DOCS_DIR / name).write_text(svg)


if __name__ == "__main__":
    save(chart=error_chart(), name="monthly-error.svg")
    save(chart=loss_chart(), name="loss.svg")
