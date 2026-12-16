"""Experiment 818: the charts of the k choice, the held-out coverage, and the loss of one fit.

Draws three SVG charts into `docs/ml-experiments/00818-<slug>/` from `k_choice.json`,
`report.json`, and the stored loss history of one release fit. The charts show aggregates only: no
axis or title carries a farm label or a date.

    PYTHONPATH=<as in e00818_phases.sh> .venv/bin/python ml-experiments/00818-*/e00818_charts.py
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00818_common as paths
import plotting.ocf_theme as ocf
import polars as pl

OUT_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = 640
LINE_WIDTH: Final[float] = 2.0
LOSS_SEED: Final[int] = 100
SCENARIO_SHARES: Final[dict[str, str]] = {
    "S0": "0%",
    "S3_25": "25% of runs",
    "S3_50": "50% of runs",
    "S3_75": "75% of runs",
    "S1": "100% (whole run)",
}


def k_chart() -> alt.TopLevelMixin:
    """Draw the development shares by k: inside the band, and above q99, with their limits."""
    choice = json.loads((paths.DATA_DIR / "k_choice.json").read_text())
    amended = json.loads((paths.DATA_DIR / "k_choice_amended.json").read_text())
    table = pl.DataFrame(
        [
            {
                "k": float(k),
                "inside": 100 * row["S1"]["inside"],
                "above": 100 * row["S1"]["above_q99"],
            }
            for k, row in choice["development"].items()
        ]
    )
    target = 100 * choice["target"]
    k_chosen = amended["k"]
    x = alt.X("k:Q", title="Widening constant k of masked rows", scale=alt.Scale(domain=[0.8, 1.3]))
    chosen_name = f"Chosen k ({k_chosen})"

    def panel(
        *,
        field: str,
        title: str,
        limit: float,
        limit_name: str,
        y_domain: list[float],
        key: bool,
        window: pl.DataFrame | None = None,
    ) -> alt.TopLevelMixin:
        names = ["Development share", limit_name, chosen_name]
        legend = (
            alt.Legend(title=None, orient="top", symbolStrokeWidth=3, symbolSize=160)
            if key
            else None
        )

        def encoding(name: str) -> dict[str, alt.StrokeDash | alt.Color]:
            return {
                "strokeDash": alt.StrokeDash(
                    "series:N",
                    scale=alt.Scale(domain=names, range=[[1, 0], [6, 3], [1, 0]]),
                    legend=legend,
                ),
                "color": alt.Color(
                    "series:N",
                    scale=alt.Scale(
                        domain=names, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE, "#555555"]
                    ),
                    legend=legend,
                ),
            }

        line = (
            alt.Chart(table.with_columns(series=pl.lit(names[0])))
            .mark_line(strokeWidth=LINE_WIDTH, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=y_domain)),
                **encoding(names[0]),
            )
        )
        rule = (
            alt.Chart(pl.DataFrame({"y": [limit], "series": [limit_name]}))
            .mark_rule(strokeWidth=LINE_WIDTH, aria=False)
            .encode(y="y:Q", **encoding(limit_name))  # ty: ignore[missing-attribute]
        )
        chosen = (
            alt.Chart(pl.DataFrame({"k": [k_chosen], "series": [chosen_name]}))
            .mark_rule(strokeWidth=LINE_WIDTH, aria=False)
            .encode(x="k:Q", **encoding(chosen_name))  # ty: ignore[missing-attribute]
        )
        layers = [line, rule, chosen]
        if window is not None:
            name = window["name"][0]
            swatch = (
                alt.Chart(window)
                .mark_rect(opacity=0.18, aria=False)
                .encode(  # ty: ignore[missing-attribute]
                    y=alt.Y("low:Q", scale=alt.Scale(domain=y_domain, nice=False)),
                    y2="high:Q",
                    fill=alt.Fill(
                        "name:N",
                        scale=alt.Scale(domain=[name], range=["#888888"]),
                        legend=alt.Legend(
                            title=None, orient="top", symbolType="square", symbolOpacity=0.35
                        ),
                    ),
                )
            )
            layers = [swatch, *layers]
        return (
            alt.layer(*layers).properties(width=WIDTH_PX - 90, height=170)  # ty: ignore[missing-attribute]
        )

    window_df = pl.DataFrame(
        {
            "low": [target - 2],
            "high": [target + 2],
            "name": [f"Window ({target - 2:.1f}% to {target + 2:.1f}%)"],
        }
    )
    top = panel(
        field="inside",
        title="Readings inside the 5-95% band (%)",
        limit=target - 2,
        limit_name="Amended lower limit",
        y_domain=[84, 96],
        key=True,
        window=window_df,
    )
    bottom = panel(
        field="above",
        title="Readings above the q99 forecast (%)",
        limit=1.0,
        limit_name="At most 1.0% passes",
        y_domain=[0, 4.5],
        key=True,
    )
    return (
        alt.vconcat(top, bottom, spacing=30)  # ty: ignore[invalid-argument-type]
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(  # ty: ignore[invalid-argument-type, missing-attribute]
            title=alt.TitleParams(
                [
                    "Development refits: whole run masked, by widening constant k",
                    "8 development refits, 5 seeds, 3 wind farms.",
                    "The pre-registered rule (shaded window and 1.0% limit together) admits no k.",
                ],
                anchor="start",
                fontSize=14,
            )
        )
    )


def share_chart() -> alt.TopLevelMixin:
    """Draw the held-out share inside the band by the share of runs masked."""
    report = json.loads((paths.DATA_DIR / "report.json").read_text())
    records = []
    for name, label in SCENARIO_SHARES.items():
        scenario = report["scenarios"][name]
        share = 100 * scenario["masked_rows"] / scenario["all_rows"]["count"]
        records.append(
            {
                "share": share,
                "label": label,
                "kind": "All rows",
                "inside": 100 * scenario["all_rows"]["inside"],
            }
        )
        if scenario["pooled_masked_rows"] is not None:
            records.append(
                {
                    "share": share,
                    "label": label,
                    "kind": "Masked rows only",
                    "inside": 100 * scenario["pooled_masked_rows"]["inside"],
                }
            )
    frame = pl.DataFrame(records)
    kinds = ["All rows", "Masked rows only"]
    legend = alt.Legend(title=None, orient="top", symbolStrokeWidth=3, symbolSize=120)
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=kinds, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]),
        legend=legend,
    )
    shape = alt.Shape(
        "kind:N", scale=alt.Scale(domain=kinds, range=["circle", "diamond"]), legend=legend
    )
    x = alt.X("share:Q", title="Share of held-out rows with masked weather (%)")
    y = alt.Y(
        "inside:Q",
        title="Readings inside the 5-95% band (%; closest to 90% is best)",
        scale=alt.Scale(domain=[86, 100], nice=False),
    )
    marks = (
        alt.Chart(frame)
        .mark_line(
            point=alt.OverlayMarkDef(filled=True, size=70), strokeWidth=LINE_WIDTH, aria=False
        )
        .encode(x=x, y=y, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    window = (
        alt.Chart(
            pl.DataFrame({"low": [87.0], "high": [93.0], "name": ["Window of line 5 (87-93%)"]})
        )
        .mark_rect(opacity=0.18)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("low:Q", scale=alt.Scale(domain=[86, 100], nice=False)),
            y2="high:Q",
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=["Window of line 5 (87-93%)"], range=["#888888"]),
                legend=alt.Legend(
                    title=None, orient="top", symbolType="square", symbolOpacity=0.35
                ),
            ),
        )
    )
    nominal = (
        alt.Chart(pl.DataFrame({"y": [90.0], "name": ["Nominal 90%"]}))
        .mark_rule(strokeWidth=LINE_WIDTH, strokeDash=[6, 3], color="#333333", aria=False)
        .encode(  # ty: ignore[missing-attribute]
            y="y:Q",
            strokeDash=alt.StrokeDash(
                "name:N",
                scale=alt.Scale(domain=["Nominal 90%"], range=[[6, 3]]),
                legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=3, symbolSize=160),
            ),
        )
    )
    return (
        alt.layer(window, nominal, marks)
        .resolve_scale(color="independent", shape="independent", strokeDash="independent")
        .properties(  # ty: ignore[missing-attribute]
            width=WIDTH_PX - 90,
            height=240,
            title=alt.TitleParams(
                [
                    "Held-out coverage of the 5-95% band, by how much weather is masked",
                    "3 wind farms, 5 held-out months (July to November 2026).",
                    "Each point is one masking scenario.",
                ],
                anchor="start",
                fontSize=14,
            ),
        )
    )


def loss_chart() -> alt.TopLevelMixin:
    """Draw the training and validation loss of one release fit against the epoch."""
    history = json.loads(
        (
            paths.RELEASE_FITS_DIR / "fits" / "A" / f"refit=2026-12-01_seed={LOSS_SEED}.json"
        ).read_text()
    )
    kinds = ["Training loss", "Validation loss"]
    records = [
        {"epoch": epoch, "kind": kind, "loss": value}
        for kind, key in zip(kinds, ("train", "stop"), strict=True)
        for epoch, value in enumerate(history[key], start=1)
    ]
    best = int(history["best_epoch"])
    frame = pl.DataFrame(records)
    x = alt.X(
        "epoch:Q",
        title="Epoch",
        scale=alt.Scale(domain=[0, len(history["train"]) + 1], nice=False),
        axis=alt.Axis(values=[1, 10, 20, 30, 40]),
    )
    y = alt.Y(
        "loss:Q",
        title="Mixture negative log-likelihood (lower is better)",
        scale=alt.Scale(zero=False),
    )
    stored = "Stored epoch"
    series = [*kinds, stored]
    legend = alt.Legend(title=None, orient="top", symbolStrokeWidth=3, symbolSize=160)
    dash = alt.StrokeDash(
        "series:N", scale=alt.Scale(domain=series, range=[[1, 0], [6, 3], [1, 0]]), legend=legend
    )
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=series, range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE, "#555555"]),
        legend=legend,
    )
    shape = alt.Shape(
        "series:N",
        scale=alt.Scale(domain=series, range=["stroke", "stroke", "diamond"]),
        legend=legend,
    )
    lines = (
        alt.Chart(frame.with_columns(series=pl.col("kind")))
        .mark_line(strokeWidth=LINE_WIDTH, aria=False)
        .encode(x=x, y=y, strokeDash=dash, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    marker = (
        alt.Chart(
            frame.filter(
                (pl.col("kind") == "Validation loss") & (pl.col("epoch") == best)
            ).with_columns(series=pl.lit(stored))
        )
        .mark_point(filled=True, size=160, opacity=1.0, aria=False)
        .encode(x=x, y=y, strokeDash=dash, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    return alt.layer(lines, marker).properties(
        width=WIDTH_PX - 90,
        height=260,
        title=alt.TitleParams(
            [
                "Loss of one release fit (seed 100), by epoch",
                "Solid: training loss. Dashed: validation loss on the 62-day stopping window",
                "(weeks held out from training).",
            ],
            anchor="start",
            fontSize=14,
        ),
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG and optimise it with svgo."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def main() -> int:
    """Draw and save the three charts."""
    save(chart=k_chart(), name="k_choice")
    save(chart=share_chart(), name="coverage_by_share_masked")
    save(chart=loss_chart(), name="loss_curves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
