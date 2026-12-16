r"""Draw experiment 813's figures and the coverage-by-lead-day table, and print every number.

The figures are the loss curves of arms A and B and control C, one run of one anonymous farm with
and without its weather, and the share of readings inside the 5% to 95% band and the band width by
lead day (uncalibrated arm A; then calibrated against uncalibrated arm A on whole-run-missing
rows). The numbers come from the stage 1 and stage 2 scorers' own functions over the 14 decisive
months.

    PYTHONPATH=<folders of experiments 666, 795, 807, 808, 812, and this one> OMP_NUM_THREADS=1 \
        .venv/bin/python ml-experiments/00813-*/e00813_figures.py
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00812_scores as sc812
import e00813_common as paths
import e00813_s2_score as s2score
import e00813_score as s1
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

DOC_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / paths.SLUG
NUMBERS_PATH: Final[Path] = paths.DATA_DIR / "figures_numbers.json"
FARM_ORDER_812: Final[Path] = (
    paths.REAL_DIR.parent
    / "00812-solar-farm-nn-v1-bundle-2026-12"
    / "scores"
    / "farm_label_order.json"
)
LOSS_REFIT: Final[datetime] = datetime(2026, 10, 1, tzinfo=UTC)
LOSS_SEED: Final[int] = 310
FORECAST_REFIT: Final[datetime] = LOSS_REFIT
LEAD_DAYS: Final[tuple[int, ...]] = tuple(range(1, s1.N_LEAD_DAYS + 1))
DECISIVE: Final[tuple[datetime, ...]] = s2score.DECISIVE_REFITS
BLUE: Final[str] = ocf.DATA_BLUE
ORANGE: Final[str] = ocf.BRAND_ORANGE
GREY: Final[str] = ocf.ENSEMBLE_LINE
BLACK: Final[str] = ocf.BLACK_1
BAND_OPACITY: Final[float] = 0.2
TARGET_OPACITY: Final[float] = 0.12
PLOT_W: Final[int] = sc812.PLOT_WIDTH_PX
PANEL_H: Final[int] = sc812.PANEL_HEIGHT_PX
SPACING: Final[int] = sc812.PANEL_SPACING_PX
LOSS_TITLE: Final[str] = "Negative log-likelihood of the mixture (mean over rows)"
POWER_TITLE: Final[str] = "Power (% of the capacity scale)"
INSIDE_TARGET: Final[tuple[float, float]] = (85.0, 95.0)

# The systems drawn by lead day, with their names on the chart.
FIGURE_SYSTEMS: Final[dict[str, tuple[str, str]]] = {
    "A_raw_full": ("Full weather", BLUE),
    "A_raw_members2": ("2 of 51 members", ocf.DATA_PURPLE),
    "A_raw_whole": ("Whole run missing", ORANGE),
    "F": ("Fallback (power climatology)", GREY),
}


def lead_day_of(*, lead: np.ndarray) -> np.ndarray:
    """Return the lead day (1 to 14) of each lead in hours: lead day 1 is 12 to 35.5 hours."""
    day = np.floor((lead - s1.FIRST_LEAD_HOURS) / 24.0).astype(int) + 1
    if day.min() < 1 or day.max() > s1.N_LEAD_DAYS:
        msg = f"lead days {day.min()} to {day.max()} fall outside 1 to {s1.N_LEAD_DAYS}"
        raise AssertionError(msg)
    return day


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as an optimised SVG into the experiment's documentation folder."""
    svg = DOC_DIR / f"{name}.svg"
    chart.save(svg)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)], check=True
    )
    size = svg.stat().st_size
    if size >= 500_000:
        msg = f"{svg.name} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


# ---------------------------------------------------------------------------------------------
# Figure 1: loss curves.
# ---------------------------------------------------------------------------------------------


def loss_panel(*, arm: str, title: str) -> alt.LayerChart | alt.FacetChart:
    """Return one arm's loss-curve panel."""
    path = paths.FIT_DIR / f"arm={arm}" / f"refit={LOSS_REFIT:%Y-%m-%d}_seed={LOSS_SEED}.json"
    history = json.loads(path.read_text())
    train = sc812.floats(value=history["train"])
    stop = sc812.floats(value=history["stop"])
    best = int(history["best_epoch"])
    names = ("Training loss", "Validation loss")
    frame = pl.DataFrame(
        {
            "epoch": [*range(1, len(train) + 1), *range(1, len(stop) + 1)],
            "loss": [*train, *stop],
            "series": [names[0]] * len(train) + [names[1]] * len(stop),
        }
    )
    marker = pl.DataFrame({"epoch": [best], "loss": [stop[best - 1]]})
    lines = (
        alt.Chart(frame)
        .mark_line(strokeWidth=sc812.LINE_WIDTH, color=BLUE, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("loss:Q", title=LOSS_TITLE, scale=alt.Scale(zero=False)),
            strokeDash=alt.StrokeDash(
                "series:N",
                legend=None,
                scale=alt.Scale(domain=list(names), range=[[1, 0], list(sc812.DASH)]),
            ),
        )
    )
    stored = (
        alt.Chart(marker)
        .mark_point(shape="diamond", filled=True, size=90, color=ORANGE, aria=False)
        .encode(x="epoch:Q", y="loss:Q")  # ty: ignore[missing-attribute]
    )
    return alt.layer(lines, stored).properties(
        width=PLOT_W, height=PANEL_H, title=sc812.panel_title(text=title)
    )


def loss_figure() -> alt.VConcatChart:
    """Return the three arms' loss curves under one key."""
    key = sc812.key_chart(
        glyphs=[
            sc812.Glyph(kind="line", colour=BLUE, label="Training loss"),
            sc812.Glyph(kind="dashed", colour=BLUE, label="Validation loss (the held-out weeks)"),
            sc812.Glyph(kind="diamond", colour=ORANGE, label="Stored epoch"),
        ]
    )
    panels = [
        loss_panel(arm="A", title="Arm A (training-mean fill plus indicators)"),
        loss_panel(arm="B", title="Arm B (climatology fill plus indicators)"),
        loss_panel(arm="C", title="Control C (the unmasked network)"),
    ]
    return alt.vconcat(key, *panels, spacing=SPACING).properties(
        title=sc812.figure_title(
            text="Training and validation loss of arms A and B and control C",
            subtitle=(
                "One refit and one seed. Every loss is the negative log-likelihood of the "
                "three-component mixture, averaged over rows. The validation loss is on the last "
                "61 days before the refit's cut-off, which are held out of training."
            ),
        )
    )


# ---------------------------------------------------------------------------------------------
# Figure 2: one run of one farm.
# ---------------------------------------------------------------------------------------------


def farm_rank(*, time_series_id: int) -> str:
    """Return the anonymous label W1 to W6 of a farm, in the private order drawn for 812."""
    order = json.loads(FARM_ORDER_812.read_text())["order"]
    return f"W{order.index(time_series_id) + 1}"


def forecast_frame() -> tuple[pl.DataFrame, str]:
    """Return one run's truth and median and band of three systems, as hours since the run.

    Returns:
        The long table (`hours`, `day`, `system`, `q05`, `q50`, `q95`, `observed`) and the
        farm's anonymous label.
    """
    seeds = paths.SEEDS
    tables = [
        pl.read_parquet(
            paths.FIT_DIR / "arm=A" / f"refit={FORECAST_REFIT:%Y-%m-%d}_seed={s}.parquet"
        )
        for s in seeds
    ]
    base = tables[0].select(
        "series", "time_series_id", "init_time", "time", "lead_hours", "y", "new_mw"
    )
    full = s1.seed_mean(tables=tables, config="full")
    whole = s1.seed_mean(tables=tables, config="whole")
    fallback = s1.fallback_quantiles(refit=FORECAST_REFIT, keys=base)
    first_farm = int(base["time_series_id"].unique().sort()[0])
    label_ids = json.loads(FARM_ORDER_812.read_text())["order"]
    farm = (
        int(label_ids[0])
        if int(label_ids[0]) in set(base["time_series_id"].to_list())
        else first_farm
    )
    counts = (
        base.filter((pl.col("time_series_id") == farm) & pl.col("y").is_not_null())
        .group_by("init_time")
        .agg(n=pl.len())
        .sort(["n", "init_time"], descending=[True, False])
    )
    run = counts["init_time"][0]
    keep = ((base["time_series_id"] == farm) & (base["init_time"] == run)).to_numpy()
    pieces = []
    for name, quantiles in (
        ("Full weather", full),
        ("Whole run missing", whole),
        ("Fallback (power climatology)", fallback),
    ):
        part = base.filter(pl.Series(keep)).select(
            hours="lead_hours",
            observed=100.0 * pl.col("y"),
        )
        part = part.with_columns(
            system=pl.lit(name),
            day=(pl.col("hours") // 24).cast(pl.Int32),
            q05=pl.Series(100.0 * quantiles[keep, s1.I05]),
            q50=pl.Series(100.0 * quantiles[keep, s1.I50]),
            q95=pl.Series(100.0 * quantiles[keep, s1.I95]),
        )
        pieces.append(part)
    return pl.concat(pieces).sort("system", "hours"), farm_rank(time_series_id=farm)


SYSTEM_COLOURS: Final[dict[str, str]] = {
    "Full weather": BLUE,
    "Whole run missing": ORANGE,
    "Fallback (power climatology)": GREY,
}


def forecast_panel(
    *, data: pl.DataFrame, hours: tuple[int, int], ticks: list[int], title: str
) -> alt.LayerChart | alt.FacetChart:
    """Return one forecast panel: three systems' bands and medians, and the observed power."""
    shown = data.filter((pl.col("hours") >= hours[0]) & (pl.col("hours") <= hours[1]))
    colour = alt.Color(
        "system:N",
        scale=alt.Scale(domain=list(SYSTEM_COLOURS), range=list(SYSTEM_COLOURS.values())),
        legend=None,
    )
    x = alt.X(
        "hours:Q",
        title="Hours since the run started",
        scale=alt.Scale(domain=list(hours), nice=False),
        axis=alt.Axis(values=ticks),
    )
    detail = alt.Detail("grp:N")
    shown = shown.with_columns(grp=pl.col("system") + pl.col("day").cast(pl.String))
    band = (
        alt.Chart(shown)
        .mark_area(opacity=BAND_OPACITY, clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title=POWER_TITLE), y2="q95:Q", color=colour, detail=detail)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(shown)
        .mark_line(strokeWidth=sc812.LINE_WIDTH, clip=True, aria=False)
        .encode(x="hours:Q", y="q50:Q", color=colour, detail=detail)  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(
            shown.filter((pl.col("system") == "Full weather") & pl.col("observed").is_not_null())
        )
        .mark_circle(color=BLACK, size=sc812.DOT_SIZE, clip=True, aria=False)
        .encode(x="hours:Q", y="observed:Q")  # ty: ignore[missing-attribute]
    )
    return alt.layer(band, median, dots).properties(
        width=PLOT_W, height=PANEL_H, title=sc812.panel_title(text=title)
    )


def forecast_figure(*, data: pl.DataFrame, label: str) -> alt.VConcatChart:
    """Return the day-ahead and 14-day forecasts of one anonymous farm."""
    glyphs = []
    for name, colour in SYSTEM_COLOURS.items():
        glyphs.append(sc812.Glyph(kind="line", colour=colour, label=f"{name}: median"))
        glyphs.append(
            sc812.Glyph(
                kind="swatch", colour=colour, label=f"{name}: 5% to 95% band", opacity=BAND_OPACITY
            )
        )
    glyphs.append(sc812.Glyph(kind="dot", colour=BLACK, label="Observed power"))
    day = forecast_panel(
        data=data,
        hours=(12, 36),
        ticks=[12, 18, 24, 30, 36],
        title="Day ahead (lead 12 to 36 hours)",
    )
    fortnight = forecast_panel(
        data=data,
        hours=(12, 348),
        ticks=list(range(24, 337, 48)),
        title="The whole 14-day horizon of the same run",
    )
    return alt.vconcat(sc812.key_chart(glyphs=glyphs), day, fortnight, spacing=SPACING).properties(
        title=sc812.figure_title(
            text=f"One run of farm {label}: forecasts with and without the weather run",
            subtitle=(
                "Calendar dates are left out. Power is in percent of the capacity scale. The "
                "forecasts are uncalibrated arm A (five-seed mean of the sorted quantiles) and the "
                "fallback; night half-hours are not drawn, so each line breaks overnight."
            ),
        )
    )


# ---------------------------------------------------------------------------------------------
# Figures 3 and 4 and the table: the shares and widths by lead day.
# ---------------------------------------------------------------------------------------------


def lead_day_statistics(
    *, data: s1.Rows, systems: list[str]
) -> dict[str, dict[int, dict[str, float]]]:
    """Return each system's pooled shares (%) and mean band width (points) for each lead day."""
    day = lead_day_of(lead=data.lead)
    out: dict[str, dict[int, dict[str, float]]] = {}
    for name in systems:
        loss = s1.row_losses(q=data.systems[name], y=data.y)
        out[name] = {
            d: {
                "n": int((day == d).sum()),
                "inside": 100.0 * float(loss["inside"][day == d].mean()),
                "below01": 100.0 * float(loss["below01"][day == d].mean()),
                "above99": 100.0 * float(loss["above99"][day == d].mean()),
                "width": float(loss["width"][day == d].mean()),
                "crps": float(loss["crps"][day == d].mean()),
            }
            for d in LEAD_DAYS
        }
    return out


def lead_frame(
    *, stats: dict[str, dict[int, dict[str, float]]], names: dict[str, str]
) -> pl.DataFrame:
    """Return the long table of one chart: lead day, system label, inside share, and width."""
    return pl.DataFrame(
        [
            {"lead_day": d, "system": label, **stats[key][d]}
            for key, label in names.items()
            for d in LEAD_DAYS
        ]
    )


def lead_panels(
    *, frame: pl.DataFrame, colours: dict[str, str], dashed: str | None
) -> list[alt.LayerChart | alt.FacetChart | alt.Chart]:
    """Return the inside-share panel (with the 85% to 95% target) and the width panel."""
    domain = list(colours)
    colour = alt.Color(
        "system:N", scale=alt.Scale(domain=domain, range=list(colours.values())), legend=None
    )
    dash = alt.StrokeDash(
        "system:N",
        legend=None,
        scale=alt.Scale(
            domain=domain, range=[list(sc812.DASH) if n == dashed else [1, 0] for n in domain]
        ),
    )
    x = alt.X(
        "lead_day:Q",
        title="Lead day (day 1 is 12 to 36 hours after the run starts)",
        axis=alt.Axis(values=list(LEAD_DAYS), format="d"),
        scale=alt.Scale(domain=[1, s1.N_LEAD_DAYS], nice=False),
    )
    target = pl.DataFrame({"low": [INSIDE_TARGET[0]], "high": [INSIDE_TARGET[1]]})
    band = (
        alt.Chart(target)
        .mark_rect(color=BLUE, opacity=TARGET_OPACITY, aria=False)
        .encode(y=alt.Y("low:Q", scale=alt.Scale(domain=[80, 100])), y2="high:Q")  # ty: ignore[missing-attribute]
    )
    inside_lines = (
        alt.Chart(frame)
        .mark_line(strokeWidth=sc812.LINE_WIDTH, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y(
                "inside:Q",
                title="Readings inside the 5% to 95% band (%)",
                scale=alt.Scale(domain=[80, 100]),
            ),
            color=colour,
            strokeDash=dash,
        )
    )
    inside = alt.layer(band, inside_lines).properties(
        width=PLOT_W,
        height=PANEL_H,
        title=sc812.panel_title(text="Share of readings inside the 5% to 95% band"),
    )
    width = (
        alt.Chart(frame)
        .mark_line(strokeWidth=sc812.LINE_WIDTH, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y(
                "width:Q",
                title="Mean band width (points of capacity scale)",
                scale=alt.Scale(zero=False),
            ),
            color=colour,
            strokeDash=dash,
        )
        .properties(
            width=PLOT_W,
            height=PANEL_H,
            title=sc812.panel_title(text="Mean width of the 5% to 95% band"),
        )
    )
    return [inside, width]


def lead_figure(
    *,
    stats: dict[str, dict[int, dict[str, float]]],
    names: dict[str, str],
    colours: dict[str, str],
    dashed: str | None,
    title: str,
    subtitle: str,
) -> alt.VConcatChart:
    """Return a two-panel by-lead-day chart with its key."""
    glyphs = [
        sc812.Glyph(
            kind="dashed" if label == dashed else "line", colour=colours[label], label=label
        )
        for label in colours
    ]
    glyphs.append(
        sc812.Glyph(
            kind="swatch", colour=BLUE, label="Target: 85% to 95% inside", opacity=TARGET_OPACITY
        )
    )
    panels = lead_panels(frame=lead_frame(stats=stats, names=names), colours=colours, dashed=dashed)
    return alt.vconcat(sc812.key_chart(glyphs=glyphs), *panels, spacing=SPACING).properties(
        title=sc812.figure_title(text=title, subtitle=subtitle)
    )


def table_text(
    *,
    stats: dict[str, dict[int, dict[str, float]]],
    calibrated: dict[str, dict[int, dict[str, float]]],
) -> str:
    """Return the markdown table of coverage and width by lead day."""
    head = (
        "| Lead day | Rows | Inside, full weather (%) | Inside, whole run missing (%) "
        "| Inside, fallback (%) | Below q01, whole run missing (%) "
        "| Above q99, whole run missing (%) | Width, full weather (points) "
        "| Width, whole run missing (points) | Inside, calibrated whole run missing (%) |\n"
    )
    rule = "|" + "---|" * 10 + "\n"
    rows = []
    for d in LEAD_DAYS:
        full, whole, fallback = stats["A_raw_full"][d], stats["A_raw_whole"][d], stats["F"][d]
        rows.append(
            f"| {d} | {whole['n']:,} | {full['inside']:.1f} | {whole['inside']:.1f} | "
            f"{fallback['inside']:.1f} | {whole['below01']:.1f} | {whole['above99']:.1f} | "
            f"{full['width']:.1f} | {whole['width']:.1f} | "
            f"{calibrated['cal_whole'][d]['inside']:.1f} |"
        )
    return head + rule + "\n".join(rows) + "\n"


def main() -> None:
    """Draw every figure, write the table, and print the numbers."""
    alt.themes.enable("ocf")
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    save(chart=loss_figure(), name="loss_curves")
    frame, label = forecast_frame()
    save(chart=forecast_figure(data=frame, label=label), name="forecast_examples")
    months = [s2score.load_fold(fold=r, a_seeds=paths.SEEDS, c_seeds=paths.SEEDS) for r in DECISIVE]
    data = s1.stack_months(months=months)
    names = [
        "A_raw_full",
        "A_raw_members25",
        "A_raw_members10",
        "A_raw_members2",
        "A_raw_whole",
        "cal_full",
        "cal_whole",
        "F",
    ]
    stats = lead_day_statistics(data=data, systems=names)
    calibrated = {"cal_whole": stats["cal_whole"]}
    labels = {k: v[0] for k, v in FIGURE_SYSTEMS.items()}
    colours = {v[0]: v[1] for v in FIGURE_SYSTEMS.values()}
    save(
        chart=lead_figure(
            stats=stats,
            names=labels,
            colours=colours,
            dashed=None,
            title="Band coverage and width by lead day, uncalibrated arm A",
            subtitle=(
                "The 14 decisive months, six farms, rows pooled by lead day. The 25-member and "
                "10-member forecasts lie between the full-weather and 2-member lines (see the "
                "table). Whole run missing means no ensemble weather reaches the network."
            ),
        ),
        name="band_by_lead_day",
    )
    stage2_names = {
        "A_raw_whole": "Uncalibrated",
        "cal_whole": "Calibrated",
        "F": "Fallback (power climatology)",
    }
    stage2_colours = {
        "Uncalibrated": BLUE,
        "Calibrated": ORANGE,
        "Fallback (power climatology)": GREY,
    }
    save(
        chart=lead_figure(
            stats=stats,
            names=stage2_names,
            colours=stage2_colours,
            dashed="Fallback (power climatology)",
            title="Whole run missing: calibrated against uncalibrated arm A, by lead day",
            subtitle=(
                "Exploratory stage 2. The 14 decisive months, six farms. The calibrator is "
                "trained on arm A's forecasts of earlier months."
            ),
        ),
        name="calibrated_vs_raw_by_lead_day",
    )
    (DOC_DIR / "coverage_by_lead_day.md").write_text(table_text(stats=stats, calibrated=calibrated))
    NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps({"farm_label": label, "by_lead_day": stats}, indent=1))
    print(f"farm {label}; rows {len(data.y):,}")
    for d in LEAD_DAYS:
        print(
            d,
            {
                k: {m: round(stats[k][d][m], 2) for m in ("inside", "below01", "above99", "width")}
                for k in names
            },
        )


if __name__ == "__main__":
    main()
