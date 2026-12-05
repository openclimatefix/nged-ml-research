"""Experiment 758: draw the step charts and the null histograms from the tables of `e00758_run`.

Run after `e00758_run`. Writes SVG files under the experiment's figure folder in the docs.
"""

import sys
from pathlib import Path

import altair as alt
import e00758_core as core
import numpy as np
import polars as pl
from plotting.ocf_theme import BRAND_ORANGE, DATA_BLUE
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

SLUG = "00758-gsp-level-steps-across-connected-substations-part-1"
OUT = ML_EXPERIMENTS_DATA_DIR / SLUG
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
GSP_HALF_SPAN = 56
BSP_HALF_SPAN = 14
MAX_STEPS = 6
WIDTH = 640
ROW_HEIGHT = 70


def step_chart(
    *, st: dict, nodes: list[core.Node], levels: dict, days: list, col: dict
) -> alt.Chart:
    """Draw one small-multiples chart: the GSP, its BSP, and its 6 largest Primaries at a step.

    Args:
        st: One row of the tier A or tier B table.
        nodes: The hierarchy nodes.
        levels: Level name mapped to the daily matrix.
        days: Every calendar day.
        col: Series id mapped to its column.

    Returns:
        The vertically stacked chart.
    """
    d = int(st["day_idx"])
    half_span = GSP_HALF_SPAN if st["kind"] == "GSP" else BSP_HALF_SPAN
    node = next(n for n in nodes if n.label == st["label"])
    gsp = next(n for n in nodes if n.kind == "GSP" and n.series == (node.gsp,))
    bsp = next(n for n in nodes if n.kind == "BSP" and n.gsp == node.gsp)

    def lv(n: core.Node, kind: str) -> np.ndarray:
        m = levels[kind][:, [col[s] for s in n.series]]
        out = m.sum(axis=1)
        out[~np.isfinite(m).all(axis=1)] = np.nan
        return out

    prim = [n for n in nodes if n.kind == "Primary" and n.gsp == node.gsp]
    jump = {
        p.label: abs(np.nanmedian(lv(p, "day")[d : d + 7]) - np.nanmedian(lv(p, "day")[d - 7 : d]))
        for p in prim
    }
    top = sorted(prim, key=lambda p: -np.nan_to_num(jump[p.label]))[:6]
    panels = []
    for n in [gsp, bsp, *top]:
        rows = []
        for kind, name in (("day", "whole day"), ("night", "night (00:00 to 05:00 UTC)")):
            v = lv(n, kind)
            rows.extend(
                {"day": days[i], "level": float(v[i]), "series": name}
                for i in range(max(0, d - half_span), min(len(days), d + half_span))
                if np.isfinite(v[i])
            )
        unit = "MVA" if n.mva else "MW"
        frame = pl.DataFrame(
            rows, schema={"day": pl.Date, "level": pl.Float64, "series": pl.String}
        )
        base = alt.Chart(frame).encode(
            x=alt.X("day:T", axis=alt.Axis(format="%d %b", title=None, labelOverlap=True)),
            y=alt.Y("level:Q", title=unit, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["whole day", "night (00:00 to 05:00 UTC)"],
                    range=[DATA_BLUE, BRAND_ORANGE],
                ),
                legend=alt.Legend(orient="top", title=None) if n is gsp else None,
            ),
        )
        rule = (
            alt.Chart(pl.DataFrame({"day": [days[d]]}))
            .mark_rule(color="#555555", strokeDash=[4, 3])
            .encode(x="day:T")  # ty: ignore[unresolved-attribute]
        )
        title = f"{n.label} ({unit})"
        panels.append(
            (base.mark_line(point=True, size=1.5) + rule).properties(
                width=WIDTH,
                height=ROW_HEIGHT,
                title=alt.TitleParams(title, anchor="start", fontSize=11),
            )
        )
    return alt.vconcat(*panels).properties(  # ty: ignore[invalid-return-type]
        title=alt.TitleParams(
            [
                f"{st['label']}: step of {st['size']:+.1f} MW on {st['day']} (dashed line)",
                f"Daily mean power over {2 * half_span} days; positive is import.",
                "Blue: whole-day mean. Orange: mean of the 00:00 to 05:00 UTC half-hours.",
            ],
            anchor="start",
            fontSize=12,
        )
    )


def main() -> None:
    """Draw the step charts for the largest tier A and tier B steps, and the null histogram."""
    FIG.mkdir(parents=True, exist_ok=True)
    meta = pl.read_parquet(REPO_DATA_DIR / "NGED" / "metadata.parquet")
    hier = pl.read_csv(
        REPO_DATA_DIR / "NGED" / "substation_hierarchy_2026-10-15" / "Substations.csv"
    )
    nodes = core.build_nodes(metadata=meta, hierarchy=hier)
    ids = sorted({s for n in nodes for s in n.series})
    power = scan_power().filter(pl.col("time_series_id").is_in(ids)).collect()
    levels_frames = core.daily_levels(power=power)
    days = sorted(levels_frames["day"]["day"].unique().to_list())
    levels = {
        k: core.to_matrix(levels=levels_frames[k], series=ids, days=days) for k in ("day", "night")
    }
    col = {s: j for j, s in enumerate(ids)}
    ta = pl.read_csv(OUT / "tier_a_steps.csv", try_parse_dates=True)
    tb = pl.read_csv(OUT / "tier_b_steps.csv", try_parse_dates=True)
    large = ta.filter(pl.col("large")).sort(pl.col("size").abs(), descending=True)
    for k, st in enumerate(large.head(MAX_STEPS).iter_rows(named=True)):
        chart = step_chart(st=st, nodes=nodes, levels=levels, days=days, col=col)
        chart.save(str(FIG / f"gsp_step_{k + 1:02d}.svg"))
    big_b = tb.filter(pl.col("large")).sort(pl.col("size").abs(), descending=True)
    for k, st in enumerate(big_b.head(MAX_STEPS).iter_rows(named=True)):
        chart = step_chart(st=st, nodes=nodes, levels=levels, days=days, col=col)
        chart.save(str(FIG / f"bsp_step_{k + 1:02d}.svg"))
    panels = []
    specs = [
        (
            "null_tier_a.csv",
            "real_tier_a_counts.csv",
            "bsp",
            "n_bsp",
            "Tier A: large GSP steps that the BSP below also shows",
        ),
        (
            "null_tier_a.csv",
            "real_tier_a_counts.csv",
            "primary_any",
            "n_bsp",
            "Tier A: large GSP steps that at least one MW Primary also shows",
        ),
        (
            "null_tier_a.csv",
            "real_tier_a_counts.csv",
            "mirror",
            "n_mirror",
            "Tier A: large GSP steps mirrored at the other GSP (testable steps)",
        ),
        (
            "null_tier_b.csv",
            "real_tier_b_counts.csv",
            "primary_any",
            "n",
            "Tier B: BSP steps that at least one MW Primary below the BSP also shows",
        ),
        (
            "null_tier_b.csv",
            "real_tier_b_counts.csv",
            "gsp_z2",
            "n",
            "Tier B: BSP steps that the GSP follows by at least 2 spreads",
        ),
    ]
    for null_file, real_file, col_name, den, title in specs:
        null = pl.read_csv(OUT / null_file)
        real = pl.read_csv(OUT / real_file).row(0, named=True)
        counts = null.group_by(col_name).len().rename({col_name: "matches", "len": "shifts"})
        counts = counts.with_columns((pl.col("matches") == real[col_name]).alias("real"))
        if real[col_name] not in counts["matches"].to_list():
            counts = pl.concat(
                [
                    counts,
                    pl.DataFrame(
                        {"matches": [real[col_name]], "shifts": [0], "real": [True]},
                        schema=counts.schema,
                    ),
                ]
            )
        bars = (
            alt.Chart(counts)
            .mark_bar()
            .encode(  # ty: ignore[unresolved-attribute]
                x=alt.X("matches:O", title=f"Steps matched, of {real[den]}", sort="ascending"),
                y=alt.Y("shifts:Q", title="Circular shifts (of 1,000)"),
                color=alt.Color(
                    "real:N",
                    scale=alt.Scale(domain=[False, True], range=[DATA_BLUE, BRAND_ORANGE]),
                    legend=None,
                ),
            )
        )
        panels.append(
            bars.properties(
                width=WIDTH, height=80, title=alt.TitleParams(title, anchor="start", fontSize=11)
            )
        )
    alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            "Blue: how often a circular shift gives each count. Orange: the real count.",
            anchor="start",
            fontSize=12,
        )
    ).save(str(FIG / "null_histogram.svg"))


if __name__ == "__main__":
    main()
