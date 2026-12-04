# ruff: noqa: E501
"""Draw experiment 754's figures from the score tables, the fit histories, and the fit files.

Run after `e00754_score.py` and `e00754_checks.py`. Each figure goes to `--out-dir` (default: the
experiment's docs folder) as an SVG optimised with svgo, and to the data folder's `charts/` as a PNG
for checking the render. The figures show substations only (no metered generator), so the
anonymisation rule for NGED's generators does not bite.

1. `intervals`: R, d, and D20 of arms CD and LQ against arm C, with their BCa intervals, per group,
   with the held-out 2026-08 readout beside the held-in one.
2. `seed_crps`: every seed's single-seed CRPS by arm and refit, per group.
3. `q50_fan`: the 20 seeds' day-ahead medians of each arm on one winter day and one summer day at
   one signed-MW Primary (the fan's width is the seed disagreement).
4. `day_ahead`: the day-ahead 20-seed served forecast of every arm (median, 50% and 90% bands)
   against observed power, on the same two days.
5. `horizon`: the full 14-day served forecast of every arm, one example per arm.
6. `served_vs_seeds`: served CRPS against the number of seeds averaged, per arm and group.
7. `pf_spread`: arm PF's within-refit seed standard deviation beside arm C's.
8. `losses`: training and validation loss per epoch of stage 1 (and stages 2 and 3 for arms C and
   CD), seeds 0 to 2 at the 2026-02 refit, with the kept epoch marked.

The example Primary and days are chosen from arm C alone: the signed-MW Primary and origin whose
day-ahead CRPS of the 20-seed served forecast is closest to the median of its group at the refit,
so the choice cannot favour an arm.

    python e00754_charts.py [--out-dir DIR] [--smoke]
"""

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Final

import altair as alt
import e00754_common as paths
import e00754_score as score
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
ARM_COLOURS: Final[dict[str, str]] = {
    "C": ocf.DATA_BLUE,
    "CD": ocf.BRAND_ORANGE,
    "LQ": ocf.DATA_GREEN,
    "PF": ocf.DATA_SKY,
}
ARM_LIGHT: Final[dict[str, str]] = {
    "C": ocf.DATA_BLUE_LIGHT,
    "CD": ocf.BRAND_ORANGE_LIGHT,
    "LQ": ocf.DATA_GREEN_LIGHT,
}
ARM_TITLES: Final[dict[str, str]] = {
    "C": "C: constant 5e-4, best epoch (control)",
    "CD": "CD: cosine 5e-4 to 5e-6 over 60 epochs, last epoch",
    "LQ": "LQ: constant 1.25e-4, best epoch",
    "PF": "PF: stage 1 fixed at C's seed 0",
}
WINTER_REFIT: Final[str] = "2026-02"
SUMMER_REFIT: Final[str] = "2026-06"
LOSS_REFIT: Final[str] = "2026-02"
FAN_HEIGHT_PX: Final[int] = 90


def save(*, chart: alt.TopLevelMixin, name: str, out_dir: Path) -> None:
    """Write a chart as an optimised SVG to `out_dir` and a PNG to the data folder's `charts/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths.CHART_DIR.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{name}.svg"
    chart.save(svg)
    chart.save(paths.CHART_DIR / f"{name}.png", scale_factor=1.0)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)],
        check=False,
    )
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().split("\n")))
    size = svg.stat().st_size
    if size >= 500_000:
        msg = f"{name}.svg is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def intervals_panel(*, primary: pl.DataFrame, statistic: str, group: str) -> charts.Panel:
    """Return the interval chart of one statistic at one group, held-in and held-out."""
    frame = primary.filter(pl.col("group") == group).select(
        "arm",
        "scope",
        value=statistic,
        low=f"{statistic}_lower",
        high=f"{statistic}_upper",
    )
    reference = 1.0 if statistic == "R" else 0.0
    base = alt.Chart(frame)
    y = alt.Y("arm:N", title=None, sort=["CD", "LQ"])
    colour = alt.Color(
        "scope:N",
        scale=alt.Scale(domain=["held_in", "held_out"], range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]),
        legend=alt.Legend(title=None, orient="top"),
    )
    offset = alt.YOffset("scope:N")
    title = {
        "R": "R: seed SD of CRPS, arm over control (below 1: spread shrinks)",
        "d": "d: change in mean single-seed CRPS, points of capacity",
        "D": "D20: change in CRPS of the 20-seed served forecast, points of capacity",
    }[statistic]
    rules = base.mark_rule(aria=False, strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("low:Q", title=title, scale=alt.Scale(zero=False)),
        x2="high:Q",
        y=y,
        yOffset=offset,
        color=colour,
    )
    dots = base.mark_point(aria=False, filled=True, size=50).encode(  # ty: ignore[unresolved-attribute]
        x="value:Q", y=y, yOffset=offset, color=colour
    )
    zero = (
        alt.Chart(pl.DataFrame({"x": [reference]}))
        .mark_rule(aria=False, strokeDash=[4, 3], color=ocf.BLACK_1)
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(rules, dots, zero).properties(
        width=WIDTH_PX - 40,
        height=70,
        title=paths.GROUP_TITLES[group],
    )


def strip_panel(*, scores: pl.DataFrame, group: str) -> charts.Panel:
    """Return each seed's single-seed CRPS by arm and refit, for one group."""
    frame = scores.filter((pl.col("group") == group) & (pl.col("scope") == "held_in"))
    return (
        alt.Chart(frame, title=paths.GROUP_TITLES[group])
        .mark_point(aria=False, filled=True, opacity=0.6, size=22)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "crps:Q", title="Single-seed CRPS (points of capacity)", scale=alt.Scale(zero=False)
            ),
            y=alt.Y("refit:N", title=None),
            yOffset=alt.YOffset("arm:N"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=list(paths.SCORED_ARMS),
                    range=[ARM_COLOURS[a] for a in paths.SCORED_ARMS],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(width=WIDTH_PX - 40, height=110)
    )


def pick_example(*, refit: str) -> tuple[score.RefitRows, int, np.datetime64, np.ndarray]:
    """Return arm C's median-CRPS signed-MW Primary and origin at a refit, from arm C alone.

    Returns:
        The refit's rows, the row index of the chosen Primary in the layout's primary order, the
        origin (the contract's 12:00 UTC), and arm C's quantiles (seeds, rows, 11).
    """
    info = score.build_layout(refits=[refit], smoke=False)[0]
    q, _ = score.load_seeds(arm="C", info=info, seeds=list(paths.seeds_of(arm="C", refit=refit)))
    served = score.served_of(q=q)
    crps = score.crps_rows(y=info.y, q=served)
    day_ahead = (info.lead_days < 1.0) & (info.group == 0)
    origins = info.keys["power_fcst_init_time"].to_numpy()
    frame = pl.DataFrame(
        {"primary": info.primary[day_ahead], "origin": origins[day_ahead], "crps": crps[day_ahead]}
    )
    cells = (
        frame.group_by("primary", "origin")
        .agg(crps=pl.col("crps").mean())
        .sort("primary", "origin")
    )
    target = float(cells["crps"].median())  # ty: ignore[invalid-argument-type]
    chosen = (
        cells.with_columns((pl.col("crps") - target).abs().alias("gap"))
        .sort("gap")
        .row(0, named=True)
    )
    return info, int(chosen["primary"]), chosen["origin"], q


def trajectory(*, arm: str, info: score.RefitRows, primary: int, origin: np.datetime64) -> dict:
    """Return one arm's seeds and truth for one Primary and origin, over the whole horizon."""
    q, _ = score.load_seeds(
        arm=arm, info=info, seeds=list(paths.seeds_of(arm=arm, refit=info.refit))
    )
    rows = (info.primary == primary) & (info.keys["power_fcst_init_time"].to_numpy() == origin)
    hours = ((info.keys["valid_time"].to_numpy()[rows] - origin) / np.timedelta64(1, "h")).astype(
        np.float64
    )
    return {"hours": hours, "y": info.y[rows], "q": q[:, rows, :]}


def band_layers(
    *, frame: pl.DataFrame, colour: str, light: str, width: int, height: int
) -> charts.Panel:
    """Return a served forecast's 90% band, 50% band, and median over observed power."""
    x = alt.X("hours:Q", title="Hours after the forecast origin", scale=alt.Scale(nice=False))
    wide = (
        alt.Chart(frame)
        .mark_area(aria=False, opacity=0.35, color=light)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=alt.Y("q05:Q", title="Share of capacity (%)", scale=alt.Scale(zero=False)),
            y2="q95:Q",
        )
    )
    narrow = (
        alt.Chart(frame)
        .mark_area(aria=False, opacity=0.6, color=light)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y="q25:Q", y2="q75:Q"
        )
    )
    median = (
        alt.Chart(frame).mark_line(aria=False, strokeWidth=1.6, color=colour).encode(x=x, y="q50:Q")  # ty: ignore[unresolved-attribute]
    )  # ty: ignore[unresolved-attribute]
    truth = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_line(aria=False, strokeWidth=1.2, color=ocf.BLACK_1)
        .encode(x=x, y="y:Q")
    )
    return alt.layer(wide, narrow, median, truth).properties(width=width, height=height)


def served_frame(*, data: dict, day_only: bool) -> pl.DataFrame:
    """Return a trajectory's 20-seed served forecast (and truth) as a table, optionally day 1 only."""
    served = score.served_of(q=data["q"])
    frame = pl.DataFrame(
        {
            "hours": data["hours"],
            "y": data["y"],
            **{
                f"q{n}": served[:, i]
                for n, i in (("05", 1), ("25", 3), ("50", 5), ("75", 7), ("95", 9))
            },
        }
    )
    return frame.filter(pl.col("hours") < 24) if day_only else frame


def loss_panel(*, arm: str, stage: str, seeds: list[int], refit: str) -> charts.Panel:
    """Return the loss per epoch of one arm and stage, with the kept epoch marked."""
    curves, marks = [], []
    for seed in seeds:
        path = paths.history_path(arm=arm, stage=stage, refit=refit, seed=seed)
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        for r in record["records"]:
            curves.append(
                {
                    "epoch": r["epoch"],
                    "loss": r["train_loss"],
                    "kind": "Training loss",
                    "seed": seed,
                }
            )
            curves.append(
                {"epoch": r["epoch"], "loss": r["val_nll"], "kind": "Validation loss", "seed": seed}
            )
            if r["kept"]:
                marks.append(
                    {"epoch": r["epoch"], "loss": r["val_nll"], "kind": "Kept epoch", "seed": seed}
                )
    title = f"Arm {arm}, stage {stage}"
    if not curves:
        return (
            alt.Chart(pl.DataFrame({"epoch": [0], "loss": [0.0]}))  # ty: ignore[unresolved-attribute]
            .mark_point(aria=False)
            .encode(x="epoch:Q", y="loss:Q")
            .properties(title=title, width=WIDTH_PX, height=60)
        )
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=["Training loss", "Validation loss"], range=[ocf.DATA_SKY, ocf.DATA_BLUE]
        ),
        legend=alt.Legend(title=None, orient="top"),
    )
    lines = (
        alt.Chart(pl.DataFrame(curves))
        .mark_line(aria=False, strokeWidth=1.3, opacity=0.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(format="d", tickMinStep=1)),
            y=alt.Y("loss:Q", title="Loss (nats)", scale=alt.Scale(zero=False)),
            color=colour,
            detail="seed:N",
        )
    )
    points = (
        alt.Chart(pl.DataFrame(marks))  # ty: ignore[unresolved-attribute]
        .mark_point(aria=False, filled=True, size=40, color=ocf.BRAND_ORANGE)
        .encode(x="epoch:Q", y="loss:Q")
    )
    return alt.layer(lines, points).properties(width=WIDTH_PX, height=110, title=title)


def spread_panel() -> charts.Panel:
    """Return arm PF's within-refit seed SD beside arm C's, per group, at PF's refits."""
    rows = []
    for g, group in enumerate(paths.GROUPS):
        for arm in ("C", "PF"):
            parts = score.load_parts(arm=arm, refits=list(paths.PF_REFITS))
            for p in parts:
                n = len(paths.PF_SEEDS)
                crps = p.crps_block[:n, :, g].sum(axis=1) / p.counts[:, g].sum()
                rows.append(
                    {
                        "group": paths.GROUP_TITLES[group],
                        "arm": arm,
                        "refit": p.refit,
                        "sd": float(crps.std(ddof=1)),
                    }
                )
    return (
        alt.Chart(pl.DataFrame(rows))
        .mark_bar(aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("arm:N", title=None, sort=["C", "PF"]),
            y=alt.Y("sd:Q", title="Seed SD of single-seed CRPS (points)"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["C", "PF"], range=[ARM_COLOURS["C"], ARM_COLOURS["PF"]]),
                legend=None,
            ),
            column=alt.Column("refit:N", title=None),
            row=alt.Row("group:N", title=None),
        )
        .properties(width=100, height=70)
    )


def seeds_panel(*, per_arm: pl.DataFrame, group: str) -> charts.Panel:
    """Return served CRPS against the number of seeds averaged, per arm, held-in."""
    sizes = {1: "mean_single_crps", 3: "expected_served_crps_3_seeds", 5: "expected_served_crps_5_seeds",
             10: "expected_served_crps_10_seeds", 20: "served_crps_all_seeds"}  # fmt: skip
    frame = per_arm.filter((pl.col("group") == group) & (pl.col("scope") == "held_in"))
    rows = []
    for arm in paths.SCORED_ARMS:
        for n, metric in sizes.items():
            hit = frame.filter((pl.col("arm") == arm) & (pl.col("metric") == metric))
            if hit.height:
                rows.append({"arm": arm, "seeds": n, "crps": float(hit["value"][0])})
    return (
        alt.Chart(pl.DataFrame(rows), title=paths.GROUP_TITLES[group])
        .mark_line(aria=False, point=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "seeds:Q",
                title="Seeds averaged",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(values=[1, 3, 5, 10, 20], format="d"),
            ),
            y=alt.Y("crps:Q", title="CRPS (points of capacity)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=list(paths.SCORED_ARMS),
                    range=[ARM_COLOURS[a] for a in paths.SCORED_ARMS],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(width=WIDTH_PX - 40, height=120)
    )


def example_figures(*, out_dir: Path, arms: list[str]) -> None:
    """Draw the fan, day-ahead, and 14-day figures from the two example days."""
    fans, days, horizons = [], [], []
    for season, refit in (("winter", WINTER_REFIT), ("summer", SUMMER_REFIT)):
        info, primary, origin, _ = pick_example(refit=refit)
        label = info.labels[np.flatnonzero(info.primary == primary)[0]]
        for arm in arms:
            data = trajectory(arm=arm, info=info, primary=primary, origin=origin)
            day = data["hours"] < 24
            seeds_frame = pl.concat(
                pl.DataFrame({"hours": data["hours"][day], "q50": data["q"][s, day, 5], "seed": s})
                for s in range(data["q"].shape[0])
            )
            fan = alt.layer(
                alt.Chart(seeds_frame)
                .mark_line(aria=False, strokeWidth=0.8, opacity=0.5, color=ARM_COLOURS[arm])
                .encode(  # ty: ignore[unresolved-attribute]
                    x=alt.X("hours:Q", title="Hours after the forecast origin"),
                    y=alt.Y("q50:Q", title="q50 (% of capacity)", scale=alt.Scale(zero=False)),
                    detail="seed:N",
                ),
                alt.Chart(pl.DataFrame({"hours": data["hours"][day], "y": data["y"][day]}))
                .mark_line(aria=False, color=ocf.BLACK_1)
                .encode(x="hours:Q", y="y:Q"),  # ty: ignore[unresolved-attribute]
            ).properties(
                width=WIDTH_PX,
                height=FAN_HEIGHT_PX,
                title=f"{ARM_TITLES[arm]} - {season}, Primary {label}",
            )
            fans.append(fan)
            days.append(
                band_layers(
                    frame=served_frame(data=data, day_only=True),
                    colour=ARM_COLOURS[arm],
                    light=ARM_LIGHT.get(arm, ocf.DATA_SKY),
                    width=WIDTH_PX,
                    height=FAN_HEIGHT_PX + 20,
                ).properties(title=f"{ARM_TITLES[arm]} - {season}")
            )
            if season == "summer":
                horizons.append(
                    band_layers(
                        frame=served_frame(data=data, day_only=False),
                        colour=ARM_COLOURS[arm],
                        light=ARM_LIGHT.get(arm, ocf.DATA_SKY),
                        width=WIDTH_PX,
                        height=FAN_HEIGHT_PX + 20,
                    ).properties(title=ARM_TITLES[arm])
                )
    caption = (
        "One signed-MW Primary and one day per season, chosen from arm C alone as the one whose "
        "day-ahead CRPS is closest to the median. Black: observed power."
    )
    save(
        chart=charts.figure(panels=fans, number=3, title="How far the 20 seeds' day-ahead medians spread, by arm",
                            subtitle=[caption, "Coloured lines: q50 of each of 20 seeds."], figure_planning=None),
        name="q50_fan", out_dir=out_dir,
    )  # fmt: skip
    save(
        chart=charts.figure(panels=days, number=4, title="The day-ahead forecast of the 20-seed average, by arm",
                            subtitle=[caption, "Line: median; dark band: 50% interval; light band: 90% interval."], figure_planning=None),
        name="day_ahead", out_dir=out_dir,
    )  # fmt: skip
    save(
        chart=charts.figure(panels=horizons, number=5, title="The 14-day forecast of the 20-seed average, by arm",
                            subtitle=[caption, "One summer origin; the forecast spans 14 days."], figure_planning=None),
        name="horizon", out_dir=out_dir,
    )  # fmt: skip


def main() -> None:
    """Draw and save the figures; record any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DOCS_DIR)
    parser.add_argument("--smoke", action="store_true", help="draw from the smoke run's files only")
    parser.add_argument("--loss-refit", default=LOSS_REFIT)
    args = parser.parse_args()
    try:
        out_dir = args.out_dir
        primary = pl.read_csv(paths.SCORE_DIR / "primary.csv") if not args.smoke else None
        if primary is not None:
            panels = [
                intervals_panel(primary=primary, statistic=s, group=g)
                for s in ("R", "d", "D")
                for g in paths.GROUPS
            ]
            save(chart=charts.figure(panels=panels, number=1, title="Seed-spread ratio and CRPS change of each candidate arm against the control",
                                     subtitle=["Dot: estimate; bar: bias-corrected and accelerated interval (98.75% held-in, 95% held-out). Dashed line: no change."],
                                     figure_planning=None), name="intervals", out_dir=out_dir)  # fmt: skip
            scores = pl.read_csv(paths.SCORE_DIR / "seed_scores.csv")
            save(chart=charts.figure(panels=[strip_panel(scores=scores, group=g) for g in paths.GROUPS], number=2,
                                     title="Each seed's single-seed CRPS, by arm and refit",
                                     subtitle=["Dot: one seed's CRPS over the refit's headline rows, in points of capacity."],
                                     figure_planning=None), name="seed_crps", out_dir=out_dir)  # fmt: skip
            per_arm = pl.read_csv(paths.SCORE_DIR / "per_arm.csv")
            save(chart=charts.figure(panels=[seeds_panel(per_arm=per_arm, group=g) for g in paths.GROUPS], number=6,
                                     title="Averaging more seeds lowers the CRPS of each arm",
                                     subtitle=["Expected CRPS of an n-seed served forecast, pooled over the four held-in refits."],
                                     figure_planning=None), name="served_vs_seeds", out_dir=out_dir)  # fmt: skip
            save(chart=charts.figure(panels=[spread_panel()], number=7, title="Arm PF's seed spread beside arm C's",
                                     subtitle=["Seeds 0 to 9 of each arm at the two refits of arm PF."], figure_planning=None),
                 name="pf_spread", out_dir=out_dir)  # fmt: skip
            example_figures(out_dir=out_dir, arms=list(paths.SCORED_ARMS))
        loss_panels = [
            loss_panel(arm=a, stage=s, seeds=[0, 1, 2], refit=args.loss_refit)
            for a, stages in (
                ("C", ("pre", "step2", "ft")),
                ("CD", ("pre", "step2", "ft")),
                ("LQ", ("pre",)),
            )
            for s in stages
        ]
        save(chart=charts.figure(panels=loss_panels, number=8, title="Training and validation loss per epoch of each training stage",
                                 subtitle=[f"Seeds 0 to 2 at the {args.loss_refit} refit; the orange dot marks the epoch kept."], figure_planning=None),
             name="losses", out_dir=out_dir)  # fmt: skip
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="charts", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
