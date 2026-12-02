# ruff: noqa: E501
"""Experiment 735 part 2: the figures of the write-up, from the scorer's outputs (CPU only).

README. The figures are drawn from the scorer's outputs and the stored forecasts. Run after
`e00735b_score.py` and `e00735b_report.py --part audit`, with the experiment folders on `PYTHONPATH`
(source `ml-experiments/00524*/env.sh`) and inside a memory-capped `systemd-run` scope. It reads
`scores/readings.csv`, `scores/per_primary_c1.csv`, the stored forecasts under
`arms/k1_<arm>_sp1/work/fits/P5/`, the loss histories under `arms/k1_<arm>_sp1/work/history*`, and
the cleaned power through part 1's scorer context, and writes SVG files into the experiment's docs
folder (given by `--out`). Optimise each file afterwards with `npx svgo@4 --multipass --precision=1
--final-newline`.

Colours come from `plotting.ocf_theme` and are set explicitly (Brand Orange for the arm with the
real columns, Data Blue for the control, Data Sky for the shifted-calendar twin, Data Purple for the
permuted-coast twin). The charts are 680 pixels wide (the docs text column). Only substation demand
and forecasts are drawn (no NGED metered generator), so calendar dates may appear on the axes.

Figures: `headline` (the planned readings with intervals and the predicted ranges), `windows` (SKE
minus R1 and SKE minus SKE-S21 by school window), `per_primary` (C1 for each Primary), `day_ahead`
(day-ahead forecasts of R1 and SKE at one Primary in a winter and a summer school holiday),
`horizon` (the 14-day forecast of one origin), and `losses` (training and validation loss against
epoch, stages 1 to 3).
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00735b_score as score  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl

s1 = score.s1
win = score.win
ROOT: Final[Path] = score.ROOT
WIDTH: Final = 560
ORANGE, BLUE, SKY, PURPLE, GREEN = "#FF4901", "#306BFF", "#10C5F7", "#B701FF", "#17E58F"
GREY: Final = "#888888"
ARM_COLOURS: Final = {"R1": BLUE, "SKE": ORANGE, "SKE-S21": SKY, "SKE-CP": PURPLE}
FIGURE_PRIMARY: Final = "D9"
"""The Primary of the forecast examples: the one nearest the coast, a signed-MW Primary, chosen before its forecasts were drawn."""
WINTER_ORIGIN: Final = datetime(2025, 12, 19, 12, tzinfo=UTC)
"""Friday 2025-12-19 at 12:00 UTC: the school term ended that day, so the target day is the first Saturday of the Christmas holiday."""
SUMMER_ORIGIN: Final = datetime(2026, 5, 26, 12, tzinfo=UTC)
"""Tuesday 2026-05-26 at 12:00 UTC: the target day is the Wednesday of the May half-term."""
LOSS_MONTH: Final = "2026-01"
LOSS_SEED: Final = 0


def wrap(*lines: str) -> list[str]:
    """Return the text lines as they are (a helper so every title is a list of lines)."""
    return list(lines)


def headline(*, readings: pl.DataFrame, path: Path) -> None:
    """Draw the planned readings and the placebo readings with their intervals, and the predicted ranges."""
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    rows = [
        ("C1 six signed-MW Primaries", "C1 six", "planned, 99% interval", (-0.10, -0.03)),
        ("C1 eight MVA-only Primaries", "C1 eight", "planned, 99% interval", (-0.10, -0.03)),
        ("C2 six signed-MW Primaries", "C2 six", "planned, 99% interval", (-0.08, -0.02)),
        ("C2 eight MVA-only Primaries", "C2 eight", "planned, 99% interval", (-0.08, -0.02)),
        ("C3 4 coastal Primaries", "C3", "planned, 99% interval", (-0.05, 0.0)),
        (
            "C3 3 inland Primaries (placebo)",
            "inland C3",
            "placebo or descriptive, 95% interval",
            None,
        ),
        ("SKE-S21 minus R1, six", "S21-R1 six", "placebo or descriptive, 95% interval", None),
        ("SKE-S21 minus R1, eight", "S21-R1 eight", "placebo or descriptive, 95% interval", None),
        ("SKE-CP minus R1, 4 coastal", "CP-R1", "placebo or descriptive, 95% interval", None),
    ]
    labels = [r[0] for r in rows]
    data = []
    bands = []
    for label, name, kind, predicted in rows:
        r = readings.filter(pl.col("name") == name).row(0, named=True)
        data.append(
            {
                "reading": label,
                "kind": kind,
                "estimate": r["estimate"],
                "lower": r["lower"],
                "upper": r["upper"],
            }
        )
        if predicted is not None:
            bands.append({"reading": label, "lo": predicted[0], "hi": predicted[1]})
    frame = pl.DataFrame(data)
    band = (
        alt.Chart(pl.DataFrame(bands))  # ty: ignore[unresolved-attribute]
        .mark_rect(color=GREEN, opacity=0.35, height=16)
        .encode(
            x="lo:Q",
            x2="hi:Q",
            y=alt.Y("reading:N", sort=labels, title=None, axis=alt.Axis(labelLimit=240)),
        )
    )
    base = alt.Chart(frame).encode(
        y=alt.Y("reading:N", sort=labels, title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=["planned, 99% interval", "placebo or descriptive, 95% interval"],
                range=[ORANGE, BLUE],
            ),
            legend=alt.Legend(orient="top", title=None, labelLimit=300, symbolType="circle"),
        ),
    )
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color="#333", strokeDash=[4, 3])
        .encode(x="x:Q")
    )  # ty: ignore[unresolved-attribute]
    chart = (
        band
        + base.mark_rule(strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "lower:Q",
                title="CRPS, arm minus reference (points of capacity; negative is better)",
            ),
            x2="upper:Q",
        )  # ty: ignore[unresolved-attribute]
        + base.mark_point(filled=True, size=70).encode(x="estimate:Q")  # ty: ignore[unresolved-attribute]
        + zero
    )
    chart.properties(
        width=WIDTH - 200,
        height=24 * len(rows),
        title=alt.TitleParams(
            "The school and coast columns did not lower CRPS in any planned reading",
            subtitle=wrap(
                "CRPS at days 1 to 10 on the school-window rows of the 8 held-in refit months; 3 seeds.",
                "Dot: estimate. Line: interval from the two-level bootstrap. Dashed line: no difference.",
                "Green band: the range predicted before any fit (P1, P2, P3).",
                "C1 is SKE minus R1, C2 is SKE minus SKE-S21, and C3 is SKE minus SKE-CP.",
            ),
            subtitleFontSize=11,
        ),
    ).save(str(path))


def windows(*, readings: pl.DataFrame, path: Path) -> None:
    """Draw SKE minus R1 and SKE minus SKE-S21 by school window, at the six and the eight, with 95% intervals."""
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    order = [
        "school: 7 to 4 days before", "school: 3 to 1 days before", "school: first weekend", "school: rest of block",
        "school: first 3 days after", "school: 4 to 7 days after", "ordinary days",
    ]  # fmt: skip
    names = {
        "school: 7 to 4 days before": "7 to 4 days before",
        "school: 3 to 1 days before": "3 to 1 days before",
        "school: first weekend": "first weekend",
        "school: rest of block": "rest of the holiday",
        "school: first 3 days after": "first 3 days after",
        "school: 4 to 7 days after": "4 to 7 days after",
        "ordinary days": "ordinary days",
    }
    contrast = {"SKE - R1": "SKE minus R1 (C1)", "SKE - SKE-S21": "SKE minus SKE-S21 (C2)"}
    frame = (
        readings.filter(
            pl.col("tag").is_in(list(contrast))
            & pl.col("group").is_in(["six", "eight"])
            & pl.col("window").is_in(order)
        )
        .with_columns(
            window_label=pl.col("window").replace_strict(names),
            contrast=pl.col("tag").replace_strict(contrast),
            group_label=pl.col("group").replace_strict(
                {"six": "Six signed-MW Primaries", "eight": "Eight MVA-only Primaries"}
            ),
        )
        .select("group_label", "window_label", "contrast", "estimate", "lower", "upper")
    )
    labels = [names[o] for o in order]
    base = alt.Chart(frame).encode(
        y=alt.Y("window_label:N", sort=labels, title=None),
        yOffset=alt.YOffset("contrast:N"),
        color=alt.Color(
            "contrast:N",
            scale=alt.Scale(domain=list(contrast.values()), range=[ORANGE, SKY]),
            legend=alt.Legend(orient="top", title=None),
        ),
    )
    layer = (
        base.mark_rule(strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "lower:Q",
                title="CRPS, SKE minus reference (points of capacity; negative is better)",
            ),
            x2="upper:Q",
        )  # ty: ignore[unresolved-attribute]
        + base.mark_point(filled=True, size=50).encode(x="estimate:Q")  # ty: ignore[unresolved-attribute]
        + alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(color="#333", strokeDash=[4, 3])
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )
    chart = (
        layer.properties(width=WIDTH - 130, height=200)
        .facet(
            row=alt.Row(
                "group_label:N",
                title=None,
                sort=["Six signed-MW Primaries", "Eight MVA-only Primaries"],
            )
        )
        .properties(
            title=alt.TitleParams(
                "The school columns scored worst at the start of a school holiday",
                subtitle=wrap(
                    "Dot: estimate. Line: 95% interval, not corrected for the 7 windows.",
                    "Windows read after the scores were seen. Days 1 to 10, 8 held-in refit months, 3 seeds.",
                    "Each window is a share of the school-window rows (first weekend 7%).",
                    "The first weekend is the largest window for C1 at the six and for C2;",
                    "at the eight, 3 to 1 days before is larger.",
                ),
                subtitleFontSize=11,
            )
        )
    )
    chart.save(str(path))


def per_primary(*, per: pl.DataFrame, path: Path) -> None:
    """Draw the C1 reading of each Primary with its 95% interval."""
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    c1 = per.filter(pl.col("contrast") == "C1").with_columns(
        group=pl.col("group").replace_strict(
            {
                "six signed-MW": "six signed-MW",
                "eight MVA-only": "eight MVA-only",
                "reported only": "reported beside the groups (D15, D18)",
            }
        )
    )
    order = c1.sort("estimate")["primary"].to_list()
    base = alt.Chart(c1).encode(
        y=alt.Y("primary:N", sort=order, title=None),
        color=alt.Color(
            "group:N",
            scale=alt.Scale(
                domain=["six signed-MW", "eight MVA-only", "reported beside the groups (D15, D18)"],
                range=[BLUE, ORANGE, GREY],
            ),
            legend=alt.Legend(orient="top", title=None, columns=1, labelLimit=400),
        ),
    )
    chart = (
        base.mark_rule(strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
            x=alt.X(
                "lower:Q",
                title="CRPS, SKE minus R1 (points of capacity; negative is better)",
                scale=alt.Scale(domain=[-1.6, 1.0]),
            ),
            x2="upper:Q",
        )  # ty: ignore[unresolved-attribute]
        + base.mark_point(filled=True, size=60).encode(x="estimate:Q")  # ty: ignore[unresolved-attribute]
        + alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(color="#333", strokeDash=[4, 3])
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )
    chart.properties(
        width=WIDTH - 60,
        height=18 * 16,
        title=alt.TitleParams(
            "No Primary gained from the school and coast columns beyond noise",
            subtitle=wrap(
                "C1 on the school-window rows at days 1 to 10, 8 held-in refit months, 3 seeds.",
                "Dot: estimate. Line: 95% interval from the two-level bootstrap. Dashed line: no difference.",
            ),
            subtitleFontSize=11,
        ),
    ).save(str(path))


def forecasts_of(*, arm: str, month: str, seed: int = 0) -> pl.DataFrame:
    """Return one fit's contract rows (12:00 origins, quantiles in MW)."""
    return s1.contract_from_fit(path=s1.fit_path(root=ROOT, arm=arm, month=month, seed=seed))


def band_frames(
    *,
    ctx: s1.Context,
    tsid: int,
    origin: datetime,
    hours: tuple[float, float],
    arms: tuple[str, ...],
) -> pl.DataFrame:
    """Return quantiles and actuals, in points of capacity, for one Primary and one origin.

    The result covers a window of lead hours.
    """
    import e00668_score_lib as lib  # ty: ignore[unresolved-import]

    month = f"{origin.year}-{origin.month:02d}"
    row = int(ctx.row_of_tsid[tsid])
    scale = 100.0 / ctx.cap[row]
    parts = []
    for arm in arms:
        f = forecasts_of(arm=arm, month=month).filter(
            (pl.col("time_series_id") == tsid) & (pl.col("power_fcst_init_time") == origin)
        )
        f = f.filter(
            (pl.col("valid_time") >= origin + timedelta(hours=hours[0]))
            & (pl.col("valid_time") < origin + timedelta(hours=hours[1]))
        ).sort("valid_time")
        assert f.height > 0, (arm, month, origin)
        vidx = lib.grid_index(times=f["valid_time"])
        y = ctx.padded_grid(last=int(vidx.max()))[row, vidx] * scale
        parts.append(
            f.select(
                "valid_time", *[pl.col(c) * scale for c in ("q05", "q25", "q50", "q75", "q95")]
            ).with_columns(arm=pl.lit(arm), actual=pl.Series(y))
        )
    return pl.concat(parts).with_columns(
        local=pl.col("valid_time").dt.convert_time_zone("Europe/London").dt.replace_time_zone(None)
    )


def day_ahead(*, ctx: s1.Context, tsid: int, path: Path) -> None:
    """Draw the day-ahead forecast of R1 and SKE for two days.

    The days are the first Saturday of the Christmas holiday and a day of the May half-term.
    """
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    frames = []
    for label, origin in (("Christmas 2025", WINTER_ORIGIN), ("May 2026 half-term", SUMMER_ORIGIN)):
        f = band_frames(ctx=ctx, tsid=tsid, origin=origin, hours=(12.0, 36.0), arms=("R1", "SKE"))
        day = origin.date() + timedelta(days=1)
        f = f.filter(pl.col("local").dt.date() == day)
        frames.append(f.with_columns(panel=pl.lit(label) + pl.lit(": ") + pl.col("arm")))
    frame = pl.concat(frames).with_columns(
        hour=(pl.col("local").dt.hour().cast(pl.Float64) + pl.col("local").dt.minute() / 60.0)
    )
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values())),
        legend=None,
    )
    base = alt.Chart(frame).encode(
        x=alt.X(
            "hour:Q",
            title="Hour of the local day",
            axis=alt.Axis(values=[0, 6, 12, 18, 24]),
            scale=alt.Scale(domain=[0, 24]),
        )
    )
    wide = base.mark_area(opacity=0.18).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("q05:Q", title="% of capacity", scale=alt.Scale(zero=False)),
        y2="q95:Q",
        color=colour,
    )  # ty: ignore[unresolved-attribute]
    narrow = base.mark_area(opacity=0.35).encode(y="q25:Q", y2="q75:Q", color=colour)  # ty: ignore[unresolved-attribute]
    median = base.mark_line(strokeWidth=2).encode(y="q50:Q", color=colour)  # ty: ignore[unresolved-attribute]
    actual = base.mark_line(color="#222", strokeWidth=1.2, strokeDash=[3, 2]).encode(y="actual:Q")  # ty: ignore[unresolved-attribute]
    chart = (
        (wide + narrow + median + actual)
        .properties(width=WIDTH - 150, height=100)
        .facet(
            row=alt.Row(
                "panel:N",
                title=None,
                header=alt.Header(
                    labelAngle=0, labelAlign="left", labelFontSize=11, labelLimit=400
                ),
            )
        )
        .properties(
            title=alt.TitleParams(
                f"Day-ahead forecasts of R1 and SKE at Primary {FIGURE_PRIMARY} in two school holidays",
                subtitle=wrap(
                    "Line: median forecast (blue R1, orange SKE). Dark band: 50% interval. Light band: 90% interval.",
                    "Dashed black line: actual demand. Origin 12:00 UTC the day before, seed 0.",
                    "Target days: Saturday 2025-12-20 (first day of the Christmas holiday), Wednesday 2026-05-27.",
                ),
                subtitleFontSize=11,
            )
        )
    )
    chart.save(str(path))


def horizon(*, ctx: s1.Context, tsid: int, path: Path) -> None:
    """Draw the full 14-day forecast of one origin for R1 and SKE."""
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    f = band_frames(
        ctx=ctx, tsid=tsid, origin=WINTER_ORIGIN, hours=(0.0, 14 * 24.0), arms=("R1", "SKE")
    )
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values())),
        legend=None,
    )
    base = alt.Chart(f).encode(
        x=alt.X(
            "local:T",
            title="Local time (2025-12-19 12:00 to 2026-01-02 12:00)",
            axis=alt.Axis(format="%d %b", tickCount=14),
        )
    )
    wide = base.mark_area(opacity=0.18).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("q05:Q", title="% of capacity", scale=alt.Scale(zero=False)),
        y2="q95:Q",
        color=colour,
    )  # ty: ignore[unresolved-attribute]
    narrow = base.mark_area(opacity=0.35).encode(y="q25:Q", y2="q75:Q", color=colour)  # ty: ignore[unresolved-attribute]
    median = base.mark_line(strokeWidth=1.5).encode(y="q50:Q", color=colour)  # ty: ignore[unresolved-attribute]
    actual = base.mark_line(color="#222", strokeWidth=1.0, strokeDash=[3, 2]).encode(y="actual:Q")  # ty: ignore[unresolved-attribute]
    chart = (
        (wide + narrow + median + actual)
        .properties(width=WIDTH - 90, height=130)
        .facet(
            row=alt.Row(
                "arm:N",
                title=None,
                header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=11),
            )
        )
        .properties(
            title=alt.TitleParams(
                f"The 14-day forecast from one origin at Primary {FIGURE_PRIMARY}: bands widen with lead time",
                subtitle=wrap(
                    "Origin 12:00 UTC on 2025-12-19, the last day of term (the holiday starts on Saturday 2025-12-20); seed 0, refit month 2025-12.",
                    "Line: median. Dark band: 50% interval. Light band: 90% interval.",
                    "Dashed black line: actual demand (% of capacity).",
                ),
                subtitleFontSize=11,
            )
        )
    )
    chart.save(str(path))


def losses(*, path: Path) -> None:
    """Draw training and validation loss against epoch, per arm and stage.

    The chart is for one fold and one seed, with the stored epoch marked.
    """
    import altair as alt
    import plotting.ocf_theme  # noqa: F401

    rows: list[dict] = []
    marks: list[dict] = []
    for arm in ARM_COLOURS:
        base = ROOT / "arms" / f"k1_{arm}_sp1" / "work"
        for stage, rel in (
            ("Stage 1 (ERA5 and CAMS pre-training)", f"history_pre/{LOSS_MONTH}_s{LOSS_SEED}.json"),
            (
                "Stage 2 (fresh mixer, encoders frozen)",
                f"history_step2/{LOSS_MONTH}_s{LOSS_SEED}.json",
            ),
            ("Stage 3 (fine-tuning)", f"history/{LOSS_MONTH}_d0_s{LOSS_SEED}.json"),
        ):
            rec = json.loads((base / rel).read_text())
            hist = rec["history"]
            stored = int(rec["stored_epoch"])
            assert (
                abs(
                    hist[stored - 1]["val_nll"]
                    - float(rec.get("val_nll", rec.get("val_nll_in_log")))
                )
                < 1e-5
            ), (arm, rel)
            epochs = int(rec.get("epochs_in_log", rec["epochs_run"]))
            for i, h in enumerate(hist[:epochs], start=1):
                rows.append(
                    {
                        "stage": stage,
                        "arm": arm,
                        "epoch": i,
                        "loss": h["train_nll_unweighted"],
                        "kind": "training",
                    }
                )
                rows.append(
                    {
                        "stage": stage,
                        "arm": arm,
                        "epoch": i,
                        "loss": h["val_nll"],
                        "kind": "validation",
                    }
                )
            marks.append(
                {
                    "stage": stage,
                    "arm": arm,
                    "epoch": stored,
                    "loss": hist[stored - 1]["val_nll"],
                    "kind": "validation",
                }
            )
    frame, mark = pl.DataFrame(rows), pl.DataFrame(marks)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=list(ARM_COLOURS), range=list(ARM_COLOURS.values())),
        legend=alt.Legend(orient="top", title=None),
    )
    panels = []
    for stage in dict.fromkeys(frame["stage"].to_list()):
        sub, sub_mark = (
            frame.filter(pl.col("stage") == stage),
            mark.filter(pl.col("stage") == stage),
        )
        top = float(
            np.quantile(sub["loss"].to_numpy(), 0.9 if not stage.startswith("Stage 3") else 1.0)
        ) + (0.0 if not stage.startswith("Stage 3") else 0.003)
        bottom = float(sub["loss"].min())  # ty: ignore[invalid-argument-type]
        scale = alt.Scale(domain=[bottom - 0.01, top])
        line_layer = (
            alt.Chart(sub)  # ty: ignore[unresolved-attribute]
            .mark_line(strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("epoch:Q", title="Epoch"),
                y=alt.Y("loss:Q", title="Negative log-likelihood", scale=scale),
                color=colour,
                strokeDash=alt.StrokeDash(
                    "kind:N",
                    scale=alt.Scale(domain=["validation", "training"], range=[[1, 0], [4, 3]]),
                    legend=alt.Legend(orient="top", title=None),
                ),
            )
        )
        point_layer = (
            alt.Chart(sub_mark)  # ty: ignore[unresolved-attribute]
            .mark_point(
                filled=True, size=80, shape="diamond", stroke="#222", strokeWidth=0.8, clip=True
            )
            .encode(x="epoch:Q", y=alt.Y("loss:Q", scale=scale), color=colour)
        )  # ty: ignore[unresolved-attribute]
        panels.append(
            alt.layer(line_layer, point_layer).properties(
                width=WIDTH - 90,
                height=120,
                title=alt.TitleParams(stage, anchor="start", fontSize=11),
            )
        )
    final = (
        alt.vconcat(*panels)
        .resolve_scale(color="shared", strokeDash="shared")
        .properties(
            title=alt.TitleParams(
                f"Training and validation loss by epoch: fold {LOSS_MONTH}, seed {LOSS_SEED}",
                subtitle=wrap(
                    "Solid line: validation loss. Dashed line: training loss.",
                    "Diamond: the epoch whose weights were stored.",
                    "Vertical axes of stages 1 and 2 stop at the 90th percentile of their values.",
                ),
                subtitleFontSize=11,
            )
        )
    )
    final.save(str(path))
    print("loss figure: stored epochs", {f"{m['arm']} {m['stage'][:7]}": m["epoch"] for m in marks})


def main() -> int:
    """Draw the requested figures into `--out`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--only",
        nargs="*",
        default=["headline", "windows", "per_primary", "day_ahead", "horizon", "losses"],
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    readings = pl.read_csv(ROOT / "scores" / "readings.csv", infer_schema_length=None)
    if "headline" in args.only:
        headline(readings=readings, path=out / "headline.svg")
    if "windows" in args.only:
        windows(readings=readings, path=out / "windows.svg")
    if "per_primary" in args.only:
        per_primary(
            per=pl.read_csv(ROOT / "scores" / "per_primary_c1.csv"), path=out / "per_primary.svg"
        )
    if "losses" in args.only:
        losses(path=out / "losses.svg")
    if {"day_ahead", "horizon"} & set(args.only):
        table = win.sites()
        tsid = int(table.filter(pl.col("d_label") == FIGURE_PRIMARY)["time_series_id"][0])
        ctx = s1.make_context()
        if "day_ahead" in args.only:
            day_ahead(ctx=ctx, tsid=tsid, path=out / "day_ahead.svg")
        if "horizon" in args.only:
            horizon(ctx=ctx, tsid=tsid, path=out / "horizon.svg")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
