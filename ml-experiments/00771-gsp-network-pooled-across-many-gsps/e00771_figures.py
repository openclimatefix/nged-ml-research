"""Experiment 771: the figures of the write-up (CPU), drawn to the docs page's text column.

Writes SVG files to `docs/ml-experiments/00771-.../` (run each through `npx svgo@4 --multipass
--precision=1 --final-newline` before committing, and look at the PNG render):

- `contrasts.svg`: the four counted contrasts with their 98.75% intervals;
- `forecasts_day_ahead.svg` and `forecasts_14_day.svg`: one forecast origin of a winter and a
  summer month at Bicker Fen and Walpole, arms O2 and PA, against NGED's telemetry;
- `public_gsps_winter.svg` and `public_gsps_summer.svg`: arm PA's 14-day forecast at 8 public GSPs
  of different size and region, against Elexon settlement data;
- `gsp_map.svg`: the public GSPs by position, coloured by arm PA's CRPS;
- `embeddings.svg`: arm PA's learned GSP embeddings projected to 2 dimensions;
- `loss_curves.svg`: stage A's training and validation loss for one fold and one seed per arm.

GSPs are not generators, so names and calendar dates are shown. Public series are Elexon
settlement data.

Usage: python e00771_figures.py
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import altair as alt
import e00771_common as k
import e00771_control as mine
import e00771_report as report
import e00771_score as score
import e00771_stats as stats
import numpy as np
import polars as pl
import torch
from plotting import ocf_theme as ocf

DOCS: Final[Path] = (
    mine.REPO_DIR / "docs" / "ml-experiments" / "00771-gsp-network-pooled-across-many-gsps"
)
WIDTH: Final[int] = 680
OBSERVED: Final[str] = "#333333"
ARM_COLOURS: Final[dict[str, str]] = {
    "O2": ocf.DATA_BLUE,
    "PN": ocf.DATA_SKY,
    "PA": ocf.DATA_PURPLE,
}
SERIES_NAMES: Final[dict[int, str]] = {28: "Bicker Fen", 27: "Walpole"}
MONTHS: Final[dict[str, str]] = {"winter": "2025-12", "summer": "2025-06"}
LEVELS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
ORIGIN_DAY: Final[int] = 9
N_ADMITTED: Final[int] = 50
LAGS_NOTE: Final[str] = "Lags use 3.5 h latency, not available in operation."


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG into the page's folder."""
    DOCS.mkdir(parents=True, exist_ok=True)
    chart.save(DOCS / name)
    print(f"wrote {DOCS / name}", flush=True)


def admitted_gsps() -> pl.DataFrame:
    """Return the 50 admitted public GSPs, in the order of their embedding rows (summary rank).

    Returns:
        The admission table's admitted rows, sorted by `summary_rank`.

    Raises:
        FileNotFoundError: If the admission table is missing.
        ValueError: If the table does not hold 50 admitted GSPs.
    """
    if not k.ADMISSION_TABLE.exists():
        msg = f"the admission table {k.ADMISSION_TABLE} is missing"
        raise FileNotFoundError(msg)
    table = pl.read_parquet(k.ADMISSION_TABLE).filter(pl.col("admitted")).sort("summary_rank")
    if table.height != N_ADMITTED:
        msg = f"{table.height} admitted GSPs, not {N_ADMITTED}"
        raise ValueError(msg)
    return table


def contrasts() -> None:
    """Draw the four counted contrasts as dots with their 98.75% intervals."""
    verdict = json.loads((score.scores_dir() / "verdict.json").read_text())
    labels = {
        "C1": "PA minus O2, Bicker Fen", "C2": "PA minus O2, Walpole",
        "C3": "PN minus O2, Bicker Fen", "C4": "PN minus O2, Walpole",
    }  # fmt: skip
    frame = pl.DataFrame(
        [
            {"contrast": labels[n], "point": c["point"], "lower": c["lower"], "upper": c["upper"]}
            for n, c in verdict["contrasts"].items()
        ]
    )
    base = alt.Chart(frame).encode(y=alt.Y("contrast:N", sort=list(labels.values()), title=None))
    bars = base.mark_rule(strokeWidth=3, color=ocf.DATA_BLUE).encode(
        x=alt.X("lower:Q", title="CRPS of the pooled arm minus CRPS of O2 (points of capacity)"),
        x2="upper:Q",
    )
    dots = base.mark_point(filled=True, size=90, color=ocf.DATA_BLUE).encode(x="point:Q")
    zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color=OBSERVED).encode(x="x:Q")
    chart = (zero + bars + dots).properties(
        width=WIDTH - 230,
        height=160,
        title=alt.TitleParams(
            "Pooling did not detectably change the CRPS at either NGED GSP",
            subtitle=[
                "Dot: estimate. Line: 98.75% interval from resampling whole months, plus the seed",
                "spread. Rule at 0: same as O2. Smaller (more negative) is better. 20 development",
                "months, 3 seeds.",
            ],
        ),
    )
    save(chart=chart, name="contrasts.svg")


def read_forecast(*, arm: str, month: str, series: int) -> pl.DataFrame:
    """Return an arm's seed-averaged quantiles at one series for one origin of a fold (points)."""
    frames = [
        pl.read_parquet(score.seed_dir(arm=arm) / f"{month}_s{seed}.parquet") for seed in mine.SEEDS
    ]
    origin = datetime(*map(int, month.split("-")), ORIGIN_DAY, 9, tzinfo=UTC)
    keep = [
        f.filter(pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin)
        .sort("valid_time")
        .select("valid_time", *LEVELS)
        for f in frames
    ]
    mean = (
        keep[0]
        .select("valid_time")
        .hstack(
            pl.DataFrame(
                {q: np.mean([f[q].to_numpy() for f in keep], axis=0) * 100 for q in LEVELS}
            )
        )
    )
    return mean.filter(pl.col("valid_time") >= origin + pl.duration(hours=3))


def truth_of(*, series: int, start: datetime, end: datetime) -> pl.DataFrame:
    """Return the observed share of capacity (points) of one series between two times."""
    truth, _ = score.load_truth()
    return truth.filter(
        pl.col("time_series_id") == series,
        pl.col("valid_time") >= start,
        pl.col("valid_time") < end,
    ).select("valid_time", observed=pl.col("observed") * 100)


def forecast_chart(*, rows: list[tuple[str, str, int]], hours: int, name: str, title: str) -> None:
    """Draw one forecast origin per (season, month, series) row for arms O2 and PA."""
    parts = []
    for season, month, series in rows:
        label = f"{SERIES_NAMES[series]}, {season} {month}"
        for arm in ("O2", "PA"):
            frame = read_forecast(arm=arm, month=month, series=series)
            first = frame["valid_time"].min()
            frame = frame.filter(pl.col("valid_time") < first + pl.duration(hours=hours))
            parts.append(frame.with_columns(arm=pl.lit(arm), panel=pl.lit(label)))
    forecasts = pl.concat(parts)
    observed = pl.concat(
        [
            truth_of(
                series=series,
                start=forecasts.filter(pl.col("panel") == f"{SERIES_NAMES[series]}, {s} {m}")[
                    "valid_time"
                ].min(),
                end=forecasts.filter(pl.col("panel") == f"{SERIES_NAMES[series]}, {s} {m}")[
                    "valid_time"
                ].max(),
            ).with_columns(panel=pl.lit(f"{SERIES_NAMES[series]}, {s} {m}"))
            for s, m, series in rows
        ]
    )
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=["O2", "PA"], range=[ARM_COLOURS["O2"], ARM_COLOURS["PA"]]),
        title="Median forecast of arm",
    )
    x = alt.X("valid_time:T", title=None)

    def panel_chart(label: str) -> alt.LayerChart:
        mine_ = forecasts.filter(pl.col("panel") == label)
        band = (
            alt.Chart(mine_.filter(pl.col("arm") == "PA"))
            .mark_area(opacity=0.25, color=ARM_COLOURS["PA"])
            .encode(x=x, y=alt.Y("q05:Q", title="Power (% of capacity)"), y2="q95:Q")
        )
        medians = alt.Chart(mine_).mark_line(strokeWidth=1.5).encode(x=x, y="q50:Q", color=colour)
        truth_line = (
            alt.Chart(observed.filter(pl.col("panel") == label))
            .mark_line(color=OBSERVED, strokeWidth=1.5)
            .encode(x=x, y="observed:Q")
        )
        return (band + medians + truth_line).properties(width=WIDTH - 80, height=130, title=label)

    panels = [panel_chart(label) for label in forecasts["panel"].unique(maintain_order=True)]
    chart = alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            title,
            subtitle=[
                "Black: NGED telemetry. Lines: median of O2 (control, 2 GSPs) and PA (pooled over",
                "2 NGED + 50 public GSPs), each a 3-seed average. Band: PA's 5% to 95% quantiles.",
                "One forecast origin at 09:00 UTC.",
            ],
        )
    )
    save(chart=chart, name=name)


def public_gsps(*, season: str) -> None:
    """Draw arm PA's 14-day forecast at 8 public GSPs of different size and region."""
    month = MONTHS[season]
    admission = admitted_gsps()
    ordered = admission.sort("scoring_capacity_mw")
    picks = ordered[np.linspace(0, ordered.height - 1, 8).round().astype(int).tolist()]
    forecasts, observed = [], []
    for row in picks.iter_rows(named=True):
        series = int(row["summary_rank"]) + k.GSP_ID_BASE
        label = f"{row['gsp']} ({row['scoring_capacity_mw']:.0f} MW, {row['lat']:.1f} N)"
        frame = read_forecast(arm="PA", month=month, series=series)
        forecasts.append(frame.with_columns(panel=pl.lit(label)))
        observed.append(
            truth_of(
                series=series, start=frame["valid_time"].min(), end=frame["valid_time"].max()
            ).with_columns(panel=pl.lit(label))
        )
    x = alt.X("valid_time:T", title=None)
    all_forecasts, all_observed = pl.concat(forecasts), pl.concat(observed)

    def panel_chart(label: str) -> alt.LayerChart:
        mine_ = all_forecasts.filter(pl.col("panel") == label)
        band = (
            alt.Chart(mine_)
            .mark_area(opacity=0.25, color=ARM_COLOURS["PA"])
            .encode(x=x, y=alt.Y("q05:Q", title="% of scoring capacity"), y2="q95:Q")
        )
        median = alt.Chart(mine_).mark_line(color=ARM_COLOURS["PA"]).encode(x=x, y="q50:Q")
        truth_line = (
            alt.Chart(all_observed.filter(pl.col("panel") == label))
            .mark_line(color=OBSERVED)
            .encode(x=x, y="observed:Q")
        )
        return (band + median + truth_line).properties(width=WIDTH - 80, height=90, title=label)

    panels = [panel_chart(label) for label in all_forecasts["panel"].unique(maintain_order=True)]
    chart = alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            f"Arm PA forecasts eight public GSPs of different size, {season} {month}",
            subtitle=[
                "Black: Elexon settlement data. Purple line: PA's median (3-seed",
                "average). Band: 5% to 95% quantiles. One 14-day origin at 09:00 UTC. " + LAGS_NOTE,
            ],
        )
    )
    save(chart=chart, name=f"public_gsps_{season}.svg")


def gsp_map(*, blocks: pl.DataFrame) -> None:
    """Draw the admitted public GSPs by position, coloured by arm PA's CRPS."""
    admission = admitted_gsps()
    pooled = report.pooled(blocks=blocks).filter(pl.col("arm") == "PA")
    frame = admission.with_columns(
        time_series_id=(pl.col("summary_rank") + k.GSP_ID_BASE).cast(pl.Int32),
        east=pl.col("lon") * float(np.cos(np.radians(54.0))),
    ).join(pooled, on="time_series_id", validate="1:1")
    chart = (
        alt.Chart(frame)
        .mark_circle(opacity=0.85)
        .encode(
            x=alt.X(
                "east:Q",
                title="Distance east (degrees of longitude x cosine of 54 degrees north)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y("lat:Q", title="Latitude (degrees north)", scale=alt.Scale(zero=False)),
            size=alt.Size("scoring_capacity_mw:Q", title="Scoring capacity (MW)"),
            color=alt.Color(
                "crps:Q", title="CRPS (points of scoring capacity)", scale=alt.Scale(range="ramp")
            ),
            tooltip=["gsp", "crps"],
        )
        .properties(
            width=WIDTH - 120,
            height=380,
            title=alt.TitleParams(
                "Arm PA's CRPS varies by GSP",
                subtitle=[
                    "Each circle is one admitted public GSP, at the centroid of its NESO region.",
                    "Colour: PA's CRPS (points of scoring capacity), Elexon settlement data,",
                    "20 development months. Size: scoring capacity. " + LAGS_NOTE,
                ],
            ),
        )
    )
    save(chart=chart, name="gsp_map.svg")


def embeddings() -> None:
    """Draw arm PA's learned GSP embeddings (fold 2026-06, seed 0) projected to 2 dimensions."""
    path = mine.arm_root(arm="PA") / "work" / "pa" / "models" / "K_LG35_B1" / "2026-06_d0_s0.pt"
    weight = torch.load(path, map_location="cpu")["embedding.weight"].double().numpy()
    centred = weight - weight.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    xy = centred @ vt[:2].T
    admission = admitted_gsps()
    public = admission.sort("summary_rank")["gsp"].to_list()
    labels = [SERIES_NAMES[28], SERIES_NAMES[27], *public]  # row 0 is D1 (28), row 1 is D6 (27)
    if len(labels) != len(weight):
        msg = f"{len(labels)} series labels for {len(weight)} embeddings"
        raise ValueError(msg)
    frame = pl.DataFrame(
        {
            "gsp": labels, "x": xy[:, 0], "y": xy[:, 1],
            "kind": ["NGED GSP"] * 2 + ["public GSP"] * len(public),
        }
    )  # fmt: skip
    share = singular[:2] ** 2 / (singular**2).sum()
    base = alt.Chart(frame).encode(
        x=alt.X("x:Q", title=f"First component ({share[0]:.0%} of the variance)"),
        y=alt.Y("y:Q", title=f"Second component ({share[1]:.0%})"),
    )
    points = base.mark_circle(size=70).encode(
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=["NGED GSP", "public GSP"], range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE]
            ),
            title=None,
        ),
        tooltip="gsp",
    )
    text = base.mark_text(dx=6, dy=-6, fontSize=9).encode(text="gsp:N")
    chart = (points + text).properties(
        width=WIDTH - 80,
        height=380,
        title=alt.TitleParams(
            "Arm PA's learned GSP embeddings, projected to 2 dimensions",
            subtitle=[
                "One point per series (50 public GSPs and 2 NGED GSPs; fold 2026-06, seed 0). The",
                "projection is the first two principal components of the 8-dimensional embedding.",
            ],
        ),
    )
    save(chart=chart, name="embeddings.svg")


def loss_curves() -> None:
    """Draw stage A's training and validation loss for fold 2025-03, seed 0, per arm."""
    rows = []
    for arm in ("O2", "PN", "PA"):
        path = (
            mine.arm_root(arm=arm)
            / "work"
            / arm.lower()
            / "loss_history"
            / "stageA"
            / "2025-03_s0.json"
        )
        body = json.loads(path.read_text())
        for e in body["epochs"]:
            rows += [
                {"arm": arm, "epoch": e["epoch"], "loss": e["train"], "set": "training"},
                {"arm": arm, "epoch": e["epoch"], "loss": e["val"], "set": "validation"},
            ]
    chart = (
        alt.Chart(pl.DataFrame(rows))
        .mark_line(point=True)
        .encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Negative log-likelihood (lower is better)"),
            color=alt.Color(
                "set:N",
                scale=alt.Scale(
                    domain=["training", "validation"], range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]
                ),
                title=None,
            ),
        )
        .properties(width=WIDTH - 80, height=120)
        .facet(
            row=alt.Row("arm:N", title=None),
            title=alt.TitleParams(
                "Stage A's training and validation loss, epoch by epoch",
                subtitle=[
                    "Fold 2025-03, seed 0. Each epoch uses 20% of the training rows. Arm PA",
                    "stops on the held-out rows of the two NGED series only.",
                ],
            ),
        )
    )
    save(chart=chart, name="loss_curves.svg")


def require_inputs() -> None:
    """Stop with a clear message if a stored input of the figures is missing."""
    wanted = [
        score.scores_dir() / "verdict.json",
        score.scores_dir() / "truth.parquet",
        mine.arm_root(arm="PA") / "work" / "pa" / "models" / "K_LG35_B1" / "2026-06_d0_s0.pt",
        k.ADMISSION_TABLE,
    ]
    missing = [str(p) for p in wanted if not p.exists()]
    if missing:
        msg = f"cannot draw the figures, these inputs are missing: {missing}"
        raise FileNotFoundError(msg)


def main() -> None:
    """Draw every figure."""
    require_inputs()
    blocks = stats.read_blocks(folder=score.scores_dir() / "dev")
    contrasts()
    for hours, name, title in (
        (24, "forecasts_day_ahead.svg", "Day-ahead forecasts at the two NGED GSPs"),
        (14 * 24, "forecasts_14_day.svg", "14-day forecasts at the two NGED GSPs"),
    ):
        rows = [(s, m, series) for s, m in MONTHS.items() for series in (28, 27)]
        forecast_chart(rows=rows, hours=hours, name=name, title=title)
    for season in MONTHS:
        public_gsps(season=season)
    gsp_map(blocks=blocks)
    embeddings()
    loss_curves()


if __name__ == "__main__":
    mine.require_marker(marker="results_review", script="e771/e00771_figures.py")
    main()
