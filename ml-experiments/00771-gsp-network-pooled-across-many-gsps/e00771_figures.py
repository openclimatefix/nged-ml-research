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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00771_charts as charts
import e00771_common as k
import e00771_control as mine
import e00771_report as report
import e00771_score as score
import e00771_stats as stats
import numpy as np
import polars as pl
import torch

DOCS: Final[Path] = (
    mine.REPO_DIR / "docs" / "ml-experiments" / "00771-gsp-network-pooled-across-many-gsps"
)
SERIES_NAMES: Final[dict[int, str]] = {28: "Bicker Fen", 27: "Walpole"}
MONTHS: Final[dict[str, str]] = {"winter": "2025-12", "summer": "2025-06"}
LEVELS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
ORIGIN_DAY: Final[int] = 9
N_ADMITTED: Final[int] = 50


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
    save(
        chart=charts.contrasts_chart(frame=frame, order=list(labels.values())), name="contrasts.svg"
    )


def time_bounds(*, frame: pl.DataFrame) -> tuple[datetime, datetime]:
    """Return the first and last `valid_time` of a frame.

    Args:
        frame: A frame with a `valid_time` column.

    Returns:
        The first and last valid time.

    Raises:
        ValueError: If the frame is empty.
    """
    if frame.is_empty():
        msg = "the forecast frame is empty"
        raise ValueError(msg)
    first = frame.select(pl.col("valid_time").min()).item()
    last = frame.select(pl.col("valid_time").max()).item()
    return first, last


def forecast_chart(*, rows: list[tuple[str, str, int]], hours: int, name: str, title: str) -> None:
    """Draw one forecast origin per (season, month, series) row for arms O2 and PA."""
    parts = []
    for season, month, series in rows:
        label = f"{SERIES_NAMES[series]}, {season} {month}"
        for arm in ("O2", "PA"):
            frame = read_forecast(arm=arm, month=month, series=series)
            first, _ = time_bounds(frame=frame)
            frame = frame.filter(pl.col("valid_time") < first + timedelta(hours=hours))
            parts.append(frame.with_columns(arm=pl.lit(arm), panel=pl.lit(label)))
    forecasts = pl.concat(parts)
    observed = []
    for season, month, series in rows:
        label = f"{SERIES_NAMES[series]}, {season} {month}"
        start, end = time_bounds(frame=forecasts.filter(pl.col("panel") == label))
        observed.append(
            truth_of(series=series, start=start, end=end).with_columns(panel=pl.lit(label))
        )
    chart = charts.forecast_panels_chart(
        forecasts=forecasts, observed=pl.concat(observed), title=title
    )
    save(chart=chart, name=name)


def public_gsps(*, season: str) -> None:
    """Draw arm PA's 14-day forecast at 8 public GSPs of different size and region."""
    month = MONTHS[season]
    ordered = admitted_gsps().sort("scoring_capacity_mw")
    picks = ordered[np.linspace(0, ordered.height - 1, 8).round().astype(int).tolist()]
    forecasts, observed = [], []
    for row in picks.iter_rows(named=True):
        series = int(row["summary_rank"]) + k.GSP_ID_BASE
        label = f"{row['gsp']} ({row['scoring_capacity_mw']:.0f} MW, {row['lat']:.1f} N)"
        frame = read_forecast(arm="PA", month=month, series=series)
        start, end = time_bounds(frame=frame)
        forecasts.append(frame.with_columns(panel=pl.lit(label)))
        observed.append(
            truth_of(series=series, start=start, end=end).with_columns(panel=pl.lit(label))
        )
    chart = charts.public_panels_chart(
        forecasts=pl.concat(forecasts),
        observed=pl.concat(observed),
        title=f"Arm PA forecasts eight public GSPs of different size, {season} {month}",
    )
    save(chart=chart, name=f"public_gsps_{season}.svg")


def gsp_map(*, blocks: pl.DataFrame) -> None:
    """Draw the admitted public GSPs by position, coloured by arm PA's CRPS."""
    pooled = report.pooled(blocks=blocks).filter(pl.col("arm") == "PA")
    frame = (
        admitted_gsps()
        .with_columns(
            time_series_id=(pl.col("summary_rank") + k.GSP_ID_BASE).cast(pl.Int32),
            east=pl.col("lon") * float(np.cos(np.radians(54.0))),
        )
        .join(pooled, on="time_series_id", validate="1:1")
    )
    save(chart=charts.map_chart(frame=frame), name="gsp_map.svg")


def embeddings() -> None:
    """Draw arm PA's learned GSP embeddings (fold 2026-06, seed 0) projected to 2 dimensions."""
    path = mine.arm_root(arm="PA") / "work" / "pa" / "models" / "K_LG35_B1" / "2026-06_d0_s0.pt"
    weight = torch.load(path, map_location="cpu")["embedding.weight"].double().numpy()
    centred = weight - weight.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    xy = centred @ vt[:2].T
    public = admitted_gsps()["gsp"].to_list()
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
    save(
        chart=charts.embeddings_chart(frame=frame, share=(float(share[0]), float(share[1]))),
        name="embeddings.svg",
    )


def loss_curves() -> None:
    """Draw stage A's training and validation loss for fold 2025-03, seed 0, per arm."""
    rows: list[dict[str, str | int | float]] = []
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
    save(chart=charts.loss_chart(rows=rows), name="loss_curves.svg")


def require_inputs() -> None:
    """Stop with a clear message if a stored input of the figures is missing."""
    wanted = [
        score.scores_dir() / "verdict.json",
        score.scores_dir() / "truth.parquet",
        mine.arm_root(arm="PA") / "work" / "pa" / "models" / "K_LG35_B1" / "2026-06_d0_s0.pt",
        k.ADMISSION_TABLE,
    ]
    wanted += [score.scores_dir() / "dev" / "blocks", score.scores_dir() / "dev" / "meta.json"]
    for arm in ("O2", "PA"):
        wanted += [
            score.seed_dir(arm=arm) / f"{month}_s{seed}.parquet"
            for month in MONTHS.values()
            for seed in mine.SEEDS
        ]
    wanted += [
        mine.arm_root(arm=arm)
        / "work"
        / arm.lower()
        / "loss_history"
        / "stageA"
        / "2025-03_s0.json"
        for arm in ("O2", "PN", "PA")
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
