"""Experiment 799: print every number the stage A to C write-up quotes, and draw its six figures.

The report reads only what `e00799_score.py` and the chains wrote under
`$DATA_PATH_INTERNAL/ml-experiments/00799-national-demand-gb-part-2-k1-network/`: `scores/*.json`,
`scores/*.parquet`, the chains' `losses.json`, and `logs/`. It imports nothing from the other 799
scripts, so it never reaches the review gate. It prints the headline table, the planned contrasts,
the controls, the monthly differences, the slices, the temperature deciles, the GSP groups, the
training length, and the GPU time. It draws seven SVG files into `--figures-dir`:

- `contrast_months.svg`: the monthly difference of each planned contrast;
- `error_by_hour.svg`: the MAE by local hour of K1, the GAM with the Kalman filter, and NESO;
- `forecast_weeks.svg`: a winter week and a summer week of K1's median and 10% to 90% band against
  INDO and NESO's forecast;
- `losses.svg`: training and validation loss against epoch, one fold and seed per arm;
- `error_by_temperature.svg`: the mean error by decile of the day's national temperature;
- `mae_by_slice.svg`: the MAE of K1, the GAM, and NESO on each slice;
- `mae_by_gsp_group.svg`: the MAE of K1 and K1-12 on each of the 14 GSP groups.

Run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before committing it.
"""

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import polars as pl
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_BLUE,
    DATA_GREEN,
    DATA_MAGENTA,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX

OLIVE: Final[str] = "#7A5C00"
"""A dark olive, apart from the orange of K1 and the green of the temperature-history control."""
LINE_WITH_DOT: Final[str] = "M-1,0L1,0M-0.3,0A0.3,0.3 0 1,1 0.3,0A0.3,0.3 0 1,1 -0.3,0Z"
"""A legend glyph of a line with a dot on it, matching a line mark drawn with points."""
FOLDER: Final[str] = "00799-national-demand-gb-part-2-k1-network"
"""The experiment's folder name under `data/ml-experiments/` and `docs/ml-experiments/`."""
ORIGIN: Final[str] = "09utc"
"""The headline origin."""
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
"""The seeds of the full-window arms."""
SYSTEM_COLOURS: Final[dict[str, str]] = {
    "k1": BRAND_ORANGE,
    "gk": DATA_BLUE,
    "neso": DATA_SKY,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "k1": "K1",
    "gk": "GAM with Kalman filter",
    "neso": "NESO day-ahead forecast",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "k1": BRAND_ORANGE,
    "k1-12": DATA_PURPLE,
    "no-doy": DATA_BLUE,
    "no-925hpa": DATA_SKY,
    "no-history": DATA_GREEN,
    "no-capacity": BLACK_1,
    "neso-embedded": DATA_MAGENTA,
    "live-gsp-lags": OLIVE,
}
ARM_NAMES: Final[dict[str, str]] = {
    "k1": "K1",
    "k1-12": "K1-12",
    "no-doy": "No day of year",
    "no-925hpa": "No 925 hPa",
    "no-history": "No temperature history",
    "no-capacity": "No embedded capacity",
    "neso-embedded": "NESO embedded forecasts added",
    "live-gsp-lags": "Live GSP lags",
}
CONTRAST_NAMES: Final[dict[str, str]] = {
    "C1": "C1: K1 minus 0.98 times GAM with filter",
    "C2": "C2: K1 minus NESO",
    "C3": "C3: K1 minus debiased NESO",
    "C4": "C4: K1-12 minus NESO (12:00 UTC)",
    "C6": "C6: K1-L minus K1",
}
CONTRAST_COLOURS: Final[dict[str, str]] = {
    "C1": BRAND_ORANGE,
    "C2": DATA_BLUE,
    "C3": DATA_BLUE,
    "C4": DATA_BLUE,
    "C6": DATA_GREEN,
}
CONTRAST_DASHES: Final[dict[str, list[int]]] = {
    "C1": [1, 0],
    "C2": [1, 0],
    "C3": [7, 3],
    "C4": [2, 2],
    "C6": [1, 0],
}
SLICE_NAMES: Final[dict[str, str]] = {
    "all": "All hours",
    "winter": "Winter",
    "spring": "Spring",
    "summer": "Summer",
    "autumn": "Autumn",
    "coldest_tenth_of_days": "Coldest tenth of days",
    "below_0c": "Days below 0 °C",
    "winter_weekdays": "Winter weekdays",
    "bank_holidays": "Bank holidays",
    "christmas": "24 December to 1 January",
    "evening_peak": "Evening peak (17:00 local)",
    "sunniest_tenth_of_summer_middays": "Sunniest tenth of summer middays",
}
GSP_GROUPS: Final[dict[str, str]] = {
    "_A": "Eastern England",
    "_B": "East Midlands",
    "_C": "London",
    "_D": "Merseyside and North Wales",
    "_E": "West Midlands",
    "_F": "North East England",
    "_G": "North West England",
    "_H": "Southern England",
    "_J": "South East England",
    "_K": "South Wales",
    "_L": "South West England",
    "_M": "Yorkshire",
    "_N": "South and Central Scotland",
    "_P": "North Scotland",
}
"""The 14 GSP groups by Elexon's letter, in the order the page's table lists them (a copy of
`GB_REGIONS` in `e00799_settings.py`, because the report imports nothing from the other scripts)."""
REGIONAL_SYSTEMS: Final[dict[str, str]] = {"k1": "K1", "k1-12": "K1-12"}
"""The systems that `regional.parquet` scores: no other system forecasts the GSP groups."""
EPOCH_CAPS: Final[dict[str, int]] = {"ens": 100, "finetune": 40}
"""The cap on epochs of each step (`e00799_settings.py`)."""
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
SUMMER_MONTHS: Final[tuple[int, ...]] = (6, 7, 8)
HOURS_PER_WEEK: Final[int] = 168
HOURS_PER_DAY: Final[int] = 24
EMBEDDED_ISSUE_HOUR: Final[int] = 8
EMBEDDED_ISSUE_MINUTE: Final[int] = 12
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18]
ACTUAL_NAME: Final[str] = "INDO (measured demand)"
BAND_NAME: Final[str] = "K1 10% to 90%"
BAND_OPACITY: Final[float] = 0.35
PANEL_HEIGHT_PX: Final[int] = 180
PLOT_WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 90
LOSS_PLOT_WIDTH_PX: Final[int] = 540
"""A plot width that makes the loss figure about 610 pixels wide with its axis."""
LOSS_FIRST_EPOCH: Final[dict[str, int]] = {"ens": 20, "finetune": 0}


def top_legend(**symbol: Any) -> alt.Legend:
    """Return an untitled legend above the plot, with the glyph settings given."""
    return alt.Legend(orient="top", labelLimit=0, title=None, **symbol)


def zero_line() -> alt.Chart:
    """Return a black zero line, which the chart's subtitle explains."""
    return alt.Chart(
        pl.DataFrame({"y": [0.0]}), mark=alt.MarkDef(type="rule", color=BLACK_1, strokeWidth=1)
    ).encode(y="y:Q")


def read_json(*, path: Path) -> dict[str, Any]:
    """Return a JSON file's content."""
    return json.loads(path.read_text())


def section(*, title: str) -> None:
    """Print a section heading."""
    print(f"\n== {title} ==")


def seed_mean_ae(*, rows: pl.DataFrame, origin: str, system: str) -> pl.DataFrame:
    """Return one system's absolute error per hour, averaged over its seeds.

    Args:
        rows: `scores/rows.parquet`.
        origin: The origin name.
        system: The system name.

    Returns:
        The columns `time`, `month`, and `ae`.
    """
    return (
        rows.filter((pl.col("origin") == origin) & (pl.col("system") == system))
        .group_by("time", "month")
        .agg(ae=pl.col("ae").mean())
        .sort("time")
    )


def monthly_contrasts(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the monthly mean difference of each planned contrast that has scores.

    Args:
        rows: `scores/rows.parquet`.

    Returns:
        The columns `month`, `contrast`, and `difference_mw` (treatment minus factor times
        reference, each averaged over the month's hours and the treatment's seeds).
    """
    specs = (
        ("C1", ORIGIN, "k1", "gk", 0.98),
        ("C2", ORIGIN, "k1", "neso", 1.0),
        ("C3", ORIGIN, "k1", "neso_debiased", 1.0),
        ("C4", "12utc", "k1-12", "neso", 1.0),
        ("C6", ORIGIN, "k1-l", "k1", 1.0),
    )
    frames = []
    for name, origin, treatment, reference, factor in specs:
        treated = seed_mean_ae(rows=rows, origin=origin, system=treatment)
        base = seed_mean_ae(rows=rows, origin=origin, system=reference).select(
            "time", reference_ae="ae"
        )
        frames.append(
            treated.join(base, on="time", how="inner")
            .group_by("month")
            .agg(difference_mw=(pl.col("ae") - factor * pl.col("reference_ae")).mean())
            .with_columns(contrast=pl.lit(name))
        )
    return pl.concat(frames).sort("contrast", "month")


def print_headline(*, slices: pl.DataFrame) -> None:
    """Print each system's all-hours metrics at both origins."""
    section(title="All-hours metrics (slices.parquet, slice 'all')")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=1):
        print(
            slices.filter(pl.col("slice") == "all")
            .drop("slice")
            .sort("origin", "mae_mw")
            .with_columns(
                coverage_q01=pl.col("coverage_q01") * 100,
                coverage_q05=pl.col("coverage_q05") * 100,
                coverage_q95=pl.col("coverage_q95") * 100,
                coverage_q99=pl.col("coverage_q99") * 100,
            )
        )
    all_hours = slices.filter((pl.col("slice") == "all") & (pl.col("origin") == ORIGIN))
    mae = dict(zip(all_hours["system"], all_hours["mae_mw"], strict=True))
    twelve = slices.filter((pl.col("slice") == "all") & (pl.col("origin") == "12utc"))
    mae12 = dict(zip(twelve["system"], twelve["mae_mw"], strict=True))
    print(f"K1 above NESO at 09:00 UTC: {100 * (mae['k1'] / mae['neso'] - 1):.1f}%")
    print(f"K1 above debiased NESO: {100 * (mae['k1'] / mae['neso_debiased'] - 1):.1f}%")
    print(f"K1-12 above NESO at 12:00 UTC: {100 * (mae12['k1-12'] / mae12['neso'] - 1):.1f}%")
    print(f"K1 below GAM with filter: {100 * (1 - mae['k1'] / mae['gk']):.1f}%")
    print(f"K1 below 0.98 times GAM with filter: {100 * (1 - mae['k1'] / (0.98 * mae['gk'])):.1f}%")
    print(f"K1-L above K1: {100 * (mae['k1-l'] / mae['k1'] - 1):.2f}%")
    print(f"K1 as a share of its mean demand (nmae_pct): {all_hours['nmae_pct'].to_list()}")


def print_contrasts(*, final: dict[str, Any], verdict: dict[str, Any]) -> None:
    """Print each planned contrast's estimate, intervals, and sensitivities."""
    section(title=f"Planned contrasts (final.json); verdict {verdict['verdict']!r}")
    for name, entry in final["contrasts"].items():
        if "pending" in entry:
            print(f"{name}: pending {entry['pending']}")
            continue
        reference = entry["reference_mean"]
        print(
            f"{name} {entry['treatment']} - {entry['reference_factor']} x {entry['reference']}"
            f" [{entry['origin']}]: treatment {entry['treatment_mean']:.1f}, reference mean"
            f" {reference:.1f}, estimate {entry['estimate']:+.1f} MW"
            f" ({100 * entry['estimate'] / reference:+.1f}% of reference),"
            f" bootstrap {entry['bootstrap_lower']:+.1f} to {entry['bootstrap_upper']:+.1f},"
            f" t {entry['t_lower']:+.1f} to {entry['t_upper']:+.1f},"
            f" season {entry['season_lower']:+.1f} to {entry['season_upper']:+.1f},"
            f" 3-month blocks {entry['block3_lower']:+.1f} to {entry['block3_upper']:+.1f},"
            f" level {entry['level_pct']}%, blocks {entry['blocks']}, verdict"
            f" {entry.get('verdict', '-')}"
        )
        sensitivity = entry.get("sensitivity_0930")
        if sensitivity is not None:
            print(
                f"    09:30 UTC NESO row: estimate {sensitivity['estimate']:+.1f}, bootstrap"
                f" {sensitivity['bootstrap_lower']:+.1f} to {sensitivity['bootstrap_upper']:+.1f}"
            )
    plain = final["contrasts"]["plain_k1_vs_gk"]
    print(
        f"plain K1 - GK: {plain['estimate']:+.1f} MW, bootstrap {plain['bootstrap_lower']:+.1f}"
        f" to {plain['bootstrap_upper']:+.1f}, t {plain['t_lower']:+.1f} to {plain['t_upper']:+.1f}"
    )
    widths = {
        name: entry["bootstrap_upper"] - entry["bootstrap_lower"]
        for name, entry in final["contrasts"].items()
        if "bootstrap_lower" in entry
    }
    print(f"bootstrap interval widths (MW): {widths}")
    print(f"verdict.json: {verdict['verdict']}")


def print_screen_and_controls(*, scores: Path) -> None:
    """Print the stage A screen, its futility gate, and the controls."""
    screen = read_json(path=scores / "screen.json")
    section(title="Screen, interim (screen.json)")
    print(
        f"months {screen['months']}; K1 {screen['k1_mae_mw']:.1f} MW, GK"
        f" {screen['gk_mae_mw']:.1f} MW (plan {screen['gk_mae_mw_in_plan']}),"
        f" failed {screen['failed_chains']} of {screen['total_chains']},"
        f" advance {screen['advance']}"
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=1):
        print(
            pl.DataFrame(screen["metrics"])
            .select(
                "origin",
                "system",
                "hours",
                "seeds",
                "mae_mw",
                "mean_error_mw",
                "qs_11q_mw",
            )
            .sort("origin", "mae_mw")
        )
    controls = read_json(path=scores / "controls.json")["controls"]
    section(title="Controls on the 4 screen months, seed 0, interim (controls.json)")
    for name, entry in controls.items():
        share = entry.get("mae_change_share")
        regional = entry.get("regional_mae_change_share")
        print(
            f"{name}: MAE {entry['treatment_mean']:.1f} against K1 {entry['reference_mean']:.1f},"
            f" difference {entry['estimate']:+.1f}"
            f" (week bootstrap {entry['bootstrap_lower']:+.1f} to {entry['bootstrap_upper']:+.1f},"
            f" t over {entry['blocks']} blocks {entry['t_lower']:+.1f} to {entry['t_upper']:+.1f}),"
            f" national share {'-' if share is None else f'{100 * share:+.1f}%'},"
            f" regional share {'-' if regional is None else f'{100 * regional:+.1f}%'},"
            f" audit trigger {entry.get('audit_trigger', '-')}"
        )


def print_slices(*, slices: pl.DataFrame, deciles: pl.DataFrame) -> None:
    """Print the slice MAEs and mean errors, and the temperature deciles."""
    systems = ["k1", "gk", "neso", "neso_debiased", "k1-l"]
    own = slices.filter((pl.col("origin") == ORIGIN) & pl.col("system").is_in(systems))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=1):
        section(title="Slice MAE (MW) at 09:00 UTC")
        print(own.pivot(on="system", index=["slice", "hours"], values="mae_mw").sort("slice"))
        section(title="Slice mean error (MW, actual minus forecast) at 09:00 UTC")
        print(own.pivot(on="system", index="slice", values="mean_error_mw").sort("slice"))
        k1 = own.filter(pl.col("system") == "k1")
        section(title="K1 tails by slice: coverage at 1%, 5%, 95%, 99% and pinball losses")
        print(
            k1.select(
                "slice",
                "qs_11q_mw",
                "coverage_q01",
                "coverage_q05",
                "coverage_q95",
                "coverage_q99",
                "pinball_q01_mw",
                "pinball_q05_mw",
                "pinball_q95_mw",
                "pinball_q99_mw",
            ).sort("slice")
        )
        section(title="Temperature deciles at 09:00 UTC: MAE and mean error")
        own_deciles = deciles.filter(
            (pl.col("origin") == ORIGIN) & pl.col("system").is_in(["k1", "gk", "neso"])
        )
        print(
            own_deciles.pivot(
                on="system",
                index=["decile", "days", "temperature_low_c", "temperature_high_c"],
                values=["mae_mw", "mean_error_mw"],
            ).sort("decile")
        )


def regional_table(*, regional: pl.DataFrame) -> pl.DataFrame:
    """Return one row per GSP group, in the page's order, with each system's MAE and mean error."""
    return (
        regional.filter(pl.col("system").is_in(list(REGIONAL_SYSTEMS)))
        .pivot(on="system", index="series_id", values=["mae_mw", "mean_error_mw"])
        .rename(
            {
                "mae_mw_k1": "mae_k1",
                "mae_mw_k1-12": "mae_k1-12",
                "mean_error_mw_k1": "mean_error_k1",
                "mean_error_mw_k1-12": "mean_error_k1-12",
            }
        )
        .with_columns(
            group=pl.col("series_id").replace_strict(GSP_GROUPS),
            order=pl.col("series_id").replace_strict(
                {letter: i for i, letter in enumerate(GSP_GROUPS)}
            ),
        )
        .sort("order")
    )


def print_regional(*, regional: pl.DataFrame) -> None:
    """Print the GSP groups' metrics and their range."""
    section(title="GSP groups (regional.parquet), settlement final run")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=1):
        print(
            regional.filter(pl.col("system") == "k1")
            .select("series_id", "hours", "mae_mw", "nmae_pct", "mean_error_mw", "qs_11q_mw")
            .sort("series_id")
        )
    k1 = regional.filter(pl.col("system") == "k1")
    low = k1.sort("mae_mw").row(0, named=True)
    high = k1.sort("mae_mw").row(-1, named=True)
    print(
        f"lowest MAE {low['series_id']} {low['mae_mw']:.1f};"
        f" highest {high['series_id']} {high['mae_mw']:.1f}"
    )
    print(f"sum of the 14 groups' MAEs: {k1['mae_mw'].sum():.1f} MW")
    print(
        f"K1 mean error range: {k1['mean_error_mw'].min():+.1f} to {k1['mean_error_mw'].max():+.1f}"
        f" MW; North Scotland MAE as a share of mean demand: "
        f"{k1.filter(pl.col('series_id') == '_P')['nmae_pct'].item():.1f}%"
    )
    wide = regional_table(regional=regional)
    section(title="GSP group table, as markdown (rounded to whole MW)")
    print(
        "| GSP group | K1 MAE (MW) | K1 mean error (MW) | K1-12 MAE (MW) | K1-12 mean error (MW) |"
    )
    print("|---|---|---|---|---|")
    for row in wide.iter_rows(named=True):
        print(
            f"| {row['group']} | {row['mae_k1']:.0f} | {row['mean_error_k1']:+.0f} |"
            f" {row['mae_k1-12']:.0f} | {row['mean_error_k1-12']:+.0f} |".replace(
                "+0 ", "0 "
            ).replace("-0 ", "0 ")
        )
    for system in REGIONAL_SYSTEMS:
        part = regional.filter(pl.col("system") == system)
        print(
            f"{system}: MAE {part['mae_mw'].min():.0f} to {part['mae_mw'].max():.0f} MW,"
            f" mean error {part['mean_error_mw'].min():+.0f}"
            f" to {part['mean_error_mw'].max():+.0f} MW,"
            f" hours scored per group {part['hours'].unique().to_list()}"
        )
    both = wide.with_columns(gap=pl.col("mae_k1-12") - pl.col("mae_k1"))
    print(
        f"K1-12 minus K1 MAE: {both['gap'].min():+.1f} to {both['gap'].max():+.1f} MW;"
        f" K1-12 is lower in {both.filter(pl.col('gap') < 0).height} of 14 groups"
    )


def print_months(*, rows: pl.DataFrame, final: dict[str, Any]) -> pl.DataFrame:
    """Print the monthly MAEs and mean errors, and the monthly contrasts; return the contrasts."""
    own = rows.filter(pl.col("origin") == ORIGIN)
    by_month = (
        own.group_by("system", "month")
        .agg(mae=pl.col("ae").mean(), mean_error=pl.col("error").mean())
        .pivot(on="system", index="month", values=["mae", "mean_error"])
        .sort("month")
    )
    section(title="Monthly MAE and mean error (actual minus forecast), 09:00 UTC")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=0):
        print(
            by_month.select(
                "month",
                "mae_k1",
                "mae_gk",
                "mae_neso",
                "mean_error_k1",
                "mean_error_gk",
                "mean_error_neso",
                "mean_error_k1-l",
            )
        )
    for system in ("k1", "gk", "neso", "k1-l"):
        column = by_month[f"mean_error_{system}"]
        worst = by_month.sort(f"mae_{system}", descending=True).row(0, named=True)
        print(
            f"{system}: monthly mean error from {column.min():+.0f} to {column.max():+.0f} MW;"
            f" worst month by MAE {worst['month']} ({worst[f'mae_{system}']:.0f} MW)"
        )
    k1 = by_month["mae_k1"]
    for reference in ("gk", "neso", "neso_debiased"):
        print(
            f"months with K1 below {reference}:"
            f" {int((k1 < by_month[f'mae_{reference}']).sum())} of {by_month.height}"
        )
    print(
        f"months with K1-L below K1: {int((by_month['mae_k1-l'] < k1).sum())} of {by_month.height}"
    )
    contrasts = monthly_contrasts(rows=rows)
    section(title="Monthly contrasts: mean over the 41 months of the monthly difference")
    for name, entry in final["contrasts"].items():
        if name not in CONTRAST_NAMES:
            continue
        frame = contrasts.filter(pl.col("contrast") == name)
        print(
            f"{name}: mean of {frame.height} monthly differences"
            f" {frame['difference_mw'].mean():+.1f}"
            f" (final.json estimate {entry['estimate']:+.1f}); negative months"
            f" {int((frame['difference_mw'] < 0).sum())}; range {frame['difference_mw'].min():+.0f}"
            f" to {frame['difference_mw'].max():+.0f}"
        )
        largest = frame.sort("difference_mw", descending=True).head(3)
        smallest = frame.sort("difference_mw").head(1)
        print(
            "    largest three months:"
            f" {dict(zip(largest['month'], largest['difference_mw'].round(0), strict=True))}"
        )
        print(
            "    smallest month:"
            f" {dict(zip(smallest['month'], smallest['difference_mw'].round(0), strict=True))}"
        )
    return contrasts


def print_seeds(*, rows: pl.DataFrame) -> None:
    """Print each K1 seed's MAE, and the MAE of the seed-averaged median."""
    own = rows.filter((pl.col("origin") == ORIGIN) & (pl.col("system") == "k1"))
    per_seed = own.group_by("seed").agg(mae=pl.col("ae").mean()).sort("seed")
    averaged = own.group_by("time").agg(
        median=pl.col("q50").mean(), actual=pl.col("actual_mw").first()
    )
    seed_averaged_mae = (averaged["median"] - averaged["actual"]).abs().mean()
    section(title="K1 seeds")
    print(f"per-seed MAE: {per_seed['mae'].round(1).to_list()}; mean {per_seed['mae'].mean():.1f}")
    print(f"MAE of the seed-averaged median: {seed_averaged_mae:.1f}")
    print(
        f"mean error of the median over all hours (actual minus median): {own['error'].mean():+.1f}"
    )


def stage_a_b_log(*, root: Path) -> pl.DataFrame:
    """Read the time log without the `cheat-` and D1 phases, which are not stages A or B."""
    log = pl.read_ndjson(root / "logs" / "time_log.jsonl")
    return log.filter(
        ~pl.col("phase").str.starts_with("cheat-"), ~pl.col("phase").str.starts_with("D1")
    )


def print_training(*, root: Path) -> None:
    """Print the training length of every chain, the chain counts, and the GPU time."""
    log = stage_a_b_log(root=root)
    stage_arms = set(log["arm"].unique())
    records = []
    for path in sorted(root.glob("chains/*/*/s*/losses.json")):
        arm, month, seed = path.parts[-4:-1]
        if arm not in stage_arms:
            continue
        for step, entry in read_json(path=path).items():
            records.append(
                {
                    "arm": arm,
                    "month": month,
                    "seed": seed,
                    "step": step,
                    "best": entry["best_epoch"],
                    "epochs": len(entry["log"]),
                }
            )
    frame = pl.DataFrame(records)
    section(title="Training length per arm and step (caps: 100 epochs in ens, 40 in finetune)")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print(
            frame.group_by("arm", "step")
            .agg(
                chains=pl.len(),
                reached_cap=(pl.col("epochs") == pl.col("step").replace_strict(EPOCH_CAPS)).sum(),
                kept_last=(pl.col("best") == pl.col("epochs") - 1).sum(),
                median_kept=pl.col("best").median(),
                max_epochs=pl.col("epochs").max(),
            )
            .sort("arm", "step")
        )
    done = {
        arm_dir.name: len(list(arm_dir.glob("*/s*/done.json")))
        for arm_dir in sorted((root / "chains").iterdir())
        if arm_dir.name in stage_arms
    }
    failed = sum(
        len(list((root / "chains" / arm).glob("*/s*/failure.json"))) for arm in sorted(stage_arms)
    )
    print(f"finished chains by arm: {done}; total {sum(done.values())}; failure files {failed}")
    print(
        log.group_by("phase")
        .agg(
            chains=pl.len(),
            chain_hours=pl.col("seconds").sum() / 3600,
            non_zero_exits=(pl.col("exit_code") != 0).sum(),
        )
        .sort("phase")
    )
    stages = {
        letter: read_json(path=root / "logs" / f"stage_{letter}.json") for letter in ("A", "B")
    }
    # A stage record's `gpu_process_hours_logged` sums the whole time log at the end of the
    # stage, so stage B's figure already holds stage A's chains; the chains' own times add up once.
    total = log["seconds"].sum() / 3600
    print(
        {letter: round(stage["gpu_process_hours_logged"], 2) for letter, stage in stages.items()}
        | {"chain total from the time log": round(total, 2)}
        | {"hours per chain": round(total / log.height, 4)}
    )
    starts_before_previous_end = (
        log.sort("start").select(pl.col("start") < pl.col("end").shift(1)).to_series().sum()
    )
    print(f"chains that start before the previous chain ended: {starts_before_previous_end}")


def print_d1_e200(*, root: Path) -> None:
    """Print the numbers of stage D1c (K1-E200) that the page quotes."""
    section(title="Stage D1c: K1-E200 against K1 (exploratory, contrast D-C4)")
    scores = read_json(path=root / "scores" / "d1_e200.json")
    contrast = scores["D-C4"]
    print(
        f"origin {contrast['origin']}, {contrast['treatment']} minus {contrast['reference']}, "
        f"{contrast['blocks']} {contrast['block']} blocks, level {contrast['level_pct']}%"
    )
    print(
        f"MAE {contrast['treatment']} {contrast['treatment_mean']:.2f} MW, "
        f"{contrast['reference']} {contrast['reference_mean']:.2f} MW"
    )
    print(
        f"difference {contrast['estimate']:+.1f} MW; bootstrap {contrast['bootstrap_lower']:+.1f} "
        f"to {contrast['bootstrap_upper']:+.1f} MW; t {contrast['t_lower']:+.1f} to "
        f"{contrast['t_upper']:+.1f} MW; wider interval {contrast['wider_lower']:+.1f} to "
        f"{contrast['wider_upper']:+.1f} MW"
    )
    print(f"lower bound on more training: {contrast['lower_bound_on_more_training']}")
    limit = scores["epoch_limit"]
    print(
        f"first steps at the 200-epoch cap: {limit['capped']} of {limit['chains']} chains "
        f"(share {limit['share']:.2f}); exploratory {scores['exploratory']}"
    )
    log = pl.read_ndjson(root / "logs" / "time_log.jsonl").filter(pl.col("phase") == "D1c")
    print(
        f"D1c chains in the time log: {log.height}; arms {log['arm'].unique().to_list()}; "
        f"non-zero exits {(log['exit_code'] != 0).sum()}; GPU-process-hours "
        f"{log['seconds'].sum() / 3600:.2f}; first start {log['start'].min()}; "
        f"last end {log['end'].max()}"
    )
    failures = len(list((root / "chains" / "k1-e200").glob("*/s*/failure.json")))
    done = len(list((root / "chains" / "k1-e200").glob("*/s*/done.json")))
    print(f"K1-E200 finished chains {done}, failure files {failures}")


def print_audit_checks(*, root: Path, rows: pl.DataFrame) -> None:
    """Print the numbers that the audit fixes quote: checked months, missing hours, issue times."""
    section(title="Audit checks")
    targets = read_json(path=root / "lookahead" / "training_targets.json")
    print(f"training-target check months: {targets['months']}")
    k1_rows = rows.filter(
        (pl.col("origin") == ORIGIN) & (pl.col("system") == "k1") & (pl.col("seed") == 0)
    )
    per_day = k1_rows.group_by("local_date").agg(hours=pl.len())
    odd = per_day.filter(pl.col("hours") != HOURS_PER_DAY).sort("local_date")
    print(f"scored hours {k1_rows.height}; days without 24 hours:")
    print(odd)
    embedded = pl.read_parquet(root / "tables" / "embedded_09utc.parquet").with_columns(
        origin=(
            pl.col("time")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("Europe/London")
            .dt.date()
            - timedelta(days=1)
        ).cast(pl.Datetime("us"))
        + timedelta(hours=9)
    )
    after = embedded.filter(pl.col("embedded_issue_time") > pl.col("origin")).height
    lead_hours = (pl.col("origin") - pl.col("embedded_issue_time")).dt.total_minutes() / 60
    print(
        f"embedded target hours {embedded.height}; issue after the 09:00 UTC origin: {after};"
        f" median hours from issue to origin {embedded.select(lead_hours.median()).item():.2f}"
    )
    at_0812 = embedded.filter(
        (pl.col("embedded_issue_time").dt.hour() == EMBEDDED_ISSUE_HOUR)
        & (pl.col("embedded_issue_time").dt.minute() == EMBEDDED_ISSUE_MINUTE)
    ).height
    print(f"target hours that read the 08:12 issue: {at_0812} of {embedded.height}")
    for arm in ("k1", "k1-12"):
        counts = []
        for path in root.glob(f"chains/{arm}/*/s*/summary.json"):
            fine = next(s for s in read_json(path=path)["steps"] if s["step"] == "finetune")
            counts.append(fine["best_val"] > fine["initial_val"])
        print(
            f"{arm}: fine-tuning ended with a held-out loss above its starting loss in"
            f" {sum(counts)} of {len(counts)} chains"
        )


def pick_week(*, rows: pl.DataFrame, months: tuple[int, ...]) -> tuple[date, float, float]:
    """Return the Monday-to-Sunday week whose K1 MAE is nearest the season's K1 MAE.

    Args:
        rows: `scores/rows.parquet`.
        months: The calendar months of the season.

    Returns:
        The week's Monday, the week's MAE, and the season's MAE, for K1's seed 0 at 09:00 UTC.
    """
    k1 = rows.filter(
        (pl.col("origin") == ORIGIN) & (pl.col("system") == "k1") & (pl.col("seed") == 0)
    )
    season = k1.filter(pl.col("local_date").dt.month().is_in(months))
    season_mae: float = season.select(pl.col("ae").mean()).to_series().to_list()[0]
    weeks = (
        season.with_columns(monday=pl.col("local_date").dt.truncate("1w"))
        .group_by("monday")
        .agg(mae=pl.col("ae").mean(), hours=pl.len())
        .filter(pl.col("hours") == HOURS_PER_WEEK)
        .with_columns(gap=(pl.col("mae") - season_mae).abs())
        .sort("gap")
    )
    best = weeks.row(0, named=True)
    return best["monday"], best["mae"], season_mae


def contrast_chart(*, contrasts: pl.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """Return the monthly difference of each planned contrast against a zero line."""
    frame = contrasts.with_columns(
        month_start=pl.col("month").str.to_date("%Y-%m"),
        name=pl.col("contrast").replace_strict(CONTRAST_NAMES),
    )
    names = [CONTRAST_NAMES[key] for key in CONTRAST_NAMES]
    lines = alt.Chart(frame, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
        x=alt.X(
            "month_start:T", title="Target month", axis=alt.Axis(format="%Y", tickCount="year")
        ),
        y=alt.Y("difference_mw:Q", title="MAE difference (MW; negative favours first)"),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=[CONTRAST_COLOURS[key] for key in CONTRAST_NAMES]),
            legend=top_legend(symbolType="stroke", columns=3),
        ),
        strokeDash=alt.StrokeDash(
            "name:N",
            scale=alt.Scale(domain=names, range=[CONTRAST_DASHES[key] for key in CONTRAST_NAMES]),
            legend=top_legend(symbolType="stroke", columns=3),
        ),
    )
    zero = zero_line()
    return alt.layer(lines, zero).properties(
        width=PLOT_WIDTH_PX,
        height=PANEL_HEIGHT_PX + 80,
        title=alt.TitleParams(
            text="Monthly difference of each planned contrast, January 2023 to May 2026",
            subtitle=[
                "Mean absolute error of the median forecast, GB national demand, 09:00 UTC origin",
                "(12:00 UTC for C4); K1 averaged over 3 seeds. A negative difference favours the",
                "first forecast. C1 subtracts 0.98 times the GAM's error and sets the verdict.",
                "The black line is zero: no difference between the two forecasts.",
            ],
            anchor="start",
        ),
    )


def hour_chart(*, rows: pl.DataFrame) -> alt.Chart:
    """Return each system's MAE by local hour."""
    frame = (
        rows.filter((pl.col("origin") == ORIGIN) & pl.col("system").is_in(list(SYSTEM_NAMES)))
        .group_by("system", "local_hour")
        .agg(mae_mw=pl.col("ae").mean())
        .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="line", point=True))
        .encode(
            x=alt.X(
                "local_hour:Q",
                title="Local hour of the target day",
                axis=alt.Axis(values=HOUR_TICKS),
            ),
            y=alt.Y("mae_mw:Q", title="MAE (MW; smaller is better)"),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=list(SYSTEM_NAMES.values()), range=list(SYSTEM_COLOURS.values())
                ),
                legend=top_legend(symbolType=LINE_WITH_DOT, symbolStrokeWidth=1.5),
            ),
        )
        .properties(
            width=PLOT_WIDTH_PX,
            height=PANEL_HEIGHT_PX + 60,
            title=alt.TitleParams(
                text="Mean absolute error of the median forecast by hour of the day",
                subtitle=[
                    "GB national demand, 29,925 hours from January 2023 to May 2026, all issued at",
                    "09:00 UTC on the day before; K1 averaged over 3 seeds.",
                ],
                anchor="start",
            ),
        )
    )


def week_panel(
    *, rows: pl.DataFrame, monday: date, label: str, show_legend: bool
) -> alt.LayerChart | alt.FacetChart:
    """Return one week of INDO, K1's median and band, and NESO's forecast."""
    week = rows.filter(
        (pl.col("origin") == ORIGIN)
        & pl.col("local_date").is_between(monday, monday + timedelta(days=6))
    )
    k1 = week.filter((pl.col("system") == "k1") & (pl.col("seed") == 0))
    neso = week.filter(pl.col("system") == "neso").select(
        "time", gw=(pl.col("actual_mw") - pl.col("error")) / 1000
    )
    actual = k1.select("time", gw=pl.col("actual_mw") / 1000)
    median = k1.select("time", gw=pl.col("q50") / 1000)
    names = [ACTUAL_NAME, "K1 median", "NESO day-ahead forecast"]
    colours = [BLACK_1, BRAND_ORANGE, DATA_SKY]
    lines = pl.concat(
        [
            actual.with_columns(name=pl.lit(names[0])),
            median.with_columns(name=pl.lit(names[1])),
            neso.with_columns(name=pl.lit(names[2])),
        ]
    )
    band = alt.Chart(
        k1.select(
            "time",
            low=pl.col("q10") / 1000,
            high=pl.col("q90") / 1000,
            band=pl.lit(BAND_NAME),
        ),
        mark=alt.MarkDef(type="area", opacity=BAND_OPACITY),
    ).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(domain=[BAND_NAME], range=[BRAND_ORANGE_LIGHT]),
            legend=top_legend(symbolType="square", symbolOpacity=BAND_OPACITY)
            if show_legend
            else None,
        ),
    )
    line = alt.Chart(lines, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
        x=alt.X("time:T", title="Time (UTC)", axis=alt.Axis(format="%a %d %b")),
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=colours),
            legend=top_legend(symbolType="stroke") if show_legend else None,
        ),
    )
    return alt.layer(band, line).properties(
        width=PLOT_WIDTH_PX,
        height=PANEL_HEIGHT_PX + 20,
        title=alt.TitleParams(text=label, anchor="start"),
    )


def weeks_chart(*, rows: pl.DataFrame, winter: date, summer: date) -> alt.VConcatChart:
    """Return the winter week above the summer week."""
    return alt.vconcat(
        week_panel(
            rows=rows,
            monday=winter,
            label=f"Winter week from Monday {winter:%-d %B %Y}",
            show_legend=True,
        ),
        week_panel(
            rows=rows,
            monday=summer,
            label=f"Summer week from Monday {summer:%-d %B %Y}",
            show_legend=False,
        ),
    ).properties(
        title=alt.TitleParams(
            text="A winter week and a summer week of national demand and its day-ahead forecasts",
            subtitle=[
                "Forecasts issued at 09:00 UTC on the day before; K1 is seed 0. Each week is the",
                "one whose K1 error is nearest K1's average error in that season.",
            ],
            anchor="start",
        )
    )


TRAINING_LABEL: Final = "Training loss"
VALIDATION_LABEL: Final = "Validation loss (held-out weeks)"
STORED_EPOCH_LABEL: Final = "Stored epoch"


def losses_chart(*, root: Path) -> alt.VConcatChart:
    """Return each arm's training and held-out loss for fold 2025-07 and seed 0."""
    month = "2025-07"
    records = []
    for arm in ARM_COLOURS:
        path = root / "chains" / arm / month / "s0" / "losses.json"
        if not path.exists():
            continue
        for step, entry in read_json(path=path).items():
            for epoch in entry["log"]:
                for kind, key in ((TRAINING_LABEL, "train_loss"), (VALIDATION_LABEL, "val_nll")):
                    records.append(
                        {
                            "arm": ARM_NAMES[arm],
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    frame = pl.DataFrame(records)
    arms = [ARM_NAMES[arm] for arm in ARM_COLOURS if ARM_NAMES[arm] in frame["arm"].to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=arms, range=[ARM_COLOURS[a] for a in ARM_COLOURS if ARM_NAMES[a] in arms]
        ),
        legend=top_legend(symbolType="stroke", columns=2),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=[TRAINING_LABEL, VALIDATION_LABEL], range=[[1, 0], [5, 3]]),
        legend=alt.Legend(
            orient="bottom",
            labelLimit=0,
            title=None,
            symbolType="stroke",
            symbolStrokeColor=BLACK_1,
        ),
    )
    panels = []
    for step in ("ens", "finetune"):
        rows = frame.filter((pl.col("step") == step) & (pl.col("epoch") >= LOSS_FIRST_EPOCH[step]))
        lines = alt.Chart(rows, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == VALIDATION_LABEL)).with_columns(
                marker=pl.lit(STORED_EPOCH_LABEL)
            ),
            mark=alt.MarkDef(type="point", filled=True, size=50),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=alt.Scale(domain=arms), legend=None),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=[STORED_EPOCH_LABEL], range=["circle"]),
                legend=alt.Legend(
                    orient="bottom", labelLimit=0, title=None, symbolFillColor=BLACK_1
                ),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                title=f"Step: {step} (from epoch {LOSS_FIRST_EPOCH[step]})",
                width=LOSS_PLOT_WIDTH_PX,
                height=PANEL_HEIGHT_PX,
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Training and validation loss of each arm (smaller is better)",
            subtitle=[
                f"Test month {month}, seed 0. Colour shows the arm. Solid lines are training loss;",
                "dashed lines are validation loss, the unweighted negative log-likelihood of the",
                "held-out weeks. The dot marks the stored epoch. The first step starts at epoch",
                "20, to show the end of its curve.",
            ],
            anchor="start",
        )
    )


def temperature_chart(*, deciles: pl.DataFrame) -> alt.LayerChart | alt.FacetChart:
    """Return each system's mean error by decile of the day's national temperature."""
    frame = deciles.filter(
        (pl.col("origin") == ORIGIN) & pl.col("system").is_in(list(SYSTEM_NAMES))
    ).with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
    lines = alt.Chart(frame, mark=alt.MarkDef(type="line", point=True)).encode(
        x=alt.X(
            "decile:Q",
            title="Decile of the day's national temperature (1 coldest, 10 warmest)",
            axis=alt.Axis(values=list(range(1, 11))),
        ),
        y=alt.Y("mean_error_mw:Q", title="Mean error (MW; positive = forecast too low)"),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(
                domain=list(SYSTEM_NAMES.values()), range=list(SYSTEM_COLOURS.values())
            ),
            legend=top_legend(symbolType=LINE_WITH_DOT, symbolStrokeWidth=1.5),
        ),
    )
    zero = zero_line()
    return alt.layer(lines, zero).properties(
        width=PLOT_WIDTH_PX,
        height=PANEL_HEIGHT_PX + 60,
        title=alt.TitleParams(
            text="Mean error by decile of the day's national temperature",
            subtitle=[
                "A positive mean error means the forecast was too low. Each decile holds about 125",
                "days from January 2023 to May 2026, at 09:00 UTC; K1 averaged over 3 seeds. The",
                "black line is zero: no bias (the forecast is neither too high nor too low).",
            ],
            anchor="start",
        ),
    )


def slice_chart(*, slices: pl.DataFrame) -> alt.Chart:
    """Return each system's MAE on every slice."""
    frame = slices.filter(
        (pl.col("origin") == ORIGIN)
        & pl.col("system").is_in(list(SYSTEM_NAMES))
        & pl.col("slice").is_in(list(SLICE_NAMES))
    ).with_columns(
        slice_name=pl.col("slice").replace_strict(SLICE_NAMES),
        name=pl.col("system").replace_strict(SYSTEM_NAMES),
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="point", filled=True, size=70))
        .encode(
            x=alt.X("mae_mw:Q", title="MAE (MW; smaller is better)", scale=alt.Scale(zero=True)),
            y=alt.Y(
                "slice_name:N",
                title=None,
                sort=list(SLICE_NAMES.values()),
                axis=alt.Axis(labelLimit=0),
            ),
            yOffset=alt.YOffset("name:N", sort=list(SYSTEM_NAMES.values())),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=list(SYSTEM_NAMES.values()), range=list(SYSTEM_COLOURS.values())
                ),
                legend=top_legend(symbolType="circle"),
            ),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 250,
            height=44 * len(SLICE_NAMES),
            title=alt.TitleParams(
                text="Mean absolute error of the median forecast on each slice of the hours",
                subtitle=[
                    "GB national demand at 09:00 UTC; K1 averaged over 3 seeds. A slice is a",
                    "subset of the 29,925 scored hours; the slices carry no intervals.",
                ],
                anchor="start",
            ),
        )
    )


def gsp_chart(*, regional: pl.DataFrame) -> alt.Chart:
    """Return the MAE of K1 and K1-12 on each GSP group, the groups sorted by K1's MAE."""
    frame = regional.filter(pl.col("system").is_in(list(REGIONAL_SYSTEMS))).with_columns(
        group=pl.col("series_id").replace_strict(GSP_GROUPS),
        name=pl.col("system").replace_strict(REGIONAL_SYSTEMS),
    )
    order = (
        frame.filter(pl.col("system") == "k1").sort("mae_mw", descending=True)["group"].to_list()
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="point", filled=True, size=80))
        .encode(
            x=alt.X("mae_mw:Q", title="MAE (MW; smaller is better)", scale=alt.Scale(zero=True)),
            y=alt.Y("group:N", title=None, sort=order, axis=alt.Axis(labelLimit=0)),
            yOffset=alt.YOffset("name:N", sort=list(REGIONAL_SYSTEMS.values())),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=list(REGIONAL_SYSTEMS.values()),
                    range=[ARM_COLOURS[system] for system in REGIONAL_SYSTEMS],
                ),
                legend=top_legend(symbolType="circle"),
            ),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 250,
            height=32 * len(GSP_GROUPS),
            title=alt.TitleParams(
                text="Mean absolute error of K1 on each of the 14 GSP groups",
                subtitle=[
                    "Each GSP group's hourly demand against Elexon's final settlement run,",
                    "29,925 hours, 1 January 2023 to 31 May 2026; 3 seeds averaged;",
                    "K1 issued at 09:00 UTC, K1-12 at 12:00 UTC. Contains BMRS data © Elexon",
                    "Limited copyright and database right 2026.",
                ],
                anchor="start",
            ),
        )
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "docs" / "ml-experiments" / FOLDER,
        help="Where the SVG files go.",
    )
    args = parser.parse_args()
    root = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments" / FOLDER
    scores = root / "scores"
    final = read_json(path=scores / "final.json")
    verdict = read_json(path=scores / "verdict.json")
    slices = pl.read_parquet(scores / "slices.parquet")
    deciles = pl.read_parquet(scores / "temperature_deciles.parquet")
    regional = pl.read_parquet(scores / "regional.parquet")
    rows = pl.read_parquet(scores / "rows.parquet")
    print_headline(slices=slices)
    print_contrasts(final=final, verdict=verdict)
    print_screen_and_controls(scores=scores)
    print_slices(slices=slices, deciles=deciles)
    print_regional(regional=regional)
    contrasts = print_months(rows=rows, final=final)
    print_seeds(rows=rows)
    print_training(root=root)
    print_d1_e200(root=root)
    print_audit_checks(root=root, rows=rows)
    winter, winter_mae, winter_season = pick_week(rows=rows, months=WINTER_MONTHS)
    summer, summer_mae, summer_season = pick_week(rows=rows, months=SUMMER_MONTHS)
    section(title="Weeks drawn (K1 seed 0 MAE of the week against the season's)")
    print(f"winter {winter}: {winter_mae:.1f} against {winter_season:.1f}")
    print(f"summer {summer}: {summer_mae:.1f} against {summer_season:.1f}")
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, alt.TopLevelMixin] = {
        "contrast_months.svg": contrast_chart(contrasts=contrasts),
        "error_by_hour.svg": hour_chart(rows=rows),
        "forecast_weeks.svg": weeks_chart(rows=rows, winter=winter, summer=summer),
        "losses.svg": losses_chart(root=root),
        "error_by_temperature.svg": temperature_chart(deciles=deciles),
        "mae_by_slice.svg": slice_chart(slices=slices),
        "mae_by_gsp_group.svg": gsp_chart(regional=regional),
    }
    for name, chart in charts.items():
        chart.save(str(args.figures_dir / name))
    print(f"\nWrote {list(charts)} to {args.figures_dir}.")


if __name__ == "__main__":
    main()
