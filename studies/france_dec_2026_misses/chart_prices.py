"""Draw the figure of French electricity prices on 1 to 9 December 2026.

Two panels. Panel 1 shows the day-ahead price and the imbalance price every 15 minutes through 1 to
9 December, with Monday 7 December shaded. Panel 2 shows Monday's hourly profile through the day
against the range and median of the other complete weekdays from 23 November to 18 December 2026,
excluding 7 and 8 December. Both prices are in euros per megawatt-hour on French local time.

The day-ahead price is Energy-Charts' copy of the EPEX SPOT auction result. The imbalance price is
ENTSO-E's published price for the French balancing area, in the column that RTE charges a balance
responsible party whose group of producers and consumers is short of electricity (a negative
imbalance). The column for a party with a surplus is about 10% lower. The ENTSO-E file is labelled
with local time (CET/CEST) and holds one row per 15 minutes in file order, so each row's UTC start
is the start stamp in the file name plus 15 minutes for each row, as in `entsoe_check.utc_times`.

Run: `uv run python studies/france_dec_2026_misses/chart_prices.py --data-dir <study data folder>
--output-dir <output folder>`. Writes `figure_prices.svg`, `figure_prices.png`, and
`table_prices.csv` into the output folder.
"""

import argparse
import re
import subprocess
import textwrap
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import INPUTS_FOLDER

LOCAL_TIMEZONE: Final[str] = "Europe/Paris"
FIRST_DAY: Final[date] = date(2026, 12, 1)
LAST_DAY: Final[date] = date(2026, 12, 9)
MONDAY: Final[date] = date(2026, 12, 7)
EXCLUDED_DAYS: Final[tuple[date, ...]] = (date(2026, 12, 7), date(2026, 12, 8))
REFERENCE_FIRST_DAY: Final[date] = date(2026, 11, 23)
REFERENCE_LAST_DAY: Final[date] = date(2026, 12, 18)
FIRST_WEEKDAY_NUMBER_OF_WEEKEND: Final[int] = 6
"""Polars numbers Monday 1 to Sunday 7, so a weekday has a number below 6."""
QUARTERS_PER_DAY: Final[int] = 96
HOURS_PER_DAY: Final[int] = 24
IMBALANCE_FILE: Final[str] = "GUI_BALANCING_IMBALANCE_202512312300-202612312300.csv"
IMBALANCE_COLUMN: Final[str] = "-Imbalance Price (EUR/MWh)"
"""The price that RTE charges a party short of electricity (negative imbalance). The `+` column,
paid to a party with a surplus, is this price times (1 - k) / (1 + k), about 10% lower in
December 2026."""
FILE_STAMP: Final[str] = "202512312300"
"""The start stamp in the imbalance file's name, a UTC time as `yyyymmddHHMM`."""


def _naive_utc(*, year: int, month: int, day: int, hour: int = 0) -> datetime:
    """Build a naive datetime that stands for a UTC time, as the data's columns do."""
    return datetime(year, month, day, hour, tzinfo=UTC).replace(tzinfo=None)


def _local_midnight(*, day: date) -> datetime:
    """Build the naive French local time of midnight at the start of a local day."""
    return datetime.combine(day, time())


FILE_START_UTC: Final[datetime] = _naive_utc(year=2025, month=12, day=31, hour=23)
QUARTER_MINUTES: Final[int] = 15
QUARTER: Final[timedelta] = timedelta(minutes=QUARTER_MINUTES)

DAY_AHEAD: Final[str] = "Day-ahead price (agreed the day before)"
IMBALANCE: Final[str] = "Imbalance price charged to a party short of electricity"
MONDAY_BAND: Final[str] = "Monday 7 December"
MONDAY_DAY_AHEAD: Final[str] = "Monday 7 December, day-ahead price"
MONDAY_IMBALANCE: Final[str] = "Monday 7 December, imbalance price"
BAND: Final[str] = "Comparison weekdays, lowest to highest"
MEDIAN: Final[str] = "Comparison weekdays, median"
PRICE_COLOURS: Final[dict[str, str]] = {DAY_AHEAD: ocf.DATA_BLUE, IMBALANCE: ocf.BRAND_ORANGE}
MONDAY_COLOURS: Final[dict[str, str]] = {
    MONDAY_DAY_AHEAD: ocf.DATA_BLUE,
    MONDAY_IMBALANCE: ocf.BRAND_ORANGE,
    MEDIAN: ocf.BLACK_1,
}
SOLID: Final[list[int]] = [1, 0]
DASHED: Final[list[int]] = [6, 4]
MONDAY_DASHES: Final[dict[str, list[int]]] = {
    MONDAY_DAY_AHEAD: SOLID,
    MONDAY_IMBALANCE: SOLID,
    MEDIAN: DASHED,
}
SHADE_GREY: Final[str] = "#D9D9D9"
MONDAY_SHADE: Final[str] = "#E6E6E6"
PANEL_NAMES: Final[dict[str, str]] = {
    "day_ahead": "Day-ahead price",
    "imbalance": "Imbalance price charged to a party short of electricity",
}

WIDTH: Final[int] = CONTENT_WIDTH_PX - 110
TITLE_LINE: Final[int] = 100
"""Characters that fit one line of the title at the plot's width."""
SUBTITLE_LINE: Final[int] = 125
"""Characters that fit one line of the subtitle at the plot's width."""
HEIGHT_TOP: Final[int] = 230
HEIGHT_PROFILE: Final[int] = 150
PRICE_TITLE: Final[str] = "Price (euros per megawatt-hour)"


def read_day_ahead(*, data_dir: Path) -> pl.DataFrame:
    """Read Energy-Charts' day-ahead price for France.

    Args:
        data_dir: The study data folder, which holds `inputs/prices/day_ahead_fr.parquet`.

    Returns:
        Columns `time_utc` and `day_ahead`, one row per price interval.

    Raises:
        ValueError: If any row from the reference window onward is not a 15-minute price.
    """
    frame = pl.read_parquet(data_dir / INPUTS_FOLDER / "prices" / "day_ahead_fr.parquet")
    coarse = frame.filter(
        pl.col("time_utc") >= _naive_utc(year=2026, month=11, day=22),
        pl.col("resolution_minutes") != QUARTER_MINUTES,
    )
    if coarse.height > 0:
        message = f"{coarse.height} day-ahead rows from 22 November 2026 are not 15-minute prices"
        raise ValueError(message)
    return frame.select("time_utc", day_ahead="price_eur_mwh").sort("time_utc")


def read_imbalance(*, data_dir: Path) -> pl.DataFrame:
    """Read ENTSO-E's imbalance price for France, with each row's UTC start.

    Rows whose price is "-" (not yet published) become null.

    Args:
        data_dir: The study data folder, which holds `inputs/entsoe_prices/`.

    Returns:
        Columns `time_utc` and `imbalance`, one row per 15 minutes.

    Raises:
        ValueError: If the file name's stamp is unexpected, a price is neither a number nor "-", or
            any row's label differs from its UTC-derived French local time.
    """
    path = data_dir / INPUTS_FOLDER / "entsoe_prices" / IMBALANCE_FILE
    raw = pl.read_csv(path, infer_schema=False)
    stamp = re.search(r"IMBALANCE_(\d{12})-", path.name)
    if stamp is None or stamp.group(1) != FILE_STAMP:
        message = f"Unexpected file name stamp in {path.name}"
        raise ValueError(message)
    bad = raw.filter(
        pl.col(IMBALANCE_COLUMN).cast(pl.Float64, strict=False).is_null()
        & (pl.col(IMBALANCE_COLUMN) != "-")
    )
    if bad.height > 0:
        message = f"{bad.height} imbalance prices are neither numeric nor '-'"
        raise ValueError(message)
    frame = raw.with_row_index("row").select(
        time_utc=pl.lit(FILE_START_UTC) + pl.col("row").cast(pl.Int64) * QUARTER,
        label=pl.col("ISP (CET/CEST)"),
        imbalance=pl.col(IMBALANCE_COLUMN).cast(pl.Float64, strict=False),
    )
    local_label = (
        frame["time_utc"]
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(LOCAL_TIMEZONE)
        .dt.strftime("%d/%m/%Y %H:%M")
    )
    mismatched = frame.with_columns(local=local_label).filter(
        pl.col("label").str.slice(0, 16) != pl.col("local")
    )
    if mismatched.height > 0:
        message = f"{mismatched.height} labels differ from the UTC-derived local time"
        raise ValueError(message)
    return frame.select("time_utc", "imbalance")


def to_local(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add naive French local time, the local date, and the local hour of the day.

    Args:
        frame: A frame with a naive UTC column `time_utc`.

    Returns:
        The frame with `local_time`, `local_date`, `hour`, and `weekday` columns added.
    """
    local = (
        pl.col("time_utc")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(LOCAL_TIMEZONE)
        .dt.replace_time_zone(None)
    )
    return frame.with_columns(local_time=local).with_columns(
        local_date=pl.col("local_time").dt.date(),
        hour=pl.col("local_time").dt.hour(),
        weekday=pl.col("local_time").dt.weekday(),
    )


def build_prices(*, data_dir: Path) -> pl.DataFrame:
    """Join the two prices on UTC time, both at 15-minute spacing, and add local time.

    Args:
        data_dir: The study data folder.

    Returns:
        One row per 15 minutes with `day_ahead` and `imbalance`, null where a source has no value.
    """
    day_ahead = read_day_ahead(data_dir=data_dir).filter(pl.col("time_utc").dt.minute() % 15 == 0)
    imbalance = read_imbalance(data_dir=data_dir)
    joined = imbalance.join(day_ahead, on="time_utc", how="left", maintain_order="left")
    return to_local(frame=joined)


def complete_days(*, prices: pl.DataFrame) -> pl.DataFrame:
    """Keep only local days with a value of both prices in every 15-minute interval.

    Args:
        prices: The output of `build_prices`.

    Returns:
        The rows of the complete local days.
    """
    counts = prices.group_by("local_date").agg(
        pl.col("day_ahead").drop_nulls().len().alias("n_day_ahead"),
        pl.col("imbalance").drop_nulls().len().alias("n_imbalance"),
    )
    full = counts.filter(
        (pl.col("n_day_ahead") == QUARTERS_PER_DAY) & (pl.col("n_imbalance") == QUARTERS_PER_DAY)
    )
    return prices.join(full.select("local_date"), on="local_date", how="semi")


def reference_days(*, prices: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of the comparison weekdays that the figure compares Monday with.

    Args:
        prices: The output of `build_prices`.

    Returns:
        Rows of complete weekdays from 23 November to 18 December 2026, without 7 and 8 December.
    """
    return complete_days(prices=prices).filter(
        pl.col("local_date").is_between(REFERENCE_FIRST_DAY, REFERENCE_LAST_DAY),
        pl.col("weekday") < FIRST_WEEKDAY_NUMBER_OF_WEEKEND,
        ~pl.col("local_date").is_in(list(EXCLUDED_DAYS)),
    )


def daily_stats(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Compute each local day's mean and maximum of both prices.

    Args:
        frame: Rows with `local_date`, `day_ahead`, and `imbalance`.

    Returns:
        One row per local day.
    """
    return (
        frame.group_by("local_date")
        .agg(
            pl.col("day_ahead").mean().alias("day_ahead_mean"),
            pl.col("day_ahead").max().alias("day_ahead_max"),
            pl.col("imbalance").mean().alias("imbalance_mean"),
            pl.col("imbalance").max().alias("imbalance_max"),
        )
        .sort("local_date")
    )


def build_table(*, prices: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Build the table of daily means and maxima for 1 to 9 December and the comparison weekdays.

    Args:
        prices: The output of `build_prices`.
        reference: The output of `reference_days`.

    Returns:
        One row per day, then one row for the comparison weekdays: the mean of their daily means,
        and in the `_max` columns the mean of their daily maxima, not the highest value. Euros per
        megawatt-hour, rounded to 1 decimal place.
    """
    window = prices.filter(pl.col("local_date").is_between(FIRST_DAY, LAST_DAY))
    days = daily_stats(frame=window).select(
        pl.col("local_date").dt.strftime("%a %d %b %Y").alias("day"), pl.exclude("local_date")
    )
    reference_daily = daily_stats(frame=reference)
    comparison = reference_daily.select(
        pl.lit(f"Comparison weekdays (mean of {reference_daily.height} daily values)").alias("day"),
        pl.exclude("local_date").mean(),
    )
    return pl.concat([days, comparison]).with_columns(pl.exclude("day").round(1))


def hourly_profile(*, frame: pl.DataFrame, value: str) -> pl.DataFrame:
    """Average one price over each local hour of each local day.

    Args:
        frame: Rows with `local_date`, `hour`, and the price column.
        value: The price column's name.

    Returns:
        One row per local day and hour, with the price in column `price`.
    """
    return (
        frame.group_by("local_date", "hour")
        .agg(pl.col(value).mean().alias("price"))
        .sort("local_date", "hour")
    )


def profile_summary(*, prices: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Build the data of panel 2: Monday's hourly price and the other weekdays' range and median.

    The frame repeats hour 23 as hour 24 so that a step line fills the last hour.

    Args:
        prices: The output of `build_prices`.
        reference: The output of `reference_days`.

    Returns:
        Columns `panel`, `hour`, `monday`, `low`, `high`, and `median`.
    """
    parts = []
    for key in PANEL_NAMES:
        usual = (
            hourly_profile(frame=reference, value=key)
            .group_by("hour")
            .agg(
                pl.col("price").min().alias("low"),
                pl.col("price").max().alias("high"),
                pl.col("price").median().alias("median"),
            )
        )
        monday = hourly_profile(
            frame=prices.filter(pl.col("local_date") == MONDAY), value=key
        ).select("hour", monday="price")
        merged = usual.join(monday, on="hour", how="left").sort("hour")
        last = merged.filter(pl.col("hour") == HOURS_PER_DAY - 1).with_columns(
            hour=pl.lit(HOURS_PER_DAY, dtype=pl.Int8)
        )
        merged = pl.concat([merged, last.cast(merged.schema)])
        parts.append(merged.with_columns(panel=pl.lit(PANEL_NAMES[key])))
    return pl.concat(parts)


def _wrap(*, text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width)


def _scale(*, colours: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(colours), range=list(colours.values()))


def _legend(*, symbol_type: str = "stroke", dash: list[int] | None = None) -> alt.Legend:
    return alt.Legend(
        title=None,
        orient="top",
        direction="vertical",
        symbolType=symbol_type,
        symbolStrokeWidth=2.5,
        symbolSize=300,
        labelFontSize=11,
        labelLimit=500,
        symbolDash=dash if dash is not None else alt.Undefined,
    )


def top_panel(*, prices: pl.DataFrame) -> alt.LayerChart:
    """Draw panel 1, the two prices through 1 to 9 December with Monday shaded.

    Args:
        prices: The output of `build_prices`.

    Returns:
        The layered chart.
    """
    window = (
        prices.filter(pl.col("local_date").is_between(FIRST_DAY, LAST_DAY))
        .unpivot(
            on=["day_ahead", "imbalance"],
            index="local_time",
            variable_name="kind",
            value_name="price",
        )
        .with_columns(
            series=pl.when(pl.col("kind") == "day_ahead")
            .then(pl.lit(DAY_AHEAD))
            .otherwise(pl.lit(IMBALANCE))
        )
    )
    start = _local_midnight(day=FIRST_DAY)
    end = _local_midnight(day=LAST_DAY + timedelta(days=1))
    domain = alt.Scale(domain=[start.isoformat(), end.isoformat()], nice=False)
    band = pl.DataFrame(
        {
            "start": [_local_midnight(day=MONDAY)],
            "end": [_local_midnight(day=MONDAY + timedelta(days=1))],
            "label": [MONDAY_BAND],
        }
    )
    shade = (
        alt.Chart(band)  # ty: ignore[missing-attribute]
        .mark_rect(opacity=0.8)
        .encode(
            x=alt.X("start:T", scale=domain),
            x2="end:T",
            fill=alt.Fill(
                "label:N",
                scale=alt.Scale(domain=[MONDAY_BAND], range=[MONDAY_SHADE]),
                legend=_legend(symbol_type="square"),
            ),
        )
    )
    lines = (
        alt.Chart(window)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.5, aria=False)
        .encode(
            x=alt.X(
                "local_time:T",
                scale=domain,
                axis=alt.Axis(
                    title="Day, French local time (midnight at each tick)",
                    format="%a %-d",
                    tickCount=alt.TickCount(interval="day", step=1),
                ),
            ),
            y=alt.Y("price:Q", title=PRICE_TITLE),
            color=alt.Color("series:N", scale=_scale(colours=PRICE_COLOURS), legend=_legend()),
        )
    )
    return alt.layer(shade, lines).properties(width=WIDTH, height=HEIGHT_TOP)  # ty: ignore[invalid-explicit-return]


def profile_panel(*, summary: pl.DataFrame) -> alt.FacetChart:
    """Draw panel 2, Monday's hourly profile against the other weekdays, one row per price.

    Args:
        summary: The output of `profile_summary`.

    Returns:
        The faceted chart.
    """
    x = alt.X(
        "hour:Q",
        scale=alt.Scale(domain=[0, HOURS_PER_DAY], nice=False),
        axis=alt.Axis(values=[0, 6, 12, 18, 24], title="Hour of the day, French local time"),
    )
    y_title = PRICE_TITLE
    rows = summary.with_columns(
        band_label=pl.lit(BAND),
        median_label=pl.lit(MEDIAN),
        monday_label=pl.when(pl.col("panel") == PANEL_NAMES["day_ahead"])
        .then(pl.lit(MONDAY_DAY_AHEAD))
        .otherwise(pl.lit(MONDAY_IMBALANCE)),
    )
    band = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_area(interpolate="step-after", opacity=0.9)
        .encode(
            x=x,
            y=alt.Y("low:Q", title=y_title),
            y2="high:Q",
            fill=alt.Fill(
                "band_label:N",
                scale=alt.Scale(domain=[BAND], range=[SHADE_GREY]),
                legend=_legend(symbol_type="square"),
            ),
        )
    )
    line_scale = alt.Scale(domain=list(MONDAY_COLOURS), range=list(MONDAY_COLOURS.values()))
    dash_scale = alt.Scale(domain=list(MONDAY_DASHES), range=list(MONDAY_DASHES.values()))
    median = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2, aria=False)
        .encode(
            x=x,
            y="median:Q",
            color=alt.Color("median_label:N", scale=line_scale, legend=_legend(dash=DASHED)),
            strokeDash=alt.StrokeDash("median_label:N", scale=dash_scale, legend=None),
        )
    )
    monday = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_line(interpolate="step-after", strokeWidth=2.5, aria=False)
        .encode(
            x=x,
            y="monday:Q",
            color=alt.Color("monday_label:N", scale=line_scale, legend=_legend()),
            strokeDash=alt.StrokeDash("monday_label:N", scale=dash_scale, legend=None),
        )
    )
    layered = alt.layer(band, median, monday).properties(width=WIDTH, height=HEIGHT_PROFILE)
    header = alt.Header(labelOrient="top", labelAnchor="start", labelFontSize=12)
    return layered.facet(  # ty: ignore[invalid-explicit-return]
        row=alt.Row("panel:N", title=None, header=header), data=rows
    ).resolve_scale(y="independent")


def headline_numbers(*, table: pl.DataFrame) -> dict[str, float]:
    """Pick out the numbers that the title quotes.

    Args:
        table: The output of `build_table`.

    Returns:
        Monday's and the comparison weekdays' mean imbalance and day-ahead prices, and the maxima.
    """
    monday = table.filter(pl.col("day").str.contains("07 Dec"))
    comparison = table.filter(pl.col("day").str.starts_with("Comparison"))
    return {
        "monday_mean": monday["imbalance_mean"].item(),
        "comparison_mean": comparison["imbalance_mean"].item(),
        "monday_da": monday["day_ahead_mean"].item(),
        "comparison_da": comparison["day_ahead_mean"].item(),
        "monday_max": monday["imbalance_max"].item(),
        "comparison_max": comparison["imbalance_max"].item(),
    }


NUMBER_WORDS: Final[tuple[str, ...]] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
"""Each number below 10 in words, for a ratio the title quotes without a unit."""


def _in_words(*, number: int) -> str:
    """Write a number below 10 in words and a larger number as numerals."""
    return NUMBER_WORDS[number] if 0 <= number < len(NUMBER_WORDS) else str(number)


def figure_text(
    *, numbers: dict[str, float], reference_count: int, first: date, last: date
) -> tuple[str, str]:
    """Write the title and subtitle, filled with the headline numbers.

    Args:
        numbers: The output of `headline_numbers`.
        reference_count: How many comparison weekdays the figure holds.
        first: The first comparison weekday.
        last: The last comparison weekday.

    Returns:
        The title and the subtitle.
    """
    n = numbers
    title = (
        f"On Monday 7 December 2026, the imbalance price for a party short of electricity "
        f"averaged {n['monday_mean']:.0f} euros per megawatt-hour over the day, about "
        f"{_in_words(number=round(n['monday_mean'] / n['comparison_mean']))} times the comparison "
        "weekdays' average; the day-ahead price was "
        f"{100 * (n['monday_da'] / n['comparison_da'] - 1):.0f}% above its comparison-weekday "
        "average"
    )
    subtitle = (
        "Euros per megawatt-hour in France, in French local time (UTC plus 1 hour), unlike the "
        "page's other figures. Top panel: both prices every 15 minutes; lower panels: hourly "
        "averages. A higher price means electricity was scarcer. The day-ahead price is set in "
        "an auction on the day before. The imbalance price is what RTE, the operator of the "
        "French high-voltage grid, charges a balance responsible party (a company answerable "
        "for a group of producers and consumers) whose group put less electricity into the "
        "grid, or took more out, than it had contracted. A party with a surplus is paid a price "
        "about 10% below the price charged to a party that is short. The title's averages cover "
        "the whole French day, "
        "all 96 quarter-hours. The comparison weekdays' average is the mean of each comparison "
        "weekday's daily mean. RTE may still revise "
        "these December prices: ENTSO-E "
        "(the European Network of Transmission System Operators for Electricity) marks the "
        "matching imbalance volumes as not yet final. "
        f"Comparison weekdays are the {reference_count} complete weekdays from {first:%-d %B} to "
        f"{last:%-d %B %Y}, without 7 and 8 December. Monday 7 and Tuesday 8 December were red "
        "days of the Tempo retail tariff of EDF (Électricité de France), whose day colours RTE "
        "sets; red days carry Tempo's "
        "highest price."
    )
    return title, subtitle


def build_chart(
    *, prices: pl.DataFrame, summary: pl.DataFrame, title: str, subtitle: str
) -> alt.VConcatChart:
    """Stack the two panels under the title.

    Args:
        prices: The output of `build_prices`.
        summary: The output of `profile_summary`.
        title: The figure's title.
        subtitle: The figure's subtitle.

    Returns:
        The finished chart.
    """
    stacked = alt.vconcat(top_panel(prices=prices), profile_panel(summary=summary), spacing=30)
    return (
        stacked.resolve_scale(color="independent", fill="independent", strokeDash="independent")  # ty: ignore[missing-attribute]
        .resolve_legend(color="independent", fill="independent")
        .properties(
            title=alt.TitleParams(
                _wrap(text=title, width=TITLE_LINE),
                subtitle=_wrap(text=subtitle, width=SUBTITLE_LINE),
                anchor="start",
                fontSize=14,
                subtitleFontSize=11,
                subtitleColor="#444444",
            )
        )
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )


def save(*, chart: alt.VConcatChart, output_dir: Path) -> None:
    """Write the SVG, optimise it, and write a PNG preview.

    Args:
        chart: The finished chart.
        output_dir: The folder to write into.
    """
    svg = output_dir / "figure_prices.svg"
    chart.save(svg)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)],
        check=True,
    )
    chart.save(output_dir / "figure_prices.png", scale_factor=2)


def main() -> None:
    """Build the table and the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Study data folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prices = build_prices(data_dir=args.data_dir)
    reference = reference_days(prices=prices)
    reference_count = reference["local_date"].n_unique()
    table = build_table(prices=prices, reference=reference)
    table.write_csv(args.output_dir / "table_prices.csv")
    print(table)
    reference_dates = sorted(reference["local_date"].unique().to_list())
    print("reference days:", reference_dates)

    summary = profile_summary(prices=prices, reference=reference)
    title, subtitle = figure_text(
        numbers=headline_numbers(table=table),
        reference_count=reference_count,
        first=reference_dates[0],
        last=reference_dates[-1],
    )
    save(
        chart=build_chart(prices=prices, summary=summary, title=title, subtitle=subtitle),
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
