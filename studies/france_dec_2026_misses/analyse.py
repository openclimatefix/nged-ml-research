"""Compute every table the page quotes and print it into `report.md`.

Reads `predictions.parquet` and the other tables in the study's data folder. Run with
`uv run python studies/france_dec_2026_misses/analyse.py`.

Sign convention: every error is "forecast minus settled" for solar and wind, so a positive error
means the forecast promised more output than arrived. Demand error is "settled minus forecast", so
a positive error means demand exceeded RTE's forecast. With these two conventions a positive number
always means a shortfall of supply against what the forecast assumed, and the three errors can be
added hour by hour.

Every time is labelled by the start of the hour (solar hours, which the models label by their end,
are shifted back one hour), so the three errors can be added hour by hour.

"Normal" days are the days of November to February held out by the leave-one-month-out folds
(November 2025 to February 2026, and November 2026), for solar and wind, and the same months for
demand. 7 and 8 December 2026 are the event days.
"""

from datetime import date, datetime
from typing import Final

import numpy as np
import polars as pl
from fetch_data import REGIONS, STUDY_DIR
from france_demand_shared import read_power_files
from tempo_check import tempo_section

EVENT_DAYS: Final[tuple[date, ...]] = (date(2026, 12, 7), date(2026, 12, 8))
NORMAL_MONTHS: Final[tuple[str, ...]] = ("2025-11", "2025-12", "2026-01", "2026-02", "2026-11")
MIDDAY_HOURS: Final[tuple[int, int]] = (10, 14)
"""UTC hours 10 to 14 inclusive: the window around the solar peak at this time of year."""
GW: Final[float] = 1000.0
REALTIME_START: Final[date] = date(2026, 9, 1)
"""RTE's consolidated eCO2mix archive ends on 31 August 2026 and the real-time series starts on
1 September. The day-ahead demand error steps by about 2 GW across that date, so the primary
normal set uses real-time days."""


def national_hourly(*, predictions: pl.DataFrame) -> pl.DataFrame:
    """Sum the regional predictions and settled output to a national hourly series, in GW."""
    return (
        predictions.group_by("stage", "fold", "kind", "arm", "time")
        .agg(
            (pl.col("pred_mw").sum() / GW).alias("pred_gw"),
            (pl.col("power_mw").sum() / GW).alias("settled_gw"),
            pl.col("region").n_unique().alias("n_regions"),
        )
        .filter(pl.col("n_regions") == len(REGIONS))
        .with_columns(
            error_gw=pl.col("pred_gw") - pl.col("settled_gw"),
            date=pl.col("time").dt.date(),
            hour=pl.col("time").dt.hour(),
        )
        .sort("kind", "arm", "time")
    )


def national_demand() -> pl.DataFrame:
    """Return hourly national demand and RTE's two forecasts, in GW, from the national series."""
    national = read_power_files(national=True).with_columns(
        pl.col("prevision_j1").cast(pl.Float64, strict=False),
        pl.col("prevision_j").cast(pl.Float64, strict=False),
    )
    # The consolidated archive holds demand every half hour but the forecasts every quarter hour, so
    # each column is averaged over the stamps that have it.
    return (
        national.with_columns(time=pl.col("date_heure").dt.truncate("1h"))
        .group_by("time")
        .agg(
            (pl.col("consommation").mean() / GW).alias("demand_gw"),
            (pl.col("prevision_j1").mean() / GW).alias("j1_gw"),
            (pl.col("prevision_j").mean() / GW).alias("j_gw"),
            (pl.col("eolien").mean() / GW).alias("wind_national_gw"),
            (pl.col("solaire").mean() / GW).alias("solar_national_gw"),
        )
        .drop_nulls(["demand_gw", "j1_gw"])
        .with_columns(
            error_j1_gw=pl.col("demand_gw") - pl.col("j1_gw"),
            error_j_gw=pl.col("demand_gw") - pl.col("j_gw"),
            date=pl.col("time").dt.date(),
            hour=pl.col("time").dt.hour(),
        )
        .sort("time")
    )


def daily_midday(*, frame: pl.DataFrame, value: str, keys: list[str]) -> pl.DataFrame:
    """Return the midday mean and the day maximum.

    Both are per `keys` and date.
    """
    return (
        frame.group_by([*keys, "date"])
        .agg(
            pl.col(value)
            .filter(pl.col("hour").is_between(*MIDDAY_HOURS))
            .mean()
            .alias("midday_mean"),
            pl.col(value).max().alias("day_max"),
            pl.col(value).mean().alias("day_mean"),
            pl.col("hour").n_unique().alias("n_hours"),
        )
        .sort([*keys, "date"])
    )


def percentile_rank(*, normal: np.ndarray, value: float) -> float:
    """Return the percentage of normal values that are at or below `value`."""
    return float(100.0 * np.mean(normal <= value))


def main() -> None:  # noqa: PLR0915 report
    """Write the report and the tables the charts read."""
    predictions = pl.read_parquet(STUDY_DIR / "predictions.parquet").with_columns(
        time=pl.when(pl.col("kind") == "solar")
        .then(pl.col("time") - pl.duration(hours=1))
        .otherwise(pl.col("time"))
    )
    national = national_hourly(predictions=predictions)
    national.write_parquet(STUDY_DIR / "national_hourly.parquet")
    demand = national_demand()
    demand.write_parquet(STUDY_DIR / "national_demand_hourly.parquet")
    lines: list[str] = ["# Report: France, 7 and 8 December 2026", ""]

    # Table 1: how well the weather-to-power models work, out of fold, in normal months.
    folds = national.filter(pl.col("stage") == "leave_one_month_out")
    lines += ["## Out-of-fold skill by arm (all 13 folds, national, GW)", ""]
    table = (
        folds.group_by("kind", "arm")
        .agg(
            pl.col("error_gw").abs().mean().alias("mae_gw"),
            pl.col("error_gw").mean().alias("bias_gw"),
            pl.col("settled_gw").mean().alias("mean_settled_gw"),
            pl.len().alias("n_hours"),
        )
        .sort("kind", "arm")
    )
    lines += [table.to_pandas().to_markdown(index=False, floatfmt=".3f"), ""]
    table.write_csv(STUDY_DIR / "table_skill_by_arm.csv")

    # Table 2: normal daily errors in November to February, and the event days' rank.
    normal_folds = folds.filter(pl.col("fold").is_in(NORMAL_MONTHS))
    daily = daily_midday(frame=national, value="error_gw", keys=["stage", "kind", "arm"])
    normal_daily = daily_midday(frame=normal_folds, value="error_gw", keys=["stage", "kind", "arm"])
    event_daily = daily.filter(
        (pl.col("stage") == "final") & pl.col("date").is_in(list(EVENT_DAYS))
    )
    rows = []
    for event in event_daily.iter_rows(named=True):
        normal = normal_daily.filter(
            (pl.col("kind") == event["kind"]) & (pl.col("arm") == event["arm"])
        )
        metric = "midday_mean" if event["kind"] == "solar" else "day_mean"
        values = normal[metric].drop_nulls().to_numpy()
        rows.append(
            {
                "kind": event["kind"],
                "arm": event["arm"],
                "date": event["date"],
                "event_error_gw": event[metric],
                "normal_mean_gw": float(values.mean()),
                "normal_p05_gw": float(np.percentile(values, 5)),
                "normal_p50_gw": float(np.percentile(values, 50)),
                "normal_p95_gw": float(np.percentile(values, 95)),
                "normal_n_days": len(values),
                "rank_percent": percentile_rank(normal=values, value=event[metric]),
            }
        )
    event_table = pl.DataFrame(rows).sort("kind", "arm", "date")
    event_table.write_csv(STUDY_DIR / "table_event_vs_normal.csv")
    normal_daily.write_parquet(STUDY_DIR / "normal_daily_errors.parquet")
    lines += [
        "## Event-day error against normal days",
        "",
        "Solar: mean over 10 to 14 UTC. Wind: mean over the day. Error is forecast minus settled.",
        "",
        event_table.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]

    # Table 3: the weather forecast's share and the weather-to-power model's own error.
    observed = national.filter(pl.col("arm") == "observed").select(
        "stage", "kind", "time", pl.col("pred_gw").alias("observed_pred_gw")
    )
    split = (
        national.filter(pl.col("arm") != "observed")
        .join(observed, on=["stage", "kind", "time"], how="inner")
        .with_columns(
            forecast_share_gw=pl.col("pred_gw") - pl.col("observed_pred_gw"),
            model_error_gw=pl.col("observed_pred_gw") - pl.col("settled_gw"),
        )
    )
    split.write_parquet(STUDY_DIR / "national_split.parquet")
    split_daily = (
        split.filter(
            (pl.col("stage") == "final")
            & pl.col("date").is_in(list(EVENT_DAYS))
            & pl.col("hour").is_between(*MIDDAY_HOURS)
        )
        .group_by("kind", "arm", "date")
        .agg(
            pl.col("error_gw").mean().alias("total_error_gw"),
            pl.col("forecast_share_gw").mean().alias("weather_forecast_share_gw"),
            pl.col("model_error_gw").mean().alias("weather_to_power_model_error_gw"),
        )
        .sort("kind", "arm", "date")
    )
    normal_split = split.filter(
        (pl.col("stage") == "leave_one_month_out") & pl.col("fold").is_in(NORMAL_MONTHS)
    ).filter(pl.col("hour").is_between(*MIDDAY_HOURS))
    normal_share_days = normal_split.group_by("kind", "arm", "date").agg(
        pl.col("forecast_share_gw").mean().alias("daily_share_gw"),
        pl.col("model_error_gw").mean().alias("daily_model_error_gw"),
    )
    normal_share = normal_share_days.group_by("kind", "arm").agg(
        pl.col("daily_share_gw").mean().alias("normal_mean_share_gw"),
        pl.col("daily_share_gw").std().alias("normal_sd_share_gw"),
        pl.col("daily_share_gw").alias("normal_daily_shares"),
        pl.col("daily_model_error_gw").mean().alias("normal_mean_model_error_gw"),
    )
    split_daily = (
        split_daily.join(normal_share, on=["kind", "arm"], how="left")
        .with_columns(
            share_rank_percent=pl.struct(
                "weather_forecast_share_gw", "normal_daily_shares"
            ).map_elements(
                lambda row: (
                    100.0
                    * float(
                        np.mean(
                            np.array(row["normal_daily_shares"]) <= row["weather_forecast_share_gw"]
                        )
                    )
                ),
                return_dtype=pl.Float64,
            )
        )
        .drop("normal_daily_shares")
    )
    split_daily.write_csv(STUDY_DIR / "table_split.csv")
    lines += [
        "## Split of the midday error: weather forecast's share and weather-to-power model error",
        "",
        (
            "Midday = 10 to 14 UTC mean, national, GW. The weather forecast's share is the"
            " model's output"
        ),
        (
            "on the forecast weather minus its output on the observed-like weather. The model"
            " error is its"
        ),
        (
            "output on the observed-like weather minus the settled output. Wind rows are for the"
            " same hours."
        ),
        "",
        split_daily.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]

    # Table 4: RTE's demand forecast error, normal days and the event days.
    weekdays = demand.filter(pl.col("date").dt.weekday() <= 5)
    in_winter = pl.col("date").dt.strftime("%Y-%m").is_in(NORMAL_MONTHS) | (
        (pl.col("date") >= date(2026, 12, 1)) & (pl.col("date") < date(2026, 12, 7))
    )
    demand_daily = daily_midday(frame=demand, value="error_j1_gw", keys=[]).with_columns(
        weekday=pl.col("date").dt.weekday(), realtime=pl.col("date") >= REALTIME_START
    )
    same_day = daily_midday(frame=demand, value="error_j_gw", keys=[]).with_columns(
        weekday=pl.col("date").dt.weekday(), realtime=pl.col("date") >= REALTIME_START
    )
    complete = pl.col("n_hours") >= 22
    weekday = pl.col("weekday") <= 5
    before_event = pl.col("date") < date(2026, 12, 7)
    winter_days = demand_daily.filter(
        weekday
        & complete
        & before_event
        & pl.col("date").is_in(weekdays.filter(in_winter)["date"].unique().to_list())
    )
    realtime_days = demand_daily.filter(weekday & complete & before_event & pl.col("realtime"))
    realtime_same_day = same_day.filter(weekday & complete & before_event & pl.col("realtime"))
    winter_same_day = same_day.filter(
        weekday & complete & before_event & pl.col("date").is_in(winter_days["date"].to_list())
    )
    demand_rows = []
    for label, subset, source in (
        ("real-time weekdays, 1 Sep to 4 Dec 2026 (primary)", realtime_days, demand_daily),
        ("winter weekdays, Nov-Feb and 1-4 Dec 2026, both data sources", winter_days, demand_daily),
        ("winter Mondays only", winter_days.filter(pl.col("weekday") == 1), demand_daily),
        ("real-time weekdays, same-day forecast (J)", realtime_same_day, same_day),
        ("winter weekdays, same-day forecast (J), both data sources", winter_same_day, same_day),
    ):
        for event_day in EVENT_DAYS:
            event_row = source.filter(pl.col("date") == event_day)
            for metric in ("midday_mean", "day_max"):
                values = subset[metric].drop_nulls().to_numpy()
                demand_rows.append(
                    {
                        "normal_set": label,
                        "date": event_day,
                        "metric": metric,
                        "event_gw": event_row[metric][0],
                        "normal_mean_gw": float(values.mean()),
                        "normal_p05_gw": float(np.percentile(values, 5)),
                        "normal_p95_gw": float(np.percentile(values, 95)),
                        "n_days": len(values),
                        "rank_percent": percentile_rank(normal=values, value=event_row[metric][0]),
                    }
                )
    demand_table = pl.DataFrame(demand_rows)
    demand_table.write_csv(STUDY_DIR / "table_demand_vs_normal.csv")
    winter_days.write_parquet(STUDY_DIR / "normal_daily_demand_errors.parquet")
    realtime_days.write_parquet(STUDY_DIR / "realtime_daily_demand_errors.parquet")
    demand_daily.write_parquet(STUDY_DIR / "daily_demand_errors.parquet")
    step = (
        demand_daily.filter(
            weekday & complete & (pl.col("date") >= date(2026, 6, 1)) & before_event
        )
        .with_columns(month=pl.col("date").dt.strftime("%Y-%m"))
        .group_by("month")
        .agg(pl.col("midday_mean").mean().alias("mean_midday_error_gw"), pl.len().alias("n_days"))
        .sort("month")
    )
    lines += [
        "## RTE demand forecast error (settled minus forecast, GW)",
        "",
        (
            "`midday_mean` is the mean over hours starting 10:00 to 14:00 UTC (10:00 to 15:00)"
            " and `day_max` the largest"
        ),
        (
            "hourly error of the day. The consolidated archive ends on 31 August 2026 and the"
            " real-time series starts on"
        ),
        "1 September; the monthly means below show the step between them.",
        "",
        step.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
        demand_table.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
    hourly_event = demand.filter(pl.col("date").is_in(list(EVENT_DAYS))).select(
        "time", "demand_gw", "j1_gw", "error_j1_gw", "j_gw", "error_j_gw"
    )
    lines += [
        "### Hourly demand and RTE forecasts on the event days (GW)",
        "",
        hourly_event.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]

    # Table 5: what a temperature miss and a radiation miss explain of the demand miss.
    lines += regression_section(national=national, demand=demand)

    lines += tempo_section(demand=demand)

    # Table 6: hour-by-hour sum of the three errors for the event days.
    lines += stacked_section(national=national, demand=demand)

    # Table 7: regional solar shortfall.
    regional = predictions.filter(
        (pl.col("stage") == "final")
        & (pl.col("kind") == "solar")
        & pl.col("time").dt.date().is_in(list(EVENT_DAYS))
        & pl.col("time").dt.hour().is_between(*MIDDAY_HOURS)
    )
    regional_table = (
        regional.group_by("region", "arm", pl.col("time").dt.date().alias("date"))
        .agg(
            ((pl.col("pred_mw") - pl.col("power_mw")).mean() / GW).alias("error_gw"),
            (pl.col("power_mw").mean() / GW).alias("settled_gw"),
            (pl.col("pred_mw").mean() / GW).alias("pred_gw"),
        )
        .with_columns(
            region_name=pl.col("region").replace_strict({k: v[0] for k, v in REGIONS.items()})
        )
        .sort("date", "arm", "region")
    )
    observed_region = regional_table.filter(pl.col("arm") == "observed").select(
        "region", "date", pl.col("pred_gw").alias("observed_pred_gw")
    )
    regional_table = regional_table.join(observed_region, on=["region", "date"]).with_columns(
        weather_share_gw=pl.col("pred_gw") - pl.col("observed_pred_gw")
    )
    regional_table.write_parquet(STUDY_DIR / "regional_solar_event.parquet")
    lines += [
        (
            "## Regional solar at midday on the event days: weather forecast's share (GW), and"
            " total error for the observed-like arm"
        ),
        "",
        regional_table.filter(
            pl.col("arm").is_in(
                ["observed", "ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"]
            )
        )
        .pivot(on="arm", index=["date", "region_name"], values="weather_share_gw")
        .sort("date", "region_name")
        .to_pandas()
        .to_markdown(index=False, floatfmt=".2f"),
        "",
    ]
    (STUDY_DIR / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("Written", datetime.now().isoformat())  # noqa: DTZ005 local


def regression_section(*, national: pl.DataFrame, demand: pl.DataFrame) -> list[str]:
    """Regress the midday demand error on day-ahead temperature and radiation errors."""
    weather = pl.read_parquet(STUDY_DIR / "weather_hourly.parquet")
    regional_demand = pl.read_parquet(STUDY_DIR / "hourly_demand_regional.parquet")
    actuals = pl.read_parquet(STUDY_DIR / "hourly_actuals.parquet").filter(
        pl.col("kind") == "solar"
    )
    forecasts = weather.filter(
        pl.col("source").is_in(["ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe"])
    )
    # Radiation hours are labelled by their end; shift them to the start of the hour like demand.
    forecasts = forecasts.with_columns(sw_time=pl.col("time") - pl.duration(hours=1))
    forecast_mean = forecasts.group_by("region", "time").agg(
        pl.col("temperature_2m").mean().alias("temp_fc"),
        pl.col("shortwave_radiation").mean().alias("sw_fc"),
    )
    sw_fc = (
        forecasts.group_by("region", "sw_time")
        .agg(pl.col("shortwave_radiation").mean().alias("sw_fc"))
        .rename({"sw_time": "time"})
    )
    forecast_mean = forecast_mean.drop("sw_fc").join(sw_fc, on=["region", "time"], how="inner")
    analysis = weather.filter(pl.col("source") == "analysis").select(
        "region", "time", pl.col("temperature_2m").alias("temp_obs")
    )
    satellite = weather.filter(pl.col("source") == "satellite_lsa_saf").select(
        "region",
        pl.col("time") - pl.duration(hours=1),
        pl.col("shortwave_radiation").alias("sw_obs"),
    )
    capacity = actuals.group_by("region", "time").agg(pl.col("capacity").first())
    joined = (
        forecast_mean.join(analysis, on=["region", "time"])
        .join(satellite, on=["region", "time"])
        .join(regional_demand, on=["region", "time"], how="left")
        .join(capacity, on=["region", "time"], how="left")
        .drop_nulls(["temp_fc", "temp_obs", "sw_fc", "sw_obs"])
    )
    by_hour = (
        joined.group_by("time")
        .agg(
            ((pl.col("temp_fc") - pl.col("temp_obs")) * pl.col("consommation").fill_null(1.0)).sum()
            / pl.col("consommation").fill_null(1.0).sum(),
            ((pl.col("sw_fc") - pl.col("sw_obs")) * pl.col("capacity").fill_null(1.0)).sum()
            / pl.col("capacity").fill_null(1.0).sum(),
            pl.len().alias("n_regions"),
        )
        .rename({"temp_fc": "temp_error_c", "sw_fc": "sw_error_wm2"})
        .filter(pl.col("n_regions") == len(REGIONS))
        .with_columns(date=pl.col("time").dt.date(), hour=pl.col("time").dt.hour())
    )
    daily = (
        by_hour.filter(pl.col("hour").is_between(*MIDDAY_HOURS))
        .group_by("date")
        .agg(pl.col("temp_error_c").mean(), pl.col("sw_error_wm2").mean())
        .join(
            demand.filter(pl.col("hour").is_between(*MIDDAY_HOURS))
            .group_by("date")
            .agg(pl.col("error_j1_gw").mean().alias("demand_error_gw")),
            on="date",
        )
        .with_columns(
            month=pl.col("date").dt.strftime("%Y-%m"),
            realtime=(pl.col("date") >= REALTIME_START).cast(pl.Float64),
        )
    )
    fit_days = daily.filter(
        (
            pl.col("month").is_in(NORMAL_MONTHS)
            | pl.col("date").is_between(date(2026, 12, 1), date(2026, 12, 6))
        )
        & (pl.col("date").dt.weekday() <= 5)
    ).drop_nulls()
    fits = {}
    for name, columns in (
        ("plain", ["temp_error_c", "sw_error_wm2"]),
        ("with_source_term", ["temp_error_c", "sw_error_wm2", "realtime"]),
    ):
        fits[name] = fit_with_interval(days=fit_days, columns=columns)
    coefficients = fits["with_source_term"]["coefficients"]
    events = daily.filter(pl.col("date").is_in(list(EVENT_DAYS))).sort("date")
    event_rows = [
        {
            "date": row["date"],
            "demand_error_gw": row["demand_error_gw"],
            "temp_error_c": row["temp_error_c"],
            "sw_error_wm2": row["sw_error_wm2"],
            "explained_by_temperature_gw": coefficients[1] * row["temp_error_c"],
            "explained_by_radiation_gw": coefficients[2] * row["sw_error_wm2"],
        }
        for row in events.iter_rows(named=True)
    ]
    event_table = pl.DataFrame(event_rows)
    event_table.write_csv(STUDY_DIR / "table_regression_events.csv")
    fit_days.write_parquet(STUDY_DIR / "regression_days.parquet")
    by_hour.write_parquet(STUDY_DIR / "weather_errors_hourly.parquet")
    temperature_range = (fit_days["temp_error_c"].min(), fit_days["temp_error_c"].max())
    out = [
        "## What a temperature miss and a radiation miss explain of RTE's demand error",
        "",
        (
            f"Regression over {fit_days.height} weekdays (Nov-Feb and 1-6 Dec 2026), midday means"
            " (hours starting 10:00 to 14:00 UTC). Day-ahead errors are the three-model mean"
            " forecast minus the observed-like weather: temperature weighted by regional demand,"
            " radiation by solar capacity. Intervals resample whole months. The temperature"
            f" errors of the fitting days range from {temperature_range[0]:.2f} to"
            f" {temperature_range[1]:.2f} degrees C."
        ),
        "",
    ]
    for name, fit in fits.items():
        out += [f"### Fit: {name}", ""]
        for index, term in enumerate(fit["terms"]):
            out.append(
                f"- {term}: {fit['coefficients'][index]:.3f} (95% interval {fit['low'][index]:.3f} "
                f"to {fit['high'][index]:.3f})"
            )
        out += [f"- R-squared: {fit['r_squared']:.2f}.", ""]
    out += [event_table.to_pandas().to_markdown(index=False, floatfmt=".2f"), ""]
    return out


def fit_with_interval(*, days: pl.DataFrame, columns: list[str]) -> dict:
    """Least-squares fit of the demand error on `columns`, with a month-resampled 95% interval."""

    def design(frame: pl.DataFrame) -> np.ndarray:
        return np.column_stack(
            [np.ones(frame.height), *[frame[name].to_numpy() for name in columns]]
        )

    target = days["demand_error_gw"].to_numpy()
    coefficients, *_ = np.linalg.lstsq(design(days), target, rcond=None)
    fitted = design(days) @ coefficients
    r_squared = 1.0 - ((target - fitted) ** 2).sum() / ((target - target.mean()) ** 2).sum()
    months = sorted(days["month"].unique().to_list())
    by_month = {month: days.filter(pl.col("month") == month) for month in months}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        sampled = rng.choice(months, size=len(months), replace=True)
        subset = pl.concat([by_month[month] for month in sampled])
        beta, *_ = np.linalg.lstsq(design(subset), subset["demand_error_gw"].to_numpy(), rcond=None)
        draws.append(beta)
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {
        "terms": ["intercept", *columns],
        "coefficients": coefficients,
        "low": low,
        "high": high,
        "r_squared": float(r_squared),
    }


def stacked_section(*, national: pl.DataFrame, demand: pl.DataFrame) -> list[str]:
    """Add the demand, solar, and wind errors hour by hour for the event days, per arm."""
    final = national.filter((pl.col("stage") == "final") & pl.col("date").is_in(list(EVENT_DAYS)))
    solar = final.filter(pl.col("kind") == "solar").select(
        "arm", "time", pl.col("error_gw").alias("solar_gw")
    )
    wind = final.filter(pl.col("kind") == "wind").select(
        "arm", "time", pl.col("error_gw").alias("wind_gw")
    )
    stacked = (
        solar.join(wind, on=["arm", "time"], how="inner")
        .join(
            demand.select("time", pl.col("error_j1_gw").alias("demand_gw")), on="time", how="inner"
        )
        .with_columns(total_gw=pl.col("solar_gw") + pl.col("wind_gw") + pl.col("demand_gw"))
        .sort("arm", "time")
    )
    stacked.write_parquet(STUDY_DIR / "stacked_errors.parquet")
    peak = (
        stacked.filter(pl.col("arm") != "observed")
        .sort("total_gw", descending=True)
        .group_by("arm", pl.col("time").dt.date().alias("date"))
        .first()
        .sort("arm", "date")
        .select("arm", "date", "time", "solar_gw", "wind_gw", "demand_gw", "total_gw")
    )
    peak.write_csv(STUDY_DIR / "table_stacked_peak.csv")
    return [
        "## Largest hourly total of the three errors, per forecast arm (GW)",
        "",
        (
            "Solar and wind: forecast minus settled. Demand: settled minus RTE's day-ahead"
            " forecast. The"
        ),
        (
            "total is their sum in the same hour; the solar and wind parts come from our"
            " reconstruction."
        ),
        "",
        peak.to_pandas().to_markdown(index=False, floatfmt=".2f"),
        "",
    ]


if __name__ == "__main__":
    main()
