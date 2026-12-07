"""Experiment 773: patterns in Elexon's estimate flags, and the roughness of estimated values.

Reads `collapsed.parquet` (see `e00773_survey.collapse`) and writes small tables under `tables/`
that the figures and the write-up read. Prints every number the write-up quotes. Run with
`DATA_PATH_INTERNAL` set, inside a memory-capped scope, with this folder on `PYTHONPATH`.
"""

import json
from datetime import timedelta
from typing import Final

import e00773_survey as survey
import polars as pl

HALF_HOUR: Final = timedelta(minutes=30)
WIDE_SHARE: Final = 0.10
"""A half-hour is a "wide" one when at least this share of the ids that report it are estimated."""
MIN_DIFFS: Final = 48
"""Fewest half-hour changes of each kind that a week needs to count as matched in the roughness."""
MIN_DAILY_RANGE_MW: Final = 5.0
"""Ids whose median daily range is lower are left out of the roughness summary (near-constant)."""


def window_frame() -> pl.DataFrame:
    """Return the window's half-hours with the number of ids reporting and estimated at each."""
    frame = survey.in_window(frame=survey.collapse()).select(
        "gsp", "group", "time", "mw", "estimated", "ii_estimated", "ii_known", "rank"
    )
    return frame.collect().with_columns(
        n_est=pl.col("estimated").sum().over("time"), n_rep=pl.len().over("time")
    )


def overall(*, frame: pl.DataFrame) -> dict[str, object]:
    """Return the pooled shares by run and by year."""
    out: dict[str, object] = {}
    out["share_latest"] = frame["estimated"].mean()
    known = frame.filter(pl.col("ii_known"))
    out["share_first"] = known["ii_estimated"].mean()
    out["share_latest_where_first"] = known["estimated"].mean()
    out["share_first_n"] = known.height
    out["n_ids"] = frame["gsp"].n_unique()
    out["n_half_hours"] = frame.height
    by_run = (
        frame.group_by("rank").agg(n=pl.len(), share_latest=pl.col("estimated").mean()).sort("rank")
    )
    by_run.write_csv(survey.TABLES / "by_run.csv")
    print(by_run)
    by_year = (
        frame.with_columns(year=pl.col("time").dt.year())
        .group_by("year")
        .agg(
            n=pl.len(),
            share_latest=pl.col("estimated").mean(),
            share_first=pl.col("ii_estimated").filter(pl.col("ii_known")).mean(),
            share_latest_df=pl.col("estimated").filter(pl.col("rank") == 7).mean(),
            share_df=(pl.col("rank") == 7).mean(),
            ids_ever=pl.col("gsp").filter(pl.col("estimated")).n_unique(),
            ids=pl.col("gsp").n_unique(),
        )
        .sort("year")
    )
    by_year.write_csv(survey.TABLES / "by_year.csv")
    print(by_year)
    return out


def weekly_matrix(*, frame: pl.DataFrame) -> None:
    """Write the weekly share per id, and the daily share of ids that are estimated."""
    weekly = (
        frame.with_columns(week=pl.col("time").dt.truncate("1w"))
        .group_by("gsp", "group", "week")
        .agg(share=pl.col("estimated").mean(), n=pl.len())
        .sort("gsp", "week")
    )
    weekly.cast({"gsp": pl.String, "group": pl.String}).write_parquet(
        survey.TABLES / "weekly.parquet"
    )
    daily = (
        frame.with_columns(day=pl.col("time").dt.truncate("1d"))
        .group_by("day")
        .agg(
            share_ids=(pl.col("estimated").sum() / pl.len()),
            n_ids=pl.col("gsp").n_unique(),
            share_ids_df=pl.col("estimated").filter(pl.col("rank") == 7).sum()
            / pl.col("rank").eq(7).sum(),
        )
        .sort("day")
    )
    daily.write_parquet(survey.TABLES / "daily.parquet")


def simultaneity(*, frame: pl.DataFrame) -> dict[str, object]:
    """Return how many ids are estimated at once, and the busiest days."""
    est = frame.filter(pl.col("estimated"))
    wide = est.filter(pl.col("n_est") / pl.col("n_rep") >= WIDE_SHARE)
    out: dict[str, object] = {
        "n_est": est.height,
        "share_est_in_wide_half_hours": wide.height / est.height,
        "share_est_alone": est.filter(pl.col("n_est") == 1).height / est.height,
        "share_est_with_up_to_4": est.filter(pl.col("n_est") <= 4).height / est.height,
    }
    id_days = (
        est.with_columns(day=pl.col("time").dt.truncate("1d"))
        .group_by("gsp", "day")
        .agg(pl.len())
        .with_columns(n_ids=pl.len().over("day"))
    )
    out["id_days_with_estimate"] = id_days.height
    out["share_id_days_on_days_with_10_or_more_ids"] = (id_days["n_ids"] >= 10).mean()
    out["median_ids_estimated_per_day"] = (
        id_days.group_by("day").agg(pl.col("n_ids").first())["n_ids"].median()
    )
    per_time = frame.group_by("time").agg(n_est=pl.col("estimated").sum(), n_rep=pl.len())
    out["wide_half_hours"] = per_time.filter(pl.col("n_est") / pl.col("n_rep") >= WIDE_SHARE).height
    out["half_hours_total"] = per_time.height
    out["half_hours_any_estimated"] = per_time.filter(pl.col("n_est") > 0).height
    out["half_hours_max_n_est"] = per_time["n_est"].max()
    first = (
        frame.filter(pl.col("ii_known"))
        .group_by("time")
        .agg(n_est=pl.col("ii_estimated").sum(), n_rep=pl.len())
    )
    out["first_run_wide_half_hours"] = first.filter(
        pl.col("n_est") / pl.col("n_rep") >= WIDE_SHARE
    ).height
    out["first_run_max_n_est"] = first["n_est"].max()
    out["first_run_max_share"] = (first["n_est"] / first["n_rep"]).max()
    wide_days = (
        first.filter(pl.col("n_est") / pl.col("n_rep") >= WIDE_SHARE)
        .with_columns(day=pl.col("time").dt.truncate("1d"))
        .group_by("day")
        .agg(max_n=pl.col("n_est").max(), n_half_hours=pl.len())
        .sort("day")
    )
    wide_days.write_csv(survey.TABLES / "first_run_wide_days.csv")
    print(wide_days.head(30))
    busiest = (
        per_time.with_columns(day=pl.col("time").dt.truncate("1d"))
        .group_by("day")
        .agg(max_share=(pl.col("n_est") / pl.col("n_rep")).max(), max_n=pl.col("n_est").max())
        .sort("max_share", descending=True)
        .head(15)
    )
    busiest.write_csv(survey.TABLES / "busiest_days.csv")
    print(busiest)
    return out


def clock_patterns(*, frame: pl.DataFrame) -> None:
    """Write the estimated share by local hour of day and by weekday, over narrow half-hours."""
    local = frame.with_columns(
        local=pl.col("time").dt.convert_time_zone("Europe/London")
    ).with_columns(
        hour=pl.col("local").dt.hour() + pl.col("local").dt.minute() / 60.0,
        weekday=pl.col("local").dt.weekday(),
        wide=pl.col("n_est") / pl.col("n_rep") >= WIDE_SHARE,
    )
    by_hour = (
        local.group_by("hour", "wide").agg(share=pl.col("estimated").mean()).sort("hour", "wide")
    )
    by_hour.write_csv(survey.TABLES / "by_hour.csv")
    by_day = (
        local.group_by("weekday", "wide")
        .agg(share=pl.col("estimated").mean())
        .sort("weekday", "wide")
    )
    by_day.write_csv(survey.TABLES / "by_weekday.csv")
    print(by_hour.filter(pl.col("hour") % 3 == 0))
    print(by_day)


def spells(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return every run of consecutive estimated half-hours of one id.

    Args:
        frame: The window's half-hours, from `window_frame`.

    Returns:
        One row per spell: `gsp`, `group`, `start`, `end` (exclusive), `hours`, `mean_wide`
        (the mean share of ids estimated at once during the spell), `open_at_end`, and
        `open_at_start` (the spell may have begun before the window, so its length is cut).
    """
    ordered = frame.select("gsp", "group", "time", "estimated", "n_est", "n_rep").sort(
        "gsp", "time"
    )
    marked = ordered.with_columns(
        new_run=(
            (pl.col("time").diff().over("gsp") != HALF_HOUR)
            | (pl.col("estimated") != pl.col("estimated").shift().over("gsp"))
        )
        .fill_null(True)
        .cum_sum()
    )
    result = (
        marked.filter(pl.col("estimated"))
        .group_by("new_run")
        .agg(
            pl.col("gsp").first(),
            pl.col("group").first(),
            start=pl.col("time").min(),
            end=pl.col("time").max() + HALF_HOUR,
            hours=pl.len() / 2.0,
            mean_wide=(pl.col("n_est") / pl.col("n_rep")).mean(),
        )
        .drop("new_run")
        .sort("gsp", "start")
    )
    last = frame.group_by("gsp").agg(last=pl.col("time").max() + HALF_HOUR)
    return (
        result.join(last, on="gsp")
        .with_columns(
            open_at_end=pl.col("end") == pl.col("last"),
            open_at_start=pl.col("start") == survey.WINDOW_START,
        )
        .drop("last")
        .cast({"gsp": pl.String, "group": pl.String})
    )


def spell_numbers(*, spell_table: pl.DataFrame) -> dict[str, object]:
    """Return the length distribution of the spells and the share of hours in long spells."""
    hours = spell_table["hours"]
    total = float(hours.sum())
    out: dict[str, object] = {
        "n_spells": spell_table.height,
        "n_ids_with_spell": spell_table["gsp"].n_unique(),
        "spell_hours_total": total,
        "median_hours": hours.median(),
        "p90_hours": hours.quantile(0.9),
        "share_spells_up_to_1h": (hours <= 1).mean(),
        "share_spells_up_to_24h": (hours <= 24).mean(),
        "share_hours_in_spells_over_7d": float(
            spell_table.filter(pl.col("hours") > 24 * 7)["hours"].sum()
        )
        / total,
        "share_hours_in_spells_over_24h": float(
            spell_table.filter(pl.col("hours") > 24)["hours"].sum()
        )
        / total,
        "spells_wide": spell_table.filter(pl.col("mean_wide") >= WIDE_SHARE).height,
        "open_at_end": spell_table.filter(pl.col("open_at_end")).height,
    }
    bins = (
        spell_table.with_columns(
            length=pl.col("hours").cut([1, 6, 24, 24 * 7, 24 * 30], left_closed=False)  # ty: ignore[deprecated]
        )
        .group_by("length")
        .agg(n=pl.len(), hours=pl.col("hours").sum())
        .sort("length")
    )
    print(bins)
    bins.cast({"length": pl.String}).write_csv(survey.TABLES / "spell_lengths.csv")
    return out


def multi_id(*, frame: pl.DataFrame) -> dict[str, object]:
    """Compare ids that share a site stem with another id against ids that stand alone.

    The stem is the id's text before its first underscore. Where several ids share a stem, the
    site has more than one id in Elexon's files (for example WALP_1 and WALP_B). This is a proxy
    for a site with more than one metering system, which GP9 does not state.
    """
    per_id = (
        frame.group_by("gsp")
        .agg(share=pl.col("estimated").mean())
        .with_columns(
            gsp=pl.col("gsp").cast(pl.String),
            stem=pl.col("gsp").cast(pl.String).str.split("_").list.first(),
        )
    )
    per_id = per_id.with_columns(n_with_stem=pl.len().over("stem"))
    multi = per_id.filter(pl.col("n_with_stem") > 1)
    single = per_id.filter(pl.col("n_with_stem") == 1)
    return {
        "n_multi_ids": multi.height,
        "n_single_ids": single.height,
        "mean_share_multi": multi["share"].mean(),
        "mean_share_single": single["share"].mean(),
        "median_share_multi": multi["share"].median(),
        "median_share_single": single["share"].median(),
    }


def volatility_before(*, frame: pl.DataFrame, spell_table: pl.DataFrame) -> dict[str, object]:
    """Return whether spells start after a more volatile than usual stretch of metered power.

    For each spell of at least 6 hours, the mean absolute half-hour change over the 48
    half-hours before the spell (metered half-hours only) is ranked within the same id's
    distribution of that statistic over all of the id's rows. A rank near 0.5 means no sign of
    volatility before spells.
    """
    wide = frame.sort("gsp", "time").select(
        "gsp",
        "time",
        change=pl.when(
            ~pl.col("estimated")
            & ~pl.col("estimated").shift().over("gsp")
            & (pl.col("time").diff().over("gsp") == HALF_HOUR)
        )
        .then((pl.col("mw") - pl.col("mw").shift().over("gsp")).abs())
        .otherwise(None),
    )
    rolled = wide.with_columns(
        vol=pl.col("change").rolling_mean(window_size=48, min_samples=36).over("gsp")
    ).with_columns(rank=pl.col("vol").rank().over("gsp") / pl.col("vol").count().over("gsp"))
    starts = (
        spell_table.filter(pl.col("hours") >= 6)
        .select("gsp", time=pl.col("start") - HALF_HOUR)
        .join(
            rolled.select("gsp", "time", "rank", "vol").with_columns(pl.col("gsp").cast(pl.String)),
            on=["gsp", "time"],
        )
        .drop_nulls("rank")
    )
    return {
        "n_spells_checked": starts.height,
        "median_volatility_rank_before_spell": starts["rank"].median(),
        "share_in_top_10_percent": (starts["rank"] >= 0.9).mean(),
    }


def still_open(*, frame: pl.DataFrame) -> dict[str, object]:
    """Return how many ids are still estimated at their newest half-hour, by run type."""
    newest = (
        frame.sort("time")
        .group_by("gsp")
        .agg(pl.col("estimated").last(), pl.col("rank").last(), pl.col("time").last())
    )
    return {
        "n_ids": newest.height,
        "n_estimated_at_newest": int(newest["estimated"].sum()),
        "newest_run_types": newest.group_by("rank")
        .agg(n=pl.len(), est=pl.col("estimated").sum())
        .sort("rank")
        .to_dicts(),
    }


def roughness(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return, per id, how rough estimated half-hours are against metered ones in matched weeks.

    A change is the difference between two consecutive half-hours that are both estimated or both
    metered. A week counts as matched when it holds at least `MIN_DIFFS` changes of each kind.
    Each id's mean absolute change is also given as a share of the id's median daily range
    (maximum minus minimum over each day, over metered days).

    Args:
        frame: The window's half-hours, from `window_frame`.

    Returns:
        One row per id with matched weeks, with the statistics for the estimated (`_est`) and
        metered (`_met`) changes.
    """
    ordered = frame.select("gsp", "time", "mw", "estimated").sort("gsp", "time")
    changes = (
        ordered.with_columns(
            change=pl.col("mw") - pl.col("mw").shift().over("gsp"),
            ok=(pl.col("time").diff().over("gsp") == HALF_HOUR)
            & (pl.col("estimated") == pl.col("estimated").shift().over("gsp")),
        )
        .with_columns(
            change=pl.when(pl.col("ok")).then(pl.col("change")).otherwise(None),
            week=pl.col("time").dt.truncate("1w"),
        )
        .with_columns(
            previous=pl.when(pl.col("ok") & pl.col("ok").shift().over("gsp"))
            .then(pl.col("change").shift().over("gsp"))
            .otherwise(None)
        )
        .drop_nulls("change")
    )
    weeks = changes.group_by("gsp", "week").agg(
        n_est=pl.col("estimated").sum(), n_met=(~pl.col("estimated")).sum()
    )
    matched = weeks.filter((pl.col("n_est") >= MIN_DIFFS) & (pl.col("n_met") >= MIN_DIFFS)).select(
        "gsp", "week"
    )
    inside = changes.join(matched, on=["gsp", "week"])
    stats = inside.group_by("gsp", "estimated").agg(
        n=pl.len(),
        mean_abs=pl.col("change").abs().mean(),
        zero_share=(pl.col("change") == 0).mean(),
        lag1=pl.corr(pl.col("change"), pl.col("previous")),
    )
    est = (
        stats.filter(pl.col("estimated"))
        .drop("estimated")
        .rename(lambda c: c if c == "gsp" else f"{c}_est")
    )
    met = (
        stats.filter(~pl.col("estimated"))
        .drop("estimated")
        .rename(lambda c: c if c == "gsp" else f"{c}_met")
    )
    daily = (
        ordered.filter(~pl.col("estimated"))
        .group_by("gsp", pl.col("time").dt.truncate("1d").alias("day"))
        .agg(rng=pl.col("mw").max() - pl.col("mw").min(), n=pl.len())
        .filter(pl.col("n") >= 46)
        .group_by("gsp")
        .agg(median_daily_range=pl.col("rng").median())
    )
    n_weeks = matched.group_by("gsp").agg(n_matched_weeks=pl.len())
    table = (
        est.join(met, on="gsp")
        .join(daily, on="gsp")
        .join(n_weeks, on="gsp")
        .with_columns(
            rough_est=pl.col("mean_abs_est") / pl.col("median_daily_range"),
            rough_met=pl.col("mean_abs_met") / pl.col("median_daily_range"),
        )
        .with_columns(ratio=pl.col("mean_abs_est") / pl.col("mean_abs_met"))
        .sort("gsp")
        .cast({"gsp": pl.String})
    )
    table.write_csv(survey.TABLES / "roughness.csv")
    return table


def roughness_numbers(*, table: pl.DataFrame) -> dict[str, object]:
    """Return the summary of the roughness table over ids with a daily range of enough MW."""
    usable = table.filter(pl.col("median_daily_range") >= MIN_DAILY_RANGE_MW)
    return {
        "n_ids_matched": table.height,
        "n_ids_usable": usable.height,
        "median_matched_weeks": usable["n_matched_weeks"].median(),
        "median_ratio_est_over_met": usable["ratio"].median(),
        "n_ids_estimated_smoother": usable.filter(pl.col("ratio") < 1).height,
        "n_ids_estimated_much_smoother": usable.filter(pl.col("ratio") < 0.5).height,
        "median_rough_est": usable["rough_est"].median(),
        "median_rough_met": usable["rough_met"].median(),
        "median_zero_share_est": usable["zero_share_est"].median(),
        "median_zero_share_met": usable["zero_share_met"].median(),
        "median_lag1_est": usable["lag1_est"].median(),
        "median_lag1_met": usable["lag1_met"].median(),
    }


def roughness_long_spells(*, frame: pl.DataFrame, spell_table: pl.DataFrame) -> dict[str, object]:
    """Compare changes inside spells of at least 7 days with the same id's metered changes.

    The matched-week comparison cannot see long spells, because a long spell leaves no metered
    half-hours in its weeks. Here each id's mean absolute change inside its long spells is divided
    by the same id's mean absolute change over every metered half-hour pair in the window.

    Args:
        frame: The window's half-hours, from `window_frame`.
        spell_table: The spells, from `spells`.

    Returns:
        The number of ids with a long spell, and the median and quartiles of the ratio over ids
        whose metered power spans at least `MIN_DAILY_RANGE_MW` over the window.
    """
    long_spells = spell_table.filter(pl.col("hours") >= 24 * 7).select("gsp", "start", "end")
    ordered = (
        frame.select("gsp", "time", "mw", "estimated").sort("gsp", "time").cast({"gsp": pl.String})
    )
    changes = ordered.with_columns(
        change=(pl.col("mw") - pl.col("mw").shift().over("gsp")).abs(),
        ok=(pl.col("time").diff().over("gsp") == HALF_HOUR)
        & (pl.col("estimated") == pl.col("estimated").shift().over("gsp")),
    ).filter(pl.col("ok"))
    metered = (
        changes.filter(~pl.col("estimated"))
        .group_by("gsp")
        .agg(met=pl.col("change").mean(), range_=pl.col("mw").max() - pl.col("mw").min())
    )
    inside = (
        changes.filter(pl.col("estimated"))
        .join(long_spells, on="gsp")
        .filter((pl.col("time") >= pl.col("start")) & (pl.col("time") < pl.col("end")))
        .group_by("gsp")
        .agg(est=pl.col("change").mean(), n=pl.len())
    )
    both = (
        inside.join(metered, on="gsp")
        .filter(pl.col("met") > 0)
        .with_columns(ratio=pl.col("est") / pl.col("met"))
    )
    both.write_csv(survey.TABLES / "roughness_long.csv")
    usable = both.filter(pl.col("range_") >= MIN_DAILY_RANGE_MW)
    return {
        "n_ids_long_spell": inside.height,
        "n_ids_compared": usable.height,
        "median_ratio": usable["ratio"].median(),
        "q25_ratio": usable["ratio"].quantile(0.25),
        "q75_ratio": usable["ratio"].quantile(0.75),
        "n_much_smoother": usable.filter(pl.col("ratio") < 0.5).height,
        "n_smoother": usable.filter(pl.col("ratio") < 1).height,
    }


def experiment_771(*, frame: pl.DataFrame) -> dict[str, object]:
    """Return the estimated share of each admitted GSP over experiment 771's development window."""
    admitted = pl.read_parquet(survey.E771_ADMISSION).filter(pl.col("admitted"))["gsp"].to_list()
    window = frame.filter(
        pl.col("time") >= survey.E771_START,
        pl.col("time") < survey.E771_END,
        pl.col("gsp").cast(pl.String).is_in(admitted),
    )
    per_gsp = (
        window.group_by("gsp")
        .agg(
            n=pl.len(),
            share_latest=pl.col("estimated").mean(),
            share_df=pl.col("estimated").filter(pl.col("rank") == 7).mean(),
            share_df_rows=(pl.col("rank") == 7).mean(),
        )
        .cast({"gsp": pl.String})
        .sort("share_latest", descending=True)
    )
    per_gsp.write_csv(survey.TABLES / "e771.csv")
    print(per_gsp.head(12))
    return {
        "n_admitted": len(admitted),
        "n_found": per_gsp.height,
        "pooled_share": window["estimated"].mean(),
        "n_over_5pct": per_gsp.filter(pl.col("share_latest") > 0.05).height,
        "n_over_1pct": per_gsp.filter(pl.col("share_latest") > 0.01).height,
        "n_zero": per_gsp.filter(pl.col("share_latest") == 0).height,
        "median_share": per_gsp["share_latest"].median(),
        "max_share": per_gsp["share_latest"].max(),
        "share_rows_non_df": 1 - window.filter(pl.col("rank") == 7).height / window.height,
    }


def main() -> None:
    """Compute every table and print the numbers."""
    survey.TABLES.mkdir(exist_ok=True)
    frame = window_frame()
    numbers: dict[str, object] = {"overall": overall(frame=frame)}
    weekly_matrix(frame=frame)
    numbers["simultaneity"] = simultaneity(frame=frame)
    clock_patterns(frame=frame)
    spell_table = spells(frame=frame)
    spell_table.write_parquet(survey.TABLES / "spells.parquet")
    numbers["spells"] = spell_numbers(spell_table=spell_table)
    numbers["multi_id"] = multi_id(frame=frame)
    numbers["volatility"] = volatility_before(frame=frame, spell_table=spell_table)
    numbers["still_open"] = still_open(frame=frame)
    numbers["roughness_long"] = roughness_long_spells(frame=frame, spell_table=spell_table)
    numbers["e771"] = experiment_771(frame=frame)
    numbers["roughness"] = roughness_numbers(table=roughness(frame=frame))
    (survey.TABLES / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    print(json.dumps(numbers, indent=2, default=str))


if __name__ == "__main__":
    main()
