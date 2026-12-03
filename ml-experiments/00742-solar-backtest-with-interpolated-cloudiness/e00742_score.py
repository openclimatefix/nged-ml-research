"""Score experiment 742's `solar.parquet` against experiment 666's, and print the report.

Both files are read as stored (experiment 666's is not refitted). The truth, the capacity, and the
loss are experiment 666's (`e00666_score.py`): observed power is the cleaned power over the
stored effective capacity, scores are in points of capacity, and the CRPS is the mean pinball loss
over the 11 levels times 100. Rows are daylight half-hours (experiment 666's flag, stored in this
experiment's inputs, so both experiments score the same rows). Headline rows have a valid time
before 2026-07-01; rows from origin months 2026-07 to 2026-10 are descriptive.

The report holds, in order:

1. The window-edge statistic. For each series and forecast, the absolute change of q50 from the
   previous half-hour as a share of the series' maximum q50, at leads up to 144 h (3-hour windows).
   The edge excess at the half-hour ending E (09:30, 12:30, and 15:30 UTC) is its value there
   minus the mean of its values at the half-hours ending 30 minutes before and 30 minutes after
   E, per series, forecast, and day. It is averaged over the three E. The same statistic is
   computed on observed power, as a reference with no window structure. The interval is a 95%
   interval of the paired 742-minus-666 excess, resampling whole origins.
2. The paired change in daylight CRPS and in the normalised MAE of the median (742 minus 666),
   overall, by lead band (days 1, 2-3, 4-7, 8-14 from the 12:00 UTC origin), and on half-hours next
   to a window edge versus all others, with Bonferroni-corrected bootstrap intervals that resample
   whole origins. Next to a window edge means that the half-hour ends 30 minutes before, at, 30
   minutes after, or 60 minutes after a window end of the 00 UTC run (3-hour windows to lead 144 h,
   6-hour windows after), so two half-hours on each side.
3. Per lead band, each file's CRPS, normalised MAE, q05-q95 coverage, and shares above q99 and
   below q01, the climatology's CRPS, and each file's skill score (1 minus CRPS over the
   climatology's CRPS), plus the gain in skill.
4. The same scores by origin month for the descriptive months.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* \
        <python> e00742_score.py [--resamples N]
"""

import argparse
import os
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_score as old
import e00742_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

from studies import bootstrap

HEADLINE_END: Final = pl.datetime(2026, 7, 1, time_zone="UTC")
N_CONTRASTS: Final[int] = 14
"""Two metrics times seven scopes (all rows, 4 lead bands, next to an edge, elsewhere)."""
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / N_CONTRASTS)
"""The Bonferroni-corrected coverage in percent of each interval of the contrasts."""
THREE_HOUR_UNTIL_MINUTES: Final[int] = 144 * 60
EDGE_ENDS: Final[tuple[int, ...]] = (570, 750, 930)
"""The half-hours ending 09:30, 12:30, and 15:30 UTC, as minutes after midnight."""
BAND_LABELS: Final[tuple[str, ...]] = ("1 d", "2-3 d", "4-7 d", "8-14 d")
KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
GROUND_TRUTH: Final = common.OUTPUT_DIR / "ground_truth_solar.parquet"
METRICS: Final[tuple[str, ...]] = ("score", "mae_median")


def minute_of_day() -> pl.Expr:
    """Return the valid time's minutes after 00:00 UTC (the hour is Int8, so widen it first)."""
    return pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col("valid_time").dt.minute()


def lead_band(*, days: pl.Expr) -> pl.Expr:
    """Return the lead band of a lead in days from the 12:00 UTC origin."""
    return (
        pl.when(days < 1)
        .then(pl.lit(BAND_LABELS[0]))
        .when(days < 3)
        .then(pl.lit(BAND_LABELS[1]))
        .when(days < 7)
        .then(pl.lit(BAND_LABELS[2]))
        .otherwise(pl.lit(BAND_LABELS[3]))
    )


def next_to_edge(*, valid: pl.Expr, init: pl.Expr) -> pl.Expr:
    """Return True where the half-hour is within two half-hours of a window end of the run."""
    lead = (valid - init).dt.total_minutes()
    width = pl.when(lead <= THREE_HOUR_UNTIL_MINUTES).then(180).otherwise(360)
    position = lead % width
    return position.is_in([0, 30, 60]) | (position == width - 30)


def edge_changes(*, frame: pl.DataFrame, by: list[str], maximum: pl.DataFrame) -> pl.DataFrame:
    """Return `frame` with `change`: the absolute change of `value` over the previous half-hour.

    Args:
        frame: Rows with `time_series_id`, `valid_time`, `value`, and the columns in `by`.
        by: The columns that separate one trajectory (a forecast, or the observed series).
        maximum: One row per `time_series_id` with `maximum`, the series' largest value.

    Returns:
        The rows with `change` as a share of the series' maximum, null where the previous
        half-hour of the trajectory is missing.
    """
    ordered = frame.sort(*by, "valid_time")
    return (
        ordered.with_columns(
            gap=(pl.col("valid_time") - pl.col("valid_time").shift().over(by)).dt.total_minutes(),
            step=(pl.col("value") - pl.col("value").shift().over(by)).abs(),
        )
        .join(maximum, on="time_series_id")
        .with_columns(change=pl.when(pl.col("gap") == 30).then(pl.col("step") / pl.col("maximum")))
    )


def edge_excess(*, changes: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Return one excess per trajectory and day and edge: the edge change minus its neighbours'."""
    minute = minute_of_day()
    pieces = []
    for end in EDGE_ENDS:
        wanted = changes.filter(minute.is_in([end - 30, end, end + 30])).with_columns(
            slot=pl.when(minute == end)
            .then(pl.lit("edge"))
            .when(minute == end - 30)
            .then(pl.lit("before"))
            .otherwise(pl.lit("after")),
            day=pl.col("valid_time").dt.date(),
        )
        wide = wanted.pivot(on="slot", index=[*by, "day"], values="change")
        pieces.append(
            wide.drop_nulls(["edge", "before", "after"]).select(
                *by,
                "day",
                edge_end=pl.lit(end),
                excess=pl.col("edge") - (pl.col("before") + pl.col("after")) / 2,
                edge="edge",
                neighbours=(pl.col("before") + pl.col("after")) / 2,
            )
        )
    return pl.concat(pieces)


def edge_report(*, forecasts: dict[str, pl.DataFrame]) -> None:
    """Print the half-hour profile and the edge excess of each forecast and of observed power."""
    truth = (
        pl.read_parquet(GROUND_TRUTH)
        .filter(
            pl.col("time_series_id").is_in(forecasts["e742"]["time_series_id"].unique().implode())
            & (pl.col("valid_time") < HEADLINE_END)
            & (pl.col("valid_time") >= common.FIRST_ORIGIN)
        )
        .select("time_series_id", "valid_time", value=pl.col("power").cast(pl.Float64))
        .with_columns(trajectory=pl.lit(0))
    )
    truth_max = truth.group_by("time_series_id").agg(maximum=pl.col("value").max())
    results: dict[str, pl.DataFrame] = {
        "observed": edge_changes(
            frame=truth, by=["trajectory", "time_series_id"], maximum=truth_max
        )
    }
    for arm, frame in forecasts.items():
        file_max = frame.group_by("time_series_id").agg(
            maximum=pl.col("q50").cast(pl.Float64).max()
        )
        scoped = frame.filter(
            (pl.col("valid_time") < HEADLINE_END)
            & (
                (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
                <= THREE_HOUR_UNTIL_MINUTES
            )
        ).select(
            "time_series_id", "nwp_init_time", "valid_time", value=pl.col("q50").cast(pl.Float64)
        )
        results[arm] = edge_changes(
            frame=scoped, by=["time_series_id", "nwp_init_time"], maximum=file_max
        )

    minute = minute_of_day()
    profile = pl.concat(
        [
            frame.filter(minute.is_between(8 * 60 + 30, 16 * 60 + 30))
            .group_by(hhmm=minute)
            .agg(mean_change=pl.col("change").mean())
            .with_columns(source=pl.lit(arm))
            for arm, frame in results.items()
        ]
    )
    wide = profile.pivot(on="source", index="hhmm", values="mean_change").sort("hhmm")
    print("\nMean |half-hour change in q50| as a share of the series maximum, leads to 144 h")
    print("(observed power: all days). Rows are the half-hour's end, minutes after 00:00 UTC.")
    print(
        (wide.with_columns(pl.exclude("hhmm") * 100)).select(
            pl.col("hhmm"), pl.exclude("hhmm").round(2)
        )
    )

    excess = {
        arm: edge_excess(
            changes=frame,
            by=["trajectory", "time_series_id"]
            if arm == "observed"
            else ["time_series_id", "nwp_init_time"],
        )
        for arm, frame in results.items()
    }
    rows = []
    for arm, frame in excess.items():
        per_edge = frame.group_by("edge_end").agg(
            excess=pl.col("excess").mean(),
            edge=pl.col("edge").mean(),
            neighbours=pl.col("neighbours").mean(),
        )
        rows.append(
            {
                "source": arm,
                "edge_excess_pct": 100 * float(per_edge["excess"].to_numpy().mean()),
                "edge_pct": 100 * float(per_edge["edge"].to_numpy().mean()),
                "neighbours_pct": 100 * float(per_edge["neighbours"].to_numpy().mean()),
                **{
                    f"excess_{e // 60:02d}:{e % 60:02d}": 100
                    * float(per_edge.filter(pl.col("edge_end") == e)["excess"].item())
                    for e in EDGE_ENDS
                },
            }
        )
    table = pl.DataFrame(rows)
    print(
        "\nWindow-edge excess (percentage points of the series maximum), "
        "mean of 09:30, 12:30, 15:30"
    )
    print(table.with_columns(pl.exclude("source").round(2)))
    old_value, new_value = (
        float(table.filter(pl.col("source") == a)["edge_excess_pct"].item())
        for a in ("e666", "e742")
    )
    print(f"fall in the window-edge excess, e666 to e742: {100 * (1 - new_value / old_value):.1f}%")
    paired = (
        excess["e742"]
        .join(
            excess["e666"], on=["time_series_id", "nwp_init_time", "day", "edge_end"], suffix="_o"
        )
        .with_columns(
            difference=pl.col("excess") - pl.col("excess_o"),
            origin=pl.col("nwp_init_time").dt.date().cast(pl.String),
        )
    )
    interval = bootstrap.bootstrap_row_difference(
        values=paired["difference"].to_numpy(), months=paired["origin"].to_numpy()
    )
    print(
        f"paired change in the excess, e742 minus e666 (share of series maximum x 100): "
        f"{100 * interval['difference']:.2f} [{100 * interval['lower_95']:.2f}, "
        f"{100 * interval['upper_95']:.2f}] (95%, uncorrected, {interval['n_months']} origins, "
        f"{interval['n_rows']:,} cases)",
        flush=True,
    )
    table.write_csv(paths.SCORE_DIR / "edge_excess.csv")
    wide.write_csv(paths.SCORE_DIR / "edge_profile.csv")


def per_row_losses(*, frame: pl.DataFrame, suffix: str) -> pl.DataFrame:
    """Return the per-row score columns of the quantiles named `q01<suffix>` and so on.

    The pinball loss and the other columns are those of `e00666_score.losses`, in points of
    capacity.
    """
    y = frame["actual"].to_numpy().astype(np.float64)
    q = np.stack(
        [
            frame[name + suffix].to_numpy().astype(np.float64) / frame["capacity_mw"].to_numpy()
            for name in common.QUANTILES
        ],
        axis=1,
    )
    d = y[:, None] - q
    levels = old.LEVELS
    return pl.DataFrame(
        {
            f"score{suffix}": 100 * np.maximum(levels * d, (levels - 1) * d).mean(axis=1),
            f"mae_median{suffix}": 100 * np.abs(d[:, 5]),
            f"inside{suffix}": ((y >= q[:, 1]) & (y <= q[:, 9])).astype(float),
            f"above{suffix}": (y > q[:, 10]).astype(float),
            f"below{suffix}": (y < q[:, 0]).astype(float),
        }
    )


def scored_rows(*, e742: pl.DataFrame, e666: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
    """Return the daylight rows that all three of 742, 666, and climatology cover, with losses."""
    sites = pv_sites()
    daylight = flags.filter(pl.col("daylight")).select(KEYS)
    arms = {}
    for name, frame in (("", e742), ("_666", e666)):
        daylight_rows = frame.join(daylight, on=KEYS, how="semi")
        arms[name] = old.prepare(forecast=daylight_rows, sites=sites, mask=False)
    clim = old.prepare(
        forecast=old.climatology(sites=sites, forecast=e742.join(daylight, on=KEYS, how="semi")),
        sites=sites,
        mask=False,
    )
    quantile_other = lambda frame, suffix: frame.select(  # noqa: E731
        *KEYS, **{q + suffix: pl.col(q) for q in common.QUANTILES}
    )
    base = (
        arms[""]
        .join(quantile_other(arms["_666"], "_666"), on=KEYS, how="inner", validate="1:1")
        .join(quantile_other(clim, "_clim"), on=KEYS, how="inner", validate="1:1")
        .drop_nulls([q + "_clim" for q in common.QUANTILES])
    )
    losses = pl.concat(
        [per_row_losses(frame=base, suffix=s) for s in ("", "_666", "_clim")], how="horizontal"
    )
    return base.select(
        *KEYS,
        "power_fcst_init_time",
        "month",
        band=lead_band(days=pl.col("days")),
        origin=pl.col("nwp_init_time").dt.date().cast(pl.String),
        edge=next_to_edge(valid=pl.col("valid_time"), init=pl.col("nwp_init_time")),
        headline=pl.col("valid_time") < HEADLINE_END,
    ).hstack(losses)


def contrasts(*, rows: pl.DataFrame, resamples: int) -> None:
    """Print the 14 paired changes (742 minus 666) with Bonferroni-corrected origin intervals."""
    # `time` must identify a row within a site: the valid time and the origin together.
    headline = rows.filter(pl.col("headline")).with_columns(
        site=pl.col("time_series_id").cast(pl.String),
        time=pl.col("valid_time").dt.epoch("s") * 1_000_000
        + (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes(),
    )
    scopes: dict[str, pl.Expr] = {"all rows": pl.lit(value=True)}
    scopes.update({f"lead {b}": pl.col("band") == b for b in BAND_LABELS})
    scopes["next to a window edge"] = pl.col("edge")
    scopes["other half-hours"] = ~pl.col("edge")
    out = []
    for metric in METRICS:
        for scope, condition in scopes.items():
            selected = headline.filter(condition)
            losses = pl.concat(
                [
                    selected.select(
                        arm=pl.lit(arm),
                        site="site",
                        time="time",
                        seed=pl.lit(0),
                        month="origin",
                        **{metric: pl.col(metric + suffix)},
                    )
                    for arm, suffix in (("e742", ""), ("e666", "_666"))
                ]
            )
            lower, upper = bootstrap.bootstrap_difference_at_level(
                losses=losses,
                treatment="e742",
                reference="e666",
                metric=metric,
                level=LEVEL,
                n_resamples=resamples,
            )
            change = float((selected[metric] - selected[metric + "_666"]).to_numpy().mean())
            out.append(
                {
                    "metric": metric,
                    "scope": scope,
                    "rows": selected.height,
                    "change": change,
                    "lower": lower,
                    "upper": upper,
                    "excludes_zero": lower > 0 or upper < 0,
                }
            )
            print(
                f"{metric:10s} {scope:22s} {selected.height:>8,} rows  change {change:+.4f} "
                f"[{lower:+.4f}, {upper:+.4f}] ({LEVEL:.2f}%)",
                flush=True,
            )
    table = pl.DataFrame(out)
    table.write_csv(paths.SCORE_DIR / "contrasts.csv")
    crps_all = table.filter((pl.col("metric") == "score") & (pl.col("scope") == "all rows"))
    guard = float(crps_all["upper"].item()) < 0.05
    print(f"\nnon-inferiority guard (upper end of the overall CRPS change below +0.05): {guard}")
    print(f"overall CRPS change excludes zero: {bool(crps_all['excludes_zero'].item())}")


def absolute_tables(*, rows: pl.DataFrame) -> None:
    """Print each file's scores, the climatology's CRPS, and the skill scores, by lead band."""
    headline = rows.filter(pl.col("headline"))
    print("\nHeadline rows (valid time before 2026-07-01), by lead band")
    frames = []
    for band in (None, *BAND_LABELS):
        selected = headline if band is None else headline.filter(pl.col("band") == band)
        means = selected.select(pl.exclude(pl.String, pl.Datetime, pl.Boolean, pl.Int8)).mean()
        row = {"band": band or "all", "rows": selected.height}
        for arm, suffix in (("e666", "_666"), ("e742", ""), ("clim", "_clim")):
            row[f"crps_{arm}"] = float(means[f"score{suffix}"].item())
            row[f"nmae_{arm}"] = float(means[f"mae_median{suffix}"].item())
            row[f"cover_{arm}"] = float(means[f"inside{suffix}"].item())
            row[f"above_q99_{arm}"] = float(means[f"above{suffix}"].item())
            row[f"below_q01_{arm}"] = float(means[f"below{suffix}"].item())
        for arm in ("e666", "e742"):
            row[f"skill_{arm}_pct"] = 100 * (1 - row[f"crps_{arm}"] / row["crps_clim"])
        row["skill_gain_points"] = row["skill_e742_pct"] - row["skill_e666_pct"]
        frames.append(row)
    table = pl.DataFrame(frames)
    print(
        table.select("band", "rows", pl.exclude("band", "rows").round(4)).transpose(
            include_header=True, header_name="measure", column_names="band"
        )
    )
    table.write_csv(paths.SCORE_DIR / "absolute_by_band.csv")

    print("\nDescriptive: origin months from 2026-07, all lead bands, rows with truth")
    months = (
        rows.filter(pl.col("month") >= "2026-07")
        .group_by("month")
        .agg(
            rows=pl.len(),
            crps_e666=pl.col("score_666").mean(),
            crps_e742=pl.col("score").mean(),
            crps_clim=pl.col("score_clim").mean(),
            nmae_e666=pl.col("mae_median_666").mean(),
            nmae_e742=pl.col("mae_median").mean(),
        )
        .sort("month")
    )
    print(months.with_columns(pl.exclude("month", "rows").round(4)))
    months.write_csv(paths.SCORE_DIR / "descriptive_months.csv")
    outside = rows.filter(~pl.col("headline") & (pl.col("month") < "2026-07")).height
    print(f"rows in neither group (origin before 2026-07, valid time from 2026-07-01): {outside:,}")


def main() -> None:
    """Print the whole report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=20_000)
    args = parser.parse_args()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    e742 = pl.read_parquet(paths.EXPORT_DIR / "solar.parquet")
    e666 = pl.read_parquet(common.OUTPUT_DIR / "solar.parquet").join(
        e742.select("time_series_id", "nwp_init_time").unique(),
        on=["time_series_id", "nwp_init_time"],
        how="semi",
    )
    assert e742.select(KEYS).sort(KEYS).equals(e666.select(KEYS).sort(KEYS)), (
        "the two files do not hold the same rows"
    )
    flags = pl.concat(
        [
            pl.read_parquet(paths.SOLAR_DIR / f"{s}.parquet").select(
                pl.col("time_series_id").cast(pl.Int8),
                nwp_init_time="init_time",
                valid_time="time",
                daylight="daylight",
            )
            for s in pv_sites()["site"].to_list()
            if (paths.SOLAR_DIR / f"{s}.parquet").exists()
        ]
    )
    print(f"experiment 666 file: {common.OUTPUT_DIR / 'solar.parquet'}; truth {GROUND_TRUTH}")
    print(
        f"data folder: {ML_EXPERIMENTS_DATA_DIR}; Bonferroni level {LEVEL:.3f}% over {N_CONTRASTS}"
    )
    edge_report(forecasts={"e666": e666, "e742": e742})
    rows = scored_rows(e742=e742, e666=e666, flags=flags)
    print(
        f"\nscored daylight rows with truth: {rows.height:,}; "
        f"headline {int(rows['headline'].sum()):,}"
    )
    absolute_tables(rows=rows)
    print("\nPaired change, 742 minus 666 (points of capacity; negative is better), headline rows")
    contrasts(rows=rows, resamples=args.resamples)


if __name__ == "__main__":
    main()
