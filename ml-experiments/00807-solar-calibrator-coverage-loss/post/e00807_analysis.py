"""Experiment 807 post-run analysis: the numbers that the write-up quotes but the facts files lack.

The script reads the stored fit tables and the experiment's own row builders, and refits and
rescores nothing. It prints every number, writes a private json (with the farm identifiers) to the
data folder's `scores/`, and writes an aggregate-only json to the docs folder. Farms appear as
ranked labels `Farm 1` to `Farm 6`, ranked by their share of exact-zero daylight half-hours, and no
output holds a farm identifier or a date that belongs to one farm.

Run it with `E00807_DATA_DIR` unset, `DATA_PATH_INTERNAL` set, and the experiment's folder on
`PYTHONPATH`, as `e00807_phases.sh` does.
"""

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import e00807_common as paths
import e00807_rows as rows_module
import e00807_score as score_module
import e00807_stats as stats_module
import polars as pl

KEYS: Final[list[str]] = paths.KEYS
ARMS: Final[tuple[str, ...]] = ("Cmed", "Vclean", "Vtrail")
"""The arms the analysis tables cover: C-med, V-clean, and V-trail."""
SCORED_BLOCKS: Final[dict[str, tuple[date, ...]]] = {
    "Y": paths.Y_MONTHS,
    "K": paths.K_MONTHS,
}
HEAVY_ZERO_DAY_SHARE: Final[float] = 0.8
"""A farm-day with at least this share of exact-zero daylight half-hours is a flat day."""
MONTH_WINDOW: Final[tuple[float, float]] = (85.0, 95.0)
"""V-clean's inside90 in an origin month outside this window is flagged."""
CAP_TOLERANCE: Final[float] = 1e-6
PRIVATE_NAME: Final[str] = "analysis_807_private.json"
PUBLIC_NAME: Final[str] = "analysis_807.json"


def farm_label(*, rank: int) -> str:
    """Return the label of the farm at a zero-share rank (1 is the highest share)."""
    return f"Farm {rank}"


def rank_farms(*, rows: pl.DataFrame) -> dict[int, int]:
    """Return each farm's rank by share of exact-zero half-hours with the sun 5 degrees up.

    The share is over one row per farm and valid time (the earliest run's), as in `zero_report`.

    Args:
        rows: The R0 rows with `time_series_id`, `time`, `init_time`, `actual`, and `elevation_deg`.

    Returns:
        A map from `time_series_id` to rank, starting at 1 for the highest share.
    """
    unique = (
        rows.filter(pl.col("elevation_deg") >= paths.V_CLEAN_MIN_ELEVATION_DEG)
        .sort("init_time")
        .unique(subset=["time_series_id", "time"], keep="first", maintain_order=True)
    )
    shares = (
        unique.group_by("time_series_id")
        .agg(share=(pl.col("actual") == 0.0).mean())
        .sort("share", descending=True, maintain_order=True)
    )
    return {int(farm): i + 1 for i, farm in enumerate(shares["time_series_id"].to_list())}


def with_rank(*, frame: pl.DataFrame, ranks: dict[int, int]) -> pl.DataFrame:
    """Return `frame` with the column `farm` holding each row's ranked label."""
    return frame.with_columns(
        farm=pl.col("time_series_id")
        .cast(pl.Int64)
        .replace_strict(
            {farm: farm_label(rank=rank) for farm, rank in ranks.items()}, return_dtype=pl.String
        )
    )


def removed_by_fold(*, frame: pl.DataFrame, ranks: dict[int, int]) -> dict[str, Any]:
    """Return V-clean's removed training and stopping rows per fold and per ranked farm.

    The folds and the removal use the code's own `split_fold` and `drop_zero_rows`.
    """
    per_fold: dict[str, Any] = {}
    totals: dict[str, dict[str, int]] = {
        label: {"rows": 0, "removed": 0} for label in ("train", "stop")
    }
    per_farm: dict[str, dict[str, int]] = {
        farm_label(rank=r): {"rows": 0, "removed": 0} for r in ranks.values()
    }
    for month in paths.FOLD_MONTHS:
        train, stop, _ = rows_module.split_fold(rows=frame, fold_month=month)
        entry: dict[str, Any] = {}
        for name, split in (("train", train), ("stop", stop)):
            kept, removed = rows_module.drop_zero_rows(frame=split)
            entry[name] = {
                "rows": split.height,
                "removed": removed,
                "removed_share_percent": 100.0 * removed / max(split.height, 1),
            }
            totals[name]["rows"] += split.height
            totals[name]["removed"] += removed
            if name == "train":
                gone = split.join(kept.select(*KEYS), on=KEYS, how="anti")
                for r in with_rank(frame=split, ranks=ranks)["farm"].value_counts().iter_rows():
                    per_farm[r[0]]["rows"] += r[1]
                for r in with_rank(frame=gone, ranks=ranks)["farm"].value_counts().iter_rows():
                    per_farm[r[0]]["removed"] += r[1]
        per_fold[f"{month:%Y-%m}"] = entry
    return {
        "per_fold": per_fold,
        "totals": {
            k: {**v, "removed_share_percent": 100.0 * v["removed"] / max(v["rows"], 1)}
            for k, v in totals.items()
        },
        "train_by_ranked_farm_all_folds": {
            k: {**v, "removed_share_percent": 100.0 * v["removed"] / max(v["rows"], 1)}
            for k, v in sorted(per_farm.items())
        },
    }


def zero_shares(*, rows: pl.DataFrame, ranks: dict[int, int]) -> dict[str, Any]:
    """Return the share of scored rows that are exact zeros with the sun 5 degrees up.

    Args:
        rows: R0 rows of one block with `month_start`, `time_series_id`, `time`, `init_time`,
            `actual`, and `elevation_deg`.
        ranks: The farm ranks.

    Returns:
        The shares overall, per origin month, and per ranked farm, and the share of the zero rows
        that lie in farm-days with at least 80% exact-zero daylight half-hours.
    """
    labelled = with_rank(frame=rows, ranks=ranks).with_columns(
        day=pl.col("time").dt.date(),
        sun5=pl.col("elevation_deg") >= paths.V_CLEAN_MIN_ELEVATION_DEG,
        month=pl.col("month_start").dt.strftime("%Y-%m"),
    )
    labelled = labelled.with_columns(zero5=pl.col("sun5") & (pl.col("actual") == 0.0))
    unique = (
        labelled.filter(pl.col("sun5"))
        .sort("init_time")
        .unique(subset=["time_series_id", "time"], keep="first", maintain_order=True)
    )
    days = (
        unique.group_by("time_series_id", "day")
        .agg(share=(pl.col("actual") == 0.0).mean())
        .filter(pl.col("share") >= HEAVY_ZERO_DAY_SHARE)
        .select("time_series_id", "day", flat=pl.lit(True))
    )
    marked = labelled.join(days, on=["time_series_id", "day"], how="left").with_columns(
        flat=pl.col("flat").fill_null(value=False)
    )
    zero_rows = marked.filter(pl.col("zero5"))

    def share_table(*, by: str) -> dict[str, dict[str, float]]:
        table = (
            marked.group_by(by)
            .agg(
                rows=pl.len(),
                rows_sun5=pl.col("sun5").sum(),
                zero_rows=pl.col("zero5").sum(),
                zero_in_flat_days=(pl.col("zero5") & pl.col("flat")).sum(),
            )
            .sort(by)
        )
        return {
            str(r[by]): {
                "rows": r["rows"],
                "rows_sun5": r["rows_sun5"],
                "zero_rows": r["zero_rows"],
                "zero_percent_of_rows": 100.0 * r["zero_rows"] / r["rows"],
                "zero_percent_of_sun5_rows": 100.0 * r["zero_rows"] / max(r["rows_sun5"], 1),
                "zero_in_flat_days_percent_of_zero": 100.0
                * r["zero_in_flat_days"]
                / max(r["zero_rows"], 1),
            }
            for r in table.to_dicts()
        }

    return {
        "rows": marked.height,
        "rows_sun5": int(marked["sun5"].sum()),
        "zero_rows": zero_rows.height,
        "zero_percent_of_rows": 100.0 * zero_rows.height / marked.height,
        "zero_percent_of_sun5_rows": 100.0 * zero_rows.height / max(int(marked["sun5"].sum()), 1),
        "zero_rows_in_flat_days": int(zero_rows["flat"].sum()),
        "zero_in_flat_days_percent_of_zero": 100.0
        * float(zero_rows["flat"].sum())
        / max(zero_rows.height, 1),
        "flat_farm_days": days.height,
        "by_origin_month": share_table(by="month"),
        "by_ranked_farm": share_table(by="farm"),
    }


def extra_columns(
    *, rows: pl.DataFrame, tables: dict[str, dict[datetime, pl.DataFrame]]
) -> pl.DataFrame:
    """Return `rows` with, per arm, the share below q01 and whether q99 and q95 sit at the cap."""
    for arm, per_refit in tables.items():
        pieces = []
        for month in sorted(rows["month_start"].unique().to_list()):
            table = per_refit[paths.month_start(month=month)]
            sub = rows.filter(pl.col("month_start") == month).select(*KEYS, "cap_mw", "actual")
            joined = sub.join(
                table.select(*KEYS, "new_mw", "q01", "q95", "q99"),
                on=KEYS,
                how="left",
                validate="1:1",
            )
            clip = paths.CLIP_FACTOR * pl.col("new_mw")
            pieces.append(
                joined.select(
                    *KEYS,
                    **{
                        f"below01_{arm}": (
                            pl.col("actual") * pl.col("cap_mw") < pl.min_horizontal("q01", clip)
                        ).cast(pl.Float64)
                        * 100.0,
                        f"cap99_{arm}": (pl.col("q99") >= clip * (1.0 - CAP_TOLERANCE)).cast(
                            pl.Float64
                        )
                        * 100.0,
                        f"cap95_{arm}": (pl.col("q95") >= clip * (1.0 - CAP_TOLERANCE)).cast(
                            pl.Float64
                        )
                        * 100.0,
                    },
                )
            )
        rows = rows.join(pl.concat(pieces), on=KEYS, how="left", validate="1:1")
    return rows


def block_means(*, rows: pl.DataFrame, months: tuple[date, ...]) -> dict[str, dict[str, float]]:
    """Return the equal-weight mean over `months` of each arm's monthly means of each statistic."""
    stats = ("crps", "inside90", "inside90_nm", "above99", "below01", "cap99", "cap95", "abs")
    return {
        arm: {
            stat: stats_module.month_means(rows=rows, arm=arm, stat=stat, months=months)
            for stat in stats
        }
        for arm in ARMS
    }


def contrasts(*, rows: pl.DataFrame, months: tuple[date, ...]) -> dict[str, dict[str, float]]:
    """Return each arm's CRPS and MAE difference from C-med over `months`, with the MAE values."""
    out: dict[str, dict[str, float]] = {}
    for arm in ("Vclean", "Vtrail"):
        sub = rows.filter(pl.col("month_start").is_in(list(months)))
        monthly = sub.group_by("month_start").agg(
            crps=(pl.col(f"crps_{arm}") - pl.col("crps_Cmed")).mean(),
            mae=(pl.col(f"abs_{arm}") - pl.col("abs_Cmed")).mean(),
        )
        out[arm] = {
            "crps_minus_cmed": float(monthly.select(pl.col("crps").mean()).item()),
            "mae_minus_cmed": float(monthly.select(pl.col("mae").mean()).item()),
            "mae": stats_module.month_means(rows=rows, arm=arm, stat="abs", months=months),
            "mae_cmed": stats_module.month_means(rows=rows, arm="Cmed", stat="abs", months=months),
        }
    return out


def inside90_by_month(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return V-clean's inside90 per origin month, flagging months outside 85% to 95%."""
    monthly = (
        rows.group_by("month_start")
        .agg(
            inside90=pl.col("inside90_Vclean").mean(),
            inside90_nm=pl.col("inside90_nm_Vclean").mean(),
            cmed=pl.col("inside90_Cmed").mean(),
        )
        .sort("month_start")
    )
    out: dict[str, Any] = {}
    for r in monthly.to_dicts():
        value = float(r["inside90"])
        out[f"{r['month_start']:%Y-%m}"] = {
            "inside90": value,
            "inside90_new_mw_clip": float(r["inside90_nm"]),
            "cmed_inside90": float(r["cmed"]),
            "outside_85_to_95": not (MONTH_WINDOW[0] <= value <= MONTH_WINDOW[1]),
        }
    return out


def gap_by_farm(*, rows: pl.DataFrame, months: tuple[date, ...], ranks: dict[int, int]) -> Any:
    """Return the mean (median minus `mean_mw`) per ranked farm over `months`, in points."""
    sub = with_rank(frame=rows.filter(pl.col("month_start").is_in(list(months))), ranks=ranks)
    table = sub.group_by("farm").agg(**{f"gap_{arm}": pl.col(f"gap_{arm}").mean() for arm in ARMS})
    return {
        r["farm"]: {k: float(v) for k, v in r.items() if k != "farm"}
        for r in table.sort("farm").to_dicts()
    }


def decomposition(*, rows: pl.DataFrame) -> dict[str, Any]:
    """Return how V-clean's inside90 differs from C-med's by block, split by band side and zeros.

    Args:
        rows: The scored rows with the `add_statistics` columns for `Cmed` and `Vclean`.

    Returns:
        Per block (Y, YZ, Z): each arm's inside90, share below the 5th percentile, and share above
        the 95th percentile (100 minus the other two), plus the CRPS contrast and its share of
        C-med's CRPS; over Y, each arm's inside90 on the exact-zero rows with the sun 5 degrees up
        and on the other rows.
    """
    blocks = {"Y": paths.Y_MONTHS, "YZ": paths.YZ_MONTHS, "Z": paths.Z_MONTHS}
    out: dict[str, Any] = {}
    for name, months in blocks.items():
        entry: dict[str, Any] = {}
        for arm in ("Cmed", "Vclean"):
            inside = stats_module.month_means(rows=rows, arm=arm, stat="inside90", months=months)
            below = stats_module.month_means(rows=rows, arm=arm, stat="below05", months=months)
            entry[arm] = {
                "inside90": inside,
                "below_q05": below,
                "above_q95": 100.0 - inside - below,
            }
        sub = rows.filter(pl.col("month_start").is_in(list(months)))
        monthly = sub.group_by("month_start").agg(
            diff=(pl.col("crps_Vclean") - pl.col("crps_Cmed")).mean(),
            base=pl.col("crps_Cmed").mean(),
        )
        diff = float(monthly.select(pl.col("diff").mean()).item())
        base = float(monthly.select(pl.col("base").mean()).item())
        entry["crps_vclean_minus_cmed"] = diff
        entry["crps_vclean_minus_cmed_share_of_cmed_percent"] = 100.0 * diff / base
        entry["inside90_vclean_minus_cmed"] = (
            entry["Vclean"]["inside90"] - entry["Cmed"]["inside90"]
        )
        out[name] = entry
    zero = (pl.col("actual") == 0.0) & (pl.col("elevation_deg") >= paths.V_CLEAN_MIN_ELEVATION_DEG)
    sub_y = rows.filter(pl.col("month_start").is_in(list(paths.Y_MONTHS)))
    out["Y_exact_zero_rows_inside90"] = {
        arm: float(sub_y.filter(zero).select(pl.col(f"inside90_{arm}").mean()).item())
        for arm in ("Cmed", "Vclean")
    }
    out["Y_other_rows_inside90"] = {
        arm: float(sub_y.filter(~zero).select(pl.col(f"inside90_{arm}").mean()).item())
        for arm in ("Cmed", "Vclean")
    }
    out["Y_other_rows_shares"] = {
        arm: {
            "inside90": float(sub_y.filter(~zero).select(pl.col(f"inside90_{arm}").mean()).item()),
            "below_q05": float(sub_y.filter(~zero).select(pl.col(f"below05_{arm}").mean()).item()),
        }
        for arm in ("Cmed", "Vclean")
    }
    for shares in out["Y_other_rows_shares"].values():
        shares["above_q95"] = 100.0 - shares["inside90"] - shares["below_q05"]
    return out


def epochs_run() -> dict[str, Any]:
    """Return the range of epochs run by the 745 stored fits and how many hit the epoch cap."""
    runs = [
        json.loads(path.read_text())["epochs_run"]
        for path in sorted(paths.LOSS_DIR.glob("*/*.json"))
    ]
    return {
        "fits": len(runs),
        "min": min(runs),
        "max": max(runs),
        "at_cap": sum(1 for n in runs if n >= cal_max_epochs()),
        "cap": cal_max_epochs(),
    }


def cal_max_epochs() -> int:
    """Return the calibrator's epoch cap (30)."""
    return 30


def file_facts(*, path: Path) -> dict[str, Any]:
    """Return the SHA-256 and byte size of a file."""
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def facts_copies() -> dict[str, Any]:
    """Return the hash and size of the three copies of `facts_dev.json` and an equality check."""
    copies = {
        "scores_compact": paths.SCORE_DIR / "facts_dev.json",
        "docs_compact": paths.DOC_DIR / "facts_dev.json",
        "scores_indent2_bak": paths.SCORE_DIR / "facts_dev.indent2.json.bak",
    }
    out: dict[str, Any] = {name: file_facts(path=path) for name, path in copies.items()}
    parsed = {name: json.loads(path.read_text()) for name, path in copies.items()}
    out["parsed_equal"] = {
        "scores_compact_vs_docs_compact": parsed["scores_compact"] == parsed["docs_compact"],
        "scores_compact_vs_indent2_bak": parsed["scores_compact"] == parsed["scores_indent2_bak"],
    }
    return out


def show(*, title: str, payload: Any) -> None:
    """Print a titled json block."""
    print(f"\n=== {title} ===")
    print(json.dumps(payload, indent=2, sort_keys=False))


def main() -> None:
    """Compute the post-run numbers, print them, and write the two json files."""
    sites = rows_module.all_sites()
    frame = rows_module.calibration_rows(refits=paths.ALL_REFITS, sites=sites)
    print(f"calibration rows over all refits: {frame.height:,}")
    scored_months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    scored = frame.filter(pl.col("month_start").is_in(scored_months))
    ranks = rank_farms(rows=scored)
    print(f"scored R0 rows (Y and K): {scored.height:,}")

    private: dict[str, Any] = {"rank_of_time_series_id": {str(k): v for k, v in ranks.items()}}
    public: dict[str, Any] = {
        "note": (
            "Farms are ranked labels (Farm 1 has the highest share of exact-zero daylight "
            "half-hours). No farm identifier and no per-farm date appears here."
        ),
        "farm_ranking": "ranked by the share of exact-zero half-hours with the sun 5 degrees up, "
        "over Y and K",
    }

    public["a_vclean_removed_training_rows"] = removed_by_fold(frame=frame, ranks=ranks)
    show(title="(a) V-clean removed rows", payload=public["a_vclean_removed_training_rows"])

    public["b_zero_shares"] = {
        name: zero_shares(
            rows=scored.filter(pl.col("month_start").is_in(list(months))), ranks=ranks
        )
        for name, months in SCORED_BLOCKS.items()
    }
    public["b_zero_report_code_function"] = {
        name: rows_module.zero_report(rows=scored.filter(pl.col("month_start").is_in(list(months))))
        for name, months in SCORED_BLOCKS.items()
    }
    show(title="(b) exact-zero shares of scored rows", payload=public["b_zero_shares"])

    tables = score_module.build_source(months=scored_months, arms=ARMS)
    stats_rows = stats_module.add_statistics(rows=scored, tables=tables, months=scored_months)
    stats_rows = extra_columns(rows=stats_rows, tables=tables)
    print(f"statistics rows: {stats_rows.height:,}")
    public["c_arm_table"] = {
        name: block_means(rows=stats_rows, months=months) for name, months in SCORED_BLOCKS.items()
    }
    public["f_contrasts_with_mae"] = {
        name: contrasts(rows=stats_rows, months=months) for name, months in SCORED_BLOCKS.items()
    }
    show(title="(c) arms over Y and K", payload=public["c_arm_table"])
    show(title="(f) CRPS and MAE contrasts with C-med", payload=public["f_contrasts_with_mae"])

    z_rows = stats_rows.filter(pl.col("month_start").is_in(list(paths.Z_MONTHS)))
    k_rows = stats_rows.filter(pl.col("month_start").is_in(list(paths.K_MONTHS)))
    public["d_vclean"] = {
        "inside90_by_origin_month": inside90_by_month(rows=stats_rows),
        "by_elevation_band": {
            "K": stats_module.band_table(rows=k_rows, arms=ARMS),
            "Z": stats_module.band_table(rows=z_rows, arms=ARMS),
        },
        "leave_one_farm_out_ranked": {
            name: stats_module.farm_leave_out(
                rows=stats_rows, arm="Vclean", ref="Cmed", months=months
            )
            for name, months in (
                ("Y", paths.Y_MONTHS),
                ("Z", paths.Z_MONTHS),
                ("K", paths.K_MONTHS),
            )
        },
    }
    facts = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    public["d_vclean"]["facts_dev_leave_one_farm_out_Vclean"] = facts["verdict_inputs"]["Vclean"][
        "lofo"
    ]
    show(title="(d) V-clean", payload=public["d_vclean"])

    public["g_decomposition"] = decomposition(rows=stats_rows)
    show(title="(g) V-clean against C-med: decomposition", payload=public["g_decomposition"])
    public["h_epochs_run"] = epochs_run()
    show(title="(h) epochs run", payload=public["h_epochs_run"])

    public["e_facts_dev_copies"] = facts_copies()
    show(title="(e) facts_dev.json copies", payload=public["e_facts_dev_copies"])

    public["f_median_minus_mean_by_ranked_farm_Y"] = gap_by_farm(
        rows=stats_rows, months=paths.Y_MONTHS, ranks=ranks
    )
    show(
        title="(f) median forecast minus mean_mw per ranked farm over Y (points of capacity)",
        payload=public["f_median_minus_mean_by_ranked_farm_Y"],
    )
    facts_cmed = facts["arm_table"]["Cmed"]["Y"]["CRPS"]["point"]
    print(
        f"\ncheck: C-med Y CRPS here {public['c_arm_table']['Y']['Cmed']['crps']:.6f}, "
        f"facts_dev {facts_cmed:.6f}"
    )

    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / PRIVATE_NAME).write_text(json.dumps({**public, **private}, indent=2))
    (paths.DOC_DIR / PUBLIC_NAME).write_text(json.dumps(public, indent=2))
    print(f"\nwrote {paths.SCORE_DIR / PRIVATE_NAME} and {paths.DOC_DIR / PUBLIC_NAME}")


if __name__ == "__main__":
    main()
