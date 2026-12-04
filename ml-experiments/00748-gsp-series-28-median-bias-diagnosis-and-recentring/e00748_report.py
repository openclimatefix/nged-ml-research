"""Select the recentring arm, read the verdict contrasts, and print every number the page quotes.

Run after `e00748_shift.py`: `python e00748_report.py`. Writes `report.json` under the experiment's
data folder.
"""

import json
from datetime import UTC, datetime

import e00748_common as c
import numpy as np
import polars as pl
from studies.bootstrap import bootstrap_difference_at_level
from studies.experiment_store import losses_for_bootstrap

METRIC_COLUMNS = (
    "crps13", "err", "below50", "abs_err", "in90", "below_q01", "below_q05", "above_q95",
    "above_q99", "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
)  # fmt: skip


def load() -> dict[str, pl.DataFrame]:
    """Return each arm's per-row losses."""
    names = ["R", *c.ARMS, *c.EXPLORATORY]
    return {a: pl.read_parquet(c.OUT / "losses" / f"{a}.parquet") for a in names}


def consistency(*, arm_r: pl.DataFrame) -> float:
    """Return the largest gap between this scorer's arm R CRPS and experiment 740's stored CRPS."""
    stored = pl.concat(
        pl.read_parquet(c.LOSSES / f"{m}.parquet")
        .filter(pl.col("model") == "network", pl.col("seed").is_in(c.SEEDS))
        .select("time_series_id", "power_fcst_init_time", "valid_time", "seed", stored="crps13")
        for m in c.MONTHS
    )
    joined = arm_r.join(
        stored, on=["time_series_id", "power_fcst_init_time", "valid_time", "seed"], how="full"
    )
    if joined["crps13"].null_count() or joined["stored"].null_count():
        msg = "arm R's rows differ from experiment 740's"
        raise ValueError(msg)
    return float(np.max(np.abs(joined["crps13"].to_numpy() - joined["stored"].to_numpy())))


def summary(*, frame: pl.DataFrame, series: int) -> dict[str, float]:
    """Return one arm's headline metrics at one series, averaged over seeds and rows."""
    cap = c.CAPACITY_MW[series]
    s = frame.filter(pl.col("time_series_id") == series)
    return {
        "crps_points": 100 * float(np.mean(s["crps13"].to_numpy())),
        "nmae_percent": 100 * float(np.mean(s["abs_err"].to_numpy())),
        "mae_mw": cap * float(np.mean(s["abs_err"].to_numpy())),
        "mean_error_mw": cap * float(np.mean(s["err"].to_numpy())),
        "share_below_median": float(np.mean(s["below50"].to_numpy())),
        "coverage_q05_q95": float(np.mean(s["in90"].to_numpy())),
        "below_q01": float(np.mean(s["below_q01"].to_numpy())),
        "below_q05": float(np.mean(s["below_q05"].to_numpy())),
        "above_q95": float(np.mean(s["above_q95"].to_numpy())),
        "above_q99": float(np.mean(s["above_q99"].to_numpy())),
        "pinball_q01_points": 100 * float(np.mean(s["pinball_q01"].to_numpy())),
        "pinball_q05_points": 100 * float(np.mean(s["pinball_q05"].to_numpy())),
        "pinball_q95_points": 100 * float(np.mean(s["pinball_q95"].to_numpy())),
        "pinball_q99_points": 100 * float(np.mean(s["pinball_q99"].to_numpy())),
        "rows_per_seed": s.height / len(c.SEEDS),
        "distinct_readings": s["valid_time"].n_unique(),
    }


def selection_rows(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Keep origins before 2026-07 with valid times before 2026-07-01."""
    end = datetime.fromisoformat(c.SELECTION_END).replace(tzinfo=UTC)
    return frame.filter(pl.col("power_fcst_init_time") < end, pl.col("valid_time") < end)


def held_out_rows(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Keep origins from 2026-07 on, outside the selection."""
    end = datetime.fromisoformat(c.SELECTION_END).replace(tzinfo=UTC)
    return frame.filter(pl.col("power_fcst_init_time") >= end)


def contrast(
    *, arms: dict[str, pl.DataFrame], treatment: str, series: int, metric: str
) -> dict[str, float]:
    """Return treatment minus arm R on one metric at one series, with its family-level interval."""
    one = {
        a: arms[a]
        .filter(pl.col("time_series_id") == series)
        .select("time_series_id", "power_fcst_init_time", "valid_time", "seed", metric)
        for a in ("R", treatment)
    }
    losses = losses_for_bootstrap(arm_losses=one)
    lo, hi = bootstrap_difference_at_level(
        losses=losses,
        treatment=treatment,
        reference="R",
        metric=metric,
        level=c.FAMILY_LEVEL,
        n_resamples=c.N_RESAMPLES,
    )
    scale = 100.0 if metric in ("crps13", "abs_err", "below50") else c.CAPACITY_MW[series]
    diff = float(np.mean(one[treatment][metric].mean() - one["R"][metric].to_numpy()))
    per_seed = [
        scale
        * float(
            np.mean(one[treatment].filter(pl.col("seed") == s)[metric].to_numpy())
            - np.mean(one["R"].filter(pl.col("seed") == s)[metric].to_numpy())
        )
        for s in c.SEEDS
    ]
    return {
        "difference": scale * diff,
        "lower": scale * lo,
        "upper": scale * hi,
        "half_width": scale * (hi - lo) / 2,
        "seed_0": per_seed[0],
        "seed_1": per_seed[1],
    }


def status(*, v: dict[str, float], margin: float) -> str:
    """Return whether one CRPS contrast is non-inferior, inferior, or unresolved."""
    if v["upper"] <= margin:
        return "non-inferior"
    if v["lower"] > margin or v["half_width"] <= margin:
        return "inferior"
    return "unresolved"


def verdict(
    *, v1: dict, v2: dict, margins: dict[int, float], share: dict, share_r: float, held_v1: float
) -> str:
    """Apply the pre-registered verdict map.

    Args:
        v1: The CRPS contrast at series 28.
        v2: The CRPS contrast at series 27.
        margins: Each series' margin in points.
        share: The contrast of the share below the median at series 28, in percentage points.
        share_r: Arm R's share below the median at series 28.
        held_v1: The held-out point estimate of V1 in points.

    Returns:
        The verdict word.
    """
    s1, s2 = status(v=v1, margin=margins[28]), status(v=v2, margin=margins[27])
    distance_r = abs(share_r - 0.5) * 100
    distance_new = abs(share_r * 100 + share["difference"] - 50)
    if "inferior" in (s1, s2) or distance_new > distance_r:
        return "refuted"
    if s1 != "non-inferior" or s2 != "non-inferior":
        return "inconclusive"
    # Arm R's share is above 50%, so the share must fall: the interval lies wholly below zero.
    excludes = share["upper"] < 0 if share_r > 0.5 else share["lower"] > 0
    fails = int(not excludes) + int(held_v1 > margins[28])
    if fails == 0 and distance_new < distance_r:
        return "supported"
    if fails == 1 and distance_new < distance_r:
        return "partly supported"
    return "inconclusive"


def main() -> None:
    """Print and store the selection, contrasts, verdict, and the tables the page quotes."""
    arms = load()
    report: dict = {"consistency_max_crps_gap": consistency(arm_r=arms["R"])}
    if report["consistency_max_crps_gap"] > 1e-9:
        msg = f"arm R's CRPS differs from experiment 740's by {report['consistency_max_crps_gap']}"
        raise ValueError(msg)
    sel = {
        a: 100
        * float(
            np.mean(
                [
                    np.mean(
                        selection_rows(frame=f)
                        .filter(pl.col("time_series_id") == s)["crps13"]
                        .to_numpy()
                    )
                    for s in (c.SERIES_28, c.SERIES_27)
                ]
            )
        )
        for a, f in arms.items()
        if a not in c.EXPLORATORY
    }
    chosen = min(c.ARMS, key=lambda a: sel[a])
    report["selection_crps_points"] = sel
    report["selected_arm"] = chosen
    margins = {s: 0.01 * summary(frame=arms["R"], series=s)["crps_points"] for s in (28, 27)}
    report["margins_points"] = margins
    v = {s: contrast(arms=arms, treatment=chosen, series=s, metric="crps13") for s in (28, 27)}
    report["V1"], report["V2"] = v[28], v[27]
    report["share_contrast_28"] = contrast(arms=arms, treatment=chosen, series=28, metric="below50")
    report["mae_contrast"] = {
        s: contrast(arms=arms, treatment=chosen, series=s, metric="abs_err") for s in (28, 27)
    }
    report["summary"] = {
        a: {s: summary(frame=f, series=s) for s in (28, 27)} for a, f in arms.items()
    }
    held = {a: held_out_rows(frame=f) for a, f in arms.items()}
    report["held_out"] = {
        s: {
            "contrast": contrast(arms=held, treatment=chosen, series=s, metric="crps13"),
            "R": summary(frame=held["R"], series=s),
            chosen: summary(frame=held[chosen], series=s),
        }
        for s in (28, 27)
    }
    report["all_arm_contrasts"] = {
        a: {s: contrast(arms=arms, treatment=a, series=s, metric="crps13") for s in (28, 27)}
        for a in (*c.ARMS, *c.EXPLORATORY)
    }
    month = pl.col("power_fcst_init_time").dt.strftime("%Y-%m").alias("month")
    band = (
        pl.when(pl.col("lead_days") < 1)
        .then(pl.lit("0-1"))
        .when(pl.col("lead_days") < 3)
        .then(pl.lit("1-3"))
        .when(pl.col("lead_days") < 7)
        .then(pl.lit("3-7"))
        .when(pl.col("lead_days") < 10)
        .then(pl.lit("7-10"))
        .otherwise(pl.lit("10-14"))
    )
    by = {}
    for a in ("R", chosen, *c.EXPLORATORY):
        f = arms[a].filter(pl.col("time_series_id") == 28)
        for name, key in (("month", month), ("lead", band.alias("lead"))):
            t = (
                f.with_columns(key)
                .group_by(name)
                .agg(
                    crps=100 * pl.col("crps13").mean(),
                    mean_error_mw=c.CAPACITY_MW[28] * pl.col("err").mean(),
                    share_below=pl.col("below50").mean(),
                )
                .sort(name)
            )
            by[f"{a}_{name}"] = t.with_columns(pl.col(name).cast(pl.String)).to_dicts()
    report["series_28_tables"] = by
    report["status"] = {s: status(v=v[s], margin=margins[s]) for s in (28, 27)}
    report["verdict"] = verdict(
        v1=v[28],
        v2=v[27],
        margins=margins,
        share=report["share_contrast_28"],
        share_r=report["summary"]["R"][28]["share_below_median"],
        held_v1=report["held_out"][28]["contrast"]["difference"],
    )
    (c.OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in report if k != "series_28_tables"}, indent=1))
    for k, rows in by.items():
        print(k)
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
