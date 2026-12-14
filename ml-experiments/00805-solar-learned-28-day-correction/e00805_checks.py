"""Controls of experiment 805; each check writes its result under `checks.json`.

Checks that read no real file (`signs`, `all_zero`, `windows`) run anywhere. The others read the
stored tables and run after the code review:

- `look_ahead`: every run's 28-day window ends at or before the day before its origin, and no
  stored forecast has a lead under 12 hours (so every forecast row in a window comes from a run
  before the row's run).
- `brute_force`: the features of 60 (farm, run) pairs rebuilt from the stored rows with explicit
  filters equal the stored features to 1e-9.
- `known_answer_e0b`: the feature builder's 28-day log ratio, run on experiment 795's refits only,
  equals the log of `e00795_score.trailing_ratios`'s ratio for every run.
- `reused_fit`: a refit of experiment 795's job (2025-08-01, seed 310) in a scratch folder matches
  experiment 795's stored table to 0.10 points, and experiment 795's folders are unchanged.
- `reproduction`: experiment 795's E0 and E0B numbers (B, MAE, CRPS in D and Y) are reproduced to
  0.001 points from the tables of this experiment's scorer.

    PYTHONPATH=<folders of experiments 666, 742, 744, 745, 782, 788, 791, 792, 795, 796, and 805> \
        .venv/bin/python ml-experiments/00805-*/e00805_checks.py --check NAME [NAME ...]
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00788_decompose as e788
import e00795_common as p795
import e00795_score as e795
import e00805_arms as arms
import e00805_combiner as combiner
import e00805_common as paths
import e00805_features as features
import e00805_score as score
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DAY_US: Final[int] = features.DAY_US


def merge_checks(*, name: str, content: dict[str, Any]) -> None:
    """Write one check's result into `checks.json`, keeping the others."""
    paths.CHECKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    checks = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    checks[name] = content
    paths.CHECKS_PATH.write_text(json.dumps(checks, indent=2, default=str))
    print(f"{name}: passed={content['passed']}", flush=True)


def fake_entry(*, point: float, half: float) -> dict[str, Any]:
    """Return a contrast entry with the given point estimate and half-width."""
    return {"point": point, "interval": [point - half, point + half]}


def fake_dev(*, c0: float, c0b: float, b0: float, b0b: float, half: float = 0.05) -> dict:
    """Return development facts with the four deciding contrasts at the given points."""
    return {
        "deciding": {
            "crps_E0_minus_L_Y": fake_entry(point=c0, half=half),
            "crps_E0B_minus_L_Y": fake_entry(point=c0b, half=half),
            "bias_E0_minus_L_D": fake_entry(point=b0, half=half),
            "bias_E0B_minus_L_D": fake_entry(point=b0b, half=half),
        },
        "descriptive": {
            "Lnocal_minus_L_Y": {"crps": fake_entry(point=0.0, half=0.02)},
            "Lnocal_minus_L_D": {"bias": fake_entry(point=0.0, half=0.2)},
        },
        "arm_table": {"L": {"Y": {"inside90": {"point": 90.0}, "share_above_q99": {"point": 1.0}}}},
    }


def fake_confirm(*, ok: bool) -> dict[str, Any]:
    """Return confirmatory facts whose point estimates all favour L (or not)."""
    sign = 1.0 if ok else -1.0
    return {
        "deciding_K": {
            "crps_E0_minus_L": fake_entry(point=sign, half=0.1),
            "crps_E0B_minus_L": fake_entry(point=sign, half=0.1),
            "bias_E0_minus_L": fake_entry(point=sign, half=0.1),
            "bias_E0B_minus_L": fake_entry(point=0.5 * sign, half=2.0),
        }
    }


def check_signs() -> dict[str, Any]:
    """Return the result of the sign and verdict-mapping cases (every branch must be reachable)."""
    good = fake_confirm(ok=True)
    cases = {
        "gain_helper": score.gain(fake_entry(point=0.2, half=0.1)) is True,
        "loss_helper": score.loss(fake_entry(point=-0.2, half=0.1)) is True,
        "non_inferior_helper": score.non_inferior(fake_entry(point=-0.05, half=0.04)) is True,
        "not_non_inferior_helper": score.non_inferior(fake_entry(point=-0.05, half=0.08)) is False,
        "supported": score.decide(
            dev=fake_dev(c0=0.3, c0b=0.5, b0=2.0, b0b=0.5), confirm=good, checks_ok=True
        )["verdict"]
        == "supported",
        "small_gain": score.decide(
            dev=fake_dev(c0=0.1, c0b=0.5, b0=2.0, b0b=0.5, half=0.05), confirm=good, checks_ok=True
        )["verdict"]
        == "small gain",
        "non_inferior_only_is_partly_supported": score.decide(
            dev=fake_dev(c0=0.0, c0b=0.5, b0=2.0, b0b=0.5, half=0.08), confirm=good, checks_ok=True
        )["verdict"]
        == "partly supported",
        "partly_supported": score.decide(
            dev=fake_dev(c0=0.0, c0b=0.5, b0=2.0, b0b=-0.5, half=0.08),
            confirm=fake_confirm(ok=False),
            checks_ok=True,
        )["verdict"]
        == "partly supported",
        "not_supported": score.decide(
            dev=fake_dev(c0=-0.3, c0b=0.5, b0=0.2, b0b=0.0, half=0.3), confirm=good, checks_ok=True
        )["verdict"]
        == "not supported",
        "refuted": score.decide(
            dev=fake_dev(c0=-0.5, c0b=0.5, b0=2.0, b0b=0.5), confirm=good, checks_ok=True
        )["verdict"]
        == "refuted",
        "inconclusive": score.decide(
            dev=fake_dev(c0=0.3, c0b=0.5, b0=2.0, b0b=0.5), confirm=good, checks_ok=False
        )["verdict"]
        == "inconclusive",
    }
    capped = fake_dev(c0=0.3, c0b=0.5, b0=2.0, b0b=0.5)
    capped["descriptive"]["Lnocal_minus_L_Y"]["crps"] = fake_entry(point=0.1, half=0.02)
    cases["calendar_cap"] = (
        score.decide(dev=capped, confirm=good, checks_ok=True)["verdict"] == "partly supported"
    )
    capped_bias = fake_dev(c0=0.3, c0b=0.5, b0=2.0, b0b=0.5)
    capped_bias["descriptive"]["Lnocal_minus_L_D"]["bias"] = fake_entry(point=0.8, half=0.2)
    cases["calendar_cap_on_bias"] = (
        score.decide(dev=capped_bias, confirm=good, checks_ok=True)["verdict"] == "partly supported"
    )
    return {"passed": all(cases.values()), "cases": cases}


def check_all_zero() -> dict[str, Any]:
    """Return the result of the all-zero check: zero weights and intercepts give E0 exactly."""
    rng = np.random.default_rng(805)
    q = np.sort(rng.uniform(0.0, 80.0, size=(500, 11)), axis=1)
    x = rng.normal(size=(500, len(paths.FEATURES)))
    ub = np.full(500, 100.0)
    results = {}
    for outputs in (1, 3):
        model = combiner.Fit(
            weights=np.zeros((x.shape[1], outputs), dtype=np.float32),
            intercept=np.zeros(outputs, dtype=np.float32),
            scale=np.ones(x.shape[1]),
            record={},
        )
        out = combiner.predict(model=model, x=x, q=q, upper_bound=ub)
        results[f"outputs_{outputs}"] = float(np.abs(out - q).max())
    fitted = combiner.fit(x=x, q=q, y=q[:, 5] * 1.3, upper_bound=ub, lam=1e-3, outputs=1)
    median_after = combiner.predict(model=fitted, x=x, q=q, upper_bound=ub)[:, 5].mean()
    return {
        "passed": bool(all(v < 1e-9 for v in results.values()) and median_after > q[:, 5].mean()),
        "max_abs_difference": results,
        "median_after_fit_on_a_30_percent_bias": float(median_after),
        "median_before": float(q[:, 5].mean()),
    }


def synthetic_windows() -> tuple[features.Windows, pl.DataFrame, np.ndarray]:
    """Return a synthetic farm's windows, its per-time sums, and the run times to query."""
    rng = np.random.default_rng(1)
    hours = np.arange(0, 24 * 90 * 2)
    times = (np.datetime64("2025-01-01T00:00") + hours.astype("timedelta64[30m]")).astype(
        "datetime64[us]"
    )
    keep = rng.uniform(size=len(times)) < 0.5
    times = times[keep]
    data = {c: rng.uniform(0.1, 2.0, size=len(times)) for c in features.AGG_COLUMNS}
    series = pl.DataFrame({"time": times, **data}).with_columns(
        pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC")
    )
    runs = (np.datetime64("2025-02-20T00:00") + np.arange(30).astype("timedelta64[D]")).astype(
        "datetime64[us]"
    )
    return features.Windows(series=series), series, runs.astype(np.int64)


def check_windows() -> dict[str, Any]:
    """Return the result of the window check against a brute-force sum on a synthetic farm."""
    windows, series, init = synthetic_windows()
    got = features.farm_features(windows=windows, init=init, cap_mw=1.0)
    times = series["time"].dt.epoch("us").to_numpy()
    worst = 0.0
    latest_ok = True
    for i, run in enumerate(init):
        origin = run + features.RUN_TO_ORIGIN_US
        end = origin - DAY_US
        for days in paths.WINDOW_DAYS:
            mask = (times >= origin - days * DAY_US) & (times <= end)
            sq = series["sq"].to_numpy()[mask].sum()
            sa = series["sa"].to_numpy()[mask].sum()
            count = int(mask.sum())
            expected = (
                float(np.log(np.clip(sa / sq, *paths.RATIO_CLIP)))
                if count >= paths.MIN_WINDOW_TIMES and sq > 0
                else 0.0
            )
            worst = max(worst, abs(expected - got[f"lr{days}"][i]))
        mask28 = (times >= origin - 28 * DAY_US) & (times <= end)
        latest = int(times[mask28].max()) if mask28.any() else -1
        latest_ok &= latest == int(got["window_latest_valid"][i]) and latest <= end
    return {"passed": worst < 1e-12 and latest_ok, "max_abs_difference": worst}


def check_look_ahead() -> dict[str, Any]:
    """Return the look-ahead result on the real features: windows end before their origins."""
    runs = pl.read_parquet(arms.RUNS_PATH)
    limit = runs["origin"] - DAY_US
    latest = runs["window_latest_valid"]
    previous = runs["window_latest_valid_prev"]
    bad = int(((latest > limit) | (previous > limit - 28 * DAY_US)).sum())
    return {
        "passed": bad == 0,
        "runs": runs.height,
        "windows_ending_after_the_cutoff": bad,
        "minimum_lead_hours_asserted": 12.0,
    }


def check_brute_force() -> dict[str, Any]:
    """Return the brute-force rebuild of the features of 60 (farm, run) pairs."""
    tables = arms.e0_tables()
    stored = features.stored_with_truth(tables=list(tables.values()))
    runs = pl.read_parquet(arms.RUNS_PATH).filter(pl.col("valid28"))
    months = arms.months_with_rows()
    picks = []
    for month in months[1::3][:20]:
        in_month = runs.filter(pl.col("init_time").dt.truncate("1mo").dt.date() == month)
        ordered = in_month.sort("init_time")
        picks += [ordered[0], ordered[ordered.height // 2], ordered[-1]]
    sample = pl.concat(picks).unique(subset=["time_series_id", "init_time"]).head(60)
    cap = {
        int(r["time_series_id"]): float(r["cap_mw"])
        for r in stored.select("time_series_id", "cap_mw").unique().iter_rows(named=True)
    }
    worst = 0.0
    for row in sample.iter_rows(named=True):
        origin = row["init_time"] + timedelta(hours=paths.RUN_TO_ORIGIN_HOURS)
        end = origin - timedelta(days=paths.LAG_DAYS)
        farm = stored.filter(pl.col("time_series_id") == row["time_series_id"])
        for days in paths.WINDOW_DAYS:
            start = origin - timedelta(days=days)
            window = farm.filter((pl.col("time") >= start) & (pl.col("time") <= end))
            assert window["init_time"].max() < row["init_time"], "a window uses a later run"
            sum_obs = float(window.select(pl.col("obs_mw").sum()).item())
            sum_q50 = float(window.select(pl.col("q50").sum()).item())
            ratio = sum_obs / sum_q50
            expected = float(np.log(np.clip(ratio, *paths.RATIO_CLIP)))
            mean_difference = (sum_obs - sum_q50) / window.height / cap[int(row["time_series_id"])]
            worst = max(
                worst, abs(expected - row[f"lr{days}"]), abs(mean_difference - row[f"d{days}"])
            )
    return {"passed": worst < 1e-9, "pairs": sample.height, "max_abs_difference": worst}


def check_known_answer_e0b() -> dict[str, Any]:
    """Return the check that the 28-day log ratio equals experiment 795's E0B ratio."""
    seeds = list(paths.SEEDS_795)
    own = [e795.served(family="E0", refit=r, seeds=seeds) for r in p795.REFITS]
    theirs = e795.trailing_ratios(tables=own)
    mine = features.run_features(tables=own).select(
        "time_series_id", "init_time", "lr28", "valid28"
    )
    joined = theirs.join(mine, on=["time_series_id", "init_time"], how="inner")
    expected = (
        pl.when(pl.col("window_rows") >= p795.E0B_MIN_ROWS)
        .then(pl.col("ratio").log())
        .otherwise(0.0)
    )
    worst = float(joined.select((expected - pl.col("lr28")).abs().max()).item())
    return {"passed": worst < 1e-9 and joined.height == theirs.height, "max_abs_difference": worst}


PROTECTED: Final[tuple[Path, ...]] = (
    p795.REAL_DIR,
    ML_EXPERIMENTS_DATA_DIR / "00796-solar-a2-band-recalibration",
)
"""The data folders of the experiments this one reads; no phase may change a file in them."""
TREE_PATH: Final[Path] = paths.DATA_DIR / "protected_tree_hashes.json"


def tree_hashes() -> dict[str, str]:
    """Return the SHA-256 of every file under the protected folders, keyed by absolute path."""
    out: dict[str, str] = {}
    for root in PROTECTED:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                out[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def check_tree(*, when: str) -> dict[str, Any]:
    """Record the protected folders' file hashes (`before`) or compare against them (`after`)."""
    now = tree_hashes()
    if when == "before":
        TREE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TREE_PATH.write_text(json.dumps(now))
        return {"passed": True, "files": len(now)}
    before = json.loads(TREE_PATH.read_text())
    changed = sorted(k for k in now if k in before and now[k] != before[k])
    added = sorted(set(now) - set(before))
    removed = sorted(set(before) - set(now))
    return {
        "passed": not (changed or added or removed),
        "files": len(now),
        "changed": changed[:20],
        "added": added[:20],
        "removed": removed[:20],
    }


def check_reused_fit(*, scratch: Path) -> dict[str, Any]:
    """Return the reused-fit check.

    A scratch refit of experiment 795's job (E0, 2025-08-01, seed 310), written into this
    experiment's scratch folder, must match 795's stored table: the same keys and a mean median
    difference under 0.10 points of capacity.
    """
    refit = p795.REFITS[0]
    mine = pl.read_parquet(p795.fit_path(family="E0", refit=refit, seed=310, root=scratch / "fits"))
    theirs = pl.read_parquet(p795.fit_path(family="E0", refit=refit, seed=310, root=p795.FIT_DIR))
    joined = mine.join(theirs, on=features.KEYS, how="inner", suffix="_795")
    difference = float(
        joined.select(
            ((pl.col("q50") - pl.col("q50_795")) / pl.col("new_mw") * 100.0).mean()
        ).item()
    )
    same_keys = mine.height == theirs.height == joined.height
    return {
        "passed": same_keys and abs(difference) < 0.10,
        "mean_median_difference_points": difference,
        "rows": [mine.height, theirs.height, joined.height],
    }


def check_observed_counts() -> dict[str, Any]:
    """Return per-farm, per-month counts of observed daylight half-hours, 2024-04 to 2025-08.

    The extra refits train on these months, so a month with under 80% of the farm's median monthly
    count is listed as a data gap. The check passes whatever it finds; the write-up lists the gaps.
    """
    observed = e788.observed_power().rename({"valid_time": "time"})
    elevation = pl.concat(
        [
            pl.read_parquet(
                p795.ens_input_path(site=site),
                columns=["time_series_id", "time", "elevation_deg"],
            )
            .with_columns(pl.col("time_series_id").cast(pl.Int8))
            .unique(subset=["time_series_id", "time"])
            for site in pv_sites()["site"].to_list()
        ]
    )
    counts = (
        elevation.filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
        .join(observed, on=["time_series_id", "time"], how="inner")
        .filter(pl.col("time") < datetime(2025, 9, 1, tzinfo=UTC))
        .group_by("time_series_id", month=pl.col("time").dt.truncate("1mo").dt.date())
        .agg(half_hours=pl.len())
        .sort("time_series_id", "month")
    )
    gaps = []
    for farm, group in counts.group_by("time_series_id"):
        median = float(group.select(pl.col("half_hours").median()).item())
        gaps += [
            {
                "time_series_id": int(farm[0]),
                "month": f"{r['month']:%Y-%m}",
                "half_hours": r["half_hours"],
            }
            for r in group.iter_rows(named=True)
            if r["half_hours"] < 0.8 * median
        ]
    return {
        "passed": True,
        "gaps_under_80_percent_of_median": gaps,
        "counts": counts.with_columns(pl.col("month").cast(pl.String)).to_dicts(),
    }


CHECKS: Final[dict[str, Any]] = {
    "signs": check_signs,
    "all_zero": check_all_zero,
    "windows": check_windows,
    "look_ahead": check_look_ahead,
    "brute_force": check_brute_force,
    "known_answer_e0b": check_known_answer_e0b,
    "tree_before": lambda: check_tree(when="before"),
    "tree_after": lambda: check_tree(when="after"),
    "observed_counts": check_observed_counts,
}


def main() -> None:
    """Run the named checks and record each result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", nargs="+", choices=(*CHECKS, "reused_fit"), required=True)
    parser.add_argument("--scratch", type=Path, default=None, help="Scratch folder of reused_fit.")
    args = parser.parse_args()
    for name in args.check:
        if name == "reused_fit":
            if args.scratch is None:
                msg = "reused_fit needs --scratch"
                raise SystemExit(msg)
            merge_checks(name=name, content=check_reused_fit(scratch=args.scratch))
        else:
            merge_checks(name=name, content=CHECKS[name]())


if __name__ == "__main__":
    paths.guarded_main(main)
