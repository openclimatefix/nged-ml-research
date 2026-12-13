r"""Experiment 797's look-ahead assertions, input checks, known-answer control, and verdict test.

Parts (`--part`):

- **inputs.** Over every row of every farm: each row's ENS inputs come from its own 00 UTC run;
  `lead_hours` equals valid time minus run and lies in [12, 347.5]; the 11 columns equal experiment
  792's except `ghi_mean`, `pl_mean`, and `cell_mean`, which equal the formulas of
  `e00797_inputs.py`
  to 1e-9; rho reads only CAMS valid at least 2 days before the run and ENS runs before the run
  (recomputed here from the raw 792 tables, a second implementation, row by row for a sample of
  runs and for the whole table by comparing with `rho.parquet`); every training row of every refit
  has `time` before the refit minus 1 day and `init_time` before the refit; and the rho table has no
  gap by run and band and no daily step. One example per block goes to `checks.json`.
- **known-answer.** The E0C pipeline with rho forced to 1.0, refit 2025-09-01, seed 310, against
  experiment 795's stored E0 table: same row keys and a mean error within 0.10 points.
- **keys.** Every E0C table has the keys of experiment 795's E0 table.
- **verdict.** Each row of the verdict mapping on synthetic contrasts.
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_solar_inputs as old
import e00791_solar_fit as sf791
import e00795_common as p795
import e00795_inputs as cams
import e00797_common as paths
import e00797_solar_fit as fit797
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
BLOCK_FIRST_MONTH: Final[dict[str, datetime]] = {
    "D_year1": datetime(2025, 9, 1, tzinfo=UTC),
    "D_year2": datetime(2026, 9, 1, tzinfo=UTC),
    "K": datetime(2026, 11, 1, tzinfo=UTC),
}
TOLERANCE: Final[float] = 1e-9
LEAKAGE_WORDS: Final[tuple[str, ...]] = (
    "rho reads",
    "CAMS too recent",
    "late time",
    "late run",
    "reaches outside",
)
"""Words of the assertion messages that mean a row read data after its origin."""
SAMPLE_RUNS: Final[int] = 40


def scalar(frame: pl.DataFrame, expr: pl.Expr) -> Any:
    """Return one aggregate of `frame` as a plain Python value."""
    return frame.select(expr).item()


def merge_checks(*, name: str, content: dict[str, Any]) -> None:
    """Add one named section to `checks.json`, keeping the other sections."""
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    current = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    current[name] = content
    tmp = paths.CHECKS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2, default=str) + "\n")
    tmp.rename(paths.CHECKS_PATH)


def independent_rho(
    *, raw: dict[str, pl.DataFrame], cams_by_site: dict[str, pl.DataFrame], run: datetime
) -> pl.DataFrame:
    """Return rho and its window row count for one run and every band, by a plain row filter.

    Args:
        raw: Each farm's experiment 792 table.
        cams_by_site: Each farm's half-hourly CAMS table.
        run: The 00 UTC run.

    Returns:
        A table of `band`, `rho`, `rows`, plus asserts that every row read satisfies the rules.
    """
    first, last = paths.window_bounds(run=run)
    pieces = []
    for site, table in raw.items():
        rows = (
            table.filter(
                (pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
                & (pl.col("time") >= first)
                & (pl.col("time") <= last)
            )
            .join(cams_by_site[site], on="time", how="left", validate="m:1")
            .with_columns(paths.band_expr())
        )
        assert rows["ghi_15"].null_count() == 0, "a CAMS value in a rho window is null"
        assert scalar(rows, pl.col("init_time").max()) < run, "rho reads an ENS run at or after R"
        assert scalar(rows, pl.col("time").max()) <= run - timedelta(days=2), "CAMS too recent"
        pieces.append(rows.select("band", "ghi_15", "ghi_mean"))
    pooled = (
        pl.concat(pieces)
        .group_by("band")
        .agg(c=pl.col("ghi_15").sum(), e=pl.col("ghi_mean").sum(), rows=pl.len())
    )
    return pooled.with_columns(
        rho=pl.when((pl.col("rows") >= paths.RHO_MIN_ROWS) & (pl.col("e") > 0))
        .then((pl.col("c") / pl.col("e")).clip(*paths.RHO_CLIP))
        .otherwise(1.0)
    ).sort("band")


def check_rho_table() -> dict[str, Any]:
    """Check `rho.parquet` for gaps, daily steps, and agreement with a second implementation."""
    rho = pl.read_parquet(paths.RHO_PATH)
    sites = pv_sites()["site"].to_list()
    raw = {s: pl.read_parquet(p795.ens_input_path(site=s)) for s in sites}
    runs = rho["init_time"].unique().sort()
    per_run = rho.group_by("init_time").agg(n=pl.len(), bands=pl.col("band").n_unique())
    assert (per_run["n"] == paths.N_BANDS).all(), "a run lacks some rho band"
    assert (per_run["bands"] == paths.N_BANDS).all(), "a run has a duplicated rho band"
    assert rho["rho"].null_count() == 0, "rho has a null"
    span_days = (runs[-1] - runs[0]).days + 1
    assert span_days == len(runs), "a 00 UTC run is missing from the rho table"
    full = rho.filter(pl.col("rows") >= paths.RHO_MIN_ROWS)
    assert scalar(full, pl.col("last_valid").max()) <= paths.LAST_INIT - timedelta(days=2)
    window_ok = full.filter(
        (pl.col("last_valid") > pl.col("init_time") - timedelta(days=paths.RHO_LAG_DAYS))
        | (pl.col("first_valid") < pl.col("init_time") - timedelta(days=paths.RHO_WINDOW_DAYS))
    )
    assert window_ok.height == 0, "a rho window reaches outside 2 to 30 days before its run"
    day_step = (
        full.sort("band", "init_time")
        .with_columns(step=pl.col("rho").diff().over("band").abs())
        .filter(pl.col("step").is_not_null())
    )
    largest_step = float(day_step["step"].to_numpy().max())
    rng = np.random.default_rng(797)
    run_list = full["init_time"].unique().sort().to_list()
    chosen = [run_list[i] for i in rng.choice(len(run_list), SAMPLE_RUNS, replace=False)]
    cams_by_site = {s: cams.cams_half_hourly(site=s) for s in sites}
    worst = 0.0
    for run in chosen:
        mine = independent_rho(raw=raw, cams_by_site=cams_by_site, run=run)
        stored = rho.filter(pl.col("init_time") == run).sort("band")
        assert mine["rows"].to_list() == stored["rows"].to_list(), f"run {run}: row counts differ"
        worst = max(worst, float(np.abs(mine["rho"].to_numpy() - stored["rho"].to_numpy()).max()))
    assert worst < TOLERANCE, f"rho differs from the second implementation by {worst}"
    return {
        "run_bands": rho.height,
        "runs": len(runs),
        "run_bands_with_a_full_window": full.height,
        "runs_checked_against_a_second_implementation": SAMPLE_RUNS,
        "largest_difference_to_second_implementation": worst,
        "largest_day_to_day_step_of_rho": largest_step,
        "rho_min": float(full["rho"].to_numpy().min()),
        "rho_max": float(full["rho"].to_numpy().max()),
        "run_bands_at_the_clip": int(
            full.filter(
                (pl.col("rho") <= paths.RHO_CLIP[0] + 1e-12)
                | (pl.col("rho") >= paths.RHO_CLIP[1] - 1e-12)
            ).height
        ),
        "run_bands_with_under_200_rows": rho.height - full.height,
    }


def check_rows(*, site: str, rho: pl.DataFrame) -> dict[str, Any]:
    """Assert the run, lead, rho, and design-matrix rules for one farm; return counts."""
    raw = pl.read_parquet(p795.ens_input_path(site=site))
    mine = pl.read_parquet(paths.input_path(site=site))
    assert mine.height == raw.height, "the input table has a different row count"
    scored = mine.filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
    hours = (scored["time"] - scored["init_time"]).dt.total_minutes() / 60.0
    assert (scored["init_time"].dt.hour() == 0).all(), "a run is not a 00 UTC run"
    assert (scored["init_time"].dt.minute() == 0).all(), "a run is not on the hour"
    assert scalar(scored, pl.col("init_time").max()) <= paths.LAST_INIT, "a run is too late"
    assert float(np.abs(scored["lead_hours"].to_numpy() - hours.to_numpy()).max()) < 1e-6
    assert scalar(scored, pl.col("lead_hours").min()) >= paths.LEAD_RANGE[0], "a lead under 12 h"
    assert scalar(scored, pl.col("lead_hours").max()) <= paths.LEAD_RANGE[1], "a lead over 347.5 h"
    assert scored.select(pl.struct(KEYS).is_duplicated().any()).item() is False, "duplicate keys"
    assert sf791.columns_of(source="ens") == list(paths.COLUMNS), "the design is not the 11 inputs"
    joined = raw.join(
        mine.select(*KEYS, "rho", "rho_rows", *paths.REPLACED_COLUMNS),
        on=KEYS,
        how="left",
        validate="1:1",
        suffix="_new",
    ).with_columns(paths.band_expr())
    stored_rho = joined.join(
        rho.select("init_time", "band", rho_check="rho", rows_check="rows"),
        on=["init_time", "band"],
        how="left",
        validate="m:1",
    )
    assert np.array_equal(stored_rho["rho"].to_numpy(), stored_rho["rho_check"].to_numpy())
    assert np.array_equal(stored_rho["rho_rows"].to_numpy(), stored_rho["rows_check"].to_numpy())
    for column in paths.COLUMNS:
        if column in paths.REPLACED_COLUMNS:
            continue
        a = mine.sort(KEYS)[column].to_numpy()
        b = raw.sort(KEYS)[column].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), f"column {column} differs from 792's table"
    ghi = raw["ghi_mean"].to_numpy()
    rho_values = joined["rho"].to_numpy()
    power_old, cell_old = old.physics_lite(
        ghi=ghi, temp=raw["temp_mean"].to_numpy(), wind=raw["wind_mean"].to_numpy()
    )
    power_new, cell_new = old.physics_lite(
        ghi=rho_values * ghi, temp=raw["temp_mean"].to_numpy(), wind=raw["wind_mean"].to_numpy()
    )
    factor = np.where(
        power_old > 0, power_new / np.where(power_old > 0, power_old, 1.0), rho_values
    )
    worst = {
        "ghi_mean": float(np.abs(joined["ghi_mean_new"].to_numpy() - rho_values * ghi).max()),
        "pl_mean": float(
            np.abs(joined["pl_mean_new"].to_numpy() - raw["pl_mean"].to_numpy() * factor).max()
        ),
        "cell_mean": float(
            np.abs(
                joined["cell_mean_new"].to_numpy()
                - (raw["cell_mean"].to_numpy() + cell_new - cell_old)
            ).max()
        ),
    }
    assert max(worst.values()) <= TOLERANCE, f"a rescaled column differs from the formula: {worst}"
    examples = {}
    window = rho.select("init_time", "band", "first_valid", "last_valid", "rho")
    for block, first in BLOCK_FIRST_MONTH.items():
        row = (
            scored.filter(pl.col("init_time") >= first)
            .sort("init_time", "time")
            .with_columns(paths.band_expr())
            .row(0, named=True)
        )
        w = window.filter(
            (pl.col("init_time") == row["init_time"]) & (pl.col("band") == row["band"])
        ).row(0, named=True)
        assert w["last_valid"] <= row["init_time"] - timedelta(days=paths.RHO_LAG_DAYS)
        examples[block] = {
            "run": f"{row['init_time']}",
            "origin": f"{row['init_time'] + timedelta(hours=12)}",
            "valid_time": f"{row['time']}",
            "lead_hours": row["lead_hours"],
            "weather_from_run": f"{row['init_time']}",
            "band": row["band"],
            "rho": w["rho"],
            "first_cams_valid_in_rho_window": f"{w['first_valid']}",
            "last_cams_valid_in_rho_window": f"{w['last_valid']}",
        }
    return {
        "scored_rows": scored.height,
        "largest_difference_to_formula": worst,
        "examples": examples,
    }


def check_training_rows() -> dict[str, Any]:
    """Assert the training-row rules for every refit, using all farms."""
    sites = pv_sites()
    frame = fit797.load_rows(sites=sites["site"].to_list(), init_to=None, rho_one=False)
    rho = pl.read_parquet(paths.RHO_PATH)
    out: dict[str, Any] = {}
    for refit in paths.REFITS:
        train, target, _cap, last_train = sf791.split_rows(frame=frame, refit=refit, sites=sites)
        cutoff = refit - timedelta(days=p795.REFIT_GAP_DAYS)
        assert scalar(train, pl.col("time").max()) < cutoff, f"refit {refit:%Y-%m-%d}: late time"
        assert scalar(train, pl.col("init_time").max()) < refit, f"refit {refit:%Y-%m-%d}: late run"
        runs = train.select("init_time").unique()
        read = rho.join(runs, on="init_time", how="inner").filter(pl.col("rows") > 0)
        assert scalar(read, pl.col("last_valid").max()) <= refit - timedelta(days=2), (
            f"refit {refit:%Y-%m-%d}: a training row's rho reads CAMS from the last 2 days"
        )
        out[f"{refit:%Y-%m-%d}"] = {
            "train_rows": train.height,
            "target_rows": target.height,
            "last_training_time": f"{last_train}",
            "last_training_run": f"{scalar(train, pl.col('init_time').max())}",
        }
    return out


def known_answer() -> dict[str, Any]:
    """Compare the rho = 1 fit with experiment 795's stored E0 fit (2025-09-01, seed 310)."""
    mine = pl.read_parquet(
        paths.fit_path(
            refit=paths.KNOWN_ANSWER_REFIT,
            seed=paths.KNOWN_ANSWER_SEED,
            root=paths.KNOWN_ANSWER_DIR,
        )
    )
    stored = pl.read_parquet(
        paths.STORED_795_DIR
        / "fits"
        / "E0"
        / f"refit={paths.KNOWN_ANSWER_REFIT:%Y-%m-%d}_seed={paths.KNOWN_ANSWER_SEED}.parquet"
    )
    both = stored.select(*KEYS, "new_mw", q50_old="q50").join(
        mine.select(*KEYS, q50_new="q50"), on=KEYS, how="inner"
    )
    same_keys = both.height == stored.height == mine.height
    diff = (100.0 * (both["q50_new"] - both["q50_old"]) / both["new_mw"]).to_numpy()
    result = {
        "rows_795": stored.height,
        "rows_797": mine.height,
        "rows_matched": both.height,
        "same_keys": same_keys,
        "mean_error_difference_points": float(diff.mean()),
        "largest_row_difference_points": float(np.abs(diff).max()),
    }
    result["passed"] = same_keys and abs(result["mean_error_difference_points"]) <= (
        paths.KNOWN_ANSWER_LIMIT_POINTS
    )
    return result


def same_keys() -> dict[str, Any]:
    """Assert that every refit's E0C table (seed by seed) holds the keys of 795's E0 table."""
    out: dict[str, Any] = {}
    for refit in paths.REFITS:
        height = 0
        for seed in paths.SEEDS:
            path = paths.fit_path(refit=refit, seed=seed)
            if not path.exists():
                continue
            mine = pl.read_parquet(path, columns=KEYS).sort(KEYS)
            theirs = pl.read_parquet(
                paths.STORED_795_DIR
                / "fits"
                / "E0"
                / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet",
                columns=KEYS,
            ).sort(KEYS)
            assert mine.equals(theirs), f"refit {refit:%Y-%m-%d} seed {seed}: E0C keys differ"
            height = mine.height
        out[f"{refit:%Y-%m-%d}"] = height
    return out


def run_input_checks(*, sites: list[str]) -> None:
    """Run the rho-table, row, and training-row checks and write their sections."""
    merge_checks(name="rho_table", content=check_rho_table())
    rho = pl.read_parquet(paths.RHO_PATH)
    rows = {site: check_rows(site=site, rho=rho) for site in sites}
    merge_checks(
        name="look_ahead_rows",
        content={
            "examples_first_farm": next(iter(rows.values()))["examples"],
            "scored_rows_per_farm": {site: r["scored_rows"] for site, r in rows.items()},
            "largest_difference_to_formula": max(
                max(r["largest_difference_to_formula"].values()) for r in rows.values()
            ),
        },
    )
    merge_checks(name="training_rows", content=check_training_rows())


def main() -> None:
    """Run one part of the checks and write its section of `checks.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", choices=["inputs", "known-answer", "keys", "verdict"], required=True
    )
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    if args.part == "inputs":
        try:
            run_input_checks(sites=args.sites or pv_sites()["site"].to_list())
        except AssertionError as error:
            if any(word in f"{error}" for word in LEAKAGE_WORDS):
                merge_checks(name="leakage", content={"found": True, "message": f"{error}"})
            raise
    elif args.part == "known-answer":
        result = known_answer()
        merge_checks(name="known_answer", content=result)
        if not result["passed"]:
            msg = f"known-answer control failed: {result}"
            raise AssertionError(msg)
    elif args.part == "verdict":
        import e00797_score as score

        merge_checks(name="verdict_mapping", content=score.verdict_mapping())
    else:
        merge_checks(name="same_keys_e0c_e0", content=same_keys())
    print(json.dumps(json.loads(paths.CHECKS_PATH.read_text()), indent=1, default=str)[:4000])


if __name__ == "__main__":
    paths.guarded_main(main)
