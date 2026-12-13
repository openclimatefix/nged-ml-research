r"""Experiment 795's look-ahead assertions, the 15-minute CAMS checks, and the known-answer fits.

`--part inputs` (CPU, before any fit) asserts, over every row that any block scores:

- the run is a 00 UTC run from 2024-04-01 to 2026-11-27, the lead equals the valid time minus the
  run in hours and lies in [12, 347.5], and a key holds one row;
- the input rows that families E0, A2, and E0S forecast from are the 11 ENS columns of
  experiment 792's table for the row, byte for byte, and no analysis column is among them;
- every refit's training rows have a valid time before the refit minus one day and a run before the
  refit, and (for the analysis family) analysis weather on every training row.

It prints one example per block (private; it goes to `checks.json`) and checks the 15-minute CAMS
inputs: no irradiance where the sun is down, the shift between the half-hour stamp and the sun's
elevation that fits best, and `validation.json` of the CAMS extension.

`--part known-answer` (after the two control fits) compares the E0 and A2 control fits at
2025-09-01 and seed 300 with experiment 791's stored tables.

`--part keys` (after the fits) asserts that the stored tables of E0 and A2 hold the same keys.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, and 795> \
        .venv/bin/python ml-experiments/00795-*/e00795_checks.py --part inputs
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00791_solar_fit as sf791
import e00795_common as paths
import e00795_solar_fit as fit795
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        sf791: ("split_rows", "load_rows", "columns_of", "PREFIX", "design"),
        fit795: ("load_rows",),
        common: ("QUANTILES",),
    }
)

LEAD_RANGE: Final[tuple[float, float]] = (12.0, 347.5)
SHIFTS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)
KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
BLOCK_FIRST_MONTH: Final[dict[str, datetime]] = {
    "D_year1": datetime(2025, 9, 1, tzinfo=UTC),
    "D_year2": datetime(2026, 9, 1, tzinfo=UTC),
    "K": datetime(2026, 11, 1, tzinfo=UTC),
}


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


def check_rows(*, site: str) -> dict[str, Any]:
    """Assert the run, lead, key, and design-matrix rules for one farm; return counts."""
    raw = pl.read_parquet(paths.ens_input_path(site=site))
    frame = fit795.load_rows(sites=[site], init_to=None, analysis_dir=paths.ANALYSIS_DIR)
    scored = frame.filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
    hours = (scored["time"] - scored["init_time"]).dt.total_minutes() / 60.0
    assert (scored["init_time"].dt.hour() == 0).all(), "a run is not a 00 UTC run"
    assert (scored["init_time"].dt.minute() == 0).all(), "a run is not on the hour"
    assert scalar(scored, pl.col("init_time").min()) >= datetime(2024, 4, 1, tzinfo=UTC), "early"
    assert scalar(scored, pl.col("init_time").max()) <= paths.LAST_INIT, "a run is too late"
    assert float(np.abs(scored["lead_hours"].to_numpy() - hours.to_numpy()).max()) < 1e-6, (
        "lead_hours differs from time - run"
    )
    assert scalar(scored, pl.col("lead_hours").min()) >= LEAD_RANGE[0], "a lead is under 12 h"
    assert scalar(scored, pl.col("lead_hours").max()) <= LEAD_RANGE[1], "a lead is over 347.5 h"
    assert scored.select(pl.struct(KEYS).is_duplicated().any()).item() is False, "duplicate keys"
    columns = sf791.columns_of(source="ens")
    assert columns == list(paths.COLUMNS), "the ENS design columns are not the 11 inputs"
    assert not any(c.startswith(sf791.PREFIX) for c in columns), (
        "an analysis column is in the design"
    )
    joined = frame.select(KEYS + columns).join(
        raw.select(KEYS + list(paths.COLUMNS)), on=KEYS, how="left", validate="1:1", suffix="_raw"
    )
    worst = 0.0
    for column in paths.COLUMNS:
        a = joined[column].to_numpy()
        b = joined[f"{column}_raw"].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), f"column {column} differs from 792's table"
        worst = max(worst, float(np.nanmax(np.abs(a - b))) if len(a) else 0.0)
    examples = {}
    for block, first in BLOCK_FIRST_MONTH.items():
        row = (
            scored.filter(pl.col("init_time") >= first).sort("init_time", "time").row(0, named=True)
        )
        origin = row["init_time"] + timedelta(hours=12)
        examples[block] = {
            "run": f"{row['init_time']}",
            "origin": f"{origin}",
            "valid_time": f"{row['time']}",
            "lead_hours": row["lead_hours"],
            "weather_from_run": f"{row['init_time']}",
        }
    return {
        "scored_rows": scored.height,
        "largest_difference_to_792_table": worst,
        "examples": examples,
    }


def check_training_rows() -> dict[str, Any]:
    """Assert the training-row rules for every refit, using all farms."""
    sites = pv_sites()
    frame = fit795.load_rows(
        sites=sites["site"].to_list(), init_to=None, analysis_dir=paths.ANALYSIS_DIR
    )
    out: dict[str, Any] = {}
    for refit in paths.REFITS:
        train, target, _cap, last_train = sf791.split_rows(frame=frame, refit=refit, sites=sites)
        cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
        assert scalar(train, pl.col("time").max()) < cutoff, f"refit {refit:%Y-%m-%d}: late time"
        assert scalar(train, pl.col("init_time").max()) < refit, f"refit {refit:%Y-%m-%d}: late run"
        missing = sum(train.select(pl.col(sf791.columns_of(source="analysis")).null_count()).row(0))
        assert missing == 0, f"refit {refit:%Y-%m-%d}: {missing} training rows lack analysis inputs"
        out[f"{refit:%Y-%m-%d}"] = {
            "train_rows": train.height,
            "target_rows": target.height,
            "last_training_time": f"{last_train}",
            "last_training_run": f"{scalar(train, pl.col('init_time').max())}",
        }
    return out


def check_cams_alignment() -> dict[str, Any]:
    """Check that the rebuilt irradiance is zero below the horizon and aligned with the sun."""
    out: dict[str, Any] = {}
    for site in pv_sites()["site"].to_list():
        table = pl.read_parquet(paths.ANALYSIS_DIR / f"{site}.parquet")
        night = table.filter(pl.col("elevation_deg") < -3.0)
        twilight = table.filter(pl.col("elevation_deg").is_between(-3.0, -2.0))
        sun = np.maximum(np.sin(np.radians(table["elevation_deg"].to_numpy())), 0.0)
        ghi = table["ghi_mean"].to_numpy()
        corr = {shift: float(np.corrcoef(np.roll(sun, shift), ghi)[0, 1]) for shift in SHIFTS}
        best = max(corr, key=lambda k: corr[k])
        out[site] = {
            "night_rows_with_irradiance": int((night["ghi_mean"] > 0).sum()),
            "largest_irradiance_between_minus_3_and_minus_2_degrees": float(
                twilight["ghi_mean"].to_numpy().max()
            ),
            "best_shift_half_hours": best,
            "correlation_by_shift": corr,
        }
        assert out[site]["night_rows_with_irradiance"] == 0, f"farm {site}: night irradiance"
        assert best == 0, f"farm {site}: the best-fitting shift is {best} half-hours, not 0"
    validation = paths.REAL_DIR / "inputs" / "cams15_extension" / "validation.json"
    out["extension_validation_passed"] = json.loads(validation.read_text())["passed"]
    assert out["extension_validation_passed"], "the 15-minute CAMS extension failed validation"
    return out


def known_answer() -> dict[str, Any]:
    """Compare the control fits with experiment 791's stored tables (E0 and A2 at 2025-09-01)."""
    out: dict[str, Any] = {}
    for family, mine_root, name in (
        ("E0", paths.KNOWN_ANSWER_DIR / "E0", "E0"),
        ("A2", paths.KNOWN_ANSWER_DIR / "A2_hourly", "A2"),
    ):
        mine = pl.read_parquet(
            paths.fit_path(
                family=family,
                refit=paths.KNOWN_ANSWER_REFIT,
                seed=paths.KNOWN_ANSWER_SEED,
                root=mine_root,
            )
        )
        stored = pl.read_parquet(
            paths.DIR_791
            / "fits"
            / name
            / f"refit={paths.KNOWN_ANSWER_REFIT:%Y-%m-%d}_seed={paths.KNOWN_ANSWER_SEED}.parquet"
        )
        both = stored.select(*KEYS, "new_mw", q50_old="q50").join(
            mine.select(*KEYS, q50_new="q50"), on=KEYS, how="inner"
        )
        same_keys = both.height == stored.height == mine.height
        diff = (100.0 * (both["q50_new"] - both["q50_old"]) / both["new_mw"]).to_numpy()
        out[family] = {
            "rows_791": stored.height,
            "rows_matched": both.height,
            "same_keys": same_keys,
            "mean_error_difference_points": float(diff.mean()),
            "largest_row_difference_points": float(np.abs(diff).max()),
            "passed": same_keys and abs(float(diff.mean())) <= paths.KNOWN_ANSWER_LIMIT_POINTS,
        }
    return out


def same_keys() -> dict[str, Any]:
    """Assert that every refit's E0 and A2 tables (seed by seed) hold the same keys."""
    out: dict[str, Any] = {}
    for refit in paths.REFITS:
        for seed in paths.SEEDS:
            e0 = pl.read_parquet(
                paths.fit_path(family="E0", refit=refit, seed=seed), columns=KEYS
            ).sort(KEYS)
            a2 = pl.read_parquet(
                paths.fit_path(family="A2", refit=refit, seed=seed), columns=KEYS
            ).sort(KEYS)
            assert e0.equals(a2), f"refit {refit:%Y-%m-%d} seed {seed}: E0 and A2 keys differ"
        out[f"{refit:%Y-%m-%d}"] = e0.height
    return out


def verdict_mapping() -> dict[str, bool]:
    """Test each verdict row of the pre-fit decision of 2026-12-13 on synthetic contrasts."""
    import e00795_score as score

    def entry(point: float, half: float = 0.65) -> dict[str, Any]:
        return {"point": point, "interval": [point - half, point + half]}

    def dev(**kw: Any) -> dict[str, Any]:
        mae = kw.get("mae", 0.0)
        seed_mae = kw.get("seed_mae", 1.0)
        n_bad = kw.get("n_bad_seeds", 0)
        seeds = {str(i): {"bias": -1.0 if i < n_bad else 1.0, "mae": seed_mae} for i in range(10)}
        return {
            "seeds_finished": kw.get("seeds_finished", 10),
            "seeds_expected": 10,
            "stop_line_reached": kw.get("stop_line", False),
            "sparse_blocks": False,
            "D": {
                "A2_vs_E0": {
                    "bias": entry(kw.get("bias", 3.5), kw.get("bias_half", 2.28)),
                    "mae": entry(mae, kw.get("mae_half", 0.65)),
                },
                "A2_vs_E0B": {
                    "bias": entry(kw.get("control_bias", 0.5), 2.0),
                    "mae": entry(kw.get("control_mae", 0.0), kw.get("control_mae_half", 0.5)),
                },
            },
            "autumns": {
                "year1": {"bias_contrast": {"point": kw.get("year1", 3.0)}},
                "year2": {"bias_contrast": {"point": 3.0}},
            },
            "per_seed": seeds,
            "harm_guard": {"a": {"interval": [kw.get("harm_low", -1.0), 1.0]}},
        }

    def k(*, bias: float, mae: float, half: float = 1.0) -> dict[str, Any]:
        return {"K": {"A2_vs_E0": {"bias": entry(bias, half), "mae": entry(mae, half)}}}

    def verdict(confirm: dict[str, Any] | None = None, **kw: Any) -> str:
        return score.decide(dev=dev(**kw), confirm=confirm, checks_ok=True)["verdict"]

    out = {
        "mae_tie_supported": verdict(mae=0.0) == "supported",
        "mae_exactly_minus_0_20_supported": verdict(mae=-0.20, seed_mae=-0.20) == "supported",
        "mae_minus_0_21_blocks_supported": verdict(mae=-0.21) != "supported",
        "mae_bonus_reported": score.decide(dev=dev(mae=0.5), confirm=None, checks_ok=True)[
            "reasons"
        ]["mae_bonus_D"],
        "bias_point_under_bar_small_gain": verdict(bias=0.9, bias_half=0.5) == "small gain",
        "bias_no_gain_not_supported": verdict(bias=1.0, bias_half=2.28, mae=0.0) == "not supported",
        "mae_loss_refuted": verdict(mae=-1.0, mae_half=0.3) == "refuted",
        "control_mae_below_limit_blocks": verdict(control_mae=-0.21) == "partly supported",
        "control_mae_loss_blocks": verdict(control_mae=-0.10, control_mae_half=0.05)
        == "partly supported",
        "stop_line_before_all_seeds_inconclusive": verdict(stop_line=True, seeds_finished=8)
        == "inconclusive",
        "stop_line_with_all_seeds_supported": verdict(stop_line=True) == "supported",
        "control_bias_loss_blocks": verdict(control_bias=-3.0) == "partly supported",
        "seeds_below_80_percent_blocks": verdict(n_bad_seeds=3) == "partly supported",
        "seed_mae_below_limit_blocks": verdict(seed_mae=-0.5) == "partly supported",
        "negative_autumn_blocks": verdict(year1=-0.1) == "partly supported",
        "harm_guard_blocks": verdict(harm_low=0.1) == "partly supported",
        "k_ok_supported": verdict(confirm=k(bias=1.0, mae=-0.1)) == "supported",
        "k_mae_below_limit_blocks": verdict(confirm=k(bias=1.0, mae=-0.5)) == "partly supported",
        "k_loss_not_supported": verdict(confirm=k(bias=-3.0, mae=0.0, half=1.0), bias=3.5)
        == "not supported",
    }
    assert all(out.values()), f"verdict mapping test failed: {out}"
    return out


def main() -> None:
    """Run one part of the checks and write its section of `checks.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", choices=["inputs", "known-answer", "keys", "verdict"], required=True
    )
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    if args.part == "inputs":
        sites = args.sites or pv_sites()["site"].to_list()
        rows = {site: check_rows(site=site) for site in sites}
        merge_checks(
            name="look_ahead_rows",
            content={
                "examples_first_farm": next(iter(rows.values()))["examples"],
                "scored_rows_per_farm": {site: r["scored_rows"] for site, r in rows.items()},
                "largest_difference_to_792_table": max(
                    r["largest_difference_to_792_table"] for r in rows.values()
                ),
            },
        )
        merge_checks(name="training_rows", content=check_training_rows())
        merge_checks(name="cams_15_minute", content=check_cams_alignment())
    elif args.part == "known-answer":
        result = known_answer()
        merge_checks(name="known_answer", content=result)
        if not all(v["passed"] for v in result.values()):
            msg = f"known-answer control failed: {result}"
            raise AssertionError(msg)
    elif args.part == "verdict":
        merge_checks(name="verdict_mapping", content=verdict_mapping())
    else:
        merge_checks(name="same_keys_e0_a2", content=same_keys())
    print(json.dumps(json.loads(paths.CHECKS_PATH.read_text()), indent=1, default=str)[:4000])


if __name__ == "__main__":
    paths.guarded_main(main)
