"""Experiment 787: compare the 2026-12 bundle with the 2026-10 bundle (read-only).

The two bundles share no fixture origin, so the old weights are run on the new bundle's raw
fixture rows: the old standardisers and knots standardise the rows, and the expected-weather
table is rebuilt from the new bundle's rows with the old standardisers.

Reports, as JSON on stdout and in `--out`:

- the day-ahead median difference between old and new weights, in percentage points of capacity;
- the median absolute error and the mean pinball loss against the cleaned readings, per
  series, for the old bundle (out of sample for these origins) and the new bundle (in sample);
- the median bias of the new bundle's median forecast, from the stored test-month predictions.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

HERE: Final = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("00740-*"))))
import reference_check as rc  # noqa: E402  # ty: ignore[import-not-found]

DATA: Final = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments"
NEW: Final = DATA / "00787-gsp-bundle-torch-2-15-refit-2026-12"
OLD: Final = next(DATA.glob("00740-*")) / "bundle" / "2026-10"
IN_SAMPLE_FROM: Final = pl.datetime(2026, 10, 1, 20, 30, time_zone="UTC")


def pinball(*, y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    """Return the mean pinball loss over rows and levels (q has one column per level)."""
    d = y[:, None] - q
    return float(np.mean(np.maximum(levels * d, (levels - 1.0) * d)))


def main() -> None:
    """Run the comparison and print the JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old, new = rc.load_bundle(OLD), rc.load_bundle(NEW / "bundle" / "2026-12")
    cap = {p["time_series_id"]: p["capacity_mw"] for p in new["primaries"]["primaries"]}
    old_cap = {p["time_series_id"]: p["capacity_mw"] for p in old["primaries"]["primaries"]}
    assert [p["time_series_id"] for p in old["primaries"]["primaries"]] == [
        p["time_series_id"] for p in new["primaries"]["primaries"]
    ]
    assert old["columns"] == new["columns"]
    # Old weights see the new bundle's expected-weather rows, standardised with the old scalings.
    table, _ = rc.expected_table(bundle={**old, "expected": new["expected"]})
    names = rc.level_names(config=new["config"])
    levels = np.asarray(new["config"]["quantile_levels"])
    observed = pl.read_parquet(NEW / "arm_R" / "inputs" / "observed.parquet").select(
        "time_series_id", "valid_time", "power"
    )
    shared = new["shared"]
    rows = []
    for folder in sorted((NEW / "bundle" / "2026-12" / "fixtures" / "gsp_lag").glob("origin=*")):
        frame = pl.read_parquet(folder / "input_matrix.parquet")
        native = pl.read_parquet(folder / "outputs_native.parquet")
        raw = frame.select([f"raw__{c['name']}" for c in new["columns"]])  # noqa: F841
        x = rc.rebuild_inputs(frame=frame, bundle=old)
        primary = frame["primary_index"].to_numpy()
        per_seed = [
            rc.native_fractions(
                raw=rc.forward(w=w, x=x, primary=primary, table=table, config=old["config"]),
                primary=primary,
                bundle=old,
            )
            for w in old["weights"].values()
        ]
        old_q = np.sort(np.mean(per_seed, axis=0), axis=1)
        new_q = native.select([f"mean_{n}" for n in names]).to_numpy()
        keys = native.select(
            "time_series_id",
            (
                pl.col("power_fcst_init_time")
                + pl.duration(hours=shared["contract_origin_offset_hours"])
            ).alias("contract_origin"),
            "valid_time",
        )
        for n, q in (("old", old_q), ("new", new_q)):
            keys = keys.with_columns(
                [pl.Series(f"{n}_{lv}", q[:, j]) for j, lv in enumerate(names)]
            )
        rows.append(keys)
    both = pl.concat(rows).join(observed, on=["time_series_id", "valid_time"], how="left")
    both = both.with_columns(
        (
            (pl.col("valid_time").dt.date() - pl.col("contract_origin").dt.date()).dt.total_days()
            == 1
        ).alias("day_ahead")
    )
    mid = names[names.index("q50")]
    result: dict = {
        "origins": both["contract_origin"].dt.date().unique().sort().cast(str).to_list()
    }
    for sid in sorted(cap):
        sub = both.filter(pl.col("time_series_id") == sid)
        day = sub.filter(pl.col("day_ahead"))
        diff = (day[f"new_{mid}"] - day[f"old_{mid}"]).to_numpy() * 100.0
        scored = sub.drop_nulls("power")
        y = scored["power"].to_numpy()
        out = {
            "capacity_mw": cap[sid],
            "old_capacity_mw": old_cap[sid],
            "day_ahead_rows": day.height,
            "median_difference_points_of_capacity": {
                "mean_abs": float(np.mean(np.abs(diff))),
                "mean_signed": float(np.mean(diff)),
                "max_abs": float(np.max(np.abs(diff))),
            },
            "scored_rows": scored.height,
        }
        for n in ("old", "new"):
            q = scored.select([f"{n}_{lv}" for lv in names]).to_numpy() * cap[sid]
            out[n] = {
                "median_abs_error_mw": float(np.mean(np.abs(y - q[:, names.index("q50")]))),
                "median_bias_mw": float(np.median(q[:, names.index("q50")] - y)),
                "mean_pinball_mw": pinball(y=y, q=q, levels=levels),
            }
        result[str(sid)] = out
    # New bundle only: the stored 13-level test-month predictions, every December origin.
    pred = pl.concat(
        pl.read_parquet(p)
        for p in sorted((NEW / "arm_R/work/gsp/seed_preds13/K_LG35_B1").glob("2026-12_s*.parquet"))
    )
    pred = pred.group_by("time_series_id", "power_fcst_init_time", "valid_time").agg(
        pl.col("q50").mean()
    )
    pred = pred.join(observed, on=["time_series_id", "valid_time"]).drop_nulls("power")
    result["stored_test_month"] = {}
    for sid in sorted(cap):
        p = pred.filter(pl.col("time_series_id") == sid)
        err = p["q50"].to_numpy() * cap[sid] - p["power"].to_numpy()
        result["stored_test_month"][str(sid)] = {
            "rows": p.height,
            "origins": p["power_fcst_init_time"].n_unique(),
            "median_bias_mw": float(np.median(err)),
            "median_abs_error_mw": float(np.mean(np.abs(err))),
        }
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
