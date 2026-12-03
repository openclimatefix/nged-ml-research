"""Experiment 740: the per-arm power grid, its equality tests, the flag check, and hashes (CPU).

Subcommands:

- `build`: writes arm R's power grid, `arm_R/inputs/observed.parquet`, which is experiment 607's
  `observed.parquet` with every power column of series 28 (`power` and the four `power_lag_*`
  columns) negated and every other row unchanged. Arm W reads experiment 607's file as stored, so
  nothing is written for arm W.
- `check`: the equality test (arm R's series 28 is the exact negation of experiment 607's grid and
  equals the rebuilt cleaned table on every key where `drop_reason` is null; series 27 is identical
  in both arms and in the rebuilt table), the D1 sign of each arm's file, and the flag check
  (experiment 398's flag file holds only `substation_zero` flags of zero power for series 27 and
  28, 855 at D1 and 1 at D6, so the flags do not depend on the sign) with the number of flagged
  half-hours per fold. Writes `checks/inputs.json`.
- `hashes --out FILE`: writes the SHA-256 of every read-only shared cache the arms read (the caches
  of experiments 633, 607, 564, and 398, and experiment 669's stored forecasts and `SHARED` files).
- `compare-hashes --before FILE`: recomputes the hashes and fails on any difference.

Usage: python e00740_inputs.py {build|check|hashes|compare-hashes} [--out PATH] [--before FILE]
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00740_common as mine
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

CLEANED_TABLE: Final[Path] = REPO_DATA_DIR / "NGED" / "cleaned_power_time_series.delta"
"""The power table rebuilt on 2026-12-03 with series 28's sign corrected."""
POWER_COLUMNS: Final[tuple[str, ...]] = (
    "power", "power_lag_24h", "power_lag_48h", "power_lag_168h", "power_lag_336h",
)  # fmt: skip
"""Every power-valued column of experiment 607's grid; all are negated for series 28 in arm R."""
EXPECTED_FLAGS: Final[dict[int, int]] = {mine.SERIES_28: 855, mine.SERIES_27: 1}
"""Experiment 398's flag counts for the two series, as the plan states them."""
FINE_TUNE_DAYS: Final[int] = 730
CUTOFF_AGE: Final[timedelta] = timedelta(hours=3.5)
HORIZON: Final[timedelta] = timedelta(days=14, hours=12)
"""The last valid time a fold scores lies before the last origin day plus 14.5 days."""


def shared_cache_files() -> list[Path]:
    """Return every read-only file whose hash must not change during the run."""
    e633 = next(ML_EXPERIMENTS_DATA_DIR.glob("00633-*"))
    e607 = next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work"
    e564 = ML_EXPERIMENTS_DATA_DIR / "00564-pooled-primary-bsp-gsp-m2-reduced" / "work"
    files = [
        *sorted((e633 / "inputs").rglob("*")),
        *sorted((e633 / "frames").rglob("*")),
        e607 / "observed.parquet",
        e607 / "era5_features.parquet",
        *[e564 / "raw" / "summary" / f"{site}.npz" for site in ("D1", "D6")],
        *[e564 / "raw_pretrain" / f"{site}.npz" for site in ("D1", "D6")],
        mine.E398_FLAGS,
        *sorted(mine.E669_SEED_PREDS.rglob("*")),
        *sorted(mine.E669_SHARED.rglob("*")),
    ]
    return [p for p in files if p.is_file()]


def file_hashes() -> dict[str, str]:
    """Return the SHA-256 of every shared cache file."""
    out = {}
    for path in shared_cache_files():
        with path.open("rb") as handle:
            out[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    return out


def negated_grid(*, observed: pl.DataFrame) -> pl.DataFrame:
    """Return experiment 607's grid with every power column of series 28 negated."""
    is_28 = pl.col("time_series_id") == mine.SERIES_28
    return observed.with_columns(
        *[
            pl.when(is_28).then(-pl.col(name)).otherwise(pl.col(name)).alias(name)
            for name in POWER_COLUMNS
        ]
    )


def build(*, smoke: bool) -> None:
    """Write arm R's power grid atomically."""
    target = mine.observed_path(arm="R")
    mine.gate_phase(marker="code_review", smoke=smoke, writes=target)
    observed = pl.read_parquet(mine.e607_observed())
    if tuple(c for c in observed.columns if c.startswith("power")) != POWER_COLUMNS:
        msg = f"experiment 607's grid has the power columns {observed.columns}"
        raise mine.IsolationError(msg)
    flipped = negated_grid(observed=observed)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    flipped.write_parquet(temporary)
    temporary.rename(target)
    print(f"wrote {target}: {flipped.height:,} rows, series 28 negated", flush=True)


def equality_report(*, w: pl.DataFrame, r: pl.DataFrame) -> dict[str, object]:
    """Compare arm R's grid with arm W's (experiment 607's) and with the rebuilt cleaned table."""
    if w.height != r.height or w.columns != r.columns:
        msg = "arm R's grid does not have arm W's rows and columns"
        raise mine.IsolationError(msg)
    keys = ["time_series_id", "valid_time"]
    joined = w.join(r, on=keys, how="inner", suffix="_r", validate="1:1")
    if joined.height != w.height:
        msg = "arm R's grid does not hold arm W's keys"
        raise mine.IsolationError(msg)
    report: dict[str, object] = {"rows": w.height}
    is_28 = pl.col("time_series_id") == mine.SERIES_28
    for name in POWER_COLUMNS:
        # `eq_missing` counts two nulls as equal, so a missing lag stays missing in both arms.
        negated = pl.col(f"{name}_r").eq_missing(-pl.col(name))
        same = pl.col(f"{name}_r").eq_missing(pl.col(name))
        n_bad_28 = joined.filter(is_28 & ~negated).height
        n_bad_other = joined.filter(~is_28 & ~same).height
        report[f"{name}_series28_not_negated"] = n_bad_28
        report[f"{name}_other_series_changed"] = n_bad_other
        if n_bad_28 or n_bad_other:
            msg = f"{name}: {n_bad_28} series-28 rows not negated, {n_bad_other} other rows changed"
            raise mine.IsolationError(msg)
    grid_end = w["valid_time"].max()
    rebuilt = (
        pl.scan_delta(str(CLEANED_TABLE))
        .filter(pl.col("time_series_id").is_in([mine.SERIES_27, mine.SERIES_28]))
        .filter(pl.col("time") <= grid_end)
        .collect()
    )
    for series in (mine.SERIES_28, mine.SERIES_27):
        clean = rebuilt.filter(
            (pl.col("time_series_id") == series) & pl.col("drop_reason").is_null()
        ).select(valid_time="time", rebuilt="power")
        mine_r = r.filter(pl.col("time_series_id") == series).select("valid_time", "power")
        paired = clean.join(mine_r, on="valid_time", how="left", validate="1:1")
        missing = int(paired["power"].is_null().sum())
        unequal = int((paired.drop_nulls()["power"] != paired.drop_nulls()["rebuilt"]).sum())
        extra = rebuilt.filter(pl.col("time_series_id") == series).join(
            r.filter(pl.col("time_series_id") == series).select(time="valid_time"),
            on="time",
            how="anti",
        )
        report[f"series{series}"] = {
            "null_drop_reason_keys": clean.height,
            "keys_absent_from_arm_R_grid": missing,
            "keys_unequal": unequal,
            "rebuilt_rows_absent_from_grid": extra.height,
            "rebuilt_rows_absent_from_grid_all_zero_and_flagged": bool(
                (extra["power"] == 0).all() and extra["drop_reason"].is_not_null().all()
            ),
            "arm_R_mean_mw": float(mine_r["power"].mean()),  # ty: ignore[invalid-argument-type]
            "arm_W_mean_mw": float(
                w.filter(pl.col("time_series_id") == series)["power"].mean()  # ty: ignore[invalid-argument-type]
            ),
        }
        if unequal or missing:
            msg = f"series {series}: {unequal} keys unequal and {missing} keys absent in arm R"
            raise mine.IsolationError(msg)
    d1 = report[f"series{mine.SERIES_28}"]
    assert isinstance(d1, dict)
    mine.assert_d1_sign(arm="R", d1_mean=d1["arm_R_mean_mw"], what="arm R power file")
    mine.assert_d1_sign(arm="W", d1_mean=d1["arm_W_mean_mw"], what="arm W power file")
    return report


def flag_report() -> dict[str, object]:
    """Check experiment 398's flags for the two series and count them per fold."""
    flags = pl.read_parquet(mine.E398_FLAGS).filter(
        pl.col("time_series_id").is_in([mine.SERIES_27, mine.SERIES_28])
    )
    reasons = sorted(flags["drop_reason"].unique().to_list())
    counts = {int(s): int(n) for s, n in flags.group_by("time_series_id").len().iter_rows()}
    if reasons != ["substation_zero"] or not (flags["power"] == 0).all():
        msg = f"the flags of series 27 and 28 are not all zero-power substation_zero: {reasons}"
        raise mine.IsolationError(msg)
    if counts != EXPECTED_FLAGS:
        msg = f"flag counts {counts} differ from the plan's {EXPECTED_FLAGS}"
        raise mine.IsolationError(msg)
    per_fold = []
    for month in mine.MONTHS:
        cut = datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
        stop = (cut + timedelta(days=32)).replace(day=1)
        for series in (mine.SERIES_28, mine.SERIES_27):
            own = flags.filter(pl.col("time_series_id") == series)["valid_time"]
            per_fold.append(
                {
                    "month": month,
                    "series": series,
                    "flagged_in_fine_tune_window": int(
                        (
                            (own > cut - timedelta(days=FINE_TUNE_DAYS)) & (own <= cut - CUTOFF_AGE)
                        ).sum()
                    ),
                    "flagged_in_scored_window": int(
                        ((own >= cut) & (own < stop - timedelta(days=1) + HORIZON)).sum()
                    ),
                }
            )
    return {"drop_reasons": reasons, "counts": counts, "per_fold": per_fold}


def check(*, out: Path, smoke: bool) -> None:
    """Run the equality test and the flag check, and write `inputs.json`."""
    mine.gate_phase(marker="code_review", smoke=smoke, writes=out)
    w = pl.read_parquet(mine.e607_observed())
    r = pl.read_parquet(mine.observed_path(arm="R"))
    report = {
        "equality": equality_report(w=w, r=r),
        "flags": flag_report(),
        "arm_R_file": str(mine.observed_path(arm="R")),
        "arm_W_file": str(mine.e607_observed()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)


def write_hashes(*, out: Path) -> None:
    """Write the shared caches' hashes to `out`."""
    if mine.under_data_dir(path=out):
        mine.require_marker(marker="code_review")
    hashes = file_hashes()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hashes, indent=1))
    print(f"hashed {len(hashes)} shared cache files into {out}", flush=True)


def compare_hashes(*, before: Path) -> None:
    """Fail if any shared cache file changed, appeared, or vanished since `before`."""
    old: dict[str, str] = json.loads(before.read_text())
    new = file_hashes()
    changed = sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))
    if changed:
        msg = f"{len(changed)} shared cache files changed: {changed[:10]}"
        raise mine.IsolationError(msg)
    print(f"all {len(new)} shared cache files are unchanged", flush=True)


def main() -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "check", "hashes", "compare-hashes"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--before", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        build(smoke=args.smoke)
    elif args.command == "check":
        check(out=args.out or mine.experiment_root() / "checks", smoke=args.smoke)
    elif args.command == "hashes":
        write_hashes(out=args.out or mine.experiment_root() / "checks" / "hashes_before.json")
    else:
        compare_hashes(
            before=args.before or mine.experiment_root() / "checks" / "hashes_before.json"
        )


if __name__ == "__main__":
    raise SystemExit(mine.run_guarded(phase="inputs", arm="-", main=main))
