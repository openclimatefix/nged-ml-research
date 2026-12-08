"""Experiment 760: the development report (CPU).

Reads `scores/dev/` (the development rows only) and the checks files, prints `logs/report.txt`, and
writes `scores/verdict.json`: the four counted contrasts with their z and t intervals, the rules
and the verdict, and the stop rules. **Every number of the write-up comes from this print.** The
report cannot read the sealed block: it reads only `scores/dev/`, which the development scorer
fills from folds 2024-11 to 2026-06 and valid times before 2026-07-01.

Usage: python e00760_report.py [--smoke]
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00760_common as mine
import e00760_stats as stats
import numpy as np
import polars as pl

SERIES: Final[tuple[int, int]] = (k740.SERIES_28, k740.SERIES_27)
NAMES: Final[dict[int, str]] = {
    k740.SERIES_28: "series 28 (Bicker Fen)",
    k740.SERIES_27: "series 27 (Walpole)",
}
WINTER: Final[tuple[str, ...]] = ("11", "12", "01", "02")
SUMMER: Final[tuple[str, ...]] = ("05", "06", "07", "08")
BANDS: Final[dict[str, tuple[int, int]]] = {"days 0-5": (0, 5), "days 6-13": (6, 13)}
MODELS: Final[tuple[str, ...]] = (*mine.ARMS, "climatology", "manual_heuristic")
CONTRASTS: Final[dict[str, tuple[str, str, int, str]]] = {
    "C1": ("RL", "R", k740.SERIES_28, "paired"),
    "C2": ("RG", "R", k740.SERIES_28, "independent"),
    "C3": ("RG", "R", k740.SERIES_27, "independent"),
    "C4": ("RZ", "R", k740.SERIES_28, "independent"),
}
UNCOUNTED: Final[dict[str, tuple[str, str, int, str]]] = {
    "RL_s27": ("RL", "R", k740.SERIES_27, "paired"),
    "RZ_s27": ("RZ", "R", k740.SERIES_27, "independent"),
}


def dev_dir() -> Path:
    """Return the development scores folder under the run's root."""
    return mine.experiment_root() / "scores" / "dev"


def read_folder(*, name: str, months: list[str], suffix: str = "") -> pl.DataFrame:
    """Return the concatenated per-fold tables of a sub-folder of `scores/dev/`."""
    paths = [dev_dir() / name / f"{m}{suffix}.parquet" for m in months]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        msg = f"{len(missing)} score files are missing, first {missing[:2]}"
        raise FileNotFoundError(msg)
    return pl.concat([pl.read_parquet(p) for p in paths], how="diagonal")


def arm_blocks(
    *, sums: pl.DataFrame, series: int, arm: str, months: list[str], seeds: list[int],
    bands: tuple[int, int] | None = None, value: str = "crps_sum",
) -> stats.ArmBlocks:  # fmt: skip
    """Return one arm's block sums of a series over `months`, optionally for a band of lead days.

    Args:
        sums: The `blocks` tables of all folds.
        series: The series id.
        arm: The arm.
        months: The origin months (blocks) to include, sorted.
        seeds: The seeds, in the order of the leave-one-out and single-seed rows.
        bands: The first and last lead day to include (inclusive), or None for every lead.
        value: `crps_sum` or `mae_sum`.

    Returns:
        The arm's block sums, with the leave-one-out and single-seed sums, as `ArmBlocks`.
    """
    part = sums.filter(pl.col("time_series_id") == series, pl.col("arm") == arm)
    if bands is not None:
        part = part.filter(pl.col("lead_day").is_between(*bands))
    per = part.group_by("month", "variant").agg(pl.col(value).sum(), pl.col("n").sum())

    def column(variant: str, field: str) -> np.ndarray:
        got = per.filter(pl.col("variant") == variant).sort("month")
        lookup = dict(zip(got["month"].to_list(), got[field].to_list(), strict=True))
        return np.array([lookup[m] for m in months], dtype=np.float64)

    return stats.ArmBlocks(
        months=list(months), counts=column("avg", "n"), full=column("avg", value),
        leave_out=np.stack([column(f"loo_{s}", value) for s in seeds]),
        single=np.stack([column(f"seed_{s}", value) for s in seeds]), seeds=list(seeds),
    )  # fmt: skip


def contrasts_of(
    *,
    sums: pl.DataFrame,
    months: list[str],
    seeds: list[int],
    table: dict,
    bands: tuple[int, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the contrasts of `table` over `months` (and optionally one band of lead days)."""
    out = {}
    for name, (a, b, series, kind) in table.items():
        first = arm_blocks(sums=sums, series=series, arm=a, months=months, seeds=seeds, bands=bands)
        second = arm_blocks(
            sums=sums, series=series, arm=b, months=months, seeds=seeds, bands=bands
        )
        out[name] = stats.contrast(a=first, b=second, seed_variance=kind)
    return out


def model_means(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return per series and model: rows, CRPS, MAE, error, coverage, tails, and smoothness."""
    return (
        rows.filter(pl.col("model") != "observed")
        .group_by("time_series_id", "model")
        .agg(
            n=pl.len(), crps=pl.col("crps13").mean(), mae=pl.col("abs_err").mean(),
            error=pl.col("err").mean(), below_q50=pl.col("below_q50").mean() * 100,
            in90=pl.col("in90").mean() * 100, below_q01=pl.col("below_q01").mean() * 100,
            below_q05=pl.col("below_q05").mean() * 100, above_q95=pl.col("above_q95").mean() * 100,
            above_q99=pl.col("above_q99").mean() * 100, pinball_q01=pl.col("pinball_q01").mean(),
            pinball_q99=pl.col("pinball_q99").mean(), d2=pl.col("d2").mean(),
            median_minus_mean=pl.col("mm_stored").mean(),
        )
        .sort("time_series_id", "model")
    )  # fmt: skip


def per_fold_crps(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the mean CRPS per series, model, and fold."""
    return (
        rows.filter(pl.col("model") != "observed")
        .group_by("time_series_id", "model", "month")
        .agg(crps=pl.col("crps13").mean(), n=pl.len())
        .sort("time_series_id", "model", "month")
    )


def read_checks(*, pattern: str) -> dict[str, Any]:
    """Return every JSON file of `checks/` that matches `pattern`, keyed by file name."""
    folder = mine.experiment_root() / "checks"
    return {p.name: json.loads(p.read_text()) for p in sorted(folder.glob(pattern))}


def arm_check_summary() -> tuple[dict[str, Any], list[str]]:
    """Return the CAMS finite shares of arm R and the RZ scale check, read from the arms' checks.

    Arm R's finite share of the two raw CAMS columns is listed per stage and fold; any share below
    1 outside the ship fold would have stopped the fit. The RZ scale check is the equality of
    RZ's B1 scale with arm R's.
    """
    lines = ["", "12. Finite share of raw CAMS values in arm R, and RZ's B1 scale"]
    shares: dict[str, float] = {}
    rz: dict[str, bool] = {}
    for path in sorted(mine.experiment_root().glob("arm_*/checks/*.json")):
        body = json.loads(path.read_text())
        if path.parts[-3] == "arm_R":
            for stage, by in body.get("cams_finite_values_by_stage_and_fold", {}).items():
                for month, t in by.items():
                    key = f"{stage} {month}"
                    shares[key] = t["finite"] / t["values"] if t["values"] else float("nan")
        if path.parts[-3] == "arm_RZ":
            rz.update(body.get("rz_b1_scale_equals_arm_r", {}))
    below = {k: v for k, v in shares.items() if v < 1}
    lines.append(f"  arm R: {len(shares)} stage-fold cells, {len(below)} below 1: {below}")
    lines.append(f"  RZ B1 scale equals arm R's in {sum(rz.values())} of {len(rz)} folds")
    return {"arm_r_cams_finite_share_below_1": below, "rz_scale_equal": rz}, lines


def without_blocks(*, c: dict[str, Any]) -> dict[str, Any]:
    """Return a contrast without its per-block list (kept in the record's own `per_block` key)."""
    return {f: v for f, v in c.items() if f != "per_block"}


def num(value: float | None, spec: str, *, width: int = 0) -> str:
    """Return `value` formatted with `spec`, or `n/a` when it is absent (null or NaN).

    The column `median_minus_mean` is null for the climatology and the manual heuristic, which
    store no mean forecast; that absence is genuine.
    """
    if value is None or math.isnan(value):
        return "n/a".rjust(width)
    return format(value, spec).rjust(width)


def fmt(c: dict[str, Any]) -> str:
    """Return a contrast as `point [lower, upper] (t: [lower, upper])` in points of capacity."""
    return (
        f"{c['point']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}] "
        f"(t: [{c['t_lower']:+.3f}, {c['t_upper']:+.3f}], {c['n_blocks']} blocks)"
    )


def build(*, smoke: bool) -> tuple[dict[str, Any], list[str]]:  # noqa: PLR0915
    """Return the verdict record and the printed report lines."""
    months = [mine.SMOKE_MONTH] if smoke else list(mine.DEV_FOLDS)
    seeds = list(mine.SMOKE_SEEDS if smoke else mine.SEEDS)
    suffix = "_val" if smoke else ""  # the smoke scorer writes validation-row tables
    sums = read_folder(name="blocks", months=months, suffix=suffix)
    rows = read_folder(name="rows", months=months, suffix=suffix)
    lines: list[str] = ["EXPERIMENT 760: DEVELOPMENT REPORT (development rows only)", ""]
    means = model_means(rows=rows)
    lines.append(
        "1. Absolute scores, development rows (CRPS and MAE of the median in points of capacity)"
    )
    for s in SERIES:
        lines.append(f"  {NAMES[s]}")
        lines += [
            f"    {r['model']:17s} rows {r['n']:7d}  CRPS {num(r['crps'], '.3f', width=7)}  "
            f"MAE {num(r['mae'], '.3f', width=7)}  error {num(r['error'], '+.3f', width=7)}  "
            f"below q50 {num(r['below_q50'], '.1f', width=5)}%  "
            f"in 90% {num(r['in90'], '.1f', width=5)}%  "
            f"q01 {num(r['below_q01'], '.1f', width=4)}%  "
            f"q99 {num(r['above_q99'], '.1f', width=4)}%  "
            f"second diff {num(r['d2'], '.3f', width=6)}  "
            f"median-mean {num(r['median_minus_mean'], '+.3f', width=7)}"
            for r in means.filter(pl.col("time_series_id") == s).iter_rows(named=True)
        ]
    counted = contrasts_of(sums=sums, months=months, seeds=seeds, table=CONTRASTS)
    other = contrasts_of(sums=sums, months=months, seeds=seeds, table=UNCOUNTED)
    lines += [
        "",
        "2. Counted contrasts (arm minus arm R, points of capacity; z = 2.4977, t in brackets)",
    ]
    for name, c in counted.items():
        a, b, series, kind = CONTRASTS[name]
        lines.append(
            f"  {name} = {a} minus {b} at {NAMES[series]} ({kind} seeds): {fmt(c)}; "
            f"seed variance {c['variance_seed']:.2e}, "
            f"bootstrap variance {c['variance_bootstrap']:.2e}"
        )
    lines += ["", "3. Uncounted readings"]
    for name, c in other.items():
        lines.append(f"  {name}: {fmt(c)}")
    winter = [m for m in months if m.split("-")[1] in WINTER]
    summer = [m for m in months if m.split("-")[1] in SUMMER]
    season = {}
    for label, group in (("winter (Nov-Feb)", winter), ("summer (May-Aug)", summer)):
        if len(group) > 1:
            season[label] = contrasts_of(
                sums=sums, months=group, seeds=seeds, table={"C1": CONTRASTS["C1"]}
            )["C1"]
            lines.append(f"  C1 in {label}: {fmt(season[label])}")
    bands = {}
    for label, band in BANDS.items():
        bands[label] = contrasts_of(
            sums=sums, months=months, seeds=seeds, table={"C1": CONTRASTS["C1"]}, bands=band
        )["C1"]
        lines.append(f"  C1 at {label}: {fmt(bands[label])}")
    per_fold = ", ".join(
        f"{m} {v:+.2f}" for m, v in zip(months, counted["C1"]["per_block"], strict=True)
    )
    lines.append(f"  per-fold C1 (RL minus R at series 28): {per_fold}")
    fold = per_fold_crps(rows=rows)
    r_fold = {
        s: dict(zip(g["month"].to_list(), g["crps"].to_list(), strict=True))
        for s in SERIES
        for g in [fold.filter(pl.col("time_series_id") == s, pl.col("model") == "R")]
    }
    audits = {}
    for arm in (*mine.ARMS[1:], "climatology", "manual_heuristic"):
        for s in SERIES:
            g = fold.filter(pl.col("time_series_id") == s, pl.col("model") == arm)
            audits[f"{arm} {s}"] = stats.audit_folds(
                arm_fold=dict(zip(g["month"].to_list(), g["crps"].to_list(), strict=True)),
                r_fold=r_fold[s],
            )
    lines += ["", "4. Audit triggers (an arm more than 2 points worse than arm R on one fold)"]
    lines += [f"  {k}: {v}" for k, v in audits.items() if v] or ["  none"]
    arm_crps = {
        arm: {
            str(r["time_series_id"]): r["crps"]
            for r in means.filter(pl.col("model") == arm).iter_rows(named=True)
        }
        for arm in MODELS
    }
    stops = {
        arm: stats.climatology_stop(
            arm_dev_crps=arm_crps[arm], clim_dev_crps=arm_crps["climatology"]
        )
        for arm in mine.ARMS
    }
    lines += [
        "",
        "5. Climatology rule (an arm worse than the climatology over all development rows)",
    ]
    lines += [f"  {arm}: worse at series {v}" for arm, v in stops.items() if v] or [
        "  no arm is worse"
    ]
    verdict = "stopped" if any(stops.values()) else stats.verdict(c1=counted["C1"])
    rules = {
        "verdict": verdict,
        "rl_ship_before_sealed": stats.rl_ship(
            c1=counted["C1"], rl27_point=other["RL_s27"]["point"], sealed28_point=None
        ),
        "rg": stats.rg_rule(c2=counted["C2"], c3=counted["C3"]),
        "rz_non_inferior": stats.rz_rule(c4=counted["C4"]),
        "climatology_stop": any(stops.values()),
    }
    lines += ["", "6. Rules and verdict", "  " + json.dumps(rules)]
    checks = {
        "reproduction_gate": read_checks(pattern="reproduction_gate.json"),
        "fold_2026_04_against_750": read_checks(pattern="fold_2026_04_against_750.json"),
        "rl_against_751": read_checks(pattern="rl_against_751.json"),
        "hidden_gates": read_checks(pattern="hidden_gate_*.json"),
        "climatology_against_740": read_checks(pattern="climatology_against_740.json"),
    }
    lines += ["", "7. Gates"]
    for name, body in checks.items():
        if name == "hidden_gates":
            lines += [
                f"  {n}: passed {b.get('passed')}, "
                f"difference {b.get('largest_quantile_difference')}"
                for n, b in body.items()
            ]
        else:
            lines += [
                f"  {name}: "
                + ("; ".join(f"worst {b.get('worst', b)}" for b in body.values()) or "not run")
            ]
    meta = (
        json.loads((dev_dir() / "meta.json").read_text())
        if (dev_dir() / "meta.json").exists()
        else {}
    )
    dropped = (
        json.loads((dev_dir() / "dropped.json").read_text())
        if (dev_dir() / "dropped.json").exists()
        else {}
    )
    lines += ["", "8. Rows scored and readings dropped by the cleaning, per fold"]
    lines += [
        f"  {m}: {json.dumps(f.get('truth_means', {}))}, dropped {dropped.get(m)}"
        for m, f in meta.get("folds", {}).items()
    ]
    err = (
        rows.filter(pl.col("model") == "R", pl.col("time_series_id") == k740.SERIES_28)
        .group_by(valid_month=pl.col("valid_time").dt.strftime("%Y-%m"))
        .agg(error=pl.col("err").mean())
        .sort("valid_month")
    )  # fmt: skip
    lines += [
        "",
        "9. Arm R's mean error of the median at series 28 by valid month (PV_Live step in 2025-Q1)",
    ]
    lines += [f"  {r['valid_month']}: {num(r['error'], '+.3f')}" for r in err.iter_rows(named=True)]
    lines += ["", "10. Arm R's CRPS per fold, series 28 and 27"]
    for s in SERIES:
        lines.append(
            f"  {NAMES[s]}: " + ", ".join(f"{m} {num(v, '.2f')}" for m, v in r_fold[s].items())
        )
    log = mine.experiment_root() / "logs" / "phase_times.tsv"
    hours = mine.gpu_hours(log=log)
    lines += ["", f"11. GPU-process-hours so far: {hours:.2f} (stop line {mine.GPU_STOP_H})"]
    arm_checks, arm_lines = arm_check_summary()
    lines += arm_lines
    record = {
        "arm_checks": arm_checks,
        "months": months, "seeds": seeds, "z": stats.Z_COUNTED,
        "contrasts": {k: without_blocks(c=c) for k, c in counted.items()},
        "per_block": {k: c["per_block"] for k, c in counted.items()},
        "uncounted": {k: without_blocks(c=c) for k, c in other.items()},
        "season_c1": season, "band_c1": bands, "rules": rules, "audits": audits,
        "climatology_stop_cells": stops, "arm_crps": arm_crps, "gpu_hours": hours,
    }  # fmt: skip
    return record, lines


def main() -> None:
    """Print the report, write `logs/report.txt`, and write `scores/verdict.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    mine.require_marker(
        marker="code_review" if args.smoke else "fixed_code_review", script="e760/e00760_report.py"
    )
    record, lines = build(smoke=args.smoke)
    text = "\n".join(lines) + "\n"
    print(text)
    root = mine.experiment_root()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "report.txt").write_text(text)
    (root / "scores" / "verdict.json").write_text(
        json.dumps(record, indent=1, sort_keys=True, default=str)
    )
    if record["rules"]["climatology_stop"]:
        print(
            "STOP: an arm scores worse than the climatology over the development rows",
            file=sys.stderr,
        )
        if not args.smoke:  # one-epoch smoke networks can score worse than the climatology
            raise SystemExit(mine.GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
