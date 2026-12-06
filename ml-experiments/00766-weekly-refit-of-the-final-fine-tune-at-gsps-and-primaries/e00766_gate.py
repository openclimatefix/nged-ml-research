# ruff: noqa: E501
"""Experiment 766: the reproduction and hidden-power gates and the look-ahead scans (CPU).

The fits and read-outs of the gates run in `e00766_gsp.py` and `e00766_primary.py`. This script reads
their files and decides:

- `l5-gsp`, `l5-primary` (look-ahead rule L5, reproduction): the day-0 fit refitted under the weekly row
  build has the stored fit's row report exactly (rows, held-out rows, latest valid time, latest
  origin) and forecasts within 1e-3 of the stored forecast;
- `l4-gsp`, `l4-primary` (rule L4, hidden power): the fit at cut-off day 14 repeated with every cleaned
  reading from the cut-off minus 3 hours on missing forecasts the origins of days 14 to 20 within
  1e-5 of the real fit, or within 1e-3 when the determinism control (a second real fit) differs from
  the first by at least half as much;
- `scan-gsp`, `scan-primary` (rules L1, L2): every weekly fit log and every assembled forecast file
  of an arm is checked after the fits, and a placebo fit's row report must equal the day-0 report.

Each command writes `checks/<name>.json` with `passed`, and exits 4 if the gate failed. The fit
phases read those files before they start.

The reproduction and hidden-power commands need the `smoke_review` marker, and the scans need the
`fixed_code_review` marker, because the scans run after the fixed-code review.

Usage: python e00766_gate.py COMMAND [--arm {W|P}] [--smoke]
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00766_common as mine
import numpy as np
import polars as pl

COMMANDS: Final[tuple[str, ...]] = (
    "l5-gsp", "l4-gsp", "scan-gsp", "l5-primary", "l4-primary", "scan-primary", "status",
)  # fmt: skip
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
LEVELS13: Final[tuple[str, ...]] = (
    "q01", "q02", "q05", "q10", "q20", "q35", "q50", "q65", "q80", "q90", "q95", "q98", "q99",
)  # fmt: skip
"""The 13 delivery levels (`contracts.common.DELIVERY_QUANTILES`)."""
REPRO_TOL: Final[float] = 1e-3
HIDDEN_TOL: Final[float] = 1e-5
HIDDEN_LOOSE_TOL: Final[float] = 1e-3
ROW_REPORT: Final[tuple[str, ...]] = ("rows", "val_rows", "latest_valid", "latest_origin")
"""The fields of a fit log that the reproduction gate compares exactly."""
TAG: Final[str] = mine.GSP_TAG


def largest_difference(*, a: Path, b: Path) -> float:
    """Return the largest absolute 13-level difference between two forecast files on the keys of `a`.

    Args:
        a: The forecast file whose keys are compared.
        b: The forecast file that must hold every key of `a`.

    Returns:
        The largest absolute difference over the 13 delivery levels.

    Raises:
        GateFailedError: If a row of `a` has no twin in `b`.
    """
    first = pl.read_parquet(a).with_columns(pl.col("time_series_id").cast(pl.Int32))
    second = pl.read_parquet(b).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = first.join(second, on=KEYS, how="inner", suffix="_b", validate="1:1")
    if joined.height != first.height:
        msg = f"{a.name}: {first.height - joined.height} rows have no twin in {b}"
        raise mine.GateFailedError(msg)
    diffs = joined.select(*[(pl.col(q) - pl.col(f"{q}_b")).abs().max() for q in LEVELS13])
    return float(np.max(diffs.to_numpy()))


def hidden_decision(*, difference: float, repeat: float | None) -> dict[str, Any]:
    """Return the hidden-power gate's decision for one fold and seed.

    A difference up to `HIDDEN_TOL` passes. One between that and `HIDDEN_LOOSE_TOL` needs the
    determinism control and passes if it is at most twice the repeat run's difference. A larger
    difference fails.
    """
    if difference <= HIDDEN_TOL:
        return {"passed": True, "needs_determinism": False}
    if difference > HIDDEN_LOOSE_TOL:
        return {"passed": False, "needs_determinism": False}
    if repeat is None:
        return {"passed": False, "needs_determinism": True}
    return {"passed": bool(difference <= 2 * repeat), "needs_determinism": False}


def row_report_differences(*, gate: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of the row report that differ between a gate fit's log and the stored log."""
    return {
        f: {"gate": gate.get(f), "stored": stored.get(f)}
        for f in ROW_REPORT
        if gate.get(f) != stored.get(f)
    }


def write_check(*, name: str, body: dict[str, Any]) -> None:
    """Write `checks/<name>.json` and raise `GateFailedError` if the gate did not pass."""
    mine.atomic_json(obj=body, path=mine.experiment_root() / "checks" / f"{name}.json")
    print(json.dumps({k: v for k, v in body.items() if k != "details"}, default=str), flush=True)
    if not body["passed"]:
        msg = f"the gate {name} failed: {json.dumps(body.get('problems', body), default=str)[:600]}"
        raise mine.GateFailedError(msg)


# --- grid supply points -------------------------------------------------------------------------


def gsp_work(*, gate: str | None = None, arm: mine.ArmType = "W") -> Path:
    """Return the closure work folder of a grid supply point gate run or arm."""
    return mine.gsp_work_dir(arm=arm, gate=gate)


def l5_gsp() -> None:
    """Compare the day-0 refits of the reproduction gate with experiment 760's stored fits."""
    work = gsp_work(gate="l5")
    details = {}
    problems = []
    for month in mine.GSP_L5_FOLDS:
        for seed in mine.GSP_L5_SEEDS:
            log = json.loads((work / "logs" / TAG / f"{month}_d0_s{seed}.json").read_text())
            stored = json.loads(
                (mine.E760_CONTROL_WORK / "logs" / TAG / f"{month}_d0_s{seed}.json").read_text()
            )
            report = row_report_differences(gate=log, stored=stored)
            file = f"{month}_s{seed}.parquet"
            diff = largest_difference(
                a=work / "seed_preds13_weeks" / TAG / file,
                b=mine.E760_CONTROL_WORK / "seed_preds13" / TAG / file,
            )
            ok = not report and diff <= REPRO_TOL
            details[f"{month}_s{seed}"] = {
                "row_report_differences": report,
                "largest_difference": diff,
            }
            if not ok:
                problems.append(f"{month} s{seed}: report {report}, difference {diff:.2e}")
    write_check(
        name="gate_l5_gsp",
        body={
            "passed": not problems,
            "tolerance": REPRO_TOL,
            "problems": problems,
            "details": details,
        },
    )


def l4_gsp() -> None:
    """Compare the real and the hidden-power fits at cut-off day 14, with the determinism control."""
    month, seed = mine.L4_GSP_FOLD, mine.L4_GSP_SEED
    file = f"{month}_s{seed}.parquet"

    def path(name: str) -> Path:
        return gsp_work(gate=name) / "seed_preds13_weeks" / TAG / file

    real, hidden, repeat = path("l4_real"), path("l4_hidden"), path("l4_repeat")
    difference = largest_difference(a=hidden, b=real)
    rep = largest_difference(a=repeat, b=real) if repeat.exists() else None
    decision = hidden_decision(difference=difference, repeat=rep)
    write_check(
        name="gate_l4_gsp",
        body={
            **decision, "month": month, "seed": seed, "day": mine.L4_DAY,
            "largest_quantile_difference": difference, "repeat_difference": rep,
            "tolerance": HIDDEN_TOL, "loose_tolerance": HIDDEN_LOOSE_TOL,
            "problems": [] if decision["passed"] else [f"difference {difference:.2e}, repeat {rep}"],
        },
    )  # fmt: skip


def read_json_logs(*, folder: Path, month: str | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """Return every fit log under `folder`, optionally those of one month."""
    pattern = f"{month}_d*_s*.json" if month else "*_d*_s*.json"
    return [(p, json.loads(p.read_text())) for p in sorted(folder.glob(pattern))]


def scan_fit_logs(*, logs: list[tuple[Path, dict[str, Any]]], embargo_days: int, arm: str,
                  control_logs: dict[str, dict[str, Any]]) -> list[str]:  # fmt: skip
    """Return the look-ahead problems of every weekly fit log (rule L1), and the placebo's row check.

    Arm P must read exactly the rows of the day-0 fit: its row count and its newest valid time and
    origin must equal the stored day-0 log's.
    """
    problems = []
    for path, log in logs:
        if log.get("day", 0) == 0:
            continue
        cut = datetime.fromisoformat(log["fit_cut"])
        problems += [
            f"{path.name}: {p}"
            for p in mine.fit_log_problems(log=log, cut=cut, embargo_days=embargo_days)
        ]
        if arm == "P":
            stored = control_logs.get(f"{log['month']}_s{log['seed']}")
            if stored is None:
                problems.append(f"{path.name}: no day-0 log of the control")
            elif row_report_differences(gate=log, stored=stored):
                problems.append(f"{path.name}: the placebo's rows differ from the day-0 rows")
    return problems


def log_count_problems(
    *, logs: list[tuple[Path, dict[str, Any]]], months: tuple[str, ...], seeds: tuple[int, ...]
) -> list[str]:
    """Return a problem if the weekly fit logs are not one per seed per later cut-off of each month.

    The day-0 fit of each month is not a weekly refit, and the scan skips it, so it is not counted.
    """
    found = sum(1 for _, log in logs if log.get("day", 0) != 0)
    expected = sum(len(mine.weekly_cutoffs(month=m)) - 1 for m in months) * len(seeds)
    if found != expected:
        return [f"expected {expected} weekly fit logs (days 7 and later), found {found}"]
    return []


def scan_forecast_files(
    *, folder: Path, refit: str | None = None, months: tuple[str, ...] | None = None
) -> tuple[list[str], int]:
    """Return the L2 problems and the number of rows of every assembled forecast file in `folder`.

    With `refit`, only that refit's files (`<refit>_s<seed>.parquet`) are scanned. With `months`,
    only the files of those months are scanned.
    """
    problems = []
    n_rows = 0
    pattern = f"{refit}_s*.parquet" if refit else "*.parquet"
    for path in sorted(folder.glob(pattern)):
        month = path.name.split("_s")[0]
        if months is not None and month not in months:
            continue
        frame = pl.read_parquet(path, columns=["power_fcst_init_time", "fit_day"])
        n_rows += frame.height
        bad = mine.forecasting_fit_problems(
            month=month,
            origins=frame["power_fcst_init_time"].to_list(),
            fit_days=frame["fit_day"].to_list(),
        )
        problems += [f"{path.name}: {b}" for b in bad[:3]]
    return problems, n_rows


def scan_summaries(*, months: tuple[str, ...], summary_dir: Path) -> list[str]:
    """Return the L3 problems of the ENS summary files of every origin day of the months."""
    problems = []
    for month in months:
        start, stop = mine.month_start(month=month), mine.month_stop(month=month)
        day = start
        while day < stop:
            path = summary_dir / f"init={day:%Y-%m-%d}.parquet"
            if not path.exists():
                problems.append(f"{path.name} is missing")
            else:
                origins = pl.read_parquet(path, columns=["power_fcst_init_time"])[
                    "power_fcst_init_time"
                ].unique()
                bad = mine.summary_origin_problems(
                    run_date=day, origins=[o.replace(tzinfo=day.tzinfo) for o in origins.to_list()]
                )
                problems += [f"{path.name}: {b}" for b in bad]
            day += timedelta(days=1)
    return problems


def scan_gsp(*, arm: mine.ArmType, sealed: bool = False) -> None:
    """Scan one GSP arm's fit logs (L1), assembled forecasts (L2), and ENS summaries (L3).

    With `sealed`, the scan covers the sealed folds and writes `scan_gsp_<arm>_sealed`.
    """
    import e00760_common as m760  # ty: ignore[unresolved-import]

    folds = mine.GSP_SEALED_FOLDS if sealed else mine.GSP_DEV_FOLDS
    work = gsp_work(arm=arm)
    control_logs = {
        f"{m}_s{s}": json.loads(
            (mine.E760_CONTROL_WORK / "logs" / TAG / f"{m}_d0_s{s}.json").read_text()
        )
        for m in folds
        for s in range(10)
        if (mine.E760_CONTROL_WORK / "logs" / TAG / f"{m}_d0_s{s}.json").exists()
    }
    logs = [
        entry
        for month in folds
        for entry in read_json_logs(folder=work / "logs" / TAG, month=month)
    ]
    problems = scan_fit_logs(
        logs=logs, embargo_days=mine.GSP_EMBARGO_DAYS, arm=arm, control_logs=control_logs
    )
    l2, n_rows = scan_forecast_files(folder=work / "seed_preds13_weekly" / TAG, months=folds)
    l3 = scan_summaries(months=folds, summary_dir=m760.INPUTS / "ens_summary_nodes")
    problems += l2 + l3
    problems += log_count_problems(logs=logs, months=folds, seeds=mine.GSP_SEEDS)
    write_check(
        name=f"scan_gsp_{arm}{'_sealed' if sealed else ''}",
        body={
            "passed": not problems, "fit_logs": len(logs), "forecast_rows": n_rows,
            "problems": problems[:50], "n_problems": len(problems),
        },
    )  # fmt: skip


# --- Primaries ----------------------------------------------------------------------------------


def primary_run(*, arm: mine.ArmType, refit: str, gate: str | None = None) -> Path:
    """Return the `E00677_ROOT` of a Primary refit of an arm or of a gate run."""
    if gate is None:
        return mine.primary_root(arm=arm, refit=refit)
    return mine.experiment_root() / "primary" / "gate" / gate / refit


def primary_work(*, run: Path) -> Path:
    """Return the closure work folder of a Primary run (experiment 677's layout)."""
    return run / "arms" / mine.PRIMARY_ARM_NAME / "work"


def primary_control_log(*, refit: str, seed: int) -> dict[str, Any]:
    """Return the stored day-0 fit log of a Primary refit (754's arm C or 759's arm P0)."""
    base = (
        mine.E759_DATA / "arms" / "P0" if mine.PRIMARY_SOURCE[refit] == "759"
        else mine.E754_DATA / "arms" / "C"
    )  # fmt: skip
    name = f"{refit}_d0_s{seed}.json"
    for candidate in (
        base / "checks" / "logs" / name,
        primary_work(run=base) / "logs" / mine.PRIMARY_TAG / name,
    ):
        if candidate.exists() and '"epochs"' in candidate.read_text():
            return json.loads(candidate.read_text())
    msg = f"no stored day-0 fit log with a row report for {refit} s{seed} under {base}"
    raise mine.ControlMissingError(msg)


def l5_primary() -> None:
    """Compare the day-0 refit under the weekly row build with the stored fit at the Primary refit."""
    refit = mine.PRIMARY_L5_REFIT
    run = primary_run(arm="W", refit=refit, gate="l5")
    problems, details = [], {}
    for seed in mine.PRIMARY_L5_SEEDS:
        log = json.loads(
            (
                primary_work(run=run) / "logs" / mine.PRIMARY_TAG / f"{refit}_d0_s{seed}.json"
            ).read_text()
        )
        report = row_report_differences(
            gate=log, stored=primary_control_log(refit=refit, seed=seed)
        )
        file = f"{refit}_s{seed}.parquet"
        diff = largest_difference(
            a=mine.primary_readout_dir(arm="W", refit=refit, gate="l5") / file,
            b=mine.experiment_root() / "primary" / "control13" / file,
        )
        details[f"{refit}_s{seed}"] = {"row_report_differences": report, "largest_difference": diff}
        if report or diff > REPRO_TOL:
            problems.append(f"{refit} s{seed}: report {report}, difference {diff:.2e}")
    write_check(
        name="gate_l5_primary",
        body={
            "passed": not problems,
            "tolerance": REPRO_TOL,
            "problems": problems,
            "details": details,
        },
    )


def l4_primary() -> None:
    """Compare the real and the hidden-power Primary fits at cut-off day 14."""
    refit, seed = mine.L4_PRIMARY_REFIT, 0
    file = f"{refit}_s{seed}.parquet"

    def path(name: str) -> Path:
        return mine.primary_readout_dir(arm="W", refit=refit, gate=name) / file

    difference = largest_difference(a=path("l4_hidden"), b=path("l4_real"))
    repeat = path("l4_repeat")
    rep = largest_difference(a=repeat, b=path("l4_real")) if repeat.exists() else None
    decision = hidden_decision(difference=difference, repeat=rep)
    write_check(
        name="gate_l4_primary",
        body={
            **decision, "refit": refit, "seed": seed, "day": mine.L4_DAY,
            "largest_quantile_difference": difference, "repeat_difference": rep,
            "problems": [] if decision["passed"] else [f"difference {difference:.2e}, repeat {rep}"],
        },
    )  # fmt: skip


def scan_primary(*, arm: mine.ArmType, sealed: bool = False) -> None:
    """Scan one Primary arm's fit logs (L1) and forecast files (L2) over the development refits.

    With `sealed`, the scan covers the sealed refit and writes `scan_primary_<arm>_sealed`.
    """
    problems, n_logs, n_rows = [], 0, 0
    refits = mine.PRIMARY_SEALED_REFITS if sealed else mine.PRIMARY_DEV_REFITS
    for refit in refits:
        run = primary_run(arm=arm, refit=refit)
        control = (
            {f"{refit}_s{s}": primary_control_log(refit=refit, seed=s) for s in mine.PRIMARY_SEEDS}
            if arm == "P"
            else {}
        )
        logs = read_json_logs(folder=primary_work(run=run) / "logs" / mine.PRIMARY_TAG, month=refit)
        n_logs += len(logs)
        problems += log_count_problems(logs=logs, months=(refit,), seeds=mine.PRIMARY_SEEDS)
        problems += scan_fit_logs(
            logs=logs, embargo_days=mine.PRIMARY_EMBARGO_DAYS, arm=arm, control_logs=control
        )
        l2, rows = scan_forecast_files(
            folder=mine.primary_readout_dir(arm=arm, refit=refit), refit=refit
        )
        problems += l2
        n_rows += rows
    write_check(
        name=f"scan_primary_{arm}{'_sealed' if sealed else ''}",
        body={
            "passed": not problems, "fit_logs": n_logs, "forecast_rows": n_rows,
            "problems": problems[:50], "n_problems": len(problems),
        },
    )  # fmt: skip


def status() -> None:
    """Print which gate records exist and whether they passed."""
    folder = mine.experiment_root() / "checks"
    for name in ("gate_l5_gsp", "gate_l4_gsp", "gate_l5_primary", "gate_l4_primary",
                 "scan_gsp_W", "scan_gsp_P", "scan_primary_W", "scan_primary_P",
                 "scan_gsp_W_sealed", "scan_primary_W_sealed"):  # fmt: skip
        path = folder / f"{name}.json"
        state = (
            "missing"
            if not path.exists()
            else ("passed" if json.loads(path.read_text())["passed"] else "FAILED")
        )
        print(f"{name}: {state}")


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=("W", "P"), default="W")
    parser.add_argument("--sealed", action="store_true", help="scan the sealed block (arm W only)")
    args = parser.parse_args()
    if args.sealed and (not args.command.startswith("scan") or args.arm != "W"):
        parser.error("--sealed is for scan-gsp and scan-primary with arm W")
    marker = "fixed_code_review" if args.command.startswith("scan") else "smoke_review"
    mine.require_marker(marker=marker, script="e766/e00766_gate.py")
    actions = {
        "l5-gsp": l5_gsp, "l4-gsp": l4_gsp, "l5-primary": l5_primary, "l4-primary": l4_primary,
        "scan-gsp": lambda: scan_gsp(arm=args.arm, sealed=args.sealed),
        "scan-primary": lambda: scan_primary(arm=args.arm, sealed=args.sealed),
        "status": status,
    }  # fmt: skip
    raise SystemExit(
        mine.run_guarded(
            phase=f"e766 gate {args.command} {args.arm}", arm=args.arm, main=actions[args.command]
        )
    )


if __name__ == "__main__":
    main()
