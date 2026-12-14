r"""Controls and known-answer checks of experiment 806, recorded in `checks.json`.

- `--part parameters`: the parameter counts of every arm, by arithmetic and by counting.
- `--part synthetic`: a calibrator fed A2 offsets that are too narrow by a known factor of 2
  recovers the factor to 10%, and a calibrator fed already correct offsets stays within 5% of 1.
- `--part median`: with random weights, the candidate that keeps the median returns A2's median
  exactly.
- `--part verdict`: the registered verdict mapping on constructed cases, including the K demotion,
  the month cap, the order of verdicts, and rows a and b.
- `--part step`: the step statistics against an oracle (a constructed width series with a known
  step at a band edge, and invariance when every width is multiplied by 3).
- `--part look-ahead`: every fold's training, stopping, and test rows against explicit filters, no
  null or NaN inputs, the columns of the inputs, and the spread columns of a sample of rows
  against experiment 792's table.
- `--part folders --mode write|verify`: the SHA-256 of the contents of every file in experiment
  795's and 796's data folders, before the first phase and after the last.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, 796, and 806> \
        .venv/bin/python ml-experiments/00806-*/e00806_checks.py --part parameters
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

import e00745_common as p745
import e00792_common as p792
import e00806_calibrator as cal
import e00806_common as paths
import e00806_rows as rows_module
import e00806_score as score
import numpy as np
import polars as pl
import torch
from scipy.stats import norm
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        cal: ("fit", "predict", "adjust", "count_parameters", "Calibrator", "Fitted"),
        rows_module: ("calibration_rows", "split_fold", "feature_frame", "columns_for"),
        score: ("candidate_verdict", "decide", "step_statistics", "VERDICT_ORDER"),
        p792: ("input_path",),
    }
)

EXPECTED_PARAMETERS: Final[dict[str, int]] = {
    "Cmed": 2026,
    "Call": 2059,
    "CmedNM": 1962,
    "CallNM": 1995,
    "CmedNS": 1898,
    "CmedLate": 2026,
}
N_SYNTHETIC: Final[int] = 40_000
PROJECTED_TRAIN_ROWS: Final[float] = 1.1e6
PROJECTED_EPOCHS: Final[float] = 15.0
PROJECTED_BUILD_HOURS: Final[float] = 0.3
"""Assumed averages for the projection: training rows per fit, epochs per fit, build hours."""


def record(*, key: str, passed: bool, detail: dict[str, Any]) -> None:
    """Write one check's result into `checks.json`, keeping the other checks."""
    paths.CHECKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    checks = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    checks[key] = {"passed": bool(passed), **detail}
    paths.CHECKS_PATH.write_text(json.dumps(checks, indent=2, default=str))
    print(f"{key}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)


def check_parameters() -> None:
    """Count every arm's parameters by arithmetic and from a built network."""
    detail: dict[str, Any] = {}
    passed = True
    for name, spec in paths.ARMS.items():
        columns = rows_module.columns_for(use_month=spec.use_month, use_spread=spec.use_spread)
        by_formula = cal.count_parameters(n_inputs=len(columns), shift=spec.shift)
        built = sum(
            p.numel() for p in cal.Calibrator(n_inputs=len(columns), shift=spec.shift).parameters()
        )
        detail[name] = {"inputs": len(columns), "formula": by_formula, "built": built}
        passed &= by_formula == built == EXPECTED_PARAMETERS[name]
    passed &= len(rows_module.INPUT_COLUMNS) == 19
    record(key="parameter_counts", passed=passed, detail=detail)


def synthetic_arrays(
    *, rng: np.random.Generator, spread_matters: bool, n: int
) -> tuple[np.ndarray, ...]:
    """Return rows whose A2 offsets assume a spread of 0.04 and whose true spread follows an input.

    The input `ghi_sd` (uniform on 0 to 1) sets the true spread, 0.02 + 0.06 * ghi_sd, when
    `spread_matters`; otherwise the true spread is 0.04 and the A2 offsets are right.
    """
    mu = rng.uniform(0.25, 0.7, n)
    ghi = rng.uniform(0.0, 1.0, n)
    sd = 0.02 + 0.06 * ghi if spread_matters else np.full(n, 0.04)
    z = norm.ppf(np.array(paths.LEVELS))
    base = np.clip(mu[:, None] + 0.04 * z[None, :], 0.0, 1.0)
    y = np.clip(mu + sd * rng.standard_normal(n), 0.0, 1.0)
    columns = rows_module.INPUT_COLUMNS
    x = rng.standard_normal((n, len(columns)))
    x[:, 0] = mu
    for name in (q for q in paths.QUANTILES if q != "q50"):
        x[:, columns.index(f"off_{name}")] = base[:, paths.QUANTILES.index(name)] - mu
    x[:, columns.index("ghi_sd")] = ghi
    return x, base, y, sd


def scale_by_row(*, fitted: cal.Fitted, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Return each row's mean (q' - q50) / (q - q50) over the levels q01, q05, q95, and q99."""
    out, _, _ = cal.predict(fitted=fitted, x=x, base=base)
    median = base[:, paths.MEDIAN_INDEX : paths.MEDIAN_INDEX + 1]
    keep = [i for i in cal.OFFSET_POSITIONS if i in (0, 1, 9, 10)]
    return np.mean((out[:, keep] - median) / (base[:, keep] - median), axis=1)


KNOWN_ANSWER_SHARE: Final[float] = 0.10
"""The pre-registered tolerance of the synthetic known answer."""
NULL_SHARE: Final[float] = 0.05
"""The pre-registered tolerance of the synthetic null control."""


def check_synthetic() -> None:
    """Recover a factor that depends on a spread input, and stay at 1 where A2 is right."""
    rng = np.random.default_rng(806)
    for key, matters in (("synthetic_known_answer", True), ("synthetic_null", False)):
        x, base, y, sd = synthetic_arrays(rng=rng, spread_matters=matters, n=N_SYNTHETIC)
        cut = int(N_SYNTHETIC * 0.8)
        fitted = cal.fit(
            x_train=x[:cut],
            base_train=base[:cut],
            y_train=y[:cut],
            x_stop=x[cut:],
            base_stop=base[cut:],
            y_stop=y[cut:],
            shift=False,
            seed=1,
        )
        scale = scale_by_row(fitted=fitted, x=x[cut:], base=base[cut:])
        want = sd[cut:] / 0.04
        ghi = x[cut:, rows_module.INPUT_COLUMNS.index("ghi_sd")]
        low, high = ghi < 1 / 3, ghi > 2 / 3
        recovered = {"low": float(scale[low].mean()), "high": float(scale[high].mean())}
        target = {"low": float(want[low].mean()), "high": float(want[high].mean())}
        tolerance = KNOWN_ANSWER_SHARE if matters else NULL_SHARE
        passed = all(abs(recovered[k] - target[k]) <= tolerance * target[k] for k in recovered)
        record(
            key=key,
            passed=passed,
            detail={"target": target, "recovered": recovered, "tolerance_share": tolerance},
        )


def check_median() -> None:
    """With random weights, the median-keeping candidate returns A2's median exactly."""
    rng = np.random.default_rng(7)
    x, base, y, _ = synthetic_arrays(rng=rng, spread_matters=True, n=2_000)
    del y
    torch.manual_seed(3)
    model = cal.Calibrator(n_inputs=x.shape[1], shift=False)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    fitted = cal.Fitted(model=model.eval(), mean=x.mean(axis=0), std=x.std(axis=0))
    out, _, _ = cal.predict(fitted=fitted, x=x, base=base)
    gap = float(np.abs(out[:, paths.MEDIAN_INDEX] - base[:, paths.MEDIAN_INDEX]).max())
    record(key="median_control", passed=gap <= paths.EQUALITY_TOLERANCE, detail={"max_gap": gap})


def check_median_rows() -> None:
    """Restrict A2's full table to the scored rows in the median check, and reject any mismatch."""
    month = date(2025, 9, 1)
    refit = score.month_refit(month=month)
    stamp = datetime(2025, 9, 1, tzinfo=UTC)
    keys = {
        "time_series_id": [1] * 6,
        "init_time": [stamp] * 6,
        "time": [stamp + timedelta(minutes=30 * i) for i in range(6)],
    }
    a2 = pl.DataFrame({**keys, "q50": [float(i) for i in range(6)]})
    scored = pl.DataFrame({**keys, "month_start": [month] * 6}).head(4)
    good = a2.head(4)
    short = a2.head(3)
    foreign = pl.concat([a2.head(3), a2.tail(1).with_columns(pl.col("time") + timedelta(days=9))])

    def run(arm_table: pl.DataFrame) -> bool:
        tables = {
            arm: {refit: arm_table} for arm in ("Cmed", "CmedNM", "CmedNS", "CmedLate", "Cmed3")
        }
        source = score.e795.TableSet(tables={"A2": {refit: a2}, **tables})
        try:
            score.median_checks(source=source, months=[month], scored=scored)
        except AssertionError:
            return False
        return True

    outcome = {"good": run(good), "missing row": run(short), "row not in A2": run(foreign)}
    record(
        key="median_rows",
        passed=outcome == {"good": True, "missing row": False, "row not in A2": False},
        detail={"accepted": outcome},
    )


def interval(*, point: float, half: float) -> dict[str, Any]:
    """Return a contrast entry with a symmetric interval."""
    return {"point": point, "interval": [point - half, point + half]}


def synthetic_dev(
    *, h_point: float, h_half: float, bias: float, bias_low: float, month_gap: float, k_low: float
) -> dict[str, Any]:
    """Return a constructed `facts` dict for one candidate named `Cmed`."""
    arm = {
        "inside90": {"point": 90.0},
        "share_above_q99": {"point": 1.0},
    }
    entry = {
        "Y": interval(point=h_point, half=h_half),
        "D": interval(point=h_point, half=h_half),
        "K": {"point": 0.0, "interval": [k_low, k_low + 0.5]},
        "bias_gain_D": {"point": bias, "interval": [bias_low, bias + 1.0]},
        "month_ablation_Y": {"point": month_gap, "interval": [month_gap - 0.05, month_gap + 0.05]},
    }
    return {
        "H": {"Cmed": entry, "Call": entry},
        "arm_table": {"Cmed": {"Y": arm}, "Call": {"Y": arm}},
    }


def check_verdict() -> None:
    """Run the verdict mapping on constructed cases."""
    cases: list[tuple[str, dict[str, Any], bool, str]] = [
        (
            "supported",
            synthetic_dev(
                h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
            ),
            True,
            "supported",
        ),
        (
            "partly",
            synthetic_dev(
                h_point=0.0, h_half=0.15, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
            ),
            True,
            "partly supported",
        ),
        (
            "bias lost, gain",
            synthetic_dev(
                h_point=-0.2, h_half=0.05, bias=0.2, bias_low=-0.5, month_gap=0.0, k_low=-0.2
            ),
            True,
            "small gain",
        ),
        (
            "bias lost, no gain",
            synthetic_dev(
                h_point=0.0, h_half=0.05, bias=0.2, bias_low=-0.5, month_gap=0.0, k_low=-0.2
            ),
            True,
            "not supported",
        ),
        (
            "refuted",
            synthetic_dev(
                h_point=0.5, h_half=0.1, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
            ),
            True,
            "refuted",
        ),
        (
            "point above margin",
            synthetic_dev(
                h_point=0.12, h_half=0.3, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
            ),
            True,
            "not supported",
        ),
        (
            "K demotion",
            synthetic_dev(
                h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=0.2
            ),
            True,
            "partly supported",
        ),
        (
            "month cap up",
            synthetic_dev(
                h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=0.15, k_low=-0.2
            ),
            True,
            "partly supported",
        ),
        (
            "month cap down",
            synthetic_dev(
                h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=-0.15, k_low=-0.2
            ),
            True,
            "partly supported",
        ),
        (
            "step fails",
            synthetic_dev(
                h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
            ),
            False,
            "not supported",
        ),
    ]
    results: dict[str, Any] = {}
    passed = True
    for name, dev, steps_pass, expected in cases:
        confirm = {"H": {"Cmed": {"K": dev["H"]["Cmed"]["K"]}}}
        got = score.candidate_verdict(x="Cmed", dev=dev, confirm=confirm, steps_pass=steps_pass)
        results[name] = {"expected": expected, "got": got["verdict"]}
        passed &= got["verdict"] == expected
    good = synthetic_dev(
        h_point=-0.1, h_half=0.05, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2
    )
    bad = synthetic_dev(h_point=0.12, h_half=0.3, bias=3.7, bias_low=0.9, month_gap=0.0, k_low=-0.2)
    mixed = {
        "H": {"Cmed": bad["H"]["Cmed"], "Call": good["H"]["Call"]},
        "arm_table": good["arm_table"],
    }
    mixed["step"] = {"Cmed": {"passed": True}, "Call": {"passed": True}}
    best = score.decide(dev=mixed, confirm=None, controls_ok=True, invalid=False)
    results["best_of"] = {"expected": "Call", "got": best.get("best_arm")}
    passed &= best.get("best_arm") == "Call" and best["verdict"] == "supported"
    for flags, expected in (
        ({"controls_ok": False, "invalid": False}, "inconclusive"),
        ({"controls_ok": True, "invalid": True}, "invalid"),
    ):
        got = score.decide(dev=mixed, confirm=None, **flags)["verdict"]
        results[f"experiment_{expected}"] = {"expected": expected, "got": got}
        passed &= got == expected
    record(key="verdict_mapping", passed=passed, detail=results)


def step_frame(
    *, widths: list[float], step_at: int | None, scale: float
) -> tuple[pl.DataFrame, dict]:
    """Return rows and a table for one run whose width is `widths`, optionally stepped."""
    t0 = datetime(2026, 1, 1, tzinfo=paths.EXTRA_REFITS[0].tzinfo)
    n = len(widths)
    times = [t0 + timedelta(hours=12) + timedelta(minutes=30 * i) for i in range(n)]
    values = [
        w * scale * (1.5 if step_at is not None and i >= step_at else 1.0)
        for i, w in enumerate(widths)
    ]
    rows = pl.DataFrame(
        {
            "time_series_id": pl.Series([1] * n, dtype=pl.Int8),
            "init_time": [t0] * n,
            "time": times,
            "cap_mw": [10.0] * n,
            "lead_hours": [12.0 + 0.5 * i for i in range(n)],
            "month_start": [date(2026, 1, 1)] * n,
        }
    )
    table = rows.select(paths.KEYS).with_columns(
        q05=pl.Series([5.0 - v / 20.0 for v in values]),
        q95=pl.Series([5.0 + v / 20.0 for v in values]),
    )
    return rows, {paths.month_start(month=date(2026, 1, 1)): table}


def check_step() -> None:
    """Check the step statistics against an oracle and against a constant rescaling."""
    n = 80
    widths = [20.0 + 0.1 * i for i in range(n)]
    edge = round((36.0 - 12.0) / 0.5)
    rows, smooth = step_frame(widths=widths, step_at=None, scale=1.0)
    _, stepped = step_frame(widths=widths, step_at=edge, scale=1.0)
    _, scaled = step_frame(widths=widths, step_at=None, scale=3.0)
    months = (date(2026, 1, 1),)
    a = score.step_statistics(rows=rows, tables=smooth, months=months)
    b = score.step_statistics(rows=rows, tables=stepped, months=months)
    c = score.step_statistics(rows=rows, tables=scaled, months=months)
    detail = {
        "smooth_edge_ratio": a["edge_ratio"],
        "stepped_edge_ratio": b["edge_ratio"],
        "scaled_p99": c["p99_d"],
        "smooth_p99": a["p99_d"],
    }
    passed = (
        b["edge_ratio"] > 5.0 * a["edge_ratio"]
        and abs(c["p99_d"] - a["p99_d"]) <= 1e-9
        and abs(c["edge_ratio"] - a["edge_ratio"]) <= 1e-9
        and a["edge_pairs"] == 1
    )
    record(key="step_oracle", passed=passed, detail=detail)


def check_look_ahead(*, from_month: date, folds: list[date], sites: list[str]) -> None:
    """Rebuild every fold's rows with explicit filters and compare with `split_fold`."""
    refits = [
        r for r in rows_module.ALL_REFITS if r.date() >= from_month and r.date() <= max(folds)
    ]
    frame = rows_module.calibration_rows(refits=refits, sites=sites, seeds=list(paths.SEEDS_795))
    detail: dict[str, Any] = {"rows": frame.height, "folds": {}}
    passed = True
    features = rows_module.feature_frame(rows=frame)
    finite = bool(np.isfinite(features.to_numpy()).all())
    passed &= finite
    detail["inputs_finite"] = finite
    detail["input_columns"] = list(features.columns)
    passed &= tuple(features.columns) == rows_module.INPUT_COLUMNS
    detail["share_new_mw_above_stored_capacity"] = float(
        frame.select((pl.col("new_mw") > pl.col("cap_mw")).mean()).item()
    )
    sample = frame.sample(n=min(200, frame.height), seed=806)
    site_of = dict(
        zip(pv_sites()["time_series_id"].to_list(), pv_sites()["site"].to_list(), strict=True)
    )
    mismatches = 0
    for row in sample.iter_rows(named=True):
        table = pl.read_parquet(
            p792.input_path(site=site_of[row["time_series_id"]]),
            columns=[*paths.KEYS, *paths.SPREAD_COLUMNS],
        ).filter((pl.col("init_time") == row["init_time"]) & (pl.col("time") == row["time"]))
        mismatches += int(
            table.height != 1 or any(table[c].item() != row[c] for c in paths.SPREAD_COLUMNS)
        )
    detail["spread_sample_mismatches"] = mismatches
    passed &= mismatches == 0
    for fold in folds:
        refit = paths.month_start(month=fold)
        last_valid = refit - timedelta(days=paths.REFIT_GAP_DAYS)
        stop_start = last_valid - timedelta(days=paths.STOP_WINDOW_DAYS)
        train, stop, test = rows_module.split_fold(rows=frame, fold_month=fold, late_only=False)
        ok = (
            bool((train["month_start"] < fold).all())
            and bool((stop["month_start"] < fold).all())
            and bool((train["time"] < stop_start).all())
            and bool((stop["time"] >= stop_start).all())
            and bool((stop["time"] < last_valid).all())
            and bool((test["month_start"] == fold).all())
            and bool((test["init_time"] >= refit).all())
        )
        explicit = frame.filter((pl.col("init_time") < refit) & (pl.col("time") < last_valid))
        ok &= explicit.height == train.height + stop.height
        detail["folds"][f"{fold:%Y-%m}"] = {
            "train": train.height,
            "stop": stop.height,
            "test": test.height,
            "run_days_train": int(train["init_time"].n_unique()),
            "months_in_pool": int(explicit["month_start"].n_unique()),
            "passed": ok,
        }
        passed &= ok
    record(key="look_ahead", passed=passed, detail=detail)


def check_projection() -> None:
    """Project the calibrator phase's CPU hours from the smoke fits' seconds per row and epoch."""
    histories = [json.loads(p.read_text()) for p in sorted(paths.LOSS_DIR.glob("*/*.json"))]
    rate = sum(h["seconds"] for h in histories) / sum(
        h["n_train"] * h["epochs_run"] for h in histories
    )
    fits = sum(spec.seeds for spec in paths.ARMS.values()) * len(paths.FOLD_MONTHS)
    hours = rate * fits * PROJECTED_TRAIN_ROWS * PROJECTED_EPOCHS / 3600.0 + PROJECTED_BUILD_HOURS
    record(
        key="projection",
        passed=hours <= paths.CPU_HOURS_STOP,
        detail={
            "seconds_per_row_epoch": rate,
            "fits": fits,
            "projected_cpu_process_hours": hours,
            "assumed_train_rows_per_fit": PROJECTED_TRAIN_ROWS,
            "assumed_epochs": PROJECTED_EPOCHS,
            "assumed_build_hours": PROJECTED_BUILD_HOURS,
            "stop_line_hours": paths.CPU_HOURS_STOP,
        },
    )
    if hours > paths.CPU_HOURS_STOP:
        sys.exit(paths.BUDGET_EXIT_CODE)


def check_folders(*, mode: str) -> None:
    """Write or verify the content hashes of experiment 795's and 796's data folders."""
    now = {str(f): paths.folder_fingerprint(folder=f) for f in paths.EARLIER_FOLDERS}
    if mode == "write":
        paths.FINGERPRINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        paths.FINGERPRINT_PATH.write_text(json.dumps(now, indent=2))
        print(f"wrote {paths.FINGERPRINT_PATH}", flush=True)
        return
    before = json.loads(paths.FINGERPRINT_PATH.read_text())
    record(key="folders_unchanged", passed=before == now, detail={"before": before, "after": now})


def check_environment() -> None:
    """Record that the environment variables are clean in this process."""
    try:
        paths.assert_environment()
        record(key="environment", passed=True, detail={})
    except RuntimeError as error:
        record(key="environment", passed=False, detail={"error": str(error)})


def main() -> None:
    """Run one part of the checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=(
            "parameters",
            "synthetic",
            "median",
            "verdict",
            "step",
            "look-ahead",
            "folders",
            "all-cheap",
            "projection",
        ),
        required=True,
    )
    parser.add_argument("--mode", choices=("write", "verify"), default="verify")
    parser.add_argument("--from-month", default="2024-10")
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    paths.assert_environment()
    if args.part in ("parameters", "all-cheap"):
        check_parameters()
    if args.part in ("synthetic", "all-cheap"):
        check_synthetic()
    if args.part in ("median", "all-cheap"):
        check_median()
        check_median_rows()
    if args.part in ("verdict", "all-cheap"):
        check_verdict()
    if args.part in ("step", "all-cheap"):
        check_step()
    if args.part == "all-cheap":
        check_environment()
    if args.part == "look-ahead":
        folds = (
            [date.fromisoformat(f"{m}-01") for m in args.months]
            if args.months
            else list(paths.FOLD_MONTHS)
        )
        sites = args.sites or rows_module.all_sites()
        check_look_ahead(
            from_month=date.fromisoformat(f"{args.from_month}-01"), folds=folds, sites=sites
        )
        check_environment()
    if args.part == "projection":
        check_projection()
    if args.part == "folders":
        check_folders(mode=args.mode)


if __name__ == "__main__":
    paths.guarded_main(main)
