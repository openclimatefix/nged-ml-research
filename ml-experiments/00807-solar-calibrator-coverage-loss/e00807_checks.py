r"""Controls and known-answer checks of experiment 807, recorded in `checks.json`.

- `--part parameters`: the parameter counts of every arm, by arithmetic and by counting
  (2,156 with 21 inputs, 2,252 with the three cloud inputs).
- `--part synthetic`: a calibrator fed A2 offsets that are too narrow by a known factor of 2
  recovers the factor to 10%, and a calibrator fed correct offsets stays within 5% of 1.
- `--part positive`: F1a with a coverage target of 0.85 gives in-sample coverage within 1 point of
  85%.
- `--part gradient`: the gradient of F1a through q05 is non-zero on a zero-clipped row.
- `--part median`: with random weights the calibrator returns A2's median exactly.
- `--part verdict`: the registered verdict mapping on constructed cases.
- `--part step`: the step statistics against an oracle.
- `--part a2`: the 11-level re-prediction of A2 against the stored tables, for all 26 refits.
- `--part look-ahead`: every fold's rows against explicit filters, the cloud inputs against
  experiment 792's tables, the permutation inside its split, and the low-sun row filter.
- `--part folders --mode write|verify`: the SHA-256 of every file in the data folders of experiments
  795, 796, and 806, before the first phase and after the last.
- `--part projection`: mid-run projection of the CPU hours against the stop line.

    PYTHONPATH=<folders of experiments 666, 742, 745, 788, 791, 792, 795, 796, and 807> \
        .venv/bin/python ml-experiments/00807-*/e00807_checks.py --part parameters
"""

import argparse
import csv
import json
import sys
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

import e00745_common as p745
import e00792_common as p792
import e00792_score as e792
import e00807_calibrator as cal
import e00807_common as paths
import e00807_rows as rows_module
import e00807_score as score
import numpy as np
import polars as pl
import torch
from scipy.stats import norm
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        cal: ("fit", "predict", "adjust", "count_parameters", "Calibrator", "Fitted", "loss_value"),
        rows_module: (
            "calibration_rows",
            "split_fold",
            "feature_frame",
            "columns_for",
            "permute_cloud",
            "tc_months",
        ),
        score: ("candidate_row", "decide", "step_statistics", "cloud_verdict", "select_rule"),
        p792: ("input_path",),
    }
)

N_SYNTHETIC: Final[int] = 40_000
N_POSITIVE: Final[int] = 200_000
POSITIVE_SD: Final[float] = 0.08
"""The positive control's band half-width scale: with 0.04 the soft share's tau of 0.01 biases the
hard coverage upward by about 3.5 points (a finding reported in the HANDOVER)."""
KNOWN_ANSWER_SHARE: Final[float] = 0.10
NULL_SHARE: Final[float] = 0.05
POSITIVE_TARGET: Final[float] = 0.85
POSITIVE_TOLERANCE_POINTS: Final[float] = 1.0
HI: Final[float] = paths.CLIP_FACTOR


def expected_parameters(*, spec: paths.ArmSpec) -> int:
    """Return the parameter count an arm must have: 2,156 plus 96 for the three cloud inputs."""
    inputs = 21 - (0 if spec.use_month else 2) + (3 if spec.cloud != "none" else 0)
    return cal.count_parameters(n_inputs=inputs)


def record(*, key: str, passed: bool, detail: dict[str, Any]) -> None:
    """Write one check's result into `checks.json`, keeping the other checks.

    Args:
        key: The check's name.
        passed: Whether the check passed.
        detail: The numbers that the check printed.

    Raises:
        RuntimeError: If the write would touch the real data folder without `E00807_REAL_RUN=1`.
    """
    paths.assert_may_write()
    paths.CHECKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    checks = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    checks[key] = {"passed": bool(passed), **detail}
    paths.write_json_atomic(payload=checks, path=paths.CHECKS_PATH)
    print(f"{key}: {'PASS' if passed else 'FAIL'} {detail}", flush=True)


def parameter_counts() -> tuple[bool, dict[str, Any]]:
    """Count every arm's parameters by arithmetic and from a built network."""
    detail: dict[str, Any] = {}
    passed = True
    for name, spec in paths.ARMS.items():
        columns = rows_module.columns_for(use_month=spec.use_month, cloud=spec.cloud != "none")
        by_formula = cal.count_parameters(n_inputs=len(columns))
        built = sum(p.numel() for p in cal.Calibrator(n_inputs=len(columns)).parameters())
        detail[name] = {"inputs": len(columns), "formula": by_formula, "built": built}
        passed &= by_formula == built == expected_parameters(spec=spec)
    cmed = rows_module.columns_for(use_month=True, cloud=False)
    cloud = rows_module.columns_for(use_month=True, cloud=True)
    passed &= cal.count_parameters(n_inputs=len(cmed)) == 2156
    passed &= cal.count_parameters(n_inputs=len(cloud)) == 2252
    passed &= len(rows_module.INPUT_COLUMNS) == 21
    return bool(passed), detail


def check_parameters() -> None:
    """Record the parameter counts."""
    passed, detail = parameter_counts()
    record(key="parameter_counts", passed=passed, detail=detail)


def synthetic_arrays(
    *,
    rng: np.random.Generator,
    spread_matters: bool,
    n: int,
    true_sd: float = 0.04,
    assumed_sd: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return rows whose A2 offsets assume a spread of 0.04 and whose true spread follows an input.

    The input `ghi_sd` (uniform on 0 to 1) sets the true spread, 0.02 + 0.06 * ghi_sd, when
    `spread_matters`; otherwise the true spread is `true_sd` and the A2 offsets are right.
    """
    mu = rng.uniform(0.25, 0.7, n)
    ghi = rng.uniform(0.0, 1.0, n)
    sd = 0.02 + 0.06 * ghi if spread_matters else np.full(n, true_sd)
    z = norm.ppf(np.array(paths.LEVELS))
    base = np.clip(mu[:, None] + assumed_sd * z[None, :], 0.0, 1.0)
    y = np.clip(mu + sd * rng.standard_normal(n), 0.0, 1.0)
    columns = rows_module.INPUT_COLUMNS
    x = rng.standard_normal((n, len(columns)))
    x[:, 0] = mu
    for name in (q for q in paths.QUANTILES if q != "q50"):
        x[:, columns.index(f"off_{name}")] = base[:, paths.QUANTILES.index(name)] - mu
    x[:, columns.index("ghi_sd")] = ghi
    return x, base, y, sd


def fit_synthetic(
    *,
    x: np.ndarray,
    base: np.ndarray,
    y: np.ndarray,
    train_spec: cal.LossSpec,
    stop_spec: cal.LossSpec | None = None,
    target: float = paths.TARGET_COVERAGE,
    seed: int = 1,
) -> tuple[cal.Fitted, int]:
    """Fit one calibrator on the first 80% of synthetic rows, stopping on the rest."""
    cut = int(len(y) * 0.8)
    hi = np.full(len(y), HI)
    fitted = cal.fit(
        x_train=x[:cut],
        base_train=base[:cut],
        y_train=y[:cut],
        hi_train=hi[:cut],
        x_stop=x[cut:],
        base_stop=base[cut:],
        y_stop=y[cut:],
        hi_stop=hi[cut:],
        train_spec=train_spec,
        stop_spec=stop_spec or train_spec,
        seed=seed,
        target=target,
    )
    return fitted, cut


def scale_by_row(*, fitted: cal.Fitted, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Return each row's mean (q' - q50) / (q - q50) over the levels q01, q05, q95, and q99."""
    out, _, _ = cal.predict(fitted=fitted, x=x, base=base, hi=np.full(len(x), HI))
    median = base[:, paths.MEDIAN_INDEX : paths.MEDIAN_INDEX + 1]
    keep = [paths.QUANTILES.index(q) for q in ("q01", "q05", "q95", "q99")]
    return np.mean((out[:, keep] - median) / (base[:, keep] - median), axis=1)


def check_synthetic() -> None:
    """Recover a factor that depends on a spread input, and stay at 1 where A2 is right."""
    rng = np.random.default_rng(paths.RNG_SEED)
    for key, matters in (("synthetic_known_answer", True), ("synthetic_null", False)):
        x, base, y, sd = synthetic_arrays(rng=rng, spread_matters=matters, n=N_SYNTHETIC)
        fitted, cut = fit_synthetic(x=x, base=base, y=y, train_spec=cal.FORM_TRAIN["F0"])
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


def check_positive_control() -> None:
    """Train F1a to a 0.85 target on synthetic rows; require coverage within 1 point."""
    rng = np.random.default_rng(paths.RNG_SEED + 1)
    x, base, y, _ = synthetic_arrays(
        rng=rng, spread_matters=False, n=N_POSITIVE, true_sd=POSITIVE_SD, assumed_sd=POSITIVE_SD
    )
    fitted, cut = fit_synthetic(
        x=x, base=base, y=y, train_spec=cal.FORM_TRAIN["F1a"], target=POSITIVE_TARGET
    )
    out, _, _ = cal.predict(fitted=fitted, x=x[:cut], base=base[:cut], hi=np.full(cut, HI))
    inside = float(
        np.mean((out[:, paths.Q05_INDEX] <= y[:cut]) & (y[:cut] <= out[:, paths.Q95_INDEX])) * 100.0
    )
    record(
        key="positive_control",
        passed=abs(inside - 100.0 * POSITIVE_TARGET) <= POSITIVE_TOLERANCE_POINTS,
        detail={"in_sample_coverage_percent": inside, "target_percent": 100.0 * POSITIVE_TARGET},
    )


def q05_gradient() -> dict[str, float]:
    """Return the gradient norms of the pinball and the F1a loss on a zero-clipped row.

    The row's median is 0.10 and its q05 sits 0.08 below, so a scale factor above 1.25 puts the
    unclipped q05 below zero and the clip sets it to zero.
    """
    values = 0.10 + 0.16 * (np.array(paths.LEVELS) - 0.5)
    base = torch.tensor(values[None, :], dtype=torch.float64)
    hi = torch.tensor([HI], dtype=torch.float64)
    y = torch.tensor([0.0], dtype=torch.float64)
    z = torch.full((1, paths.N_SCALED), 0.5, dtype=torch.float64, requires_grad=True)
    clipped = cal.adjust(z=z, base=base, hi=hi)
    raw = cal.adjust(z=z, base=base, hi=hi, clip=False)
    q05_index = paths.Q05_INDEX
    zero_clipped = (
        float(clipped[0, q05_index].detach()) == 0.0 and float(raw[0, q05_index].detach()) < 0.0
    )
    grads = {}
    for name, spec in (("F0", cal.FORM_TRAIN["F0"]), ("F1a", cal.FORM_TRAIN["F1a"])):
        z.grad = None
        loss, _ = cal.loss_value(spec=spec, z=z, base=base, hi=hi, y=y)
        loss.backward()
        assert z.grad is not None
        grads[name] = float(z.grad[0, paths.OFFSET_POSITIONS.index(q05_index)].abs())
    return {"zero_clipped": float(zero_clipped), **{f"grad_q05_{k}": v for k, v in grads.items()}}


def check_gradient() -> None:
    """Record that the coverage term gives a non-zero gradient through q05 where the clip binds."""
    result = q05_gradient()
    passed = bool(result["zero_clipped"]) and result["grad_q05_F1a"] > 0.0
    record(key="q05_gradient", passed=passed, detail=result)


def check_median() -> None:
    """With random weights, the calibrator returns A2's median exactly."""
    rng = np.random.default_rng(7)
    x, base, y, _ = synthetic_arrays(rng=rng, spread_matters=True, n=2_000)
    del y
    torch.manual_seed(3)
    model = cal.Calibrator(n_inputs=x.shape[1])
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.5)
    fitted = cal.Fitted(model=model.eval(), mean=x.mean(axis=0), std=x.std(axis=0))
    out, _, _ = cal.predict(fitted=fitted, x=x, base=base, hi=np.full(len(x), HI))
    gap = float(np.abs(out[:, paths.MEDIAN_INDEX] - base[:, paths.MEDIAN_INDEX]).max())
    record(key="median_control", passed=gap <= paths.EQUALITY_TOLERANCE, detail={"max_gap": gap})


def verdict_input(**overrides: Any) -> dict[str, Any]:
    """Return a candidate's verdict inputs that reach row d, with `overrides` applied."""
    base = {
        "inside90": 90.0,
        "inside90_nm": 90.0,
        "cmed_inside90": 95.3,
        "cmed_inside90_nm": 95.3,
        "crps_point": 7.1,
        "crps_interval": [-0.02, 0.02],
        "margin": 0.05,
        "above99": 1.0,
        "step_pass": True,
        "k_inside90": 90.0,
        "lofo_inside90": [88.0, 92.0],
        "k_inside90_nm": 90.0,
        "lofo_inside90_nm": [88.0, 92.0],
    }
    return {**base, **overrides}


def verdict_cases() -> list[tuple[str, dict[str, Any], str]]:
    """Return constructed cases for rows c to g: name, inputs, and the expected row."""
    return [
        ("d", verdict_input(), "d"),
        ("e: K outside", verdict_input(k_inside90=80.0), "e"),
        ("e: step fails", verdict_input(step_pass=False), "e"),
        ("e: leave-one-farm-out outside", verdict_input(lofo_inside90=[83.0, 91.0]), "e"),
        ("e: K unscored passes", verdict_input(k_inside90=None, k_inside90_nm=None), "d"),
        ("e: K outside under the 1.0 clip", verdict_input(k_inside90_nm=80.0), "e"),
        (
            "e: leave-one-farm-out outside under the 1.0 clip",
            verdict_input(lofo_inside90_nm=[83.0, 91.0]),
            "e",
        ),
        ("c: coverage outside", verdict_input(inside90=96.0, inside90_nm=96.0), "c"),
        ("c: CRPS lower bound", verdict_input(crps_interval=[0.06, 0.10]), "c"),
        (
            "f: 86 percent",
            verdict_input(inside90=86.0, inside90_nm=86.0),
            "f",
        ),
        (
            "f needs a CRPS bound",
            verdict_input(inside90=86.0, inside90_nm=86.0, crps_interval=[-0.01, 0.06]),
            "g",
        ),
        (
            "g: not closer than C-med",
            verdict_input(
                inside90=94.8, inside90_nm=94.8, cmed_inside90=94.5, cmed_inside90_nm=94.5
            ),
            "g",
        ),
        ("g: new_mw clip outside", verdict_input(inside90_nm=96.0), "g"),
        ("g: above q99", verdict_input(above99=3.0), "g"),
    ]


def check_verdict() -> None:
    """Run the verdict mapping on constructed cases."""
    results: dict[str, Any] = {}
    passed = True
    for name, inputs, expected in verdict_cases():
        got = score.candidate_row(inp=inputs)["row"]
        results[name] = {"expected": expected, "got": got}
        passed &= got == expected
    inputs = {
        "Vcov": verdict_input(inside90=96.0, inside90_nm=96.0),
        "Vrecent": verdict_input(inside90=91.0, crps_point=7.2),
        "Vclean": verdict_input(inside90=90.5, crps_point=7.3),
        "Vtrail": verdict_input(inside90=89.0, crps_point=7.0),
    }
    best = score.decide(inputs=inputs, controls_ok=True, invalid=False)
    results["best_of"] = {"expected": "Vclean", "got": best.get("best_candidate")}
    passed &= best.get("best_candidate") == "Vclean" and best["verdict"] == "supported"
    passed &= "cause_claim" in best
    for flags, expected in (
        ({"controls_ok": False, "invalid": False}, "inconclusive"),
        ({"controls_ok": True, "invalid": True}, "invalid"),
    ):
        got = score.decide(inputs=inputs, **flags)["verdict"]
        results[f"experiment_{expected}"] = {"expected": expected, "got": got}
        passed &= got == expected
    for point, interval, want in (
        (-0.10, [-0.15, -0.05], "supported"),
        (-0.02, [-0.04, -0.01], "small gain"),
        (0.0, [-0.05, 0.05], "inconclusive"),
        (0.2, [0.15, 0.25], "refuted"),
    ):
        got = score.cloud_verdict(
            contrast={"point": point, "interval": interval}, crps_placebo=7.0, months_scored=3
        )["verdict"]
        results[f"cloud_{want}"] = {"expected": want, "got": got}
        passed &= got == want
    table = {
        "F1a": {"crps": 7.12, "crps_minus_cmed": 0.02, "inside90_mean_clamps": 91.0},
        "F1b": {"crps": 7.20, "crps_minus_cmed": 0.10, "inside90_mean_clamps": 90.0},
        "F2": {"crps": 7.10, "crps_minus_cmed": 0.00, "inside90_mean_clamps": 93.0},
    }
    chosen = score.select_rule(table=table)["form"]
    results["selection"] = {"expected": "F1a", "got": chosen}
    passed &= chosen == "F1a"
    record(key="verdict_mapping", passed=passed, detail=results)


def step_frame(
    *, widths: list[float], step_at: int | None, scale: float
) -> tuple[pl.DataFrame, dict[datetime, pl.DataFrame]]:
    """Return rows and a table for one run whose width is `widths`, optionally stepped."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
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


def check_a2_known_answer() -> None:
    """Record whether every A2 refit's 11-level re-prediction matched the stored tables."""
    known = {
        f"{r:%Y-%m}": json.loads(paths.a2_known_answer_path(refit=r).read_text())
        for r in paths.ALL_REFITS
        if paths.a2_known_answer_path(refit=r).exists()
    }
    # A smoke test predicts a few refits only.
    expected = {
        f"{r:%Y-%m}" for r in paths.ALL_REFITS if not paths.SMOKE or paths.a2_path(refit=r).exists()
    }
    passed = set(known) >= expected and all(known[m]["passed"] for m in expected if m in known)
    record(
        key="a2_known_answer",
        passed=passed,
        detail={
            "refits_checked": len(known),
            "refits_expected": len(expected),
            "worst_gap_share_of_new_mw": max(
                (v["max_gap_share_of_new_mw"] for v in known.values()), default=float("nan")
            ),
        },
    )


def project_cpu_hours(
    *, jobs: list[tuple[str, float]], other_seconds: float, fits_total: int | None = None
) -> dict[str, float]:
    """Project the CPU-process-hours of the whole fit stage from the jobs logged so far.

    Args:
        jobs: The logged (job name, seconds) of finished fit jobs; the name is `fit <arm> <month>`.
        other_seconds: The seconds of row builds and A2 predictions logged so far.
        fits_total: The number of fits planned (745 by default).

    Returns:
        The seconds per fit, the fits done, and the projected total in CPU-process-hours.
    """
    total = fits_total if fits_total is not None else sum(paths.PLANNED_FITS.values())
    done = 0
    fit_seconds = 0.0
    for name, seconds in jobs:
        arm = name.split()[1]
        done += paths.ARMS[arm].seeds
        fit_seconds += seconds
    per_fit = fit_seconds / done if done else float("nan")
    remaining = max(total - done, 0)
    projected = (fit_seconds + other_seconds + remaining * per_fit) / 3600.0
    return {
        "seconds_per_fit": per_fit,
        "fits_done": float(done),
        "fits_total": float(total),
        "projected_cpu_process_hours": projected,
    }


def check_projection() -> None:
    """Project the fit stage's CPU hours from the time log, and exit 8 above the stop line."""
    with paths.TIME_LOG_PATH.open() as handle:
        rows = list(csv.DictReader(handle))
    jobs = [
        (r["job"], float(r["seconds"]))
        for r in rows
        if r["job"].startswith("fit ") and r["status"] == "ok"
    ]
    other = sum(
        float(r["seconds"])
        for r in rows
        if r["job"].startswith(("build rows", "a2 predict")) and r["status"] == "ok"
    )
    result = project_cpu_hours(jobs=jobs, other_seconds=other)
    hours = result["projected_cpu_process_hours"]
    record(
        key="projection",
        passed=bool(hours <= paths.CPU_HOURS_STOP),
        detail={
            **result,
            "stop_line_hours": paths.CPU_HOURS_STOP,
            "warn_line_hours": paths.CPU_HOURS_WARN,
        },
    )
    if hours > paths.CPU_HOURS_STOP:
        sys.exit(paths.BUDGET_EXIT_CODE)


def check_permutation_synthetic() -> bool:
    """Check on constructed rows that the placebo stays in its split and keeps its keys."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    runs = [t0 + timedelta(days=d) for d in range(6)]
    records = [
        {
            "time_series_id": farm,
            "init_time": run,
            "lead_hours": lead,
            "time": run + timedelta(hours=lead),
            "has_tcc": 0.0 if r_i == 0 else 1.0,
            "tcc_mean": float("nan") if r_i == 0 else 10.0 * r_i + farm,
            "tcc_sd": float("nan") if r_i == 0 else 1.0 * r_i,
        }
        for r_i, run in enumerate(runs)
        for farm in (1, 2)
        for lead in (12.0, 12.5, 13.0)
    ]
    frame = pl.DataFrame(records).with_columns(pl.col("time_series_id").cast(pl.Int8))
    out, info = rows_module.permute_cloud(frame=frame, seed=5)
    flagged = out.filter(pl.col("has_tcc") == 1.0)
    original = frame.filter(pl.col("has_tcc") == 1.0)
    moved = bool((flagged["tcc_mean"] != original["tcc_mean"]).all())
    farms_kept = bool(
        ((flagged["tcc_mean"] % 10.0).round(6) == (original["tcc_mean"] % 10.0).round(6)).all()
    )
    pool = set(original["tcc_mean"].to_list())
    inside = set(flagged["tcc_mean"].drop_nulls().to_list()) <= pool
    flag_same = bool((out["has_tcc"] == frame["has_tcc"]).all())
    absent_nan = bool(out.filter(pl.col("has_tcc") == 0.0)["tcc_mean"].is_nan().all())
    return bool(
        moved
        and farms_kept
        and inside
        and flag_same
        and absent_nan
        and info["no_donor_share"] == 0.0
    )


def check_look_ahead(*, from_month: date, folds: list[date], sites: list[str]) -> None:
    """Rebuild every fold's rows with explicit filters and compare with `split_fold`."""
    refits = [r for r in paths.ALL_REFITS if r.date() >= from_month and r.date() <= max(folds)]
    frame = rows_module.calibration_rows(refits=refits, sites=sites)
    detail: dict[str, Any] = {"rows": frame.height, "folds": {}}
    passed = check_permutation_synthetic()
    detail["permutation_synthetic"] = passed
    features = rows_module.feature_frame(rows=frame)
    non_cloud = [c for c in features.columns if c not in ("tcc_mean", "tcc_sd")]
    finite = bool(np.isfinite(features.select(non_cloud).to_numpy()).all())
    passed &= finite
    detail["inputs_finite_outside_cloud"] = finite
    passed &= tuple(features.columns[:21]) == rows_module.INPUT_COLUMNS
    detail["share_new_mw_above_stored_capacity"] = float(
        frame.select((pl.col("new_mw") > pl.col("cap_mw")).mean()).item()
    )
    sample = frame.sample(n=min(200, frame.height), seed=paths.RNG_SEED)
    site_of = dict(
        zip(pv_sites()["time_series_id"].to_list(), pv_sites()["site"].to_list(), strict=True)
    )
    mismatches = 0
    for row in sample.iter_rows(named=True):
        table = pl.read_parquet(
            p792.input_path(site=site_of[row["time_series_id"]]),
            columns=[*paths.KEYS, *paths.SPREAD_COLUMNS, *paths.CLOUD_COLUMNS],
        ).filter((pl.col("init_time") == row["init_time"]) & (pl.col("time") == row["time"]))
        if table.height != 1:
            mismatches += 1
            continue
        stored = table.row(0, named=True)
        bad = (
            any(stored[c] != row[c] for c in paths.SPREAD_COLUMNS)
            or stored["has_tcc"] != row["has_tcc"]
        )
        if row["has_tcc"] == 1.0:
            bad = bad or stored["tcc_mean"] != row["tcc_mean"] or stored["tcc_sd"] != row["tcc_sd"]
        mismatches += int(bad)
    detail["input_sample_mismatches"] = mismatches
    passed &= mismatches == 0
    for fold in folds:
        refit = paths.month_start(month=fold)
        last_valid = refit - timedelta(days=paths.REFIT_GAP_DAYS)
        stop_start = last_valid - timedelta(days=paths.STOP_WINDOW_DAYS)
        train, stop, test = rows_module.split_fold(rows=frame, fold_month=fold)
        ok = (
            bool((train["month_start"] < fold).all())
            and bool((stop["month_start"] < fold).all())
            and bool((train["time"] < stop_start).all())
            and bool((stop["time"] >= stop_start).all())
            and bool((stop["time"] < last_valid).all())
            and bool((test["month_start"] == fold).all())
            and bool((test["init_time"] >= refit).all())
            and bool((train["init_time"] < refit).all())
        )
        explicit = frame.filter((pl.col("init_time") < refit) & (pl.col("time") < last_valid))
        ok &= explicit.height == train.height + stop.height
        permuted, _ = rows_module.permute_cloud(frame=train, seed=1)
        donors = set(permuted.filter(pl.col("has_tcc") == 1.0)["tcc_mean"].drop_nulls().to_list())
        ok &= donors <= set(train.filter(pl.col("has_tcc") == 1.0)["tcc_mean"].to_list())
        detail["folds"][f"{fold:%Y-%m}"] = {
            "train": train.height,
            "stop": stop.height,
            "test": test.height,
            "cloud_run_days_fitting": rows_module.cloud_run_days(fitting_rows=train),
            "passed": ok,
        }
        passed &= ok
    record(key="look_ahead", passed=bool(passed), detail=detail)


def check_low_sun_filter(*, sites: list[str]) -> None:
    """Check that the 5 to 91 degree band filter returns the keys of `base_rows`."""
    month = [paths.month_start(month=paths.FOLD_MONTHS[0])]
    ours = rows_module.scored_rows_between(refits=month, sites=sites, low=5.0, high=91.0)
    theirs = e792.base_rows(refits=month, sites=sites)
    keys = paths.KEYS
    same = ours.height == theirs.height and ours.select(keys).sort(keys).equals(
        theirs.select(keys).sort(keys)
    )
    record(
        key="low_sun_filter",
        passed=bool(same),
        detail={"rows": ours.height, "base_rows": theirs.height},
    )


def check_folders(*, mode: str, force: bool = False) -> None:
    """Write or verify the content hashes of the data folders of experiments 795, 796, and 806."""
    now = {str(f): paths.folder_fingerprint(folder=f) for f in paths.EARLIER_FOLDERS}
    if mode == "write":
        if paths.FINGERPRINT_PATH.exists() and not force:
            msg = f"{paths.FINGERPRINT_PATH} exists; pass --force to reset the baseline"
            raise RuntimeError(msg)
        paths.write_json_atomic(payload=now, path=paths.FINGERPRINT_PATH)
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


def main() -> None:  # noqa: PLR0912
    """Run one part of the checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=(
            "parameters",
            "synthetic",
            "positive",
            "gradient",
            "median",
            "verdict",
            "step",
            "a2",
            "look-ahead",
            "low-sun-filter",
            "folders",
            "all-cheap",
            "projection",
        ),
        required=True,
    )
    parser.add_argument("--mode", choices=("write", "verify"), default="verify")
    parser.add_argument("--force", action="store_true", help="Let `--mode write` overwrite.")
    parser.add_argument("--from-month", default="2024-10")
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    paths.assert_environment()
    if args.part in ("parameters", "all-cheap"):
        check_parameters()
    if args.part in ("synthetic", "all-cheap"):
        check_synthetic()
    if args.part in ("positive", "all-cheap"):
        check_positive_control()
    if args.part in ("gradient", "all-cheap"):
        check_gradient()
    if args.part in ("median", "all-cheap"):
        check_median()
    if args.part in ("verdict", "all-cheap"):
        check_verdict()
    if args.part in ("step", "all-cheap"):
        check_step()
    if args.part == "all-cheap":
        check_environment()
    if args.part == "a2":
        check_a2_known_answer()
    sites = args.sites or rows_module.all_sites()
    if args.part == "look-ahead":
        folds = (
            [date.fromisoformat(f"{m}-01") for m in args.months]
            if args.months
            else list(paths.FOLD_MONTHS)
        )
        check_look_ahead(
            from_month=date.fromisoformat(f"{args.from_month}-01"), folds=folds, sites=sites
        )
        check_environment()
    if args.part == "low-sun-filter":
        check_low_sun_filter(sites=sites)
    if args.part == "projection":
        check_projection()
    if args.part == "folders":
        check_folders(mode=args.mode, force=args.force)


if __name__ == "__main__":
    paths.guarded_main(main)
