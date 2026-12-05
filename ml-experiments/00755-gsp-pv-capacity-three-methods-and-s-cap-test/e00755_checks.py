"""Experiment 755: experiment 753's checks, run on the control and the S-cap arms (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E00740_ROOT` set to `<755 data>/S1` (`gpu.sh` does, with `E755_ARM=S1`).

The readouts are experiment 753's (`e00753_checks.py`), run on the models of this experiment: the
control `C` (experiment 753's stored arm S) and the arms in `scores/meta.json`. Before running
them this script points experiment 753's modules at this experiment's root and model names:
`E753_ROOT` becomes `<755 root>`, the model folders are this experiment's, the model list holds the
control and the arms, and the arm list of the contrasts holds the arms. The checks are:

1. the top decile of PV_Live's load factor: each model's reading minus median, MAE, and CRPS, and
   each arm minus the control with a month-block 95% interval;
2. the fitted clip level `k_g` of every arm (this script's own reader of each arm's `kg-log`);
3. the smoothness of the median beside the readings;
4. the median minus the mean forecast;
5. the window-edge step statistic;
6. the origin-known error slope on the short-wave anomaly;
7. the error of the median beside each CRPS contrast.

The checks read one model and seed at a time (each model's seeds are averaged as they are read).
Output: `<755 root>/scores/checks.json` and `<755 root>/logs/checks.txt`. In smoke mode
(`E755_SMOKE=1`) the readouts run once on the validation forecasts of fold 2026-03 and seed 0,
without baselines; every number is smoke-only.

Usage: python e00755_checks.py [--resamples 20000]
"""

import argparse
import json
import resource
import time
from datetime import UTC, datetime
from typing import Any

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_checks as c753  # ty: ignore[unresolved-import]
import e00753_columns as columns  # ty: ignore[unresolved-import]
import e00753_report as r753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_common as common
import e00755_scap_common as mine
import e00755_score as score
import numpy as np

SITES: tuple[str, ...] = columns.GRID_SITES


def bind_753_modules(*, arms: tuple[str, ...]) -> None:
    """Point experiment 753's score, report, and checks modules at this experiment.

    Args:
        arms: The S-cap arms scored beside the control.
    """
    mine.bind_753_root()
    s753.model_dir = score.model_dir
    s753.active_baselines = lambda: () if mine.is_smoke() else s753.BASELINES
    c753.MODEL_NAMES = (mine.CONTROL, *arms)
    r753.ARMS = arms


def kg_section(*, arms: tuple[str, ...]) -> dict[str, Any]:
    """Return check 2: each arm's fitted `k_g` by stage and grid supply point, from its `kg-log`."""
    c753.emit("\n=== Check 2: fitted clip level k_g, per arm ===")
    out: dict[str, Any] = {}
    for arm in arms:
        path = mine.arm_dir(arm=arm) / "checks" / "kg_log.json"
        if not path.exists():
            c753.emit(f"  {arm}: missing {path}")
            continue
        body = json.loads(path.read_text())
        out[arm] = {"by_stage": {}, "clip_active_share": {}}
        for stage in ("pretrain", "step2", "finetune"):
            rows = [r for r in body["k_g"] if r["stage"] == stage]
            if not rows:
                continue
            values = np.array([r["k_g"] for r in rows])
            stage_out = {}
            for j, site in enumerate(SITES):
                v = values[:, j]
                stage_out[site] = {
                    "networks": len(v),
                    "median": float(np.median(v)),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "implied_dc_ac_median": float(1 / np.median(v)),
                }
                s = stage_out[site]
                c753.emit(
                    f"  {arm}, {stage}, {site}: median {s['median']:.3f} (min {s['min']:.3f}, "
                    f"max {s['max']:.3f}) over {s['networks']} networks; implied DC:AC "
                    f"{s['implied_dc_ac_median']:.2f}"
                )
            out[arm]["by_stage"][stage] = stage_out
        for site in SITES:
            shares = [
                v[site] for v in body["clip_active_share"].values() if v.get(site) is not None
            ]
            if shares:
                out[arm]["clip_active_share"][site] = float(np.median(shares))
                c753.emit(
                    f"  {arm}, share of daylight test rows with u above k_g, {site}: "
                    f"median {np.median(shares):.3f}"
                )
    return out


def run(*, n_resamples: int) -> None:
    """Compute and print every readout, and write the JSON and the text log."""
    started = time.monotonic()
    scores_meta = json.loads((mine.top_root() / "scores" / "meta.json").read_text())
    arms = tuple(m for m in scores_meta["models"] if m != mine.CONTROL)
    bind_753_modules(arms=arms)
    score.check_roots()
    seeds = tuple(score.active_seeds())
    truth, capacity = s753.truth_and_capacity()
    acc = c753.Accumulator()
    for month in score.active_months():
        fold = score.mean_fold(month=month, seeds=seeds, truth=truth, arms=arms)
        c753.fold_checks(month=month, fold=fold, seeds=seeds, acc=acc, capacity=capacity)
        print(f"read {month}", flush=True)
    results: dict[str, Any] = {"resamples": n_resamples}
    results["top_decile"] = c753.top_decile(capacity=capacity, n_resamples=n_resamples)
    results["kg"] = kg_section(arms=arms)
    results.update(c753.print_accumulated(acc=acc))
    results["edge"] = c753.edge_section()
    results["slope"] = c753.slope_section(acc=acc, n_resamples=n_resamples)
    results["median_error_contrast"] = c753.contrast_section(n_resamples=n_resamples)
    seconds = time.monotonic() - started
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    c753.emit(f"\nruntime {seconds:.0f} s; peak resident memory {peak_mb:.0f} MB")
    root = mine.top_root()
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    results.update(runtime_s=seconds, peak_rss_mb=peak_mb, written=datetime.now(tz=UTC).isoformat())
    common.write_text_atomic(
        target=root / "scores" / "checks.json", text=json.dumps(results, indent=1, default=float)
    )
    common.write_text_atomic(target=root / "logs" / "checks.txt", text="\n".join(c753.LINES) + "\n")


def main() -> None:
    """Parse the arguments and run the readouts under experiment 740's failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=mine.RESAMPLES)
    args = parser.parse_args()
    raise SystemExit(
        k740.run_guarded(phase="checks 755", arm="S1", main=lambda: run(n_resamples=args.resamples))
    )


if __name__ == "__main__":
    main()
