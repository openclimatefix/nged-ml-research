# ruff: noqa: E501
"""Experiment 759's reproduction gate and timing gate.

**The reproduction gate** (`python e00759_gate.py`). P0's stages 2 and 3 are refitted at 2026-04,
seeds 0 to 2, from experiment 754's stage-1 states with this experiment's code. For each seed the
script compares the refit with experiment 754's stored arm C native forecast on three counts: the
two files hold the same keys in the same order; the largest absolute difference over the 11
quantiles, as a share of capacity; and the difference of the seed's pooled CRPS (points).

- Pass: every seed's largest quantile difference is at most `GATE_QUANTILE_TOL` (1e-3). Then
  `use_stored` is true, and the scorer reads experiment 754's files at the reused refits.
- Fallback: every seed's difference is at most `GATE_FALLBACK_TOL` (5e-3) and every seed's CRPS
  difference is at most `GATE_CRPS_TOL` (1e-4 points). Then `passed` is true and `use_stored` is false:
  P0's stages 2 and 3 are refitted at all four reused refits and used instead of the stored files.
- Otherwise `passed` is false and the script exits with code 10.

`gate.json` also holds the fingerprint of the code that made the refit (`code_sha256`); the fit
phases refuse to start if the code has changed since. `--verify` only checks that `gate.json` passed
with the current code (exit code 11 otherwise). `--smoke --refit R --seeds ...` compares the smoke
fits at another refit, writes `gate.json` to the smoke folder, and never exits with code 10.

**The timing gate** (`--timing`). After P1 and P1P at 2025-11, the script projects the experiment's
GPU hours from the time log and reads the per-epoch cost of drawing steps from the P1 histories. It
exits with code 13 when the projection is above `GPU_BUDGET_HOURS` (and prints which part to drop:
first P1L, then P2, then stop) or when the median seconds per epoch of the step draws is above
`DRAW_SECONDS_LIMIT`.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00759_common as paths
import e00759_score as score
import numpy as np
from e00667_export import KEYS, QCOLS  # ty: ignore[unresolved-import]

REMAINING_P1_FITS: Final[int] = (len(paths.DEV_REFITS) - 1) * len(paths.DEV_SEEDS) * 2
"""P1 and P1P stage-2-and-3 fits left after 2025-11."""
P1L_FITS: Final[int] = len(paths.REUSED_REFITS) * len(paths.DEV_SEEDS)
FALLBACK_P0_FITS: Final[int] = len(paths.REUSED_REFITS) * len(paths.DEV_SEEDS) - len(
    paths.GATE_SEEDS
)
"""P0 stage-2-and-3 fits on the gate fallback: 10 seeds at 4 reused refits, less the gate's 3."""
NEW_P0_FULL_FITS: Final[int] = len(paths.NEW_REFITS) * len(paths.DEV_SEEDS)
BANK_HOURS: Final[float] = 0.7
SEALED_HOURS: Final[float] = 1.4


def compare(*, seed: int, refit: str, layout: score.RefitRows) -> dict[str, object]:
    """Return the gate's comparison of one seed's refit with experiment 754's stored file."""
    ours_path = paths.fit_path(arm="P0", refit=refit, seed=seed)
    stored_path = paths.stored_754_fit_path(refit=refit, seed=seed)
    ours = score.sc.read_native(path=ours_path)
    stored = score.sc.read_native(path=stored_path)
    same_keys = ours.select(*KEYS).equals(stored.select(*KEYS))
    result: dict[str, object] = {
        "seed": seed,
        "ours": str(ours_path),
        "stored": str(stored_path),
        "rows": ours.height,
        "stored_rows": stored.height,
        "same_keys": same_keys,
    }
    if not same_keys:
        result["passed"] = False
        return result
    difference = float(
        np.abs(
            ours.select(QCOLS).to_numpy().astype(np.float64)
            - stored.select(QCOLS).to_numpy().astype(np.float64)
        ).max()
    )
    scores = []
    for frame in (ours, stored):
        contract = score.contract_frame(native=frame, sealed=False)
        assert contract.select(*KEYS).equals(layout.all_keys), "rows differ from the layout's"
        q = contract.select(QCOLS).to_numpy()[layout.keep].astype(np.float32)
        q *= layout.scale[:, None]
        scores.append(float(score.crps_rows(y=layout.y, q=q).astype(np.float64).mean()))
    return result | {
        "max_quantile_difference": difference,
        "crps_ours": scores[0],
        "crps_stored": scores[1],
        "crps_difference": abs(scores[0] - scores[1]),
    }


def decide(*, results: list[dict[str, object]]) -> tuple[bool, bool]:
    """Return `(passed, use_stored)` from the per-seed comparisons (see the module docstring)."""
    if not all(r["same_keys"] for r in results):
        return False, False
    differences = [float(r["max_quantile_difference"]) for r in results]  # ty: ignore[invalid-argument-type]
    crps = [float(r["crps_difference"]) for r in results]  # ty: ignore[invalid-argument-type]
    if all(d <= paths.GATE_QUANTILE_TOL for d in differences):
        return True, True
    if all(d <= paths.GATE_FALLBACK_TOL for d in differences) and all(
        c <= paths.GATE_CRPS_TOL for c in crps
    ):
        return True, False
    return False, False


def run_gate(*, refit: str, seeds: tuple[int, ...], smoke: bool) -> None:
    """Compare P0's seeds at the gate refit and write `gate.json`."""
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    layout = score.build_layout(refit=refit)
    results = []
    for seed in seeds:
        result = compare(seed=seed, refit=refit, layout=layout)
        results.append(result)
        print(json.dumps(result), flush=True)
    passed, use_stored = decide(results=results)
    started = float(paths.GATE_START_PATH.read_text()) if paths.GATE_START_PATH.exists() else None
    fit_files = {}
    for result in results:
        path = Path(str(result["ours"]))
        stat = path.stat()
        if started is not None and stat.st_mtime <= started:
            msg = f"{path} is older than the gate's start: run `e00759_gate.py --clean` and refit"
            raise RuntimeError(msg)
        fit_files[str(path)] = {
            "mtime": stat.st_mtime,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    report = {
        "refit": refit,
        "quantile_tolerance": paths.GATE_QUANTILE_TOL,
        "fallback_tolerance": paths.GATE_FALLBACK_TOL,
        "crps_tolerance": paths.GATE_CRPS_TOL,
        "code_sha256": paths.code_sha256(),
        "passed": passed,
        "use_stored": use_stored,
        "smoke": smoke,
        "started_at": started,
        "fit_files": fit_files,
        "seeds": results,
    }
    paths.GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.GATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.rename(paths.GATE_PATH)
    outcome = "PASSED (stored files used)" if use_stored else "PASSED with fallback (P0 refitted)"
    print(f"reproduction gate: {outcome if passed else 'FAILED'}", flush=True)
    if not passed and not smoke:
        sys.exit(paths.EXIT_GATE)


# ------------------------------------------------------------------------------ timing gate


def time_log_rows() -> list[dict[str, str]]:
    """Return the time log's lines as dicts keyed by the header."""
    lines = paths.TIME_LOG.read_text().strip().splitlines()
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","), strict=False)) for line in lines[1:]]


def projected_hours(
    *, logged_hours: float, seconds_per_fit: float, drop_p1l: bool, fallback: bool
) -> float:
    """Return the projected GPU hours of the whole experiment.

    The projection adds, to the hours already logged, the stage-2-and-3 fits still to come at the
    measured seconds per fit, the 40 full fits of P0 at the new refits, the banks, and the sealed
    block (the last three at the plan's figures).
    """
    fits = REMAINING_P1_FITS + (0 if drop_p1l else P1L_FITS) + (FALLBACK_P0_FITS if fallback else 0)
    return (
        logged_hours
        + fits * seconds_per_fit / 3600.0
        + NEW_P0_FULL_FITS * paths.FULL_FIT_HOURS
        + BANK_HOURS
        + SEALED_HOURS
    )


def draw_seconds() -> list[float]:
    """Return every logged epoch's seconds spent drawing steps, from the P1 history files."""
    out = []
    for refit in paths.FIRST_TWO:
        for stage in ("step2", "ft"):
            for seed in paths.DEV_SEEDS:
                path = paths.history_path(arm="P1", stage=stage, refit=refit, seed=seed)
                if path.exists():
                    out.extend(
                        r["step_draw_seconds"] for r in json.loads(path.read_text())["records"]
                    )
    return out


def run_timing() -> None:
    """Project the total from the time log and the step-draw cost; exit 13 if either is too high."""
    rows = time_log_rows()
    gpu = [r for r in rows if r["device"] == "GPU" and r["status"] == "ok"]
    logged_hours = sum(float(r["seconds"]) for r in gpu) / 3600.0
    first = [
        r for r in gpu
        if r["phase"].startswith(("chain_P1_2025-11_", "chain_P1P_2025-11_"))
        and r["phase"].rsplit("_", 1)[1] in {"step2", "fit", "pfit"}
    ]  # fmt: skip
    if not first:
        msg = "the time log has no stage-2-and-3 lines of P1 and P1P at 2025-11"
        raise RuntimeError(msg)
    run_start = min(
        datetime.strptime(r["start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
        for r in first
    )
    fits = sum(
        (path := paths.history_path(arm=arm, stage="ft", refit="2025-11", seed=seed)).exists()
        and path.stat().st_mtime >= run_start
        for arm in ("P1", "P1P")
        for seed in paths.DEV_SEEDS
    )
    if fits == 0:
        msg = "no stage-3 history files of P1 and P1P at 2025-11 to count the fits from"
        raise RuntimeError(msg)
    seconds_per_fit = sum(float(r["seconds"]) for r in first) / fits
    gate = paths.read_gate() or {}
    fallback = not gate.get("use_stored", False)
    print(
        f"timing: {logged_hours:.3f} GPU hours logged; {seconds_per_fit:.1f} s per stage-2-and-3 fit "
        f"(plan {paths.STAGE23_FIT_HOURS * 3600:.0f} s)",
        flush=True,
    )
    median_draw = statistics.median(draw_seconds()) if draw_seconds() else float("nan")
    print(
        f"timing: median step_draw_seconds per epoch {median_draw:.3f} (limit {paths.DRAW_SECONDS_LIMIT})",
        flush=True,
    )
    dropped = (paths.MARKER_DIR / "drop_p1l").exists()
    full = projected_hours(
        logged_hours=logged_hours,
        seconds_per_fit=seconds_per_fit,
        drop_p1l=dropped,
        fallback=fallback,
    )
    without_p1l = projected_hours(
        logged_hours=logged_hours, seconds_per_fit=seconds_per_fit, drop_p1l=True, fallback=fallback
    )
    print(
        f"timing: projected {full:.2f} GPU hours ({'P1L dropped by review marker' if dropped else 'with P1L'}), "
        f"{without_p1l:.2f} without P1L (budget "
        f"{paths.GPU_BUDGET_HOURS}); P2 is not planned",
        flush=True,
    )
    failed = False
    if np.isnan(median_draw):
        print(
            "timing gate: no timing measured, the P1 histories hold no step_draw_seconds",
            flush=True,
        )
        failed = True
    elif median_draw > paths.DRAW_SECONDS_LIMIT:
        print(
            "timing gate: the step draws are too slow; vectorise or move them to torch", flush=True
        )
        failed = True
    if full > paths.GPU_BUDGET_HOURS:
        failed = True
        if without_p1l <= paths.GPU_BUDGET_HOURS:
            print(
                "timing gate: drop P1L (write review_markers/drop_p1l), then continue", flush=True
            )
        else:
            print(
                "timing gate: dropping P1L is not enough; P2 is not planned; stop and ask",
                flush=True,
            )
    if failed:
        sys.exit(paths.EXIT_TIMING)
    print("timing gate passed", flush=True)


def main() -> None:
    """Run the gate, the timing gate, or the verification; record any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="delete the gate refit's P0 stage-2 weights, models, and forecasts, and record the start",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refit", default=paths.GATE_REFIT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(paths.GATE_SEEDS))
    args = parser.parse_args()
    if args.clean:
        stale = paths.stale_gate_files()
        for path in stale:
            path.unlink()
        paths.GATE_START_PATH.parent.mkdir(parents=True, exist_ok=True)
        paths.GATE_START_PATH.write_text(str(time.time()))
        print(f"deleted {len(stale)} stale gate files; gate start recorded", flush=True)
        return
    if args.verify:
        paths.require_gate()
        print("gate.json passed with the current code", flush=True)
        return
    try:
        if args.timing:
            run_timing()
        else:
            run_gate(refit=args.refit, seeds=tuple(args.seeds), smoke=args.smoke)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="gate", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
