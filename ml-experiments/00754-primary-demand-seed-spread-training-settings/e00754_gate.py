"""Experiment 754's replay gate: does the control's refit repeat experiment 704's stored forecasts?

Arm C refits seeds 0 to 2 at 2026-04 with the same code as experiment 704's arm B chain (the
constant 5e-4 stage 1 with the best epoch kept). For each seed the script compares the refit with
experiment 704's stored native forecast file on three counts:

1. the two files hold the same keys (`time_series_id`, `power_fcst_init_time`, `valid_time`) in
   the same order;
2. the largest absolute difference over the 11 quantiles, as a share of capacity (the native
   quantiles are shares of capacity), is at most 5e-4, the tolerance that experiment 704
   recommends after finding GPU pre-training not bit-deterministic;
3. the pooled CRPS of each seed (every headline row of the refit, in points of capacity) differs by
   under 1e-4 points.

The result goes to `gate.json` with `use_stored`: true when the gate passes, which makes the scorer
read seeds 0 to 2 at the four held-in refits from experiment 704's files, and false otherwise (then
arm C refits seeds 0 to 2 at every held-in refit). `gate.json` also holds the fingerprint of the
code that made the refit (`e00754_common.code_sha256`); the fit phases refuse to start if the code
has changed since. The script exits with code 10 when the gate fails.

`--verify` only checks that `gate.json` passed with the current code (exit code 11 otherwise).
"""

import argparse
import json
import sys
import traceback

import e00754_common as paths
import e00754_score as score
import numpy as np
from e00667_export import KEYS, QCOLS  # ty: ignore[unresolved-import]


def compare(*, seed: int, layout: score.RefitRows) -> dict[str, object]:
    """Return the gate's comparison of one seed's refit with experiment 704's stored file."""
    refit = layout.refit
    ours_path = paths.fit_path(arm="C", refit=refit, seed=seed)
    stored_path = paths.stored_fit_path(refit=refit, seed=seed)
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
        contract = score.contract_frame(native=frame, held_out=False)
        assert contract.select(*KEYS).equals(layout.all_keys), "rows differ from the layout's"
        q = contract.select(QCOLS).to_numpy()[layout.keep].astype(np.float32)
        q *= layout.scale[:, None]
        scores.append(float(score.crps_rows(y=layout.y, q=q).astype(np.float64).mean()))
    crps_difference = abs(scores[0] - scores[1])
    passed = (
        difference <= paths.GATE_QUANTILE_TOLERANCE and crps_difference < paths.GATE_CRPS_TOLERANCE
    )
    return result | {
        "max_quantile_difference": difference,
        "crps_ours": scores[0],
        "crps_stored": scores[1],
        "crps_difference": crps_difference,
        "passed": bool(passed),
    }


def run_gate() -> None:
    """Compare arm C's seeds 0 to 2 at the gate refit and write `gate.json`."""
    paths.check_imports(attributes=score.IMPORTED_ATTRIBUTES)
    layout = score.build_layout(refits=[paths.GATE_REFIT], smoke=False)[0]
    results = []
    for seed in paths.STORED_SEEDS:
        result = compare(seed=seed, layout=layout)
        results.append(result)
        print(json.dumps(result), flush=True)
    passed = all(r["passed"] for r in results)
    report = {
        "refit": paths.GATE_REFIT,
        "quantile_tolerance": paths.GATE_QUANTILE_TOLERANCE,
        "crps_tolerance": paths.GATE_CRPS_TOLERANCE,
        "code_sha256": paths.code_sha256(),
        "passed": passed,
        "use_stored": passed,
        "seeds": results,
    }
    paths.GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.GATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.rename(paths.GATE_PATH)
    print(f"replay gate: {'PASSED' if passed else 'FAILED'}", flush=True)
    if not passed:
        sys.exit(paths.EXIT_GATE)


def main() -> None:
    """Run the gate, or verify `gate.json`; record any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        paths.require_gate()
        print("gate.json passed with the current code", flush=True)
        return
    try:
        run_gate()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="gate", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
