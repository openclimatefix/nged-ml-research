# ruff: noqa: E402
"""Check that R2 reproduces experiment 745's PM30, and stop the run if it misses by too much.

The control reads R2's 90 tables (refits 1 to 3, seeds 100 to 129) and PM30's stored 90, both
read-only, and the frozen tolerances, and:

- prints the largest and the mean absolute difference between R2's and PM30's per-seed quantiles
  (MW), at every row and level, table by table;
- rebuilds R2's 30-seed served forecast exactly as `e00777_tolerances.py` rebuilds PM30's (the
  same rows, the same export rule) and scores its daylight CRPS on part 1's 434,600 headline rows
  and its believability share B on the 477 farm-days;
- compares them with PM30's scores on the same rows, the frozen file's `all_seeds_crps` (3.10316,
  part 1's 3.1032 rounded) and `all_seeds_b_percent` (6.71%).

Two bounds, both frozen in `review_markers/frozen_tolerances.json` before any R2 score exists:

- **K5's label.** K5 passes when |R2 - PM30| in daylight CRPS is at most
  `reproduction_tolerance_crps` (4 sqrt(2) seed spreads, 0.0290 points); otherwise the reading of
  K5 is labelled "R2 does not reproduce PM30".
- **The stop.** When |R2 - PM30| exceeds `reproduction_stop_crps` (3 sqrt(2) seed spreads, 0.0218
  points), the script exits with `REPRODUCTION_STOP_EXIT_CODE` (7) and `e00777_phases.sh` starts no
  later phase; the worker messages the manager. The stop threshold is the tighter bound, so a
  deviation between 0.0218 and 0.0290 stops the run although K5's label would pass.

Writes `checks/reproduce.json`, claimed and stamped with the code and the hashes of every input.
A rerun with the same stamp reads that file and exits with the same code.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_reproduce.py
"""

import json
import os
import sys
from pathlib import Path
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00742_export as e742_export
import e00745_common as e745_paths
import e00745_export as e745_export
import e00777_common as paths
import e00777_tolerances as tol
import numpy as np
import polars as pl

OUTPUT: Final[Path] = paths.CHECKS_DIR / "reproduce.json"


def table_differences(*, r2: list[Path], pm30: list[Path]) -> dict[str, float]:
    """Return the largest and the mean absolute quantile difference (MW) over every table pair.

    Args:
        r2: The tables from experiment R2's fit.
        pm30: The tables from the PM30 fit.

    Returns:
        The largest and the mean absolute quantile difference, in MW.

    Raises:
        AssertionError: If a pair's rows differ.
    """
    keys = ["time_series_id", "init_time", "time"]
    largest, total, count = 0.0, 0.0, 0
    for mine, theirs in zip(r2, pm30, strict=True):
        a = pl.read_parquet(mine).sort(keys)
        b = pl.read_parquet(theirs).sort(keys)
        if not a.select(keys).equals(b.select(keys)):
            msg = f"{mine.name}: R2's rows differ from PM30's"
            raise AssertionError(msg)
        gap = np.abs(a.select(common.QUANTILES).to_numpy() - b.select(common.QUANTILES).to_numpy())
        largest = max(largest, float(gap.max()))
        total += float(gap.sum())
        count += gap.size
    return {"max_abs_mw": largest, "mean_abs_mw": total / count}


def decide(*, result: dict[str, object]) -> None:
    """Print the result and exit 7 when it crosses the stop threshold."""
    print(json.dumps(result, indent=2), flush=True)
    if result["stops"]:
        print(
            "R2 misses PM30 by more than the stop threshold; the run stops; tell the manager",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(paths.REPRODUCTION_STOP_EXIT_CODE)


def main() -> None:
    """Score R2 against PM30, write the result, and stop the run if the deviation is too large."""
    if paths.IS_SMOKE:
        print("the reproduction reads R2's 30 real seeds; skipped in the smoke run", flush=True)
        return
    paths.require_marker(phase="reproduce", data_files=(paths.FROZEN_TOLERANCES,))
    frozen_path = paths.DATA_DIR / paths.FROZEN_TOLERANCES
    r2 = tol.fit_files(paths.fit_dir(arm="R2"))
    pm30 = tol.fit_files()
    stamp = e745_paths.code_stamp(
        scripts=[
            paths.CODE_DIR / "e00777_reproduce.py",
            paths.CODE_DIR / "e00777_tolerances.py",
            paths.CODE_DIR / "e00777_common.py",
            Path(common.__file__),
            Path(e745_paths.__file__),
            Path(e745_export.__file__),
            Path(e742_export.__file__),
        ],
        options="inputs="
        + paths.inputs_digest(
            files=[
                *r2,
                *pm30,
                paths.E775_BASE_ROWS_PATH,
                paths.E775_FARM_DAYS_PATH,
                frozen_path,
            ]
        ),
    )
    if not paths.claim_outputs(outputs=[OUTPUT], stamp=stamp):
        print(f"{OUTPUT} exists with this stamp; read it", flush=True)
        decide(result=json.loads(OUTPUT.read_text()))
        return
    frozen = json.loads(frozen_path.read_text())
    tolerance = float(frozen["reproduction_tolerance_crps"])
    stop = float(frozen["reproduction_stop_crps"])
    if not stop < tolerance:
        msg = f"the stop threshold {stop} is not below the tolerance {tolerance}"
        raise AssertionError(msg)
    base = pl.read_parquet(paths.E775_BASE_ROWS_PATH)
    days = pl.read_parquet(paths.E775_FARM_DAYS_PATH)
    cube = tol.build_cube(files=r2, base=base, days=days)
    n = len(tol.SEEDS)
    crps, b = tol.scores(cube=cube, weights=np.full(n, 1.0 / n))
    deviation = crps - float(frozen["all_seeds_crps"])
    result: dict[str, object] = {
        "r2_crps": crps,
        "r2_b_percent": b,
        "pm30_crps": frozen["all_seeds_crps"],
        "pm30_b_percent": frozen["all_seeds_b_percent"],
        "crps_deviation": deviation,
        "b_deviation_points": b - float(frozen["all_seeds_b_percent"]),
        "reproduction_tolerance_crps": tolerance,
        "reproduction_stop_crps": stop,
        "k5_passes": abs(deviation) <= tolerance,
        "stops": abs(deviation) > stop,
        "tables": table_differences(r2=r2, pm30=pm30),
    }
    paths.write_json(path=OUTPUT, payload=result)
    paths.stamp_outputs(outputs=[OUTPUT], stamp=stamp)
    decide(result=result)


if __name__ == "__main__":
    paths.guarded_main(main)
