r"""Experiment 803: the look-ahead checks that 803 adds to experiment 799's.

Experiment 799's `e00799_lookahead.py` checks every input row against the origin and the training
targets against the fold's cutoff; 803 reads 799's tables, so those reports are the base. This
script adds the three checks of the plan:

(a) **Blocks.** For every fold and every out-of-fold group, no row that the out-of-fold network
    trains on lies in its held block or the embargo days around it, and the blocks cover every
    local date exactly once. Pure date logic; needs no data.
(b) **Provenance of stage 2's inputs.** Every stage 2 input row comes from a network that did not
    train on that row's target day. Shown by (a) for the out-of-fold forecasts; the joint
    training (`H3`) and `H1-ins` read in-sample forecasts by design, and the page says so.
(c) **Canary.** Run one pair twice on a month before the first scored month, once as it is and
    once with the test month's targets replaced by random values, and compare every stored test
    forecast: any difference means a forecast read a test-month target.

```bash
PYTHONPATH=$(python ml-experiments/00803-*/e00803_paths.py) .venv/bin/python \\
    ml-experiments/00803-*/e00803_lookahead.py blocks
PYTHONPATH=... .venv/bin/python ml-experiments/00803-*/e00803_lookahead.py canary --month 2022-06
```

Each prints its findings and exits non-zero on a violation, and writes `lookahead/<name>.json`
under the output root.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl
from e00803_gate import SCRATCH_DIR, code_fingerprint, experiment_dir, write_atomic
from e00803_oof import drop_group, in_embargo, oof_group
from e00803_paths import CODE_DIR, pythonpath
from e00803_settings import (
    ARM_BY_NAME,
    HELD_WEEK_ANCHOR,
    OOF_EMBARGO_DAYS,
    OOF_GROUP_LADDER,
    OOF_GROUPS,
    RUN,
)

EXIT_VIOLATION: Final[int] = 1
QUANTILES: Final[tuple[str, ...]] = (
    "q01",
    "q05",
    "q10",
    "q25",
    "q40",
    "q50",
    "q60",
    "q75",
    "q90",
    "q95",
    "q99",
)


def check_blocks(*, first: date, last: date, n_groups: int = OOF_GROUPS) -> dict[str, int]:
    """Check (a) over a date range with `n_groups` out-of-fold groups; return the violations."""
    dates = pl.DataFrame(
        {"local_date": [first + timedelta(days=i) for i in range((last - first).days + 1)]}
    )
    violations = {"trained_on_held_block": 0, "trained_in_embargo": 0, "date_in_no_group": 0}
    groups = dates.select(g=oof_group(dates=pl.col("local_date"), groups=n_groups))["g"]
    violations["date_in_no_group"] = int(((groups < 0) | (groups >= n_groups)).sum())
    for group in range(n_groups):
        kept = drop_group(frame=dates, group=group, groups=n_groups)
        violations["trained_on_held_block"] += int(
            kept.select(g=oof_group(dates=pl.col("local_date"), groups=n_groups))["g"]
            .eq(group)
            .sum()
        )
        violations["trained_in_embargo"] += int(
            kept.select(e=in_embargo(dates=pl.col("local_date"), group=group, groups=n_groups))[
                "e"
            ].sum()
        )
    return violations


def run_blocks() -> int:
    """Run check (a) on every fold's training range; return the exit code."""
    report: dict[str, dict[str, int]] = {}
    bad = 0
    for month in RUN.country.dev_months:
        year, number = (int(part) for part in month.split("-"))
        cutoff = date(year, number, 1) - timedelta(days=3)
        for n_groups in OOF_GROUP_LADDER:
            found = check_blocks(first=RUN.ens_first_day, last=cutoff, n_groups=n_groups)
            report[f"{month}_{n_groups}groups"] = found
            bad += sum(found.values())
    print(
        f"Check (a): {len(report)} folds, {bad} violations; embargo {OOF_EMBARGO_DAYS} days.",
        flush=True,
    )
    write_atomic(
        path=experiment_dir() / "lookahead" / "blocks.json",
        text=json.dumps(
            {
                "violations": bad,
                "folds": report,
                "anchor": str(HELD_WEEK_ANCHOR),
                "fingerprint": code_fingerprint(),
            }
        ),
    )
    return EXIT_VIOLATION if bad else 0


def run_canary(*, month: str, arms: str) -> int:
    """Run check (c): one pair as it is and once with scrambled test targets; compare forecasts."""
    outputs = []
    for label, extra in (("plain", []), ("scrambled", ["--canary"])):
        folder = SCRATCH_DIR / f"e00803_canary_{label}"
        command = [
            sys.executable,
            str(CODE_DIR / "e00803_chain.py"),
            "--month",
            month,
            "--seed",
            "0",
            "--arms",
            arms,
            "--smoke",
            "--smoke-dir",
            str(folder),
            "--forecast-test",
            "--max-epochs",
            "1",
            "--limit-days",
            "500",
            *extra,
        ]
        done = subprocess.run(command, env=os.environ | {"PYTHONPATH": pythonpath()}, check=False)
        if done.returncode:
            print(f"Canary run {label} exited {done.returncode}.", file=sys.stderr)
            return EXIT_VIOLATION
        outputs.append(folder / "pairs" / month / "s0")
    worst = 0.0
    for arm in [*arms.split(","), "stage1"]:
        frames = [
            pl.read_parquet(folder / arm / "predictions.parquet")
            .filter(pl.col("row_kind") == "test")
            .sort("series_id", "time")
            for folder in outputs
        ]
        if frames[0].height != frames[1].height or frames[0].height == 0:
            print(f"Canary: {arm} has {frames[0].height} and {frames[1].height} test rows.")
            return EXIT_VIOLATION
        for column in QUANTILES:
            worst = max(
                worst,
                float(np.abs(frames[0][column].to_numpy() - frames[1][column].to_numpy()).max()),
            )
    print(f"Check (c): largest change in any stored test quantile is {worst:.6g} MW.", flush=True)
    write_atomic(
        path=experiment_dir() / "lookahead" / "canary.json",
        text=json.dumps(
            {
                "max_change_mw": worst,
                "violation": worst > 1e-3,
                "fingerprint": code_fingerprint(),
            }
        ),
    )
    return EXIT_VIOLATION if worst > 1e-3 else 0


def main() -> None:
    """Run a check from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["blocks", "canary"])
    parser.add_argument("--month", default="2022-06")
    parser.add_argument("--arms", default=",".join(ARM_BY_NAME))
    args = parser.parse_args()
    sys.exit(
        run_blocks() if args.check == "blocks" else run_canary(month=args.month, arms=args.arms)
    )


if __name__ == "__main__":
    main()
