"""Experiment 808: build experiment 792's ENS input rows for the runs of 2026-11-25 to 2026-11-30.

A thin wrapper around the unedited `e00792_inputs.main`. It moves `GRID_END` in experiment 792's
common module to 2026-12-18, so the half-hours that end up to 348 hours after the 2026-11-30 run
are on the sun grid, and then runs the builder with `--out-dir` set to experiment 808's folder.
The overlap with the stored runs (2026-11-25 to 2026-11-27) is compared by `e00808_ens_merge.py`.

    PYTHONPATH=<folders of experiments 666, 742, 743, 745, and 792> OMP_NUM_THREADS=1 \
        .venv/bin/python e00808_ens_extras.py --init-from 2026-11-25 --init-to 2026-11-30 \
        --out-dir <folder>
"""

import sys
from datetime import UTC, datetime

import e00792_common as paths
import e00792_inputs as builder

paths.GRID_END = datetime(2026, 12, 18, tzinfo=UTC)  # ty: ignore[invalid-assignment]

if __name__ == "__main__":
    paths.guarded_main(builder.main)
    sys.exit(0)
