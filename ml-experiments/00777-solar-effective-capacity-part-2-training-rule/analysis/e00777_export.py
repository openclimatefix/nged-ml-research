# ruff: noqa: E402
"""Write each arm of experiment 777 as a served forecast, with experiment 745's export code.

A served forecast is experiment 745's `served_solar` applied to the arm's per-seed tables: the mean
of the seeds' quantiles level by level, sorted within the row, then zero where the PM inputs'
daylight flag is False or the sun is not above the horizon at the half-hour's midpoint. The layout
is experiment 666's: `time_series_id` (Int8), `valid_time`, `nwp_init_time`,
`power_fcst_init_time`, and the 11 quantiles as Float32 MW, on the runs the tables cover (every
00 UTC run from 2025-11-01 to the last origin of refit 3), with valid times past 2026-06-30
included; the scorer drops them.

The arms and their seeds:

- R2, TA, PA, and PB on seeds 100 to 129 (`served/<arm>/solar.parquet`);
- C, D, E, F, PD, and PE on seeds 100 to 119;
- `R2-20` and `PA-20`: R2 and PA on seeds 100 to 119, the references of the 20-seed set.

An arm whose tables are not complete at all three refits for every seed is skipped with a message,
so the script can run while later arms fit; rerun it once they finish. Each output is claimed and
stamped with this script, the shared modules, and the hash of every table it reads, so a rerun
keeps an output whose inputs have not changed and refuses one whose inputs have.

Peak memory is about 7.5 GB, measured on R2: one 30-seed arm's 11 million table rows, their seed
mean, and the daylight flags of the PM inputs. The arms are written one at a time.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 743, 745, 775, and 777 folders>:<777 folder>/analysis \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/analysis/e00777_export.py [--arms R2 TA] \
        [--check-dir <a scratch folder>]

`--check-dir` writes the exports to `<folder>/served/` without the review marker, a claim, a stamp,
or a failure record, to check the code path; the scorer and the charts read the same folder.
"""

import argparse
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
import e00777_analysis_common as analysis
import e00777_common as paths
import polars as pl

e745_paths.require_attributes(
    required={
        e745_export: ("served_solar", "daylight_flags"),
        e745_paths: ("code_stamp",),
        paths: ("claim_outputs", "stamp_outputs", "inputs_digest", "require_marker"),
    }
)

EXPORTS: Final[dict[str, tuple[str, tuple[int, ...]]]] = {
    **{arm: (arm, analysis.CUBE_SEEDS[arm]) for arm in analysis.ARMS},
    "R2-20": ("R2", analysis.SEEDS_20),
    "PA-20": ("PA", analysis.SEEDS_20),
}
"""Each export's name, the arm whose tables it reads, and the seeds it averages."""
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    analysis.ANALYSIS_DIR / "e00777_analysis_common.py",
    paths.CODE_DIR / "e00777_common.py",
    Path(e745_export.__file__),
    Path(e742_export.__file__),
    Path(common.__file__),
)
MARKER_FILES: Final[tuple[str, ...]] = (
    "analysis/e00777_export.py",
    "analysis/e00777_analysis_common.py",
)
"""The analysis files the `export` review marker must hash, beside the fit folder's files."""


def served_path(name: str) -> Path:
    """Return the served forecast of one export."""
    return analysis.FOLDERS.served / name / "solar.parquet"


def export(*, name: str, flags: pl.DataFrame) -> None:
    """Write one export, or say why it is skipped."""
    arm, seeds = EXPORTS[name]
    complete = analysis.complete_seeds(arm=arm, seeds=seeds)
    if complete != seeds:
        print(
            f"{name}: {len(complete)} of {len(seeds)} seeds complete at all three refits; skipped",
            flush=True,
        )
        return
    files = analysis.table_files(arm=arm, seeds=seeds)
    output = served_path(name)
    stamp = e745_paths.code_stamp(
        scripts=SCRIPTS,
        options=f"export={name} seeds={seeds[0]}-{seeds[-1]} inputs="
        + paths.inputs_digest(files=files),
    )
    if not analysis.FOLDERS.check and not paths.claim_outputs(outputs=[output], stamp=stamp):
        print(f"{name}: {output} exists with this stamp; kept", flush=True)
        return
    frame = e745_export.served_solar(files=files, flags=flags, full_year=False)
    paths.write_parquet(path=output, frame=frame)
    if not analysis.FOLDERS.check:
        paths.stamp_outputs(outputs=[output], stamp=stamp)
    print(f"{name}: {frame.height:,} rows from {len(files)} tables", flush=True)


def main() -> None:
    """Write every requested export whose tables are complete."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=list(EXPORTS), default=list(EXPORTS))
    parser.add_argument("--check-dir", type=Path, default=None)
    args = parser.parse_args()
    if paths.IS_SMOKE:
        parser.error("the analysis reads part 1's headline rows; run without E00777_DATA_DIR")
    if args.check_dir is not None:
        analysis.use_check_dir(args.check_dir)
    else:
        paths.require_marker(phase="export", data_files=MARKER_FILES)
    flags = e745_export.daylight_flags(folder=paths.PM_INPUTS_DIR, column="daylight")
    for name in args.arms:
        export(name=name, flags=flags)


if __name__ == "__main__":
    if "--check-dir" in sys.argv:
        main()
    else:
        paths.guarded_main(main)
