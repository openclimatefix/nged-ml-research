# ruff: noqa: E501
"""Experiment 759: run experiment 677's step-5 chain with an arm's persistent steps patched in.

Usage: `python e00759_run.py SCRIPT_PATH [args]`; `SCRIPT_PATH` is relative to `ml-experiments/`
(for example `00759-*/e00759_k1.py` or `00677-*/e00677_cand.py`, glob allowed), as in experiment
754's `e00754_run.py`. Environment: `E00759_ARM` is `P0`, `P1`, `P1P`, `P1L`, or `P2` (see
`e00759_common.py`). `e00759_chain.sh` runs every Python step through this script.

The script sets `E00704_ARM=drop` and imports `e00704_arm`, which points the input tables at
experiment 704's `trailing437_drop` and zeroes the two CAMS columns in pre-training rows (Primary
NN v1 is CAMS-free). It then installs `e00759_train.install(arm=...)`, which patches experiment 574's
training loop when `e00759_k1.py` calls `e00677_fold.install`. Any exception is written, with its
traceback, to `failures/` and the script exits with code 9.
"""

import argparse
import os
import runpy
import sys
import traceback
from pathlib import Path

os.environ["E00704_ARM"] = "drop"

import e00759_common as paths

ARM = os.environ.get("E00759_ARM", "")
IMPORTED_ATTRIBUTES: tuple[tuple[str, str], ...] = (
    ("e00704_arm", "ARM"),
    ("e00704_arm", "TABLES"),
    ("e00677_fold", "install"),
    ("e00677_fold", "FINAL_MONTH"),
    ("e00759_train", "install"),
    ("e00759_train", "install_into"),
    ("e00759_train", "with_row_context"),
)


def main() -> None:
    """Install the arm's patch, then run the script through `runpy`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("script", help="path relative to ml-experiments/, glob allowed")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments of the script")
    args = parser.parse_args()
    if ARM not in paths.ARMS:
        msg = f"set E00759_ARM to one of {sorted(paths.ARMS)}, not {ARM!r}"
        raise ValueError(msg)
    import e00704_arm  # ty: ignore[unresolved-import]  # noqa: F401  (installs the CAMS patch before the script imports the pipeline)

    paths.check_imports(attributes=IMPORTED_ATTRIBUTES)
    import e00759_train

    e00759_train.install(arm=ARM)  # ty: ignore[invalid-argument-type]
    script = next(Path(__file__).resolve().parents[1].glob(args.script))
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label=f"run_{ARM}_{os.environ.get('E00677_MONTH', '')}", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
