"""Experiment 774: run a chain script of experiment 677 with arm B and the new inputs.

Usage: python e00774_run.py SCRIPT_PATH [args]; `SCRIPT_PATH` is relative to `ml-experiments/` (glob
allowed). Environment: `E00704_ARM=drop`, `E00774_REFIT_TIME`, and the variables of `chain774.sh`.
`e00704_arm` is imported first so that its patch wraps the fold modules, then `e00774_redirect`
moves its table folder.
"""

import runpy
import sys
from pathlib import Path

import e00704_arm  # noqa: F401  # ty: ignore[unresolved-import]
import e00774_redirect  # noqa: F401  # ty: ignore[unresolved-import]

script = next(Path(__file__).resolve().parents[1].glob(sys.argv[1]))
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
