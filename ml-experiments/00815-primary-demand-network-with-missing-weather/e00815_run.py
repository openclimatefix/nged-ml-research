"""Experiment 815 (copy of experiment 786's `e00786_run.py`): run a chain script of experiment 677.

Runs the script with arm B and the new inputs.

Usage: python e00815_run.py SCRIPT_PATH [args]; `SCRIPT_PATH` is relative to `ml-experiments/` (glob
allowed). Environment: `E00704_ARM=drop`, `E00815_ARM`, and the variables of `chain815.sh`.
`e00704_arm` is imported first so that its patch wraps the fold modules, then `e00815_redirect`
moves its table folder.
"""

import runpy
import sys
from pathlib import Path

import e00704_arm  # noqa: F401  # ty: ignore[import-not-found]
import e00815_redirect  # noqa: F401  # ty: ignore[import-not-found]

script = next(Path(__file__).resolve().parents[1].glob(sys.argv[1]))
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
