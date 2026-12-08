"""Experiment 774: run one chain script of experiment 677 with arm B of experiment 704 and this experiment's inputs.

Usage: python e00774_run.py SCRIPT_PATH [args]; `SCRIPT_PATH` is relative to `ml-experiments/` (glob
allowed). Environment: `E00704_ARM=drop`, `E00774_REFIT_TIME`, and the variables of `chain774.sh`.
`e00704_arm` is imported first so that its patch wraps the fold modules, then `e00774_redirect`
moves its table folder.
"""

import runpy
import sys
from pathlib import Path

import e00704_arm  # noqa: F401  (installs arm B)
import e00774_redirect  # noqa: F401  (points the readers at this experiment's inputs)

script = next(Path(__file__).resolve().parents[1].glob(sys.argv[1]))
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
