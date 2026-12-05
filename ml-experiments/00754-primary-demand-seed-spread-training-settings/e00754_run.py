"""Experiment 754: run experiment 677's step-5 chain with an arm's stage-1 settings patched in.

Usage: `python e00754_run.py SCRIPT_PATH [args]`; `SCRIPT_PATH` is relative to `ml-experiments/`
(for example `00677-*/e00677_k1.py`, glob allowed), as in experiment 704's `e00704_run.py`.
Environment: `E00754_ARM` is `C`, `CD`, `LQ`, or `PF` (see `e00754_common.py`).

The script sets `E00704_ARM=drop` and imports `e00704_arm`, which points the input tables at
experiment 704's `trailing437_drop` and zeroes the two CAMS columns in pre-training rows. It then
installs `e00754_train.install(arm=...)`, which patches experiment 574's training loop when
`e00677_k1.py` calls `e00677_fold.install`. Any exception is written, with its traceback, to
`failures/` and the script exits with code 9.
"""

import os
import runpy
import sys
import traceback
from pathlib import Path

os.environ["E00704_ARM"] = "drop"

import e00754_common as paths

ARM = os.environ.get("E00754_ARM", "")
IMPORTED_ATTRIBUTES: tuple[tuple[str, str], ...] = (
    ("e00704_arm", "ARM"),
    ("e00704_arm", "TABLES"),
    ("e00677_fold", "install"),
    ("e00677_fold", "FINAL_MONTH"),
    ("e00754_train", "install"),
    ("e00754_train", "install_into"),
)


def main() -> None:
    """Install the arm's patch, then run the chain script through `runpy`."""
    if ARM not in paths.ARMS:
        msg = f"set E00754_ARM to one of {sorted(paths.ARMS)}, not {ARM!r}"
        raise SystemExit(msg)
    import e00704_arm  # ty: ignore[unresolved-import]  # noqa: F401  (installs the CAMS patch before the script imports the pipeline)

    paths.check_imports(attributes=IMPORTED_ATTRIBUTES)
    import e00754_train

    e00754_train.install(arm=ARM)  # ty: ignore[invalid-argument-type]
    script = next(Path(__file__).resolve().parents[1].glob(sys.argv[1]))
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label=f"run_{ARM}_{os.environ.get('E00677_MONTH', '')}", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
