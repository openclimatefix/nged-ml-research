"""Run one of experiment 740's scripts unchanged, gated on experiment 753's copy of its markers.

Experiment 740's scripts refuse to run unless a review marker in experiment 740's `reviews` folder
records every script's hash as it is now. Experiment 740's data folder is evidence for its merged
page and is not written here. This wrapper points `e00740_common.REVIEWS_DIR` at
`<experiment 753's data folder>/reviews/e740/`, which holds markers in experiment 740's format
written after experiment 753's code review (`code_review.json` before the smoke run,
`smoke_review.json` before the full fits; see `e00753_common.py`), and then runs the script as
`__main__`. The script's own gates, guards, and exit codes are otherwise untouched.

Usage: python e00753_run740.py SCRIPT_PATH [args]
"""

import runpy
import sys
from pathlib import Path

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_common as mine


def main() -> None:
    """Redirect experiment 740's review folder, then run the named script as `__main__`."""
    script = Path(sys.argv[1]).resolve()
    if script.parent != k740.CODE_DIR:
        msg = f"{script} is not one of experiment 740's scripts"
        raise SystemExit(msg)
    k740.REVIEWS_DIR = mine.REVIEWS_DIR / "e740"
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
