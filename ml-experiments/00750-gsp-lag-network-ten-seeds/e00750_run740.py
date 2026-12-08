"""Run one of experiment 740's scripts unchanged, gated on experiment 750's copy of its markers.

Experiment 740's scripts refuse to run unless a review marker in experiment 740's `reviews` folder
records every script's hash as it is now. Experiment 740's markers predate commit 04d3c8544,
which added `Args:` sections to docstrings of `e00740_common.py` and `e00740_fit.py`, and commit
a8a43621c, which changed one string literal in `test_e00740_guards.py`. Neither changed the code a
phase runs, but the markers are stale. Experiment 740's data folder is evidence for its merged page
and is not written here. Instead, this wrapper points `e00740_common.REVIEWS_DIR` at
`<experiment 750's data folder>/reviews/e740/`, which holds markers in experiment 740's format
written after experiment 750's code review checked that diff (`code_review.json` before the smoke
run, `smoke_review.json` before the full fits; see `e00750_common.py`), and then runs the script
as `__main__`. The script's own gates, guards, and exit codes are otherwise untouched.

Usage: python e00750_run740.py SCRIPT_PATH [args]
"""

import runpy
import sys
from pathlib import Path

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00750_common as mine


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
