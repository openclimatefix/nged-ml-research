"""Experiment 774: rebuild experiment 677's raw ensemble-summary matrices to the end of 2026-12-22.

Runs `e00677_extend.main` (build or check) with `e00774_redirect` applied, so the matrices are read
from and written to this experiment's data folder.

Usage: python e00774_raw.py {build|check} [SITE ...]
"""

import e00677_extend as ext  # ty: ignore[unresolved-import]
import e00774_redirect  # noqa: F401  (points the readers at this experiment's inputs)

if __name__ == "__main__":
    ext.main()
