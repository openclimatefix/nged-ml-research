"""Experiment 786 (copy of experiment 774's script): rebuild the raw ensemble-summary matrices.

Rebuilds experiment 677's raw ensemble-summary matrices to the end of 2026-12-22.

Runs `e00677_extend.main` (build or check) with `e00786_redirect` applied, so the matrices are read
from and written to this experiment's data folder.

Usage: python e00786_raw.py {build|check} [SITE ...]
"""

import e00677_extend as ext  # ty: ignore[import-not-found]
import e00786_redirect  # noqa: F401  (points the readers at this experiment's inputs)

if __name__ == "__main__":
    ext.main()
