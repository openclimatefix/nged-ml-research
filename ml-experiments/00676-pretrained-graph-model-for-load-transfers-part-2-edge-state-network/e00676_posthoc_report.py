"""Experiment 676, Part A: per-cell shares of the post hoc hybrids (experiment 678's report code)."""

# ruff: noqa: E501

from __future__ import annotations

import e00678_report as rep  # ty: ignore[import-not-found]
from e00676_posthoc import base

rep.OUT = base.OUT
if __name__ == "__main__":
    rep.main()
