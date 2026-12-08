"""Experiment 770: set the number of series of experiment 713's network to 2.

Experiment 713 hard-codes 16 Primaries in `e00713_model.N_PRIMARIES` and `e00713_batch.N_PRIMARIES`.
Every script of this experiment that builds a network or a batch imports this module first. It sets
the two constants to 2 (series 28 is row 0 and series 27 is row 1, the order of the GSP group's
pool), and asserts that every reader of the constant, in the closure of experiments 713, 716, and
725, now reads 2. A module of the closure that read the constant by name and is not listed here
would still build 16 rows, and the assertion would not see it, so `PATCHED_MODULES` is the complete
list of the modules the experiment imports that define `N_PRIMARIES`, found with
`grep -n N_PRIMARIES` over the three folders.
"""

import importlib
from types import ModuleType
from typing import Final

N_SERIES: Final[int] = 2
PATCHED_MODULES: Final[tuple[str, ...]] = ("e00713_model", "e00713_batch")
"""The modules of the closure that define `N_PRIMARIES`.

Experiment 716's attention-extraction script defines its own copy; this experiment does not import
it. Experiment 713's inputs and train modules and experiment 716's model read `bt.N_PRIMARIES` and
`mdl.N_PRIMARIES` when they build, so patching the two definitions reaches them.
"""
DEPENDENT_READERS: Final[tuple[tuple[str, str], ...]] = (
    ("e00713_train", "bt"),
    ("e00713_inputs", "bt"),
    ("e00716_model", "mdl"),
)
"""(module, alias) pairs that read the constant through an imported module."""


def apply() -> None:
    """Set `N_PRIMARIES` to 2 on every patched module and assert that every reader sees 2."""
    for name in PATCHED_MODULES:
        module = importlib.import_module(name)
        module.N_PRIMARIES = N_SERIES  # ty: ignore[invalid-assignment, unresolved-attribute]
    assert_patched()


def assert_patched() -> None:
    """Assert that every definition and every dependent reader reads 2."""
    for name in PATCHED_MODULES:
        module = importlib.import_module(name)
        if module.N_PRIMARIES != N_SERIES:
            msg = f"{name}.N_PRIMARIES is {module.N_PRIMARIES}, not {N_SERIES}"
            raise AssertionError(msg)
    for name, alias in DEPENDENT_READERS:
        module = importlib.import_module(name)
        target: ModuleType = getattr(module, alias)
        if target.N_PRIMARIES != N_SERIES:
            msg = f"{name} reads {alias}.N_PRIMARIES = {target.N_PRIMARIES}, not {N_SERIES}"
            raise AssertionError(msg)


apply()
