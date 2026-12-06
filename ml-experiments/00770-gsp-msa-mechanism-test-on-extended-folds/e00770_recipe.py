"""Experiment 770: the recipe constants that decide a fit's states.

The step arms' draws, the power caps, the history ages, the pass counts, and the stage 2 window live
here, apart from `e00770_common.py`, so that `code_hash` covers them and a change to a path, a gate,
or the time log does not invalidate finished fits.
"""

from typing import Final

STEP_PROB: Final[float] = 0.3
STEP_DEPTH_RANGE: Final[tuple[float, float]] = (0.03, 0.30)
"""Step depth as a share of effective capacity, before the random sign."""
POWER_CAP_STEPS: Final[int] = 48
"""Experiment 713's cap: a reading is visible only this many half-hours before the native origin."""
FRESH_CAP_STEPS: Final[int] = 7
"""M0f's cap: the newest visible reading is 3.5 hours old at the 09:00 UTC native origin."""
DEFAULT_FIRST_AGE: Final[int] = 2
"""The age (days) of the newest history row of every arm but M0f."""
FRESH_FIRST_AGE: Final[int] = 1
"""M0f's newest history row has age 1: with a 3.5-hour cap its first 36 half-hours are visible."""
WARMUP_PASSES: Final[int] = 3
MAX_PASSES: Final[int] = 120
PATIENCE: Final[int] = 8
STAGE2_WINDOW_DAYS: Final[int] = 730
