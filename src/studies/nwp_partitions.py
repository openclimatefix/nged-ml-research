"""The folder name of one run in the `NWP` Delta table, as the table's store writes it today.

The `NWP` table is partitioned by `nwp_model_id` and `init_time`. With deltalake 1.7 the folder of
a daily 00:00 UTC run is `init_time=2024-04-01T00%3A00%3A00.000000Z`, with the colons
percent-encoded. Earlier stores wrote `init_time=2024-04-01%2000%3A00%3A00.000000`. Experiment
scripts that read the parquet files of one run build the folder name here, so one function changes
if the format changes again.
"""

import re
from datetime import date
from typing import Final

INIT_TIME_FOLDER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"init_time=(\d{4}-\d{2}-\d{2})T00%3A00%3A00\.000000Z"
)
"""Matches the folder name of a 00:00 UTC run, and captures the run's date."""


def init_time_stamp(*, run: date) -> str:
    """Return the part of a 00:00 UTC run's folder name after `init_time=`.

    Args:
        run: The run's date or datetime. Only the date is used, because every run is at 00:00 UTC.

    Returns:
        The stamp, for example `2024-04-01T00%3A00%3A00.000000Z`.
    """
    return f"{run:%Y-%m-%d}T00%3A00%3A00.000000Z"


def init_time_folder_name(*, run: date) -> str:
    """Return the folder name of a 00:00 UTC run, for example `init_time=2024-04-01T00%3A00...Z`."""
    return f"init_time={init_time_stamp(run=run)}"
