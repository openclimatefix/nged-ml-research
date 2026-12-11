"""Compare the mask rebuilt at each monthly refit with the mask built on all the data (H2).

For each monthly refit from 2025-11-01 to 2026-12-01, `e00784_masks.build_mask` fits the idle rule
on the half-hours before the refit. The refit's mask stops 5 days before the refit, where ERA5
ends. The reference, M_final, fits the same rule on every half-hour of ERA5 (to 2026-12-05), and is
cut to the same date as the refit's mask. The script reports, per refit and
pooled over the three farms, the share of M_final's flagged half-hours that the refit's mask also
flags, and the share of the refit's flags that M_final also has.

    PYTHONPATH=ml-experiments/00210-wind-idle-noise-mva-artefact \
        uv run --no-sync python ml-experiments/00784-*/e00784_h2.py
"""

import sys
from datetime import UTC, datetime
from typing import Final

import e00784_masks as masks
import polars as pl

REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2025 + (10 + i) // 12, (10 + i) % 12 + 1, 1, tzinfo=UTC) for i in range(14)
)
"""Day 0 of each month from 2025-11-01 to 2026-12-01."""
KEY: Final[list[str]] = ["time_series_id", "valid_time"]


def main() -> int:
    """Write and print the agreement of each refit's mask with M_final.

    Returns:
        The process exit code.
    """
    joined = masks.joined_power_and_wind(handover_path=masks.EXTENDED_HANDOVER, end=None)
    final, _ = masks.build_mask(joined=joined, as_of=None)
    rows = []
    for refit in REFITS:
        as_of, fits = masks.build_mask(joined=joined, as_of=refit)
        reference = final.filter(pl.col("valid_time") < refit - masks.ERA5_LAG)
        both = as_of.join(reference, on=KEY, how="inner").height
        rows.append(
            {
                "refit": f"{refit:%Y-%m-%d}",
                "n_final": reference.height,
                "n_as_of": as_of.height,
                "share_of_final_also_flagged": both / reference.height,
                "share_of_as_of_also_in_final": both / as_of.height,
                "thresholds_m_s": [fit["threshold_m_s"] for fit in fits],
            }
        )
    table = pl.DataFrame(rows)
    out = masks.EXPERIMENT_DIR / "masks"
    table.write_parquet(out / "h2_agreement.parquet")
    with pl.Config(tbl_rows=30, tbl_width_chars=200):
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
