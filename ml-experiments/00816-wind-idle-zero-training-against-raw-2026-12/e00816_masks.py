"""Build the idle mask as of 2026-11-01, which experiment 784 never stored.

Experiment 784 stored the as-of masks of 2025-11-01 to 2026-10-01 and 2026-12-01. Arm Z needs the
mask of every refit, so this script builds the missing one with experiment 784's own `build_mask`
(rule R0 of experiment 210, fitted on the half-hours before the refit that ERA5 covers, stopping 5
days earlier) and writes it to this experiment's folder. Run with experiment 210's folder on
`PYTHONPATH`:

    PYTHONPATH=ml-experiments/00210-wind-idle-noise-mva-artefact:ml-experiments/00784-<slug> \
        .venv/bin/python ml-experiments/00816-*/e00816_masks.py --as-of 2026-11-01
"""

import argparse
import json
from datetime import UTC, datetime

import e00784_masks as masks  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00816_common as paths


def main() -> None:
    """Build and store one as-of mask, refusing to overwrite an existing one."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--as-of", required=True, type=lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC)
    )
    args = parser.parse_args()
    target = paths.mask_path(refit=args.as_of)
    if target.exists():
        msg = f"{target} exists; nothing to build"
        raise FileExistsError(msg)
    joined = masks.joined_power_and_wind(handover_path=masks.EXTENDED_HANDOVER, end=None)
    mask, fits = masks.build_mask(joined=joined, as_of=args.as_of)
    target.parent.mkdir(parents=True, exist_ok=True)
    mask.write_parquet(target)
    (target.parent / "fit.json").write_text(json.dumps(fits, indent=2, default=str))
    last = mask["valid_time"].max()
    print(f"{target}: {mask.height:,} flagged half-hours, last at {last}")
    if not last < args.as_of:
        msg = f"the mask flags a half-hour at {last}, not before {args.as_of}"
        raise AssertionError(msg)


if __name__ == "__main__":
    paths.guarded_main(main)
