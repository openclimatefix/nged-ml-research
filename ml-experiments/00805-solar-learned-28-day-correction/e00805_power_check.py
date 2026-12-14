"""Experiment 805 power check: interval half-widths of the contrasts that the plan's bars rest on.

Reads experiment 795's stored E0 tables and builds E0B with experiment 795's own code, fits nothing,
and runs experiment 795's month-block bootstrap on E0 and E0B. The half-widths show which gains the
registered bars can resolve before any combiner exists.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795> \
        .venv/bin/python ml-experiments/00805-*/e00805_power_check.py
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00792_score as e792
import e00795_common as paths
import e00795_score as e795
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00805-solar-learned-28-day-correction" / "scores"
LEVELS: Final[tuple[float, ...]] = (95.0, 97.5, 98.75)


def main() -> None:
    """Write the half-widths of E0 minus E0B over Y and D at three levels."""
    seeds = e795.finished_seeds(families=("E0",))
    source = e795.ArmSource(seeds=seeds, with_e0s=False)
    months = list(paths.Y_MONTHS)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=pv_sites()["site"].to_list())
    keep = ("E0", "E0B")
    source.tables = {arm: source.tables[arm] for arm in keep}
    source.arms = keep
    rows = e795.add_statistics(rows=rows, source=source, months=months)
    stats = e795.Contrasts(rows=rows, arms=keep)
    result: dict[str, dict] = {}
    for name, block in (("Y", paths.Y_MONTHS), ("D", paths.D_MONTHS)):
        pos = stats.pos(months=block)
        for level in LEVELS:
            for stat in ("bias", "abs", "crps"):
                facts = stats.facts(fn=stats.diff("E0", "E0B", stat, pos), level=level)
                half = (facts["interval"][1] - facts["interval"][0]) / 2.0
                result[f"{name}_{stat}_{level}"] = {**facts, "half_width": half}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "power_check.json").write_text(json.dumps(result, indent=2))
    for key, value in result.items():
        print(key, round(value["point"], 3), round(value["half_width"], 3), flush=True)


if __name__ == "__main__":
    main()
