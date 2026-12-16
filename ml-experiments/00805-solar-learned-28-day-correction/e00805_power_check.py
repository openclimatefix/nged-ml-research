"""Experiment 805 power check: interval half-widths of the contrasts that the plan's bars rest on.

Reads experiment 795's stored E0 tables and builds E0B with experiment 795's own code, builds a
shrunk proxy of the combiner (E0 times the square root of E0B's ratio, `E0H`), reads experiment
796's E0R (E0 with a trailing spread scaling), fits nothing, and runs experiment 795's month-block
bootstrap with RNG seed 805. The half-widths show which gains the registered bars can resolve before
any combiner exists, and the monthly CRPS of E0 fixes the extra-refit flag and drop thresholds.

    PYTHONPATH=<folders of experiments 666, 742, 744, 745, 782, 788, 791, 792, 795, 796, and 805> \
        .venv/bin/python ml-experiments/00805-*/e00805_power_check.py
"""

import json

import e00792_score as e792
import e00795_common as paths
import e00795_score as e795
import e00805_common as p805
import e00805_score as score
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

LEVELS = (95.0, 97.5)


def main() -> None:
    """Write the half-widths of the proxy contrasts over Y and D, and E0's monthly CRPS."""
    seeds = list(p805.SEEDS_795)
    e0 = {r: e795.served(family="E0", refit=r, seeds=seeds) for r in paths.REFITS}
    ratios = e795.trailing_ratios(tables=list(e0.values()))
    half = ratios.with_columns(ratio=pl.col("ratio").sqrt())
    months = list(paths.Y_MONTHS)
    refits = [p805.month_start(month=m) for m in months]
    tables = {
        "E0": {r: e0[r] for r in refits},
        "E0B": {r: e795.corrected(table=e0[r], ratios=ratios) for r in refits},
        "L": {r: e795.corrected(table=e0[r], ratios=half) for r in refits},
        "E0R": {
            r: pl.read_parquet(score.E0R_DIR / f"refit={r:%Y-%m-%d}.parquet").select(
                *e795.KEYS, "new_mw", "mean_mw", *e795.common.QUANTILES
            )
            for r in refits
        },
    }
    rows = e792.base_rows(refits=refits, sites=pv_sites()["site"].to_list())
    source = e795.TableSet(tables=tables)
    rows = e795.add_statistics(rows=rows, source=source, months=months)
    stats = e795.Contrasts(rows=rows, arms=source.arms)
    result: dict[str, object] = {"note": "arm L here is E0 times the square root of E0B's ratio"}
    for other in ("E0", "E0B", "E0R"):
        for name, block in (("Y", paths.Y_MONTHS), ("D", paths.D_MONTHS)):
            pos = stats.pos(months=block)
            for level in LEVELS:
                for stat in ("bias", "abs", "crps"):
                    facts = stats.facts(fn=stats.diff(other, "L", stat, pos), level=level)
                    width = (facts["interval"][1] - facts["interval"][0]) / 2.0
                    result[f"{other}_minus_Lhalf_{name}_{stat}_{level}"] = {
                        **facts,
                        "half_width": width,
                    }
    crps = {}
    for month, refit in zip(months, refits, strict=True):
        r = rows.filter(pl.col("month_start") == month)
        stats_r = e792.arm_statistics(rows=r, served=e0[refit])
        crps[f"{month:%Y-%m}"] = float(stats_r.select(pl.col("crps").mean()).item())
    result["monthly_crps_E0"] = crps
    result["median_monthly_crps_E0"] = float(np.median(list(crps.values())))
    p805.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (p805.SCORE_DIR / "power_check.json").write_text(json.dumps(result, indent=2, default=str))
    for key, value in result.items():
        if isinstance(value, dict) and "point" in value:
            print(key, round(value["point"], 3), round(value["half_width"], 3), flush=True)
    print("median monthly CRPS of E0", result["median_monthly_crps_E0"], crps, flush=True)


if __name__ == "__main__":
    main()
