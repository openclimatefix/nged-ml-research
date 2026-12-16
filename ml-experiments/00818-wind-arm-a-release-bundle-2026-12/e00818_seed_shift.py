# ruff: noqa: E402
"""Measure how much the number of seeds shifts coverage, on experiment 811's stored fits.

Experiment 811 stored 20 seeds at every development refit (arm WS, full-weather rows). The release
averages 20 seeds, and the development fits of this experiment average 5. This script reads the
eight development refits (2025-11-01 to 2026-06-01) at experiment 811's k = 1.20, computes the
share of readings inside the 5-95% band from the first 5 seeds and from all 20, and writes
`seed_shift.json` with the difference (20 seeds minus 5 seeds). The choice of k
shifts its target by that difference. It reads no held-out row and fits nothing.

```bash
PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811, 00814, and 00818 folders> OMP_NUM_THREADS=1 \
    taskset -c 8-13 .venv/bin/python ml-experiments/00818-*/e00818_seed_shift.py
```
"""

import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00811_calibration as calibration  # ty: ignore[import-not-found]  # folder on PYTHONPATH
import e00811_common as base  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00814_scoring as scoring  # ty: ignore[import-not-found]
import e00818_common as paths
import numpy as np
from studies.pv_dataset import wind_sites

OUT = paths.DATA_DIR / "seed_shift.json"


def main() -> None:
    """Write the share inside the band for 5 and 20 seeds, and their difference."""
    if OUT.exists():
        msg = f"{OUT} exists"
        raise FileExistsError(msg)
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=base.features_dir(inputs="WS"))
    inside_dev, inside20, rows_total = 0.0, 0.0, 0
    for refit in paths.DEV_REFITS:
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
        )
        actual = np.clip(
            rows["power"].to_numpy() / calibration.new_mw_of(rows=rows, cap=cap), 0, None
        )
        for seeds, label in ((paths.DEV_SEEDS, "dev"), (paths.SHIFT_SEEDS, "20")):
            states = calibration.load_states(arm="WS", refit=refit, seeds=seeds)
            fcst = calibration.forecast_rows(
                rows=rows,
                cap=cap,
                states=states,
                k=paths.K_FULL_WEATHER,
                cap_multiple=paths.CAP,
                sites=sites,
            )
            inside = float(
                ((actual >= fcst[:, scoring.Q05]) & (actual <= fcst[:, scoring.Q95])).sum()
            )
            if label == "dev":
                inside_dev += inside
            else:
                inside20 += inside
        rows_total += rows.height
        print(f"refit {refit:%Y-%m-%d}: {rows.height:,} rows", flush=True)
    record = {
        "rows": rows_total,
        "inside_dev_seeds": inside_dev / rows_total,
        "inside_20_seeds": inside20 / rows_total,
        "shift_20_minus_dev_seeds": (inside20 - inside_dev) / rows_total,
        "k": paths.K_FULL_WEATHER,
        "refits": [f"{r:%Y-%m-%d}" for r in paths.DEV_REFITS],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2))
    print(record, flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
