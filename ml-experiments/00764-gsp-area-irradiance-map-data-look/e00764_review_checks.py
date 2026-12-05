# ruff: noqa: E501
"""Experiment 764 step 11: checks added after the results review (CPU, read only).

Writes `<DATA_DIR>/review_checks.json` with, per series:

- `per_month_primary`: the RMSE difference (area mean minus one pixel) in the primary stratum for
  each month that holds its rows, with the row count;
- `bias_share`: the share of the squared-error difference between the two models in the primary
  stratum that comes from the difference of their squared mean errors;
- `planted_recovery`: for the planted-register test, the rank and Pearson correlations of the
  recovered weights with the planted ones, raw and after one-pixel smoothing, and the share of the
  recovered weight on the pixels that hold planted capacity, beside the same share of the real
  map and of a uniform map;
- `penalty_at_top`: the number of folds in which each map model's penalty is the largest of the
  six values;
- `sign_check`: the mean power at 11:00 to 13:00 UTC and at night (23:00 to 03:00) in June and July
  from 2025.

Usage: python e00764_review_checks.py
"""

import json

import e00764_common as k
import e00764_score as sc
import numpy as np
from e00764_checks import neighbours
from scipy.stats import pearsonr, spearmanr


def main() -> None:
    """Compute the checks."""
    out: dict = {}
    for series in k.SERIES:
        d = np.load(k.DATA_DIR / "fits" / "main" / f"series_{series}.npz")
        meta = json.loads((k.DATA_DIR / "fits" / "main" / f"series_{series}.json").read_text())
        z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
        mask = sc.strata_masks(series=series, time_end=d["time_end"])["sunny_input"]
        group = d["group"]
        ea = d["pred_area"] - d["y"]
        ep = d["pred_pixel"] - d["y"]
        per_month = {}
        for g in np.unique(group[mask]):
            sel = mask & (group == g)
            per_month[str(1970 + int(g) // 12) + "-" + f"{int(g) % 12 + 1:02d}"] = {
                "rows": int(sel.sum()),
                "rmse_area": float(np.sqrt(np.mean(ea[sel] ** 2))),
                "rmse_pixel": float(np.sqrt(np.mean(ep[sel] ** 2))),
            }
        diff_sq = np.mean(ea[mask] ** 2) - np.mean(ep[mask] ** 2)
        bias_part = np.mean(ea[mask]) ** 2 - np.mean(ep[mask]) ** 2
        n_in = meta["n_inside"]
        repd = np.load(k.DATA_DIR / "repd" / f"series_{series}.npz")["capacity_mw"][:n_in]
        known = np.load(k.DATA_DIR / "fits" / "known_repd" / f"series_{series}.npz")
        folds = sorted(
            {
                int(n.rsplit("_", 1)[1])
                for n in known.files
                if n.startswith("w_map_") and "year" not in n and "ring" not in n
            }
        )
        rec = np.mean([known[f"w_map_{g}"] for g in folds], axis=0)
        real = np.mean([d[f"w_map_{g}"] for g in folds], axis=0)
        w = neighbours(lat=z["pixel_lat"], lon=z["pixel_lon"])
        has = repd > 0
        out[str(series)] = {
            "per_month_primary": per_month,
            "bias_share": float(bias_part / diff_sq) if diff_sq else None,
            "planted_recovery": {
                "spearman_raw": float(spearmanr(rec, repd).statistic),
                "pearson_raw": float(pearsonr(rec, repd).statistic),
                "spearman_smoothed": float(spearmanr(w @ rec, w @ repd).statistic),
                "pearson_smoothed": float(pearsonr(w @ rec, w @ repd).statistic),
                "weight_share_on_planted_pixels_recovered": float(rec[has].sum() / rec.sum()),
                "weight_share_on_planted_pixels_real_map": float(real[has].sum() / real.sum()),
                "weight_share_on_planted_pixels_uniform": float(has.mean()),
                "planted_pixels": int(has.sum()),
            },
            "penalty_at_top": {
                m: int(sum(1 for g in meta["lambda"].values() if g[m] >= 100.0))
                for m in ("map", "map_ring", "map_year")
            },
        }
        p = z["power"]
        t = z["time_end"]
        month = t.astype("datetime64[M]").astype(int) % 12 + 1
        hour = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")
        ok = np.isfinite(p) & np.isin(month, [6, 7]) & (t >= np.datetime64("2025-01-01"))
        out[str(series)]["sign_check"] = {
            "midday_mean_mw": float(p[ok & (hour >= 11) & (hour <= 13)].mean()),
            "night_mean_mw": float(p[ok & ((hour <= 3) | (hour >= 23))].mean()),
        }
        print(series, json.dumps(out[str(series)], indent=1), flush=True)
    (k.DATA_DIR / "review_checks.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
