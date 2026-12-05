# ruff: noqa: E501
"""Experiment 764 step 6: score the stored fits by stratum, with month-block bootstrap intervals.

Reads `<DATA_DIR>/fits/<tag>/series_<s>.npz` (the held-out predictions of every model) and the
series tables, and writes `<DATA_DIR>/fits/<tag>/score.json` and prints the tables.

Strata, each over the scored rows with the sun above 10 degrees, set per GSP:

- `all`: every scored row (the sun above 0 degrees);
- `sunny_input`: the top decile of the region-mean clear-sky index (primary);
- `spread`: the top decile of the across-pixel spread of sunshine, among rows with the region mean
  at least 100 W per square metre;
- `sunny_era5`: the top decile of ERA5's region-mean clear-sky index;
- `sunny_pvlive`: the top decile of PV_Live's load factor (generation over capacity).

A stratum's bootstrap resamples only the months that hold at least one of its rows (the count is
stored as `blocks_resampled`), because a draw of empty months has no error to pool.

Contrasts are differences of RMSE (MW) between two models, with the pooled squared errors of the
drawn months in each draw of a bootstrap over the 12 scored months, and also as a percentage of the
second model's RMSE.

Usage: python e00764_score.py --tag main
"""

import argparse
import json

import e00764_common as k
import numpy as np

N_RESAMPLES: int = 20000
SEED: int = 764
STRATA: tuple[str, ...] = ("all", "sunny_input", "spread", "sunny_era5", "sunny_pvlive")
CONTRASTS: tuple[tuple[str, str], ...] = (
    ("area", "pixel"),
    ("map", "area"),
    ("map_year", "map"),
    ("oracle", "map"),
    ("centroid", "pixel"),
    ("map_ring", "map"),
    ("era5", "pixel"),
    ("pixel", "none"),
)
VERDICT_CONTRASTS: tuple[tuple[str, str], ...] = (("area", "pixel"), ("map", "area"))
VERDICT_LEVEL: float = 98.75
OTHER_LEVEL: float = 95.0
DECILE: float = 0.9


def strata_masks(*, series: int, time_end: np.ndarray) -> dict[str, np.ndarray]:
    """Return a boolean mask over the scored rows for each stratum."""
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    pos = np.searchsorted(z["time_end"], time_end)
    if not (z["time_end"][pos] == time_end).all():
        msg = "scored rows are missing from the table"
        raise ValueError(msg)
    elev = z["elevation"][pos]
    day = elev > 10
    masks = {"all": np.ones(len(time_end), dtype=bool)}

    def top(*, values: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        ok = day & allowed & np.isfinite(values)
        cut = np.quantile(values[ok], DECILE)
        return ok & (values >= cut)

    kc = z["kclear"][pos]
    masks["sunny_input"] = top(values=kc, allowed=np.ones(len(kc), dtype=bool))
    masks["spread"] = top(values=z["spread"][pos], allowed=z["sis_area"][pos] >= 100.0)
    masks["sunny_era5"] = top(values=z["era5_kclear"][pos], allowed=np.ones(len(kc), dtype=bool))
    lf = z["pvlive_mw"][pos] / z["pv_capacity"][pos]
    masks["sunny_pvlive"] = top(values=lf, allowed=np.ones(len(kc), dtype=bool))
    return masks


def block_sums(
    *, err: np.ndarray, group: np.ndarray, blocks: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sum of squared errors and the row count per block, over the masked rows."""
    ss = np.array([float(np.sum(err[(group == b) & mask] ** 2)) for b in blocks])
    n = np.array([float(np.sum((group == b) & mask)) for b in blocks])
    return ss, n


def score_series(*, series: int, tag: str) -> dict:
    """Score one series and return its tables."""
    d = np.load(k.DATA_DIR / "fits" / tag / f"series_{series}.npz")
    group = d["group"]
    blocks = np.unique(group)
    masks = strata_masks(series=series, time_end=d["time_end"])
    models = [n[5:] for n in d.files if n.startswith("pred_")]
    cap = k.CAPACITY_MW[series]
    rng = np.random.default_rng(SEED)
    out: dict = {"capacity_mw": cap, "strata": {}}
    for name in STRATA:
        mask = masks[name]
        per: dict = {"rows": int(mask.sum()), "rows_per_month": {}, "models": {}, "contrasts": {}}
        for b in blocks:
            per["rows_per_month"][str(int(b))] = int(np.sum((group == b) & mask))
        used = np.array([int(np.sum((group == b) & mask)) > 0 for b in blocks])
        per["blocks_resampled"] = int(used.sum())
        draws = rng.choice(np.where(used)[0], size=(N_RESAMPLES, int(used.sum())))
        sums: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for m in models:
            err = d[f"pred_{m}"] - d["y"]
            ss, n = block_sums(err=err, group=group, blocks=blocks, mask=mask)
            sums[m] = (ss, n)
            e = err[mask]
            per["models"][m] = {
                "rmse_mw": float(np.sqrt(np.mean(e**2))),
                "mae_mw": float(np.mean(np.abs(e))),
                "nmae_pct_capacity": float(np.mean(np.abs(e)) / cap * 100),
                "mean_error_mw": float(np.mean(e)),
            }
        for a, b in CONTRASTS:
            if a not in sums or b not in sums:
                continue
            level = VERDICT_LEVEL if (a, b) in VERDICT_CONTRASTS else OTHER_LEVEL
            lo_q, hi_q = (100 - level) / 2, 100 - (100 - level) / 2
            sa, na = sums[a]
            sb, nb = sums[b]
            ra = np.sqrt(sa[draws].sum(axis=1) / na[draws].sum(axis=1))
            rb = np.sqrt(sb[draws].sum(axis=1) / nb[draws].sum(axis=1))
            diff = ra - rb
            rel = 100 * diff / rb
            point = per["models"][a]["rmse_mw"] - per["models"][b]["rmse_mw"]
            per["contrasts"][f"{a}_minus_{b}"] = {
                "level": level,
                "rmse_diff_mw": point,
                "rmse_diff_mw_lo": float(np.percentile(diff, lo_q)),
                "rmse_diff_mw_hi": float(np.percentile(diff, hi_q)),
                "rmse_diff_pct": float(100 * point / per["models"][b]["rmse_mw"]),
                "rmse_diff_pct_lo": float(np.percentile(rel, lo_q)),
                "rmse_diff_pct_hi": float(np.percentile(rel, hi_q)),
            }
        out["strata"][name] = per
    primary = masks["sunny_input"]
    e = d["pred_map"] - d["y"]
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    pos = np.searchsorted(z["time_end"], d["time_end"])
    sun = z["sis_area"][pos][primary]
    edges = np.quantile(sun, np.linspace(0, 1, 6))
    out["clipping"] = [
        {
            "sis_lo": float(edges[i]),
            "sis_hi": float(edges[i + 1]),
            "mean_residual_mw": float(e[primary][(sun >= edges[i]) & (sun <= edges[i + 1])].mean()),
        }
        for i in range(5)
    ]
    return out


def main() -> None:
    """Score every series and write the file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    result = {str(s): score_series(series=s, tag=args.tag) for s in k.SERIES}
    (k.DATA_DIR / "fits" / args.tag / "score.json").write_text(json.dumps(result, indent=2))
    for s, body in result.items():
        for name, per in body["strata"].items():
            print(f"\n== series {s}, stratum {name}: {per['rows']} rows")
            for m, v in per["models"].items():
                print(
                    f"  {m:10s} RMSE {v['rmse_mw']:7.3f}  MAE {v['mae_mw']:7.3f}  nMAE {v['nmae_pct_capacity']:6.3f}%"
                )
            for c, v in per["contrasts"].items():
                print(
                    f"  {c:22s} {v['rmse_diff_pct']:+6.2f}% [{v['rmse_diff_pct_lo']:+6.2f}, {v['rmse_diff_pct_hi']:+6.2f}] "
                    f"({v['rmse_diff_mw']:+.3f} MW)"
                )


if __name__ == "__main__":
    main()
