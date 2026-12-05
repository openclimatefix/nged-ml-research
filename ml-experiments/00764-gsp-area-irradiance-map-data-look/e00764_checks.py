"""Experiment 764 step 9: stability of the learned map and its match to the register (CPU).

Reads the `main` fits and writes `<DATA_DIR>/checks.json` with, per series:

- `map_year_stability`: the Spearman correlation between the per-season-year maps of `map_year`
  (mean over the 12 folds), per pair of season-years;
- `split_half_null`: the Spearman correlation between `map` weights fitted on odd and on even months
  of the whole window (the correlation expected from resampling alone);
- `farm_match`: the Spearman correlation of the mean `map` weights with the register's operational
  solar capacity per pixel, both smoothed over the 3 by 3 neighbouring pixels, with a
  permutation null (raw capacity shuffled over the pixels and then smoothed, 5,000 draws) and its
  95th percentile;
- `ring_share`: the share of the `map_ring` weight on ring pixels, mean over folds.

Usage: python e00764_checks.py
"""

import json

import e00764_common as k
import e00764_fit as f
import numpy as np
from scipy.stats import spearmanr

N_PERM: int = 5000


def smooth(*, values: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return each pixel's value averaged with its neighbours within one pixel step."""
    out = np.empty_like(values, dtype=float)
    for i in range(len(values)):
        near = (np.abs(lat - lat[i]) <= 0.051) & (np.abs(lon - lon[i]) <= 0.051)
        out[i] = values[near].mean()
    return out


def neighbours(*, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return the row-normalised matrix that averages each pixel with its neighbours."""
    near = (np.abs(lat[:, None] - lat[None, :]) <= 0.051) & (
        np.abs(lon[:, None] - lon[None, :]) <= 0.051
    )
    return near / near.sum(axis=1, keepdims=True)


def split_half(*, series: int) -> float:
    """Return the rank correlation of `map` weights fitted on odd and even months."""
    rows = f.load_rows(series=series, start="2024-01-01")
    groups = sorted(set(rows.group.tolist()))
    group_epoch = {g: int(rows.epoch[np.where(rows.group == g)[0][0]]) for g in groups}
    grams = {g: f.gram(rows=rows, idx=np.where(rows.group == g)[0]) for g in groups}
    maps = []
    for parity in (0, 1):
        part = {g: grams[g] for g in groups if g % 2 == parity}
        factor, mean_slope = f.area_factor(grams=part, group_epoch=group_epoch, rows=rows)
        lam_rel, unit = f.choose_lambda(
            grams=part, group_epoch=group_epoch, rows=rows, model="map", lam=None
        )
        _, theta, _ = f.fit_model(
            grams=part,
            group_epoch=group_epoch,
            rows=rows,
            model="map",
            factor=factor,
            mean_slope=mean_slope,
            lam=lam_rel * unit,
        )
        maps.append(theta)
    return float(spearmanr(maps[0], maps[1]).statistic)


def main() -> None:
    """Compute the checks for both series."""
    rng = np.random.default_rng(764)
    out: dict = {}
    for series in k.SERIES:
        d = np.load(k.DATA_DIR / "fits" / "main" / f"series_{series}.npz")
        meta = json.loads((k.DATA_DIR / "fits" / "main" / f"series_{series}.json").read_text())
        z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
        n_in, n_e = meta["n_inside"], len(meta["epochs"])
        repd = np.load(k.DATA_DIR / "repd" / f"series_{series}.npz")["capacity_mw"][:n_in]
        folds = sorted({int(n.rsplit("_", 1)[1]) for n in d.files if n.startswith("w_map_year_")})
        by_year = np.mean(
            [d[f"w_map_year_{g}"][: n_e * n_in].reshape(n_e, n_in) for g in folds], axis=0
        )
        pairs = {}
        for a in range(n_e):
            for b in range(a + 1, n_e):
                pairs[f"{meta['epochs'][a]}_{meta['epochs'][b]}"] = float(
                    spearmanr(by_year[a], by_year[b]).statistic
                )
        mean_map = np.mean([d[f"w_map_{g}"] for g in folds], axis=0)
        lat, lon = z["pixel_lat"], z["pixel_lon"]
        sm_map = smooth(values=mean_map, lat=lat, lon=lon)
        sm_cap = smooth(values=repd, lat=lat, lon=lon)
        r_real = float(spearmanr(sm_map, sm_cap).statistic)
        weights = neighbours(lat=lat, lon=lon)
        null = np.array(
            [spearmanr(sm_map, weights @ rng.permutation(repd)).statistic for _ in range(N_PERM)]
        )
        ring_weights = [d[f"w_map_ring_{g}"] for g in folds]
        ring_share = float(np.mean([w[n_in:].sum() / w.sum() for w in ring_weights]))
        out[str(series)] = {
            "map_year_stability": pairs,
            "split_half_null": split_half(series=series),
            "farm_match": {
                "spearman": r_real,
                "permutation_p95": float(np.percentile(null, 95)),
                "p_value": float((null >= r_real).mean()),
                "sites": int((repd > 0).sum()),
            },
            "ring_share": ring_share,
            "map_weight_cv": float(mean_map.std() / mean_map.mean()),
            "map_weight_sum": float(mean_map.sum()),
            "zero_weight_pixels": int((mean_map < 1e-6).sum()),
        }
        print(series, json.dumps(out[str(series)], indent=1), flush=True)
    (k.DATA_DIR / "checks.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
