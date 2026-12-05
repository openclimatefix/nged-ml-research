"""Experiment 764 step 8: the known-answer test of the learned map (CPU).

For each series the target is built from the real one: the sunshine term of an in-sample `area` fit
is removed from the real power, and a planted sunshine term is added, with a weight per pixel that
is either proportional to the register's operational solar capacity per pixel (`repd`) or equal for
all pixels (`uniform`), with the same total as the `area` fit's mean slope and the same
season-year factors. The whole `fit` pipeline is then run on the synthetic target, and
`known_<tag>.json` records the rank correlation of the mean recovered `map` weights with the
planted ones and the spread of the recovered weights.

Usage: python e00764_known.py {repd|uniform}
"""

import json
import sys

import e00764_common as k
import e00764_fit as f
import numpy as np
from scipy.stats import spearmanr


def planted(*, series: int, kind: str, start: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the synthetic target on the full time grid and the planted weights."""
    rows = f.load_rows(series=series, start=start)
    groups = sorted(set(rows.group.tolist()))
    grams = {g: f.gram(rows=rows, idx=np.where(rows.group == g)[0]) for g in groups}
    group_epoch = {g: int(rows.epoch[np.where(rows.group == g)[0][0]]) for g in groups}
    factor, mean_slope = f.area_factor(grams=grams, group_epoch=group_epoch, rows=rows)
    blocks = f.assemble(grams=grams, group_epoch=group_epoch, rows=rows, model="area", factor={})
    _, theta = f.solve(blocks=blocks, penalty=None, prior=None)
    idx = np.arange(len(rows.y))
    y = rows.y.copy()
    for e_i, e in enumerate(rows.epochs):
        sel = idx[rows.epoch == e]
        y[sel] += rows.w[sel, rows.names["area"]] * theta[e_i]  # remove the real sunshine term
    n_in = rows.n_inside
    if kind == "repd":
        cap = np.load(k.DATA_DIR / "repd" / f"series_{series}.npz")["capacity_mw"][:n_in]
        true = mean_slope * cap / cap.sum()
    else:
        true = np.full(n_in, mean_slope / n_in)
    for e in rows.epochs:
        sel = idx[rows.epoch == e]
        y[sel] -= rows.w[sel, :n_in] @ (true * factor[e])
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    full = np.full(len(z["time_end"]), np.nan)
    full[np.searchsorted(z["time_end"], rows.time_end)] = y
    return full, true


def main() -> None:
    """Run the test for one kind of planted map."""
    kind = sys.argv[1]
    out: dict = {}
    for series in k.SERIES:
        full, true = planted(series=series, kind=kind, start="2024-01-01")
        tag = f"known_{kind}"
        path = f.run(series=series, start="2024-01-01", tag=tag, workers=4, y_override=full)
        d = np.load(path)
        ws = np.array(
            [
                d[n]
                for n in d.files
                if n.startswith("w_map_") and "year" not in n and "ring" not in n
            ]
        )
        mean_w = ws.mean(axis=0)
        n_in = len(true)
        body = {
            "planted_sum": float(true.sum()),
            "recovered_sum": float(mean_w.sum()),
            "recovered_cv": float(mean_w.std() / mean_w.mean()),
            "planted_cv": float(true.std() / true.mean()),
            "n_pixels": n_in,
            "rmse_map": float(np.sqrt(np.mean((d["pred_map"] - d["y"]) ** 2))),
            "rmse_area": float(np.sqrt(np.mean((d["pred_area"] - d["y"]) ** 2))),
            "rmse_pixel": float(np.sqrt(np.mean((d["pred_pixel"] - d["y"]) ** 2))),
        }
        if kind == "repd":
            body["spearman"] = float(spearmanr(mean_w, true).statistic)
            body["pixels_with_capacity"] = int((true > 0).sum())
        out[str(series)] = body
        print(series, body, flush=True)
    (k.DATA_DIR / f"known_{kind}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
