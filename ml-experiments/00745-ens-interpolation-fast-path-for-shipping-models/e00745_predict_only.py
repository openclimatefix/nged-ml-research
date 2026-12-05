# ruff: noqa: E402
"""Phase S2: feed experiment 745's new solar inputs through stored networks, without refitting.

Two sets of stored networks of solar network PLP are read, never refitted: experiment 743's ten
arm I networks per refit (seeds 0 to 2 in experiment 742's `models/I`, seeds 3 to 9 in experiment
743's `models/I_extra`) and experiment 742's three arm IX networks per refit (`models/IX`). Each
set predicts every run of its refit's quarter from three input recipes of
`e00745_solar_inputs.py`: arm PM (production's upsampler, rows with the sun up at the midpoint),
arm PMw (the same inputs on experiment 666's window-rule rows), and arm PMS (arm PM with experiment
743's mean-preserving spline shortwave). The per-seed tables, in the fit files' layout, go to
`predict_only/<networks>_<inputs>/`, and each served forecast is built with
`e00745_export.served_solar`.

The report gives, for each network set and recipe, the daylight CRPS on arm PM's headline rows
and `e00745_kinks`'s R_edge, S, J, and K at q05, q50, and q95. It then runs the attribution the
decision rule fixes, on arm IX's three networks so that no retraining noise enters: the paired
step gate of the arm PM inputs against arm IX's own file, and of the arm PMS inputs against the
same file. A cell that fails with arm PM's inputs and passes with arm PMS's is attributed to
production's shortwave rescale, and `predict_only/attribution.json` records the result per cell
for `e00745_score.py`.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 \
        taskset -c 0-7 uv run --no-sync python ml-experiments/00745-*/e00745_predict_only.py \
        [--refits 2025-11-01] [--smoke]
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as e743_paths  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_export as export
import e00745_gate as gate
import e00745_kinks as kinks
import e00745_score as score
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites

paths.require_attributes(
    required={
        network: ("MixtureHead", "DEVICE", "predict_quantiles"),
        old: ("COLUMNS", "REFITS", "REFIT_MONTHS", "month_add"),
        e742_paths: ("model_dir",),
        e743_paths: ("I_EXTRA_MODEL_DIR", "e742_arm_i_seeds"),
    }
)

RECIPES: Final[dict[str, tuple[paths.SolarInputType, str]]] = {
    "PM": ("PM", "daylight"),
    "PMw": ("PM", "daylight_window"),
    "PMS": ("PMS", "daylight"),
}
"""Each recipe's input folder and the column that marks its forecast rows."""
NETWORK_SETS: Final[dict[str, tuple[int, ...]]] = {"I10": tuple(range(10)), "IX3": (0, 1, 2)}
OUT_DIR: Final[Path] = paths.DATA_DIR / "predict_only"


def model_path(*, networks: str, refit: datetime, seed: int) -> Path:
    """Return the state file of one stored network."""
    name = f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.pt"
    if networks == "IX3":
        return e742_paths.model_dir(arm="IX") / name
    if seed in e743_paths.e742_arm_i_seeds():
        return e742_paths.model_dir(arm="I") / name
    return e743_paths.I_EXTRA_MODEL_DIR / name


def predict(*, networks: str, recipe: str, refits: list[datetime], sites: list[str]) -> list[Path]:
    """Write and return one table per refit and seed of a network set's forecasts of a recipe."""
    folder_in, column = RECIPES[recipe]
    frame = pl.concat(
        [pl.read_parquet(paths.solar_inputs_dir(inputs=folder_in) / f"{s}.parquet") for s in sites]
    ).filter(pl.col(column))
    out = OUT_DIR / f"{networks}_{recipe}"
    out.mkdir(parents=True, exist_ok=True)
    capacity = pv_sites()
    written = []
    for refit in refits:
        end = old.month_add(start=refit, months=old.REFIT_MONTHS)
        target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
        new_mw = target["series"].replace_strict(
            {
                r["site"]: common.capacity_before(
                    time_series_id=r["time_series_id"],
                    refit=refit,
                    old_mw=r["effective_capacity_mw"],
                )["new_mw"]
                for r in capacity.iter_rows(named=True)
            },
            return_dtype=pl.Float64,
        )
        x = target.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
        for seed in NETWORK_SETS[networks]:
            stored = torch.load(
                model_path(networks=networks, refit=refit, seed=seed),
                map_location=network.DEVICE,
                weights_only=True,
            )
            model = network.MixtureHead(len(old.COLUMNS)).to(network.DEVICE)
            model.load_state_dict(stored["state"])
            model.eval()
            fraction = network.predict_quantiles(
                model=model,
                x=x,
                mu=target["pl_mean"].to_numpy().astype(np.float64),
                mean=np.asarray(stored["mean"]),
                std=np.asarray(stored["std"]),
            )
            table = target.select("series", "time_series_id", "init_time", "time").with_columns(
                refit=pl.lit(refit),
                seed=pl.lit(seed),
                new_mw=new_mw,
                **{
                    q: pl.Series(fraction[:, i] * new_mw.to_numpy())
                    for i, q in enumerate(common.QUANTILES)
                },
            )
            path = out / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            table.write_parquet(path)
            written.append(path)
    return written


def main() -> None:
    """Predict every recipe with each network set, report the measures, write the attribution."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in old.REFITS])
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUT_DIR / "attribution.json"
    if out.exists():
        msg = f"{out} exists; phase S2 runs once"
        raise paths.RefuseOverwriteError(msg)
    refits = [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
    served: dict[str, pl.DataFrame] = {}
    for networks in NETWORK_SETS:
        for recipe, (folder_in, column) in RECIPES.items():
            files = predict(networks=networks, recipe=recipe, refits=refits, sites=args.sites)
            flags = export.daylight_flags(
                folder=paths.solar_inputs_dir(inputs=folder_in), column=column
            )
            served[f"{networks}_{recipe}"] = export.served_solar(
                files=files, flags=flags, full_year=not args.smoke, n_refits=len(refits)
            )
    ix = pl.read_parquet(kinks.BACKTEST_DIR / "solar_smooth_weather_inputs.parquet")
    flags = export.daylight_flags(
        folder=paths.solar_inputs_dir(inputs="PM"), column="daylight"
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    names = list(served)
    rows = e742.scored_rows(
        reference=served[names[0]],
        arms={k: served[k] for k in names[1:]},
        flags=flags,
        refits=refits,
    ).filter(pl.col("headline"))
    print("## Daylight CRPS on arm PM's headline rows, points of capacity")
    print(
        pl.DataFrame(
            {
                "forecast": names,
                "crps": [
                    float(rows["score_ref" if k == names[0] else f"score_{k}"].mean())  # ty: ignore[invalid-argument-type]
                    for k in names
                ],
            }
        )
    )
    print("\n## R_edge, S, J, and K at the edges (e00745_kinks), points of capacity")
    for name, frame in served.items():
        path = score.write_served(frame=frame, name=f"predict_only_{name}")
        for band in kinks.BANDS:
            for regime in gate.REGIMES:
                s = score.kinks_summary(path=path, technology="solar", band=band, regime=regime)
                print(
                    f"{name} {band} {regime}: R_edge {s['Ef_R_edge']:+.3f}, S {s['Ef_S_edge']:+.3f}"
                    f", J {s['Ef_J_edge']:+.3f}, K {s['Ef_K_edge']:+.3f}"
                )
    print("\n## Attribution on arm IX's three networks: PM and PMS inputs against arm IX's file")
    pm = gate.paired_gate(new=served["IX3_PM"], ref=ix, halves=None, solar=True, label="S2 PM")
    pms = gate.paired_gate(new=served["IX3_PMS"], ref=ix, halves=None, solar=True, label="S2 PMS")
    attribution = {}
    for key in pm:
        attribution[key] = (not pm[key]["passes"]) and bool(pms[key]["passes"])
        print(
            f"{key}: PM R_delta_edge {pm[key]['R_delta_edge']:+.3f} (passes {pm[key]['passes']}), "
            f"PMS {pms[key]['R_delta_edge']:+.3f} (passes {pms[key]['passes']}); attributed to "
            f"production's shortwave rescale: {attribution[key]}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(attribution, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    paths.guarded_main(main)
