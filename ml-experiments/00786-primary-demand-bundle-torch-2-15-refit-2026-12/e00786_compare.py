# ruff: noqa: ANN201, D103, E501
"""Experiment 786 (copy of experiment 774's script): compare two bundles at the 2026-12 origins.

Compares the 2026-12 bundle with the 2026-10 bundle.

Usage: `python e00786_compare.py NEW_BUNDLE OLD_BUNDLE`. For each fixture origin of the new bundle
the script rebuilds the 60 input columns from the fixture's raw columns and lag power with the old
bundle's standardisers, runs the old bundle's three seeds through the old bundle's own forward pass,
and compares the old seed-mean median (q50, fraction of capacity, native 09:00 origin) with the new
bundle's stored seed-mean median. One approximation: the expected-weather table rows are the new
bundle's (the old bundle holds none for these dates), standardised with the new standardiser.
Prints the mean and the largest absolute difference in points of capacity, by lead band and overall.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]


def load(root: Path):
    spec = importlib.util.spec_from_file_location(
        f"rc_{root.parent.name}_{root.name}", root / "reference_check.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.load_bundle(root)


def main() -> None:
    new_root, old_root = Path(sys.argv[1]), Path(sys.argv[2])
    new_mod, new_b = load(new_root)
    old_mod, old_b = load(old_root)
    comp = new_mod.COMPONENT
    old_cfg = old_b["config"]["components"][comp]
    table = new_mod.expected_table(bundle=new_b)
    seeds = old_b["manifest"]["components"][comp]["seeds"]
    all_diff = []
    primaries = json.loads((new_root / "primaries.json").read_text())
    primaries = primaries if isinstance(primaries, list) else primaries["primaries"]
    ids = [int(p["time_series_id"]) for p in primaries]
    capacity = np.array([float(p["effective_capacity_mw"]) for p in primaries])
    actual = (
        pl.scan_delta(os.environ["DATA_PATH_INTERNAL"] + "/NGED/cleaned_power_time_series.delta")
        .filter(
            pl.col("time_series_id").is_in(ids),
            pl.col("time") >= pl.datetime(2026, 12, 1, time_zone="UTC"),
            pl.col("power").is_not_null(),
            pl.col("drop_reason").is_null(),
        )
        .select(pl.col("time_series_id"), pl.col("time").alias("valid_time"), pl.col("power"))
        .collect()
    )
    errors = {"old": [], "new": []}
    for origin_dir in sorted((new_root / "fixtures" / comp).glob("origin=*")):
        rows = pl.read_parquet(origin_dir / "input_matrix.parquet")
        lags = pl.read_parquet(origin_dir / "lag_and_expected_rows.parquet")
        lag_power = {
            (int(p), int(i)): float(v)
            for p, i, v in zip(
                lags["primary_index"], lags["half_hour_index"], lags["power_fraction"], strict=True
            )
        }
        x = old_mod.build_input_matrix(rows=rows, lag_power=lag_power, bundle=old_b)
        primary = rows["primary_index"].to_numpy().astype(np.int64)
        per_seed = []
        with torch.no_grad():
            for seed in seeds:
                raw = old_mod.forward(
                    w=old_b["weights"][seed],
                    x=torch.from_numpy(x),
                    primary=torch.from_numpy(primary),
                    table=table,
                    config=old_cfg,
                )
                per_seed.append(old_mod.native_fractions(raw=raw, primary=primary, bundle=old_b))
        old_q50 = np.mean([q[:, 6] for q in per_seed], axis=0)
        out = pl.read_parquet(origin_dir / "outputs_native.parquet")
        new_q50 = (
            out["q50"].to_numpy()
            if "q50" in out.columns
            else out.select([f"q50_s{s}" for s in seeds]).to_numpy().mean(axis=1)
        )
        lead_h = (
            rows["valid_time"] - rows["valid_time"].min()
        ).dt.total_minutes().to_numpy() / 60.0
        diff = np.abs(old_q50 - new_q50) * 100.0
        bands = {
            "0-24h": lead_h < 24,
            "24-72h": (lead_h >= 24) & (lead_h < 72),
            "72h+": lead_h >= 72,
        }
        print(
            origin_dir.name,
            {k: f"mean {diff[m].mean():.2f}, max {diff[m].max():.2f}" for k, m in bands.items()},
            f"| all mean {diff.mean():.2f}",
        )
        all_diff.append(diff)
        frame = (
            rows.select("primary_index", "valid_time")
            .with_columns(
                time_series_id=pl.col("primary_index").replace_strict(
                    dict(enumerate(ids)), return_dtype=pl.Int32
                ),
                old=pl.Series(old_q50),
                new=pl.Series(new_q50),
            )
            .join(actual, on=["time_series_id", "valid_time"], how="inner")
        )
        if frame.height:
            cap = capacity[frame["primary_index"].to_numpy()]
            frac = frame["power"].to_numpy() / cap
            for k in ("old", "new"):
                errors[k].append(np.abs(frame[k].to_numpy() - frac) * 100.0)
    d = np.concatenate(all_diff)
    for k in ("old", "new"):
        e = np.concatenate(errors[k])
        print(
            f"{k} bundle median vs cleaned readings, {e.size} half-hours with readings: MAE {e.mean():.2f} points of capacity"
        )
    print(
        f"ALL origins: mean {d.mean():.2f} points of capacity, 95th percentile {np.percentile(d, 95):.2f}, max {d.max():.2f}"
    )


if __name__ == "__main__":
    main()
