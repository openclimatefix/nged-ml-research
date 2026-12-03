"""Reference inference of experiment 740's GSP lag network, checked against a bundle's fixtures.

This file is copied into every bundle. It reads only files inside the bundle directory and needs
only numpy, polars (the Parquet reader), and scipy (`erf`). It does not need torch.

    python -I reference_check.py [BUNDLE_DIR] [--tolerance 1e-5] [--quantile-tolerance 2e-5]

For every fixture origin the script

1. rebuilds the standardised columns from the raw columns of `input_matrix.parquet`: the 37
   lag-free columns, the day and week lag value, missing flag, age code and grid index (from the
   lag rule, the origin, and the target index), and the 14 B1 columns;
2. rebuilds the expected-weather rows that the lag encoder reads from their raw values;
3. runs the forward pass of every seed in float32 from the stored standardised matrix, and
   compares the 9 raw outputs;
4. reads out the 13 quantiles by bisection on the mixture CDF in float64, unstandardises them with
   the per-series target mean and standard deviation, sorts them, and compares them per seed, as
   the seed mean after the sort, and as the 12:00 UTC contract rows in megawatts.

Exit status 1 if any difference exceeds its tolerance.

Two inputs are taken from the fixture and not rebuilt. The knot position (column 45) is copied from
`raw__knot_position`, so the check does not test the knot rule in `offset_knots.json`. The day-lag
and week-lag power values (`raw__day_lag_value` and `raw__week_lag_value`, cleaned power as a
fraction of effective capacity) are read from the fixture, so the check does not test the cleaning
of the telemetry or the lookup of the reading at the lag's grid index. The check also does not
rebuild the raw 37 lag-free columns or the raw B1 columns from weather data: production must compare
its own values of every `raw__` column with `input_matrix.parquet`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.special import erf

COMPONENT = "gsp_lag"


def read_json(path: Path) -> Any:
    """Return a JSON file's content."""
    return json.loads(path.read_text())


def load_bundle(root: Path) -> dict[str, Any]:
    """Return the bundle's configuration, standardisers, columns, weights, and expected rows."""
    comp = root / "components" / COMPONENT
    manifest = read_json(root / "manifest.json")
    weights = {}
    for seed in manifest["seeds"]:
        with np.load(comp / "weights" / f"seed{seed}.npz") as arrays:
            weights[seed] = {name: arrays[name] for name in arrays.files}
    return {
        "manifest": manifest,
        "config": read_json(root / "config.json")["components"][COMPONENT],
        "shared": read_json(root / "config.json")["shared"],
        "standardisers": read_json(comp / "standardisers.json"),
        "columns": read_json(comp / "columns.json"),
        "primaries": read_json(root / "primaries.json"),
        "weights": weights,
        "expected": pl.read_parquet(comp / "expected_weather_rows.parquet"),
    }


def standardise(*, raw: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float) -> np.ndarray:
    """Return (raw - mean) / std clipped at plus or minus `clip`, NaN as 0, in float32."""
    z = np.clip((raw - mean) / std, -clip, clip)
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


def lag_indices(*, target: np.ndarray, origin: np.ndarray, lags: dict) -> tuple[np.ndarray, ...]:
    """Return the day and week lag grid indices of the lag rule in `config.json`."""
    newest = origin - lags["cap_steps"]
    gap = target - newest
    day = target - lags["day_steps"] * np.ceil(gap / lags["day_steps"]).astype(np.int64)
    week = target - lags["week_steps"] * np.ceil(gap / lags["week_steps"]).astype(np.int64)
    return day, week


def rebuild_inputs(*, frame: pl.DataFrame, bundle: dict) -> np.ndarray:
    """Return the 60-column standardised matrix rebuilt from the raw columns (knot copied)."""
    config, st = bundle["config"], bundle["standardisers"]
    names = [c["name"] for c in bundle["columns"]]
    raw = frame.select([f"raw__{n}" for n in names]).to_numpy()
    dtype = np.dtype(st["x37"]["dtype"])
    out = np.zeros(raw.shape, dtype=np.float32)
    out[:, :37] = standardise(
        raw=raw[:, :37],
        mean=np.asarray(st["x37"]["mean"], dtype=dtype),
        std=np.asarray(st["x37"]["std"], dtype=dtype),
        clip=config["input_clip_sd"],
    )
    lags = config["lags"]
    day, week = lag_indices(
        target=frame["target_index"].to_numpy(), origin=frame["origin_index"].to_numpy(), lags=lags
    )
    target = frame["target_index"].to_numpy()
    for j, (name, idx) in enumerate((("day", day), ("week", week))):
        power = raw[:, 37 + 3 * j]
        missing = ~np.isfinite(power) | (idx < 0)
        stats = st["lag"][name]
        z = np.clip((power - stats["mean"]) / stats["std"], -lags["clip_sd"], lags["clip_sd"])
        age = (target - idx) * 0.5 / lags["age_scale_hours"]
        out[:, 37 + 3 * j] = np.where(missing, 0.0, z)
        out[:, 38 + 3 * j] = missing
        out[:, 39 + 3 * j] = np.where(missing, lags["missing_age_code"][name], age)
        out[:, 43 + j] = idx
    out[:, 45] = raw[:, 45]
    b1 = config["column_slices"]["b1"]
    b1_dtype = np.dtype(st["b1"]["dtype"])
    z = (raw[:, b1[0] : b1[1]] - np.asarray(st["b1"]["mean"], dtype=b1_dtype)) / np.asarray(
        st["b1"]["std"], dtype=b1_dtype
    )
    out[:, b1[0] : b1[1]] = np.where(np.isfinite(z), z, 0.0)
    return out


def expected_table(*, bundle: dict) -> tuple[dict[tuple[int, int], np.ndarray], float]:
    """Return the standardised expected-weather rows by (primary, grid index), and the gap."""
    config, st = bundle["config"], bundle["standardisers"]
    positions = config["expected_weather"]["x37_positions"]
    dtype = np.dtype(st["x37"]["dtype"])
    mean = np.asarray(st["x37"]["mean"], dtype=dtype)[positions]
    std = np.asarray(st["x37"]["std"], dtype=dtype)[positions]
    names = [bundle["columns"][i]["name"] for i in positions]
    frame = bundle["expected"]
    raw = frame.select([f"raw__{n}" for n in names]).to_numpy().astype(np.float32)
    rebuilt = standardise(raw=raw, mean=mean, std=std, clip=config["input_clip_sd"])
    rebuilt = rebuilt.astype(np.float16).astype(np.float32)
    stored = frame.select([f"std__{n}" for n in names]).to_numpy().astype(np.float32)
    gap = float(np.max(np.abs(rebuilt - stored))) if len(stored) else 0.0
    keys = zip(frame["primary_index"].to_list(), frame["grid_index"].to_list(), strict=True)
    return {key: rebuilt[i] for i, key in enumerate(keys)}, gap


def gelu(x: np.ndarray) -> np.ndarray:
    """Return the exact (erf) GELU in float32."""
    return (0.5 * x * (1.0 + erf(x / np.float32(np.sqrt(2.0))))).astype(np.float32)


def mlp(*, w: dict, prefix: str, x: np.ndarray, layers: tuple[int, ...]) -> np.ndarray:
    """Apply the Linear layers `prefix.<i>` with an exact GELU between them (no dropout)."""
    for k, i in enumerate(layers):
        x = (x @ w[f"{prefix}.{i}.weight"].T + w[f"{prefix}.{i}.bias"]).astype(np.float32)
        if k < len(layers) - 1:
            x = gelu(x)
    return x


def forward(
    *, w: dict, x: np.ndarray, primary: np.ndarray, table: dict, config: dict
) -> np.ndarray:
    """Return the 9 raw outputs (3 logits, 3 means, 3 log standard deviations), float32."""
    cols = config["column_slices"]

    def part(name: str) -> np.ndarray:
        """Return one slice of columns."""
        return x[:, cols[name][0] : cols[name][1]]

    n = len(x)
    emb = w["embedding.weight"][primary]
    hw = gelu(
        mlp(
            w=w,
            prefix="weather",
            x=np.concatenate([part("weather"), emb, part("b1")], axis=1),
            layers=(0, 3),
        )
    )
    hd = gelu(
        mlp(
            w=w, prefix="datetime", x=np.concatenate([part("datetime"), emb], axis=1), layers=(0, 3)
        )
    )
    n_weather = cols["weather"][1] - cols["weather"][0]
    width = len(config["expected_weather"]["x37_positions"])
    outs = []
    for j, name in enumerate(("day", "week")):
        idx = x[:, config["lag_grid_index_columns"][j]].astype(np.int64)
        rows = np.stack(
            [
                table[(int(p), int(i))] if i >= 0 else np.zeros(width, dtype=np.float32)
                for p, i in zip(primary, idx, strict=True)
            ]
        )
        pad = np.zeros((n, config["n_b1"]), dtype=np.float32)
        ehw = gelu(
            mlp(
                w=w,
                prefix="weather",
                x=np.concatenate([rows[:, :n_weather], emb, pad], axis=1),
                layers=(0, 3),
            )
        )
        ehd = gelu(
            mlp(
                w=w,
                prefix="datetime",
                x=np.concatenate([rows[:, n_weather:], emb], axis=1),
                layers=(0, 3),
            )
        )
        lag_id = np.repeat(w["lag_id.weight"][j][None, :], n, axis=0)
        parts = [part(f"{name}_lag"), ehw, ehd, emb, lag_id]
        outs.append(mlp(w=w, prefix="lag.0", x=np.concatenate(parts, axis=1), layers=(0, 3)))
    hl = gelu(np.concatenate(outs, axis=1))
    core = np.concatenate([hw, hd, hl, emb], axis=1)
    mixer_in = np.concatenate([core, part("spread"), part("lead")], axis=1)
    out = mlp(w=w, prefix="mixer_ft", x=mixer_in, layers=(0, 3, 6))
    knots = np.concatenate([w["knots_old"], w["knot_new"][:, None, :]], axis=1)
    n_knots = knots.shape[1]
    tau = np.clip(x[:, config["knot_position_column"]], 0.0, float(n_knots - 1))
    lo = np.minimum(np.floor(tau).astype(np.int64), n_knots - 2)
    frac = (tau - lo.astype(np.float32))[:, None]
    offset = (1.0 - frac) * knots[primary, lo] + frac * knots[primary, lo + 1]
    k = config["mixture_components"]
    return np.concatenate([out[:, :k], out[:, k : 2 * k] + offset, out[:, 2 * k :]], axis=1).astype(
        np.float32
    )


def quantiles(*, raw: np.ndarray, config: dict) -> np.ndarray:
    """Return the standardised mixture quantiles at the configured levels (float64 bisection)."""
    k = config["mixture_components"]
    out = raw.astype(np.float64)
    logits = out[:, :k]
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)
    mean = out[:, k : 2 * k]
    lo_s, hi_s = config["log_std_clamp"]
    std = np.exp(np.clip(out[:, 2 * k :], lo_s, hi_s))
    levels = np.asarray(config["quantile_levels"], dtype=np.float64)
    limit = config["bisection_range"]
    lo = np.full((len(w), len(levels)), -float(limit))
    hi = np.full_like(lo, float(limit))
    for _ in range(config["bisection_steps"]):
        mid = 0.5 * (lo + hi)
        z = (mid[..., None] - mean[:, None, :]) / (std[:, None, :] * np.sqrt(2.0))
        cdf = (w[:, None, :] * 0.5 * (1.0 + erf(z))).sum(-1)
        below = cdf < levels
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def native_fractions(*, raw: np.ndarray, primary: np.ndarray, bundle: dict) -> np.ndarray:
    """Return the sorted quantiles as a fraction of capacity, float32, at the native origin."""
    target = bundle["standardisers"]["target"]
    mean = np.asarray(target["mean"], dtype=np.float64)[primary][:, None]
    std = np.asarray(target["std"], dtype=np.float64)[primary][:, None]
    q = quantiles(raw=raw, config=bundle["config"]) * std + mean
    return np.sort(q, axis=1).astype(np.float32)


def level_names(*, config: dict) -> list[str]:
    """Return the fixture column names of the quantile levels (q01 for 0.01)."""
    return [f"q{round(q * 100):02d}" for q in config["quantile_levels"]]


def check(*, root: Path, tolerance: float, quantile_tolerance: float) -> bool:
    """Run every comparison; print the largest differences; return True if all pass."""
    bundle = load_bundle(root)
    config = bundle["config"]
    names = level_names(config=config)
    table, expected_gap = expected_table(bundle=bundle)
    worst = {
        "expected_rows": expected_gap,
        "inputs": 0.0,
        "raw_outputs": 0.0,
        "quantiles": 0.0,
        "seed_mean": 0.0,
        "contract_mw_relative": 0.0,
    }
    capacity = {p["time_series_id"]: p["capacity_mw"] for p in bundle["primaries"]["primaries"]}
    shared = bundle["shared"]
    for folder in sorted((root / "fixtures" / COMPONENT).glob("origin=*")):
        frame = pl.read_parquet(folder / "input_matrix.parquet")
        native = pl.read_parquet(folder / "outputs_native.parquet")
        contract = pl.read_parquet(folder / "outputs_contract.parquet")
        stored = frame.select([f"std__{c['name']}" for c in bundle["columns"]]).to_numpy()
        stored = stored.astype(np.float32)
        rebuilt = rebuild_inputs(frame=frame, bundle=bundle)
        worst["inputs"] = max(worst["inputs"], float(np.max(np.abs(rebuilt - stored))))
        primary = frame["primary_index"].to_numpy()
        per_seed = []
        for seed, w in bundle["weights"].items():
            raw = forward(w=w, x=stored, primary=primary, table=table, config=config)
            want = native.select([f"raw_out_s{seed}_{j}" for j in range(9)]).to_numpy()
            worst["raw_outputs"] = max(worst["raw_outputs"], float(np.max(np.abs(raw - want))))
            q = native_fractions(raw=raw, primary=primary, bundle=bundle)
            want_q = native.select([f"s{seed}_{n}" for n in names]).to_numpy()
            worst["quantiles"] = max(worst["quantiles"], float(np.max(np.abs(q - want_q))))
            per_seed.append(q)
        mean = np.sort(np.mean(per_seed, axis=0), axis=1)
        want_mean = native.select([f"mean_{n}" for n in names]).to_numpy()
        worst["seed_mean"] = max(worst["seed_mean"], float(np.max(np.abs(mean - want_mean))))
        keys = native.select("time_series_id", "power_fcst_init_time", "valid_time").with_columns(
            pl.col("power_fcst_init_time")
            + pl.duration(hours=shared["contract_origin_offset_hours"])
        )
        mine = keys.hstack(pl.DataFrame(mean, schema=[f"mean_{n}" for n in names], orient="row"))
        joined = contract.join(
            mine,
            on=["time_series_id", "power_fcst_init_time", "valid_time"],
            suffix="_ref",
            validate="1:1",
        )
        if joined.height != contract.height:
            print(f"{folder.name}: contract rows do not match the native rows")
            return False
        cap = joined["time_series_id"].replace_strict(capacity, return_dtype=pl.Float64).to_numpy()
        for n in names:
            gap = np.abs(joined[f"mean_{n}"].to_numpy() / cap - joined[f"mean_{n}_ref"].to_numpy())
            worst["contract_mw_relative"] = max(worst["contract_mw_relative"], float(gap.max()))
        print(f"{folder.name}: {frame.height} rows checked", flush=True)
    limits = {
        "expected_rows": 1e-3,
        "inputs": tolerance,
        "raw_outputs": tolerance,
        "quantiles": quantile_tolerance,
        "seed_mean": quantile_tolerance,
        "contract_mw_relative": quantile_tolerance,
    }
    passed = all(worst[k] <= limits[k] for k in worst)
    for k, v in worst.items():
        print(f"largest difference, {k}: {v:.3g} (limit {limits[k]:g})")
    print("PASSED" if passed else "FAILED")
    return passed


def main() -> None:
    """Parse the arguments and run the check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--quantile-tolerance", type=float, default=2e-5)
    args = parser.parse_args()
    ok = check(
        root=args.bundle, tolerance=args.tolerance, quantile_tolerance=args.quantile_tolerance
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
