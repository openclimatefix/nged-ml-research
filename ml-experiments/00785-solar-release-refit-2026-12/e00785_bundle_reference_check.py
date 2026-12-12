"""Check a solar bundle's fixtures with a forward pass and read-out written in numpy and `math`.

The script is copied into the bundle as `reference_check.py`. It imports only numpy, polars, and the
standard library, so production can read it as the specification of the network's arithmetic and
run it without torch or scipy.

For each fixture origin the script reads `input_matrix.parquet`, standardises the raw inputs in
float64 with `standardisers.json`, runs each seed's network forward in float32 (two hidden layers
of 64 units with the exact GELU, then 9 outputs), reads the 13 delivery quantiles off the Gaussian
mixture by 40 steps of bisection on its cumulative distribution, clamps each seed to 0 to
`quantile_cap`, sorts, averages the seeds, sorts again, multiplies by `capacity_scale_mw`, and sets
night half-hours to zero. A half-hour beyond the run's last lead takes the climatology table,
clipped at 0 and zero at night. It then compares every step with the fixture files.

    python reference_check.py <bundle folder>

The exit code is 0 when every comparison is within its tolerance.
"""

import json
import math
import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

RAW_TOLERANCE: Final[float] = 1e-4
"""Largest absolute difference allowed in the 9 raw outputs, which the float32 forward pass sets."""
QUANTILE_TOLERANCE: Final[float] = 2e-5
"""Largest absolute difference allowed in a quantile, as a fraction of the capacity scale."""
CONTRACT_TOLERANCE_MW: Final[float] = 1e-3
"""Largest absolute difference allowed in the contract's megawatts."""
SQRT2: Final[float] = math.sqrt(2.0)
ERF = np.frompyfunc(math.erf, 1, 1)
ERFC = np.frompyfunc(math.erfc, 1, 1)


def gelu(*, x: np.ndarray) -> np.ndarray:
    """Return the exact (erf) GELU of `x` in float32."""
    return (0.5 * x.astype(np.float64) * (1.0 + ERF(x.astype(np.float64) / SQRT2))).astype(
        np.float32
    )


def forward(*, x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Return the network's 9 raw outputs for standardised inputs `x`, computed in float32."""
    h = gelu(x=x @ weights["w0"].T + weights["b0"])
    h = gelu(x=h @ weights["w1"].T + weights["b1"])
    return (h @ weights["w2"].T + weights["b2"]).astype(np.float32)


def mixture(*, raw: np.ndarray, log_std_clamp: tuple[float, float]) -> tuple[np.ndarray, ...]:
    """Return the weights, means, and standard deviations of the 3 components, in float64."""
    logits = raw[:, :3]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_w = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    std = np.exp(np.clip(raw[:, 6:], log_std_clamp[0], log_std_clamp[1]))
    return tuple(a.astype(np.float64) for a in (np.exp(log_w), raw[:, 3:6], std))


def offsets(
    *,
    parts: tuple[np.ndarray, ...],
    levels: list[float],
    steps: int,
    half_width: float,
) -> np.ndarray:
    """Return the mixture's quantile offsets by bisection on its cumulative distribution."""
    w, mean, std = parts
    out = np.empty((len(w), len(levels)))
    for k, level in enumerate(levels):
        lo, hi = np.full(len(w), -half_width), np.full(len(w), half_width)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            z = -(mid[:, None] - mean) / std / SQRT2
            cdf = (w * 0.5 * ERFC(z).astype(np.float64)).sum(axis=1)
            below = cdf < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, k] = 0.5 * (lo + hi)
    return out


def load_weights(*, folder: Path) -> dict[int, dict[str, np.ndarray]]:
    """Return every seed's arrays, keyed by seed."""
    index = json.loads((folder / "weights_index.json").read_text())
    return {
        int(seed): dict(np.load(folder / "weights" / entry["file"]))
        for seed, entry in index["seeds"].items()
    }


def compare(*, name: str, mine: np.ndarray, stored: np.ndarray, tolerance: float) -> float:
    """Return the largest absolute difference and raise when it exceeds `tolerance`."""
    worst = float(np.max(np.abs(mine.astype(np.float64) - stored.astype(np.float64))))
    print(f"  {name}: largest difference {worst:.2e} (tolerance {tolerance:g})", flush=True)
    if not worst <= tolerance:
        msg = f"{name}: largest difference {worst:.3e} exceeds {tolerance:g}"
        raise AssertionError(msg)
    return worst


def check_origin(*, bundle: Path, origin: Path, config: dict, weights: dict) -> dict[str, float]:
    """Recompute one origin's outputs from its input matrix and compare them with the fixtures."""
    solar = config["components"]["solar_plp"]
    readout = solar["mixture_readout"]
    levels = solar["quantile_levels"]
    columns = json.loads((bundle / "components" / "solar_plp" / "columns.json").read_text())[
        "columns"
    ]
    standard = json.loads((bundle / "components" / "solar_plp" / "standardisers.json").read_text())
    mean, std = np.array(standard["mean"]), np.array(standard["std"])
    matrix = pl.read_parquet(origin / "input_matrix.parquet")
    native = pl.read_parquet(origin / "outputs_native.parquet")
    contract = pl.read_parquet(origin / "outputs_contract.parquet")
    daylight = matrix.filter(pl.col("daylight"))
    raw = daylight.select([f"raw__{c}" for c in columns]).to_numpy().astype(np.float64)
    compare(
        name="standardised inputs",
        mine=(raw - mean) / std,
        stored=daylight.select([f"std__{c}" for c in columns]).to_numpy(),
        tolerance=1e-9,
    )
    per_farm = matrix.group_by("time_series_id").len()["len"].to_list()
    if any(n != 672 for n in per_farm):
        msg = f"a farm's input matrix does not have 672 half-hours: {per_farm}"
        raise AssertionError(msg)
    x = ((raw - mean) / std).astype(np.float32)
    mu = daylight["raw__pl_mean"].to_numpy().astype(np.float64)
    keys = daylight.select("time_series_id", "valid_time")
    worst = {"raw": 0.0, "before": 0.0, "after": 0.0, "contract_mw": 0.0}
    per_seed = []
    for seed in sorted(weights):
        out = forward(x=x, weights=weights[seed])
        stored = native.filter(pl.col("seed") == seed)
        joined = keys.join(
            stored, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
        )
        if joined["seed"].null_count():
            msg = f"seed {seed}: a daylight half-hour has no row in outputs_native"
            raise AssertionError(msg)
        worst["raw"] = max(
            worst["raw"],
            compare(
                name=f"seed {seed} raw outputs",
                mine=out,
                stored=joined.select([f"out{i}" for i in range(9)]).to_numpy(),
                tolerance=RAW_TOLERANCE,
            ),
        )
        parts = mixture(raw=out, log_std_clamp=tuple(readout["log_std_clamp"]))
        before = mu[:, None] + offsets(
            parts=parts,
            levels=levels,
            steps=readout["bisection_steps"],
            half_width=readout["bisection_half_width"],
        )
        after = np.sort(np.clip(before, 0.0, solar["quantile_cap"]), axis=1)
        names = solar["quantile_columns"]
        worst["before"] = max(
            worst["before"],
            compare(
                name=f"seed {seed} quantiles before the clamp",
                mine=before,
                stored=joined.select([f"before_{n}" for n in names]).to_numpy(),
                tolerance=QUANTILE_TOLERANCE,
            ),
        )
        worst["after"] = max(
            worst["after"],
            compare(
                name=f"seed {seed} quantiles after the clamp and sort",
                mine=after,
                stored=joined.select([f"after_{n}" for n in names]).to_numpy(),
                tolerance=QUANTILE_TOLERANCE,
            ),
        )
        per_seed.append(after)
    served = np.sort(np.mean(per_seed, axis=0), axis=1)
    farms = {
        f["time_series_id"]: f for f in json.loads((bundle / "farms.json").read_text())["farms"]
    }
    scale = np.array([farms[i]["capacity_scale_mw"] for i in keys["time_series_id"].to_list()])
    mine_mw = served * scale[:, None]
    names = solar["quantile_columns"]
    model_rows = contract.filter((pl.col("source") == "model") & pl.col("daylight"))
    mine = pl.concat(
        [keys, pl.DataFrame(mine_mw, schema=[f"mine_{n}" for n in names], orient="row")],
        how="horizontal",
    )
    joined = model_rows.join(
        mine, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    )
    worst["contract_mw"] = compare(
        name="contract megawatts of the model's daylight half-hours",
        mine=joined.select([f"mine_{n}" for n in names]).to_numpy(),
        stored=joined.select(names).to_numpy(),
        tolerance=CONTRACT_TOLERANCE_MW,
    )
    night = contract.filter((pl.col("source") == "model") & ~pl.col("daylight"))
    if night.height and float(np.abs(night.select(names).to_numpy()).max()) != 0.0:
        msg = "a night half-hour of the contract file is not zero"
        raise AssertionError(msg)
    check_climatology(bundle=bundle, contract=contract, names=names)
    return worst


def check_climatology(*, bundle: Path, contract: pl.DataFrame, names: list[str]) -> None:
    """Check that rows marked `climatology` equal the table, clipped at 0, and zero at night."""
    rows = contract.filter(pl.col("source") == "climatology")
    for series_id in rows["time_series_id"].unique().to_list():
        table = pl.read_parquet(
            bundle / "components" / "solar_plp" / "climatology" / f"{series_id}.parquet"
        )
        part = rows.filter(pl.col("time_series_id") == series_id).with_columns(
            month=pl.col("valid_time").dt.month().cast(pl.Int8),
            half_hour=(
                (pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30 - 1)
                % 48
            ).cast(pl.Int8),
        )
        joined = part.join(
            table, on=["month", "half_hour"], how="left", suffix="_table", maintain_order="left"
        )
        want = joined.select([f"{n}_table" for n in names]).to_numpy().astype(np.float64)
        want = np.where(joined["daylight"].to_numpy()[:, None], np.clip(want, 0.0, None), 0.0)
        compare(
            name=f"climatology rows of series {series_id}",
            mine=want,
            stored=joined.select(names).to_numpy(),
            tolerance=1e-9,
        )


def main() -> None:
    """Check every fixture origin of the bundle named on the command line."""
    bundle = Path(sys.argv[1])
    config = json.loads((bundle / "config.json").read_text())
    weights = load_weights(folder=bundle / "components" / "solar_plp")
    results = {}
    for origin in sorted((bundle / "fixtures" / "solar_plp").glob("origin=*")):
        print(origin.name, flush=True)
        results[origin.name] = check_origin(
            bundle=bundle, origin=origin, config=config, weights=weights
        )
    print(json.dumps(results))
    print("reference check passed")


if __name__ == "__main__":
    main()
