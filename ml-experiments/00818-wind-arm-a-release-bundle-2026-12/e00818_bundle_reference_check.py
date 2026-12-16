"""Check a wind bundle's fixtures with a numpy-only recomputation of the whole forecast path.

The script is copied into the bundle as `reference_check.py`. It imports only numpy, polars, and the
standard library, so production can read it as the specification of the wind forecast's arithmetic
and run it without torch or scipy. For each fixture origin it recomputes, and compares with the
fixture files:

1. the half-hourly members' wind speed, direction sine and cosine, and temperature, from the
   native 10 m and 100 m wind components (PCHIP through each member's stamps, temperature linear);
2. the 10 case summaries of `weather_columns` (mean and population standard deviation over the 51
   members) from those half-hourly members, on rows whose weather is present, and the lead and farm
   columns of the network's inputs (`network_input_columns` of `config.json`);
3. the `masked` indicator of the origin's scenario (`scenario.json`), and, on masked rows, the ten
   summaries, which must equal `fill_values` of `columns.json`;
4. the standardised inputs, each seed's raw outputs (float32 forward pass, GELU, 9 outputs), the 13
   quantile offsets (40 bisection steps on the mixture), each row's widening constant (`k_masked` on
   a masked row, `k_full_weather` on any other), the clamp to 0 to `quantile_cap`, the sort, the
   seed mean, a second clamp and sort, and the megawatts (times `capacity_scale_mw`);
5. a half-hour more than 347.5 hours after the run's 00 UTC start, which is a masked row whose lead
   terms are measured from the 09:00 UTC stamp of the 00 UTC run of the contract origin's day.

Differences in quantiles are in fractions of `capacity_scale_mw` unless a name says megawatts.

```bash
python reference_check.py <bundle folder>
```

The exit code is 0 when every comparison is within its tolerance.
"""

import json
import math
import sys
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

HALF_HOUR_TOLERANCE: Final[float] = 2e-4
"""Largest difference allowed in a half-hourly member value (Float32 rounding and PCHIP)."""
SUMMARY_TOLERANCE: Final[float] = 2e-5
RAW_TOLERANCE: Final[float] = 1e-4
QUANTILE_TOLERANCE: Final[float] = 1e-5
CONTRACT_TOLERANCE_MW: Final[float] = 1e-3
LAST_LEAD_RUN_HOURS: Final[float] = 347.5
SQRT2: Final[float] = math.sqrt(2.0)
ERF = np.frompyfunc(math.erf, 1, 1)
ERFC = np.frompyfunc(math.erfc, 1, 1)
COMPONENTS: Final[tuple[str, ...]] = ("wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m")


def pchip(*, x: np.ndarray, y: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return the PCHIP interpolant (Fritsch and Carlson, as SciPy builds it) of `y` at `targets`.

    Args:
        x: Increasing sample positions, shape (n,), with n of at least 3.
        y: Values, shape (n, columns).
        targets: Positions inside [x[0], x[-1]].

    Returns:
        The interpolated values, shape (len(targets), columns).
    """
    h = np.diff(x)
    delta = np.diff(y, axis=0) / h[:, None]
    slope = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        d0, d1 = delta[k - 1], delta[k]
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        same = d0 * d1 > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic = (w1 + w2) / (w1 / d0 + w2 / d1)
        slope[k] = np.where(same, harmonic, 0.0)

    def edge(h0: float, h1: float, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        d = np.where(np.sign(d) != np.sign(m0), 0.0, d)
        return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3 * np.abs(m0)), 3 * m0, d)

    slope[0] = edge(h[0], h[1], delta[0], delta[1])
    slope[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
    index = np.clip(np.searchsorted(x, targets, side="right") - 1, 0, len(x) - 2)
    t = ((targets - x[index]) / h[index])[:, None]
    hh = h[index][:, None]
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    return (
        h00 * y[index] + h10 * hh * slope[index] + h01 * y[index + 1] + h11 * hh * slope[index + 1]
    )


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


def mixture(
    *, raw: np.ndarray, log_std_clamp: tuple[float, float], k: float | np.ndarray
) -> tuple[np.ndarray, ...]:
    """Return the weights, means, and k-widened standard deviations of the 3 components."""
    logits = raw[:, :3]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_w = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    std = np.exp(np.clip(raw[:, 6:], log_std_clamp[0], log_std_clamp[1])).astype(np.float64)
    return np.exp(log_w).astype(np.float64), raw[:, 3:6].astype(np.float64), std * k


def offsets(
    *, parts: tuple[np.ndarray, ...], levels: list[float], steps: int, half_width: float
) -> np.ndarray:
    """Return the mixture's quantile offsets by bisection on its cumulative distribution."""
    w, mean, std = parts
    out = np.empty((len(w), len(levels)))
    for column, level in enumerate(levels):
        lo, hi = np.full(len(w), -half_width), np.full(len(w), half_width)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            z = -(mid[:, None] - mean) / std / SQRT2
            cdf = (w * 0.5 * ERFC(z).astype(np.float64)).sum(axis=1)
            below = cdf < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, column] = 0.5 * (lo + hi)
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


def check_half_hourly(*, origin: Path, weather: list[str]) -> dict[str, float]:
    """Recompute the half-hourly members and the case summaries from the native components.

    Args:
        origin: The fixture origin's folder.
        weather: The 10 summary columns, named `<variable>_mean` or `<variable>_sd`, where the
            variable is `speed10`, `speed100`, `dir_sin`, `dir_cos`, or `temp`.

    Returns:
        The largest differences of the half-hourly members and of the summaries.
    """
    native = pl.read_parquet(origin / "ens_native.parquet")
    half = pl.read_parquet(origin / "ens_halfhourly.parquet")
    matrix = pl.read_parquet(origin / "input_matrix.parquet")
    variable = {
        "speed10": "wind_speed_10m",
        "speed100": "wind_speed_100m",
        "dir_sin": "wind_dir_sin_100m",
        "dir_cos": "wind_dir_cos_100m",
        "temp": "temperature_c",
    }
    worst = {"half_hourly": 0.0, "summaries": 0.0}
    init = native["init_time"][0]
    for series in half["time_series_id"].unique().to_list():
        part = half.filter(pl.col("time_series_id") == series).sort("ensemble_member", "valid_time")
        times = part.filter(pl.col("ensemble_member") == 0)["valid_time"]
        targets = (times - init).dt.total_microseconds().to_numpy() / 3.6e9
        grids: dict[str, list[np.ndarray]] = {name: [] for name in variable.values()}
        for member in range(51):
            stamps = native.filter(
                (pl.col("time_series_id") == series) & (pl.col("ensemble_member") == member)
            ).sort("valid_time")
            hours = (stamps["valid_time"] - init).dt.total_microseconds().to_numpy() / 3.6e9
            values = stamps.select(list(COMPONENTS)).to_numpy().astype(np.float64)
            inter = pchip(x=hours, y=values, targets=targets)
            columns = {}
            for height, (u, v) in (("10m", (0, 1)), ("100m", (2, 3))):
                columns[f"wind_speed_{height}"] = np.hypot(inter[:, u], inter[:, v])
                bearing = (np.arctan2(inter[:, u], inter[:, v]) * 180 / math.pi + 180) % 360
                columns[f"wind_dir_sin_{height}"] = np.sin(bearing * math.pi / 180)
                columns[f"wind_dir_cos_{height}"] = np.cos(bearing * math.pi / 180)
            columns["temperature_c"] = np.interp(
                targets, hours, stamps["temperature_2m"].to_numpy().astype(np.float64)
            )
            rows = part.filter(pl.col("ensemble_member") == member)
            for name in variable.values():
                grids[name].append(columns[name])
                worst["half_hourly"] = max(
                    worst["half_hourly"],
                    compare(
                        name=f"series {series} member {member} {name}",
                        mine=columns[name],
                        stored=rows[name].to_numpy(),
                        tolerance=HALF_HOUR_TOLERANCE,
                    ),
                )
        stored = (
            matrix.filter(pl.col("time_series_id") == series)
            .sort("valid_time")
            .filter(pl.col("valid_time").is_in(times.implode()))
        )
        if stored.height != times.len():
            msg = (
                f"series {series}: {times.len()} half-hours of members, {stored.height} matrix rows"
            )
            raise AssertionError(msg)
        for column in weather:
            name, kind = column.rsplit("_", 1)
            grid = np.stack(grids[variable[name]], axis=1)
            mine = grid.mean(axis=1) if kind == "mean" else grid.std(axis=1)
            order = np.argsort(times.to_numpy())
            present = stored["raw__masked"].to_numpy() == 0.0
            if present.any():
                worst["summaries"] = max(
                    worst["summaries"],
                    compare(
                        name=f"series {series} summary {column}",
                        mine=mine[order][present],
                        stored=stored[f"raw__{column}"].to_numpy()[present],
                        tolerance=SUMMARY_TOLERANCE,
                    ),
                )
    return worst


def scenario_mask(*, origin: Path, lead_run_hours: np.ndarray) -> np.ndarray:
    """Return the rows an origin's scenario masks, by `scenario.json`."""
    info = json.loads((origin / "scenario.json").read_text())
    late = lead_run_hours > LAST_LEAD_RUN_HOURS
    if info["scenario"] == "full":
        return late
    if info["scenario"] == "whole_run_missing":
        return np.ones(len(lead_run_hours), dtype=bool)
    return late | (lead_run_hours > info["cutoff_hours"])


def check_masked_inputs(
    *, origin: Path, matrix: pl.DataFrame, weather: list[str], fill: list[float]
) -> float:
    """Check `masked`, and that masked rows carry `fill_values` in the ten weather summaries."""
    init = pl.read_parquet(origin / "ens_native.parquet")["init_time"][0]
    lead_run = (matrix["valid_time"] - init).dt.total_microseconds().to_numpy() / 3.6e9
    mask = scenario_mask(origin=origin, lead_run_hours=lead_run)
    worst = compare(
        name="masked indicator",
        mine=mask.astype(np.float64),
        stored=matrix["raw__masked"].to_numpy(),
        tolerance=1e-9,
    )
    if mask.any():
        for i, name in enumerate(weather):
            worst = max(
                worst,
                compare(
                    name=f"masked rows' {name}",
                    mine=np.full(int(mask.sum()), fill[i]),
                    stored=matrix[f"raw__{name}"].to_numpy()[mask],
                    tolerance=1e-9,
                ),
            )
    return worst


def origin_date(*, origin: Path) -> date:
    """Return the contract origin's date, from the fixture folder's name `origin=<date>[-...]`."""
    return date.fromisoformat(origin.name.removeprefix("origin=")[:10])


def check_design_columns(
    *, config: dict, bundle: Path, origin: Path, matrix: pl.DataFrame, columns: list[str]
) -> float:
    """Recompute the lead terms and the one-hot farm columns and compare them with `raw__*`.

    The lead is the valid time minus the run's 09:00 UTC stamp (the 00 UTC run start plus
    `run_to_stamp_hours`), the same as the contract's `lead_hours`. A row more than 347.5 h after
    the run's start is shifted back by 24 h times the whole days between the run's date and the
    contract origin's date.
    """
    init = pl.read_parquet(origin / "ens_native.parquet")["init_time"][0]
    stamp_hours = config["shared"]["network_lead_hours"]["run_to_stamp_hours"]
    lead_run = (matrix["valid_time"] - init).dt.total_microseconds().to_numpy() / 3.6e9
    shift_days = (origin_date(origin=origin) - init.date()).days
    lead = lead_run - stamp_hours - np.where(lead_run > LAST_LEAD_RUN_HOURS, 24.0 * shift_days, 0.0)
    angle = 2 * math.pi * lead / 24.0
    worst = 0.0
    for name, stored, mine_lead in (
        ("network_lead_hours", matrix["network_lead_hours"].to_numpy(), lead),
        ("lead_hours", matrix["lead_hours"].to_numpy(), lead_run - stamp_hours),
    ):
        worst = max(
            worst, compare(name=f"matrix {name}", mine=mine_lead, stored=stored, tolerance=1e-9)
        )
    mine = {
        "lead_sin_24h": np.sin(angle),
        "lead_cos_24h": np.cos(angle),
        "lead_hours_over_100": lead / 100.0,
    }
    farms = json.loads((bundle / "farms.json").read_text())["farms"]
    series = matrix["time_series_id"].to_numpy()
    for farm in farms:
        mine[farm["input_column"]] = (series == farm["time_series_id"]).astype(np.float64)
    for name, values in mine.items():
        if name not in columns:
            msg = f"the design column {name} is not in columns.json"
            raise AssertionError(msg)
        worst = max(
            worst,
            compare(
                name=f"design column {name}",
                mine=values,
                stored=matrix[f"raw__{name}"].to_numpy(),
                tolerance=1e-9,
            ),
        )
    return worst


def check_origin(*, bundle: Path, origin: Path, config: dict, weights: dict) -> dict[str, float]:
    """Recompute one origin's outputs from its input matrix and compare them with the fixtures."""
    wind = config["components"]["wind_s"]
    readout = wind["mixture_readout"]
    levels = wind["quantile_levels"]
    names = wind["quantile_columns"]
    k_masked = wind["widening_constant_k_masked"]
    k_full = wind["widening_constant_k_full_weather"]
    component = bundle / "components" / "wind_s"
    columns = json.loads((component / "columns.json").read_text())["columns"]
    standard = json.loads((component / "standardisers.json").read_text())
    mean, std = np.array(standard["mean"]), np.array(standard["std"])
    constant = standard["constant"]
    matrix = pl.read_parquet(origin / "input_matrix.parquet")
    native = pl.read_parquet(origin / "outputs_native.parquet")
    contract = pl.read_parquet(origin / "outputs_contract.parquet")
    run_start = pl.read_parquet(origin / "ens_native.parquet")["init_time"][0]
    stamp = config["shared"]["network_lead_hours"]["run_to_stamp_hours"]
    contract_lead = compare(
        name="contract lead_hours",
        mine=(contract["valid_time"] - run_start).dt.total_microseconds().to_numpy() / 3.6e9
        - stamp,
        stored=contract["lead_hours"].to_numpy(),
        tolerance=1e-9,
    )
    worst = check_half_hourly(origin=origin, weather=wind["weather_columns"])
    worst["contract_lead_hours"] = contract_lead
    worst["masked_inputs"] = check_masked_inputs(
        origin=origin,
        matrix=matrix,
        weather=wind["weather_columns"],
        fill=json.loads((component / "columns.json").read_text())["fill_values"],
    )
    k_row = np.where(matrix["raw__masked"].to_numpy() == 1.0, k_masked, k_full)[:, None]
    worst["design_columns"] = check_design_columns(
        config=config, bundle=bundle, origin=origin, matrix=matrix, columns=columns
    )
    raw = matrix.select([f"raw__{c}" for c in columns]).to_numpy().astype(np.float64)
    compare(
        name="standardised inputs",
        mine=(raw - mean) / std,
        stored=matrix.select([f"std__{c}" for c in columns]).to_numpy(),
        tolerance=1e-9,
    )
    x = ((raw - mean) / std).astype(np.float32)
    keys = matrix.select("time_series_id", "valid_time")
    worst |= {"raw": 0.0, "before": 0.0, "after": 0.0, "contract_mw": 0.0}
    per_seed = []
    for seed in sorted(weights):
        out = forward(x=x, weights=weights[seed])
        joined = keys.join(
            native.filter(pl.col("seed") == seed),
            on=["time_series_id", "valid_time"],
            how="left",
            maintain_order="left",
        )
        if joined["seed"].null_count():
            msg = f"seed {seed}: a half-hour has no row in outputs_native"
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
        parts = mixture(raw=out, log_std_clamp=tuple(readout["log_std_clamp"]), k=k_row)
        before = constant + offsets(
            parts=parts,
            levels=levels,
            steps=readout["bisection_steps"],
            half_width=readout["bisection_half_width"],
        )
        after = np.sort(np.clip(before, 0.0, wind["quantile_cap"]), axis=1)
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
    served = np.sort(np.clip(np.mean(per_seed, axis=0), 0.0, wind["quantile_cap"]), axis=1)
    farms = {
        f["time_series_id"]: f for f in json.loads((bundle / "farms.json").read_text())["farms"]
    }
    scale = np.array([farms[i]["capacity_scale_mw"] for i in keys["time_series_id"].to_list()])
    mine = pl.concat(
        [
            keys,
            pl.DataFrame(
                served * scale[:, None], schema=[f"mine_{n}" for n in names], orient="row"
            ),
        ],
        how="horizontal",
    )
    model_rows = contract.filter(pl.col("source") == "model")
    joined = model_rows.join(
        mine, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    )
    worst["contract_mw"] = compare(
        name="contract megawatts of the model's half-hours",
        mine=joined.select([f"mine_{n}" for n in names]).to_numpy(),
        stored=joined.select(names).to_numpy(),
        tolerance=CONTRACT_TOLERANCE_MW,
    )
    return worst


def main() -> None:
    """Check every fixture origin of the bundle named on the command line."""
    bundle = Path(sys.argv[1])
    config = json.loads((bundle / "config.json").read_text())
    weights = load_weights(folder=bundle / "components" / "wind_s")
    results = {}
    for origin in sorted((bundle / "fixtures" / "wind_s").glob("origin=*")):
        print(origin.name, flush=True)
        results[origin.name] = check_origin(
            bundle=bundle, origin=origin, config=config, weights=weights
        )
    print(json.dumps(results))
    print("reference check passed")


if __name__ == "__main__":
    main()
