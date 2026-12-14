"""Check a "Solar farm neural net v1" bundle by recomputing its fixtures from the raw weather.

The script is copied into the bundle as `reference_check.py`. It imports only numpy, polars, pvlib,
and the standard library, so production can read it as the specification of the forecast's
arithmetic and run it without torch or scipy. pvlib needs a pandas time index, which the script
builds through `importlib`.

For each fixture origin the script reads `ens_halfhourly.parquet`, which holds the 51 members after
production's `_upsample_nwp_to_half_hourly`, and recomputes:

1. the 11 inputs of stage `weather_to_power`, the four spreads, the lead, and the day-of-year terms;
   the sun elevation and azimuth come from pvlib with each farm's `altitude_m` and `pressure_pa`;
2. each A2 seed's forward pass in float32, the 13 delivery quantiles of the Gaussian mixture by 40
   steps of bisection, the cap and sort, the seed mean, and the cap and sort again;
3. the 21 inputs of stage `calibrator`, each seed's forward pass, the scaling of the 12 offsets, the
   sort and clip, the seed mean, and the clip again;
4. the contract's megawatts: the calibrated quantiles times `power_scale_mw` at every half-hour with
   the sun above the horizon, zero at night, and the climatology table beyond the run's last lead.

Every step is compared with the fixture files. Where a quantile is ill-conditioned (a 1e-5 relative
change of one mixture weight moves it by at least `QUANTILE_TOLERANCE`), the comparison skips it and
every comparison built on the A2 seed mean skips its row; `ill_conditioned_cells` states the rule.
When the bundle holds a `manifest.json`, the script also checks the SHA-256 of every file it lists.

    python -I reference_check.py [bundle folder]

The bundle folder defaults to the folder that holds the script. The exit code is 0 when every
comparison is within its tolerance.
"""

import hashlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
import pvlib

COMPONENT: Final[str] = "solar_farm_nn_v1"
RAW_TOLERANCE: Final[float] = 1e-4
"""Largest absolute difference allowed in a network's raw outputs, which float32 arithmetic sets."""
INPUT_TOLERANCE: Final[float] = 1e-5
"""Largest relative difference allowed in a recomputed input column."""
STANDARDISED_TOLERANCE: Final[float] = 1e-5
"""Largest absolute difference allowed in a standardised input."""
QUANTILE_TOLERANCE: Final[float] = 2e-5
"""Largest absolute difference allowed in a quantile, as a fraction of `power_scale_mw`."""
CONTRACT_TOLERANCE: Final[float] = 2e-5
"""Largest absolute difference allowed in the contract's megawatts, as a fraction of the scale.

Both quantile tolerances equal production's serving plan value of 2e-5 of `power_scale_mw`. The
value was fixed before any real run, because the numpy and the torch float32 read-outs differ by up
to 2.2e-5, and a tolerance set after seeing the results would be a loosened gate."""
WEIGHT_PERTURBATION: Final[float] = 1e-5
"""Relative change applied to one mixture weight, up and down, to test a quantile's conditioning."""
EXCLUDED_ROW_LIMIT: Final[float] = 0.005
"""Largest share of an origin's daylight rows that may be excluded as ill-conditioned."""
LISTED_CELLS: Final[int] = 20
"""The number of excluded cells printed and recorded in full for each origin."""
EXCLUSION_PREFIX: Final[str] = "excluded ill-conditioned quantiles by origin: "
"""The start of the output line that holds the exclusion summary of every origin, as JSON."""
A2_LAYER_NAMES: Final[tuple[str, ...]] = (
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
    "net.4.weight",
    "net.4.bias",
)
CALIBRATOR_LAYER_NAMES: Final[tuple[str, ...]] = (
    "body.0.weight",
    "body.0.bias",
    "body.2.weight",
    "body.2.bias",
    "head.weight",
    "head.bias",
)
SHORT_NAMES: Final[tuple[str, ...]] = ("w0", "b0", "w1", "b1", "w2", "b2")
SQRT2: Final[float] = math.sqrt(2.0)
ERFC = np.frompyfunc(math.erfc, 1, 1)
STALE_ORIGIN_NAME: Final[str] = "stale_run"
EXPECTED_ORIGINS: Final[int] = 4
"""The number of fixture origins a bundle holds (summer, winter, clock change, stale run)."""
FINITE_COLUMNS: Final[tuple[str, ...]] = (
    "ghi_mean",
    "temp_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "cell_mean",
    "elevation_deg",
    "azimuth_sin",
    "azimuth_cos",
    "ghi_sd",
    "temp_sd",
    "wind_sd",
    "pl_sd",
    "lead_scaled",
    "doy",
)
"""The recomputed inputs that must be finite for a model to run on a row."""
STAGE_FILES: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("weather_to_power_inputs.parquet", ("raw__", "std__")),
    ("weather_to_power_quantiles.parquet", ("seed", "mean__")),
    ("calibrator_inputs.parquet", ("raw__", "std__")),
    ("calibrator_quantiles.parquet", ("seed", "mean__")),
)
"""The four stage fixture files and the prefixes of their input and quantile columns."""
ROWS_PER_FARM: Final[int] = 671
"""The half-hours after the origin that each farm has in every fixture file."""


def gelu(*, x: np.ndarray) -> np.ndarray:
    """Return the exact (erf) GELU of `x`, computed in float64 and returned in float32."""
    wide = x.astype(np.float64)
    erf = 1.0 - np.asarray(ERFC(wide / SQRT2), dtype=np.float64)
    return (0.5 * wide * (1.0 + erf)).astype(np.float32)


def silu(*, x: np.ndarray) -> np.ndarray:
    """Return `x * sigmoid(x)` in float32."""
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def forward(*, x: np.ndarray, weights: dict[str, np.ndarray], activation: str) -> np.ndarray:
    """Return a network's raw outputs for standardised inputs `x`, computed in float32.

    Args:
        x: Standardised inputs, shape (rows, inputs).
        weights: The arrays `w0`, `b0`, `w1`, `b1`, `w2`, and `b2` of a three-layer network.
        activation: `gelu` or `silu`.

    Returns:
        The raw outputs, shape (rows, outputs), float32.

    Raises:
        ValueError: If the activation is not `gelu` or `silu`.
    """
    functions = {"gelu": gelu, "silu": silu}
    if activation not in functions:
        msg = f"unknown activation {activation!r}"
        raise ValueError(msg)
    act = functions[activation]
    x32 = x.astype(np.float32)
    h = act(x=x32 @ weights["w0"].T + weights["b0"])
    h = act(x=h @ weights["w1"].T + weights["b1"])
    return (h @ weights["w2"].T + weights["b2"]).astype(np.float32)


def mixture(*, raw: np.ndarray, log_std_clamp: tuple[float, float]) -> tuple[np.ndarray, ...]:
    """Return the weights, means, and standard deviations of the 3 components, in float64."""
    logits = raw[:, :3].astype(np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    std = np.exp(np.clip(raw[:, 6:].astype(np.float64), log_std_clamp[0], log_std_clamp[1]))
    return weights, raw[:, 3:6].astype(np.float64), std


def offsets(
    *, parts: tuple[np.ndarray, ...], levels: list[float], steps: int, half_width: float
) -> np.ndarray:
    """Return the mixture's quantile offsets from its centre, by bisection on its distribution."""
    w, mean, std = parts
    out = np.empty((len(w), len(levels)))
    for k, level in enumerate(levels):
        lo, hi = np.full(len(w), -half_width), np.full(len(w), half_width)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            z = -(mid[:, None] - mean) / std / SQRT2
            cdf = (w * 0.5 * np.asarray(ERFC(z), dtype=np.float64)).sum(axis=1)
            below = cdf < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, k] = 0.5 * (lo + hi)
    return out


def a2_quantiles(
    *, x_std: np.ndarray, mu: np.ndarray, weights: dict[str, np.ndarray], section: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one A2 seed's raw outputs, quantiles before the cap, and quantiles after the cap.

    Args:
        x_std: Standardised inputs, shape (rows, 11).
        mu: The mixture's centre of each row, `pl_mean`, which this function casts to float32.
        weights: The seed's arrays.
        section: The `weather_to_power` section of `config.json`.

    Returns:
        The raw outputs (rows, 9), the quantiles before the cap (rows, 13), and the quantiles after
        the cap and sort (rows, 13), all in units of `power_scale_mw`.
    """
    raw = forward(x=x_std, weights=weights, activation=section["activation"])
    parts = mixture(raw=raw, log_std_clamp=tuple(section["log_std_clamp"]))
    centre = mu.astype(np.float32).astype(np.float64)  # production passes pl_mean through float32
    before = centre[:, None] + offsets(
        parts=parts,
        levels=section["quantile_levels"],
        steps=section["bisection_steps"],
        half_width=section["bisection_range"],
    )
    after = np.sort(np.clip(before, 0.0, section["quantile_cap"]), axis=1)
    return raw, before, after


def ill_conditioned_cells(*, raw: np.ndarray, section: dict) -> np.ndarray:
    """Return which (row, level) quantiles of one A2 seed are ill-conditioned.

    The rule: take each of the 3 mixture weights in turn, multiply it by 1 + `WEIGHT_PERTURBATION`
    and by 1 - `WEIGHT_PERTURBATION`, renormalise the 3 weights to sum to 1, and re-run the
    bisection. That gives 6 perturbed mixtures. A cell is ill-conditioned when the largest absolute
    shift of its offset from the unperturbed offset, in units of `power_scale_mw`, is at least
    `QUANTILE_TOLERANCE`. The shift is measured on the offset before the cap and sort. The cap is a
    clip and the sort a permutation of values, and neither can enlarge a difference between two
    quantile tables, so the offset's shift bounds the shift of the served quantile.

    Args:
        raw: The seed's raw outputs, shape (rows, 9).
        section: The `weather_to_power` section of `config.json`.

    Returns:
        A boolean array (rows, 13), true where the quantile is ill-conditioned.
    """
    w, mean, std = mixture(raw=raw, log_std_clamp=tuple(section["log_std_clamp"]))
    variants = [w]
    for j in range(w.shape[1]):
        for factor in (1.0 + WEIGHT_PERTURBATION, 1.0 - WEIGHT_PERTURBATION):
            changed = w.copy()
            changed[:, j] *= factor
            variants.append(changed / changed.sum(axis=1, keepdims=True))
    count = len(variants)
    stacked = offsets(
        parts=(np.concatenate(variants), np.tile(mean, (count, 1)), np.tile(std, (count, 1))),
        levels=section["quantile_levels"],
        steps=section["bisection_steps"],
        half_width=section["bisection_range"],
    ).reshape(count, len(w), -1)
    shift = np.abs(stacked[1:] - stacked[0]).max(axis=0)
    return shift >= QUANTILE_TOLERANCE


def a2_seed_mean(*, per_seed: list[np.ndarray], cap: float) -> np.ndarray:
    """Return the seed mean of the capped tables, clipped to [0, cap] and sorted again."""
    return np.sort(np.clip(np.mean(per_seed, axis=0), 0.0, cap), axis=1)


def calibrator_features(
    *,
    base: np.ndarray,
    spreads: dict[str, np.ndarray],
    lead_scaled: np.ndarray,
    elevation_deg: np.ndarray,
    doy: np.ndarray,
    section: dict,
) -> np.ndarray:
    """Return the calibrator's inputs, in the order of `section["input_columns"]`.

    Args:
        base: The A2 seed mean, shape (rows, 13), in units of `power_scale_mw`.
        spreads: The member spreads `ghi_sd`, `temp_sd`, `wind_sd`, and `pl_sd`.
        lead_scaled: The lead in hours divided by the maximum lead.
        elevation_deg: The apparent elevation at the end label minus 15 minutes.
        doy: The ordinal day of the UTC end label times 2 pi over `day_of_year_divisor`.
        section: The `calibrator` section of `config.json`.

    Returns:
        The inputs, shape (rows, 21), float64.
    """
    median = section["median_index"]
    columns: dict[str, np.ndarray] = {"q50_frac": base[:, median]}
    names = section["offset_columns"]
    positions = section["offset_positions"]
    for name, position in zip(names, positions, strict=True):
        columns[name] = base[:, position] - base[:, median]
    columns.update(spreads)
    columns["lead_scaled"] = lead_scaled
    columns["elevation_deg"] = elevation_deg
    columns["doy_sin"] = np.sin(doy)
    columns["doy_cos"] = np.cos(doy)
    return np.column_stack([columns[name] for name in section["input_columns"]])


def calibrator_quantiles(
    *,
    x: np.ndarray,
    base: np.ndarray,
    weights: dict[str, np.ndarray],
    standardiser: dict,
    section: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one calibrator seed's raw outputs and its capped, sorted quantiles.

    Args:
        x: The calibrator's inputs, shape (rows, 21).
        base: The A2 seed mean, shape (rows, 13).
        weights: The seed's arrays.
        standardiser: The `mean` and `std` of the standardiser.
        section: The `calibrator` section of `config.json`.

    Returns:
        The raw outputs z (rows, 12) and the quantiles (rows, 13) in units of `power_scale_mw`,
        sorted and then clipped to [0, `quantile_cap`].
    """
    mean, std = np.array(standardiser["mean"]), np.array(standardiser["std"])
    x_std = ((x - mean) / std).astype(np.float32)
    z = forward(x=x_std, weights=weights, activation=section["activation"]).astype(np.float64)
    factor = np.power(2.0, section["scale_range_log2"] * np.tanh(z))
    median = base[:, section["median_index"] : section["median_index"] + 1]
    out = base.copy()
    positions = section["offset_positions"]
    out[:, positions] = median + factor * (base[:, positions] - median)
    out = np.clip(np.sort(out, axis=1), 0.0, section["quantile_cap"])
    return z, out


def sun_position(*, valid_time: pl.Series, farm: dict, sun: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the apparent elevation and the azimuth in degrees at each end label minus 15 minutes.

    Args:
        valid_time: The UTC end labels.
        farm: The farm's entry of `farms.json`.
        sun: The `sun_position` section of `config.json`.

    Returns:
        The apparent elevation (90 minus the apparent zenith) and the azimuth, both in degrees.
    """
    pandas = importlib.import_module("pandas")  # pvlib's input type; no frame is built with it
    instants = (valid_time.dt.offset_by("-15m")).to_numpy()
    index = pandas.DatetimeIndex(instants, tz="UTC")
    position = pvlib.solarposition.get_solarposition(
        index,
        farm["latitude"],
        farm["longitude"],
        altitude=farm["altitude_m"],
        pressure=farm["pressure_pa"],
        temperature=sun["spa"]["temperature_c"],
    )
    return 90.0 - position["apparent_zenith"].to_numpy(), position["azimuth"].to_numpy()


def member_arrays(*, members: pl.DataFrame, n_members: int) -> tuple[pl.DataFrame, dict]:
    """Return the half-hours (sorted) and each variable as an array of shape (half-hours, members).

    Args:
        members: One farm's half-hourly member rows.
        n_members: The number of ensemble members.

    Returns:
        The distinct half-hours with `nwp_init_time` and `valid_time`, and the arrays of every
        column except the keys.

    Raises:
        ValueError: If a half-hour lacks a member.
    """
    ordered = members.sort("valid_time", "ensemble_member")
    if ordered.height % n_members:
        msg = f"{ordered.height} member rows is not a multiple of {n_members}"
        raise ValueError(msg)
    keys = ordered.gather_every(n_members).select("nwp_init_time", "valid_time")
    skip = {"time_series_id", "nwp_init_time", "valid_time", "ensemble_member"}
    arrays = {
        name: ordered[name].cast(pl.Float64).to_numpy().reshape(-1, n_members)
        for name in ordered.columns
        if name not in skip
    }
    return keys, arrays


def recompute_inputs(
    *,
    members: pl.DataFrame,
    farm: dict,
    config: dict,
    max_lead_hours: float,
    doy_divisor: float = 366.0,
) -> pl.DataFrame:
    """Return one farm's input columns for every half-hour, computed from its member rows.

    Args:
        members: The farm's rows of `ens_halfhourly.parquet`.
        farm: The farm's entry of `farms.json`.
        config: The bundle's `config.json`.
        max_lead_hours: The divisor of `lead_scaled` (the calibrator's `lead_divisor_hours`).
        doy_divisor: The divisor of the day-of-year angle (`day_of_year_divisor`).

    Returns:
        One row per half-hour with the A2 inputs, the four spreads, `lead_hours`, `lead_scaled`,
        `doy`, and `daylight`.
    """
    shared = config["shared"]
    constants = shared["physics_lite"]
    magnus = (shared["magnus"]["a"], shared["magnus"]["b_c"])
    keys, a = member_arrays(members=members, n_members=shared["ens_members"])
    wind = np.hypot(a["u10"], a["v10"])
    cell = a["temp"] + a["ghi"] / (constants["faiman_u0"] + constants["faiman_u1"] * wind)
    power = np.clip(
        a["ghi"]
        / constants["reference_irradiance_w_m2"]
        * (
            1.0
            + constants["temperature_coefficient_per_c"]
            * (cell - constants["reference_cell_temperature_c"])
        ),
        constants["clip"][0],
        constants["clip"][1],
    )
    temp_mean, dew_mean = a["temp"].mean(axis=1), a["dew_point"].mean(axis=1)
    humidity = np.clip(
        100.0
        * np.exp(magnus[0] * dew_mean / (magnus[1] + dew_mean))
        / np.exp(magnus[0] * temp_mean / (magnus[1] + temp_mean)),
        shared["magnus"]["clip"][0],
        shared["magnus"]["clip"][1],
    )
    elevation, azimuth = sun_position(
        valid_time=keys["valid_time"], farm=farm, sun=shared["sun_position"]
    )
    lead = (keys["valid_time"] - keys["nwp_init_time"]).dt.total_minutes().to_numpy() / 60.0
    doy = keys["valid_time"].dt.ordinal_day().to_numpy() * (2.0 * math.pi / doy_divisor)
    return keys.select("valid_time").with_columns(
        time_series_id=pl.lit(farm["time_series_id"]).cast(pl.Int32),
        ghi_mean=pl.Series(a["ghi"].mean(axis=1)),
        temp_mean=pl.Series(temp_mean),
        wind_mean=pl.Series(wind.mean(axis=1)),
        relative_humidity=pl.Series(humidity),
        precipitation=pl.Series(a["precipitation"].mean(axis=1)),
        pressure_surface=pl.Series(a["pressure_surface"].mean(axis=1)),
        pl_mean=pl.Series(power.mean(axis=1)),
        cell_mean=pl.Series(cell.mean(axis=1)),
        elevation_deg=pl.Series(elevation),
        azimuth_sin=pl.Series(np.sin(np.radians(azimuth))),
        azimuth_cos=pl.Series(np.cos(np.radians(azimuth))),
        ghi_sd=pl.Series(a["ghi"].std(axis=1)),
        temp_sd=pl.Series(a["temp"].std(axis=1)),
        wind_sd=pl.Series(wind.std(axis=1)),
        pl_sd=pl.Series(power.std(axis=1)),
        lead_hours=pl.Series(lead),
        lead_scaled=pl.Series(lead / max_lead_hours),
        doy=pl.Series(doy),
        daylight=pl.Series(elevation > 90.0 - shared["daylight"]["max_apparent_zenith_deg"]),
    )


def compare(*, name: str, mine: np.ndarray, stored: np.ndarray, tolerance: float) -> float:
    """Return the largest absolute difference and raise when it exceeds `tolerance`.

    Args:
        name: The array's name, used in error messages.
        mine: The array this script computed.
        stored: The array stored in the bundle.
        tolerance: The largest absolute difference allowed.

    Returns:
        The largest absolute difference between `mine` and `stored`, or 0.0 if both are empty.

    Raises:
        AssertionError: If the difference is above the tolerance or not finite.
    """
    if mine.shape != stored.shape:
        msg = f"{name}: shapes {mine.shape} and {stored.shape} differ"
        raise AssertionError(msg)
    if mine.size == 0:
        return 0.0
    worst = float(np.max(np.abs(mine.astype(np.float64) - stored.astype(np.float64))))
    print(f"  {name}: largest difference {worst:.2e} (tolerance {tolerance:g})", flush=True)
    if not worst <= tolerance:
        msg = f"{name}: largest difference {worst:.3e} exceeds {tolerance:g}"
        raise AssertionError(msg)
    return worst


def relative(*, mine: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """Return the differences divided by the larger of 1 and the stored magnitude."""
    return (mine - stored) / np.maximum(1.0, np.abs(stored))


def masked(*, mine: np.ndarray, stored: np.ndarray, keep: np.ndarray | None) -> np.ndarray:
    """Return `mine` with every excluded cell replaced by the stored value, so it compares equal.

    Args:
        mine: The array this script computed, shape (rows, columns).
        stored: The array stored in the bundle, same shape.
        keep: Which cells to compare, shape (rows, columns) or (rows,), or None to compare all.

    Returns:
        `mine`, unchanged where `keep` is true.
    """
    if keep is None:
        return mine
    wanted = keep[:, None] if keep.ndim == 1 else keep
    return np.where(wanted, mine, stored)


def load_weights(*, folder: Path) -> dict[int, dict[str, np.ndarray]]:
    """Return every seed's arrays of one stage, keyed by seed, under the short names `w0` to `b2`.

    The files `weights/seed<N>.npz` hold the layers under their `state_dict` names, which are
    `net.0.weight` to `net.4.bias` for stage `weather_to_power` and `body.0.weight` to `head.bias`
    for stage `calibrator`.
    """
    out = {}
    for file in sorted((folder / "weights").glob("seed*.npz")):
        with np.load(file) as arrays:
            names = A2_LAYER_NAMES if A2_LAYER_NAMES[0] in arrays.files else CALIBRATOR_LAYER_NAMES
            out[int(file.stem.removeprefix("seed"))] = {
                short: np.asarray(arrays[long])
                for short, long in zip(SHORT_NAMES, names, strict=True)
            }
    return out


def keyed(*, frame: pl.DataFrame, keys: pl.DataFrame, name: str) -> pl.DataFrame:
    """Return `frame` re-ordered to `keys`, raising when a key is missing from `frame`."""
    joined = keys.join(
        frame, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    )
    values = [c for c in frame.columns if c not in ("time_series_id", "valid_time")]
    if joined.height != keys.height or joined.select(values).null_count().sum_horizontal().item():
        msg = f"{name}: the fixture holds no row, or a null, for some recomputed half-hours"
        raise AssertionError(msg)
    return joined


def stored_columns(*, frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    """Return the named columns of `frame` as a float64 array."""
    return frame.select(names).to_numpy().astype(np.float64)


def check_quantile_file(
    *,
    stage: str,
    stored_all: pl.DataFrame,
    keys: pl.DataFrame,
    per_seed: dict[int, tuple[np.ndarray, np.ndarray]],
    mean: np.ndarray,
    labels: list[str],
    raw_prefix: str,
    seed_keep: dict[int, np.ndarray] | None = None,
    mean_keep: np.ndarray | None = None,
    raw_keep: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare every seed's raw outputs and quantiles, and the seed mean, with a quantile fixture.

    Args:
        stage: The stage's name, used in messages.
        stored_all: The stage's `*_quantiles.parquet` file.
        keys: The `time_series_id` and `valid_time` of the rows the stage ran on.
        per_seed: For each seed, the raw outputs and the quantiles this script recomputed.
        mean: The recomputed sorted seed mean, shape (rows, 13).
        labels: The quantile labels `p1` to `p99`.
        raw_prefix: `raw` for stage `weather_to_power` and `z` for stage `calibrator`.
        seed_keep: For each seed, the (rows, 13) cells or (rows,) rows of its quantiles to compare;
            None compares all.
        mean_keep: The cells or rows of the seed mean to compare; None compares all.
        raw_keep: The rows of the raw outputs to compare; None compares all.

    Returns:
        The largest difference of the raw outputs, of the per-seed quantiles, and of the mean.
    """
    stored = keyed(frame=stored_all, keys=keys, name=f"{stage} quantiles")
    worst = {"raw": 0.0, "after": 0.0, "mean": 0.0}
    for seed, (raw_out, after) in per_seed.items():
        stored_raw = stored_columns(
            frame=stored, names=[f"seed{seed}__{raw_prefix}{i}" for i in range(raw_out.shape[1])]
        )
        worst["raw"] = max(
            worst["raw"],
            compare(
                name=f"{stage} seed {seed} raw outputs",
                mine=masked(mine=raw_out, stored=stored_raw, keep=raw_keep),
                stored=stored_raw,
                tolerance=RAW_TOLERANCE,
            ),
        )
        stored_after = stored_columns(frame=stored, names=[f"seed{seed}__{n}" for n in labels])
        worst["after"] = max(
            worst["after"],
            compare(
                name=f"{stage} seed {seed} quantiles",
                mine=masked(
                    mine=after,
                    stored=stored_after,
                    keep=None if seed_keep is None else seed_keep[seed],
                ),
                stored=stored_after,
                tolerance=QUANTILE_TOLERANCE,
            ),
        )
    stored_mean = stored_columns(frame=stored, names=[f"mean__{n}" for n in labels])
    worst["mean"] = compare(
        name=f"{stage} sorted seed mean",
        mine=masked(mine=mean, stored=stored_mean, keep=mean_keep),
        stored=stored_mean,
        tolerance=QUANTILE_TOLERANCE,
    )
    return worst


def check_a2(
    *, origin: Path, day: pl.DataFrame, bundle: Path, config: dict, weights: dict
) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
    """Recompute stage `weather_to_power` on the daylight rows and compare it with the fixtures.

    Args:
        origin: The fixture origin's folder.
        day: The recomputed daylight rows, sorted by series and valid time.
        bundle: The bundle folder.
        config: The bundle's `config.json`.
        weights: Every A2 seed's arrays.

    Returns:
        The seed mean of the A2 quantiles (rows, 13), the largest differences found, and the
        (rows, 13) cells that are ill-conditioned in any seed. Those cells are skipped in the
        comparisons of the per-seed quantiles (of that seed) and of the seed mean.
    """
    section = config["components"][COMPONENT]["weather_to_power"]
    stage = bundle / "components" / COMPONENT / "weather_to_power"
    columns = [c["name"] for c in json.loads((stage / "columns.json").read_text())]
    standard = json.loads((stage / "standardisers.json").read_text())
    mean, std = np.array(standard["mean"]), np.array(standard["std"])
    keys = day.select("time_series_id", "valid_time")
    raw = day.select(columns).to_numpy().astype(np.float64)
    x_std = (raw - mean) / std
    stored_inputs = keyed(
        frame=pl.read_parquet(origin / "weather_to_power_inputs.parquet"), keys=keys, name="inputs"
    )
    worst = {"inputs": 0.0, "standardised": 0.0, "raw": 0.0, "after": 0.0, "mean": 0.0}
    worst["inputs"] = compare(
        name="weather_to_power inputs (relative)",
        mine=relative(
            mine=raw,
            stored=stored_columns(frame=stored_inputs, names=[f"raw__{c}" for c in columns]),
        ),
        stored=np.zeros_like(raw),
        tolerance=INPUT_TOLERANCE,
    )
    worst["standardised"] = compare(
        name="weather_to_power standardised inputs",
        mine=x_std,
        stored=stored_columns(frame=stored_inputs, names=[f"std__{c}" for c in columns]),
        tolerance=STANDARDISED_TOLERANCE,
    )
    mu = day["pl_mean"].to_numpy()
    per_seed = {}
    flags = {}
    for seed in sorted(weights):
        raw_out, _, after = a2_quantiles(x_std=x_std, mu=mu, weights=weights[seed], section=section)
        per_seed[seed] = (raw_out, after)
        flags[seed] = ill_conditioned_cells(raw=raw_out, section=section)
    any_flag = np.any(list(flags.values()), axis=0)
    base = a2_seed_mean(per_seed=[a for _, a in per_seed.values()], cap=section["quantile_cap"])
    found = check_quantile_file(
        stage="weather_to_power",
        stored_all=pl.read_parquet(origin / "weather_to_power_quantiles.parquet"),
        keys=keys,
        per_seed=per_seed,
        mean=base,
        labels=section["quantile_labels"],
        raw_prefix="raw",
        seed_keep={seed: ~flag for seed, flag in flags.items()},
        mean_keep=~any_flag,
    )
    return base, {**worst, **found}, any_flag


def check_calibrator(
    *,
    origin: Path,
    day: pl.DataFrame,
    base: np.ndarray,
    bundle: Path,
    config: dict,
    weights: dict,
    keep_rows: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Recompute stage `calibrator` from the A2 seed mean and compare it with the fixtures.

    Args:
        origin: The fixture origin's folder.
        day: The recomputed daylight rows.
        base: The recomputed A2 seed mean (rows, 13).
        bundle: The bundle folder.
        config: The bundle's `config.json`.
        weights: Every calibrator seed's arrays.
        keep_rows: The rows whose A2 quantiles are well-conditioned in every seed. The comparisons
            that depend on the A2 seed mean skip the other rows.

    Returns:
        The calibrated seed mean (rows, 13) in units of `power_scale_mw`, and the largest
        differences found.
    """
    section = config["components"][COMPONENT]["calibrator"]
    labels = config["components"][COMPONENT]["weather_to_power"]["quantile_labels"]
    stage = bundle / "components" / COMPONENT / "calibrator"
    standard = json.loads((stage / "standardisers.json").read_text())
    keys = day.select("time_series_id", "valid_time")
    x = calibrator_features(
        base=base,
        spreads={n: day[n].to_numpy() for n in ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")},
        lead_scaled=day["lead_scaled"].to_numpy(),
        elevation_deg=day["elevation_deg"].to_numpy(),
        doy=day["doy"].to_numpy(),
        section=section,
    )
    stored_inputs = keyed(
        frame=pl.read_parquet(origin / "calibrator_inputs.parquet"), keys=keys, name="inputs"
    )
    columns = section["input_columns"]
    stored_raw = stored_columns(frame=stored_inputs, names=[f"raw__{c}" for c in columns])
    worst = {"inputs": 0.0, "standardised": 0.0, "z": 0.0, "after": 0.0, "mean": 0.0}
    worst["inputs"] = compare(
        name="calibrator inputs (relative)",
        mine=relative(mine=x, stored=stored_raw)[keep_rows],
        stored=np.zeros_like(x)[keep_rows],
        tolerance=QUANTILE_TOLERANCE,
    )
    worst["standardised"] = compare(
        name="calibrator standardised inputs (from the stored raw inputs)",
        mine=(stored_raw - np.array(standard["mean"])) / np.array(standard["std"]),
        stored=stored_columns(frame=stored_inputs, names=[f"std__{c}" for c in columns]),
        tolerance=STANDARDISED_TOLERANCE,
    )
    per_seed = {}
    for seed in sorted(weights):
        per_seed[seed] = calibrator_quantiles(
            x=x, base=base, weights=weights[seed], standardiser=standard, section=section
        )
    served = np.sort(
        np.clip(np.mean([a for _, a in per_seed.values()], axis=0), 0.0, section["quantile_cap"]),
        axis=1,
    )
    found = check_quantile_file(
        stage="calibrator",
        stored_all=pl.read_parquet(origin / "calibrator_quantiles.parquet"),
        keys=keys,
        per_seed=per_seed,
        mean=served,
        labels=labels,
        raw_prefix="z",
        seed_keep=dict.fromkeys(per_seed, keep_rows),
        mean_keep=keep_rows,
        raw_keep=keep_rows,
    )
    return served, {**worst, **found}


def climatology_megawatts(
    *, table: pl.DataFrame, rows: pl.DataFrame, scale: float, config: dict
) -> np.ndarray:
    """Return the climatology fallback in MW for `rows`: clipped to [0, cap x scale] and sorted.

    Args:
        table: The farm's climatology table (`month`, `half_hour`, and the level columns).
        rows: The fixture rows from the climatology, with `valid_time` and `daylight`.
        scale: The farm's `power_scale_mw`.
        config: The bundle's `config.json`.

    Returns:
        The table values in MW, shape (rows, 13), zero where `daylight` is false.
    """
    section = config["components"][COMPONENT]["calibrator"]["climatology_fallback"]
    cap = config["components"][COMPONENT]["calibrator"]["quantile_cap"]
    part = rows.select("valid_time", "daylight").with_columns(
        month=pl.col("valid_time").dt.month().cast(pl.Int8),
        half_hour=(
            (pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30 - 1) % 48
        ).cast(pl.Int8),
    )
    joined = part.join(table, on=["month", "half_hour"], how="left", maintain_order="left")
    values = joined.select(section["columns"]).to_numpy().astype(np.float64)
    values = np.sort(np.clip(values, 0.0, cap * scale), axis=1)
    return np.where(joined["daylight"].to_numpy()[:, None], values, 0.0)


def check_contract(
    *,
    origin: Path,
    day: pl.DataFrame,
    served: np.ndarray,
    bundle: Path,
    config: dict,
    farms: dict[int, dict],
    keep_rows: np.ndarray,
) -> float:
    """Compare the contract file's megawatts with the recomputed calibrated quantiles.

    Args:
        origin: The fixture origin's folder.
        day: The recomputed daylight rows.
        served: The calibrated seed mean (rows, 13) in units of `power_scale_mw`.
        bundle: The bundle folder.
        config: The bundle's `config.json`.
        farms: The entries of `farms.json` by series id.
        keep_rows: The rows of `day` whose A2 quantiles are well-conditioned in every seed. The
            megawatts comparison skips the other rows.

    Returns:
        The largest difference in MW divided by the farm's `power_scale_mw`.

    Raises:
        AssertionError: If a night half-hour is not zero or a flag differs.
    """
    names = config["components"][COMPONENT]["weather_to_power"]["contract_columns"]
    contract = pl.read_parquet(origin / "outputs_contract.parquet")
    scale = np.array([farms[i]["power_scale_mw"] for i in day["time_series_id"].to_list()])
    mine = pl.concat(
        [
            day.select("time_series_id", "valid_time"),
            pl.DataFrame({"keep": keep_rows}),
            pl.DataFrame(
                served * scale[:, None], schema=[f"mine_{n}" for n in names], orient="row"
            ),
        ],
        how="horizontal",
    )
    model_day = contract.filter((pl.col("source") == "model") & pl.col("daylight"))
    joined = model_day.join(
        mine, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
    ).filter(pl.col("keep").fill_null(value=True))
    frac = np.array([farms[i]["power_scale_mw"] for i in joined["time_series_id"].to_list()])
    worst = compare(
        name="contract megawatts of the daylight half-hours (fraction of power_scale_mw)",
        mine=joined.select([f"mine_{n}" for n in names]).to_numpy() / frac[:, None],
        stored=joined.select(names).to_numpy() / frac[:, None],
        tolerance=CONTRACT_TOLERANCE,
    )
    night = contract.filter(~pl.col("daylight"))
    if night.height and float(np.abs(night.select(names).to_numpy()).max()) != 0.0:
        msg = "a night half-hour of the contract file is not zero"
        raise AssertionError(msg)
    return max(
        worst, check_climatology(bundle=bundle, contract=contract, farms=farms, config=config)
    )


def check_climatology(
    *, bundle: Path, contract: pl.DataFrame, farms: dict[int, dict], config: dict
) -> float:
    """Check that rows marked `climatology` equal the table, clipped, sorted, and zero at night."""
    names = config["components"][COMPONENT]["weather_to_power"]["contract_columns"]
    rows = contract.filter(pl.col("source") == "climatology")
    worst = 0.0
    for series_id in rows["time_series_id"].unique().to_list():
        table = pl.read_parquet(
            bundle / "components" / COMPONENT / "climatology" / f"{series_id}.parquet"
        )
        part = rows.filter(pl.col("time_series_id") == series_id)
        scale = farms[series_id]["power_scale_mw"]
        want = climatology_megawatts(table=table, rows=part, scale=scale, config=config)
        worst = max(
            worst,
            compare(
                name=f"climatology rows of series {series_id} (fraction of power_scale_mw)",
                mine=want / scale,
                stored=part.select(names).to_numpy() / scale,
                tolerance=1e-9,
            ),
        )
    return worst


def check_stage_keys(*, origin: Path, rows_per_farm: int = ROWS_PER_FARM) -> int:
    """Check that every stage file has the contract file's keys and `rows_per_farm` rows per farm.

    Args:
        origin: The fixture origin's folder.
        rows_per_farm: The number of rows that each farm must have in each file.

    Returns:
        The number of rows of the contract file.

    Raises:
        AssertionError: If a file has a farm with another row count, or its
            `(time_series_id, valid_time)` keys differ from the keys of `outputs_contract.parquet`.
    """
    keys = ["time_series_id", "valid_time"]
    contract = pl.read_parquet(origin / "outputs_contract.parquet").select(keys).sort(keys)
    for name in ("outputs_contract.parquet", *(n for n, _ in STAGE_FILES)):
        stored = pl.read_parquet(origin / name).select(keys)
        counts = stored.group_by("time_series_id").len()
        wrong = counts.filter(pl.col("len") != rows_per_farm)
        if wrong.height or not counts.height:
            msg = f"{name}: farms without exactly {rows_per_farm} rows: {wrong.to_dicts()}"
            raise AssertionError(msg)
        if not stored.sort(keys).equals(contract):
            msg = f"{name}: the (time_series_id, valid_time) keys differ from outputs_contract"
            raise AssertionError(msg)
    return contract.height


def check_null_mask(*, origin: Path, ran: pl.DataFrame) -> int:
    """Check that every stage file is null exactly where the model did not run.

    Args:
        origin: The fixture origin's folder.
        ran: One row per fixture half-hour of `weather_to_power_inputs.parquet`, with
            `time_series_id`, `valid_time`, and the boolean `model_ran`.

    Returns:
        The number of rows where the model ran.

    Raises:
        AssertionError: If a file lacks a row of the forecast, or a column is null on a row where
            the model ran, or non-null on a row where it did not.
    """
    for name, prefixes in STAGE_FILES:
        stored = pl.read_parquet(origin / name)
        joined = ran.join(
            stored, on=["time_series_id", "valid_time"], how="left", maintain_order="left"
        )
        if stored.height != ran.height or joined.height != ran.height:
            msg = (
                f"{name}: {stored.height} stored rows and {joined.height} joined rows differ from "
                f"the forecast's {ran.height} half-hours"
            )
            raise AssertionError(msg)
        columns = [c for c in stored.columns if c.startswith(prefixes)]
        if not columns:
            msg = f"{name}: no input or quantile columns"
            raise AssertionError(msg)
        missing = joined.filter(pl.col("model_ran")).select(columns).null_count().sum_horizontal()
        present = (
            joined.filter(~pl.col("model_ran"))
            .select(pl.col(c).is_not_null().sum() for c in columns)
            .sum_horizontal()
        )
        if missing.item() or present.item():
            msg = (
                f"{name}: {missing.item()} nulls on rows where the model ran and "
                f"{present.item()} values on rows where it did not"
            )
            raise AssertionError(msg)
    return int(ran["model_ran"].sum())


def exclusion_summary(*, day: pl.DataFrame, flagged: np.ndarray, labels: list[str]) -> dict:
    """Return, print, and enforce the count of cells excluded as ill-conditioned.

    Args:
        day: The recomputed daylight rows.
        flagged: The (rows, 13) cells that are ill-conditioned in any A2 seed.
        labels: The quantile labels `p1` to `p99`.

    Returns:
        The number of daylight rows, of excluded rows and their share, the number of excluded cells
        for each level, and the first `LISTED_CELLS` excluded cells.

    Raises:
        AssertionError: If more than `EXCLUDED_ROW_LIMIT` of the daylight rows are excluded.
    """
    rows = int(flagged.any(axis=1).sum())
    share = rows / max(1, day.height)
    cell_rows, cell_levels = np.nonzero(flagged)
    cells = [
        {
            "time_series_id": int(day["time_series_id"][int(r)]),
            "valid_time": day["valid_time"][int(r)].isoformat(),
            "level": labels[int(k)],
        }
        for r, k in zip(cell_rows[:LISTED_CELLS], cell_levels[:LISTED_CELLS], strict=True)
    ]
    summary = {
        "daylight_rows": day.height,
        "excluded_rows": rows,
        "excluded_row_share": share,
        "excluded_cells_by_level": {
            n: int(c) for n, c in zip(labels, flagged.sum(axis=0), strict=True)
        },
        "excluded_cells_total": int(flagged.sum()),
        "first_excluded_cells": cells,
    }
    print(
        f"  ill-conditioned quantiles: {rows} of {day.height} daylight rows excluded "
        f"({share:.3%}); cells by level {summary['excluded_cells_by_level']}",
        flush=True,
    )
    for cell in cells:
        print(f"    excluded {cell}", flush=True)
    if share > EXCLUDED_ROW_LIMIT:
        msg = (
            f"{rows} of {day.height} daylight rows ({share:.3%}) are ill-conditioned, "
            f"above the limit of {EXCLUDED_ROW_LIMIT:.1%}"
        )
        raise AssertionError(msg)
    return summary


def check_origin(
    *,
    bundle: Path,
    origin: Path,
    config: dict,
    farms: dict[int, dict],
    weights: dict,
    rows_per_farm: int = ROWS_PER_FARM,
) -> tuple[dict[str, float], dict]:
    """Recompute one fixture origin from its raw member file and compare every step.

    Args:
        bundle: The bundle folder.
        origin: The origin's fixture folder.
        config: The bundle's `config.json`.
        farms: The entries of `farms.json` by series id.
        weights: The weights of both stages, `weather_to_power` and `calibrator`.
        rows_per_farm: The number of rows that each farm must have in each fixture file.

    Returns:
        The largest difference of each step, and the summary of the cells excluded as
        ill-conditioned (see `exclusion_summary`).

    Raises:
        AssertionError: If a daylight flag differs from the fixtures, or too many rows are
            ill-conditioned.
    """
    check_stage_keys(origin=origin, rows_per_farm=rows_per_farm)
    members = pl.read_parquet(origin / "ens_halfhourly.parquet")
    calibrator = config["components"][COMPONENT]["calibrator"]
    frames = [
        recompute_inputs(
            members=members.filter(pl.col("time_series_id") == series_id),
            farm=farms[series_id],
            config=config,
            max_lead_hours=calibrator["lead_divisor_hours"],
            doy_divisor=calibrator["day_of_year_divisor"],
        )
        for series_id in sorted(members["time_series_id"].unique().to_list())
    ]
    stored_flags = pl.read_parquet(origin / "weather_to_power_inputs.parquet").select(
        "time_series_id", "valid_time", "daylight"
    )
    # The fixtures hold the half-hours after the origin only; the member file holds earlier ones.
    mine = (
        pl.concat(frames)
        .join(
            stored_flags.select("time_series_id", "valid_time"),
            on=["time_series_id", "valid_time"],
            how="semi",
        )
        .sort("time_series_id", "valid_time")
    )
    flags = mine.select("time_series_id", "valid_time", "daylight").join(
        stored_flags, on=["time_series_id", "valid_time"], how="left", suffix="_stored"
    )
    if not (flags["daylight"] == flags["daylight_stored"]).all():
        msg = "the recomputed daylight flags differ from the fixtures"
        raise AssertionError(msg)
    max_lead = config["shared"]["lead_hours"]["max_inclusive"]
    mine = mine.with_columns(
        model_ran=pl.col("daylight")
        & (pl.col("lead_hours") <= max_lead)
        & pl.all_horizontal(pl.col(c).is_finite() for c in FINITE_COLUMNS)
    )
    ran = stored_flags.select("time_series_id", "valid_time").join(
        mine.select("time_series_id", "valid_time", "model_ran"),
        on=["time_series_id", "valid_time"],
        how="left",
        maintain_order="left",
    )
    check_null_mask(origin=origin, ran=ran.with_columns(pl.col("model_ran").fill_null(False)))
    day = mine.filter(pl.col("model_ran"))
    base, a2_worst, flagged = check_a2(
        origin=origin, day=day, bundle=bundle, config=config, weights=weights["weather_to_power"]
    )
    labels = config["components"][COMPONENT]["weather_to_power"]["quantile_labels"]
    summary = exclusion_summary(day=day, flagged=flagged, labels=labels)
    keep_rows = ~flagged.any(axis=1)
    served, cal_worst = check_calibrator(
        origin=origin,
        day=day,
        base=base,
        bundle=bundle,
        config=config,
        weights=weights["calibrator"],
        keep_rows=keep_rows,
    )
    contract_worst = check_contract(
        origin=origin,
        day=day,
        served=served,
        bundle=bundle,
        config=config,
        farms=farms,
        keep_rows=keep_rows,
    )
    return {
        **{f"weather_to_power_{k}": v for k, v in a2_worst.items()},
        **{f"calibrator_{k}": v for k, v in cal_worst.items()},
        "contract_fraction_of_power_scale": contract_worst,
    }, summary


def check_hashes(*, bundle: Path) -> int:
    """Check the SHA-256 of every file the manifest lists; return the number of files checked.

    Args:
        bundle: The bundle folder that holds `manifest.json`.

    Returns:
        The number of files whose hash was checked.

    Raises:
        AssertionError: If a listed file is missing or its hash differs.
    """
    manifest_path = bundle / "manifest.json"
    if not manifest_path.exists():
        return 0
    listed = json.loads(manifest_path.read_text())["sha256"]
    for name, expected in listed.items():
        path = bundle / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            msg = f"{name}: missing or its SHA-256 differs from the manifest"
            raise AssertionError(msg)
    return len(listed)


def fixture_origins(*, bundle: Path) -> list[Path]:
    """Return the bundle's fixture origin folders, requiring all of them.

    Args:
        bundle: The bundle folder.

    Returns:
        The origin folders, sorted by name.

    Raises:
        AssertionError: If the bundle holds fewer than `EXPECTED_ORIGINS` origins, or its manifest
            lists an origin whose folder is missing.
    """
    found = sorted((bundle / "fixtures" / COMPONENT).glob("origin=*"))
    if len(found) != EXPECTED_ORIGINS:
        msg = f"the bundle holds {len(found)} fixture origins, not {EXPECTED_ORIGINS}"
        raise AssertionError(msg)
    manifest_path = bundle / "manifest.json"
    listed = (
        json.loads(manifest_path.read_text()).get("fixture_origins")
        if manifest_path.exists()
        else None
    )
    if listed:
        wanted = sorted(f"origin={o['contract_origin_utc'][:10]}" for o in listed)
        if wanted != [f.name for f in found]:
            msg = f"the manifest lists origins {wanted}, the bundle holds {[f.name for f in found]}"
            raise AssertionError(msg)
    return found


def main() -> None:
    """Check every fixture origin of the bundle named on the command line.

    The optional second argument replaces the 671 rows per farm that each fixture file must hold
    (only the unit tests, which use a one-farm bundle, pass it).
    """
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    rows_per_farm = int(sys.argv[2]) if len(sys.argv) > 2 else ROWS_PER_FARM
    config = json.loads((bundle / "config.json").read_text())
    farms = {
        f["time_series_id"]: f for f in json.loads((bundle / "farms.json").read_text())["farms"]
    }
    base = bundle / "components" / COMPONENT
    weights = {
        "weather_to_power": load_weights(folder=base / "weather_to_power"),
        "calibrator": load_weights(folder=base / "calibrator"),
    }
    print(f"hashes checked: {check_hashes(bundle=bundle)}", flush=True)
    results = {}
    exclusions = {}
    for origin in fixture_origins(bundle=bundle):
        print(origin.name, flush=True)
        results[origin.name], exclusions[origin.name] = check_origin(
            bundle=bundle,
            origin=origin,
            config=config,
            farms=farms,
            weights=weights,
            rows_per_farm=rows_per_farm,
        )
    print(f"{EXCLUSION_PREFIX}{json.dumps(exclusions)}")
    print(json.dumps(results))
    print("reference check passed")


if __name__ == "__main__":
    main()
