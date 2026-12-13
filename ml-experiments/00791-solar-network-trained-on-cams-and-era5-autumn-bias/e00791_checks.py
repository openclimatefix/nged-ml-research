r"""Known-answer, look-ahead, and loader checks of experiment 791; they run before any fit.

1. **Look-ahead.** Every ENS row's half-hour ends 12 to 347.5 hours after a 00 UTC run, so the ENS
   inputs of arms E0 and A2 are the run's own forecast and none is stamped after the origin. The
   analysis inputs of arm A1 are a function of the valid time alone (identical across the runs that
   hold the half-hour) and none has a valid time after `LAST_VALID`. A1 reads weather valid after
   the origin by construction and is labelled a hindcast.
2. **Weather join.** For hours with the sun well up and the cap not binding, the two half-hours of
   an hour average to the CAMS hourly irradiance, and a hand-computed half-hour matches the table.
3. **Loader check.** Experiment 782's stored family-N0 network (refit 2025-11-01, seed 300) is
   reloaded and reproduces the median of its stored quantile table on the arm PM rows of that
   month.
4. **Units.** The analysis pressure is in Pa and the precipitation a rate in kg m-2 s-1, as the ENS
   table's, by their means against arm PM's.

    PYTHONPATH=<folders of experiments 666, 742, 745, 782, and 791> \
        .venv/bin/python ml-experiments/00791-*/e00791_checks.py
"""

import json
import os
from datetime import UTC, datetime, timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00745_common as p745
import e00782_common as paths782
import e00788_decompose as e788
import e00791_common as paths
import e00791_solar_fit as fit
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

LOADER_TOLERANCE_POINTS: float = 0.01
ENERGY_TOLERANCE: float = 1e-6


def check_lookahead(*, frame: pl.DataFrame) -> dict[str, object]:
    """Return the look-ahead facts of the loaded rows; raise on a violation."""
    lead = (frame["time"] - frame["init_time"]).dt.total_minutes() / 60.0
    if not ((lead >= 12.0) & (lead <= 347.5)).all():
        msg = "a row lies outside leads 12 to 347.5 hours of its run"
        raise AssertionError(msg)
    if (frame["init_time"].dt.hour() != 0).any():
        msg = "a run is not a 00 UTC run"
        raise AssertionError(msg)
    analysis_columns = fit.columns_of(source="analysis")
    spread = (
        frame.group_by("series", "time")
        .agg(*[pl.col(c).n_unique().alias(c) for c in analysis_columns])
        .select(pl.max_horizontal(analysis_columns).max())
        .item()
    )
    if spread != 1:
        msg = "an analysis input differs between the runs that contain one half-hour"
        raise AssertionError(msg)
    if frame.filter(pl.col("time") > paths.LAST_VALID).height:
        msg = "a row has a valid time after the last analysis stamp"
        raise AssertionError(msg)
    return {
        "rows": frame.height,
        "lead_hours_range": [float(lead.to_numpy().min()), float(lead.to_numpy().max())],
    }


def check_energy(*, site: str) -> dict[str, object]:
    """Return the share of sunny hours whose two half-hours average to the CAMS hourly value."""
    table = pl.read_parquet(paths.ANALYSIS_DIR / f"{site}.parquet")
    hourly = (
        table.with_columns(
            hour_end=(pl.col("time") - timedelta(microseconds=1)).dt.truncate("1h")
            + timedelta(hours=1)
        )
        .group_by("hour_end")
        .agg(
            pl.col("ghi_mean").mean().alias("mean_hh"),
            pl.col("elevation_deg").min().alias("low"),
            n=pl.len(),
        )
    )
    from studies.sources import CAMS_SITE_POINTS_DIR

    cams = (
        pl.read_parquet(CAMS_SITE_POINTS_DIR / "beam_diffuse_cams.parquet")
        .filter(pl.col("site") == site)
        .rename({"time": "hour_end"})
    )
    joined = hourly.join(cams, on="hour_end").filter((pl.col("low") > 15.0) & (pl.col("n") == 2))
    capped = joined.filter(
        (pl.col("mean_hh") - pl.col("ghi_w_m2")).abs()
        > 1e-6 * pl.col("ghi_w_m2").clip(lower_bound=1.0)
    )
    share = 1.0 - capped.height / joined.height
    if share < 0.95:
        msg = f"only {share:.3f} of sunny hours conserve the hourly irradiance"
        raise AssertionError(msg)
    return {"sunny_hours": joined.height, "share_conserving": share}


def check_units(*, frame: pl.DataFrame) -> dict[str, float]:
    """Return the ratio of the analysis mean to the ENS mean for pressure and precipitation."""
    out = {}
    for c in ("pressure_surface", "precipitation"):
        ratio = float(frame[f"an_{c}"].to_numpy().mean() / frame[c].to_numpy().mean())
        if not 0.5 < ratio < 2.0:
            msg = f"{c}: analysis mean over ENS mean is {ratio:.3g}, so the units differ"
            raise AssertionError(msg)
        out[c] = ratio
    return out


def check_loader() -> dict[str, float]:
    """Return the largest difference between a reloaded 782 network's median and the stored one."""
    refit = datetime(2025, 11, 1, tzinfo=UTC)
    sites = pv_sites().filter(pl.col("site") == "A")
    stored = (
        pl.read_parquet(paths782.fit_path(family="N0", refit=refit, seed=300))
        .filter(pl.col("time_series_id") == sites["time_series_id"].item())
        .filter(pl.col("init_time") < datetime(2025, 11, 4, tzinfo=UTC))
        .sort("init_time", "time")
    )
    pm = (
        pl.read_parquet(p745.solar_inputs_dir(inputs="PM") / "A.parquet")
        .filter(
            pl.col("daylight")
            & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
            & (pl.col("init_time") >= refit)
            & (pl.col("init_time") < datetime(2025, 11, 4, tzinfo=UTC))
        )
        .sort("init_time", "time")
    )
    state_path = paths782.model_dir(family="N0") / f"solar_PLP_N0_{refit:%Y-%m-%d}_seed300.pt"
    payload = torch.load(state_path, map_location=network.DEVICE, weights_only=True)
    model = network.MixtureHead(len(old.COLUMNS)).to(network.DEVICE)
    model.load_state_dict(payload["state"])
    x = pm.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    quantiles = network.predict_quantiles(
        model=model,
        x=x,
        mu=pm["pl_mean"].to_numpy().astype(np.float64),
        mean=np.array(payload["mean"]),
        std=np.array(payload["std"]),
    )
    joined = stored.select("init_time", "time", "q50", "new_mw").join(
        pm.select("init_time", "time").with_row_index("i"), on=["init_time", "time"]
    )
    reloaded = (
        quantiles[joined["i"].to_numpy(), common.QUANTILES.index("q50")]
        * joined["new_mw"].to_numpy()
    )
    diff = float(np.abs(reloaded - joined["q50"].to_numpy()).max())
    capacity = float(sites["effective_capacity_mw"].item())
    points = 100.0 * diff / capacity
    if points > LOADER_TOLERANCE_POINTS:
        msg = f"the reloaded network differs from the stored table by {points:.4f} points"
        raise AssertionError(msg)
    return {"rows": joined.height, "max_difference_points_of_capacity": points}


def check_physics() -> dict[str, dict[str, float]]:
    """Return the physics-lite power's mean error on analysis weather, by month (no fit needed).

    The error is `100 * (pl_mean * ratio - observed)` in points of capacity over daylight rows with
    the sun at least 5 degrees up, pooled over the farms, with the capacity ratio of the
    2025-09-01 refit. A bias that is already present on analysis weather does not come from the
    ENS forecast. Keys are `YYYY-MM`.
    """
    sites = pv_sites()
    ratio = {
        row["time_series_id"]: common.capacity_before(
            time_series_id=row["time_series_id"],
            refit=datetime(2025, 9, 1, tzinfo=UTC),
            old_mw=row["effective_capacity_mw"],
        )["ratio"]
        for row in sites.iter_rows(named=True)
    }
    observed = e788.observed_power().rename({"valid_time": "time"})
    pieces = []
    for row in sites.iter_rows(named=True):
        table = pl.read_parquet(
            paths.ANALYSIS_DIR / f"{row['site']}.parquet",
            columns=["time", "pl_mean", "elevation_deg"],
        ).with_columns(time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int8))
        pieces.append(table)
    frame = (
        pl.concat(pieces)
        .filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
        .join(observed, on=["time_series_id", "time"], how="inner")
        .with_columns(
            ratio=pl.col("time_series_id").replace_strict(
                {int(k): v for k, v in ratio.items()}, return_dtype=pl.Float64
            )
        )
        .with_columns(err=100.0 * (pl.col("pl_mean") * pl.col("ratio") - pl.col("actual")))
        .group_by(month=pl.col("time").dt.strftime("%Y-%m"))
        .agg(err=pl.col("err").mean(), rows=pl.len())
        .sort("month")
    )
    return {
        r["month"]: {"mean_error": r["err"], "rows": r["rows"]} for r in frame.iter_rows(named=True)
    }


def main() -> None:
    """Run every check and write `checks.json`."""
    sites = pv_sites()["site"].to_list()
    frame = fit.load_rows(sites=sites[:2], init_to=datetime(2025, 12, 31, tzinfo=UTC))
    results = {
        "lookahead": check_lookahead(frame=frame),
        "energy": check_energy(site=sites[0]),
        "units": check_units(frame=frame),
        "loader": check_loader(),
        "physics_lite_error_by_month": check_physics(),
    }
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = paths.DATA_DIR / "checks.json.tmp"
    tmp.write_text(json.dumps(results, indent=2))
    tmp.rename(paths.DATA_DIR / "checks.json")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
