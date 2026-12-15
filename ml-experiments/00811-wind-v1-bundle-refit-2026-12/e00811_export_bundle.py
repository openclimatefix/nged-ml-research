# ruff: noqa: E402
"""Export experiment 811's 2026-12 wind release as a format 2 bundle for production.

The bundle is for production's wind forecaster.

The layout follows experiment 785's solar bundle (format 2, forecast type `wind`). The script reads
the 20 network states of the release refit (arm WS, seeds 100 to 119, trained under torch 2.15.0),
the widening constant k of `k_choice.json`, the climatology tables, and the capacity scales, and
writes `bundle/2026-12/`:

- `manifest.json`, `config.json`, `farms.json`, and `reference_check.py`;
- `components/wind_s/`: `columns.json`, `standardisers.json` (mean, standard deviation, and the
  mixture's centre `constant`), `weights/seed<N>.npz` with `weights_index.json`, and
  `climatology/<time_series_id>.parquet`;
- `fixtures/wind_s/origin=<date>/`: for four origins, the native ensemble components, the
  half-hourly members, the input matrix, each seed's outputs, and the contract's megawatts.

**The fixtures come from the exported arrays.** Every network output is computed from the arrays
that are written to `weights/seed<N>.npz`, through experiment 666's `MixtureHead` and a bisection
on the mixture's cumulative distribution, with the widening constant k. The bundle is written to
`bundle/2026-12.partial` and renamed on success; a rerun refuses when `bundle/2026-12` is not
empty, and the script refuses to run when the checkout has uncommitted changes under
`ml-experiments/` or `docs/`. Fixtures carry real series and stay in the private bundle.

    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00745-<slug>:ml-experiments/00785-<slug> \
        OMP_NUM_THREADS=1 .venv/bin/python ml-experiments/00811-*/e00811_export_bundle.py
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00666_network as network  # ty: ignore[import-not-found]
import e00666_wind_features as features  # ty: ignore[import-not-found]
import e00666_wind_fit as old  # ty: ignore[import-not-found]
import e00811_climatology as climatology
import e00811_common as paths
import e00811_data as data
import e00811_extend_inputs as extend
import e00811_readout as readout
import e00811_report as report
import numpy as np
import polars as pl
import scipy
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={features: ("KEYS",), old: ("WEATHER", "design"), common: ("MEMBERS",)}
)

SMOKE: Final[bool] = "E00811_DATA_DIR" in os.environ
"""A smoke test redirects the data folder; it exports a development month's smoke fits."""
REFIT: Final[datetime] = datetime(2026, 3, 1, tzinfo=UTC) if SMOKE else paths.RELEASE_REFIT
EXPORT_SEEDS: Final[tuple[int, ...]] = (
    tuple(
        sorted(
            int(p.stem.split("seed")[1])
            for p in paths.model_dir(arm="WS").glob(f"wind_S_WS_{REFIT:%Y-%m-%d}_seed*.pt")
        )
    )
    if SMOKE
    else paths.SEEDS
)
"""The seeds exported: the release's 20, or the seeds of a smoke test's fits."""
BUNDLE_NAME: Final[str] = "2026-12"
BUNDLE_DIR: Final[Path] = paths.DATA_DIR / "bundle" / BUNDLE_NAME
PARTIAL_DIR: Final[Path] = paths.DATA_DIR / "bundle" / f"{BUNDLE_NAME}.partial"
REPO_DIR: Final[Path] = Path(__file__).resolve().parents[2]
REFERENCE_SCRIPT: Final[Path] = Path(__file__).with_name("e00811_bundle_reference_check.py")
RUN_ROWS: Final[int] = 672
MODEL_LAST_LEAD_HOURS: Final[float] = 347.5
CONTRACT_LAST_LEAD_HOURS: Final[float] = 371.5
STORED_TOLERANCE: Final[float] = 1e-4
"""As the refit gate: the stored fit tables came from a GPU, and this check runs on the CPU."""
FIXTURE_RUNS: Final[dict[str, datetime]] = (
    {
        "clock_change": datetime(2026, 3, 29, tzinfo=UTC),
        "stale_run": datetime(2026, 3, 20, tzinfo=UTC),
    }
    if SMOKE
    else {
        "clock_change": datetime(2026, 10, 25, tzinfo=UTC),
        "stale_run": datetime(2026, 12, 5, tzinfo=UTC),
    }
)
"""Two fixture runs fixed by date; the windiest and calmest are picked within `PICK_RUNS`."""
PICK_RUNS: Final[tuple[datetime, datetime]] = (
    (datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 15, tzinfo=UTC))
    if SMOKE
    else (datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 12, 7, tzinfo=UTC))
)
COMPONENT: Final[str] = "wind_s"
COMPONENT_KIND: Final[str] = "wind_farm_nn_v1"
"""The kind that production's loader reads from `components.wind_s.kind`."""
LIBRARIES_NOT_APPLICABLE: Final[list[str]] = ["holidays", "pvlib"]
"""The pinned libraries that the wind network does not use, as `verify_bundle.py` reads them."""


def sha256(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(*, path: Path, content: dict) -> None:
    """Write `content` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def git_state() -> dict[str, dict[str, str]]:
    """Return the research checkout's commit, and raise when the code under it has changed."""
    run = ["git", "-C", str(REPO_DIR)]
    dirty = subprocess.run(
        [*run, "status", "--porcelain", "--", "ml-experiments", "docs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        msg = f"uncommitted changes under ml-experiments or docs:\n{dirty}"
        raise RuntimeError(msg)
    commit = subprocess.run(
        [*run, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"research_git": {"commit": commit}}


def pinned_production_commit() -> str:
    """Return the commit of `ml_core` that `uv.lock` pins."""
    lock = (REPO_DIR / "uv.lock").read_text()
    match = re.search(
        r'name = "ml-core"\n.*?source = \{ git = "[^"]*#([0-9a-f]{40})"', lock, re.DOTALL
    )
    if match is None:
        msg = "uv.lock has no git pin for ml-core"
        raise ValueError(msg)
    return match.group(1)


def library_versions() -> dict[str, str]:
    """Return the live library versions; the release fits require torch 2.15.0."""
    live = {
        "python": sys.version.split()[0],
        "torch": torch.__version__.split("+")[0],
        "numpy": np.__version__,
        "polars": pl.__version__,
        "scipy": scipy.__version__,
        "uv_lock_sha256": sha256(path=REPO_DIR / "uv.lock"),
    }
    if live["torch"] != "2.15.0":
        msg = f"the release is exported under torch 2.15.0, not {live['torch']}"
        raise RuntimeError(msg)
    return live


def load_states() -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray, np.ndarray, float]:
    """Return every seed's layer arrays, and the standardiser and centre, which seeds must share."""
    states: dict[int, dict[str, np.ndarray]] = {}
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    constant: float | None = None
    for seed in EXPORT_SEEDS:
        saved = readout.load_state(
            path=paths.model_dir(arm="WS") / f"wind_S_WS_{REFIT:%Y-%m-%d}_seed{seed}.pt"
        )
        arrays = {k: v.numpy().astype(np.float32) for k, v in saved["state"].items()}
        states[seed] = {
            "w0": arrays["net.0.weight"],
            "b0": arrays["net.0.bias"],
            "w1": arrays["net.2.weight"],
            "b1": arrays["net.2.bias"],
            "w2": arrays["net.4.weight"],
            "b2": arrays["net.4.bias"],
        }
        if mean is None or std is None:
            mean, std, constant = saved["mean"], saved["std"], saved["constant"]
        elif not (
            np.array_equal(mean, saved["mean"])
            and np.array_equal(std, saved["std"])
            and constant == saved["constant"]
        ):
            msg = f"seed {seed} has a different standardiser or centre from seed {EXPORT_SEEDS[0]}"
            raise AssertionError(msg)
    if mean is None or std is None or constant is None:
        msg = "no seeds were read"
        raise ValueError(msg)
    return states, mean, std, constant


def model_of(*, arrays: dict[str, np.ndarray], n_in: int) -> network.MixtureHead:
    """Return experiment 666's network with one seed's exported arrays loaded, on the CPU."""
    model = network.MixtureHead(n_in)
    names = {
        "w0": "net.0.weight",
        "b0": "net.0.bias",
        "w1": "net.2.weight",
        "b1": "net.2.bias",
        "w2": "net.4.weight",
        "b2": "net.4.bias",
    }
    model.load_state_dict({names[k]: torch.from_numpy(v.copy()) for k, v in arrays.items()})
    return model.eval()


def seed_outputs(
    *, arrays: dict[str, np.ndarray], x_std: np.ndarray, constant: float, k: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one seed's 9 raw outputs and its quantiles before and after the clamp and sort.

    The offsets come from the same bisection as `e00811_readout.offsets`, here on arrays that are
    exactly the exported ones.
    """
    model = model_of(arrays=arrays, n_in=x_std.shape[1])
    x_t = torch.tensor(x_std, dtype=torch.float32)
    with torch.no_grad():
        raw = model.net(x_t).numpy()
    saved = readout.SavedState(
        state=model.state_dict(),
        mean=np.zeros(x_std.shape[1]),
        std=np.ones(x_std.shape[1]),
        constant=constant,
    )
    before = constant + readout.offsets(saved=saved, x=x_std, levels=paths.LEVELS, k=k)
    return raw, before, readout.clamp_and_sort(quantiles=before, cap=paths.CAP)


def pick_runs(*, ws: pl.DataFrame) -> dict[str, datetime]:
    """Return the four fixture runs: the windiest and calmest in `PICK_RUNS`, and the two fixed."""
    window = ws.filter(
        pl.col("power_fcst_init_time").is_between(
            PICK_RUNS[0] + paths.RUN_START_BEFORE_STAMP, PICK_RUNS[1] + paths.RUN_START_BEFORE_STAMP
        )
        & (pl.col("lead_hours") < 96.0)
    )
    per_run = (
        window.group_by("power_fcst_init_time")
        .agg(pl.col("speed100_mean").mean())
        .sort("speed100_mean")
    )
    low, high = (
        per_run["power_fcst_init_time"][0] - paths.RUN_START_BEFORE_STAMP,
        per_run["power_fcst_init_time"][-1] - paths.RUN_START_BEFORE_STAMP,
    )
    return {"windiest": high, "calmest": low, **FIXTURE_RUNS}


def write_origin(*, name: str, run: datetime, context: dict) -> dict:
    """Write one fixture origin's files and return its summary for the manifest."""
    stale = name == "stale_run"
    origin = run + timedelta(hours=36 if stale else 12)
    folder = PARTIAL_DIR / "fixtures" / COMPONENT / f"origin={origin:%Y-%m-%d}"
    folder.mkdir(parents=True)
    builder: extend.RunBuilder = context["builder"]
    _, native, smooth = builder.run(init=run)
    temperature = (
        pl.scan_delta(builder.config.nwp_data_path)  # ty: ignore[missing-attribute]
        .filter(pl.col("init_time") == run, pl.col("h3_index").is_in(builder.cells))
        .select("h3_index", "valid_time", "ensemble_member", "temperature_2m")
        .collect()
    )
    native = native.join(temperature, on=["h3_index", "valid_time", "ensemble_member"], how="left")
    sites = context["sites"]
    naturals, halves, matrices, contract = [], [], [], []
    last_model = run + timedelta(hours=MODEL_LAST_LEAD_HOURS)
    above_cap = 0
    native_frames, after_all = [], {}
    for farm in context["farms"]:
        tsid, site = farm["time_series_id"], farm["site"]
        cell = context["cells"][site]
        naturals.append(
            native.filter(pl.col("h3_index") == cell)
            .with_columns(time_series_id=pl.lit(tsid).cast(pl.Int32), init_time=pl.lit(run))
            .select("time_series_id", "init_time", pl.all().exclude("time_series_id", "init_time"))
        )
        cases = features.run_features(
            rows=smooth.filter(pl.col("time_series_id") == tsid)
        ).with_columns(
            site=pl.lit(site),
            lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
            / 60.0,
        )
        model_cases = cases.filter(
            (pl.col("valid_time") >= origin) & (pl.col("valid_time") <= last_model)
        )
        x = readout.design(frame=model_cases, sites=sites)
        std_x = (x - context["mean"]) / context["std"]
        names = context["columns"]
        matrices.append(
            model_cases.select("time_series_id", "valid_time", "lead_hours").with_columns(
                **{f"raw__{c}": pl.Series(x[:, i]) for i, c in enumerate(names)},
                **{f"std__{c}": pl.Series(std_x[:, i]) for i, c in enumerate(names)},
            )
        )
        keep = model_cases.select("power_fcst_init_time", "valid_time")
        halves.append(
            smooth.filter(pl.col("time_series_id") == tsid)
            .join(keep, on=["power_fcst_init_time", "valid_time"], how="semi")
            .select("time_series_id", "valid_time", "ensemble_member", *context["half_columns"])
        )
        after_seeds = []
        for seed, arrays in context["states"].items():
            raw, before, after = seed_outputs(
                arrays=arrays, x_std=std_x, constant=context["constant"], k=context["k"]
            )
            above_cap += int((before > paths.CAP).sum())
            after_seeds.append(after)
            native_frames.append(
                model_cases.select("time_series_id", "valid_time")
                .with_columns(seed=pl.lit(seed).cast(pl.Int16))
                .with_columns(
                    **{f"out{i}": pl.Series(raw[:, i], dtype=pl.Float32) for i in range(9)},
                    **{
                        f"before_{n}": pl.Series(before[:, j])
                        for j, n in enumerate(paths.LEVEL_COLUMNS)
                    },
                    **{
                        f"after_{n}": pl.Series(after[:, j])
                        for j, n in enumerate(paths.LEVEL_COLUMNS)
                    },
                )
                .select("seed", pl.all().exclude("seed"))
            )
        served = readout.clamp_and_sort(quantiles=np.mean(after_seeds, axis=0), cap=paths.CAP)
        scale = context["scales"][tsid]
        part = model_cases.select(
            "time_series_id", "valid_time", "lead_hours", source=pl.lit("model")
        ).with_columns(
            **{n: pl.Series(served[:, j] * scale) for j, n in enumerate(paths.LEVEL_COLUMNS)}
        )
        if stale:
            late = (
                pl.DataFrame(
                    {"valid_time": [origin + timedelta(minutes=30 * i) for i in range(RUN_ROWS)]}
                )
                .filter(pl.col("valid_time") > last_model)
                .with_columns(
                    time_series_id=pl.lit(tsid).cast(pl.Int32),
                    lead_hours=(pl.col("valid_time") - run).dt.total_minutes() / 60.0,
                    source=pl.lit("climatology"),
                )
                .with_columns(
                    month=pl.col("valid_time").dt.month().cast(pl.Int8),
                    half_hour=(
                        (
                            pl.col("valid_time").dt.hour() * 2
                            + pl.col("valid_time").dt.minute() // 30
                            - 1
                        )
                        % 48
                    ).cast(pl.Int8),
                )
                .join(context["tables"][tsid], on=["month", "half_hour"], how="left")
                .select(
                    part.columns[:3]
                    + ["source"]
                    + [
                        pl.col(n).clip(lower_bound=0.0).cast(pl.Float64)
                        for n in paths.LEVEL_COLUMNS
                    ]
                )
            )
            part = pl.concat([part, late.select(part.columns)])
        if part.height != RUN_ROWS:
            msg = f"{site}: the contract file has {part.height} rows, not {RUN_ROWS}"
            raise AssertionError(msg)
        contract.append(part.sort("valid_time"))
        after_all[tsid] = served
    pl.concat(naturals).write_parquet(folder / "ens_native.parquet")
    pl.concat(halves).write_parquet(folder / "ens_halfhourly.parquet")
    pl.concat(matrices).write_parquet(folder / "input_matrix.parquet")
    pl.concat(native_frames).write_parquet(folder / "outputs_native.parquet")
    pl.concat(contract).write_parquet(folder / "outputs_contract.parquet")
    return {
        "name": name,
        "run_utc": f"{run:%Y-%m-%dT%H:%MZ}",
        "contract_origin_utc": f"{origin:%Y-%m-%dT%H:%MZ}",
        "from_previous_days_run": stale,
        "quantiles_above_cap_before_clamp_all_seeds": above_cap,
    }


def check_against_stored_fits(
    *, states: dict[int, dict[str, np.ndarray]], context: dict
) -> dict[str, object]:
    """Compare the exported networks (k = 1, cap 1.0) with the stored fit tables of every seed.

    Every 20th row of each farm is checked, so each farm is covered.

    The release rows are the runs of the refit month. The stored table holds 11 levels, so the
    comparison uses the seven delivery levels among them.
    """
    sites_frame = wind_sites().sort("site")
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    _, target, cap = data.refit_frames(frame=frame, sites=sites_frame, refit=REFIT)
    sub = target.filter(pl.int_range(pl.len()).over("site") % 20 == 0)
    x = readout.design(frame=sub, sites=context["sites"])
    std_x = (x - context["mean"]) / context["std"]
    new_mw = (
        sub["site"]
        .replace_strict({f: cap[f]["new_mw"] for f in context["sites"]}, return_dtype=pl.Float64)
        .to_numpy()
    )
    shared = [i for i, level in enumerate(paths.LEVELS) if level in common.LEVELS]
    stored_columns = [common.QUANTILES[common.LEVELS.index(paths.LEVELS[i])] for i in shared]
    worst = 0.0
    for seed, arrays in states.items():
        _, before, _ = seed_outputs(arrays=arrays, x_std=std_x, constant=context["constant"], k=1.0)
        fraction = readout.clamp_and_sort(quantiles=before, cap=1.0)
        stored = pl.read_parquet(
            paths.fit_dir(arm="WS") / f"refit={REFIT:%Y-%m-%d}_seed={seed}.parquet"
        )
        joined = sub.select(old.KEYS).join(stored, on=old.KEYS, how="left", maintain_order="left")
        if joined["new_mw"].null_count():
            msg = f"seed {seed}: a checked row has no stored fit row"
            raise AssertionError(msg)
        want = joined.select(stored_columns).to_numpy() / new_mw[:, None]
        worst = max(worst, float(np.max(np.abs(fraction[:, shared].astype(np.float32) - want))))
    if worst > STORED_TOLERANCE:
        msg = f"the exported networks differ from the stored fit tables by {worst:.2e}"
        raise AssertionError(msg)
    return {"rows_per_seed": sub.height, "seeds": len(states), "largest_difference": worst}


def write_static_files(*, context: dict) -> None:
    """Write the weights, standardisers, columns, climatology, and farms."""
    component = PARTIAL_DIR / "components" / COMPONENT
    (component / "weights").mkdir(parents=True)
    index = {}
    for seed, arrays in context["states"].items():
        np.savez(component / "weights" / f"seed{seed}.npz", **arrays)
        index[str(seed)] = {"file": f"seed{seed}.npz"}
    write_json(
        path=component / "weights_index.json",
        content={
            "layers": "y = x @ w.T + b; w0 (64, 16), w1 (64, 64), w2 (9, 64); float32; GELU",
            "seeds": index,
        },
    )
    write_json(
        path=component / "columns.json",
        content={"columns": context["columns"], "source": "e00666_wind_fit.design"},
    )
    write_json(
        path=component / "standardisers.json",
        content={
            "columns": context["columns"],
            "mean": context["mean"].tolist(),
            "std": context["std"].tolist(),
            "std_floor": readout.STD_FLOOR,
            "constant": context["constant"],
            "constant_note": (
                "the mixture's centre, the mean of the fit rows' target (fractions of new_mw)"
            ),
            "rows": "the fit rows only, which exclude the 62-day stopping window",
        },
    )
    (component / "climatology").mkdir()
    for farm in context["farms"]:
        context["tables"][farm["time_series_id"]].write_parquet(
            component / "climatology" / f"{farm['time_series_id']}.parquet"
        )
    farms = [
        {
            "time_series_id": farm["time_series_id"],
            "input_column": f"farm_{farm['site']}",
            "label": context["labels"][farm["site"]],
            "unit": "MW",
            "latitude": float(np.float32(farm["latitude"])),
            "longitude": float(np.float32(farm["longitude"])),
            "h3_cell": context["cells"][farm["site"]],
            "capacity_scale_mw": context["scales"][farm["time_series_id"]],
            "effective_capacity_mw": float(np.float32(farm["effective_capacity_mw"])),
        }
        for farm in context["farms"]
    ]
    write_json(path=PARTIAL_DIR / "farms.json", content={"farms": farms})


def config_content(*, k: float) -> dict:
    """Return `config.json`'s content: the settings that production's wind forecaster reads."""
    return {
        "bundle_format_version": "2",
        "shared": {
            "native_origin_utc": "09:00",
            "contract_origin_utc": "12:00",
            "run_hour_utc": 0,
            "contract_lead_hours": "the half-hour's end label minus the 00Z run, in hours",
            "network_lead_hours": {
                "definition": (
                    "the half-hour's end label minus the run's 09:00 UTC stamp, in hours; the "
                    "stamp is the 00Z run start plus run_to_stamp_hours"
                ),
                "run_to_stamp_hours": paths.RUN_START_BEFORE_STAMP.total_seconds() / 3600.0,
                "first": 12.0 - paths.RUN_START_BEFORE_STAMP.total_seconds() / 3600.0,
                "last": MODEL_LAST_LEAD_HOURS
                - paths.RUN_START_BEFORE_STAMP.total_seconds() / 3600.0,
            },
            "origin_row": (
                "the half-hour whose end label equals the contract origin is in the fixtures "
                "(672 rows per farm) but production drops it, because the PowerForecast "
                "contract needs a valid time strictly after the origin, and writes 671 rows"
            ),
            "ens_stamps_hours": [
                *range(0, common.THREE_HOURLY_UNTIL_HOURS + 1, 3),
                *range(150, 361, 6),
            ],
            "network_input_columns": {
                "weather_columns": (
                    "the 10 summaries: mean and population standard deviation over the 51 members "
                    "of speed10, speed100, dir_sin, dir_cos, and temp; speed10 and speed100 are "
                    "the 10 m and 100 m wind speeds, dir_sin and dir_cos are the sine and cosine "
                    "of the 100 m wind bearing, and temp is the 2 m temperature in degrees Celsius"
                ),
                "lead_sin_24h": "sin(2 pi h / 24), h being network_lead_hours",
                "lead_cos_24h": "cos(2 pi h / 24)",
                "lead_hours_over_100": "h / 100",
                "farm_columns": (
                    "one-hot, 1 for the farm of the row, in the order of farms.json; the column "
                    "name is farms.json's input_column"
                ),
            },
            "end_label_lead_hours": {
                "first": 12.0,
                "last": MODEL_LAST_LEAD_HOURS,
                "rows": RUN_ROWS,
            },
            "contract_rows_per_farm_in_fixtures": RUN_ROWS,
            "ens_members": common.MEMBERS,
            "wind_components": {
                "interpolation": (
                    "PCHIP (Fritsch and Carlson) through each member's native u and v components "
                    "at 10 m and 100 m over the run's stamps (3-hourly to 144 h, 6-hourly after), "
                    "evaluated at each half-hour's end label"
                ),
                "derived_after_interpolation": {
                    "speed": "hypot(u, v)",
                    "bearing_degrees": "(atan2(u, v) * 180 / pi + 180) % 360",
                    "direction_columns": "sine and cosine of the bearing in radians",
                },
                "temperature": "linear interpolation of temperature_2m to the end label",
            },
            "summaries": "mean and population standard deviation (ddof=0) over the 51 members",
        },
        "components": {
            COMPONENT: {
                "quantile_levels": list(paths.LEVELS),
                "quantile_columns": list(paths.LEVEL_COLUMNS),
                "weather_columns": list(old.WEATHER),
                "mixture_readout": {
                    "components": 3,
                    "centre": "constant of standardisers.json",
                    "log_std_clamp": list(paths.LOG_STD_CLAMP),
                    "bisection_steps": paths.BISECTION_STEPS,
                    "bisection_half_width": paths.BISECTION_HALF_WIDTH,
                },
                "widening_constant_k": k,
                "widening_note": (
                    "k multiplies each component's standard deviation after exp(clamp(-6, 1)); it "
                    "was fixed on development refits and is not tuned on any scored block"
                ),
                "quantile_cap": paths.CAP,
                "post_processing": (
                    "each seed: clamp to 0 to quantile_cap and sort; average the seeds level by "
                    "level; clamp and sort again; multiply by capacity_scale_mw"
                ),
                "arithmetic": (
                    "inputs standardised in float64 with a standard-deviation floor of "
                    f"{readout.STD_FLOOR:g}; the forward pass in float32; the read-out in float64"
                ),
                "climatology": (
                    "used only beyond the run's last lead (347.5 h) when the run is a day old, "
                    "to 371.5 h; clip at 0"
                ),
                "training_provenance": {
                    "pooled_network_over_all_farms": True,
                    "farm_input": "one-hot, in the order of farms.json's sites",
                    "rows": "every half-hour with a reading, lead below 348 hours from the run",
                    "target": "raw power over the per-refit capacity scale (no idle mask)",
                    "epochs": old.EPOCHS,
                    "batch": network.BATCH,
                    "learning_rate": network.LEARNING_RATE,
                    "weight_decay": network.WEIGHT_DECAY,
                    "stopping_window_days": old.STOP_WINDOW_DAYS,
                },
            }
        },
    }


def answers_to_the_15_questions() -> dict[str, str]:
    """Return the wind network's answer to each of the 15 questions of the solar answers file."""
    return {
        "1_quantile_levels": (
            "13 levels, contracts.common.DELIVERY_QUANTILES, read directly from the mixture by "
            "bisection; no calibrator and no interpolation between levels"
        ),
        "2_upper_clip": (
            "1.025 times the farm's capacity_scale_mw, per seed and after the seed mean"
        ),
        "3_low_sun_rule": "not applicable: wind has no daylight rule and no night rows",
        "4_solar_position": "not applicable: the wind network has no sun-position input",
        "5_float_width": (
            "inputs standardised in float64, forward pass in float32, read-out in float64"
        ),
        "6_layout_manifest_hashes_pins": (
            "format 2: manifest.json holds a SHA-256 of every file, library_versions, the research "
            "commit, and the pinned production package commit"
        ),
        "7_stale_run_lead": (
            "a run one day old is served with leads from 36 h; rows beyond its last lead of "
            "347.5 h take the climatology table, to 371.5 h; the stale_run fixture covers it"
        ),
        "8_cloud_cover": "not applicable: the wind network has no cloud input",
        "9_clip_after_seed_mean": "yes: clamp to 0 to the cap and sort, after the seed mean too",
        "10_night_zeros_and_fallback": (
            "no night zeros; the climatology fallback runs beyond the run's last lead and is "
            "clipped at 0"
        ),
        "11_golden_fixtures": (
            "four origins (windiest, calmest, clock change, stale run) in fixtures/wind_s, checked "
            "by reference_check.py"
        ),
        "12_horizon_observed_filter": (
            "training rows need a run stamp and a valid time both before training_cutoff_utc, "
            "which equals refit_time_utc; no later reading is used"
        ),
        "13_reanalysis_product": "not applicable: the wind network trains on ENS forecasts only",
        "14_publication_delays": (
            "the ENS run stamp is 09:00 UTC, 9 h after the run's 00 UTC start; the run is in hand "
            "by then, which production's ingest must confirm before serving"
        ),
        "15_earliest_build_date": (
            f"the {BUNDLE_NAME} bundle trains on cases before {REFIT:%Y-%m-%d} and is built once "
            "the fixtures' runs and the target month's runs exist; built_utc records the build time"
        ),
    }


def readme_text(*, k: float, refit: datetime, seeds: tuple[int, ...]) -> str:
    """Return the bundle's `README.md`."""
    return f"""# Wind bundle 2026-12 (experiment 811)

**This is a format 2 bundle of a pooled wind network trained on raw power with no idle mask.** The
network is experiment 666's three-Gaussian mixture, refitted at {refit:%Y-%m-%d %H:%M} UTC as
arm WS of experiment 745 (PCHIP interpolation of the wind components), {len(seeds)} seeds.

**The widening constant k enters the read-out.** k = {k} multiplies each Gaussian's standard
deviation after `exp(clamp(-6, 1))`. Read the 13 levels of `quantile_levels` by 40 bisection steps
on the mixture's cumulative distribution (`mixture_readout` in `config.json`), clamp each seed to 0
to `quantile_cap` times the capacity scale, sort, average the seeds level by level, clamp and sort
again, and multiply by `capacity_scale_mw` of `farms.json`.

**The network's lead input uses the 09:00 UTC stamp.** `config.json` states each input column's
formula under `network_input_columns` and `network_lead_hours`. The contract's lead is measured from
the 00 UTC run, 9 hours earlier.

**`reference_check.py` is the specification of the arithmetic.** It needs only numpy and polars:

    python reference_check.py <this folder>

`fixtures/` carries real series and stays private. `manifest.json` answers the 15 questions of the
solar answers file under `answers_to_the_15_questions`.
"""


def run_reference_check(*, folder: Path) -> dict:
    """Run a bundle's `reference_check.py` with an isolated interpreter and return its result."""
    result = subprocess.run(
        [sys.executable, "-B", "-I", str(folder / "reference_check.py"), str(folder)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout[-1500:], flush=True)
    if result.returncode != 0:
        msg = f"reference_check.py failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
        raise AssertionError(msg)
    lines = result.stdout.strip().splitlines()
    return {"passed": True, "largest_differences_by_origin": json.loads(lines[-2])}


def write_manifest(*, folder: Path, manifest: dict) -> list[Path]:
    """Add the SHA-256 of every file but the manifest, write `manifest.json`, return the files."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest["sha256"] = {str(p.relative_to(folder)): sha256(path=p) for p in files}
    write_json(path=folder / "manifest.json", content=manifest)
    return [*files, folder / "manifest.json"]


def rewrite_manifest(*, commit: str) -> None:
    """Rewrite the manifest of the exported bundle with the fields production reads.

    Only the manifest changes. The weights, the fixtures, and every other file stay as exported.

    Args:
        commit: The research commit to record, the squash commit on `main`.
    """
    manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text())
    manifest["research_git"] = {"commit": commit}
    manifest["components"] = {COMPONENT: {"kind": COMPONENT_KIND}}
    manifest["libraries_not_applicable"] = LIBRARIES_NOT_APPLICABLE
    manifest["export_checks"]["reference_check"] = run_reference_check(folder=BUNDLE_DIR)
    write_manifest(folder=BUNDLE_DIR, manifest=manifest)
    print(f"rewrote {BUNDLE_DIR / 'manifest.json'}", flush=True)


def main() -> None:
    """Write the bundle, run every check, write the manifest, and rename the folder.

    With `--rewrite-manifest COMMIT`, only rewrite the manifest of the exported bundle.
    """
    if sys.argv[1:2] == ["--rewrite-manifest"]:
        rewrite_manifest(commit=sys.argv[2])
        return
    if BUNDLE_DIR.exists() and any(BUNDLE_DIR.iterdir()):
        msg = f"{BUNDLE_DIR} is not empty; the export refuses to overwrite it"
        raise FileExistsError(msg)
    if PARTIAL_DIR.exists():
        shutil.rmtree(PARTIAL_DIR)
    git = git_state()
    versions = library_versions()
    k = float(json.loads((paths.DATA_DIR / "k_choice.json").read_text())["k"])
    states, mean, std, constant = load_states()
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    farms = sites_frame.to_dicts()
    builder = extend.RunBuilder()
    cap = data.capacities(sites=sites_frame, refit=REFIT)
    columns = [
        *old.WEATHER,
        "lead_sin_24h",
        "lead_cos_24h",
        "lead_hours_over_100",
        *[f"farm_{s}" for s in sites],
    ]
    cells = {row["site"]: int(builder.cell_of[int(row["time_series_id"])]) for row in farms}
    context = {
        "farms": farms,
        "sites": sites,
        "cells": cells,
        "states": states,
        "mean": mean,
        "std": std,
        "constant": constant,
        "k": k,
        "columns": columns,
        "half_columns": [
            "wind_speed_10m",
            "wind_speed_100m",
            "wind_dir_sin_10m",
            "wind_dir_cos_10m",
            "wind_dir_sin_100m",
            "wind_dir_cos_100m",
            "temperature_c",
        ],
        "scales": {f["time_series_id"]: cap[f["site"]]["new_mw"] for f in farms},
        "labels": report.farm_labels(sites_frame=sites_frame),
        "tables": {
            f["time_series_id"]: climatology.farm_table(
                time_series_id=f["time_series_id"], refit=REFIT
            )
            for f in farms
        },
        "builder": builder,
    }
    write_static_files(context=context)
    checks: dict = {
        "exported_networks_against_stored_fits_at_cap_1.0": check_against_stored_fits(
            states=states, context=context
        )
    }
    ws = pl.concat(
        [pl.read_parquet(paths.features_dir(inputs="WS") / f"{s}.parquet") for s in sites]
    ).with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    picked = pick_runs(ws=ws)
    print("fixture runs:", {n: f"{r:%Y-%m-%d}" for n, r in picked.items()}, flush=True)
    origins = [write_origin(name=name, run=run, context=context) for name, run in picked.items()]
    write_json(path=PARTIAL_DIR / "config.json", content=config_content(k=k))
    shutil.copyfile(REFERENCE_SCRIPT, PARTIAL_DIR / "reference_check.py")
    (PARTIAL_DIR / "README.md").write_text(readme_text(k=k, refit=REFIT, seeds=EXPORT_SEEDS))
    checks["reference_check"] = run_reference_check(folder=PARTIAL_DIR)
    manifest = {
        "bundle_format_version": "2",
        "forecast_type": "wind",
        "model_release": 0,
        "network": "S",
        "arm": "WS",
        "experiment": 811,
        "refit_month": f"{REFIT:%Y-%m}",
        "refit_time_utc": REFIT.isoformat(),
        "training_cutoff_utc": REFIT.isoformat(),
        "training_cutoff_rule": (
            "exclusive: training rows have a run stamp and a valid time both before the cut-off, "
            "which equals the refit time"
        ),
        **git,
        "components": {COMPONENT: {"kind": COMPONENT_KIND}},
        "pinned_production_package_commit": pinned_production_commit(),
        "library_versions": versions,
        "libraries_not_applicable": LIBRARIES_NOT_APPLICABLE,
        "seeds": list(EXPORT_SEEDS),
        "widening_constant_k": k,
        "quantile_cap": paths.CAP,
        "answers_to_the_15_questions": answers_to_the_15_questions(),
        "fixture_origins": origins,
        "export_checks": checks,
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    files = write_manifest(folder=PARTIAL_DIR, manifest=manifest)
    BUNDLE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if BUNDLE_DIR.exists():
        BUNDLE_DIR.rmdir()
    PARTIAL_DIR.rename(BUNDLE_DIR)
    print(f"wrote {BUNDLE_DIR}: {len(files)} files", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
