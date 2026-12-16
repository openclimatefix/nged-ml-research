# ruff: noqa: E402
"""Export experiment 818's 2026-12 wind release as a format 2 bundle for production.

The bundle is `wind/2026-12-missing-weather`, for production's wind forecaster, kind
`wind_farm_nn_v2`. It carries arm A of experiment 814: the pooled wind network trained with some
weather masked, where a masked row's ten summaries are replaced by a fixed value for each column
(`fill_values` of `columns.json`, the mean of the column over the training rows) and an indicator
column `masked` is appended to the inputs. The bundle holds no weather climatology and no power
climatology: a half-hour more than 347.5 hours after a run's 00 UTC start is served by the network
as a masked row.

The layout follows experiment 811's bundle (format 2, forecast type `wind`). The script reads the 20
network states of the release refit (arm A, seeds 100 to 119, trained under torch 2.15.0), the
widening constant of masked rows from `k_choice_amended.json` and experiment 811's 1.20 for other
rows, and the capacity scales, and writes `bundle/wind/2026-12-missing-weather/`:

- `manifest.json`, `config.json`, `farms.json`, and `reference_check.py`;
- `components/wind_s/`: `columns.json` (with the fill values and the fill rule),
  `standardisers.json`, and `weights/seed<N>.npz` with `weights_index.json`;
- `fixtures/wind_s/origin=<date>[-<scenario>]/`: for four origins with full weather, and two more
  scenarios of the windiest run (leads past 72 hours masked, built from a run that stops at its
  72-hour stamp, and the whole run masked), the native
  ensemble components, the half-hourly members, the input matrix, each seed's outputs, and the
  contract's megawatts.

**The fixtures come from the exported arrays.** Every network output is computed from the arrays
that are written to `weights/seed<N>.npz`, through experiment 666's `MixtureHead` and a bisection
on the mixture's cumulative distribution, with the widening constant of each row. The export also
compares the exported arrays with the saved `.pt` states through experiment 811's read-out, to 1e-5
in fractions of the capacity scale. The bundle is written to `<name>.partial` and renamed on
success; a rerun refuses when the bundle is not empty, and the script refuses to run when the
checkout has uncommitted changes under `ml-experiments/` or `docs/`. Fixtures carry real series and
stay in the private bundle.

    PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811, 00814, and 00818 folders> OMP_NUM_THREADS=1
        .venv/bin/python ml-experiments/00818-*/e00818_export_bundle.py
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
import e00811_common as paths  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_extend_inputs as extend  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00811_report as report  # ty: ignore[import-not-found]
import e00814_masking as masking  # ty: ignore[import-not-found]
import e00818_bundle_reference_check as ref
import e00818_common as p818
import e00818_score as scorer
import numpy as np
import polars as pl
import scipy
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={features: ("KEYS",), old: ("WEATHER", "design"), common: ("MEMBERS",)}
)

SMOKE: Final[bool] = "E00818_DATA_DIR" in os.environ
"""A smoke test redirects the data folder; it exports a development month's smoke fits."""
REFIT: Final[datetime] = datetime(2026, 3, 1, tzinfo=UTC) if SMOKE else paths.RELEASE_REFIT
EXPORT_SEEDS: Final[tuple[int, ...]] = (
    tuple(
        sorted(
            int(p.stem.split("seed")[1])
            for p in (p818.DEV_DIR / "models").glob(f"wind_A_{REFIT:%Y-%m-%d}_seed*.pt")
        )
    )
    if SMOKE
    else paths.SEEDS
)
"""The seeds exported: the release's 20, or the seeds of a smoke test's fits."""
BUNDLE_NAME: Final[str] = "2026-12-missing-weather"
BUNDLE_DIR: Final[Path] = p818.DATA_DIR / "bundle" / "wind" / BUNDLE_NAME
PARTIAL_DIR: Final[Path] = p818.DATA_DIR / "bundle" / "wind" / f"{BUNDLE_NAME}.partial"
REPO_DIR: Final[Path] = Path(__file__).resolve().parents[2]
REFERENCE_SCRIPT: Final[Path] = Path(__file__).with_name("e00818_bundle_reference_check.py")
RUN_ROWS: Final[int] = 672
MODEL_LAST_LEAD_HOURS: Final[float] = 347.5
CONTRACT_LAST_LEAD_HOURS: Final[float] = 371.5
STORED_TOLERANCE: Final[float] = p818.REFERENCE_TOLERANCE
"""The exported arrays against the saved `.pt` states, both read on the CPU."""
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
COMPONENT_KIND: Final[str] = "wind_farm_nn_v2"
"""The kind that production's loader reads from `components.wind_s.kind`; v2 means the inputs
include the missing-weather columns, so a loader of experiment 811's kind fails loudly."""
SCENARIOS: Final[tuple[str, ...]] = ("full", "cutoff_72h", "whole_run_missing")
CUTOFF_HOURS: Final[float] = 72.0
"""The lead from the run's 00 UTC start past which the `cutoff_72h` scenario masks rows."""
WEATHER_COLUMNS: Final[int] = len(old.WEATHER)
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


def state_file(*, seed: int) -> Path:
    """Return a seed's saved `.pt` state: the release fit, or a smoke test's development fit."""
    if SMOKE:
        return p818.dev_state_path(refit=REFIT, seed=seed)
    return p818.release_state_path(seed=seed)


def load_fill() -> np.ndarray:
    """Return the fill of the weather columns stored in the states; every seed must agree."""
    fills = [
        np.array(torch.load(state_file(seed=s), weights_only=True, map_location="cpu")["fill"])
        for s in EXPORT_SEEDS
    ]
    for seed, fill in zip(EXPORT_SEEDS, fills, strict=True):
        if not np.array_equal(fill, fills[0]):
            msg = f"seed {seed} has a different fill from seed {EXPORT_SEEDS[0]}"
            raise AssertionError(msg)
    return fills[0].astype(np.float64)


def load_states() -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray, np.ndarray, float]:
    """Return every seed's layer arrays, and the common standardiser and centre.

    Each seed standardised its inputs with the mean and standard deviation of its own fit rows,
    which differ between seeds because each seed draws its own training masks. The bundle holds one
    standardiser, so every seed's own standardisation is folded into its first layer relative to
    the first seed's: with `x_s = (x - m_s) / s_s` and the common `z = (x - m_0) / s_0`, the first
    layer's weights become `W diag(s_0 / s_s)` and its bias `b + W ((m_0 - m_s) / s_s)`. The fold
    runs in float64 and is cast to float32. The target centre must still be equal.
    """
    states: dict[int, dict[str, np.ndarray]] = {}
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    constant: float | None = None
    for seed in EXPORT_SEEDS:
        saved = readout.load_state(path=state_file(seed=seed))
        arrays = {k: v.numpy().astype(np.float32) for k, v in saved["state"].items()}
        w0 = arrays["net.0.weight"].astype(np.float64)
        b0 = arrays["net.0.bias"].astype(np.float64)
        if mean is not None and std is not None:
            own_mean, own_std = np.asarray(saved["mean"]), np.asarray(saved["std"])
            b0 = b0 + w0 @ ((mean - own_mean) / own_std)
            w0 = w0 * (std / own_std)[None, :]
        states[seed] = {
            "w0": w0.astype(np.float32),
            "b0": b0.astype(np.float32),
            "w1": arrays["net.2.weight"],
            "b1": arrays["net.2.bias"],
            "w2": arrays["net.4.weight"],
            "b2": arrays["net.4.bias"],
        }
        if mean is None or std is None:
            mean, std, constant = (
                np.asarray(saved["mean"]),
                np.asarray(saved["std"]),
                saved["constant"],
            )
        elif constant != saved["constant"]:
            msg = f"seed {seed} has a different centre from seed {EXPORT_SEEDS[0]}"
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


def row_k(*, masked: np.ndarray, k_masked: float) -> np.ndarray:
    """Return each row's widening constant: `k_masked` where the indicator is set."""
    return np.where(masked, k_masked, p818.K_FULL_WEATHER)


def offsets_by_k(*, saved: readout.SavedState, x_raw: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Return the mixture offsets of every row, with each row's own widening constant."""
    out = np.empty((len(x_raw), len(paths.LEVELS)))
    for k in np.unique(ks):
        sel = ks == k
        out[sel] = readout.offsets(saved=saved, x=x_raw[sel], levels=paths.LEVELS, k=float(k))
    return out


def seed_outputs(
    *, arrays: dict[str, np.ndarray], x_std: np.ndarray, constant: float, ks: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one seed's 9 raw outputs and its quantiles before and after the clamp and sort.

    The offsets come from the same bisection as `e00811_readout.offsets`, here on arrays that are
    exactly the exported ones, with a widening constant for each row.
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
    before = constant + offsets_by_k(saved=saved, x_raw=x_std, ks=ks)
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


def scenario_mask(*, frame: pl.DataFrame, scenario: str) -> np.ndarray:
    """Return the rows whose weather a fixture scenario masks."""
    if scenario == "full":
        return np.zeros(frame.height, dtype=bool)
    if scenario == "whole_run_missing":
        return np.ones(frame.height, dtype=bool)
    return masking.lead_run_hours(frame=frame) > CUTOFF_HOURS


def write_origin(  # noqa: PLR0915 - one linear writer
    *, name: str, run: datetime, context: dict, scenario: str = "full"
) -> dict:
    """Write one fixture origin's files and return its summary for the manifest.

    Args:
        name: The fixture's name (`windiest`, `calmest`, `clock_change`, or `stale_run`).
        run: The 00 UTC run.
        context: The export's farms, states, and constants.
        scenario: `full` (no weather masked), `cutoff_72h` (rows past 72 hours from the run's 00
            UTC start masked), or `whole_run_missing` (every row masked).

    Returns:
        The fixture's summary for the manifest.
    """
    stale = name == "stale_run"
    origin = run + timedelta(hours=36 if stale else 12)
    suffix = "" if scenario == "full" else f"-{scenario.replace('_', '-')}"
    folder = PARTIAL_DIR / "fixtures" / COMPONENT / f"origin={origin:%Y-%m-%d}{suffix}"
    folder.mkdir(parents=True)
    write_json(
        path=folder / "scenario.json",
        content={
            "scenario": scenario,
            **({"cutoff_hours": CUTOFF_HOURS} if scenario == "cutoff_72h" else {}),
            "from_run": f"{run}",
        },
    )
    builder: extend.RunBuilder = context["builder"]
    rows_linear, native, smooth = builder.run(init=run)
    cut_smooth: pl.DataFrame | None = None
    if scenario == "cutoff_72h":
        # a run that really stops at its 72-hour stamp: PCHIP has one-sided end slopes there
        limit = run + timedelta(hours=CUTOFF_HOURS)
        native = native.filter(pl.col("valid_time") <= limit)
        cut_smooth = extend.inputs.replace_wind(
            rows=rows_linear.filter(pl.col("valid_time") <= limit),
            native=native,
            cell_of=builder.cell_of,
            method="pchip",
        )
    temperature = (
        # `nwp_data_path` is an attribute of experiment 666's settings object that `ty` cannot see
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
    masked_counts: list[int] = []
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
        if cut_smooth is not None:
            cut = features.run_features(rows=cut_smooth.filter(pl.col("time_series_id") == tsid))
            keys = ["power_fcst_init_time", "valid_time"]
            cases = (
                cases.join(cut.select(*keys, *old.WEATHER), on=keys, how="left", suffix="_cut")
                .with_columns(*[pl.coalesce(f"{c}_cut", c).alias(c) for c in old.WEATHER])
                .drop([f"{c}_cut" for c in old.WEATHER])
            )
        real_cases = cases.filter(
            (pl.col("valid_time") >= origin) & (pl.col("valid_time") <= last_model)
        )
        late_times = [
            t
            for t in (origin + timedelta(minutes=30 * i) for i in range(RUN_ROWS))
            if t > last_model
        ]
        # half-hours beyond the run's last lead: masked rows whose network lead terms come from the
        # 00 UTC run of the origin's day, so the shift is the run's age in whole days
        shift_hours = 24.0 * (origin.date() - run.date()).days
        late_cases = real_cases.head(len(late_times)).with_columns(
            valid_time=pl.Series("valid_time", late_times, dtype=pl.Datetime("us", "UTC")).cast(
                real_cases.schema["valid_time"]
            ),
            lead_hours=pl.Series(
                "lead_hours",
                [
                    (t - run - paths.RUN_START_BEFORE_STAMP).total_seconds() / 3600.0
                    for t in late_times
                ],
            ).cast(real_cases.schema["lead_hours"]),
        )
        model_cases = pl.concat([real_cases, late_cases])
        masked = np.concatenate(
            [
                scenario_mask(frame=real_cases, scenario=scenario),
                np.ones(late_cases.height, dtype=bool),
            ]
        )
        lead_shift = np.concatenate(
            [np.zeros(real_cases.height), np.full(late_cases.height, shift_hours)]
        )
        network_lead = model_cases["lead_hours"].to_numpy() - lead_shift
        x = masking.design(
            frame=model_cases.with_columns(lead_hours=pl.Series(network_lead)),
            sites=sites,
            arm="A",
            masked=masked,
            fill=context["fill"],
            clim=None,
        )
        ks = row_k(masked=masked, k_masked=context["k_masked"])
        masked_counts.append(int(masked.sum()))
        std_x = (x - context["mean"]) / context["std"]
        names = context["columns"]
        matrices.append(
            model_cases.select("time_series_id", "valid_time", "lead_hours").with_columns(
                network_lead_hours=pl.Series(network_lead),
                **{f"raw__{c}": pl.Series(x[:, i]) for i, c in enumerate(names)},
                **{f"std__{c}": pl.Series(std_x[:, i]) for i, c in enumerate(names)},
            )
        )
        keep = real_cases.select("power_fcst_init_time", "valid_time")
        halves.append(
            (smooth if cut_smooth is None else cut_smooth)
            .filter(pl.col("time_series_id") == tsid)
            .join(keep, on=["power_fcst_init_time", "valid_time"], how="semi")
            .select("time_series_id", "valid_time", "ensemble_member", *context["half_columns"])
        )
        after_seeds = []
        for seed, arrays in context["states"].items():
            raw, before, after = seed_outputs(
                arrays=arrays, x_std=std_x, constant=context["constant"], ks=ks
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
        "scenario": scenario,
        "masked_rows": int(sum(int(m) for m in masked_counts)),
        "quantiles_above_cap_before_clamp_all_seeds": above_cap,
    }


def check_against_saved_states(
    *, states: dict[int, dict[str, np.ndarray]], context: dict
) -> dict[str, object]:
    """Compare the exported arrays with the saved `.pt` states through experiment 811's read-out.

    Every 20th target row of each farm is read in each scenario, with each row's widening
    constant, after the seed mean, the clamp, and the sort. The tolerance is `STORED_TOLERANCE`.
    """
    sites_frame = wind_sites().sort("site")
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    _, target, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=REFIT)
    sub = target.filter(pl.int_range(pl.len()).over("site") % 20 == 0)
    saved = [readout.load_state(path=state_file(seed=seed)) for seed in states]
    worst: dict[str, float] = {}
    for scenario in SCENARIOS:
        masked = scenario_mask(frame=sub, scenario=scenario)
        x = masking.design(
            frame=sub,
            sites=context["sites"],
            arm="A",
            masked=masked,
            fill=context["fill"],
            clim=None,
        )
        ks = row_k(masked=masked, k_masked=context["k_masked"])
        std_x = (x - context["mean"]) / context["std"]
        per_seed = [
            seed_outputs(arrays=arrays, x_std=std_x, constant=context["constant"], ks=ks)[2]
            for arrays in states.values()
        ]
        mine = readout.clamp_and_sort(quantiles=np.mean(per_seed, axis=0), cap=paths.CAP)
        want = np.empty_like(mine)
        for k in np.unique(ks):
            sel = ks == k
            want[sel] = readout.forecast(
                states=saved, x=x[sel], levels=paths.LEVELS, k=float(k), cap=paths.CAP
            )
        worst[scenario] = float(np.max(np.abs(mine - want)))
        if worst[scenario] > STORED_TOLERANCE:
            msg = f"scenario {scenario}: exported arrays differ from the saved states by {worst}"
            raise AssertionError(msg)
    return {"rows_per_scenario": sub.height, "seeds": len(states), "largest_difference": worst}


FILL_RULE: Final[dict[str, str]] = {
    "masked_row": (
        "a row is masked unless all ten weather summaries come from the full ensemble of the run "
        "in use; an absent run, a lead past the run's last step, a missing member, and a missing "
        "grid cell all set the indicator"
    ),
    "indicator": "the column `masked` is 1.0 on a masked row and 0.0 otherwise",
    "weather_summaries": (
        "on a masked row summary i of weather_columns is fill_values[i]; otherwise it is the "
        "ensemble's own"
    ),
    "standardisation": (
        "`masked` and the ten summaries are standardised with the stored mean and std of "
        "standardisers.json, after the fill"
    ),
    "never_masked": "the lead terms and the farm one-hot",
    "gap_inside_a_run": (
        "mask every row from the first missing step to the end of the run; a gap with later steps "
        "present is not a training pattern"
    ),
    "older_run_fallback": (
        "a half-hour more than 347.5 h after the 00 UTC start of the run in use (the run is a day "
        "old, and the half-hours reach 371.5 h) is a masked row served by the network, with its "
        "lead terms measured from the 09:00 UTC stamp of the 00 UTC run of the contract origin's "
        "day, so the shift is 24 h times the run's age in whole days and the lead terms stay "
        "between 3.5 and 338.5 h (315.0 to 338.5 h for a run one day old); those rows are "
        "untested for "
        "calibration, runs more than one day old are untested, and the bundle holds no power "
        "climatology"
    ),
    "run_edges": (
        "for a run whose last available step is before 354 h, rows after that step are masked; "
        "rows before it use the one-sided PCHIP end slopes of the fixtures. Experiment 814's "
        "training masks replaced the weather "
        "of rows past a cut-off but left the earlier rows' PCHIP two-sided, so serving a run that "
        "really stops at a step differs from training in the last interval before the step. The "
        "full-run edges [0, 3] h and [354, 360] h fall in no fixture, and serving never reaches "
        "them"
    ),
    "missing_member": (
        "a missing member masks the whole row; using the members that are present is a different "
        "design that no experiment has tested"
    ),
}


def write_static_files(*, context: dict) -> None:
    """Write the weights, standardisers, columns, and farms."""
    component = PARTIAL_DIR / "components" / COMPONENT
    (component / "weights").mkdir(parents=True)
    index = {}
    for seed, arrays in context["states"].items():
        np.savez(component / "weights" / f"seed{seed}.npz", **arrays)
        index[str(seed)] = {"file": f"seed{seed}.npz"}
    write_json(
        path=component / "weights_index.json",
        content={
            "layers": "y = x @ w.T + b; "
            + ", ".join(
                f"{k} {tuple(v.shape)}"
                for k, v in next(iter(context["states"].values())).items()
                if k.startswith("w")
            )
            + "; float32; GELU",
            "seeds": index,
        },
    )
    write_json(
        path=component / "columns.json",
        content={
            "columns": context["columns"],
            "weather_columns": list(old.WEATHER),
            "fill_values": context["fill"].tolist(),
            "source": "e00666_wind_fit.design, then masked",
            "fill_rule": FILL_RULE,
        },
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
            "rows": (
                "seed 100's fit rows (its own training masks), which exclude the 62-day stopping "
                "window; the other seeds' standardisations are folded into their first layers"
            ),
        },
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


def config_content(*, k_masked: float) -> dict:
    """Return `config.json`'s content: the settings that production's wind forecaster reads."""
    return {
        "bundle_format_version": "2",
        "shared": {
            "native_origin_utc": "09:00",
            "contract_origin_utc": "12:00",
            "run_hour_utc": 0,
            "contract_lead_hours": (
                "the half-hour's end label minus the run's 09:00 UTC stamp, in hours (the "
                "`lead_hours` column of outputs_contract.parquet); network_lead_hours is the "
                "same for a row within 347.5 h of the run's start, and smaller by 24 h times the "
                "run's age in whole days for a later row"
            ),
            "network_lead_hours": {
                "definition": (
                    "the half-hour's end label minus the run's 09:00 UTC stamp, in hours; the "
                    "stamp is the 00Z run start plus run_to_stamp_hours; for a half-hour more "
                    "than 347.5 h after the run's 00 UTC start, the stamp of the 00 UTC run of "
                    "the contract origin's day (smaller by 24 h times the run's age in whole days)"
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
                "masked": "1.0 on a row whose weather is missing, else 0.0 (see missing_weather)",
            },
            "missing_weather": {**FILL_RULE, "fill_values_file": "components/wind_s/columns.json"},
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
                "widening_constant_k_full_weather": p818.K_FULL_WEATHER,
                "widening_constant_k_masked": k_masked,
                "widening_note": (
                    "k multiplies each component's standard deviation after exp(clamp(-6, 1)); "
                    "a row whose `masked` input is 1.0 takes widening_constant_k_masked and every "
                    "other row takes widening_constant_k_full_weather; k_full_weather is "
                    "experiment 811's constant and k_masked was fixed on development refits, and "
                    "neither is tuned on any scored block"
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
                "rows_beyond_the_run": (
                    "a half-hour more than 347.5 h after the run's 00 UTC start, up to 371.5 h "
                    "when the run is a day old, is a masked row; its lead terms are measured "
                    "from the 09:00 UTC stamp of the 00 UTC run of the contract origin's day "
                    "(a shift of 24 h times the run's age in whole days), so they stay within "
                    "3.5 to 338.5 h (315.0 to 338.5 h for a run one day old); the network is "
                    "unscored there, and runs older than one day are "
                    "untested"
                ),
                "training_provenance": {
                    "pooled_network_over_all_farms": True,
                    "farm_input": "one-hot, in the order of farms.json's sites",
                    "rows": "every half-hour with a reading, lead below 348 hours from the run",
                    "target": "raw power over the per-refit capacity scale (no idle mask)",
                    "masked_training_copies": (
                        "every training row appears once unmasked and once with a mask drawn per "
                        "run: the whole run with probability 0.25, else every lead past a cut-off "
                        "drawn from 12 to 336 hours; a masked copy has each weather summary set to "
                        "the training mean of its column and `masked` set to 1.0"
                    ),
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
            "347.5 h, to 371.5 h, are masked rows served by the network with lead terms from the "
            "00 UTC run of the contract origin's day; the stale_run fixture covers it"
        ),
        "8_cloud_cover": "not applicable: the wind network has no cloud input",
        "9_clip_after_seed_mean": "yes: clamp to 0 to the cap and sort, after the seed mean too",
        "10_night_zeros_and_fallback": (
            "no night zeros; no climatology; every quantile is clamped to 0 to the cap"
        ),
        "11_golden_fixtures": (
            "six fixture folders (windiest, calmest, clock change, stale run, and two masked "
            "scenarios of the windiest run) in fixtures/wind_s, checked by reference_check.py"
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


def readme_text(*, k_masked: float, refit: datetime, seeds: tuple[int, ...]) -> str:
    """Return the bundle's `README.md`."""
    seed_text = f"{len(seeds)} seed" + ("" if len(seeds) == 1 else "s")
    rules = "\n".join(f"- **{name}.** {text}" for name, text in FILL_RULE.items())
    return f"""# Wind bundle 2026-12-missing-weather (experiment 818)

**This is a format 2 bundle of a pooled wind network trained with some weather masked.** The network
is experiment 666's three-Gaussian mixture, refitted at {refit:%Y-%m-%d %H:%M} UTC as arm A of
experiment 814 (PCHIP interpolation of the wind components), {seed_text}. Its component kind
is `wind_farm_nn_v2`, because the inputs differ from experiment 811's `wind_farm_nn_v1`.

**A row with missing weather is filled with fixed values and flagged.** A row is masked unless all
ten weather summaries come from the full ensemble of the run in use. On a masked row summary `i` of
`weather_columns` is `fill_values[i]` of `components/wind_s/columns.json`, and the input `masked` is
1.0. On other rows `masked` is 0.0. `columns.json` lists every input in order and states
`fill_rule`; `config.json` repeats the rule under `shared.missing_weather`. The bundle holds no
weather climatology.

**Each seed's own input standardisation is folded into its first layer; all seeds share seed 100's
`standardisers.json`.** Each seed trained with its own training masks, so each standardised its
inputs with slightly different means and standard deviations. The fold is exact algebra, done in
float64 and cast to float32; the export's check against the saved states holds it to 1e-5. The
fixtures and the reference check use the folded weights.

The rules, as `fill_rule` states them:

{rules}

**Two widening constants enter the read-out.** A masked row takes k = {k_masked}, and every other
row takes k = {p818.K_FULL_WEATHER}. k multiplies each Gaussian's standard deviation after
`exp(clamp(-6, 1))`. Read the 13 levels of `quantile_levels` by 40 bisection steps on the mixture's
cumulative distribution (`mixture_readout` in `config.json`), clamp each seed to 0 to
`quantile_cap` times the capacity scale, sort, average the seeds level by level, clamp and sort
again, and multiply by `capacity_scale_mw` of `farms.json`.

**The bundle holds no power climatology.** A half-hour more than 347.5 hours after the 00 UTC start
of the run in use (up to 371.5 hours, when the run is a day old) is a masked row served by the
network. Its lead terms are measured from the 09:00 UTC stamp of the 00 UTC run of the contract
origin's day, so the shift is 24 hours times the run's age in whole days and the lead terms stay
between 3.5 and 338.5 hours (315.0 to 338.5 hours for the run one day old of the `stale_run`
fixture). These rows are untested, and so are runs more than one day old: no experiment has
scored the network
beyond 347.5 hours from a run. In `outputs_contract.parquet`, `lead_hours` is always the valid time
minus the run's 09:00 UTC stamp (339.0 to 362.5 hours for these rows), and `input_matrix.parquet`
adds `network_lead_hours`, which the network reads.

**The network's lead input and the contract's `lead_hours` both use the 09:00 UTC stamp.**
`config.json` states each input column's formula under `network_input_columns` and
`network_lead_hours`. The two leads differ only on rows more than 347.5 hours after the run's
start, where `network_lead_hours` is smaller by 24 hours times the run's age in whole days.

**`reference_check.py` is the specification of the arithmetic.** It needs only numpy and polars:

    python reference_check.py <this folder>

`fixtures/` carries real series and stays private. It holds four runs with full weather, and two
more scenarios of the windiest run (`-cutoff-72h` and `-whole-run-missing`). The
`-whole-run-missing` folder still ships the full ensemble files, because it is the windiest run
with every row masked: a fixture test must take `scenario.json` as the mask and must not feed those
files to ingest as a present run. `scenario.json` has `cutoff_hours` only in the `-cutoff-72h`
folder. `manifest.json`
answers the 15 questions of the solar answers file under `answers_to_the_15_questions`.
"""


def verify_manifest(*, folder: Path) -> None:
    """Raise unless every file's SHA-256 equals the manifest's, and no unlisted file exists.

    This repeats the first check of production's `scripts/deploy/verify_bundle.py`, which runs in
    the production image and needs a wind entry in its registry; a session in the production
    repository runs that script.
    """
    listed = json.loads((folder / "manifest.json").read_text())["sha256"]
    on_disk = {
        str(p.relative_to(folder)): sha256(path=p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    if on_disk != listed:
        differing = sorted(
            set(on_disk) ^ set(listed) | {k for k in listed if on_disk.get(k) != listed[k]}
        )
        msg = f"the manifest differs from the files on disk at {differing[:5]}"
        raise AssertionError(msg)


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
    return {
        "passed": True,
        "tolerances": {
            "quantiles_in_fractions_of_capacity_scale": ref.QUANTILE_TOLERANCE,
            "contract_megawatts": ref.CONTRACT_TOLERANCE_MW,
            "half_hourly_members": ref.HALF_HOUR_TOLERANCE,
            "summaries": ref.SUMMARY_TOLERANCE,
            "raw_inputs": ref.RAW_TOLERANCE,
        },
        "largest_differences_by_origin": json.loads(lines[-2]),
    }


def write_manifest(*, folder: Path, manifest: dict) -> list[Path]:
    """Add the SHA-256 of every file but the manifest, write `manifest.json`, return the files."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest["sha256"] = {str(p.relative_to(folder)): sha256(path=p) for p in files}
    write_json(path=folder / "manifest.json", content=manifest)
    return [*files, folder / "manifest.json"]


def components_entry(*, k_masked: float) -> dict[str, dict[str, object]]:
    """Return the manifest's `components` entry: the kind and the missing-weather rule."""
    return {
        COMPONENT: {
            "kind": COMPONENT_KIND,
            "missing_weather": {
                **FILL_RULE,
                "fill_values_file": "components/wind_s/columns.json",
                "widening_constant_k_masked": k_masked,
                "widening_constant_k_full_weather": p818.K_FULL_WEATHER,
            },
        }
    }


def rewrite_manifest(*, commit: str) -> None:
    """Rewrite the manifest of the exported bundle with the fields production reads.

    Only the manifest changes. The weights, the fixtures, and every other file stay as exported.

    Args:
        commit: The research commit to record, the squash commit on `main`.
    """
    manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text())
    manifest["research_git"] = {"commit": commit}
    manifest["components"] = components_entry(k_masked=manifest["widening_constant_k_masked"])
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
    k_masked = scorer.read_k()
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
        "masked",
    ]
    fill = load_fill()
    cells = {row["site"]: int(builder.cell_of[int(row["time_series_id"])]) for row in farms}
    context = {
        "farms": farms,
        "sites": sites,
        "cells": cells,
        "states": states,
        "mean": mean,
        "std": std,
        "constant": constant,
        "k_masked": k_masked,
        "columns": columns,
        "fill": fill,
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
        "builder": builder,
    }
    write_static_files(context=context)
    checks: dict = {
        "exported_arrays_against_saved_states": check_against_saved_states(
            states=states, context=context
        ),
    }
    ws = pl.concat(
        [pl.read_parquet(paths.features_dir(inputs="WS") / f"{s}.parquet") for s in sites]
    ).with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    picked = pick_runs(ws=ws)
    print("fixture runs:", {n: f"{r:%Y-%m-%d}" for n, r in picked.items()}, flush=True)
    origins = [write_origin(name=name, run=run, context=context) for name, run in picked.items()]
    origins += [
        write_origin(name="windiest", run=picked["windiest"], context=context, scenario=scenario)
        for scenario in SCENARIOS[1:]
    ]
    write_json(path=PARTIAL_DIR / "config.json", content=config_content(k_masked=k_masked))
    shutil.copyfile(REFERENCE_SCRIPT, PARTIAL_DIR / "reference_check.py")
    (PARTIAL_DIR / "README.md").write_text(
        readme_text(k_masked=k_masked, refit=REFIT, seeds=EXPORT_SEEDS)
    )
    checks["reference_check"] = run_reference_check(folder=PARTIAL_DIR)
    manifest = {
        "bundle_format_version": "2",
        "forecast_type": "wind",
        "model_release": 0,
        "network": "S",
        "arm": "A",
        "experiment": 818,
        "refit_month": f"{REFIT:%Y-%m}",
        "refit_time_utc": REFIT.isoformat(),
        "training_cutoff_utc": REFIT.isoformat(),
        "training_cutoff_rule": (
            "exclusive: training rows have a run stamp and a valid time both before the cut-off, "
            "which equals the refit time"
        ),
        **git,
        "shared_files": {"config": "config.json", "farms": "farms.json"},
        "components": components_entry(k_masked=k_masked),
        "pinned_production_package_commit": pinned_production_commit(),
        "library_versions": versions,
        "libraries_not_applicable": LIBRARIES_NOT_APPLICABLE,
        "seeds": list(EXPORT_SEEDS),
        "widening_constant_k_full_weather": p818.K_FULL_WEATHER,
        "widening_constant_k_masked": k_masked,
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
    verify_manifest(folder=BUNDLE_DIR)
    print(f"wrote {BUNDLE_DIR}: {len(files)} files", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
