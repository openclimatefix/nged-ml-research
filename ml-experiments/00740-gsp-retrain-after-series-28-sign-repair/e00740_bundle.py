"""Experiment 740 phase B: export arm R's refit of one fold as bundle format 2 (CPU).

The exporter runs a prediction pass of arm R's stored networks on the CPU, with arm R's root and
sign installed (`e00740_common.install_arm`), and captures what the pass holds in memory: the
37-column raw matrix before the standardiser, the raw B1 columns before their scaling, the 60-column
input matrix, the pooled lag statistics, the per-series target mean and standard deviation, the
expected-weather rows that the lag encoder reads, and every seed's 9 raw outputs and 13 quantiles.
It writes the layout of experiment 727's format 2, with one network component, `gsp_lag`:

- `manifest.json`: format version 2, `model_release` (0: not a release), the arm, fold, seeds,
  fixture origins, export checks, research commit, and the SHA-256 of every other file;
- `config.json`: NGED's 13 delivery levels, the column slices, the lag rule (3.5-hour cap), the
  read-out constants;
- `primaries.json`: series 28 (D1) and series 27 (D6), with capacities;
- `components/gsp_lag/`: `columns.json` (the 60 columns in order), `standardisers.json`,
  `offset_knots.json`, `expected_weather_rows.parquet`, and `weights/seed<N>.npz`;
- `fixtures/gsp_lag/origin=<date>/`: `input_matrix.parquet` (every column raw and standardised),
  `outputs_native.parquet` (raw outputs and quantiles per seed, the seed mean), and
  `outputs_contract.parquet` (12:00 UTC origin, megawatts, 672 half-hours);
- `reference_check.py`, which reproduces the outputs with numpy, polars, and scipy only.

The export is refused unless `contrasts.json` shows that C1 does not favour arm W and that arm R
beats the climatology and the manual heuristic on both series (with `--smoke`, the gate is printed
and not enforced, because the smoke run scores validation rows).

Usage: python e00740_bundle.py [--month 2026-10] [--out DIR] [--contrasts FILE] [--smoke]
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import e00740_common as mine
import numpy as np
import polars as pl

HERE: Final[Path] = Path(__file__).resolve().parent
COMPONENT: Final[str] = "gsp_lag"
FORMAT_VERSION: Final[str] = "2"
MODEL_RELEASE: Final[int] = 0
FIXTURE_ORIGINS: Final[int] = 5
LAG_NAMES: Final[tuple[str, ...]] = (
    "day_lag_value",
    "day_lag_missing",
    "day_lag_age",
    "week_lag_value",
    "week_lag_missing",
    "week_lag_age",
    "day_lag_grid_index",
    "week_lag_grid_index",
    "knot_position",
)
CAPTURE: dict[str, Any] = {"on": False, "raw37": [], "raw_b1": []}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2026-10")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--contrasts", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def export_gate(*, path: Path, smoke: bool) -> dict[str, Any]:
    """Read the phase-B gate from `contrasts.json`; raise unless it holds (outside a smoke run)."""
    body = json.loads(path.read_text())
    checks: dict[str, Any] = {
        "reproduction_gate_passed": body.get("reproduction_gate_passed") is True,
        "rows": body["rows"],
    }
    checks["c1_does_not_favour_w"] = body["C1"]["crps13"]["lower"] <= 0
    for label in ("C1", "C2"):
        for name in ("climatology", "manual_heuristic"):
            checks[f"{label}_R_beats_{name}"] = body[label][f"R_minus_{name}"]["difference"] < 0
    checks["passed"] = all(v for k, v in checks.items() if k != "rows") and body["rows"] == "test"
    print("export gate:", checks, flush=True)
    if not checks["passed"] and not smoke:
        msg = f"the phase-B gate does not hold: {checks}"
        raise mine.GateError(msg)
    return checks


def sha256(*, path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(*, obj: object, path: Path) -> None:
    """Write JSON with a trailing newline, refusing NaN."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def git_commit() -> dict[str, Any]:
    """Return the research commit and whether tracked files differ from it."""

    def run(*args: str) -> str:
        """Run git in the repository and return its output."""
        done = subprocess.run(
            ["git", "-C", str(HERE.parents[1]), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    dirty = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "dirty_tracked_files": len(dirty.splitlines())}


def install_hooks(*, e: Any) -> None:
    """Record the raw 37 columns and the raw B1 columns of the test rows, and keep tables on CPU."""
    import torch  # ty: ignore[unresolved-import]

    original_apply = e.prep.Standardiser.apply

    def apply(self: Any, *, x: np.ndarray) -> np.ndarray:
        """Standardise as the research code does, keeping the raw matrix of the test pass."""
        if CAPTURE["on"] and x.shape[1] == 37:
            CAPTURE["raw37"].append(np.array(x, copy=True))
        return original_apply(self, x=x)

    e.prep.Standardiser.apply = apply
    original_scale = e.EX.scale

    def scale(*, raw: np.ndarray) -> np.ndarray:
        """Scale the B1 columns as the research code does, keeping the raw columns."""
        if CAPTURE["on"]:
            CAPTURE["raw_b1"].append(np.array(raw, copy=True))
        return original_scale(raw=raw)

    e.EX.scale = scale

    def attach_tables(*, standardiser: Any) -> None:
        """Build the expected-input table as `e00574_fit.attach_tables` does, on the CPU."""
        cols, origin = e.d560.raw_table(source="ft", cache=Path(e.W560) / "expected")
        e.CTX["origin_ft"] = np.asarray(origin)
        e.CTX["cols_ft"] = cols
        e.CTX["table_ft"] = torch.from_numpy(
            e.d560.standardised_table(cols=cols, standardiser=standardiser)
        )

    e.attach_tables = attach_tables


def fixture_origins(*, origins: np.ndarray) -> list[int]:
    """Return 5 native origins over the fold, including its first, its last, and a Saturday."""
    runs = np.unique(origins)
    picks = {int(runs[i]) for i in np.linspace(0, len(runs) - 1, FIXTURE_ORIGINS - 1).astype(int)}
    saturdays = [int(o) for o in runs if datetime.fromtimestamp(o / 1e6, UTC).weekday() == 5]
    extra = [o for o in saturdays if o not in picks] or [int(o) for o in runs if o not in picks]
    picks.add(extra[len(extra) // 2])
    return sorted(picks)


def column_names(*, e: Any) -> list[dict[str, Any]]:
    """Return the 60 input columns in order, with group and how each is built."""
    _, names37, mask = e.data.non_lag_layout()
    b1 = list(e.cols569.COLUMNS[e.SPEC.b1])
    out = [
        {"index": i, "name": n, "group": "x37", "standardised": bool(mask[i])}
        for i, n in enumerate(names37)
    ]
    out += [{"index": 37 + j, "name": n, "group": "lag"} for j, n in enumerate(LAG_NAMES)]
    out += [{"index": 46 + j, "name": n, "group": "b1"} for j, n in enumerate(b1)]
    return out


def config_body(*, e: Any, n_columns: int) -> dict[str, Any]:
    """Return `config.json`: every constant inference needs."""
    from contracts.common import DELIVERY_QUANTILES  # ty: ignore[unresolved-import]

    amax = e.lg.age_max(cap_steps=e.SPEC.cap_steps)
    m = sys.modules["e00559_model"]
    expected = [int(i) for i in e.d560.EXPECTED_37]
    return {
        "shared": {
            "grid_start_us": int(e.c.prep422.GRID_START_US),
            "grid_step_us": int(e.c.prep422.STEP_US),
            "native_origin": "ENS 00Z run initialisation time plus 9 hours (09:00 UTC)",
            "contract_origin_offset_hours": 3,
            "contract_half_hours": 672,
        },
        "components": {
            COMPONENT: {
                "network": "PartDMdn (experiment 574) with the 3.5-hour lag cap of experiment 669",
                "n_columns": n_columns,
                "input_clip_sd": float(e.prep.INPUT_CLIP_SD),
                "column_slices": {
                    "weather": [m.WEATHER_COLS.start, m.WEATHER_COLS.stop],
                    "spread": [m.SPREAD_COLS.start, m.SPREAD_COLS.stop],
                    "datetime": [m.DATETIME_COLS.start, m.DATETIME_COLS.stop],
                    "lead": [m.LEAD_COLS.start, m.LEAD_COLS.stop],
                    "day_lag": [37, 40],
                    "week_lag": [40, 43],
                    "b1": [46, 46 + int(e.N_B1)],
                },
                "lag_grid_index_columns": [43, 44],
                "knot_position_column": 45,
                "n_b1": int(e.N_B1),
                "lags": {
                    "cap_steps": int(e.SPEC.cap_steps),
                    "day_steps": 48,
                    "week_steps": 336,
                    "rule": "newest = origin_index - cap_steps; gap = target_index - newest; "
                    "day = target_index - 48 * ceil(gap / 48); week = target_index - 336 * "
                    "ceil(gap / 336); lag value = cleaned power / effective capacity",
                    "clip_sd": float(e.prep.INPUT_CLIP_SD),
                    "age_scale_hours": float(sys.modules["e00558_lags"].LEAD_SCALE_HOURS),
                    "missing_age_code": {"day": amax[0], "week": amax[1]},
                },
                "expected_weather": {"x37_positions": expected, "dtype": "float16"},
                "mixture_components": int(m.COMPONENTS),
                "log_std_clamp": [-3.0, 3.0],
                "quantile_levels": [float(q) for q in DELIVERY_QUANTILES],
                "bisection_range": float(e.base.Z_LIMIT),
                "bisection_steps": int(e.base.BISECTION_STEPS),
            }
        },
    }


def capture(*, month: str, seeds: list[int]) -> dict[str, Any]:  # noqa: PLR0915 - one pass
    """Run arm R's prediction pass of the fold on the CPU; return everything the bundle holds."""
    import e00740_fit as fit
    import torch  # ty: ignore[unresolved-import]

    os.environ["E00669_HIDE"] = "0"
    mine.install_arm(arm="R")
    args = SimpleNamespace(command="fit", months=[month], seeds=seeds)
    f669 = fit.load_closure(args=args)  # ty: ignore[invalid-argument-type]
    e = f669.e
    e.W560 = mine.arm_root(arm="R") / "inputs" / "w560"
    install_hooks(e=e)
    clean = e.c.clean_stack()
    mine.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    mr = e.k.build_month(month=month, clean=clean)
    CAPTURE.update(on=True, raw37=[], raw_b1=[])
    test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
    CAPTURE["on"] = False
    raw37 = np.concatenate(CAPTURE["raw37"])
    raw_b1 = np.concatenate(CAPTURE["raw_b1"])
    if len(raw37) != len(test.x) or len(raw_b1) != len(test.x) or test.x.shape[1] != 60:
        msg = f"captured {len(raw37)} raw rows and {len(raw_b1)} B1 rows for {test.x.shape}"
        raise mine.IsolationError(msg)
    if int(e.N_B1) != int(e.N_B1_COLUMNS):
        msg = "the arm has W-T columns, which this exporter does not describe"
        raise mine.IsolationError(msg)
    lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
    window = (test.origin >= lo) & (test.origin < hi)
    picks = fixture_origins(origins=test.origin[window])
    sel = np.nonzero(np.isin(test.origin, picks))[0]
    x, primary = test.x[sel], test.primary[sel]
    table = e.CTX["table_ft"]
    outputs: dict[int, dict[str, np.ndarray]] = {}
    weights: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        model = e.new_model(n_primaries=len(mr.base.target_mean))
        path = Path(f669.W) / "models" / mine.TAG / f"{month}_d0_s{seed}.pt"
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        model.table = table
        weights[seed] = {name: v.numpy() for name, v in state.items()}
        q13, _, _ = fit.read_out(e=e, model=model, x=x, primary=primary, rows=mr.base, device="cpu")
        with torch.no_grad():
            raw = model(torch.from_numpy(x), torch.from_numpy(primary)).numpy()
        outputs[seed] = {"raw": raw, "q13": q13}
    stats = np.asarray(e.CTX["stats"], dtype=np.float64)
    day, week = x[:, 43].astype(np.int64), x[:, 44].astype(np.int64)
    lag_power = {
        name: np.where(idx >= 0, clean[primary, np.clip(idx, 0, None)], np.nan)
        for name, idx in (("day", day), ("week", week))
    }
    cols_ft = e.CTX["cols_ft"]
    pairs = zip([*primary, *primary], [*day, *week], strict=True)
    keys = sorted({(int(p), int(i)) for p, i in pairs if i >= 0})
    expected = {
        "primary_index": np.array([k[0] for k in keys]),
        "grid_index": np.array([k[1] for k in keys]),
        "raw": np.stack([np.asarray(cols_ft[p, i], dtype=np.float32) for p, i in keys]),
        "std": np.stack([table[p, i].numpy() for p, i in keys]).astype(np.float32),
    }
    b1_scales = np.load(e.stats_file(month=month))
    ids = e.prep.primaries().sort("primary")
    return {
        "e": e,
        "x": x,
        "primary": primary,
        "origin": test.origin[sel],
        "valid": test.valid[sel],
        "target_idx": test.target_idx[sel],
        "origin_idx": test.origin_idx[sel],
        "raw37": raw37[sel],
        "raw_b1": raw_b1[sel],
        "outputs": outputs,
        "weights": weights,
        "stats": stats,
        "lag_power": lag_power,
        "expected": expected,
        "picks": picks,
        "standardiser": mr.base.standardiser,
        "target_mean": mr.base.target_mean,
        "target_std": mr.base.target_std,
        "b1_mean": b1_scales["mean"],
        "b1_std": b1_scales["std"],
        "ids": ids["time_series_id"].to_list(),
        "sites": ids["site"].to_list(),
        "stored13": Path(f669.W) / "seed_preds13" / mine.TAG,
    }


def capacities(*, ids: list[int]) -> list[float]:
    """Return the effective capacities (MW) of the series, in primary order."""
    _, capacity, _ = mine.cleaned_truth()
    return [capacity[i] for i in ids]


def fixture_frames(
    *, cap: dict[str, Any], columns: list[dict[str, Any]], capacity: list[float]
) -> dict[int, dict[str, pl.DataFrame]]:
    """Return each fixture origin's input matrix and outputs."""
    x, primary = cap["x"], cap["primary"]
    ids = np.asarray(cap["ids"])[primary]
    keys = {
        "time_series_id": pl.Series(ids, dtype=pl.Int32),
        "primary_index": pl.Series(primary, dtype=pl.Int64),
        "power_fcst_init_time": pl.Series(cap["origin"]).cast(pl.Datetime("us", "UTC")),
        "valid_time": pl.Series(cap["valid"]).cast(pl.Datetime("us", "UTC")),
        "origin_index": pl.Series(cap["origin_idx"], dtype=pl.Int64),
        "target_index": pl.Series(cap["target_idx"], dtype=pl.Int64),
    }
    raw = np.array(x, dtype=np.float64)
    raw[:, :37] = cap["raw37"]
    raw[:, 37] = cap["lag_power"]["day"]
    raw[:, 40] = cap["lag_power"]["week"]
    raw[:, 46:] = cap["raw_b1"]
    matrix = pl.DataFrame(keys).with_columns(
        *[pl.Series(f"raw__{c['name']}", raw[:, c["index"]]) for c in columns],
        *[pl.Series(f"std__{c['name']}", x[:, c["index"]]) for c in columns],
    )
    levels = list(mine.DELIVERY_COLUMNS)
    native = pl.DataFrame(keys).drop("origin_index", "target_index")
    per_seed = []
    for seed, out in cap["outputs"].items():
        native = native.with_columns(
            *[pl.Series(f"raw_out_s{seed}_{j}", out["raw"][:, j]) for j in range(9)],
            *[pl.Series(f"s{seed}_{q}", out["q13"][:, i]) for i, q in enumerate(levels)],
        )
        per_seed.append(out["q13"])
    mean = np.sort(np.mean(per_seed, axis=0), axis=1)
    native = native.with_columns(
        *[pl.Series(f"mean_{q}", mean[:, i]) for i, q in enumerate(levels)]
    )
    cap_mw = pl.col("time_series_id").replace_strict(
        dict(zip(cap["ids"], capacity, strict=True)), return_dtype=pl.Float64
    )
    value_cols = [c for c in native.columns if c.startswith(("s", "mean_")) and "_q" in c]
    start = pl.col("power_fcst_init_time") + timedelta(hours=3)
    contract = (
        native.filter(
            pl.col("valid_time") >= start, pl.col("valid_time") < start + timedelta(days=14)
        )
        .with_columns(power_fcst_init_time=start)
        .select(
            "time_series_id",
            "power_fcst_init_time",
            "valid_time",
            *[(pl.col(c) * cap_mw).alias(c) for c in value_cols],
        )
    )
    out: dict[int, dict[str, pl.DataFrame]] = {}
    for origin in cap["picks"]:
        mask = cap["origin"] == origin
        stamp = pl.lit(origin).cast(pl.Datetime("us", "UTC"))
        out[origin] = {
            "input_matrix": matrix.filter(pl.Series(mask)),
            "outputs_native": native.filter(pl.Series(mask)),
            "outputs_contract": contract.filter(
                pl.col("power_fcst_init_time") == stamp + timedelta(hours=3)
            ),
        }
    return out


def write_bundle(*, cap: dict[str, Any], out: Path, month: str, checks: dict[str, Any]) -> None:
    """Write every bundle file, then the manifest with their hashes."""
    e = cap["e"]
    comp = out / "components" / COMPONENT
    columns = column_names(e=e)
    capacity = capacities(ids=cap["ids"])
    config = config_body(e=e, n_columns=len(columns))
    write_json(obj=config, path=out / "config.json")
    write_json(obj=columns, path=comp / "columns.json")
    write_json(
        obj=[
            {
                "primary_index": i,
                "time_series_id": int(t),
                "site": s,
                "capacity_mw": c,
                "effective_capacity_mw": c,
            }
            for i, (t, s, c) in enumerate(zip(cap["ids"], cap["sites"], capacity, strict=True))
        ],
        path=out / "primaries.json",
    )
    st = cap["standardiser"]
    write_json(
        obj={
            "x37": {
                "mean": np.asarray(st.mean, dtype=np.float64).tolist(),
                "std": np.asarray(st.std, dtype=np.float64).tolist(),
                "mask": np.asarray(st.mask).astype(bool).tolist(),
                "dtype": str(np.asarray(st.mean).dtype),
            },
            "lag": {
                "day": {"mean": cap["stats"][0, 0], "std": cap["stats"][0, 1]},
                "week": {"mean": cap["stats"][1, 0], "std": cap["stats"][1, 1]},
            },
            "b1": {
                "mean": np.asarray(cap["b1_mean"], dtype=np.float64).tolist(),
                "std": np.asarray(cap["b1_std"], dtype=np.float64).tolist(),
                "dtype": str(np.asarray(cap["b1_mean"]).dtype),
            },
            "target": {
                "mean": np.asarray(cap["target_mean"], dtype=np.float64).tolist(),
                "std": np.asarray(cap["target_std"], dtype=np.float64).tolist(),
            },
        },
        path=comp / "standardisers.json",
    )
    first = cap["weights"][next(iter(cap["weights"]))]
    write_json(
        obj={
            "n_knots": int(first["knots_old"].shape[1] + 1),
            "values": "knots_old and knot_new in the weight files",
        },
        path=comp / "offset_knots.json",
    )
    for seed, arrays in cap["weights"].items():
        (comp / "weights").mkdir(parents=True, exist_ok=True)
        np.savez(comp / "weights" / f"seed{seed}.npz", **arrays)  # ty: ignore[invalid-argument-type]
    ex = cap["expected"]
    positions = config["components"][COMPONENT]["expected_weather"]["x37_positions"]
    names = [columns[i]["name"] for i in positions]
    pl.DataFrame(
        {"primary_index": ex["primary_index"], "grid_index": ex["grid_index"]}
    ).with_columns(
        *[pl.Series(f"raw__{n}", ex["raw"][:, j]) for j, n in enumerate(names)],
        *[pl.Series(f"std__{n}", ex["std"][:, j]) for j, n in enumerate(names)],
    ).write_parquet(comp / "expected_weather_rows.parquet")
    for origin, frames in fixture_frames(cap=cap, columns=columns, capacity=capacity).items():
        folder = (
            out
            / "fixtures"
            / COMPONENT
            / f"origin={datetime.fromtimestamp(origin / 1e6, UTC):%Y-%m-%d}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in frames.items():
            frame.write_parquet(folder / f"{name}.parquet")
    shutil.copy(HERE / "reference_check.py", out / "reference_check.py")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    write_json(
        obj={
            "bundle_format_version": FORMAT_VERSION,
            "model_release": MODEL_RELEASE,
            "network": COMPONENT,
            "experiment": mine.NAME,
            "arm": "R (series 28 sign repaired)",
            "refit_month": month,
            "seeds": sorted(cap["weights"]),
            "fixture_origins": [
                datetime.fromtimestamp(o / 1e6, UTC).isoformat() for o in cap["picks"]
            ],
            "export_gate": checks,
            "research": git_commit(),
            "exported_utc": datetime.now(tz=UTC).isoformat(),
            "files": {str(p.relative_to(out)): sha256(path=p) for p in files},
        },
        path=out / "manifest.json",
    )


def stored_gap(*, cap: dict[str, Any], month: str) -> dict[str, float]:
    """Return the largest gap of the CPU quantiles from the stored GPU readout, per seed."""
    gaps = {}
    for seed, out in cap["outputs"].items():
        path = cap["stored13"] / f"{month}_s{seed}.parquet"
        if not path.exists():
            continue
        stored = pl.read_parquet(path).with_columns(pl.col("time_series_id").cast(pl.Int32))
        mine_frame = pl.DataFrame(
            {
                "time_series_id": pl.Series(np.asarray(cap["ids"])[cap["primary"]], dtype=pl.Int32),
                "power_fcst_init_time": pl.Series(cap["origin"]).cast(pl.Datetime("us", "UTC")),
                "valid_time": pl.Series(cap["valid"]).cast(pl.Datetime("us", "UTC")),
            }
        ).hstack(pl.DataFrame(out["q13"], schema=list(mine.DELIVERY_COLUMNS), orient="row"))
        joined = mine_frame.join(
            stored, on=["time_series_id", "power_fcst_init_time", "valid_time"], suffix="_gpu"
        )
        gap = joined.select(
            *[(pl.col(q) - pl.col(f"{q}_gpu")).abs().max() for q in mine.DELIVERY_COLUMNS]
        ).to_numpy()
        gaps[f"s{seed}"] = float(np.max(gap))
    return gaps


def run(*, args: argparse.Namespace) -> None:
    """Check the gate, capture the pass, and write the bundle."""
    root = mine.experiment_root()
    contrasts = (
        args.contrasts
        or root / "scores" / ("validation" if args.smoke else "test") / "contrasts.json"
    )
    checks = export_gate(path=contrasts, smoke=args.smoke)
    out = args.out or root / "bundle" / args.month
    mine.gate_phase(marker="results_review", smoke=False, writes=out)
    if out.exists() and any(out.iterdir()):
        msg = f"{out} is not empty"
        raise mine.IsolationError(msg)
    cap = capture(month=args.month, seeds=list(mine.SEEDS))
    checks["cpu_minus_stored_gpu_13_levels"] = stored_gap(cap=cap, month=args.month)
    write_bundle(cap=cap, out=out, month=args.month, checks=checks)
    print(f"wrote the bundle to {out}", flush=True)


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    args = parse_args()
    raise SystemExit(mine.run_guarded(phase="bundle", arm="R", main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
