"""Experiment 755: the lag-masked probe of experiment 750's stored fine-tuned networks (CPU only).

**The cross-check reads experiment 750's networks, not the surrogate.** Experiment 750's arm R
fine-tuned networks read power lags and carry no time input, so the probe marks every lag missing
(experiment 574's `removed` sibling, `lg.absent`) and then applies experiment 616's donor-day
readout. The result is outside the verdict. The table and chart 1 show it beside the paths,
labelled "lag-masked probe of experiment 750".

**The readout follows experiment 616 on the fine-tuning rows of each refit.** For one refit month
and one series, the probe dates are the Tuesdays from April to September among the rows that
experiment 574 built for the refit. A probe cell is one probe date and one daylight half-hour. The
cell's base row is the row with that valid time and the smallest lead. Its datetime, lead, lag, and
drift-position columns (columns 14 to 45) are held for the whole cell, and the lags are marked
missing. The donors are the rows of the same series, with the same half-hour of the day, the same
lead, and a day of year within 21 days of the probe date's. A donor supplies its weather columns
(0 to 13) and its B1 columns (46 onwards), except that its shortwave column is rescaled: the
donor's clear-sky index times the probe's clear-sky irradiance (Haurwitz). The network's mixture
mean, in MW, is regressed within each cell on the fleet's AC output per MW at the probe's sun
(`s_ac`, the Erbs split of the rescaled irradiance) and on the donor's temperature. The capacity is
minus the slope on `s_ac`. The regression is `e00755_probe.solve_dates`.

**The isolation rules are those of every experiment-755 step.** Experiment 750's folder is read
only. The SHA-256 of every file the probe reads (the stored networks, the B1 scales, and the
inputs) is recorded before the first fold is built and checked again after the last network is
read, and the listing (path, size, and modification time) of the whole experiment 750 folder must
be unchanged. The probe works in `<755 data>/probe750`, a copy of the experiment 750 files that the
closure writes beside, and `E00740_ROOT` must name that folder. Torch uses one thread, and the
closure's weather-table upload is replaced by a CPU tensor, so no GPU is touched.

Usage (through `run_capacity.sh`):

- `python e00755_probe750.py prepare`: copy experiment 750's inputs into the probe folder and write
  the "before" hashes.
- `python e00755_probe750.py run --months M [M ...]`: probe the months, write
  `capacity/probe750_<month>.parquet` for each.
- `python e00755_probe750.py merge`: check the "after" hashes and write
  `capacity/probe750.parquet`.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00755_common as common
import e00755_probe as probe
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

E750_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00750-gsp-lag-network-ten-seeds"
"""Experiment 750's data folder, read only."""
E750_ARM_R: Final[Path] = E750_DIR / "arm_R"
E750_WORK: Final[Path] = E750_ARM_R / "work" / "gsp"
E750_TAG: Final[str] = "K_LG35_B1"
E750_MODELS: Final[Path] = E750_WORK / "models" / E750_TAG
PROBE_ROOT: Final[Path] = common.OUTPUT_DIR / "probe750"
"""The folder the closure sees as experiment 740's root (`E00740_ROOT`)."""
HASHES_BEFORE: Final[Path] = common.CAPACITY_DIR / "probe750_hashes_before.json"
HASHES_AFTER: Final[Path] = common.CAPACITY_DIR / "probe750_hashes_after.json"
OUTPUT: Final[Path] = common.CAPACITY_DIR / "probe750.parquet"
LABEL: Final[str] = "lag-masked probe of experiment 750"
N_REFITS: Final[int] = 12
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
COPIED_DIRS: Final[tuple[str, ...]] = (
    "inputs",
    "work/gsp/raw",
    "work/gsp/raw_pretrain",
    "work/gsp/stats",
)
"""The parts of experiment 750's arm R folder that the probe's closure reads, copied into
`PROBE_ROOT`."""

HALF_HOUR_US: Final[int] = 1_800_000_000
DAY_US: Final[int] = 86_400_000_000
SHORTWAVE_COL: Final[int] = 0
TEMPERATURE_COL: Final[int] = 2
COS_ZENITH_COL: Final[int] = 14
SIN_AZIMUTH_COL: Final[int] = 15
COS_AZIMUTH_COL: Final[int] = 16
BANK_HOLIDAY_COL: Final[int] = 32
HELD_COLS: Final[slice] = slice(14, 46)
"""Datetime (14 to 34), lead (35 and 36), lag (37 to 44), and drift-position (45) columns."""
B1_START: Final[int] = 46
DONOR_COLS: Final[slice] = slice(0, 14)
"""Weather mean (0 to 6) and weather spread (7 to 13) columns, taken from the donor."""
CLEAR_SKY_FLOOR_W_M2: Final[float] = 20.0
CLIP_SD: Final[float] = 5.0
"""The standardiser's clip, in standard deviations."""


class IsolationError(RuntimeError):
    """Experiment 750's folder changed, or the probe's root is not the probe folder."""


def sha256_of(*, path: Path) -> str:
    """Return the SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_files() -> list[Path]:
    """Return every file of experiment 750 that the probe reads, sorted."""
    files = sorted(E750_MODELS.glob("*.pt"))
    for name in COPIED_DIRS:
        base = E750_ARM_R / name
        files += sorted(p for p in base.rglob("*") if p.is_file())
    return files


def hashes_of_read_files() -> dict[str, str]:
    """Return the SHA-256 of every file the probe reads, keyed by its path under experiment 750."""
    return {str(p.relative_to(E750_DIR)): sha256_of(path=p.resolve()) for p in read_files()}


def listing_of(*, root: Path) -> dict[str, tuple[int, int]]:
    """Return `{relative path: (size, modification time in ns)}` of every file under `root`."""
    out: dict[str, tuple[int, int]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            out[str(path.relative_to(root))] = (stat.st_size, stat.st_mtime_ns)
    return out


def snapshot() -> dict[str, Any]:
    """Return the hashes of the files read and the listing of experiment 750's whole folder."""
    return {
        "sha256": hashes_of_read_files(),
        "listing": {k: list(v) for k, v in listing_of(root=E750_DIR).items()},
    }


def assert_same_snapshot(*, before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    """Refuse a change in the hashes or in the listing of experiment 750's folder.

    Args:
        before: The snapshot taken before the run, with `sha256` and `listing` maps.
        after: The snapshot taken after the run, with the same keys.

    Raises:
        IsolationError: If any file read changed, or any file was added, removed, or rewritten.
    """
    for key in ("sha256", "listing"):
        if before[key] != after[key]:
            changed = sorted(
                name
                for name in set(before[key]) | set(after[key])
                if before[key].get(name) != after[key].get(name)
            )
            msg = f"experiment 750's {key} changed: {changed[:10]}"
            raise IsolationError(msg)


def write_json_atomically(*, value: object, target: Path) -> None:
    """Write JSON to a temporary file and replace the target with it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(target)


def refit_months() -> list[str]:
    """Return the refit months of the stored networks (seed 0), asserting there are 12."""
    months = sorted({p.name.split("_")[0] for p in E750_MODELS.glob("*_d0_s0.pt")})
    if len(months) != N_REFITS:
        msg = f"{E750_MODELS} holds {len(months)} refit months, not {N_REFITS}"
        raise IsolationError(msg)
    return months


def month_start_of(*, month: str) -> datetime:
    """Return the first instant of a `YYYY-MM` month in UTC."""
    year, number = (int(part) for part in month.split("-"))
    return datetime(year, number, 1, tzinfo=UTC)


# --- the donor-day readout on rows ---------------------------------------------------------------


def clear_sky_w_m2(*, cos_zenith: np.ndarray) -> np.ndarray:
    """Return the Haurwitz clear-sky global horizontal irradiance in W/m2."""
    cz = np.clip(cos_zenith, 1e-3, None)
    return np.where(cos_zenith > 1e-3, 1098.0 * cz * np.exp(-0.057 / cz), 0.0)


def day_arrays(*, valid_us: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the UTC day start (us), half-hour slot, day of year (0-based), and month number."""
    slot = (valid_us // HALF_HOUR_US) % 48
    day_us = valid_us - slot * HALF_HOUR_US
    day = day_us.astype("datetime64[us]")
    day_of_year = (day.astype("datetime64[D]") - day.astype("datetime64[Y]")).astype(np.int64)
    month = (day.astype("datetime64[M]").astype(np.int64) % 12) + 1
    return day_us, slot, day_of_year, month


@dataclass(frozen=True)
class ProbeRows:
    """The stacked donor rows of one series and refit.

    Attributes:
        x: The network inputs of every donor row, standardised, lags marked missing.
        cell: The probe cell of each row.
        date: The probe date index of each row.
        temp: The donor's standardised temperature.
        solar: The regressor `s_ac` at the probe's sun with the donor's rescaled irradiance.
    """

    x: np.ndarray
    cell: np.ndarray
    date: np.ndarray
    temp: np.ndarray
    solar: np.ndarray


def build_probe_rows(
    *,
    x: np.ndarray,
    valid_us: np.ndarray,
    lead: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    mask_lags: Callable[[np.ndarray], None],
) -> ProbeRows | None:
    """Return the donor rows of every probe cell of one series' fine-tuning rows.

    Args:
        x: The series' rows, standardised, with the 46 non-B1 columns and then the B1 columns.
        valid_us: The valid time of each row in microseconds.
        lead: The lead of each row, in any unit (only equality is used).
        mean: The standardiser's mean (at least 17 entries; the columns 0, 2, 14, 15, 16, 32).
        std: The standardiser's standard deviation.
        mask_lags: Marks the lag columns of an array missing in place (experiment 574's removed
            sibling).

    Returns:
        The stacked rows, or None if no probe cell has a donor.
    """
    day_us, slot, day_of_year, month = day_arrays(valid_us=valid_us)
    weekday = (day_us // DAY_US + 3) % 7
    raw_cz = np.clip(x[:, COS_ZENITH_COL] * std[COS_ZENITH_COL] + mean[COS_ZENITH_COL], -1.0, 1.0)
    elevation = np.degrees(np.arcsin(raw_cz))
    candidate = (
        (weekday == common.PROBE_WEEKDAY)
        & np.isin(month, common.PROBE_MONTHS)
        & (elevation >= common.PROBE_MIN_ELEVATION_DEG)
    )
    order = np.lexsort((lead, valid_us))
    seen: set[int] = set()
    bases = []
    for i in order:
        if candidate[i] and int(valid_us[i]) not in seen:
            seen.add(int(valid_us[i]))
            bases.append(int(i))
    clear_all = clear_sky_w_m2(
        cos_zenith=x[:, COS_ZENITH_COL] * std[COS_ZENITH_COL] + mean[COS_ZENITH_COL]
    )
    raw_sw = x[:, SHORTWAVE_COL] * std[SHORTWAVE_COL] + mean[SHORTWAVE_COL]
    index = np.where(clear_all > CLEAR_SKY_FLOOR_W_M2, raw_sw / np.maximum(clear_all, 1.0), np.nan)
    pieces: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "cell", "date", "temp", "solar")}
    date_of_day: dict[int, int] = {}
    cell = 0
    for b in sorted(bases, key=lambda j: int(valid_us[j])):
        bank = x[b, BANK_HOLIDAY_COL] * std[BANK_HOLIDAY_COL] + mean[BANK_HOLIDAY_COL]
        if abs(bank) > 0.5:
            continue
        distance = np.abs(day_of_year - day_of_year[b])
        distance = np.minimum(distance, 366 - distance)
        donors = np.flatnonzero(
            (slot == slot[b])
            & (lead == lead[b])
            & (distance <= common.DONOR_WINDOW_DAYS)
            & (day_us != day_us[b])
            & np.isfinite(index)
        )
        if len(donors) == 0:
            continue
        probe_clear = float(clear_all[b])
        g_in = np.nan_to_num(index[donors] * probe_clear, nan=0.0)
        rows = x[donors].copy()
        rows[:, HELD_COLS] = x[b, HELD_COLS]
        rescaled = (g_in - mean[SHORTWAVE_COL]) / std[SHORTWAVE_COL]
        rows[:, SHORTWAVE_COL] = np.clip(rescaled, -CLIP_SD, CLIP_SD)
        mask_lags(rows)
        azimuth = np.degrees(
            np.arctan2(
                x[b, SIN_AZIMUTH_COL] * std[SIN_AZIMUTH_COL] + mean[SIN_AZIMUTH_COL],
                x[b, COS_AZIMUTH_COL] * std[COS_AZIMUTH_COL] + mean[COS_AZIMUTH_COL],
            )
        )
        n = len(donors)
        s_ac, _ = probe.regressors_at_probe_sun(
            ghi=g_in,
            zenith=np.full(n, 90.0 - float(elevation[b])),
            azimuth=np.full(n, float(azimuth) % 360.0),
            day_of_year=np.full(n, int(day_of_year[b])),
        )
        date_index = date_of_day.setdefault(int(day_us[b]), len(date_of_day))
        pieces["x"].append(rows)
        pieces["cell"].append(np.full(n, cell))
        pieces["date"].append(np.full(n, date_index))
        pieces["temp"].append(x[donors, TEMPERATURE_COL].astype(np.float64))
        pieces["solar"].append(s_ac)
        cell += 1
    if cell == 0:
        return None
    return ProbeRows(
        x=np.concatenate(pieces["x"]),
        cell=np.concatenate(pieces["cell"]),
        date=np.concatenate(pieces["date"]),
        temp=np.concatenate(pieces["temp"]),
        solar=np.concatenate(pieces["solar"]),
    )


def capacity_of(*, rows: ProbeRows, response_mw: np.ndarray) -> float:
    """Return the capacity: minus the within-cell slope of the response on `s_ac`."""
    cells = probe.ProbeCells(
        x=rows.x,
        cell=rows.cell,
        date=rows.date,
        temp=rows.temp,
        solar=rows.solar,
        knee={},
        source_max_time=np.datetime64("NaT", "us"),
    )
    stats = probe.date_statistics(cells=cells, response=response_mw, solar=rows.solar)
    capacity, _ = probe.solve_dates(
        stats=stats, weights=np.ones((1, int(rows.date.max()) + 1), dtype=np.float64)
    )
    return float(capacity[0])


# --- the closure (experiment 740 arm R, CPU) -----------------------------------------------


def prepare() -> None:
    """Copy experiment 750's closure inputs into the probe folder and write the "before" hashes."""
    before = snapshot()
    for name in COPIED_DIRS:
        target = PROBE_ROOT / "arm_R" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(E750_ARM_R / name, target, symlinks=True, dirs_exist_ok=True)
    write_json_atomically(value=before, target=HASHES_BEFORE)
    print(f"prepared {PROBE_ROOT}; hashed {len(before['sha256'])} files", flush=True)


def load_closure(*, months: list[str]) -> ModuleType:
    """Install arm R under the probe root, import experiment 669's closure, and return it.

    The closure's weather-table upload is replaced by a CPU tensor.
    """
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00740_fit as f740  # ty: ignore[unresolved-import]
    import torch  # ty: ignore[unresolved-import]

    if k740.experiment_root().resolve() != PROBE_ROOT.resolve():
        msg = f"E00740_ROOT must be {PROBE_ROOT}, not {k740.experiment_root()}"
        raise IsolationError(msg)
    os.environ["E00669_HIDE"] = "0"
    torch.set_num_threads(common.SURROGATE_THREADS)
    k740.install_arm(arm="R")
    args = argparse.Namespace(command="readout", months=months, seeds=list(SEEDS))
    f669 = f740.load_closure(args=args)
    e = f669.e
    e.W560 = k740.arm_root(arm="R") / "inputs" / "w560"

    def attach_tables(*, standardiser: Any) -> None:
        """Build the expected-input table of the fine-tuning source as a CPU tensor."""
        cols, origin = e.d560.raw_table(source="ft", cache=e.W560 / "expected")
        e.CTX["origin_ft"] = np.asarray(origin)
        e.CTX["table_ft"] = torch.from_numpy(
            e.d560.standardised_table(cols=cols, standardiser=standardiser)
        )

    e.attach_tables = attach_tables
    return f669


def probe_month(*, f669: ModuleType, month: str) -> list[dict[str, object]]:
    """Return one row per series and seed: the lag-masked probe of the month's stored networks."""
    import torch  # ty: ignore[unresolved-import]

    e = f669.e
    clean = e.c.clean_stack()
    mr = e.k.build_month(month=month, clean=clean)
    standardiser = mr.base.standardiser
    table = e.prep.primaries().sort("primary")
    missing = {"primary", "time_series_id", "effective_capacity_mw"} - set(table.columns)
    if missing:
        msg = f"experiment 87's primaries table lacks the columns {sorted(missing)}"
        raise IsolationError(msg)
    ids = table["time_series_id"].to_numpy()
    capacity = table["effective_capacity_mw"].to_numpy().astype(np.float64)
    n_rows = len(mr.x)
    if not (len(mr.lead) == len(mr.valid_us) == len(mr.primary) == n_rows):
        msg = f"{month}: the month's lead, valid time, primary, and input rows differ in length"
        raise IsolationError(msg)
    per_series: dict[int, tuple[int, ProbeRows]] = {}

    def mask_lags(rows: np.ndarray) -> None:
        e.lg.absent(x=rows, cap_steps=e.SPEC.cap_steps)

    for series in common.SERIES:
        position = int(np.flatnonzero(ids == series)[0])
        if abs(capacity[position] - common.EFFECTIVE_CAPACITY_MW[series]) > 1e-3:
            msg = f"series {series}: capacity {capacity[position]} differs from the constant"
            raise IsolationError(msg)
        keep = np.flatnonzero(mr.primary == position)
        built = build_probe_rows(
            x=mr.x[keep],
            valid_us=mr.valid_us[keep],
            lead=mr.lead[keep],
            mean=standardiser.mean,
            std=standardiser.std,
            mask_lags=mask_lags,
        )
        if built is not None:
            per_series[series] = (position, built)
    out: list[dict[str, object]] = []
    for seed in SEEDS:
        model = e.new_model(n_primaries=len(mr.base.target_mean)).to("cpu")
        state = torch.load(E750_MODELS / f"{month}_d0_s{seed}.pt", map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        model.table = e.CTX["table_ft"]
        for series, (position, built) in per_series.items():
            primary = np.full(len(built.x), position, dtype=np.int64)
            response = _mean_mw(
                e=e,
                model=model,
                x=built.x,
                primary=primary,
                target_mean=float(mr.base.target_mean[position]),
                target_std=float(mr.base.target_std[position]),
                capacity_mw=float(capacity[position]),
            )
            out.append(
                {
                    "series": series,
                    "key": month,
                    "seed": seed,
                    "capacity_mw": capacity_of(rows=built, response_mw=response),
                    "n_cells": int(built.cell.max()) + 1,
                    "n_rows": len(built.x),
                    "window_end": month_start_of(month=month),
                    "label": LABEL,
                }
            )
    return out


def _mean_mw(
    *,
    e: ModuleType,
    model: Any,
    x: np.ndarray,
    primary: np.ndarray,
    target_mean: float,
    target_std: float,
    capacity_mw: float,
) -> np.ndarray:
    """Return the network's mixture mean in MW for the rows."""
    import torch  # ty: ignore[unresolved-import]

    parts = []
    with torch.no_grad():
        for a in range(0, len(x), 65_536):
            xb = torch.from_numpy(np.ascontiguousarray(x[a : a + 65_536]))
            pb = torch.from_numpy(primary[a : a + 65_536])
            out = model(xb, pb)
            log_w, mean, _ = e.base.mixture_parts(out=out.double(), components=e.c.COMPONENTS)
            parts.append((log_w.exp() * mean).sum(dim=-1).numpy())
    return (np.concatenate(parts) * target_std + target_mean) * capacity_mw


def run(*, months: list[str]) -> None:
    """Probe the months and write one private parquet per month."""
    f669 = load_closure(months=months)
    for month in months:
        rows = probe_month(f669=f669, month=month)
        target = common.CAPACITY_DIR / f"probe750_{month}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        pl.DataFrame(rows).write_parquet(temporary)
        temporary.replace(target)
        print(f"{month}: {len(rows)} rows -> {target}", flush=True)


def merge() -> None:
    """Check experiment 750's files are unchanged and write `capacity/probe750.parquet`."""
    before = json.loads(HASHES_BEFORE.read_text())
    after = snapshot()
    assert_same_snapshot(before=before, after=after)
    write_json_atomically(value=after, target=HASHES_AFTER)
    files = [common.CAPACITY_DIR / f"probe750_{m}.parquet" for m in refit_months()]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        msg = f"month files missing: {missing}"
        raise IsolationError(msg)
    table = pl.concat([pl.read_parquet(p) for p in files]).sort("series", "key", "seed")
    temporary = OUTPUT.with_suffix(".tmp")
    table.write_parquet(temporary)
    temporary.replace(OUTPUT)
    print(f"wrote {OUTPUT}: {table.height} rows; experiment 750's files unchanged", flush=True)


def main() -> None:
    """Dispatch `prepare`, `run`, or `merge`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "merge", "months"))
    parser.add_argument("--months", nargs="+", default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run(months=args.months or refit_months())
    elif args.command == "merge":
        merge()
    else:
        print(" ".join(refit_months()))


if __name__ == "__main__":
    sys.exit(main())
