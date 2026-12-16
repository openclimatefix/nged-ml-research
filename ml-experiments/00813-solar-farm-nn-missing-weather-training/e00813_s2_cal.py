# ruff: noqa: E402
r"""Stage 2 of experiment 813 (EXPLORATORY): calibrate arm A's masked-weather forecasts.

Experiment 807's calibrator (V-clean: the pinball loss, exact-zero daylight rows removed from the
training and stopping rows) is trained on arm A's out-of-fold forecasts of earlier refit months and
applied to the fold's own month, once for each of the five weather configurations that stage 1
stored (`full`, `whole`, `members25`, `members10`, `members2`). Its 21 inputs are experiment 807's
(arm A's 13 quantiles as the median fraction and 12 offsets, the four member standard deviations,
the lead, the sun elevation, and two day-of-year terms) plus `w_missing` and `member_share`, the two
indicators that arm A itself reads. On a row whose whole run is missing, the four member standard
deviations take their training mean. Every training and stopping row appears twice: once with full
weather and once as its masked copy, the pattern being drawn per run as in arm A's own training.

A fold's training pool holds the rows of refit months before the fold's month whose valid time is
before the fold's refit minus one day; the last 61 days of the pool stop the fit (experiment 807's
rule). Each calibrator seed is one job; `--combine` averages a fold's seeds.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, 807, and this one> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \
        taskset -c 8-13 .venv/bin/python e00813_s2_cal.py --worker 0 --workers 6 [--folds ...]
    ... e00813_s2_cal.py --combine [--folds ...]
"""

import argparse
import json
import os
import resource
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00795_common as p795
import e00807_calibrator as cal
import e00813_common as paths
import e00813_masks as masks
import e00813_score as s1
import numpy as np
import polars as pl
import torch

torch.set_num_threads(1)

STAGE2_DIR: Final[Path] = paths.DATA_DIR / "stage2"
CAL_DIR: Final[Path] = STAGE2_DIR / "cal"
CAL_LOSS_DIR: Final[Path] = STAGE2_DIR / "cal_losses"
CAL_MODEL_DIR: Final[Path] = STAGE2_DIR / "cal_models"
QUANTILES: Final[tuple[str, ...]] = s1.LEVEL_NAMES
N_QUANTILES: Final[int] = len(QUANTILES)
MEDIAN: Final[int] = s1.I50
CLIP: Final[float] = paths.QUANTILE_CAP
CAL_SEED_BASE: Final[int] = 8070
"""Experiment 807's calibrator seed base: seed index i trains with `CAL_SEED_BASE + i`."""
MASK_SEED_BASE: Final[int] = 8130
"""The training-mask seed of calibrator seed index i is `MASK_SEED_BASE + i`."""
CONTROL_CONFIG: Final[str] = "C_full"
"""The name of the December control C's calibrated forecast in a calibrated table."""
N_CAL_SEEDS: Final[int] = 2 if paths.SMOKE else 5
STOP_WINDOW_DAYS: Final[int] = 61
REFIT_GAP_DAYS: Final[int] = 1
MAX_LEAD_HOURS: Final[float] = 348.0
V_CLEAN_MIN_ELEVATION_DEG: Final[float] = 5.0
SPREADS: Final[tuple[str, ...]] = ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")
ALL_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2024 + (9 + k) // 12, (9 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(26)
)
"""The 26 refit months 2024-10 to 2026-11 whose arm A forecasts can enter a calibrator's pool."""
FOLD_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(d.year, d.month, 1, tzinfo=UTC) for d in p795.ORIGIN_MONTHS
)
"""The 15 scored folds, 2025-09 to 2026-11 (2026-11 is the confirmatory month)."""
DECEMBER_REFIT: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
DECEMBER_SEEDS: Final[tuple[int, ...]] = tuple(range(310, 320))
"""The ten A2 seeds of the December refit (experiment 812's release seeds)."""
INPUT_NAMES: Final[tuple[str, ...]] = (
    "q50_frac",
    *(f"off_{q}" for q in QUANTILES if q != "q50"),
    *SPREADS,
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
    "w_missing",
    "member_share",
)
N_INPUTS: Final[int] = len(INPUT_NAMES)
assert N_INPUTS == 23
SPREAD_SLICE: Final[slice] = slice(INPUT_NAMES.index("ghi_sd"), INPUT_NAMES.index("pl_sd") + 1)
FLAG_COLUMNS: Final[tuple[int, int]] = (N_INPUTS - 2, N_INPUTS - 1)


@dataclass(frozen=True)
class Rows:
    """The rows of one or more refit months, with arm A's five-seed forecasts of each configuration.

    Attributes:
        refit: The first refit of the rows.
        keys: The key columns, or None for a stacked pool (the keys are not needed to train).
        time: The valid time of each row.
        run_day: The run's day number.
        farm: The farm index.
        lead: The lead in hours.
        y: The observed power as a fraction of `new_mw` (NaN if not observed).
        elevation: The sun elevation in degrees.
        spreads: The four member standard deviations, rows by 4.
        configs: Each configuration's sorted, capped 13 quantiles as fractions of `new_mw`.
    """

    refit: datetime
    keys: pl.DataFrame | None
    time: np.ndarray
    run_day: np.ndarray
    farm: np.ndarray
    lead: np.ndarray
    y: np.ndarray
    elevation: np.ndarray
    spreads: np.ndarray
    configs: dict[str, np.ndarray]

    @property
    def n(self) -> int:
        """Return the number of rows."""
        return len(self.y)

    def subset(self, mask: np.ndarray) -> Rows:
        """Return the rows where `mask` is true (the keys are dropped)."""
        return Rows(
            refit=self.refit,
            keys=None,
            time=self.time[mask],
            run_day=self.run_day[mask],
            farm=self.farm[mask],
            lead=self.lead[mask],
            y=self.y[mask],
            elevation=self.elevation[mask],
            spreads=self.spreads[mask],
            configs={k: v[mask] for k, v in self.configs.items()},
        )


def concat_rows(*, parts: list[Rows]) -> Rows:
    """Return the parts stacked in order, without keys."""
    first = parts[0]
    return Rows(
        refit=first.refit,
        keys=None,
        time=np.concatenate([p.time for p in parts]),
        run_day=np.concatenate([p.run_day for p in parts]),
        farm=np.concatenate([p.farm for p in parts]),
        lead=np.concatenate([p.lead for p in parts]),
        y=np.concatenate([p.y for p in parts]),
        elevation=np.concatenate([p.elevation for p in parts]),
        spreads=np.concatenate([p.spreads for p in parts]),
        configs={k: np.concatenate([p.configs[k] for p in parts]) for k in first.configs},
    )


def fit_table_path(*, refit: datetime, seed: int, arm: str = "A") -> Path:
    """Return an arm's fit table of one refit and seed (arm A unless `arm` says otherwise)."""
    return paths.FIT_DIR / f"arm={arm}" / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"


def side_table(*, folders: list[Path], sites: list[str], first_init: datetime) -> pl.DataFrame:
    """Return the sun elevation and the four member standard deviations of every run and half-hour.

    Args:
        folders: The folders of one input table per farm, stacked in order (a run in several
            folders must not repeat).
        sites: The farm identifiers.
        first_init: The first run kept.

    Returns:
        One row per farm, run, and half-hour.

    Raises:
        ValueError: If a key repeats.
    """
    columns = ["series", "init_time", "time", "elevation_deg", *SPREADS]
    pieces = [
        pl.read_parquet(folder / f"{site}.parquet", columns=columns).filter(
            pl.col("init_time") >= first_init
        )
        for site in sites
        for folder in folders
    ]
    table = pl.concat(pieces)
    if table.select(pl.struct("series", "init_time", "time").is_duplicated().any()).item():
        msg = "a (series, init_time, time) key repeats across the side tables"
        raise ValueError(msg)
    return table


def load_rows(
    *,
    refit: datetime,
    seeds: tuple[int, ...],
    side: pl.DataFrame,
    farm_names: list[str],
    arm: str = "A",
    configs: tuple[str, ...] = paths.CONFIGS,
) -> Rows:
    """Read an arm's fits of one refit and join the elevation and the standard deviations.

    Args:
        refit: The first day of the refit month.
        seeds: The A2 seeds whose sorted quantiles are averaged.
        side: The output of `side_table`.
        farm_names: The sorted farm identifiers, which index the farms.
        arm: The arm whose fits are read (A, or C for the December control).
        configs: The configurations to read (control C stores `full` among others).

    Returns:
        The rows in the fit table's order.

    Raises:
        FileNotFoundError: If a fit is missing.
        ValueError: If a row lacks the elevation or a standard deviation.
    """
    files = [fit_table_path(refit=refit, seed=s, arm=arm) for s in seeds]
    missing = [f for f in files if not f.exists()]
    if missing:
        msg = f"arm {arm} fits missing for refit {refit:%Y-%m-%d}: {missing[:2]}"
        raise FileNotFoundError(msg)
    tables = [pl.read_parquet(f) for f in files]
    base = tables[0].select("series", "time_series_id", "init_time", "time", "lead_hours", "y")
    for t in tables[1:]:
        if not t.select("series", "init_time", "time").equals(
            base.select("series", "init_time", "time")
        ):
            msg = f"refit {refit:%Y-%m}: seeds cover different row keys"
            raise ValueError(msg)
    joined = base.join(
        side, on=["series", "init_time", "time"], how="left", validate="1:1", maintain_order="left"
    )
    spreads = joined.select(SPREADS).to_numpy().astype(np.float64)
    elevation = joined["elevation_deg"].to_numpy().astype(np.float64)
    if not (np.isfinite(spreads).all() and np.isfinite(elevation).all()):
        msg = f"refit {refit:%Y-%m}: a row has no elevation or standard deviation"
        raise ValueError(msg)
    series = base["series"].to_numpy()
    return Rows(
        refit=refit,
        keys=base.select("series", "time_series_id", "init_time", "time"),
        time=base["time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]"),
        run_day=masks.day_number(init_time=base["init_time"].dt.replace_time_zone(None).to_numpy()),
        farm=np.searchsorted(np.asarray(farm_names), series),
        lead=base["lead_hours"].to_numpy().astype(np.float64),
        y=base["y"].to_numpy().astype(np.float64),
        elevation=elevation,
        spreads=spreads,
        configs={c: s1.seed_mean(tables=tables, config=c) for c in configs},
    )


def day_of_year(*, time: np.ndarray) -> np.ndarray:
    """Return the ordinal day of the year (1 to 366) of each datetime64 value."""
    t = time.astype("datetime64[D]")
    return (t - t.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1


def features(
    *,
    q: np.ndarray,
    lead: np.ndarray,
    elevation: np.ndarray,
    spreads: np.ndarray,
    time: np.ndarray,
    w_missing: np.ndarray,
    share: np.ndarray,
) -> np.ndarray:
    """Return the 23 calibrator inputs (`INPUT_NAMES`) of rows with forecast quantiles `q`."""
    doy = day_of_year(time=time).astype(np.float64) * (2.0 * np.pi / 366.0)
    offsets = np.delete(q, MEDIAN, axis=1) - q[:, MEDIAN : MEDIAN + 1]
    return np.column_stack(
        [
            q[:, MEDIAN],
            offsets,
            spreads,
            lead / MAX_LEAD_HOURS,
            elevation,
            np.sin(doy),
            np.cos(doy),
            w_missing.astype(np.float64),
            share,
        ]
    )


def config_of_mask(*, mask: masks.Mask) -> np.ndarray:
    """Return the stored configuration that reproduces each row's training mask."""
    names = np.full(len(mask.w_missing), "full", dtype=object)
    for k in paths.MEMBER_COUNTS:
        names[mask.members == k] = f"members{k}"
    names[mask.w_missing] = "whole"
    return names


def design_rows(
    *, rows: Rows, names: np.ndarray, spread_mean: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the inputs, quantiles, target, and clip of rows read under per-row configurations.

    A row read as `whole` has `w_missing` 1 and `member_share` 0, and its four standard deviations
    take `spread_mean`. A row read as `members<k>` has `w_missing` 0 and `member_share` 1 - k/51 and
    keeps its stored standard deviations. A `full` row keeps its own.

    Args:
        rows: The rows.
        names: The configuration each row is read under.
        spread_mean: The (4,) training mean of the standard deviations.

    Returns:
        The (rows, 23) inputs, the (rows, 13) quantiles, the target, and the upper clip.
    """
    q = np.zeros((rows.n, N_QUANTILES))
    for config in np.unique(names):
        sel = names == config
        q[sel] = rows.configs[str(config)][sel]
    whole = names == "whole"
    share = np.zeros(rows.n)
    for k in paths.MEMBER_COUNTS:
        share[names == f"members{k}"] = 1.0 - k / paths.N_MEMBERS
    spreads = np.where(whole[:, None], spread_mean[None, :], rows.spreads)
    x = features(
        q=q,
        lead=rows.lead,
        elevation=rows.elevation,
        spreads=spreads,
        time=rows.time,
        w_missing=whole,
        share=share,
    )
    return x, q, rows.y, np.full(rows.n, CLIP)


def training_design(
    *, rows: Rows, spread_mean: np.ndarray, mask_seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the design of every row twice: with full weather and as its masked copy."""
    mask = masks.training_mask(
        run_day=rows.run_day, farm=rows.farm, lead_hours=rows.lead, seed=mask_seed
    )
    x0, b0, y0, h0 = design_rows(
        rows=rows, names=np.full(rows.n, "full", dtype=object), spread_mean=spread_mean
    )
    x1, b1, y1, h1 = design_rows(
        rows=rows, names=config_of_mask(mask=mask), spread_mean=spread_mean
    )
    return (
        np.concatenate([x0, x1]),
        np.concatenate([b0, b1]),
        np.concatenate([y0, y1]),
        np.concatenate([h0, h1]),
    )


def split_fold(*, months: list[Rows], fold: datetime) -> tuple[Rows, Rows]:
    """Return a fold's training rows and stopping rows from the pool of earlier months.

    The pool holds observed rows of refit months before `fold` whose valid time is before the fold
    minus one day, with the lead below 348 hours. The last 61 days of the pool stop the fit.
    Exact-zero daylight rows (sun at least 5 degrees up) leave both (V-clean).

    Args:
        months: The rows of each refit month.
        fold: The fold's refit.

    Returns:
        The training rows and the stopping rows.

    Raises:
        ValueError: If the pool is empty.
    """
    last_valid = np.datetime64((fold - timedelta(days=REFIT_GAP_DAYS)).replace(tzinfo=None), "us")
    stop_start = last_valid - np.timedelta64(STOP_WINDOW_DAYS, "D")
    pool_parts = []
    for m in months:
        if m.refit >= fold:
            continue
        keep = (
            np.isfinite(m.y)
            & (m.time < last_valid)
            & (m.lead < MAX_LEAD_HOURS)
            & ~((m.y == 0.0) & (m.elevation >= V_CLEAN_MIN_ELEVATION_DEG))
        )
        pool_parts.append(m.subset(keep))
    if not pool_parts or sum(p.n for p in pool_parts) == 0:
        msg = f"fold {fold:%Y-%m-%d}: the pool is empty"
        raise ValueError(msg)
    pool = concat_rows(parts=pool_parts)
    return pool.subset(pool.time < stop_start), pool.subset(pool.time >= stop_start)


def fit_one(
    *,
    months: list[Rows],
    test: Rows,
    fold: datetime,
    index: int,
    epochs: int,
    control: Rows | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, object], cal.Fitted]:
    """Fit calibrator seed `index` for a fold and predict the test rows under every configuration.

    Args:
        months: The pool's refit months.
        test: The fold's own rows.
        fold: The fold's refit.
        index: The calibrator seed index.
        epochs: The most epochs to train.
        control: The December control C's rows (its `full` configuration), or None. The calibrator
            reads them with `w_missing` 0 and `member_share` 0, as it reads any full-weather row.

    Returns:
        The calibrated quantiles of each configuration (fractions of `new_mw`, clipped; plus
        `C_full` when `control` is given), the loss history, and the fitted calibrator.
    """
    train, stop = split_fold(months=months, fold=fold)
    spread_mean = train.spreads.mean(axis=0)
    mask_seed = MASK_SEED_BASE + index
    x_tr, b_tr, y_tr, h_tr = training_design(
        rows=train, spread_mean=spread_mean, mask_seed=mask_seed
    )
    x_st, b_st, y_st, h_st = training_design(
        rows=stop, spread_mean=spread_mean, mask_seed=mask_seed
    )
    fitted = cal.fit(
        x_train=x_tr,
        base_train=b_tr,
        y_train=y_tr,
        hi_train=h_tr,
        x_stop=x_st,
        base_stop=b_st,
        y_stop=y_st,
        hi_stop=h_st,
        train_spec=cal.FORM_TRAIN["F0"],
        stop_spec=cal.FORM_STOP["F0"],
        seed=CAL_SEED_BASE + index,
        input_spec=cal.InputSpec(flag=FLAG_COLUMNS),
        max_epochs=epochs,
    )
    out: dict[str, np.ndarray] = {}
    crossing: dict[str, float] = {}
    for config in paths.CONFIGS:
        names = np.full(test.n, config, dtype=object)
        x, b, _, h = design_rows(rows=test, names=names, spread_mean=spread_mean)
        quantiles, cross, _ = cal.predict(fitted=fitted, x=x, base=b, hi=h)
        out[config] = quantiles
        crossing[config] = cross
    if control is not None:
        x, b, _, h = design_rows(
            rows=control, names=np.full(control.n, "full", dtype=object), spread_mean=spread_mean
        )
        quantiles, cross, _ = cal.predict(fitted=fitted, x=x, base=b, hi=h)
        out[CONTROL_CONFIG] = quantiles
        crossing[CONTROL_CONFIG] = cross
    history = {
        **fitted.history,
        "fold": f"{fold:%Y-%m-%d}",
        "seed_index": index,
        "mask_seed": mask_seed,
        "train_rows_each": int(train.n),
        "stop_rows_each": int(stop.n),
        "spread_mean": spread_mean.tolist(),
        "crossing_share": crossing,
        "input_names": list(INPUT_NAMES),
    }
    return out, history, fitted


def seed_path(*, fold: datetime, index: int) -> Path:
    """Return one calibrator seed's table of one fold."""
    return CAL_DIR / f"refit={fold:%Y-%m-%d}_seed={index}.parquet"


def fold_path(*, fold: datetime) -> Path:
    """Return the seed-averaged calibrated table of one fold."""
    return CAL_DIR / f"refit={fold:%Y-%m-%d}.parquet"


def table_of(*, keys: pl.DataFrame, configs: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return the keys with one column per configuration and level, `cal_<config>_<level>`."""
    return keys.with_columns(
        [
            pl.Series(f"cal_{config}_{name}", values[:, i])
            for config, values in configs.items()
            for i, name in enumerate(QUANTILES)
        ]
    )


def write_new(*, table: pl.DataFrame, path: Path) -> None:
    """Write a table through a temporary file; refuse to overwrite."""
    if path.exists():
        msg = f"{path} exists; a stage 2 table is never overwritten"
        raise FileExistsError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.write_parquet(tmp)
    tmp.rename(path)


def combine(*, fold: datetime, keys: pl.DataFrame, n_seeds: int) -> None:
    """Average a fold's calibrator seeds (sorted, capped) and write the fold table.

    Args:
        fold: The fold's refit.
        keys: The row keys that every seed table must cover.
        n_seeds: The number of calibrator seeds to average.

    Raises:
        ValueError: If a seed table's keys differ from `keys`.
    """
    tables = [pl.read_parquet(seed_path(fold=fold, index=i)) for i in range(n_seeds)]
    for i, t in enumerate(tables):
        if not t.select("series", "init_time", "time").equals(
            keys.select("series", "init_time", "time")
        ):
            msg = f"fold {fold:%Y-%m-%d}: calibrator seed {i} covers different row keys"
            raise ValueError(msg)
    configs = {}
    names = [
        *paths.CONFIGS,
        *([CONTROL_CONFIG] if f"cal_{CONTROL_CONFIG}_q01" in tables[0].columns else []),
    ]
    for config in names:
        cols = [f"cal_{config}_{q}" for q in QUANTILES]
        cube = np.stack([np.sort(t.select(cols).to_numpy(), axis=1) for t in tables])
        configs[config] = np.sort(np.minimum(cube.mean(axis=0), CLIP), axis=1)
    write_new(table=table_of(keys=keys, configs=configs), path=fold_path(fold=fold))


def parse_args() -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=cal.MAX_EPOCHS)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--december", action="store_true", help="the fold of 2026-12-01")
    return parser.parse_args()


def load_pool(*, farm_names: list[str], december: bool) -> tuple[list[Rows], pl.DataFrame]:
    """Return every available refit month's rows (2024-10 to 2026-11) and the side table.

    For the December fold the side table also holds the runs of experiment 808's extended tables
    and experiment 812's December tables from 2026-11-27, which the December fits forecast.
    """
    import e00812_common as c812

    side = side_table(folders=[p795.ENS_INPUT_DIR], sites=farm_names, first_init=ALL_REFITS[0])
    if december:
        late = side_table(
            folders=[c812.EXPERIMENT_DIRS[808] / "ens_extended", c812.DECEMBER_DIR],
            sites=farm_names,
            first_init=datetime(2026, 11, 27, tzinfo=UTC),
        )
        side = pl.concat([late, side]).unique(
            subset=["series", "init_time", "time"], keep="first", maintain_order=True
        )
    months = [
        load_rows(refit=r, seeds=paths.SEEDS, side=side, farm_names=farm_names)
        for r in ALL_REFITS
        if all(fit_table_path(refit=r, seed=s).exists() for s in paths.SEEDS)
    ]
    if not paths.SMOKE and len(months) != len(ALL_REFITS):
        msg = f"arm A fits exist for {len(months)} of the {len(ALL_REFITS)} refit months"
        raise FileNotFoundError(msg)
    return months, side


def control_rows(
    *, fold: datetime, test: Rows, side: pl.DataFrame, farm_names: list[str]
) -> Rows | None:
    """Return control C's December rows, or None for any other fold.

    Args:
        fold: The fold's refit.
        test: Arm A's rows of the fold.
        side: The side table of member standard deviations.
        farm_names: The farm identifiers.

    Returns:
        Control C's rows in the December fold, and None for any other fold.

    Raises:
        ValueError: If control C's rows differ from arm A's in the December fold.
    """
    if fold != DECEMBER_REFIT:
        return None
    control = load_rows(
        refit=fold,
        seeds=DECEMBER_SEEDS,
        side=side,
        farm_names=farm_names,
        arm="C",
        configs=("full",),
    )
    if control.keys is None or test.keys is None:
        msg = "the December rows carry no keys"
        raise ValueError(msg)
    same = control.keys.select("series", "init_time", "time").equals(
        test.keys.select("series", "init_time", "time")
    )
    if not same:
        msg = "control C's December rows differ from arm A's"
        raise ValueError(msg)
    return control


def main() -> None:
    """Fit or combine the calibrator seeds of every assigned fold."""
    from studies.pv_dataset import pv_sites

    args = parse_args()
    farm_names = sorted(pv_sites()["site"].to_list())
    if args.december:
        folds = [DECEMBER_REFIT]
    elif args.folds:
        folds = [datetime.fromisoformat(f).replace(tzinfo=UTC) for f in args.folds]
    else:
        folds = list(FOLD_REFITS)
    months, side = load_pool(farm_names=farm_names, december=args.december)

    def test_rows(fold: datetime) -> Rows:
        if fold == DECEMBER_REFIT:
            return load_rows(refit=fold, seeds=DECEMBER_SEEDS, side=side, farm_names=farm_names)
        return next(m for m in months if m.refit == fold)

    if args.combine:
        for fold in sorted(folds):
            if fold_path(fold=fold).exists():
                continue
            keys = test_rows(fold).keys
            if keys is None:
                msg = "the test rows carry no keys"
                raise ValueError(msg)
            combine(fold=fold, keys=keys, n_seeds=N_CAL_SEEDS)
            print(f"combined fold {fold:%Y-%m-%d}", flush=True)
        return
    jobs = [(f, i) for f in sorted(folds) for i in range(N_CAL_SEEDS)]
    for fold, index in jobs[args.worker :: args.workers]:
        path = seed_path(fold=fold, index=index)
        if path.exists():
            continue
        started = time.time()
        test = test_rows(fold)
        if test.keys is None:
            msg = "the test rows carry no keys"
            raise ValueError(msg)
        control = control_rows(fold=fold, test=test, side=side, farm_names=farm_names)
        out, history, fitted = fit_one(
            months=months, test=test, fold=fold, index=index, epochs=args.epochs, control=control
        )
        history["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        write_new(table=table_of(keys=test.keys, configs=out), path=path)
        CAL_LOSS_DIR.mkdir(parents=True, exist_ok=True)
        (CAL_LOSS_DIR / f"refit={fold:%Y-%m-%d}_seed={index}.json").write_text(
            json.dumps(history, default=float)
        )
        CAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state": fitted.model.state_dict(), "mean": fitted.mean, "std": fitted.std},
            CAL_MODEL_DIR / f"refit={fold:%Y-%m-%d}_seed={index}.pt",
        )
        paths.log_time(
            job=f"calibrator {fold:%Y-%m-%d} seed {index}",
            device="CPU",
            start=started,
            end=time.time(),
        )
        print(
            f"fold {fold:%Y-%m-%d} seed {index}: {time.time() - started:.0f} s, "
            f"peak {history['peak_rss_mb']:.0f} MB",
            flush=True,
        )


if __name__ == "__main__":
    paths.guarded_main(main)
