# ruff: noqa: D103, E501
"""Experiment 815: score the arms under every masking pattern.

Usage: `python e00815_score.py ARMS_DIR OUT_DIR MONTH [MONTH ...]`. Reads, per arm (C, A, B) and
month, the stored forecasts of seeds 0 to 2: `ARMS_DIR/<arm>/arms/k1_5w_sp1/work/fits/P5/<month>_d0_s<seed>.parquet`
(the arm's own full-weather forecast, 11 levels), its twins `P5-pat_<pattern>` (11 levels) and
`P5-lv13_<pattern>` (13 delivery levels; `lv13_full` is full weather). Writes one long row table
(`rows.parquet`) with, for every arm, pattern, and scored half-hour, the CRPS of the 3-seed mean
forecast, the coverage and tail indicators, and the band width (in points of capacity, after the 1.15
widening about the median), and one such table per seed (`rows_seed.parquet`, CRPS only).
"""

import os
import sys
from pathlib import Path

import e00087_common as common  # ty: ignore[import-not-found]
import e00668_score_lib as lib  # ty: ignore[import-not-found]
import numpy as np
import polars as pl

ARMS = tuple(os.environ.get("E00815_ARMS", "CAB"))
SEEDS = (0, 1, 2)
PATTERNS = ("full", "whole", "cut24", "cut72", "cut120", "cut168", "cut240")
WIDEN = 1.15
KEYS = ["time_series_id", "power_fcst_init_time", "valid_time"]
L11 = list(lib.QCOLS)
L13 = [
    f"q{round(v * 100):02d}"
    for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99)
]
ATOMS = np.asarray(common.ATOM_MASSES, dtype=np.float64)


def folder(*, arms_dir: Path, arm: str, tag: str) -> Path:
    return arms_dir / arm / "arms" / "k1_5w_sp1" / "work" / "fits" / tag


def seed_frames(
    *, arms_dir: Path, arm: str, tag: str, month: str, cols: list[str]
) -> list[pl.DataFrame]:
    out = []
    for seed in SEEDS:
        path = folder(arms_dir=arms_dir, arm=arm, tag=tag) / f"{month}_d0_s{seed}.parquet"
        out.append(pl.read_parquet(path).sort(KEYS).select(*KEYS, *cols))
    for a in out[1:]:
        assert a.select(KEYS).equals(out[0].select(KEYS)), "seeds disagree on the rows"
    return out


def widen(q: np.ndarray, mid: int) -> np.ndarray:
    q = np.sort(q, axis=1)
    med = q[:, mid : mid + 1]
    return med + WIDEN * (q - med)


def crps11(*, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pooled-CRPS row score in points of capacity from the 11 widened levels (experiment 470's weights)."""
    lev = np.asarray(lib.TAUS)[None, :]
    d = y[:, None] - q
    pin = np.maximum(lev * d, (lev - 1.0) * d)
    return 2.0 * (pin * ATOMS[None, :]).sum(axis=1)


def main(arms_dir: Path, out_dir: Path, months: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(
        pl.read_parquet(lib.FOLDER / "series_capacity.parquet")["time_series_id"].to_list()
    )
    cap = (
        pl.read_parquet(lib.FOLDER / "series_capacity.parquet")
        .sort("time_series_id")["capacity"].to_numpy().astype(np.float64)
    )  # fmt: skip
    grid = lib.cleaned_grid(ids=ids)
    rows, rows_seed = [], []
    reference: dict[str, pl.DataFrame] = {}
    for month in months:
        for arm in ARMS:
            for pattern in PATTERNS:
                tag11 = "P5" if pattern == "full" else f"P5-pat_{pattern}"
                tag13 = "P5-lv13_full" if pattern == "full" else f"P5-lv13_{pattern}"
                f11 = seed_frames(arms_dir=arms_dir, arm=arm, tag=tag11, month=month, cols=L11)
                f13 = seed_frames(arms_dir=arms_dir, arm=arm, tag=tag13, month=month, cols=L13)
                keys = f11[0].select(KEYS)
                assert f13[0].select(KEYS).equals(keys), (
                    "the 13-level rows differ from the 11-level rows"
                )
                assert keys.equals(reference.setdefault(month, keys)), (
                    "key sets differ across arms or patterns"
                )
                row = (
                    keys["time_series_id"]
                    .replace_strict({t: i for i, t in enumerate(ids)})
                    .to_numpy()
                )
                vidx = lib.grid_index(times=keys["valid_time"])
                oidx = lib.grid_index(times=keys["power_fcst_init_time"])
                lead_h = (vidx - oidx) / 2.0
                if vidx.max() >= grid.shape[1]:
                    grid = np.pad(
                        grid,
                        ((0, 0), (0, int(vidx.max()) + 1 - grid.shape[1])),
                        constant_values=np.nan,
                    )
                scale = 100.0 / cap[row]
                y = (
                    grid[row, vidx] * scale
                )  # points of capacity; the stored quantiles are fractions of capacity
                q11 = [f.select(L11).to_numpy().astype(np.float64) * 100.0 for f in f11]
                q13 = [f.select(L13).to_numpy().astype(np.float64) * 100.0 for f in f13]
                ens11 = widen(np.mean([np.sort(a, axis=1) for a in q11], axis=0), 5)
                ens13 = widen(np.mean([np.sort(a, axis=1) for a in q13], axis=0), 6)
                ok = np.isfinite(y) & np.isfinite(ens11).all(axis=1)
                base = {
                    "month": month, "row": np.arange(len(y), dtype=np.int32), "arm": arm, "pattern": pattern, "series": row.astype(np.int8),
                    "origin_idx": oidx.astype(np.int32), "lead_h": lead_h.astype(np.float32),
                }  # fmt: skip
                rows.append(
                    pl.DataFrame(
                        {
                            **base,
                            "ok": ok,
                            "crps": crps11(y=y, q=ens11).astype(np.float32),
                            "in90": ((y >= ens13[:, 2]) & (y <= ens13[:, 10])).astype(np.int8),
                            "above99": (y > ens13[:, 12]).astype(np.int8),
                            "below01": (y < ens13[:, 0]).astype(np.int8),
                            "width": (ens13[:, 10] - ens13[:, 2]).astype(np.float32),
                            "err_median": (ens13[:, 6] - y).astype(np.float32),
                            "err_mean": (ens11 @ ATOMS - y).astype(np.float32),
                        }
                    )
                )
                for seed, a in zip(SEEDS, q11, strict=True):
                    rows_seed.append(
                        pl.DataFrame(
                            {
                                **base,
                                "seed": seed,
                                "ok": ok,
                                "crps": crps11(y=y, q=widen(a, 5)).astype(np.float32),
                            }
                        )
                    )
                print(month, arm, pattern, "rows", len(y), "scored", int(ok.sum()), flush=True)
    pl.concat(rows).write_parquet(out_dir / "rows.parquet")
    pl.concat(rows_seed).write_parquet(out_dir / "rows_seed.parquet")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
