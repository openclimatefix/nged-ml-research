"""Experiment 768: find the large GSP steps in the public series and test them for a mirror.

Run with `DATA_PATH_INTERNAL` set and `ml-experiments/00758-...` on `PYTHONPATH` (the detector
functions come from `e00758_core`). Reads `gsp_power.parquet` and experiment 758's
`tier_a_steps.csv`. Writes small tables under the experiment's data folder.
"""

from datetime import date, timedelta
from typing import Final

import e00768_core as core
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT: Final = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
STEPS_758: Final = (
    ML_EXPERIMENTS_DATA_DIR
    / "00758-gsp-level-steps-across-connected-substations-part-1"
    / "tier_a_steps.csv"
)
WINDOW: Final = 28
RADIUS: Final = 3
RATIO_LO: Final = 0.5
RATIO_HI: Final = 1.5
CAPACITY_PERCENTILE: Final = 99.5
LARGE_FRACTION: Final = 0.04
N_NULL: Final = 2000
NULL_EXCLUDE_DAYS: Final = 60
NULL_SEASON_DAYS: Final = 30
SEED: Final = 768
PRIMARY_GROUPS: Final = ("_A", "_B")
WALPOLE: Final = ("WALP_1", "WALP_B")
SERIES_OF_NGED: Final = {27: "WALPOLE", 28: "BICF_1"}


def load_half_hourly() -> tuple[pl.DataFrame, dict[str, str]]:
    """Return the period-end half-hourly power of every series, and each series' GSP group.

    Walpole is the sum of its two Elexon ids (`WALP_1` and `WALP_B`), kept as the series `WALPOLE`.
    The two ids stay in the table as well.

    Returns:
        A frame with `time_series_id` (string), `time`, and `power`, and the group of each series.
    """
    pub = pl.read_parquet(OUT / "gsp_power.parquet")
    group = {r["gsp"]: r["grp"] for r in pub.group_by("gsp").agg(pl.col("grp").first()).to_dicts()}
    walp = (
        pub.filter(pl.col("gsp").is_in(WALPOLE))
        .group_by("time")
        .agg(power=pl.col("mw").sum(), n=pl.len())
        .filter(pl.col("n") == len(WALPOLE))
        .select(time_series_id=pl.lit("WALPOLE"), time="time", power="power")
    )
    group["WALPOLE"] = "_B"
    body = pub.select(time_series_id="gsp", time="time", power="mw")
    full = pl.concat([body, walp]).with_columns(time=pl.col("time") + pl.duration(minutes=30))
    return full, group


def mirror_at(
    *,
    s_all: dict[str, np.ndarray],
    thr: dict[str, float],
    names: list[str],
    day: int,
    sign: float,
    size: float,
) -> tuple[bool, int, int, str, float]:
    """Apply the mirror rule at one day.

    Args:
        s_all: Step statistic of each series.
        thr: Detection threshold of each series.
        names: Candidate series.
        day: Day index.
        sign: +1 or -1, the step's sign.
        size: The step's size in MW (positive).

    Returns:
        (mirrored, number of testable candidates, number of mirrors, best mirror series, its ratio).
    """
    n_test = 0
    n_mirror = 0
    best = ("", 0.0)
    for name in names:
        if thr[name] > RATIO_HI * size:
            continue
        n_test += 1
        v, _ = core.windowed_peak(s=s_all[name], day=day, sign=-sign, radius=RADIUS)
        if np.isfinite(v) and v >= thr[name] and RATIO_LO * size <= v <= RATIO_HI * size:
            n_mirror += 1
            if abs(v / size - 1) < abs(best[1] - 1) or not best[0]:
                best = (name, v / size)
    return n_mirror > 0, n_test, n_mirror, best[0], best[1]


def main() -> None:  # noqa: PLR0915
    """Run the detector, the mirror test, the null, and the classification."""
    rng = np.random.default_rng(SEED)
    full, group = load_half_hourly()
    names = sorted(full["time_series_id"].unique().to_list())
    ids = {n: i for i, n in enumerate(names)}
    levels = core.daily_levels(
        power=full.with_columns(
            time_series_id=pl.col("time_series_id").replace_strict(ids, return_dtype=pl.Int64)
        )
    )
    days = sorted(levels["day"]["day"].unique().to_list())
    day0 = days[0]
    days = [day0 + timedelta(days=i) for i in range((days[-1] - day0).days + 1)]
    mat = {
        k: core.to_matrix(levels=v, series=list(range(len(names))), days=days)
        for k, v in levels.items()
    }
    col = {n: ids[n] for n in names}
    print("days", days[0], days[-1], len(days), "series", len(names), flush=True)

    p995 = {
        r["time_series_id"]: r["p"]
        for r in full.group_by("time_series_id")
        .agg(p=pl.col("power").abs().quantile(CAPACITY_PERCENTILE / 100))
        .to_dicts()
    }
    s_all: dict[str, np.ndarray] = {}
    thr: dict[str, float] = {}
    spread: dict[str, float] = {}
    for n in names:
        s = core.step_statistic(
            level=mat["day"][:, col[n]], window=WINDOW, min_days=WINDOW * 5 // 7
        )
        s_all[n] = s
        if np.isfinite(s).sum() < 365:
            thr[n] = float("inf")
            continue
        spread[n] = core.robust_spread(s=s)
        thr[n] = core.threshold(spread=spread[n], capacity=p995[n])
    primary = [n for n in names if group[n] in PRIMARY_GROUPS and thr[n] < float("inf")]
    allc = [n for n in names if thr[n] < float("inf")]
    primary = [n for n in primary if n not in WALPOLE]
    allc = [n for n in allc if n not in WALPOLE]
    print("candidates", len(primary), len(allc), flush=True)

    steps = pl.read_csv(STEPS_758).filter(pl.col("kind") == "GSP")
    rows = []
    for r in steps.iter_rows(named=True):
        name = "WALPOLE" if r["label"].startswith("Walpole") else "BICF_1"
        d758 = date.fromisoformat(r["day"])
        i758 = (d758 - days[0]).days
        sign = 1.0 if r["size"] > 0 else -1.0
        v, k = core.windowed_peak(s=s_all[name], day=i758, sign=sign, radius=RADIUS)
        size = abs(v) if np.isfinite(v) and v > 0 else float("nan")
        lvl = mat["day"][:, col[name]]
        pers = (
            core.persistence(level=lvl, day=k, window=WINDOW, s_value=sign * size)
            if np.isfinite(size)
            else float("nan")
        )
        night = core.step_statistic(
            level=mat["night"][:, col[name]], window=WINDOW, min_days=WINDOW * 5 // 7
        )[k]
        mid = core.step_statistic(
            level=mat["midday"][:, col[name]], window=WINDOW, min_days=WINDOW * 5 // 7
        )[k]
        row = {
            "series": name,
            "day_758": r["day"],
            "size_758": r["size"],
            "reverted_758": r["reverted"],
            "unverified_758": r["unverified"],
            "day_public": days[k].isoformat() if np.isfinite(v) else "",
            "size_public": sign * size,
            "threshold": thr[name],
            "found_public": bool(
                np.isfinite(size)
                and size >= thr[name]
                and 0.7 * abs(r["size"]) <= size <= 1.3 * abs(r["size"])
            ),
            "persistence": pers,
            "night": night,
            "midday": mid,
        }
        for label, cands in (("primary", primary), ("all", allc)):
            cc = [c for c in cands if c not in (name, *(WALPOLE if name == "WALPOLE" else ()))]
            m, nt, nm, best, ratio = mirror_at(
                s_all=s_all, thr=thr, names=cc, day=k, sign=sign, size=size
            )
            row |= {
                f"mirror_{label}": m,
                f"testable_{label}": nt,
                f"n_mirror_{label}": nm,
                f"best_{label}": best,
                f"ratio_{label}": ratio,
            }
            same = sum(
                1
                for c in cc
                if np.isfinite(core.windowed_peak(s=s_all[c], day=k, sign=sign, radius=RADIUS)[0])
                and core.windowed_peak(s=s_all[c], day=k, sign=sign, radius=RADIUS)[0] >= thr[c]
            )
            row[f"same_sign_{label}"] = same
        # Null: random days in the same season of other years, away from the series' listed steps.
        listed = [
            (date.fromisoformat(x) - days[0]).days
            for x in steps.filter(pl.col("label") == r["label"])["day"].to_list()
        ]
        doy = np.array([d.timetuple().tm_yday for d in days])
        ok = np.isfinite(s_all[name])
        far = np.all(
            np.abs(np.arange(len(days))[:, None] - np.array(listed)[None, :]) > NULL_EXCLUDE_DAYS,
            axis=1,
        )
        dd = np.abs(doy - doy[k])
        season = np.minimum(dd, 365 - dd) <= NULL_SEASON_DAYS
        cand = np.flatnonzero(ok & far & season & (np.abs(np.arange(len(days)) - k) > 180))
        draws = rng.choice(cand, size=N_NULL, replace=True)
        for label, cands in (("primary", primary), ("all", allc)):
            cc = [c for c in cands if c not in (name, *(WALPOLE if name == "WALPOLE" else ()))]
            hits = [
                mirror_at(
                    s_all=s_all,
                    thr=thr,
                    names=cc,
                    day=int(dr),
                    sign=float(rng.choice([-1.0, 1.0])),
                    size=size,
                )[0]
                for dr in draws
            ]
            row[f"null_rate_{label}"] = float(np.mean(hits))
        rows.append(row)
        print(
            row["series"],
            row["day_758"],
            row["size_public"],
            row["mirror_primary"],
            row["null_rate_primary"],
            flush=True,
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    table.write_csv(OUT / "steps_primary.csv")
    print(table)

    # Thresholds and spreads, and every large persistent step detected in the public series.
    pl.DataFrame(
        {
            "series": allc,
            "group": [group[n] for n in allc],
            "spread": [spread[n] for n in allc],
            "threshold": [thr[n] for n in allc],
            "p995": [p995[n] for n in allc],
        }
    ).write_csv(OUT / "thresholds.csv")
    det = []
    for n in allc:
        s = s_all[n]
        ds = core.merge_close(days=core.detect_steps(s=s, thr=thr[n]), s=s)
        for k in ds:
            pers = core.persistence(level=mat["day"][:, col[n]], day=k, window=WINDOW, s_value=s[k])
            det.append(
                {
                    "series": n,
                    "group": group[n],
                    "day": days[k].isoformat(),
                    "day_idx": k,
                    "size": float(s[k]),
                    "pct_p995": float(abs(s[k]) / p995[n]),
                    "persistence": pers,
                    "large": bool(abs(s[k]) >= LARGE_FRACTION * p995[n]),
                }
            )
    pl.DataFrame(det).write_csv(OUT / "steps_detected.csv")
    print("detected", len(det))
    np.savez_compressed(
        OUT / "daily_levels.npz",
        day=mat["day"],
        night=mat["night"],
        midday=mat["midday"],
        names=np.array(names),
        days=np.array([d.isoformat() for d in days]),
    )


if __name__ == "__main__":
    main()
