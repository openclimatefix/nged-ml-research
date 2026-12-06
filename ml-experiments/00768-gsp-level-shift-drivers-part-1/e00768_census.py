"""Experiment 768: how often a large persistent step at an East Midlands or Eastern GSP is mirrored.

Run after `e00768_steps.py`, with `DATA_PATH_INTERNAL` set and `ml-experiments/00758-...` on
`PYTHONPATH`. Also writes the region adjacency from NESO's GSP regions, which experiment 749
downloaded. Writes `census.csv`, `adjacency.csv`, and `region_codes.csv`.
"""

import json
from datetime import date, timedelta
from typing import Final

import e00768_core as core
import e00768_steps as st
import numpy as np
import polars as pl
from scipy.spatial import KDTree
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT: Final = st.OUT
REGIONS: Final = (
    ML_EXPERIMENTS_DATA_DIR
    / "00749-gsp-weather-over-the-served-area"
    / "neso"
    / "unzipped"
    / "Proj_27700"
    / "GSP_regions_27700_20260209.geojson"
)
ADJACENT_M: Final = 1000.0
N_NULL_CENSUS: Final = 300


def region_points() -> dict[str, np.ndarray]:
    """Return the outline vertices (metres, British National Grid) of each region code."""
    pts: dict[str, list[np.ndarray]] = {}
    for f in json.loads(REGIONS.read_text())["features"]:
        code = f["properties"]["GSPs"]
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            for ring in poly:
                pts.setdefault(code, []).append(np.asarray(ring, dtype=float)[:, :2])
    return {k: np.vstack(v) for k, v in pts.items()}


def adjacency(*, targets: list[str]) -> pl.DataFrame:
    """Return, for each target region, the regions whose outline lies within `ADJACENT_M`."""
    pts = region_points()
    rows = []
    for t in targets:
        if t not in pts:
            continue
        tree = KDTree(pts[t])
        for code, p in pts.items():
            if code == t:
                continue
            d = float(tree.query(p, k=1)[0].min())
            if d <= ADJACENT_M:
                rows.append({"target": t, "neighbour": code, "gap_m": d})
    return pl.DataFrame(
        rows, schema={"target": pl.String, "neighbour": pl.String, "gap_m": pl.Float64}
    )


def main() -> None:  # noqa: PLR0915
    """Run the census and the adjacency table."""
    rng = np.random.default_rng(st.SEED + 1)
    full, group = st.load_half_hourly()
    names = sorted(full["time_series_id"].unique().to_list())
    ids = {n: i for i, n in enumerate(names)}
    levels = core.daily_levels(
        power=full.with_columns(
            time_series_id=pl.col("time_series_id").replace_strict(ids, return_dtype=pl.Int64)
        )
    )
    days0 = sorted(levels["day"]["day"].unique().to_list())
    n_days = (days0[-1] - days0[0]).days + 1
    days = [days0[0] + timedelta(days=i) for i in range(n_days)]
    day_mat = core.to_matrix(levels=levels["day"], series=list(range(len(names))), days=days)
    p995 = {
        r["time_series_id"]: r["p"]
        for r in full.group_by("time_series_id")
        .agg(p=pl.col("power").abs().quantile(st.CAPACITY_PERCENTILE / 100))
        .to_dicts()
    }
    s_all, thr = {}, {}
    for n in names:
        s = core.step_statistic(level=day_mat[:, ids[n]], window=st.WINDOW, min_days=20)
        s_all[n] = s
        thr[n] = (
            core.threshold(spread=core.robust_spread(s=s), capacity=p995[n])
            if np.isfinite(s).sum() >= 365
            else float("inf")
        )
    primary = [
        n
        for n in names
        if group[n] in st.PRIMARY_GROUPS and thr[n] < float("inf") and n not in st.WALPOLE
    ]
    doy = np.array([d.timetuple().tm_yday for d in days])
    rows = []
    for n in primary:
        s = s_all[n]
        listed = core.merge_close(days=core.detect_steps(s=s, thr=thr[n]), s=s)
        for k in listed:
            lvl = day_mat[:, ids[n]]
            pers = core.persistence(level=lvl, day=k, window=st.WINDOW, s_value=s[k])
            large = abs(s[k]) >= st.LARGE_FRACTION * p995[n]
            if not (large and np.isfinite(pers) and pers >= 0.5):
                continue
            cands = [c for c in primary if c != n]
            sign = float(np.sign(s[k]))
            m, nt, nm, best, ratio = st.mirror_at(
                s_all=s_all, thr=thr, names=cands, day=k, sign=sign, size=abs(s[k])
            )
            far = np.all(
                np.abs(np.arange(len(days))[:, None] - np.array(listed)[None, :]) > 60, axis=1
            )
            dd = np.abs(doy - doy[k])
            ok = (
                np.isfinite(s)
                & far
                & (np.minimum(dd, 365 - dd) <= 30)
                & (np.abs(np.arange(len(days)) - k) > 180)
            )
            pool = np.flatnonzero(ok)
            draws = rng.choice(pool, size=N_NULL_CENSUS) if len(pool) else []
            null = (
                float(
                    np.mean(
                        [
                            st.mirror_at(
                                s_all=s_all,
                                thr=thr,
                                names=cands,
                                day=int(dr),
                                sign=float(rng.choice([-1.0, 1.0])),
                                size=abs(s[k]),
                            )[0]
                            for dr in draws
                        ]
                    )
                )
                if len(draws)
                else float("nan")
            )
            rows.append(
                {
                    "series": n,
                    "day": days[k].isoformat(),
                    "size": float(s[k]),
                    "testable": nt,
                    "mirrored": m,
                    "n_mirror": nm,
                    "best": best,
                    "ratio": ratio,
                    "null_rate": null,
                }
            )
    census = pl.DataFrame(rows, infer_schema_length=None)
    # A mirrored pair is found from both sides: count each pair of steps within 3 days once.
    mirrored = census.filter(pl.col("mirrored"))
    seen: set[tuple[str, str, int]] = set()
    dup = 0
    for r in mirrored.sort("day").iter_rows(named=True):
        k = (date.fromisoformat(r["day"]) - date(2018, 1, 1)).days
        a, b = sorted((r["series"], r["best"]))
        if any((a, b, k + d) in seen for d in range(-st.RADIUS, st.RADIUS + 1)):
            dup += 1
        seen.add((a, b, k))
    census = census.with_columns(pair_duplicate=pl.Series([False] * census.height))
    census.write_csv(OUT / "census.csv")
    n_steps = census.height - dup
    n_mirrored = mirrored.height - dup
    print(f"{census.height} steps; {mirrored.height} mirrored; {dup} second sides of a pair")
    print(f"unique steps {n_steps}; mirrored pairs counted once {n_mirrored}")
    print("mean null rate", census["null_rate"].mean())
    pl.DataFrame(
        {
            "n_steps": [n_steps],
            "n_mirrored": [n_mirrored],
            "null_rate": [census["null_rate"].mean()],
        }
    ).write_csv(OUT / "census_summary.csv")
    targets = ["WALP_1", "WALP_B", "BICF_1", "ELST_1", "CLT03", "WILL_1"]
    adj = adjacency(targets=targets)
    adj.write_csv(OUT / "adjacency.csv")
    print(adj)
    pts = region_points()
    pl.DataFrame({"code": sorted(pts)}).write_csv(OUT / "region_codes.csv")
    print({t: (t in pts) for t in targets})


if __name__ == "__main__":
    main()
