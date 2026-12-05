"""Experiment 758, step 1: load the levels, detect the GSP steps, and write the match tables.

Run with `DATA_PATH_INTERNAL` set. Writes small tables under
`data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/`.
"""

import e00758_core as core
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

OUT = ML_EXPERIMENTS_DATA_DIR / "00758-gsp-level-steps-across-connected-substations-part-1"
NULL_DATES = 500
NULL_SEED = 758


def main() -> None:
    """Detect GSP steps and tabulate co-movement and the random-date null."""
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pl.read_parquet(REPO_DATA_DIR / "NGED" / "metadata.parquet")
    hier = pl.read_csv(
        REPO_DATA_DIR / "NGED" / "substation_hierarchy_2026-10-15" / "Substations.csv"
    )
    cap = pl.read_delta(str(REPO_DATA_DIR / "effective_capacity")).sort("time").unique(
        "time_series_id", keep="last"
    )
    capacity = dict(zip(cap["time_series_id"], cap["effective_capacity_mw"], strict=True))
    nodes = core.build_nodes(metadata=meta, hierarchy=hier)
    gens = core.generator_series(metadata=meta, hierarchy=hier)
    ids = sorted({s for n in nodes for s in n.series} | {g for v in gens.values() for g in v})
    power = scan_power().filter(pl.col("time_series_id").is_in(ids)).collect()
    day_l, night_l = core.daily_levels(power=power)
    days = sorted(day_l["day"].unique().to_list())
    print("days", days[0], days[-1], len(days))
    sums: dict[str, tuple[int, ...]] = {}
    series_all = ids
    mat = {
        "day": core.to_matrix(levels=day_l, series=series_all, days=days),
        "night": core.to_matrix(levels=night_l, series=series_all, days=days),
    }
    col = {s: j for j, s in enumerate(series_all)}

    def node_level(kind: str, ss: tuple[int, ...]) -> np.ndarray:
        m = mat[kind][:, [col[s] for s in ss]]
        out = m.sum(axis=1)
        out[~np.isfinite(m).all(axis=1)] = np.nan
        return out

    # Step statistic per node, day and night.
    stat = {}
    for n in nodes:
        for kind in ("day", "night"):
            stat[(n.label, kind)] = core.step_statistic(level=node_level(kind, n.series))
    gen_stat = {}
    for g, ss in gens.items():
        for kind in ("day", "night"):
            m = np.nansum([node_level(kind, (s,)) for s in ss], axis=0)
            gen_stat[(g, kind)] = core.step_statistic(level=m)
    cap_node = {n.label: sum(capacity.get(s, np.nan) for s in n.series) for n in nodes}
    thr = {}
    for n in nodes:
        s = stat[(n.label, "day")]
        thr[n.label] = core.threshold(spread=core.robust_spread(s=s), capacity=cap_node[n.label])
    rows = []
    for gid in core.GSP_IDS:
        node = next(n for n in nodes if n.kind == "GSP" and n.series == (gid,))
        s = stat[(node.label, "day")]
        for d in core.detect_steps(s=s, thr=thr[node.label]):
            rows.append(
                {
                    "gsp": node.label, "day": days[d], "size_mw": s[d],
                    "points_of_capacity": 100 * s[d] / cap_node[node.label],
                    "large": abs(s[d]) >= core.LARGE_STEP_FRACTION * cap_node[node.label],
                    "night_mw": stat[(node.label, "night")][d],
                }
            )
    steps = pl.DataFrame(rows)
    steps.write_csv(OUT / "gsp_steps.csv")
    print(steps)


if __name__ == "__main__":
    main()
