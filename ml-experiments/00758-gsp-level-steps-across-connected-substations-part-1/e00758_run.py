# ruff: noqa: B023
"""Experiment 758: detect the GSP steps (tier A) and the substation steps (tier B), and match them.

Run with `DATA_PATH_INTERNAL` set. Writes small tables under
`data/ml-experiments/00758-gsp-level-steps-across-connected-substations-part-1/`.
"""

import re
from datetime import date, datetime, timedelta

import e00758_core as core
import numpy as np
import openpyxl
import polars as pl
from studies.power import CLEANED_POWER_DELTA_URI, scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

OUT = ML_EXPERIMENTS_DATA_DIR / "00758-gsp-level-steps-across-connected-substations-part-1"
HIER_DIR = REPO_DATA_DIR / "NGED" / "substation_hierarchy_2026-10-15"
N_SHIFTS = 1000
MIN_SHIFT_DAYS = 30
SEED = 758
GSP_WINDOW = 28
SUB_WINDOW = 7
PERSIST_MIN = 0.5
CUTOFF = date(2026, 7, 1)
REPAIR_DAY = date(2026, 11, 25)
CONFIRMED = {"Confirmed", "Field Confirmed"}


def log_events() -> pl.DataFrame:
    """Return the confirmed rows of every switching-log sheet: pair ids and manual time."""
    wb = openpyxl.load_workbook(HIER_DIR / "Switching Logs.xlsx", read_only=True)
    rows = []
    for ws in wb:
        m = re.match(r"(\d+)-(\w+)", ws.title)
        if not m:
            continue
        for r in ws.iter_rows(values_only=True):
            if len(r) < 6 or not isinstance(r[3], datetime):
                continue
            if str(r[4]).strip() in CONFIRMED:
                b = m.group(2)
                rows.append(
                    {"a": int(m.group(1)), "b": int(b) if b.isdigit() else None, "day": r[3].date()}
                )
    return pl.DataFrame(rows, infer_schema_length=None)


def main() -> None:  # noqa: PLR0912, PLR0915
    """Run tiers A and B, the null, the accounting, and the classification."""
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pl.read_parquet(REPO_DATA_DIR / "NGED" / "metadata.parquet")
    hier = pl.read_csv(HIER_DIR / "Substations.csv")
    cap = (
        pl.read_delta(str(REPO_DATA_DIR / "effective_capacity"))
        .sort("time")
        .unique("time_series_id", keep="last")
    )
    capacity = dict(zip(cap["time_series_id"], cap["effective_capacity_mw"], strict=True))
    nodes = core.build_nodes(metadata=meta, hierarchy=hier)
    gens = core.generator_series(metadata=meta, hierarchy=hier)
    ids = sorted({s for n in nodes for s in n.series} | {g for v in gens.values() for g in v})
    power = scan_power().filter(pl.col("time_series_id").is_in(ids)).collect()
    levels = core.daily_levels(power=power)
    days = sorted(levels["day"]["day"].unique().to_list())
    print("days", days[0], days[-1], len(days), flush=True)
    mat = {k: core.to_matrix(levels=v, series=ids, days=days) for k, v in levels.items()}
    col = {s: j for j, s in enumerate(ids)}

    # Flagged half-hours (zero runs and noise) at the GSPs and BSPs, for the artefact cue.
    flagged = (
        pl.scan_delta(CLEANED_POWER_DELTA_URI)
        .filter(
            pl.col("drop_reason").is_not_null() & pl.col("time_series_id").is_in([1, 2, 27, 28])
        )
        .select("time_series_id", "time", "drop_reason")
        .collect()
        .with_columns(pl.col("time").dt.date().alias("day"))
        .group_by("time_series_id", "day", "drop_reason")
        .agg(pl.len().alias("n"))
    )
    flag_days = {
        s: sorted(flagged.filter(pl.col("time_series_id") == s)["day"].unique().to_list())
        for s in (1, 2, 27, 28)
    }

    # Wrangle sign check: flip a transformer whose daily change anti-correlates with Boston's.
    b1 = np.diff(mat["day"][:, col[1]])
    wrangle_check = []
    for s_ in (12, 13):
        x = np.diff(mat["day"][:, col[s_]])
        ok = np.isfinite(x) & np.isfinite(b1)
        r = float(np.corrcoef(x[ok], b1[ok])[0, 1])
        flipped = r < 0
        wrangle_check.append({"series": s_, "corr_daily_change_with_boston": r, "flipped": flipped})
        if flipped:
            for arr in mat.values():
                arr[:, col[s_]] *= -1
    pl.DataFrame(wrangle_check).write_csv(OUT / "wrangle_sign_check.csv")

    def level_of(kind: str, series: tuple[int, ...]) -> np.ndarray:
        m = mat[kind][:, [col[s] for s in series]]
        out = m.sum(axis=1)
        out[~np.isfinite(m).all(axis=1)] = np.nan
        return out

    lvl = {(n.label, k): level_of(k, n.series) for n in nodes for k in mat}
    gen_lvl = {}
    mw_units = dict(zip(meta["time_series_id"], meta["units"], strict=True))
    for g, ss in gens.items():
        mw_ss = [x for x in ss if mw_units[x] == "MW"]
        for k in mat:
            m = np.column_stack([mat[k][:, col[x]] for x in mw_ss])
            tot = -m.sum(axis=1)  # import-positive contribution of MW generators
            tot[~np.isfinite(m).all(axis=1)] = np.nan
            gen_lvl[(g, k)] = tot

    capn = {n.label: sum(capacity.get(s, np.nan) for s in n.series) for n in nodes}

    def window_for(n: core.Node) -> int:
        return GSP_WINDOW if n.kind == "GSP" else SUB_WINDOW

    stat = {}
    for n in nodes:
        for k in mat:
            stat[(n.label, k, window_for(n))] = core.step_statistic(
                level=lvl[(n.label, k)], window=window_for(n), min_days=window_for(n) * 5 // 7
            )
    # Sub-window statistics at the GSPs, for tier B z-scores, and 28-day at the others not needed.
    for n in nodes:
        if n.kind == "GSP":
            stat[(n.label, "day", SUB_WINDOW)] = core.step_statistic(
                level=lvl[(n.label, "day")], window=SUB_WINDOW, min_days=5
            )
    spread = {
        (n.label, w): core.robust_spread(s=stat[(n.label, "day", w)])
        for n in nodes
        for w in {window_for(n), SUB_WINDOW}
        if (n.label, "day", w) in stat
    }
    thr = {
        n.label: core.threshold(spread=spread[(n.label, window_for(n))], capacity=capn[n.label])
        for n in nodes
    }
    pl.DataFrame(
        [
            {
                "label": n.label,
                "kind": n.kind,
                "window": window_for(n),
                "units": "MVA" if n.mva else "MW",
                "capacity": capn[n.label],
                "spread": spread[(n.label, window_for(n))],
                "spread_7day": spread[(n.label, SUB_WINDOW)],
                "threshold": thr[n.label],
            }
            for n in nodes
        ]
    ).write_csv(OUT / "thresholds.csv")

    def find_steps(
        n: core.Node, *, mult: float = 3.0, frac: float = 0.02, w: int | None = None
    ) -> list[dict]:
        w = w or window_for(n)
        s = (
            stat[(n.label, "day", w)]
            if (n.label, "day", w) in stat
            else core.step_statistic(level=lvl[(n.label, "day")], window=w, min_days=w * 5 // 7)
        )
        sp = core.robust_spread(s=s)
        t = core.threshold(spread=sp, capacity=capn[n.label], multiple=mult, fraction=frac)
        cand = core.detect_steps(s=s, thr=t, radius=14)
        cand = core.merge_close(days=cand, s=s, gap=14)
        out = []
        for d in cand:
            p = core.persistence(level=lvl[(n.label, "day")], day=d, window=w, s_value=s[d])
            out.append(
                {
                    "reverted": bool(np.isfinite(p) and p < PERSIST_MIN),
                    "unverified": not np.isfinite(p),
                    "label": n.label,
                    "kind": n.kind,
                    "day_idx": d,
                    "day": days[d],
                    "size": float(s[d]),
                    "pct_capacity": 100 * float(s[d]) / capn[n.label],
                    "large": abs(float(s[d])) >= core.LARGE_STEP_FRACTION * capn[n.label],
                    "persistence": p,
                    "after_cutoff": days[d] >= CUTOFF,
                    "threshold": t,
                }
            )
        return out

    def peak_at(label: str, d: int, sign: float, w: int) -> tuple[float, int]:
        return core.windowed_peak(s=stat[(label, "day", w)], day=d, sign=sign)

    primaries = {g: [n for n in nodes if n.kind == "Primary" and n.gsp == g] for g in core.GSP_IDS}
    bsp_of = {g: next(n for n in nodes if n.kind == "BSP" and n.gsp == g) for g in core.GSP_IDS}
    gsp_node = {
        g: next(n for n in nodes if n.kind == "GSP" and n.series == (g,)) for g in core.GSP_IDS
    }
    events = log_events()

    def has_data(label: str, d: int, w: int) -> bool:
        return bool(np.isfinite(stat[(label, "day", w)][max(0, d - 3) : d + 4]).any())

    def match_row(src_gsp: int, d: int, sign: float, size: float) -> dict:
        """Evaluate the connected substations and the other GSP at day index d."""
        r: dict = {}
        bsp = bsp_of[src_gsp]
        pk, _ = peak_at(bsp.label, d, sign, SUB_WINDOW)
        r["bsp_data"] = has_data(bsp.label, d, SUB_WINDOW)
        r["bsp_peak"] = pk
        r["bsp_steps"] = bool(r["bsp_data"] and np.isfinite(pk) and pk >= thr[bsp.label])
        r["bsp_share_pct"] = 100 * pk / size if np.isfinite(pk) else np.nan
        pk14, _ = core.windowed_peak(
            s=stat[(bsp.label, "day", SUB_WINDOW)], day=d, sign=sign, radius=14
        )
        r["bsp_steps_radius14"] = bool(
            r["bsp_data"] and np.isfinite(pk14) and pk14 >= thr[bsp.label]
        )
        prim = []
        for p in primaries[src_gsp]:
            v, _ = peak_at(p.label, d, sign, SUB_WINDOW)
            prim.append((p, v, has_data(p.label, d, SUB_WINDOW)))
        r["n_primaries_with_data"] = sum(1 for _, _, h in prim if h)
        r["n_primaries_step"] = sum(
            1 for p, v, h in prim if h and np.isfinite(v) and v >= thr[p.label] and not p.mva
        )
        r["n_mva_primaries_step"] = sum(
            1 for p, v, h in prim if h and np.isfinite(v) and v >= thr[p.label] and p.mva
        )
        mw = sorted(
            (v for p, v, h in prim if h and np.isfinite(v) and not p.mva and v >= thr[p.label]),
            reverse=True,
        )
        r["primary_mw_sum"] = float(sum(mw))
        r["primary_top1_mw"] = float(sum(mw[:1]))
        r["primary_top3_mw"] = float(sum(mw[:3]))
        other = next(g for g in core.GSP_IDS if g != src_gsp)
        onode = gsp_node[other]
        ov, _ = core.windowed_peak(s=stat[(onode.label, "day", GSP_WINDOW)], day=d, sign=-sign)
        r["mirror_size"] = ov
        r["mirror"] = bool(
            np.isfinite(ov) and ov >= thr[onode.label] and 0.5 * abs(size) <= ov <= 1.5 * abs(size)
        )
        r["mirror_data"] = has_data(onode.label, d, GSP_WINDOW)
        r["mirror_testable"] = bool(thr[onode.label] <= 1.5 * abs(size))
        return r

    # ---- Tier A ----
    tier_a = []
    for g in core.GSP_IDS:
        node = gsp_node[g]
        for st in find_steps(node):
            sign = float(np.sign(st["size"]))
            d = st["day_idx"]
            st.update(match_row(g, d, sign, st["size"]))
            for k in ("night", "midday"):
                sk = core.step_statistic(level=lvl[(node.label, k)], window=GSP_WINDOW, min_days=20)
                st[f"size_{k}"] = float(sk[d])
            tier_a.append(st)
    ta = pl.DataFrame(tier_a, infer_schema_length=None) if tier_a else pl.DataFrame()
    ta.write_csv(OUT / "tier_a_steps.csv")
    print("tier A", ta.height, ta.filter(pl.col("large")).height if ta.height else 0, flush=True)

    def _v(p: core.Node, d: int, sign: float) -> float:
        v, _ = peak_at(p.label, d, sign, SUB_WINDOW)
        return v if np.isfinite(v) else -np.inf

    # ---- Tier B ----
    tier_b = []
    for n in nodes:
        if n.kind == "GSP" or (n.kind == "Primary" and n.mva):
            continue
        if n.kind != "BSP":
            continue
        g = n.gsp
        for st in find_steps(n):
            if st["reverted"]:
                continue
            sign = float(np.sign(st["size"]))
            d = st["day_idx"]
            gnode = gsp_node[g]
            sg = stat[(gnode.label, "day", SUB_WINDOW)][d]
            st["gsp_z7"] = float(sign * sg / spread[(gnode.label, SUB_WINDOW)])
            st["gsp_s7"] = float(sg)
            other_bsp = next(b for b in nodes if b.kind == "BSP" and b.gsp != g)
            ob_g = other_bsp.gsp
            ov, _ = core.windowed_peak(
                s=stat[(other_bsp.label, "day", SUB_WINDOW)], day=d, sign=-sign
            )
            st["mirror_bsp_size"] = ov
            st["mirror_bsp"] = bool(np.isfinite(ov) and ov >= thr[other_bsp.label])
            prim = []
            for p in primaries[g]:
                v, _ = peak_at(p.label, d, sign, SUB_WINDOW)
                same = v if np.isfinite(v) else np.nan
                vo, _ = peak_at(p.label, d, -sign, SUB_WINDOW)
                prim.append((p, same, vo))
            mwv = sorted(
                (v for p, v, _ in prim if np.isfinite(v) and not p.mva and v >= thr[p.label]),
                reverse=True,
            )
            other_prims = [p for p in primaries[ob_g] if not p.mva]
            st["other_bsp_primaries_same"] = sum(
                1 for p in other_prims if _v(p, d, sign) >= thr[p.label]
            )
            st["n_primaries_same"] = len(mwv)
            st["primary_top1_pct"] = 100 * sum(mwv[:1]) / abs(st["size"])
            st["primary_top3_pct"] = 100 * sum(mwv[:3]) / abs(st["size"])
            st["primary_sum_pct"] = 100 * sum(mwv) / abs(st["size"])
            st["n_primaries_opposite"] = sum(
                1 for p, _, vo in prim if np.isfinite(vo) and vo >= thr[p.label] and not p.mva
            )
            tier_b.append(st)
    tb = pl.DataFrame(tier_b, infer_schema_length=None)
    tb.write_csv(OUT / "tier_b_steps.csv")
    print("tier B", tb.height, flush=True)

    # ---- Null: circular shifts of every connected substation's statistic ----
    rng = np.random.default_rng(SEED)
    n_days = len(days)
    null_rows = []
    if ta.height:
        for _ in range(N_SHIFTS):
            offs = rng.integers(MIN_SHIFT_DAYS, n_days - MIN_SHIFT_DAYS, size=len(stat))
            shifted = {}
            for key, off in zip(stat.keys(), offs, strict=True):
                shifted[key] = np.roll(stat[key], int(off))
            counts = {"bsp": 0, "primary_any": 0, "mirror": 0, "n_bsp": 0, "n_mirror": 0}
            for st in ta.filter(
                pl.col("large")
                & ~pl.col("reverted")
                & (pl.col("bsp_data") | (pl.col("mirror_data") & pl.col("mirror_testable")))
            ).iter_rows(named=True):
                g = 27 if st["label"].startswith("Walpole") else 28
                d, sign = st["day_idx"], float(np.sign(st["size"]))
                bsp = bsp_of[g]
                if st["bsp_data"]:
                    pk, _ = core.windowed_peak(
                        s=shifted[(bsp.label, "day", SUB_WINDOW)], day=d, sign=sign
                    )
                    counts["bsp"] += int(np.isfinite(pk) and pk >= thr[bsp.label])
                    counts["primary_any"] += int(
                        any(
                            np.isfinite(v) and v >= thr[p.label]
                            for p in primaries[g]
                            if not p.mva
                            for v, _ in [
                                core.windowed_peak(
                                    s=shifted[(p.label, "day", SUB_WINDOW)], day=d, sign=sign
                                )
                            ]
                        )
                    )
                    counts["n_bsp"] += 1
                if st["mirror_data"] and st["mirror_testable"]:
                    other = gsp_node[next(x for x in core.GSP_IDS if x != g)]
                    ov, _ = core.windowed_peak(
                        s=shifted[(other.label, "day", GSP_WINDOW)], day=d, sign=-sign
                    )
                    counts["mirror"] += int(
                        np.isfinite(ov)
                        and ov >= thr[other.label]
                        and 0.5 * abs(st["size"]) <= ov <= 1.5 * abs(st["size"])
                    )
                    counts["n_mirror"] += 1
            null_rows.append(counts)
    pl.DataFrame(null_rows).write_csv(OUT / "null_tier_a.csv")
    if ta.height:
        eligible = ta.filter(pl.col("large") & ~pl.col("reverted"))
        pl.DataFrame(
            [
                {
                    "bsp": int(eligible.filter(pl.col("bsp_data"))["bsp_steps"].sum()),
                    "primary_any": int(
                        (eligible.filter(pl.col("bsp_data"))["n_primaries_step"] > 0).sum()
                    ),
                    "mirror": int(
                        eligible.filter(pl.col("mirror_data") & pl.col("mirror_testable"))[
                            "mirror"
                        ].sum()
                    ),
                    "n_bsp": int(eligible["bsp_data"].sum()),
                    "n_mirror": int((eligible["mirror_data"] & eligible["mirror_testable"]).sum()),
                }
            ]
        ).write_csv(OUT / "real_tier_a_counts.csv")

    # ---- Null for tier B: circular shifts, same rule ----
    null_b = []
    for _ in range(N_SHIFTS):
        offs = rng.integers(MIN_SHIFT_DAYS, n_days - MIN_SHIFT_DAYS, size=len(stat))
        shifted = {k: np.roll(stat[k], int(o)) for k, o in zip(stat.keys(), offs, strict=True)}
        c = {"gsp_z2": 0, "primary_any": 0, "mirror_bsp": 0, "n": 0}
        for st in tb.iter_rows(named=True):
            bsp = next(n for n in nodes if n.label == st["label"])
            g, d, sign = bsp.gsp, st["day_idx"], float(np.sign(st["size"]))
            gl = gsp_node[g].label
            c["gsp_z2"] += int(
                sign * shifted[(gl, "day", SUB_WINDOW)][d] / spread[(gl, SUB_WINDOW)] >= 2
            )
            c["primary_any"] += int(
                any(
                    np.isfinite(v) and v >= thr[p.label]
                    for p in primaries[g]
                    if not p.mva
                    for v, _ in [
                        core.windowed_peak(
                            s=shifted[(p.label, "day", SUB_WINDOW)], day=d, sign=sign
                        )
                    ]
                )
            )
            ob = next(b for b in nodes if b.kind == "BSP" and b.gsp != g)
            ov, _ = core.windowed_peak(s=shifted[(ob.label, "day", SUB_WINDOW)], day=d, sign=-sign)
            c["mirror_bsp"] += int(np.isfinite(ov) and ov >= thr[ob.label])
            c["n"] += 1
        null_b.append(c)
    pl.DataFrame(null_b).write_csv(OUT / "null_tier_b.csv")
    tb_real = {
        "gsp_z2": int((tb["gsp_z7"] >= 2).sum()),
        "primary_any": int((tb["n_primaries_same"] > 0).sum()),
        "mirror_bsp": int(tb["mirror_bsp"].sum()),
        "other_bsp_primaries": int((tb["other_bsp_primaries_same"] > 0).sum()),
        "n": tb.height,
    }
    pl.DataFrame([tb_real]).write_csv(OUT / "real_tier_b_counts.csv")

    # ---- Switching-log cross-tab, accounting, classification ----
    def log_hits(g: int, day: date) -> int:
        series: set[int] = set()
        for p in primaries[g]:
            series |= set(p.series)
        e = events.filter(
            (pl.col("a").is_in(sorted(series)) | pl.col("b").is_in(sorted(series)))
            & pl.col("day").is_between(day - timedelta(days=3), day + timedelta(days=3))
        )
        return e.height

    def near_flag(g: int, day: date) -> bool:
        series = (g, bsp_of[g].series[0])
        return any(abs((fd - day).days) <= 3 for s in series for fd in flag_days[s])

    def paired_primaries(g: int, d: int, sign: float) -> bool:
        """Return True if one Primary steps with the sign and another against it."""
        up = [p for p in primaries[g] if not p.mva and _p(p, d, sign) >= thr[p.label]]
        down = [p for p in primaries[g] if not p.mva and _p(p, d, -sign) >= thr[p.label]]
        for a in up:
            for b in down:
                va, vb = _p(a, d, sign), _p(b, d, -sign)
                if 0.5 <= va / vb <= 2.0:
                    return True
        return False

    def _p(p: core.Node, d: int, sign: float) -> float:
        v, _ = peak_at(p.label, d, sign, SUB_WINDOW)
        return v if np.isfinite(v) else -np.inf

    rand_days = rng.integers(60, n_days - 60, size=500)
    log_null = [log_hits(g, days[int(d)]) for g in core.GSP_IDS for d in rand_days]
    pl.DataFrame(
        {
            "gsp": [g for g in core.GSP_IDS for _ in rand_days],
            "log_rows": log_null,
        }
    ).write_csv(OUT / "log_rows_random_dates.csv")
    classes, accounting = [], []
    for st in ta.filter(pl.col("large")).iter_rows(named=True) if ta.height else []:
        g = 27 if st["label"].startswith("Walpole") else 28
        d, sign = st["day_idx"], float(np.sign(st["size"]))
        lv = lvl[(st["label"], "day")]
        w = GSP_WINDOW
        back = core.persistence(level=lv, day=d, window=w, s_value=st["size"])
        near_repair = g == 28 and abs((st["day"] - REPAIR_DAY).days) <= 7
        zero_near = near_flag(g, st["day"])
        no_data = not st["bsp_data"] and not st["mirror_data"]
        hits = log_hits(g, st["day"])
        constant = (
            abs(st["size_night"] - st["size_midday"]) <= 0.3 * abs(st["size"])
            if np.isfinite(st["size_night"]) and np.isfinite(st["size_midday"])
            else False
        )
        best_primary = max(
            (_p(p, d, sign) for p in primaries[g] if not p.mva and _p(p, d, sign) >= thr[p.label]),
            default=-np.inf,
        )
        pair_ok = paired_primaries(g, d, sign)
        bsp_stepped = bool(st["bsp_steps"])
        genuine_ok = bool(
            bsp_stepped
            and np.isfinite(best_primary)
            and best_primary >= 0.5 * st["bsp_peak"]
            and (not np.isfinite(back) or back >= 0.5)
        )

        def classify(*, posthoc: bool) -> str:
            """Apply the cues in the plan's order; the post hoc variant drops the log cue."""
            if posthoc and st["reverted"]:
                return "outage" if zero_near else "temporary"
            if near_repair or zero_near or no_data:
                return "artefact"
            if st["reverted"] and zero_near:
                return "outage"
            use_log = hits > 0 and not posthoc
            if (st["mirror"] or pair_ok or use_log) and constant:
                return "switching"
            if genuine_ok:
                return "genuine"
            return "unexplained"

        cls = classify(posthoc=False)
        cls_posthoc = classify(posthoc=True)
        classes.append(
            {
                "label": st["label"],
                "day": st["day"],
                "class": cls,
                "class_without_log_cue_posthoc": cls_posthoc,
                "near_repair": near_repair,
                "flag_near": zero_near,
                "no_bsp_or_mirror_data": no_data,
                "log_rows": hits,
                "constant_mw": constant,
                "paired_primaries": paired_primaries(g, d, sign),
                "mirror": st["mirror"],
                "held": back,
                "reverted": st["reverted"],
            }
        )
        for k in ("day", "night", "midday"):
            gs = core.step_statistic(level=lvl[(st["label"], k)], window=GSP_WINDOW, min_days=20)[d]
            bs = stat[(bsp_of[g].label, k, SUB_WINDOW)]
            bsv = core.windowed_peak(s=bs, day=d, sign=sign)[0]
            mw = [
                core.windowed_peak(s=stat[(p.label, k, SUB_WINDOW)], day=d, sign=sign)[0]
                for p in primaries[g]
                if not p.mva
            ]
            mva = [
                core.windowed_peak(s=stat[(p.label, k, SUB_WINDOW)], day=d, sign=sign)[0]
                for p in primaries[g]
                if p.mva
            ]
            gen = gen_lvl[(g, k)]
            gs_gen = (
                np.nanmedian(gen[d : d + 7]) - np.nanmedian(gen[d - 7 : d])
                if d >= 7 and np.isfinite(gen[d - 7 : d + 7]).sum() >= 10
                else np.nan
            )
            accounting.append(
                {
                    "label": st["label"],
                    "day": st["day"],
                    "level": k,
                    "gsp_mw": float(gs),
                    "bsp_mw": float(sign * bsv),
                    "primaries_mw_sum": float(sign * np.nansum([v for v in mw if np.isfinite(v)])),
                    "primaries_mva_sum": float(
                        sign * np.nansum([v for v in mva if np.isfinite(v)])
                    ),
                    "generators_summed_mw_import_positive": float(gs_gen),
                }
            )
    pl.DataFrame(classes).write_csv(OUT / "tier_a_classes.csv")
    pl.DataFrame(accounting).write_csv(OUT / "tier_a_accounting.csv")

    # ---- Sensitivity of the tier A count, one factor at a time ----
    grid = []
    settings: list[tuple[str, float, float, int | None]] = [
        ("default", 3.0, 0.02, None),
        ("spread x2", 2.0, 0.02, None),
        ("spread x4", 4.0, 0.02, None),
        ("capacity 1%", 3.0, 0.01, None),
        ("capacity 4%", 3.0, 0.04, None),
        ("window 14", 3.0, 0.02, 14),
        ("window 56", 3.0, 0.02, 56),
    ]
    for name, mult, frac, win in settings:
        steps = [
            x for g in core.GSP_IDS for x in find_steps(gsp_node[g], mult=mult, frac=frac, w=win)
        ]
        grid.append(
            {
                "setting": name,
                "steps": len(steps),
                "large": sum(x["large"] for x in steps),
                "after_cutoff": sum(x["after_cutoff"] for x in steps),
            }
        )
    pl.DataFrame(grid).write_csv(OUT / "tier_a_sensitivity.csv")

    print("done", flush=True)


if __name__ == "__main__":
    main()
