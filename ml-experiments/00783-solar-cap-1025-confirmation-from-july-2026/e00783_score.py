# ruff: noqa: E402
"""Score arms R0 (cap 1.0) and PB (cap 1.025) on the block, apply the pre-registered rule.

Reads the per-seed tables of `e00783_predict.py`, builds the rows (daylight half-hours with an
observation), the forecast-clear day-ahead farm-days of experiment 775's rule (read from inputs,
never from observed power), and the believability share B, the upper-tail loss T, the CRPS, and
the other losses, per 14-day block of origins. Intervals come from experiment 745's joint
bootstrap: seed draws shared by the two arms, then block resamples, centred on the point estimate.
Writes `scores/score_report.txt`, `scores/verdict.json`, `scores/contrasts.parquet`, and the
private `scores/farm_days.parquet`.

    PYTHONPATH=<618, 666, 742, 743, 745, 775, and 783 folders> \
        systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
        .venv/bin/python ml-experiments/00783-*/e00783_score.py [--draws 2000 --resamples 40000]
"""

import argparse
import json
import os
from datetime import date

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00745_common as e745_paths  # ty: ignore[import-not-found]
import e00745_export as e745_export  # ty: ignore[import-not-found]
import e00745_score as e745_score  # ty: ignore[import-not-found]
import e00775_common as e775_paths  # ty: ignore[import-not-found]  # 775 is not in extra-paths
import e00775_rows as e775_rows  # ty: ignore[import-not-found]  # 775 is not in extra-paths
import e00783_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        e745_score: ("resample", "centred"),
        e775_rows: ("kens_table", "observed_power", "Window", "arm_losses", "refit_of_origin_expr"),
        e745_export: ("daylight_flags",),
    }
)
QUANTILES = list(e775_paths.QUANTILES)
KEYS = ["series", "init_time", "time"]
LEVELS = np.array(e775_rows.LEVELS)
CRPS_LIMIT = 0.02
CRPS_MATERIAL = 0.005
T_LIMIT_SHARE = 0.05
GT99_FLOOR = 0.005
FARM_HARM = 0.05
B_FLOOR_POINTS = -1.0
MIN_R0_B = 0.03
MIN_BLOCKS = 4
FAMILY = ("B", "crps")
SCORE_DIR = paths.DATA_DIR / "scores"
RANDOM_SEED = 783
# Interval tails in percent: the 97.5% family interval (1 - 0.05/2) and the 95% interval.
FAMILY_TAILS = (1.25, 98.75)
PLAIN_TAILS = (2.5, 97.5)


def load_arm(*, arm: str, seeds: list[int]) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the key table and the (rows, seeds, 11) quantile cube in MW of one arm."""
    keys = None
    cubes = []
    for seed in seeds:
        parts = [
            pl.read_parquet(paths.table_path(arm=arm, refit=refit, seed=seed))
            for refit in paths.REFITS
        ]
        table = pl.concat(parts)
        frame = table.select(*KEYS, "time_series_id", "new_mw", "refit")
        if keys is None:
            keys = frame
        elif not keys.equals(frame):
            msg = f"arm {arm} seed {seed}: its rows differ from seed {seeds[0]}'s"
            raise AssertionError(msg)
        cubes.append(table.select(QUANTILES).to_numpy().astype(np.float32))
    assert keys is not None
    return keys, np.stack(cubes, axis=1)


def build_rows(*, keys: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the rows with their observation and the farm-day table."""
    sites = pv_sites()
    ids = sites["time_series_id"].to_list()
    window = e775_rows.Window(headline_end=paths.VALID_END, observed_end=None)
    observed = e775_rows.observed_power(ids=ids, window=window)
    capacity = sites.select(
        pl.col("time_series_id").cast(pl.Int8), capacity_mw="effective_capacity_mw", farm="site"
    )
    rows = (
        keys.with_columns(pl.col("time_series_id").cast(pl.Int8), row=pl.int_range(pl.len()))
        .join(capacity, on="time_series_id")
        .join(observed.rename({"valid_time": "time"}), on=["time_series_id", "time"], how="left")
        .sort("row")
        .with_columns(
            days=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 1440.0 - 0.5,
            valid_date=(pl.col("time") - pl.duration(minutes=15)).dt.date(),
            origin_date=pl.col("init_time").dt.date(),
        )
        .with_columns(
            day_ahead=(pl.col("days") >= 0.5) & (pl.col("days") < 1.5),
            block=((pl.col("origin_date") - pl.lit(date(2026, 7, 1))).dt.total_days() // 14).cast(
                pl.Int64
            ),
            scored=pl.col("actual").is_not_null(),
        )
    )
    expected = e775_rows.refit_of_origin_expr(refits=paths.REFITS)
    check = (
        rows.with_columns(nwp_init_time=pl.col("init_time"))
        .select((pl.col("refit") == expected).all())
        .item()
    )
    if not check:
        msg = "a scored row is not served by its own refit"
        raise AssertionError(msg)
    return rows, farm_days(rows=rows)


def farm_days(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return one row per farm, run, and valid date at day-ahead lead, with the clear flag."""
    fd = ["time_series_id", "init_time", "valid_date"]
    flags = e745_export.daylight_flags(folder=e775_paths.PM_INPUTS_DIR, column="daylight")
    n_flag = (
        flags.filter(pl.col("daylight"))
        .with_columns(
            pl.col("time_series_id").cast(pl.Int8),
            days=(pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes() / 1440.0 - 0.5,
            valid_date=(pl.col("valid_time") - pl.duration(minutes=15)).dt.date(),
        )
        .filter((pl.col("days") >= 0.5) & (pl.col("days") < 1.5))
        .filter(pl.col("nwp_init_time") >= paths.BLOCK_START)
        .filter(pl.col("nwp_init_time") < paths.RUNS_END)
        .group_by("time_series_id", pl.col("nwp_init_time").alias("init_time"), "valid_date")
        .agg(n_daylight=pl.len())
    )
    kens = e775_rows.kens_table(first_init=paths.BLOCK_START, last_init=paths.RUNS_END).rename(
        {"nwp_init_time": "init_time"}
    )
    days = (
        rows.filter(pl.col("day_ahead") & pl.col("scored"))
        .group_by(fd)
        .agg(
            n_obs=pl.len(),
            obs_peak_mw=(pl.col("actual") * pl.col("capacity_mw")).max(),
            capacity_mw=pl.col("capacity_mw").first(),
            new_mw=pl.col("new_mw").first(),
            block=pl.col("block").first(),
            refit=pl.col("refit").first(),
            farm=pl.col("farm").first(),
        )
        .join(n_flag, on=fd, how="left")
        .join(kens, on=fd, how="left")
        .with_columns(
            eligible=pl.col("n_obs") >= e775_rows.MIN_PRESENT_SHARE * pl.col("n_daylight"),
            clear=pl.col("kens") >= e775_paths.CLEAR_K,
        )
        .sort(fd)
    )
    return days.with_columns(fd_id=pl.int_range(pl.len()))


class Frame:
    """The arrays that every draw reuses."""

    def __init__(self, *, rows: pl.DataFrame, days: pl.DataFrame) -> None:
        """Index the rows, farm-days, and masks."""
        self.cap = rows["capacity_mw"].to_numpy()
        self.actual = rows["actual"].fill_null(np.nan).to_numpy()
        self.scored = rows["scored"].to_numpy()
        self.block = rows["block"].to_numpy()
        self.n_blocks = int(self.block.max()) + 1
        fd = ["time_series_id", "init_time", "valid_date"]
        self.day_id = (
            rows.join(days.select(*fd, "fd_id"), on=fd, how="left")
            .sort("row")["fd_id"]
            .fill_null(-1)
            .to_numpy()
        )
        used = (self.day_id >= 0) & rows["day_ahead"].to_numpy()
        self.day_rows = np.flatnonzero(used)
        order = np.argsort(self.day_id[self.day_rows], kind="stable")
        self.day_rows = self.day_rows[order]
        ids = self.day_id[self.day_rows]
        self.day_starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        self.day_present = ids[self.day_starts]
        selected = days.filter(pl.col("eligible") & pl.col("clear"))
        self.sel = np.zeros(days.height, dtype=bool)
        self.sel[selected["fd_id"].to_numpy()] = True
        self.sel_present = self.sel[self.day_present]
        self.day_block = days["block"].to_numpy()[self.day_present]
        self.obs_peak = days["obs_peak_mw"].to_numpy()[self.day_present]
        self.days_frame = days
        self.row_in_clear = (
            self.sel[np.clip(self.day_id, 0, None)]
            & (self.day_id >= 0)
            & (rows["day_ahead"].to_numpy())
        )
        self.farm_codes, self.farm_index = np.unique(rows["farm"].to_numpy(), return_inverse=True)
        self.metric_names = [
            "crps", "mae", "pin01", "gt99", "T", "B",
            *(f"crps_farm{k}" for k in range(len(self.farm_codes))),
        ]  # fmt: skip
        n = self.n_blocks
        sc = self.scored
        counts = [np.bincount(self.block[sc], minlength=n)] * 4
        counts.append(np.bincount(self.block[sc & self.row_in_clear], minlength=n))
        counts.append(np.bincount(self.day_block[self.sel_present], minlength=n))
        for k in range(len(self.farm_codes)):
            counts.append(np.bincount(self.block[sc & (self.farm_index == k)], minlength=n))
        self.counts = np.array(counts, dtype=np.float64)

    def block_sums(self, *, qmean_mw: np.ndarray) -> np.ndarray:
        """Return the per-metric, per-block loss sums of one forecast, (metrics, blocks)."""
        n = self.n_blocks
        sc = self.scored
        q = qmean_mw[sc] / self.cap[sc, None]
        a = self.actual[sc]
        d = a[:, None] - q
        pin = 100.0 * np.maximum(LEVELS * d, (LEVELS - 1.0) * d)
        crps = pin.mean(axis=1)
        values = [crps, 100.0 * np.abs(d[:, 5]), pin[:, 0], (a > q[:, 10]).astype(float)]
        tail = 0.5 * (pin[:, 9] + pin[:, 10])
        blk = self.block[sc]
        out = [np.bincount(blk, weights=v, minlength=n) for v in values]
        in_clear = self.row_in_clear[sc]
        out.append(np.bincount(blk[in_clear], weights=tail[in_clear], minlength=n))
        peak = np.maximum.reduceat(qmean_mw[self.day_rows, 10], self.day_starts)
        exceed = (self.obs_peak > peak) & self.sel_present
        out.append(np.bincount(self.day_block[exceed], minlength=n).astype(float))
        fi = self.farm_index[sc]
        out.extend(
            np.bincount(blk[fi == k], weights=crps[fi == k], minlength=n)
            for k in range(len(self.farm_codes))
        )
        return np.array(out)

    def peaks(self, *, qmean_mw: np.ndarray) -> np.ndarray:
        """Return each present farm-day's largest q99 (MW)."""
        return np.maximum.reduceat(qmean_mw[self.day_rows, 10], self.day_starts)


def draws(
    *, frame: Frame, cubes: dict[str, np.ndarray], n_draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the full PB-minus-R0 block sums and the seed draws' (draws, metrics, blocks)."""
    rng = np.random.default_rng(RANDOM_SEED)
    n_seeds = cubes["R0"].shape[1]

    def sums(weights: np.ndarray) -> np.ndarray:
        diff = np.zeros((len(frame.metric_names), frame.n_blocks))
        for arm, sign in (("PB", 1.0), ("R0", -1.0)):
            mean = np.tensordot(cubes[arm], weights, axes=([1], [0])).astype(np.float64)
            diff += sign * frame.block_sums(qmean_mw=mean)
        return diff

    full = sums(np.full(n_seeds, 1.0 / n_seeds))
    out = np.zeros((n_draws, *full.shape))
    for k in range(n_draws):
        pick = rng.integers(0, n_seeds, n_seeds)
        out[k] = sums(np.bincount(pick, minlength=n_seeds) / n_seeds)
    return full, out


def contrast(
    *,
    frame: Frame,
    full: np.ndarray,
    sums: np.ndarray,
    resamples: int,
    n_seeds: int,
    drop: int | None,
) -> dict[str, dict[str, float]]:
    """Return the point, 97.5%, and 95% intervals of PB minus R0 per metric."""
    counts = frame.counts
    if drop is not None:
        keep = np.arange(frame.n_blocks) != drop
        full, sums, counts = full[:, keep], sums[:, :, keep], counts[:, keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        values = e745_score.resample(
            full=full,
            sums=sums,
            counts=counts,
            n_seeds=n_seeds,
            resamples=resamples,
            generator=np.random.default_rng([RANDOM_SEED, 1]),
        )
        point = full.sum(axis=1) / counts.sum(axis=1)
    result = {}
    for m, name in enumerate(frame.metric_names):
        finite = values[:, m][np.isfinite(values[:, m])]
        scale = 100.0 if name == "B" else 1.0  # B in percentage points
        entry = {"point": float(point[m]) * scale}
        for tag, (lo, hi) in (("fam", FAMILY_TAILS), ("95", PLAIN_TAILS)):
            a, b = e745_score.centred(point=float(point[m]), values=finite, low=lo, high=hi)
            entry[f"low_{tag}"], entry[f"high_{tag}"] = a * scale, b * scale
        result[name] = entry
    return result


def main() -> None:  # noqa: PLR0915 - one linear scoring report
    """Score, apply the rule, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=e745_score.SEED_DRAWS)
    parser.add_argument("--resamples", type=int, default=e745_score.RESAMPLES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    args = parser.parse_args()
    keys, r0 = load_arm(arm="R0", seeds=args.seeds)
    keys_pb, pb = load_arm(arm="PB", seeds=args.seeds)
    if not keys.equals(keys_pb):
        msg = "R0 and PB rows differ"
        raise AssertionError(msg)
    if float(np.max(pb[..., 10] - r0[..., 10])) < 0 or float(np.min(pb - r0)) < -1e-3:
        msg = "PB has a quantile below R0's: the cap change must only raise quantiles"
        raise AssertionError(msg)
    rows, days = build_rows(keys=keys)
    n_clear = int((days["clear"] & days["eligible"]).sum())
    if n_clear < e775_paths.MIN_CLEAR_FARM_DAYS:
        msg = f"only {n_clear} forecast-clear farm-days; experiment 775's fallback rule applies"
        raise AssertionError(msg)
    frame = Frame(rows=rows, days=days)
    cubes = {"R0": r0, "PB": pb}
    full, sums = draws(frame=frame, cubes=cubes, n_draws=args.draws)
    # Descriptive per-arm values from the seed-averaged forecast.
    arm_vals, arm_peaks = {}, {}
    for arm, cube in cubes.items():
        mean = cube.mean(axis=1).astype(np.float64)
        s = frame.block_sums(qmean_mw=mean)
        arm_vals[arm] = s.sum(axis=1) / frame.counts.sum(axis=1)
        arm_peaks[arm] = frame.peaks(qmean_mw=mean)
    sel = frame.sel_present
    failing_r0 = (frame.obs_peak > arm_peaks["R0"]) & sel
    leave = int(np.argmax(np.bincount(frame.day_block[failing_r0], minlength=frame.n_blocks)))
    main_c = contrast(
        frame=frame,
        full=full,
        sums=sums,
        resamples=args.resamples,
        n_seeds=len(args.seeds),
        drop=None,
    )
    drop_c = contrast(
        frame=frame,
        full=full,
        sums=sums,
        resamples=args.resamples,
        n_seeds=len(args.seeds),
        drop=leave,
    )
    names = frame.metric_names
    b_r0 = float(arm_vals["R0"][names.index("B")]) * 100.0
    t_r0 = float(arm_vals["R0"][names.index("T")])
    failing_pb = (frame.obs_peak > arm_peaks["PB"]) & sel
    blocks_active = len(np.unique(frame.day_block[failing_r0 | failing_pb]))
    gt99_pb = float(arm_vals["PB"][names.index("gt99")])
    farm_bad = [
        k
        for k in range(len(frame.farm_codes))
        if main_c[f"crps_farm{k}"]["point"] > FARM_HARM and main_c[f"crps_farm{k}"]["low_95"] > 0
    ]
    crps, bm, tm = main_c["crps"], main_c["B"], main_c["T"]
    guard = {
        "crps_upper_below_0.02": crps["high_fam"] < CRPS_LIMIT,
        "crps_lower_not_above_0.005": crps["low_fam"] <= CRPS_MATERIAL,
        "T_upper_below_5pct_of_R0": tm["high_fam"] < T_LIMIT_SHARE * t_r0,
        "gt99_at_least_0.5pct": gt99_pb >= GT99_FLOOR,
        "no_farm_harmed": not farm_bad,
    }
    reasons = []
    if b_r0 < MIN_R0_B * 100:
        reasons.append(f"R0's B is {b_r0:.2f}%, below {MIN_R0_B:.0%}")
    if blocks_active < MIN_BLOCKS:
        reasons.append(f"only {blocks_active} blocks hold a changed or failing farm-day")
    if reasons:
        verdict = "inconclusive"
    elif crps["low_fam"] > CRPS_LIMIT or not all(guard.values()):
        verdict = "refuted"
    elif bm["high_fam"] < 0 and bm["point"] <= B_FLOOR_POINTS and drop_c["B"]["point"] < 0:
        verdict = "supported"
    elif bm["point"] < 0:
        verdict = "partly supported"
    else:
        verdict = "not supported"
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "verdict": verdict,
        "reasons": reasons,
        "guard": guard,
        "farm_harmed": [int(k) for k in farm_bad],
        "leave_out_block": leave,
        "n_clear_eligible_farm_days": n_clear,
        "R0": {n: float(v) for n, v in zip(names, arm_vals["R0"], strict=True)},
        "PB": {n: float(v) for n, v in zip(names, arm_vals["PB"], strict=True)},
        "contrast": main_c,
        "contrast_without_largest_block": drop_c,
        "failing_farm_days_R0": int(failing_r0.sum()),
        "failing_farm_days_PB": int(failing_pb.sum()),
        "draws": args.draws,
        "resamples": args.resamples,
    }
    (SCORE_DIR / "verdict.json").write_text(json.dumps(result, indent=2))
    days.write_parquet(SCORE_DIR / "farm_days.parquet")
    lines = [f"verdict: {verdict} {reasons}", f"guard: {guard}", f"farms harmed: {farm_bad}"]
    lines.append(
        f"clear eligible farm-days: {n_clear}; R0 failing {result['failing_farm_days_R0']}, "
        f"PB failing {result['failing_farm_days_PB']}; largest-block drop: block {leave}"
    )
    for tag, c in (("all blocks", main_c), ("largest block dropped", drop_c)):
        lines.append(f"-- PB minus R0, {tag} (points; B in percentage points) --")
        lines.extend(
            f"{n:>14}: {c[n]['point']:+.4f}  97.5% "
            f"[{c[n]['low_fam']:+.4f}, {c[n]['high_fam']:+.4f}]"
            f"  95% [{c[n]['low_95']:+.4f}, {c[n]['high_95']:+.4f}]"
            for n in names
            if not n.startswith("crps_farm")
        )
    lines.append("-- absolute scores (R0 | PB) --")
    lines.extend(
        f"{n:>14}: {arm_vals['R0'][i]:.5f} | {arm_vals['PB'][i]:.5f}"
        for i, n in enumerate(names)
        if not n.startswith("crps_farm")
    )
    report = "\n".join(lines)
    (SCORE_DIR / "score_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    paths.guarded_main(main)
