"""Analyse the audit rows: contrasts, intervals, decompositions, leave-one-out.

Reads `00755-*/audit/rows.parquet` and `00755-*/audit/avgq.npz` under
`$DATA_PATH_INTERNAL/ml-experiments/`, which `e00755_audit_audit.py` writes. Prints the results to
standard output and writes nothing.
"""

import numpy as np
import polars as pl
from e00755_audit_audit import CAP, LEV, QUANTILES_PATH, ROWS_PATH, crps

Z = 2.241402727604947
ARMS = ["SP", "SL", "SQ"]
N_SEEDS = 10


def boot(*, diff: np.ndarray, month: np.ndarray, n: int = 20000) -> tuple[float, dict[str, float]]:
    """Return the month-block bootstrap standard error of the mean and the mean per month."""
    months = np.unique(month)
    tot = np.array([diff[month == m].sum() for m in months])
    cnt = np.array([(month == m).sum() for m in months], dtype=float)
    rng = np.random.default_rng(12345)
    d = rng.integers(0, len(months), size=(n, len(months)))
    r = tot[d].sum(axis=1) / cnt[d].sum(axis=1)
    return r.std(ddof=1), dict(zip(months, (tot / cnt).round(4).tolist(), strict=True))


def debias(*, q: np.ndarray, y: np.ndarray, hs: np.ndarray) -> float:
    """Return the mean CRPS after removing each half-hour's mean median error."""
    q2 = q.copy()
    for h in np.unique(hs):
        k = hs == h
        q2[k] -= (q[k, 6] - y[k]).mean()
    return crps(q2, y).mean()


def report_arm(
    *,
    s: pl.DataFrame,
    series: int,
    arm: str,
    qa: np.ndarray,
    qc: np.ndarray,
) -> None:
    """Print the contrast of one arm against the control at one series, with its breakdowns."""
    y = s["y"].to_numpy()
    month = s["month"].to_numpy()
    hour = (
        s["valid_time"].dt.hour().cast(pl.Float64) + s["valid_time"].dt.minute() / 60
    ).to_numpy()
    origin = s["origin"].to_numpy()
    c = s["C_avg"].to_numpy()
    diff = s[f"{arm}_avg"].to_numpy() - c
    point = diff.mean()
    se_d, blocks = boot(diff=diff, month=month)
    seeds = range(N_SEEDS)
    th = np.array([(s[f"{arm}_j{k}"] - s[f"C_j{k}"]).mean() for k in seeds])
    se_s = np.sqrt(9 / 10 * ((th - th.mean()) ** 2).sum())
    hw = Z * np.hypot(se_d, se_s)
    pairs = np.array([(s[f"{arm}_s{k}"] - s[f"C_s{k}"]).mean() for k in seeds])
    print(
        f"{arm}-C point {point:+.4f} seSdata {se_d:.4f} seSseed {se_s:.4f} "
        f"int [{point - hw:+.4f},{point + hw:+.4f}] pairs<0 {int((pairs < 0).sum())}"
    )
    print(f"   blocks {blocks}")
    lomo = {mm: diff[month != mm].mean().round(4) for mm in np.unique(month)}
    print(f"   leave-one-month-out {lomo}")
    print(
        f"   leave-one-seed-out range [{th.min():+.4f},{th.max():+.4f}] "
        f"all<0 {bool((th < 0).all())}"
    )
    cap = CAP[series]
    me_a = (qa[:, 6] - y).mean() * cap
    me_c = (qc[:, 6] - y).mean() * cap
    mae_a = np.abs(qa[:, 6] - y).mean() * 100
    mae_c = np.abs(qc[:, 6] - y).mean() * 100
    shift = (qa - qc).mean()  # mean level shift of all quantiles (share)
    print(
        f"   ME median MW arm {me_a:+.3f} C {me_c:+.3f}; MAE median pts arm {mae_a:.4f} "
        f"C {mae_c:.4f} diff {mae_a - mae_c:+.4f}; mean quantile shift {shift * cap:+.3f} MW"
    )
    # Counterfactuals: the control shifted by the arm's mean shift, globally and per half-hour.
    cf = crps(qc + shift, y).mean() - c.mean()
    hs = np.round(hour * 2).astype(int)
    qch = qc.copy()
    for h in np.unique(hs):
        k = hs == h
        qch[k] += (qa[k] - qc[k]).mean()
    cfh = crps(qch, y).mean() - c.mean()
    db = debias(q=qa, y=y, hs=hs) - debias(q=qc, y=y, hs=hs)
    print(
        f"   C+global shift: {cf:+.4f} ({cf / point * 100:.0f}% of gain); "
        f"C+per-half-hour shift: {cfh:+.4f} ({cfh / point * 100:.0f}%); "
        f"contrast after per-hour oracle de-bias of both: {db:+.4f}"
    )
    sp_a = (qa[:, 10] - qa[:, 2]).mean() * 100
    sp_c = (qc[:, 10] - qc[:, 2]).mean() * 100
    print(f"   90% width pts arm {sp_a:.3f} C {sp_c:.3f}")
    sol = (hour >= 9) & (hour <= 15.5)
    night = (hour < 6) | (hour >= 19)
    other = ~sol & ~night
    print(
        f"   09:00-15:30 rows {sol.sum()} mean {diff[sol].mean():+.4f} "
        f"contributes {diff[sol].sum() / diff.sum() * 100:.0f}% of gain; "
        f"night(<06,>=19) {night.sum()} mean {diff[night].mean():+.4f} "
        f"contrib {diff[night].sum() / diff.sum() * 100:.0f}%; "
        f"other {diff[other].mean():+.4f} contrib {diff[other].sum() / diff.sum() * 100:.0f}%"
    )
    hh = {h: round(float(diff[np.floor(hour) == h].mean()), 3) for h in range(24)}
    print(f"   by UTC hour {hh}")
    o = pl.DataFrame({"o": origin, "d": diff}).group_by("o").agg(pl.col("d").sum()).sort("d")
    tot = diff.sum()
    top10 = o["d"].head(10).sum()
    print(
        f"   origins {o.height}; 10 most helpful origins = {top10 / tot * 100:.0f}% of total gain; "
        f"share of origins with gain {np.mean(o['d'].to_numpy() < 0) * 100:.0f}%; "
        f"drop top10 -> {(tot - top10) / len(diff):+.4f}"
    )


def main() -> None:
    """Print the contrasts of arms SP, SL, and SQ against the control at series 28 and 27."""
    df = pl.read_parquet(ROWS_PATH)
    qs = np.load(QUANTILES_PATH)
    assert LEV.size == qs["C"].shape[1]
    for series in (28, 27):
        m = (df["time_series_id"] == series).to_numpy()
        s = df.filter(pl.Series(m))
        print(f"\n===== series {series}: rows {s.height}; C_avg CRPS {s['C_avg'].mean():.4f}")
        for arm in ARMS:
            report_arm(s=s, series=series, arm=arm, qa=qs[arm][m], qc=qs["C"][m])


if __name__ == "__main__":
    main()
