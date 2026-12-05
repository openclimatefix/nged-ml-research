"""Experiment 752: read C1, C3, and no-harm under two month weightings, and three checks.

README. The scorer (`e00752_score.py`) pools every fit's sums, so a refit month that has 9 seeds
counts three times as heavily as a month that has 3 seeds. This script reads the stored cell files
and prints the paired CRPS difference, TH minus R1 (points of capacity, days 1 to 10), under two
weightings: "seed-count pooling" (the scorer's own estimate, a ratio of sums over all fits) and "row
weighting" (the mean over a month's seeds, then months weighted by the rows one seed holds in the
month). It also prints three checks of the write-up: the same three contrasts on the
absolute error of the median (the `d_mae` sums), the C1 contrast at each lead day, and the all-rows
contrast in each refit month. It prints point estimates only; the intervals come from
`e00752_score.py`.
PYTHONPATH: source `ml-experiments/00524*/env.sh`. Run under a memory cap.
"""

import e00752_score as sc
import numpy as np
import polars as pl


def weighted_readings(*, pair: sc.Pair, mask: np.ndarray) -> tuple[float, float, int]:
    """Return the pooled estimate, the row-weighted estimate, and the number of months."""
    d, n, _ = sc.gather(pair=pair, mask=mask, column="d_crps")
    pooled = float(d.sum() / n.sum())
    month_d = d.sum(axis=(1, 2))
    month_n = n.sum(axis=(1, 2))
    seeds = pair.seeds.astype(np.float64)
    keep = month_n > 0
    per_seed_rows = month_n[keep] / seeds[keep]
    per_seed_diff = month_d[keep] / seeds[keep]
    return pooled, float(per_seed_diff.sum() / per_seed_rows.sum()), int(keep.sum())


def main() -> None:
    """Print the readings of each metering group under both weightings."""
    ctx = sc.make_context()
    arms = {a: sc.load_arm(arm=a, months=sc.MONTHS) for a in ("R1", "TH")}
    assert all(v is not None for v in arms.values()), "missing cell files"
    pair = sc.make_pair(
        a=arms["TH"],  # ty: ignore[invalid-argument-type]
        b=arms["R1"],  # ty: ignore[invalid-argument-type]
        name="TH",
        reference="R1",
        ctx=ctx,
        months=sc.MONTHS,  # ty: ignore[invalid-argument-type]
    )
    masks = sc.slice_masks(pair=pair, ctx=ctx)
    masks.pop("_primary")
    rows = []
    for group, wanted in sc.GROUPS_OF_LABELS.items():
        gm = sc.group_mask(pair=pair, labels=ctx.labels, wanted=wanted)
        for reading, slice_name in (
            ("C1", "cold nights"),
            ("C3", "winter"),
            ("no-harm", "all rows"),
        ):
            pooled, row_weighted, n_months = weighted_readings(
                pair=pair, mask=masks[slice_name] & gm
            )
            rows.append(
                {"group": group, "reading": reading, "months": n_months,
                 "seed_count_pooling": round(pooled, 4), "row_weighting": round(row_weighted, 4)}
            )  # fmt: skip
    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(10)
    print("TH minus R1, CRPS in points of capacity, days 1 to 10 (negative favours TH)")
    print(pl.DataFrame(rows))
    mae_rows, lead_rows, month_rows = [], [], []
    lead = pair.frame["lead_day"].to_numpy()
    for group, wanted in sc.GROUPS_OF_LABELS.items():
        gm = sc.group_mask(pair=pair, labels=ctx.labels, wanted=wanted)
        for reading, slice_name in (
            ("C1", "cold nights"),
            ("C3", "winter"),
            ("no-harm", "all rows"),
        ):
            d, n, _ = sc.gather(pair=pair, mask=masks[slice_name] & gm, column="d_mae")
            mae_rows.append(
                {
                    "group": group,
                    "reading": reading,
                    "mae_difference": round(float(d.sum() / n.sum()), 4),
                }
            )
        for day in range(sc.LEAD_FIRST_DAY, sc.LEAD_LAST_DAY + 1):
            d, n, _ = sc.gather(
                pair=pair, mask=masks["cold nights"] & gm & (lead == day), column="d_crps"
            )
            lead_rows.append(
                {
                    "group": group,
                    "lead_day": day,
                    "c1_difference": round(float(d.sum() / n.sum()), 4),
                }
            )
        d, n, _ = sc.gather(pair=pair, mask=masks["all rows"] & gm, column="d_crps")
        for mi, month in enumerate(sc.MONTHS):
            month_rows.append(
                {
                    "group": group,
                    "refit_month": month,
                    "all_rows_difference": round(float(d[mi].sum() / n[mi].sum()), 4),
                }
            )
    print("TH minus R1, absolute error of the median in points of capacity (seed-count pooling)")
    print(pl.DataFrame(mae_rows))
    print("C1 (TH minus R1, cold nights, CRPS) at each lead day")
    print(pl.DataFrame(lead_rows).pivot(on="lead_day", index="group", values="c1_difference"))
    print("TH minus R1, CRPS on all rows, in each refit month (mean over the month's seeds)")
    print(
        pl.DataFrame(month_rows).pivot(
            on="refit_month", index="group", values="all_rows_difference"
        )
    )


if __name__ == "__main__":
    main()
