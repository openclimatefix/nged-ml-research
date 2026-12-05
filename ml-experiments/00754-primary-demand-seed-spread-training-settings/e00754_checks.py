"""Experiment 754's checks beside the decision statistics: they decide nothing.

Reads the per-arm summaries that `e00754_score.py` pickled under `scores/summaries/` and the
per-epoch histories under `arms/<arm>/history/`, and writes `scores/checks_report.txt`:

1. the within-refit seed standard deviation of single-seed CRPS and the change in mean CRPS, per
   arm, group, and refit;
2. stage 1's validation negative log-likelihood: the kept epoch's, the last epoch's, and the
   last minus the best epoch's, per arm (mean over the runs that have a history);
3. arm PF's seed standard deviation against arm C's at the same refits and seeds 0 to 9, and the
   squared ratio, which is the share of the seed variance that stages 2 and 3 carry;
4. R and d with each Primary left out in turn, per group (point estimates);
5. R, d, and D with 14-day blocks (adjacent 7-day blocks merged), beside the 7-day-block BCa
   intervals, and the plain percentile intervals beside the BCa intervals;
6. the Pitman-Morgan test and the correlation of per-seed CRPS between arms (each refit's
   seed scores centred on the refit's mean);
7. the number of contract rows without cleaned truth per refit (dropped `substation_zero`
   half-hours and every other cleaned-away half-hour);
8. the median minus the mean of the 20-seed served forecast per Primary, in points of capacity.
"""

import argparse
import json
import sys
import traceback
from collections.abc import Mapping

import e00754_common as paths
import e00754_score as score
import e00754_stats as st
import numpy as np
import polars as pl


def merge_blocks(*, data: st.GroupData, width: int = 2) -> st.GroupData:
    """Return `data` with every `width` adjacent blocks merged (7-day blocks to 14-day blocks)."""

    def merge(array: np.ndarray, axis: int) -> np.ndarray:
        size = array.shape[axis]
        pad = (-size) % width
        if pad:
            shape = list(array.shape)
            shape[axis] = pad
            array = np.concatenate([array, np.zeros(shape)], axis=axis)
        shape = list(array.shape)
        shape[axis : axis + 1] = [array.shape[axis] // width, width]
        return array.reshape(shape).sum(axis=axis + 1)

    return st.GroupData(
        crps_block=[merge(x, 1) for x in data.crps_block],
        counts=[merge(x, 0) for x in data.counts],
        served_block=[merge(x, 0) for x in data.served_block],
        served_jack=[merge(x, 1) for x in data.served_jack],
        served_draw=[merge(x, 1) for x in data.served_draw],
    )


def within_refit_table(*, parts: Mapping[str, list[score.ArmRefit]], lines: list[str]) -> None:
    """Print each arm's within-refit seed SD of single-seed CRPS and its change from arm C."""
    lines.append("1. within-refit seed SD of single-seed CRPS (points of capacity), and d vs C")
    for g, group in enumerate(paths.GROUPS):
        for arm, arm_parts in parts.items():
            cells = []
            for p, c in zip(arm_parts, parts[paths.CONTROL], strict=True):
                rows = p.counts[:, g].sum()
                crps = p.crps_block[:, :, g].sum(axis=1) / rows
                base = c.crps_block[:, :, g].sum(axis=1) / rows
                cells.append(
                    f"{p.refit}: sd {crps.std(ddof=1):.4f} d {crps.mean() - base.mean():+.4f}"
                )
            lines.append(f"  {group:5s} {arm:3s} " + "; ".join(cells))


def stage_one_losses(*, lines: list[str]) -> None:
    """Print stage 1's kept, last, and last-minus-best validation loss per arm and refit."""
    lines.append("2. stage 1 validation NLL (nats): kept epoch, last epoch, last minus best epoch")
    for arm in paths.SCORED_ARMS:
        runs = sorted((paths.arm_dir(arm=arm) / "history" / "pre").glob("*.json"))
        by_refit: dict[str, list[tuple[float, float, float, int]]] = {}
        for path in runs:
            record = json.loads(path.read_text())
            vals = [r["val_nll"] for r in record["records"]]
            by_refit.setdefault(record["refit"], []).append(
                (record["kept_val_nll"], vals[-1], vals[-1] - min(vals), record["epochs"])
            )
        for refit, cells in sorted(by_refit.items()):
            kept, last, gap, epochs = (np.mean([c[i] for c in cells]) for i in range(4))
            lines.append(
                f"  arm {arm:2s} {refit}: {len(cells)} runs, kept {kept:.5f}, last {last:.5f}, "
                f"last minus best {gap:+.5f}, mean epochs {epochs:.1f}"
            )


def pf_table(*, lines: list[str]) -> None:
    """Print arm PF's seed SD against arm C's at the same seeds, and the variance share."""
    lines.append("3. arm PF (pre-training fixed at arm C's seed 0) against arm C, seeds 0 to 9")
    refits = list(paths.PF_REFITS)
    try:
        pf = score.load_parts(arm="PF", refits=refits)
        control = score.load_parts(arm="C", refits=refits)
    except FileNotFoundError:
        lines.append("  no arm PF summaries")
        return
    for g, group in enumerate(paths.GROUPS):
        var_pf, var_c = [], []
        for p, c in zip(pf, control, strict=True):
            n = len(p.seeds)
            rows = p.counts[:, g].sum()
            var_pf.append((p.crps_block[:, :, g].sum(axis=1) / rows).var(ddof=1))
            var_c.append((c.crps_block[:n, :, g].sum(axis=1) / rows).var(ddof=1))
        ratio = float(np.sqrt(np.mean(var_pf) / np.mean(var_c)))
        lines.append(
            f"  {group}: PF sd {np.sqrt(np.mean(var_pf)):.4f}, C sd (seeds 0 to 9) "
            f"{np.sqrt(np.mean(var_c)):.4f}, ratio {ratio:.3f}, share of variance carried by "
            f"stages 2 and 3 {ratio**2:.3f}"
        )


def leave_one_primary_out(
    *,
    parts: Mapping[str, list[score.ArmRefit]],
    infos: dict[str, score.RefitRows],
    lines: list[str],
) -> None:
    """Print R and d of each candidate with each Primary of the group left out in turn."""
    lines.append("4. leave-one-Primary-out: R and d (point estimates), per group")
    for arm in paths.CANDIDATES:
        if arm not in parts:
            continue
        for g, group in enumerate(paths.GROUPS):
            members = sorted(
                {int(i) for info in infos.values() for i in info.primary[info.group == g]}
            )
            cells = []
            for left_out in members:
                var_a, var_c, d = [], [], []
                for p, c in zip(parts[arm], parts[paths.CONTROL], strict=True):
                    info = infos[p.refit]
                    keep = [i for i in members if i != left_out]
                    rows = sum(int((info.primary == i).sum()) for i in keep)
                    a = p.primary_sum[:, keep].sum(axis=1) / rows
                    b = c.primary_sum[:, keep].sum(axis=1) / rows
                    var_a.append(a.var(ddof=1))
                    var_c.append(b.var(ddof=1))
                    d.append(a.mean() - b.mean())
                cells.append(
                    f"P{left_out}: R {np.sqrt(np.mean(var_a) / np.mean(var_c)):.3f} "
                    f"d {np.mean(d):+.4f}"
                )
            lines.append(f"  {arm} {group}: " + "; ".join(cells))


def interval_checks(
    *, parts: Mapping[str, list[score.ArmRefit]], args: argparse.Namespace, lines: list[str]
) -> None:
    """Print the 14-day-block and percentile readings beside the BCa intervals."""
    lines.append("5. 14-day blocks and percentile intervals beside the 7-day-block BCa intervals")
    limit = 1.0 if args.smoke else st.NONFINITE_LIMIT
    control = parts[paths.CONTROL]
    seven = score.resamples_for(parts=control, n_resamples=args.resamples)
    for arm in paths.CANDIDATES:
        if arm not in parts:
            continue
        for g, group in enumerate(paths.GROUPS):
            a7 = score.group_data(parts=parts[arm], g=g)
            c7 = score.group_data(parts=control, g=g)
            base = st.contrast(a=a7, c=c7, resamples=seven, level=paths.INTERVAL_LEVEL,
                               label=f"checks {arm} {group} 7-day", keep_boots=True,
                               nonfinite_limit=limit)  # fmt: skip
            a14, c14 = merge_blocks(data=a7), merge_blocks(data=c7)
            fourteen = st.make_resamples(
                n_blocks=[x.shape[1] for x in a14.crps_block],
                n_seeds=[len(p.seeds) for p in control],
                n_sets=[p.served_draw.shape[0] for p in control],
                resamples=args.resamples,
                seed=paths.BOOTSTRAP_SEED,
            )
            wide = st.contrast(a=a14, c=c14, resamples=fourteen, level=paths.INTERVAL_LEVEL,
                               label=f"checks {arm} {group} 14-day",
                               nonfinite_limit=limit)  # fmt: skip
            for name in ("R", "d", "D"):
                boot = base["boots"][name]
                lo, hi = st.percentile_interval(boot=boot, level=paths.INTERVAL_LEVEL)
                if name == "R":
                    lo, hi = float(np.exp(lo)), float(np.exp(hi))
                if name == "D":
                    lo, hi = lo + base["D_multiset_bias"], hi + base["D_multiset_bias"]
                    lines.append(
                        f"  {arm} {group} D multiset bias (D of all 20 seeds minus the mean D of "
                        f"the pre-drawn seed sets, added to both ends): "
                        f"{base['D_multiset_bias']:+.5f}"
                    )
                lines.append(
                    f"  {arm} {group} {name}: BCa 7-day [{base[name + '_lower']:.4f}, "
                    f"{base[name + '_upper']:.4f}]; percentile 7-day [{lo:.4f}, {hi:.4f}]; "
                    f"BCa 14-day [{wide[name + '_lower']:.4f}, {wide[name + '_upper']:.4f}]"
                )


def correlations(*, parts: Mapping[str, list[score.ArmRefit]], lines: list[str]) -> None:
    """Print the Pitman-Morgan tests and the correlation of centred seed scores between arms."""
    lines.append(
        "6. Pitman-Morgan test and correlation of per-seed CRPS between arms and the control"
    )
    for arm in paths.CANDIDATES:
        if arm not in parts:
            continue
        for g, group in enumerate(paths.GROUPS):
            a_all, c_all = [], []
            for p, c in zip(parts[arm], parts[paths.CONTROL], strict=True):
                rows = p.counts[:, g].sum()
                a = p.crps_block[:, :, g].sum(axis=1) / rows
                b = c.crps_block[:, :, g].sum(axis=1) / rows
                a_all.append(a - a.mean())
                c_all.append(b - b.mean())
            x, y = np.concatenate(a_all), np.concatenate(c_all)
            pm = st.pitman_morgan(x=x, y=y)
            lines.append(
                f"  {arm} vs C {group}: correlation {np.corrcoef(x, y)[0, 1]:+.3f}, "
                f"variance ratio {pm['pm_variance_ratio']:.3f}, p {pm['pm_p']:.3f}"
            )


def dropped_rows(*, infos: dict[str, score.RefitRows], lines: list[str]) -> None:
    """Print the contract rows without headline truth at each refit, `substation_zero` apart."""
    lines.append("7. contract rows without headline truth (dropped half-hours), per refit")
    zero = (
        pl.scan_delta(str(score.lib.REPO_DATA_DIR / "NGED" / "cleaned_power_time_series.delta"))
        .filter(pl.col("drop_reason") == "substation_zero")
        .select("time_series_id", valid_time="time")
        .unique()
        .collect()
    )
    for refit, info in infos.items():
        keys = list(score.x667.KEYS)
        missing = info.all_keys.join(info.keys.select(*keys), on=keys, how="anti")
        flagged = missing.join(zero, on=["time_series_id", "valid_time"], how="semi").height
        other = info.n_all - info.n_truth - info.n_short
        lines.append(
            f"  {refit}: {info.n_all:,} contract rows; {info.n_short:,} of D15 and D18 "
            f"(not headline rows); {other:,} without cleaned truth ({other / info.n_all:.2%}); "
            f"of all rows outside the headline, {flagged:,} are substation_zero half-hours"
        )


def median_minus_mean(
    *,
    parts: Mapping[str, list[score.ArmRefit]],
    infos: dict[str, score.RefitRows],
    lines: list[str],
) -> None:
    """Print the 20-seed served median minus mean, per Primary, in points of capacity."""
    lines.append(
        "8. median minus mean of the 20-seed served forecast, per Primary (points of capacity)"
    )
    for arm, arm_parts in parts.items():
        total = sum(p.served_mmm_primary for p in arm_parts)
        rows = sum(np.bincount(infos[p.refit].primary, minlength=16) for p in arm_parts)
        mean = total / np.maximum(rows, 1)
        lines.append(f"  arm {arm}: " + ", ".join(f"{m:+.3f}" for m in mean))


def main() -> None:
    """Write `scores/checks_report.txt`; record any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=paths.RESAMPLES)
    parser.add_argument("--refits", nargs="+", default=list(paths.HELD_IN))
    parser.add_argument("--smoke", action="store_true", help="suppress every number; check only")
    args = parser.parse_args()
    try:
        arms = list(paths.SCORED_ARMS)
        parts: dict[str, list[score.ArmRefit]] = {
            a: score.load_parts(arm=a, refits=args.refits) for a in arms
        }
        infos = {i.refit: i for i in score.build_layout(refits=args.refits, smoke=args.smoke)}
        lines: list[str] = []
        within_refit_table(parts=parts, lines=lines)
        stage_one_losses(lines=lines)
        pf_table(lines=lines)
        leave_one_primary_out(parts=parts, infos=infos, lines=lines)
        interval_checks(parts=parts, args=args, lines=lines)
        correlations(parts=parts, lines=lines)
        dropped_rows(infos=infos, lines=lines)
        median_minus_mean(parts=parts, infos=infos, lines=lines)
        text = "\n".join(lines) + "\n"
        if args.smoke:
            print(f"smoke checks ran: {len(lines)} report lines produced, none printed", flush=True)
            return
        paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
        (paths.SCORE_DIR / "checks_report.txt").write_text(text)
        print(text, flush=True)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="checks", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
