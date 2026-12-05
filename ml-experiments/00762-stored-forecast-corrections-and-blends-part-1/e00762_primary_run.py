"""Experiment 762, test 3: the Primary cold-night calibration pilot, in two stages.

**Test 3 is a pilot and counts toward no verdict.** The plan is in
`docs/ml-experiments/00762-stored-forecast-corrections-and-blends-part-1/result.md`. P0 is the
20-seed served forecast of experiment 754's control C (10 seeds at the held-out 2026-08 refit), T1
is the cold-night shift and lower-band widening, and T2 is experiment 500's 28-day trailing median
residual (see `e00762_primary_calib`). The stratum is defined from the forecast: the sun more than 5
degrees below the horizon and the ensemble-mean forecast 2 m temperature at most 3 degrees Celsius,
with the weight ramping from 5 degrees. **If the forecast temperature cannot be read, the stage
stops: it never falls back to the outcome-defined mask by itself.** The outcome-defined slice of
experiment 754 (`cold_nights`, ERA5 at the valid time) is reported beside the forecast-defined one.

**Stage `prepare`** streams one refit at a time (the seeds of experiment 754's control C, the
truth, the forecast temperature, and the T2 shifts) into a pack file of the refit:

    python e00762_primary_run.py prepare --refits 2025-11 2026-02 2026-04 2026-06

**Stage `score`** reads the packs only. It fits T1 walk-forward (refit k on the refits before k;
2025-11 is fit-only), runs the perturbation checks and the reproduction gate against experiment
754's stored summaries, scores P0, T1, and T2 at the development refits, and prints and writes the
readouts K1 and K2 for both groups, each refit alone, the share of readings below the q01 forecast
on cold nights, intervals from 7-day origin blocks (`e00754_common.BLOCK_DAYS`; the plan page says
5-day blocks), and the leave-one-refit-out cross-fit (labelled not walk-forward):

    python e00762_primary_run.py score

**The held-out 2026-08 refit** is read and scored only when `--marker FILE` names a file that holds
the hash of a commit that is an ancestor of HEAD, the commit with the development verdict:

    python e00762_primary_run.py score --refits 2026-08 --marker path/to/marker

Run with `DATA_PATH_INTERNAL` set and the folders of `pythonpath_folders.txt` of experiment 754 on
`PYTHONPATH`. Set `E762_ROOT` to write elsewhere, as a smoke run does.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import e00754_common as paths  # ty: ignore[unresolved-import]
import e00762_gate as gate
import e00762_primary_calib as calib
import e00762_primary_inputs as inputs
import numpy as np
import polars as pl

HELD_IN: Final[tuple[str, ...]] = paths.HELD_IN
DEVELOPMENT_SCORED: Final[tuple[str, ...]] = ("2026-02", "2026-04", "2026-06")
"""The refits that the development verdict is read at. 2025-11 is fit-only."""
GROUP_NAMES: Final[tuple[str, str]] = ("six", "eight")
VARIANTS: Final[tuple[str, str]] = ("T1", "T2")
STRATA: Final[tuple[str, ...]] = ("cold_forecast", "cold_outcome", "ramp", "all")
INTERVAL_LEVEL: Final[float] = 95.0
RESAMPLES: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 762
GATE_RELATIVE_TOLERANCE: Final[float] = 1e-3
"""The largest relative difference of a group's P0 CRPS sum from experiment 754's stored sum."""


def require_marker(*, marker: Path | None) -> None:
    """Raise `PermissionError` unless the marker passes `e00762_gate.require_marker_commit`.

    The development report that must exist is the development readouts table.
    """
    try:
        gate.require_marker_commit(
            marker=marker,
            code_dir=Path(__file__).resolve().parent,
            report_file=inputs.REPORT_DIR / "readouts_development.csv",
        )
    except gate.GateError as error:
        raise PermissionError(str(error)) from error


def seeds_for(*, refit: str, limit: int | None) -> list[int]:
    """Return the seeds of arm C at a refit, the first `limit` of them in a smoke run."""
    seeds = list(paths.seeds_of(arm=paths.CONTROL, refit=refit))
    return seeds if limit is None else seeds[:limit]


# ------------------------------------------------------------------------------ prepare


def prepare(*, refits: Sequence[str], seed_limit: int | None, marker: Path | None) -> None:
    """Write one pack per refit, streaming the seeds of one refit at a time."""
    import e00754_score as sc  # ty: ignore[unresolved-import]

    if paths.HELD_OUT in refits:
        require_marker(marker=marker)
    layout = sc.build_layout(refits=list(refits), smoke=False)
    for info in layout:
        seeds = seeds_for(refit=info.refit, limit=seed_limit)
        q, crossed = sc.load_seeds(arm=paths.CONTROL, info=info, seeds=seeds)
        served = sc.served_of(q=q)
        del q
        check = calib.crps_rows(y=info.y, q=served)
        if not np.allclose(check, sc.crps_rows(y=info.y, q=served)):
            msg = "the CRPS of e00762_primary_calib differs from experiment 754's"
            raise AssertionError(msg)
        elevation, era5 = inputs.outcome_context(keys=info.keys)
        outcome = (elevation < calib.NIGHT_ELEVATION_DEG) & (era5 <= 3.0)
        if not np.array_equal(outcome, info.masks["cold_nights"]):
            msg = f"{info.refit}: the context join disagrees with experiment 754's cold_nights mask"
            raise AssertionError(msg)
        temperature = inputs.ens_mean_temperature(keys=info.keys)
        keys = info.keys
        series = keys["time_series_id"].to_numpy().astype(np.int64)
        origin_s = keys["power_fcst_init_time"].dt.epoch("s").to_numpy().astype(np.int64)
        valid_s = keys["valid_time"].dt.epoch("s").to_numpy().astype(np.int64)
        shift = calib.t2_shifts(
            series=series,
            origin_s=origin_s,
            valid_s=valid_s,
            y=info.y,
            median=served[:, calib.MEDIAN_INDEX],
            first_origin_s=int(origin_s.min()),
        )
        weight = calib.cold_weight(temperature_c=temperature, elevation_deg=elevation)
        pack = inputs.Pack(
            refit=info.refit,
            seeds=len(seeds),
            series=series,
            origin_s=origin_s,
            valid_s=valid_s,
            y=info.y,
            scale=info.scale,
            group=info.group,
            primary=info.primary,
            block=info.block,
            lead_days=info.lead_days.astype(np.float32),
            served=served,
            forecast_temperature_c=temperature,
            era5_temperature_c=era5,
            elevation_deg=elevation,
            outcome_cold=outcome,
            t2_shift=shift,
        )
        if np.isnan(temperature).any():
            msg = f"{info.refit}: some rows have no ensemble-mean forecast temperature"
            raise ValueError(msg)
        path = inputs.save_pack(pack=pack)
        print(
            f"pack {info.refit}: {len(seeds)} seeds, {len(series):,} rows, {crossed} crossed rows, "
            f"{int(np.isnan(temperature).sum())} rows without a forecast temperature, "
            f"{int((weight >= 1).sum()):,} forecast-cold rows, "
            f"{int((weight > 0).sum()):,} ramp rows, "
            f"{int(outcome.sum()):,} outcome-cold rows -> {path}",
            flush=True,
        )


# ------------------------------------------------------------------------------ score


def cold_rows_of(*, pack: inputs.Pack, index: int) -> calib.ColdRows:
    """Return a pack's rows with a cold-night weight above 0 (the rows T1 is fitted on)."""
    weight = calib.cold_weight(
        temperature_c=pack.forecast_temperature_c, elevation_deg=pack.elevation_deg
    )
    keep = weight > 0.0
    return calib.ColdRows(
        refit_index=index,
        y=pack.y[keep],
        served=pack.served[keep],
        weight=weight[keep],
        group=pack.group[keep],
        valid_s=pack.valid_s[keep],
    )


def apply_params(*, pack: inputs.Pack, params: dict[int, calib.T1Params]) -> np.ndarray:
    """Return the T1 forecast of every row of a pack, each group with its own pair."""
    weight = calib.cold_weight(
        temperature_c=pack.forecast_temperature_c, elevation_deg=pack.elevation_deg
    )
    out = pack.served.copy()
    for g, p in params.items():
        rows = pack.group == g
        out[rows] = calib.apply_t1(
            q=pack.served[rows], weight=weight[rows], shift=p.shift, factor=p.factor
        )
    return out


def strata_masks(*, pack: inputs.Pack) -> dict[str, np.ndarray]:
    """Return the row masks of the four strata of one pack."""
    weight = calib.cold_weight(
        temperature_c=pack.forecast_temperature_c, elevation_deg=pack.elevation_deg
    )
    return {
        "cold_forecast": weight >= 1.0,
        "cold_outcome": pack.outcome_cold,
        "ramp": weight > 0.0,
        "all": np.ones(len(weight), dtype=bool),
    }


def reproduction_gate(*, packs: dict[str, inputs.Pack]) -> list[dict[str, object]]:
    """Compare each pack's P0 CRPS sum per group with experiment 754's stored served-block sums."""
    import e00754_score as sc  # ty: ignore[unresolved-import]

    out: list[dict[str, object]] = []
    for refit, pack in packs.items():
        full = pack.seeds == len(paths.seeds_of(arm=paths.CONTROL, refit=refit))
        stored_file = sc.summary_path(arm=paths.CONTROL, refit=refit)
        row: dict[str, object] = {"refit": refit, "seeds": pack.seeds, "status": "not checked"}
        if full and stored_file.exists():
            part = sc.load_parts(arm=paths.CONTROL, refits=[refit])[0]
            stored = part.served_block.sum(axis=0)
            mine = np.array(
                [
                    float(calib.crps_rows(y=pack.y, q=pack.served)[pack.group == g].sum())
                    for g in (0, 1)
                ]
            )
            relative = np.abs(mine - stored) / np.maximum(np.abs(stored), 1e-9)
            row |= {
                "status": "pass" if (relative < GATE_RELATIVE_TOLERANCE).all() else "FAIL",
                "relative_difference_six": float(relative[0]),
                "relative_difference_eight": float(relative[1]),
            }
        elif not full:
            row["status"] = "not checked (fewer seeds than the stored summary)"
        else:
            row["status"] = f"not checked (no stored summary at {stored_file})"
        out.append(row)
    return out


def walk_forward_params(
    *, packs: dict[str, inputs.Pack], order: Sequence[str], refit: str
) -> dict[int, calib.T1Params]:
    """Fit T1 for a refit on the refits before it, and run perturbation check (b) on the way."""
    cold = [cold_rows_of(pack=packs[r], index=i) for i, r in enumerate(order)]
    k = order.index(refit)
    first_origin_s = int(packs[refit].origin_s.min())
    params: dict[int, calib.T1Params] = {}
    for g in (0, 1):
        calib.assert_fit_ignores_future(
            packs=cold, refit_index=k, first_origin_s=first_origin_s, group=g
        )
        params[g] = calib.fit_t1_for_refit(
            packs=cold, refit_index=k, first_origin_s=first_origin_s, group=g
        )
    return params


def check_t2_causal(*, pack: inputs.Pack) -> None:
    """Run perturbation check (a) on the middle origin of a pack."""
    origins = np.unique(pack.origin_s)
    calib.assert_shift_ignores_recent_readings(
        series=pack.series,
        origin_s=pack.origin_s,
        valid_s=pack.valid_s,
        y=pack.y,
        median=pack.served[:, calib.MEDIAN_INDEX],
        first_origin_s=int(origins.min()),
        target_origin_s=int(origins[len(origins) // 2]),
    )


def readout_rows(
    *,
    label: str,
    variant: str,
    packs: dict[str, inputs.Pack],
    scored: Sequence[str],
    forecasts: dict[str, np.ndarray],
    resamples: int,
) -> list[dict[str, object]]:
    """Return the readout rows of a variant against P0: per group, stratum, and refit and pooled.

    The interval resamples the 7-day origin blocks of each refit. `below_q01_*` is the share of
    readings below the q01 forecast of P0 and of the variant (about 0.01 if q01 is calibrated).
    """
    rows: list[dict[str, object]] = []
    for g, group_name in enumerate(GROUP_NAMES):
        for stratum in STRATA:
            for refit in (*scored, "pooled"):
                members = scored if refit == "pooled" else [refit]
                sums, counts = [], []
                cover = {"P0": [0.0, 0.0], variant: [0.0, 0.0]}
                for r in members:
                    pack = packs[r]
                    mask = strata_masks(pack=pack)[stratum] & (pack.group == g)
                    p0 = calib.crps_rows(y=pack.y, q=pack.served)
                    new = calib.crps_rows(y=pack.y, q=forecasts[r])
                    nb = int(pack.block.max()) + 1
                    s, c = calib.block_sums(
                        values=new - p0, mask=mask, block=pack.block, n_blocks=nb
                    )
                    sums.append(s)
                    counts.append(c)
                    for name, q in (("P0", pack.served), (variant, forecasts[r])):
                        cover[name][0] += float((pack.y[mask] <= q[mask, 0]).sum())
                        cover[name][1] += float(mask.sum())
                point, low, high = calib.block_interval(
                    sums=sums,
                    counts=counts,
                    level=INTERVAL_LEVEL,
                    resamples=resamples,
                    seed=BOOTSTRAP_SEED,
                )
                n_rows = int(sum(c.sum() for c in counts))
                rows.append(
                    {
                        "label": label,
                        "variant": variant,
                        "group": group_name,
                        "stratum": stratum,
                        "refit": refit,
                        "rows": n_rows,
                        "crps_change": point,
                        "low": low,
                        "high": high,
                        "below_q01_p0": cover["P0"][0] / max(cover["P0"][1], 1.0),
                        "below_q01_new": cover[variant][0] / max(cover[variant][1], 1.0),
                    }
                )
    return rows


def score(*, refits: Sequence[str], marker: Path | None, resamples: int) -> None:
    """Fit, check, score, and write the readouts of the development (or the held-out) refits."""
    held_out = paths.HELD_OUT in refits
    if held_out:
        require_marker(marker=marker)
    order = [
        r for r in (*HELD_IN, paths.HELD_OUT) if r in refits or _needed(refit=r, scored=refits)
    ]
    packs = {r: inputs.load_pack(refit=r) for r in order}
    scored = [r for r in order if r in refits]
    gate = reproduction_gate(packs=packs)
    print(json.dumps(gate, indent=1), flush=True)
    if any(row["status"] == "FAIL" for row in gate):
        msg = "the reproduction gate failed: the plan's verdict for test 3 is `invalid`"
        raise AssertionError(msg)
    params = {r: walk_forward_params(packs=packs, order=order, refit=r) for r in scored}
    t1 = {r: apply_params(pack=packs[r], params=params[r]) for r in scored}
    t2 = {
        r: np.sort(packs[r].served + packs[r].t2_shift[:, None], axis=1).astype(np.float32)
        for r in scored
    }
    for r in scored:
        check_t2_causal(pack=packs[r])
    table = [
        *readout_rows(
            label="walk-forward",
            variant="T1",
            packs=packs,
            scored=scored,
            forecasts=t1,
            resamples=resamples,
        ),
        *readout_rows(
            label="walk-forward",
            variant="T2",
            packs=packs,
            scored=scored,
            forecasts=t2,
            resamples=resamples,
        ),
    ]
    cross = cross_fit_rows(packs=packs, order=order, resamples=resamples)
    write_outputs(
        packs=packs,
        scored=scored,
        params=params,
        t1=t1,
        t2=t2,
        table=[*table, *cross[0]],
        cross_params=cross[1],
        gate=gate,
        tag="heldout" if held_out else "development",
    )


def _needed(*, refit: str, scored: Sequence[str]) -> bool:
    """Return whether a held-in refit is a scored refit or one that a scored refit is fitted on."""
    return refit in HELD_IN and any(
        _rank(refit=s) > _rank(refit=refit) or refit == s for s in scored
    )


def _rank(*, refit: str) -> int:
    """Return the position of a refit in time order."""
    return [*HELD_IN, paths.HELD_OUT].index(refit)


def cross_fit_rows(
    *, packs: dict[str, inputs.Pack], order: Sequence[str], resamples: int
) -> tuple[list[dict[str, object]], dict[str, dict[int, calib.T1Params]]]:
    """Return the leave-one-refit-out readouts of T1 over the held-in refits whose packs exist.

    This is not walk-forward: each refit is scored with a pair fitted on every other held-in refit,
    later ones included, to show how large the effect could be.
    """
    held_in = [r for r in order if r in HELD_IN]
    if len(held_in) < 2:
        return [], {}
    cold = [cold_rows_of(pack=packs[r], index=i) for i, r in enumerate(held_in)]
    cross_params: dict[str, dict[int, calib.T1Params]] = {}
    for i, r in enumerate(held_in):
        cross_params[r] = {g: calib.fit_t1_cross(packs=cold, held_in=i, group=g) for g in (0, 1)}
    forecasts = {r: apply_params(pack=packs[r], params=cross_params[r]) for r in held_in}
    rows = readout_rows(
        label="leave-one-refit-out cross-fit (NOT walk-forward)",
        variant="T1",
        packs=packs,
        scored=held_in,
        forecasts=forecasts,
        resamples=resamples,
    )
    return rows, cross_params


def write_outputs(
    *,
    packs: dict[str, inputs.Pack],
    scored: Sequence[str],
    params: dict[str, dict[int, calib.T1Params]],
    t1: dict[str, np.ndarray],
    t2: dict[str, np.ndarray],
    table: list[dict[str, object]],
    cross_params: dict[str, dict[int, calib.T1Params]],
    gate: list[dict[str, object]],
    tag: str,
) -> None:
    """Print the readouts and write the table, the fitted pairs, and the per-row scores."""
    inputs.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(table)
    frame.write_csv(inputs.REPORT_DIR / f"readouts_{tag}.csv")
    fitted = [
        {
            "label": label,
            "refit": r,
            "group": GROUP_NAMES[g],
            "factor": p.factor,
            "shift_points": p.shift,
            "fit_rows": p.rows,
            "fitted": p.fitted,
            **p.at_bound(),
        }
        for label, source in (
            ("walk-forward", params),
            ("cross-fit (NOT walk-forward)", cross_params),
        )
        for r, per_group in source.items()
        for g, p in per_group.items()
    ]
    (inputs.REPORT_DIR / f"parameters_{tag}.json").write_text(json.dumps(fitted, indent=1))
    (inputs.REPORT_DIR / f"gate_{tag}.json").write_text(json.dumps(gate, indent=1))
    for r in scored:
        pack = packs[r]
        pl.DataFrame(
            {
                "time_series_id": pack.series,
                "power_fcst_init_time_s": pack.origin_s,
                "valid_time_s": pack.valid_s,
                "group": pack.group,
                "crps_p0": calib.crps_rows(y=pack.y, q=pack.served),
                "crps_t1": calib.crps_rows(y=pack.y, q=t1[r]),
                "crps_t2": calib.crps_rows(y=pack.y, q=t2[r]),
            }
        ).write_parquet(inputs.REPORT_DIR / f"rows_{tag}_{r}.parquet")
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, fmt_str_lengths=60, float_precision=4
    ):
        print("\nFitted pairs (factor f on the lower bands, shift m in points of capacity)")
        print(pl.DataFrame(fitted))
        print("\nReadouts: CRPS change (variant minus P0, points of capacity), 95% block interval")
        print(frame)
    print(f"\nwritten to {inputs.REPORT_DIR}", flush=True)


# ------------------------------------------------------------------------------ command line


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare", help="stream the seeds of each refit into a pack")
    prep.add_argument("--refits", nargs="+", default=list(HELD_IN))
    prep.add_argument("--seeds", type=int, default=None, help="use only the first N seeds (smoke)")
    prep.add_argument("--marker", type=Path, default=None)
    scoring = sub.add_parser("score", help="fit, check, and score from the packs")
    scoring.add_argument("--refits", nargs="+", default=list(DEVELOPMENT_SCORED))
    scoring.add_argument("--marker", type=Path, default=None)
    scoring.add_argument("--resamples", type=int, default=RESAMPLES)
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        prepare(refits=args.refits, seed_limit=args.seeds, marker=args.marker)
    else:
        score(refits=args.refits, marker=args.marker, resamples=args.resamples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
