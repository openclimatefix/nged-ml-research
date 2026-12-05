"""Score experiment 765's solar arm SR20 against arm PM20 by the decision rule of its front matter.

The estimand is the served forecast: the mean of an arm's seeds' quantiles, level by level, sorted,
then the night clamp. Every number is printed in the order the decision rule needs, and every
number before this script's final run is interim. The statistical machinery is experiment 745's
(`e00745_score`, `e00745_gate`, `e00745_kinks`), imported and never copied; this script chooses the
arms, the seeds, and the verdict mapping.

**Arms and seeds.** SR20 is fitted here (seeds 100 to 119). PM20, C20, and IX20 are experiment
745's stored arms PM30, C30, and IX30 restricted to seeds 100 to 119, so the seed numbers pair;
PM30 is the full thirty seeds. The rows are experiment 745's: the daylight half-hours of arm PM
(sun above the horizon at the midpoint) with a valid time before 2026-07-01.

**Deciding contrast.** D = SR20 minus PM20 in overall CRPS, points of capacity, one-sided 95%,
from 2,000 seed draws (twenty seed indices with replacement, the same in both arms) and 40,000
resamples pairing a stored draw with a draw of 14-day blocks of origins; the interval is centred
on D. L is the lower end of the two-sided 90% interval and U its upper end. Secondary contrasts
(normalised MAE of the median, CRPS by lead band) use the same resamples at two-sided 99% against
M scaled by PM20's ratio of that metric to its overall CRPS. The placebo is SR20's seeds 100 to
109 against 110 to 119 (each half's seeds drawn independently, two-sided 95%).

**Verdict, first match:** (b) the placebo interval excludes zero: `inconclusive`; (c) L >= M:
`refuted`; (d) U >= M: `inconclusive`; (e) U < M: `supported`, or `partly supported` when a
secondary contrast's lower end is at or above its scaled margin. No step statistic enters the
verdict.

**Step screen** (decides nothing). Experiment 745's paired gate (`e00745_gate.paired_gate`) for
SR20 against IX20, SR20 against PM20, PM20 against IX20, and the positive control C20 against IX20,
with seed terms from `e00745_gate.permutation_terms` over 200 random matched splits of the pooled
twenty-and-twenty seeds (ten of each arm per mix; the pair's own arms for each pair), then each
arm's own R_edge, corner excess K, and 2K/L from `e00745_kinks`.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        .venv/bin/python ml-experiments/00765-*/e00765_score.py [--smoke]
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_score as e743  # ty: ignore[unresolved-import]
import e00745_gate as gate  # ty: ignore[unresolved-import]
import e00745_kinks as kinks  # ty: ignore[unresolved-import]
import e00745_score as s745  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_export as export
import e00765_fitting as fitting
import numpy as np
import polars as pl

ARMS: Final[dict[str, tuple[str, tuple[int, ...]]]] = {
    "SR20": ("SR20", paths.SR_SEEDS),
    "PM20": ("PM30", paths.SR_SEEDS),
    "IX20": ("IX30", paths.SR_SEEDS),
    "C20": ("C30", paths.SR_SEEDS),
    "PM30": ("PM30", paths.SOLAR_SEEDS),
}
"""Scored name to the fitted arm whose files it reads, and the seeds it uses."""
CUBE_ARMS: Final[tuple[str, ...]] = ("SR20", "PM20", "IX20", "C20", "PM30")
RANDOM_SEED: Final[int] = 765
HEADLINE_ROWS: Final[int] = 434_600
"""Experiment 745's headline row count, which this experiment reuses."""
MARGIN: Final[float] = s745.MARGIN
WORK_DIR: Final[Path] = paths.DATA_DIR / "score_work"
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00765_common.py",
    paths.CODE_DIR / "e00765_export.py",
    paths.CODE_DIR / "e00765_fitting.py",
    Path(s745.__file__),
    Path(gate.__file__),
    Path(kinks.__file__),
    Path(e742.__file__),
    Path(e743.__file__),
)

paths.require_attributes(
    required={
        s745: (
            "seed_cube",
            "scoring_of",
            "counts_of",
            "draw_difference",
            "resample",
            "contrast_table",
            "block_metric_sums",
            "rule_c_onwards",
            "print_paired",
            "kinks_summary",
            "METRICS",
            "BAND_LABELS",
            "KEYS",
            "SEED_DRAWS",
            "RESAMPLES",
        ),
        kinks: ("BANDS",),
        gate: ("paired_gate", "seed_knots", "permutation_terms", "PERMUTATION_SPLITS", "REGIMES"),
        e743: ("seed_forecasts",),
        e742: ("scored_rows",),
    }
)


def seeds_of(*, name: str) -> tuple[int, ...]:
    """Return a scored arm's seeds: its own, or in a smoke test the seeds SR20 has fitted."""
    if not SMOKE_SEEDS:
        return ARMS[name][1]
    return tuple(s for s in ARMS[name][1] if s in SMOKE_SEEDS)


SMOKE_SEEDS: set[int] = set()
"""Filled in a smoke test with the seeds that arm SR20's fit files hold."""


def fit_files(*, name: str) -> list[Path]:
    """Return the fit files of a scored arm: its fitted arm's files, only its seeds."""
    real, _ = ARMS[name]
    seeds = seeds_of(name=name)
    files = sorted(paths.fit_dir(arm=real).glob("refit=*_seed=*.parquet"))
    return [p for p in files if int(p.stem.split("seed=")[1]) in seeds]


def served(*, name: str, seeds: tuple[int, ...] | None = None, smoke: bool) -> pl.DataFrame:
    """Return the served forecast of a scored arm, optionally of a subset of its seeds."""
    real, _ = ARMS[name]
    keep = seeds_of(name=name) if seeds is None else seeds
    files = [
        p
        for p in sorted(paths.fit_dir(arm=real).glob("refit=*_seed=*.parquet"))
        if int(p.stem.split("seed=")[1]) in keep
    ]
    spec = paths.SOLAR_ARMS[real]  # ty: ignore[invalid-argument-type]
    flags = export.daylight_flags(
        folder=paths.solar_inputs_dir(inputs=spec.inputs), column=spec.daylight
    )
    return export.served_solar(files=files, flags=flags, full_year=not smoke)


def headline_rows(*, frames: dict[str, pl.DataFrame], smoke: bool) -> pl.DataFrame:
    """Return the headline rows with each served arm's per-row losses, reference C20."""
    flags = export.daylight_flags(folder=paths.solar_inputs_dir(inputs="PM"), column="daylight")
    flags = flags.with_columns(pl.col("time_series_id").cast(pl.Int8))
    others = {k: v for k, v in frames.items() if k != "C20"}
    refits = sorted(set(solar_fit.REFITS)) if not smoke else [frames["C20"]["nwp_init_time"].min()]
    rows = e742.scored_rows(reference=frames["C20"], arms=others, flags=flags, refits=refits)
    return rows.filter(pl.col("headline")).rename(
        {"14-day block": "block"}
        | {f"{m}_ref": f"{m}_C20" for m in ("score", "mae_median", "inside", "above", "below")}
    )


def seed_frame(*, name: str, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's quantiles (MW) on the headline rows, sorted, night-zeroed."""
    origins = rows.select("time_series_id", "nwp_init_time").unique()
    return e743.seed_forecasts(files=fit_files(name=name), origins=origins)


def contrast(
    *,
    new: np.ndarray,
    old: np.ndarray,
    scoring: object,
    counts: np.ndarray,
    paired: bool,
    draws: int,
    resamples: int,
    generator: np.random.Generator,
    low: float,
    high: float,
) -> pl.DataFrame:
    """Return one contrast's table of metrics with its interval."""
    full, sums = s745.draw_difference(
        new=new, old=old, scoring=scoring, draws=draws, paired=paired, generator=generator
    )
    values = s745.resample(
        full=full,
        sums=sums,
        counts=counts,
        n_seeds=min(new.shape[1], old.shape[1]),
        resamples=resamples,
        generator=generator,
    )
    return s745.contrast_table(full=full, values=values, counts=counts, low=low, high=high)


def write_served(*, frame: pl.DataFrame, name: str) -> Path:
    """Write a served frame to the scorer's working folder, for `e00745_kinks.load_knots`."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    path = WORK_DIR / f"{name}.parquet"
    frame.write_parquet(path)
    return path


def screen(*, frames: dict[str, pl.DataFrame], smoke: bool) -> dict[str, object]:
    """Print and return the step screen: paired gates, own R_edge, K, and 2K/L."""
    started = time.time()
    order = ("SR20", "PM20", "IX20")
    seeds = {n: seeds_of(name=n) for n in order}
    knots = gate.seed_knots(
        frames=(served(name=n, seeds=(s,), smoke=smoke) for n in order for s in seeds[n]),
        solar=True,
    )
    sizes = [len(seeds[n]) for n in order]
    offsets = np.cumsum([0, *sizes])
    group = {n: np.arange(offsets[i], offsets[i + 1]) for i, n in enumerate(order)}
    report: dict[str, object] = {}
    terms_by_pair = {}
    for new, ref in (("SR20", "IX20"), ("SR20", "PM20"), ("PM20", "IX20")):
        joint = gate.permutation_terms(knots=knots, groups=[group[new], group[ref]])
        terms_by_pair[(new, ref)] = joint.terms
        print(
            f"\nseed terms for {new} against {ref}: T = {joint.multiplier:.3f}; cells and "
            f"criteria on a fallback scale: {'; '.join(joint.fallbacks) or 'none'} "
            f"({time.time() - started:.0f} s)"
        )
    pairs = (
        ("SR20", "IX20", "SR20", "IX20"),
        ("SR20", "PM20", "SR20", "PM20"),
        ("PM20", "IX20", "PM20", "IX20"),
        ("C20", "IX20", "PM20", "IX20"),
    )
    for new, ref, t_new, t_ref in pairs:
        result = gate.paired_gate(
            new=frames[new],
            ref=frames[ref],
            halves=None,
            solar=True,
            label=f"screen {new} {ref}",
            seed_terms=terms_by_pair[(t_new, t_ref)],
        )
        title = "positive control, gates nothing" if new == "C20" else "screen"
        print(f"\n## Step {title}: {new} against {ref} (seed terms of {t_new} against {t_ref})")
        s745.print_paired(cells=result)
        passed = sum(bool(c["passes"]) for c in result.values())
        print(f"{new} against {ref}: {passed} of {len(result)} cells pass")
        report[f"{new} vs {ref}"] = result
    zero = frames["SR20"].with_columns(pl.lit(0.0).alias(q) for q in common.QUANTILES)
    print("\n## Own steps and corners (R_edge from the paired gate against a zero forecast)")
    alone = {}
    for name in ("SR20", "PM20", "C20", "IX20"):
        cells = gate.paired_gate(
            new=frames[name], ref=zero, halves=None, solar=True, label=f"alone {name}"
        )
        alone[name] = cells
        print(
            f"{name}: "
            + "; ".join(f"{k} R_edge {c['R_delta_edge']:+.3f}" for k, c in cells.items())
        )
    report["alone"] = alone
    kink = {}
    for name in ("SR20", "PM20", "C20", "IX20"):
        path = write_served(frame=frames[name], name=name)
        for band in kinks.BANDS:
            for regime in gate.REGIMES:
                summary = s745.kinks_summary(
                    path=path, technology="solar", band=band, regime=regime
                )
                kink[f"{name} {band} {regime}"] = summary
                length = float(summary["L_edge_f"])  # ty: ignore[invalid-argument-type]
                k_max = float(summary["Ef_K_edge_max"])  # ty: ignore[invalid-argument-type]
                print(
                    f"{name} {band} {regime}: Ef_K_edge {summary['Ef_K_edge']:+.3f} "
                    f"[{summary['Ef_K_edge_lo']:+.3f}, {summary['Ef_K_edge_hi']:+.3f}], largest "
                    f"{k_max:+.3f} at {summary['Ef_K_edge_max_at']}, "
                    f"2K/L {2 * k_max / length:.2f}, "
                    f"Ef_H_edge {summary['Ef_H_edge']:+.3f}, R_edge {summary['Ef_R_edge']:+.3f}"
                )
    report["kinks"] = kink
    return report


def main() -> None:  # noqa: PLR0915 - one linear report
    """Score SR20 against PM20 and print the report in the order of the decision rule."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        SMOKE_SEEDS.update(
            int(p.stem.split("seed=")[1])
            for p in paths.fit_dir(arm="SR20").glob("refit=*_seed=*.parquet")
        )
    out = paths.DATA_DIR / "scores" / f"solar{'_smoke' if args.smoke else ''}.json"
    files = [f for name in ARMS for f in fit_files(name=name)]
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"smoke={args.smoke} screen={not args.no_screen}"
        + fitting.files_digest(files=files),
    )
    if not paths.claim(path=out, stamp=stamp):
        print(f"{out} exists with a matching stamp", flush=True)
        return
    draws, resamples = (20, 400) if args.smoke else (s745.SEED_DRAWS, s745.RESAMPLES)
    started = time.time()
    frames = {name: served(name=name, smoke=args.smoke) for name in ARMS}
    rows = headline_rows(frames=frames, smoke=args.smoke).sort(s745.KEYS)
    print(f"solar: {rows.height:,} headline rows, {time.time() - started:.0f} s")
    if not args.smoke and rows.height != HEADLINE_ROWS:
        msg = f"{rows.height} headline rows, not experiment 745's {HEADLINE_ROWS}"
        raise AssertionError(msg)
    if rows.height == 0:
        msg = "no headline rows: the smoke refit must be one of the stored refits"
        raise AssertionError(msg)
    print("\n## Served forecasts, headline rows, points of capacity")
    names = [*frames, "clim"]
    arm_table = pl.DataFrame(
        {
            "arm": names,
            "crps": [float(rows[f"score_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
            "mae_median": [float(rows[f"mae_median_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
            "q05-q95 coverage": [float(rows[f"inside_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
            "above q99": [float(rows[f"above_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
            "below q01": [float(rows[f"below_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
        }
    ).with_columns(skill=1 - pl.col("crps") / float(rows["score_clim"].mean()))  # ty: ignore[invalid-argument-type]
    print(arm_table)

    scoring = s745.scoring_of(rows)
    counts = s745.counts_of(scoring)
    cubes = {}
    for name in CUBE_ARMS:
        cube = s745.seed_cube(
            frame=seed_frame(name=name, rows=rows), rows=rows, seeds=seeds_of(name=name)
        )
        cubes[name] = cube
        served_crps = float(
            s745.block_metric_sums(quantiles=cube.mean(axis=1), scoring=scoring)[0].sum()
            / counts[0].sum()
        )
        stored = float(rows[f"score_{name}"].mean())  # ty: ignore[invalid-argument-type]
        print(f"{name}: cube's served CRPS {served_crps:.6f} against the export's {stored:.6f}")
        if abs(served_crps - stored) > 1e-4:
            msg = f"{name}: the seed cube does not reproduce the served forecast's CRPS"
            raise AssertionError(msg)
    generator = np.random.default_rng(RANDOM_SEED)
    kwargs: dict[str, Any] = {
        "scoring": scoring,
        "counts": counts,
        "draws": draws,
        "resamples": resamples,
    }

    full, sums = s745.draw_difference(
        new=cubes["SR20"],
        old=cubes["PM20"],
        scoring=scoring,
        draws=draws,
        paired=True,
        generator=generator,
    )
    values = s745.resample(
        full=full,
        sums=sums,
        counts=counts,
        n_seeds=cubes["SR20"].shape[1],
        resamples=resamples,
        generator=generator,
    )
    one = s745.contrast_table(full=full, values=values, counts=counts, low=5.0, high=95.0)
    wide = s745.contrast_table(full=full, values=values, counts=counts, low=0.5, high=99.5)
    deciding = one.row(0, named=True)
    # L is the lower end of the two-sided 90% interval, which is the lower end of (5, 95).
    print(
        print(
            "\n## Deciding contrast SR20 - PM20, overall CRPS, one-sided 95% (L and U: 90% interval)"
        )
    )
    print(one.head(1))
    pm_crps = float(rows["score_PM20"].mean())  # ty: ignore[invalid-argument-type]
    scaled = {}
    for m, name in enumerate(s745.METRICS[1:], start=1):
        column = "mae_median" if name == "mae" else "score"
        scaled[name] = (
            MARGIN
            * float(rows[f"{column}_PM20"].filter(pl.Series(scoring.masks[m])).mean())  # ty: ignore[invalid-argument-type]
            / pm_crps
        )
    secondary = wide.tail(len(s745.METRICS) - 1).with_columns(
        scaled_margin=pl.Series([scaled[m] for m in s745.METRICS[1:]])
    )
    print("\n## Secondary contrasts, two-sided 99%, against M scaled by PM20's ratio")
    print(secondary)
    partly = secondary.filter(pl.col("lower") >= pl.col("scaled_margin"))["metric"].to_list()

    def placebo_of(name: str) -> pl.DataFrame:
        cube = cubes[name]
        half = cube.shape[1] // 2
        return contrast(
            new=cube[:, :half], old=cube[:, half:], paired=False, generator=generator,
            low=2.5, high=97.5, **kwargs,
        ).head(1)  # fmt: skip

    placebo = placebo_of("SR20")
    print("\n## Placebo: SR20's seeds 100-109 against 110-119, two-sided 95%")
    print(placebo)
    print("PM20's halves beside it (reported, decides nothing):")
    print(placebo_of("PM20"))
    placebo_ok = bool(placebo["lower"][0] <= 0.0 <= placebo["upper"][0])

    extra = {}
    for new, old, paired, label in (
        ("SR20", "PM30", False, "SR20 - PM30 (twenty seeds against thirty, independent draws)"),
        ("PM20", "C20", True, "PM20 - C20 (experiment 745's contrast at twenty seeds)"),
        ("PM20", "IX20", True, "PM20 - IX20"),
        ("SR20", "IX20", True, "SR20 - IX20"),
    ):
        result = contrast(
            new=cubes[new], old=cubes[old], paired=paired, generator=generator,
            low=2.5, high=97.5, **kwargs,
        )  # fmt: skip
        extra[label] = result.row(0, named=True)
        print(f"\n## {label}, two-sided 95% (decides nothing)")
        print(result)

    if not placebo_ok:
        verdict = "inconclusive (b): the placebo interval excludes zero"
    else:
        verdict = s745.rule_c_onwards(deciding=deciding, partly=partly)
    print(f"\n## VERDICT: {verdict}")
    print(
        "Rules (c) to (e) alone, without the placebo rule (b): "
        f"{s745.rule_c_onwards(deciding=deciding, partly=partly)}"
    )
    print(
        f"deciding contrast: SE of the resamples {deciding['resample_sd']:.4f}; "
        f"P(supported | no change) at this SE is "
        f"{0.5 * (1 + math.erf((MARGIN / deciding['resample_sd'] - 1.645) / math.sqrt(2))):.2f}"
    )

    report = {
        "deciding": deciding,
        "placebo": placebo.row(0, named=True),
        "partly": partly,
        "verdict": verdict,
        "extra": extra,
        "arms": arm_table.to_dicts(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    deciding_out = out.with_name(out.stem + "_deciding.json")
    deciding_out.write_text(json.dumps(report, indent=2, default=str))
    if not args.no_screen:
        report["screen"] = screen(frames=frames, smoke=args.smoke)
    out.write_text(json.dumps(report, indent=2, default=str))
    paths.write_stamp(path=out, stamp=stamp)
    print(f"\nwrote {out}; {time.time() - started:.0f} s in all")


if __name__ == "__main__":
    paths.guarded_main(main)
