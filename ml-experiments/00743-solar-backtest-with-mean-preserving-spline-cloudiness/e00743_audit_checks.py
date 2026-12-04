# ruff: noqa: E402
"""Audit checks of experiment 743, written by the auditor; every number here is post hoc.

The script reads stored files only, refits nothing, and runs on the CPU (it hides the GPU before
importing torch). It writes one new file, `scores/audit_checks_report.txt`, and refuses to run if
that file exists. It prints, in order:

1. The window-edge excess of all 18 inputs, at each edge (09:30, 12:30, 15:30 UTC) and as the mean
   of the three, for experiment 666's inputs and arms I, IX (experiment 742), and S, in percent of
   each input's daylight standard deviation in experiment 666's inputs. This shows which inputs
   still step at the window edges in arm S.
2. A prediction-only counterfactual test of the page's explanation of the remaining excess. Arm S's
   stored networks (refits 1 to 3, seeds 0 to 9) predict on arm S's inputs (the control, which must
   reproduce the stored export), on arm S's inputs with all four window-held inputs (relative
   humidity, longwave, precipitation, surface pressure) replaced by experiment 742's arm IX values,
   which are interpolated in time, and with each of the four replaced alone. Arm I's ten stored
   networks predict on arm I's inputs (control) and on arm IX's inputs. Each variant's ten-seed mean
   forecast is placed into the stored export and scored with experiment 742's edge statistic,
   exactly as `e00743_score.py` scores F.
3. The per-seed paired daylight CRPS change, arm S minus arm I, re-derived with this script's own
   pinball loss and own joint bootstrap of 14-day blocks and seeds; leave-one-farm-out on the
   per-seed change, U, and the seed check; the per-seed ends-minus-middle difference of both
   metrics (audit trigger 3); and how U and the seed check depend on which seed of arm S is paired
   with which seed of arm I.

Run it from the repository root:

```bash
export DATA_PATH_INTERNAL=/path/to/data
PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
    OMP_NUM_THREADS=1 .venv/bin/python ml-experiments/00743-*/e00743_audit_checks.py
```
"""

import io
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_export as e742_export  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import e00743_score as score
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites

REPORT_PATH: Final[Path] = paths.SCORE_DIR / "audit_checks_report.txt"
HELD: Final[tuple[str, ...]] = (
    "relative_humidity",
    "longwave",
    "precipitation",
    "pressure_surface",
)
"""The four inputs that arms I and S hold flat inside each native window."""
HEADLINE_REFITS: Final[tuple[datetime, ...]] = tuple(r for r in old.REFITS if r < e742.HEADLINE_END)
INPUT_KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
RESAMPLES: Final[int] = 40_000
PAIRINGS: Final[int] = 2_000
AUDIT_SEED: Final[int] = 7431


class Tee(io.TextIOBase):
    """Write to the terminal and to a buffer at once."""

    def __init__(self) -> None:
        """Start an empty buffer."""
        self.buffer_text = io.StringIO()

    def write(self, text: str) -> int:
        """Write `text` to both."""
        if sys.__stdout__ is not None:
            sys.__stdout__.write(text)
            sys.__stdout__.flush()
        return self.buffer_text.write(text)


def read_inputs(*, folder: Path, columns: list[str]) -> pl.DataFrame:
    """Return the six farms' input rows with `columns`, keyed by farm, run, and valid time."""
    names = pv_sites()["site"].to_list()
    return pl.concat(
        [pl.read_parquet(folder / f"{s}.parquet", columns=[*INPUT_KEYS, *columns]) for s in names]
    )


def input_edges(*, runs: list[datetime]) -> None:
    """Print every input's window-edge excess by edge, for experiment 666 and arms I, IX, and S."""
    sources = {
        "e666": common.SOLAR_DIR,
        "I": e742_paths.inputs_dir(arm="I"),
        "IX": e742_paths.inputs_dir(arm="IX"),
        "S": paths.INPUTS_DIR,
    }
    frames = {}
    for name, folder in sources.items():
        names = pv_sites()["site"].to_list()
        frames[name] = (
            pl.scan_parquet([folder / f"{s}.parquet" for s in names])
            .filter(
                pl.col("daylight")
                & pl.col("init_time").is_in(runs)
                & (pl.col("time") < e742.HEADLINE_END)
                & (pl.col("lead_hours") <= common.THREE_HOURLY_UNTIL_HOURS)
            )
            .select(
                pl.col("time_series_id").cast(pl.Int8),
                *[pl.col(c).cast(pl.Float64) for c in old.COLUMNS],
                nwp_init_time="init_time",
                valid_time="time",
            )
            .collect()
        )
    rows = []
    for column in old.COLUMNS:
        scale = frames["e666"].group_by("time_series_id").agg(scale=pl.col(column).std())
        for name, frame in frames.items():
            changes = e742.edge_changes(
                frame=frame.select(
                    "time_series_id", "nwp_init_time", "valid_time", value=pl.col(column)
                ),
                by=["time_series_id", "nwp_init_time"],
                capacity=scale,
            )
            summary = e742.summarise_excess(
                excess=e742.edge_excess(changes=changes, by=["time_series_id", "nwp_init_time"])
            )
            rows.append(
                {
                    "input": column,
                    "source": name,
                    "mean": summary["edge_excess_pct"],
                    "09:30": summary.get("excess_09:30"),
                    "12:30": summary.get("excess_12:30"),
                    "15:30": summary.get("excess_15:30"),
                }
            )
    table = pl.DataFrame(rows)
    print(
        "\n1. Window-edge excess of every input, percent of the input's daylight SD in experiment "
        "666's inputs, leads to 144 h, headline valid times"
    )
    for column in ("mean", "09:30", "12:30", "15:30"):
        print(f"\n{column}:")
        print(
            table.pivot(on="source", index="input", values=column).with_columns(
                pl.exclude("input").round(2)
            )
        )


def load_model(*, path: Path) -> tuple[network.MixtureHead, np.ndarray, np.ndarray]:
    """Return a stored network on the CPU with its input mean and standard deviation."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = network.MixtureHead(len(old.COLUMNS))
    model.load_state_dict(stored["state"])
    model.eval()
    return model, np.asarray(stored["mean"]), np.asarray(stored["std"])


def model_path(*, arm: str, refit: datetime, seed: int) -> Path:
    """Return the state file of one stored network of arm S or arm I."""
    name = f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.pt"
    if arm == "S":
        return paths.MODEL_DIR / name
    if seed in paths.e742_arm_i_seeds():
        return e742_paths.model_dir(arm="I") / name
    return paths.I_EXTRA_MODEL_DIR / name


def new_mw(*, arm: str, refit: datetime) -> pl.DataFrame:
    """Return each farm's capacity (MW) at a refit, read from a stored seed-0 fit file."""
    folder = paths.FIT_DIR if arm == "S" else e742_paths.fit_dir(arm="I")
    frame = pl.read_parquet(folder / f"refit={refit:%Y-%m-%d}_seed=0.parquet")
    return frame.select(pl.col("time_series_id").cast(pl.Int32), "new_mw").unique()


def target_rows(*, frame: pl.DataFrame, refit: datetime) -> pl.DataFrame:
    """Return a refit's daylight rows, cut to headline valid times and leads up to 144 h."""
    end = old.month_add(start=refit, months=old.REFIT_MONTHS)
    return frame.filter(
        pl.col("daylight")
        & (pl.col("lead_hours") <= common.THREE_HOURLY_UNTIL_HOURS)
        & (pl.col("init_time") >= refit)
        & (pl.col("init_time") < end)
        & (pl.col("time") < e742.HEADLINE_END)
    )


def ten_seed_q50(*, arm: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the ten-seed mean forecast's q50 (MW) of an arm's stored networks on `frame`."""
    pieces = []
    for refit in HEADLINE_REFITS:
        target = target_rows(frame=frame, refit=refit).join(
            new_mw(arm=arm, refit=refit), on="time_series_id", how="left", validate="m:1"
        )
        total = np.zeros((target.height, len(common.QUANTILES)))
        for seed in paths.SEEDS:
            model, mean, std = load_model(path=model_path(arm=arm, refit=refit, seed=seed))
            fraction = network.predict_quantiles(
                model=model,
                x=target.select(list(old.COLUMNS)).to_numpy().astype(np.float64),
                mu=target["pl_mean"].to_numpy().astype(np.float64),
                mean=mean,
                std=std,
            )
            total += fraction * target["new_mw"].to_numpy()[:, None]
        values = np.sort(total / len(paths.SEEDS), axis=1)
        pieces.append(
            target.select(
                pl.col("time_series_id").cast(pl.Int8),
                nwp_init_time="init_time",
                valid_time="time",
            ).with_columns(q50_new=pl.Series(values[:, 5]))
        )
    return pl.concat(pieces)


def edge_of(*, export: pl.DataFrame, q50: pl.DataFrame | None) -> dict[str, float]:
    """Return the edge excess of the export, with its daylight q50 replaced by `q50` if given."""
    scoped = export.filter(
        (pl.col("valid_time") < e742.HEADLINE_END)
        & (
            (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
            <= e742.THREE_HOUR_UNTIL_MINUTES
        )
    ).select(pl.col("time_series_id").cast(pl.Int8), "nwp_init_time", "valid_time", "q50")
    if q50 is not None:
        night = q50.with_columns(night=pl.Series(e742_export.night_mask(frame=q50)))
        scoped = (
            scoped.join(night, on=e742.KEYS, how="left")
            .with_columns(
                q50=pl.when(pl.col("q50_new").is_null())
                .then(pl.col("q50"))
                .when(pl.col("night"))
                .then(0.0)
                .otherwise(pl.col("q50_new"))
            )
            .drop("q50_new", "night")
        )
    changes = e742.edge_changes(
        frame=scoped.select(
            "time_series_id", "nwp_init_time", "valid_time", value=pl.col("q50").cast(pl.Float64)
        ),
        by=["time_series_id", "nwp_init_time"],
        capacity=e742.capacity_frame(),
    )
    return e742.summarise_excess(
        excess=e742.edge_excess(changes=changes, by=["time_series_id", "nwp_init_time"])
    )


def counterfactual() -> None:
    """Print the edge excess of arms S and I predicted with the held inputs interpolated."""
    columns = list(old.COLUMNS)
    base_columns = [*columns, "daylight"]
    inputs = {
        "S": read_inputs(folder=paths.INPUTS_DIR, columns=base_columns),
        "I": read_inputs(folder=e742_paths.inputs_dir(arm="I"), columns=base_columns),
    }
    interpolated = read_inputs(folder=e742_paths.inputs_dir(arm="IX"), columns=list(HELD)).rename(
        {c: f"{c}_ix" for c in HELD}
    )
    exports = {
        "S": pl.read_parquet(paths.EXPORT_PATH),
        "I": pl.read_parquet(paths.I10_EXPORT_PATH),
    }
    exports = {
        k: v.with_columns(pl.col("time_series_id").cast(pl.Int8)) for k, v in exports.items()
    }
    variants: list[tuple[str, str, tuple[str, ...]]] = [
        ("S", "arm S networks, arm S inputs (control)", ()),
        ("S", "arm S networks, all four held inputs interpolated", HELD),
        *[("S", f"arm S networks, {c} interpolated alone", (c,)) for c in HELD],
        ("I", "arm I networks, arm I inputs (control)", ()),
        ("I", "arm I networks, arm IX inputs (all four interpolated)", HELD),
    ]
    rows = []
    for arm, name in (("S", "stored export S10"), ("I", "stored export I10")):
        rows.append({"variant": name, **edge_of(export=exports[arm], q50=None)})
    controls: dict[str, pl.DataFrame] = {}
    for arm, name, swapped in variants:
        frame = inputs[arm]
        if swapped:
            frame = (
                frame.join(interpolated, on=INPUT_KEYS, how="left", validate="1:1")
                .with_columns(pl.col(f"{c}_ix").alias(c) for c in swapped)
                .drop([f"{c}_ix" for c in HELD])
            )
            lacking = frame.filter(pl.col("daylight")).select(pl.col(list(swapped)).null_count())
            if any(lacking.row(0)):
                msg = f"{name}: daylight rows lack an interpolated value"
                raise ValueError(msg)
        q50 = ten_seed_q50(arm=arm, frame=frame)
        if not swapped:
            controls[arm] = q50
            stored = exports[arm].join(q50, on=e742.KEYS, how="inner")
            night = pl.Series(e742_export.night_mask(frame=stored))
            gap = (
                stored.filter(~night).select((pl.col("q50") - pl.col("q50_new")).abs().max()).item()
            )
            print(
                f"{name}: {stored.height:,} rows; largest |q50 - stored export q50| on sunlit rows "
                f"{gap:.3g} MW (CPU against the stored GPU fits)",
                flush=True,
            )
        rows.append({"variant": name, **edge_of(export=exports[arm], q50=q50)})
        print(f"done: {name}", flush=True)
    table = pl.DataFrame(rows, infer_schema_length=None).select(
        "variant",
        "edge_excess_pct",
        "excess_09:30",
        "excess_12:30",
        "excess_15:30",
        "neighbours_pct",
    )
    print(
        "\n2. Prediction-only counterfactual: edge excess of the ten-seed mean q50, points of "
        "capacity, leads to 144 h, headline valid times (experiment 742's statistic)"
    )
    print(table.with_columns(pl.exclude("variant").round(3)))


def own_losses(*, frame: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's per-row CRPS and absolute error of q50, by this script's own code."""
    joined = rows.join(frame, on=e742.KEYS, how="inner")
    y = joined["actual"].to_numpy().astype(np.float64)
    q = joined.select(common.QUANTILES).to_numpy().astype(np.float64)
    q /= joined["capacity_mw"].to_numpy()[:, None]
    levels = np.asarray(common.LEVELS)
    d = y[:, None] - q
    pinball = np.where(d >= 0, levels * d, (levels - 1) * d)
    return joined.select(*e742.KEYS, "seed", "position", "block").with_columns(
        crps=pl.Series(100 * pinball.mean(axis=1)),
        mae=pl.Series(100 * np.abs(d[:, 5])),
    )


def draw_counts(*, rng: np.random.Generator, size: int, draws: int) -> np.ndarray:
    """Return how often each of `size` items is drawn with replacement in each of `draws` draws."""
    counts = np.zeros((draws, size))
    np.add.at(counts, (np.arange(draws)[:, None], rng.integers(0, size, (draws, size))), 1.0)
    return counts


def joint_interval(
    *,
    sums: np.ndarray,
    counts: np.ndarray,
    level: float,
    seeds_resampled: bool = True,
    resamples: int = RESAMPLES,
) -> tuple[float, float]:
    """Return the percentile interval of the mean, resampling blocks and seeds jointly.

    Args:
        sums: The per-block, per-seed sums of the paired change, shape (blocks, seeds).
        counts: The rows per block.
        level: The level in percent.
        seeds_resampled: Whether the seeds are drawn with replacement too.
        resamples: The number of draws.

    Returns:
        The lower and upper ends.
    """
    rng = np.random.default_rng(AUDIT_SEED)
    n_blocks, n_seeds = sums.shape
    values = np.empty(resamples)
    for start in range(0, resamples, 5_000):
        size = min(5_000, resamples - start)
        block_weights = draw_counts(rng=rng, size=n_blocks, draws=size)
        seed_weights = (
            draw_counts(rng=rng, size=n_seeds, draws=size)
            if seeds_resampled
            else np.ones((size, n_seeds))
        )
        numerator = ((block_weights @ sums) * seed_weights).sum(axis=1)
        denominator = (block_weights @ counts) * seed_weights.sum(axis=1)
        values[start : start + size] = numerator / denominator
    tail = (100 - level) / 2
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def per_block(*, frame: pl.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the (blocks, seeds) sums of `column` and the rows per block, seeds in order."""
    sums = (
        frame.group_by("block", "seed")
        .agg(total=pl.col(column).sum(), n=pl.len())
        .sort("block", "seed")
    )
    wide = sums.pivot(on="seed", index="block", values="total").sort("block")
    counts = sums.filter(pl.col("seed") == 0).sort("block")["n"].to_numpy().astype(np.float64)
    return wide.drop("block").select([str(s) for s in paths.SEEDS]).to_numpy(), counts


def skill_checks() -> None:
    """Print the re-derived per-seed change, leave-one-farm-out, trigger 3, and seed pairing."""
    arm_s = pl.read_parquet(paths.EXPORT_PATH)
    origins = arm_s.select("time_series_id", "nwp_init_time").unique()
    files = {
        "I": paths.I10_EXPORT_PATH,
        "I3": e742_paths.export_path(arm="I"),
        "P": e742_paths.export_path(arm="P"),
        "e666": common.OUTPUT_DIR / "solar.parquet",
    }
    frames = {
        name: pl.read_parquet(path).join(
            origins, on=["time_series_id", "nwp_init_time"], how="semi"
        )
        for name, path in files.items()
    }
    flags_folder = e742_paths.inputs_dir(arm="P")
    flags = (
        pl.scan_parquet([flags_folder / f"{s}.parquet" for s in pv_sites()["site"].to_list()])
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_time="time",
            daylight="daylight",
        )
        .join(origins.lazy(), on=["time_series_id", "nwp_init_time"], how="semi")
        .collect()
    )
    rows = e742.scored_rows(
        reference=frames["I"],
        arms={"S": arm_s, "I3": frames["I3"], "P": frames["P"], "e666": frames["e666"]},
        flags=flags,
        refits=list(old.REFITS),
    )
    headline = rows.filter(pl.col("headline")).select(
        *e742.KEYS, "actual", "capacity_mw", "position", block=pl.col("14-day block")
    )
    print(f"\n3. Skill checks on {headline.height:,} headline rows (own pinball and bootstrap)")
    seed_frames = {
        "S": score.seed_forecasts(
            files=sorted(paths.FIT_DIR.glob("refit=*_seed=*.parquet")), origins=origins
        ),
        "I": score.seed_forecasts(
            files=paths.arm_i_fit_files(seeds=list(paths.SEEDS)), origins=origins
        ),
    }
    losses = {name: own_losses(frame=f, rows=headline) for name, f in seed_frames.items()}
    del seed_frames
    paired = (
        losses["S"]
        .join(
            losses["I"].select(*e742.KEYS, "seed", "crps", "mae"),
            on=[*e742.KEYS, "seed"],
            how="inner",
            suffix="_I",
            validate="1:1",
        )
        .with_columns(
            d_crps=pl.col("crps") - pl.col("crps_I"),
            d_mae=pl.col("mae") - pl.col("mae_I"),
        )
    )
    if paired.height != headline.height * len(paths.SEEDS):
        msg = f"{paired.height} paired rows, expected {headline.height * len(paths.SEEDS)}"
        raise ValueError(msg)
    seed_scores = (
        paired.group_by("seed")
        .agg(
            crps_S=pl.col("crps").mean(),
            crps_I=pl.col("crps_I").mean(),
            change=pl.col("d_crps").mean(),
        )
        .sort("seed")
    )
    print(seed_scores.with_columns(pl.exclude("seed").round(4)))
    change = float(paired["d_crps"].to_numpy().mean())
    sums, counts = per_block(frame=paired, column="d_crps")
    lower, upper = joint_interval(sums=sums, counts=counts, level=score.LEVEL)
    print(
        f"overall per-seed paired CRPS change {change:+.4f} [{lower:+.4f}, {upper:+.4f}] "
        f"({score.LEVEL:.3f}%, own joint bootstrap of {sums.shape[0]} blocks and 10 seeds)"
    )
    for level in (95.0,):
        lo95, hi95 = joint_interval(sums=sums, counts=counts, level=level)
        lo_b, hi_b = joint_interval(sums=sums, counts=counts, level=level, seeds_resampled=False)
        print(
            f"  at {level:.0f}%: joint {lo95:+.4f} to {hi95:+.4f}; blocks only {lo_b:+.4f} to "
            f"{hi_b:+.4f}"
        )
    s = seed_scores["crps_S"].to_numpy()
    i = seed_scores["crps_I"].to_numpy()
    print(
        f"single-seed CRPS SD: arm I {i.std(ddof=1):.4f}, arm S {s.std(ddof=1):.4f}; correlation "
        f"of arm S seed k with arm I seed k {np.corrcoef(s, i)[0, 1]:+.3f} (seeds 0 to 2: "
        f"{np.corrcoef(s[:3], i[:3])[0, 1]:+.3f}); SD of paired changes "
        f"{(s - i).std(ddof=1):.4f}, unpaired sqrt(var S + var I) "
        f"{np.sqrt(s.var(ddof=1) + i.var(ddof=1)):.4f}"
    )

    leave_one_farm_out(paired=paired)
    trigger_three(paired=paired)
    seed_pairing(losses=losses, s=s, i=i, counts=counts)


def leave_one_farm_out(*, paired: pl.DataFrame) -> None:
    """Print the per-seed change, U, and the seed check with each farm left out in turn."""
    labels = paths.farm_labels()
    print("\nLeave-one-farm-out, per-seed paired CRPS change (the estimand that decides U)")
    for farm_id, label in sorted(labels.items(), key=lambda kv: kv[1]):
        kept = paired.filter(pl.col("time_series_id").cast(pl.Int64) != farm_id)
        per_seed = kept.group_by("seed").agg(c=pl.col("d_crps").mean()).sort("seed")["c"]
        mean = float(kept["d_crps"].to_numpy().mean())
        agree = int((np.sign(per_seed.to_numpy()) == np.sign(mean)).sum())
        k_sums, k_counts = per_block(frame=kept, column="d_crps")
        k_lower, k_upper = joint_interval(sums=k_sums, counts=k_counts, level=score.LEVEL)
        print(
            f"without farm {label}: {mean:+.4f} [{k_lower:+.4f}, {k_upper:+.4f}]; "
            f"{agree} of 10 seeds share the sign; rule (a) {'fires' if k_upper >= 0.02 else 'no'}"
        )


def trigger_three(*, paired: pl.DataFrame) -> None:
    """Print each seed's ends-minus-middle difference of both metrics, arm S minus arm I."""
    print("\nTrigger 3: per-seed ends-minus-middle difference, arm S minus arm I")
    by_position = (
        paired.filter(pl.col("position").is_in(["ends", "middle"]))
        .group_by("seed", "position")
        .agg(crps=pl.col("d_crps").mean(), mae=pl.col("d_mae").mean())
        .pivot(on="position", index="seed", values=["crps", "mae"])
        .sort("seed")
        .select(
            "seed",
            crps=pl.col("crps_ends") - pl.col("crps_middle"),
            mae=pl.col("mae_ends") - pl.col("mae_middle"),
        )
    )
    print(by_position.with_columns(pl.exclude("seed").round(4)))
    crps_em = by_position["crps"].to_numpy()
    mae_em = by_position["mae"].to_numpy()
    print(
        f"means: CRPS {crps_em.mean():+.4f}, MAE of the median {mae_em.mean():+.4f}; seeds with "
        f"CRPS below zero {(crps_em < 0).sum()}, MAE below zero {(mae_em < 0).sum()}; seeds "
        f"where the two signs agree {(np.sign(crps_em) == np.sign(mae_em)).sum()} of 10"
    )


def seed_pairing(
    *, losses: dict[str, pl.DataFrame], s: np.ndarray, i: np.ndarray, counts: np.ndarray
) -> None:
    """Print how the seed check and U change when arm S's seeds are paired with other seeds."""
    print("\nSeed pairing: arm S's seed k paired with arm I's seed pi(k) for random pi")
    rng = np.random.default_rng(AUDIT_SEED)
    s_sums, _ = per_block(frame=losses["S"], column="crps")
    i_sums, _ = per_block(frame=losses["I"], column="crps")
    agree_counts = []
    uppers = []
    for draw in range(PAIRINGS):
        order = np.arange(10) if draw == 0 else rng.permutation(10)
        changes = s - i[order]
        agree_counts.append(int((np.sign(changes) == np.sign(changes.mean())).sum()))
        if draw < 200:
            _, up = joint_interval(
                sums=s_sums - i_sums[:, order], counts=counts, level=score.LEVEL, resamples=10_000
            )
            uppers.append(up)
    agree = np.asarray(agree_counts)
    ups = np.asarray(uppers)
    print(
        f"{PAIRINGS:,} pairings (the first is the identity): seed check holds (8 or more of 10) in "
        f"{100 * (agree >= 8).mean():.1f}%; median count {np.median(agree):.0f}; "
        f"U (10,000 resamples each) over the first 200 pairings from {ups.min():+.4f} to "
        f"{ups.max():+.4f}, median "
        f"{np.median(ups):+.4f}; U below +0.02 in {100 * (ups < 0.02).mean():.1f}%"
    )


def main() -> None:
    """Run the three checks and write the report."""
    if REPORT_PATH.exists():
        msg = f"{REPORT_PATH} exists; this script never overwrites it"
        raise FileExistsError(msg)
    torch.set_num_threads(1)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    tee = Tee()
    sys.stdout = tee
    print(
        f"Experiment 743 audit checks, {datetime.now(UTC):%Y-%m-%d %H:%M} UTC; every number is "
        f"post hoc; device {network.DEVICE}"
    )
    runs = pl.read_parquet(paths.EXPORT_PATH, columns=["nwp_init_time"])["nwp_init_time"]
    input_edges(runs=runs.unique().sort().to_list())
    counterfactual()
    skill_checks()
    sys.stdout = sys.__stdout__
    tmp = REPORT_PATH.with_suffix(".tmp")
    tmp.write_text(tee.buffer_text.getvalue())
    tmp.rename(REPORT_PATH)
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
