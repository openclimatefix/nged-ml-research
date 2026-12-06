# ruff: noqa: E501
"""Experiment 766: the counted contrasts, the readings, the verdict, and the readout tables (CPU).

Reads the tables of `e00766_score.py` and writes, under `scores/<window>/`:

- `contrasts.json`: W1 (arm W minus arm M at series 28) and W2 (arm W minus arm M pooled over the six
  signed-MW Primaries), both at lead days 0 to 5, with the counted interval, the reading, the
  replication reading, and the verdict;
- `readouts.json`: the contrasts that are reported but not counted (series 27, the other
  Primaries, each lead band, origins from day 7, P minus M, and W minus P), the tails, the
  normalised MAE, the median minus the mixture mean, the monthly mean error of the median, the
  window-edge excess, the second difference, and the weekly seam excess of each arm;
- `verdict.json`: the verdict, the port decision of each network, the seam flags, and the compute
  report.

The development verdict is written first. `e00766_sealed.py` adds the sealed sign and the port
decisions afterwards; this script never reads a sealed table.

Usage: python e00766_report.py [--window dev]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Final

import e00766_common as mine
import e00766_stats as stats
import numpy as np
import polars as pl

PRIMARY_UNITS_SIGNED: Final[tuple[str, ...]] = mine.SIGNED_MW
CHECKS_INVALID: Final[tuple[str, ...]] = (
    "gate_l4_gsp", "gate_l4_primary", "scan_gsp_W", "scan_gsp_P", "scan_primary_W", "scan_primary_P",
)  # fmt: skip
CHECKS_FAILED: Final[tuple[str, ...]] = ("gate_l5_gsp", "gate_l5_primary")
BAND_DAYS: Final[dict[str, tuple[int, int]]] = {
    "0-1": (0, 1),
    "1-3": (1, 3),
    "3-7": (3, 7),
    "7-14": (7, 14),
    "0-5": (0, 6),
}


def read_folder(*, folder: Path, network: str) -> pl.DataFrame:
    """Return every `<network>_<month>.parquet` table of a folder, stacked.

    The pattern excludes the `<network>_<month>_val.parquet` tables of a validation run, whose
    `month` label equals a test fold's.
    """
    files = sorted(folder.glob(f"{network}_????-??.parquet"))
    if not files:
        msg = f"no {network} tables under {folder}"
        raise FileNotFoundError(msg)
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal")


def assert_blocks_complete(
    *, blocks: pl.DataFrame, expected_months: tuple[str, ...], seeds: tuple[int, ...],
    expected_seeds: tuple[int, ...], what: str,
) -> None:  # fmt: skip
    """Raise if a table lacks a block of the window, or the meta file lists other seeds.

    Args:
        blocks: The table of blocks, one row per month and seed.
        expected_months: The months the window must hold.
        seeds: The seeds the meta file lists.
        expected_seeds: The seeds the experiment ran.
        what: A label for the error message.

    Raises:
        ValueError: If the months of `blocks` differ from `expected_months`, or `seeds` differs from
            `expected_seeds`.
    """
    found = tuple(sorted(blocks["month"].unique().to_list()))
    if found != tuple(sorted(expected_months)):
        msg = f"{what}: blocks {found} differ from the window's {tuple(sorted(expected_months))}"
        raise ValueError(msg)
    if tuple(sorted(seeds)) != tuple(sorted(expected_seeds)):
        msg = f"{what}: seeds {tuple(sorted(seeds))} differ from {tuple(sorted(expected_seeds))}"
        raise ValueError(msg)


def arm_blocks(
    *, blocks: pl.DataFrame, units: list[str], arm: str, seeds: tuple[int, ...],
    days: tuple[int, int], late_only: bool = False, metric: str = "crps_sum",
) -> stats.ArmBlocks:  # fmt: skip
    """Return one arm's block sums over `units` and the lead days `[days[0], days[1])`."""
    sub = blocks.filter(
        pl.col("unit").is_in(units),
        pl.col("arm") == arm,
        pl.col("lead_day") >= days[0],
        pl.col("lead_day") < days[1],
    )
    if late_only:
        sub = sub.filter(pl.col("late"))
    months = sorted(sub["month"].unique().to_list())

    def per_month(variant: str, column: str) -> np.ndarray:
        grouped = (
            sub.filter(pl.col("variant") == variant).group_by("month").agg(pl.col(column).sum())
        )
        lookup = dict(zip(grouped["month"].to_list(), grouped[column].to_list(), strict=True))
        return np.array([lookup[m] for m in months])

    return stats.ArmBlocks(
        months=months,
        counts=per_month("avg", "n").astype(np.float64),
        full=per_month("avg", metric),
        leave_out=np.stack([per_month(f"loo_{s}", metric) for s in seeds]),
        seeds=list(seeds),
    )


def contrast_of(
    *, blocks: pl.DataFrame, units: list[str], a: str, b: str, seeds: tuple[int, ...],
    days: tuple[int, int] = (0, 6), late_only: bool = False, metric: str = "crps_sum",
) -> dict[str, Any]:  # fmt: skip
    """Return arm `a` minus arm `b` over `units` with the counted interval."""
    kwargs = {"blocks": blocks, "units": units, "seeds": seeds, "days": days,
              "late_only": late_only, "metric": metric}  # fmt: skip
    return stats.contrast(a=arm_blocks(arm=a, **kwargs), b=arm_blocks(arm=b, **kwargs))


def brief(*, c: dict[str, Any]) -> dict[str, Any]:
    """Return a contrast without its per-block detail, for the readouts file."""
    return {k: v for k, v in c.items() if k not in {"per_block", "months"}}


def control_name(*, seeds: tuple[int, ...], placebo: tuple[int, ...]) -> str:
    """Return the control arm that pairs with the placebo: `M@P` if its seeds differ, else `M`."""
    return "M" if set(seeds) == set(placebo) else "M@P"


def seam_summary(*, seam: pl.DataFrame, arm: str, units: list[str]) -> dict[str, float]:
    """Return the seam excess of one arm over `units` and every fold."""
    sub = seam.filter(pl.col("arm") == arm, pl.col("unit").is_in(units), pl.col("jump").is_finite())
    return stats.seam_excess(
        jumps=sub["jump"].to_numpy(), change=sub["change"].to_numpy().astype(bool)
    )


def extras_table(
    *, extras: pl.DataFrame, units: list[str], band: str = "0-5", subset: str = "all"
) -> pl.DataFrame:
    """Return, per arm, the means of the readouts over `units` in a band and subset."""
    sub = extras.filter(
        pl.col("unit").is_in(units), pl.col("band") == band, pl.col("subset") == subset
    )
    sums = sub.group_by("arm").agg(
        [pl.col(c).sum() for c in sub.columns if c.endswith(("_sum", "_n")) or c == "n"]
    )
    columns = [c[: -len("_sum")] for c in sums.columns if c.endswith("_sum")]
    out = sums.select("arm", "n")
    for column in columns:
        out = out.with_columns((sums[f"{column}_sum"] / sums[f"{column}_n"]).alias(column))
    if "abs_err" in columns and "y_abs" in columns:
        out = out.with_columns(nmae=sums["abs_err_sum"] / sums["y_abs_sum"] * 100)
    return out.sort("arm")


def monthly_mean_error(*, extras: pl.DataFrame, unit: str) -> dict[str, dict[str, float]]:
    """Return, per arm, each fold's mean error of the median in points of capacity (not MW), and its range."""
    sub = extras.filter(pl.col("unit") == unit, pl.col("band") == "0-5", pl.col("subset") == "all")
    out: dict[str, dict[str, float]] = {}
    for arm in sorted(sub["arm"].unique().to_list()):
        rows = sub.filter(pl.col("arm") == arm).sort("month")
        values = (rows["err_sum"] / rows["err_n"]).to_list()
        out[arm] = {
            **dict(zip(rows["month"].to_list(), values, strict=True)),
            "range": float(max(values) - min(values)),
        }
    return out


def edge_summary(*, edge: pl.DataFrame, units: list[str]) -> dict[str, dict[str, float]]:
    """Return each model's mean window-edge excess at 09:30, 12:30, and 15:30 UTC."""
    sub = edge.filter(pl.col("unit").is_in(units))
    grouped = sub.group_by("model", "edge_end").agg(excess=pl.col("excess").mean())
    out: dict[str, dict[str, float]] = {}
    for model, minute, excess in grouped.iter_rows():
        out.setdefault(model, {})[f"{minute // 60:02d}:{minute % 60:02d}"] = float(excess)
    return out


def gate_state() -> dict[str, Any]:
    """Return whether each gate record passed, and the flags `invalid` and `failed` they imply."""
    folder = mine.experiment_root() / "checks"
    state = {}
    for name in (*CHECKS_INVALID, *CHECKS_FAILED):
        path = folder / f"{name}.json"
        state[name] = None if not path.exists() else bool(json.loads(path.read_text())["passed"])
    return {
        "records": state,
        "invalid": any(state[n] is False for n in CHECKS_INVALID),
        "failed": any(state[n] is False for n in CHECKS_FAILED),
        "all_present": all(v is not None for v in state.values()),
    }


def require_gates_present(*, gates: dict[str, Any]) -> None:
    """Raise `ControlMissingError` unless every gate and scan record exists.

    A missing record is not a pass. A record that exists and failed is not refused here: it sets
    `invalid` or `failed`, which the verdict mapping turns into the verdict `invalid` or `failed`.
    """
    missing = sorted(name for name, passed in gates["records"].items() if passed is None)
    if missing:
        msg = f"the verdict needs every gate and scan record; missing: {missing}"
        raise mine.ControlMissingError(msg)


def compute_report() -> dict[str, Any]:
    """Return the GPU-process hours and the phase times of the run's time log."""
    log = mine.time_log_path()
    phases = []
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 5:
                phases.append(
                    dict(zip(("phase", "device", "start", "end", "exit"), parts, strict=True))
                )
    return {"gpu_hours": mine.gpu_hours(log=log), "stop_hours": mine.GPU_STOP_H, "phases": phases}


def seam_flags(
    *, gsp_seam: pl.DataFrame, primary_seam: pl.DataFrame, six: list[str]
) -> tuple[dict[str, Any], dict[str, bool | None]]:
    """Return the seam excess of each arm and the seam flags: series 28, series 27, and the pooled six."""
    seams: dict[str, Any] = {}
    flags: dict[str, bool | None] = {}
    seam_cases = {
        "gsp_S28": (gsp_seam, ["S28"]),
        "gsp_S27": (gsp_seam, ["S27"]),
        "primary_six": (primary_seam, six),
    }
    for name, (table, units) in seam_cases.items():
        seams[name] = {
            arm: seam_summary(seam=table, arm=arm, units=units)
            for arm in sorted(table["arm"].unique().to_list())
        }
        w_excess = seams[name]["W"]["excess"]
        m_excess = seams[name]["M"]["excess"]
        flags[name] = (
            None if np.isnan(w_excess) or np.isnan(m_excess)
            else stats.seam_flag(weekly_excess=w_excess, monthly_excess=m_excess)
        )  # fmt: skip
    gsp_flags = [flags["gsp_S28"], flags["gsp_S27"]]
    flags["gsp"] = (  # a flag at either grid supply point series flags the network
        True if True in gsp_flags else (None if None in gsp_flags else False)
    )
    flags["primary"] = flags["primary_six"]
    return seams, flags


def build(*, window: str) -> None:
    """Compute and write the contrasts, the readouts, and the verdict of the development window."""
    folder = mine.experiment_root() / "scores" / window
    gsp = {
        k: read_folder(folder=folder / k, network="gsp")
        for k in ("blocks", "extras", "edge", "seam")
    }
    pri = {
        k: read_folder(folder=folder / k, network="primary")
        for k in ("blocks", "extras", "edge", "seam")
    }
    meta_gsp = json.loads((folder / "meta_gsp.json").read_text())
    meta_pri = json.loads((folder / "meta_primary.json").read_text())
    gsp_seeds = tuple(meta_gsp["arms"]["W"])
    pri_seeds = tuple(meta_pri["arms"]["W"])
    gsp_placebo = tuple(meta_gsp["arms"].get("P", gsp_seeds))
    pri_placebo = tuple(meta_pri["arms"].get("P", pri_seeds))
    assert_blocks_complete(
        blocks=gsp["blocks"], expected_months=mine.GSP_DEV_FOLDS, seeds=gsp_seeds,
        expected_seeds=mine.GSP_SEEDS, what="W1 (grid supply points)",
    )  # fmt: skip
    assert_blocks_complete(
        blocks=pri["blocks"], expected_months=mine.PRIMARY_DEV_REFITS, seeds=pri_seeds,
        expected_seeds=mine.PRIMARY_SEEDS, what="W2 (Primaries)",
    )  # fmt: skip
    six = list(PRIMARY_UNITS_SIGNED)
    all_primaries = sorted(pri["blocks"]["unit"].unique().to_list())
    others = [u for u in all_primaries if u not in six]
    w1 = contrast_of(blocks=gsp["blocks"], units=["S28"], a="W", b="M", seeds=gsp_seeds)
    w2 = contrast_of(blocks=pri["blocks"], units=six, a="W", b="M", seeds=pri_seeds)
    r1 = stats.read_contrast(c=w1, threshold=stats.T_GSP)
    r2 = stats.read_contrast(c=w2, threshold=stats.T_PRIMARY)
    gates = gate_state()
    require_gates_present(gates=gates)
    final = stats.verdict(w1=r1, w2=r2, invalid=gates["invalid"], failed=gates["failed"])
    counted = {
        "W1": {**w1, "reading": r1, "threshold": stats.T_GSP,
               "replication": stats.replication(c=w1, reading=r1)},
        "W2": {**w2, "reading": r2, "threshold": stats.T_PRIMARY,
               "replication": stats.replication(c=w2, reading=r2)},
        "verdict": final, "gates": gates,
    }  # fmt: skip
    (folder / "contrasts.json").write_text(json.dumps(counted, indent=1, default=float))

    readouts: dict[str, Any] = {"contrasts": {}}
    cases = {
        "gsp_S27": (gsp["blocks"], ["S27"], gsp_seeds, gsp_placebo),
        "gsp_S28": (gsp["blocks"], ["S28"], gsp_seeds, gsp_placebo),
        "primary_six": (pri["blocks"], six, pri_seeds, pri_placebo),
        "primary_other_mva": (pri["blocks"], [u for u in others if u not in {"D15", "D18"}], pri_seeds, pri_placebo),
        "primary_D15_D18": (pri["blocks"], [u for u in ("D15", "D18") if u in others], pri_seeds, pri_placebo),
    }  # fmt: skip
    for name, (blocks, units, seeds, placebo) in cases.items():
        if not units:
            continue
        control = control_name(seeds=seeds, placebo=placebo)
        for band, days in BAND_DAYS.items():
            for late in (False, True):
                key = f"{name}|W-M|{band}|{'late' if late else 'all'}"
                readouts["contrasts"][key] = brief(
                    c=contrast_of(
                        blocks=blocks,
                        units=units,
                        a="W",
                        b="M",
                        seeds=seeds,
                        days=days,
                        late_only=late,
                    )
                )
        if "P" in set(blocks["arm"].unique().to_list()):
            readouts["contrasts"][f"{name}|P-{control}|0-5"] = brief(
                c=contrast_of(blocks=blocks, units=units, a="P", b=control, seeds=placebo)
            )
            readouts["contrasts"][f"{name}|W-P|0-5"] = (
                brief(
                    c=stats.contrast(
                        a=arm_blocks(
                            blocks=blocks, units=units, arm="W", seeds=placebo, days=(0, 6)
                        ),
                        b=arm_blocks(
                            blocks=blocks, units=units, arm="P", seeds=placebo, days=(0, 6)
                        ),
                    )
                )
                if set(placebo) == set(seeds)
                else {"note": "the placebo has fewer seeds; W minus P uses M@P's pairing only"}
            )
    readouts["tables"] = {
        "gsp_S28": extras_table(extras=gsp["extras"], units=["S28"]).to_dicts(),
        "gsp_S27": extras_table(extras=gsp["extras"], units=["S27"]).to_dicts(),
        "primary_six": extras_table(extras=pri["extras"], units=six).to_dicts(),
        "gsp_S28_cold_night": extras_table(
            extras=gsp["extras"], units=["S28"], subset="cold_night"
        ).to_dicts(),
        "primary_six_cold_night": extras_table(
            extras=pri["extras"], units=six, subset="cold_night"
        ).to_dicts(),
    }
    readouts["monthly_mean_error_S28"] = monthly_mean_error(extras=gsp["extras"], unit="S28")
    readouts["edge_excess"] = {
        "gsp": edge_summary(edge=gsp["edge"], units=["S28", "S27"]),
        "primary": edge_summary(edge=pri["edge"], units=all_primaries),
    }
    seams, flags = seam_flags(gsp_seam=gsp["seam"], primary_seam=pri["seam"], six=six)
    readouts["seam"] = seams
    (folder / "readouts.json").write_text(json.dumps(readouts, indent=1, default=float))

    decisions = {
        "gsp": stats.port_decision(reading=r1, sealed_point=None, seam_flagged=flags["gsp"]),
        "primary": stats.port_decision(
            reading=r2, sealed_point=None, seam_flagged=flags["primary"]
        ),
    }
    verdict = {
        "verdict": final, "W1": {"point": w1["point"], "lower": w1["lower"], "upper": w1["upper"], "reading": r1},
        "W2": {"point": w2["point"], "lower": w2["lower"], "upper": w2["upper"], "reading": r2},
        "seam_flags": flags, "port_decisions_before_sealed": decisions,
        "gates": gates, "compute": compute_report(),
    }  # fmt: skip
    (folder / "verdict.json").write_text(json.dumps(verdict, indent=1, default=float))
    print(json.dumps({"verdict": final, "W1": r1, "W2": r2, "seam_flags": flags}), flush=True)


def main() -> None:
    """Parse the arguments and build the report under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=("dev",), default="dev")
    args = parser.parse_args()
    mine.require_marker(marker="fixed_code_review", script="e766/e00766_report.py")
    raise SystemExit(
        mine.run_guarded(phase="report", arm="-", main=lambda: build(window=args.window))
    )


if __name__ == "__main__":
    main()
