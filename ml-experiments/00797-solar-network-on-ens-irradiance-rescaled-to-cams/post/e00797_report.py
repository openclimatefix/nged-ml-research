"""Print every number that experiment 797's page quotes, from the two facts files.

.venv/bin/python ml-experiments/00797-*/post/e00797_report.py
"""

import json
from typing import Any, Final

import e00797_common as paths

ARMS: Final[tuple[str, ...]] = ("E0C", "E0", "E0B", "A2", "E0CB")
STATS: Final[tuple[tuple[str, str], ...]] = (
    ("B", "B"),
    ("MAE", "MAE"),
    ("CRPS", "CRPS"),
    ("inside90", "inside90"),
    ("share_above_q99", "above q99"),
    ("q01", "q01"),
    ("q05", "q05"),
    ("q95", "q95"),
    ("q99", "q99"),
    ("median_minus_mean", "median-mean"),
    ("E", "mean error"),
)


def fmt(entry: dict[str, Any], *, digits: int = 2) -> str:
    """Format a point estimate with its inflated-free 95% interval."""
    lo, hi = entry["interval"]
    return f"{entry['point']:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def contrast(label: str, entry: dict[str, Any]) -> None:
    """Print a contrast's point, inflated interval, and uninflated interval."""
    lo, hi = entry["interval"]
    ulo, uhi = entry["interval_uninflated"]
    print(
        f"{label}: {entry['point']:+.2f} ({lo:+.2f} to {hi:+.2f}; "
        f"uninflated {ulo:+.2f} to {uhi:+.2f}; level {entry['level']})"
    )


def main() -> None:  # noqa: PLR0912
    """Print the tables and contrasts."""
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())
    print(
        "seeds finished",
        dev["seeds_finished"],
        "rows dev",
        dev["rows"],
        "rows confirm",
        confirm["rows"],
    )
    for block in ("D", "year1", "year2", "Y", "Y10", "K"):
        print(f"\n== block {block}")
        for arm in (*ARMS, "E0Ca", "E0Cb") if block == "D" else ARMS:
            source = confirm if block == "K" else dev
            row = source["arm_table"][arm][block]
            print(arm, "; ".join(f"{label} {fmt(row[key])}" for key, label in STATS))
    print("\n== contrasts D")
    for name, entry in dev["D"].items():
        for metric in ("bias", "mae", "crps", "inside90"):
            contrast(f"D {name} {metric}", entry[metric])
    print("\n== contrasts Y")
    for name, entry in dev["Y"].items():
        for metric in ("bias", "mae", "crps", "inside90"):
            contrast(f"Y {name} {metric}", entry[metric])
    print("\n== harm guard")
    for name, entry in dev["harm_guard"].items():
        contrast(name, entry)
    print("\n== autumns")
    for name, entry in dev["autumns"].items():
        contrast(f"{name} bias", entry["bias_contrast"])
        contrast(f"{name} shift S (E0C minus E0 mean error)", entry["shift_S"])
    print("\n== K")
    for name, entry in confirm["K"]["E0C_vs_E0"].items():
        contrast(f"K {name}", entry)
    print("\n== per seed", {k: round(v["bias"], 2) for k, v in dev["per_seed"].items()})
    print("per seed mae", {k: round(v["mae"], 2) for k, v in dev["per_seed"].items()})
    print("== leave one farm out", dev["leave_one_farm_out"])
    print("== climatology mae", dev["climatology_mae"])
    print("== rho by autumn", dev["rho_by_autumn"])
    print("== decision", confirm["decision"])
    print("== per month E (E0C, E0, E0B, A2)")
    for month in dev["per_month"]["E0C"]:
        print(
            month, *(f"{dev['per_month'][a][month]['E']:+.2f}" for a in ("E0C", "E0", "E0B", "A2"))
        )
    print("== lead bands year1/year2/K (E0C, E0, A2, E0B)")
    for label, bands in (
        ("year1", dev["lead_bands"]["year1"]),
        ("year2", dev["lead_bands"]["year2"]),
        ("K", confirm["lead_bands"]),
    ):
        for arm in ("E0C", "E0", "A2", "E0B"):
            print(label, arm, " ".join(f"{v:+.1f}" for v in bands[arm].values()))
    print("== reliability Y")
    for arm, shares in dev["reliability_Y"].items():
        print(arm, " ".join(f"{q}:{v:.3f}" for q, v in shares.items()))


if __name__ == "__main__":
    main()
