"""Guard tests: the sealed marker's refusals, the verdict's stop rules, and the heuristic's rows.

These tests import experiment 740's and 751's modules, so they need the closure on `PYTHONPATH`
(`source ml-experiments/00524*/env.sh` on the workstation). Without it they skip, as CI intends;
set `E771_REQUIRE_CLOSURE=1` to make a missing closure a failure instead.
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QUANTILES = (
    "q01",
    "q02",
    "q05",
    "q10",
    "q20",
    "q35",
    "q50",
    "q65",
    "q80",
    "q90",
    "q95",
    "q98",
    "q99",
)


def _need(name: str) -> ModuleType:
    """Return the closure module, skipping (or failing, if required) when it is absent."""
    try:
        return __import__(name)
    except ImportError:
        if os.environ.get("E771_REQUIRE_CLOSURE") == "1":
            raise
        pytest.skip(f"{name} is not on PYTHONPATH")


def _sealed() -> ModuleType:
    _need("e00740_common")
    return __import__("e00771_sealed")


def _git_ok(arguments: list[str]) -> tuple[int, str]:
    if arguments[0] == "show":
        return 0, "- development_verdict: supported\n"
    return 0, ""


def _verdict_file(tmp_path: Path, verdict: str = "supported") -> Path:
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"verdict": verdict}))
    return path


def _marker(tmp_path: Path, verdict: Path) -> Path:
    marker = tmp_path / "m.json"
    digest = hashlib.sha256(verdict.read_bytes()).hexdigest()
    marker.write_text(json.dumps({"commit": "abc", "verdict_sha256": digest}))
    return marker


def test_missing_marker_refuses(tmp_path: Path) -> None:
    sealed = _sealed()
    assert sealed.marker_problems(
        marker_path=tmp_path / "m.json", verdict_path=tmp_path / "v.json", run_git=_git_ok
    )


def test_marker_that_is_not_an_object_refuses(tmp_path: Path) -> None:
    sealed = _sealed()
    marker = tmp_path / "m.json"
    marker.write_text("[1, 2]")
    assert sealed.marker_problems(
        marker_path=marker, verdict_path=_verdict_file(tmp_path), run_git=_git_ok
    )


def test_marker_accepts_matching_hash_and_verdict(tmp_path: Path) -> None:
    sealed = _sealed()
    verdict = _verdict_file(tmp_path)
    marker = _marker(tmp_path, verdict)
    assert sealed.marker_problems(marker_path=marker, verdict_path=verdict, run_git=_git_ok) == []
    verdict.write_text(json.dumps({"verdict": "refuted"}))
    assert sealed.marker_problems(marker_path=marker, verdict_path=verdict, run_git=_git_ok)


def test_marker_needs_the_same_development_verdict_in_result_md(tmp_path: Path) -> None:
    sealed = _sealed()
    verdict = _verdict_file(tmp_path)
    marker = _marker(tmp_path, verdict)
    for text in ("no line\n", "development_verdict:\n", "development_verdict: refuted\n"):
        assert sealed.marker_problems(
            marker_path=marker, verdict_path=verdict, run_git=lambda a, t=text: (0, t)
        )


def _contrast(point: float, half: float) -> dict[str, float]:
    return {"point": point, "lower": point - half, "upper": point + half}


def test_verdict_stop_rules_and_order() -> None:
    _need("e00751_stats")
    import e00771_stats as stats

    c = _contrast(-0.3, 0.1)
    with pytest.raises(stats.StopRuleError):
        stats.verdict(c1=c, c2=c, stops={})
    ok = dict.fromkeys(stats.STOP_RULES, np.True_)
    assert stats.verdict(c1=c, c2=c, stops=ok) == "supported"
    assert stats.verdict(c1=_contrast(0.3, 0.1), c2=c, stops=ok) == "refuted"
    small = _contrast(-0.05, 0.02)
    assert stats.verdict(c1=small, c2=small, stops=ok) == "small gain"
    assert stats.verdict(c1=_contrast(0.0, 0.5), c2=c, stops=ok) == "partly supported"
    wide = _contrast(0.0, 0.5)
    assert stats.verdict(c1=wide, c2=wide, stops=ok) == "inconclusive"


def test_verdict_refuses_a_non_finite_bound() -> None:
    _need("e00751_stats")
    import e00771_stats as stats

    ok = dict.fromkeys(stats.STOP_RULES, True)
    with pytest.raises(ValueError, match="non-finite"):
        stats.verdict(c1=_contrast(float("nan"), 0.1), c2=_contrast(-0.3, 0.1), stops=ok)


def test_heuristic_rows_follow_the_scored_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The heuristic's rows are cut like the arms': origin relabelled to 12:00, sorted, 14 days."""
    for name in ("e00740_common", "e00740_score", "e00740_baselines", "e00751_score"):
        _need(name)
    import e00771_baselines as baselines
    import e00771_control as mine
    import polars as pl

    monkeypatch.setenv("E771_ROOT", str(tmp_path))
    rng = np.random.default_rng(0)
    origins = [datetime(2025, 3, d, 9, tzinfo=UTC) for d in (1, 2)]
    frames = []
    for series in (28, 27):
        for origin in origins:
            valid = [origin + timedelta(minutes=30 * i) for i in range(1, 15 * 48)]
            q = np.sort(rng.normal(0.3, 0.05, (len(valid), 13)), axis=1)
            frames.append(
                pl.DataFrame(
                    {
                        "time_series_id": pl.Series([series] * len(valid), dtype=pl.Int32),
                        "power_fcst_init_time": pl.Series([origin] * len(valid)).cast(
                            pl.Datetime("us", "UTC")
                        ),
                        "valid_time": pl.Series(valid).cast(pl.Datetime("us", "UTC")),
                        **{c: q[:, i] for i, c in enumerate(QUANTILES)},
                        "mean": q[:, 6],
                    }
                )
            )
    raw = pl.concat(frames).sample(fraction=1.0, shuffle=True, seed=1)
    folder = tmp_path / "arm_O2" / "work" / "o2" / "seed_preds13" / "K_LG35_B1"
    folder.mkdir(parents=True)
    for seed in mine.SEEDS:
        raw.write_parquet(folder / f"2025-03_s{seed}.parquet")
    table = raw.select(*baselines.KEYS, *QUANTILES).with_columns(members=pl.lit(3))
    table = table.filter(pl.col("valid_time").dt.hour() < 12)  # the heuristic covers some rows
    truth = pl.DataFrame(
        {
            "time_series_id": pl.Series([28] * 2000 + [27] * 2000, dtype=pl.Int32),
            "valid_time": pl.Series(
                [
                    datetime(2025, 3, 1, 12, tzinfo=UTC) + timedelta(minutes=30 * (i % 2000))
                    for i in range(4000)
                ]
            ).cast(pl.Datetime("us", "UTC")),
            "power": pl.Series(rng.normal(0.3, 0.05, 4000), dtype=pl.Float32),
        }
    )
    rows = baselines.heuristic_scores(month="2025-03", table=table, truth=truth)
    assert rows
    for row in rows:
        assert 0 < row["rows_covered"] <= row["rows"]
        assert row["heuristic_crps_sum"] > 0
        assert row["o2_crps_sum"] > 0
