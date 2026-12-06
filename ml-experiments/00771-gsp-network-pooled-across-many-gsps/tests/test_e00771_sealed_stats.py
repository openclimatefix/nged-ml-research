"""Guard tests: the sealed marker's refusals, and the verdict's stop rules (CPU, no torch)."""

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sealed() -> ModuleType:
    pytest.importorskip("e00740_common", reason="experiment 740's closure is not on PYTHONPATH")
    import e00771_sealed

    return e00771_sealed


def _git_ok(arguments: list[str]) -> tuple[int, str]:
    if arguments[0] == "show":
        return 0, "## Development verdict\n"
    return 0, ""


def test_missing_marker_refuses(tmp_path: Path) -> None:
    sealed = _sealed()
    problems = sealed.marker_problems(
        marker_path=tmp_path / "m.json", verdict_path=tmp_path / "v.json", run_git=_git_ok
    )
    assert problems


def test_marker_needs_matching_verdict_hash(tmp_path: Path) -> None:
    sealed = _sealed()
    verdict = tmp_path / "v.json"
    verdict.write_text('{"verdict": "supported"}')
    marker = tmp_path / "m.json"
    good = hashlib.sha256(verdict.read_bytes()).hexdigest()
    marker.write_text(json.dumps({"commit": "abc", "verdict_sha256": good}))
    assert sealed.marker_problems(marker_path=marker, verdict_path=verdict, run_git=_git_ok) == []
    verdict.write_text('{"verdict": "refuted"}')
    assert sealed.marker_problems(marker_path=marker, verdict_path=verdict, run_git=_git_ok)


def test_marker_needs_development_verdict_in_result_md(tmp_path: Path) -> None:
    sealed = _sealed()
    verdict = tmp_path / "v.json"
    verdict.write_text("{}")
    marker = tmp_path / "m.json"
    marker.write_text(
        json.dumps({"commit": "abc", "verdict_sha256": hashlib.sha256(b"{}").hexdigest()})
    )
    assert sealed.marker_problems(
        marker_path=marker, verdict_path=verdict, run_git=lambda a: (0, "no heading\n")
    )


def _contrast(point: float, half: float) -> dict[str, float]:
    return {"point": point, "lower": point - half, "upper": point + half}


def test_verdict_refuses_without_stop_rules() -> None:
    pytest.importorskip("e00751_stats", reason="experiment 751's folder is not on PYTHONPATH")
    import e00771_stats as stats

    c = _contrast(-0.3, 0.1)
    with pytest.raises(stats.StopRuleError):
        stats.verdict(c1=c, c2=c, stops={})
    ok = dict.fromkeys(stats.STOP_RULES, np.True_)
    assert stats.verdict(c1=c, c2=c, stops=ok) == "supported"
    assert stats.verdict(c1=_contrast(0.3, 0.1), c2=c, stops=ok) == "refuted"
    assert (
        stats.verdict(c1=_contrast(-0.05, 0.02), c2=_contrast(-0.05, 0.02), stops=ok)
        == "small gain"
    )
    assert stats.verdict(c1=_contrast(0.0, 0.5), c2=c, stops=ok) == "partly supported"
    wide = _contrast(0.0, 0.5)
    assert stats.verdict(c1=wide, c2=wide, stops=ok) == "inconclusive"
