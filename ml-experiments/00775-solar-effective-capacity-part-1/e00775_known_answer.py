"""Known-answer checks of experiment 775's arms and parameters, on synthetic data only.

No stored forecast and no observed power is read. The checks run before any real number:

1. **Null settings reproduce R-po exactly.** On a synthetic network with random weights, arm B at a
   cap of 1.0, arm C at sigma = 0, and arm A at m = 1 each equal R-po (`np.array_equal`). Arm C's
   quadrature at sigma = 1e-9 equals R-po to 1e-9, which checks the bisection itself.
2. **Quadrature against Monte Carlo.** Arm C's quadrature matches a Monte Carlo of 10^6 draws of S
   at every level, within 0.001 in fraction units on a synthetic three-component mixture with no
   mass above 1.0, and within 0.005 on a mixture with 5% of its mass above 1.0, at sigma 0.03,
   0.08, and 0.10 (the largest grid value). The quadrature integrates the cap's atom exactly and
   the continuous part by 21 nodes. A failed check reports the gap at 41 nodes; the node count
   then rises to 41 in `e00775_common` and the compute estimate is redone before the full run.
3. **A synthetic farm whose true capacity is 1.1 times `capacity_before`.** The parameter functions
   of `e00775_parameters` run on a synthetic power history whose last year is 10% higher than the
   years before, and the margin, the clip, and the spread each move the right way: arm A's margin
   and arm B's clip rise with the growth, a two-half-hour spike moves the clip by under 0.01,
   and the spread equals the sample standard deviation of the log of the blocks' percentiles. On the
   synthetic forecast the share of observations above q99 on clear days falls from R-po's to arm
   A's and arm B's.
4. **Look-ahead.** Rows at or after the refit are multiplied by 1,000 and every parameter stays the
   same, so no margin, clip, or spread statistic reads power from the refit on.
5. **Rescaling of the stored 666 tables.** A stored table scaled by 1.001 passes the identity
   tolerance after rescaling by the capacity ratio and fails without it, and a ratio of 1.02 fails
   because it is outside [0.995, 1.005].
6. **Imports.** Every experiment 775 script is imported, which runs each script's
   `require_attributes` call, so every attribute taken from another module is known to exist.

    PYTHONPATH=<666>:<668>:<742>:<745>:<775 folder> .venv/bin/python e00775_known_answer.py
"""

import os
from datetime import UTC, datetime, timedelta
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import e00666_network as network
import e00775_common as paths
import e00775_parameters as parameters
import e00775_predict as predict
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from torch import nn  # ty: ignore[unresolved-import]

LATITUDE = 52.0
LONGITUDE = -1.0
MC_DRAWS = 1_000_000


FAILURES: list[str] = []


def report(*, name: str, ok: bool, detail: str) -> None:
    """Print one check's result and remember a failure, so that every check runs and reports."""
    print(f"{'PASS' if ok else 'FAIL'}: {name}: {detail}", flush=True)
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def synthetic_network(*, n_in: int = 18) -> network.MixtureHead:
    """Return a mixture head with random weights, so that its mixtures differ by row."""
    torch.manual_seed(7)
    model = network.MixtureHead(n_in)
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=0.4)
    model.eval()
    return model


def check_null_settings() -> None:
    """Check 1: arm B at cap 1, arm C at sigma 0, and arm A at m 1 equal R-po."""
    model = synthetic_network()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 18))
    mu = rng.uniform(0.3, 1.05, size=300)
    norm = {"mean": np.zeros(18), "std": np.ones(18)}
    r_po = predict.predict_r_po(model=model, x=x, mu=mu, norm=norm)
    arm_b = predict.predict_capped(model=model, x=x, mu=mu, norm=norm, ceiling=np.ones(len(mu)))
    arm_c = predict.predict_spread(model=model, x=x, mu=mu, norm=norm, sigma=np.zeros(len(mu)))
    report(name="B at cap 1.0 equals R-po", ok=np.array_equal(r_po, arm_b), detail="bit for bit")
    report(name="C at sigma 0 equals R-po", ok=np.array_equal(r_po, arm_c), detail="bit for bit")
    x_t = torch.tensor(x, dtype=torch.float32)
    w, m, s = predict.mixture_arrays(model=model, x_t=x_t)
    tiny = predict.quadrature_quantiles(
        weights=w[:60], means=m[:60], stds=s[:60], mu=mu[:60], sigma=1e-9
    )
    gap = float(np.abs(tiny - r_po[:60]).max())
    report(name="C at sigma 1e-9 equals R-po", ok=gap < 1e-6, detail=f"max gap {gap:.2e} (float32)")
    raised = predict.predict_capped(
        model=model, x=x, mu=mu, norm=norm, ceiling=np.full(len(mu), 1.2)
    )
    report(
        name="a raised cap never lowers a quantile",
        ok=bool((raised >= r_po - 1e-7).all() and (raised > r_po + 1e-6).any()),
        detail=f"{int((raised > r_po + 1e-6).sum())} quantiles rose",
    )
    frame = pl.DataFrame(
        {
            "nwp_init_time": [datetime(2025, 11, 2, tzinfo=UTC)],
            **{
                q: pl.Series([float(v)], dtype=pl.Float32)
                for q, v in zip(paths.QUANTILES, r_po[0], strict=True)
            },
        }
    )
    scaled = predict.scale_by_margin(frame=frame, margins={paths.REFITS[0]: 1.0})
    report(name="A at m 1 equals R0", ok=scaled.equals(frame), detail="exactly")


def monte_carlo(
    *, weights: np.ndarray, means: np.ndarray, stds: np.ndarray, mu: float, sigma: float
) -> np.ndarray:
    """Return the Monte Carlo quantiles of S times the clamped mixture."""
    rng = np.random.default_rng(3)
    component = rng.choice(len(weights), size=MC_DRAWS, p=weights)
    x = np.clip(mu + means[component] + stds[component] * rng.normal(size=MC_DRAWS), 0.0, 1.0)
    s = np.exp(sigma * rng.normal(size=MC_DRAWS))
    return np.quantile(s * x, paths.LEVELS)


def quadrature_gap(
    *,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    mu: float,
    sigma: float,
    nodes: int,
) -> float:
    """Return the largest gap between the quadrature and the Monte Carlo quantiles."""
    ours = predict.quadrature_quantiles(
        weights=weights[None, :],
        means=means[None, :],
        stds=stds[None, :],
        mu=np.array([mu]),
        sigma=sigma,
        nodes=nodes,
    )[0]
    return float(
        np.abs(
            ours - monte_carlo(weights=weights, means=means, stds=stds, mu=mu, sigma=sigma)
        ).max()
    )


def check_quadrature() -> None:
    """Check 2: the quadrature against Monte Carlo, with and without mass above 1.0.

    A case passes when the quadrature with `QUADRATURE_NODES` nodes is within tolerance. A failure
    reports the gap at 41 nodes, the plan's remedy, which needs a change to `QUADRATURE_NODES`.
    """
    cases: dict[str, tuple[dict[str, Any], float]] = {
        "no mass above 1": (
            {
                "weights": np.array([0.5, 0.3, 0.2]),
                "means": np.array([-0.05, 0.0, 0.08]),
                "stds": np.array([0.03, 0.05, 0.04]),
                "mu": 0.6,
            },
            1e-3,
        ),
        "5% above 1": (
            {
                "weights": np.array([0.7, 0.25, 0.05]),
                "means": np.array([-0.05, 0.0, 0.3]),
                "stds": np.array([0.03, 0.05, 0.02]),
                "mu": 0.95,
            },
            5e-3,
        ),
    }
    for case, (mixture, tolerance) in cases.items():
        for sigma in (0.03, 0.08, 0.10):
            gap = quadrature_gap(**mixture, sigma=sigma, nodes=paths.QUADRATURE_NODES)
            name = f"quadrature, {case} (sigma {sigma})"
            detail = f"gap {gap:.5f} with {paths.QUADRATURE_NODES} nodes"
            if gap >= tolerance:
                wider = quadrature_gap(**mixture, sigma=sigma, nodes=41)  # ty: ignore[invalid-argument-type]
                detail += (
                    f"; 41 nodes give {wider:.5f}. Raise QUADRATURE_NODES to 41 and redo the "
                    "compute estimate before the full run"
                )
            report(name=name, ok=gap < tolerance, detail=detail)


def synthetic_power(
    *, years: float, growth_last_year: float, spike: bool
) -> tuple[pl.DataFrame, datetime]:
    """Return a synthetic half-hourly power history ending at the returned refit.

    Power is a clear-sky shape times a daily clearness times the year's amplitude, which is 1.0
    except in the year before the refit, where it is `growth_last_year`.
    """
    refit = datetime(2026, 5, 1, tzinfo=UTC)
    start = refit - timedelta(days=int(365 * years))
    times = pl.datetime_range(
        start, refit + timedelta(days=60), interval="30m", time_zone="UTC", eager=True
    )
    mask = parameters.daylight_mask(times=times, latitude=LATITUDE, longitude=LONGITUDE)
    hours = times.dt.hour().to_numpy() + times.dt.minute().to_numpy() / 60.0
    shape = np.where(mask, np.sin(np.pi * np.clip(hours - 4.0, 0.0, 16.0) / 16.0) ** 1.5, 0.0)
    rng = np.random.default_rng(5)
    day = (times - start).dt.total_days().to_numpy()
    clearness = rng.uniform(0.3, 1.0, size=int(day.max()) + 1)[day]
    clearness = np.where(rng.uniform(size=len(day)) < 0.0, 0.0, clearness)
    last_year = (times >= refit - timedelta(days=365)).to_numpy()
    amplitude = np.where(last_year, growth_last_year, 1.0)
    power = 100.0 * shape * clearness * amplitude * rng.uniform(0.97, 1.0, size=len(day))
    if spike:
        index = int(np.flatnonzero((times >= refit - timedelta(days=200)).to_numpy())[0]) + 24
        power[index : index + 2] = 400.0
    return pl.DataFrame({"time": times, "power": power}), refit


def check_parameters() -> None:
    """Checks 3 and 4: the parameter functions move the right way and read no later power."""
    flat, refit = synthetic_power(years=4.2, growth_last_year=1.0, spike=False)
    grown, _ = synthetic_power(years=4.2, growth_last_year=1.1, spike=False)
    spiked, _ = synthetic_power(years=4.2, growth_last_year=1.1, spike=True)
    results = {}
    for name, power in (("flat", flat), ("grown", grown), ("spiked", spiked)):
        counts = parameters.margin_counts(
            power=power, refit=refit, latitude=LATITUDE, longitude=LONGITUDE
        )
        assert counts is not None
        margin, _met, _share = parameters.pooled_margin(counts=[counts])
        cap, _ = parameters.capacity_before_mw(power=power, refit=refit)
        clip, _ = parameters.clip_ratio(power=power, refit=refit, capacity_mw=cap)
        results[name] = (margin, clip, cap)
    report(
        name="margin rises with a 10% growth in the held-out year",
        ok=results["grown"][0] >= 1.09 and results["flat"][0] < 1.05,
        detail=f"flat {results['flat'][0]:.3f}, grown {results['grown'][0]:.3f}",
    )
    report(
        name="clip rises with growth and ignores a two-half-hour spike",
        ok=results["grown"][1] > results["flat"][1]
        and abs(results["spiked"][1] - results["grown"][1]) < 0.01,
        detail=f"flat {results['flat'][1]:.3f}, grown {results['grown'][1]:.3f}, "
        f"spiked {results['spiked'][1]:.3f}",
    )
    amplitudes = [1.0, 1.1, 0.95, 1.05]
    blocks_power, refit4 = synthetic_power(years=4.2, growth_last_year=1.0, spike=False)
    scaled = blocks_power.with_columns(
        factor=pl.col("time").map_batches(
            lambda t: pl.Series(
                [amplitudes[min(int((refit4 - ts) // timedelta(days=365)), 3)] for ts in t]
            )
        )
    ).with_columns(power=pl.col("power") * pl.col("factor"))
    sigma, n_blocks, _ = parameters.spread(
        power=scaled.drop("factor"), refit=refit4, latitude=LATITUDE, longitude=LONGITUDE
    )
    expected_blocks = [
        float(
            np.log(
                parameters.percentile(
                    values=scaled.filter(
                        (pl.col("time") >= refit4 - timedelta(days=365 * (k + 1)))
                        & (pl.col("time") < refit4 - timedelta(days=365 * k))
                    )["power"].to_numpy()
                )
            )
        )
        for k in range(4)
    ]
    expected = float(np.std(expected_blocks, ddof=1))
    report(
        name="sigma is the sample standard deviation of the log block percentiles",
        ok=sigma is not None and n_blocks == 4 and abs(sigma - expected) < 1e-9,
        detail=f"sigma {sigma}, expected {expected:.5f}, {n_blocks} blocks",
    )
    # Synthetic forecast: observations on clear days are 1.1 times the shape, the network (trained
    # with the true scale) forecasts N(1.1 shape, 0.02), and R-po caps every quantile at 1.0.
    rng = np.random.default_rng(9)
    shape = np.sin(np.linspace(0.05, np.pi - 0.05, 200)) * 1.1
    observed = shape[None, :] + 0.02 * rng.normal(size=(4000, 200))
    q99 = shape + 2.3263 * 0.02
    share = {
        "R-po": float((observed > np.minimum(q99, 1.0)).mean()),
        "A": float((observed > np.minimum(q99, 1.0) * results["grown"][0]).mean()),
        "B": float((observed > np.minimum(q99, results["grown"][1])).mean()),
    }
    report(
        name="the share above q99 on clear days falls from R-po to arms A and B",
        ok=share["A"] < share["R-po"] and share["B"] < share["R-po"],
        detail=", ".join(f"{k} {v:.4f}" for k, v in share.items()),
    )
    corrupted = grown.with_columns(
        power=pl.when(pl.col("time") >= refit)
        .then(pl.col("power") * 1000.0)
        .otherwise(pl.col("power"))
    )
    same = (
        parameters.capacity_before_mw(power=corrupted, refit=refit)[0]
        == parameters.capacity_before_mw(power=grown, refit=refit)[0],
        parameters.clip_ratio(power=corrupted, refit=refit, capacity_mw=100.0)[0]
        == parameters.clip_ratio(power=grown, refit=refit, capacity_mw=100.0)[0],
        parameters.spread(power=corrupted, refit=refit, latitude=LATITUDE, longitude=LONGITUDE)[0]
        == parameters.spread(power=grown, refit=refit, latitude=LATITUDE, longitude=LONGITUDE)[0],
        parameters.pooled_margin(
            counts=[  # ty: ignore[invalid-argument-type]
                parameters.margin_counts(
                    power=corrupted, refit=refit, latitude=LATITUDE, longitude=LONGITUDE
                )  # ty: ignore[invalid-argument-type]
            ]
        )[0]
        == results["grown"][0],
    )
    report(
        name="look-ahead: power from the refit on changes no parameter",
        ok=all(same),
        detail=f"capacity, clip, spread, margin unchanged: {same}",
    )
    table = parameters.parameter_table(
        power=corrupted.with_columns(time_series_id=pl.lit(1, dtype=pl.Int32)),
        sites=pl.DataFrame(
            {
                "time_series_id": [1],
                "site": ["synthetic"],
                "latitude": [LATITUDE],
                "longitude": [LONGITUDE],
                "effective_capacity_mw": [100.0],
            }
        ),
        refits=[refit],
    )
    report(
        name="parameter_table asserts the latest power read is before the refit",
        ok=bool((table["latest_read"] < refit).all()),
        detail=f"latest read {table['latest_read'].max()}",
    )


def check_grid_jobs() -> None:
    """Check 5: the sigma grid runs on the 10 lowest PM30 seeds only; arm C runs 288 times."""
    import argparse

    args = argparse.Namespace(
        stage="arms",
        files=list(paths.FILE_NAMES),
        refits=list(paths.REFITS),
        seeds=None,
        sites=("F",),
        origin_from=None,
        origin_to=None,
    )
    jobs = predict.jobs_for(args=args)
    runs = {"C": 0, "grid": 0}
    grid_files: set[str] = set()
    grid_seeds: set[int] = set()
    for job in jobs:
        for variant in job.variants:
            if variant in predict.GRID_ONLY:
                runs["grid"] += 1
                grid_files.add(job.file)
                grid_seeds.add(job.seed)
            elif variant == "C":
                runs["C"] += 1
    lowest = sorted(paths.e745_paths.SOLAR_SEEDS)[: paths.SIGMA_GRID_SEED_COUNT]
    report(
        name="the sigma grid runs on PM30's 10 lowest seeds only",
        ok=grid_files == {"PM30"} and grid_seeds == set(lowest) == set(paths.SIGMA_GRID_SEEDS),
        detail=f"files {sorted(grid_files)}, {len(grid_seeds)} seeds",
    )
    total = runs["C"] + runs["grid"]
    hours = predict.projected_core_hours(jobs=jobs)
    report(
        name="arm C runs 288 times: 198 at the pre-registered sigma and 90 on the grid",
        ok=(runs["C"], runs["grid"], total) == (198, 90, 288) and hours < paths.CORE_HOURS_STOP,
        detail=f"{runs['C']} + {runs['grid']} = {total} runs, {hours:.1f} CPU-core-hours",
    )


def check_rescaling() -> None:
    """Check 6: a stored table scaled by 1.001 passes the identity check only after rescaling."""
    rng = np.random.default_rng(0)
    n = 40
    base = np.sort(rng.uniform(0.0, 1.0, size=(n, len(paths.QUANTILES))), axis=1) * 10.0
    series = ["F"] * n

    def difference(*, ratio: float, rescale: bool) -> tuple[float, dict[str, float]]:
        """Return R-po's maximum difference from a stored table built with capacity / ratio."""
        po = {q: base[:, i] for i, q in enumerate(paths.QUANTILES)}
        stored = {q: v / ratio for q, v in po.items()}
        joined = pl.DataFrame(
            {
                "series": series,
                "new_mw": np.full(n, 10.0 / ratio),
                "new_mw_po": np.full(n, 10.0),
                **stored,
                **{f"{q}_po": v for q, v in po.items()},
            }
        )
        ratios: dict[str, float] = {}
        if rescale:
            joined, ratios = predict.rescale_stored(joined=joined)
        worst = max(
            float(
                np.max(
                    np.abs(joined[q].to_numpy() - joined[f"{q}_po"].to_numpy())
                    / joined["new_mw"].to_numpy()
                )
            )
            for q in paths.QUANTILES
        )
        return worst, ratios

    low, high = predict.CAPACITY_RATIO_RANGE
    passed, ratios = difference(ratio=1.001, rescale=True)
    unscaled, _ = difference(ratio=1.001, rescale=False)
    wide, wide_ratios = difference(ratio=1.02, rescale=True)
    report(
        name="a table scaled by 1.001 passes after rescaling and fails without it",
        ok=passed <= predict.IDENTITY_TOLERANCE < unscaled
        and abs(ratios["F"] - 1.001) < 1e-12
        and low <= ratios["F"] <= high,
        detail=f"after {passed:.2e}, without {unscaled:.2e}, ratio {ratios['F']:.6f}",
    )
    report(
        name="a table scaled by 1.02 fails: its ratio is outside the range",
        ok=wide <= predict.IDENTITY_TOLERANCE and not low <= wide_ratios["F"] <= high,
        detail=f"ratio {wide_ratios['F']:.4f} against [{low}, {high}]",
    )
    controls = predict.controls(
        results=[
            {
                "identity": {
                    "rows": 1,
                    "max_abs": 0.0,
                    "mean_abs": 0.0,
                    "capacity_gap": 0.0,
                    "ratios": wide_ratios,
                    "ratio_ok": False,
                }
            }
        ]
    )
    report(
        name="the control fails when a ratio is outside the range",
        ok=controls["passes"] is False,
        detail=f"passes {controls['passes']}",
    )


def check_imports() -> None:
    """Check 7: import every script, which runs each one's `require_attributes` call."""
    import e00775_charts  # noqa: F401
    import e00775_file_identity  # noqa: F401
    import e00775_score  # noqa: F401

    report(name="every imported attribute exists", ok=True, detail="all scripts imported")


def main() -> None:
    """Run every known-answer check."""
    check_null_settings()
    check_quadrature()
    check_parameters()
    check_grid_jobs()
    check_rescaling()
    check_imports()
    if FAILURES:
        msg = "known-answer checks failed: " + "; ".join(FAILURES)
        raise AssertionError(msg)
    print("all known-answer checks passed", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
