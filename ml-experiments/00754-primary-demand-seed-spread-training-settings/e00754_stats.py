"""Experiment 754: the resampling statistics of the decision rule, on per-block sums.

The functions `draw_counts`, `seed_means`, `weighted_variance`, `bca`, and `leave_one_out` and the
test `pitman_morgan` are copied from `ml-experiments/00746-solar-seed-spread-training-settings/
e00746_score.py` at commit `75ab6a530` (`mean_q50_variance` is not needed: the root-mean-square seed
standard deviation of q50 here is a point estimate). They are adapted to stratify the blocks and the
seeds by refit: each resample draws, at every refit, 7-day blocks of origin days with replacement
within the refit's month and as many seed indices with replacement as the refit has seeds, and the
same draws are used for every arm and every group.

**Inputs.** For one arm and one group of Primaries, at refit `r` with `S` seeds and `nb` blocks:

- `crps_block[r]`, shape `(S, nb)`: each seed's sum of the per-row CRPS (points of capacity) over
  the headline rows of each block;
- `counts[r]`, shape `(nb,)`: the headline rows of each block (the same for every arm);
- `served_block[r]`, shape `(nb,)`: the same sum for the served forecast of all `S` seeds;
- `served_jack[r]`, shape `(S, nb)`: the served forecast with each seed left out in turn;
- `served_draw[r]`, shape `(D, nb)`: the served forecast of each of `D` pre-drawn multisets of
  `S` seed indices.

**Statistics** (arm `a` against the control `c`). `R` is the square root of the ratio of the mean
over refits of the across-seed variance (ddof 1) of single-seed CRPS. `d` is the mean over refits
and seeds of the change in single-seed CRPS, pooled by rows (a refit's weight is its resampled row
count). `D` is the change in the CRPS of the served forecast, pooled by rows, with each resample
paired with one of the `D` seed multisets at each refit.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

NONFINITE_LIMIT = 0.001
"""The largest share of resamples whose statistic may be non-finite before `bca` raises."""


@dataclass
class GroupData:
    """One arm's sums at every refit, for one group of Primaries (see the module docstring)."""

    crps_block: list[np.ndarray]
    counts: list[np.ndarray]
    served_block: list[np.ndarray]
    served_jack: list[np.ndarray]
    served_draw: list[np.ndarray]


@dataclass
class Resamples:
    """The shared resamples: per refit, block counts, seed counts, and served-set indices."""

    blocks: list[np.ndarray]
    seeds: list[np.ndarray]
    pairing: list[np.ndarray]


def draw_counts(*, generator: np.random.Generator, size: int, draws: int) -> np.ndarray:
    """Return how often each of `size` items is drawn in each of `draws` resamples."""
    drawn = generator.integers(0, size, size=(draws, size))
    counts = np.zeros((draws, size))
    np.add.at(counts, (np.arange(draws)[:, None], drawn), 1.0)
    return counts


def make_resamples(
    *,
    n_blocks: list[int],
    n_seeds: list[int],
    n_sets: list[int],
    resamples: int,
    seed: int,
) -> Resamples:
    """Return the resamples: the same for every arm, because the generator's seed is fixed.

    Args:
        n_blocks: The number of 7-day blocks at each refit.
        n_seeds: The number of seeds at each refit.
        n_sets: The number of pre-drawn served-forecast seed sets at each refit.
        resamples: The number of resamples.
        seed: The generator's seed.

    Returns:
        The resamples: block counts, seed counts, and set indices for every resample.
    """
    generator = np.random.default_rng(seed)
    blocks, seeds, pairing = [], [], []
    for nb, ns, nd in zip(n_blocks, n_seeds, n_sets, strict=True):
        blocks.append(draw_counts(generator=generator, size=nb, draws=resamples))
        seeds.append(draw_counts(generator=generator, size=ns, draws=resamples))
        pairing.append(generator.integers(0, nd, size=resamples))
    return Resamples(blocks=blocks, seeds=seeds, pairing=pairing)


def served_sets(*, n_seeds: int, sets: int, seed: int) -> np.ndarray:
    """Return `sets` multisets of `n_seeds` seed indices drawn with replacement, shape (sets, n)."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, n_seeds, size=(sets, n_seeds))


def seed_means(*, block: np.ndarray, blocks: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return each seed's mean over the drawn blocks' headline rows, shape (resamples, seeds).

    Args:
        block: Per-seed block sums, shape (blocks, seeds).
        blocks: How often each block is drawn, shape (resamples, blocks).
        counts: The headline rows per block.

    Returns:
        The mean single-seed CRPS of each seed in each resample.
    """
    return (blocks @ block) / (blocks @ counts)[:, None]


def weighted_variance(*, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the ddof-1 variance across seeds of each row of `values`, seeds counted by weight."""
    n = weights.sum(axis=1)
    mean = (weights * values).sum(axis=1) / n
    return (weights * (values - mean[:, None]) ** 2).sum(axis=1) / (n - 1)


def leave_one_out(n: int) -> np.ndarray:
    """Return the seed weights of the n jackknife samples, each leaving one seed out."""
    return np.ones((n, n)) - np.eye(n)


def spread_and_change(
    *,
    a: GroupData,
    c: GroupData,
    blocks: list[np.ndarray],
    weights: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return log R and d of arm `a` against `c`, one value per resample.

    Args:
        a: The arm's sums.
        c: The control's sums.
        blocks: Per refit, how often each block is drawn, shape (resamples, blocks).
        weights: Per refit, how often each seed is drawn, shape (resamples, seeds).

    Returns:
        `log R` (the log of the square root of the ratio of mean variances) and `d`.
    """
    var_a = var_c = rows_total = d_sum = 0.0
    for r, cnt in enumerate(a.counts):
        rows = blocks[r] @ cnt
        mean_a = seed_means(block=a.crps_block[r].T, blocks=blocks[r], counts=cnt)
        mean_c = seed_means(block=c.crps_block[r].T, blocks=blocks[r], counts=cnt)
        var_a = var_a + weighted_variance(values=mean_a, weights=weights[r])
        var_c = var_c + weighted_variance(values=mean_c, weights=weights[r])
        w = weights[r]
        d_sum = d_sum + rows * (w * (mean_a - mean_c)).sum(axis=1) / w.sum(axis=1)
        rows_total = rows_total + rows
    return 0.5 * (np.log(var_a) - np.log(var_c)), np.asarray(d_sum / rows_total)


def served_change(
    *,
    a: GroupData,
    c: GroupData,
    blocks: list[np.ndarray],
    pairing: list[np.ndarray] | None = None,
    jack: tuple[int, int] | None = None,
) -> np.ndarray:
    """Return D, the change in the served forecast's CRPS, one value per resample.

    Args:
        a: The arm's sums.
        c: The control's sums.
        blocks: Per refit, how often each block is drawn, shape (resamples, blocks).
        pairing: Per refit, which pre-drawn seed set each resample uses; None uses the served
            forecast of every seed.
        jack: A (refit, seed) cell to leave out: that refit's served forecast omits the seed.

    Returns:
        D in each resample, in points of capacity (the arm's CRPS minus the control's).
    """
    total = rows_total = 0.0
    for r, cnt in enumerate(a.counts):
        if pairing is not None:
            diff = (a.served_draw[r] - c.served_draw[r])[pairing[r]]
            total = total + (blocks[r] * diff).sum(axis=1)
        else:
            if jack is not None and jack[0] == r:
                diff1 = a.served_jack[r][jack[1]] - c.served_jack[r][jack[1]]
            else:
                diff1 = a.served_block[r] - c.served_block[r]
            total = total + blocks[r] @ diff1
        rows_total = rows_total + blocks[r] @ cnt
    return np.asarray(total / rows_total)


def bca(
    *,
    estimate: float,
    boot: np.ndarray,
    jack: np.ndarray,
    level: float,
    label: str,
    nonfinite_limit: float = NONFINITE_LIMIT,
) -> tuple[float, float]:
    """Return the bias-corrected and accelerated interval of a statistic.

    Resamples whose statistic is not finite are dropped. The count dropped is printed, and the
    function raises if more than `nonfinite_limit` of the resamples are dropped, or if all are.

    Args:
        estimate: The statistic on the full sample.
        boot: The statistic on each resample.
        jack: The statistic with each refit-and-seed cell left out in turn.
        level: The two-sided coverage, such as 0.9875.
        label: The statistic's name in the printed count and the message.
        nonfinite_limit: The largest share of resamples that may be dropped.

    Returns:
        The lower and upper ends.
    """
    finite = np.isfinite(boot)
    dropped = int((~finite).sum())
    print(f"{label}: {dropped} of {len(boot):,} resamples not finite, dropped", flush=True)
    if dropped == len(boot):
        msg = f"{label}: none of the {len(boot):,} resamples is finite"
        raise ValueError(msg)
    if dropped > nonfinite_limit * len(boot):
        msg = (
            f"{label}: {dropped} of {len(boot):,} resamples are not finite, over "
            f"{nonfinite_limit:.1%}"
        )
        raise ValueError(msg)
    boot = boot[finite]
    share = (np.sum(boot < estimate) + 0.5 * np.sum(boot == estimate)) / len(boot)
    share = min(max(share, 0.5 / len(boot)), 1.0 - 0.5 / len(boot))
    z0 = stats.norm.ppf(share)
    deviation = jack.mean() - jack
    denominator = 6.0 * float((deviation**2).sum()) ** 1.5
    acceleration = (
        float((deviation**3).sum()) / denominator
        if np.isfinite(denominator) and denominator > 0
        else 0.0
    )
    ends = []
    for tail in ((1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0):
        z = stats.norm.ppf(tail)
        adjusted = stats.norm.cdf(z0 + (z0 + z) / (1.0 - acceleration * (z0 + z)))
        ends.append(float(np.quantile(boot, adjusted)))
    return ends[0], ends[1]


def percentile_interval(*, boot: np.ndarray, level: float) -> tuple[float, float]:
    """Return the plain percentile interval of the finite resamples, for the BCa check."""
    finite = boot[np.isfinite(boot)]
    tail = (1.0 - level) / 2.0
    return float(np.quantile(finite, tail)), float(np.quantile(finite, 1.0 - tail))


def contrast(
    *,
    a: GroupData,
    c: GroupData,
    resamples: Resamples,
    level: float,
    label: str,
    nonfinite_limit: float = NONFINITE_LIMIT,
    keep_boots: bool = False,
) -> dict:
    """Return R, d, and D of arm `a` against `c` with BCa intervals (R on the log scale).

    The keys are `R`, `d`, `D`, each with `_lower` and `_upper`, and `refit_d`, the per-refit
    change in mean single-seed CRPS as a list. With `keep_boots`, `boots` holds each statistic's
    resamples (R on the log scale), for the percentile intervals of the checks.
    """
    n_refits = len(a.counts)
    seeds_per_refit = [x.shape[0] for x in a.crps_block]
    ones_blocks = [np.ones((1, x.shape[1])) for x in a.crps_block]
    ones_weights = [np.ones((1, s)) for s in seeds_per_refit]
    log_r_full, d_full = spread_and_change(a=a, c=c, blocks=ones_blocks, weights=ones_weights)
    big_d_full = served_change(a=a, c=c, blocks=ones_blocks)
    # The resamples draw seed multisets with replacement, which hold fewer distinct seeds than the
    # served forecast of all seeds. BCa therefore runs on the statistic of the pre-drawn sets, and
    # both ends are shifted by the multiset bias, so the interval is about the served forecast.
    all_sets = [np.arange(x.shape[0]) for x in a.served_draw]
    big_d_sets = float(served_change(a=a, c=c, blocks=ones_blocks, pairing=all_sets).mean())
    big_d_bias = float(big_d_full[0]) - big_d_sets
    log_r_boot, d_boot = spread_and_change(
        a=a, c=c, blocks=resamples.blocks, weights=resamples.seeds
    )
    big_d_boot = served_change(a=a, c=c, blocks=resamples.blocks, pairing=resamples.pairing)
    log_r_jack, d_jack, big_d_jack = [], [], []
    for r in range(n_refits):
        for s in range(seeds_per_refit[r]):
            weights = [w.copy() for w in ones_weights]
            weights[r][0, s] = 0.0
            lr, dd = spread_and_change(a=a, c=c, blocks=ones_blocks, weights=weights)
            log_r_jack.append(lr[0])
            d_jack.append(dd[0])
            big_d_jack.append(served_change(a=a, c=c, blocks=ones_blocks, jack=(r, s))[0])
    out: dict = {}
    boots: dict[str, np.ndarray] = {}
    for name, estimate, boot, jack, log in (
        ("R", float(log_r_full[0]), log_r_boot, np.array(log_r_jack), True),
        ("d", float(d_full[0]), d_boot, np.array(d_jack), False),
        ("D", big_d_sets, big_d_boot, np.array(big_d_jack), False),
    ):
        lower, upper = bca(
            estimate=estimate,
            boot=boot,
            jack=jack,
            level=level,
            label=f"{label} {name}",
            nonfinite_limit=nonfinite_limit,
        )
        boots[name] = boot
        if name == "D":
            out["D_multiset_bias"] = big_d_bias
        shift = big_d_bias if name == "D" else 0.0
        shown = (estimate + shift, lower + shift, upper + shift)
        if log:
            shown = (float(np.exp(estimate)), float(np.exp(lower)), float(np.exp(upper)))
        out |= {name: shown[0], f"{name}_lower": shown[1], f"{name}_upper": shown[2]}
    refit_d = []
    for r in range(n_refits):
        cnt = a.counts[r]
        mean_a = a.crps_block[r].sum(axis=1) / cnt.sum()
        mean_c = c.crps_block[r].sum(axis=1) / cnt.sum()
        refit_d.append(float((mean_a - mean_c).mean()))
    out["refit_d"] = refit_d
    if keep_boots:
        out["boots"] = boots
    return out


def pitman_morgan(*, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Return the Pitman-Morgan test of equal variance of two paired samples.

    The variances are equal exactly when the sum and the difference are uncorrelated, so the test
    is the t test of that correlation with n - 2 degrees of freedom.

    Args:
        x: One arm's per-seed values.
        y: The other arm's values of the same seeds.

    Returns:
        The variance ratio, the correlation of the sum and the difference, and the two-sided p.
    """
    n = len(x)
    if n < 4:
        return {"pm_variance_ratio": float("nan"), "pm_r": float("nan"), "pm_p": float("nan")}
    r = float(np.corrcoef(x + y, x - y)[0, 1])
    t = r * np.sqrt((n - 2) / max(1.0 - r * r, 1e-300))
    return {
        "pm_variance_ratio": float(np.var(x, ddof=1) / np.var(y, ddof=1)),
        "pm_r": r,
        "pm_p": float(2.0 * stats.t.sf(abs(t), df=n - 2)),
    }
