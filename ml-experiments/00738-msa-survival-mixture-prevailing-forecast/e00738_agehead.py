# ruff: noqa: E501
"""The CPU check of the age head before any GPU fit: fit it on injected rows, then read AH1, AH2, and AH3.

The check fits the same `AgeHead` module that the survival arms carry, on the history-only inputs
of injected rows from one fold, and scores it on held-out injected rows and on real rows. It reads no
weather and no frozen base, so it runs on the CPU in minutes. Three stop rules decide it:

- AH1: the mean absolute error of the posterior-median age, on visible shifts of 3 to 13 days with a
  depth of 2 noise units or more, is at most `AGE_MAE_MAX_DAYS`.
- AH2: the area under the ROC curve of the probability of a visible shift, those shifts against the
  real training rows, is at least `AGE_AUC_MIN`.
- AH3: the share of real training rows with that probability above 0.5 is at most
  `AGE_FALSE_ALARM_MAX` pooled over the folds and `AGE_FOLD_FALSE_ALARM_MAX` in any one fold.

Shifts younger than 3 days have changed no history row, and shifts under 2 noise units cannot be
separated from noise. Both are reported and neither is required.
"""

from __future__ import annotations

from typing import Any

import e00738_common as common
import e00738_model as lmdl
import e00738_survival as surv
import numpy as np
import torch  # ty: ignore[unresolved-import]

EPOCHS: int = 30
BATCH: int = 512
VISIBLE_CLASSES: slice = slice(1, 5)
"""The classes `0-2`, `3-5`, `6-10`, and `11-13` of the age head's output."""


def train_head(*, x: np.ndarray, label: np.ndarray, seed: int = 0) -> lmdl.AgeHead:
    """Fit an `AgeHead` by weighted cross-entropy and return it in evaluation mode.

    Args:
        x: The history-only inputs (N, `N_AGE_FEATURES`).
        label: The age class of each row (N,), 0 for none.
        seed: The seed of the initial order and the batches.

    Returns:
        The fitted head.
    """
    torch.manual_seed(seed)
    head = lmdl.AgeHead()
    weights = torch.from_numpy(
        surv.class_weights(counts=np.bincount(label, minlength=common.N_AGE_CLASSES))
    )
    opt = torch.optim.AdamW(head.parameters(), lr=common.HEAD_LR)
    xt = torch.from_numpy(x.astype(np.float32))
    yt = torch.from_numpy(label.astype(np.int64))
    rng = np.random.default_rng(seed)
    head.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(xt))
        for start in range(0, len(order), BATCH):
            sel = torch.from_numpy(order[start : start + BATCH])
            loss = torch.nn.functional.cross_entropy(head(xt[sel]), yt[sel], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def probabilities(*, head: lmdl.AgeHead, x: np.ndarray) -> np.ndarray:
    """Return the class probabilities (N, 6) of the rows."""
    with torch.no_grad():
        return torch.softmax(head(torch.from_numpy(x.astype(np.float32))), dim=-1).numpy()


def posterior_median_age(*, pi: np.ndarray) -> np.ndarray:
    """Return the median age in days of the visible classes, from the probabilities renormalised over them.

    Args:
        pi: The class probabilities (N, 6).

    Returns:
        The age (N,) of the first visible class at which the cumulative probability reaches 0.5.
    """
    vis = pi[:, VISIBLE_CLASSES]
    cum = np.cumsum(vis / np.maximum(vis.sum(axis=1, keepdims=True), 1e-12), axis=1)
    first = (cum >= 0.5).argmax(axis=1)
    return np.asarray(common.AGE_CLASS_DAYS[:4])[first]


def evaluate(
    *,
    pi_inj: np.ndarray,
    true_age: np.ndarray,
    depth_noise: np.ndarray,
    label: np.ndarray,
    pi_real: np.ndarray,
) -> dict[str, Any]:
    """Return AH1 and AH2 on one set of held-out injected rows, against the real rows' probabilities.

    Args:
        pi_inj: The head's probabilities on the injected rows (N, 6).
        true_age: Days from the onset of the in-force shift to the origin (any value where none).
        depth_noise: The in-force shift's depth in noise units (0 where none).
        label: The true age class of each row (0 none).
        pi_real: The head's probabilities on real training rows (M, 6).

    Returns:
        AH1 and AH2 on the required set, the constant-age error, and report-only splits by depth.
    """
    p_vis = pi_inj[:, VISIBLE_CLASSES].sum(axis=1)
    p_vis_real = pi_real[:, VISIBLE_CLASSES].sum(axis=1)
    observable = (
        (label > 0) & (true_age >= common.OBSERVABLE_DAYS) & (true_age < common.VISIBLE_DAYS)
    )
    required = observable & (depth_noise >= common.AGE_MIN_DEPTH_NOISE)
    err = np.abs(posterior_median_age(pi=pi_inj) - true_age)
    constant = (
        float(np.abs(np.median(true_age[required]) - true_age[required]).mean())
        if required.any()
        else float("nan")
    )
    by_depth: dict[str, dict[str, float | int]] = {}
    for name, lo, hi in (
        ("under 1", 0.0, 1.0),
        ("1 to 2", 1.0, 2.0),
        ("2 to 4", 2.0, 4.0),
        ("over 4", 4.0, 1e9),
    ):
        sel = observable & (depth_noise >= lo) & (depth_noise < hi)
        by_depth[name] = {
            "n": int(sel.sum()),
            "mae_days": float(err[sel].mean()) if sel.any() else float("nan"),
            "auc": surv.auc(positive=p_vis[sel], negative=p_vis_real),
        }
    young = (label > 0) & (true_age < common.OBSERVABLE_DAYS) & (depth_noise >= 2.0)
    older = (label == common.N_AGE_CLASSES - 1) & (depth_noise >= 2.0)
    return {
        "n_required": int(required.sum()),
        "s1_mae_days": float(err[required].mean()) if required.any() else float("nan"),
        "constant_age_mae_days": constant,
        "s2_auc": surv.auc(positive=p_vis[required], negative=p_vis_real),
        "by_depth": by_depth,
        "report_only": {
            "auc_ages_0_to_2": surv.auc(positive=p_vis[young], negative=p_vis_real),
            "mean_p_older_on_older_shifts": float(pi_inj[older, 5].mean()) if older.any() else None,
            "mean_p_visible_on_older_shifts": float(p_vis[older].mean()) if older.any() else None,
        },
    }


def verdict(
    *, held: dict[str, dict[str, Any]], s3_by_fold: dict[str, float], s3_pooled: float
) -> dict[str, Any]:
    """Return the pass or fail of AH1, AH2, and AH3 over the held-out sets and the folds.

    Args:
        held: The `evaluate` output of each held-out set (the training fold's pass 0 and the last fold).
        s3_by_fold: The share of real rows with a visible-shift probability over 0.5, by fold.
        s3_pooled: The same share over every fold's real rows.

    Returns:
        Each rule's value, limit, and result, and `passed`.
    """
    s1 = {k: v["s1_mae_days"] for k, v in held.items()}
    s2 = {k: v["s2_auc"] for k, v in held.items()}
    ok1 = all(v <= common.AGE_MAE_MAX_DAYS for v in s1.values())
    ok2 = all(v >= common.AGE_AUC_MIN for v in s2.values())
    ok3 = s3_pooled <= common.AGE_FALSE_ALARM_MAX and all(
        v <= common.AGE_FOLD_FALSE_ALARM_MAX for v in s3_by_fold.values()
    )
    return {
        "s1": {"value": s1, "limit": common.AGE_MAE_MAX_DAYS, "passed": bool(ok1)},
        "s2": {"value": s2, "limit": common.AGE_AUC_MIN, "passed": bool(ok2)},
        "s3": {
            "pooled": s3_pooled,
            "by_fold": s3_by_fold,
            "limit": common.AGE_FALSE_ALARM_MAX,
            "limit_fold": common.AGE_FOLD_FALSE_ALARM_MAX,
            "passed": bool(ok3),
        },
        "passed": bool(ok1 and ok2 and ok3),
    }


def transfer_table(
    *, pi_inside: np.ndarray, age_inside: np.ndarray, pi_outside: np.ndarray
) -> dict[str, Any]:
    """Return the head's probability of a visible shift inside the real transfers and outside them.

    Args:
        pi_inside: The probabilities (N, 6) at origins inside a hand-filtered real transfer.
        age_inside: Days from each transfer's onset to the origin (N,).
        pi_outside: The probabilities (M, 6) at the daily origins outside every transfer.

    Returns:
        Row counts, mean probability, the share above 0.5, and the area under the ROC curve, for all
        inside rows and for those 3 days or more after the onset (the first 3 days change no history row).
    """
    p_in = pi_inside[:, VISIBLE_CLASSES].sum(axis=1)
    p_out = pi_outside[:, VISIBLE_CLASSES].sum(axis=1)
    out: dict[str, Any] = {
        "outside": {"n": int(p_out.size), "mean": float(p_out.mean()) if p_out.size else None}
    }
    for name, sel in (
        ("inside_all", np.ones(p_in.size, bool)),
        ("inside_age_3_days_or_more", age_inside >= common.OBSERVABLE_DAYS),
    ):
        out[name] = {
            "n": int(sel.sum()),
            "mean": float(p_in[sel].mean()) if sel.any() else None,
            "share_over_half": float((p_in[sel] > 0.5).mean()) if sel.any() else None,
            "auc_against_outside": surv.auc(positive=p_in[sel], negative=p_out),
        }
    return out
