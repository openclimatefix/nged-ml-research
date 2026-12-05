# ruff: noqa: E501, PLR0915
"""Experiment 753: the per-arm wrapper over experiment 740's fit code, for arms X, S, X0, and S0 (GPU).

Experiment 740's `e00740_fit.py` installs arm R (series 28 with its sign repaired) under an arm
root, imports experiment 669's closure, and runs one command. This script does the same, imports
`e00740_fit` as a module (it parses no arguments at import), and changes four things before a
command runs. The arm's `E00740_ROOT` is `<experiment 753's data folder>/<arm>`, so experiment
740's `arm_root("R")` is `<arm>/arm_R`, and nothing of experiment 740 or 750 is written.

- `e00574_fit.train` becomes `recording_train_aux`, a copy of experiment 740's `recording_train`
  that adds the auxiliary PV_Live loss in pre-training (arm X, weight 0.2; arm X0, weight 0), and
  records each epoch's auxiliary loss and each grid supply point's clip level `k_g` (arms S, S0).
- `e00669_fit.new_model` becomes `e00753_model.SolarAuxLagMdn` with the arm's variant.
- Arm X (and X0) in `pretrain-wt` only: `e00574_fit.pretrain_b1_columns` also appends the PV_Live
  label column (`e00753_columns.row_labels`, with the 3-day embargo before the refit), and
  `e00574_fit.N_B1` is one wider for that process. Step 2, fine-tuning, and readout run arm R's code
  path, so arm X differs from arm R only through its pre-trained weights.
- Arm S (and S0) in every stage: `pretrain_b1_columns` and `finetune_b1_columns` append the two
  solar columns `[GHI_cs, g_cs]` by valid time, and `N_B1` is two wider. The network forms `u` and
  `softmin(u, k_g)` from the row's own `mean_shortwave` input.

Commands (those of experiment 740's script, without the hidden-power gate, plus three):

- `import-check`, `testrows`, `pretrain-wt`, `step2`, `fit`, `assemble`, `readout`, `origin-test`:
  as experiment 740's.
- `u-origin-test` (GPU, as the fold builder uploads a table): experiment 740's origin test, then for
  every test row of the months, `u` recomputed from the summary file of the run issued 9 hours
  before the origin must equal the `u` the network forms from the row (to 1e-4), a negative control
  using the next day's run must differ on at least half of the daylight rows, and the two appended
  columns must equal the solar grid at the row's valid time exactly.
- `kg-log` (CPU): every saved network's `k_g` after pre-training, step 2, and fine-tuning, and the
  share of daylight test rows with `u` above `k_g`.
- `aux-check` (CPU): stop rule 2 on arm X's pre-training loss histories.

Usage: python e00753_fit.py COMMAND --arm {X,S,X0,S0} [--months ...] [--seeds 0 1] [--smoke]
    [--rows {test|validation}] [--device cuda]
"""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_fit as f740  # ty: ignore[unresolved-import]
import e00753_columns as columns
import e00753_common as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check",
    "testrows",
    "pretrain-wt",
    "step2",
    "fit",
    "assemble",
    "readout",
    "origin-test",
    "u-origin-test",
    "kg-log",
    "aux-check",
)
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"pretrain-wt", "step2", "fit", "assemble", "readout", "u-origin-test"}
)
"""Commands of the fit phase: a real run needs the smoke review, a smoke run the code review."""
LIGHT_COMMANDS: Final[frozenset[str]] = frozenset({"kg-log", "aux-check"})
"""Commands that read saved files only and import none of experiment 669's closure."""
VARIANT_OF: Final[dict[str, str]] = {"X": "aux", "X0": "aux", "S": "solar", "S0": "solar"}
SHORTWAVE_COLUMN: Final[str] = "mean_shortwave"
STAGES: Final[tuple[str, ...]] = ("pretrain", "step2", "finetune")
U_MATCH: Final[float] = 1e-4
"""The largest allowed gap between `u` from the row and `u` from the summary file."""
U_CONTROL_SHARE: Final[float] = 0.5
"""The negative control must change `u` on at least this share of daylight rows."""
U_CONTROL_STEP: Final[float] = 1e-3
CLIP_EDGE_SD: Final[float] = 5.0 - 1e-4
BASE: dict[str, Any] = {"n_b1": 0, "labels": None, "sw_col": 0, "arm": "", "aux_weight": 0.0}
"""The arm R width of the weather encoder's extra columns, the cached PV_Live labels, the column of
the short-wave input, the arm, and the arm's auxiliary weight."""
CTX753: dict[str, Any] = {}
"""The standardiser scale of the short-wave column of the fold built last."""


class StopRuleError(RuntimeError):
    """A pre-registered stop rule of experiment 753 fired."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.months is None:
        args.months = [k740.SMOKE_MONTH] if args.smoke else list(k740.MONTHS)
    if not set(args.months) <= set(k740.MONTHS):
        parser.error(f"unknown months {args.months}")
    args.hidden, args.variants = False, ["base"]
    return args


def gate(*, args: argparse.Namespace) -> None:
    """Apply the review gate of the command, with experiment 753's markers."""
    root = k740.experiment_root()
    if args.smoke and not root.is_relative_to(k740.CODE_DIR.parents[1]):
        msg = "a smoke run writes under the repository's .claude/scratch; set E00740_ROOT there"
        raise k740.IsolationError(msg)
    if args.smoke and (k740.under_data_dir(path=root) or mine.top_root() == mine.DATA_DIR):
        msg = "a smoke run must not write into the experiment's data folder"
        raise k740.IsolationError(msg)
    script = f"e753/{Path(sys.argv[0]).name}"
    if args.command == "import-check":
        if k740.under_data_dir(path=root) or mine.top_root() == mine.DATA_DIR:
            msg = "import-check makes links under the arm's root; set E753_ROOT to a scratch path"
            raise mine.GateError(msg)
        print("import-check writes only links under the scratch root: no review gate", flush=True)
    elif args.command in GPU_COMMANDS or args.command == "testrows":
        mine.require_marker(marker="code_review" if args.smoke else "smoke_review", script=script)
    elif args.smoke:
        mine.require_marker(marker="code_review", script=script)
    elif mine.top_root() == mine.DATA_DIR:
        mine.require_marker(marker="smoke_review", script=script)
    else:
        print(f"no review gate: every output goes under the scratch root {root}", flush=True)


# --- training ------------------------------------------------------------------------------------


def save_history(*, seed: int, history: list[dict[str, float]], best: float, extra: dict) -> None:
    """Write one fit's loss history, with the epoch of the stored weights, atomically."""
    state = f740.STATE
    best_epoch = min(history, key=lambda h: h["val"])["epoch"]
    target = state["history"] / state["stage"] / f"{state['month']}_s{seed}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    body = {
        "best_epoch": best_epoch,
        "best_val": best,
        "smoke": state["smoke"],
        "epochs": history,
        **extra,
    }
    temporary.write_text(json.dumps(body, indent=1))
    temporary.replace(target)


def recording_train_aux(  # noqa: PLR0912 - a line-for-line copy of `recording_train`
    *,
    model: Any,
    x: Any,
    z: Any,
    w: Any,
    p: Any,
    is_val: Any,
    seed: int,
    lr: float,
    max_epochs: int,
    fresh_lr: float | None,
    frozen: bool,
    anchor: dict | None,
    lam: float,
    device: str,
) -> tuple[int, float]:
    """Train as experiment 740's `recording_train` does, adding the auxiliary PV_Live loss.

    The body is `e00740_fit.recording_train` line for line. The additions are: the auxiliary term
    `weight * mean over labelled rows of 0.5 * (guess - label)^2` added to the loss when the rows
    carry the label column and `weight` is above zero (a weight of zero adds nothing, so arm X0's
    gradients are arm R's); the recording of the auxiliary loss on the training and validation rows
    and of a constant predictor's loss on the validation rows; the clip levels `k_g` of arm S; and
    the epoch limits of a smoke run (3 for arm X's pre-training, 1 elsewhere). Early stopping reads
    the main negative log-likelihood only.

    Args:
        model: The network to train.
        x: The input matrix (with the label column in arm X's pre-training).
        z: The standardised targets.
        w: The per-row loss weights.
        p: The per-row series index.
        is_val: The mask of early-stopping rows.
        seed: The random seed.
        lr: The learning rate.
        max_epochs: The most epochs to run.
        fresh_lr: The learning rate of a fresh mixer, or None.
        frozen: Whether the encoders are frozen.
        anchor: The weights the L2 penalty pulls towards, or None.
        lam: The weight of the L2 penalty.
        device: The torch device.

    Returns:
        The number of epochs run and the best validation negative log-likelihood.
    """
    import e00753_model as net
    import torch  # ty: ignore[unresolved-import]

    e = sys.modules["e00574_fit"]
    c = e.c
    state = f740.STATE
    if state["smoke"]:
        max_epochs = (
            mine.SMOKE_PRETRAIN_EPOCHS_X
            if state["stage"] == "pretrain" and BASE["arm"] == "X"
            else 1
        )
    labelled = getattr(model, "variant", "") == "aux" and x.shape[1] == model.n_inputs + 1
    weight = BASE["aux_weight"] if labelled else 0.0
    torch.manual_seed(seed)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    val_idx = torch.nonzero(is_val).squeeze(1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if len(val_idx) > c.VALIDATION_ROWS:
        pick = torch.randperm(len(val_idx), generator=generator)[: c.VALIDATION_ROWS]
        val_idx = val_idx[pick.to(device)]
    constant_val = float("nan")
    if labelled:
        label = x[:, -1]
        known = label > mine.LABEL_LIMIT
        centre = label[train_idx][known[train_idx]].mean()
        val_known = known[val_idx]
        constant_val = float(0.5 * ((label[val_idx][val_known] - centre) ** 2).mean())
    encoder_ids = {id(q) for part in (model.weather, model.datetime) for q in part.parameters()}
    if frozen:
        for part in (model.weather, model.datetime):
            for q in part.parameters():
                q.requires_grad_(False)
    fresh = list(model.mixer_ft.parameters()) if fresh_lr is not None else []
    fresh_ids = {id(q) for q in fresh}
    normal = [
        q
        for q in model.parameters()
        if id(q) not in fresh_ids and not (frozen and id(q) in encoder_ids)
    ]
    groups = [{"params": normal, "lr": lr}]
    if fresh:
        groups.append({"params": fresh, "lr": fresh_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=c.WEIGHT_DECAY)
    anchors = (
        {a: v.to(device) for a, v in anchor.items()} if anchor is not None and lam > 0 else None
    )
    best, best_state, stale, epochs = float("inf"), None, 0, 0
    history: list[dict[str, float]] = []
    context = net.labels_allowed() if labelled else nullcontext()
    with context:
        for epoch in range(max_epochs):
            model.train()
            if frozen:
                model.weather.eval()
                model.datetime.eval()
            order = train_idx[torch.randperm(len(train_idx), device=device)]
            order = order[: int(c.ROW_FRACTION * len(order))]
            running = torch.zeros((), device=device)
            aux_running = torch.zeros((), device=device)
            aux_batches = 0
            batches = 0
            for start in range(0, len(order), c.BATCH):
                b = order[start : start + c.BATCH]
                nll = e.row_nll(out=model(x[b], p[b]), z=z[b], p=p[b])
                loss = (w[b] * nll).sum() / w[b].sum()
                if labelled:
                    ok = net.AUX["ok"]
                    if bool(ok.any()):
                        aux_term = (net.AUX["err"] * ok).sum() / ok.sum()
                        aux_running = aux_running + aux_term.detach()
                        aux_batches += 1
                        if weight > 0:
                            loss = loss + weight * aux_term
                if hasattr(model, "penalty"):
                    loss = loss + model.penalty()
                if anchors is not None:
                    loss = loss + lam * sum(
                        ((q - anchors[a]) ** 2).sum()
                        for a, q in model.named_parameters()
                        if q.requires_grad
                    )
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
                optimiser.step()
                running = running + loss.detach()
                batches += 1
            model.eval()
            aux_sum, aux_rows = 0.0, 0
            with torch.no_grad():
                parts = []
                for i in val_idx.split(c.BATCH * 2):
                    parts.append(e.row_nll(out=model(x[i], p[i]), z=z[i], p=p[i]))
                    if labelled:
                        ok = net.AUX["ok"]
                        aux_sum += float((net.AUX["err"] * ok).sum())
                        aux_rows += int(ok.sum())
                val = float(torch.cat(parts).mean())
            record = {"epoch": epoch + 1, "train": float(running) / max(batches, 1), "val": val}
            if labelled:
                record["aux_train"] = float(aux_running) / max(aux_batches, 1)
                record["aux_val"] = aux_sum / max(aux_rows, 1)
            if hasattr(model, "r_g"):
                record["k_g"] = [float(v) for v in model.k_values().detach().cpu()]
            history.append(record)  # ty: ignore[invalid-argument-type]
            epochs = epoch + 1
            if val < best - 1e-5:
                best, stale = val, 0
                best_state = {a: v.detach().clone() for a, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= c.PATIENCE:
                    break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    for q in model.parameters():
        q.requires_grad_(True)
    save_history(
        seed=seed,
        history=history,
        best=best,
        extra={"aux_weight": weight, "aux_constant_val": constant_val, "labelled": labelled},
    )
    return epochs, best


# --- patches -------------------------------------------------------------------------------------


def install_patches(*, e: ModuleType, args: argparse.Namespace) -> None:
    """Install the arm's patches on experiment 574's module `e` (before any fold is built)."""
    import e00753_model as net

    arm: str = args.arm
    variant = VARIANT_OF[arm]
    BASE.update(
        n_b1=int(e.N_B1),
        arm=arm,
        aux_weight=mine.AUX_WEIGHT if arm == "X" else 0.0,
        sw_col=list(e.COLUMNS).index(SHORTWAVE_COLUMN),
    )
    if variant == "solar":
        columns.solar_grid_path().parent.mkdir(parents=True, exist_ok=True)
        _ = columns.load_solar_grid()
        original_pre, original_ft = e.pretrain_b1_columns, e.finetune_b1_columns

        def pretrain_b1_columns(*, month: str, pre: Any) -> np.ndarray:
            """Return experiment 574's B1 columns of the pre-training rows plus the solar columns."""
            base = original_pre(month=month, pre=pre)
            extra = columns.solar_columns(primary=pre.primary, target_idx=pre.target_idx)
            return np.concatenate([base, extra], axis=1)

        def finetune_b1_columns(
            *, month: str, primary: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
        ) -> np.ndarray:
            """Return experiment 574's B1 columns of fine-tuning or test rows plus the solar columns."""
            base = original_ft(
                month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx
            )
            extra = columns.solar_columns(primary=primary, target_idx=target_idx)
            return np.concatenate([base, extra], axis=1)

        e.pretrain_b1_columns, e.finetune_b1_columns = pretrain_b1_columns, finetune_b1_columns  # ty: ignore[unresolved-attribute]
        e.N_B1 = BASE["n_b1"] + net.N_SOLAR_COLUMNS  # ty: ignore[unresolved-attribute]
    elif args.command == "pretrain-wt":
        BASE["labels"] = columns.pvlive_labels()
        original_pre = e.pretrain_b1_columns

        def pretrain_b1_columns_aux(*, month: str, pre: Any) -> np.ndarray:
            """Return experiment 574's B1 columns of the pre-training rows plus the label column."""
            base = original_pre(month=month, pre=pre)
            refit = e.c.month_start(month=month)
            label = columns.row_labels(
                labels=BASE["labels"], primary=pre.primary, target_idx=pre.target_idx, refit=refit
            )
            known = label > mine.LABEL_LIMIT
            latest = (
                columns.GRID_START + int(pre.target_idx[known].max()) * columns.STEP
                if known.any()
                else None
            )
            if latest is not None and latest > refit - timedelta(days=mine.AUX_LABEL_EMBARGO_DAYS):
                msg = f"{month}: a label's valid time {latest} is inside the embargo"
                raise k740.IsolationError(msg)
            f740.CHECKS["months"].setdefault(month, {}).update(
                pvlive_label_share=float(known.mean()), pvlive_latest_labelled_valid=str(latest)
            )
            print(
                f"{month}: PV_Live labels on {known.mean():.1%} of {len(label):,} pre-training "
                f"rows; latest labelled valid time {latest}",
                flush=True,
            )
            return np.concatenate([base, label[:, None]], axis=1)

        e.pretrain_b1_columns = pretrain_b1_columns_aux  # ty: ignore[unresolved-attribute]
        e.N_B1 = BASE["n_b1"] + 1  # ty: ignore[unresolved-attribute]
    original_build = e.k.build_month

    def build_month(*, month: str, clean: np.ndarray) -> Any:
        """Build the fold's rows, then keep the short-wave column's standardiser scale."""
        mr = original_build(month=month, clean=clean)
        standardiser = mr.base.standardiser
        CTX753["sw_scale"] = (
            float(standardiser.mean[BASE["sw_col"]]),
            float(standardiser.std[BASE["sw_col"]]),
        )
        return mr

    e.k.build_month = build_month

    def new_model(*, n_primaries: int, stage: str = "ft") -> Any:
        """Return an untrained network of the arm's variant, with the expected-input table."""
        mean, std = CTX753["sw_scale"]
        model = net.SolarAuxLagMdn(
            n_primaries=n_primaries,
            stage=stage,
            n_knots=e.KNOTS,
            base_n_b1=BASE["n_b1"],
            variant=variant,
            sw_col=BASE["sw_col"],
            sw_mean=mean,
            sw_std=std,
            zero_solar=arm == "S0",
        )
        model.table = e.CTX.get(f"table_{stage}")
        return model

    e.new_model = new_model  # ty: ignore[unresolved-attribute]
    e.train = recording_train_aux  # ty: ignore[unresolved-attribute]


# --- commands ------------------------------------------------------------------------------------


def u_origin_test(*, f669: ModuleType, args: argparse.Namespace) -> None:
    """Run experiment 740's origin test, then assert the origin-time rules of arm S's solar column.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line.

    Raises:
        IsolationError: If a test row's `u` differs from the summary file's, the negative control
            does not change enough rows, or an appended column differs from the solar grid.
    """
    import e00753_model as net
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    if VARIANT_OF[args.arm] != "solar":
        msg = "the u origin test reads the solar columns of arms S and S0"
        raise k740.IsolationError(msg)
    f740.origin_test(f669=f669)
    e = f669.e
    _names, _, _ = e.prep.feature_names(scheme="summary")
    delay = timedelta(seconds=e.common.PUBLICATION_DELAY.total_seconds())
    ids = e.prep.primaries().sort("primary")["time_series_id"].to_list()
    clean = e.c.clean_stack()
    report: dict[str, Any] = {}
    for month in args.months:
        mr = e.k.build_month(month=month, clean=clean)
        test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
        width = test.x.shape[1]
        appended = test.x[:, width - net.N_SOLAR_COLUMNS :]
        expected = columns.solar_columns(primary=test.primary, target_idx=test.target_idx)
        if not np.array_equal(appended, expected):
            msg = f"{month}: the appended solar columns differ from the solar grid"
            raise k740.IsolationError(msg)
        sw_mean, sw_std = CTX753["sw_scale"]
        u_net = (
            net.load_factor_u(
                sw_standardised=torch.from_numpy(test.x[:, BASE["sw_col"]]),
                ghi=torch.from_numpy(appended[:, 0]),
                gain=torch.from_numpy(appended[:, 1]),
                sw_mean=sw_mean,
                sw_std=sw_std,
            ).numpy()
        ).astype(np.float64)
        clipped = np.abs(test.x[:, BASE["sw_col"]]) >= CLIP_EDGE_SD
        worst, compared, control_rows, control_changed, daylight = 0.0, 0, 0, 0, 0
        for origin in np.unique(test.origin):
            rows = np.nonzero(test.origin == origin)[0]
            issued = datetime.fromtimestamp(origin / 1e6, UTC) - delay
            for primary in np.unique(test.primary[rows]):
                sel = rows[test.primary[rows] == primary]
                valid = pl.DataFrame(
                    {"valid_time": pl.Series(test.valid[sel]).cast(pl.Datetime("us", "UTC"))}
                )
                ghi, gain = appended[sel, 0], appended[sel, 1]
                by_day: dict[int, np.ndarray] = {}
                for offset in (0, 1):
                    path = (
                        Path(e.prep.SUMMARY_DIR)
                        / f"init={issued + timedelta(days=offset):%Y-%m-%d}.parquet"
                    )
                    if not path.exists():
                        continue
                    summary = pl.read_parquet(path).filter(pl.col("time_series_id") == ids[primary])
                    if (
                        offset == 0
                        and not (
                            summary["power_fcst_init_time"]
                            == datetime.fromtimestamp(origin / 1e6, UTC)
                        ).all()
                    ):
                        msg = f"{month}: the summary file of {issued:%Y-%m-%d} has another origin"
                        raise k740.IsolationError(msg)
                    joined = valid.join(
                        summary.select("valid_time", SHORTWAVE_COLUMN), on="valid_time", how="left"
                    )
                    by_day[offset] = columns.u_numpy(
                        shortwave=joined[SHORTWAVE_COLUMN].fill_null(np.nan).to_numpy(),
                        ghi_cs=ghi,
                        g_cs=gain,
                    )
                if 0 not in by_day:
                    msg = f"{month}: no summary file for the run issued {issued:%Y-%m-%d}"
                    raise k740.IsolationError(msg)
                ok = np.isfinite(by_day[0]) & ~clipped[sel]
                gap = np.abs(by_day[0][ok] - u_net[sel][ok])
                worst = max(worst, float(gap.max()) if len(gap) else 0.0)
                compared += int(ok.sum())
                if 1 in by_day:
                    day = ghi >= mine.DAYLIGHT_FLOOR_W_M2
                    both = day & np.isfinite(by_day[1]) & np.isfinite(by_day[0])
                    control_rows += int(both.sum())
                    control_changed += int(
                        (np.abs(by_day[1][both] - by_day[0][both]) > U_CONTROL_STEP).sum()
                    )
                    daylight += int(day.sum())
        if worst > U_MATCH:
            msg = f"{month}: u from the row differs from u from the summary file by {worst:.2e}"
            raise k740.IsolationError(msg)
        share = control_changed / max(control_rows, 1)
        if share < U_CONTROL_SHARE:
            msg = f"{month}: the negative control changed u on only {share:.1%} of daylight rows"
            raise k740.IsolationError(msg)
        report[month] = {
            "rows": len(test.x),
            "compared": compared,
            "largest_gap": worst,
            "clipped_input_share": float(clipped.mean()),
            "negative_control_rows": control_rows,
            "negative_control_changed_share": share,
        }
        print(f"u origin test {month}: {report[month]}", flush=True)
        del mr, test
        torch.cuda.empty_cache()
    f740.CHECKS["u_origin_test"] = report


def work_folder() -> Path:
    """Return the arm's `work/gsp` folder."""
    return k740.arm_root(arm="R") / "work" / mine.GROUP


def kg_log(*, args: argparse.Namespace) -> None:
    """Write every saved network's `k_g` and the share of daylight test rows above it (arm S).

    Reads the saved pre-trained, step-2, and fine-tuned states of the arm, and the test rows'
    `u` from the raw test matrices (the unstandardised short-wave input, `GHI_cs`, and `g_cs`).
    """
    import torch  # ty: ignore[unresolved-import]

    work = work_folder()
    folders = {
        "pretrain": work / f"pretrained_{mine.TAG}",
        "step2": work / "step2" / mine.TAG,
        "finetune": work / "models" / mine.TAG,
    }
    names = {
        "pretrain": "{month}_s{seed}.pt",
        "step2": "{month}_s{seed}.pt",
        "finetune": "{month}_d0_s{seed}.pt",
    }
    rows: list[dict[str, Any]] = []
    for stage, folder in folders.items():
        for month in args.months:
            for seed in args.seeds:
                path = folder / names[stage].format(month=month, seed=seed)
                if not path.exists():
                    continue
                state = torch.load(path, map_location="cpu")
                if "r_g" not in state:
                    msg = f"{path} has no r_g; kg-log reads arm S networks only"
                    raise k740.IsolationError(msg)
                k = torch.nn.functional.softplus(state["r_g"].double()).tolist()
                rows.append({"stage": stage, "month": month, "seed": seed, "k_g": k})
    shares: dict[str, dict[str, Any]] = {}
    grid = columns.load_solar_grid()
    raw_dir = k740.arm_root(arm="R") / "inputs" / "raw_test" / "summary"
    import e00397_prep as prep  # ty: ignore[unresolved-import]

    names_all, _, _ = prep.feature_names(scheme="summary")
    sw_col = names_all.index(SHORTWAVE_COLUMN)
    start = int(columns.GRID_START.timestamp() * 1e6)
    for primary, site in enumerate(columns.GRID_SITES):
        z = np.load(raw_dir / f"{site}.npz")
        target_idx = (z["valid"] - start) // 1_800_000_000
        ghi, gain = grid["ghi_cs"][primary, target_idx], grid["g_cs"][primary, target_idx]
        u = columns.u_numpy(shortwave=z["x"][:, sw_col], ghi_cs=ghi, g_cs=gain)
        month_of = np.array(
            [datetime.fromtimestamp(o / 1e6, UTC).strftime("%Y-%m") for o in z["origin"]]
        )
        daylight = ghi >= mine.DAYLIGHT_FLOOR_W_M2
        for month in args.months:
            sel = daylight & (month_of == month)
            for row in (r for r in rows if r["stage"] == "finetune" and r["month"] == month):
                key = f"{month}_s{row['seed']}"
                shares.setdefault(key, {})[site] = (
                    float((u[sel] > row["k_g"][primary]).mean()) if sel.any() else None
                )
    target = k740.arm_root(arm="R").parent / "checks" / "kg_log.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"k_g": rows, "clip_active_share": shares}, indent=1))
    for stage in folders:
        values = np.array([r["k_g"] for r in rows if r["stage"] == stage])
        if len(values):
            print(
                f"{stage}: k_g per grid supply point, median {np.median(values, axis=0)}, "
                f"min {values.min(axis=0)}, max {values.max(axis=0)} over {len(values)} networks",
                flush=True,
            )
    print(f"wrote {target}", flush=True)


def aux_check(*, args: argparse.Namespace) -> None:
    """Apply stop rule 2 to arm X's pre-training histories.

    Args:
        args: The parsed command line, whose `months` and `seeds` name the histories to check.

    Raises:
        StopRuleError: If a history's auxiliary validation loss at its last epoch is not below
            `AUX_STOP_RATIO` times the loss of a constant predictor, or no history exists.
    """
    folder = work_folder() / "loss_history" / "pretrain"
    report = {}
    for month in args.months:
        for seed in args.seeds:
            path = folder / f"{month}_s{seed}.json"
            if not path.exists():
                continue
            body = json.loads(path.read_text())
            last = body["epochs"][-1]
            ratio = last["aux_val"] / body["aux_constant_val"]
            report[f"{month}_s{seed}"] = {
                "aux_val": last["aux_val"],
                "constant": body["aux_constant_val"],
                "ratio": ratio,
            }
            print(
                f"{month} s{seed}: auxiliary validation loss {last['aux_val']:.4f}, constant predictor {body['aux_constant_val']:.4f}, ratio {ratio:.3f}",
                flush=True,
            )
    if not report:
        msg = f"no pre-training history with an auxiliary loss under {folder}"
        raise StopRuleError(msg)
    worst = max(r["ratio"] for r in report.values())
    target = k740.arm_root(arm="R").parent / "checks" / "aux_check.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1))
    if worst >= mine.AUX_STOP_RATIO:
        msg = f"stop rule 2: the auxiliary validation loss is {worst:.3f} of a constant predictor's (limit {mine.AUX_STOP_RATIO})"
        raise StopRuleError(msg)
    print(f"stop rule 2 passed: worst ratio {worst:.3f} below {mine.AUX_STOP_RATIO}", flush=True)


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912 - one branch per command
    """Install the arm, import the closure, patch it, and run the command."""
    gate(args=args)
    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1":
        msg = "E00669_HIDE=1 is set outside experiment 740's hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "0"
    if args.command == "kg-log":
        kg_log(args=args)
        return
    if args.command == "aux-check":
        aux_check(args=args)
        return
    k740.install_arm(arm="R")
    before = k740.shared_listing()
    started = time.monotonic()
    if args.command == "testrows":
        f740.run_testrows(arm="R")
        k740.assert_shared_unchanged(before=before)
        return
    f669 = f740.load_closure(args=args)
    e = f669.e
    e.W560 = k740.arm_root(arm="R") / "inputs" / "w560"
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = f740.STAGE_OF.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    install_patches(e=e, args=args)
    f740.check_isolation(f669=f669, arm="R", hidden=False)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    command = args.command
    if command == "import-check":
        print(f"arm {args.arm}: import check passed", flush=True)
        k740.assert_shared_unchanged(before=before)
        return
    if command == "pretrain-wt":
        e.pretrain_wt(device=args.device)
    elif command == "step2":
        e.step2(months=args.months, seeds=args.seeds, device=args.device)
    elif command == "fit":
        e.fit_arm(
            months=args.months, seeds=args.seeds, stress=False, limit=None, device=args.device
        )
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = f740.readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / mine.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from its own stored forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "u-origin-test":
        u_origin_test(f669=f669, args=args)
    else:
        f740.origin_test(f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["fit_checks_of_e00574"] = {a: v for a, v in e.CHECK.items() if a != "months"}
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under experiment 740's failure guard."""
    args = parse_args()
    phase = f"fit {args.command} {args.arm} {' '.join(args.months)}"
    raise SystemExit(k740.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
