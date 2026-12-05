"""Experiment 756: the stage loop of the axial-attention network, with the arms' additions.

A copy of experiment 713's `train_stage` with these changes:

- the warm-up lasts `WARMUP_PASSES` passes (not 300 steps), and a stage stops at `MAX_PASSES`
  passes with no rerun, because a pass at the 2 grid supply points holds about one eighth of the
  samples of a pass over 16 Primaries;
- M1 injects persistent level steps into each training batch of stages 2 and 3, after the lag-only
  shifts of experiment 581 in stage 3, and never into a validation batch;
- M2's `[Δ, flag]` and M3's PV tensors are in every batch, training and validation, because the
  source adds them (`e00756_inputs.GspSource`);
- every pass records the weighted training loss and the validation loss, and a stage that reaches
  the pass cap says so.

`World`, `SampleSet`, the 730-day window, the embargoes (stage 2: 3 days, stage 3: 7 days), the
recency weights, and the validation split are experiment 713's.
"""

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Final

import e00558_lags as lags  # ty: ignore[unresolved-import]
import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00713_model as mdl  # ty: ignore[unresolved-import]
import e00713_train as tr  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_level as level
import e00756_patch  # noqa: F401
import numpy as np
import torch  # ty: ignore[unresolved-import]
from e00756_model import CALIBRATION_BATCHES, GspMsaNet

STEP_SEED_TAG: Final[int] = 756


@dataclass
class StageLog:
    """What a stage reports.

    Attributes:
        stage: 1, 2, or 3.
        passes: Passes run, including the 8 that ended the patience.
        best_pass: The pass whose state is kept (1-based).
        best_val: Its validation loss.
        cap_hit: Whether the stage ended at `MAX_PASSES` passes.
        seconds: Wall-clock seconds.
        train_history: The weighted training loss of each pass.
        val_history: The validation loss of each pass.
        steps: M1 only: per pass, the injected share and mean absolute depth (share).
        calibration: M3 only: the stored divisor of the history path.
    """

    stage: int
    passes: int = 0
    best_pass: int = 0
    best_val: float = float("inf")
    cap_hit: bool = False
    seconds: float = 0.0
    train_history: list[float] = field(default_factory=list)
    val_history: list[float] = field(default_factory=list)
    steps: list[dict[str, float]] = field(default_factory=list)
    calibration: dict[str, float] = field(default_factory=dict)


def inject(
    *, batch: tr.bt.Assembled, world: tr.World, rng: np.random.Generator
) -> tuple[tr.bt.Assembled, level.StepDraw]:
    """Add M1's steps to a training batch and return the batch and the draw."""
    inputs = batch.inputs
    series_std = world.target_std[inputs.primary.cpu().numpy()]
    draw = level.draw_steps(
        rng=rng, hist_visible=inputs.hist_visible.cpu().numpy(), target_std=series_std
    )
    power, target = level.apply_steps(
        hist_power=inputs.hist_power, hist_visible=inputs.hist_visible, target=batch.target,
        draw=draw,
    )  # fmt: skip
    new_inputs = dataclasses.replace(inputs, hist_power=power)
    return dataclasses.replace(batch, inputs=new_inputs, target=target), draw


def calibrate(
    *, model: GspMsaNet, world: tr.World, samples: tr.SampleSet, seed: int, cut: int
) -> dict:
    """Set M3's stored divisor from the first `CALIBRATION_BATCHES` training batches of stage 2."""
    train_idx = np.nonzero(~samples.is_val)[0]
    rng = np.random.default_rng([seed, 2, 0])
    order = rng.permutation(train_idx)
    lead_all = rng.integers(0, lay.N_LEAD_DAYS, size=len(order))
    batches = []
    for start in list(range(0, len(order), tr.BATCH))[:CALIBRATION_BATCHES]:
        sel = order[start : start + tr.BATCH]
        b = tr.batch_for(
            source=world.source, samples=samples, index=sel,
            lead=lead_all[start : start + tr.BATCH], ensemble=True, cut=cut, dropout=None,
        )  # fmt: skip
        batches.append(b.inputs)
    return model.calibrate_pv(batches=batches)


def train_stage(  # noqa: PLR0915
    *, model: GspMsaNet, world: tr.World, stage: int, samples: tr.SampleSet, seed: int, arm: str,
    max_passes: int = mine.MAX_PASSES, warmup_passes: int = mine.WARMUP_PASSES,
) -> StageLog:  # fmt: skip
    """Train `model` on one stage in place and leave it at the state of the best validation loss.

    Args:
        model: The network, with frozen encoders.
        world: The fold's arrays on the device.
        stage: 1, 2, or 3.
        samples: The stage's (series, origin day) pairs.
        seed: The seed.
        arm: `M0`, `M1`, `M2`, or `M3`.
        max_passes: The pass cap (no rerun).
        warmup_passes: The learning-rate warm-up, in passes.

    Returns:
        The stage log.
    """
    started = time.monotonic()
    log = StageLog(stage=stage)
    ensemble = stage >= 2
    source = tr.synthetic_source(world=world, samples=samples) if stage == 3 else world.source
    cut = tr.target_end(world=world, stage=stage)
    torch.manual_seed(seed * 7 + stage)
    if arm == "M3" and stage == 2:
        log.calibration = calibrate(
            model=model, world=dataclasses.replace(world, source=source), samples=samples,
            seed=seed, cut=cut,
        )  # fmt: skip
    optimiser = torch.optim.AdamW(
        tr.param_groups(model=model, stage=stage, encoders="frozen"), weight_decay=tr.WEIGHT_DECAY
    )
    train_idx = np.nonzero(~samples.is_val)[0]
    batches_per_pass = max(1, -(-len(train_idx) // tr.BATCH))
    warmup_steps = warmup_passes * batches_per_pass
    best, best_state, stale, step = float("inf"), None, 0, 0
    for epoch in range(max_passes):
        model.train()
        rng = np.random.default_rng([seed, stage, epoch])
        step_rng = np.random.default_rng([seed, stage, epoch, STEP_SEED_TAG])
        order = rng.permutation(train_idx)
        lead_all = rng.integers(0, lay.N_LEAD_DAYS, size=len(order))
        total, weight_sum = 0.0, 0.0
        injected, depth_sum, seen = 0, 0.0, 0
        for start in range(0, len(order), tr.BATCH):
            sel = order[start : start + tr.BATCH]
            native = samples.c_idx[sel] - lay.NATIVE_OFFSET_STEPS
            drop = lags.block_dropout_masks(
                origin_idx=native, seed=(seed * 1009 + stage) * 1009 + epoch
            )
            b = tr.batch_for(
                source=source, samples=samples, index=sel, lead=lead_all[start : start + tr.BATCH],
                ensemble=ensemble, cut=cut, dropout=drop,
            )  # fmt: skip
            if arm == "M1" and stage >= 2:
                b, draw = inject(batch=b, world=world, rng=step_rng)
                injected += int(draw.inject.sum())
                depth_sum += float(np.abs(draw.share).sum())
                seen += len(sel)
            w = tr.token_weights(target_idx=b.target_idx, world=world, stage=stage)
            ok = torch.isfinite(b.target)
            w = w * ok
            nll = mdl.per_token_nll(out=model(b.inputs).out, target=torch.nan_to_num(b.target))
            loss = (w * nll).sum() / w.sum().clamp_min(1e-9)
            step += 1
            for g in optimiser.param_groups:
                g["lr"] = g["base_lr"] * min(1.0, step / warmup_steps)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.GRAD_CLIP)
            optimiser.step()
            total += float((w * nll).sum())
            weight_sum += float(w.sum())
        val = tr.validation_loss(
            model=model, source=source, samples=samples, ensemble=ensemble, cut=cut
        )
        log.train_history.append(total / max(weight_sum, 1e-9))
        log.val_history.append(val)
        if seen:
            log.steps.append(
                {
                    "injected_share": injected / seen,
                    "mean_abs_depth_of_injected": depth_sum / max(injected, 1),
                }
            )
        log.passes = epoch + 1
        if val < best - 1e-5:
            best, stale, log.best_pass = val, 0, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= mine.PATIENCE:
                break
    else:
        log.cap_hit = True
        print(f"stage {stage}: reached the cap of {max_passes} passes", flush=True)
    if best_state is None:
        msg = "no pass completed"
        raise RuntimeError(msg)
    model.load_state_dict(best_state)
    model.eval()
    log.best_val = best
    log.seconds = time.monotonic() - started
    return log
