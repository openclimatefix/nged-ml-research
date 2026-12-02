# ruff: noqa: E501
"""The level head on a frozen experiment 713 network, and the four ways of carrying the level term.

`LevelNet` subclasses `MsaNet`. Its base is the stored stage 3 state of `M1`, frozen, so with the
level term at zero every head arm gives `M1`'s forecast. The head reads only quantities that
`Source.assemble` has already limited to the visibility limit (the 14 history rows, the target row's
weather and calendar through the frozen trunk, the lead day), and the fold's noise unit and survival
curve, which are fitted on the training window.

No hard gate decides whether a shift is in force. Every arm reads the 14 history row means and four
soft inputs (`surv.soft_features`) and learns the level directly. The survival arms also carry a
small age head. It gives a probability over six classes: no shift in force, and the age of the
in-force shift in the bands 0-2, 3-5, 6-10, and 11-13 days (visible) and 14 days or more (older). The
survival ratio is the sum over the five in-force classes of the class probability times the ratio at
the class's age, so the head never has to say that a shift is or is not there.

Arms (`mode`):

- `LP`: the level term is added to the three mixture means at every lead (full persistence). Its
  depth reads only the history rows and the Primary, so the level term is the same at every lead.
- `LD`: the level term times the survival ratio p(h) is added to the three means (a decay).
- `LM`: a mixture of six components: the base three with weight 1 - p, and a shifted copy with
  weight p, with p from the fixed fitted curve.
- `LR`: as `LM`, with the class ratios read from 10 learned non-negative daily hazards.

W0 is the plain `MsaNet`, trained by `e00738_train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import e00397_models as base_models  # ty: ignore[unresolved-import]
import e00559_model as m559  # ty: ignore[unresolved-import]
import e00713_model as mdl  # ty: ignore[unresolved-import]
import e00738_common as common
import e00738_survival as surv
import numpy as np
import torch  # ty: ignore[unresolved-import]
from torch import nn  # ty: ignore[unresolved-import]

N_FEATURES: Final[int] = mdl.WIDTH + 2 + mdl.N_LEAD_DAYS + 2 * mdl.N_HISTORY + common.N_SOFT
"""Pooled target summary (64), read-out mean and spread (2), one-hot lead day (14), 14 row means,
14 presence flags, and the soft inputs."""
N_FEATURES_LP: Final[int] = 2 * mdl.N_HISTORY + mdl.N_PRIMARIES + common.N_SOFT
"""`LP` reads only the history rows (14 row means, 14 presence flags), the Primary's one-hot, and the
soft inputs, so its depth cannot change with the lead day or with the target row's weather."""
N_AGE_FEATURES: Final[int] = N_FEATURES_LP
"""The age head reads the same history-only inputs as `LP`."""
P_EPS: Final[float] = 1e-6


@dataclass
class LevelOutput:
    """One forward pass of a level arm.

    Attributes:
        out: The raw mixture outputs (B, 48, 3 * K), K = 3 (LP, LD) or 6 (LM, LR).
        components: K.
        depth: The signed depth in standardised units after the tanh limit, (B,).
        p: The survival ratio at each target token (B, 48), summed over the age classes; 1 for LP.
        age: The age in days of the most probable class (B,); 0 where "none" is most probable and
            for LP.
        hazards: The 10 daily hazards (B, 10) for LR, else None.
        features: The level head's input (B, N_FEATURES).
        age_logits: The age head's logits (B, 6), None for LP.
    """

    out: torch.Tensor
    components: int
    depth: torch.Tensor
    p: torch.Tensor
    age: torch.Tensor
    hazards: torch.Tensor | None
    features: torch.Tensor
    age_logits: torch.Tensor | None = None


def lead_days_of(*, lead_day: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """Return the lead in days after the contract origin of each of the 48 target tokens (B, 48).

    Args:
        lead_day: The zero-based lead day of each sample (B,).
        device: The device of the result.

    Returns:
        `(48 * lead_day + column) / 48`.
    """
    col = torch.arange(mdl.N_COLS, device=device, dtype=torch.float32)
    return (lead_day.to(torch.float32)[:, None] * mdl.N_COLS + col[None, :]) / float(mdl.N_COLS)


def torch_cumulative_hazard(*, hazards: torch.Tensor, t_days: torch.Tensor) -> torch.Tensor:
    """Return H(t) for daily hazards (B, 10) and times (B, 48), in torch."""
    n = hazards.shape[-1]
    days = torch.arange(n, device=hazards.device, dtype=t_days.dtype)
    share = torch.clamp(t_days[..., None] - days, 0.0, 1.0)
    tail = torch.clamp(t_days - n, min=0.0) * hazards[:, -1:]
    return (share * hazards[:, None, :]).sum(-1) + tail


class AgeHead(nn.Module):
    """A small network from the history-only inputs to the logits of the six age classes."""

    def __init__(self) -> None:
        """Build the head with zero final weights, so that every class starts equally likely."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_AGE_FEATURES, common.HIDDEN),
            nn.ReLU(),
            nn.Linear(common.HIDDEN, common.HIDDEN),
            nn.ReLU(),
            nn.Linear(common.HIDDEN, common.N_AGE_CLASSES),
        )
        nn.init.zeros_(self.net[-1].weight)  # ty: ignore[invalid-argument-type]
        nn.init.zeros_(self.net[-1].bias)  # ty: ignore[invalid-argument-type]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits (B, 6) of the age classes."""
        return self.net(x)


def history_inputs(
    *,
    hist_power: torch.Tensor,
    hist_visible: torch.Tensor,
    primary: torch.Tensor,
    soft: torch.Tensor,
) -> torch.Tensor:
    """Return the history-only inputs (B, N_AGE_FEATURES): row means, presence flags, Primary, soft inputs."""
    n = hist_visible.sum(dim=-1)
    present = n > 0
    total = torch.where(hist_visible, hist_power, torch.zeros_like(hist_power)).sum(-1)
    row_mean = torch.where(present, total / n.clamp_min(1), torch.zeros_like(total))
    one_hot = nn.functional.one_hot(primary, mdl.N_PRIMARIES).to(row_mean.dtype)
    return torch.cat(
        [row_mean, present.to(row_mean.dtype), one_hot, soft.to(row_mean.dtype)], dim=-1
    )


def marginal_ratio(*, pi: torch.Tensor, ratios: torch.Tensor) -> torch.Tensor:
    """Return p(h) = sum over the five in-force classes of pi_k times the class ratio r_k(h).

    Args:
        pi: The class probabilities (B, 6), the first being "none".
        ratios: The ratio of each in-force class at each target token (B, 5, 48).

    Returns:
        The marginal survival ratio (B, 48).
    """
    return (pi[:, 1:, None] * ratios).sum(dim=1)


class LevelNet(mdl.MsaNet):
    """`MsaNet` with a level head (and, for the survival arms, an age head) on a frozen base."""

    def __init__(
        self,
        *,
        mode: str,
        target_std: np.ndarray,
        noise: float,
        curve: surv.SurvivalFunction | None,
    ) -> None:
        """Build the heads.

        Args:
            mode: `LP`, `LD`, `LM`, or `LR`.
            target_std: The standard deviation of each Primary's power over capacity (16,).
            noise: The noise unit of the soft inputs, from the fold's training window.
            curve: The empirical survival curve of the training worlds (needed by `LD` and `LM`).
        """
        super().__init__()
        assert mode in common.HEAD_ARMS, mode
        assert mode not in {"LD", "LM"} or curve is not None, "LD and LM need the fitted curve"
        self.mode = mode
        self.noise = float(noise)
        self.curve = curve
        self.register_buffer(
            "depth_limit",
            torch.from_numpy(
                (common.LEVEL_DEPTH_LIMIT / np.asarray(target_std)).astype(np.float32)
            ),
        )
        n_out = 1 + (common.N_HAZARDS if mode == "LR" else 0)
        self.level_head = nn.Sequential(
            nn.Linear(N_FEATURES_LP if mode == "LP" else N_FEATURES, common.HIDDEN),
            nn.ReLU(),
            nn.Linear(common.HIDDEN, common.HIDDEN),
            nn.ReLU(),
            nn.Linear(common.HIDDEN, n_out),
        )
        # zero effect at the start: the depth output is zero, so every head arm equals the base
        nn.init.zeros_(self.level_head[-1].weight)  # ty: ignore[invalid-argument-type]
        nn.init.zeros_(self.level_head[-1].bias)  # ty: ignore[invalid-argument-type]
        self.age_head = AgeHead() if mode != "LP" else None
        self.register_buffer(
            "age_class_weight",
            torch.ones(common.N_AGE_CLASSES, dtype=torch.float32),
            persistent=False,
        )
        if mode in {"LD", "LM"}:
            assert curve is not None
            table = surv.class_ratio_table(curve=curve, n_leads=mdl.N_LEAD_DAYS)
            self.register_buffer(
                "class_ratio", torch.from_numpy(table.astype(np.float32)), persistent=False
            )
        self.base_frozen = False

    def level_parameters(self) -> list[nn.Parameter]:
        """Return the parameters of the level head and the age head, the only ones that train."""
        heads = [self.level_head, *([self.age_head] if self.age_head is not None else [])]
        return [p for head in heads for p in head.parameters()]

    def set_age_class_weights(self, *, weights: np.ndarray) -> None:
        """Set the cross-entropy class weights (6,), which only the training loss reads."""
        self.age_class_weight.copy_(torch.from_numpy(np.asarray(weights, dtype=np.float32)))

    def freeze_base(self) -> None:
        """Freeze every parameter except the heads, and keep the base in evaluation mode."""
        keep = {id(p) for p in self.level_parameters()}
        for p in self.parameters():
            p.requires_grad_(id(p) in keep)
        self.base_frozen = True
        self.train(self.training)

    def train(self, mode: bool = True) -> LevelNet:
        """Set the mode; a frozen base stays in evaluation mode (no dropout)."""
        super().train(mode)
        if self.base_frozen:
            for name, module in self.named_children():
                if name not in {"level_head", "age_head"}:
                    module.eval()
        return self

    def load_base(self, *, state: dict[str, torch.Tensor]) -> None:
        """Load a stored stage 3 `M1` state into the base, exactly.

        Args:
            state: The state dict of `MsaNet`, which holds every key of the base and none of the
                heads.
        """
        result = self.load_state_dict(state, strict=False)
        assert not result.unexpected_keys, result.unexpected_keys
        assert all(
            k.startswith(("level_head", "age_head", "depth_limit")) for k in result.missing_keys
        ), result.missing_keys

    # ------------------------------------------------------------------ features

    def soft_of(self, *, inp: mdl.MsaInputs) -> torch.Tensor:
        """Return the soft inputs (B, `N_SOFT`) of the history rows, which replace A1's hard gate."""
        power = inp.hist_power.detach().cpu().numpy()
        visible = inp.hist_visible.detach().cpu().numpy()
        soft = surv.soft_features(hist_power=power, visible=visible, noise=self.noise)
        return torch.from_numpy(soft).to(inp.hist_power.device)

    def features_of(
        self,
        *,
        inp: mdl.MsaInputs,
        h0: torch.Tensor,
        base: torch.Tensor,
        spread: torch.Tensor,
        soft: torch.Tensor,
    ) -> torch.Tensor:
        """Return the level head's input: (B, N_FEATURES), or (B, N_FEATURES_LP) for `LP`."""
        hist = history_inputs(
            hist_power=inp.hist_power, hist_visible=inp.hist_visible, primary=inp.primary, soft=soft
        )
        if self.mode == "LP":
            return hist.to(h0.dtype)
        n = inp.hist_visible.sum(dim=-1)
        present = n > 0
        total = torch.where(inp.hist_visible, inp.hist_power, torch.zeros_like(inp.hist_power)).sum(
            -1
        )
        row_mean = torch.where(present, total / n.clamp_min(1), torch.zeros_like(total))
        lead = nn.functional.one_hot(inp.lead_day, mdl.N_LEAD_DAYS).to(h0.dtype)
        return torch.cat(
            [
                h0.mean(dim=1),
                base.mean(dim=1, keepdim=True),
                spread.mean(dim=1, keepdim=True),
                lead,
                row_mean,
                present.to(h0.dtype),
                soft.to(h0.dtype),
            ],
            dim=-1,
        )

    # ------------------------------------------------------------------ forward

    def base_forward(
        self, inp: mdl.MsaInputs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `h0`, `base`, `spread`, and the base's raw mixture outputs, with no gradient."""
        with torch.no_grad():
            x, row_exists = self._tokens(inp)
            for block in self.blocks:
                x = block(x, row_exists=row_exists)
            h0, base, spread, no_history, _ = self._readout(x, inp)
            out = self._mixture_out(
                h0=h0, base=base, spread=spread, no_history=no_history, lead_day=inp.lead_day
            )
        return h0, base, spread, out

    def class_ratios(
        self, *, lead_day: torch.Tensor, lead_days: torch.Tensor, hazards: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the survival ratio of each of the five in-force classes at each target token (B, 5, 48).

        Args:
            lead_day: The zero-based lead day of each sample (B,).
            lead_days: The lead in days of each target token (B, 48).
            hazards: The 10 daily hazards (B, 10) for `LR`, else None.

        Returns:
            The ratios (B, 5, 48).
        """
        if self.mode == "LR":
            assert hazards is not None
            rows = []
            for a_k in common.AGE_CLASS_DAYS:
                a = torch.full_like(lead_days, a_k)
                s_a = torch.exp(-torch_cumulative_hazard(hazards=hazards, t_days=a))
                s_ah = torch.exp(-torch_cumulative_hazard(hazards=hazards, t_days=a + lead_days))
                rows.append(
                    torch.clamp(s_ah / torch.clamp(s_a, min=common.SURVIVAL_FLOOR), 0.0, 1.0)
                )
            return torch.stack(rows, dim=1)
        return self.class_ratio[:, lead_day, :].permute(1, 0, 2)

    def level_forward(self, inp: mdl.MsaInputs) -> LevelOutput:
        """Return the mixture of one batch with the level term carried by this arm's rule."""
        h0, base, spread, out0 = self.base_forward(inp)
        soft = self.soft_of(inp=inp)
        feats = self.features_of(inp=inp, h0=h0, base=base, spread=spread, soft=soft)
        raw = self.level_head(feats)
        limit = self.depth_limit[inp.primary]
        depth = limit * torch.tanh(raw[:, 0])
        hazards = None
        if self.mode == "LR":
            hazards = nn.functional.softplus(raw[:, 1:] - common.HAZARD_OFFSET)
        lead_days = lead_days_of(lead_day=inp.lead_day, device=raw.device)
        logits = None
        age = torch.zeros_like(depth)
        if self.mode == "LP":
            p = torch.ones_like(lead_days)
        else:
            assert self.age_head is not None
            hist = history_inputs(
                hist_power=inp.hist_power,
                hist_visible=inp.hist_visible,
                primary=inp.primary,
                soft=soft,
            )
            logits = self.age_head(hist.to(raw.dtype))
            pi = torch.softmax(logits, dim=-1)
            ratios = self.class_ratios(lead_day=inp.lead_day, lead_days=lead_days, hazards=hazards)
            p = marginal_ratio(pi=pi, ratios=ratios)
            top = pi.argmax(dim=-1)
            reps = torch.tensor([0.0, *common.AGE_CLASS_DAYS], device=raw.device)
            age = reps[top]
        k = m559.COMPONENTS
        logit, mean, log_std = out0[..., :k], out0[..., k : 2 * k], out0[..., 2 * k :]
        if self.mode in {"LP", "LD"}:
            shift = depth[:, None, None] * (p[..., None] if self.mode == "LD" else 1.0)
            out = torch.cat([logit, mean + shift, log_std], dim=-1)
            return LevelOutput(out, k, depth, p, age, hazards, feats, logits)
        pc = p.clamp(P_EPS, 1.0 - P_EPS)
        log_keep = torch.log1p(-pc)[..., None]
        log_move = torch.log(pc)[..., None]
        out = torch.cat(
            [
                logit + log_keep,
                logit + log_move,
                mean,
                mean + depth[:, None, None],
                log_std,
                log_std,
            ],
            dim=-1,
        )
        return LevelOutput(out, 2 * k, depth, p, age, hazards, feats, logits)


def nll_of(*, out: torch.Tensor, target: torch.Tensor, components: int) -> torch.Tensor:
    """Return the mixture negative log-likelihood of every target token (B, 48)."""
    return base_models.mixture_nll(out=out, z=target, components=components)


def quantiles_of(*, out: torch.Tensor, components: int) -> torch.Tensor:
    """Return the 11 quantiles (B, 48, 11) of a K-component mixture, in standardised units."""
    shape = out.shape[:-1]
    log_w, mean, std = base_models.mixture_parts(
        out=out.reshape(-1, out.shape[-1]), components=components
    )
    return base_models.mixture_quantiles(log_w=log_w, mean=mean, std=std).view(
        *shape, len(base_models.LEVELS)
    )


def mixture_weights(*, out: torch.Tensor, components: int) -> torch.Tensor:
    """Return the mixture weights (B, 48, K), which sum to 1 over the last axis."""
    return torch.softmax(out[..., :components], dim=-1)
