
# qwen-vl-finetune/qwenvl/model/mmtg_loss.py
"""
Max-Min Tanh-Gated multitask loss (MMTG-Loss)
QE-Catalytic, Sec. 3.4 / Algorithm 1 (lines 33-39) / Appendix A.

    L_max  = max(L_MAE, L_CE)
    L_min  = min(L_MAE, L_CE)
    L_MMTG = L_max + L_max * (1 + lambda * tanh(L_min))
           = L_max * (2 + lambda * tanh(L_min)),        lambda in (0, 1]

Scope of application:
  * L_MMTG is applied only to response turns involving forward property
    prediction (predicting relaxed energy given a catalytic system).
    L_CE is computed exclusively over the tokens of the corresponding
    response turn, while L_MAE is obtained from the numerical regression head.
  * Other tasks (CIF generation, inverse design, and non-energy-related
    turns in multi-turn conversations) use standard autoregressive CE only.
  * Within a batch, each forward property prediction sample contributes
    one MMTG term, and each sample containing other supervised tokens
    contributes one CE term. The final loss is averaged over all terms.

The regression head takes the hidden state of the last token immediately
preceding the forward prediction response. This prevents energy values
in the ground-truth response from leaking into the regression branch
under teacher forcing and ensures consistency with the pre-generation
state during inference.
"""

import re
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100

# ---------------------------------------------------------------------------
# Task identification: determine whether a (human, gpt) conversation turn
# corresponds to forward property prediction.
# ---------------------------------------------------------------------------
_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_ENERGY_PATTERNS = [
    # "The relaxed energy of this system is: 2.482759 eV."
    # Supports full-width colons.
    # "The relaxed energy of this molecule is -1.0988140599999952。"
    # Supports responses without the eV unit.
    re.compile(r"relaxed\s+energy[^0-9\-+]{0,80}?" + _NUM, re.I),
    # Chinese-language template for relaxed energy prediction.
    re.compile(r"(?:弛豫)?能量[^0-9\-+]{0,20}?[为是:：]\s*" + _NUM),
]

# Responses containing these fields are treated as CIF generation or
# inverse design tasks rather than forward property prediction.
_CIF_MARKERS = ("_cell_length_a", "_atom_site_fract_x", "_symmetry_space_group")


def extract_energy_from_text(text: str) -> Optional[float]:
    """Extract the numerical energy value (eV) from text.

    Returns None if parsing fails.
    """
    if not text:
        return None
    for pat in _ENERGY_PATTERNS:
        found = pat.findall(text)
        if found:
            try:
                return float(found[-1])
            except ValueError:
                continue
    return None


def forward_property_energy(gpt_text: str) -> Optional[float]:
    """
    Return the ground-truth energy (eV) if the assistant response
    corresponds to forward property prediction; otherwise, return None.

    In inverse design samples, the target energy is specified in the
    human prompt, while the assistant response contains a CIF structure.
    Such samples are therefore excluded.
    """
    if not gpt_text or any(m in gpt_text for m in _CIF_MARKERS):
        return None
    return extract_energy_from_text(gpt_text)


# ---------------------------------------------------------------------------
# Regression head and utility functions
# ---------------------------------------------------------------------------
class EnergyRegressionHead(nn.Module):
    """Numerical regression head h_reg: H -> y_hat (scalar)."""

    def __init__(self, hidden_size: int, mid_size: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        mid_size = mid_size or max(hidden_size // 2, 1)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mid_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_size, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h.to(self.net[1].weight.dtype)
        return self.net(h).squeeze(-1).float()


def regression_positions_from_mask(prop_token_mask: torch.Tensor) -> torch.Tensor:
    """
    Args:
        prop_token_mask: Boolean tensor of shape (B, T), aligned with
            input_ids, indicating tokens in forward property prediction
            responses.

    Returns:
        The position immediately preceding the first response token
        for each sample. Returns -1 for samples without forward
        property prediction responses.
    """
    m = prop_token_mask.bool()
    has = m.any(dim=1)
    first = torch.argmax(m.int(), dim=1)
    pos = (first - 1).clamp(min=0)
    return torch.where(has, pos, torch.full_like(pos, -1))


def gather_positions(hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """
    Gather hidden states at the specified positions.

    Args:
        hidden_states: Tensor of shape (B, T, D).
        positions: Tensor of shape (B,).

    Returns:
        Tensor of shape (B, D). Negative positions are clamped to zero
        and subsequently excluded by the corresponding mask.
    """
    bsz = hidden_states.size(0)
    idx = positions.to(hidden_states.device).long().clamp(min=0, max=hidden_states.size(1) - 1)
    return hidden_states[torch.arange(bsz, device=hidden_states.device), idx]


def per_token_ce(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute shifted token-level cross-entropy.

    Only logits at supervised positions are selected and converted
    to float32, avoiding excessive GPU memory consumption caused by
    upcasting the entire (B, T, V) tensor.

    Returns:
        tok_loss: Float32 tensor of shape (B, T-1).
        sup_mask: Boolean tensor of shape (B, T-1).
    """
    labels = labels.to(logits.device)
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    sup = shift_labels.ne(IGNORE_INDEX)
    tok = torch.zeros(shift_labels.shape, dtype=torch.float32, device=logits.device)
    if sup.any():
        tok = tok.masked_scatter(
            sup, F.cross_entropy(shift_logits[sup].float(), shift_labels[sup], reduction="none")
        )
    return tok, sup


def _segment_mean(tok: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = mask.sum(dim=1)
    s = (tok * mask.float()).sum(dim=1)
    return s / n.clamp(min=1).float(), n


def mmtg_combine(l_reg: torch.Tensor, l_ce: torch.Tensor, lam: float) -> torch.Tensor:
    """Compute element-wise MMTG-Loss: L_max * (2 + lam * tanh(L_min))."""
    l_max = torch.maximum(l_reg, l_ce)
    l_min = torch.minimum(l_reg, l_ce)
    return l_max * (2.0 + lam * torch.tanh(l_min))


# ---------------------------------------------------------------------------
# Main loss module
# ---------------------------------------------------------------------------
class MMTGLoss(nn.Module):
    """
    Supported loss modes:
      - "mmtg": Apply MMTG-Loss (Eq. 3) to forward property prediction
        responses and standard CE to all other supervised tokens.
      - "linear": Apply w * L_MAE + L_CE (Eq. 1 baseline) to forward
        property prediction responses and standard CE to other tokens.
      - "ce": Apply standard token-averaged CE to all supervised tokens,
        consistent with the original implementation.

    reg_loss_type:
        "mae" (as used in the paper) or "smooth_l1".

    energy_mean / energy_std:
        Optional energy normalization parameters. The default values
        (0, 1) compute MAE directly in eV, consistent with the paper.
    """

    def __init__(
        self,
        lam: float = 1.0,
        mode: str = "mmtg",
        linear_weight: float = 1.0,
        reg_loss_type: str = "mae",
        energy_mean: float = 0.0,
        energy_std: float = 1.0,
    ):
        super().__init__()
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"MMTG lambda must be in (0, 1], got {lam}")
        if mode not in ("mmtg", "linear", "ce"):
            raise ValueError(f"Unknown loss mode: {mode}")
        if reg_loss_type not in ("mae", "smooth_l1"):
            raise ValueError(f"Unknown reg_loss_type: {reg_loss_type}")
        if energy_std <= 0:
            raise ValueError("energy_std must be > 0")
        self.lam = lam
        self.mode = mode
        self.linear_weight = linear_weight
        self.reg_loss_type = reg_loss_type
        self.energy_mean = energy_mean
        self.energy_std = energy_std

    def normalize(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.energy_mean) / self.energy_std

    def denormalize(self, y_hat: torch.Tensor) -> torch.Tensor:
        return y_hat * self.energy_std + self.energy_mean

    def _reg_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.reg_loss_type == "mae":
            return (pred - target).abs()
        return F.smooth_l1_loss(pred, target, reduction="none")

    def forward(
        self,
        logits: torch.Tensor,                              # (B, T, V)
        labels: torch.Tensor,                              # (B, T), unshifted
        energy_pred: Optional[torch.Tensor] = None,         # (B,), regression output in normalized space
        energy_target: Optional[torch.Tensor] = None,       # (B,), in eV; NaN for non-forward prediction samples
        prop_token_mask: Optional[torch.Tensor] = None,     # (B, T), forward property prediction response tokens
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tok, sup = per_token_ce(logits, labels)
        device = tok.device
        bsz = tok.size(0)
        zero = torch.zeros((), device=device)

        # ---------- Standard CE mode ----------
        if self.mode == "ce":
            loss = tok[sup].mean() if sup.any() else logits.sum() * 0.0
            if energy_pred is not None:
                loss = loss + energy_pred.float().sum() * 0.0
            return loss, {"loss_ce_other": loss.detach(), "n_prop": zero}

        # ---------- Identify forward property prediction samples ----------
        if prop_token_mask is not None and energy_pred is not None and energy_target is not None:
            target = energy_target.to(device).float()
            prop = prop_token_mask.to(device).bool()[:, 1:] & sup
            is_prop = prop.any(dim=1) & torch.isfinite(target)

            # Samples without valid ground-truth energy values
            # fall back to standard CE.
            prop = prop & is_prop.unsqueeze(1)
        else:
            target = torch.zeros(bsz, device=device)
            prop = torch.zeros_like(sup)
            is_prop = torch.zeros(bsz, dtype=torch.bool, device=device)
        other = sup & ~prop

        ce_prop, _ = _segment_mean(tok, prop)
        ce_other, n_other = _segment_mean(tok, other)

        # ---------- Forward prediction: regression and CE combination ----------
        units = []
        l_reg = torch.zeros(bsz, device=device)
        if is_prop.any():
            safe_target = torch.where(is_prop, target, torch.zeros_like(target))
            l_reg = self._reg_loss(energy_pred.to(device).float(), self.normalize(safe_target))
            if self.mode == "mmtg":
                joint = mmtg_combine(l_reg, ce_prop, self.lam)
            else:
                joint = self.linear_weight * l_reg + ce_prop
            units.append(joint[is_prop])

        # ---------- Other tasks and response turns: standard CE ----------
        has_other = n_other > 0
        if has_other.any():
            units.append(ce_other[has_other])

        if units:
            loss = torch.cat(units).mean()
        else:
            loss = logits.sum() * 0.0

        # Keep the regression head connected to the computational graph
        # to ensure parameter participation in DDP / DeepSpeed ZeRO.
        if energy_pred is not None:
            loss = loss + energy_pred.float().sum() * 0.0

        with torch.no_grad():
            stats = {
                "n_prop": is_prop.sum().float(),
                "loss_ce_other": ce_other[has_other].mean() if has_other.any() else zero,
            }
            if is_prop.any():
                stats["loss_ce_prop"] = ce_prop[is_prop].mean()
                stats["loss_reg"] = l_reg[is_prop].mean()
                pred_ev = self.denormalize(energy_pred.to(device).float()[is_prop])
                stats["mae_ev"] = (pred_ev - target[is_prop]).abs().mean()
        return loss, stats
