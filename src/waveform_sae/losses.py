"""Exact constrained patch loss and weakly supervised margin, equations (10)-(15)."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import Encoding


@dataclass(frozen=True)
class LossConfig:
    """Weights and margin parameters in normalized squared correlation units."""

    beta: float = 0.1
    gamma: float = 0.05
    margin: float = 0.05
    temperature: float = 0.03
    diversity_limit: float = 0.90

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("Loss parameters must be finite")
        if min(self.beta, self.gamma) < 0 or self.temperature <= 0 or self.margin <= 0:
            raise ValueError("Invalid loss weight, temperature or margin")
        if not 0 <= self.diversity_limit <= 1:
            raise ValueError("Invalid diversity limit")


@dataclass(frozen=True)
class LossTerms:
    """The scalar objective terms plus each bag's signed foreground preference."""

    total: Tensor
    shape: Tensor
    bag: Tensor
    diversity: Tensor
    scores: Tensor


def plan_weights(patient: Tensor, stratum: Tensor) -> Tensor:
    """Compute N times the patient/class-balanced mass from the *whole* training plan."""
    if patient.ndim != 1 or patient.shape != stratum.shape or not len(patient):
        raise ValueError("Expected two nonempty aligned ID vectors")
    weights = torch.zeros_like(stratum, dtype=torch.float32)
    classes = stratum.unique()
    for label in classes:
        where = stratum == label
        ids, inverse, counts = patient[where].unique(return_inverse=True, return_counts=True)
        weights[where] = len(patient) / (len(classes) * len(ids) * counts[inverse].float())
    return weights


def shifted_diversity(atoms: Tensor, limit: float) -> Tensor:
    """Largest off-diagonal absolute similarity over zero-filled shifts within L//4."""
    k, length = atoms.shape
    correlations = F.conv1d(atoms[:, None], atoms[:, None], padding=length // 4)
    maxima = (
        correlations.abs()
        .amax(-1)
        .masked_fill(torch.eye(k, device=atoms.device, dtype=torch.bool), 0)
    )
    return (maxima.amax(-1) - limit).relu().square().mean()


def bag_scores(code: Encoding, mask: Tensor) -> Tensor:
    """Max margin in a boolean (B,C,N) bag, with ties going to earliest time then channel."""
    if mask.shape != code.valid.shape or mask.dtype != torch.bool:
        raise ValueError("Bag mask must have shape (batch, channel, placement) and boolean dtype")
    valid = code.valid & mask
    if not valid.flatten(1).any(1).all():
        raise ValueError("At least one bag has no valid marked patch")
    scores = code.margin.masked_fill(~valid, -torch.inf)
    return scores.transpose(1, 2).flatten(1).max(1).values


def waveform_loss(
    code: Encoding,
    atoms: Tensor,
    mask: Tensor,
    signs: Tensor,
    config: LossConfig = LossConfig(),
    *,
    weights: Tensor | None = None,
    ramp: float = 1.0,
) -> LossTerms:
    """Compute (15) without materializing the decoder. Signs are +1 or -1 per bag.

    Pass a slice of plan_weights for an unbiased minibatch reduction. A ramp of
    min(epoch / 5, 1) implements the proposed positive-bag warm-up.
    """
    if signs.shape != (len(mask),) or not (signs.abs() == 1).all() or not 0 <= ramp <= 1:
        raise ValueError("Expected one +/-1 sign per bag and ramp in [0,1]")
    scores = bag_scores(code, mask)
    keep = mask & code.valid
    per_patch = (code.norm_sq - code.coefficient.square()) * 0.5
    per_bag = (per_patch * keep).sum((1, 2)) / keep.sum((1, 2))
    temp = config.temperature
    penalties = temp * F.softplus((config.margin - signs * scores) / temp)
    if weights is None:
        weights = torch.ones_like(scores)
    if weights.shape != scores.shape or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Expected finite nonnegative plan weights, one per bag")
    shape = (weights * per_bag).mean()
    bag = (weights * penalties).mean()
    diversity = shifted_diversity(atoms, config.diversity_limit)
    total = shape + ramp * config.beta * bag + config.gamma * diversity
    return LossTerms(total, shape, bag, diversity, scores)
