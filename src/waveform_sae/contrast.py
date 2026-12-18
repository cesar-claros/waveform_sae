"""Paired weak supervision for experiments B through E on balanced synthetic bags."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from .losses import LossConfig, shifted_diversity
from .model import WaveformSAE
from .synthetic import Bags
from .train import FitConfig, _Plan, _revive, _usage

Variant = Literal["B", "C", "D", "E"]
VARIANTS: tuple[Variant, ...] = ("B", "C", "D", "E")


@dataclass(frozen=True)
class ContrastConfig:
    """Settings common to the four ablations. The ranking penalty uses LossConfig."""

    pool_temperature: float = 0.03
    max_channels: int = 3

    def __post_init__(self) -> None:
        if not isfinite(self.pool_temperature) or self.pool_temperature <= 0:
            raise ValueError("Use a finite, positive pooling temperature")
        if type(self.max_channels) is not int or self.max_channels < 1:
            raise ValueError("Use a positive integer channel limit")


@dataclass(frozen=True)
class Pairs:
    """Indices and selected channel masks, ordered as (pair, positive/negative, ...)."""

    indices: Tensor
    selected: Tensor


def draw_pairs(data: Bags, seed: int, epoch: int, config: ContrastConfig) -> Pairs:
    """Use every bag once in a balanced same-patient matching, with equal search sizes.

    The simulator supplies the same number of bags per patient and stratum. Reject
    incomplete plans instead of silently overweighting a patient or reusing negatives.
    """
    rng = torch.Generator().manual_seed(seed + 2089 + 100003 * epoch)
    _, patients = data.patient.cpu().unique(return_inverse=True)
    strata = data.stratum.cpu()
    counts = torch.bincount(6 * patients + strata, minlength=6 * (int(patients.max()) + 1))
    if not (counts == counts[0]).all() or not counts[0]:
        raise ValueError("Expected balanced synthetic patient and stratum counts")
    width = 3 * int(counts[0])
    rows = (6 * patients + strata).argsort(stable=True).reshape(-1, 2 * width)
    positive, negative = rows.split(width, dim=1)
    permutation = torch.rand(negative.shape, generator=rng).argsort(1)
    indices = torch.stack((positive, negative.gather(1, permutation)), dim=-1).reshape(-1, 2)
    indices = indices[torch.randperm(len(indices), generator=rng)]
    eligible = data.channels.cpu()[indices]
    limit = eligible.sum(-1).min(1).values.clamp_max(config.max_channels)
    if (limit == 0).any():
        raise ValueError("An annotated bag has no channels")
    h = 1 + (torch.rand(len(limit), generator=rng) * limit).long()
    keys = torch.rand(eligible.shape, generator=rng).masked_fill(~eligible, torch.inf)
    selected = keys.argsort(-1).argsort(-1) < h[:, None, None]
    return Pairs(indices, selected)


def pool_evidence(
    evidence: Tensor, counts: Tensor, variant: Variant, temperature: float
) -> tuple[Tensor, Tensor]:
    """Pool (selected rows, foreground atoms, time) into bag scores and time weights.

    Rows are packed by bag. B retains a single time/channel/atom winner. C softens
    that search. D and E average simultaneous evidence before soft alignment.
    """
    if variant not in VARIANTS or not isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid pooling variant or temperature")
    if counts.ndim != 1 or not len(counts) or (counts < 1).any() or counts.sum() != len(evidence):
        raise ValueError("Expected positive channel counts matching the packed rows")
    _, atoms, times = evidence.shape
    slots = torch.arange(int(counts.max()), device=counts.device)[None] < counts[:, None]
    padded = evidence.new_zeros((*slots.shape, atoms, times))
    padded[slots] = evidence
    if variant in ("D", "E"):
        candidates = padded.sum(1) / counts[:, None, None]
        size = evidence.new_full((len(counts),), atoms * times)
    else:
        candidates = padded.masked_fill(~slots[:, :, None, None], -torch.inf).flatten(1, 2)
        size = (counts * atoms * times).to(evidence.dtype)
    if variant == "B":
        # Match the baseline's time, channel and atom tie order.
        scores, index = candidates.transpose(1, 2).flatten(1).max(1)
        mass = F.one_hot(index // candidates.shape[1], times).to(scores.dtype)
    else:
        logits = candidates / temperature
        scores = temperature * (logits.flatten(1).logsumexp(1) - size.log())
        # Diagnostic only. Its gradient is already present in the log-sum-exp.
        mass = logits.detach().logsumexp(1).softmax(1)
    return scores, mass


def ranking_loss(scores: Tensor, loss: LossConfig) -> Tensor:
    """Average the smooth relative-margin penalty over positive/negative pairs."""
    if scores.ndim != 2 or scores.shape[1] != 2 or not len(scores):
        raise ValueError("Expected scores with shape (pairs, 2)")
    gap = scores[:, 0] - scores[:, 1]
    return loss.temperature * F.softplus((loss.margin - gap) / loss.temperature).mean()


def _average_patch_loss(cost: Tensor, marked: Tensor) -> Tensor:
    # Each bag has unit weight, including pure background with all channels marked.
    weights = marked.sum(1).float().reciprocal()
    return (cost.mean(-1) * weights[:, None].expand_as(marked)[marked]).sum() / len(marked)


def paired_terms(
    model: WaveformSAE,
    x: Tensor,
    marked: Tensor,
    selected: Tensor,
    variant: Variant,
    config: ContrastConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute patch loss, bag scores and time responsibilities on interleaved pairs."""
    if selected.shape != marked.shape or (selected & ~marked).any():
        raise ValueError("Selected channels must be marked")
    counts = selected.sum(1)
    if len(counts) % 2 or (counts[::2] != counts[1::2]).any():
        raise ValueError("Match channel counts within pairs")
    # Encode only rows that can enter this objective. Reconstruction in B-D still
    # sees the entire original marked bag, independently of ranking subsampling.
    active = selected if variant == "E" else marked
    code, rho = model.encode_with_correlations(x[active].unsqueeze(1))
    if not code.valid.all():
        raise ValueError("Paired synthetic training requires complete windows")
    if variant == "E":
        patch = rho.new_zeros(())
    else:
        cost = 0.5 * (code.norm_sq[:, 0] - code.coefficient[:, 0].square())
        patch = _average_patch_loss(cost, marked)
    squared = rho[selected[active], 0].square()
    fg = model.config.foreground
    rival = squared[:, fg:].max(1, keepdim=True).values.clamp_min(model.config.threshold**2)
    if variant == "E":
        rival = rival.detach()
    evidence = squared[:, :fg] - rival
    scores, mass = pool_evidence(evidence, counts, variant, config.pool_temperature)
    return patch, scores, mass


def _step(model: WaveformSAE, optimizer: torch.optim.Adam, total: Tensor) -> float:
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite training objective")
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    grad = model.atoms.grad
    if grad is None or not torch.isfinite(grad).all():
        raise FloatingPointError("Invalid dictionary gradient")
    norm = float(grad.norm())
    optimizer.step()
    model.project_()
    return norm


def pretrain_reference(model: WaveformSAE, data: Bags, fit: FitConfig, seed: int) -> list[float]:
    """Fit only reference rows on explicitly negative bags before the E comparison."""
    plan = _Plan.build(data, model)
    fg = model.config.foreground
    initial = model.atoms[:fg].detach().clone()
    neg = torch.where(plan.signs < 0)[0]
    rng = torch.Generator().manual_seed(seed + 823)
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.lr)
    history = []
    for _ in range(fit.epochs):
        order = neg[torch.randperm(len(neg), generator=rng).to(neg.device)]
        value = 0.0
        for idx in order.split(fit.batch_size // 2):
            mask = plan.mask[idx, :, 0]
            code, rho = model.encode_with_correlations(plan.x[idx][mask].unsqueeze(1))
            if not code.valid.all():
                raise ValueError("Incomplete reference training window")
            r = rho[:, 0, fg:].abs().max(1).values
            coeff = (r - model.config.threshold).relu()
            cost = 0.5 * (code.norm_sq[:, 0] - coeff.square())
            objective = _average_patch_loss(cost, mask)
            _step(model, optimizer, objective)
            value += float(objective.detach()) * len(idx)
        history.append(value / len(neg))
    with torch.no_grad():
        model.atoms[:fg].copy_(initial)
    return history


def fit_paired(
    model: WaveformSAE,
    data: Bags,
    fit: FitConfig,
    loss: LossConfig,
    seed: int,
    variant: Variant,
    config: ContrastConfig,
) -> list[dict[str, object]]:
    """Fit one variant from weak marks alone. E expects a pretrained reference bank."""
    if fit.batch_size % 2:
        raise ValueError("An even batch size is required for paired training")
    plan = _Plan.build(data, model)
    fg = model.config.foreground
    reference = model.atoms[fg:].detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.lr)
    history = []
    model.train()
    for epoch in range(1, fit.epochs + 1):
        pairs = draw_pairs(data, seed, epoch, config)
        beta = 1.0 if variant == "E" else loss.beta * min(epoch / 5, 1)
        totals = torch.zeros(6, dtype=torch.float64)
        for start in range(0, len(pairs.indices), fit.batch_size // 2):
            batch = slice(start, start + fit.batch_size // 2)
            idx = pairs.indices[batch].flatten().to(plan.x.device)
            selected = pairs.selected[batch].flatten(0, 1).to(plan.x.device)
            patch, scores, _ = paired_terms(
                model, plan.x[idx], plan.mask[idx, :, 0], selected, variant, config
            )
            ranking = ranking_loss(scores.reshape(-1, 2), loss)
            bank = model.atoms[:fg] if variant == "E" else model.atoms
            diversity = shifted_diversity(bank, loss.diversity_limit)
            total = patch + beta * ranking + loss.gamma * diversity
            grad = _step(model, optimizer, total)
            with torch.no_grad():
                if variant == "E":
                    # Restore bitwise identity after unit-sphere projection.
                    model.atoms[fg:].copy_(reference)
                gap = (scores[::2] - scores[1::2]).mean()
                totals += torch.tensor(
                    [total, patch, ranking, diversity, grad, gap], dtype=torch.float64
                ) * len(idx)
        revived = []
        if fit.revive and epoch in (2, 4):
            counts = _usage(model, plan, fit.batch_size)
            if variant == "E":
                counts = counts[:fg]
            revived = _revive(
                model, optimizer, data, torch.where(counts == 0)[0].tolist(), seed + epoch * 1009
            )
        names = ("total", "shape", "ranking", "diversity", "gradient", "gap")
        history.append(
            {
                "epoch": epoch,
                "beta": beta,
                "losses": dict(zip(names, (totals / len(plan.x)).tolist(), strict=True)),
                "channel_counts": torch.bincount(pairs.selected[:, 0].sum(1)).tolist(),
                "revived": revived,
            }
        )
    model.eval()
    return history
