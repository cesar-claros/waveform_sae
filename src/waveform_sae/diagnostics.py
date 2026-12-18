"""Post-fit diagnostics. Only this evaluation step receives hidden injection times."""

import torch
import torch.nn.functional as F

from .contrast import ContrastConfig, Variant, draw_pairs, paired_terms
from .losses import LossConfig
from .model import WaveformSAE
from .synthetic import MARK_START, RATE, Bags, Event
from .train import _Plan


def training_diagnostics(
    model: WaveformSAE,
    data: Bags,
    truth: list[list[Event]],
    variant: Variant | None,
    config: ContrastConfig,
    loss: LossConfig,
    batch_size: int,
    seed: int,
) -> dict[str, float]:
    """Measure foreground score gradients and uncorrected time mass on a fixed audit draw.

    None selects baseline A. Use the final objective weights for every snapshot.
    The control fit is evaluated on its own target-free training copy with the
    nominal positive marks and the original centers, which never enter optimization.
    """
    plan = _Plan.build(data, model)
    pairs = draw_pairs(data, seed, 0, config)
    n = len(pairs.indices)
    fg = model.config.foreground
    gradients = torch.zeros_like(model.atoms[:fg]).repeat(2, 1, 1)
    times = []
    for start in range(0, n, batch_size // 2):
        batch = slice(start, start + batch_size // 2)
        idx = pairs.indices[batch].flatten().to(plan.x.device)
        if variant is None:
            code = model(plan.x[idx])
            values = code.margin.masked_fill(~plan.mask[idx], -torch.inf)
            scores, where = values.transpose(1, 2).flatten(1).max(1)
            mass = F.one_hot(where // values.shape[1], RATE).float()
            slopes = (
                loss.beta
                * torch.sigmoid((loss.margin - plan.signs[idx] * scores) / loss.temperature)
                / (2 * n)
            )
        else:
            selected = pairs.selected[batch].flatten(0, 1).to(plan.x.device)
            _, scores, mass = paired_terms(
                model, plan.x[idx], plan.mask[idx, :, 0], selected, variant, config
            )
            gap = scores[::2] - scores[1::2]
            beta = 1.0 if variant == "E" else loss.beta
            slopes = beta * torch.sigmoid((loss.margin - gap) / loss.temperature)
            slopes = slopes.repeat_interleave(2) / n
        times.append(mass[::2].detach().cpu())
        for j, sign in enumerate((-1, 1)):
            gradient = torch.autograd.grad(
                scores[j::2], model.atoms, sign * slopes[j::2].detach(), retain_graph=j == 0
            )[0]
            gradients[j] += gradient[:fg]

    bank = model.atoms[:fg].detach()
    gradients -= gradients.mean(-1, keepdim=True)
    gradients -= (gradients * bank).sum(-1, keepdim=True) * bank
    norms = gradients.flatten(1).norm(dim=1)
    centers = torch.tensor(
        [
            next(e.time - MARK_START for e in truth[i] if MARK_START <= e.time < MARK_START + RATE)
            for i in pairs.indices[:, 0].tolist()
        ]
    )
    windows = ((torch.arange(RATE) - centers[:, None]).abs() <= 12).float()
    responsibilities = torch.cat(times)
    matched = (responsibilities * windows).sum()
    # Exact average over all off-diagonal pairings of time mass and positive centers.
    shuffled = ((responsibilities.sum(0) * windows.sum(0)).sum() - matched) / (n * (n - 1))
    return {
        "positive_gradient": float(norms[0]),
        "negative_gradient": float(norms[1]),
        "mass_near_event": float(matched / n),
        "mass_shuffled": float(shuffled),
        "peak_time_mass": float(responsibilities.amax(1).mean()),
    }
