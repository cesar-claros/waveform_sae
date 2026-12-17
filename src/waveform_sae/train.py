"""Fit only on weak central-second bags. No recovery truth is part of this API."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
import torch.nn.functional as F
from torch import Tensor

from .losses import LossConfig, plan_weights, waveform_loss
from .model import ModelConfig, WaveformSAE
from .synthetic import RATE, STRATA, Bags


@dataclass(frozen=True)
class FitConfig:
    """Fixed-budget optimization, with optional warm-up revival only."""

    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    revive: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Invalid epochs, batch size or learning rate")


def _draw_rows(
    data: Bags, cfg: ModelConfig, rows: Tensor, slots: list[int], seed: int
) -> list[tuple[int, int, int, int]]:
    """Populate CPU rows from weak marks, rejecting low-energy patches and near copies."""
    rng = torch.Generator().manual_seed(seed)

    def pick(choices: Tensor) -> int:
        return int(choices[int(torch.randint(len(choices), (), generator=rng))])

    strata = [torch.where(data.stratum == label)[0] for label in range(len(STRATA))]
    if not all(len(indices) for indices in strata):
        raise ValueError("Training requires all six synthetic strata")
    occupied = [i for i in range(cfg.atoms) if i not in slots]
    patches = data.crop(cfg.length)
    sources = []
    for slot in slots:
        start = 0 if slot < cfg.foreground else 3
        for attempt in range(1000):
            label = start + (slot + seed + attempt) % 3
            indices = strata[label]
            patients = data.patient[indices]
            subject = pick(patients.unique())
            segment = pick(indices[patients == subject])
            channel = pick(torch.where(data.channels[segment])[0])
            offset = int(torch.randint(RATE, (), generator=rng))
            x = patches[segment, channel, offset : offset + cfg.length]
            x = x - x.mean()
            norm = x.norm()
            if not torch.isfinite(norm) or norm < sqrt(cfg.length) * cfg.rms_floor:
                continue
            w = x / norm
            if occupied:
                similarities = F.conv1d(
                    w[None, None], rows[occupied, None], padding=cfg.length // 4
                )
                if similarities.abs().max() > 0.95:
                    continue
            rows[slot] = w
            occupied.append(slot)
            sources.append((slot, segment, channel, offset))
            break
        else:
            raise RuntimeError(f"Failed to initialize distinct atom {slot} after 1000 draws")
    return sources


def initialize(
    data: Bags, cfg: ModelConfig, seed: int
) -> tuple[Tensor, list[tuple[int, int, int, int]]]:
    """Draw one fixed start to pair the fitted, untrained and null branches."""
    rows = torch.empty(cfg.atoms, cfg.length)
    draws = _draw_rows(data, cfg, rows, list(range(cfg.atoms)), seed)
    return rows, draws


@dataclass(frozen=True)
class _Plan:
    x: Tensor
    mask: Tensor
    signs: Tensor
    weights: Tensor

    @classmethod
    def build(cls, data: Bags, model: WaveformSAE) -> "_Plan":
        device = model.atoms.device
        if len(data.stratum.unique()) != len(STRATA):
            raise ValueError("Missing synthetic training stratum")
        return cls(
            data.crop(model.config.length).contiguous().to(device),
            data.channels.to(device).unsqueeze(-1).expand(-1, -1, RATE),
            torch.where(data.stratum < 3, 1.0, -1.0).to(device),
            plan_weights(data.patient, data.stratum).to(device),
        )


@torch.no_grad()
def _usage(model: WaveformSAE, plan: _Plan, batch: int) -> Tensor:
    counts = torch.zeros(model.config.atoms, device=plan.x.device, dtype=torch.long)
    for i in range(0, len(plan.x), batch):
        code = model(plan.x[i : i + batch])
        active = plan.mask[i : i + batch] & (code.coefficient != 0)
        counts += torch.bincount(code.winner[active], minlength=len(counts))
    return counts.cpu()


@torch.no_grad()
def _revive(
    model: WaveformSAE, optimizer: torch.optim.Adam, data: Bags, slots: list[int], seed: int
) -> list[tuple[int, int, int, int]]:
    if not slots:
        return []
    rows = model.atoms.detach().cpu().clone()
    draws = _draw_rows(data, model.config, rows, slots, seed)
    model.atoms[slots] = rows[slots].to(model.atoms.device)
    state = optimizer.state[model.atoms]
    for name in ("exp_avg", "exp_avg_sq"):
        state[name][slots] = 0
    return draws


def fit(
    model: WaveformSAE,
    data: Bags,
    cfg: FitConfig,
    loss: LossConfig,
    seed: int,
) -> list[dict[str, object]]:
    """Update the supplied model in place. Every epoch visits each planned bag once."""
    plan = _Plan.build(data, model)
    n = len(plan.x)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(seed + 107)
    history: list[dict[str, object]] = []
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        ramp = min(epoch / 5, 1.0)
        totals = torch.zeros(6, device=plan.x.device, dtype=torch.float64)
        order = torch.randperm(n, generator=rng).to(plan.x.device)
        for idx in order.split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            code = model(plan.x[idx])
            terms = waveform_loss(
                code,
                model.atoms,
                plan.mask[idx],
                plan.signs[idx],
                loss,
                weights=plan.weights[idx],
                ramp=ramp,
            )
            if not torch.isfinite(terms.total):
                raise FloatingPointError(f"Nonfinite objective at epoch {epoch}")
            terms.total.backward()
            if model.atoms.grad is None or not torch.isfinite(model.atoms.grad).all():
                raise FloatingPointError(f"Invalid atom gradient at epoch {epoch}")
            with torch.no_grad():
                totals += torch.stack(
                    [
                        terms.total,
                        terms.shape,
                        terms.bag,
                        terms.diversity,
                        model.atoms.grad.norm(),
                        (terms.scores > 0).float().mean(),
                    ]
                ) * len(idx)
            optimizer.step()
            model.project_()
        counts = _usage(model, plan, cfg.batch_size)
        revived = []
        if epoch in (2, 4) and cfg.revive:
            revived = _revive(
                model, optimizer, data, torch.where(counts == 0)[0].tolist(), seed + epoch * 1009
            )
        metrics = dict(
            zip(
                ("total", "shape", "bag", "diversity", "gradient", "positive_fraction"),
                (totals / n).cpu().tolist(),
                strict=True,
            )
        )
        observed = int(plan.mask.sum())
        history.append(
            {
                "epoch": epoch,
                "beta": loss.beta * ramp,
                "losses": metrics,
                "wins_before_revival": counts.tolist(),
                "abstention": 1 - int(counts.sum()) / observed,
                "revived": revived,
            }
        )
    model.eval()
    return history
