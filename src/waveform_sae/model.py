"""Stage I, equations (2)-(11). Atom rows here correspond to columns of W in the note."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    """Foreground atoms occupy indices [0, foreground). All times are in samples."""

    length: int = 64
    atoms: int = 32
    foreground: int = 16
    threshold: float = 0.60
    rms_floor: float = 0.10

    def __post_init__(self) -> None:
        if not 0 < self.foreground < self.atoms or self.length < 3:
            raise ValueError("Need two nonempty banks and length >= 3")
        if not 0 < self.threshold < 1 or not isfinite(self.rms_floor) or self.rms_floor <= 0:
            raise ValueError("Threshold must lie in (0, 1), RMS floor must be positive")

    @property
    def left(self) -> int:
        """Offset of the center from a full patch's start, including even lengths."""
        return (self.length - 1) // 2


@dataclass(frozen=True)
class Encoding:
    """Compact code. Every tensor has axes (batch, channel, valid placement).

    Index n refers to signal sample n + config.left. A zero coefficient is silence,
    even if the deterministic tie rule assigned a winner. Read valid before scoring.
    """

    winner: Tensor
    coefficient: Tensor
    margin: Tensor
    norm_sq: Tensor
    scale: Tensor
    correlation: Tensor
    valid: Tensor

    def dense(self, atoms: int) -> Tensor:
        """Materialize A as (batch, channel, placement, atom) only when requested."""
        out = self.coefficient.new_zeros((*self.coefficient.shape, atoms))
        return out.scatter(-1, self.winner.unsqueeze(-1), self.coefficient.unsqueeze(-1))


def _window_sum(x: Tensor, length: int) -> Tensor:
    sums = F.pad(x.cumsum(-1), (1, 0))
    return sums[..., length:] - sums[..., :-length]


def _normalize(rows: Tensor) -> Tensor:
    centered = rows - rows.mean(-1, keepdim=True)
    norms = centered.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 1e-10).any():
        raise ValueError("An atom is nonfinite or effectively constant")
    return centered / norms


class WaveformSAE(nn.Module):
    """Shared temporal filters, signed local competition and tied patch synthesis."""

    def __init__(self, config: ModelConfig, initial: Tensor | None = None) -> None:
        super().__init__()
        self.config = config
        if initial is None:
            initial = torch.randn(config.atoms, config.length)
        if initial.shape != (config.atoms, config.length) or not initial.is_floating_point():
            raise ValueError("Expected floating point initial atoms of shape (K, L)")
        self.atoms = nn.Parameter(_normalize(initial.detach().clone()))

    @torch.no_grad()
    def project_(self) -> None:
        """Project the dictionary after an optimizer step, rejecting degenerate rows."""
        self.atoms.copy_(_normalize(self.atoms))

    def forward(self, x: Tensor, sample_mask: Tensor | None = None) -> Encoding:
        """Encode complete, finite patches of (B,C,T). Mask True means a retained sample."""
        code, _ = self.encode_with_correlations(x, sample_mask)
        return code

    def encode_with_correlations(
        self, x: Tensor, sample_mask: Tensor | None = None
    ) -> tuple[Encoding, Tensor]:
        """Also return pre-competition correlations (B,C,K,N) for soft training objectives."""
        cfg = self.config
        if x.ndim != 3 or x.shape[-1] < cfg.length or x.dtype != self.atoms.dtype:
            raise ValueError("Expected (B,C,T) with T >= length, matching the model dtype")
        good = torch.isfinite(x)
        if sample_mask is not None:
            if sample_mask.shape != x.shape or sample_mask.dtype != torch.bool:
                raise ValueError("Expected boolean sample_mask with the same shape as x")
            good = good & sample_mask
        valid = _window_sum((~good).to(torch.int64), cfg.length) == 0
        # Center the input about a constant to reduce cancellation on large DC offsets.
        # Double precision protects sliding moments, especially for long quiet rows.
        raw = x.masked_fill(~good, 0).double()
        raw = raw - raw.mean(-1, keepdim=True)
        total = _window_sum(raw, cfg.length)
        energy = (_window_sum(raw.square(), cfg.length) - total.square() / cfg.length).clamp_min(0)
        energy = energy.to(x.dtype)
        scale = energy.clamp_min(cfg.length * cfg.rms_floor**2).sqrt()

        # Each channel is a separate batch element. Correct the tiny DC leakage of
        # finite-precision atom sums so gradients also agree with centered patches.
        b, c, t = x.shape
        dots = F.conv1d(raw.to(x.dtype).reshape(b * c, 1, t), self.atoms[:, None])
        dots = dots.view(b, c, cfg.atoms, -1)
        dots = (
            dots
            - (total.to(x.dtype) / cfg.length).unsqueeze(2)
            * self.atoms.sum(-1)[None, None, :, None]
        )
        rho = (dots / scale.unsqueeze(2)).masked_fill(~valid.unsqueeze(2), 0)
        return self._compete(rho, scale, energy, valid), rho

    def _compete(self, rho: Tensor, scale: Tensor, energy: Tensor, valid: Tensor) -> Encoding:
        cfg = self.config
        f, fi = rho[:, :, : cfg.foreground].abs().max(2)
        r, ri = rho[:, :, cfg.foreground :].abs().max(2)
        winner = torch.where(f > r, fi, ri + cfg.foreground)
        corr = rho.gather(2, winner.unsqueeze(2)).squeeze(2)
        code = corr.sign() * (corr.abs() - cfg.threshold).relu()
        rival = torch.where(r > cfg.threshold, r.square(), cfg.threshold**2)
        margin = (f.square() - rival).masked_fill(~valid, -torch.inf)
        return Encoding(
            winner,
            code,
            margin,
            (energy / scale.square()).masked_fill(~valid, 0),
            scale,
            corr,
            valid,
        )

    def decode(self, code: Encoding, *, refit: bool = False) -> Tensor:
        """Decode normalized patches (B,C,N,L), or active unshrunk, centered input patches.

        refit=True replaces the shrunken code with the one-atom least-squares gain.
        This does not restore DC or combine overlapping patches on a recording clock.
        """
        gains = code.coefficient
        if refit:
            gains = (code.correlation * code.scale).masked_fill(gains == 0, 0)
        return F.embedding(code.winner, self.atoms) * gains.unsqueeze(-1)

    @torch.no_grad()
    def scan(self, x: Tensor, chunk: int, sample_mask: Tensor | None = None) -> Encoding:
        """Scan a recording in blocks of unique centers, retaining full sample halos."""
        n = x.shape[-1] - self.config.length + 1
        if sample_mask is not None and sample_mask.shape != x.shape:
            raise ValueError("sample_mask must have the same shape as x")
        if chunk < 1 or n < 1:
            raise ValueError("Chunk and number of full placements must be positive")
        parts = []
        for start in range(0, n, chunk):
            end = start + chunk + self.config.length - 1
            mask = None if sample_mask is None else sample_mask[..., start:end]
            parts.append(self.forward(x[..., start:end], mask))
        return Encoding(
            **{
                name: torch.cat([getattr(p, name) for p in parts], dim=-1)
                for name in Encoding.__dataclass_fields__
            }
        )
