"""Numerical contract tests for equations (2)-(17)."""

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from waveform_sae import LossConfig, ModelConfig, WaveformSAE, waveform_loss
from waveform_sae.losses import bag_scores, plan_weights, shifted_diversity


def example(length: int = 8) -> tuple[WaveformSAE, Tensor]:
    """Create a double-precision fixture without affecting application RNG state."""
    rng = torch.Generator().manual_seed(81)
    model = WaveformSAE(
        ModelConfig(length, 5, 2, threshold=0.35),
        torch.randn(5, length, generator=rng, dtype=torch.float64),
    )
    x = torch.randn(3, 4, 37, generator=rng, dtype=torch.float64)
    return model, x


@pytest.mark.parametrize("length", [7, 8, 16])
def test_codes_against_enumeration(length: int) -> None:
    model, x = example(length)
    patches = x.unfold(-1, length, 1)
    z = patches - patches.mean(-1, keepdim=True)
    y = z / z.norm(dim=-1, keepdim=True).clamp_min(length**0.5 * model.config.rms_floor)
    rho = y @ model.atoms.T
    lam = model.config.threshold
    a = rho.sign() * (rho.abs() - lam).relu()
    # Enumerate the zero solution and each one-atom reconstruction directly.
    recon = a[..., None] * model.atoms
    candidates = 0.5 * (y.unsqueeze(-2) - recon).square().sum(-1) + lam * a.abs()
    zero = 0.5 * y.square().sum(-1, keepdim=True)
    optimum = torch.cat((candidates, zero), dim=-1).min(-1).values
    out = model(x)
    pred = model.decode(out)
    explicit = 0.5 * (y - pred).square().sum(-1) + lam * out.coefficient.abs()
    torch.testing.assert_close(explicit, optimum)
    torch.testing.assert_close(pred, out.dense(5) @ model.atoms)
    torch.testing.assert_close(out.norm_sq, y.square().sum(-1))
    torch.testing.assert_close(
        out.margin,
        rho[..., :2].square().amax(-1) - rho[..., 2:].square().amax(-1).clamp_min(lam**2),
    )
    torch.testing.assert_close(out.margin > 0, (out.winner < 2) & (out.coefficient != 0))
    refit = model.decode(out, refit=True)
    torch.testing.assert_close(
        refit, (out.dense(5).sign().abs() * (z @ model.atoms.T)) @ model.atoms
    )
    assert model.config.left == (length - 1) // 2


def test_scale_offset_polarity_and_zero_support() -> None:
    model, x = example()
    base = model(x)
    change = model(-3 * x + 4.0)
    torch.testing.assert_close(base.coefficient, -change.coefficient)
    torch.testing.assert_close(base.margin, change.margin)
    torch.testing.assert_close(
        model.decode(base, refit=True) * -3, model.decode(change, refit=True)
    )
    silent = model(torch.full_like(x, 5.0))
    assert not silent.coefficient.any()
    assert not silent.norm_sq.any()
    assert not (silent.margin > 0).any()
    assert not model(1.0e-6 * x).coefficient.any()


def test_reference_wins_identical_ties_and_inactive_at_threshold() -> None:
    w = torch.tensor([[-1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    model = WaveformSAE(ModelConfig(4, 4, 2), w.repeat(4, 1))
    code = model(w[:, None, :])
    assert code.winner.item() == 2 and code.margin.item() == 0
    # Exercise exact equality and the zero derivative of the inactive branch.
    rho = torch.tensor([[[[0.6], [0.2], [-0.6], [0.3]]]], dtype=w.dtype, requires_grad=True)
    one = torch.ones(1, 1, 1, dtype=w.dtype)
    code = model._compete(rho, one, one, one.bool())
    assert code.coefficient.item() == 0 and code.margin.item() == 0
    code.margin.sum().backward()
    assert rho.grad is not None and rho.grad[0, 0, 2, 0] == 0


def test_chunk_halos_and_gaps() -> None:
    model, x = example()
    x[0, 0, 16] = torch.nan
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[1, :, 22:25] = False
    code = model(x, mask)
    expected = (mask & x.isfinite()).unfold(-1, 8, 1).all(-1)
    torch.testing.assert_close(code.valid, expected)
    assert (code.margin[~expected] == -torch.inf).all()
    assert not code.coefficient[~expected].any()
    assert torch.isfinite(model.decode(code)).all()
    for n in (1, 9, 50):
        chunked = model.scan(x, n, mask)
        torch.testing.assert_close(code.margin, chunked.margin)
        torch.testing.assert_close(code.coefficient, chunked.coefficient)
        torch.testing.assert_close(code.winner, chunked.winner)
    assert code.valid.size(2) == x.shape[-1] - 7


def test_balancing_and_closed_form_loss() -> None:
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    weights = plan_weights(torch.tensor([1, 1, 2, 3, 3, 3]), labels)
    torch.testing.assert_close(weights, torch.tensor([0.75, 0.75, 1.5, 1.0, 1.0, 1.0]))
    model, x = example()
    out = model(x)
    mask = torch.ones_like(out.valid)
    mask[:, 0, :3] = False
    sign = torch.tensor([1.0, -1.0, 1.0], dtype=x.dtype)
    cfg = LossConfig()
    terms = waveform_loss(out, model.atoms, mask, sign, cfg, weights=weights[:3], ramp=0.4)
    patches = x.unfold(-1, 8, 1)
    y = F.normalize(patches - patches.mean(-1, keepdim=True), dim=-1)
    errors = (
        0.5 * (model.decode(out) - y).square().sum(-1)
        + model.config.threshold * out.coefficient.abs()
    )
    shape = ((errors * mask).sum((1, 2)) / mask.sum((1, 2)) * weights[:3]).mean()
    bag = (
        cfg.temperature
        * F.softplus((cfg.margin - sign * terms.scores) / cfg.temperature)
        * weights[:3]
    ).mean()
    torch.testing.assert_close(terms.shape, shape)
    torch.testing.assert_close(terms.bag, bag)
    torch.testing.assert_close(
        terms.total, shape + 0.4 * cfg.beta * bag + cfg.gamma * terms.diversity
    )
    mask[0] = False
    with pytest.raises(ValueError, match="no valid"):
        bag_scores(out, mask)


def test_directional_gradient_and_projection() -> None:
    model, x = example()
    signs = torch.tensor([1.0, -1.0, 1.0])
    direction = torch.arange(40, dtype=x.dtype).sin().view(5, 8)

    def objective() -> Tensor:
        code = model(x)
        return waveform_loss(
            code, model.atoms, code.valid, signs, LossConfig(diversity_limit=0.4)
        ).total

    model.project_()
    objective().backward()
    assert model.atoms.grad is not None
    analytical = (direction * model.atoms.grad).sum()
    step = 1e-6
    with torch.no_grad():
        initial = model.atoms.clone()
        model.atoms.copy_(initial + step * direction)
        plus = objective()
        model.atoms.copy_(initial - step * direction)
        minus = objective()
        model.project_()
    torch.testing.assert_close(analytical, (plus - minus) / (2 * step), atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(model.atoms.norm(dim=1), torch.ones(5, dtype=x.dtype))
    assert model.atoms.mean(1).abs().max() < 1e-12


def test_shifted_sign_reversal_costs_diversity() -> None:
    w = F.normalize(torch.tensor([[0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]]), dim=-1)
    loss = shifted_diversity(torch.cat([w, -w.roll(1, -1)]), 0.90)
    assert loss.item() == pytest.approx(0.01, abs=1e-6)


def test_foreground_gradient_before_activation() -> None:
    model, _ = example()
    # A weak positive must receive an incentive even when every patch abstains.
    rho = torch.tensor([0.25, 0.12, 0.20, 0.11, 0.19], dtype=torch.float64).view(1, 1, 5, 1)
    rho.requires_grad_()
    one = torch.ones(1, 1, 1, dtype=rho.dtype)
    code = model._compete(rho, one, one, one.bool())
    assert code.coefficient.item() == 0 and code.margin.item() < 0
    loss = waveform_loss(code, model.atoms, code.valid, torch.ones(1))
    loss.total.backward()
    assert rho.grad is not None and rho.grad[0, 0, 0, 0] < 0
    assert rho.grad[0, 0, 2, 0] == 0


def test_invalid_rows_and_bags_are_rejected() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        ModelConfig(foreground=32)
    with pytest.raises(ValueError, match="constant"):
        WaveformSAE(ModelConfig(), torch.ones(32, 64))
    model, x = example()
    with pytest.raises(ValueError, match="boolean sample"):
        model(x, x)
    out = model(x)
    with pytest.raises(ValueError, match="sign"):
        waveform_loss(out, model.atoms, out.valid, torch.zeros(3))
