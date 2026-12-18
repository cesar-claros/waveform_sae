"""Check case matching, differentiable pooling, controls and the separated reference fit."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from waveform_sae import LossConfig, ModelConfig, WaveformSAE, waveform_loss
from waveform_sae.benchmark import Experiment, run
from waveform_sae.contrast import (
    ContrastConfig,
    draw_pairs,
    fit_paired,
    paired_terms,
    pool_evidence,
    pretrain_reference,
    ranking_loss,
)
from waveform_sae.diagnostics import training_diagnostics
from waveform_sae.losses import bag_scores
from waveform_sae.synthetic import MARK_START, RATE, Simulation, calibration, simulate, templates
from waveform_sae.train import FitConfig, initialize

ROOT = Path(__file__).resolve().parents[1]
CFG = ContrastConfig()


@pytest.fixture()
def train() -> Simulation:
    waves, _ = templates(64)
    return simulate(
        waves,
        calibration(waves, 9),
        seed=9,
        split="train",
        patients=4,
        repeats=1,
        condition="base",
    )


def test_pairing_is_balanced_deterministic_and_uses_marks_only(train: Simulation) -> None:
    a = draw_pairs(train.data, 9, 1, CFG)
    b = draw_pairs(train.null, 9, 1, CFG)
    assert a.indices.equal(b.indices) and a.selected.equal(b.selected)
    assert not draw_pairs(train.data, 9, 2, CFG).selected.equal(a.selected)
    i, j = a.indices.T
    assert sorted(a.indices.flatten().tolist()) == list(range(24))
    assert (train.data.stratum[i] < 3).all() and (train.data.stratum[j] >= 3).all()
    assert train.data.patient[i].equal(train.data.patient[j])
    assert not (a.selected & ~train.data.channels[a.indices]).any()
    h = a.selected.sum(2)
    assert h[:, 0].equal(h[:, 1]) and torch.all((h >= 1) & (h <= 3))
    bad = replace(train.data, channels=torch.zeros_like(train.data.channels))
    with pytest.raises(ValueError, match="no channels"):
        draw_pairs(bad, 9, 1, CFG)


def test_pair_slope_symmetry_translation_and_saturation() -> None:
    scores = torch.tensor([[0.3, 0.3]], dtype=torch.float64, requires_grad=True)
    loss = LossConfig()
    penalty = ranking_loss(scores, loss)
    penalty.backward()
    assert scores.grad is not None
    assert scores.grad[0, 0].item() == pytest.approx(-0.84113, abs=1e-5)
    assert scores.grad.sum() == 0
    torch.testing.assert_close(penalty, ranking_loss(scores + 1, loss))
    with pytest.raises(ValueError):
        ranking_loss(scores.T, loss)


def test_normalized_pooling_and_responsibilities() -> None:
    # Packed bags have one and two channels. The padded row must never win.
    u = -torch.rand((3, 2, 6), generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    u.requires_grad_()
    counts = torch.tensor([1, 2])
    for variant in ("B", "C", "D", "E"):
        scores, mass = pool_evidence(u, counts, variant, 0.1)
        grad = torch.autograd.grad(scores.sum(), u)[0]
        for j, part in enumerate((u[:1], u[1:])):
            candidates = part.mean(0) if variant in ("D", "E") else part
            expected = (
                candidates.max() if variant == "B" else 0.1 * (candidates / 0.1).exp().mean().log()
            )
            torch.testing.assert_close(scores[j], expected)
            g = grad[:1] if j == 0 else grad[1:]
            torch.testing.assert_close(mass[j], g.sum((0, 1)))
        torch.testing.assert_close(mass.sum(1), torch.ones_like(scores))
        moved, weights = pool_evidence(u.roll(2, -1), counts, variant, 0.1)
        torch.testing.assert_close(moved, scores)
        torch.testing.assert_close(weights, mass.roll(2, -1))


def test_synchrony_needs_same_atom_at_same_time() -> None:
    single = torch.tensor([[[0.5, 0.0], [0.0, 0.0]]])
    counts = torch.tensor([2])
    aligned = single.repeat(2, 1, 1)
    for dim in (1, 2):
        different = torch.cat([single, single.flip(dim)])
        c1 = pool_evidence(aligned, counts, "C", 0.03)[0]
        c2 = pool_evidence(different, counts, "C", 0.03)[0]
        torch.testing.assert_close(c1, c2)
        d1 = pool_evidence(aligned, counts, "D", 0.03)[0]
        d2 = pool_evidence(different, counts, "D", 0.03)[0]
        assert d1.item() > d2.item() + 0.2


def test_hard_score_preserves_baseline_and_patch_loss() -> None:
    gen = torch.Generator().manual_seed(8)
    model = WaveformSAE(
        ModelConfig(8, 6, 3), torch.randn(6, 8, generator=gen, dtype=torch.float64)
    )
    x = torch.randn(4, 3, 37, generator=gen, dtype=torch.float64)
    marked = torch.ones(4, 3, dtype=torch.bool)
    marked[0, 2] = False
    selected = marked.clone()
    selected[:2, 1:] = False
    code = model(x)
    orig = waveform_loss(
        code, model.atoms, marked[:, :, None].expand_as(code.valid), torch.tensor([1, -1, 1, -1])
    )
    patch, scores, _ = paired_terms(model, x, marked, selected, "B", CFG)
    torch.testing.assert_close(orig.shape, patch)
    torch.testing.assert_close(
        scores, bag_scores(code, selected[:, :, None].expand_as(code.valid))
    )
    for variant in ("C", "D", "E"):
        _, pos, _ = paired_terms(model, x, marked, selected, variant, CFG)
        _, neg, _ = paired_terms(model, -x, marked, selected, variant, CFG)
        torch.testing.assert_close(pos, neg)
    x[0, 0, 5] = torch.nan
    with pytest.raises(ValueError, match="complete windows"):
        paired_terms(model, x, marked, selected, "C", CFG)


def test_reference_uses_only_negatives_and_is_frozen_during_e(train: Simulation) -> None:
    cfg = ModelConfig(64, 8, 4)
    init, _ = initialize(train.null, cfg, 9)
    a, b = WaveformSAE(cfg, init), WaveformSAE(cfg, init)
    fit = FitConfig(epochs=2, batch_size=8)
    start = a.atoms.detach().clone()
    pretrain_reference(a, train.data, fit, 9)
    pretrain_reference(b, train.null, fit, 9)
    assert torch.equal(a.atoms, b.atoms)
    assert a.atoms[:4].equal(start[:4]) and not a.atoms[4:].equal(start[4:])
    fit_paired(a, train.data, fit, LossConfig(), 9, "E", CFG)
    assert a.atoms[4:].equal(b.atoms[4:]) and not a.atoms[:4].equal(start[:4])
    state = a.atoms.detach().clone()
    stats = training_diagnostics(a, train.data, train.truth, "E", CFG, LossConfig(), 8, 9)
    assert 0 <= stats["mass_near_event"] <= 1
    assert a.atoms.equal(state)


def test_signed_probe_has_edges_and_preserves_background(train: Simulation) -> None:
    waves, _ = templates(64)
    cov = calibration(waves, 9)

    def make(split: str, probe: bool) -> Simulation:
        return simulate(
            waves,
            cov,
            seed=9,
            split=split,
            patients=4,
            repeats=1,
            condition="base",
            placement_probe=probe,
        )

    base, probe = make("test", False), make("test", True)
    assert probe.null.signal.equal(base.null.signal)
    assert probe.truth[0][0].time == MARK_START
    assert probe.truth[1][1].time == MARK_START + RATE - 1
    assert any(v < 0 for row in probe.truth for event in row for v in event.gains)
    with pytest.raises(ValueError, match="test split"):
        make("train", True)


def test_comparison_end_to_end(tmp_path: Path) -> None:
    smoke = ROOT / "configs/contrast_smoke.toml"
    pilot = Experiment.read(ROOT / "configs/contrast_pilot.toml")
    assert set(pilot.study.seeds).isdisjoint({0, 11, 12, 13})
    mini = tmp_path / "mini.toml"
    mini.write_text(
        smoke.read_text()
        .replace("epochs = 2", "epochs = 1")
        .replace("reference_windows = 48", "reference_windows = 4")
        .replace("calibration_windows = 96", "calibration_windows = 12")
    )
    out = tmp_path / "results"
    run(mini, out, torch.device("cpu"))
    cell = out / "base/seed-0"
    arms = json.loads((cell / "report.json").read_text())["arms"]
    diagnostics = json.loads((cell / "diagnostics.json").read_text())
    assert len(arms) == 12 and len(diagnostics) == 20
    for name in ("learned", "B", "C", "D", "E"):
        control = "null" if name == "learned" else name + "_null"
        assert arms[name]["control"] == control
        for bank in ("foreground", "all"):
            for actual, ref in zip(
                arms[name][bank]["matches"], arms[control][bank]["matches"], strict=True
            ):
                assert actual["null"] == ref["similarity"]
        assert "signed_placement" in arms[name]["support_probes"]
    with np.load(cell / "dictionaries.npz") as d:
        np.testing.assert_array_equal(d["E"][4:], d["E_null"][4:])
    assert "Matched objective comparisons" in (out / "summary.md").read_text()
