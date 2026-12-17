"""Check split isolation, null pairing, generator geometry and output provenance."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from waveform_sae.benchmark import Experiment, run
from waveform_sae.synthetic import (
    CONDITIONS,
    RATE,
    STRATA,
    Simulation,
    calibration,
    simulate,
    templates,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("length", [64, 125, 160])
def test_wave_geometry(length: int) -> None:
    truth, decoys = templates(length)
    for rows in (truth, decoys):
        assert rows.shape == (4, length)
        np.testing.assert_allclose(rows.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1)
        np.testing.assert_allclose(rows[:, [0, -1]], 0, atol=1e-12)
    assert (np.abs(truth @ decoys.T) < 0.999).all()


def test_independent_splits_and_exact_null() -> None:
    waves, _ = templates(64)
    cov = calibration(waves, 0)

    def make(split: str) -> Simulation:
        return simulate(waves, cov, seed=1, split=split, patients=4, repeats=1, condition="base")

    train, test = make("train"), make("test")
    torch.testing.assert_close(train.data.signal, make("train").data.signal)
    assert set(train.data.patient.tolist()).isdisjoint(test.data.patient.tolist())
    assert not torch.equal(train.data.signal, test.data.signal)
    assert train.data.crop(64).shape == (4 * len(STRATA), 22, RATE + 63)
    assert train.data.channels.equal(train.null.channels)
    assert train.data.stratum.equal(train.null.stratum)
    for i, events in enumerate(train.truth):
        expected = np.zeros((22, 1250))
        for e in events:
            for c, g, d in zip(e.channels, e.gains, e.delays, strict=True):
                start = e.time - 31 + d
                expected[c, start : start + 64] += g * waves[e.family]
        np.testing.assert_allclose(
            (train.data.signal[i] - train.null.signal[i]).numpy(), expected, atol=4e-6, rtol=2e-6
        )
        if not events:
            assert torch.equal(train.data.signal[i], train.null.signal[i])
        else:
            assert train.data.channels[i].sum() < len(events[0].channels)


def test_stress_factors_and_configs() -> None:
    configs = [Experiment.read(f) for f in (ROOT / "configs").glob("*.toml")]
    assert {c for exp in configs for c in exp.study.conditions} == set(CONDITIONS)
    smoke = Experiment.read(ROOT / "configs/smoke.toml")
    pilot = Experiment.read(ROOT / "configs/pilot.toml")
    assert set(smoke.study.seeds).isdisjoint(pilot.study.seeds)
    waves, _ = templates(64)
    cov = calibration(waves, 0)
    baseline = simulate(waves, cov, seed=1, split="test", patients=1, repeats=1, condition="base")
    for case in CONDITIONS:
        if case == "long_mismatch":
            continue
        data = simulate(waves, cov, seed=1, split="test", patients=1, repeats=1, condition=case)
        targets = data.truth[0]
        # Changing target topography must not change any of the nuisance bags.
        assert torch.equal(data.data.signal[3:], baseline.data.signal[3:])
        assert torch.equal(data.data.channels[3:], baseline.data.channels[3:])
        if case == "weak":
            original = baseline.data.signal - baseline.null.signal
            torch.testing.assert_close(
                data.data.signal - data.null.signal, 0.5 * original, atol=5e-6, rtol=2e-6
            )
        if case.startswith("support"):
            assert len(targets[0].channels) == int(case[7:])
        if case.startswith("delay"):
            assert max(targets[0].delays) == int(case[5:])
        if case == "simultaneous":
            assert set(targets[0].channels).isdisjoint(targets[1].channels)
            assert targets[0].time == targets[1].time
        if case == "close":
            assert targets[1].time - targets[0].time == 32
        assert all(torch.isfinite(x).all() for x in (data.data.signal, data.null.signal))


def test_tiny_run_outputs_and_overwrite_protection(tmp_path: Path) -> None:
    config = ROOT / "configs" / "smoke.toml"
    out = tmp_path / "check"
    run(config, out, torch.device("cpu"))
    cell = out / "base" / "seed-0"
    report = json.loads((cell / "report.json").read_text())
    assert len(json.loads((out / "summary.json").read_text())) == 4
    assert "| base | 1 |" in (out / "summary.md").read_text()
    assert report["arms"]["oracle"]["foreground"]["mean"] == pytest.approx(1, abs=1e-5)
    assert report["arms"]["null"]["foreground"]["fraction_recovered"] == 0
    result = report["arms"]["learned"]["retrieval"]
    assert result["planted"] == 28
    assert result["top1_proposed"] <= 24 and result["top3_proposed"] <= 72
    assert result["top1_hits"] <= result["top3_hits"] <= result["hits"]
    assert result["top1_hits"] <= 12  # only 12 of the 24 bags contain targets
    hashes = report["input_sha256"]
    assert (
        len(
            {
                hashes[k]
                for k in (
                    "train_null",
                    "test",
                    "detector_reference",
                    "detector_calibration",
                    "support1",
                    "support2",
                )
            }
        )
        == 6
    )
    for arm in report["arms"].values():
        ranked = arm["retrieval"]
        assert ranked["top3_proposed"] == ranked["sum_top3_proposed"]
        assert ranked["sum_top1_hits"] <= ranked["sum_top3_hits"] <= ranked["hits"]
        detector = arm["detector"]
        assert len(detector["thresholds"]) == arm["foreground_atoms"]
        assert (
            detector["calibration_fp_per_minute"]
            <= detector["config"]["false_positives_per_minute"]
        )
        selected = arm["calibrated"]
        assert selected["proposed"] == sum(map(len, arm["detections"]))
        assert selected["hits"] == sum(v["hits"] for v in arm["by_family"].values())
        assert selected["fp_per_minute"] == selected["extra"] / 2
        assert selected["nuisance_fp_per_minute"] == selected["nuisance_proposals"]
        assert set(arm["support_probes"]) == {"support1", "support2"}
        for view in (arm, *arm["support_probes"].values()):
            metrics = view.get("calibrated", view)
            for field in ("hits", "extra"):
                assert sum(path[field] for path in view["by_path"].values()) == metrics[field]
        assert all(e["focal"] or e["multichannel"] for bag in arm["detections"] for e in bag)
        curve = arm["precision_recall"]
        assert [p["hits"] for p in curve] == sorted((p["hits"] for p in curve), reverse=True)
        fixed = next(p for p in curve if p["factor"] == 1.0)
        for key in ("precision", "recall", "proposed", "hits", "fp_per_minute"):
            assert fixed[key] == selected[key]
    with np.load(cell / "dictionaries.npz") as saved:
        assert not np.array_equal(saved["frozen"], saved["learned"])
        np.testing.assert_allclose(np.linalg.norm(saved["learned"], axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(saved["learned"].mean(axis=1), 0, atol=1e-6)
    with pytest.raises(FileExistsError):
        run(config, out, torch.device("cpu"))
