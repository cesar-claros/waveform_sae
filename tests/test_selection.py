"""Grouped ranking, joint calibration, stream isolation and oracle controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from waveform_sae.benchmark import _oracles
from waveform_sae.evaluation import evaluate
from waveform_sae.model import ModelConfig, WaveformSAE
from waveform_sae.recovery import Occurrence, Peak, group, recovery
from waveform_sae.selection import AtomLevels, DetectionConfig, calibrate, channel_sum
from waveform_sae.synthetic import calibration, nuisance_windows, simulate, templates

CFG = DetectionConfig(reference_windows=4, calibration_windows=24)


def _group(*scores: float, atom: int = 0, time: int = 10) -> Occurrence:
    return group([Peak(atom, time, channel, score, 0.2) for channel, score in enumerate(scores)])[
        0
    ]


def test_channel_cap_uses_strongest_distinct_channels() -> None:
    peaks = [Peak(0, 10, c, v, -0.2) for c, v in enumerate([0.2, 0.3, 0.1, 0.35])]
    peaks.append(Peak(0, 12, 3, 0.34, 0.2))
    grouped = group(peaks)[0]
    assert channel_sum(grouped, 3) == pytest.approx(0.85)
    shuffled = replace(grouped, members=tuple(reversed(grouped.members)))
    assert channel_sum(shuffled, 3) == channel_sum(grouped, 3)
    assert channel_sum(grouped, 2) == pytest.approx(0.65)
    assert channel_sum(_group(0.51), 3) == 0.51
    assert channel_sum(grouped, 3) > 0.51 > grouped.anchor.score


def test_joint_detection_focal_multichannel_ties_and_abstention() -> None:
    null = [_group(0.4, 0.2), _group(0.5, 0.4, atom=1)]
    detector = calibrate([null] * 4, [null] * 24, 2, CFG)
    assert detector.cutoff == 1
    assert detector.thresholds[0].focal == 0.4
    assert detector.thresholds[1].multichannel == 0.9
    assert detector.calibration_detections == 0
    assert detector.select(null) == []  # Ties fail strict acceptance.
    assert detector.select([]) == []
    focal, multi, both = _group(0.45), _group(0.34, 0.33), _group(0.5, 0.4)
    assert detector.paths(focal) == (True, False)
    assert detector.paths(_group(0.45, 0.01)) == (True, False)
    assert detector.paths(multi) == (False, True)
    assert detector.paths(both) == (True, True)
    assert detector.select([multi, focal, both]) == [both, focal, multi]
    assert detector.select([_group(0.45, atom=1)]) == []


def test_joint_order_statistic_uses_max_across_paths_atoms_and_empty_windows() -> None:
    reference = [[_group(0.25, 0.25), _group(0.5, atom=1)]] * 4
    windows: list[list[Occurrence]] = [[] for _ in range(22)]
    windows.extend([[_group(0.5, atom=1)], [_group(0.4, 0.4)]])
    detector = calibrate(reference, windows, 2, CFG)
    assert CFG.order == 23
    assert detector.window_cutoff == 1
    assert detector.count_cutoff == 0
    assert detector.calibration_positive_windows == 1
    assert detector.calibration_detections == 1  # Both branches, one occurrence.
    assert detector.thresholds[1].multichannel is None


def test_many_false_events_in_one_window_obey_the_count_constraint() -> None:
    burst = [_group(score, time=i * 40) for i, score in enumerate([0.6, 0.5, 0.4, 0.4, 0.3])]
    windows = [[_group(0.1)]] * 23 + [burst]
    detector = calibrate([[_group(0.2)]] * 4, windows, 1, CFG)
    assert detector.window_cutoff == 0.5
    assert detector.count_cutoff == 2
    assert detector.select(burst) == burst[:2]
    assert detector.calibration_detections == 2
    assert detector.calibration_positive_windows == 1


def test_no_reference_evidence_disables_only_unsupported_paths() -> None:
    detector = calibrate([[_group(0.4)]] * 4, [[_group(0.3)]] * 24, 2, CFG)
    assert detector.scales[1] == AtomLevels(None, None)
    assert detector.select([_group(0.6, atom=1), _group(0.22, 0.2)]) == []
    assert detector.paths(_group(0.42)) == (True, False)
    assert calibrate([[]] * 4, [[]] * 24, 1, CFG).select([_group(0.5)]) == []


def test_invalid_config_and_incomplete_streams_raise() -> None:
    with pytest.raises(ValueError, match="Too few"):
        replace(CFG, calibration_windows=10)
    with pytest.raises(ValueError, match="strictly"):
        replace(CFG, false_positives_per_minute=0.0)
    with pytest.raises(ValueError, match="strictly"):
        replace(CFG, reference_quantile=1)
    with pytest.raises(ValueError, match="channel cap"):
        replace(CFG, top_channels=1)
    with pytest.raises(ValueError):
        calibrate([[]] * 3, [[]] * 24, 1, CFG)
    with pytest.raises(ValueError):
        calibrate([[]] * 4, [[]] * 25, 1, CFG)
    with pytest.raises(ValueError, match="outside"):
        calibrate([[]] * 4, [[_group(0.3, atom=2)]] * 24, 1, CFG)


def test_detector_streams_are_reproducible_and_independent_of_train_and_test() -> None:
    windows = nuisance_windows(7, 6, "reference")
    calibration_windows = nuisance_windows(7, 6, "calibration")
    assert windows.shape == (6, 22, 1250)
    assert torch.equal(windows, nuisance_windows(7, 7, "reference")[:6])
    assert torch.equal(calibration_windows, nuisance_windows(7, 6, "calibration"))
    assert not torch.equal(windows, nuisance_windows(8, 6, "reference"))
    waves, _ = templates(64)
    streams = [windows, calibration_windows]
    for split in ("train", "test"):
        dataset = simulate(
            waves,
            calibration(waves, 7),
            seed=7,
            split=split,
            patients=1,
            repeats=1,
            condition="base",
        )
        streams.append(dataset.null.signal)
    assert len({bag.numpy().tobytes() for stream in streams for bag in stream}) == 24


def test_held_out_labels_and_marks_cannot_change_detections() -> None:
    waves, decoys = templates(64)
    test = simulate(
        waves, calibration(waves, 2), seed=2, split="test", patients=1, repeats=1, condition="base"
    )
    redacted = replace(
        test,
        truth=[[] for _ in test.truth],
        data=replace(test.data, channels=~test.data.channels, stratum=test.data.stratum.flip(0)),
    )
    model = WaveformSAE(
        ModelConfig(64, 8, 4), torch.tensor(np.concatenate((waves, decoys)), dtype=torch.float32)
    )
    matches = recovery(waves, decoys, waves)
    null = [_group(0.3, 0.2, atom=i) for i in range(4)]
    detector = calibrate([null] * 4, [null] * 24, 4, CFG)
    original, metrics = evaluate(model, test, matches, detector, 3, {})
    blinded, _ = evaluate(model, redacted, matches, detector, 3, {})
    assert metrics["calibrated_proposed"]
    assert original["detections"] == blinded["detections"]


@pytest.mark.parametrize("condition", ["base", "long_mismatch"])
def test_strict_oracle_keeps_the_same_reference_bank(condition: str) -> None:
    cfg = ModelConfig(length=64, atoms=12, foreground=8)
    waves, _ = templates(64 if condition == "base" else 125)
    start = torch.randn(12, 64, generator=torch.Generator().manual_seed(4))
    full, strict = _oracles(cfg, start, waves, condition).values()
    assert full.config.foreground == 8 and strict.config.foreground == 4
    assert strict.config.atoms == 8
    torch.testing.assert_close(strict.atoms[:4], full.atoms[:4])
    torch.testing.assert_close(strict.atoms[4:], full.atoms[8:])
