"""Independent timing, assignment and channel checks."""

import numpy as np
import pytest
import torch

from waveform_sae import ModelConfig, WaveformSAE
from waveform_sae.recovery import (
    Match,
    Occurrence,
    Peak,
    detect,
    group,
    match_events,
    recovery,
    retrieval,
)
from waveform_sae.synthetic import Event, templates


def event(t: int, channels: tuple[int, ...] = (1,)) -> Event:
    """Make one exact label without a generator."""
    return Event(
        0, t, channels, (1.0,) * len(channels), (0,) * len(channels), 1.0, (1.0,) * len(channels)
    )


def proposal(time: int, atom: int = 0) -> Occurrence:
    """Make one isolated, single-channel prediction."""
    peak = Peak(atom, time, 1, 0.8, 0.4)
    return Occurrence(peak, (peak,))


def test_assignment_sign_lag_and_limited_capacity() -> None:
    v = np.zeros((2, 16))
    v[0, 4:6] = [1.0, -1.0]
    v[1, 7:10] = [1.0, -2.0, 1.0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    w = np.stack([v[1], -np.roll(v[0], 3)])
    chosen = recovery(v, np.flip(v, axis=0).copy(), w)
    assert [m.atom for m in chosen] == [1, 0]
    m = chosen[0]
    assert m.similarity == pytest.approx(1) and m.polarity == -1 and m.lag == -3
    assert match_events([event(100)], [proposal(97, 1)], chosen, 0) == [(0, 0, 0)]
    partial = recovery(v, v, w[:1])
    assert sum(m.atom == -1 for m in partial) == 1
    # Never count a perfect fit by re-normalizing only the overlapping samples.
    cut = np.roll(v[0], -5)[None, :]
    assert recovery(v[:1], v, cut)[0].similarity < 0.99


def test_anchor_grouping_no_transitive_chains() -> None:
    peaks = [
        Peak(0, 20, 1, 0.9, 0.2),
        Peak(0, 24, 2, 0.8, 0.3),
        Peak(0, 28, 3, 0.7, -0.2),
        Peak(0, 21, 1, 0.4, 0.1),
        Peak(1, 20, 4, 0.65, 0.16),
    ]
    hits = group(peaks, radius=5, separation=6)
    assert [(h.anchor.time, h.channels) for h in hits] == [(20, {1, 2}), (28, {3}), (20, {4})]
    assert len(group(peaks)) == 2


def test_one_to_one_timing_and_support() -> None:
    mapping = [Match(0, 0, 1.0, 0, 1, 0.0)]
    truth = [event(100, (1, 2)), event(116)]
    detections = [proposal(108), proposal(89), proposal(108, 1)]
    # A greedy first match at 108 for the first event would lose the second event.
    assert match_events(truth, detections, mapping) == [(0, 1, 11), (1, 0, 8)]
    stats = retrieval([truth, []], [detections, [proposal(1)]], mapping)
    assert stats["hits"] == 2 and stats["extra"] == 2 and stats["nuisance_proposals"] == 1
    assert stats["support_jaccard"] == 0.75 and stats["both_recovered"] == 1
    assert stats["median_abs_error_samples"] == 9.5
    none = retrieval([truth], [[]], mapping)
    assert none["precision"] is None and none["recall"] == 0 and none["missed"] == 2


def test_oracle_end_to_end_with_signed_field_and_silence() -> None:
    waves, _ = templates(64)
    # A lone bipolar transient at two known centers. Only exact maxima should fire.
    model = WaveformSAE(ModelConfig(64, 4, 1, threshold=0.9999), torch.from_numpy(waves))
    signal = torch.zeros(2, 3, 440, dtype=torch.float64)
    for t in (111, 301):
        start = t - model.config.left
        signal[0, 1, start : start + 64] = model.atoms[0].detach() * 8
        signal[0, 2, start : start + 64] = -model.atoms[0].detach() * 6
    found = detect(model.scan(signal, 57), model.config.left)
    assert sorted(p.anchor.time for p in found[0]) == [111, 301]
    assert all(p.channels == {1, 2} for p in found[0])
    assert found[1] == []
