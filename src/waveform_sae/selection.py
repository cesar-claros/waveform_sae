"""Rank grouped waveform occurrences and fit a detector using target-free windows only."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from .recovery import Occurrence
from .synthetic import CHANNELS, RATE, SAMPLES

WINDOW_MINUTES = SAMPLES / (60 * RATE)


@dataclass(frozen=True)
class DetectionConfig:
    """Window counts, channel cap and joint false-positive budget for one dictionary."""

    top_channels: int = 3
    reference_windows: int = 48
    calibration_windows: int = 96
    reference_quantile: float = 0.90
    false_positives_per_minute: float = 1.0

    def __post_init__(self) -> None:
        counts = (self.top_channels, self.reference_windows, self.calibration_windows)
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("Use positive integer channel and window counts")
        if not 2 <= self.top_channels <= CHANNELS:
            raise ValueError("The channel cap must be between two and the channel count")
        if not 0 < self.reference_quantile < 1 or not 0 < self.alpha < 1:
            raise ValueError("Use a quantile and a per-window error budget strictly in (0,1)")
        if self.order > self.calibration_windows:
            raise ValueError("Too few calibration windows for a finite cutoff at this budget")

    @property
    def alpha(self) -> float:
        """Target probability of any false detection in a five-second null window."""
        return self.false_positives_per_minute * WINDOW_MINUTES

    @property
    def order(self) -> int:
        """One-based upper order statistic with the finite-sample correction."""
        return ceil((self.calibration_windows + 1) * (1 - self.alpha))


def channel_sum(group: Occurrence, top_channels: int) -> float:
    """Sum up to q strongest distinct-channel margins, retaining singleton candidates."""
    if top_channels < 1:
        raise ValueError("The channel cap must be positive")
    # group() keeps one peak per channel. Do not depend on member ordering.
    return sum(sorted((peak.score for peak in group.members), reverse=True)[:top_channels])


@dataclass(frozen=True)
class AtomLevels:
    """Per-atom scores for both paths. None disables a path without a positive scale."""

    focal: float | None
    multichannel: float | None


def _scores(group: Occurrence, q: int) -> tuple[float, float]:
    # A strong focal peak remains eligible even with weak coincident neighbours.
    return group.anchor.score, channel_sum(group, q) if len(group.members) >= 2 else 0.0


def _normalized(group: Occurrence, scales: tuple[AtomLevels, ...], q: int) -> tuple[float, float]:
    if not 0 <= group.anchor.atom < len(scales):
        raise ValueError("Candidate atom outside the calibrated foreground bank")
    levels = scales[group.anchor.atom]
    focal, multi = _scores(group, q)
    return (
        focal / levels.focal if levels.focal is not None else 0.0,
        multi / levels.multichannel if levels.multichannel is not None else 0.0,
    )


@dataclass(frozen=True)
class Detector:
    """Frozen two-path detector. Thresholds apply only to the dictionary used to fit it."""

    config: DetectionConfig
    scales: tuple[AtomLevels, ...]
    window_cutoff: float
    count_cutoff: float
    calibration_detections: int
    calibration_positive_windows: int

    @property
    def cutoff(self) -> float:
        """Joint cutoff in units of the reference scores."""
        return max(self.window_cutoff, self.count_cutoff)

    @property
    def thresholds(self) -> tuple[AtomLevels, ...]:
        """Return the equivalent acceptance thresholds in raw channel-margin units."""
        return tuple(
            AtomLevels(
                None if level.focal is None else level.focal * self.cutoff,
                None if level.multichannel is None else level.multichannel * self.cutoff,
            )
            for level in self.scales
        )

    def score(self, group: Occurrence) -> float:
        """Return the larger normalized score. Both paths share one decision per group."""
        return max(_normalized(group, self.scales, self.config.top_channels))

    def paths(self, group: Occurrence) -> tuple[bool, bool]:
        """Identify which of the focal and multichannel rules accepted the group."""
        focal, multi = _normalized(group, self.scales, self.config.top_channels)
        return focal > self.cutoff, multi > self.cutoff

    def select(self, groups: list[Occurrence]) -> list[Occurrence]:
        """Return zero or more detections in descending joint score, rejecting cutoff ties."""
        scored = ((self.score(g), g) for g in groups)
        accepted = [(score, g) for score, g in scored if score > self.cutoff]
        return [g for _, g in sorted(accepted, key=lambda x: -x[0])]


def _reference(
    windows: Iterable[list[Occurrence]], foreground: int, config: DetectionConfig
) -> tuple[AtomLevels, ...]:
    maxima = np.zeros((config.reference_windows, foreground, 2))
    for window, rows in zip(windows, maxima, strict=True):
        for group in window:
            k = group.anchor.atom
            if not 0 <= k < foreground:
                raise ValueError("Reference atom outside the foreground bank")
            rows[k] = np.maximum(rows[k], _scores(group, config.top_channels))
    # Missing groups contribute zero. A zero scale cannot support a calibrated ratio.
    levels = np.quantile(maxima, config.reference_quantile, axis=0, method="higher")
    return tuple(AtomLevels(float(f) or None, float(m) or None) for f, m in levels)


def calibrate(
    reference: Iterable[list[Occurrence]],
    calibration: Iterable[list[Occurrence]],
    foreground: int,
    config: DetectionConfig,
) -> Detector:
    """Fit scales, then a joint cutoff from two independent streams of grouped negatives.

    Each stream must contain the configured number of complete five-second windows,
    including empty windows. A maximum controls the chance of any alarm across atoms
    and paths. An additional count constraint limits repeated alarms within a window.
    """
    if foreground < 1:
        raise ValueError("Calibration requires at least one foreground atom")
    scales = _reference(reference, foreground, config)
    maxima = np.zeros(config.calibration_windows)
    scores: list[float] = []
    for i, window in zip(range(len(maxima)), calibration, strict=True):
        for group in window:
            score = max(_normalized(group, scales, config.top_channels))
            maxima[i] = max(maxima[i], score)
            scores.append(score)

    window_cutoff = float(np.sort(maxima)[config.order - 1])
    budget = floor(len(maxima) * config.alpha)
    # With strict acceptance, the (budget + 1)th largest value admits at most budget.
    pooled = np.asarray(scores, dtype=np.float64)
    count_cutoff = (
        float(np.partition(pooled, -budget - 1)[-budget - 1]) if len(pooled) > budget else 0.0
    )
    cutoff = max(window_cutoff, count_cutoff)
    return Detector(
        config,
        scales,
        window_cutoff,
        count_cutoff,
        int(np.count_nonzero(pooled > cutoff)),
        int(np.count_nonzero(maxima > cutoff)),
    )
