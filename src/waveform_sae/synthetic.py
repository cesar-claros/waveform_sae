"""Weak interval bags with paired target-free backgrounds and hidden event truth."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

RATE = 250
SAMPLES = 5 * RATE
CHANNELS = 22
MARK_START = 2 * RATE
SHARED = 0.30
MAX_DELAY = 16
FAMILIES = ("spike_wave", "damped", "biphasic", "burst")
STRATA = ("isolated", "bilateral", "lateralized", "ocular", "artifact", "background")
CONDITIONS = (
    "base",
    "polarity",
    "support1",
    "support2",
    "support4",
    "support8",
    "near_burst",
    "close",
    "simultaneous",
    "delay4",
    "delay8",
    "delay16",
    "jitter",
    "weak",
    "long_mismatch",
)
LEFT = np.array([0, 1, 2, 3, 8, 9, 10, 14, 15, 16, 17])
RIGHT = np.array([4, 5, 6, 7, 13, 12, 11, 18, 19, 20, 21])
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Bags:
    """Only these observations enter training. The middle second is weakly marked."""

    signal: Tensor
    channels: Tensor
    stratum: Tensor
    patient: Tensor

    def crop(self, length: int) -> Tensor:
        """Return full patches for exactly the 250 central placements."""
        left = MARK_START - (length - 1) // 2
        return self.signal[..., left : left + RATE + length - 1]


@dataclass(frozen=True)
class Event:
    """Hidden truth in sample coordinates, including the actual signed mixture."""

    family: int
    time: int
    channels: tuple[int, ...]
    gains: tuple[float, ...]
    delays: tuple[int, ...]
    filter_sd: float
    channel_rms: tuple[float, ...]


@dataclass(frozen=True)
class Simulation:
    """Null bags retain nuisance activity, partial marks, and the same nominal labels."""

    data: Bags
    null: Bags
    truth: list[list[Event]]


def templates(length: int) -> tuple[Array, Array]:
    """Four predeclared shapes and four unplanted decoys, generated without the model."""
    if length not in (64, 125, 160):
        raise ValueError("Synthetic lengths are 64, 125 and 160")
    short = length == 64
    support = 56 if short else 88
    t = np.arange(support) / RATE

    # Compact families have their own durations, not truncated long after-waves.
    def family(decoy: bool) -> Array:
        scale = 0.61 if short else 1.0
        u = t / scale
        onset, slow = (0.08, 0.21) if not decoy else (0.25, 0.11)
        width = 0.020 if decoy else 0.012
        wave = -np.exp(-0.5 * ((u - onset) / width) ** 2)
        wave += (0.8 if decoy else 0.6) * np.exp(-0.5 * ((u - slow) / 0.047) ** 2)
        freq = 14.0 if decoy else 10.0
        damped = np.sin(2 * np.pi * freq * u) * np.exp(-u / (0.07 if decoy else 0.10))
        phase = (u - (0.11 if decoy else 0.07)) / (0.12 if decoy else 0.20)
        biphasic = np.where((phase >= 0) & (phase <= 1), np.sin(2 * np.pi * phase), 0)
        hz, cycles = (4.5, 1.5) if decoy else (7.0, 2.0)
        burst = np.sin(2 * np.pi * hz * u) * np.sin(np.pi * np.minimum(hz * u / cycles, 1)) ** 2
        shapes = np.stack((wave, damped, biphasic, burst))
        padded = np.zeros((len(shapes), 1024))
        first = (1024 - support) // 2
        padded[:, first : first + support] = shapes
        frequencies = np.fft.rfftfreq(1024, 1 / RATE)
        keep = (frequencies >= 1) & (frequencies <= 30)
        start = (1024 - length) // 2
        out = np.fft.irfft(np.fft.rfft(padded) * keep)[:, start : start + length]
        taper = np.ones(length)
        edge = max(3, length // 12)
        taper[:edge] = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
        taper[-edge:] = taper[:edge][::-1]
        out = (out - (out * taper).sum(axis=1, keepdims=True) / taper.sum()) * taper
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    return family(False), family(True)


def _noise(rng: np.random.Generator, n: int) -> Array:
    """Independent unit-variance 1/f source draws in the study band."""
    freq = np.fft.rfftfreq(SAMPLES, 1 / RATE)
    gain = np.zeros_like(freq)
    band = (freq >= 1) & (freq <= 30)
    gain[band] = freq[band] ** -0.5
    spectrum = np.fft.rfft(rng.standard_normal((n, SAMPLES))) * gain
    return np.fft.irfft(spectrum) * np.sqrt(SAMPLES / (2 * np.sum(gain**2)))


def calibration(waves: Array, seed: int) -> Array:
    """Estimate noise response covariance at delays 0..16 from an independent stream."""
    rng = np.random.default_rng([seed, 719])
    noise = _noise(rng, 1024)
    windows = np.lib.stride_tricks.sliding_window_view(noise, waves.shape[1], axis=-1)
    response = windows[:, MARK_START : MARK_START + MAX_DELAY + 1] @ waves.T
    return np.stack([np.cov(r, rowvar=False) for r in response.transpose(2, 0, 1)])


def _field(patient: int, stratum: int, rng: np.random.Generator) -> NDArray[np.int64]:
    # Channel order is paired across interventions. The first side is patient-specific.
    first, second = (LEFT, RIGHT) if patient % 2 else (RIGHT, LEFT)
    a, b = rng.permutation(first), rng.permutation(second)
    if stratum == 1:
        return np.column_stack((a, b)).ravel()
    if stratum == 2:
        return np.concatenate((a, b))
    return rng.permutation(CHANNELS)


def _background(rng: np.random.Generator) -> tuple[Array, int]:
    sources = _noise(rng, CHANNELS + 1)
    signal = np.sqrt(1 - SHARED) * sources[1:] + np.sqrt(SHARED) * sources[:1]
    return signal, int(rng.integers(557, 693))


def _interference(
    signal: Array, role: int, center: int, support: NDArray[np.int64], rng: np.random.Generator
) -> None:
    if role == 3:
        signal[support] += 9 * np.exp(-0.5 * ((np.arange(SAMPLES) - center) / 34) ** 2)
    elif role == 4:
        signal[support, center - 45 : center + 45] += (
            10 * _noise(rng, len(support))[:, :90] * np.hanning(90)
        )


def nuisance_windows(seed: int, count: int, split: Literal["reference", "calibration"]) -> Tensor:
    """Draw independent five-second negatives with the same nuisance types as the test bags.

    Each split has its own RNG namespace. No target, label, weak mark or fitted dictionary
    enters this generator. The three nuisance types are equiprobable per window.
    """
    streams = {"reference": 303, "calibration": 404}
    if count < 1 or split not in streams:
        raise ValueError("Use a positive window count and a known detector split")
    signals = np.empty((count, CHANNELS, SAMPLES), np.float32)
    for i in range(count):
        rng = np.random.default_rng([seed, streams[split], i])
        role = int(rng.integers(3, len(STRATA)))
        signal, center = _background(rng)
        _interference(signal, role, center, _field(i, role, rng)[:6], rng)
        signals[i] = signal
    return torch.from_numpy(signals)


def _inject(signal: Array, wave: Array, event: Event) -> None:
    for c, gain, lag in zip(event.channels, event.gains, event.delays, strict=True):
        start = event.time - (len(wave) - 1) // 2 + lag
        if start < 0 or start + len(wave) > signal.shape[-1]:
            raise ValueError("Event outside generated signal")
        signal[c, start : start + len(wave)] += gain * wave


def _event(
    family: int,
    time: int,
    channels: NDArray[np.int64],
    signs: Array,
    *,
    covariance: Array,
    level: float,
    delay: int,
    length: int,
) -> Event:
    field = signs / np.linalg.norm(signs)
    delays = np.rint(np.linspace(0, delay, len(field))).astype(int)
    cov = covariance[family][np.ix_(delays, delays)]
    variance = (1 - SHARED) * np.dot(field**2, np.diag(cov)) + SHARED * (field @ cov @ field)
    sd = float(np.sqrt(variance))
    gains = level * sd * field
    return Event(
        family,
        time,
        tuple(channels.tolist()),
        tuple(gains.tolist()),
        tuple(delays.tolist()),
        sd,
        tuple((np.abs(gains) / np.sqrt(length)).tolist()),
    )


def simulate(
    waves: Array,
    covariance: Array,
    *,
    seed: int,
    split: str,
    patients: int,
    repeats: int,
    condition: str,
    level: float = 8.0,
    placement_probe: bool = False,
) -> Simulation:
    """Generate disjoint patient groups, paired nulls and target locations kept out of training."""
    if split not in ("train", "test") or condition not in CONDITIONS:
        raise ValueError("Invalid simulation split or condition")
    if placement_probe and (split != "test" or condition != "base"):
        raise ValueError("The signed placement probe is reserved for the base test split")
    if patients < 1 or repeats < 1 or not np.isfinite(level) or level <= 0:
        raise ValueError("Invalid group counts or signal level")
    n = patients * repeats * len(STRATA)
    shift = int(condition[5:]) if condition.startswith("delay") else 0
    target_width = int(condition[7:]) if condition.startswith("support") else 6
    length = waves.shape[1]
    data = np.empty((n, CHANNELS, SAMPLES), np.float32)
    null = np.empty_like(data)
    mask = np.zeros((n, CHANNELS), dtype=bool)
    ids = np.arange(n) // (repeats * len(STRATA))
    labels = np.arange(n) % len(STRATA)
    truth: list[list[Event]] = []
    for i in range(n):
        patient, role = int(ids[i]), int(labels[i])
        # Removing a target never changes any random draw.
        rng = np.random.default_rng([seed, 101 if split == "train" else 202, i])
        signal, center = _background(rng)
        family = (patient * repeats + i // len(STRATA) % repeats + role) % 4
        order = _field(patient, role, rng)
        signs = rng.choice([-1.0, 1.0], CHANNELS)
        if condition != "polarity" and not placement_probe:
            signs.fill(1.0)
        width = target_width if role < 3 else 6
        support = order[:width]
        mask[i, support[: max(1, width // 2)]] = True
        events: list[Event] = []
        if role < 3:
            if placement_probe:
                # Preserve the background. Force both edges and sample the full second.
                draw = np.random.default_rng([seed, 505, i])
                offset = (0, RATE - 1)[i] if i < 2 else int(draw.integers(RATE))
                center = MARK_START + offset
            period = 280
            times = [center] if role == 0 else [center - period, center, center + period]
            if condition == "jitter" and role:
                times[0] += int(rng.integers(-55, 56))
                times[2] += int(rng.integers(-55, 56))
            strength = level * 0.5 if condition == "weak" else level
            for time in times:
                events.append(
                    _event(
                        family,
                        time,
                        support,
                        signs[:width],
                        covariance=covariance,
                        level=strength,
                        delay=shift,
                        length=length,
                    )
                )
            if condition in ("close", "simultaneous"):
                offset = 32 if condition == "close" else 0
                other = support if offset else order[width : 2 * width]
                events.append(
                    _event(
                        (family + 1) % 4,
                        center + offset,
                        other,
                        signs[:width],
                        covariance=covariance,
                        level=strength,
                        delay=shift,
                        length=length,
                    )
                )
            if condition == "near_burst":
                # Compete in the annotated second, on the affected channels.
                at = center + (82 if center < 625 else -82)
                burst = _noise(rng, width)[:, :70] * np.hanning(70) * 9
                signal[support, at - 35 : at + 35] += burst
        else:
            _interference(signal, role, center, support, rng)
            if role == 5:
                mask[i] = True
        null[i] = signal
        for event in events:
            _inject(signal, waves[event.family], event)
        data[i] = signal
        truth.append(events)
    patient_ids = torch.from_numpy(ids if split == "train" else -ids - 1)
    fields = torch.from_numpy(mask), torch.from_numpy(labels), patient_ids
    return Simulation(
        Bags(torch.from_numpy(data), *fields), Bags(torch.from_numpy(null), *fields), truth
    )
