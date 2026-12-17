"""Sparse waveform learning and a synthetic-only recovery benchmark."""

from .losses import LossConfig, LossTerms, waveform_loss
from .model import Encoding, ModelConfig, WaveformSAE
from .selection import DetectionConfig, Detector, calibrate, channel_sum

__all__ = [
    "DetectionConfig",
    "Detector",
    "Encoding",
    "LossConfig",
    "LossTerms",
    "ModelConfig",
    "WaveformSAE",
    "calibrate",
    "channel_sum",
    "waveform_loss",
]
