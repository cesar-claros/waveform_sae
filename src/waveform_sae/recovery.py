"""One-to-one waveform recovery and time/field scoring, independent of fitting."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from .model import Encoding
from .synthetic import Array, Event


@dataclass(frozen=True)
class Match:
    """The shift applies to the learned waveform, so corrected time is time - lag."""

    family: int
    atom: int
    similarity: float
    lag: int
    polarity: int
    closest_decoy: float


def _align(targets: Array, atoms: Array) -> tuple[Array, Array]:
    """Return signed best dot products and lags, with no edge renormalization."""
    length = max(targets.shape[1], atoms.shape[1])

    def pad(rows: Array) -> Tensor:
        left = (length - 1) // 2 - (rows.shape[-1] - 1) // 2
        tensor = torch.as_tensor(rows, dtype=torch.float64)
        return F.pad(tensor, (left, length - rows.shape[-1] - left))

    radius = atoms.shape[1] // 4
    correlations = F.conv1d(pad(targets)[:, None], pad(atoms)[:, None], padding=radius)
    indices = correlations.abs().argmax(-1, keepdim=True)
    dots = correlations.gather(-1, indices).squeeze(-1).numpy()
    return dots, (indices.squeeze(-1) - radius).numpy()


def recovery(targets: Array, decoys: Array, atoms: Array) -> list[Match]:
    """Assign unique atom IDs with maximum total sign/shift-tolerant similarity."""
    dots, lags = _align(targets, atoms)
    decoy, _ = _align(decoys, atoms)
    rows, cols = linear_sum_assignment(-np.abs(dots))
    by_family = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    matches = []
    for i in range(len(targets)):
        if i not in by_family:
            matches.append(Match(i, -1, 0.0, 0, 0, 0.0))
            continue
        k = by_family[i]
        matches.append(
            Match(
                i,
                k,
                abs(float(dots[i, k])),
                int(lags[i, k]),
                int(np.sign(dots[i, k])),
                float(np.abs(decoy[:, k]).max()),
            )
        )
    return matches


@dataclass(frozen=True)
class Peak:
    """An individual active foreground peak on the original sample clock."""

    atom: int
    time: int
    channel: int
    score: float
    coefficient: float


@dataclass(frozen=True)
class Occurrence:
    """Anchor and contributing channels before any cross-atom review merging."""

    anchor: Peak
    members: tuple[Peak, ...]

    @property
    def channels(self) -> set[int]:
        """Channels supported by a grouped peak."""
        return {peak.channel for peak in self.members}


def group(peaks: list[Peak], radius: int = 5, separation: int = 25) -> list[Occurrence]:
    """Group by atom around fixed anchors. Never chain adjacent peaks into a long train."""
    if radius < 0 or separation < 1:
        raise ValueError("Invalid grouping parameters")
    ranked = sorted(peaks, key=lambda p: (-p.score, p.time, p.channel, p.atom))
    # Buckets avoid an all-pairs search over a long recording.
    by_time: dict[tuple[int, int], list[int]] = {}
    for i, p in enumerate(ranked):
        by_time.setdefault((p.atom, p.time), []).append(i)
    used: set[int] = set()
    suppressed: set[tuple[int, int]] = set()
    kept = []
    for i, p in enumerate(ranked):
        if i in used:
            continue
        hits = [
            j
            for time in range(p.time - radius, p.time + radius + 1)
            for j in by_time.get((p.atom, time), [])
            if j not in used
        ]
        used.update(hits)
        if (p.atom, p.time) in suppressed:
            continue
        members: dict[int, Peak] = {}
        for j in sorted(hits):
            members.setdefault(ranked[j].channel, ranked[j])
        kept.append(Occurrence(p, tuple(members.values())))
        suppressed.update((p.atom, t) for t in range(p.time - separation + 1, p.time + separation))
    return kept


def detect(code: Encoding, left: int) -> list[list[Occurrence]]:
    """Identify local maxima before seeing the interval labels or the planted times."""
    margin = code.margin
    previous = F.pad(margin[..., :-1], (1, 0), value=-torch.inf)
    following = F.pad(margin[..., 1:], (0, 1), value=-torch.inf)
    active = code.valid & (margin > 0) & (margin > previous) & (margin >= following)
    bags: list[list[Peak]] = [[] for _ in range(len(margin))]
    coordinates = active.nonzero().tolist()
    winners = code.winner[active].tolist()
    scores = margin[active].tolist()
    values = code.coefficient[active].tolist()
    for (i, c, n), atom, score, value in zip(coordinates, winners, scores, values, strict=True):
        bags[i].append(Peak(atom, n + left, c, score, value))
    return [group(bag) for bag in bags]


def match_events(
    truth: list[Event], predictions: list[Occurrence], assignment: list[Match], tolerance: int = 12
) -> list[tuple[int, int, int]]:
    """Maximize eligible matches first, then minimize absolute timing error (samples)."""
    if tolerance < 0:
        raise ValueError("Negative time tolerance")
    if not truth or not predictions:
        return []
    by_atom = {m.atom: m for m in assignment if m.atom >= 0}
    # One forbidden edge costs more than all permissible errors combined.
    forbidden = 1 + tolerance * min(len(truth), len(predictions))
    costs = np.full((len(truth), len(predictions)), forbidden)
    for j, pred in enumerate(predictions):
        match = by_atom.get(pred.anchor.atom)
        if match is None:
            continue
        for i, event in enumerate(truth):
            error = abs(pred.anchor.time - match.lag - event.time)
            if match.family == event.family and error <= tolerance:
                costs[i, j] = error
    a, b = linear_sum_assignment(costs)
    return [
        (int(i), int(j), int(costs[i, j]))
        for i, j in zip(a, b, strict=True)
        if costs[i, j] != forbidden
    ]


def retrieval(
    truth: list[list[Event]], predictions: list[list[Occurrence]], assignment: list[Match]
) -> dict[str, float | int | None]:
    """Count all proposals, including unmatched atom IDs and nuisance-only detections."""
    errors: list[int] = []
    overlap: list[float] = []
    pair_count = both = nuisance_count = 0
    for actual, predicted in zip(truth, predictions, strict=True):
        if not actual:
            nuisance_count += len(predicted)
        matches = match_events(actual, predicted, assignment)
        hit = {i for i, _, _ in matches}
        for i, j, error in matches:
            errors.append(error)
            a = set(actual[i].channels)
            b = predicted[j].channels
            overlap.append(len(a & b) / len(a | b))
        for i, event in enumerate(actual):
            for j in range(i):
                if abs(event.time - actual[j].time) <= 50:
                    pair_count += 1
                    both += int(i in hit and j in hit)
    tp = len(errors)
    planted = sum(map(len, truth))
    proposed = sum(map(len, predictions))
    return {
        "planted": planted,
        "proposed": proposed,
        "hits": tp,
        "missed": planted - tp,
        "extra": proposed - tp,
        "nuisance_proposals": nuisance_count,
        "precision": tp / proposed if proposed else None,
        "recall": tp / planted if planted else None,
        "f1": 2 * tp / (planted + proposed) if planted + proposed else None,
        "median_abs_error_samples": float(np.median(errors)) if errors else None,
        "support_jaccard": float(np.mean(overlap)) if overlap else None,
        "pairs": pair_count,
        "both_recovered": both / pair_count if pair_count else None,
    }
