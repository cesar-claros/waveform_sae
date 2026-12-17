"""Compare review budgets and calibrated decisions on a common set of blind proposals."""

from collections.abc import Iterator
from dataclasses import asdict

import torch
from torch import Tensor

from .model import WaveformSAE
from .recovery import Match, Occurrence, detect, match_events, retrieval
from .selection import WINDOW_MINUTES, Detector, channel_sum
from .synthetic import FAMILIES, Event, Simulation

Metric = float | int | None
Groups = list[list[Occurrence]]


@torch.no_grad()
def scan(model: WaveformSAE, signals: Tensor, batch_size: int) -> Iterator[list[Occurrence]]:
    """Yield all grouped peaks in input order, including empty windows, without annotations."""
    for x in signals.split(batch_size):
        yield from detect(model(x.to(model.atoms.device)), model.config.left)


def _rates(truth: list[list[Event]], groups: Groups, matches: list[Match]) -> dict[str, Metric]:
    metrics = retrieval(truth, groups, matches)
    negatives = sum(not events for events in truth)
    metrics["fp_per_minute"] = (metrics["extra"] or 0) / (len(groups) * WINDOW_MINUTES)
    metrics["nuisance_fp_per_minute"] = (
        (metrics["nuisance_proposals"] or 0) / (negatives * WINDOW_MINUTES) if negatives else None
    )
    return metrics


def _budgets(
    truth: list[list[Event]], groups: Groups, matches: list[Match], detector: Detector
) -> dict[str, Metric]:
    metrics = retrieval(truth, groups, matches)
    summed = [
        sorted(bag, key=lambda g: -channel_sum(g, detector.config.top_channels)) for bag in groups
    ]
    # group() already orders anchors by margin. Stable sorting keeps this tie break.
    for prefix, ranked in (("", groups), ("sum_", summed)):
        for limit in (1, 3):
            limited = retrieval(truth, [bag[:limit] for bag in ranked], matches)
            for key in ("proposed", "hits", "recall", "precision", "f1"):
                metrics[f"{prefix}top{limit}_{key}"] = limited[key]
    return metrics


def _curve(
    truth: list[list[Event]], groups: Groups, matches: list[Match], detector: Detector
) -> list[dict[str, Metric]]:
    # Reassign one-to-one at every operating point. Filtering preassigned hits can
    # incorrectly discard a valid second choice when one proposal is removed.
    scored = [[(detector.score(g), g) for g in bag] for bag in groups]
    points = []
    for factor in (
        0.0,
        0.25,
        0.5,
        0.65,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0,
        1.05,
        1.1,
        1.2,
        1.5,
        2.0,
    ):
        cutoff = factor * detector.cutoff
        chosen = [[g for score, g in bag if score > cutoff] for bag in scored]
        result = _rates(truth, chosen, matches)
        point = {
            k: result[k] for k in ("precision", "recall", "proposed", "hits", "fp_per_minute")
        }
        points.append({"factor": factor, "cutoff": cutoff, **point})
    return points


def _breakdown(
    truth: list[list[Event]], selected: Groups, matches: list[Match], detector: Detector
) -> dict[str, object]:
    labels = {
        (True, False): "focal_only",
        (False, True): "multichannel_only",
        (True, True): "both",
    }
    routes = {name: {"hits": 0, "extra": 0} for name in labels.values()}
    planted = [0] * len(FAMILIES)
    found = [0] * len(FAMILIES)
    for actual, predicted in zip(truth, selected, strict=True):
        for event in actual:
            planted[event.family] += 1
        hits = match_events(actual, predicted, matches)
        for i, _, _ in hits:
            found[actual[i].family] += 1
        matched = {j for _, j, _ in hits}
        for j, group in enumerate(predicted):
            path = labels[detector.paths(group)]
            routes[path]["hits" if j in matched else "extra"] += 1
    families = {
        name: {"planted": n, "hits": hits, "recall": hits / n if n else None}
        for name, n, hits in zip(FAMILIES, planted, found, strict=True)
    }
    return {"by_family": families, "by_path": routes}


def _record(group: Occurrence, detector: Detector) -> dict[str, object]:
    focal, multi = detector.paths(group)
    return {
        "atom": group.anchor.atom,
        "time": group.anchor.time,
        "channels": sorted(group.channels),
        "anchor_margin": group.anchor.score,
        "channel_sum": channel_sum(group, detector.config.top_channels),
        "score": detector.score(group),
        "focal": focal,
        "multichannel": multi,
    }


def evaluate(
    model: WaveformSAE,
    test: Simulation,
    matches: list[Match],
    detector: Detector,
    batch_size: int,
    probes: dict[str, Simulation],
) -> tuple[dict[str, object], dict[str, Metric]]:
    """Report unfiltered, fixed-budget and calibrated metrics for a frozen dictionary."""
    groups = list(scan(model, test.data.signal, batch_size))
    selected = [detector.select(bag) for bag in groups]
    baselines = _budgets(test.truth, groups, matches, detector)
    operating = _rates(test.truth, selected, matches)
    details: dict[str, object] = {
        "retrieval": baselines,
        "detector": {
            **asdict(detector),
            "cutoff": detector.cutoff,
            "thresholds": [asdict(t) for t in detector.thresholds],
            "calibration_fp_per_minute": detector.calibration_detections
            / (detector.config.calibration_windows * WINDOW_MINUTES),
        },
        "calibrated": operating,
        **_breakdown(test.truth, selected, matches, detector),
        "precision_recall": _curve(test.truth, groups, matches, detector),
        "detections": [[_record(g, detector) for g in bag] for bag in selected],
    }
    flat = {**baselines, **{f"calibrated_{k}": v for k, v in operating.items()}}
    # Probe a change of support without fitting a new model or changing its cutoffs.
    support = {}
    for name, probe in probes.items():
        detected = [detector.select(bag) for bag in scan(model, probe.data.signal, batch_size)]
        rates = _rates(probe.truth, detected, matches)
        support[name] = {**rates, **_breakdown(probe.truth, detected, matches, detector)}
        for k in ("precision", "recall", "fp_per_minute"):
            flat[f"{name}_{k}"] = rates[k]
    details["support_probes"] = support
    return details, flat
