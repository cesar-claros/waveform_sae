"""Run the synthetic recovery study with explicit configuration and fresh outputs."""

import argparse
import hashlib
import json
import logging
import multiprocessing
import platform
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import scipy
import torch
from torch import Tensor

from .contrast import VARIANTS, ContrastConfig, Variant, fit_paired, pretrain_reference
from .diagnostics import training_diagnostics
from .evaluation import evaluate, scan
from .losses import LossConfig
from .model import ModelConfig, WaveformSAE
from .recovery import Match, recovery
from .report import overview
from .selection import DetectionConfig, calibrate
from .synthetic import (
    CONDITIONS,
    FAMILIES,
    Array,
    Simulation,
    calibration,
    nuisance_windows,
    simulate,
    templates,
)
from .train import FitConfig, fit, initialize

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Study:
    """Single-factor interventions crossed with an explicit list of random seeds."""

    seeds: list[int]
    conditions: list[str]
    train_patients: int
    test_patients: int
    repeats: int
    level: float = 8.0
    shape_only: bool = False

    def __post_init__(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("Use a nonempty list of distinct nonnegative seeds")
        if not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Use distinct conditions")
        if set(self.conditions) - set(CONDITIONS):
            raise ValueError(f"Allowed conditions are {CONDITIONS}")
        if min(self.train_patients, self.test_patients, self.repeats) < 1:
            raise ValueError("All group sizes must be positive")
        if min(self.train_patients, self.test_patients) * self.repeats < 4:
            raise ValueError("Need at least four simulated groups x repeats per split")


@dataclass(frozen=True)
class Experiment:
    """Exact model, optimization and study choices."""

    model: ModelConfig
    loss: LossConfig
    fit: FitConfig
    study: Study
    detection: DetectionConfig = DetectionConfig()
    contrast: ContrastConfig | None = None

    @classmethod
    def read(cls, path: Path) -> "Experiment":
        """Read a TOML file and reject unknown parameters."""
        parsed = tomllib.loads(path.read_text())
        if set(parsed) - {"detection", "contrast"} != {"model", "loss", "fit", "study"}:
            raise ValueError(
                "Expected [model], [loss], [fit] and [study] with optional [detection] and [contrast]"
            )
        cfg = cls(
            ModelConfig(**parsed["model"]),
            LossConfig(**parsed["loss"]),
            FitConfig(**parsed["fit"]),
            Study(**parsed["study"]),
            DetectionConfig(**parsed.get("detection", {})),
            ContrastConfig(**parsed["contrast"]) if "contrast" in parsed else None,
        )
        if cfg.contrast and (cfg.fit.batch_size % 2 or cfg.study.conditions != ["base"]):
            raise ValueError("Paired experiments require the base condition and even batch size")
        if cfg.model.foreground < len(FAMILIES) or cfg.model.length not in (64, 125, 160):
            raise ValueError("Use >=4 foreground atoms and length 64, 125 or 160")
        if "long_mismatch" in cfg.study.conditions and cfg.model.length != 64:
            raise ValueError("The long mismatch challenge is defined for L=64 only")
        return cfg


def _json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n")


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _simulate(
    exp: Experiment, seed: int, condition: str, split: str, waves: Array, cov: Array
) -> Simulation:
    patients = exp.study.train_patients if split == "train" else exp.study.test_patients
    return simulate(
        waves,
        covariance=cov,
        seed=seed,
        split=split,
        patients=patients,
        condition=condition,
        repeats=exp.study.repeats,
        level=exp.study.level,
    )


def _oracle(initial: Tensor, waves: Array) -> Tensor:
    # A short dictionary cannot hold a longer truth. Label its central crop explicitly.
    offset = (waves.shape[1] - 1) // 2 - (initial.shape[1] - 1) // 2
    rows = initial.clone()
    rows[: len(waves)] = torch.as_tensor(waves[:, offset : offset + initial.shape[1]])
    return rows


def _table(matches: list[Match], floor: list[Match]) -> dict[str, object]:
    records = []
    for m, n in zip(matches, floor, strict=True):
        gap = m.similarity - n.similarity
        records.append(
            {
                **asdict(m),
                "name": FAMILIES[m.family],
                "null": n.similarity,
                "excess": gap,
                "recovered": m.similarity >= 0.80 and gap >= 0.20,
                "above_decoy": m.similarity > m.closest_decoy,
            }
        )
    return {
        "mean": float(np.mean([m.similarity for m in matches])),
        "fraction_recovered": float(np.mean([r["recovered"] for r in records])),
        "matches": records,
    }


def _oracles(
    config: ModelConfig, initial: Tensor, waves: Array, condition: str
) -> dict[str, WaveformSAE]:
    """Keep the same reference bank when removing distractor foreground slots."""
    rows = _oracle(initial, waves)
    name = "oracle_crop" if condition == "long_mismatch" else "oracle"
    models = {name: WaveformSAE(config, rows)}
    if config.foreground > len(waves):
        strict = torch.cat((rows[: len(waves)], rows[config.foreground :]))
        smaller = replace(config, foreground=len(waves), atoms=len(strict))
        models[f"{name}_strict"] = WaveformSAE(smaller, strict)
    return models


def _paired_models(
    exp: Experiment,
    train: Simulation,
    initial: Tensor,
    seed: int,
    device: torch.device,
    models: dict[str, WaveformSAE],
    log: dict[str, object],
) -> dict[str, dict[str, float]]:
    """Fit matched variants and their own controls, then measure training diagnostics."""
    config = exp.contrast
    if config is None:
        return {}
    # The paired copies have identical explicit negatives. Pretrain E's references once.
    reference = WaveformSAE(exp.model, initial).to(device)
    log["reference"] = pretrain_reference(reference, train.null, exp.fit, seed)
    variants: dict[str, Variant | None] = {"learned": None, "null": None}
    for variant in VARIANTS:
        for suffix, data in (("_null", train.null), ("", train.data)):
            name = variant + suffix
            model = WaveformSAE(exp.model, initial).to(device)
            if variant == "E":
                model.load_state_dict(reference.state_dict())
            log[name] = fit_paired(model, data, exp.fit, exp.loss, seed, variant, config)
            models[name] = model.cpu()
            variants[name] = variant

    diagnostics = {}
    for name, method in variants.items():
        data = train.null if name.endswith("null") else train.data
        for snapshot, model in (
            ("start", reference if method == "E" else models["frozen"]),
            ("end", models[name]),
        ):
            diagnostics[f"{name}_{snapshot}"] = training_diagnostics(
                model.to(device),
                data,
                train.truth,
                method,
                config,
                exp.loss,
                exp.fit.batch_size,
                seed,
            )
            model.cpu()
    return diagnostics


def run_cell(
    exp: Experiment, seed: int, condition: str, folder: Path, device: torch.device
) -> list[dict[str, object]]:
    """Run a paired cell, storing the exact start, weights, source draws and event truth."""
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    truth_length = 125 if condition == "long_mismatch" else exp.model.length
    waves, decoys = templates(truth_length)
    cov = calibration(waves, seed)
    train = _simulate(exp, seed, condition, "train", waves, cov)
    test = _simulate(exp, seed, condition, "test", waves, cov)
    probes = {
        name: _simulate(exp, seed, name, "test", waves, cov)
        for name in ("support1", "support2")
        if condition == "base"
    }
    if exp.contrast:
        probes["signed_placement"] = simulate(
            waves,
            cov,
            seed=seed,
            split="test",
            patients=exp.study.test_patients,
            condition="base",
            repeats=exp.study.repeats,
            level=exp.study.level,
            placement_probe=True,
        )
        _json(
            folder / "signed_placement_events.json",
            [[asdict(e) for e in bag] for bag in probes["signed_placement"].truth],
        )
    reference = nuisance_windows(seed, exp.detection.reference_windows, "reference")
    calibration_data = nuisance_windows(seed, exp.detection.calibration_windows, "calibration")
    initial, draws = initialize(train.null, exp.model, seed)
    _json(folder / "initial_draws.json", draws)
    for split, dataset in (("train", train), ("test", test)):
        _json(folder / f"{split}_events.json", [[asdict(e) for e in bag] for bag in dataset.truth])
    log: dict[str, object] = {}
    models = {
        "frozen": WaveformSAE(exp.model, initial),
        **_oracles(exp.model, initial, waves, condition),
    }
    # Both fits see the same initial snippets drawn from the target-free training copy.
    for arm in ["null", "learned", "shape_only"] if exp.study.shape_only else ["null", "learned"]:
        model = WaveformSAE(exp.model, initial).to(device)
        data = train.null if arm == "null" else train.data
        loss = LossConfig(**{**asdict(exp.loss), "beta": 0.0}) if arm == "shape_only" else exp.loss
        log[arm] = fit(model, data, exp.fit, loss, seed)
        models[arm] = model.cpu()
    diagnostic = _paired_models(exp, train, initial, seed, device, models, log)
    if diagnostic:
        _json(folder / "diagnostics.json", diagnostic)
    _json(folder / "training.json", log)
    dictionaries = {name: model.atoms.detach().double().numpy() for name, model in models.items()}
    np.savez_compressed(
        folder / "dictionaries.npz", targets=waves, decoys=decoys, calibration=cov, **dictionaries
    )
    fg = exp.model.foreground
    # Match the strict oracle to the same number of null slots in each bank.
    floors = {
        (control, size): (
            recovery(waves, decoys, null[:size]),
            recovery(waves, decoys, np.concatenate((null[:size], null[fg:]))),
        )
        for control, null in dictionaries.items()
        if control.endswith("null")
        for size in ({fg, len(waves)} if control == "null" else {fg})
    }
    reports: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for name, atoms in dictionaries.items():
        model = models[name].to(device).eval()
        size = model.config.foreground
        detector = calibrate(
            scan(model, reference, exp.fit.batch_size),
            scan(model, calibration_data, exp.fit.batch_size),
            size,
            exp.detection,
        )
        foreground = recovery(waves, decoys, atoms[:size])
        variant = name.removesuffix("_null")
        control = variant + "_null" if variant in VARIANTS else "null"
        fg_floor, all_floor = floors[control, size]
        fg_report = _table(foreground, fg_floor)
        all_report = _table(recovery(waves, decoys, atoms), all_floor)
        details, metrics = evaluate(model, test, foreground, detector, exp.fit.batch_size, probes)
        reports[name] = {
            "foreground_atoms": size,
            "control": control,
            "foreground": fg_report,
            "all": all_report,
            **details,
        }
        rows.append(
            {
                "seed": seed,
                "condition": condition,
                "arm": name,
                "fg_similarity": fg_report["mean"],
                "control": control,
                "fg_excess": float(
                    np.mean(
                        [
                            m.similarity - n.similarity
                            for m, n in zip(foreground, fg_floor, strict=True)
                        ]
                    )
                ),
                "all_similarity": all_report["mean"],
                "recovered_fraction": fg_report["fraction_recovered"],
                **metrics,
            }
        )
    inputs = {
        key: _hash(x.numpy().tobytes())
        for key, x in (
            ("train", train.data.signal),
            ("train_null", train.null.signal),
            ("test", test.data.signal),
            ("detector_reference", reference),
            ("detector_calibration", calibration_data),
            *((name, probe.data.signal) for name, probe in probes.items()),
            ("masks", train.data.channels),
            ("strata", train.data.stratum),
            ("groups", train.data.patient),
        )
    }
    _json(
        folder / "report.json",
        {
            "seed": seed,
            "condition": condition,
            "arms": reports,
            "waveform_sha256": _hash(waves.tobytes()),
            "input_sha256": inputs,
            "seconds": time.monotonic() - started,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
        },
    )
    return rows


def _cpu_cell(
    exp: Experiment, seed: int, condition: str, folder: Path, threads: int
) -> list[dict[str, object]]:
    torch.set_num_threads(threads)
    return run_cell(exp, seed, condition, folder, torch.device("cpu"))


def run(config: Path, output: Path, device: torch.device, workers: int = 1) -> None:
    """Run each configured cell once. A final summary marks successful completion."""
    exp = Experiment.read(config)
    if workers < 1 or (device.type != "cpu" and workers != 1):
        raise ValueError("Only CPU studies support multiple workers")
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(Path(__file__).parent.glob("*.py"))
    (output / "config.toml").write_bytes(config.read_bytes())
    _json(
        output / "manifest.json",
        {
            "resolved": asdict(exp),
            "config_sha256": _hash(config.read_bytes()),
            "source_sha256": {f.name: _hash(f.read_bytes()) for f in files},
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "scipy": scipy.__version__,
            "device": str(device),
            "threads": torch.get_num_threads(),
            "workers": workers,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    )
    rows = []
    cells = [
        (seed, condition, output / condition / f"seed-{seed}")
        for condition in exp.study.conditions
        for seed in exp.study.seeds
    ]
    if workers == 1:
        for seed, condition, folder in cells:
            LOG.info("Running %s seed %d", condition, seed)
            rows.extend(run_cell(exp, seed, condition, folder, device))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            tasks = [
                pool.submit(_cpu_cell, exp, seed, condition, folder, torch.get_num_threads())
                for seed, condition, folder in cells
            ]
            for (seed, condition, _), task in zip(cells, tasks, strict=True):
                rows.extend(task.result())
                LOG.info("Finished %s seed %d", condition, seed)
    (output / "summary.md").write_text(overview(rows))
    _json(output / "summary.json", rows)
    LOG.info("Finished %d arm evaluations in %s", len(rows), output)


def main() -> None:
    """Command line for fresh synthetic-only runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent CPU cells")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use --threads >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA device is unavailable")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    run(args.config, args.output, torch.device(args.device), args.workers)


if __name__ == "__main__":
    main()
