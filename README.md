# Waveform SAE

Waveform SAE learns a dictionary of temporal waveforms shared across EEG channels. Each occurrence has its own signed channel coefficients. This Stage I package includes the sparse encoder, tied decoder, training losses and a synthetic benchmark with known waveform identities and locations. It runs independently of any clinical dataset.

The [first CPU smoke test](docs/CPU%20Smoke%20Test.md) documents the original high proposal count. [Calibrated event selection](docs/Calibrated%20Event%20Selection.md) describes the detector, the matched ranking comparison and the follow-up smoke results. The [three-seed pilot](docs/Synthetic%20Pilot.md) compares both oracles, the learned dictionary and the controls on fresh simulations.

The [A–E comparison](docs/Contrastive%20Objectives.md) tests four alternative objectives against the original SAE. Matching channels and ranking paired bags balanced the gradients. Synchronized pooling improved training alignment. Every method still missed the waveform recovery criterion in all 12 family and seed combinations.

The first question is whether a known waveform can be located. The second is whether weakly supervised training finds it in a new group. Report the two answers separately.

## Reproduce the comparison on CPU

Run from the repository root in an environment with the project and development dependencies. The final step uses the optional `figures` extra. Choose fresh output paths and proceed only after each check passes.

~~~bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q
python -m waveform_sae.benchmark --config configs/contrast_smoke.toml --output artifacts/contrast-smoke-001 --device cpu --threads 1
python -m waveform_sae.benchmark --config configs/contrast_pilot.toml --output artifacts/contrast-pilot-001 --device cpu --threads 1 --workers 3
python scripts/plot_contrast.py artifacts/contrast-pilot-001 artifacts/contrast-figures-001
~~~

An optional `[contrast]` section enables [paired training](src/waveform_sae/contrast.py) for the balanced synthetic base condition. Each arm has a target-free fit with the same objective. The [diagnostics](src/waveform_sae/diagnostics.py) use the known event centers after fitting. Look for `diagnostics.json` and `signed_placement_events.json` in each seed folder. The [plotter](scripts/plot_contrast.py) accepts `--arm B`, `C`, `D` or `E` (default) to choose which waveforms to align with A and the planted targets.

## Cluster quick start

Run from the folder containing this README in an allocated HPC session. Python 3.12 with NumPy, SciPy, PyTorch and pytest is sufficient. The package works directly from `src`. When using the EEG container, keep its existing PyTorch build. If building a new isolated environment, use `uv sync --group dev --extra figures` and activate it. Configure the cluster's appropriate PyTorch wheel source before resolving a new CUDA environment.

~~~bash
bash scripts/check_synthetic.sh artifacts/check-001 cpu
~~~

This runs the CPU tests, including a tiny end-to-end fit in pytest's temporary directory, then saves a fresh smoke run. Substitute `cuda` to run the saved smoke fit on an allocated GPU. Check for `summary.json` and inspect `summary.md`. A directory without the final JSON may be incomplete. Existing directories are refused. The smoke run checks wiring. Two epochs on four groups cannot establish learnability.

For the pilot and follow-up studies select the device explicitly. Run the pilot before considering the more expensive stress conditions.

~~~bash
export PYTHONPATH="$PWD/src"
python -m waveform_sae.benchmark --config configs/pilot.toml --output artifacts/pilot-001 --device cuda
python -m waveform_sae.report artifacts/pilot-001/base/seed-11 artifacts/pilot-001/base-11.png
~~~

The figure command uses optional Matplotlib. It needs no checkpoint loading, live display or EEG files. It shows the four targets together with their sign- and lag-aligned learned, frozen and null matches.

~~~bash
python -m waveform_sae.benchmark --config configs/stress.toml --output artifacts/stress-001 --device cuda
python -m waveform_sae.benchmark --config configs/long.toml --output artifacts/long-001 --device cuda
~~~

| Config | Length | Atoms | Train / test groups | Epochs | Seeds | Purpose |
|---|---:|---:|---:|---:|---:|---|
| smoke | 64 | 8 | 4 / 4 | 2 | 1 | Wiring and artifact checks |
| pilot | 64 | 32 | 32 / 16 | 20 | 3 | Base, including the bag-loss ablation |
| contrast_smoke | 64 | 8 | 4 / 4 | 2 | 1 | A–E wiring and paired controls, seed 0 |
| contrast_pilot | 64 | 32 | 32 / 16 | 20 | 3 | A–E comparison on seeds 21, 22 and 23 |
| stress | 64 | 32 | 32 / 16 | 20 | 3 | 14 interventions, 42 paired fits per trained arm |
| long | 125 | 32 | 32 / 16 | 20 | 3 | Longer shapes, burst and delay challenges |

The smoke run uses seed 0. Pilot, stress and long runs use seeds 11, 12 and 13. Conditions within a seed share random inputs for paired comparisons. Each configured condition retrains the models. Each base run also tests one- and two-channel signals on the same backgrounds with the base models and detector thresholds frozen. These probes isolate changes in support without retraining.

## Model contract

~~~python
import torch
from waveform_sae import ModelConfig, WaveformSAE, waveform_loss

cfg = ModelConfig()
model = WaveformSAE(cfg)
x = torch.randn(2, 22, 313)  # 250 full placements for L=64
code = model(x)
patches = model.decode(code)  # (2, 22, 250, 64)
centered_fit = model.decode(code, refit=True)
# A real weak mark selects channels and centers inside each training bag.
mask = torch.ones_like(code.valid)
loss = waveform_loss(code, model.atoms, mask, torch.tensor([1., -1.]))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
loss.total.backward()
optimizer.step()
model.project_()
~~~

- [model.py](src/waveform_sae/model.py) stores the transpose of the mathematical dictionary, with one centered unit waveform per row. A floating input has shape `(B,C,T)`. The optional boolean sample mask is True where signal is retained. A nonfinite or excluded sample invalidates every patch covering it. Only full patches are returned. Position `n` corresponds to zero-based sample `n + (L-1)//2`. Chunked scans retain halos and group after concatenation.
- The winner is the largest absolute centered, locally normalized correlation. Ties favor the reference bank, then the first index. Coefficients retain sign and shrink by 0.60. A zero coefficient means silence. The index alone is insufficient. `code.dense(K)` gives the optional full coefficient tensor. The tied decoder returns local normalized reconstructions. The gain refit uses the original centered patch on active placements. Neither mode performs synthesis of a continuous signal.
- [losses.py](src/waveform_sae/losses.py) implements the exact regularized one-winner patch objective, a smooth signed bag margin and shifted duplicate penalty. The sparse cost is included once. Invalid or empty bags are rejected. The bag mask selects full centers and marked channels during training. It never enters the encoder.
- [train.py](src/waveform_sae/train.py) uses the whole plan's patient and stratum weights, a five-epoch margin ramp, Adam, atom projection and optional dead-row replacement after epochs 2 and 4. The fixed final epoch is scored. Marked roles are weak positives or explicit distractors. The optimizer receives no true shape identities, exact event times, complete fields or gains.

## Synthetic controls

[synthetic.py](src/waveform_sae/synthetic.py) generates independent training and test groups, with six five-second bags per group at 250 Hz on 22 simulated derivations. Each group has an isolated target, bilateral and lateralized trains, an ocular-like deflection, an artifact and a noise-only bag. Central-second channel marks cover a subset of the field when possible. These are synthetic roles. The simulator makes no claim of diagnostic or biophysical realism.

Four independently specified temporal families include a spike with after-wave, a damped oscillation, a biphasic transient and a tapered burst. Four related decoys are never inserted. Compact and longer families use different durations. The 125-sample study follows the earlier synthetic benchmark's geometry and family definitions, with its own generator, spatial fields, weak bags and assignment rule. It is a separate experiment.

The background has expected unit variance, power proportional to 1/f from 1 to 30 Hz and a common component with variance fraction 0.30. A separate 1,024-draw calibration stream estimates the matched-filter covariance across candidate delays. The nominal signal level of 8 is expressed in multichannel matched-filter standard deviations. The event-specific field, gains, delays, calibration SD and per-channel planted RMS are retained. The base field spans six channels. Changes in support hold this multichannel level fixed, so per-channel amplitude can change. Support of one cannot express a bilateral field. Jitter changes surrounding repetitions, which are evaluated in the full-record scan.

| Arm | What it establishes |
|---|---|
| `oracle` | First four foreground slots contain the known shapes. Test selection, suppression and timing |
| `oracle_strict` | Remove extra foreground slots while retaining the same references. Runs when the foreground bank has more than four slots |
| `frozen` | Unchanged starting dictionary. Quantify chance alignment and the contribution of initial snippets |
| `null` | Fit on paired target-free training data, retaining the labels, masks, nuisance activity and random schedule. Estimate the search floor |
| `learned` | Baseline A. Train the original SAE on the same backgrounds plus targets |
| `B`, `C`, `D`, `E` | Rank positive and negative bags with hard selection, soft selection, synchronized channels or separate reference training |
| `B_null` through `E_null` | Train each corresponding method on its own paired target-free input |
| `shape_only` | Pilot only. Turn off the bag loss while retaining the same marked exposure, initialization and diversity penalty |

For a deliberately conservative paired start, sample initial patches from the **target-free training copy** for both learned and null fits. The simulator supplies this copy. It is unavailable in clinical recordings. Revival uses each arm's own training data. Training and test streams and calibration are independent. All dictionaries are scored against the same held-out signals with targets.

The stress configuration varies polarity, support of 1/2/4/8 channels, a nearby burst, pairs 32 samples apart, simultaneous disjoint fields, delays of 4/8/16 samples, jitter, half-strength events and length mismatch. In `long_mismatch` the planted length is 125 and the model length is 64. The explicitly labeled `oracle_crop` uses only the central 64 samples. Evaluation zero-pads short atoms to compare with the **entire** planted waveform.

## Reading a completed run

[recovery.py](src/waveform_sae/recovery.py) assigns distinct atoms to planted shapes by maximum total absolute correlation over zero-filled shifts of at most L//4. Shifted overlaps are never renormalized. A provisional flag requires similarity at least 0.80 and excess of at least 0.20 over the same seed's trained null, using the same bank and search space. If the null exceeds 0.80 this flag can be impossible even for a perfect match. Inspect the absolute scores, closest unplanted decoys and the frozen start. Baseline A and the original `shape_only` ablation use `null`. Each paired experiment records its own comparator in `arms.<name>.control`.

For blind event retrieval, each channel supplies positive local margin peaks. Group peaks of the same atom within five samples of a fixed anchor, keeping the strongest per channel. Suppress repeat anchors of that atom less than 25 samples apart. Synthetic timing evaluation keeps separate atom identities before any clinical review-list merging. Correct predicted centers by subtracting the matched lag. Assignment maximizes the number of family-compatible, one-to-one hits within 12 samples, then minimizes total timing error. All unmatched predictions count as extras, including nuisance detections. An unmatched true event counts as a miss. A mean channel Jaccard and a timing error are conditional on matches. Undefined metrics are null.

[selection.py](src/waveform_sae/selection.py) fits two thresholds per atom on independent target-free simulations. Each group may pass on its strongest channel or on the sum of up to three distinct channel margins with at least two contributing channels. Count a group once and allow empty segments. The default calibration target is one false detection per minute across the dictionary. Check the measured test rate separately.

In `report.json`, inspect `arms.<name>.calibrated` for the fixed operating point and `detector.thresholds` for the per-atom cutoffs. The `detections` records retain time, atom, support, scores and paths. Inspect `by_family`, `by_path`, `support_probes` and the sampled `precision_recall` curve. A factor of 1 uses the frozen cutoff. Other points are descriptive.

The `retrieval` block retains all original positive proposals and compares the strongest margin (`top1_*`, `top3_*`) with summed margins (`sum_top1_*`, `sum_top3_*`). Both rankings keep up to one or three groups per five-second segment before calibration. A one-candidate budget can recover at most one member of a repeated train.

Inspect the following in order.

1. Check unit tests and oracle recovery. Low oracle recall calls for inspection of the encoder, score threshold or grouping.
2. Compare learned shapes against the start, matched null and unplanted decoys. Check both foreground and full-bank results. High full-bank recovery with low foreground recovery indicates a bank assignment problem.
3. Compare event precision, recall, median timing error, support Jaccard and the fraction of pairs recovered together. Shape recovery alone cannot establish retrieval.
4. Review each seed and family before the pooled summary. If the null is high, report that limitation. No automatic pass in this study authorizes a TUEV run.

The root holds the input configuration, resolved settings, source hashes, environment and summary. Each `<condition>/seed-<n>/` contains `dictionaries.npz`, `initial_draws.json`, `training.json`, `train_events.json`, `test_events.json` and `report.json`. The report records both banks' matches, sign, lag, null, decoy comparison, retrieval, elapsed time, GPU peak memory when applicable, and input hashes. Draw coordinates are zero-based (atom, segment, channel, offset from mark start). Use the same environment for reproduction. Numerical equivalence across CPU and CUDA is not assumed.

## Checks

~~~bash
ruff format --check src tests
ruff check src tests
mypy src tests
python -m pytest -q
~~~

The synthetic checks work on CPU. The tests cover the model, signed assignment, ranking, joint thresholds, empty windows, split independence, invariance to held-out labels, matched training, pooling gradients, frozen references and tiny end-to-end experiments. Use explicit paths under `artifacts/` for all saved runs.
