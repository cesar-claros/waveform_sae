# Synthetic Pilot

**17 December 2026.** The calibrated detector recovered 276 of 336 events when supplied with the four exact waveforms. The learned dictionary and its target-free control each recovered the same single event. The learned dictionary failed the shape criterion in all 12 waveform and seed combinations.

## Setup

We ran the [pilot configuration](../configs/pilot.toml) from [revision 2018dc4](https://github.com/cesar-claros/waveform_sae/commit/2018dc42e2bb6b7c2c966a0b870ff52d9dd715a1) after the 31 tests and the [calibrated smoke run](Calibrated%20Event%20Selection.md) passed their execution checks. No TUEV data entered the study.

Seeds 11, 12 and 13 each used 32 simulated training groups and 16 independent test groups. Each fit ran 20 epochs, with 120 optimizer updates. Each test stream contained 112 events over eight minutes, including four minutes of target-free segments. The main condition planted events on six channels. Each dictionary had its own detector calibrated on separate negatives, with ten minutes for reference scaling and thirty minutes for joint calibration per seed. All settings stayed fixed across seeds.

## Ranking and detection

The two ranking columns report hits among 864 candidates each, three per five-second segment. The calibrated detector can abstain, so its output count varies. Precision and recall below pool event counts over seeds. The generated summary instead averages per-seed metrics and reports sample standard deviations.

| Dictionary | Anchor hits | Summed hits | Calibrated hits / detections | Precision | Recall | Extras/min |
|---|---:|---:|---:|---:|---:|---:|
| Four-template oracle | 219 | 283 | 276 / 315 | 87.6% | 82.1% | 1.63 |
| 16-slot oracle | 174 | 262 | 239 / 274 | 87.2% | 71.1% | 1.46 |
| Learned | 8 | 15 | 1 / 26 | 3.8% | 0.3% | 1.04 |
| Trained without targets | 7 | 15 | 1 / 27 | 3.7% | 0.3% | 1.08 |
| Frozen start | 2 | 10 | 0 / 32 | 0% | 0% | 1.33 |
| Shape loss without bag supervision | 3 | 2 | 0 / 8 | 0% | 0% | 0.33 |

Summing the three strongest margins retrieved 64 additional events with the four-template oracle at the same review budget. Calibration then reduced the list from 864 to 315, with seven fewer hits in aggregate. Before any budget or threshold, this oracle proposed 33,923 groups for 332 hits, or 0.98% precision.

The calibration target was one false detection per minute. On the twelve minutes of target-free test segments, the two oracles produced 12 and 13 alarms respectively. Across all 24 minutes, the four-template oracle returned 39 extras, including 27 in segments containing targets. The 16-slot oracle returned 35 extras, including 23 from foreground slots outside the four matched templates. The extra slots can affect both competition and the calibrated cutoff.

## Focal events

Each support probe held the model, cutoffs, backgrounds, event times and nominal multichannel signal level fixed. Per-channel gain can change. These probes share observations with the base condition and should be interpreted as paired comparisons.

| Channels with planted signal | Four-template oracle | 16-slot oracle | Learned |
|---|---:|---:|---:|
| 1 | 82 / 336 (24.4%) | 27 / 336 (8.0%) | 0 / 336 |
| 2 | 108 / 336 (32.1%) | 55 / 336 (16.4%) | 0 / 336 |
| 6 | 276 / 336 (82.1%) | 239 / 336 (71.1%) | 1 / 336 |

The focal path alone supplied 79 of the 82 one-channel hits in the four-template oracle. Only 7 of 84 one-channel spike-with-after-wave events were detected. The 16-slot oracle missed all 84 of these events.

**Threshold feasibility matters.** The focal margin cannot exceed $1-0.60^2=0.64$. At seed 11 the larger oracle's spike threshold was 0.6429, making the focal path unreachable for that template. Two of its 48 foreground thresholds across seeds exceeded the bound, including one extra slot at seed 13. The four-template oracle had no unreachable focal thresholds. No thresholds were clipped or retuned after inspection. A follow-up could allocate separate false-alarm budgets to the two paths and validate the combined detector on fresh seeds.

## Shape recovery

| Seed | Learned similarity | Target-free similarity | Learned hits | Four-template oracle hits | 16-slot oracle hits |
|---|---:|---:|---:|---:|---:|
| 11 | 0.760 | 0.753 | 0 | 95 | 86 |
| 12 | 0.734 | 0.727 | 1 | 90 | 78 |
| 13 | 0.642 | 0.638 | 0 | 91 | 75 |

The average similarity advantage over the paired control was 0.006. The largest advantage for an individual family was 0.015, well below the required 0.20. Expanding the search to the entire learned bank still recovered zero shapes. At seed 12, the learned and control dictionaries both matched the same damped waveform in segment 73 with atom 2 at sample 275, using zero-based coordinates. These data provide no evidence that the learned dictionary distinguished the planted morphologies from background.

Three seeds provide a limited estimate of variability. The immediate research questions are why focal scores often fall below the joint cutoff and why the positive and target-free fits converge to such similar shapes. The evidence does not support moving to TUEV yet.

## Reproduction

Use Python 3.12.13, NumPy 1.26.4, PyTorch 2.7.1 and SciPy 1.17.1. The 18 arm evaluations took about 326 seconds in total on one CPU thread. Run from the project root with a fresh output path.

~~~bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m waveform_sae.benchmark --config configs/pilot.toml --output artifacts/pilot-001 --device cpu --threads 1
~~~

The saved reports include per-atom scales and thresholds, candidate scores, channel support, path decisions, family breakdowns and sampled precision-recall curves. Independent matching from the saved detection lists reproduced the hit and extra counts for all 18 arms. The test, training, reference and calibration signal hashes differed across seeds.
