# Stage I CPU Smoke Test

**17 December 2026.** This is a synthetic integration check. The experiment used a single seed and a deliberately small optimization budget. No TUEV recordings or annotations were read.

## Setup

Run `configs/smoke.toml`, seed 0, on CPU with one PyTorch thread. Use Python 3.12.13, PyTorch 2.7.1, NumPy 1.26.4 and SciPy 1.17.1. Each split has four independent simulated patient groups with six 5 s bags per group, 22 channels and 250 Hz. There are 28 planted events on the test side. The dictionary contains four foreground and four reference atoms of length 64. Two epochs of three minibatches each give six updates and only reach 40% of the target bag weight.

The 21 unit and integration tests passed. They check the numerical contract, candidate assignment and file generation. They do not impose a minimum learned recovery score. Model quality must be judged independently.

## Results

| Dictionary | Foreground similarity | Recovered templates | All proposals | Matched events | Precision | Hits with top 3 per bag |
|---|---:|---:|---:|---:|---:|---:|
| Frozen start | 0.607 | 0/4 | 3,098 | 22/28 | 0.71% | 0/28 |
| Known templates | 1.000 | 4/4 | 2,865 | 28/28 | 0.98% | 17/28 |
| Trained without target events | 0.602 | 0/4 | 3,098 | 23/28 | 0.74% | 0/28 |
| Trained with target events | 0.604 | 0/4 | 3,105 | 23/28 | 0.74% | 0/28 |

Each dictionary is evaluated against identical held-out signals with events. The trained null and full model receive identical initial atoms from the target-free copy. The primary shape flag requires both similarity ≥0.80 and improvement ≥0.20 above the paired null, evaluated per template with distinct assigned atoms.

| Template | Learned | Null | Closest unplanted decoy |
|---|---:|---:|---:|
| Spike with after-wave | 0.465 | 0.462 | 0.477 |
| Damped oscillation | 0.557 | 0.556 | 0.583 |
| Biphasic transient | 0.772 | 0.771 | 0.753 |
| Burst | 0.621 | 0.620 | 0.598 |

## Interpretation

**No planted family met the recovery criterion in this check.** The biphasic shape looked relatively convincing by absolute similarity, yet a dictionary trained without any planted events scored within about 0.001 of it. The unbudgeted event recall looks high because the model proposes thousands of peaks in two minutes of simulated signal. Even the dictionary given the four exact waveforms has low precision at a positive margin threshold.

After seeing the first run's proposal count, we added exploratory top-one and top-three diagnostics. The same tiny smoke run was repeated with unchanged model, data and seed. Saved dictionary arrays and all previously defined numeric metrics were identical. At three candidates per 5 s bag, all arms produced 72 proposals. Only the known-template arm retrieved planted events, with 17 hits. This diagnostic uses the same seed twice and therefore supplies no independent replication.

The longer, three-seed pilot remains pending. Compare the learned, frozen, null and shape-only results using a fixed budget chosen in advance. Inspect the oracle at the same budget. The smoke result gives no basis for a TUEV recovery claim.

## Artifacts

The local results directory `artifacts/cpu-smoke-002/` holds the scored run, its manifest and the figure `alignment.png`. Run `cpu-smoke-001` predates budgeted scoring. Results are excluded from the portable source archive. Running the commands in [the project README](../README.md) creates a new independent output path.
