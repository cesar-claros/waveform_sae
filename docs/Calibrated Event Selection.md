# Calibrated Event Selection

## Ranking and acceptance

The encoder uses the same sparse threshold of 0.60 during training and scanning. [Grouping](../src/waveform_sae/recovery.py) retains one peak per contributing channel for the same atom within five samples of a fixed anchor. A positive margin makes a group eligible for review.

Let $g_{(1)} \geq \ldots \geq g_{(m)}$ be the margins in a group $G$ of size $m$. For a fixed review budget, compare the anchor score $A$ with the sum $S$ on identical groups. The default cap $q$ is three.

$$
A(G)=g_{(1)},\qquad S(G)=\sum_{j=1}^{\min(q,m)} g_{(j)}.
$$

The [detector](../src/waveform_sae/selection.py) allows a focal peak with any number of neighbors. Its multichannel path requires at least two channels. Each accepted group appears once. There is no minimum number of detections per segment.

## Calibrating each dictionary

Each model sees the same two independent streams of five-second target-free windows per seed. The simulator draws pure background, ocular interference and artifacts with equal probability. The streams use separate random draws from model training, matched-filter amplitude calibration and evaluation. The detector sees the signal alone.

1. **Estimate score scales.** For each foreground atom $k$ and path, take the maximum score in each reference window. Use zero for an absent path. Let $a_k,b_k$ be the empirical 90th percentiles of these maxima for the focal and multichannel paths. Use the higher order statistic when between values. A zero scale disables that path for that atom and appears as `null` in the report.
2. **Compute a joint score.** Scale the scores before comparing across atoms or paths. For group $G$ assigned to atom $k$, use the maximum below, omitting disabled paths and using zero if both are disabled.

$$
Z(G)=\max\left(\frac{A(G)}{a_k},\ \mathbf{1}_{m\geq 2}\frac{S(G)}{b_k}\right).
$$

3. **Calibrate the joint cutoff.** On a second stream of $N$ windows, take the highest $Z$ per window over every atom and both paths. Empty windows contribute zero. For a requested rate $r$ false detections per minute, set $\alpha=5r/60$. The window cutoff is the $\lceil(N+1)(1-\alpha)\rceil$-th smallest maximum. Configurations with too few windows for this rank are rejected.
4. **Limit repeated alarms.** Let $B=\lfloor N\alpha\rfloor$. The count cutoff is the $(B+1)$-th highest group score across calibration windows, or zero when there are at most $B$ groups. Use the larger of the count and window cutoffs as $t$.
5. **Freeze and apply.** Require $Z(G)>t$, rejecting ties. This corresponds to a focal cutoff $t a_k$ or a multichannel cutoff $t b_k$. Order accepted groups by decreasing $Z$. No target times, family assignment or test labels enter calibration.

The finite-sample rank controls the chance of any alarm in one new exchangeable target-free window. The count constraint sets an empirical cap on the calibration stream. A distribution shift, repeated alarms or confusion between planted families can raise the measured test rate. Neither constraint guarantees a future count per minute. Calibration is specific to the model, grouping rule, channel geometry, window duration and nuisance distribution.

| Setting | Reference windows | Calibration windows | Calibration minutes | Target per minute |
|---|---:|---:|---:|---:|
| Smoke | 48 | 96 | 8 | 1 |
| Pilot, stress and long | 120 | 360 | 30 | 1 |

The channel cap, window counts, quantile and target are configurable in `[detection]`. The pilot includes the larger oracle with extra foreground competitors and a second oracle restricted to the four true foreground templates. Both retain the same reference atoms. When computing the shape excess for the restricted oracle, the corresponding null comparison uses the first four foreground slots and the same number of reference slots.

## Using the detector

For a frozen model, supply three disjoint tensors of five-second windows with shape `(N, 22, 1250)`. The first two contain nuisance signals only. Their window counts must match the configuration. The following example uses the smoke settings.

~~~python
from waveform_sae import DetectionConfig, calibrate
from waveform_sae.evaluation import scan

cfg = DetectionConfig()
model.eval()
detector = calibrate(
    scan(model, reference_signals, batch_size=8),
    scan(model, calibration_signals, batch_size=8),
    model.config.foreground,
    cfg,
)
detections = [detector.select(bag) for bag in scan(model, test_signals, batch_size=8)]
~~~

## CPU smoke results on 17 December 2026

The [smoke configuration](../configs/smoke.toml) used seed 0, one CPU thread, Python 3.12.13, PyTorch 2.7.1, NumPy 1.26.4 and SciPy 1.17.1. The 31 tests passed. The saved synthetic run took about six seconds for one cell. Use the [cluster check command](../README.md#cluster-quick-start) to reproduce it in a fresh directory.

All original dictionary arrays, input hashes and uncalibrated retrieval metrics matched the [earlier smoke run](CPU%20Smoke%20Test.md). This reuses the same examples used to develop the ranking. It provides a regression check with no independent estimate of generalization.

| Oracle rule | Returned | Hits / 28 | Precision | Recall |
|---|---:|---:|---:|---:|
| Positive margins | 2,865 | 28 | 0.98% | 100% |
| Strongest channel, up to three per segment | 72 | 17 | 23.6% | 60.7% |
| Summed margins, up to three per segment | 72 | 21 | 29.2% | 75.0% |
| Joint calibrated detector | 22 | 19 | 86.4% | 67.9% |

Only the middle two rows share a review budget. Calibration accepted seven false detections in eight minutes of independent negatives. The two-minute test stream contained three extras, or 1.5 per minute. All three occurred in target-bearing segments. The one minute of target-free test segments produced zero alarms.

| Planted channels | Focal-only hits | Multichannel-only hits | Hits on both paths | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 1 | 7 | 0 | 0 | 77.8% | 25.0% |
| 2 | 1 | 1 | 5 | 77.8% | 25.0% |
| 6 | 0 | 18 | 1 | 86.4% | 67.9% |

The support probes reuse the same test backgrounds, times, dictionary and cutoffs. The simulator holds the nominal multichannel signal level fixed as support changes. The focal rule recovered seven isolated-channel events but missed the other 21. Both the one- and two-channel probes missed all seven biphasic targets. More independent recordings are needed to characterize this weakness.

The learned arm returned one false detection, with zero event hits and zero of four shapes meeting the recovery criterion. The frozen and trained-null arms abstained throughout the base test. Six optimizer updates provide little evidence about how the model will perform after longer training. These results concern synthetic signals only.
