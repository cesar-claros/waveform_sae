# Contrastive Objectives for Waveform Recovery

**CPU pilot, 17 December 2026.** Synchronizing evidence across channels helped the model put weight near the planted events. Experiment E gave the largest average waveform similarity gain over its target-free control (+0.059). **All five methods recovered zero of twelve waveform and seed combinations** under the original rule. At the calibrated cutoff the best trained dictionary found 6 of 336 held-out events, tying the frozen start. These results support further synthetic work before testing on TUEV.

![Training alignment, excess waveform similarity by seed, and event counts at calibrated cutoffs](objectives.png)

## What changed

The original SAE is A, saved as `learned`. All five methods share the encoder, sparse competition, tied decoder and [detector](Calibrated%20Event%20Selection.md) at inference. Only configurations with a `[contrast]` section run B–E. The [paired objectives](../src/waveform_sae/contrast.py) use the correlations available before sparse competition.

| Arm | How a bag scores | Objective and trainable atoms |
|---|---|---|
| A | Hard maximum over all marked channels, atoms and centers | Original absolute signed margin, patch loss and diversity, both banks |
| B | Same hard maximum on equal numbers of marked channels per pair | Relative margin, patch loss and diversity, both banks |
| C | Soft pooling over channel, atom and center combinations | Same objective as B |
| D | Average across channels at each shared atom and center, then soft pooling | Same objective as B |
| E | Same pooling as D | Pretrain references on explicit negatives and freeze them. Train foreground with ranking and foreground diversity only |

**Pair construction.** Each simulated patient contributes three positives and three explicit negatives (ocular activity, artifact and background). Each epoch pairs them one-to-one within patient using a random permutation. For each pair, draw a shared channel count uniformly from one through the smaller mark count, capped at three. Sample channels without replacement within each mark. Both searches cover 250 centers. B–E and their controls reuse the same pair and channel draws. The sampler requires balanced synthetic strata and complete windows.

**Shape evidence.** Let $y_{ict}$ be a centered, locally normalized patch and $\rho_{ikct}=d_k^\top y_{ict}$ its correlation with a centered unit atom. For foreground atom $k$ and reference bank $R$, use

$$
u_{ikct}=\rho_{ikct}^2-\max\left(\lambda^2,\max_{r\in R}\rho_{irct}^2\right),
\qquad \lambda=0.60.
$$

Squaring measures the fit improvement from optimizing a signed gain on a unit atom. Each channel can flip polarity independently. A and B take a maximum over their respective search sets. C pools the individual scores. D and E pool the channel means $\bar u_{ikt}=h^{-1}\sum_{c\in C_i}u_{ikct}$, so multiple selected channels must support the same atom and time to give a high average. The soft pooling operator is

$$
S(v)=\tau_p\log\left(\frac{1}{|v|}\sum_j e^{v_j/\tau_p}\right),
\qquad \tau_p=0.03.
$$

Its derivative gives a probability distribution over candidate alignments. The division by the candidate count removes an additive search-size term. Matching search sizes also limits differences in how many chances each bag has for a large accidental correlation.

**Training losses.** Write $P$ for the original average over marked patches of $\tfrac12(\|y\|^2-[\max_k|\rho_k|-\lambda]_+^2)$, and $D(W)$ for the [shifted duplicate penalty](../src/waveform_sae/losses.py) above 0.90 similarity. Let $F$ denote the foreground bank. A uses a separate penalty for each bag with sign $s_i\in\{-1,+1\}$. B–E rank positive and negative bag scores within each pair. With $T=0.03$ and $\Delta=0.05$,

$$
\begin{aligned}
L_{\rm abs} &= \mathbb{E}_i\,T\log(1+\exp((\Delta-s_i S_i)/T)),\\
L_{\rm pair} &= \mathbb{E}_{(+,-)}\,T\log(1+\exp((\Delta+S_- - S_+)/T)),\\
L_A &= P+\beta_e L_{\rm abs}+0.05D(F\cup R),\\
L_{B,C,D} &= P+\beta_e L_{\rm pair}+0.05D(F\cup R),\\
L_E &= L_{\rm pair}+0.05D(F),
\qquad \beta_e=0.10\min(e/5,1).
\end{aligned}
$$

For the pair loss the two score derivatives have opposite signs and equal magnitude $\sigma((\Delta+S_- - S_+)/T)$. With both scores at 0.30 this is 0.841. A's positive slope magnitude there is just 0.00024. Ranking keeps the positive signal alive when both bags score well. A nuisance peak can still win the search.

B–D retain every marked channel for $P$, including channels omitted from ranking. E first minimizes the reference-only patch loss on the 96 explicit negatives per seed for 20 epochs (120 extra steps). E and its control use those identical pretrained references. During foreground fitting E removes $P$, restricts diversity to $F$ and gives ranking unit weight from the start. **D versus E changes several factors together**, including total compute. It cannot isolate the contribution of pretraining.

## Study design

The [CPU commands](../README.md#reproduce-the-comparison-on-cpu) run the checks in order. The environment used Python 3.12.13, PyTorch 2.7.1, NumPy 1.26.4 and SciPy 1.17.1.

1. All 39 tests passed. The [two-epoch smoke run](../configs/contrast_smoke.toml) completed 12 evaluations on seed 0. The oracle found 19 of 28 events. A–E found zero. The four original dictionaries, base detections and thresholds matched the previous smoke run. With only four foreground slots the smoke oracle already contains just the planted shapes.
2. The [pilot](../configs/contrast_pilot.toml) then ran on three local CPU workers with one thread each. Fresh seeds 21, 22 and 23 each had 32 simulated training patients and 16 independent test patients. Each provided six five-second segments at 250 Hz on 22 channels. The base field had six synchronous channels, three marked for training, at nominal multichannel signal level 8.
3. Each trained dictionary began from the same target-free training snippets within a seed. There were 16 foreground and 16 reference atoms of length 64. Each foreground fit used Adam at 0.001 for 20 epochs, 32 segments per batch and 120 updates. No rows needed revival. The final epoch determined each dictionary used for testing.
4. Each A–E fit has its own trained control (`null` or `B_null` through `E_null`). The control removes targets while retaining nominal labels, nuisance activity, background and random schedule. All methods see identical held-out signals. The frozen start and two oracles bring the total to 13 dictionaries per seed. The strict oracle uses only four exact foreground templates. The larger oracle also has 12 distractor slots. Both retain the same reference bank.
5. The encoder scans all 250 centers of the marked second with 31 real samples of preceding context and 32 following it. Fitting receives weak marks. Exact injection times and target identities enter evaluation only. Event detection scans the entire five-second segment without marks, including repeated discharges outside the training second.

The [per-seed CSV](contrast-pilot.csv) retains selected columns directly from `summary.json` for all 39 evaluations. The raw run folders also retain configuration, source hashes, dictionaries, event records, training traces, diagnostics and calibrated decisions. The [earlier pilot](Synthetic%20Pilot.md) used different seeds. A was rerun here to support paired comparisons.

## What the model learned

### Training signal and timing

The [diagnostic replay](../src/waveform_sae/diagnostics.py) uses all training bags and a fixed channel draw reserved for measurement. For each sign it sums the bag-term foreground gradients, projects onto the tangent space of centered unit atoms and takes the norm. The table shows the median negative-to-positive norm ratio over seeds at the final loss weights. Patch and diversity gradients are excluded. E starts after reference training.

The time weight is one-hot for A and B. For C–E it is the soft pooling derivative summed over candidates at each time. We average positive weight within 12 samples (48 ms) of the true central injection without correcting for atom lag. The shuffled comparison averages each positive bag's weights against every other positive bag's center. These percentages measure training alignment.

| Arm | Gradient ratio, start → end | Near event, start → end | Shuffled, end |
|---|---:|---:|---:|
| A | 6,638 → 1,771 | 6.6% → 9.7% | 10.0% |
| B | 0.964 → 0.992 | 5.9% → 8.7% | 9.0% |
| C | 1.059 → 0.964 | 6.9% → 9.5% | 9.5% |
| D | 1.122 → 0.891 | 20.4% → 25.0% | 13.1% |
| E | 0.904 → 1.004 | 18.3% → 23.0% | 13.2% |

B balanced the two contributions, yet B and C finished close to shuffled timing. The step from A to B changes both the loss and the channel sampling. D and E placed more weight near injections. Much of that advantage was present at initialization. D already assigned 20.4% near the true times versus 12.3% shuffled. The simulator favors synchrony because the base case has zero interchannel delay.

### Waveform recovery

Match the four targets one-to-one to distinct atoms by maximum total absolute correlation, allowing zero-filled shifts up to 16 samples with no overlap renormalization. A match must reach **0.80 similarity and a 0.20 advantage over the matched control** for the same family, seed and bank. The table averages each seed's four foreground scores. Spread is the sample standard deviation of the three paired gains.

| Arm | Similarity | Control | Mean gain ± SD | Gain by seed 21 / 22 / 23 | Recovered |
|---|---:|---:|---:|---|---:|
| A | 0.744 | 0.735 | 0.010 ± 0.002 | 0.008 / 0.012 / 0.009 | 0/12 |
| B | 0.737 | 0.718 | 0.019 ± 0.007 | 0.024 / 0.011 / 0.022 | 0/12 |
| C | 0.743 | 0.716 | 0.027 ± 0.013 | 0.031 / 0.013 / 0.037 | 0/12 |
| D | 0.761 | 0.709 | 0.051 ± 0.014 | 0.042 / 0.068 / 0.044 | 0/12 |
| E | 0.771 | 0.711 | 0.059 ± 0.018 | 0.055 / 0.079 / 0.044 | 0/12 |

E exceeded its control for all 12 matches. Its largest single gain was 0.149 for the damped oscillation at seed 22. E's mean similarity increased by 0.026 relative to A while its control fell by 0.023. Both changes contribute to the larger gap. Searching the full 32-atom bank also gave zero recoveries for every trained method.

The rule is demanding. A control above 0.80 makes a 0.20 gain impossible even with an exact template. This affected four cases for A and one for E. The exact 16-slot oracle itself passes only 8/12. However, even the largest observed gain from A–E fell short of 0.20. Only seven E matches beat the closest unplanted decoy. All three E matches above 0.80 similarity were closer to a decoy. For example, the seed 21 biphasic match scored 0.904 against the target and 0.914 against a decoy.

![All twelve aligned waveforms with the original SAE, experiment E, the matched E control, and the planted templates](waveforms-E.png)

Each panel shows the assigned atom after correcting sign and lag. A delta compares E with its own control. For seed 21 the spike match follows the broad after-wave and misses much of the sharp deflection. The two E curves for the seed 23 biphasic shape nearly coincide.

## What the detector found

Each seed provided 112 planted events over eight test minutes. The detector used independent target-free signals for reference scaling (10 minutes) and joint calibration (30 minutes) for each dictionary. The calibration budget was one false detection per minute. All unmatched proposals on the test stream count as extras, including those in positive segments. A hit requires the assigned family and a one-to-one match within 12 samples after lag correction.

The two ranking columns count hits **before calibration** at a budget of three candidates per five-second segment, 864 candidates per method. Anchor uses the strongest channel. Sum combines up to three distinct channel margins. The calibrated detector can abstain. Precision and recall here pool counts across seeds. The generated `summary.md` averages per-seed metrics.

| Dictionary | Anchor hits | Sum hits | Calibrated hits / detections | Precision | Recall | Extras/min |
|---|---:|---:|---:|---:|---:|---:|
| A | 9 | 35 | 4 / 25 | 16.0% | 1.19% | 0.88 |
| B | 13 | 39 | 4 / 26 | 15.4% | 1.19% | 0.92 |
| C | 17 | 41 | 6 / 30 | 20.0% | 1.79% | 1.00 |
| D | 14 | 43 | 3 / 34 | 8.8% | 0.89% | 1.29 |
| E | 13 | 48 | 4 / 28 | 14.3% | 1.19% | 1.00 |
| A control | 9 | 35 | 4 / 22 | 18.2% | 1.19% | 0.75 |
| B control | 6 | 11 | 3 / 21 | 14.3% | 0.89% | 0.75 |
| C control | 3 | 15 | 2 / 19 | 10.5% | 0.60% | 0.71 |
| D control | 6 | 24 | 1 / 22 | 4.5% | 0.30% | 0.88 |
| E control | 10 | 28 | 0 / 18 | 0% | 0.00% | 0.75 |
| Frozen start | 9 | 28 | 6 / 26 | 23.1% | 1.79% | 0.83 |
| 16-slot oracle | 166 | 240 | 209 / 236 | 88.6% | 62.20% | 1.12 |
| Four-template oracle | 209 | 265 | 257 / 297 | 86.5% | 76.49% | 1.67 |

A and its control found the same four events. C found 4, 1 and 1 by seed. Its count equaled the frozen start, with just one hit in common. E found 3, 1 and 0. None of A–E detected any of the 84 spike-with-after-wave events at the calibrated cutoff.

With no ranking or cutoff E produced 134,266 candidate groups for 286 hits, about 0.21% precision. Summing channel margins found 48 hits at the fixed review budget versus 35 for A and 28 for E's control. At the calibrated cutoff E and A each found four. The oracle results show that the same detector can retrieve many events when the shapes are exact. The large candidate list and weak shape specificity both matter.

### Focal events and placement

Each column below covers 336 events with the same test backgrounds, fitted models and cutoffs. The one- and two-channel probes keep the nominal multichannel signal level fixed, so per-channel gains change. The signed placement probe uses six channels with random channel polarities. It samples the central event across the full annotated second and forces both endpoints in the first two positive bags of each seed. Counts include surrounding train repetitions.

| Dictionary | One channel | Two channels | Six channels, base | Signed placement |
|---|---:|---:|---:|---:|
| A | 0 | 1 | 4 | 1 |
| B | 0 | 0 | 4 | 0 |
| C | 0 | 0 | 6 | 1 |
| D | 0 | 0 | 3 | 0 |
| E | 0 | 0 | 4 | 2 |
| 16-slot oracle | 17 | 27 | 209 | 35 |
| Four-template oracle | 80 | 70 | 257 | 62 |

The signed probe changes both polarity and timing, so it cannot isolate a boundary effect. Squared correlation handles a sign flip of a full patch. Flipping only the injected component against fixed background changes the observed patch. Even the exact templates lose many hits. On seed 23 the focal thresholds of the spike-matched atoms for B and E were 0.6410 and 0.6414, exceeding the theoretical margin ceiling of $1-0.60^2=0.64$. The multichannel path could still fire. No cutoffs were retuned.

## Decision

Keep A as the reference and carry D forward as the simplest way to test synchrony. Three seeds and very few correct detections give little basis for ranking the trained methods by calibrated recall. A useful follow-up would separate frozen initialization from reference pretraining, hold ranking weight and diversity fixed while toggling the patch term, and test timing and polarity independently. Use fresh seeds and retain matched controls. This study used synthetic signals only.
