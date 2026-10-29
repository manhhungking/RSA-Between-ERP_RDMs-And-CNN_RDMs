# Why does bad-attended have fewer early significant clusters?

Exploratory analysis; all 34 participants, including S19. Generated from the
ResNet50–Places365 participant-level RDM RSA cache and the original ERPsets.
The primary ROI analysis and its nonsignificant findings remain unchanged.

## Direct evidence

In the original time-only cluster output, the number of significant positive
clusters intersecting 80–200 ms was 29 for good-attended, 5 for bad-attended,
26 for good-distracted, and 28 for bad-distracted. These counts are descriptive
properties of separately thresholded maps. A difference in counts is not a
test of a between-condition difference.

Across all 49 layers and 80–200 ms, mean RSA was 0.005066 (GA), 0.002483
(BA), 0.004539 (GD), and 0.004241 (BD). The corresponding mean
between-participant standard deviations were 0.010982, 0.010100, 0.010728,
and 0.010726. BA thus had lower mean RSA, but did **not** have larger
between-participant SD. At the original one-sided cluster-forming threshold,
the number of positive suprathreshold layer-time cells in the early window was
1158, 603, 1112, and 1080 respectively. The longest positive runs were 124,
120, 124, and 116 ms. BA's shorter count of significant clusters is therefore
most directly associated with a lower average signal and fewer above-threshold
cells, rather than a globally higher SD or an absence of all sustained runs.
Cluster mass and significance also depend on the detailed time/layer pattern;
these descriptive summaries do not uniquely explain each cluster.

For the directly paired BA−BD ROI contrast, the participant mean difference
at 80–200 ms was −0.001758; 24 of 34 participants had BA < BD. The
prespecified model-level sign-flip analysis gave two-sided
`p_perm = 0.057394` and BY-adjusted `q = 0.62396` across eight primary tests.
Its bootstrap 95% interval is in the workbook; its possible exclusion of zero
does not override the multiplicity-corrected permutation result. The
attention × representativeness interaction also failed BY correction.

An additional exploratory 10,000-flip cluster test used all 0–596-ms samples,
49 convolutional layers, and both contrasts (BA−BD and interaction). Clusters
were formed at a two-sided pointwise p < 0.05, with at least two adjacent
4-ms samples in one layer. Cluster mass was the sum of absolute signed
t-statistics. Every permutation flipped each participant's entire time course
once, preserving temporal dependence. The null statistic was the largest
cluster mass over **both signs, both contrasts, all layers, and all times**.
This is one exploratory family. The smallest corrected cluster p-value was
0.3417 for the interaction; the smallest for BA−BD was 0.5487. No direct
cluster survived familywise correction. Cluster boundaries are threshold
boundaries, not estimates of neural effect onset or offset.

## Data quality and sampling

BA contained a mean of 177.06 valid images per participant and BD 174.32;
the paired difference was +2.74 images (`p = 0.148`, descriptive t-test).
ERP `ntrials.accepted` matched these valid-image counts. The BA−BD difference
in rejected-trial fraction averaged −0.0155 (`p = 0.140`). Hence the observed
BA reduction is not explained by BA having fewer usable images or more
rejected trials on average. S19 was retained: BA had 166 accepted images and
BD 111, an influential imbalance that warrants transparent reporting.

Within each participant, the stimulus IDs in the four conditions do not
overlap. Across participants the same image is assigned to attention
conditions at different rates; the stimulus-allocation sheet reports a mean
absolute attended-minus-distracted imbalance of 4.50 assignments per image
(range 0–20). This establishes a potential image-sampling confound; it does
not establish that composition *caused* the BA pattern. The ROI cache does
not contain independent trial repetitions or stimulus-level RSA contributions,
so independent split-half neural reliability and balanced image resampling
cannot be recovered from it. Alternating adjacent time bins share strongly
autocorrelated EEG signal and are not a neural noise ceiling. Category-level
balance, image luminance/contrast, and CNN geometry of the allocated subsets
have not been verified here. Those require a validated image-ID-to-category
manifest plus stimulus-level ERP/CNN RDM recomputation.

## Competing explanations

| Explanation | Assessment | Evidence and missing discriminator |
| --- | --- | --- |
| Lower BA mean correspondence | Supported descriptively | BA mean and positive threshold crossings are lower; direct corrected BA−BD inference is nonsignificant. |
| Larger between-participant variance | Unsupported as a global early-window explanation | BA mean SD is slightly lower than BD; local layer-time variance may still matter. |
| Less temporal continuity | Partially supported | BA has fewer above-threshold cells and significant clusters, but its longest early suprathreshold run is comparable. |
| Statistical thresholding | Supported | Separately significant maps differ while corrected direct contrasts do not. |
| Temporal redistribution | Unresolved | BA shows later structure, but no corrected direct temporal cluster; a time-resolved replication is needed. |
| Stimulus composition and CNN geometry | Unresolved | Condition images are disjoint; category/low-level/geometry matching needs stimulus metadata and new RSA calculations. |
| Neural reliability | Unresolved | Need independent trials or repeat-image data for a noise ceiling. |
| Representational reweighting | Unresolved | Need models of task-relevant features or the same images under both attention states. |

## Journal of Vision wording (draft, not inserted into manuscript)

**Results.** In the ResNet50–Places365 analysis, bad-attended scenes showed
fewer significant positive early EEG–CNN RSA clusters than the other
conditions. Mean RSA across 49 layers at 80–200 ms was 0.00248 for
bad-attended and 0.00424 for bad-distracted scenes, whereas the corresponding
between-participant SDs were 0.01010 and 0.01073. Bad-attended scenes also
yielded fewer early suprathreshold layer–time cells (603 versus 1080). However,
the participant-level bad-attended minus bad-distracted ROI contrast did not
survive BY correction (`p_perm = 0.0574`, `q_BY = 0.6240`, N = 34). In an
exploratory cluster test correcting jointly across time, layers, signs, and
the two contrasts, neither this difference nor the attention by
representativeness interaction produced a significant cluster (smallest
corrected p-values 0.549 and 0.342, respectively).

**Discussion.** The smaller number of bad-attended clusters is consistent
with its lower observed EEG–CNN correspondence and fewer values crossing the
cluster-forming threshold; it does not, by itself, demonstrate an attentional
reduction in the neural representation of atypical scenes. The direct
participant-level comparisons did not establish a reliable attention effect
or interaction after correction. This finding concerns similarity to a
specific CNN feature space, rather than the presence of scene information or
recognition performance in the EEG. In particular, an ERP amplitude contrast
such as the N300 indexes a different property of the neural response from the
geometry measured by RSA. Center et al. (2024) reported that N300 sensitivity
to real-world statistical regularity persists under distraction; the present
RSA pattern is compatible with that result. Differences in image assignment,
CNN geometry of the selected images, and independent neural measurement
reliability remain unresolved. A decisive experiment would present the same
good and bad scene images to every participant under both attention tasks,
collect repeated trials for independent noise-ceiling estimates, and compare
matched stimulus-level RDMs while controlling scene category and low-level
image statistics.

**References for interpretation.** Center, Federmeier, & Beck (2024),
*Journal of Cognitive Neuroscience*, 36, 1715–1740,
https://doi.org/10.1162/jocn_a_02181; Center et al., *The N300: An Index for
Predictive Coding of Complex Visual Objects and Scenes*,
https://pmc.ncbi.nlm.nih.gov/articles/PMC8171016/; *Dynamics of scene
representations in the human brain revealed by magnetoencephalography and
deep neural networks*, https://pmc.ncbi.nlm.nih.gov/articles/PMC5542416/.

## Reproduction

Run `RSA_scripts/Condition_ROI/Diagnose_Bad_Attended_Clusters.m` and
`RSA_scripts/Condition_ROI/Audit_BA_BD_Trial_Quality.m` in MATLAB R2023a.
The PNG/PDF, direct cluster table, condition diagnostics, legacy cluster
summary, and trial-quality table in this folder are exploratory outputs.
