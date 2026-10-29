# JOV final analysis handoff

## Analysis freeze and scope

This handoff uses only the frozen `Canonical_Eye0p80_2026` caches and the completed BA explanatory audit. It includes all 34 participants (S6–S39, including S19), four conditions, 175 samples from −100 to 596 ms, and 5/17/49 convolutional layers for AlexNet/ResNet18/ResNet50. No preprocessing, canonical cache, established statistical setting, or manuscript file was modified.

The only new inferential analysis is an explicitly exploratory, ERP-motivated 250–400-ms ROI analysis for ResNet50–Places365. Its four contrasts form a separate BY family; the canonical 80–200 and 250–350-ms families remain unchanged.

## Task 1: stimulus composition and BA interpretation

### What the allocation audit establishes

- For 33/34 participants, exactly 180 stimuli were presented in each of GA, BA, GD, and BD before artifact rejection.
- S21 has 178 presented GA and 178 presented BA stimuli. The missing identities are good IDs 130 and 230 and bad IDs 392 and 663. No stimulus was fabricated or reassigned. The distracted conditions each retain 180 presented stimuli.
- Within every participant, GA and GD are disjoint and complementary subsets of the 360 good exemplars; BA and BD are disjoint subsets of the 360 bad exemplars. For S21, four expected attended events are absent from the available event/bin history, so the observed union contains 358 rather than 360 identities in each representativeness pool.
- Across participants, attention allocation is centered almost exactly at zero: mean attended-minus-distracted presentation count per image is −0.0056 for both good and bad exemplars.
- Counterbalancing is not exact at the individual-image level. The attended-minus-distracted range is −16 to +14 participants for good images and −22 to +14 for bad images; mean absolute imbalances are 4.64 and 4.42 participants, respectively.
- Scene-category allocation is grossly balanced. Each category contains 60 good and 60 bad images, and category-level mean attended-minus-distracted imbalances range from −0.57 to +1.03 for good exemplars and −1.17 to +0.90 for bad exemplars.
- Accepted stimulus counts are also comparable: GA 177.38, BA 177.26, GD 174.62, and BD 174.41 on average. BA therefore does not have fewer usable stimuli than BD.

### Does composition explain BA versus BD?

It cannot be eliminated as a design limitation because BA and BD contain different, complementary stimulus identities within each participant and the cross-participant identity allocation is only approximately counterbalanced. Thus, participant-level BA−BD contrasts are not within-image contrasts.

The available diagnostics do not support category composition or coarse CNN geometry as the explanation for lower BA RSA:

- BA has *higher*, not lower, participant-specific CNN category structure than BD in all six combinations. Mean BA−BD CNN-category-RSA differences range from `.00779` to `.01120` (`dz=.44–.53`; descriptive CIs in `Tables/BA_BD_geometry_diagnostics.csv`).
- Early EEG category structure is descriptively lower for BA than BD (`mean difference=−.001737`, 95% CI `[−.004380, .000907]`, `dz=−.229`), but its CI includes zero and it was not part of a corrected inferential family.
- Gross category counts and accepted-stimulus counts are comparable.

Therefore, the strongest defensible conclusion is: **stimulus allocation remains a potential identity-level confound, but neither category imbalance, usable-stimulus count, nor measured CNN category geometry explains the BA pattern.** Unmeasured image properties or higher-order pair structure remain possible and cannot be separated from attention with this design.

Source tables:

- `Tables/stimulus_allocation_by_participant.csv`
- `Tables/stimulus_allocation_by_identity.csv`
- `Tables/stimulus_counterbalancing_summary.csv`
- `Tables/BA_BD_geometry_diagnostics.csv`

## Task 2: exploratory N300-aligned ROI

The ResNet50–Places365 250–400-ms sensitivity used the same four contrast definitions and 10,000 participant-level two-sided sign flips as the canonical ROI analysis. BY correction was applied across the four newly introduced tests.

| Contrast | 250–400-ms mean | 95% CI | dz | permutation p | BY q | Canonical 250–350-ms mean |
|---|---:|---:|---:|---:|---:|---:|
| Attention | −.000334 | [−.001562, .000895] | −.095 | .5939 | 1.00 | −.000176 |
| Representativeness | .000136 | [−.001298, .001569] | .033 | .8438 | 1.00 | −.000118 |
| Interaction | .000585 | [−.002207, .003376] | .073 | .6747 | 1.00 | .000929 |
| BA−BD | −.000626 | [−.002364, .001112] | −.126 | .4719 | 1.00 | −.000641 |

No conclusion changes. In particular, extending the N300-aligned window leaves the BA−BD estimate nearly unchanged and does not support attention, representativeness, or their interaction. Because the primary model gave a coherent null sensitivity result, the window was not extended post hoc to the other five combinations.

Outputs:

- `Tables/exploratory_R50P_N300_250_400_ROI.csv`
- `Tables/exploratory_R50P_N300_participant_contrasts.csv`
- `Figures/R50P_N300_ROI_sensitivity.pdf`

## Task 3: evidence for the four research questions

### RQ1 — Architecture and pretraining

| Model | Pretraining | Layers | Peak RSA | Cluster coverage | Clusters | BY cells |
|---|---|---:|---:|---:|---:|---:|
| AlexNet | Places365 | 5 | .012213 | .25333 | 27 | 104 |
| AlexNet | ImageNet | 5 | .012471 | .24700 | 27 | 103 |
| ResNet18 | Places365 | 17 | .012610 | .14275 | 47 | 140 |
| ResNet18 | ImageNet | 17 | .010498 | .13118 | 44 | 31 |
| ResNet50 | Places365 | 49 | .012896 | .13184 | 119 | 287 |
| ResNet50 | ImageNet | 49 | .013476 | .12170 | 107 | 173 |

Peak is the mean of the four condition-specific poststimulus maxima. Coverage is the proportion of condition–layer–time cells from 0–596 ms belonging to significant positive clusters. Peak and coverage differences are descriptive; cluster counts and BY-cell counts scale with layer inventory and are not direct architecture tests.

The only BY-significant pretraining ROI result is ResNet18 BA at 80–200 ms: Places365−ImageNet `Delta rho=.0008838`, 95% CI `[.0003699,.0013976]`, `dz=.6001`, permutation `p=.00210`, BY `q=.04566`. BY was computed within the eight predefined condition-by-ROI delta tests for ResNet18. This is a pretraining effect within BA, not a BA-versus-other-condition result. Its direction and standardized size persist without EEG z-scoring, but the sensitivity result falls just outside correction (`q=.05000`).

Supported: a small, condition- and architecture-specific early ResNet18 pretraining difference. Unsupported: a general Places365 advantage or a global architecture ranking.

### RQ2 — Temporal and layer-wise correspondence

For the primary ResNet50–Places365 analysis:

| Condition | BY cells | Significant clusters | Poststimulus cluster coverage |
|---|---:|---:|---:|
| GA | 171 | 30 | .18735 |
| BA | 4 | 14 | .05265 |
| GD | 40 | 43 | .17075 |
| BD | 72 | 32 | .11660 |

Significant effects are distributed across layers and time rather than confined to a single CNN stage. The envelope of significant clusters is 56–560 ms/layers 7–48 for GA, 88–508 ms/layers 14–48 for BA, 84–528 ms/layers 1–49 for GD, and 60–520 ms/layers 6–49 for BD. These are envelopes containing gaps, not continuous effects. Exact cluster-level start/end times, layer numbers, cluster masses, and corrected p values are in `Tables/primary_R50P_significant_clusters.csv`.

BA has lower descriptive early RSA and fewer suprathreshold cells, but no corrected condition contrast establishes BA as different from the other conditions. Layer-specific condition ROI tests also yield no BY-significant results.

### RQ3 — Attention, representativeness, interaction, and BA

Across all six combinations and both canonical ROIs, no model-level attention, representativeness, interaction, or BA−BD contrast survives the established model-specific BY family of eight tests. No layer-level ROI contrast survives its model-specific family.

BA is nevertheless descriptively distinctive in the early window: its mean RSA is `.00269` across combinations, versus `.00567` for GA, `.00457` for GD, and `.00466` for BD. Its sparse cluster masks are explained principally by smaller means and fewer cluster-forming cells—not fewer valid stimuli or increased participant variability. Differences between masks must not be stated as inferential condition differences.

The 250–400-ms sensitivity reinforces the corrected null conclusion for the primary ResNet50–Places365 condition contrasts.

### RQ4 — BY-FDR and cluster permutation provide complementary evidence

Definitions:

- Point-wise tests: one-sided one-sample t tests against zero, BY-FDR across the complete `layer × condition × 175-time-point` family separately for each model–pretraining combination.
- Cluster tests: one-sided `p<.05` cluster-forming threshold (`t33>1.692`), minimum two adjacent samples, cluster mass `sum(t)`, and 10,000 participant-level sign flips applied once per participant over the entire time course. The null retains the largest positive cluster mass across layers within each condition.

For ResNet50–Places365, 171/171 GA BY cells, 39/40 GD cells, and 63/72 BD cells lie inside significant cluster masks, but these comprise only 12.4%, 3.1%, and 7.4% of the respective cluster-mask cells. BA has only four BY cells; two overlap its cluster mask. Thus, cluster inference identifies temporally extended moderate effects that point-wise BY may not retain, while BY identifies exceptionally strong individual cells. Their nonidentical masks are expected and do not represent a contradiction.

Source: `Tables/primary_R50P_BY_cluster_overlap.csv`.

## Task 4: manuscript figure and table plan

### Main Results

1. **Primary temporal/layer result:** `../Canonical_Eye0p80_2026/Figures/resnet50_places365_time_resolved_RSA.pdf`
2. **ERP-motivated condition ROI figure:** `Figures/R50P_N300_ROI_sensitivity.pdf`
3. **Architecture/pretraining overview:** `Figures/architecture_pretraining_summary.pdf`

Use `Tables/RQ1_architecture_pretraining_summary.csv`, `Tables/RQ2_RQ4_BY_cluster_summary.csv`, `Tables/RQ3_condition_ROI_summary.csv`, and `Tables/RQ1_pretraining_delta_summary.csv` as the numerical sources.

### Discussion

- Emphasize distributed but small EEG–CNN correspondence.
- State that BA mask sparsity is descriptive and driven by lower mean alignment.
- Do not claim an attention or representativeness main effect, interaction, or BA−BD difference after correction.
- Present the ResNet18 BA delta as a narrow pretraining result, not a global Places365 advantage.
- Explain that BY and cluster inference answer complementary questions.

### Appendix

- `Figures/stimulus_counterbalancing_audit.pdf`
- BA audit temporal/mechanism figures
- ResNet18 delta figure
- ResNet50–Places365 point-wise BY t-statistic figure
- Full cluster table, participant ROI table, no-zscore sensitivity, and stimulus-identity allocation table

The complete inventory is `Tables/figure_inventory.csv`.

## Manuscript-ready Results text

> Time-resolved RSA revealed small but spatially and temporally distributed positive EEG–CNN correspondence. For ResNet50–Places365, the four conditions contained 171, 4, 40, and 72 BY-significant layer–time cells and 30, 14, 43, and 32 significant positive temporal clusters for good-attended, bad-attended, good-distracted, and bad-distracted trials, respectively. These mask differences were not interpreted as condition differences. In the predefined ROI analyses, no attention, representativeness, attention-by-representativeness, or bad-attended versus bad-distracted contrast survived BY correction for any model–pretraining combination. An exploratory extension of the N300-aligned ROI from 250–350 to 250–400 ms produced the same conclusion for ResNet50–Places365 (all four BY q=1.00). The sole corrected pretraining ROI effect was observed for ResNet18 in bad-attended trials at 80–200 ms, where Places365 exceeded ImageNet (Delta rho=.000884, 95% CI [.000370,.001398], dz=.60, q=.0457).

## Manuscript-ready Discussion text

> The reduced extent of significant bad-attended clusters reflected weaker mean RSA and fewer cluster-forming layer–time cells rather than fewer valid stimuli or greater between-participant variability. Stimulus allocation was balanced at the category and aggregate levels but not perfectly counterbalanced for every image across participants, and attended and distracted conditions contained complementary image identities within individuals. Consequently, identity-level composition cannot be completely separated from attention. However, bad-attended stimuli did not exhibit weaker CNN category geometry than bad-distracted stimuli, making coarse category structure an unlikely explanation for their lower descriptive EEG–CNN alignment. Because corrected condition contrasts were null, the BA pattern should be treated as descriptive rather than as evidence that attention selectively alters the representation of bad exemplars.

## Supported and unsupported claims

| Status | Claim |
|---|---|
| Supported | EEG–CNN correspondence contains corrected positive temporal/layer structure. |
| Supported | BA has weaker descriptive early RSA and fewer cluster-forming cells. |
| Supported | No canonical condition-factor ROI contrast survives BY correction. |
| Supported | ResNet18 BA shows a small early Places365−ImageNet difference within the canonical analysis. |
| Supported | Point-wise BY and cluster-mass inference provide complementary evidence. |
| Exploratory | The 250–400-ms primary-model sensitivity is consistent with the canonical 250–350-ms null contrasts. |
| Unsupported | BA differs significantly from BD because their significance masks differ. |
| Unsupported | Attention causes selective suppression of bad-exemplar representations. |
| Unsupported | Places365 generally outperforms ImageNet across models and conditions. |
| Unsupported | Architecture cluster/BY counts are directly comparable without considering layer count. |

## Remaining scientific limitations

1. Attention conditions use complementary stimulus identities within participants; counterbalancing is approximate rather than exact per image.
2. S21 has four absent attended events in the available presentation/bin history.
3. Category and CNN-geometry diagnostics cannot rule out unmeasured image-level or pairwise compositional effects.
4. RSA magnitudes are small and strong mechanistic interpretation remains limited by EEG representational reliability.
5. The ResNet18 BA pretraining result lies near the BY decision boundary and is normalization-sensitive.
6. Peak, coverage, cluster count, and BY-cell count are descriptive architecture summaries, not corrected cross-architecture tests.
7. AlexNet–ImageNet retains its documented hybrid RDM provenance: stored `features_0` plus checkpoint-rebuilt `features_3/6/8/10`.

## Reproduction

Run:

```matlab
addpath('RSA_scripts/Canonical_Eye0p80');
Generate_JOV_Final_Handoff
```

The script reads canonical outputs and writes only to `RSA_Outputs/JOV_Final_Analysis_Handoff`.
