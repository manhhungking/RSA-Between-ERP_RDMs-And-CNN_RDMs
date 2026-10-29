# Bad-attended RSA explanatory audit

## Scope and decision

This audit uses the frozen `Canonical_Eye0p80_2026` RSA caches for all 34 participants, all four conditions, all 175 time points, and all 142 CNN layers across AlexNet, ResNet18, and ResNet50 pretrained on Places365 or ImageNet. No canonical cache, preprocessing parameter, statistical definition, or manuscript file was changed.

**Conclusion.** Bad-attended (BA) has descriptively weaker early EEG–CNN RSA and consequently fewer suprathreshold layer–time cells and significant clusters. The pattern is not explained by fewer valid stimuli or larger between-participant variability. However, none of the predefined BA-versus-bad-distracted (BA−BD) contrasts survives BY correction. Therefore, the canonical analysis supports a sparse BA significance pattern, but not an inferential claim that BA differs from the other conditions.

## Quantitative profile

### Early RSA (80–200 ms)

| Model | Pretraining | GA mean [95% CI] | BA mean [95% CI] | GD mean [95% CI] | BD mean [95% CI] |
|---|---|---:|---:|---:|---:|
| AlexNet | Places365 | .00675 [.00416, .00933] | .00343 [.00111, .00575] | .00506 [.00293, .00718] | .00580 [.00377, .00782] |
| AlexNet | ImageNet | .00696 [.00431, .00960] | .00336 [.00112, .00561] | .00503 [.00299, .00707] | .00526 [.00327, .00725] |
| ResNet18 | Places365 | .00537 [.00357, .00717] | .00260 [.00080, .00441] | .00457 [.00263, .00652] | .00450 [.00266, .00634] |
| ResNet18 | ImageNet | .00487 [.00304, .00670] | .00172 [.00008, .00336] | .00467 [.00249, .00685] | .00393 [.00214, .00571] |
| ResNet50 | Places365 | .00500 [.00332, .00668] | .00266 [.00111, .00421] | .00439 [.00263, .00615] | .00409 [.00247, .00571] |
| ResNet50 | ImageNet | .00505 [.00328, .00683] | .00236 [.00071, .00401] | .00471 [.00274, .00669] | .00440 [.00265, .00616] |

Across the six combinations, BA averages `rho = .00269`, compared with `.00567` for GA, `.00457` for GD, and `.00466` for BD. BA is the lowest early condition in all 5 AlexNet layers, all 17 ResNet18 layers, 42/49 ResNet50–Places365 layers, and 48/49 ResNet50–ImageNet layers.

The predefined BA−BD early contrasts are consistently negative (`mean difference = −.00143` to `−.00236`; paired `dz = −.235` to `−.387`) but none survives the established BY correction. Two uncorrected 95% CIs exclude zero, but these do not license new claims because the corrected contrast family is the prespecified inferential standard.

### Why the BA cluster masks are sparse

| Model–pretraining | BA early cluster-forming cells | GA | GD | BD | BA significant poststimulus coverage |
|---|---:|---:|---:|---:|---:|
| AlexNet–Places365 | .503 | .961 | .774 | .819 | .0507 |
| AlexNet–ImageNet | .490 | .936 | .774 | .787 | .0453 |
| ResNet18–Places365 | .433 | .753 | .721 | .750 | .0392 |
| ResNet18–ImageNet | .247 | .774 | .714 | .704 | 0 |
| ResNet50–Places365 | .418 | .784 | .715 | .700 | .0527 |
| ResNet50–ImageNet | .383 | .789 | .748 | .728 | 0 |

The BA participant-level standard deviation averaged across layer–time cells is `.00989–.01146`, slightly *lower* than the corresponding values for most other conditions (`approximately .0105–.0120`). Thus, the reduced t statistics arise mainly from smaller group means, not excess between-participant variance. Significant BA cells, when present, are concentrated early: for example, AlexNet–Places365 has 18 BA significant cells at 0–200 ms, 20 at 204–400 ms, and none at 404–596 ms. Absence of a cluster in BA and presence in another condition must not be interpreted as a significant difference between conditions.

### Valid stimuli and stimulus composition

Mean valid stimulus counts are GA `177.38`, BA `177.26`, GD `174.62`, and BD `174.41`; BA is therefore not disadvantaged by fewer valid stimuli. Category counts are also grossly balanced across conditions. Within each participant, attended and distracted sets contain complementary stimulus identities, so stimulus composition can still affect representational geometry even when counts are balanced.

CNN category structure is much weaker for bad than good exemplars across every architecture and pretraining source. For example, participant-specific category RSA for AlexNet–Places365 is GA `.3895`, GD `.3792`, BA `.1833`, and BD `.1721`; the same pattern holds for ResNet18 and ResNet50. This supports a representativeness-related explanation for the general bad-versus-good attenuation. It does **not** explain BA specifically, because BA CNN category structure is slightly stronger than BD. Canonical early EEG category structure is weaker for BA (`.00146`) than BD (`.00320`), which is a plausible descriptive contributor but was not a prespecified causal test.

## ResNet18 BA pretraining difference

The only canonical BY-significant pretraining contrast is ResNet18 BA at 80–200 ms:

- Places365 − ImageNet `Delta rho = .0008838`
- 95% participant CI `[.0003699, .0013976]`
- paired `dz = .6001`
- sign-flip `p = .00210`
- BY `q = .04566`

The correction family contains the eight predefined condition-by-ROI delta tests within ResNet18. The effect agrees closely with the matched legacy estimate (`Delta rho = .0008807`, `q = .04131`). It means that ResNet18–Places365 aligns slightly more strongly than ResNet18–ImageNet *within BA* in this early ROI. It is neither a BA-versus-other-condition test nor evidence for an attention-by-representativeness interaction.

In the no-z-score sensitivity arm, the effect remains positive and of similar standardized magnitude (`Delta rho = .002586`, 95% CI `[.000964, .004208]`, `dz = .556`, permutation `p = .00230`) but falls immediately outside BY significance (`q = .05000`). A different no-zscore contrast, ResNet50 BD at 250–350 ms, becomes significant. This confirms that corrected cell-level findings are sensitive to the preregistered normalization choice and should not be generalized beyond it.

## EEG z-scoring sensitivity

Removing electrode-wise z-scoring materially changes the absolute RSA geometry: canonical versus raw poststimulus temporal-profile correlations are low (approximately `.19–.35` for BA and negative for GA in several combinations), and no-zscore early means can change sign. The raw sensitivity run has no BY-significant condition contrasts, so the principal inferential statement—no corrected BA-versus-other-condition effect—remains unchanged. The sparse canonical BA mask should nevertheless be described as conditional on the established z-scored EEG RDM definition, not as a normalization-invariant biological fact.

## Evidence classification

| Status | Statement |
|---|---|
| Supported | BA has lower early mean RSA and fewer cluster-forming cells across all six combinations. |
| Supported | BA does not have fewer valid stimuli or elevated between-participant variability. |
| Supported | No predefined corrected BA−BD contrast is significant. |
| Supported | Bad exemplars show weaker CNN category geometry than good exemplars. |
| Exploratory | Weaker BA EEG category structure may contribute to the BA-versus-BD descriptive pattern. |
| Exploratory | The ResNet18 BA Places365 advantage is small, narrowly BY-significant, and normalization-sensitive at the decision boundary. |
| Unsupported | Attention causes selectively weaker neural alignment for bad exemplars. |
| Unsupported | Different significance masks establish a significant condition difference. |
| Unsupported | BA sparsity is caused by fewer trials or noisier participants. |

The machine-readable version is in `Tables/evidence_classification.csv`.

## Manuscript-ready Results recommendation

> Across architectures and pretraining sources, bad-attended trials showed the lowest descriptive EEG–CNN RSA during 80–200 ms (mean rho across model combinations = .00269, compared with .00457–.00567 in the other conditions). This reduction was distributed across layers and yielded fewer cluster-forming layer–time points and lower significant-cluster coverage. It was not attributable to fewer valid stimuli or greater between-participant variability. Critically, none of the predefined bad-attended versus bad-distracted contrasts survived BY correction; therefore, the difference in cluster-mask extent should be interpreted descriptively rather than as evidence of a condition difference. The sole BY-significant pretraining contrast occurred for ResNet18 in bad-attended trials at 80–200 ms (Places365 − ImageNet Delta rho = .000884, 95% CI [.000370, .001398], dz = .60, q = .0457).

## Manuscript-ready Discussion recommendation

> The sparse bad-attended cluster pattern appears to reflect a lower group-level RSA signal rather than reduced trial availability or increased inter-individual variability. Bad exemplars also exhibited substantially weaker category structure in CNN representational spaces than good exemplars, which may contribute to generally weaker EEG–CNN correspondence for bad scenes. However, this feature-geometry difference did not uniquely distinguish bad-attended from bad-distracted stimuli, and corrected condition contrasts did not establish a selective attention effect for bad exemplars. Moreover, removing the established EEG z-scoring step materially altered absolute RSA profiles and moved the ResNet18 bad-attended pretraining effect just beyond the BY threshold. Accordingly, the BA pattern should be presented as a normalization-conditional descriptive observation, not as evidence that attention causally suppresses CNN-like representations of bad exemplars.

## Limitations

1. The four conditions contain different stimulus identities; balanced counts do not remove composition effects.
2. Cluster-mask extent is not itself a between-condition statistic.
3. Category-geometry analyses are explanatory diagnostics, not randomized mediation tests.
4. The only corrected pretraining result lies near the BY decision boundary and is not robust to removal of EEG z-scoring.
5. RSA magnitudes are small, and individual-participant EEG representational reliability limits strong mechanistic interpretation.

## Outputs

- `Figures/BA_condition_temporal_profiles.pdf`: temporal profiles with participant uncertainty.
- `Figures/BA_participant_early_RSA.pdf`: participant-level early-ROI summaries.
- `Figures/BA_mechanism_components.pdf`: mean, variability, suprathreshold-cell, coverage, and valid-count decomposition.
- `Tables/condition_profile_summary.csv`: condition/model/window estimates and CIs.
- `Tables/participant_condition_RSA_summaries.csv`: participant-level summaries.
- `Tables/BA_pairwise_descriptive_effects.csv`: descriptive BA pairwise effects without new inferential claims.
- `Tables/cluster_mechanism_summary.csv`: cluster-mechanism decomposition.
- `Tables/participant_specific_CNN_geometry.csv` and `early_EEG_category_structure.csv`: geometry diagnostics.
- `Tables/zscore_sensitivity_summary.csv`, `raw_sensitivity_predefined_ROI_contrasts.csv`, and `raw_sensitivity_delta_ROI.csv`: isolated no-zscore controls.
