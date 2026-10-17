# Manuscript figure audit against the canonical RSA pipeline

Audit target: `C:\Users\admin\Downloads\EEG_CNN_JOV (20).pdf`

Canonical numerical source: `Canonical_Manuscript_RSA_Results.txt`

## Conclusion

Figures 4--6, 8, 10, and Appendix Figures 12--17 in the audited PDF were
generated from an older result set. They must all be replaced with output from
the current pipeline. This is not a label-only update: the RSA values,
significance contours, and/or significant-cluster segments differ from the
canonical outputs.

## Figure-to-output mapping

| Manuscript figure | Current canonical source | Action |
|---|---|---|
| Figure 4 | `../ResNet50-Places365/ResNet50-Timecourse-AllTimePoints/ResNet50_Places365_timecourse_RSA_all_conditions.png` | Replace |
| Figure 5 | `../ResNet50-Places365/ResNet50-Timecourse-ClusterPermutation-TimeOnly/resnet50_places365_cluster_permutation_combined_timeonly.png` | Replace |
| Figure 6 | `../DeltaRSA/AlexNet_DeltaRSA_AllConditions.pdf` | Replace; use vector PDF |
| Figure 8 | `../DeltaRSA/ResNet18_DeltaRSA_AllConditions.pdf` | Replace; use vector PDF |
| Figure 10 | `../DeltaRSA/ResNet50_DeltaRSA_AllConditions.pdf` | Replace; use vector PDF |
| Appendix Figure 12a | `../AlexNet-Places365/AlexNet-Timecourse-AllTimePoints/AlexNet_Places365_timecourse_RSA_all_conditions.png` | Replace and recompose panel |
| Appendix Figure 12b | `../AlexNet-ImageNet/AlexNet-Timecourse-AllTimePoints/AlexNet_ImageNet_timecourse_RSA_all_conditions.png` | Replace and recompose panel |
| Appendix Figure 13a | `../ResNet18-Places365/ResNet18-Timecourse-AllTimePoints/ResNet18_Places365_timecourse_RSA_all_conditions.png` | Replace and recompose panel |
| Appendix Figure 13b | `../ResNet18-ImageNet/ResNet18-Timecourse-AllTimePoints/ResNet18_ImageNet_timecourse_RSA_all_conditions.png` | Replace and recompose panel |
| Appendix Figure 14 | `../ResNet50-ImageNet/ResNet50-Timecourse-AllTimePoints/ResNet50_ImageNet_timecourse_RSA_all_conditions.png` | Replace |
| Appendix Figure 15a | `../AlexNet-Places365/AlexNet-Timecourse-ClusterPermutation-TimeOnly/alexnet_places365_cluster_permutation_combined_timeonly.png` | Replace and recompose panel |
| Appendix Figure 15b | `../AlexNet-ImageNet/AlexNet-Timecourse-ClusterPermutation-TimeOnly/alexnet_imagenet_cluster_permutation_combined_timeonly.png` | Replace and recompose panel |
| Appendix Figure 16a | `../ResNet18-Places365/ResNet18-Timecourse-ClusterPermutation-TimeOnly/resnet18_places365_cluster_permutation_combined_timeonly.png` | Replace and recompose panel |
| Appendix Figure 16b | `../ResNet18-ImageNet/ResNet18-Timecourse-ClusterPermutation-TimeOnly/resnet18_imagenet_cluster_permutation_combined_timeonly.png` | Replace and recompose panel |
| Appendix Figure 17 | `../ResNet50-ImageNet/ResNet50-Timecourse-ClusterPermutation-TimeOnly/resnet50_imagenet_cluster_permutation_combined_timeonly.png` | Replace |

Do not use files under `RSA_Outputs/legacy` for the manuscript.

## Numerical changes that require manuscript edits

| Architecture | Pretraining | PDF Peak RSA | Canonical Peak RSA | PDF coverage | Canonical coverage |
|---|---:|---:|---:|---:|---:|
| AlexNet | Places365 | 0.01308 | 0.01242 | 0.2276 | 0.2473 |
| AlexNet | ImageNet | 0.01305 | 0.01255 | 0.2216 | 0.2440 |
| ResNet18 | Places365 | 0.01272 | 0.01272 | 0.1234 | 0.1365 |
| ResNet18 | ImageNet | 0.01095 | 0.01066 | 0.1213 | 0.1404 |
| ResNet50 | Places365 | 0.01330 | 0.01330 | 0.1215 | 0.1411 |
| ResNet50 | ImageNet | 0.01378 | 0.01378 | 0.1151 | 0.1331 |

Table 2 and all prose quoting these values must use the canonical values above.
Table 3 in the audited PDF already matches the current canonical Delta-RSA ROI
summary and does not need a numerical update.

## Interpretation changes

- AlexNet no longer has higher Peak RSA for Places365: ImageNet is slightly
  higher (0.01255 versus 0.01242). Places365 still has slightly higher cluster
  coverage (0.2473 versus 0.2440).
- ResNet18 retains higher Peak RSA for Places365 (0.01272 versus 0.01066), but
  ImageNet now has slightly higher cluster coverage (0.1404 versus 0.1365).
- ResNet50 retains the peak/coverage dissociation: ImageNet has higher Peak RSA
  (0.01378 versus 0.01330), whereas Places365 has higher coverage (0.1411
  versus 0.1331).
- AlexNet still has the greatest significant-cluster coverage overall.

## Caption and label checks

- Use the standardized condition names `Good-Attended Condition`,
  `Bad-Attended Condition`, `Good-Distracted Condition`, and
  `Bad-Distracted Condition` for single-model figures.
- In paired figures, use forms such as `Good-attended -- Places365` and
  `Good-attended -- ImageNet`.
- For Figures 6, 8, and 10, change the stated range from `-100 to 600 ms` to
  `-100 to 596 ms`.
- Preserve the current methods language: Benjamini--Yekutieli correction for
  point-wise FDR figures; one-sided participant-level sign flips, 10,000
  permutations, within-layer temporal clustering, and max-cluster-mass
  correction for cluster figures.
