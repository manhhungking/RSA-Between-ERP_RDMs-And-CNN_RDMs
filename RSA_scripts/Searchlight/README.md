# Searchlight / cluster-window RSA scripts

- `RSM_Spearman_Individual_Realworld_Searchlight.m` creates participant ERP RSMs for the predefined attended and distracted time windows.
- `RSA_Spearman_Individual_Realworld_Searchlight.m` compares those ERP representations with the CNN layer RSMs and creates participant/layer plots plus cluster summary boxplots.

Both scripts resolve paths from their own location. They expect participant ERP files in `N300 1/ERP_real_world(8)` and CNN RSM files in `Stimulus/scenes/placenet365-fine-tuned-RSA/RSM_files`.

Large participant-level outputs are written to `RSA_Outputs/Searchlight/` and intentionally ignored by Git. Compact summary figures are written to `Figures/Searchlight/Individual_RSA_Boxplots/Uncropped/`.

These scripts preserve the original 17-layer ResNet-style searchlight analysis. They are separate from the six primary AlexNet/ResNet18/ResNet50 time-course pipelines.
