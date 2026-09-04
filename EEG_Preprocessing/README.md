# EEG preprocessing and ERP visualization

This directory contains the MATLAB/EEGLAB/ERPLAB code used before the RSA
analyses.

Run order:

1. `Code_Preprocess_EEG_data_Step1-2.m` removes eye/muscle ICA components
   with ICLabel, applies the 0.1–50 Hz band-pass filter, and writes the Step-2
   EEGLAB datasets.
2. `Code_Preprocess_EEG_data_Step3.m` maps behavioral image identities and
   conditions to stimulus-specific event codes. Its current subject loop is
   `6:10`; adjust it deliberately if the remaining participants should be
   processed.
3. Continue the ERPLAB binning/epoching/averaging workflow to create the
   participant and grand-average ERPsets used by RSA.
4. `plot_erp_midline_waveforms.m` locates the 1440-bin grand-average ERPset,
   verifies bin/electrode metadata, and exports the representative-electrode
   figures to the repository-level `Figures/Result/` directory.

The scripts resolve the local EEG data root relative to this repository's
current location (`N300 1/`). Raw `.set`/`.erp` data remain outside Git.
