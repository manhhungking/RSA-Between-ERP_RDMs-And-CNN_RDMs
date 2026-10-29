# EEG preprocessing and ERP computation

This is a reproducible, paper-locked route from continuous EEG to the
1440-bin real-world ERPsets used by RSA. It implements the manuscript's
specified average-mastoid reference, 1000-to-250 Hz downsampling, 1-Hz-copy
CUDAICA/weight transfer, 0.1-50 Hz band-pass, -100 to 600 ms epochs with
-100 to 0 ms baseline correction, and 100-uV artifact rejection in 200-ms
windows stepped by 100 ms across the 26 scalp channels.

Run in this order:

1. `Code_Preprocess_EEG_data_Step0_Prepare_For_ICA.m` is required for a
   paper-matched regeneration from raw 1000-Hz data. Set `cfg.raw_input_dir`
   first; it requires CUDAICA rather than silently replacing it with a
   different ICA algorithm.
2. `Code_Preprocess_EEG_data_Step1-2.m` removes labelled ICA components and
   filters 0.1-50 Hz. The version-locked thresholds are Eye >= 0.80 and
   Muscle >= 0.90 for every participant. The supplied legacy input is recorded as common-
   referenced, so the script refuses it by default. It can only be enabled
   for legacy validation with `EEG_ALLOW_LEGACY_VALIDATION=1`, never as a
   paper-matched raw-data rerun.
3. `Code_Preprocess_EEG_data_Step3.m` relabels every S6:S39 event to the
   verified mapping: 1:360 good-attended, 361:720 good-distracted, 721:1080
   bad-attended, and 1081:1440 bad-distracted.
4. `Code_Preprocess_EEG_data_Step4-6.m` runs ERPLAB binning, epoching and
   baseline correction, artifact marking, individual ERP averaging, and a
   rejection-aware grand average.

All regenerated data are written under
`N300 1/EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026/`; the earlier
Eye-0.90 sensitivity reconstruction and all legacy folders (including
`ERP_real_world(8)`) are never overwritten. Check the 34 rebuilt ERPsets
before repointing any RSA script to this new pipeline output.

Steps 1--2 and 4--6 are restart-safe: a completed Step-2 SET or participant
ERP is treated as a checkpoint. On Windows, ERPLAB processing of 1,440 bins
can heap-crash when many participants share one MATLAB process, so the
validated execution uses one participant per MATLAB process and validates
every saved ERP (`nbin=1440`, `times=-100:4:596`) afterward.
