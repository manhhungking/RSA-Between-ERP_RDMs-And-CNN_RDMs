function cfg = EEG_Preprocessing_Config()
% Central, paper-locked configuration for the Center et al. EEG pipeline.
% The current reproducibility branch uses an ICLabel Eye threshold of 0.80.
% It is written to its own root so the earlier 0.90 reconstruction, legacy
% ERPsets, and canonical RSA inputs remain untouched.

script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(script_dir);
root_dir = fileparts(fileparts(fileparts(repo_dir)));

cfg.root_dir = root_dir;
cfg.participants = 6:39;

% This is the earliest available local input: 250 Hz and carrying
% transferred ICA weights. Its saved reference is `common`, so it is kept
% only for legacy reproduction and is not paper-matched input by default.
cfg.pre_ica_input_dir = fullfile(root_dir, 'filt0p1_CL_ICs(1)');
% Opt in only for a legacy-reproducibility validation by setting
% EEG_ALLOW_LEGACY_VALIDATION=1 in the MATLAB process environment.
cfg.allow_legacy_pre_ica_input = strcmp(getenv('EEG_ALLOW_LEGACY_VALIDATION'), '1');

% Optional raw-data entry point for Step 0. Set this deliberately before
% attempting a complete raw-to-ERP regeneration.
cfg.raw_input_dir = fullfile(root_dir, 'Raw_EEG_1000Hz');

cfg.eye_iclabel_threshold = 0.80;
cfg.muscle_iclabel_threshold = 0.90;
cfg.pipeline_root = fullfile(root_dir, ...
    'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026');
cfg.step0_dir = fullfile(cfg.pipeline_root, '00_reref_resample_icaweights');
cfg.step1_dir = fullfile(cfg.pipeline_root, '01_ica_component_removed');
cfg.step2_dir = fullfile(cfg.pipeline_root, '02_bandpass_0p1_50Hz');
cfg.step3_dir = fullfile(cfg.pipeline_root, '03_event_relabel');
cfg.step4_dir = fullfile(cfg.pipeline_root, '04_binned_epoched');
cfg.step5_dir = fullfile(cfg.pipeline_root, '05_artifact_marked');
cfg.erp_dir   = fullfile(cfg.pipeline_root, '06_ERP_real_world');
cfg.grand_dir = fullfile(cfg.pipeline_root, '07_grand_average');
cfg.behav_dir = fullfile(root_dir, 'Behavioral', 'real');
cfg.binlist_file = fullfile(cfg.pipeline_root, 'binlist_individual_stimuli.txt');

cfg.scalp_channels = 4:29; % exactly the 26 scalp channels
cfg.right_mastoid_label = 'A2';
cfg.target_srate = 250;
cfg.epoch_ms = [-100 600];
cfg.baseline_ms = [-100 0];
cfg.artifact_threshold_uV = 100;
cfg.artifact_window_ms = 200;
cfg.artifact_step_ms = 100;
end
