%% Step 1 -> Step 2 pipeline with parallel processing
% Step 1: ICLabel (Eye+Muscle) removal (no save, optional save to step1_out_dir)
% Step 2: Band-pass 0.1–50 Hz (Basic FIR) and save into step2_out_dir

clear; clc;
eeglab; close;

% --- PATHS (char) ---
% The repository is nested under N300 1/Searchlight/RSA_scripts. Resolve the
% local data root from this script so execution does not depend on pwd.
script_dir     = fileparts(mfilename('fullpath'));
repo_dir       = fileparts(script_dir);
root_dir       = fileparts(fileparts(fileparts(repo_dir)));
in_dir         = fullfile(root_dir, 'filt0p1_CL_ICs(1)');            % original input

step1_out_dir  = fullfile(root_dir, 'EEG_filt_artifact_from_filtOp1');     % step 1
step2_out_dir  = fullfile(root_dir, 'EEG_lowpassfilter_highpassfilter');   % step 2

if ~exist(step1_out_dir,'dir'); mkdir(step1_out_dir); end
if ~exist(step2_out_dir,'dir'); mkdir(step2_out_dir); end

% --- thresholds ---
thr_eye  = 0.90;
thr_musc = 0.90;

% --- Parallel pool setup ---
numCores = feature('numcores');
if isempty(gcp('nocreate'))
    parpool('local', numCores);
end

% --- Parallel loop over subjects ---
parfor s = 6:39
    base   = sprintf('S%d_preprocessed', s);
    fname  = [base '.set'];
    fpath  = fullfile(in_dir, fname);

    if ~isfile(fpath)
        fprintf('Missing file: %s (skipping S%d)\n', fpath, s);
        continue;
    end

    fprintf('\n=== S%02d : %s ===\n', s, fpath);

    EEG = pop_loadset('filename', fname, 'filepath', in_dir);
    EEG = eeg_checkset(EEG);

    if isempty(EEG.icaweights)
        fprintf('No ICA weights in %s — skipping.\n', fname);
        continue;
    end

    % -------- Step 1: ICLabel -> remove Eye + Muscle --------
    EEG = iclabel(EEG, 'default');
    classes = EEG.etc.ic_classification.ICLabel.classes;
    probs   = EEG.etc.ic_classification.ICLabel.classifications;

    col_eye  = find(strcmpi(classes,'Eye'),1);
    col_musc = find(strcmpi(classes,'Muscle'),1);

    eye_idx  = find(probs(:, col_eye)  >= thr_eye);
    mus_idx  = find(probs(:, col_musc) >= thr_musc);
    rmICs    = unique([eye_idx; mus_idx]);

    fprintf('  Eye (>=%.2f): %s\n', thr_eye,  mat2str(eye_idx'));
    fprintf('  Muscle (>=%.2f): %s\n', thr_musc, mat2str(mus_idx'));
    fprintf('  Total to remove: %d\n', numel(rmICs));

    EEG.reject.gcompreject = false(1, size(EEG.icaweights,1));
    EEG.reject.gcompreject(rmICs) = true;

    if ~isempty(rmICs)
        EEG = pop_subcomp(EEG, rmICs, 0);   % remove artifacts
    end

    % (Optional save for Step 1 output)
    % step1_name = [base '_step1_removed_eye_muscle.set'];
    % pop_saveset(EEG, 'filename', step1_name, 'filepath', step1_out_dir);

    % -------- Step 2: Band-pass 0.1–50 Hz (Basic FIR) --------
    hp = 0.1;  % Hz
    lp = 50;   % Hz
    EEG = pop_eegfiltnew(EEG, hp, []);   % high-pass
    EEG = pop_eegfiltnew(EEG, [], lp);   % low-pass

    % Save Step 2 output
    step2_name = sprintf('S%d_bandpass_filtered.set', s);
    pop_saveset(EEG, 'filename', step2_name, 'filepath', step2_out_dir);
    fprintf('  Saved Step 2: %s\n', fullfile(step2_out_dir, step2_name));
end

disp('Done: Step 1 (IC removal) applied in parallel, Step 2 band-pass saved into step2_out_dir.');
