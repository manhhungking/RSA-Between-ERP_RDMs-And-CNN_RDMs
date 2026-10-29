function EEG_Preprocess_Step1_2_Core()
% Step 1: ICLabel Eye/Muscle removal; Step 2: 0.1--50 Hz filtering.
% Completed Step-2 files are restart-safe participant checkpoints.

eeglab; close;
cfg = EEG_Preprocessing_Config();
if isfolder(cfg.step0_dir) && ...
        numel(dir(fullfile(cfg.step0_dir,'S*_preprocessed.set'))) == numel(cfg.participants)
    inDir = cfg.step0_dir;
else
    assert(cfg.allow_legacy_pre_ica_input, ...
        ['Paper-matched processing requires Step 0 output. The supplied ' ...
         'legacy input is common-referenced; enable EEG_ALLOW_LEGACY_VALIDATION ' ...
         'only for a legacy-reproducibility run.']);
    inDir = cfg.pre_ica_input_dir;
end
if ~isfolder(cfg.step1_dir), mkdir(cfg.step1_dir); end
if ~isfolder(cfg.step2_dir), mkdir(cfg.step2_dir); end

for s = cfg.participants
    inputName = sprintf('S%d_preprocessed.set',s);
    inputFile = fullfile(inDir,inputName);
    step1Name = sprintf('S%d_ica_component_removed.set',s);
    step2Name = sprintf('S%d_bandpass_filtered.set',s);
    if isfile(fullfile(cfg.step2_dir,step2Name))
        fprintf('S%02d already completed through Step 2; skipping.\n',s);
        continue
    end
    if ~isfile(inputFile)
        fprintf('Missing file: %s (skipping S%d)\n',inputFile,s);
        continue
    end

    fprintf('\n=== S%02d : %s ===\n',s,inputFile);
    EEG=pop_loadset('filename',inputName,'filepath',inDir);
    EEG=eeg_checkset(EEG);
    assert(~isempty(EEG.icaweights),'No ICA weights in %s.',inputName);

    EEG=iclabel(EEG,'default');
    classes=EEG.etc.ic_classification.ICLabel.classes;
    probs=EEG.etc.ic_classification.ICLabel.classifications;
    eyeCol=find(strcmpi(classes,'Eye'),1);
    muscleCol=find(strcmpi(classes,'Muscle'),1);
    eyeIdx=find(probs(:,eyeCol)>=cfg.eye_iclabel_threshold);
    muscleIdx=find(probs(:,muscleCol)>=cfg.muscle_iclabel_threshold);
    removeICs=unique([eyeIdx;muscleIdx]);
    fprintf('  Eye (>=%.2f): %s\n',cfg.eye_iclabel_threshold,mat2str(eyeIdx'));
    fprintf('  Muscle (>=%.2f): %s\n',cfg.muscle_iclabel_threshold,mat2str(muscleIdx'));
    fprintf('  Total to remove: %d\n',numel(removeICs));
    EEG.reject.gcompreject=false(1,size(EEG.icaweights,1));
    EEG.reject.gcompreject(removeICs)=true;
    if ~isempty(removeICs), EEG=pop_subcomp(EEG,removeICs,0); end
    pop_saveset(EEG,'filename',step1Name,'filepath',cfg.step1_dir);

    EEG=pop_eegfiltnew(EEG,0.1,[]);
    EEG=pop_eegfiltnew(EEG,[],50);
    pop_saveset(EEG,'filename',step2Name,'filepath',cfg.step2_dir);
    fprintf('  Saved Step 2: %s\n',fullfile(cfg.step2_dir,step2Name));
end
fprintf('Done: Steps 1--2 completed with Eye >= %.2f and Muscle >= %.2f.\n', ...
    cfg.eye_iclabel_threshold,cfg.muscle_iclabel_threshold);
end
