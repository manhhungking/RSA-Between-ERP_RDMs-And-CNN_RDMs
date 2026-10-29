%% Step 0 (optional): raw 1000-Hz EEG -> average-mastoid 250-Hz data + ICA weights
% This implements the manuscript's upstream preprocessing. It is optional
% because the supplied local input folder already starts after these steps.
% It never overwrites legacy folders; outputs go to cfg.step0_dir.

clear; clc;
cfg = EEG_Preprocessing_Config();
assert(isfolder(cfg.raw_input_dir), ['Raw input folder not found: ' cfg.raw_input_dir newline ...
    'Set cfg.raw_input_dir to the folder containing 1000-Hz EEGLAB .set files.']);
assert(exist('cudaica','file') == 2, ...
    'CUDAICA is required for this paper-locked step but is not on the MATLAB path.');
if ~exist(cfg.step0_dir,'dir'), mkdir(cfg.step0_dir); end
eeglab nogui;

for s = cfg.participants
    files = dir(fullfile(cfg.raw_input_dir, sprintf('S%d*.set', s)));
    assert(numel(files) == 1, 'Expected exactly one raw .set for S%d; found %d.', s, numel(files));
    EEG = pop_loadset('filename', files(1).name, 'filepath', cfg.raw_input_dir);
    assert(EEG.srate == 1000, 'S%d is not a 1000-Hz raw dataset.', s);
    labels = string({EEG.chanlocs.labels});
    a2 = find(strcmpi(labels, cfg.right_mastoid_label), 1);
    assert(~isempty(a2), 'S%d has no A2/right-mastoid channel.', s);

    % Data were acquired against the left mastoid (A1), so the stored A2
    % channel equals A2-A1. Subtracting one half of it yields A1/A2 average
    % reference for every channel: (V-A1) - (A2-A1)/2.
    EEG.data = EEG.data - EEG.data(a2,:) ./ 2;
    EEG.ref = 'average of online left mastoid and A2';
    EEG.etc.paper_pipeline.reref = 'A1/A2 arithmetic average';

    EEG = pop_resample(EEG, cfg.target_srate);
    assert(EEG.srate == cfg.target_srate, 'Resampling failed for S%d.', s);

    % ICA is fitted on a 1-Hz high-pass copy, then transferred unchanged.
    ICAEEG = pop_eegfiltnew(EEG, 1, []);
    [weights, sphere] = cudaica(double(ICAEEG.data(cfg.scalp_channels,:)), ...
        'extended', 1, 'lrate', 0.001, 'stop', 1e-7, 'maxsteps', 512, 'seed', 1);
    EEG.icaweights = weights;
    EEG.icasphere = sphere;
    EEG.icachansind = cfg.scalp_channels;
    EEG.icawinv = [];
    EEG.icaact = [];
    EEG = eeg_checkset(EEG, 'ica');
    EEG.setname = sprintf('S%d_preprocessed', s);
    pop_saveset(EEG, 'filename', [EEG.setname '.set'], 'filepath', cfg.step0_dir);
end
