eeglab;  % open EEGLAB

% 1) Pick files (all PRF_*.csv in current folder)
files = dir('PRF_*.csv');   % or give a cell array of exact names

srate  = 125;               % Hz
for k = 1:numel(files)
    fpath = fullfile(files(k).folder, files(k).name);

    % Read CSV (samples x channels), then transpose to channels x samples
    raw = readmatrix(fpath);             % e.g., 500 x 16
    data = raw.';                        % -> 16 x 500
    nbchan = size(data,1);

    % Import into EEGLAB
    EEG = pop_importdata('data', data, 'srate', srate, 'nbchan', nbchan);
    EEG = eeg_checkset(EEG);

    % Name by filename (without extension)
    [~, nm] = fileparts(fpath);
    EEG = pop_editset(EEG, 'setname', sprintf('%s_%dch_%dHz', nm, nbchan, srate));

    % Store into ALLEEG
    [ALLEEG, EEG, CURRENTSET] = eeg_store(ALLEEG, EEG, 0);
end
eeglab redraw;
