%% Step 3: EEG_event_relabel (serial, erase untouched events)
% Inputs:  Step-2 .set files in EEG_lowpassfilter_highpassfilter(3)
% Outputs: EEG_event_relabel/S%d_relabeled.set
% Behavior CSVs in Behavioral/real/, filenames:
%   N300_scenes_att_global_%d_2019.csv
%   N300_scenes_dst_global_%d_2019.csv

clear; clc;
eeglab; close;

% ---------- PATHS ----------
script_dir    = fileparts(mfilename('fullpath'));
repo_dir      = fileparts(script_dir);
root_dir      = fileparts(fileparts(fileparts(repo_dir)));
in_dir_step2  = fullfile(root_dir, 'EEG_lowpassfilter_highpassfilter');
behav_dir     = fullfile(root_dir, 'Behavioral','real');
out_dir_step3 = fullfile(root_dir, 'EEG_event_relabel');
if ~exist(out_dir_step3,'dir'); mkdir(out_dir_step3); end

% ---------- OPTIONAL: write binListerIndividualBins.txt (1..1440) ----------
% binListerPath = fullfile(root_dir, 'binListerIndividualBins.txt');
% if ~isfile(binListerPath)
%     fid = fopen(binListerPath,'w');
%     for b = 1:1440
%         fprintf(fid,'bin %d\n', b);
%         fprintf(fid,'Event %d\n', b);
%         fprintf(fid,'.{%d}\n\n', b);
%     end
%     fclose(fid);
%     fprintf('Wrote BinLister: %s\n', binListerPath);
% end

% ---------- event code -> category (from your Python mapping) ----------
% 5  -> good attended global
% 10 -> bad attended global
% 1  -> good distracted global
% 2  -> bad distracted global
emap = containers.Map( ...
    {5, 10, 1, 2}, ...
    {'good_attended_global','bad_attended_global', ...
     'good_distracted_global','bad_distracted_global'});

% ---------- MAIN (serial) ----------
for s = 6:10
    in_name = sprintf('S%d_bandpass_filtered.set', s);
    in_path = fullfile(in_dir_step2, in_name);
    if ~isfile(in_path)
        fprintf('[S%02d] Missing Step-2 file: %s\n', s, in_path);
        continue;
    end

    EEG = pop_loadset('filename', in_name, 'filepath', in_dir_step2);

    % Load behavioral CSVs (global only for now)
    att_csv = fullfile(behav_dir, sprintf('N300_scenes_att_global_%d_2019.csv', s));
    dst_csv = fullfile(behav_dir, sprintf('N300_scenes_dst_global_%d_2019.csv', s));
    T_att = []; T_dst = [];
    if isfile(att_csv), T_att = readtable(att_csv, 'TextType','string'); end
    if isfile(dst_csv), T_dst = readtable(dst_csv, 'TextType','string'); end

    imCol_att = ""; imCol_dst = "";
    if ~isempty(T_att), imCol_att = local_getImageColumn(T_att); end
    if ~isempty(T_dst), imCol_dst = local_getImageColumn(T_dst); end

    % Counters per category
    counters = struct('good_attended_global',0, ...
                      'bad_attended_global',0, ...
                      'good_distracted_global',0, ...
                      'bad_distracted_global',0);

    keepEvents = []; newTypes = [];
    for i = 1:numel(EEG.event)
        stim = local_parseStimCode(EEG.event(i).type); % numeric if possible
        if (isscalar(stim) && isnan(stim)) || ~isKey(emap, stim)
            continue; % skip untouched events
        end
        cat = emap(stim);

        % Choose CSV based on attended/distracted
        use_att = contains(cat,'attended');
        if use_att
            if isempty(T_att) || strlength(imCol_att)==0, continue; end
            T = T_att; imcol = imCol_att;
        else
            if isempty(T_dst) || strlength(imCol_dst)==0, continue; end
            T = T_dst; imcol = imCol_dst;
        end

        % Increment category counter → select nth matching row
        counters.(cat) = counters.(cat) + 1;
        nth = counters.(cat);
        [imgNum, imgType] = local_findNthMatchingRow(T, imcol, cat, nth);
        if isnan(imgNum), continue; end

        % Compute new event code
        if use_att, condType = 'attended'; else, condType = 'distracted'; end
        newCode = local_getEventFromImage(imgNum, imgType, condType);

        keepEvents(end+1) = i;
        newTypes(end+1)   = newCode;
    end

    % --- Keep only relabeled events ---
    EEG.event = EEG.event(keepEvents);
    for k = 1:numel(newTypes)
        EEG.event(k).type = newTypes(k);
    end

    EEG = eeg_checkset(EEG, 'eventconsistency');

    out_name = sprintf('S%d_relabeled.set', s);
    pop_saveset(EEG, 'filename', out_name, 'filepath', out_dir_step3);
    fprintf('[S%02d] Saved with %d relabeled events → %s\n', s, numel(newTypes), fullfile(out_dir_step3,out_name));
end

disp('Step 3 complete: only relabeled events kept, saved to EEG_event_relabel');

% ===================== local helpers =====================

function stim = local_parseStimCode(t)
    stim = NaN;
    if isnumeric(t)
        stim = double(t);
        return;
    end
    if isstring(t) || ischar(t)
        m = regexp(char(t), '\d+', 'match', 'once');
        if ~isempty(m), stim = str2double(m); end
    end
end

function col = local_getImageColumn(T)
    cand = {'im','image','img','image_path','filepath','path'};
    col = "";
    for k = 1:numel(cand)
        if any(strcmpi(T.Properties.VariableNames, cand{k}))
            col = string(cand{k});
            return;
        end
    end
    error('Could not find image column (expected ''im''). Columns: %s', strjoin(T.Properties.VariableNames, ', '));
end

function [imgNum, imgType] = local_parseImageName(imName)
    imgNum = NaN; imgType = '';
    if ~(isstring(imName) || ischar(imName)), return; end
    tok = regexp(char(imName), '(\d+)([ab])\.jpg$', 'tokens', 'once');
    if isempty(tok), return; end
    imgNum = str2double(tok{1});
    if strcmp(tok{2}, 'a')
        imgType = 'good';
    else
        imgType = 'bad';
    end
end

function [imgNum, imgType] = local_findNthMatchingRow(T, imcol, cat, nth)
    imgNum = NaN; imgType = '';
    wantGood = contains(cat,'good');
    count = 0;
    for r = 1:height(T)
        imName = string(T.(imcol)(r));
        [num, type] = local_parseImageName(imName);
        if isnan(num), continue; end
        if wantGood && strcmp(type,'good')
            count = count + 1;
            if count == nth, imgNum = num; imgType = type; return; end
        elseif ~wantGood && strcmp(type,'bad')
            count = count + 1;
            if count == nth, imgNum = num; imgType = type; return; end
        end
    end
end

function code = local_getEventFromImage(imgNum, imgType, condType)
    if strcmp(imgType,'good') && strcmp(condType,'attended')
        code = imgNum;
    elseif strcmp(imgType,'good') && strcmp(condType,'distracted')
        code = imgNum + 360;
    elseif strcmp(imgType,'bad') && strcmp(condType,'attended')
        code = imgNum + 720;
    elseif strcmp(imgType,'bad') && strcmp(condType,'distracted')
        code = imgNum + 1080;
    else
        code = NaN;
    end
end
