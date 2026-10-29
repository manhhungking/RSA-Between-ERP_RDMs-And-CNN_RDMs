function EEG_Preprocess_Step3_Core(participants)
% EEG_Preprocess_Step3_Core  Relabel real-world stimulus events to bins 1:1440.
% Mapping: GA 1:360, GD 361:720, BA 721:1080, BD 1081:1440.

clc;
eeglab nogui;
cfg = EEG_Preprocessing_Config();
if nargin<1 || isempty(participants), participants=cfg.participants; end
if ~isfolder(cfg.step3_dir), mkdir(cfg.step3_dir); end
% Verified by matching original Step-2 triggers to the backed-up legacy
% relabeled datasets at identical event latencies (S6, S19, S39):
% S2=good-attended, S3=bad-attended, S10=good-distracted, S11=bad-distracted.
emap = containers.Map({2,3,10,11}, {'good_attended_global','bad_attended_global', ...
    'good_distracted_global','bad_distracted_global'});

auditRows = [];
for s = participants
    inName = sprintf('S%d_bandpass_filtered.set',s);
    assert(isfile(fullfile(cfg.step2_dir,inName)), 'Missing Step-2 file for S%d.',s);
    EEG = pop_loadset('filename',inName,'filepath',cfg.step2_dir);
    attFile = fullfile(cfg.behav_dir,sprintf('N300_scenes_att_global_%d_2019.csv',s));
    dstFile = fullfile(cfg.behav_dir,sprintf('N300_scenes_dst_global_%d_2019.csv',s));
    assert(isfile(attFile) && isfile(dstFile),'Missing global behavioural file(s) for S%d.',s);
    Tatt = readtable(attFile,'TextType','string'); Tdst = readtable(dstFile,'TextType','string');
    attColumn = image_column(Tatt); dstColumn = image_column(Tdst);
    counters = struct('good_attended_global',0,'bad_attended_global',0, ...
        'good_distracted_global',0,'bad_distracted_global',0);
    keep = false(1,numel(EEG.event)); newTypes = nan(1,numel(EEG.event));
    sourceTypes = arrayfun(@(e) stimulus_code(e.type),EEG.event);
    sourceCounts = arrayfun(@(x) nnz(sourceTypes==x),[2 3 10 11]);
    assert(all(sourceCounts>=0 & sourceCounts<=180), ...
        'S%d has impossible trigger counts: %s',s,mat2str(sourceCounts));
    if any(sourceCounts~=180)
        warning('S%d acquisition contains fewer than 180 events for trigger(s): %s',s,mat2str(sourceCounts));
    end
    for i = 1:numel(EEG.event)
        stim = stimulus_code(EEG.event(i).type);
        if ~isscalar(stim) || isnan(stim) || ~isKey(emap,stim), continue; end
        category = emap(stim); counters.(category)=counters.(category)+1;
        if contains(category,'attended'), T=Tatt; col=attColumn; condition='attended';
        else, T=Tdst; col=dstColumn; condition='distracted'; end
        [imageId, exemplar] = nth_exemplar(T,col,contains(category,'good'),counters.(category));
        if isnan(imageId), continue; end
        keep(i)=true; newTypes(i)=event_code(imageId,exemplar,condition);
    end
    assert(any(keep),'No real-world stimulus events relabeled for S%d.',s);
    EEG.event = EEG.event(keep);
    % Preserve one scalar stimulus-bin code per retained event.  Assigning
    % newTypes(keep) directly inside the loop would make every event type a
    % vector and invalidates ERPLAB BinLister parsing.
    relabeledCodes = newTypes(keep);
    conditionCounts = [nnz(relabeledCodes>=1 & relabeledCodes<=360), ...
        nnz(relabeledCodes>=361 & relabeledCodes<=720), ...
        nnz(relabeledCodes>=721 & relabeledCodes<=1080), ...
        nnz(relabeledCodes>=1081 & relabeledCodes<=1440)];
    uniqueCounts = [numel(unique(relabeledCodes(relabeledCodes<=360))), ...
        numel(unique(relabeledCodes(relabeledCodes>=361 & relabeledCodes<=720))), ...
        numel(unique(relabeledCodes(relabeledCodes>=721 & relabeledCodes<=1080))), ...
        numel(unique(relabeledCodes(relabeledCodes>=1081)))];
    expectedConditions = sourceCounts([1 3 2 4]); % GA, GD, BA, BD
    assert(nnz(keep)==sum(sourceCounts) && isequal(conditionCounts,expectedConditions), ...
        'S%d event conservation failed: retained=%d, condition counts=%s',s,nnz(keep),mat2str(conditionCounts));
    assert(isequal(uniqueCounts,expectedConditions), ...
        'S%d has duplicated stimulus identities: unique counts=%s',s,mat2str(uniqueCounts));
    for i=1:numel(EEG.event), EEG.event(i).type = relabeledCodes(i); end
    EEG = eeg_checkset(EEG,'eventconsistency');
    outName=sprintf('S%d_relabeled.set',s);
    pop_saveset(EEG,'filename',outName,'filepath',cfg.step3_dir);
    auditRows = [auditRows; s numel(sourceTypes) sourceCounts nnz(keep) conditionCounts uniqueCounts]; %#ok<AGROW>
    fprintf('[S%02d] Saved %d relabeled events (%s): %s\n',s,nnz(keep),mat2str(conditionCounts),fullfile(cfg.step3_dir,outName));
end
names={'participant','all_step2_events','trigger_S2','trigger_S3','trigger_S10','trigger_S11', ...
    'retained_events','good_attended','good_distracted','bad_attended','bad_distracted', ...
    'unique_good_attended','unique_good_distracted','unique_bad_attended','unique_bad_distracted'};
writetable(array2table(auditRows,'VariableNames',names),fullfile(cfg.pipeline_root,'step3_event_conservation.csv'));
fprintf('Step 3 complete: event relabeling saved to %s\n',cfg.step3_dir);
end

function code = stimulus_code(value)
if isnumeric(value)
    if isscalar(value), code=double(value); else, code=NaN; end
    return;
end
token=regexp(char(string(value)),'\d+','match','once');
if isempty(token), code=NaN; else, code=str2double(token); end
end
function col = image_column(T)
candidates={'im','image','img','image_path','filepath','path'}; col="";
for k=1:numel(candidates)
    if any(strcmpi(T.Properties.VariableNames,candidates{k})), col=string(candidates{k}); return; end
end
error('No image-path column found. Columns: %s',strjoin(T.Properties.VariableNames,', '));
end
function [id,kind] = nth_exemplar(T,col,wantGood,n)
id=NaN; kind=''; seen=0;
for r=1:height(T)
    token=regexp(char(string(T.(col)(r))),'(\d+)([ab])\.jpg$','tokens','once');
    if isempty(token), continue; end
    thisGood=strcmp(token{2},'a');
    if thisGood~=wantGood, continue; end
    seen=seen+1;
    if seen==n, id=str2double(token{1}); if thisGood, kind='good'; else, kind='bad'; end; return; end
end
end
function code = event_code(id,kind,condition)
if strcmp(kind,'good') && strcmp(condition,'attended'), code=id;
elseif strcmp(kind,'good') && strcmp(condition,'distracted'), code=id+360;
elseif strcmp(kind,'bad') && strcmp(condition,'attended'), code=id+720;
elseif strcmp(kind,'bad') && strcmp(condition,'distracted'), code=id+1080;
else, error('Unknown exemplar/condition.'); end
end
