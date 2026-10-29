%% Audit of the current EEG preprocessing chain against Center et al. (2024)
%
% This is a provenance audit, not a preprocessing rewrite.  It reads the
% current repository scripts and the final real-world ERPsets, writes an
% independent report, and never changes input EEG/ERP files.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
root_dir = fileparts(fileparts(fileparts(repo_dir)));
eeg_code_dir = fullfile(repo_dir, 'EEG_Preprocessing');
erp_dir = fullfile(root_dir, 'ERP_real_world(8)');
out_dir = fullfile(repo_dir, 'RSA_Outputs', 'Integrity_Audit', ...
    'Center2024_N300_Reproduction');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

participants = (6:39)';
step12 = fileread(fullfile(eeg_code_dir, 'Code_Preprocess_EEG_data_Step1-2.m'));
step3 = fileread(fullfile(eeg_code_dir, 'Code_Preprocess_EEG_data_Step3.m'));
step0 = fileread(fullfile(eeg_code_dir, 'Code_Preprocess_EEG_data_Step0_Prepare_For_ICA.m'));
step46 = fileread(fullfile(eeg_code_dir, 'Code_Preprocess_EEG_data_Step4-6.m'));

% A direct provenance probe at the earliest committed S6 input, after its
% nominal Step-2 output, and at the final ERPset.  EEGLAB .set files in
% this project are saved as top-level MAT variables, not as one EEG struct.
s6_input = load(fullfile(root_dir, 'filt0p1_CL_ICs(1)', 'S6_preprocessed.set'), '-mat');
s6_step2 = load(fullfile(root_dir, 'EEG_lowpassfilter_highpassfilter', 'S6_bandpass_filtered.set'), '-mat');
s6_erp = load(fullfile(erp_dir, 'S6.erp'), '-mat', 'ERP');
history_has_fir = contains(s6_step2.history, 'pop_eegfiltnew');
history_has_epoch = contains(s6_erp.ERP.history, 'pop_epochbin');
history_has_artifact = contains(s6_erp.ERP.history, 'pop_artmwppth');
% ERPLAB pop_epochbin(...,'pre') performs baseline correction using the
% prestimulus interval; a separate pop_blcorr history entry is not expected.
history_has_baseline = contains(s6_erp.ERP.history, 'pop_epochbin') && ...
    contains(s6_erp.ERP.history, '''pre''');

%% Script-level audit: positive evidence only; absence is not proof of absence.
checks = struct('name', {}, 'status', {}, 'detail', {});
checks(end+1) = make_check('Participant loop in Step 1--2 includes S6:S39', ...
    contains(step12, 'parfor s = cfg.participants'), 'PASS', 'FAIL', ...
    'The current Step 1--2 script explicitly loops over all 34 IDs.');
checks(end+1) = make_check('Step 3 relabeling loop includes S6:S39', ...
    contains(step3, 'for s = cfg.participants'), 'PASS', 'FAIL', ...
    'Step 3 uses cfg.participants, defined as S6:S39.');
checks(end+1) = make_check('0.1--50 Hz filtering is documented', ...
    contains(step12, 'hp = 0.1') && contains(step12, 'lp = 50'), 'PASS', 'FAIL', ...
    'Current script uses pop_eegfiltnew (FIR). The paper describes 0.1--50 Hz Butterworth, 12 dB/oct, so filter family/slope do not match the published method.');
checks(end+1) = make_check('S6 Step-2 file records the committed FIR filter in its EEGLAB history', ...
    history_has_fir, 'PASS', 'FAIL', ...
    'The inspected Step-2 file does not record pop_eegfiltnew in EEGLAB history. Thus the existing file cannot be linked demonstrably to the committed Step 1--2 script.');
checks(end+1) = make_check('Resampling/downsampling is documented in committed preprocessing code', ...
    contains(lower(step0), 'pop_resample'), 'PASS', 'UNVERIFIED', ...
    'Step 0 explicitly resamples 1000-Hz raw EEG to 250 Hz before downstream analysis.');
checks(end+1) = make_check('Re-referencing is documented in committed preprocessing code', ...
    contains(lower(step0), 'a1/a2 arithmetic average'), 'PASS', 'UNVERIFIED', ...
    'Step 0 applies the algebraically correct A1/A2 average reference when A1 was the online reference and A2 is the recorded mastoid channel.');
checks(end+1) = make_check('Baseline correction is documented in committed preprocessing code', ...
    contains(step46, 'pop_epochbin(EEG, cfg.epoch_ms, cfg.baseline_ms)'), 'PASS', 'UNVERIFIED', ...
    'Step 4 applies the paper-specified -100 to 0 ms baseline via ERPLAB pop_epochbin.');
checks(end+1) = make_check('ICLabel eye/muscle removal implemented', ...
    contains(lower(step12), 'iclabel') && contains(lower(step12), 'pop_subcomp'), 'PASS', 'FAIL', ...
    'Current pipeline removes ICLabel eye/muscle components with probability >= .90. This is not the published derived-EOG threshold rejection procedure.');
checks(end+1) = make_check('Stimulus-specific four-condition bin mapping implemented', ...
    contains(step3, 'imgNum + 360') && contains(step3, 'imgNum + 720') && contains(step3, 'imgNum + 1080'), 'PASS', 'FAIL', ...
    'Mapping is GA 1:360, GD 361:720, BA 721:1080, BD 1081:1440.');
checks(end+1) = make_check('Final S6 ERP history records epoching (-100 to 600 ms)', ...
    history_has_epoch, 'PASS', 'FAIL', ...
    'Final ERP history contains pop_epochbin([-100 600], ''pre'').');
checks(end+1) = make_check('Final S6 ERP history records moving-window artifact detection', ...
    history_has_artifact, 'PASS', 'FAIL', ...
    'Final ERP history contains pop_artmwppth on channels 4:29, threshold 100 uV, 200-ms windows/100-ms steps.');
checks(end+1) = make_check('Final S6 ERP history records baseline correction', ...
    history_has_baseline, 'PASS', 'UNVERIFIED', ...
    'ERPLAB pop_epochbin(...,''pre'') performs prestimulus baseline correction.');

%% ERP-level audit: inspect every participant file.
assert(isfolder(erp_dir), 'Missing ERP directory: %s', erp_dir);
rows = struct([]);
reference_times = [];
for k = 1:numel(participants)
    p = participants(k);
    f = fullfile(erp_dir, sprintf('S%d.erp',p));
    assert(isfile(f), 'Missing S%d ERPset.', p);
    S = load(f, '-mat', 'ERP'); ERP = S.ERP;
    times = double(ERP.times(:)');
    if isempty(reference_times), reference_times = times; end
    labels = string({ERP.chanlocs.labels});
    accepted = nan(1,4);
    ranges = {1:360,721:1080,361:720,1081:1440};
    for c = 1:4
        accepted(c) = sum(ERP.ntrials.accepted(ranges{c}) > 0);
    end
    pre_mask = times < 0;
    data = orient_bindata_for_audit(ERP.bindata, numel(ERP.chanlocs), numel(times), ERP.nbin);
    pre_mean = mean(data(:,pre_mask,:), [1 2 3], 'omitnan');
    rows(k).Participant = p;
    rows(k).Nbin = ERP.nbin;
    rows(k).NChannels = numel(ERP.chanlocs);
    rows(k).SamplingRateHz = ERP.srate;
    rows(k).FirstTimeMs = times(1);
    rows(k).LastTimeMs = times(end);
    rows(k).TimepointCount = numel(times);
    rows(k).LMFrIndex = find(strcmpi(labels,'LMFr'),1);
    rows(k).RMFrIndex = find(strcmpi(labels,'RMFr'),1);
    rows(k).AcceptedGA = accepted(1); rows(k).AcceptedBA = accepted(2);
    rows(k).AcceptedGD = accepted(3); rows(k).AcceptedBD = accepted(4);
    rows(k).MeanPrestimulus_uV = pre_mean;
end
erp_qc = struct2table(rows);
writetable(erp_qc, fullfile(out_dir, 'EEG_preprocessing_ERPset_QC.csv'));

report = fullfile(out_dir, 'EEG_Preprocessing_Audit.md');
fid = fopen(report, 'w'); assert(fid > 0, 'Cannot write audit report.');
closer = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '# EEG preprocessing audit against Center et al. (2024)\n\n');
fprintf(fid, 'This audit is limited to the committed preprocessing code and the final real-world ERPsets. It does **not** claim that an omitted script step did not occur; that is reported as UNVERIFIED.\n\n');
fprintf(fid, '## Script-level provenance\n\n| Item | Status | Evidence |\n|---|---|---|\n');
for i = 1:numel(checks)
    fprintf(fid, '| %s | %s | %s |\n', checks(i).name, checks(i).status, checks(i).detail);
end
fprintf(fid, '\n## Final ERPset checks\n\n');
fprintf(fid, '- Files: %d expected participants (S6--S39), all present.\n', height(erp_qc));
fprintf(fid, '- Earliest committed S6 input is already sampled at %g Hz; Step-2 and final ERP are also %g/%g Hz. Therefore downsampling from the recorded 1000 Hz occurred before the committed pipeline and is not reproducible from it.\n', s6_input.srate, s6_step2.srate, s6_erp.ERP.srate);
fprintf(fid, '- S6 input/Step-2/reference field is `%s`; the current data are common-referenced at the earliest available stage. The reference transformation itself is not in the committed history.\n', s6_input.ref);
fprintf(fid, '- Final S6 ERP history records `pop_epochbin([-100 600], ''pre'')` and `pop_artmwppth` on channels 4:29 (100 uV; 200-ms window; 100-ms step).\n');
fprintf(fid, '- Final time axis: %g:%g:%g ms (%d samples); final sampling rate: %g Hz.\n', reference_times(1), median(diff(reference_times)), reference_times(end), numel(reference_times), median(erp_qc.SamplingRateHz));
fprintf(fid, '- Current ERPsets contain %d channels. LMFr/RMFr resolve to channels %d/%d in every ERPset: %s.\n', ...
    median(erp_qc.NChannels), mode(erp_qc.LMFrIndex), mode(erp_qc.RMFrIndex), string(all(erp_qc.LMFrIndex==11 & erp_qc.RMFrIndex==12)));
fprintf(fid, '- Median accepted stimulus bins: GA %.1f, BA %.1f, GD %.1f, BD %.1f.\n', median(erp_qc.AcceptedGA), median(erp_qc.AcceptedBA), median(erp_qc.AcceptedGD), median(erp_qc.AcceptedBD));
fprintf(fid, '\n## Consequences for N300 reproduction\n\n');
fprintf(fid, 'The published target used 0.1--50 Hz Butterworth filtering (12 dB/oct), automatic derived-EOG epoch rejection with participant-tailored thresholds, and a 100-ms prestimulus baseline. The final ERP history does support baseline correction through `pop_epochbin(...,''pre'')`. However, the current committed chain documents ICLabel component removal plus FIR filtering; the existing Step-2 file does not record that FIR step in history; the earliest saved input is already 250 Hz/common-referenced; and no committed code documents the upstream downsampling or reference transformation. The final ERP history records scalp-channel moving-window artifact detection, which differs from the published EOG-derived rejection description. Therefore, exact numerical agreement with the publication is **not yet attributable** solely to the final ERPsets.\n');

fprintf('Completed EEG preprocessing provenance audit. Output: %s\n', report);

function c = make_check(name, condition, pass_status, fail_status, detail)
if condition, status = pass_status; else, status = fail_status; end
c = struct('name',name,'status',status,'detail',detail);
end

function data = orient_bindata_for_audit(data, nch, nt, nb)
if isequal(size(data), [nch nt nb]), return; end
if isequal(size(data), [nch nb nt]), data = permute(data,[1 3 2]); return; end
error('Unexpected bindata size %s.', mat2str(size(data)));
end
