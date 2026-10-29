%% Independent reproduction of Center, Federmeier, & Beck (2024) N300 results
%
% Reproduces the preregistered REAL-WORLD statistical-regularity analysis
% from the participant ERPsets, without using any RSA cache or RSA ROI.
%
% Ground-truth analysis definition (Center et al., 2024, JOCN,
% doi:10.1162/jocn_a_02181):
%   - participants S6:S39 (N = 34, including S19)
%   - LMFr + RMFr ROI
%   - mean amplitude from 250--400 ms
%   - good-vs-bad tests: paired, one-sided (bad more negative)
%   - attention comparison: paired, two-sided, followed by a TOST using
%     the prespecified smallest effect size of interest dz = 0.3.
%
% The repository's stimulus-specific ERP bin convention is verified here:
%   1:360     good-attended
%   361:720   good-distracted
%   721:1080  bad-attended
%   1081:1440 bad-distracted
%
% Outputs are intentionally separate from canonical RSA results:
% RSA_Outputs/Integrity_Audit/Center2024_N300_Reproduction/

clear; clc;

%% Paths and fixed analysis definition
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
root_dir = fileparts(fileparts(fileparts(repo_dir)));
erp_dir = fullfile(root_dir, 'ERP_real_world(8)');
out_dir = fullfile(repo_dir, 'RSA_Outputs', 'Integrity_Audit', ...
    'Center2024_N300_Reproduction');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

participants = (6:39)';
condition_names = {'good_attended','bad_attended', ...
                   'good_distracted','bad_distracted'};
condition_labels = {'Good-attended','Bad-attended', ...
                    'Good-distracted','Bad-distracted'};
bin_groups = {1:360, 721:1080, 361:720, 1081:1440};
expected_labels = {'LMFr','RMFr'};
requested_window_ms = [250 400];
se_soi_dz = 0.3;

assert(isfolder(erp_dir), 'ERP directory not found: %s', erp_dir);

%% Load all participant ERPsets and extract the N300 ROI independently
n_participants = numel(participants);
participant_amplitudes = nan(n_participants, numel(condition_names));
accepted_counts = nan(n_participants, numel(condition_names));
roi_waveforms = [];
times = [];
roi_indices = [];
qc = struct([]);

for p = 1:n_participants
    subject = participants(p);
    erp_file = fullfile(erp_dir, sprintf('S%d.erp', subject));
    assert(isfile(erp_file), 'Missing ERPset for S%d: %s', subject, erp_file);
    loaded = load(erp_file, '-mat', 'ERP');
    ERP = loaded.ERP;

    assert(isfield(ERP, 'nbin') && ERP.nbin == 1440, ...
        'S%d does not contain the expected 1440 stimulus-specific bins.', subject);
    assert(isfield(ERP, 'times') && isfield(ERP, 'bindata'), ...
        'S%d ERPset lacks times or bindata.', subject);

    current_times = double(ERP.times(:)');
    if isempty(times)
        times = current_times;
        assert(isequal(times, -100:4:596), ...
            'Expected the current ERP time axis -100:4:596; got %s.', mat2str(times));
        labels = cellstr(string({ERP.chanlocs.labels}));
        roi_indices = cellfun(@(label) find(strcmpi(labels, label), 1), expected_labels);
        assert(all(~cellfun(@isempty, num2cell(roi_indices))), ...
            'LMFr/RMFr are not both present in ERP.chanlocs.labels.');
        assert(isequal(roi_indices, [11 12]), ...
            'LMFr/RMFr resolved to %s rather than expected channels [11 12].', ...
            mat2str(roi_indices));
        time_mask = times >= requested_window_ms(1) & times <= requested_window_ms(2);
        actual_window_times = times(time_mask);
        assert(~isempty(actual_window_times), 'No samples in the requested N300 window.');
        roi_waveforms = nan(n_participants, numel(condition_names), numel(times));
    else
        assert(isequal(current_times, times), 'Time axis differs for S%d.', subject);
    end

    data = orient_bindata(ERP.bindata, numel(ERP.chanlocs), numel(times), ERP.nbin);
    accepted = accepted_bin_mask(ERP, data);
    for c = 1:numel(condition_names)
        bins = bin_groups{c};
        valid_bins = bins(accepted(bins));
        assert(~isempty(valid_bins), 'S%d has no accepted bins for %s.', ...
            subject, condition_names{c});
        accepted_counts(p, c) = numel(valid_bins);
        % Average bins first.  Rejected bins are never represented by zeros here.
        waveform_by_channel = mean(data(roi_indices, :, valid_bins), 3, 'omitnan');
        roi_waveform = mean(waveform_by_channel, 1, 'omitnan');
        roi_waveforms(p, c, :) = roi_waveform;
        participant_amplitudes(p, c) = mean(roi_waveform(time_mask), 'omitnan');
    end

    qc(p).Participant = subject;
    qc(p).Nbin = ERP.nbin;
    qc(p).SamplingRateHz = ERP.srate;
    qc(p).Channels = numel(ERP.chanlocs);
    qc(p).LMFrIndex = roi_indices(1);
    qc(p).RMFrIndex = roi_indices(2);
end

%% Preregistered paired tests and equivalence test
% Positive values mean that bad images were more negative than good images.
attended_effect = participant_amplitudes(:, 1) - participant_amplitudes(:, 2);
distracted_effect = participant_amplitudes(:, 3) - participant_amplitudes(:, 4);
attention_difference = attended_effect - distracted_effect;

attended_test = paired_test(attended_effect, 'right', 'Good - bad (attended)');
distracted_test = paired_test(distracted_effect, 'right', 'Good - bad (distracted)');
attention_test = paired_test(attention_difference, 'both', ...
    '(Good - bad attended) - (Good - bad distracted)');
equivalence_test = paired_tost_dz(attention_difference, se_soi_dz);

%% Published reference values (full N=34 sample; paper Figure 3/results)
published = struct();
published.good_attended = -5.89; published.se_good_attended = 0.37;
published.bad_attended = -6.56;  published.se_bad_attended = 0.39;
published.good_distracted = -6.40; published.se_good_distracted = 0.28;
published.bad_distracted = -6.82;  published.se_bad_distracted = 0.31;
published.attended_t = 4.71; published.attended_dz = 0.81; published.attended_bf = 1040;
published.distracted_t = 2.20; published.distracted_dz = 0.38; published.distracted_bf = 2.35;
published.attention_t = 1.10; published.attention_dz = 0.19; published.attention_bf = 0.24;

%% Write participant-level data and a machine-readable results table
amplitude_table = table(participants, participant_amplitudes(:,1), participant_amplitudes(:,2), ...
    participant_amplitudes(:,3), participant_amplitudes(:,4), ...
    attended_effect, distracted_effect, attention_difference, ...
    accepted_counts(:,1), accepted_counts(:,2), accepted_counts(:,3), accepted_counts(:,4), ...
    'VariableNames', {'Participant','GoodAttended_uV','BadAttended_uV', ...
    'GoodDistracted_uV','BadDistracted_uV','GoodMinusBad_Attended_uV', ...
    'GoodMinusBad_Distracted_uV','AttentionDifference_uV', ...
    'Accepted_GoodAttended','Accepted_BadAttended', ...
    'Accepted_GoodDistracted','Accepted_BadDistracted'});
writetable(amplitude_table, fullfile(out_dir, 'participant_N300_amplitudes.csv'));
writetable(struct2table(qc), fullfile(out_dir, 'ERPset_QC.csv'));

test_names = {'Good-vs-bad, attended (one-tailed)'; ...
              'Good-vs-bad, distracted (one-tailed)'; ...
              'Attention difference (two-tailed)'; ...
              'Equivalence of attention difference (TOST)'};
tests = [attended_test, distracted_test, attention_test];
summary_table = table(string(test_names), nan(4,1), nan(4,1), nan(4,1), ...
    nan(4,1), nan(4,1), nan(4,1), nan(4,1), strings(4,1), ...
    'VariableNames', {'Test','MeanDifference_uV','t','df','p','Cohen_dz', ...
    'CI95Low_uV','CI95High_uV','Decision'});
for i = 1:3
    summary_table.MeanDifference_uV(i) = tests(i).mean;
    summary_table.t(i) = tests(i).t;
    summary_table.df(i) = tests(i).df;
    summary_table.p(i) = tests(i).p;
    summary_table.Cohen_dz(i) = tests(i).dz;
    summary_table.CI95Low_uV(i) = tests(i).ci(1);
    summary_table.CI95High_uV(i) = tests(i).ci(2);
    summary_table.Decision(i) = string(tests(i).decision);
end
summary_table.MeanDifference_uV(4) = equivalence_test.mean;
summary_table.t(4) = equivalence_test.t_lower;
summary_table.df(4) = equivalence_test.df;
summary_table.p(4) = equivalence_test.p_tost;
summary_table.Cohen_dz(4) = equivalence_test.dz;
summary_table.CI95Low_uV(4) = equivalence_test.ci90(1);
summary_table.CI95High_uV(4) = equivalence_test.ci90(2);
summary_table.Decision(4) = string(equivalence_test.decision);
writetable(summary_table, fullfile(out_dir, 'N300_reproduction_statistics.csv'));

%% Grand-average waveform figure (participant-level grand mean)
grand_waveforms = squeeze(mean(roi_waveforms, 1, 'omitnan'));
fig = figure('Color', 'w', 'Units', 'pixels', 'Position', [100 100 1150 560]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
line_colors = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.00 0.45 0.74; 0.85 0.33 0.10];
line_styles = {'-','-','--','--'};
for panel = 1:2
    ax = nexttile(panel); hold(ax, 'on');
    if panel == 1, cidx = [1 2]; panel_title = 'Attended'; else, cidx = [3 4]; panel_title = 'Distracted'; end
    xpatch = [requested_window_ms(1) requested_window_ms(2) requested_window_ms(2) requested_window_ms(1)];
    ypatch = [-12 -12 4 4];
    patch(ax, xpatch, ypatch, [0.88 0.88 0.88], 'EdgeColor', 'none', 'FaceAlpha', 0.55, 'HandleVisibility','off');
    xline(ax, 0, ':k', 'LineWidth', 1.2, 'HandleVisibility','off');
    for k = 1:numel(cidx)
        c = cidx(k);
        plot(ax, times, grand_waveforms(c,:), 'Color', line_colors(c,:), ...
            'LineStyle', line_styles{c}, 'LineWidth', 2.0, ...
            'DisplayName', condition_labels{c});
    end
    set(ax, 'YDir', 'reverse', 'FontName', 'Arial', 'FontSize', 12, 'LineWidth', 1.1);
    xlim(ax, [-100 596]); ylim(ax, [-12 4]); grid(ax, 'on');
    xlabel(ax, 'Time (ms)', 'FontWeight', 'bold'); ylabel(ax, 'Amplitude (\muV)', 'FontWeight', 'bold');
    title(ax, sprintf('%s: LMFr + RMFr', panel_title), 'FontWeight', 'bold');
    legend(ax, 'Location', 'southoutside', 'Orientation', 'horizontal', 'Box', 'off');
end
sgtitle('Independent reproduction: real-world N300 grand averages (N = 34)', 'FontWeight', 'bold');
exportgraphics(fig, fullfile(out_dir, 'Center2024_realworld_N300_grand_averages.png'), 'Resolution', 300);
exportgraphics(fig, fullfile(out_dir, 'Center2024_realworld_N300_grand_averages.pdf'), 'ContentType', 'vector');
close(fig);

%% Human-readable report
report_file = fullfile(out_dir, 'Center2024_N300_Reproduction_Report.md');
fid = fopen(report_file, 'w');
assert(fid > 0, 'Could not write %s', report_file);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '# Independent reproduction of Center et al. (2024) real-world N300\n\n');
fprintf(fid, '## Locked analysis definition\n\n');
fprintf(fid, '- Participants: S6--S39 (N = %d), including S19.\n', n_participants);
fprintf(fid, '- ROI: LMFr + RMFr (validated at ERP channels %d and %d).\n', roi_indices(1), roi_indices(2));
fprintf(fid, '- Requested window: %d--%d ms; sampled ERP points actually used: %d--%d ms (%d points at 250 Hz).\n', ...
    requested_window_ms(1), requested_window_ms(2), actual_window_times(1), actual_window_times(end), numel(actual_window_times));
fprintf(fid, '- Bin mapping: GA 1:360; GD 361:720; BA 721:1080; BD 1081:1440. Rejected bins were omitted, never zero-filled.\n\n');
fprintf(fid, '## Reproduction results\n\n');
fprintf(fid, '| Test | This run | Published full-sample reference | Difference / assessment |\n|---|---|---|---|\n');
fprintf(fid, '| Attended good--bad | M=%.3f uV; t(%d)=%.3f; p(one-sided)=%.6f; dz=%.3f | t(33)=4.71; dz=.81; BF=1040 | dt=%.3f; ddz=%.3f |\n', ...
    attended_test.mean, attended_test.df, attended_test.t, attended_test.p, attended_test.dz, attended_test.t-published.attended_t, attended_test.dz-published.attended_dz);
fprintf(fid, '| Distracted good--bad | M=%.3f uV; t(%d)=%.3f; p(one-sided)=%.6f; dz=%.3f | t(33)=2.20; dz=.38; BF=2.35 | dt=%.3f; ddz=%.3f |\n', ...
    distracted_test.mean, distracted_test.df, distracted_test.t, distracted_test.p, distracted_test.dz, distracted_test.t-published.distracted_t, distracted_test.dz-published.distracted_dz);
fprintf(fid, '| Attention difference | M=%.3f uV; t(%d)=%.3f; p(two-sided)=%.6f; dz=%.3f | t(33)=1.10; dz=.19; BF=.24 | dt=%.3f; ddz=%.3f |\n', ...
    attention_test.mean, attention_test.df, attention_test.t, attention_test.p, attention_test.dz, attention_test.t-published.attention_t, attention_test.dz-published.attention_dz);
fprintf(fid, '| TOST, dz bounds +/- %.1f | p_lower=%.6f; p_upper=%.6f; p_TOST=%.6f; %s | Paper specified SESOI dz=.3; no numerical TOST result reported in the main text | Exact implementation reported here |\n\n', ...
    se_soi_dz, equivalence_test.p_lower, equivalence_test.p_upper, equivalence_test.p_tost, equivalence_test.decision);
fprintf(fid, '## Condition means\n\n');
for c = 1:4
    vals = participant_amplitudes(:,c);
    fprintf(fid, '- %s: M = %.3f uV, SE = %.3f uV, median accepted bins = %.1f.\n', ...
        condition_labels{c}, mean(vals), std(vals)/sqrt(n_participants), median(accepted_counts(:,c)));
end
fprintf(fid, '\nPublished means (uV): GA %.2f, BA %.2f, GD %.2f, BD %.2f.\n', ...
    published.good_attended, published.bad_attended, published.good_distracted, published.bad_distracted);
fprintf(fid, '\n## Interpretation safeguards\n\n');
fprintf(fid, 'This script uses the current stimulus-specific ERPsets, not the original OSF participant-amplitude file. Any numerical mismatch therefore localizes to preprocessing/epoch rejection, ERP averaging, or the present ERPset provenance; it is not corrected by changing the original N300 specification. Bayes factors are quoted from the publication for comparison but are not recomputed here because the original R BayesFactor settings/data file are not available in this repository.\n');

fprintf('Completed independent Center et al. N300 reproduction. Outputs: %s\n', out_dir);

function data = orient_bindata(data, n_channels, n_times, n_bins)
% Return channels x time x bins for either common ERPLAB storage ordering.
sz = size(data);
assert(ndims(data) == 3, 'ERP.bindata must be 3-D; got %s.', mat2str(sz));
if isequal(sz, [n_channels, n_times, n_bins])
    return;
elseif isequal(sz, [n_channels, n_bins, n_times])
    data = permute(data, [1 3 2]);
else
    error('Unrecognized ERP.bindata dimensions %s.', mat2str(sz));
end
end

function accepted = accepted_bin_mask(ERP, data)
% ntrials.accepted is primary; nonzero waveform detects a malformed ERPset.
n_bins = size(data,3);
if isfield(ERP, 'ntrials') && isfield(ERP.ntrials, 'accepted') && ...
        numel(ERP.ntrials.accepted) == n_bins
    accepted = ERP.ntrials.accepted(:)' > 0;
else
    warning('ERP.ntrials.accepted unavailable; using nonzero-waveform fallback.');
    accepted = squeeze(any(any(abs(data) > 0, 1), 2))';
end
nonzero = squeeze(any(any(abs(data) > 0, 1), 2))';
assert(all(~accepted | nonzero), 'Accepted ERP bins contain only zeros.');
end

function out = paired_test(difference, tail, label)
difference = difference(isfinite(difference));
n = numel(difference); df = n - 1;
[~, p, ~, stats] = ttest(difference, 0, 'Alpha', 0.05, 'Tail', tail);
% Always report a conventional two-sided 95%% CI, even for preregistered
% directional tests; MATLAB otherwise returns an infinite one-sided bound.
[~, ~, ci] = ttest(difference, 0, 'Alpha', 0.05, 'Tail', 'both');
out = struct('label', label, 'n', n, 'df', df, 'mean', mean(difference), ...
    'sd', std(difference), 't', stats.tstat, 'p', p, 'ci', ci, ...
    'dz', mean(difference) / std(difference), ...
    'decision', sprintf('%s-tail paired t test', tail));
end

function out = paired_tost_dz(difference, bound_dz)
% Paired TOST. Convert dz bounds to raw uV using this contrast's SD.
difference = difference(isfinite(difference));
n = numel(difference); df = n - 1;
m = mean(difference); sd = std(difference); se = sd/sqrt(n);
bound_raw = bound_dz * sd;
t_lower = (m - (-bound_raw)) / se;
t_upper = (m - bound_raw) / se;
p_lower = 1 - tcdf(t_lower, df);
p_upper = tcdf(t_upper, df);
[~,~,ci90] = ttest(difference, 0, 'Alpha', 0.10, 'Tail', 'both');
if max(p_lower, p_upper) < 0.05
    decision = 'equivalent within +/- dz 0.3';
else
    decision = 'inconclusive for equivalence within +/- dz 0.3';
end
out = struct('n',n,'df',df,'mean',m,'dz',m/sd,'bound_dz',bound_dz, ...
    'bound_raw_uV',bound_raw,'t_lower',t_lower,'t_upper',t_upper, ...
    'p_lower',p_lower,'p_upper',p_upper,'p_tost',max(p_lower,p_upper), ...
    'ci90',ci90,'decision',decision);
end
