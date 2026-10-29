%% ROI analysis of attention and exemplar representativeness
% Audit copy of the canonical procedure. Reads only rebuilt audit caches and
% writes only to Integrity_Audit/Full_Rebuild. Select zscore or raw with
% RSA_AUDIT_VARIANT=rebuilt_zscore or rebuilt_raw.
% This analysis is separate from the Places365-minus-ImageNet Delta RSA
% ROI analysis. It uses participant-level RSA values for the four
% experimental conditions and tests planned within-participant contrasts.
%
% Primary analysis:
%   1) attention main effect:
%      mean(good-attended, bad-attended) -
%      mean(good-distracted, bad-distracted)
%   2) representativeness main effect:
%      mean(good-attended, good-distracted) -
%      mean(bad-attended, bad-distracted)
%   3) attention x representativeness interaction:
%      (good-attended - good-distracted) -
%      (bad-attended - bad-distracted)
%   4) bad-exemplar simple attention effect:
%      bad-attended - bad-distracted
%
% Two-sided participant sign-flip tests use 10,000 permutations. Bootstrap
% confidence intervals use 10,000 participant resamples. Benjamini-Yekutieli
% (BY) FDR controls the eight primary model-level tests for ResNet50-Places365.
% The other five model combinations form separate secondary families. Each
% model's layer-wise family spans both ROIs, all four contrasts, and layers.
%
% The script also audits valid stimulus counts and participant-specific bin
% to CNN-stimulus mappings. Conditions contain different stimuli, so the
% participant is the repeated-measures unit; the analysis does not make a
% paired-image claim. A post-hoc sensitivity diagnostic retains participants
% with at least 150 valid stimuli in every condition; it is not primary.

clear; clc;

%% Paths and fixed analysis definitions
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
cache_dir = fullfile(repo_dir, 'RSA_Outputs', 'Integrity_Audit', 'Full_Rebuild');
audit_variant = getenv('RSA_AUDIT_VARIANT');
assert(ismember(audit_variant, {'rebuilt_zscore', 'rebuilt_raw'}), ...
    'Set RSA_AUDIT_VARIANT to rebuilt_zscore or rebuilt_raw.');
output_dir = fullfile(cache_dir, ['condition_roi_' audit_variant]);
if ~exist(output_dir, 'dir'), mkdir(output_dir); end

participant_ids = (6:39)';
condition_names = ["good_attended", "bad_attended", ...
    "good_distracted", "bad_distracted"];
condition_labels = ["Good-attended", "Bad-attended", ...
    "Good-distracted", "Bad-distracted"];

roi_defs = struct( ...
    'name', {"ROI_80_200ms", "ROI_250_350ms"}, ...
    'requested_start_ms', {80, 250}, ...
    'requested_end_ms', {200, 350});

contrast_names = ["Attention", "Representativeness", ...
    "Attention_x_Representativeness", "Bad_Attention_SimpleEffect"];
contrast_labels = [ ...
    "Attended - distracted", ...
    "Good - bad", ...
    "(Good-attended - good-distracted) - (Bad-attended - bad-distracted)", ...
    "Bad-attended - bad-distracted"];
contrast_weights = [ ...
     0.5,  0.5, -0.5, -0.5; ...
     0.5, -0.5,  0.5, -0.5; ...
     1.0, -1.0, -1.0,  1.0; ...
     0.0,  1.0,  0.0, -1.0];

alpha = 0.05;
minimum_valid_stimuli = 150;
num_permutations = 10000;
num_bootstraps = 10000;
rng(42, 'twister');

model_specs = struct( ...
    'model', {"AlexNet", "AlexNet", "ResNet18", "ResNet18", ...
              "ResNet50", "ResNet50"}, ...
    'pretraining', {"ImageNet", "Places365", "ImageNet", "Places365", ...
                    "ImageNet", "Places365"}, ...
    'cache_file', { ...
        "RSA_timecourse_data_cache_alexnet_imagenet_rdm.mat", ...
        "RSA_timecourse_data_cache_alexnet_places365_rdm.mat", ...
        "RSA_timecourse_data_cache_resnet18_imagenet_rdm.mat", ...
        "RSA_timecourse_data_cache_resnet18_places365_rdm.mat", ...
        "RSA_timecourse_data_cache_resnet50_imagenet_rdm.mat", ...
        "RSA_timecourse_data_cache_resnet50_places365_rdm.mat"}, ...
    'expected_layers', {5, 5, 17, 17, 49, 49});

fprintf('============================================================\n');
fprintf('CONDITION-LEVEL ROI ANALYSIS\n');
fprintf('Attention, representativeness, and their interaction\n');
fprintf('============================================================\n');

%% Audit valid stimuli and participant-specific mappings
erp_dir = locate_erp_directory(repo_dir);
if strlength(erp_dir) == 0
    error(['ERP_real_world(8) is required for the stimulus audit and ' ...
        'sensitivity analysis. Restore it before running statistics.']);
else
    fprintf('Auditing ERPsets in: %s\n', erp_dir);
    [stimulus_table, overlap_table, stimulus_summary, allocation_table] = ...
        audit_valid_stimuli(erp_dir, participant_ids, condition_names);
    primary_participants = true(height(stimulus_table), 1);
    sensitivity_participants = stimulus_table.MinValidStimuli >= ...
        minimum_valid_stimuli;
    stimulus_table.PrimaryIncluded = primary_participants;
    stimulus_table.SensitivityIncluded = sensitivity_participants;
    if nnz(sensitivity_participants) < 3
        error('Sensitivity sample has fewer than 3 participants.');
    end
    if any(overlap_table{:, 2:end} ~= 0, 'all')
        error('Condition stimulus sets overlap unexpectedly.');
    end
    if any(stimulus_table.AllVsScalpValidityMismatch)
        error('Scalp and all-channel valid-bin masks disagree.');
    end
    fprintf(['Sensitivity threshold: >= %d valid stimuli in every ' ...
        'condition; retained %d/%d participants.\n'], ...
        minimum_valid_stimuli, nnz(sensitivity_participants), ...
        numel(sensitivity_participants));
end

%% Load and validate the six participant-level RSA caches
cache_data = cell(numel(model_specs), 1);
cache_qc_rows = struct([]);
reference_times = [];

for spec_idx = 1:numel(model_specs)
    spec = model_specs(spec_idx);
    cache_slug = erase(erase(char(spec.cache_file), ...
        'RSA_timecourse_data_cache_'), '_rdm.mat');
    cache_path = fullfile(cache_dir, ...
        ['cache_' audit_variant '_' cache_slug '.mat']);
    if ~isfile(cache_path)
        error('Missing participant-level cache: %s', cache_path);
    end
    S = load(cache_path);
    required = {'timecourse_RSA', 'time_points', 'representation_type'};
    for field_idx = 1:numel(required)
        if ~isfield(S, required{field_idx})
            error('Missing variable "%s" in %s.', required{field_idx}, cache_path);
        end
    end

    rsa_size = size(S.timecourse_RSA);
    expected_size = [numel(participant_ids), spec.expected_layers, ...
        numel(condition_names), numel(S.time_points)];
    if ~isequal(rsa_size, expected_size)
        error('Unexpected cache dimensions in %s: got %s, expected %s.', ...
            cache_path, mat2str(rsa_size), mat2str(expected_size));
    end
    if ~contains(lower(string(S.representation_type)), "rdm")
        error('Cache is not marked as RDM-derived: %s', cache_path);
    end
    if isempty(reference_times)
        reference_times = double(S.time_points(:)');
        if ~isequal(reference_times, -100:4:596)
            error('Expected exact -100:4:596 time axis; found %s.', ...
                mat2str(reference_times));
        end
    elseif ~isequal(reference_times, double(S.time_points(:)'))
        error('Time axes differ across participant-level caches.');
    end

    for condition_idx = 1:numel(condition_names)
        condition_data = S.timecourse_RSA(:, :, condition_idx, :);
        finite_by_cell = squeeze(sum(isfinite(condition_data), 1));
        row = numel(cache_qc_rows) + 1;
        cache_qc_rows(row).Model = spec.model;
        cache_qc_rows(row).Pretraining = spec.pretraining;
        cache_qc_rows(row).Condition = condition_names(condition_idx);
        cache_qc_rows(row).Participants = rsa_size(1);
        cache_qc_rows(row).Layers = rsa_size(2);
        cache_qc_rows(row).Timepoints = rsa_size(4);
        cache_qc_rows(row).FiniteFraction = ...
            nnz(isfinite(condition_data)) / numel(condition_data);
        cache_qc_rows(row).MinFiniteParticipantsPerLayerTimeCell = ...
            min(finite_by_cell, [], 'all');
        cache_qc_rows(row).RepresentationType = string(S.representation_type);
    end
    cache_data{spec_idx} = S;
    fprintf('Loaded %-8s %-9s: %d participants x %d layers x 4 x %d times\n', ...
        spec.model, spec.pretraining, rsa_size(1), rsa_size(2), rsa_size(4));
end
cache_qc_table = struct2table(cache_qc_rows);

%% Planned ROI contrasts at architecture and layer levels
model_rows = struct([]);
layer_rows = struct([]);
stability_rows = struct([]);
condition_rows = struct([]);
participant_rows = struct([]);

analysis_sets = ["Primary_N34", "PostHoc_Min150"];
analysis_masks = {primary_participants, sensitivity_participants};

for spec_idx = 1:numel(model_specs)
    spec = model_specs(spec_idx);
    S = cache_data{spec_idx};
    layer_labels = get_layer_labels(spec.model, spec.expected_layers);

    for roi_idx = 1:numel(roi_defs)
        roi = roi_defs(roi_idx);
        roi_mask = reference_times >= roi.requested_start_ms & ...
            reference_times <= roi.requested_end_ms;
        sampled_times = reference_times(roi_mask);
        if isempty(sampled_times), error('No samples in %s.', roi.name); end

        % participant x layer x condition
        roi_scores = reshape(mean(S.timecourse_RSA(:, :, :, roi_mask), ...
            4, 'omitnan'), numel(participant_ids), spec.expected_layers, 4);
        if ndims(roi_scores) ~= 3
            error('Unexpected ROI score dimensions for %s %s.', ...
                spec.model, spec.pretraining);
        end

        for condition_idx = 1:4
            participant_means = reshape(mean(roi_scores(:, :, condition_idx), ...
                2, 'omitnan'), numel(participant_ids), 1);
            valid_means = participant_means(isfinite(participant_means));
            if numel(valid_means) >= 3
                bootstrap_indices = randi(numel(valid_means), ...
                    num_bootstraps, numel(valid_means));
                ci = prctile(mean(valid_means(bootstrap_indices), 2), [2.5, 97.5]);
            else
                ci = [NaN, NaN];
            end
            row = struct('Model', spec.model, 'Pretraining', spec.pretraining, ...
                'ROI', roi.name, 'Condition', condition_names(condition_idx), ...
                'ConditionLabel', condition_labels(condition_idx), ...
                'N', numel(valid_means), 'MeanRSA', mean(valid_means, 'omitnan'), ...
                'SD', std(valid_means, 0, 'omitnan'), ...
                'BootstrapCILower', ci(1), 'BootstrapCIUpper', ci(2));
            condition_rows = append_struct(condition_rows, row);
            for participant_idx = 1:numel(participant_ids)
                row = struct('Participant', participant_ids(participant_idx), ...
                    'Model', spec.model, 'Pretraining', spec.pretraining, ...
                    'ROI', roi.name, 'Condition', condition_names(condition_idx), ...
                    'MeanRSA_AcrossLayers', participant_means(participant_idx), ...
                    'ValidStimuli', stimulus_table{participant_idx, condition_idx + 1}, ...
                    'SensitivityIncluded', sensitivity_participants(participant_idx));
                participant_rows = append_struct(participant_rows, row);
            end
        end

        % Descriptive alternating-bin temporal stability. This is not
        % independent-trial or independent-stimulus reliability.
        roi_indices = find(roi_mask);
        odd_indices = roi_indices(1:2:end);
        even_indices = roi_indices(2:2:end);
        odd_scores = squeeze(mean(S.timecourse_RSA(:, :, :, odd_indices), ...
            4, 'omitnan'));
        even_scores = squeeze(mean(S.timecourse_RSA(:, :, :, even_indices), ...
            4, 'omitnan'));
        for layer_idx = 1:spec.expected_layers
            for condition_idx = 1:numel(condition_names)
                x = odd_scores(:, layer_idx, condition_idx);
                y = even_scores(:, layer_idx, condition_idx);
                valid = isfinite(x) & isfinite(y);
                if nnz(valid) >= 3
                    r = corr(x(valid), y(valid), 'Type', 'Pearson');
                else
                    r = NaN;
                end
                if isfinite(r) && abs(1 + r) > eps
                    spearman_brown = 2 * r / (1 + r);
                else
                    spearman_brown = NaN;
                end
                descriptor = common_descriptor(spec, roi, ...
                    sampled_times, condition_names(condition_idx), ...
                    condition_labels(condition_idx), layer_idx, ...
                    layer_labels(layer_idx));
                descriptor.N = nnz(valid);
                descriptor.AlternatingBinPearsonR = r;
                descriptor.SpearmanBrownEstimate = spearman_brown;
                descriptor.Caution = ...
                    "Descriptive temporal stability; not independent trial/stimulus reliability";
                stability_rows = append_struct(stability_rows, descriptor);
            end
        end

        for set_idx = 1:numel(analysis_sets)
            participant_mask = analysis_masks{set_idx};
            analysis_set = analysis_sets(set_idx);
            selected_scores = roi_scores(participant_mask, :, :);
            model_condition_scores = reshape(mean(selected_scores, 2, 'omitnan'), ...
                nnz(participant_mask), 4);
            if size(model_condition_scores, 2) ~= numel(condition_names)
                error('Architecture-level condition dimension was lost.');
            end

            for contrast_idx = 1:numel(contrast_names)
                weights = contrast_weights(contrast_idx, :);

                model_contrast = weighted_condition_contrast( ...
                    model_condition_scores, weights);
                stats = one_sample_stats(model_contrast, alpha, num_permutations, num_bootstraps);
                descriptor = result_descriptor(spec, roi, ...
                    sampled_times, analysis_set, contrast_names(contrast_idx), ...
                    contrast_labels(contrast_idx), stats);
                descriptor.LayerIndex = 0;
                descriptor.LayerLabel = "Average across CNN layers";
                model_rows = append_struct(model_rows, descriptor);

                for layer_idx = 1:spec.expected_layers
                    layer_condition_scores = reshape( ...
                        selected_scores(:, layer_idx, :), nnz(participant_mask), 4);
                    layer_contrast = weighted_condition_contrast( ...
                        layer_condition_scores, weights);
                    stats = one_sample_stats(layer_contrast, alpha, num_permutations, num_bootstraps);
                    descriptor = result_descriptor(spec, roi, ...
                        sampled_times, analysis_set, contrast_names(contrast_idx), ...
                        contrast_labels(contrast_idx), stats);
                    descriptor.LayerIndex = layer_idx;
                    descriptor.LayerLabel = layer_labels(layer_idx);
                    layer_rows = append_struct(layer_rows, descriptor);
                end
            end
        end
    end
end

model_results = struct2table(model_rows);
layer_results = struct2table(layer_rows);
temporal_stability = struct2table(stability_rows);
condition_means = struct2table(condition_rows);
participant_scores = struct2table(participant_rows);

% Eight tests (two ROIs x four contrasts) per model-pretraining combination.
% ResNet50-Places365 is the preselected primary family; each of the other
% combinations is a separate secondary family.
model_family = model_results.Model + "|" + model_results.Pretraining + ...
    "|" + model_results.AnalysisSet;
model_results = add_by_fdr(model_results, model_family);

% Layer-wise family: all layers x four planned contrasts within one model,
% pretraining dataset, both ROIs, and analysis set.
layer_family = layer_results.Model + "|" + layer_results.Pretraining + "|" + ...
    layer_results.AnalysisSet;
layer_results = add_by_fdr(layer_results, layer_family);

%% Save one reader-facing workbook plus a concise text report
workbook = fullfile(output_dir, ...
    'Condition_ROI_Attention_Representativeness_Results.xlsx');
if isfile(workbook), delete(workbook); end
writetable(model_results, workbook, 'Sheet', 'ModelLevel');
writetable(layer_results, workbook, 'Sheet', 'LayerWise');
writetable(condition_means, workbook, 'Sheet', 'ConditionMeans');
writetable(participant_scores, workbook, 'Sheet', 'ParticipantScores');
writetable(cache_qc_table, workbook, 'Sheet', 'CacheQC');
writetable(temporal_stability, workbook, 'Sheet', 'TemporalStability');
if ~isempty(stimulus_table)
    writetable(stimulus_table, workbook, 'Sheet', 'StimulusCounts');
    writetable(stimulus_summary, workbook, 'Sheet', 'StimulusSummary');
    writetable(overlap_table, workbook, 'Sheet', 'StimulusOverlap');
    writetable(allocation_table, workbook, 'Sheet', 'StimulusAllocation');
end

report_file = fullfile(output_dir, 'Condition_ROI_Analysis_Report.txt');
write_analysis_report(report_file, model_results, layer_results, ...
    stimulus_table, stimulus_summary, overlap_table, allocation_table, cache_qc_table, ...
    temporal_stability, roi_defs, minimum_valid_stimuli, alpha);

fprintf('\nSaved canonical workbook:\n  %s\n', workbook);
fprintf('Saved analysis report:\n  %s\n', report_file);
fprintf('Condition-level ROI analysis complete.\n');

%% Local functions
function erp_dir = locate_erp_directory(start_dir)
    erp_dir = "";
    current = char(start_dir);
    while true
        candidate = fullfile(current, 'ERP_real_world(8)');
        if isfolder(candidate)
            erp_dir = string(candidate);
            return;
        end
        parent = fileparts(current);
        if strcmp(parent, current) || isempty(parent), return; end
        current = parent;
    end
end

function [stimulus_table, overlap_table, summary_table, allocation_table] = ...
        audit_valid_stimuli(erp_dir, participant_ids, condition_names)
    condition_bins = {1:360, 721:1080, 361:720, 1081:1440};
    n_participants = numel(participant_ids);
    counts = nan(n_participants, 4);
    pair_counts = nan(n_participants, 4);
    overlaps = nan(n_participants, 6);
    allocation_counts = zeros(720, 4);
    all_vs_scalp_mismatch = false(n_participants, 1);
    overlap_labels = ["GA_vs_BA", "GA_vs_GD", "GA_vs_BD", ...
        "BA_vs_GD", "BA_vs_BD", "GD_vs_BD"];

    for participant_idx = 1:n_participants
        participant = participant_ids(participant_idx);
        erp_file = fullfile(erp_dir, sprintf('S%d.erp', participant));
        if ~isfile(erp_file), error('Missing ERPset: %s', erp_file); end
        loaded = load(erp_file, '-mat');
        if ~isfield(loaded, 'ERP'), error('No ERP structure in %s.', erp_file); end
        ERP = loaded.ERP;
        if ERP.nbin < 1440 || size(ERP.bindata, 1) < 29
            error('Unexpected ERP dimensions in %s.', erp_file);
        end

        scalp_data = ERP.bindata(4:29, :, :);
        valid_scalp = squeeze(any(any(isfinite(scalp_data) & ...
            scalp_data ~= 0, 1), 2));
        valid_all = squeeze(any(any(isfinite(ERP.bindata) & ...
            ERP.bindata ~= 0, 1), 2));
        all_vs_scalp_mismatch(participant_idx) = ...
            any(valid_scalp(:) ~= valid_all(:));

        mapped_ids = cell(1, 4);
        for condition_idx = 1:4
            bins = condition_bins{condition_idx};
            bins = bins(valid_scalp(bins));
            counts(participant_idx, condition_idx) = numel(bins);
            pair_counts(participant_idx, condition_idx) = ...
                numel(bins) * (numel(bins) - 1) / 2;
            switch condition_idx
                case 1
                    ids = bins;
                case {2, 3}
                    ids = bins - 360;
                case 4
                    ids = bins - 720;
            end
            if any(ids < 1 | ids > 720) || numel(unique(ids)) ~= numel(ids)
                error('Invalid CNN stimulus mapping for S%d %s.', ...
                    participant, condition_names(condition_idx));
            end
            mapped_ids{condition_idx} = ids(:);
            allocation_counts(ids, condition_idx) = ...
                allocation_counts(ids, condition_idx) + 1;
        end

        overlap_idx = 0;
        for first = 1:3
            for second = (first + 1):4
                overlap_idx = overlap_idx + 1;
                overlaps(participant_idx, overlap_idx) = numel(intersect( ...
                    mapped_ids{first}, mapped_ids{second}));
            end
        end
    end

    stimulus_table = table(participant_ids, counts(:, 1), counts(:, 2), ...
        counts(:, 3), counts(:, 4), pair_counts(:, 1), pair_counts(:, 2), ...
        pair_counts(:, 3), pair_counts(:, 4), min(counts, [], 2), ...
        all_vs_scalp_mismatch, 'VariableNames', {'Participant', ...
        'GoodAttendedN', 'BadAttendedN', 'GoodDistractedN', ...
        'BadDistractedN', 'GoodAttendedPairs', 'BadAttendedPairs', ...
        'GoodDistractedPairs', 'BadDistractedPairs', 'MinValidStimuli', ...
        'AllVsScalpValidityMismatch'});

    overlap_table = array2table(overlaps, ...
        'VariableNames', cellstr(overlap_labels));
    overlap_table = addvars(overlap_table, participant_ids, ...
        'Before', 1, 'NewVariableNames', 'Participant');

    Condition = condition_names(:);
    MeanValidStimuli = mean(counts, 1)';
    SDValidStimuli = std(counts, 0, 1)';
    MinValidStimuli = min(counts, [], 1)';
    MaxValidStimuli = max(counts, [], 1)';
    MeanValidPairs = mean(pair_counts, 1)';
    summary_table = table(Condition, MeanValidStimuli, SDValidStimuli, ...
        MinValidStimuli, MaxValidStimuli, MeanValidPairs);

    StimulusID = (1:720)';
    ExemplarType = repmat("Bad", 720, 1);
    ExemplarType(1:360) = "Good";
    GoodAttendedAssignments = allocation_counts(:, 1);
    BadAttendedAssignments = allocation_counts(:, 2);
    GoodDistractedAssignments = allocation_counts(:, 3);
    BadDistractedAssignments = allocation_counts(:, 4);
    AttendedAssignments = GoodAttendedAssignments + BadAttendedAssignments;
    DistractedAssignments = GoodDistractedAssignments + BadDistractedAssignments;
    AttentionAssignmentDifference = AttendedAssignments - DistractedAssignments;
    allocation_table = table(StimulusID, ExemplarType, ...
        GoodAttendedAssignments, BadAttendedAssignments, ...
        GoodDistractedAssignments, BadDistractedAssignments, ...
        AttendedAssignments, DistractedAssignments, ...
        AttentionAssignmentDifference);
end

function labels = get_layer_labels(model, expected_layers)
    switch char(model)
        case 'AlexNet'
            labels = "conv" + string((1:5)');
        case 'ResNet18'
            labels = strings(17, 1);
            labels(1) = "conv1";
            cursor = 2;
            for stage = 1:4
                for block = 0:1
                    for convolution = 1:2
                        labels(cursor) = sprintf('layer%d_%d_conv%d', ...
                            stage, block, convolution);
                        cursor = cursor + 1;
                    end
                end
            end
        case 'ResNet50'
            labels = strings(49, 1);
            labels(1) = "conv1";
            cursor = 2;
            block_counts = [3, 4, 6, 3];
            for stage = 1:4
                for block = 0:(block_counts(stage) - 1)
                    for convolution = 1:3
                        labels(cursor) = sprintf('layer%d_%d_conv%d', ...
                            stage, block, convolution);
                        cursor = cursor + 1;
                    end
                end
            end
        otherwise
            error('Unknown model: %s', model);
    end
    if numel(labels) ~= expected_layers
        error('Layer-label count mismatch for %s.', model);
    end
end

function contrast = weighted_condition_contrast(condition_scores, weights)
    if size(condition_scores, 2) ~= numel(weights)
        error('Condition score and contrast-weight dimensions do not match.');
    end
    active = weights ~= 0;
    selected = condition_scores(:, active);
    selected_weights = weights(active);
    complete = all(isfinite(selected), 2);
    contrast = nan(size(condition_scores, 1), 1);
    contrast(complete) = selected(complete, :) * selected_weights(:);
end

function stats = one_sample_stats(values, alpha, num_permutations, num_bootstraps)
    values = values(isfinite(values));
    stats.N = numel(values);
    stats.MeanContrast = mean(values, 'omitnan');
    stats.SD = std(values, 0, 'omitnan');
    stats.SEM = stats.SD / sqrt(stats.N);
    if stats.N >= 2 && isfinite(stats.SD) && stats.SD > 0
        [~, stats.PUncorrected, ci, test_stats] = ...
            ttest(values, 0, 'Alpha', alpha, 'Tail', 'both');
        stats.CILower = ci(1);
        stats.CIUpper = ci(2);
        stats.T = test_stats.tstat;
        stats.DF = test_stats.df;
        stats.CohenDz = stats.MeanContrast / stats.SD;
        flips = 2 * (rand(num_permutations, stats.N) > 0.5) - 1;
        null_means = (flips * values(:)) / stats.N;
        stats.PPermutation = (1 + nnz(abs(null_means) >= ...
            abs(stats.MeanContrast))) / (num_permutations + 1);
        bootstrap_indices = randi(stats.N, num_bootstraps, stats.N);
        bootstrap_means = mean(values(bootstrap_indices), 2);
        bootstrap_ci = prctile(bootstrap_means, [100*alpha/2, 100*(1-alpha/2)]);
        stats.BootstrapCILower = bootstrap_ci(1);
        stats.BootstrapCIUpper = bootstrap_ci(2);
    else
        stats.PUncorrected = NaN;
        stats.CILower = NaN;
        stats.CIUpper = NaN;
        stats.T = NaN;
        stats.DF = max(stats.N - 1, 0);
        stats.CohenDz = NaN;
        stats.PPermutation = NaN;
        stats.BootstrapCILower = NaN;
        stats.BootstrapCIUpper = NaN;
    end
end

function descriptor = result_descriptor(spec, roi, sampled_times, ...
        analysis_set, contrast_name, contrast_label, stats)
    descriptor.Model = spec.model;
    descriptor.Pretraining = spec.pretraining;
    descriptor.ROI = roi.name;
    descriptor.RequestedStart_ms = roi.requested_start_ms;
    descriptor.RequestedEnd_ms = roi.requested_end_ms;
    descriptor.ActualFirstSample_ms = sampled_times(1);
    descriptor.ActualLastSample_ms = sampled_times(end);
    descriptor.NTimepoints = numel(sampled_times);
    descriptor.AnalysisSet = analysis_set;
    descriptor.Contrast = contrast_name;
    descriptor.ContrastDefinition = contrast_label;
    descriptor.N = stats.N;
    descriptor.MeanContrast = stats.MeanContrast;
    descriptor.SD = stats.SD;
    descriptor.SEM = stats.SEM;
    descriptor.CILower = stats.CILower;
    descriptor.CIUpper = stats.CIUpper;
    descriptor.T = stats.T;
    descriptor.DF = stats.DF;
    descriptor.PUncorrected = stats.PUncorrected;
    descriptor.PPermutation = stats.PPermutation;
    descriptor.BootstrapCILower = stats.BootstrapCILower;
    descriptor.BootstrapCIUpper = stats.BootstrapCIUpper;
    descriptor.CohenDz = stats.CohenDz;
end

function descriptor = common_descriptor(spec, roi, sampled_times, ...
        condition_name, condition_label, layer_idx, layer_label)
    descriptor.Model = spec.model;
    descriptor.Pretraining = spec.pretraining;
    descriptor.ROI = roi.name;
    descriptor.RequestedStart_ms = roi.requested_start_ms;
    descriptor.RequestedEnd_ms = roi.requested_end_ms;
    descriptor.ActualFirstSample_ms = sampled_times(1);
    descriptor.ActualLastSample_ms = sampled_times(end);
    descriptor.NTimepoints = numel(sampled_times);
    descriptor.Condition = condition_name;
    descriptor.ConditionLabel = condition_label;
    descriptor.LayerIndex = layer_idx;
    descriptor.LayerLabel = layer_label;
end

function results = add_by_fdr(results, family_key)
    family_key = string(family_key);
    results.Q_BY = nan(height(results), 1);
    results.Significant_BY = false(height(results), 1);
    results.FDRFamilySize = zeros(height(results), 1);
    families = unique(family_key, 'stable');
    for family_idx = 1:numel(families)
        rows = family_key == families(family_idx);
        p_values = results.PPermutation(rows);
        q_values = fdr_by_adjust(p_values);
        results.Q_BY(rows) = q_values;
        results.Significant_BY(rows) = q_values < 0.05;
        results.FDRFamilySize(rows) = nnz(isfinite(p_values));
    end
end

function q_values = fdr_by_adjust(p_values)
    q_values = nan(size(p_values));
    finite_mask = isfinite(p_values);
    p = p_values(finite_mask);
    m = numel(p);
    if m == 0, return; end
    [sorted_p, order] = sort(p(:), 'ascend');
    harmonic_number = sum(1 ./ (1:m));
    sorted_q = sorted_p .* (m * harmonic_number) ./ (1:m)';
    for idx = (m - 1):-1:1
        sorted_q(idx) = min(sorted_q(idx), sorted_q(idx + 1));
    end
    sorted_q = min(sorted_q, 1);
    unsorted_q = nan(m, 1);
    unsorted_q(order) = sorted_q;
    q_values(finite_mask) = unsorted_q;
end

function rows = append_struct(rows, descriptor)
    if isempty(rows)
        rows = descriptor;
    else
        descriptor = orderfields(descriptor, rows(1));
        rows(end + 1) = descriptor;
    end
end

function write_analysis_report(filename, model_results, layer_results, ...
        stimulus_table, stimulus_summary, overlap_table, allocation_table, cache_qc, ...
        temporal_stability, roi_defs, minimum_valid_stimuli, alpha)
    fid = fopen(filename, 'w');
    if fid < 0, error('Could not create report: %s', filename); end
    cleanup = onCleanup(@() fclose(fid));

    fprintf(fid, 'CONDITION-LEVEL ROI ANALYSIS REPORT\n');
    fprintf(fid, 'Generated: %s\n\n', char(datetime('now')));
    fprintf(fid, ['This pipeline is separate from the Places365-minus-' ...
        'ImageNet Delta RSA ROI analysis.\n\n']);
    fprintf(fid, 'CONDITION ORDER\n');
    fprintf(fid, ['1 good-attended; 2 bad-attended; 3 good-distracted; ' ...
        '4 bad-distracted.\n\n']);
    fprintf(fid, 'PLANNED CONTRASTS\n');
    fprintf(fid, 'Attention: 0.5*GA + 0.5*BA - 0.5*GD - 0.5*BD.\n');
    fprintf(fid, 'Representativeness: 0.5*GA - 0.5*BA + 0.5*GD - 0.5*BD.\n');
    fprintf(fid, 'Interaction: GA - BA - GD + BD.\n');
    fprintf(fid, 'Bad simple attention effect: BA - BD.\n\n');
    fprintf(fid, ['Inference uses 10,000 two-sided participant sign flips ' ...
        'and 10,000 participant bootstrap resamples (seed 42; alpha %.3f). ' ...
        'Raw Spearman RSA values are used.\n'], alpha);
    fprintf(fid, ['T statistics and t confidence intervals are descriptive; ' ...
        'BY-FDR uses permutation p-values.\n']);
    fprintf(fid, ['Layer-wise BY-FDR families contain all layers x two ROIs ' ...
        'x four contrasts within each model-pretraining combination.\n']);
    fprintf(fid, ['Primary model-level BY-FDR covers eight ResNet50-Places365 ' ...
        'tests. Each other model-pretraining combination forms a separate ' ...
        'secondary family of eight tests.\n\n']);

    fprintf(fid, 'ROI SAMPLING\n');
    for roi_idx = 1:numel(roi_defs)
        rows = model_results.ROI == roi_defs(roi_idx).name;
        fprintf(fid, '%s requested %d-%d ms; actual samples %d-%d ms (%d samples).\n', ...
            roi_defs(roi_idx).name, roi_defs(roi_idx).requested_start_ms, ...
            roi_defs(roi_idx).requested_end_ms, ...
            model_results.ActualFirstSample_ms(find(rows, 1)), ...
            model_results.ActualLastSample_ms(find(rows, 1)), ...
            model_results.NTimepoints(find(rows, 1)));
    end
    fprintf(fid, '\n');

    if ~isempty(stimulus_table)
        fprintf(fid, 'STIMULUS AUDIT\n');
        fprintf(fid, ['Valid bins were identified from finite, nonzero EEG ' ...
            'data in scalp channels 4-29.\n']);
        for row = 1:height(stimulus_summary)
            fprintf(fid, '%s: mean %.3f, SD %.3f, range %d-%d valid stimuli.\n', ...
                stimulus_summary.Condition(row), ...
                stimulus_summary.MeanValidStimuli(row), ...
                stimulus_summary.SDValidStimuli(row), ...
                stimulus_summary.MinValidStimuli(row), ...
                stimulus_summary.MaxValidStimuli(row));
        end
        fprintf(fid, ['Mapped CNN stimulus-ID overlap between every pair of ' ...
            'conditions: min %d, max %d.\n'], ...
            min(overlap_table{:, 2:end}, [], 'all'), ...
            max(overlap_table{:, 2:end}, [], 'all'));
        fprintf(fid, ['Across participants, absolute attended-minus-distracted ' ...
            'assignment imbalance per stimulus: mean %.3f, range %d-%d.\n'], ...
            mean(abs(allocation_table.AttentionAssignmentDifference)), ...
            min(abs(allocation_table.AttentionAssignmentDifference)), ...
            max(abs(allocation_table.AttentionAssignmentDifference)));
        fprintf(fid, ['Post-hoc sensitivity threshold: >= %d stimuli in ' ...
            'every condition; retained %d/%d participants.\n'], ...
            minimum_valid_stimuli, nnz(stimulus_table.SensitivityIncluded), ...
            height(stimulus_table));
        excluded = stimulus_table.Participant(~stimulus_table.SensitivityIncluded);
        if ~isempty(excluded)
            fprintf(fid, 'Sensitivity exclusion(s): %s.\n', mat2str(excluded'));
        end
        fprintf(fid, ['Because condition stimulus sets are disjoint, these ' ...
            'contrasts generalize over participants, not paired image IDs.\n\n']);
    end

    fprintf(fid, 'CACHE QC\n');
    fprintf(fid, 'Minimum finite participant count over all layer-time cells: %d.\n', ...
        min(cache_qc.MinFiniteParticipantsPerLayerTimeCell));
    fprintf(fid, 'Minimum finite value fraction: %.8f.\n\n', ...
        min(cache_qc.FiniteFraction));

    fprintf(fid, 'RELIABILITY / STABILITY LIMITATION\n');
    fprintf(fid, ['True independent-trial or independent-stimulus reliability ' ...
        'cannot be estimated from the cached RSA coefficients alone.\n']);
    fprintf(fid, ['The workbook therefore reports only descriptive alternating-' ...
        'time-bin stability. Adjacent 4-ms samples are autocorrelated, so this ' ...
        'must not be described as independent split-half reliability.\n']);
    fprintf(fid, 'Median alternating-bin Pearson r: %.4f.\n\n', ...
        median(temporal_stability.AlternatingBinPearsonR, 'omitnan'));

    fprintf(fid, 'ARCHITECTURE-LEVEL RESULTS (N=34; ResNet50-Places365 primary)\n');
    primary = model_results(model_results.AnalysisSet == "Primary_N34", :);
    for row = 1:height(primary)
        fprintf(fid, ['%s-%s | %s | %s: mean=%+.8f, t(%d)=%+.4f, ' ...
            'p_perm=%.8g, q_BY=%.8g, bootstrap95=[%+.8f,%+.8f], dz=%+.4f%s\n'], ...
            primary.Model(row), primary.Pretraining(row), primary.ROI(row), ...
            primary.Contrast(row), primary.MeanContrast(row), primary.DF(row), ...
            primary.T(row), primary.PPermutation(row), primary.Q_BY(row), ...
            primary.BootstrapCILower(row), primary.BootstrapCIUpper(row), ...
            primary.CohenDz(row), significance_marker(primary.Significant_BY(row)));
    end

    fprintf(fid, '\nLAYER-WISE BY-SIGNIFICANT TEST COUNTS (PRIMARY)\n');
    primary_layers = layer_results(layer_results.AnalysisSet == "Primary_N34", :);
    group_key = primary_layers.Model + "|" + primary_layers.Pretraining + "|" + ...
        primary_layers.ROI + "|" + primary_layers.Contrast;
    groups = unique(group_key, 'stable');
    for group_idx = 1:numel(groups)
        rows = group_key == groups(group_idx);
        fprintf(fid, '%s: %d/%d layers.\n', groups(group_idx), ...
            nnz(primary_layers.Significant_BY(rows)), nnz(rows));
    end
end

function marker = significance_marker(is_significant)
    if is_significant
        marker = ' [BY significant]';
    else
        marker = '';
    end
end
