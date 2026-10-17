%% Generate ROI-based Delta RSA summary (Table 3)
% This script derives the ROI summaries directly from the participant-wise
% Delta RSA cluster-permutation outputs produced by
% Delta_RSA_ClusterPermutation.m.
%
% Delta RSA is Places365 minus ImageNet. The permutation test is performed
% over the complete -100 to 596 ms time course, separately for every model,
% condition, and CNN layer. "SigDeltaCoverage" is then the proportion of
% layer-by-time cells inside an ROI that belong to a significant positive
% Delta RSA cluster. It is not a second ROI-restricted permutation test.

clear; clc;

%% Paths and analysis definition
script_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(script_dir));
cluster_root = fullfile(repo_dir, 'RSA_Difference_Significant');
output_dir = fullfile(repo_dir, 'RSA_Outputs', 'DeltaRSA', 'ROI_Summaries');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

models = {'AlexNet', 'ResNet18', 'ResNet50'};
conditions = {'good_attended', 'bad_attended', ...
    'good_distracted', 'bad_distracted'};
condition_labels = {'Good-attended', 'Bad-attended', ...
    'Good-distracted', 'Bad-distracted'};

roi_defs = struct( ...
    'name', {'ROI_80_200ms', 'ROI_250_350ms'}, ...
    'label', {'ROI 1 (80-200 ms)', 'ROI 2 (250-350 ms)'}, ...
    'start_ms', {80, 250}, ...
    'end_ms', {200, 350}, ...
    'color', {[0.6 0.8 1.0], [1.0 0.8 0.6]});

roi_condition_tables = cell(numel(roi_defs), 1);
roi_arch_tables = cell(numel(roi_defs), 1);
roi_compare_tables = cell(numel(roi_defs), 1);
roi_specs = repmat(struct('name', '', 'label', '', 'start_ms', [], ...
    'end_ms', [], 'mask', [], 'color', []), 1, numel(roi_defs));

fprintf('=============================================================\n');
fprintf('DELTA RSA ROI SUMMARY (participant-wise Places365 - ImageNet)\n');
fprintf('=============================================================\n');

%% Load each model once and verify that the inputs are current and compatible
model_data = cell(numel(models), 1);
reference_times = [];
for model_idx = 1:numel(models)
    model_name = models{model_idx};
    result_file = fullfile(cluster_root, model_name, ...
        sprintf('%s_DeltaRSA_ClusterPermutation_Results.mat', model_name));
    if ~exist(result_file, 'file')
        error(['Missing cluster result for %s:\n  %s\n' ...
            'Run Delta_RSA_ClusterPermutation.m first.'], model_name, result_file);
    end

    S = load(result_file);
    required = {'cluster_results', 'delta_RSA', 'selected_times', ...
        'CLUSTER_P_THRESHOLD', 'NUM_PERMUTATIONS'};
    for field_idx = 1:numel(required)
        if ~isfield(S, required{field_idx})
            error('Missing variable "%s" in %s.', required{field_idx}, result_file);
        end
    end

    if ndims(S.delta_RSA) ~= 4 || size(S.delta_RSA, 3) ~= numel(conditions)
        error(['Unexpected delta_RSA dimensions in %s. Expected ' ...
            'participants x layers x 4 conditions x timepoints.'], result_file);
    end
    if size(S.delta_RSA, 4) ~= numel(S.selected_times)
        error('Time dimension does not match selected_times in %s.', result_file);
    end
    if strcmp(model_name, 'AlexNet') && size(S.delta_RSA, 2) ~= 5
        error(['AlexNet result contains %d layers, but the standardized ' ...
            'analysis requires the five CNN feature layers. Re-run ' ...
            'Delta_RSA_ClusterPermutation.m.'], size(S.delta_RSA, 2));
    end

    if isempty(reference_times)
        reference_times = S.selected_times(:)';
    elseif ~isequal(reference_times, S.selected_times(:)')
        error('The selected time samples differ across model result files.');
    end

    model_data{model_idx} = S;
    fprintf('Loaded %-8s: %d participants, %d layers, %d timepoints, %d permutations\n', ...
        model_name, size(S.delta_RSA, 1), size(S.delta_RSA, 2), ...
        size(S.delta_RSA, 4), S.NUM_PERMUTATIONS);
end

%% Build condition-level and architecture-level summaries for every ROI
for roi_idx = 1:numel(roi_defs)
    roi = roi_defs(roi_idx);
    roi_mask = reference_times >= roi.start_ms & reference_times <= roi.end_ms;
    if ~any(roi_mask)
        error('No sampled timepoints fall inside %s.', roi.label);
    end

    roi_spec = roi;
    roi_spec.mask = roi_mask;
    roi_specs(roi_idx) = roi_spec;

    n_rows = numel(models) * numel(conditions);
    Architecture = strings(n_rows, 1);
    ROI_Name = strings(n_rows, 1);
    ROI_Start_ms = repmat(roi.start_ms, n_rows, 1);
    ROI_End_ms = repmat(roi.end_ms, n_rows, 1);
    Condition = strings(n_rows, 1);
    ConditionLabel = strings(n_rows, 1);
    MeanDeltaRSA = nan(n_rows, 1);
    PositiveAreaProp = nan(n_rows, 1);
    SigDeltaCoverage = nan(n_rows, 1);
    SigDeltaClusterCount = zeros(n_rows, 1);
    SigDeltaClusterMass = zeros(n_rows, 1);
    SigDeltaClusterMass_ROIRestricted = zeros(n_rows, 1);

    row = 0;
    for model_idx = 1:numel(models)
        model_name = models{model_idx};
        S = model_data{model_idx};
        num_layers = size(S.delta_RSA, 2);

        for cond_idx = 1:numel(conditions)
            row = row + 1;
            condition_name = conditions{cond_idx};
            mean_delta_map = squeeze(mean( ...
                S.delta_RSA(:, :, cond_idx, :), 1, 'omitnan'));
            roi_values = mean_delta_map(:, roi_mask);
            valid_values = isfinite(roi_values);

            Architecture(row) = string(model_name);
            ROI_Name(row) = string(roi.name);
            Condition(row) = string(condition_name);
            ConditionLabel(row) = string(condition_labels{cond_idx});
            MeanDeltaRSA(row) = mean(roi_values, 'all', 'omitnan');
            PositiveAreaProp(row) = sum(roi_values > 0 & valid_values, 'all') / ...
                sum(valid_values, 'all');

            results = S.cluster_results.(condition_name);
            sig_cell_mask = false(num_layers, numel(reference_times));
            clusters = results.observed_clusters;
            if ~isempty(clusters)
                is_significant = [clusters.pval] < S.CLUSTER_P_THRESHOLD;
                sig_clusters = clusters(is_significant);
            else
                sig_clusters = clusters;
            end

            for cluster_idx = 1:numel(sig_clusters)
                cluster = sig_clusters(cluster_idx);
                cluster_indices = cluster.start_timepoint:cluster.end_timepoint;
                roi_cluster_indices = cluster_indices(roi_mask(cluster_indices));
                if isempty(roi_cluster_indices)
                    continue;
                end

                sig_cell_mask(cluster.layer, cluster_indices) = true;
                SigDeltaClusterCount(row) = SigDeltaClusterCount(row) + 1;
                SigDeltaClusterMass(row) = SigDeltaClusterMass(row) + cluster.mass;
                SigDeltaClusterMass_ROIRestricted(row) = ...
                    SigDeltaClusterMass_ROIRestricted(row) + ...
                    sum(results.observed_tvals(cluster.layer, roi_cluster_indices), 'omitnan');
            end

            SigDeltaCoverage(row) = sum(sig_cell_mask(:, roi_mask), 'all') / ...
                (num_layers * sum(roi_mask));
        end
    end

    cond_table = table(Architecture, ROI_Name, ROI_Start_ms, ROI_End_ms, ...
        Condition, ConditionLabel, MeanDeltaRSA, PositiveAreaProp, ...
        SigDeltaCoverage, SigDeltaClusterCount, SigDeltaClusterMass, ...
        SigDeltaClusterMass_ROIRestricted);

    n_models = numel(models);
    Architecture = strings(n_models, 1);
    ROI_Name = repmat(string(roi.name), n_models, 1);
    ROI_Start_ms = repmat(roi.start_ms, n_models, 1);
    ROI_End_ms = repmat(roi.end_ms, n_models, 1);
    MeanDeltaRSA_MeanAcrossConditions = nan(n_models, 1);
    PositiveAreaProp_MeanAcrossConditions = nan(n_models, 1);
    SigDeltaCoverage_MeanAcrossConditions = nan(n_models, 1);
    SigDeltaClusterCount_Total = zeros(n_models, 1);
    SigDeltaClusterMass_Total = zeros(n_models, 1);
    SigDeltaClusterMass_ROIRestricted_Total = zeros(n_models, 1);

    for model_idx = 1:n_models
        model_rows = cond_table.Architecture == string(models{model_idx});
        Architecture(model_idx) = string(models{model_idx});
        MeanDeltaRSA_MeanAcrossConditions(model_idx) = ...
            mean(cond_table.MeanDeltaRSA(model_rows), 'omitnan');
        PositiveAreaProp_MeanAcrossConditions(model_idx) = ...
            mean(cond_table.PositiveAreaProp(model_rows), 'omitnan');
        SigDeltaCoverage_MeanAcrossConditions(model_idx) = ...
            mean(cond_table.SigDeltaCoverage(model_rows), 'omitnan');
        SigDeltaClusterCount_Total(model_idx) = ...
            sum(cond_table.SigDeltaClusterCount(model_rows));
        SigDeltaClusterMass_Total(model_idx) = ...
            sum(cond_table.SigDeltaClusterMass(model_rows));
        SigDeltaClusterMass_ROIRestricted_Total(model_idx) = ...
            sum(cond_table.SigDeltaClusterMass_ROIRestricted(model_rows));
    end

    arch_table = table(Architecture, ROI_Name, ROI_Start_ms, ROI_End_ms, ...
        MeanDeltaRSA_MeanAcrossConditions, ...
        PositiveAreaProp_MeanAcrossConditions, ...
        SigDeltaCoverage_MeanAcrossConditions, ...
        SigDeltaClusterCount_Total, SigDeltaClusterMass_Total, ...
        SigDeltaClusterMass_ROIRestricted_Total);
    compare_table = arch_table(:, 1:7);

    roi_condition_tables{roi_idx} = cond_table;
    roi_arch_tables{roi_idx} = arch_table;
    roi_compare_tables{roi_idx} = compare_table;

    save(fullfile(output_dir, sprintf('roi_condition_summary_%s.mat', roi.name)), ...
        'cond_table', 'roi_spec');
    save(fullfile(output_dir, sprintf('roi_arch_summary_%s.mat', roi.name)), ...
        'arch_table', 'roi_spec');
    save(fullfile(output_dir, sprintf('roi_comparison_summary_%s.mat', roi.name)), ...
        'compare_table', 'roi_spec');

    fprintf('\n%s (%d sampled timepoints: %g to %g ms)\n', ...
        roi.label, sum(roi_mask), reference_times(find(roi_mask, 1, 'first')), ...
        reference_times(find(roi_mask, 1, 'last')));
    disp(compare_table);
end

%% Save the exact compact table used in the manuscript
table3 = vertcat(roi_compare_tables{:});
table3 = table3(:, {'Architecture', 'ROI_Name', ...
    'MeanDeltaRSA_MeanAcrossConditions', ...
    'PositiveAreaProp_MeanAcrossConditions', ...
    'SigDeltaCoverage_MeanAcrossConditions'});

analysis_metadata = struct();
analysis_metadata.delta_definition = 'participant-wise Places365 minus ImageNet';
analysis_metadata.test = 'one-sided sign-flip cluster permutation (Delta RSA > 0)';
analysis_metadata.cluster_domain = 'full time course, separately per layer and condition';
analysis_metadata.coverage_definition = [ ...
    'proportion of ROI layer-time cells belonging to significant positive clusters'];
analysis_metadata.generated_at = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss Z'));

save(fullfile(output_dir, 'roi_summary_outputs.mat'), ...
    'roi_condition_tables', 'roi_arch_tables', 'roi_compare_tables', ...
    'roi_specs', 'table3', 'analysis_metadata');
save(fullfile(output_dir, 'Table3_DeltaRSA_ROI_Summary.mat'), ...
    'table3', 'analysis_metadata');
writetable(table3, fullfile(output_dir, 'Table3_DeltaRSA_ROI_Summary.txt'), ...
    'Delimiter', '\t');

fprintf('\n=============================================================\n');
fprintf('FINAL TABLE 3\n');
fprintf('=============================================================\n');
disp(table3);
fprintf('Saved ROI summaries to:\n  %s\n', output_dir);
