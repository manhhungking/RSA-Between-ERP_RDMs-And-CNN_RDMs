function canonical = Generate_Canonical_Manuscript_Results(rerun_analysis)
%% Generate the single canonical RSA result bundle used by the manuscript
% By default, this function refreshes both source summaries before building
% the bundle. Pass false only to repackage outputs that were just generated:
%
%   Generate_Canonical_Manuscript_Results(false)
%
% Manuscript values must be copied only from the canonical JSON/TXT/MAT
% files written by this function, never from older standalone tables.

if nargin < 1
    rerun_analysis = true;
end

this_dir = fileparts(mfilename('fullpath'));
repo_dir = fileparts(fileparts(this_dir));

if rerun_analysis
    fprintf('Refreshing overall RSA metrics and Delta RSA figures...\n');
    run(fullfile(this_dir, 'RSA_Delta_Neural_Alignment.m'));

    % The called script starts with CLEAR, so restore paths explicitly.
    this_dir = fileparts(mfilename('fullpath'));
    fprintf('Refreshing ROI-based Delta RSA summaries...\n');
    run(fullfile(this_dir, 'Generate_Delta_RSA_ROI_Table.m'));

    this_dir = fileparts(mfilename('fullpath'));
    repo_dir = fileparts(fileparts(this_dir));
end

delta_output_dir = fullfile(repo_dir, 'RSA_Outputs', 'DeltaRSA');
overall_file = fullfile(delta_output_dir, 'rsa_summary_metrics.mat');
roi_file = fullfile(delta_output_dir, 'ROI_Summaries', ...
    'Table3_DeltaRSA_ROI_Summary.mat');

assert(exist(overall_file, 'file') == 2, ...
    'Missing overall RSA summary: %s', overall_file);
assert(exist(roi_file, 'file') == 2, ...
    'Missing Delta RSA ROI summary: %s', roi_file);

overall_data = load(overall_file, 'rsa_summary');
roi_data = load(roi_file, 'table3', 'analysis_metadata');

assert(isfield(overall_data, 'rsa_summary'), ...
    'The overall result file does not contain rsa_summary.');
assert(isfield(roi_data, 'table3'), ...
    'The ROI result file does not contain table3.');

models = {'AlexNet', 'ResNet18', 'ResNet50'};
datasets = {'Places365', 'ImageNet'};
conditions = {'good_attended', 'bad_attended', ...
    'good_distracted', 'bad_distracted'};
layer_counts = struct('AlexNet', 5, 'ResNet18', 17, 'ResNet50', 49);
full_times = -100:4:596;
post_stimulus_times = full_times(full_times >= 0);

expected_keys = cell(1, numel(models) * numel(datasets));
Architecture = strings(numel(expected_keys), 1);
Pretraining = strings(numel(expected_keys), 1);
NumLayers = zeros(numel(expected_keys), 1);
row = 0;
for model_idx = 1:numel(models)
    for dataset_idx = 1:numel(datasets)
        row = row + 1;
        expected_keys{row} = sprintf('%s_%s', ...
            models{model_idx}, datasets{dataset_idx});
        Architecture(row) = string(models{model_idx});
        Pretraining(row) = string(datasets{dataset_idx});
        NumLayers(row) = layer_counts.(models{model_idx});
    end
end

actual_keys = overall_data.rsa_summary.model_keys;
assert(isequal(actual_keys(:)', expected_keys), ...
    'Overall summary model order/content does not match the canonical schema.');

PeakRSA = overall_data.rsa_summary.peak_rsa(:);
SignificantClusterCoverage = ...
    overall_data.rsa_summary.cluster_coverage(:);
NumConditions = repmat(numel(conditions), numel(expected_keys), 1);
NumPostStimulusTimepoints = repmat(numel(post_stimulus_times), ...
    numel(expected_keys), 1);
CoverageDenominator = NumConditions .* NumLayers .* ...
    NumPostStimulusTimepoints;
CoverageNumerator = round(SignificantClusterCoverage .* CoverageDenominator);

overall_rsa_metrics = table(Architecture, Pretraining, NumLayers, ...
    NumConditions, NumPostStimulusTimepoints, PeakRSA, ...
    CoverageNumerator, CoverageDenominator, SignificantClusterCoverage);

delta_roi_summary = roi_data.table3;
assert(height(delta_roi_summary) == numel(models) * 2, ...
    'Expected six model-by-ROI rows, but found %d.', height(delta_roi_summary));

% Verify that every reported result descends from the same RDM-based RSA
% arrays. Delta result compatibility is also checked when the overall script
% loads the standardized Delta RSA permutation outputs.
provenance = verify_rdm_sources(repo_dir, models, datasets);

metadata = struct();
metadata.schema_version = 2;
metadata.generated_at = char(datetime('now', 'TimeZone', 'local', ...
    'Format', 'yyyy-MM-dd HH:mm:ss Z'));
metadata.authoritative_source = ...
    'Use only this canonical bundle for manuscript numbers and interpretation.';
metadata.representation = 'RDM';
metadata.participants = 34;
metadata.conditions = conditions;
metadata.full_time_axis_ms = full_times;
metadata.post_stimulus_time_axis_ms = post_stimulus_times;
metadata.time_step_ms = 4;
metadata.layer_counts = layer_counts;
metadata.peak_rsa_definition = [ ...
    'For each condition, maximum grand-average RSA over CNN layers and ' ...
    '0-596 ms; PeakRSA is the mean of the four condition maxima.'];
metadata.cluster_coverage_definition = [ ...
    'Proportion of condition-layer-time entries from 0-596 ms belonging ' ...
    'to a significant positive temporal cluster in the corresponding ' ...
    'model-pretraining one-sample RSA analysis.'];
metadata.delta_definition = 'Participant-wise Places365 minus ImageNet RSA.';
metadata.delta_roi_coverage_definition = [ ...
    'Proportion of ROI layer-time entries covered by significant positive ' ...
    'clusters from the participant-wise Delta RSA permutation test, ' ...
    'averaged across the four conditions.'];
metadata.cluster_test = [ ...
    'One-sided participant-level sign-flip test; 10000 permutations; ' ...
    'cluster-forming p<0.05; max-cluster-mass corrected p<0.05; ' ...
    'minimum cluster length 2 sampled timepoints.'];
metadata.delta_permutation_seed = 20260907;
metadata.composite_score = 'None';

[git_status, git_commit] = system(sprintf( ...
    'git -C "%s" rev-parse HEAD', repo_dir));
if git_status == 0
    metadata.git_commit = strtrim(git_commit);
else
    metadata.git_commit = 'unavailable';
end
[git_status, git_changes] = system(sprintf( ...
    'git -C "%s" status --porcelain', repo_dir));
metadata.git_worktree_dirty = git_status ~= 0 || ~isempty(strtrim(git_changes));

canonical = struct();
canonical.metadata = metadata;
canonical.overall_rsa_metrics = overall_rsa_metrics;
canonical.delta_roi_summary = delta_roi_summary;
canonical.provenance = provenance;

output_dir = fullfile(repo_dir, 'RSA_Outputs', ...
    'Canonical_Manuscript_Results');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

mat_file = fullfile(output_dir, 'Canonical_Manuscript_RSA_Results.mat');
json_file = fullfile(output_dir, 'Canonical_Manuscript_RSA_Results.json');
text_file = fullfile(output_dir, 'Canonical_Manuscript_RSA_Results.txt');

save(mat_file, 'canonical');
write_canonical_json(json_file, canonical);
write_canonical_text(text_file, canonical);

fprintf('\nCanonical manuscript result bundle refreshed:\n');
fprintf('  %s\n', mat_file);
fprintf('  %s\n', json_file);
fprintf('  %s\n', text_file);
fprintf(['Use only these files when updating manuscript values; do not ' ...
    'combine them with earlier standalone exports.\n']);
end

function provenance = verify_rdm_sources(repo_dir, models, datasets)
cache_dir = fullfile(repo_dir, 'RSA_Outputs', 'cache');
n_rows = numel(models) * numel(datasets);
Architecture = strings(n_rows, 1);
Pretraining = strings(n_rows, 1);
CacheFile = strings(n_rows, 1);
TimecourseResultFile = strings(n_rows, 1);
ClusterResultFile = strings(n_rows, 1);
DeltaClusterResultFile = strings(n_rows, 1);
ArraySize = strings(n_rows, 1);
ArraysIdentical = false(n_rows, 1);
ClusterMetadataValidated = false(n_rows, 1);
DeltaArrayMatchesCaches = false(n_rows, 1);

row = 0;
for model_idx = 1:numel(models)
    model_name = models{model_idx};
    model_token = lower(model_name);
    model_rows = zeros(1, numel(datasets));
    model_arrays = cell(1, numel(datasets));

    delta_file = fullfile(repo_dir, 'RSA_Difference_Significant', ...
        model_name, sprintf('%s_DeltaRSA_ClusterPermutation_Results.mat', ...
        model_name));
    assert(exist(delta_file, 'file') == 2, ...
        'Missing Delta RSA cluster result: %s', delta_file);
    delta_data = load(delta_file, 'delta_RSA', 'selected_times', ...
        'conditions', 'num_layers', 'NUM_PERMUTATIONS', 'CLUSTER_ALPHA', ...
        'CLUSTER_P_THRESHOLD', 'MIN_CLUSTER_SIZE', 'RNG_SEED');

    for dataset_idx = 1:numel(datasets)
        dataset_name = datasets{dataset_idx};
        dataset_token = lower(dataset_name);
        row = row + 1;
        model_rows(dataset_idx) = row;

        cache_file = fullfile(cache_dir, sprintf( ...
            'RSA_timecourse_data_cache_%s_%s_rdm.mat', ...
            model_token, dataset_token));
        rsa_file = fullfile(repo_dir, 'RSA_Outputs', ...
            sprintf('%s-%s', model_name, dataset_name), ...
            sprintf('%s-Timecourse-AllTimePoints', model_name), ...
            'timecourse_RSA_results.mat');
        cluster_file = fullfile(repo_dir, 'RSA_Outputs', ...
            sprintf('%s-%s', model_name, dataset_name), ...
            sprintf('%s-Timecourse-ClusterPermutation-TimeOnly', model_name), ...
            'cluster_permutation_results.mat');

        assert(exist(cache_file, 'file') == 2, ...
            'Missing canonical RDM cache: %s', cache_file);
        assert(exist(rsa_file, 'file') == 2, ...
            'Missing timecourse RSA result: %s', rsa_file);
        assert(exist(cluster_file, 'file') == 2, ...
            'Missing one-sample RSA cluster result: %s', cluster_file);

        cache_data = load(cache_file, 'timecourse_RSA');
        rsa_data = load(rsa_file, 'timecourse_RSA');
        cache_array = cache_data.timecourse_RSA;
        rsa_array = rsa_data.timecourse_RSA;

        if strcmp(model_name, 'AlexNet')
            assert(size(cache_array, 2) >= 5 && size(rsa_array, 2) >= 5, ...
                'AlexNet inputs do not contain all five CNN feature layers.');
            cache_array = cache_array(:, 1:5, :, :);
            rsa_array = rsa_array(:, 1:5, :, :);
        end
        model_arrays{dataset_idx} = cache_array;

        same = isequaln(cache_array, rsa_array);
        assert(same, ['RDM cache and timecourse_RSA_results disagree for ' ...
            '%s-%s. Regenerate the cache before reporting results.'], ...
            model_name, dataset_name);

        cluster_data = load(cluster_file, 'selected_times', 'conditions', ...
            'NUM_PERMUTATIONS', 'CLUSTER_ALPHA', ...
            'CLUSTER_P_THRESHOLD', 'MIN_CLUSTER_SIZE');
        cluster_variable_info = whos('-file', cluster_file);
        cluster_variables = {cluster_variable_info.name};
        if ismember('rdm_layers', cluster_variables)
            layer_data = load(cluster_file, 'rdm_layers');
            result_layers = layer_data.rdm_layers;
        elseif ismember('rsm_layers', cluster_variables)
            layer_data = load(cluster_file, 'rsm_layers');
            result_layers = layer_data.rsm_layers;
        else
            error('No CNN layer list found in %s.', cluster_file);
        end
        expected_layers = size(cache_array, 2);
        cluster_ok = isequal(cluster_data.selected_times(:)', -100:4:596) && ...
            isequal(cluster_data.conditions(:)', { ...
            'good_attended', 'bad_attended', ...
            'good_distracted', 'bad_distracted'}) && ...
            numel(result_layers) >= expected_layers && ...
            cluster_data.NUM_PERMUTATIONS == 10000 && ...
            cluster_data.CLUSTER_ALPHA == 0.05 && ...
            cluster_data.CLUSTER_P_THRESHOLD == 0.05 && ...
            cluster_data.MIN_CLUSTER_SIZE == 2;
        assert(cluster_ok, ...
            'Unexpected cluster metadata for %s-%s.', model_name, dataset_name);

        Architecture(row) = string(model_name);
        Pretraining(row) = string(dataset_name);
        CacheFile(row) = string(relative_path(cache_file, repo_dir));
        TimecourseResultFile(row) = string(relative_path(rsa_file, repo_dir));
        ClusterResultFile(row) = string(relative_path(cluster_file, repo_dir));
        DeltaClusterResultFile(row) = string(relative_path(delta_file, repo_dir));
        ArraySize(row) = string(sprintf('%dx%dx%dx%d', size(rsa_array)));
        ArraysIdentical(row) = same;
        ClusterMetadataValidated(row) = cluster_ok;
    end

    expected_delta = model_arrays{1} - model_arrays{2};
    delta_ok = isequaln(delta_data.delta_RSA, expected_delta) && ...
        isequal(delta_data.selected_times(:)', -100:4:596) && ...
        isequal(delta_data.conditions(:)', { ...
        'good_attended', 'bad_attended', ...
        'good_distracted', 'bad_distracted'}) && ...
        delta_data.num_layers == size(expected_delta, 2) && ...
        delta_data.NUM_PERMUTATIONS == 10000 && ...
        delta_data.CLUSTER_ALPHA == 0.05 && ...
        delta_data.CLUSTER_P_THRESHOLD == 0.05 && ...
        delta_data.MIN_CLUSTER_SIZE == 2 && ...
        delta_data.RNG_SEED == 20260907;
    assert(delta_ok, ...
        'Delta RSA result does not match the canonical RDM arrays for %s.', ...
        model_name);
    DeltaArrayMatchesCaches(model_rows) = delta_ok;
end

provenance = table(Architecture, Pretraining, CacheFile, ...
    TimecourseResultFile, ClusterResultFile, DeltaClusterResultFile, ...
    ArraySize, ArraysIdentical, ClusterMetadataValidated, ...
    DeltaArrayMatchesCaches);
end

function write_canonical_json(output_file, canonical)
payload = struct();
payload.metadata = canonical.metadata;
payload.overall_rsa_metrics = ...
    table2struct(canonical.overall_rsa_metrics);
payload.delta_roi_summary = table2struct(canonical.delta_roi_summary);
payload.provenance = table2struct(canonical.provenance);

json_text = jsonencode(payload, 'PrettyPrint', true);
fid = fopen(output_file, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Could not open JSON output: %s', output_file);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', json_text);
end

function write_canonical_text(output_file, canonical)
fid = fopen(output_file, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Could not open text output: %s', output_file);
cleanup = onCleanup(@() fclose(fid));

fprintf(fid, 'CANONICAL MANUSCRIPT RSA RESULTS\n');
fprintf(fid, 'Generated: %s\n', canonical.metadata.generated_at);
fprintf(fid, ['Authority: Use only this file/bundle for manuscript ' ...
    'numbers and interpretation.\n\n']);

fprintf(fid, 'OVERALL RSA METRICS (0-596 ms)\n');
fprintf(fid, ['Architecture\tPretraining\tLayers\tPeakRSA\t' ...
    'SigClusterCells\tTotalCells\tSigClusterCoverage\n']);
T = canonical.overall_rsa_metrics;
for row = 1:height(T)
    fprintf(fid, '%s\t%s\t%d\t%.15g\t%d\t%d\t%.15g\n', ...
        T.Architecture(row), T.Pretraining(row), T.NumLayers(row), ...
        T.PeakRSA(row), T.CoverageNumerator(row), ...
        T.CoverageDenominator(row), T.SignificantClusterCoverage(row));
end

fprintf(fid, '\nDELTA RSA ROI SUMMARY (Places365 minus ImageNet)\n');
fprintf(fid, ['Architecture\tROI\tMeanDeltaRSA\tPositiveAreaProp\t' ...
    'SigDeltaCoverage\n']);
T = canonical.delta_roi_summary;
for row = 1:height(T)
    fprintf(fid, '%s\t%s\t%.15g\t%.15g\t%.15g\n', ...
        T.Architecture(row), T.ROI_Name(row), ...
        T.MeanDeltaRSA_MeanAcrossConditions(row), ...
        T.PositiveAreaProp_MeanAcrossConditions(row), ...
        T.SigDeltaCoverage_MeanAcrossConditions(row));
end

fprintf(fid, '\nDEFINITIONS\n');
fprintf(fid, 'Peak RSA: %s\n', canonical.metadata.peak_rsa_definition);
fprintf(fid, 'Cluster coverage: %s\n', ...
    canonical.metadata.cluster_coverage_definition);
fprintf(fid, 'Delta RSA: %s\n', canonical.metadata.delta_definition);
fprintf(fid, 'Delta ROI coverage: %s\n', ...
    canonical.metadata.delta_roi_coverage_definition);
fprintf(fid, 'Cluster test: %s\n', canonical.metadata.cluster_test);
fprintf(fid, 'Composite score: %s\n', canonical.metadata.composite_score);
fprintf(fid, 'Git commit: %s\n', canonical.metadata.git_commit);
fprintf(fid, 'Git worktree dirty at generation: %d\n', ...
    canonical.metadata.git_worktree_dirty);
end

function rel = relative_path(file_path, root_path)
prefix = [root_path filesep];
assert(startsWith(file_path, prefix, 'IgnoreCase', true), ...
    'Path is outside repository: %s', file_path);
rel = file_path(numel(prefix) + 1:end);
end
